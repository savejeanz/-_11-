# -*- coding: utf-8 -*-
"""按 TopCoW ROI 框裁剪 Dataset001 -> Dataset003_TopCoWROI（B组 ROI 裁剪训练用）。

ROI 元数据来源: TopCoW2024_Data_Release/roi_loc_labelsTr/topcow_{ct,mr}_<case>.txt，
轴序判定逻辑与 eval_roi_metrics.py 保持一致（(x,y,z) / (z,y,x) 双尝试）。
用 SimpleITK Extract 同时裁剪影像与标签，保留 spacing/direction/origin。

用法:
  python make_roi_dataset.py --nnunet-raw <nnUNet_raw目录> --roi-dir <roi_loc_labelsTr目录>
  # 将 Dataset001_TopCoW 裁剪为 Dataset003_TopCoWROI，输出至 <nnunet-raw>/Dataset003_TopCoWROI
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def parse_args():
    ap = argparse.ArgumentParser(description='按 TopCoW ROI 框裁剪 Dataset001 -> Dataset003_TopCoWROI')
    ap.add_argument('--nnunet-raw', required=True, type=Path,
                    help='nnUNet_raw 目录（须已含 Dataset001_TopCoW）')
    ap.add_argument('--roi-dir', required=True, type=Path,
                    help='TopCoW2024_Data_Release/roi_loc_labelsTr 目录')
    ap.add_argument('--src-id', default='001')
    ap.add_argument('--dst-id', default='003')
    return ap.parse_args()


ARGS = parse_args()
SRC_ID, DST_ID = ARGS.src_id, ARGS.dst_id
SRC = ARGS.nnunet_raw / f'Dataset{SRC_ID}_TopCoW'
DST = ARGS.nnunet_raw / f'Dataset{DST_ID}_TopCoWROI'
ROI_DIR = ARGS.roi_dir


def parse_roi_txt(txt_path: Path):
    text = txt_path.read_text()
    size = re.search(r'Size \(Voxels\):\s*(\d+)\s+(\d+)\s+(\d+)', text)
    loc = re.search(r'Location \(Voxels\):\s*(\d+)\s+(\d+)\s+(\d+)', text)
    if not size or not loc:
        raise ValueError(f'无法解析 ROI 元数据: {txt_path}')
    return np.array(size.groups(), dtype=int), np.array(loc.groups(), dtype=int)


def roi_txt_path(case: str) -> Path:
    candidates = [ROI_DIR / f'{case}.txt', ROI_DIR / f'{case.lower()}.txt']
    m = re.match(r'TOPCOW_(\d+)', case, re.IGNORECASE)
    if m:
        candidates.append(ROI_DIR / f'topcow_mr_{int(m.group(1)):03d}.txt')
        candidates.append(ROI_DIR / f'topcow_ct_{int(m.group(1)):03d}.txt')
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f'找不到 ROI 文件: {case}')


def roi_bbox(case: str, img_shape):
    """返回与影像形状匹配的 (z,y,x) 切片元组，逻辑同 eval_roi_metrics.py。"""
    size, loc = parse_roi_txt(roi_txt_path(case))
    shape = np.array(img_shape)
    for order in ([0, 1, 2], [2, 1, 0]):
        s, l = size[order], loc[order]
        if np.all(s > 0) and np.all(l >= 0) and np.all(l + s <= shape):
            return tuple(slice(int(l[i]), int(l[i] + s[i])) for i in range(3))
    raise ValueError(f'ROI 框 {loc}/{size} 与影像形状 {shape} 不匹配: {case}')


def extract_sitk(img: sitk.Image, bbox_zyx) -> sitk.Image:
    """numpy (z,y,x) 切片 -> sitk Extract 的 (x,y,z) index/size。"""
    sz, sy, sx = bbox_zyx
    size = [sx.stop - sx.start, sy.stop - sy.start, sz.stop - sz.start]
    index = [sx.start, sy.start, sz.start]
    return sitk.Extract(img, size, index)


def main():
    cases = sorted({p.name.replace('_0000.nii.gz', '') for p in (SRC / 'imagesTr').glob('*_0000.nii.gz')})
    print(f'共 {len(cases)} 例, 输出: {DST}')
    (DST / 'imagesTr').mkdir(parents=True, exist_ok=True)
    (DST / 'labelsTr').mkdir(parents=True, exist_ok=True)

    rows, training = [], []
    for case in cases:
        img = sitk.ReadImage(str(SRC / 'imagesTr' / f'{case}_0000.nii.gz'))
        lab = sitk.ReadImage(str(SRC / 'labelsTr' / f'{case}.nii.gz'))
        bbox = roi_bbox(case, lab.GetSize()[::-1])  # sitk GetSize 是 (x,y,z)，转 (z,y,x)
        img_c, lab_c = extract_sitk(img, bbox), extract_sitk(lab, bbox)
        lab_arr = sitk.GetArrayFromImage(lab_c)
        n_vessel = int((lab_arr > 0).sum())
        assert n_vessel > 0, f'{case} 裁剪后无血管体素'
        sitk.WriteImage(img_c, str(DST / 'imagesTr' / f'{case}_0000.nii.gz'))
        sitk.WriteImage(lab_c, str(DST / 'labelsTr' / f'{case}.nii.gz'))
        rows.append({'case': case, 'roi_shape_zyx': 'x'.join(map(str, lab_arr.shape)), 'vessel_voxels': n_vessel})
        training.append({'image': f'./imagesTr/{case}_0000.nii.gz', 'label': f'./labelsTr/{case}.nii.gz'})
        print(f'[{case}] ROI={lab_arr.shape} vessel={n_vessel}')

    # dataset.json 沿用 Dataset001 配置，仅改名称与 training 列表
    ds_json = (SRC / 'dataset.json').read_text()
    import json
    meta = json.loads(ds_json)
    meta['name'] = DST.name
    meta['description'] += ' (ROI-cropped)'
    meta['numTraining'] = len(training)
    meta['training'] = training
    (DST / 'dataset.json').write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    with open(DST.parent / f'Dataset{DST_ID}_ROI_crop_report.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=['case', 'roi_shape_zyx', 'vessel_voxels'])
        w.writeheader()
        w.writerows(rows)
    print(f'完成 {len(rows)} 例, 报告: Dataset{DST_ID}_ROI_crop_report.csv')


if __name__ == '__main__':
    main()
