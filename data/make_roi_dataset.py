# -*- coding: utf-8 -*-
"""最小修复版 make_roi_dataset.py：仅修正 ROI 裁剪逻辑，其余输出逻辑与原脚本一致。

原脚本 bug：
  1) TopCoW cow_seg_labelsTr 发布的标签已是 ROI 裁剪尺寸（与 txt Size 一致），不是全图，
     却用 lab.GetSize() 去匹配全图坐标的 loc/size -> 125/125 抛 ValueError；
  2) roi_bbox 用 order=[0,1,2]（把 txt 的 x,y,z 当 z,y,x 先试）对 numpy 切片，轴序错位。
修复（对应官方 README 与历史 Dataset003 实测）：
  - txt 的 Size/Location 即 SimpleITK 的 (x,y,z) index/size；
  - 影像为全图时用 sitk.Extract(img, size_xyz, loc_xyz) 裁剪；
  - 标签若已是 ROI 尺寸（lab.GetSize() != img.GetSize() 且与 txt Size 一致）直接使用，
    否则按同一 (index,size) 裁剪；裁剪后强制校验影像/标签网格一致。
"""
import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk


def parse_args():
    ap = argparse.ArgumentParser(description='按 TopCoW ROI 框裁剪 Dataset001 -> Dataset003_TopCoWROI（最小修复版）')
    ap.add_argument('--nnunet-raw', required=True, type=Path)
    ap.add_argument('--roi-dir', required=True, type=Path)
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


def main():
    cases = sorted({p.name.replace('_0000.nii.gz', '') for p in (SRC / 'imagesTr').glob('*_0000.nii.gz')})
    print(f'共 {len(cases)} 例, 输出: {DST}')
    (DST / 'imagesTr').mkdir(parents=True, exist_ok=True)
    (DST / 'labelsTr').mkdir(parents=True, exist_ok=True)

    rows, training = [], []
    for case in cases:
        img = sitk.ReadImage(str(SRC / 'imagesTr' / f'{case}_0000.nii.gz'))
        lab = sitk.ReadImage(str(SRC / 'labelsTr' / f'{case}.nii.gz'))
        size_xyz, loc_xyz = parse_roi_txt(roi_txt_path(case))
        sz, lc = size_xyz.tolist(), loc_xyz.tolist()

        if lab.GetSize() == img.GetSize():
            # 标签也是全图：与影像同坐标裁剪
            lab_c = sitk.Extract(lab, sz, lc)
        else:
            # 标签本身已是 ROI 裁剪结果
            assert list(lab.GetSize()) == sz, f'{case}: 标签尺寸 {lab.GetSize()} 与 ROI Size {sz} 不一致'
            lab_c = lab

        img_c = sitk.Extract(img, sz, lc)
        assert img_c.GetSize() == lab_c.GetSize(), f'{case}: 裁剪后影像/标签尺寸不一致 {img_c.GetSize()} vs {lab_c.GetSize()}'
        assert np.allclose(img_c.GetOrigin(), lab_c.GetOrigin(), atol=1e-3), f'{case}: origin 不一致 {img_c.GetOrigin()} vs {lab_c.GetOrigin()}'
        assert np.allclose(img_c.GetDirection(), lab_c.GetDirection(), atol=1e-5), f'{case}: direction 不一致'

        lab_u8 = sitk.Cast(lab_c > 0, sitk.sitkUInt8)
        lab_arr = sitk.GetArrayFromImage(lab_u8)
        n_vessel = int((lab_arr > 0).sum())
        assert n_vessel > 0, f'{case} 裁剪后无血管体素'
        sitk.WriteImage(img_c, str(DST / 'imagesTr' / f'{case}_0000.nii.gz'))
        sitk.WriteImage(lab_u8, str(DST / 'labelsTr' / f'{case}.nii.gz'))
        rows.append({'case': case, 'roi_shape_zyx': 'x'.join(map(str, lab_arr.shape)), 'vessel_voxels': n_vessel})
        training.append({'image': f'./imagesTr/{case}_0000.nii.gz', 'label': f'./labelsTr/{case}.nii.gz'})

    ds_json = (SRC / 'dataset.json').read_text()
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
