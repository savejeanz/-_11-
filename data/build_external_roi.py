# -*- coding: utf-8 -*-
"""补齐仓库缺失的外部集 ROI 构建脚本（从原始 MRA_Lausanne / MRA_IXI_HH 生成 external_roi_official*）。

规则（经与作者历史 external_roi_official{,_ixi} 逐体素比对 40/40 验证一致）：
  - 按 imagesTr 文件名排序，第 i 例编号为 EXT_LA_{i:02d} / EXT_IXI_{i:02d}；
  - 标签文件为 <影像stem>_full_LPS_Mask.nii.gz；
  - 从 roi_loc_labelsTr/<影像stem>.txt 解析 Size/Location（xyz 顺序，0-index）；
  - 用 SimpleITK sitk.Extract(img, size_xyz, loc_xyz) 原空间裁剪（无需重采样！）；
  - 影像存为 images/EXT_XX_XX_0000.nii.gz（保留原 dtype/几何），标签二值化 >0 存为 labels/EXT_XX_XX.nii.gz。
"""
import argparse
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk

SOURCES = [
    ('MRA_Lausanne', 'EXT_LA', 'external_roi_official'),
    ('MRA_IXI_HH', 'EXT_IXI', 'external_roi_official_ixi'),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', required=True, type=Path, help='原始数据根目录（包含 MRA_Lausanne / MRA_IXI_HH）')
    ap.add_argument('--out-root', type=Path, default=None, help='输出根目录（nnUNet_raw 同级，即 CODE_ROOT）')
    ap.add_argument('--nnunet-raw', type=Path, default=None, help='可选：nnUNet_raw 路径；未指定 --out-root 时使用其父目录作为输出根目录')
    args = ap.parse_args()
    out_root = args.out_root or (args.nnunet_raw.parent if args.nnunet_raw else None)
    if out_root is None:
        raise SystemExit('需指定 --out-root CODE_ROOT（推荐）或 --nnunet-raw NNUNET_RAW')

    for sub, prefix, out_name in SOURCES:
        img_dir = args.data_root / sub / 'imagesTr'
        lbl_dir = args.data_root / sub / 'cow_seg_labelsTr'
        roi_dir = args.data_root / sub / 'roi_loc_labelsTr'
        out_img = out_root / out_name / 'images'
        out_lbl = out_root / out_name / 'labels'
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)

        imgs = sorted(img_dir.glob('*.nii.gz'))
        for i, im_p in enumerate(imgs):
            stem = im_p.name[:-len('.nii.gz')]
            lb_p = lbl_dir / f'{stem}_full_LPS_Mask.nii.gz'
            txt_cands = [roi_dir / f'{stem}.txt', roi_dir / f"{stem.replace('ROI-braincase', 'ROI-cow')}.txt"]
            txt_p = next((p for p in txt_cands if p.exists()), None)
            assert lb_p.exists(), f'缺少标签: {lb_p}'
            assert txt_p is not None, f'缺少 ROI txt: {txt_cands}'

            t = txt_p.read_text()
            sz = [int(x) for x in re.search(r'Size \(Voxels\):\s*(\d+)\s+(\d+)\s+(\d+)', t).groups()]
            lc = [int(x) for x in re.search(r'Location \(Voxels\):\s*(\d+)\s+(\d+)\s+(\d+)', t).groups()]

            img = sitk.ReadImage(str(im_p))
            lab = sitk.ReadImage(str(lb_p))
            assert img.GetSize() == lab.GetSize(), f'{stem}: 外部集原始影像与标签网格不一致'
            ei = sitk.Extract(img, sz, lc)
            el = sitk.Extract(lab, sz, lc)
            el_bin = sitk.Cast(el > 0, sitk.sitkUInt8)

            case = f'{prefix}_{i:02d}'
            sitk.WriteImage(ei, str(out_img / f'{case}_0000.nii.gz'))
            sitk.WriteImage(el_bin, str(out_lbl / f'{case}.nii.gz'))
        print(f'{sub} -> {out_name}: {len(imgs)} 例完成')


if __name__ == '__main__':
    main()
