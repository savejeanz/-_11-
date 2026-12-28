# -*- coding: utf-8 -*-
"""将 A/B 两组预测合并为单文件对比体：仅 A=1，仅 B=2，重叠=3。
几何取 A 的 header。用法：python merge_AB_predictions.py
（目录可用环境变量覆盖：PRED_ROOT 默认 ./predictions，PAIRS 按需修改为实际子目录对）
"""
import os
from pathlib import Path
import SimpleITK as sitk

D = Path(os.environ.get('PRED_ROOT', 'predictions'))
PAIRS = [
    ('A/TopCoW', 'B/TopCoW', 'merged_AB/TopCoW'),
    ('A/LA',     'B/LA',     'merged_AB/LA'),
    ('A/IXI',    'B/IXI',    'merged_AB/IXI'),
]
for a_dir, b_dir, out_name in PAIRS:
    a_dir, b_dir = D/a_dir, D/b_dir
    out_dir = D/out_name; out_dir.mkdir(parents=True, exist_ok=True)
    done = skip = 0
    for af in sorted(a_dir.glob('*.nii.gz')):
        bf = b_dir / af.name
        if not bf.exists():
            print(f'[跳过] B 缺少: {af.name}'); skip += 1; continue
        ai = sitk.ReadImage(str(af)); bi = sitk.ReadImage(str(bf))
        if ai.GetSize() != bi.GetSize():
            print(f'[跳过] 尺寸不一致: {af.name} {ai.GetSize()} vs {bi.GetSize()}'); skip += 1; continue
        a = sitk.GetArrayFromImage(ai) > 0
        b = sitk.GetArrayFromImage(bi) > 0
        lab = (a & ~b).astype('uint8') + (b & ~a).astype('uint8') * 2 + (a & b).astype('uint8') * 3  # 仅A=1，仅B=2，重叠=3
        oi = sitk.GetImageFromArray(lab); oi.CopyInformation(ai)
        sitk.WriteImage(oi, str(out_dir / af.name))
        done += 1
    print(f'{out_name}: 完成 {done}, 跳过 {skip}')
