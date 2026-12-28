# -*- coding: utf-8 -*-
"""对 A/B 组预测执行 Willis_Shape_Final 形态重建管线（micro_oblique + grow）。

复刻交付包 run_p1.py 的 micro_oblique 分支与 run_final.py 的 shape grow 步骤，
仅替换输入预测，跳过绑定原始 A/B 的 baseline_gaps / reference_overlays 校验。

环境变量:
  SHAPE_PKG   Willis_Shape_Final 交付包根目录（含 code/ 与 data/case_manifest.json，必需）
  SHAPE_PRED  输入预测根目录（含 {TopCoW,LA,IXI} 子目录，必需）
  SHAPE_OUT   输出目录（默认 ./postproc_out，产物为 <SHAPE_OUT>/binary/{ds}/）
  SHAPE_SHARD / SHAPE_SHARD_N  分片参数（多进程并行用）
"""
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

SHAPE = Path(os.environ['SHAPE_PKG'])
sys.path.insert(0, str(SHAPE / 'code'))

from nifti_io import read_nifti, save_mask, scaled_intensity  # noqa: E402
import skeleton_repair as sr  # noqa: E402
import micro_repair  # noqa: E402
import oblique_repair  # noqa: E402
from shape_repair import grow  # noqa: E402

CFG = sr.Settings(image_seeds=True)
OUT = Path(os.environ.get('SHAPE_OUT', 'postproc_out'))
PRED = Path(os.environ['SHAPE_PRED'])

manifest = json.loads((SHAPE / 'data/case_manifest.json').read_text(encoding='utf8'))
SHARD_I = int(os.environ.get('SHAPE_SHARD', '0'))
SHARD_N = int(os.environ.get('SHAPE_SHARD_N', '1'))
manifest = manifest[SHARD_I::SHARD_N]
print(f'分片 {SHARD_I}/{SHARD_N}，本片 {len(manifest)} 例')
for i, row in enumerate(manifest, 1):
    case, ds = row['case'], row['dataset']
    _out = OUT / 'binary' / ds / f'{case}.nii.gz'
    if _out.exists():
        print(f'[跳过] {case} 已完成'); continue
    header, shape, affine, image = read_nifti(SHAPE / row['roi_image'], data=True)
    image = scaled_intensity(header, image)
    spacing = np.array(struct.unpack_from('<3f', header, 80))
    phdr, pshape, paff, pdata = read_nifti(PRED / ds / f'{case}.nii.gz', data=True)
    assert pshape == shape, f'{case}: 预测与MRA ROI网格不一致'
    original = pdata > 0
    ridge = sr.vessel_response(image, spacing)
    base, _, _, _ = sr.complete(original, image, spacing, ridge, CFG)
    seeds = list(micro_repair.matching_seed_pairs(base, image, ridge, spacing))
    balanced, _ = micro_repair.complete(original, base, image, ridge, spacing, seeds, micro_repair.BALANCED)
    bridges, _ = oblique_repair.complete(original, base, balanced, image, ridge, spacing, seeds)
    out_mask = grow(original, bridges, image, spacing)
    save_mask(OUT / 'binary' / ds / f'{case}.nii.gz', out_mask.astype(np.uint8), phdr)
    print(f'{i}/65 {case} 新增体素={int((out_mask & ~original).sum())} 桥接体素={int((bridges & ~original).sum())}', flush=True)
print('全部完成', flush=True)
