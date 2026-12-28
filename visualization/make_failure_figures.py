# -*- coding: utf-8 -*-
"""失败样本/关键对比图生成：自动从逐例评测 CSV 挑选代表性病例并渲染差异切片。

选择规则（基于 results/four_groups_final_percase.csv，组间 thin@0.8 clDice 与 Dice）:
  1. D 相对 A 的 thin@0.8 clDice 提升最大的 2 例（训练方案收益样本）
  2. D 相对 A 的 thin@0.8 clDice 退步最大的 1 例（后处理局限样本）
  3. 全体 Dice 最低的 1 例（整体最难样本）
每例渲染一行面板: MRA | GT轮廓 | A vs GT | D vs GT | A vs D 差异
  红=漏检(GT有预测无) 绿=假阳性(预测有GT无) 蓝=D相对A新增桥接
切片自动选取该例中 GT 与预测不一致体素最多的层面。

用法: python visualization/make_failure_figures.py
  路径均可用环境变量覆盖:
    PERCASE_CSV   逐例长表（默认 results/four_groups_final_percase.csv）
    PRED_ROOT     预测根目录（默认 ./predictions，取 {A,D}/{TopCoW,LA,IXI}）
    NNUNET_RAW    nnUNet_raw 根目录（默认标签/影像来源）
    GT_TOPCOW / GT_LA / GT_IXI      各数据集标签目录
    IMG_TOPCOW / IMG_LA / IMG_IXI   各数据集 MRA 影像目录
    OUT_DIR       图片输出目录（默认 results/figures）
"""
import os
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import SimpleITK as sitk

PKG = Path(__file__).resolve().parent.parent
NNUNET_RAW = Path(os.environ['NNUNET_RAW']) if os.environ.get('NNUNET_RAW') else None

PERCASE_CSV = Path(os.environ.get('PERCASE_CSV', PKG / 'results' / 'four_groups_final_percase.csv'))
PRED_ROOT = Path(os.environ.get('PRED_ROOT', PKG / 'predictions'))
PRED = {'A': PRED_ROOT / 'A', 'D': PRED_ROOT / 'D'}
OUT_DIR = Path(os.environ.get('OUT_DIR', PKG / 'results' / 'figures'))
OUT_DIR.mkdir(parents=True, exist_ok=True)

# 各数据集的 GT 标签与 MRA 影像目录（TopCoW=内部, LA/IXI=外部 ROI 对齐目录）
def _env_or(env, default):
    v = os.environ.get(env)
    return Path(v) if v else (Path(default) if default else None)

GT_SUB = {
    'TopCoW': _env_or('GT_TOPCOW', NNUNET_RAW / 'Dataset003_TopCoWROI/labelsTr' if NNUNET_RAW else None),
    'LA': _env_or('GT_LA', NNUNET_RAW / '../external_roi_official/labels' if NNUNET_RAW else None),
    'IXI': _env_or('GT_IXI', NNUNET_RAW / '../external_roi_official_ixi/labels' if NNUNET_RAW else None),
}
IMG_SUB = {
    'TopCoW': _env_or('IMG_TOPCOW', NNUNET_RAW / 'Dataset003_TopCoWROI/imagesTr' if NNUNET_RAW else None),
    'LA': _env_or('IMG_LA', NNUNET_RAW / '../external_roi_official/images' if NNUNET_RAW else None),
    'IXI': _env_or('IMG_IXI', NNUNET_RAW / '../external_roi_official_ixi/images' if NNUNET_RAW else None),
}


def pick_cases(df: pd.DataFrame):
    df = df[df.dataset != 'ALL'].copy()
    df['g'] = df.group.str[0]  # A_基线→A, B_Warmup09→B, ...
    d_thin = (df[df.g == 'D'].set_index(['dataset', 'case']).cldice_thin08
              - df[df.g == 'A'].set_index(['dataset', 'case']).cldice_thin08).dropna()
    picks = []
    for k in d_thin.nlargest(2).index:            # D 提升最大
        picks.append((k, 'D_thin_best_gain'))
    k = d_thin.idxmin()                            # D 退步最大
    if k not in picks:
        picks.append((k, 'D_thin_worst_loss'))
    k = df[(df.g == 'A')].set_index(['dataset', 'case']).dice.idxmin()  # 最难样本
    if k not in [p[0] for p in picks]:
        picks.append((k, 'hardest_dice'))
    return picks


def load(vol_dir: Path, case: str):
    return sitk.GetArrayFromImage(sitk.ReadImage(str(vol_dir / f'{case}.nii.gz')))


def render(case: str, ds: str, tag: str, d_thin: float):
    a = load(PRED['A'] / ds, case) > 0
    d = load(PRED['D'] / ds, case) > 0
    gt = load(GT_SUB[ds], case) > 0
    img = load(IMG_SUB[ds], f'{case}_0000')

    # 选差异最大的层面
    diff = (a ^ gt)
    z = int(np.argmax(diff.sum(axis=(1, 2))))

    miss = gt[z] & ~a[z]      # A 漏检
    fp = a[z] & ~gt[z]        # A 假阳性
    gain_d = gt[z] & ~d[z]    # D 漏检
    fp_d = d[z] & ~gt[z]      # D 假阳性
    new_d = d[z] & ~a[z]      # D 相对 A 新增

    overlay = np.zeros((*img[z].shape, 3))
    overlay[miss] = (1, .1, .1)
    overlay[fp] = (0, .8, .2)
    overlay_d = np.zeros((*img[z].shape, 3))
    overlay_d[gain_d] = (1, .1, .1)
    overlay_d[fp_d] = (0, .8, .2)
    overlay_ad = np.zeros((*img[z].shape, 3))
    overlay_ad[new_d] = (.1, .3, 1)
    overlay_ad[a[z] & ~d[z]] = (.9, .6, 0)

    ys, xs = np.where(gt[z] | a[z] | d[z])
    y0, y1 = max(ys.min() - 16, 0), min(ys.max() + 16, img[z].shape[0])
    x0, x1 = max(xs.min() - 16, 0), min(xs.max() + 16, img[z].shape[1])

    fig, axes = plt.subplots(1, 5, figsize=(17, 3.6))
    slices = [img[z], img[z], img[z], img[z], img[z]]
    masks = [None, (gt[z], 'yellow'), overlay, overlay_d, overlay_ad]
    titles = ['MRA', 'GT', f'A vs GT (miss={miss.sum()},FP={fp.sum()})',
              f'D vs GT (miss={gain_d.sum()},FP={fp_d.sum()})',
              f'A vs D (added by D={new_d.sum()})']
    for ax, im, m, t in zip(axes, slices, masks, titles):
        ax.imshow(im[y0:y1, x0:x1], cmap='gray')
        if m is not None:
            if isinstance(m, tuple):
                ax.contour(m[0][y0:y1, x0:x1].astype(float), levels=[.5], colors=[m[1]], linewidths=.8)
            else:
                opaque = m[y0:y1, x0:x1].sum(-1) > 0  # 仅差异处叠加, 不压暗背景
                mm = np.dstack([np.ma.masked_where(~opaque, m[y0:y1, x0:x1, c]) for c in range(3)])
                ax.imshow(mm, alpha=.9)
        ax.set_title(t, fontsize=9); ax.axis('off')
    sign = '+' if d_thin >= 0 else ''
    fig.suptitle(f'{case} ({ds})  {tag}   Δthin@0.8(D−A)={sign}{d_thin:.3f}   slice z={z}', fontsize=11)
    fig.tight_layout()
    out = OUT_DIR / f'case_{case}_{tag}.png'
    fig.savefig(out, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print('已生成', out)


def main():
    df = pd.read_csv(PERCASE_CSV)
    df = df[df.dataset != 'ALL'].copy()
    df['g'] = df.group.str[0]
    for (ds, case), tag in pick_cases(pd.read_csv(PERCASE_CSV)):
        a_row = df[(df.g == 'A') & (df.dataset == ds) & (df.case == case)].iloc[0]
        d_row = df[(df.g == 'D') & (df.dataset == ds) & (df.case == case)].iloc[0]
        d_thin = float(d_row.cldice_thin08 - a_row.cldice_thin08)
        render(case, ds, tag, d_thin)


if __name__ == '__main__':
    main()
