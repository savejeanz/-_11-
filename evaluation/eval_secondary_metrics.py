# -*- coding: utf-8 -*-
"""次指标计算：β₀（26 邻域连通分量数差）、HD95（mm）、Dice。

β₀误差 = 预测连通分量数 - 真实连通分量数（越接近0越好，可正可负）。
HD95 = 预测表面点到真实表面的距离的95百分位 与 反向的95百分位 的最大值（对称HD95，单位mm）。

用法:
  python eval_secondary_metrics.py --pred_dir <预测目录> --label_dir <标签目录> --output <csv>
"""
import argparse, csv
from pathlib import Path
import numpy as np
import nibabel as nib
from scipy import ndimage as ndi


def load_bin(path):
    img = nib.load(str(path))
    arr = np.asanyarray(img.dataobj).squeeze() > 0
    # nibabel 数组轴为 (x,y,z)，spacing 需与数组轴一致；不要按 zyx 反转
    spacing_xyz = tuple(float(x) for x in img.header.get_zooms()[:3])
    return arr, spacing_xyz


def dice(pred, label):
    denom = pred.sum() + label.sum()
    return float(2.0 * (pred & label).sum() / denom) if denom > 0 else 1.0


def beta0(pred, label):
    """26 邻域（3×3×3 完全连通）连通分量数。"""
    st = np.ones((3, 3, 3), bool)
    n_pred = int(ndi.label(pred, structure=st)[1])
    n_lab = int(ndi.label(label, structure=st)[1])
    return n_pred, n_lab, n_pred - n_lab


def surface_voxels(mask):
    """二值掩膜的表面体素：前景且 6 邻域中存在背景。"""
    er = ndi.binary_erosion(mask, structure=ndi.generate_binary_structure(3, 1))
    return mask & ~er


def hd95(pred, label, spacing_xyz):
    """对称 HD95（mm）。任一方为空时返回 NaN（按惯例空-空=0，空-非空=inf）。"""
    sp, sl = surface_voxels(pred), surface_voxels(label)
    if sp.sum() == 0 and sl.sum() == 0:
        return 0.0
    if sp.sum() == 0 or sl.sum() == 0:
        return float('inf')
    d_pl = ndi.distance_transform_edt(~sl, sampling=spacing_zyx)[sp]
    d_lp = ndi.distance_transform_edt(~sp, sampling=spacing_zyx)[sl]
    return float(max(np.percentile(d_pl, 95), np.percentile(d_lp, 95)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--label_dir', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    pred_dir, label_dir = Path(args.pred_dir), Path(args.label_dir)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    rows = []
    for pf in sorted(pred_dir.glob('*.nii.gz')):
        case = pf.name.split('.')[0]
        lf = label_dir / pf.name
        if not lf.exists():
            print(f'[跳过] 缺少标签: {lf}'); continue
        pi_arr, spacing_zyx = load_bin(pf)
        la_arr, _ = load_bin(lf)
        pred = pi_arr
        label = la_arr
        if pred.shape != label.shape:
            print(f'[跳过] 形状不一致: {case}'); continue
        np_, nl_, b0 = beta0(pred, label)
        rows.append({
            'case': case,
            'dice': round(dice(pred, label), 6),
            'beta0_pred': np_, 'beta0_gt': nl_, 'beta0_err': b0,
            'hd95_mm': round(hd95(pred, label, spacing_zyx), 4),
        })
        r = rows[-1]
        print(f"[{case}] dice={r['dice']:.4f} beta0 {np_} vs {nl_} (err {b0:+d}) hd95={r['hd95_mm']:.2f}mm")

    if not rows:
        print('无匹配用例，未写出CSV'); return
    with open(args.output, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f'共 {len(rows)} 例 -> {args.output}')


if __name__ == '__main__':
    main()
