# -*- coding: utf-8 -*-
"""TopCoW ROI 约束评价：全局 + ROI 框内 Dice / clDice 逐例计算。

ROI 元数据来源: TopCoW2024_Data_Release/roi_loc_labelsTr/<case>.txt
ROI 框与标签/预测（均为原始影像体素空间，nnUNetv2_predict 的输出即该空间）直接对齐；
若 (x,y,z) 顺序与影像形状不符则自动尝试 (z,y,x)。

用法（四组 A/B/C/D 推理完成后逐组调用）:
  python eval_roi_metrics.py --pred_dir <预测nii目录> --label_dir <标签nii目录> \
      --roi_dir <roi_loc_labelsTr路径> --output <结果.csv> [--cache_dir <骨架缓存目录>]

输出 CSV 列:
  case, dice_global, cldice_global, cldice_thin_global, dice_thin_global,
  dice_roi, cldice_roi, cldice_thin_roi, dice_thin_roi, roi_shape, roi_fit_order
  cldice_thin_*: 仅细血管骨架参与计算的 clDice——对 label/pred 各做距离变换(EDT，
  物理毫米)，骨架点上 EDT 值≈血管半径，剔除半径 >= thin_radius(默认 1.0mm) 的
  "大血管"骨架点后重算 tprec/tsens（1.0mm 时细血管骨架点约占 19%，0.8mm 占 7.5%，
  0.8mm 以下骨架点过少、指标噪声大）。细骨架为空的例置空不计入统计。
  dice_thin_*: 细血管区域 Dice——区域 R = label & (EDT_label < thin_radius)，
  分子分母都限制在 R 内: 2|P∩L∩R| / (|P∩R| + |L∩R|)，预测在大血管区域的
  体积不进入分母，避免稀释。
"""
import argparse
import csv
import re
from pathlib import Path

import numpy as np
import SimpleITK as sitk
from scipy.ndimage import distance_transform_edt
from skimage.morphology import skeletonize


def parse_roi_txt(txt_path: Path):
    text = txt_path.read_text()
    size = re.search(r'Size \(Voxels\):\s*(\d+)\s+(\d+)\s+(\d+)', text)
    loc = re.search(r'Location \(Voxels\):\s*(\d+)\s+(\d+)\s+(\d+)', text)
    if not size or not loc:
        raise ValueError(f'无法解析 ROI 元数据: {txt_path}')
    return np.array(size.groups(), dtype=int), np.array(loc.groups(), dtype=int)


def roi_txt_path(roi_dir: Path, case: str) -> Path:
    """标签名 TOPCOW_001 / topcow_ct_001 等命名自动映射到 roi txt。"""
    candidates = [roi_dir / f'{case}.txt', roi_dir / f'{case.lower()}.txt']
    m = re.match(r'TOPCOW_(\d+)', case, re.IGNORECASE)
    if m:
        # TopCoW 内部集均为 MRA，ROI 坐标也在各自模态空间
        candidates.append(roi_dir / f'topcow_mr_{int(m.group(1)):03d}.txt')
        candidates.append(roi_dir / f'topcow_ct_{int(m.group(1)):03d}.txt')
    for c in candidates:
        if c.exists():
            return c
    return None  # 外部集无 ROI 文件，ROI 指标留空


def roi_bbox(roi_dir: Path, case: str, img_shape):
    """返回与影像形状匹配的切片元组；尝试 (x,y,z) 与 (z,y,x) 两种轴序。"""
    txt = roi_txt_path(roi_dir, case)
    if txt is None:
        return None, 'none'
    size, loc = parse_roi_txt(txt)
    shape = np.array(img_shape)
    for order in ([0, 1, 2], [2, 1, 0]):
        s, l = size[order], loc[order]
        if np.all(s > 0) and np.all(l >= 0) and np.all(l + s <= shape):
            slices = tuple(slice(int(l[i]), int(l[i] + s[i])) for i in range(3))
            return slices, ('xyz' if order == [0, 1, 2] else 'zyx')
    raise ValueError(f'ROI 框 {loc}/{size} 与影像形状 {shape} 不匹配: {case}')


def dice(pred, label):
    denom = pred.sum() + label.sum()
    return float(2.0 * (pred & label).sum() / denom) if denom > 0 else 1.0


def cl_score(v, s):
    """骨架与体素的连通重合度（论文式(1)）。"""
    return float((v * s).sum() / max(s.sum(), 1))


def cldice(pred, label):
    """二值 clDice（评价用，skimage 骨架化）。"""
    sp = skeletonize(pred).astype(bool)
    sl = skeletonize(label).astype(bool)
    if sp.sum() == 0 or sl.sum() == 0:
        return 0.0
    tprec = cl_score(label, sp)   # 预测骨架落在真实血管内的比例
    tsens = cl_score(pred, sl)    # 真实骨架被预测覆盖的比例
    return float(2.0 * tprec * tsens / max(tprec + tsens, 1e-9))


def cldice_thin(pred, label, spacing_zyx, thin_radius_mm=1.0):
    """细血管 clDice：剔除 EDT 半径 >= thin_radius_mm 的骨架点后重算。

    骨架点上 EDT 值 = 该点血管半径（到最近背景的距离），按物理毫米衡量，
    跨分辨率可比。返回:
      float  正常计算
      None   标签中不存在细血管骨架（指标对该例无定义，CSV 置空）
    预测无细骨架（漏检细血管）时 tprec 记 0，与"惩罚断裂/漏检"的语义一致。
    """
    sl = skeletonize(label).astype(bool)
    sp = skeletonize(pred).astype(bool)
    if sl.sum() == 0 or sp.sum() == 0:
        return 0.0
    # EDT 值即半径（毫米）；骨架点必在 label|pred 的包围盒内，
    # 盒外一圈补背景不改变盒内点到最近背景的距离，结果与全图 EDT 等价但快一个量级
    idx = np.where(label | pred)
    lo = [max(i.min() - 1, 0) for i in idx]
    hi = [min(i.max() + 2, s) for i, s in zip(idx, label.shape)]
    box = tuple(slice(l, h) for l, h in zip(lo, hi))
    rad_l = distance_transform_edt(label[box], sampling=spacing_zyx)
    rad_p = distance_transform_edt(pred[box], sampling=spacing_zyx)
    sl_thin = sl[box] & (rad_l < thin_radius_mm)
    sp_thin = sp[box] & (rad_p < thin_radius_mm)
    label_b, pred_b = label[box], pred[box]
    if sl_thin.sum() == 0:
        return None  # 该例标签无细血管骨架，指标无定义
    tprec = float((label_b * sp_thin).sum() / max(sp_thin.sum(), 1))  # 无细骨架→0
    tsens = float((pred_b * sl_thin).sum() / max(sl_thin.sum(), 1))
    return float(2.0 * tprec * tsens / max(tprec + tsens, 1e-9))


def dice_thin_region(pred, label, spacing_zyx, thin_radius_mm=1.0):
    """细血管区域 Dice：分子分母都限制在细血管区域 R 内。

    R = label & (EDT_label < thin_radius_mm)，由标签距离变换定义：
    细血管（半径<r）整体落在 R 内，大血管只保留壁附近薄壳。
    分母 |P∩R| + |L∩R| 排除了预测在大血管区域的体积贡献，避免稀释。
    返回 None 当 R 为空（该例标签无细血管区域，CSV 置空）。
    """
    idx = np.where(label | pred)
    lo = [max(i.min() - 1, 0) for i in idx]
    hi = [min(i.max() + 2, s) for i, s in zip(idx, label.shape)]
    box = tuple(slice(l, h) for l, h in zip(lo, hi))
    rad_l = distance_transform_edt(label[box], sampling=spacing_zyx)
    region = label[box] & (rad_l < thin_radius_mm)
    if region.sum() == 0:
        return None
    p = pred[box] & region
    l = region  # R ⊆ label
    denom = int(p.sum()) + int(l.sum())
    return float(2.0 * (p & l).sum() / denom) if denom > 0 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred_dir', required=True)
    ap.add_argument('--label_dir', required=True)
    ap.add_argument('--roi_dir', required=True)
    ap.add_argument('--no_roi', action='store_true',
                    help='影像本身已是 ROI 裁剪图（Dataset003），整图即 ROI，'
                         '不再套原始全图坐标的 ROI 框')
    ap.add_argument('--thin_radius', type=float, default=1.0,
                    help='细血管 clDice 的大血管半径阈值（毫米），默认 1.0')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    pred_dir, label_dir, roi_dir = Path(args.pred_dir), Path(args.label_dir), Path(args.roi_dir)
    preds = sorted(pred_dir.glob('*.nii.gz'))
    rows = []
    for pf in preds:
        case = pf.name.split('.')[0]
        lf = label_dir / pf.name
        if not lf.exists():
            print(f'[跳过] 缺少标签: {lf}')
            continue
        pred = sitk.GetArrayFromImage(sitk.ReadImage(str(pf))).squeeze() > 0
        lbl_img = sitk.ReadImage(str(lf))
        label = sitk.GetArrayFromImage(lbl_img).squeeze() > 0
        # 数组 (z,y,x) 轴序 → sampling 取 (z,y,x) spacing
        sp_xyz = lbl_img.GetSpacing()
        spacing_zyx = (sp_xyz[2], sp_xyz[1], sp_xyz[0])
        if pred.shape != label.shape:
            print(f'[跳过] 形状不一致: {case} {pred.shape} vs {label.shape}')
            continue
        if args.no_roi:
            # 整图即 ROI（Dataset003 已按官方框裁剪），global 与 roi 等价
            bbox, order = None, 'no_roi'
            pr, lr = pred, label
        else:
            # SimpleITK 数组为 (z,y,x) 轴序，ROI txt 先按 zyx 解析
            bbox, order = roi_bbox(roi_dir, case, label.shape)
            if bbox is None:
                pr = lr = None
            else:
                pr, lr = pred[bbox], label[bbox]
        cl_thin_g = cldice_thin(pred, label, spacing_zyx, args.thin_radius)
        cl_thin_r = cldice_thin(pr, lr, spacing_zyx, args.thin_radius) if pr is not None else None
        d_thin_g = dice_thin_region(pred, label, spacing_zyx, args.thin_radius)
        d_thin_r = dice_thin_region(pr, lr, spacing_zyx, args.thin_radius) if pr is not None else None
        rows.append({
            'case': case,
            'dice_global': round(dice(pred, label), 6),
            'cldice_global': round(cldice(pred, label), 6),
            'cldice_thin_global': round(cl_thin_g, 6) if cl_thin_g is not None else '',
            'dice_thin_global': round(d_thin_g, 6) if d_thin_g is not None else '',
            'dice_roi': round(dice(pr, lr), 6) if pr is not None else '',
            'cldice_roi': round(cldice(pr, lr), 6) if pr is not None else '',
            'cldice_thin_roi': round(cl_thin_r, 6) if cl_thin_r is not None else '',
            'dice_thin_roi': round(d_thin_r, 6) if d_thin_r is not None else '',
            'roi_shape': 'x'.join(str(s) for s in pr.shape) if pr is not None else '',
            'roi_fit_order': order,
        })
        print(f'[{case}] dice_g={rows[-1]["dice_global"]:.4f} cldice_g={rows[-1]["cldice_global"]:.4f} '
              f'cldice_thin_g={rows[-1]["cldice_thin_global"] or "-"} '
              f'dice_thin_g={rows[-1]["dice_thin_global"] or "-"} '
              f'dice_roi={rows[-1]["dice_roi"]} cldice_roi={rows[-1]["cldice_roi"]} '
              f'cldice_thin_roi={rows[-1]["cldice_thin_roi"] or "-"} '
              f'dice_thin_roi={rows[-1]["dice_thin_roi"] or "-"}')

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ['case'])
        w.writeheader()
        w.writerows(rows)
    print(f'共 {len(rows)} 例 -> {out}')


if __name__ == '__main__':
    main()
