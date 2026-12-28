#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""TopCoW 2024 → nnU-Net v2 数据集转换（阶段二：单模态 MRA 二值分割）。

内部数据集 Dataset001_TopCoW：
  - 125 例 MRA（topcow_mr_*）全部进 imagesTr/labelsTr
  - 每位患者仅 1 例 MRA，nnUNet fold0 的 case 级划分即 100 训练 / 25 验证的患者级划分
  - 标签 13 类（0-12,15）二值化：>0 → 1（vessel）
  - 图像用软链（原始 16-bit nii.gz 不复制），标签必须重写为二值 uint8
外部测试集 Dataset002_TopCoWExternal：
  - Lausanne 20 例 + IXI_HH 20 例 = 40 例，同样二值化，只做最终测试不参与训练

同时输出记录表 code/nnUNet_raw/TopCoW_convert_report.csv：
  case, pat_id, spacing, shape —— 供预测结果映射回原始空间及数据核查。

用法:
  python convert_topcow_to_nnunet.py --data-root <原始数据根目录> --code-root <输出根目录>
"""
import argparse
import csv
import os

import numpy as np
import SimpleITK as sitk

DATASET_IDS = {"internal": "Dataset001_TopCoW", "external": "Dataset002_TopCoWExternal"}


def binarize_label(src, dst):
    """13 类 → 二值 uint8，返回前景体素数。"""
    img = sitk.ReadImage(src)
    arr = sitk.GetArrayFromImage(img)
    uniq = np.unique(arr)
    unknown = [v for v in uniq if v not in (0,) and not (1 <= v <= 12 or v == 15)]
    if unknown:
        raise ValueError(f"{os.path.basename(src)} 出现未知标签值: {unknown}")
    out = (arr > 0).astype(np.uint8)
    dst_img = sitk.GetImageFromArray(out)
    dst_img.CopyInformation(img)
    sitk.WriteImage(dst_img, dst)
    return int(out.sum())


def record_meta(case, pat_id, img_path, fg_vox, rows):
    r = sitk.ImageFileReader()
    r.SetFileName(img_path)
    r.ReadImageInformation()
    rows.append({
        "case": case, "pat_id": pat_id,
        "spacing_x": r.GetSpacing()[0], "spacing_y": r.GetSpacing()[1], "spacing_z": r.GetSpacing()[2],
        "size_x": r.GetSize()[0], "size_y": r.GetSize()[1], "size_z": r.GetSize()[2],
        "fg_voxels": fg_vox,
    })


def build_dataset_json(ds_dir):
    import json
    labels_dir = os.path.join(ds_dir, "labelsTr")
    cases = sorted(f[: -len(".nii.gz")] for f in os.listdir(labels_dir) if f.endswith(".nii.gz"))
    meta = {
        "name": os.path.basename(ds_dir),
        "description": "TopCoW 2024 CoW binary vessel segmentation (MRA only, 13 classes merged)",
        "tensorImageSize": "4D",
        "reference": "TopCoW 2024 MICCAI challenge (https://topcow24.grand-challenge.org/)",
        "licence": "Open use, must provide source (see License.txt)",
        "release": "1.0",
        "labels": {"background": 0, "vessel": 1},
        "numTraining": len(cases),
        "numTest": 0,
        "training": [{"image": f"./imagesTr/{c}_0000.nii.gz", "label": f"./labelsTr/{c}.nii.gz"}
                     for c in cases],
        "test": [],
        "channel_names": {"0": "noNorm"},  # TOF MRA，同 MRI 家族不做 z-score 归一化
        "file_ending": ".nii.gz",
    }
    with open(os.path.join(ds_dir, "dataset.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    return len(cases)


def convert_internal(data_root, code_root, rows):
    src_img = os.path.join(data_root, "TopCoW2024_Data_Release", "imagesTr")
    src_lbl = os.path.join(data_root, "TopCoW2024_Data_Release", "cow_seg_labelsTr")
    ds_dir = os.path.join(code_root, "nnUNet_raw", DATASET_IDS["internal"])
    img_dir, lbl_dir = (os.path.join(ds_dir, s) for s in ("imagesTr", "labelsTr"))
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    n = 0
    for f in sorted(os.listdir(src_img)):
        if not f.startswith("topcow_mr_") or not f.endswith("_0000.nii.gz"):
            continue
        pat_id = f[len("topcow_mr_"): -len("_0000.nii.gz")]
        case = f"TOPCOW_{pat_id}"
        img_link = os.path.join(img_dir, f"{case}_0000.nii.gz")
        if os.path.lexists(img_link):
            os.remove(img_link)
        os.symlink(os.path.realpath(os.path.join(src_img, f)), img_link)
        fg = binarize_label(os.path.join(src_lbl, f[:-len("_0000.nii.gz")] + ".nii.gz"),
                            os.path.join(lbl_dir, f"{case}.nii.gz"))
        record_meta(case, pat_id, os.path.join(src_img, f), fg, rows)
        n += 1
    built = build_dataset_json(ds_dir)
    print(f"[internal] {n} 例 MRA 转换完成, dataset.json numTraining={built}")


def convert_external(data_root, code_root, rows):
    """外部 40 例：Lausanne 20 + IXI_HH 20，前缀 EXT_LA_ / EXT_IXI_。"""
    sources = [
        ("MRA_Lausanne", "EXT_LA"),
        ("MRA_IXI_HH", "EXT_IXI"),
    ]
    ds_dir = os.path.join(code_root, "nnUNet_raw", DATASET_IDS["external"])
    img_dir, lbl_dir = (os.path.join(ds_dir, s) for s in ("imagesTr", "labelsTr"))
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    n = 0
    for sub, prefix in sources:
        src_img = os.path.join(data_root, sub, "imagesTr")
        src_lbl = os.path.join(data_root, sub, "cow_seg_labelsTr")
        img_files = sorted(f for f in os.listdir(src_img) if f.endswith(".nii.gz"))
        for i, f in enumerate(img_files):
            stem = f[:-len(".nii.gz")]
            case = f"{prefix}_{i:02d}"
            lbl_name = stem + "_full_LPS_Mask.nii.gz"  # 两外部集标签均为 <stem>_full_LPS_Mask
            img_link = os.path.join(img_dir, f"{case}_0000.nii.gz")
            if os.path.lexists(img_link):
                os.remove(img_link)
            os.symlink(os.path.realpath(os.path.join(src_img, f)), img_link)
            fg = binarize_label(os.path.join(src_lbl, lbl_name),
                                os.path.join(lbl_dir, f"{case}.nii.gz"))
            record_meta(case, stem, os.path.join(src_img, f), fg, rows)
            n += 1
    built = build_dataset_json(ds_dir)
    print(f"[external] {n} 例转换完成, dataset.json numTraining={built}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True, help="原始数据根目录（TopCoW 解压目录与外部集所在）")
    ap.add_argument("--code-root", required=True, help="输出根目录（将创建 nnUNet_raw 结构）")
    args = ap.parse_args()

    rows = []
    convert_internal(args.data_root, args.code_root, rows)
    convert_external(args.data_root, args.code_root, rows)

    report = os.path.join(args.code_root, "nnUNet_raw", "TopCoW_convert_report.csv")
    with open(report, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"元数据记录: {report} (共 {len(rows)} 例)")


if __name__ == "__main__":
    main()
