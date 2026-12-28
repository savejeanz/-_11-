# 数据获取与预处理（TopCoW / Lausanne / IXI）

本仓库不含原始影像数据集，全部数据均可从公开渠道获取，按以下步骤构建后即可复现。

## 1. 内部数据集：TopCoW 2024（Dataset003_TopCoWROI）

- 下载：TopCoW 2024 数据发布（DOI: 10.5281/zenodo.15692630），
  需要 `topcow_mr_*` MRA 影像、血管标签与 `roi_loc_labelsTr/` ROI 元数据 txt。

  ### 下载TopCoW2024_Data_Release.zip即可
- 两步构建（先转 nnU-Net 布局，再按官方 ROI 框裁剪）：

```bash
python data/convert_topcow_to_nnunet.py \
    --data-root <TopCoW解压目录> --code-root <工作目录>   # 125例 → Dataset001_TopCoW（13类标签二值化）
python data/make_roi_dataset.py \
    --nnunet-raw $NNUNET_RAW --roi-dir <TopCoW解压目录>/roi_loc_labelsTr   # → Dataset003_TopCoWROI
```

- 产出 `Dataset003_TopCoWROI/`（125 例 imagesTr/labelsTr，整图即 ROI），
  目录需置于 `$NNUNET_RAW` 下。

## 2. 数据划分（患者级，无泄漏）

- `data/splits_final.json` 即训练所用 fold0 划分：100 训练 / 25 内部测试（125 例，
  每位患者 1 例）。**必须**复制到
  `$NNUNET_PREPROCESSED/Dataset003_TopCoWROI/splits_final.json`，否则 nnU-Net
  会随机重划，逐例结果不可复现。

## 3. 外部测试集（各 20 例，不参与任何训练）

下载：DOI: 10.5281/zenodo.15692630

| 集合  | 来源                                             | 目录约定（`run_inference.sh`/`run_eval_all.sh` 的 `EXT_LA_DIR` 等）              |
| --- | ---------------------------------------------- | ------------------------------------------------------------------------ |
| LA  | MRA_Lausanne.zip（DOI: 10.5281/zenodo.15692630） | `external_roi_official/{images,labels}/`，命名 `EXT_LA_XX_0000.nii.gz`      |
| IXI | MRA_IXI_HH.zip（DOI: 10.5281/zenodo.15692630）   | `external_roi_official_ixi/{images,labels}/`，命名 `EXT_IXI_XX_0000.nii.gz` |

- 预处理要求：与 TopCoW 内部集同口径——MRA 影像 + 二值血管标签，按 TopCoW
  官方 ROI 框（或等效 Willis 环范围）裁剪至同一网格风格，重采样对齐后放入上述目录。
- 外部集不建 nnU-Net 数据集、不做预处理，仅用于 `nnUNetv2_predict` 推理与评测。

## 4. 预处理（nnU-Net）

```bash
nnUNetv2_plan_and_preprocess -d 003 --verify_dataset_integrity
# 覆盖 plans：本仓库 data/plans.json 与默认 plan 唯一差异是 normalization=NoNormalization
#（TopCoW ROI 图官方已归一化）；norm 读取发生在训练期，覆盖后无需重新预处理。
cp data/plans.json $NNUNET_PREPROCESSED/Dataset003_TopCoWROI/plans.json
cp data/dataset.json $NNUNET_RAW/Dataset003_TopCoWROI/dataset.json
```

3d_fullres 关键配置：patch 40×128×160、batch 4、spacing (0.60, 0.297, 0.297)、
NoNormalization，其余超参均为 nnU-Net 默认。
