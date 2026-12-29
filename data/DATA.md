# 数据获取与预处理（TopCoW / Lausanne / IXI）

本仓库不含原始影像数据集，全部数据均可从公开渠道获取，按以下步骤构建后即可复现。

## 数据下载地址

所有数据集（TopCoW / Lausanne / IXI）均从以下地址下载：

- https://zenodo.org/records/15692630

下载并解压后，按下文结构整理为 `TopCoW2024_Data_Release/`、`MRA_Lausanne/`、`MRA_IXI_HH/` 三个目录（放在仓库外的 `$RAW_DATA_ROOT` 下）。

## 重要：原始数据不要放到仓库 `data/` 目录

- 仓库里的 `data/` 是**代码与配置目录**（脚本、`splits_final.json`、`plans.json`、`dataset.json` 等），不要把下载的原始数据集放进来。
- 请把原始数据下载/解压到**仓库外的独立目录**，下文记为 `$RAW_DATA_ROOT`（例如 `/your/path/raw_data`）。
- 另准备一个工作目录 `$CODE_ROOT`（例如 `/your/path/workdir`），用于存放脚本生成的 `nnUNet_raw/`、`nnUNet_preprocessed/` 和 `external_roi_*`，不要放在仓库 `data/` 下。

推荐目录布局：

```text
/your/path/
  willis_repro_repo/                 # 本仓库（代码/权重/results）
  raw_data/                          # $RAW_DATA_ROOT：原始下载数据（只读）
  workdir/                           # $CODE_ROOT：脚本生成的数据与预处理产物
    nnUNet_raw/
    nnUNet_preprocessed/
    external_roi_official/           # build_external_roi.py 生成
    external_roi_official_ixi/       # build_external_roi.py 生成
```

## 1. 下载后如何放置（$RAW_DATA_ROOT）

从各数据集官方渠道下载并解压后，按下面结构整理到 `$RAW_DATA_ROOT`：

```text
$RAW_DATA_ROOT/
  TopCoW2024_Data_Release/
    imagesTr/                (topcow_mr_*_0000.nii.gz 等)
    cow_seg_labelsTr/        (MR/CT 标签)
    roi_loc_labelsTr/        (ROI Size/Location txt)
  MRA_Lausanne/
    imagesTr/
    cow_seg_labelsTr/        (*_full_LPS_Mask.nii.gz)
    roi_loc_labelsTr/        (*.txt)
  MRA_IXI_HH/
    imagesTr/
    cow_seg_labelsTr/        (*_full_LPS_Mask.nii.gz)
    roi_loc_labelsTr/        (*ROI-cow.txt，影像名可能含 ROI-braincase)
```

放置要求：
- 保持每个数据集的 `imagesTr/`、`cow_seg_labelsTr/`（或对应标签目录）、`roi_loc_labelsTr/` 三个子目录名不变。
- `imagesTr` 中为原始 NIfTI 影像（`.nii.gz`）；`roi_loc_labelsTr` 中为对应 ROI 的 `.txt`（Size/Location）。
- 不需要把文件复制到 `willis_repro_repo/data/`；脚本通过 `--data-root "$RAW_DATA_ROOT"` 读取原始数据，并将转换结果写到 `$CODE_ROOT`。

## 2. TopCoW 内部数据集（Dataset003_TopCoWROI）

```bash
python data/convert_topcow_to_nnunet.py \
  --data-root "$RAW_DATA_ROOT" --code-root "$CODE_ROOT"

python data/make_roi_dataset.py \
  --nnunet-raw "$NNUNET_RAW" \
  --roi-dir "$RAW_DATA_ROOT/TopCoW2024_Data_Release/roi_loc_labelsTr"
```

产物：`$NNUNET_RAW/Dataset003_TopCoWROI/{imagesTr,labelsTr}`（125 例，ROI 网格）。

实测注意点：
- TopCoW 官方 README 列出的标签包含 `15(3rd-A2)`，但实际 MR 标签中 3rd-A2 使用标签值 **13**（16/125 例出现，MR 中无 15）。`convert_topcow_to_nnunet.py` 已按 `>0 -> 1` 二值化并兼容该情况。
- 原始 MR 图像是全头尺寸，但原始 MR 标签文件本身已是 ROI 尺寸；`make_roi_dataset.py` 会按 ROI txt 裁剪影像，并直接复用已对齐的 MR 标签。

## 3. 外部测试集 ROI（LA / IXI，各 20 例）

```bash
python data/build_external_roi.py --data-root "$RAW_DATA_ROOT" --out-root "$CODE_ROOT"
# 兼容：也可用 --nnunet-raw "$NNUNET_RAW" 代替 --out-root
```

产物（与 `run_inference.sh`/`run_eval_all.sh` 默认约定一致）：

```text
$NNUNET_RAW/../external_roi_official/{images,labels}/EXT_LA_XX_0000.nii.gz
$NNUNET_RAW/../external_roi_official_ixi/{images,labels}/EXT_IXI_XX_0000.nii.gz
```

说明：外部集按**各自数据集自带** `roi_loc_labelsTr` 在原生空间做 `sitk.Extract` 裁剪（不做跨数据集重采样对齐；nnUNet 推理时再按计划重采样）。标签来源为 `<stem>_full_LPS_Mask.nii.gz`，二值化 `>0`。

## 4. 预处理与划分

```bash
export nnUNet_raw="$NNUNET_RAW"
export nnUNet_preprocessed="$NNUNET_PREPROCESSED"
export nnUNet_results="$NNUNET_RESULTS"

nnUNetv2_plan_and_preprocess -d 003 --verify_dataset_integrity
cp data/splits_final.json "$NNUNET_PREPROCESSED/Dataset003_TopCoWROI/splits_final.json"
```

- `data/splits_final.json` 为 fold0（100 训练 / 25 测试）固定划分；实测与 nnUNet v2 默认 `seed=12345` 5-fold 自动划分一致，复制是为了显式锁定。
- `data/plans.json` / `data/dataset.json` 与本次实测生成的配置一致（`NoNormalization`、3d_fullres patch `40x128x160`、spacing `(0.6, 0.296875, 0.296875)`、batch 4、`batch_dice=False`）。nnUNet 实际读取 `nnUNetPlans.json`。
- 外部集不参与训练，仅用于推理与评测。
