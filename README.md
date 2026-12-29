# Willis 环血管分割四组模型（2×2）复现仓库

基于 nnU-Net v2 的 Willis 环（TopCoW ROI）血管分割，用 2×2 设计评估
**拓扑感知训练损失（soft-clDice 预热）** 与 **形态学后处理重建** 的效果：

| 组 | 训练方案 | 后处理 |
|---|---|---|
| **A_基线** | nnU-Net 默认（Dice+CE） | 无 |
| **B_Warmup09** | Dice+CE + λ·soft-clDice（λ sigmoid 预热 0→0.9，epoch 100→300） | 无 |
| **C_基线+后处理** | 同 A | Willis_Shape_Final 形态重建 |
| **D_Warmup09+后处理** | 同 B | 同 C（同一管线作用于 Warmup09 预测） |

数据：TopCoW 2024 MRA ROI 裁剪 125 例（fold0：100 训练 / 25 内部测试）+ 外部 Lausanne 20 例、IXI 20 例（共 65 例评测）。


## 0. 获取代码与模型权重

本项目的 A/B 两组预训练权重通过 GitHub Releases 的 Assets 提供（每份约 234 MiB）。推荐使用 Release 下载方式，无需安装 Git LFS；C/D 组由 A/B 预测通过后处理生成，无需额外权重。

### 0.1 获取代码

在 Bash（Linux/macOS 或 Windows Git Bash）中执行以下命令。跳过 LFS 自动下载，以免重复下载权重：

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --single-branch -b willis-repro https://github.com/savejeanz/clinical_practice_repo.git
cd clinical_practice_repo
```

也可选择与代码版本对应的 [Release](https://github.com/savejeanz/clinical_practice_repo/releases)，下载其 Source code (zip) 并解压。确保下载的是最终交付版，而不是默认分支的旧版本。

### 0.2 下载并放置 A/B 权重

打开 [最新 Release](https://github.com/savejeanz/clinical_practice_repo/releases/latest)，确认其 Tag 对应最终交付代码版本，在 **Assets** 中分别下载以下两个文件（不要将 Source code 压缩包或 LFS 指针当作权重）：

- `checkpoint_best_A_baseline.pth`
- `checkpoint_best_B_warmup09.pth`

将下载的实际权重文件分别放到以下位置，若已有同名 LFS 指针文件则用实际 `.pth` 文件覆盖；原有配套 JSON 文件保持不变：

```text
weights/
└── Dataset003_TopCoWROI/
    ├── nnUNetTrainer__nnUNetPlans__3d_fullres/
    │   └── fold_0/
    │       └── checkpoint_best_A_baseline.pth
    └── nnUNetTrainerSoftClDiceWarmup09__nnUNetPlans__3d_fullres/
        └── fold_0/
            └── checkpoint_best_B_warmup09.pth
```

也可在仓库根目录通过命令行从最新 Release 直接下载：

```bash
A_DIR=weights/Dataset003_TopCoWROI/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0
B_DIR=weights/Dataset003_TopCoWROI/nnUNetTrainerSoftClDiceWarmup09__nnUNetPlans__3d_fullres/fold_0
mkdir -p "$A_DIR" "$B_DIR"
curl --fail --location --retry 3 "https://github.com/savejeanz/clinical_practice_repo/releases/latest/download/checkpoint_best_A_baseline.pth" -o "$A_DIR/checkpoint_best_A_baseline.pth"
curl --fail --location --retry 3 "https://github.com/savejeanz/clinical_practice_repo/releases/latest/download/checkpoint_best_B_warmup09.pth" -o "$B_DIR/checkpoint_best_B_warmup09.pth"
```

### 0.3 权重完整性检查

确认 A/B 文件分别为 245770630 字节、245876118 字节（约 234 MiB），而非仅百余字节的 LFS 指针文件。可使用以下命令检查 SHA-256（在仓库根目录执行）：

```bash
sha256sum weights/Dataset003_TopCoWROI/nnUNetTrainer__nnUNetPlans__3d_fullres/fold_0/checkpoint_best_A_baseline.pth
sha256sum weights/Dataset003_TopCoWROI/nnUNetTrainerSoftClDiceWarmup09__nnUNetPlans__3d_fullres/fold_0/checkpoint_best_B_warmup09.pth
```

| 权重 | SHA-256 |
|---|---|
| A_基线 | `2c2e85ae9e4260c75c8c1727b66d6ef0eccfca7f43fe01a46c54df24aa0707ed` |
| B_Warmup09 | `76cebd274a346e271067d70e6b2fe544d430bbfc1d5c84f40278eac10a07d923` |

完成后，按第 1 节安装环境、第 2 节准备数据，并在仓库根目录将 `NNUNET_RESULTS` 和 `nnUNet_results` 配置为 `$PWD/weights`，即可执行推理。原始数据集仍需根据第 2 节单独下载。

> 本分支同时保留 Git LFS 权重作为备用获取方式（已安装 Git LFS 时可执行 `git lfs pull`）。采用 Release 下载方式时无需再执行该命令。

## 目录结构

```text
data/            数据构建与 ROI 裁剪脚本、dataset.json、plans.json、splits_final.json、DATA.md
training/        自定义 trainer（nnUNetTrainerSoftClDice.py）与 vendor_clDice 官方实现
weights/         A/B 两组权重（checkpoint_best_A_baseline / checkpoint_best_B_warmup09）及配套 json
scripts/         run_inference.sh 推理入口（nnUNetv2_predict shim）
postprocessing/  Willis_Shape_Final 形态重建复刻脚本（生成 C/D）
Willis_Shape_Final/  后处理依赖包最小子集（code + case_manifest + mra_roi）
evaluation/      Dice/β0/HD95 与 thin@0.8/1.0 指标评测脚本
analysis/        Bootstrap 95%CI 统计脚本
visualization/   关键病例图与 A/B 预测差异体合并脚本
results/         参考结果 CSV（与本仓库脚本输出格式一致）
run_repro.sh     一键入口：inference / postproc / eval / figures / all
requirements.txt 依赖清单（参考）
```

## 1. 环境准备

- Python 3.12
- CUDA 11.8（推理实测可在 11GB GPU 上运行；请按机器设置 `CUDA_VISIBLE_DEVICES`）
- nnU-Net v2（`nnunetv2==2.3.1`）

推荐安装方式：

```bash
python -m venv .venv
source .venv/bin/activate

pip install torch==2.2.2+cu118 torchvision==0.17.2+cu118 --index-url https://download.pytorch.org/whl/cu118
pip install nnunetv2==2.3.1 SimpleITK==2.5.7 nibabel==5.4.2 scipy numpy pandas matplotlib scikit-image
```

> `requirements.txt` 为开发环境导出的参考清单；若直接使用，请注意其中 `torch==2.2.2+cu118` 需配合 PyTorch cu118 包源安装。

安装自定义 trainer（训练与 B 组推理均需要）：

```bash
SITE=$(python -c "import nnunetv2,os;print(os.path.dirname(nnunetv2.__file__))")/training/nnUNetTrainer/variants/loss
mkdir -p "$SITE"
cp training/nnUNetTrainerSoftClDice.py "$SITE/"
cp training/vendor_clDice/soft_cldice.py training/vendor_clDice/soft_skeleton.py "$SITE/"
```

## 2. 数据准备

> **不要把原始数据下载到本仓库的 `data/` 目录。** `data/` 仅存放脚本和配置（`splits_final.json` 等）。请将原始数据下载/解压到仓库外的独立目录 `$RAW_DATA_ROOT`，并将脚本生成产物放到仓库外的工作目录 `$CODE_ROOT`；详见 [`data/README.md`](data/README.md)。

原始数据下载地址（所有数据集均在此下载）：https://zenodo.org/records/15692630

原始数据根目录记为 `$RAW_DATA_ROOT`，目录结构应为：

```text
$RAW_DATA_ROOT/
  TopCoW2024_Data_Release/
    imagesTr/
    cow_seg_labelsTr/
    roi_loc_labelsTr/
  MRA_Lausanne/
    imagesTr/
    cow_seg_labelsTr/
    roi_loc_labelsTr/
  MRA_IXI_HH/
    imagesTr/
    cow_seg_labelsTr/
    roi_loc_labelsTr/
```

设置路径（`nnUNet v2` 读取小写变量，建议同时导出大小写）：

```bash
export RAW_DATA_ROOT=/path/to/raw_data_root
export CODE_ROOT=/path/to/workdir          # 用于存放 nnUNet_raw / nnUNet_preprocessed / external ROI
export NNUNET_RAW=$CODE_ROOT/nnUNet_raw
export NNUNET_PREPROCESSED=$CODE_ROOT/nnUNet_preprocessed
export NNUNET_RESULTS=$PWD/weights

export nnUNet_raw="$NNUNET_RAW"
export nnUNet_preprocessed="$NNUNET_PREPROCESSED"
export nnUNet_results="$NNUNET_RESULTS"
```

构建数据集：

```bash
# 1) TopCoW -> nnU-Net 原始数据
python data/convert_topcow_to_nnunet.py --data-root "$RAW_DATA_ROOT" --code-root "$CODE_ROOT"

# 2) TopCoW ROI 裁剪（Dataset001 -> Dataset003）
python data/make_roi_dataset.py \
  --nnunet-raw "$NNUNET_RAW" \
  --roi-dir "$RAW_DATA_ROOT/TopCoW2024_Data_Release/roi_loc_labelsTr"

# 3) 外部集 ROI（输出到 $NNUNET_RAW/../external_roi_official*，即 $CODE_ROOT 下）
python data/build_external_roi.py --data-root "$RAW_DATA_ROOT" --out-root "$CODE_ROOT"

# 4) nnU-Net 预处理
nnUNetv2_plan_and_preprocess -d 003 --verify_dataset_integrity

# 5) 锁定 fold0 划分（100 训练 / 25 测试）
cp data/splits_final.json "$NNUNET_PREPROCESSED/Dataset003_TopCoWROI/splits_final.json"
```

说明：
- TopCoW MR 标签会按 `>0 -> 1` 二值化；脚本已兼容 MR 标签中出现的 `13`（3rd-A2）。
- 外部集按各自 `roi_loc_labelsTr` 在原生空间裁剪，输出命名为 `EXT_LA_XX_0000.nii.gz` / `EXT_IXI_XX_0000.nii.gz`，供 `run_inference.sh` 默认读取。
- `data/splits_final.json` 为固定 fold0 划分；复制后可确保与仓库结果一致。

## 3. 推理（A/B）

```bash
export PY=$(which python)
export NNUNET_PYTHON=$PY
export PATH="$PWD/scripts:$PATH"

# 按机器实际 GPU 调整
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

bash scripts/run_inference.sh A TopCoW
bash scripts/run_inference.sh A LA
bash scripts/run_inference.sh A IXI

bash scripts/run_inference.sh B TopCoW
bash scripts/run_inference.sh B LA
bash scripts/run_inference.sh B IXI
```

或一键执行推理：

```bash
bash run_repro.sh inference
```

输出目录：

```text
predictions/A/{TopCoW,LA,IXI}/
predictions/B/{TopCoW,LA,IXI}/
```

## 4. 后处理（C/D）

C/D 由 A/B 预测经同一套 Willis_Shape_Final 形态重建流程得到。仓库已包含最小可运行的 `Willis_Shape_Final/`，默认可直接使用；如需也可通过 `SHAPE_PKG` 指定外部包。

```bash
export SHAPE_PKG="$PWD/Willis_Shape_Final"   # 可省略，run_repro.sh 默认即此路径
bash run_repro.sh postproc
```

输出目录：

```text
predictions/C/{TopCoW,LA,IXI}/
predictions/D/{TopCoW,LA,IXI}/
```

## 5. 评测与汇总

```bash
export PRED_ROOT=$PWD/predictions
export GT_TOPCOW=$NNUNET_RAW/Dataset003_TopCoWROI/labelsTr
export GT_LA=$NNUNET_RAW/../external_roi_official/labels
export GT_IXI=$NNUNET_RAW/../external_roi_official_ixi/labels
export PY=$(which python)

bash run_repro.sh eval
```

主要输出：

```text
results/csv/                              # 逐例指标 CSV（sec/thin/thin10）
results/bootstrap_four_groups_ci.csv      # Bootstrap 95%CI（由 eval 生成）
results/bootstrap_four_groups_cases.csv   # Bootstrap 逐例明细（由 eval 生成）
```

仓库中同时提供参考汇总文件（与 `results/csv/` 对应）：

```text
results/four_groups_final_summary.csv     # 汇总表（参考）
results/four_groups_final_percase.csv     # 逐例长表（参考，figures 默认读取）
```

## 6. 关键病例图（可选）

```bash
bash run_repro.sh figures
```

输出：`results/figures/case_*.png`。

## 7. 一键复现

在完成环境、数据与权重配置后（仓库已内置 `Willis_Shape_Final/`，`SHAPE_PKG` 可不设）：

```bash
export NNUNET_RAW=/path/to/workdir/nnUNet_raw
export NNUNET_PREPROCESSED=/path/to/workdir/nnUNet_preprocessed
export NNUNET_RESULTS=$PWD/weights
export nnUNet_raw="$NNUNET_RAW"
export nnUNet_preprocessed="$NNUNET_PREPROCESSED"
export nnUNet_results="$NNUNET_RESULTS"
export SHAPE_PKG="$PWD/Willis_Shape_Final"   # 可省略
export PY=$(which python)
export NNUNET_PYTHON=$PY

bash run_repro.sh all
```

## 8. 参考结果

下表为仓库 `results/four_groups_final_summary.csv` 对应的汇总结果（mean±std）：

| 数据集 | 组 | Dice | thin@0.8 clDice | thin@0.8 Dice | HD95 (mm) | β0 误差 |
|---|---|---:|---:|---:|---:|---:|
| TopCoW(25) | A_基线 | 0.9593±0.0249 | 0.7407±0.2328 | 0.9602±0.0511 | 0.4605±0.7445 | 0.4000±0.8660 |
|  | B_Warmup09 | 0.9623±0.0214 | 0.7811±0.1890 | 0.9736±0.0400 | 0.4542±0.7814 | 0.5600±1.1210 |
|  | C_基线+后处理 | 0.9592±0.0248 | 0.7431±0.2314 | 0.9603±0.0511 | 0.4605±0.7445 | 0.2800±0.6782 |
|  | D_Warmup09+后处理 | 0.9623±0.0213 | 0.7912±0.1885 | 0.9738±0.0401 | 0.4542±0.7814 | 0.2000±0.5000 |
| LA(20) | A_基线 | 0.9586±0.0151 | 0.8476±0.1513 | 0.9624±0.0328 | 0.4270±0.0691 | 0.8000±0.6959 |
|  | B_Warmup09 | 0.9559±0.0199 | 0.8732±0.1361 | 0.9815±0.0157 | 0.4189±0.0629 | 0.8000±1.1517 |
|  | C_基线+后处理 | 0.9589±0.0150 | 0.8678±0.1466 | 0.9629±0.0327 | 0.4270±0.0691 | 0.4500±0.6048 |
|  | D_Warmup09+后处理 | 0.9558±0.0198 | 0.8688±0.1591 | 0.9816±0.0157 | 0.4189±0.0629 | 0.4500±0.6863 |
| IXI(20) | A_基线 | 0.9579±0.0110 | 0.6337±0.3128 | 0.9750±0.0161 | 0.4922±0.1048 | 1.1000±1.0208 |
|  | B_Warmup09 | 0.9491±0.0174 | 0.6620±0.3030 | 0.9834±0.0145 | 0.4950±0.0839 | 1.7000±1.5927 |
|  | C_基线+后处理 | 0.9579±0.0113 | 0.6832±0.2946 | 0.9757±0.0155 | 0.4922±0.1048 | 0.5000±0.6882 |
|  | D_Warmup09+后处理 | 0.9486±0.0178 | 0.6392±0.2988 | 0.9836±0.0145 | 0.4950±0.0839 | 0.8000±1.0052 |
| **总(65)** | **A_基线** | 0.9586±0.0183 | 0.7407±0.2519 | 0.9654±0.0376 | 0.4600±0.4617 | 0.7385±0.9062 |
|  | **B_Warmup09** | 0.9563±0.0203 | **0.7727±0.2312** | **0.9790±0.0275** | 0.4559±0.4828 | 0.9846±1.3635 |
|  | **C_基线+后处理** | 0.9587±0.0183 | 0.7633±0.2405 | 0.9658±0.0376 | 0.4600±0.4617 | 0.4000±0.6567 |
|  | **D_Warmup09+后处理** | 0.9561±0.0204 | 0.7680±0.2372 | 0.9792±0.0275 | 0.4559±0.4828 | 0.4615±0.7721 |

说明：
- 指标为二值 Dice、thin@0.8 clDice、thin@0.8 Dice（细血管区域）、HD95（mm）、β0 误差。
- thin@0.8 clDice 有效样本数：TopCoW 24、LA 20、IXI 20、总 64（`TOPCOW_152` 无细骨架，clDice 置空；其余指标 n=65）。

## 9. 训练（可选）

如需从头训练，请使用独立的 `NNUNET_RESULTS` 输出目录，不要在 `weights/` 发布目录内续训：

```bash
export NNUNET_RESULTS=/path/to/train_output
export nnUNet_results="$NNUNET_RESULTS"

nnUNetv2_train 003 3d_fullres 0 -tr nnUNetTrainer                  # A
nnUNetv2_train 003 3d_fullres 0 -tr nnUNetTrainerSoftClDiceWarmup09  # B
```

注意：
- 数据集 ID 请使用 `003` 或 `Dataset003_TopCoWROI`，不要使用 `Dataset003`。
- `--c` 会按 `checkpoint_final -> checkpoint_latest -> checkpoint_best` 继续训练；发布目录中的权重文件已按组重命名，请勿在该目录内续训。
- 训练与 B 组推理都依赖已安装到 nnUNet 的自定义 trainer（见第 1 节）。

## 数据出处

- 数据下载（TopCoW / Lausanne / IXI）：https://zenodo.org/records/15692630
- soft-clDice：`training/vendor_clDice/`（Shit et al., CVPR 2021）
