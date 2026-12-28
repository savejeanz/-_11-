# Willis 环血管分割四组模型（2×2）复现仓库

基于 nnU-Net v2 的 Willis 环（TopCoW ROI）血管分割，用严格 2×2 设计量化
**拓扑感知训练损失（soft-clDice 预热）** 与 **形态学后处理重建** 各自的贡献：

| 组 | 训练方案 | 后处理 |
|---|---|---|
| **A_基线** | nnU-Net 默认（Dice+CE） | 无 |
| **B_Warmup09** | Dice+CE + λ·soft-clDice（λ sigmoid 预热 0→0.9，epoch 100→300） | 无 |
| **C_基线+后处理** | 同 A | Willis_Shape_Final 形态重建 |
| **D_Warmup09+后处理** | 同 B | 同 C（同一管线作用于 Warmup09 预测） |

数据：TopCoW 2024 MRA ROI 裁剪 125 例（fold0：100 训练 / 25 内部测试）
+ 外部 Lausanne 20 例、IXI 20 例（65 例总体评测）。

## 目录结构

```
data/            数据下载与预处理脚本、dataset.json、plans.json(NoNormalization)、splits_final.json(划分锁定)、DATA.md
training/        自定义 trainer nnUNetTrainerSoftClDice.py + vendor_clDice 官方实现
weights/         A/B 两组 checkpoint_best 获取方式（见 weights/README.md，大文件不入 Git）
scripts/         run_inference.sh 推理入口（nnUNetv2_predict shim 在同目录）
postprocessing/  Willis_Shape_Final 形态重建复刻脚本（C/D 组来源）
evaluation/      Dice/β0/HD95 与双阈值 thin@0.8/1.0 clDice 逐例评测 + run_eval_all.sh 批量入口
analysis/        汇总表与 Word 报告生成、Bootstrap 95%CI 统计检验
visualization/   失败样本/关键对比图生成、A/B 预测差异体合并
results/         定稿结果：汇总 CSV、逐例 CSV、Word 报告、figures/ 关键图
run_repro.sh     一键复现：推理 → 后处理 → 评测 → 汇总 → 关键图
requirements.txt 精确版本依赖清单（pip freeze）
```

## 1. 环境安装

Python 3.12 + CUDA 11.8（开发环境 torch 2.2.2+cu118，单卡 11GB 显存即可）：

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

安装自定义 trainer（nnU-Net 通过递归搜索自动发现，训练与推理均需）：

```bash
SITE=$(python -c "import nnunetv2,os;print(os.path.dirname(nnunetv2.__file__))")/training/nnUNetTrainer/variants/loss
cp training/nnUNetTrainerSoftClDice.py $SITE/
cp training/vendor_clDice/soft_cldice.py training/vendor_clDice/soft_skeleton.py $SITE/
```

## 2. 数据下载与预处理

见 [data/DATA.md](data/DATA.md)（含三个数据集的下载地址与 ROI 裁剪规则）。要点：

```bash
# 数据集构建与预处理
python data/convert_topcow_to_nnunet.py --data-root <原始数据根目录> --code-root <输出根目录>
python data/make_roi_dataset.py --nnunet-raw $NNUNET_RAW --roi-dir <...>/roi_loc_labelsTr
nnUNetv2_plan_and_preprocess -d 003 --verify_dataset_integrity
cp data/plans.json $NNUNET_PREPROCESSED/Dataset003_TopCoWROI/plans.json   # NoNormalization
cp data/splits_final.json $NNUNET_PREPROCESSED/Dataset003_TopCoWROI/splits_final.json  # 划分锁定
```

环境变量（建议写入脚本或 activate 环境，一键复现同样依赖）：

```bash
export NNUNET_RAW=<nnUNet_raw 根目录>
export NNUNET_PREPROCESSED=<nnUNet_preprocessed 根目录>
export NNUNET_RESULTS=<权重目录>        # 外部集目录默认取 $NNUNET_RAW 同级 external_roi_official*
export PY=$(which python)               # 评测/汇总用解释器
```

## 3. 训练

```bash
# A 基线
nnUNetv2_train Dataset003 3d_fullres 0 -tr nnUNetTrainer --c
# B Warmup09（λ=0.9 sigmoid 预热：epoch≤100 为 0，100→300 升满）
nnUNetv2_train Dataset003 3d_fullres 0 -tr nnUNetTrainerSoftClDiceWarmup09 --c
```

模型选择：训练集 EMA pseudo Dice 判据取 `checkpoint_best`（A=epoch 43，B=epoch 335）。

## 4. 推理

权重放到 `NNUNET_RESULTS`（结构见 [weights/README.md](weights/README.md)）后：

```bash
bash scripts/run_inference.sh A TopCoW   # 内部测试集 25 例（自动从 splits fold0 val 提取）
bash scripts/run_inference.sh A LA       # 外部 Lausanne（EXT_LA_DIR 可覆盖默认目录）
bash scripts/run_inference.sh A IXI
# B 组同理：bash scripts/run_inference.sh B TopCoW ...
# 输出: predictions/<组>/<数据集>/
```

## 5. 后处理（C/D 组）

在 A/B 预测上运行 Willis_Shape_Final 形态重建管线（micro_oblique + grow）。
`bash run_repro.sh postproc` 自动完成 A 预测→C、B 预测→D 并归位到 `predictions/{C,D}`；
手动运行：

```bash
export SHAPE_PKG=<Willis_Shape_Final 交付包根目录>   # 含 code/ 与 data/case_manifest.json
export SHAPE_PRED=$PWD/predictions/A SHAPE_OUT=$PWD/postproc_out_C
python postprocessing/postproc_shape_w09.py
export SHAPE_PRED=$PWD/predictions/B SHAPE_OUT=$PWD/postproc_out_D
python postprocessing/postproc_shape_w09.py
```

- 管线为确定性算法，输入一致则输出逐位一致；支持 `SHAPE_SHARD`/`SHAPE_SHARD_N` 分片并行。
- 输出布局 `<SHAPE_OUT>/binary/{TopCoW,LA,IXI}`。

## 6. 评测

```bash
export PRED_ROOT=$PWD/predictions
export GT_TOPCOW=$NNUNET_RAW/Dataset003_TopCoWROI/labelsTr
export GT_LA=<...>/external_roi_official/labels
export GT_IXI=<...>/external_roi_official_ixi/labels
bash evaluation/run_eval_all.sh    # 输出 results/csv/{sec,thin,thin10}_{A,B,C,D}_{TopCoW,LA,IXI}.csv
```

统一口径（全量不剔除，双阈值细血管指标）：
- **Dice**：二值全图 Dice；
- **HD95**：预测/标签表面体素双向距离 95 百分位取最大（对称，mm）；
- **β0 误差**：预测与标签 26 邻域连通分量数之差（β0_pred − β0_gt），越接近 0 拓扑越真实；
- **thin@r clDice（r=0.8 与 1.0 mm）**：骨架点按物理毫米 EDT 半径 <r 保留（剔除主干），
  仅细骨架参与 tprec/tsens；标签无细骨架的例置空不计入统计
  （0.8mm 下 TopCoW_017 无细骨架，有效 n=64；1.0mm 下 n=65 全量有效，无其他剔除）；
- **dice_thin@r**：细血管区域 Dice，分子分母均限定在标签细血管区域内（EDT<r mm），
  避免全图稀释。

## 7. 一键复现与汇总报告

```bash
bash run_repro.sh all        # 推理(A/B) → 后处理(C/D) → 双阈值评测 → 汇总表+Word报告+Bootstrap CI → 关键图
# 也可分步: bash run_repro.sh inference / postproc / eval / figures
```

| 命令 | 复现产物 |
|---|---|
| `run_repro.sh inference` | `predictions/{A,B}/{TopCoW,LA,IXI}`（65 例 × 2 组） |
| `run_repro.sh postproc` | `predictions/{C,D}/{TopCoW,LA,IXI}` |
| `run_repro.sh eval` | `results/csv/` 逐例表 + `results/four_groups_final_summary.csv`（README 表）+ `四组模型_训练与评测报告.docx` + `results/bootstrap_four_groups_ci.csv` |
| `run_repro.sh figures` | `results/figures/case_*_{D_thin_best_gain,D_thin_worst_loss,hardest_dice}.png` |

## 8. 可视化

```bash
export NNUNET_RAW=<nnUNet_raw 根目录> SHAPE_PKG=<Willis_Shape_Final 根目录>
python visualization/make_failure_figures.py   # 关键病例差异图 → results/figures/
python visualization/merge_AB_predictions.py   # A/B 预测合并差异体（仅A=1 仅B=2 重叠=3），目录按需改 PAIRS
```

## 9. 定稿结果（mean±std，完整表见 four_groups_final_summary.csv）

核心指标 = Dice、thin@0.8 clDice、thin@0.8 Dice（细血管区域）、HD95 (mm)、β0 误差；
逐数据集完整口径如下（thin@0.8 有效例数：TopCoW 24、LA 20、IXI 20、总 64，其余 n=65 全量）：

| 数据集 | 组 | Dice | thin@0.8 clDice | thin@0.8 Dice | HD95 (mm) | β0 误差 |
|---|---|---|---|---|---|---|
| TopCoW(25) | A_基线 | 0.9593±0.0249 | 0.7407±0.2328 | 0.9602±0.0511 | 0.3970±0.5217 | 0.4000±0.8660 |
| | B_Warmup09 | 0.9623±0.0214 | 0.7811±0.1890 | 0.9736±0.0400 | 0.3962±0.5427 | 0.5600±1.1210 |
| | C_基线+后处理 | 0.9592±0.0248 | 0.7431±0.2314 | 0.9603±0.0511 | 0.3970±0.5217 | 0.2800±0.6782 |
| | D_Warmup09+后处理 | 0.9623±0.0213 | 0.7912±0.1885 | 0.9738±0.0401 | 0.3962±0.5427 | 0.2000±0.5000 |
| LA(20) | A_基线 | 0.9586±0.0151 | 0.8476±0.1513 | 0.9624±0.0328 | 0.4190±0.0629 | 0.8000±0.6959 |
| | B_Warmup09 | 0.9559±0.0199 | 0.8732±0.1361 | 0.9815±0.0157 | 0.4190±0.0629 | 0.8000±1.1517 |
| | C_基线+后处理 | 0.9589±0.0150 | 0.8678±0.1466 | 0.9629±0.0327 | 0.4190±0.0629 | 0.4500±0.6048 |
| | D_Warmup09+后处理 | 0.9558±0.0198 | 0.8688±0.1591 | 0.9816±0.0157 | 0.4190±0.0629 | 0.4500±0.6863 |
| IXI(20) | A_基线 | 0.9579±0.0110 | 0.6337±0.3128 | 0.9750±0.0161 | 0.4935±0.1105 | 1.1000±1.0208 |
| | B_Warmup09 | 0.9491±0.0174 | 0.6620±0.3030 | 0.9834±0.0145 | 0.4785±0.0434 | 1.7000±1.5927 |
| | C_基线+后处理 | 0.9579±0.0113 | 0.6832±0.2946 | 0.9757±0.0155 | 0.4922±0.1048 | 0.5000±0.6882 |
| | D_Warmup09+后处理 | 0.9486±0.0178 | 0.6392±0.2988 | 0.9836±0.0145 | 0.4785±0.0434 | 0.8000±1.0052 |
| 总(65) | A_基线 | 0.9586±0.0183 | 0.7407±0.2519 | 0.9654±0.0376 | 0.4334±0.3295 | 0.7385±0.9062 |
| | B_Warmup09 | 0.9563±0.0203 | **0.7727±0.2312** | **0.9790±0.0275** | 0.4285±0.3367 | 0.9846±1.3635 |
| | C_基线+后处理 | 0.9587±0.0183 | 0.7633±0.2405 | 0.9658±0.0376 | 0.4331±0.3289 | 0.4000±0.6567 |
| | D_Warmup09+后处理 | 0.9561±0.0204 | 0.7680±0.2372 | 0.9792±0.0275 | 0.4285±0.3367 | 0.4615±0.7721 |

thin@1.0 clDice（n=65 全量有效）作为补充口径保存于 `results/csv/thin10_*.csv`
与汇总表 `cldice_thin10_mean_std` 列。

主要结论：
- **训练方案是细血管质量的主要有效因素**：B 组相对 A 组 thin@0.8 clDice
  0.7407→0.7727（Wilcoxon p=0.009），dice_thin@0.8 0.9654→0.9790（p=8.3e-10，57/65 例提升）；
  全局 Dice/HD95/β0 基本持平。
- **后处理无可靠外部增益**：C vs A、D vs B 的细血管 clDice 总体持平或略降；
  体素级验证显示形态重建对外部集几乎零改动（管线阈值在 TopCoW 内部集标定，跨集几乎不触发）。
- **批次纪律**：早期版本曾报告 D 组 thin@0.8=0.8157 的大幅后处理增益，经溯源确认系
  LA/IXI 后处理输入被误用为另一模型预测批次的混批次假象，已废弃；
  本表所有四组输入同源（A/B 同一批次推理 → C/D 同一管线后处理）。
- 最终推荐：**B_Warmup09（不加后处理）**。

关键图（`results/figures/`，由第 8 节脚本自动生成）：
- `case_*_D_thin_best_gain.png`：D 相对 A 细血管 clDice 提升最大样本；
- `case_*_D_thin_worst_loss.png`：D 相对 A 退步最大样本（后处理局限）；
- `case_*_hardest_dice.png`：全体 Dice 最低的最难样本。

## 数据出处

- TopCoW 2024 数据发布：DOI 10.5281/zenodo.15692630
- Lausanne TOF-MRA：DOI 10.1007/s12021-022-09597-0
- IXI：brain-development.org
- soft-clDice 官方实现：training/vendor_clDice/（Shit et al., CVPR 2021）
