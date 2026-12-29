# 模型权重

本目录已包含复现 A/B 两组所需的权重（每组约 234 MiB / 245.8 MB），可直接用于推理与复现 `results/` 数值。

```text
weights/
└── Dataset003_TopCoWROI/
    ├── nnUNetTrainer__nnUNetPlans__3d_fullres/                    # A_基线
    │   ├── dataset.json
    │   ├── dataset_fingerprint.json
    │   ├── plans.json
    │   └── fold_0/
    │       └── checkpoint_best_A_baseline.pth      # A 组权重
    └── nnUNetTrainerSoftClDiceWarmup09__nnUNetPlans__3d_fullres/  # B_Warmup09
        ├── dataset.json
        ├── dataset_fingerprint.json
        ├── plans.json
        └── fold_0/
            └── checkpoint_best_B_warmup09.pth      # B 组权重
```

使用方式：

```bash
export NNUNET_RESULTS=/path/to/willis_repro_repo/weights
export nnUNet_results="$NNUNET_RESULTS"
```

说明（与实测一致）：
- A（`checkpoint_best_A_baseline.pth`）：`current_epoch=43`（EMA best 对应日志 0-indexed epoch 42）；B（`checkpoint_best_B_warmup09.pth`）：`current_epoch=335`（对应日志 epoch 334）。
- 不要把该发布权重目录当作继续训练输出目录并执行 `nnUNetv2_train --c`：nnUNet 会按 `checkpoint_final -> checkpoint_latest -> checkpoint_best` 续训到 1000 epoch，并可能写入/覆盖 checkpoint。重训请使用独立的 `NNUNET_RESULTS` 输出目录。
