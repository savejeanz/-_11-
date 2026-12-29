#!/bin/bash
# 四组一键复现：A/B 推理 → C/D 后处理 → 双阈值评测 → Bootstrap 95% CI
# 用法: bash run_repro.sh [inference|postproc|eval|figures|all]
#
# 运行前需设置的环境变量（见 README「复现步骤」）:
#   NNUNET_RAW            nnUNet_raw 根目录（含 Dataset003_TopCoWROI/imagesTr）
#   NNUNET_PREPROCESSED   nnUNet_preprocessed 根目录（Dataset003 已 plan+preprocess）
#   NNUNET_RESULTS        权重目录（结构见 weights/README.md）
#   EXT_LA_DIR / EXT_IXI_DIR        外部集 ROI 影像目录（可选，默认取 NNUNET_RAW 同级官方目录）
#   GT_TOPCOW / GT_LA / GT_IXI      评测标签目录（可选，默认同上约定）
#   PY                    python 解释器（默认 python3，需装好 requirements.txt）
#   SHAPE_PKG             Willis_Shape_Final 包根目录（postproc 需要；默认使用仓库内 Willis_Shape_Final/）
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

CMD=${1:-all}
NNUNET_RAW=${NNUNET_RAW:?需设置 NNUNET_RAW(含 Dataset003_TopCoWROI/imagesTr)}
NNUNET_PREPROCESSED=${NNUNET_PREPROCESSED:-}
NNUNET_RESULTS=${NNUNET_RESULTS:-$ROOT/weights}
if [[ "$CMD" == "inference" || "$CMD" == "all" ]]; then
  [ -n "$NNUNET_PREPROCESSED" ] || { echo "inference/all 需设置 NNUNET_PREPROCESSED"; exit 1; }
  [ -d "$NNUNET_RESULTS/Dataset003_TopCoWROI" ] || { echo "NNUNET_RESULTS 下缺少 Dataset003_TopCoWROI 权重（见 weights/README.md）"; exit 1; }
fi
PY=${PY:-${NNUNET_PYTHON:-python3}}
export NNUNET_PYTHON="$PY"
EXT_LA_DIR=${EXT_LA_DIR:-$NNUNET_RAW/../external_roi_official/images}
EXT_IXI_DIR=${EXT_IXI_DIR:-$NNUNET_RAW/../external_roi_official_ixi/images}
export GT_TOPCOW=${GT_TOPCOW:-$NNUNET_RAW/Dataset003_TopCoWROI/labelsTr}
export GT_LA=${GT_LA:-$NNUNET_RAW/../external_roi_official/labels}
export GT_IXI=${GT_IXI:-$NNUNET_RAW/../external_roi_official_ixi/labels}
export SHAPE_PKG=${SHAPE_PKG:-$ROOT/Willis_Shape_Final}
export NNUNET_RESULTS NNUNET_RAW NNUNET_PREPROCESSED EXT_LA_DIR EXT_IXI_DIR PY
export nnUNet_results="$NNUNET_RESULTS" nnUNet_raw="$NNUNET_RAW" nnUNet_preprocessed="$NNUNET_PREPROCESSED"
export PATH=$ROOT/scripts:$PATH
# GPU: 1080 Ti 级 11GB 显存（batch/patch 配置仅 11GB 卡可跑）
export CUDA_DEVICE_ORDER=${CUDA_DEVICE_ORDER:-PCI_BUS_ID}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

do_inference() {
  for G in A B; do
    for S in TopCoW LA IXI; do
      echo "=== 推理 $G/$S ==="
      bash $ROOT/scripts/run_inference.sh $G $S
    done
  done
}

do_postproc() {
  # A 预测 → C 组；B 预测 → D 组（同一 Willis_Shape_Final 形态重建管线）
  [ -n "${SHAPE_PKG:-}" ] || { echo "do_postproc 需设置 SHAPE_PKG"; return 1; }
  unset SHAPE_SHARD SHAPE_SHARD_N
  rm -rf $ROOT/postproc_out_C $ROOT/postproc_out_D
  export SHAPE_PRED=$ROOT/predictions/A SHAPE_OUT=$ROOT/postproc_out_C
  $PY $ROOT/postprocessing/postproc_shape_w09.py
  export SHAPE_PRED=$ROOT/predictions/B SHAPE_OUT=$ROOT/postproc_out_D
  $PY $ROOT/postprocessing/postproc_shape_w09.py
  # 产物归位: postproc_out_X/binary/{ds} -> predictions/{C,D}/{ds}
  for G in C D; do
    O=$ROOT/postproc_out_$G
    rm -rf $ROOT/predictions/$G
    cp -r $O/binary $ROOT/predictions/$G
  done
}

do_eval() {
  unset CUDA_VISIBLE_DEVICES  # 评测纯 CPU
  export PRED_ROOT=$ROOT/predictions
  bash $ROOT/evaluation/run_eval_all.sh
  # Bootstrap 95% CI（基于 results/csv 逐例指标）
  $PY $ROOT/analysis/bootstrap_four_groups_ci.py
}

do_figures() {
  $PY $ROOT/visualization/make_failure_figures.py
}

case ${1:-all} in
  inference) do_inference ;;
  postproc)  do_postproc ;;
  eval)      do_eval ;;
  figures)   do_figures ;;
  all)       do_inference && do_postproc && do_eval && do_figures ;;
esac
