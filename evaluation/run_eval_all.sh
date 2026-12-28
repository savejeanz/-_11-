#!/bin/bash
# 四组批量评测（统一口径，全量不剔除）:
#   Dice/β0/HD95      eval_secondary_metrics.py
#   thin@0.8mm        eval_roi_metrics.py --thin_radius 0.8 --no_roi  -> thin_{G}_{S}.csv
#   thin@1.0mm        eval_roi_metrics.py --thin_radius 1.0 --no_roi  -> thin10_{G}_{S}.csv
# 细血管 clDice/区域 Dice 逐例输出；标签无细血管骨架的例自动置空
#（0.8mm 下 TopCoW_017 无细骨架，有效 n=64；1.0mm 下 n=65 全量有效）
# 用法: bash evaluation/run_eval_all.sh
# 预测目录约定: $PRED_ROOT/{A,B,C,D}/{TopCoW,LA,IXI}  (A/B 来自推理, C/D 来自后处理)
# 输出: results/csv/{sec,thin,thin10}_{group}_{set}.csv
#
# 可用环境变量覆盖默认路径:
#   PRED_ROOT   预测根目录(默认 ./predictions)
#   GT_TOPCOW   内部标签目录    GT_LA   Lausanne 标签目录    GT_IXI   IXI 标签目录
#   PY          python 解释器(默认当前 python)
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY=${PY:-python3}
PRED_ROOT=${PRED_ROOT:-$ROOT/predictions}
GT_TOPCOW=${GT_TOPCOW:?需设置 GT_TOPCOW(Dataset003 imagesTr 旁 labelsTr)}
GT_LA=${GT_LA:?需设置 GT_LA}
GT_IXI=${GT_IXI:?需设置 GT_IXI}
OUT_DIR=$ROOT/results/csv
mkdir -p "$OUT_DIR"

run_eval() { # $1=组 $2=数据集 $3=预测目录 $4=标签目录
  local G=$1 SET=$2 PRED=$3 GT=$4
  [ -d "$PRED" ] || { echo "[跳过] $G/$SET 无预测目录: $PRED"; return 0; }
  $PY "$ROOT/evaluation/eval_secondary_metrics.py" --pred_dir "$PRED" --label_dir "$GT" \
      --output "$OUT_DIR/sec_${G}_${SET}.csv" >/dev/null 2>&1 \
      && echo "OK   sec_${G}_${SET}" || echo "FAIL sec_${G}_${SET}"
  # --no_roi: Dataset003 整图即 ROI（TopCoW 官方 ROI 裁剪）；双阈值 0.8/1.0mm
  $PY "$ROOT/evaluation/eval_roi_metrics.py" --pred_dir "$PRED" --label_dir "$GT" \
      --roi_dir x --no_roi --thin_radius 0.8 \
      --output "$OUT_DIR/thin_${G}_${SET}.csv" >/dev/null 2>&1 \
      && echo "OK   thin_${G}_${SET}" || echo "FAIL thin_${G}_${SET}"
  $PY "$ROOT/evaluation/eval_roi_metrics.py" --pred_dir "$PRED" --label_dir "$GT" \
      --roi_dir x --no_roi --thin_radius 1.0 \
      --output "$OUT_DIR/thin10_${G}_${SET}.csv" >/dev/null 2>&1 \
      && echo "OK   thin10_${G}_${SET}" || echo "FAIL thin10_${G}_${SET}"
}

for SET in TopCoW LA IXI; do
  case $SET in
    TopCoW) GT=$GT_TOPCOW ;;
    LA)     GT=$GT_LA ;;
    IXI)    GT=$GT_IXI ;;
  esac
  for G in A B C D; do
    run_eval $G $SET "$PRED_ROOT/$G/$SET" "$GT"
  done
done
echo "全部评测完成, CSV 在 $OUT_DIR"
