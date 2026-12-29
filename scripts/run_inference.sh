#!/bin/bash
# 四组模型 A/B 推理：nnUNetv2_predict 封装
# 用法: bash scripts/run_inference.sh <A|B> <TopCoW|LA|IXI>
#   A = 基线 (nnUNetTrainer)          B = Warmup09 (nnUNetTrainerSoftClDiceWarmup09)
#   TopCoW = 内部测试集25例(从 data/splits_final.json fold0 val 提取)
#   LA/IXI = 外部集 (EXT_LA_DIR / EXT_IXI_DIR 指向 ROI 对齐 nii 目录, 见 data/DATA.md)
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

GROUP=${1:?用法: run_inference.sh <A|B> <TopCoW|LA|IXI>}
SET=${2:?用法: run_inference.sh <A|B> <TopCoW|LA|IXI>}

PY=${PY:-${NNUNET_PYTHON:-python3}}
NNUNET_RESULTS=${NNUNET_RESULTS:-$ROOT/weights}
NNUNET_RAW=${NNUNET_RAW:?需设置 NNUNET_RAW(含 Dataset003_TopCoWROI/imagesTr)}
NNUNET_PREPROCESSED=${NNUNET_PREPROCESSED:-}
PRED_ROOT=${PRED_ROOT:-$ROOT/predictions}
EXT_LA_DIR=${EXT_LA_DIR:-$NNUNET_RAW/../external_roi_official/images}
EXT_IXI_DIR=${EXT_IXI_DIR:-$NNUNET_RAW/../external_roi_official_ixi/images}
export NNUNET_RESULTS NNUNET_RAW NNUNET_PREPROCESSED
export nnUNet_results="$NNUNET_RESULTS" nnUNet_raw="$NNUNET_RAW" nnUNet_preprocessed="$NNUNET_PREPROCESSED"

case $GROUP in
  A) TRAINER=nnUNetTrainer; CHK=checkpoint_best_A_baseline.pth ;;
  B) TRAINER=nnUNetTrainerSoftClDiceWarmup09; CHK=checkpoint_best_B_warmup09.pth ;;
  *) echo "GROUP 必须是 A 或 B"; exit 1 ;;
esac
OUT=$PRED_ROOT/$GROUP/$SET
mkdir -p "$OUT"

if [ "$SET" = TopCoW ]; then
  # 从 splits fold0 val 提取 25 例内部测试集影像（符号链接到临时目录）
  TMP_IN=$PRED_ROOT/.input_${GROUP}_TopCoW
  rm -rf "$TMP_IN"; mkdir -p "$TMP_IN"
  "$PY" - "$NNUNET_RAW/Dataset003_TopCoWROI/imagesTr" "$ROOT/data/splits_final.json" "$TMP_IN" <<'PY'
import json, sys
from pathlib import Path
img_dir, splits, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
val = json.loads(splits.read_text())[0]['val']
n = 0
for case in val:
    src = img_dir / f'{case}_0000.nii.gz'
    if not src.exists():
        raise FileNotFoundError(src)
    (out / src.name).symlink_to(src.resolve()); n += 1
print(f'内部测试集 {n} 例')
PY
  INPUT=$TMP_IN
elif [ "$SET" = LA ]; then INPUT=$EXT_LA_DIR
elif [ "$SET" = IXI ]; then INPUT=$EXT_IXI_DIR
else echo "SET 必须是 TopCoW / LA / IXI"; exit 1; fi

export NNUNET_PYTHON="$PY"
nnUNetv2_predict -i "$INPUT" -d Dataset003_TopCoWROI -c 3d_fullres -f 0 \
  -tr $TRAINER -chk "$CHK" -o "$OUT"
echo "完成: $OUT"
