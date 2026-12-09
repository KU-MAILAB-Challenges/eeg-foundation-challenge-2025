#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}/../src/c1_tri_spec"
export PRECOMP_DIR="${PRECOMP_DIR:-${SCRIPT_DIR}/../data/data_2s_epoch}"
mkdir -p logs

: "${GPU:=0}"
: "${TOP_K:=8}"
: "${MAX_COMBO:=2}"

: "${C_NAME:=C1_SpecCap}"   # Stage C output folder
: "${E_NAME:=C1_TriOut}"    # Stage E output folder

py() { python -m main "$@"; }

stage_c() {
  echo "[Stage C] Spectral capacity sweep"
  CUDA_VISIBLE_DEVICES="${GPU}" OUTPUT_DIRNAME="${C_NAME}" STAGE="C" \
  py --top_k "${TOP_K}" --max_combo "${MAX_COMBO}" | tee "logs/stageC_train_log_gpu${GPU}.log"
}

stage_e() {
  echo "[Stage E] Tri-out small sweep (anchor: BEST_SPEC_DIM/MULT)"
  CUDA_VISIBLE_DEVICES="${GPU}" OUTPUT_DIRNAME="${E_NAME}" STAGE="E" \
  BEST_SPEC_DIM="${BEST_SPEC_DIM:-192}" BEST_SPEC_MULT="${BEST_SPEC_MULT:-2}" \
  py --top_k "${TOP_K}" --max_combo "${MAX_COMBO}" | tee "logs/stageE_train_log_gpu${GPU}.log"
}

case "${1:-c}" in
  c) stage_c ;;
  e) stage_e ;;
  all) stage_c; stage_e ;;
  *) echo "Usage: bash scripts/c1_run_all.sh [c|e|all]"; exit 1 ;;
esac
