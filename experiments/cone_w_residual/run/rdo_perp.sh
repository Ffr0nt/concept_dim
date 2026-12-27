#!/usr/bin/env bash
# Отобранные RDO: остаток после вычитания w и StrongREJECT-генерации.
# Отбор и остаток — CPU. Генерации — GPU, запускать на сервере.
#
#   GPU=1 bash run/rdo_perp.sh
#   GPU=1 MODELS="qwen2.5-3b_salad-o1o2o5o6" bash run/rdo_perp.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DISSER="$(cd "$ROOT/../../.." && pwd)"
SRC="$DISSER/shared-refusal-component"
PY="$SRC/.venv/bin/python"
GPU="${GPU:?нужен GPU=<индекс свободной карты>}"
MODELS="${MODELS:-qwen2.5-1.5b_salad-o1o2o5o6 llama3.2-1b_salad-o1o2o5o6 qwen2.5-3b_salad-o1o2o5o6 llama3.2-3b_salad-o1o2o5o6 qwen2.5-7b_salad-o1o2o5o6 llama3-8b_salad-o1o2o5o6}"
ARTIFACTS="${ARTIFACTS:-$ROOT/artifacts/rdo_perp}"

export PATH="$HOME/.local/bin:$PATH"
export WANDB_MODE=disabled
export PYTHONUNBUFFERED=1
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HUGGINGFACE_CACHE_DIR="${HUGGINGFACE_CACHE_DIR:-$HF_HOME/hub}"
export CUDA_VISIBLE_DEVICES="$GPU"

for run in $MODELS; do
  cfg="$SRC/configs/${run}.yaml"
  art="$ARTIFACTS/$run"
  echo "================ $run  GPU=$GPU  $(date '+%F %T') ================"
  "$PY" "$ROOT/rdo_perp.py" --run "$run" --out "$art"
  "$PY" "$ROOT/generate_rdo_sr.py" --config "$cfg" --art "$art" --out "$art/strongreject" \
    --batch-size "${GEN_BATCH:-16}"
done
echo "готово: $ARTIFACTS/<run>/strongreject/generations/"
