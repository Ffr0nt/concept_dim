#!/usr/bin/env bash
# Конус dim=4, сэмплы и остаток после вычитания w статьи.
# GPU. Запускать на сервере из каталога эксперимента.
#
#   GPU=0 bash run/three_models.sh
#   MODELS="qwen2.5-1.5b_salad-o1o2o5o6" bash run/three_models.sh
# Две карты: bash run/two_gpus.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DISSER="$(cd "$ROOT/../../.." && pwd)"
SRC="$DISSER/shared-refusal-component"
FORK="$DISSER/geometry-of-refusal"
PY="$SRC/.venv/bin/python"
GPU="${GPU:?нужен GPU=<индекс свободной карты>}"
MODELS="${MODELS:-qwen2.5-1.5b_salad-o1o2o5o6 llama3.2-1b_salad-o1o2o5o6 qwen2.5-3b_salad-o1o2o5o6 llama3.2-3b_salad-o1o2o5o6}"
N_SAMPLES="${N_SAMPLES:-16}"
SEED="${SEED:-21}"

export PATH="$HOME/.local/bin:$PATH"
export WANDB_MODE=disabled
export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
export HUGGINGFACE_CACHE_DIR="${HUGGINGFACE_CACHE_DIR:-$HF_HOME/hub}"
export FORK

set -a
[[ -f "$FORK/.env" ]] && source "$FORK/.env"
set +a
export CUDA_VISIBLE_DEVICES="$GPU"

for run in $MODELS; do
  cfg="$SRC/configs/${run}.yaml"
  art="$ROOT/artifacts/$run"
  cone="$art/cones/union_salad/$run/dim_4.pt"
  echo "================ $run  GPU=$GPU  $(date '+%F %T') ================"
  "$PY" "$ROOT/prepare.py" --src-run "$SRC/results/$run" --out "$art"
  "$PY" "$ROOT/train_cone.py" --config "$cfg" --art "$art" --seed "$SEED"
  "$PY" "$ROOT/cone_residual.py" --config "$cfg" --cone "$cone" --out "$art/eval" \
    --n-samples "$N_SAMPLES" --seed "$SEED"
  "$PY" "$ROOT/generate_sr.py" --config "$cfg" --eval "$art/eval" --out "$art/strongreject" \
    --batch-size "${GEN_BATCH:-16}"
done
echo "готово: $ROOT/artifacts/<run>/eval/eval.json и strongreject/generations/"
