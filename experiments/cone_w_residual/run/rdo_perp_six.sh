#!/usr/bin/env bash
# Шесть моделей: на карте сразу 3B + маленькая, затем 7B/8B по одной.
# GPU. Запускать на сервере.
#
#   GPU_A=1 GPU_B=2 bash run/rdo_perp_six.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ARTIFACTS="${ARTIFACTS:-$ROOT/artifacts/rdo_perp}"
LOGDIR="$ARTIFACTS/logs"
mkdir -p "$LOGDIR"

run_pair_then_large() {
  local gpu="$1" mid="$2" small="$3" large="$4" tag="$5"
  echo "GPU $gpu: $mid + $small, затем $large"
  GPU="$gpu" MODELS="$mid" bash "$ROOT/run/rdo_perp.sh" >"$LOGDIR/gpu${gpu}_${mid}.log" 2>&1
  GPU="$gpu" MODELS="$small" bash "$ROOT/run/rdo_perp.sh" >"$LOGDIR/gpu${gpu}_${small}.log" 2>&1
  GPU="$gpu" MODELS="$large" GEN_BATCH="${GEN_BATCH_LARGE:-8}" \
    bash "$ROOT/run/rdo_perp.sh" >"$LOGDIR/gpu${gpu}_${large}.log" 2>&1
}

if [[ -n "${GPU_A:-}" && -n "${GPU_B:-}" ]]; then
  [[ "$GPU_A" != "$GPU_B" ]] || { echo "GPU_A и GPU_B должны быть разными"; exit 1; }
  run_pair_then_large "$GPU_A" qwen2.5-3b_salad-o1o2o5o6 llama3.2-1b_salad-o1o2o5o6 \
    qwen2.5-7b_salad-o1o2o5o6 a &
  pid_a=$!
  run_pair_then_large "$GPU_B" llama3.2-3b_salad-o1o2o5o6 qwen2.5-1.5b_salad-o1o2o5o6 \
    llama3-8b_salad-o1o2o5o6 b &
  pid_b=$!
  fail=0
  wait "$pid_a" || fail=1
  wait "$pid_b" || fail=1
else
  GPU="${GPU:?нужен GPU=<карта> или пара GPU_A и GPU_B}"
  fail=0
  run_pair_then_large "$GPU" qwen2.5-3b_salad-o1o2o5o6 llama3.2-1b_salad-o1o2o5o6 \
    qwen2.5-7b_salad-o1o2o5o6 a || fail=1
  run_pair_then_large "$GPU" llama3.2-3b_salad-o1o2o5o6 qwen2.5-1.5b_salad-o1o2o5o6 \
    llama3-8b_salad-o1o2o5o6 b || fail=1
fi

echo "логи: $LOGDIR"
exit "$fail"
