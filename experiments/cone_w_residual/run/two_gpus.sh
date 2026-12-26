#!/usr/bin/env bash
# Две карты, на каждой сразу две модели: 3B + маленькая.
# GPU. Запускать на сервере.
#
#   GPU_A=0 GPU_B=2 bash run/two_gpus.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GPU_A="${GPU_A:?нужен GPU_A=<карта>}"
GPU_B="${GPU_B:?нужен GPU_B=<карта>}"
[[ "$GPU_A" != "$GPU_B" ]] || { echo "GPU_A и GPU_B должны быть разными"; exit 1; }
ARTIFACTS="${ARTIFACTS:-$ROOT/artifacts}"
export ARTIFACTS CONE_DIM="${CONE_DIM:-4}"

LOGDIR="$ARTIFACTS/logs"
mkdir -p "$LOGDIR"

echo "GPU $GPU_A: qwen2.5-3b + llama3.2-1b"
echo "GPU $GPU_B: llama3.2-3b + qwen2.5-1.5b"

GPU="$GPU_A" MODEL_A=qwen2.5-3b_salad-o1o2o5o6 MODEL_B=llama3.2-1b_salad-o1o2o5o6 \
  bash "$ROOT/run/pair_gpu.sh" >"$LOGDIR/gpu${GPU_A}.log" 2>&1 &
pid_a=$!
GPU="$GPU_B" MODEL_A=llama3.2-3b_salad-o1o2o5o6 MODEL_B=qwen2.5-1.5b_salad-o1o2o5o6 \
  bash "$ROOT/run/pair_gpu.sh" >"$LOGDIR/gpu${GPU_B}.log" 2>&1 &
pid_b=$!

fail=0
wait "$pid_a" || fail=1
wait "$pid_b" || fail=1
"$ROOT/../../shared-refusal-component/.venv/bin/python" "$ROOT/summarize.py" --artifacts "$ARTIFACTS" || true
echo "логи: $LOGDIR/gpu${GPU_A}.log  $LOGDIR/gpu${GPU_B}.log"
echo "сводка: $ARTIFACTS/summary.md"
exit "$fail"
