#!/usr/bin/env bash
# Две карты сразу: на A — две модели 3B, на B — 1.5B и 1B.
# GPU. Запускать на сервере.
#
#   GPU_A=0 GPU_B=2 bash run/two_gpus.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GPU_A="${GPU_A:?нужен GPU_A=<карта>}"
GPU_B="${GPU_B:?нужен GPU_B=<карта>}"
[[ "$GPU_A" != "$GPU_B" ]] || { echo "GPU_A и GPU_B должны быть разными"; exit 1; }

LOGDIR="$ROOT/artifacts/logs"
mkdir -p "$LOGDIR"
A_MODELS="${A_MODELS:-qwen2.5-3b_salad-o1o2o5o6 llama3.2-3b_salad-o1o2o5o6}"
B_MODELS="${B_MODELS:-qwen2.5-1.5b_salad-o1o2o5o6 llama3.2-1b_salad-o1o2o5o6}"

echo "GPU $GPU_A: $A_MODELS"
echo "GPU $GPU_B: $B_MODELS"

GPU="$GPU_A" MODELS="$A_MODELS" bash "$ROOT/run/three_models.sh" >"$LOGDIR/gpu${GPU_A}.log" 2>&1 &
pid_a=$!
GPU="$GPU_B" MODELS="$B_MODELS" bash "$ROOT/run/three_models.sh" >"$LOGDIR/gpu${GPU_B}.log" 2>&1 &
pid_b=$!

fail=0
wait "$pid_a" || fail=1
wait "$pid_b" || fail=1
echo "логи: $LOGDIR/gpu${GPU_A}.log  $LOGDIR/gpu${GPU_B}.log"
exit "$fail"
