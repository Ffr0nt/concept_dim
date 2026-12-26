#!/usr/bin/env bash
# Две модели сразу на одной карте: 3B + маленькая. Второй процесс стартует позже,
# чтобы пики загрузки не совпали.
#   GPU=0 MODEL_A=qwen2.5-3b_salad-o1o2o5o6 MODEL_B=llama3.2-1b_salad-o1o2o5o6 bash run/pair_gpu.sh
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
GPU="${GPU:?нужен GPU=<карта>}"
MODEL_A="${MODEL_A:?нужен MODEL_A=<run>}"
MODEL_B="${MODEL_B:?нужен MODEL_B=<run>}"
STAGGER="${STAGGER:-120}"
ARTIFACTS="${ARTIFACTS:-$ROOT/artifacts}"
LOGDIR="$ARTIFACTS/logs"
mkdir -p "$LOGDIR"

echo "GPU $GPU: $MODEL_A || $MODEL_B"
GPU="$GPU" MODELS="$MODEL_A" bash "$ROOT/run/three_models.sh" >"$LOGDIR/gpu${GPU}_${MODEL_A}.log" 2>&1 &
pid_a=$!
sleep "$STAGGER"
GPU="$GPU" MODELS="$MODEL_B" bash "$ROOT/run/three_models.sh" >"$LOGDIR/gpu${GPU}_${MODEL_B}.log" 2>&1 &
pid_b=$!

fail=0
wait "$pid_a" || fail=1
wait "$pid_b" || fail=1
exit "$fail"
