#!/usr/bin/env bash
# Build the three seed=42 (main-experiment) HippoRAG indices with the unified local
# Qwen3.5-9B-AWQ-4bit OpenIE stack, then seal each one.
# Resumable: re-running the same command skips finished OpenIE batches.
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
export DEGR_SHARED="$ROOT/experiment/shared42"
export DEGR_OUTPUT="$ROOT/experiment/experiment_results/dense-egr"
export PYTHONPATH="$ROOT/src:$ROOT/experiment/experiment_script"
mkdir -p experiment/logs
for ds in "$@"; do
  echo "===== BUILD $ds $(date) ====="
  conda run --no-capture-output -n hippo-rag python experiment/experiment_script/01_build_index_cost.py \
    --dataset "$ds" \
    --index-root experiment/shared42/02_indexs_seed42 \
    --reference-sealed experiment/shared42/02_indexs_ref/SEALED.json \
    --openie-workers 9 --run-id seed42-build-v1 \
    > "experiment/logs/build-$ds.log" 2>&1 || { echo "FAILED $ds"; exit 1; }
  echo "===== DONE $ds $(date) ====="
done
