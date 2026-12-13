#!/usr/bin/env bash
# Pre-generate the sub-question chain S(q) for every seed=42 main-experiment question
# with the unified local Qwen stack, before any arm runs. Gold-blind, idempotent.
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
export DEGR_SHARED="$ROOT/experiment/shared42"
export DEGR_OUTPUT="$ROOT/experiment/experiment_results/dense-egr"
export PYTHONPATH="$ROOT/src:$ROOT/experiment/experiment_script"
mkdir -p experiment/logs
for ds in "$@"; do
  echo "===== DECOMPOSE $ds $(date) ====="
  conda run --no-capture-output -n hippo-rag python experiment/experiment_script/08_generate_decompositions.py \
    --dataset "$ds" \
    --runtime "experiment/shared42/01_corpora/$ds/runtime.jsonl" \
    --cache-source "experiment/shared42/cache-source/$ds.jsonl" \
    --common-config experiment/configs/local-qwen.yaml \
    --workers 6 --retry-failed --repair-restated-tail > "experiment/logs/decompose-$ds.log" 2>&1 || { echo "FAILED $ds"; exit 1; }
  echo "===== DONE $ds $(date) ====="
done
