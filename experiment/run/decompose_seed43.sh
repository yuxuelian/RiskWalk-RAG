#!/usr/bin/env bash
# Pre-generate S(q) for the seed=43 replication batch with the unified local Qwen.
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
export DEGR_SHARED="$ROOT/experiment/shared"
export DEGR_OUTPUT="$ROOT/experiment/experiment_results/dense-egr"
export PYTHONPATH="$ROOT/src:$ROOT/experiment/experiment_script"
mkdir -p experiment/logs
for ds in "$@"; do
  echo "===== DECOMPOSE43 $ds $(date) ====="
  conda run --no-capture-output -n hippo-rag python experiment/experiment_script/08_generate_decompositions.py \
    --dataset "$ds" \
    --runtime "experiment/shared43-run/$ds.runtime.jsonl" \
    --cache-source "experiment/shared43-run/$ds.cache.jsonl" \
    --common-config experiment/configs/local-qwen.yaml \
    --workers 6 --retry-failed --repair-restated-tail > "experiment/logs/decompose43-$ds.log" 2>&1 || { echo "FAILED $ds"; exit 1; }
  echo "===== DONE $ds $(date) ====="
done
