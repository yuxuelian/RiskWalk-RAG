#!/usr/bin/env bash
# PropRAG needs its own proposition index. It is a pure CPU/embedding DERIVATION from the
# already sealed seed=43 OpenIE output (no OpenIE call, no LLM extraction, no corpus rebuild).
set -euo pipefail
BG=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
PR=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/baseline/PropRAG
cd "$PR"
export PR_SOURCE_ROOT="$BG/experiment/shared/02_indexs_seed43"
export PR_INDEX_ROOT="$PR/experiment/shared/02_indexs_seed43"
export PYTHONPATH="$BG/src"
mkdir -p "$BG/experiment/logs"
for ds in "$@"; do
  echo "===== PROPRAG INDEX $ds $(date) ====="
  conda run --no-capture-output -n hippo-rag python experiment/experiment_script/build_bg_proprag_index.py \
    --dataset "$ds" > "$BG/experiment/logs/proprag-build-$ds.log" 2>&1 \
    || { echo "FAILED proprAg $ds"; exit 1; }
  echo "===== PROPRAG DONE $ds $(date) ====="
done
