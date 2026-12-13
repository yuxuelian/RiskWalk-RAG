#!/usr/bin/env bash
# Seed=43 replication stage, run after the seed=42 arm queue drains.
#
#   1. GatedBridge-RAG (dense-egr) on the three sealed seed=43 indices, which also
#      supplies the per-question passage budget K_q used by every aligned baseline;
#   2. SDRAG, budget-aligned per node so that its unique final context count equals
#      K_q for the same question ID (the untouched SDRAG control loop).
#
# Usage: run_seed43_stage.sh [bg|sdrag|all]
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
SDRAG=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/baseline/SDRAG
OUT="$ROOT/experiment/experiment_results/dense-egr"
WHAT="${1:-all}"
DATASETS="two_wiki hotpotqa musique"

exec 9>"/tmp/arm-runner.lock"
flock 9

if [ "$WHAT" = "all" ] || [ "$WHAT" = "bg" ]; then
  for ds in $DATASETS; do
    echo "===== SEED43 BG $ds $(date) ====="
    bash "$ROOT/experiment/run/run_seed43_arms.sh" "$ds" dense-egr \
      || { echo "FAILED seed43 BG $ds"; exit 1; }
  done
fi

if [ "$WHAT" = "all" ] || [ "$WHAT" = "sdrag" ]; then
  for ds in $DATASETS; do
    echo "===== SDRAG $ds $(date) ====="
    K_FROM="$OUT/seed43-rep/$ds/dense-egr/full"
    test -d "$K_FROM/items" || { echo "missing K_q source $K_FROM"; exit 1; }
    DEST="$SDRAG/experiment/experiment_results/seed43-aligned-v1/$ds"
    mkdir -p "$(dirname "$DEST")"
    ( cd "$SDRAG" && \
      SDRAG_SHARED="$ROOT/experiment/shared" SDRAG_INDEX_STEM=02_indexs_seed43 \
      PYTHONDONTWRITEBYTECODE=1 \
      conda run --no-capture-output -n hippo-rag python experiment/experiment_script/run_sdraq_aligned.py \
        --dataset "$ds" --stage full --output "$DEST" --k-from "$K_FROM" --workers 10 \
        > "$OUT/logs/sdraq-seed43-$ds.log" 2>&1 ) || { echo "FAILED SDRAG $ds"; exit 1; }
    echo "===== SDRAG SCORE $ds $(date) ====="
    DEGR_OUTPUT="$OUT" PYTHONPATH="$ROOT/src:$ROOT/experiment/experiment_script" \
      conda run --no-capture-output -n hippo-rag python experiment/experiment_script/12_score_external_run.py \
        --run-dir "$DEST/full" \
        --dataset "$ds" \
        --gold "experiment/shared/00_1000_query/$ds.official_gold_evidence.jsonl" \
        --name seed43-rep --condition sdrag \
        > "$OUT/logs/sdraq-score-seed43-$ds.log" 2>&1 || { echo "FAILED SDRAG SCORE $ds"; exit 1; }
  done
fi
echo "===== seed43 stage complete $(date) ====="
