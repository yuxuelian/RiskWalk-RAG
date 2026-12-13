#!/usr/bin/env bash
# Run (and score) a single external baseline for one dataset, outside the main lock.
# Usage: run_one_baseline.sh <dataset> <sdrag|proprag|s2g> [workers]
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
BG_OUT="$ROOT/experiment/experiment_results/dense-egr"
SDRAG=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/baseline/SDRAG
PROPRAG=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/baseline/PropRAG
S2G=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/baseline/S2G-RAG
DS="$1"; COND="$2"; W="${3:-10}"
K_FROM="$BG_OUT/seed43-main/$DS/dense-egr/full"
GOLD="$ROOT/experiment/shared/00_1000_query/$DS.official_gold_evidence.jsonl"
mkdir -p "$BG_OUT/logs"
case "$COND" in
  sdrag)   DEST="$SDRAG/experiment/experiment_results/seed43-aligned-v1/$DS";   CMD=(python experiment/experiment_script/run_sdraq_aligned.py --dataset "$DS" --stage full --output "$DEST" --k-from "$K_FROM" --workers "$W"); ENVV=(SDRAG_SHARED="$ROOT/experiment/shared" SDRAG_INDEX_STEM=02_indexs_seed43); DIR="$SDRAG" ;;
  proprag) DEST="$PROPRAG/experiment/experiment_results/seed43-aligned-v1/$DS"; CMD=(python experiment/experiment_script/run_aligned.py --dataset "$DS" --stage full --output "$DEST" --k-from "$K_FROM" --workers "$W"); ENVV=(PR_INDEX_ROOT="$PROPRAG/experiment/shared/02_indexs_seed43" PR_QUERY_ROOT="$ROOT/experiment/shared/00_1000_query"); DIR="$PROPRAG" ;;
  s2g)     KEY="$DS"; [ "$DS" = two_wiki ] && KEY=2wiki
           DEST="$S2G/experiment/experiment_results/seed43-aligned-v1/$DS";     CMD=(python experiment/experiment_script/run_aligned.py --dataset "$KEY" --stage full --output "$DEST" --k-from "$K_FROM" --workers "$W"); ENVV=(S2G_SHARED="$S2G/experiment/shared-seed43" PYTHONPATH="$S2G/experiment/.deps"); DIR="$S2G" ;;
  *) echo "unknown condition $COND"; exit 1 ;;
esac
mkdir -p "$(dirname "$DEST")"
JAVA25=/home/kaibo/.sdkman/candidates/java/25.0.5.0+8-tem
( cd "$DIR" && env PYTHONDONTWRITEBYTECODE=1 JAVA_HOME="$JAVA25" PATH="$JAVA25/bin:$PATH" "${ENVV[@]}" \
    conda run --no-capture-output -n hippo-rag "${CMD[@]}" ) \
  > "$BG_OUT/logs/run-$COND-$DS.log" 2>&1 || { echo "FAILED RUN $COND $DS"; exit 1; }
DEGR_OUTPUT="$BG_OUT" PYTHONPATH="$ROOT/src:$ROOT/experiment/experiment_script" \
  conda run --no-capture-output -n hippo-rag python experiment/experiment_script/12_score_external_run.py \
    --run-dir "$DEST" --dataset "$DS" --gold "$GOLD" --name seed43-main --condition "$COND" \
    > "$BG_OUT/logs/score-baseline-$DS-$COND.log" 2>&1 || { echo "FAILED SCORE $COND $DS"; exit 1; }
echo "OK $COND $DS"
