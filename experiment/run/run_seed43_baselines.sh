#!/usr/bin/env bash
# Budget-aligned baseline runs for one dataset on the seed=43 batch.
# Every baseline consumes K_q from the same GatedBridge full run, so all methods
# hand the QA model exactly K_q unique passages for the same question.
# Usage: run_seed43_baselines.sh <dataset> [sdrag] [proprag] [s2g]
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
BG_OUT="$ROOT/experiment/experiment_results/dense-egr"
SDRAG=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/baseline/SDRAG
PROPRAG=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/baseline/PropRAG
S2G=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/baseline/S2G-RAG
DS="$1"; shift
WHICH=("$@"); [ ${#WHICH[@]} -eq 0 ] && WHICH=(sdrag proprag s2g)
K_FROM="$BG_OUT/seed43-main/$DS/dense-egr/full"
GOLD="$ROOT/experiment/shared/00_1000_query/$DS.official_gold_evidence.jsonl"
mkdir -p "$BG_OUT/logs"
for _ in $(seq 1 1440); do
  [ -f "$K_FROM/run-manifest.json" ] && break
  sleep 20
done
grep -q '"status": "complete"' "$K_FROM/run-manifest.json" || { echo "K_q source not complete: $K_FROM"; exit 1; }

score () {  # $1=run dir  $2=condition
  DEGR_OUTPUT="$BG_OUT" PYTHONPATH="$ROOT/src:$ROOT/experiment/experiment_script" \
    conda run --no-capture-output -n hippo-rag python experiment/experiment_script/12_score_external_run.py \
      --run-dir "$1" --dataset "$DS" --gold "$GOLD" --name seed43-main --condition "$2" \
      > "$BG_OUT/logs/score-baseline-$DS-$2.log" 2>&1 || { echo "FAILED SCORE $2 $DS"; return 1; }
}

for COND in "${WHICH[@]}"; do
  DEST=""
  case "$COND" in
    sdrag)
      DEST="$SDRAG/experiment/experiment_results/seed43-aligned-v1/$DS"
      if grep -qs '"status": "complete"' "$DEST/run-manifest.json"; then
        echo "===== SDRAG $DS already complete; scoring only ====="
        score "$DEST" sdrag || echo "FAILED SCORE sdrag $DS"
        continue
      fi
      echo "===== SDRAG $DS $(date) ====="
      mkdir -p "$(dirname "$DEST")"
      ( cd "$SDRAG" && SDRAG_SHARED="$ROOT/experiment/shared" SDRAG_INDEX_STEM=02_indexs_seed43 \
        PYTHONDONTWRITEBYTECODE=1 conda run --no-capture-output -n hippo-rag \
        python experiment/experiment_script/run_sdraq_aligned.py \
          --dataset "$DS" --stage full --output "$DEST" --k-from "$K_FROM" --workers 10 \
          > "$BG_OUT/logs/run-sdraq-$DS.log" 2>&1 ) || { echo "FAILED SDRAG $DS"; continue; }
      score "$DEST" sdrag || echo "FAILED SCORE sdrag $DS" ;;
    proprag)
      DEST="$PROPRAG/experiment/experiment_results/seed43-aligned-v1/$DS"
      if grep -qs '"status": "complete"' "$DEST/run-manifest.json"; then
        echo "===== PROPRAG $DS already complete; scoring only ====="
        score "$DEST" proprag || echo "FAILED SCORE proprag $DS"
        continue
      fi
      echo "===== PROPRAG $DS $(date) ====="
      mkdir -p "$(dirname "$DEST")"
      ( cd "$PROPRAG" && PR_INDEX_ROOT="$PROPRAG/experiment/shared/02_indexs_seed43" \
        PR_QUERY_ROOT="$ROOT/experiment/shared/00_1000_query" \
        BG_OUT="$BG_OUT" PYTHONDONTWRITEBYTECODE=1 conda run --no-capture-output -n hippo-rag \
        python experiment/experiment_script/run_aligned.py \
          --dataset "$DS" --stage full --output "$DEST" --k-from "$K_FROM" --workers 10 \
          > "$BG_OUT/logs/run-proprag-$DS.log" 2>&1 ) || { echo "FAILED PROPRAG $DS"; continue; }
      score "$DEST" proprag || echo "FAILED SCORE proprag $DS" ;;
    s2g)
      KEY="$DS"; [ "$DS" = two_wiki ] && KEY=2wiki
      DEST="$S2G/experiment/experiment_results/seed43-aligned-v1/$DS"
      if grep -qs '"status": "complete"' "$DEST/run-manifest.json"; then
        echo "===== S2G-RAG $DS already complete; scoring only ====="
        score "$DEST" s2g || echo "FAILED SCORE s2g $DS"
        continue
      fi
      echo "===== S2G-RAG $DS $(date) ====="
      mkdir -p "$(dirname "$DEST")"
      ( cd "$S2G" && S2G_SHARED="$S2G/experiment/shared-seed43" PYTHONPATH="$S2G/experiment/.deps" \
        PYTHONDONTWRITEBYTECODE=1 JAVA_HOME=/home/kaibo/.sdkman/candidates/java/25.0.5.0+8-tem \
        PATH=/home/kaibo/.sdkman/candidates/java/25.0.5.0+8-tem/bin:$PATH conda run --no-capture-output -n hippo-rag \
        python experiment/experiment_script/run_aligned.py \
          --dataset "$KEY" --stage full --output "$DEST" --k-from "$K_FROM" --workers 10 \
          > "$BG_OUT/logs/run-s2g-$DS.log" 2>&1 ) || { echo "FAILED S2G $DS"; continue; }
      score "$DEST" s2g || echo "FAILED SCORE s2g $DS" ;;
    *) echo "unknown condition $COND"; exit 1 ;;
  esac
done
