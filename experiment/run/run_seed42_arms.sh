#!/usr/bin/env bash
# Run every seed=42 main-experiment arm on the sealed index of one dataset and score it.
# Usage: run_seed42_arms.sh <dataset> <arm> [<arm> ...]
# Each (dataset, arm) is one process with 10 query threads; arms are serial by design.
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
export DEGR_SHARED="$ROOT/experiment/shared42"
export DEGR_OUTPUT="$ROOT/experiment/experiment_results/dense-egr"
export PYTHONPATH="$ROOT/src:$ROOT/experiment/experiment_script"
export DEGR_INSTRUMENT=1
DATASET="$1"; shift
NAME=seed42-main
MANIFEST="$DEGR_OUTPUT/site-manifests/$NAME/$DATASET.json"
RUNTIME="experiment/shared42/01_corpora/$DATASET/runtime.jsonl"
CACHE="experiment/shared42/cache-source/$DATASET.jsonl"
GOLD="experiment/shared42/00_1000_query/$DATASET.official_gold_evidence.jsonl"
SEAL="experiment/shared42/02_indexs_seed42/$DATASET/SEALED.json"

test -f "$SEAL" || { echo "index for $DATASET is not sealed yet"; exit 1; }
mkdir -p "$DEGR_OUTPUT/logs"

if [ ! -f "$MANIFEST" ]; then
  conda run --no-capture-output -n hippo-rag python experiment/experiment_script/02_prepare_run.py \
    --dataset "$DATASET" --runtime "$RUNTIME" --cache-source "$CACHE" \
    --common-config experiment/configs/local-qwen.yaml \
    --name "$NAME" --index-stem 02_indexs_seed42 --experiment main-seed42
fi

python - "$DATASET" "$MANIFEST" "$RUNTIME" "$SEAL" "$DEGR_OUTPUT" "$@" <<'PY'
import hashlib, json, sys
from pathlib import Path
ds, manifest, runtime, seal, output = sys.argv[1:6]
arms = sys.argv[6:]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
out = Path(output) / 'approvals' / 'seed42-main' / f'{ds}.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({'approved': True, 'protocol': 'fresh-direct-full-v1', 'dataset': ds,
                           'count': 1000, 'arms': arms, 'runtime_sha256': sha(runtime),
                           'index_manifest_sha256': sha(seal)},
                          ensure_ascii=False, indent=2) + '\n')
print(out)
PY

APPROVAL="$DEGR_OUTPUT/approvals/seed42-main/$DATASET.json"
for ARM in "$@"; do
  echo "===== RUN $DATASET/$ARM $(date) ====="
  conda run --no-capture-output -n hippo-rag python experiment/experiment_script/03_run_bg_hipporag2.py \
    --manifest "$MANIFEST" --arm "$ARM" --stage full --run-id "$NAME" \
    --direct-full --approval "$APPROVAL" \
    > "$DEGR_OUTPUT/logs/run-$DATASET-$ARM.log" 2>&1 || { echo "FAILED RUN $DATASET/$ARM"; exit 1; }
  echo "===== SCORE $DATASET/$ARM $(date) ====="
  conda run --no-capture-output -n hippo-rag python experiment/experiment_script/05_score_run.py \
    --run "$DEGR_OUTPUT/$NAME/$DATASET/$ARM/full" --gold "$GOLD" --name "$NAME" --count 1000 \
    > "$DEGR_OUTPUT/logs/score-$DATASET-$ARM.log" 2>&1 || { echo "FAILED SCORE $DATASET/$ARM"; exit 1; }
  echo "===== DONE $DATASET/$ARM $(date) ====="
done
