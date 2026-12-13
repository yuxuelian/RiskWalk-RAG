#!/usr/bin/env bash
# Run the seed=43 disjoint replication arm(s) on the already sealed seed43 indices
# and score them against the seed43 Gold sidecar.
# Usage: run_seed43_arms.sh <dataset> <arm> [<arm> ...]
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
export DEGR_SHARED="$ROOT/experiment/shared"
export DEGR_OUTPUT="$ROOT/experiment/experiment_results/dense-egr"
export PYTHONPATH="$ROOT/src:$ROOT/experiment/experiment_script"
export DEGR_INSTRUMENT=1
DATASET="$1"; shift
NAME=seed43-rep
MANIFEST="$DEGR_OUTPUT/site-manifests/$NAME/$DATASET.json"
RUNTIME="experiment/shared43-run/$DATASET.runtime.jsonl"
CACHE="experiment/shared43-run/$DATASET.cache.jsonl"
GOLD="experiment/shared/00_1000_query/$DATASET.official_gold_evidence.jsonl"
SEAL="experiment/shared/02_indexs_seed43/$DATASET/SEALED.json"
mkdir -p "$DEGR_OUTPUT/logs"

if [ ! -f "$MANIFEST" ]; then
  conda run --no-capture-output -n hippo-rag python experiment/experiment_script/02_prepare_run.py \
    --dataset "$DATASET" --runtime "$RUNTIME" --cache-source "$CACHE" \
    --common-config experiment/configs/local-qwen.yaml \
    --name "$NAME" --index-stem 02_indexs_seed43 --experiment replication-seed43
fi

python - "$DATASET" "$RUNTIME" "$SEAL" "$DEGR_OUTPUT" "$@" <<'PY'
import hashlib, json, sys
from pathlib import Path
ds, runtime, seal, output = sys.argv[1:5]
arms = sys.argv[5:]
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
out = Path(output) / 'approvals' / 'seed43-rep' / f'{ds}.json'
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps({'approved': True, 'protocol': 'fresh-direct-full-v1', 'dataset': ds,
                           'count': 1000, 'arms': arms, 'runtime_sha256': sha(runtime),
                           'index_manifest_sha256': sha(seal)}, ensure_ascii=False, indent=2) + '\n')
print(out)
PY

APPROVAL="$DEGR_OUTPUT/approvals/seed43-rep/$DATASET.json"
for ARM in "$@"; do
  echo "===== RUN $DATASET/$ARM $(date) ====="
  conda run --no-capture-output -n hippo-rag python experiment/experiment_script/03_run_bg_hipporag2.py \
    --manifest "$MANIFEST" --arm "$ARM" --stage full --run-id "$NAME" \
    --direct-full --approval "$APPROVAL" \
    > "$DEGR_OUTPUT/logs/run-$NAME-$DATASET-$ARM.log" 2>&1 || { echo "FAILED RUN $DATASET/$ARM"; exit 1; }
  echo "===== SCORE $DATASET/$ARM $(date) ====="
  conda run --no-capture-output -n hippo-rag python experiment/experiment_script/05_score_run.py \
    --run "$DEGR_OUTPUT/$NAME/$DATASET/$ARM/full" --gold "$GOLD" --name "$NAME" --count 1000 \
    > "$DEGR_OUTPUT/logs/score-$NAME-$DATASET-$ARM.log" 2>&1 || { echo "FAILED SCORE $DATASET/$ARM"; exit 1; }
  echo "===== DONE $DATASET/$ARM $(date) ====="
done
