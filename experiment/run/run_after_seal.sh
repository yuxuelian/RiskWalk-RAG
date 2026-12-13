#!/usr/bin/env bash
# Wait for a dataset's seed=42 index to be sealed, then run its arms one at a time.
# A whole-machine lock keeps only one arm process on the shared 9-slot LLM pool,
# so an early dataset can start while a later dataset is still being indexed.
# Usage: run_after_seal.sh <dataset> <arm> [<arm> ...]
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
DATASET="$1"; shift
SEAL="experiment/shared42/02_indexs_seed42/$DATASET/SEALED.json"
for _ in $(seq 1 1080); do   # wait up to 6 h for the build of this dataset
  [ -f "$SEAL" ] && break
  sleep 20
done
[ -f "$SEAL" ] || { echo "timed out waiting for $SEAL"; exit 1; }
exec 9>"/tmp/arm-runner.lock"
flock 9
bash experiment/run/run_seed42_arms.sh "$DATASET" "$@"
