#!/usr/bin/env bash
# Wait for a dataset's seed=42 index seal, then run its arms under a machine-wide lock.
# Usage: wait_and_run.sh <dataset> <arm> [<arm> ...]
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
DATASET="$1"; shift
SEAL="experiment/shared42/02_indexs_seed42/$DATASET/SEALED.json"
for _ in $(seq 1 1440); do
  [ -f "$SEAL" ] && break
  sleep 20
done
[ -f "$SEAL" ] || { echo "timed out waiting for $SEAL"; exit 1; }
exec 9>"/tmp/arm-runner.lock"
flock 9
bash experiment/run/run_arms_v2.sh "$DATASET" "$@"
