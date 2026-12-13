#!/usr/bin/env bash
# Serialize the seed=43 arm queue on the shared 9-slot LLM pool.
# Usage: seed43_queue.sh <dataset> [<dataset> ...]
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
exec 9>"/tmp/arm-runner.lock"
flock 9
for ds in "$@"; do
  bash experiment/run/run_seed43_main.sh "$ds" dense-egr egr egr-no-retrieval no-verifier original-query
done
