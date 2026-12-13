#!/usr/bin/env bash
# Dataset-major chain for the seed=43 paper batch: the five GatedBridge arms, then the
# HippoRAG2 (Match) equal-budget baseline, then the three external baselines for the
# same dataset. One lock keeps exactly one LLM-heavy process on the 9-slot pool.
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
exec 9>"/tmp/arm-runner.lock"
flock 9
for ds in "$@"; do
  echo "##### DATASET $ds $(date)"
  bash experiment/run/run_seed43_main.sh "$ds" dense-egr egr egr-no-retrieval no-verifier original-query
  bash experiment/run/run_seed43_main.sh "$ds" dense
  bash experiment/run/run_seed43_baselines.sh "$ds"
done
echo "##### SEED43 CHAIN COMPLETE $(date)"
