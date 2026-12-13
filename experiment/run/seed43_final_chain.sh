#!/usr/bin/env bash
# Complete the seed=43 evaluation batch. Every stage resumes: finished items are
# skipped, finished baseline runs are only re-scored, and one flock keeps exactly
# one LLM-heavy process on the 9-slot local pool.
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
exec 9>"/tmp/arm-runner.lock"
flock 9
# two_wiki main arms + HippoRAG2 baseline are done; only its remaining baselines remain.
bash experiment/run/run_seed43_baselines.sh two_wiki proprag s2g || echo "BASELINE ISSUE two_wiki"
for ds in hotpotqa musique; do
  echo "##### DATASET $ds $(date)"
  bash experiment/run/run_seed43_main.sh "$ds" dense-egr egr egr-no-retrieval no-verifier original-query
  bash experiment/run/run_seed43_main.sh "$ds" dense
  bash experiment/run/run_seed43_baselines.sh "$ds" || echo "BASELINE ISSUE $ds"
done
echo "##### SEED43 FINAL CHAIN COMPLETE $(date)"
