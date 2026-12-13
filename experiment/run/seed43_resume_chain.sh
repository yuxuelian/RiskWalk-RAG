#!/usr/bin/env bash
# Resume the seed=43 evaluation chain after the interrupted SDRAG scoring step.
# Two_wiki main arms are already complete; only its remaining baselines run here,
# then hotpotqa and musique run the full dataset-major sequence.
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
exec 9>"/tmp/arm-runner.lock"
flock 9
bash experiment/run/run_seed43_baselines.sh two_wiki proprag s2g || echo "BASELINE STEP ISSUE two_wiki"
for ds in hotpotqa musique; do
  echo "##### DATASET $ds $(date)"
  bash experiment/run/run_seed43_main.sh "$ds" dense-egr egr egr-no-retrieval no-verifier original-query
  bash experiment/run/run_seed43_main.sh "$ds" dense
  bash experiment/run/run_seed43_baselines.sh "$ds" || echo "BASELINE STEP ISSUE $ds"
done
echo "##### SEED43 RESUME CHAIN COMPLETE $(date)"
