#!/usr/bin/env bash
# HippoRAG2 (Match) baseline on the seed=43 batch: dense entry with the same
# per-question budget K_q and no repair loop (ARMS['dense'] = dense on, egr off).
set -euo pipefail
ROOT=/home/kaibo/old-2t/all-paper/BG-HippoRAG2/BG-HippoRAG2-code
cd "$ROOT"
exec 9>"/tmp/arm-runner.lock"
flock 9
for ds in "$@"; do
  bash experiment/run/run_seed43_main.sh "$ds" dense
done
