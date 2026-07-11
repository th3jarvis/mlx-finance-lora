#!/usr/bin/env bash
# Multi-seed benchmark: train + evaluate every model once per seed (from
# benchmark.seeds in the config), then aggregate mean/std across seeds.
#
# Usage:  ./benchmark.sh                # all seeds, all enabled models
#         SLM_OFFLINE=1 ./benchmark.sh  # local cache only
set -euo pipefail
cd "$(dirname "$0")"

uv sync
export HF_HUB_DISABLE_TELEMETRY=1

SEEDS=$(uv run python -c "import slm_common as C; print(' '.join(str(s) for s in C.load_config()['benchmark']['seeds']))")
echo "Seeds: $SEEDS"

echo "==> Preparing data"
uv run python prepare_data.py

for s in $SEEDS; do
  echo "==> Seed $s: training all models"
  uv run python train.py --model all --seed "$s"
  echo "==> Seed $s: evaluating all models"
  uv run python evaluate.py --model all --seed "$s"
done

echo "==> Aggregating results (mean/std across seeds)"
uv run python compare.py

echo "Done. See the Results section of README.md and results/report.html."
