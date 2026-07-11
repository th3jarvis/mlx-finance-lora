#!/usr/bin/env bash
# End-to-end pipeline: prepare data -> train all enabled models -> evaluate ->
# build the comparison report and inject it into the README.
#
# Usage:  ./run_all.sh              # downloads models/data from Hugging Face
#         SLM_OFFLINE=1 ./run_all.sh   # use only the local cache, no network
set -euo pipefail
cd "$(dirname "$0")"

# Ensure dependencies are installed into the uv-managed environment.
uv sync

export HF_HUB_DISABLE_TELEMETRY=1

echo "==> 1/4  Preparing data"
uv run python prepare_data.py

echo "==> 2/4  Training (all enabled models)"
uv run python train.py --model all

echo "==> 3/4  Evaluating (all enabled models)"
uv run python evaluate.py --model all

echo "==> 4/4  Building comparison report and charts"
uv run python compare.py

echo "Done. See results/comparison.md, results/report.html and the Results"
echo "section of README.md."
