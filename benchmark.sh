#!/usr/bin/env bash
# Multi-seed benchmark: train + evaluate every enabled model once per seed
# (from benchmark.seeds in the config), then aggregate mean/std across seeds.
#
# Runs one (model, seed) at a time. A single failure is logged and skipped, so
# the rest of the matrix still completes. A summary is printed at the end.
#
# Usage:  ./benchmark.sh                # all seeds, all enabled models
#         SLM_OFFLINE=1 ./benchmark.sh  # local cache only
set -uo pipefail          # deliberately NOT -e: one failure must not abort the run
cd "$(dirname "$0")"

uv sync
export HF_HUB_DISABLE_TELEMETRY=1

SEEDS=$(uv run python -c "from mlx_finance_lora import slm_common as C; print(' '.join(str(s) for s in C.load_config()['benchmark']['seeds']))")
MODELS=$(uv run python -c "from mlx_finance_lora import slm_common as C; print(' '.join(m['name'] for m in C.load_config()['models'] if m.get('enabled')))")
echo "Seeds:  $SEEDS"
echo "Models: $MODELS"

echo "==> Preparing data"
uv run slm-prepare || { echo "!! data prep failed; aborting"; exit 1; }

ok=0
fail=0
failed_list=""
total=0
for s in $SEEDS; do
  for m in $MODELS; do
    total=$((total + 1))
    echo ""
    echo "############ [seed $s] $m  ($total) : TRAIN ############"
    if uv run slm-train --model "$m" --seed "$s"; then
      echo "############ [seed $s] $m : EVAL ############"
      if uv run slm-evaluate --model "$m" --seed "$s"; then
        ok=$((ok + 1))
      else
        fail=$((fail + 1)); failed_list="$failed_list ${m}@eval:s${s}"
        echo "!! eval failed: $m seed $s"
      fi
    else
      fail=$((fail + 1)); failed_list="$failed_list ${m}@train:s${s}"
      echo "!! train failed: $m seed $s (skipping to next)"
    fi
  done
done

echo ""
echo "==> Aggregating results (mean/std across seeds)"
uv run slm-compare

echo ""
echo "==================== BENCHMARK SUMMARY ===================="
echo "completed: $ok / $total   failed: $fail"
[ -n "$failed_list" ] && echo "failures:$failed_list"
echo "See the Results section of README.md and results/report.html."
