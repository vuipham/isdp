#!/usr/bin/env bash
# Reproduce every table/figure locally (same experiments as notebooks/isdp_kaggle.ipynb).
# Uses CUDA when available (~5 GPU-hours on a T4); on CPU expect weeks — use the Kaggle notebook instead.
# Every step resumes from results/*/records.jsonl if interrupted.
set -euo pipefail
cd "$(dirname "$0")"
PY=".venv/bin/python -I"
export ISDP_THREADS=${ISDP_THREADS:-4}
mkdir -p logs
run() { local name=$1; shift; echo "=== $name $(date -Is)"; $PY "$@" 2>&1 | grep --line-buffered -vE "Warning|warnings.warn" | tee -a "logs/$name.log"; }
A=scripts/run_attack.py

[ -f data/subset/seed2.json ] || run prepare_subset scripts/prepare_subset.py --k 8
[ -d data/subset/images ] || run materialize_subset scripts/materialize_subset.py
[ -f results/upstream_check.json ] || run upstream_check scripts/upstream_check.py
[ -f results/convergence_gpu1000.json ] || run convergence_gpu1000 scripts/convergence.py --steps 1000 --out convergence_gpu1000.json
run main_untargeted          $A --tag main_untargeted --mode untargeted --steps 1000
run main_targeted            $A --tag main_targeted   --mode targeted   --steps 1000
run ext_tokens_untargeted    $A --tag ext_tokens_untargeted --mode untargeted --feature tokens --eps 0.05 --steps 1000
run ext_tokens_targeted      $A --tag ext_tokens_targeted   --mode targeted   --feature tokens --eps 0.05 --steps 1000
run ext_surrogate_untargeted $A --tag ext_surrogate_untargeted --mode untargeted --encoder surrogate --eps 0.05 0.1 --steps 1000
run ctrl_steps100_untargeted $A --tag ctrl_steps100_untargeted --mode untargeted --steps 100
run ctrl_steps100_targeted   $A --tag ctrl_steps100_targeted   --mode targeted   --steps 100
run eval_transfer scripts/eval_transfer.py --tags main_untargeted main_targeted
run summarize scripts/summarize.py
run extra_stats scripts/extra_stats.py
run figures scripts/make_figures.py
echo "=== done $(date -Is)"
