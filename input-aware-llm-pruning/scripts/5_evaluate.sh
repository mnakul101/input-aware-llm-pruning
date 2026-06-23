#!/usr/bin/env bash
# Stage 4: Evaluate individual pruned models and the full adaptive system.
#
# Output:
#   results/pruned_model_eval_wikitext2.json  — per-sparsity PPL table
#   results/system_eval.json                  — router accuracy, mean sparsity,
#                                               PPL (router vs oracle vs fixed)
set -euo pipefail

CONFIG=${1:-configs/default.yaml}
DATASET=${2:-wikitext2}

echo "============================================================"
echo " Stage 4a: Evaluating individual pruned models"
echo " Dataset: $DATASET"
echo "============================================================"

python -m evaluation.eval_pruned_models --config "$CONFIG" --dataset "$DATASET"

echo ""
echo "============================================================"
echo " Stage 4b: Evaluating full adaptive system (router + inference)"
echo "============================================================"

python -m evaluation.eval_system --config "$CONFIG"

echo ""
echo "Done. Results saved under results/"
