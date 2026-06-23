#!/usr/bin/env bash
# Stage 1a: Prune the base model at all sparsity levels defined in config.
# Output: checkpoints/pruned/sparsity_<ratio>/
set -euo pipefail

CONFIG=${1:-configs/default.yaml}

echo "============================================================"
echo " Stage 1a: Structural pruning at all sparsity levels"
echo " Config: $CONFIG"
echo "============================================================"

python -m pruning.run_pruner --config "$CONFIG" --all

echo ""
echo "Done. Pruned checkpoints saved under checkpoints/pruned/"
