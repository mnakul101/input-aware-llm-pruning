#!/usr/bin/env bash
# Stage 1b: LoRA post-training for each pruned model.
# Output: checkpoints/post_trained/sparsity_<ratio>/
set -euo pipefail

CONFIG=${1:-configs/default.yaml}

echo "============================================================"
echo " Stage 1b: LoRA post-training for all sparsity levels"
echo " Config: $CONFIG"
echo "============================================================"

python -m pruning.post_train --config "$CONFIG" --all

echo ""
echo "Done. LoRA adapters saved under checkpoints/post_trained/"
