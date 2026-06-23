#!/usr/bin/env bash
# One-time environment setup.
# 1. Clones LLM-Pruner into ./LLM-Pruner
# 2. Installs Python dependencies
set -euo pipefail

echo "=== Input-Aware Pruning — Setup ==="

# --- Clone LLM-Pruner --------------------------------------------------
LLP_DIR="./LLM-Pruner"
if [ -d "$LLP_DIR" ]; then
    echo "[1/2] LLM-Pruner already cloned at $LLP_DIR, skipping."
else
    echo "[1/2] Cloning LLM-Pruner..."
    git clone https://github.com/horseee/LLM-Pruner.git "$LLP_DIR"
fi

# Install LLM-Pruner's own requirements (torch-pruning + others)
if [ -f "$LLP_DIR/requirements.txt" ]; then
    echo "      Installing LLM-Pruner requirements..."
    pip install -r "$LLP_DIR/requirements.txt" --quiet
fi

# --- Install our requirements ------------------------------------------
echo "[2/2] Installing input-aware-pruning requirements..."
pip install -r requirements.txt

echo ""
echo "Setup complete."
echo ""
echo "Next steps:"
echo "  1. Edit configs/default.yaml — set base_model to your HF model id."
echo "  2. bash scripts/run_all.sh          # full pipeline"
echo "  OR run stages individually:"
echo "     bash scripts/1_prune_all_levels.sh"
echo "     bash scripts/2_post_train_all.sh"
echo "     bash scripts/3_label_dataset.sh"
echo "     bash scripts/4_train_router.sh"
echo "     bash scripts/5_evaluate.sh"
echo ""
echo "  Interactive inference:"
echo "     python -m inference.adaptive_infer --config configs/default.yaml"
