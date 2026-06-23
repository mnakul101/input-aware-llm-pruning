#!/usr/bin/env bash
# Stage 3: Extract input features and train the sparsity router.
#
# Step 3a: Encode all calibration inputs via the frozen base model.
#   Output: data/features/features.npy
#
# Step 3b: Train the FF router on (features, labels) pairs.
#   Output: checkpoints/router/router_best.pt
#           checkpoints/router/router_meta.json
set -euo pipefail

CONFIG=${1:-configs/default.yaml}

echo "============================================================"
echo " Stage 3a: Extracting input features"
echo " Config: $CONFIG"
echo "============================================================"

python -m router.encoder --config "$CONFIG"

echo ""
echo "============================================================"
echo " Stage 3b: Training sparsity router"
echo "============================================================"

python -m router.train --config "$CONFIG"

echo ""
echo "Done. Router saved under checkpoints/router/"
