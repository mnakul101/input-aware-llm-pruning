#!/usr/bin/env bash
# Stage 2: Compute p(y|x,s) for all (input, sparsity) pairs, then assign
# optimal sparsity labels using s*(x) = argmax_s [score(x,s) + α·s].
#
# Output:
#   data/labels/texts.json           — raw calibration texts
#   data/labels/scores.npy           — (N, S) score matrix
#   data/labels/sparsity_levels.npy  — sparsity level array
#   data/labels/labels.npy           — (N,) optimal sparsity class per sample
#   data/labels/label_info.json      — label distribution stats
set -euo pipefail

CONFIG=${1:-configs/default.yaml}
ALPHA=${2:-""}   # Optional alpha override, e.g. "0.2"

echo "============================================================"
echo " Stage 2a: Computing model scores (negative PPL)"
echo " Config: $CONFIG"
echo "============================================================"

python -m labeling.compute_scores --config "$CONFIG"

echo ""
echo "============================================================"
echo " Stage 2b: Assigning optimal sparsity labels"
echo "============================================================"

ALPHA_ARG=""
if [ -n "$ALPHA" ]; then
    ALPHA_ARG="--alpha $ALPHA"
fi

python -m labeling.assign_labels --config "$CONFIG" $ALPHA_ARG

echo ""
echo "Done. Labels saved under data/labels/"
