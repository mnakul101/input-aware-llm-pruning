#!/usr/bin/env bash
# End-to-end pipeline runner.
# Runs all 5 stages sequentially with a single config file.
#
# Usage:
#   bash scripts/run_all.sh                            # uses configs/default.yaml
#   bash scripts/run_all.sh configs/my_config.yaml
set -euo pipefail

CONFIG=${1:-configs/default.yaml}
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "###########################################################"
echo "#  Input-Aware Pruning — Full Pipeline"
echo "#  Config: $CONFIG"
echo "###########################################################"

bash "$SCRIPT_DIR/1_prune_all_levels.sh"  "$CONFIG"
bash "$SCRIPT_DIR/3_label_dataset.sh"     "$CONFIG"
bash "$SCRIPT_DIR/4_train_router.sh"      "$CONFIG"
bash "$SCRIPT_DIR/5_evaluate.sh"          "$CONFIG"

echo ""
echo "###########################################################"
echo "#  Pipeline complete. Check results/ for evaluation output."
echo "###########################################################"
