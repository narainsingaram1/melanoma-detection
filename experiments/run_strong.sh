#!/usr/bin/env bash
# Strong-recipe runs used for the v3 results (about 3.5 h on an M4 MacBook, sequential).
set -euo pipefail
cd "$(dirname "$0")/.."
python3 -u -m experiments.train_strong --arch convnext_tiny   --res 288 --epochs 15
python3 -u -m experiments.train_strong --arch efficientnet_b0 --res 320 --epochs 20
