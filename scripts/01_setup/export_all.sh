#!/usr/bin/env bash
# Export val, test and CIFAR-C outputs for all 24 trained networks (CIFAR-C features saved on seed 0).
# Usage: bash scripts/01_setup/export_all.sh [outputs/cifar]
set -euo pipefail

out_dir="${1:-outputs/cifar}"
for run_dir in "$out_dir"/cifar*/{joint,disjoint,mixed,joint_sd}/seed*; do
  if [[ ! -f "$run_dir/model.pt" || -f "$run_dir/metrics.json" ]]; then
    continue
  fi
  features=""
  if [[ "$run_dir" == */seed0 ]]; then
    features="--features"
  fi
  echo "export $run_dir"
  python scripts/01_setup/export_outputs.py --run-dir "$run_dir" $features
done
