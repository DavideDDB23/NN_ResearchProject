# Compute cost and payback of offline head adaptation (M8b) at severity 3:
# measures L-BFGS closure evaluations on 3 domains (frost, gaussian_noise, jpeg_compression, severity 3, joint, seed 0)
# and compares total extra compute (training + 4,000 adaptation inputs incremental over M2) against M8b - M2 gain.
# Usage: python scripts/02_offline/adaptation_cost.py

import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from eesavings.adaptation import L2_GRID, fit_head, head_weights, split_by_exit
from eesavings.analysis import load_logits, make_splits, run_dir
from eesavings.models import FEATURE_DIMS
from eesavings.savings import RESNET20_EXIT_MACS, RESNET20_FULL_MACS

DOMAINS = [("frost", 3), ("gaussian_noise", 3), ("jpeg_compression", 3)]
N_ADAPT, N_HEADS_ROWS = 4000, 3000


def domain_cost(dataset, regime, corruption, severity):
    # Count L-BFGS closure evaluations across all 8 heads x 5 L2 values and convert them to full-network MACs
    network_dir = run_dir(dataset, regime, 0)
    rows = make_splits(1)[0][0][:N_HEADS_ROWS]
    logits = load_logits(dataset, regime, 0, corruption, severity)
    features_path = os.path.join(network_dir, "preds", "cifar_c", f"{corruption}_features.npy")
    features = np.asarray(np.load(features_path, mmap_mode="r")[severity - 1])
    weights, biases = head_weights(
        torch.load(os.path.join(network_dir, "model.pt"), map_location="cpu", weights_only=True)
    )
    teacher = F.softmax(torch.as_tensor(logits[rows, -1], dtype=torch.float32), dim=1)
    start = time.time()
    evaluations = []
    for block_features, source_weight, source_bias in zip(split_by_exit(features[rows]), weights, biases):
        block_tensor = torch.as_tensor(block_features)
        for l2 in L2_GRID:
            _, _, count = fit_head(block_tensor, teacher, source_weight, source_bias, l2)
            evaluations.append(count)
    dims = np.repeat(FEATURE_DIMS, len(L2_GRID))
    # Each closure runs forward + backward through a linear layer (2 * n_rows * in_dim * n_classes MACs)
    macs = sum(count * 2 * len(rows) * dim * logits.shape[2] for count, dim in zip(evaluations, dims))
    return {
        "dataset": dataset,
        "regime": regime,
        "corruption": corruption,
        "severity": severity,
        "evals_total": sum(evaluations),
        "macs": macs,
        "train_full_forwards": macs / RESNET20_FULL_MACS[dataset],
        "seconds": time.time() - start,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="outputs/offline/results.csv")
    parser.add_argument("--out-dir", default="outputs/offline")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(1)

    results = pd.read_csv(args.results, dtype={"l2": str})
    seed0_sev3 = results[(results.seed == 0) & results.split.isin([0, 1, 2]) & (results.severity == 3)]
    costs = []
    paybacks = []
    for dataset in ["cifar10", "cifar100"]:
        for corruption, severity in DOMAINS:
            cost_row = domain_cost(dataset, "joint", corruption, severity)
            costs.append(cost_row)
            print(f"{dataset} {corruption} sev {severity}: {cost_row['evals_total']} evals, "
                  f"{cost_row['train_full_forwards']:,.0f} full forwards ({cost_row['seconds']:.1f}s)")
        dataset_costs = [entry["train_full_forwards"] for entry in costs if entry["dataset"] == dataset]
        train_forwards = float(np.mean(dataset_costs))
        subset = seed0_sev3[seed0_sev3.dataset == dataset]
        savings_m2 = float(subset[subset.method == "M2"].savings.mean())
        savings_m8b = float(subset[subset.method == "M8b"].savings.mean())
        gain = savings_m8b - savings_m2
        # Incremental payback: extra compute over M2 to run exit 9 on the 4,000 adapt images plus head training,
        # divided by the steady-state per-input saving gain (M8b - M2).
        exit9_fraction = RESNET20_EXIT_MACS[dataset][-1] / RESNET20_FULL_MACS[dataset]
        incremental_adapt = N_ADAPT * (exit9_fraction - (1.0 - savings_m2))
        full_adapt = N_ADAPT * exit9_fraction
        row = {
            "dataset": dataset,
            "severity": 3,
            "M2": savings_m2,
            "M8b": savings_m8b,
            "gain": gain,
            "train_full_forwards": train_forwards,
            "adapt_incremental": incremental_adapt,
            "adapt_full": full_adapt,
            "payback_incremental": (incremental_adapt + train_forwards) / gain,
            "payback_full": (full_adapt + train_forwards) / gain,
        }
        paybacks.append(row)
        print(f"-> {dataset} sev 3: train {train_forwards:,.0f} fwds + {incremental_adapt:,.0f} inc adapt fwds, "
              f"gain {gain:.4f} -> payback {row['payback_incremental']:,.0f} inputs (incremental) / "
              f"{row['payback_full']:,.0f} (full)")

    pd.DataFrame(costs).to_csv(os.path.join(args.out_dir, "adaptation_cost.csv"), index=False)
    pd.DataFrame(paybacks).to_csv(os.path.join(args.out_dir, "adaptation_cost_payback.csv"), index=False)


if __name__ == "__main__":
    main()
