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

from eesavings.adaptation import L2_GRID, fit_head_counted, head_weights, split_by_exit
from eesavings.analysis import load_logits, make_splits, run_dir
from eesavings.models import FEATURE_DIMS
from eesavings.savings import RESNET20_EXIT_MACS, RESNET20_FULL_MACS

DOMAINS = [("frost", 3), ("gaussian_noise", 3), ("jpeg_compression", 3)]
N_ADAPT, N_HEADS_ROWS = 4000, 3000


def domain_cost(dataset, regime, corruption, severity):
    d = run_dir(dataset, regime, 0)
    rows = make_splits(1)[0][0][:N_HEADS_ROWS]
    logits = load_logits(dataset, regime, 0, corruption, severity)
    features = np.asarray(
        np.load(os.path.join(d, "preds", "cifar_c", f"{corruption}_features.npy"), mmap_mode="r")[severity - 1]
    )
    weights, biases = head_weights(torch.load(os.path.join(d, "model.pt"), map_location="cpu", weights_only=True))
    teacher = F.softmax(torch.as_tensor(logits[rows, -1], dtype=torch.float32), dim=1)
    start = time.time()
    evals = []
    for x, w0, b0 in zip(split_by_exit(features[rows]), weights, biases):
        x = torch.as_tensor(x)
        for l2 in L2_GRID:
            _, _, count = fit_head_counted(x, teacher, w0, b0, l2)
            evals.append(count)
    dims = np.repeat(FEATURE_DIMS, len(L2_GRID))
    macs = sum(e * 2 * len(rows) * dim * logits.shape[2] for e, dim in zip(evals, dims))
    return {"dataset": dataset, "regime": regime, "corruption": corruption, "severity": severity,
            "evals_total": sum(evals), "macs": macs,
            "train_full_forwards": macs / RESNET20_FULL_MACS[dataset], "seconds": time.time() - start}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="outputs/offline/results.csv")
    parser.add_argument("--out-dir", default="outputs/offline")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    torch.set_num_threads(1)

    df = pd.read_csv(args.results, dtype={"l2": str})
    ms = df[(df.seed == 0) & df.split.isin([0, 1, 2]) & (df.severity == 3)]
    costs, paybacks = [], []
    for dataset in ["cifar10", "cifar100"]:
        for corruption, severity in DOMAINS:
            c = domain_cost(dataset, "joint", corruption, severity)
            costs.append(c)
            print(f"{dataset} {corruption} sev {severity}: {c['evals_total']} evals, "
                  f"{c['train_full_forwards']:,.0f} full forwards ({c['seconds']:.1f}s)")
        train_fwd = float(np.mean([c["train_full_forwards"] for c in costs if c["dataset"] == dataset]))
        g = ms[ms.dataset == dataset]
        s_m2 = float(g[g.method == "M2"].savings.mean())
        s_m8b = float(g[g.method == "M8b"].savings.mean())
        gain = s_m8b - s_m2
        c9 = RESNET20_EXIT_MACS[dataset][-1] / RESNET20_FULL_MACS[dataset]
        inc = N_ADAPT * (c9 - (1.0 - s_m2))
        full_fwd = N_ADAPT * c9
        row = {"dataset": dataset, "severity": 3, "M2": s_m2, "M8b": s_m8b, "gain": gain,
               "train_full_forwards": train_fwd, "adapt_incremental": inc, "adapt_full": full_fwd,
               "payback_incremental": (inc + train_fwd) / gain, "payback_full": (full_fwd + train_fwd) / gain}
        paybacks.append(row)
        print(f"-> {dataset} sev 3: train {train_fwd:,.0f} fwds + {inc:,.0f} inc adapt fwds, gain {gain:.4f} "
              f"-> payback {row['payback_incremental']:,.0f} inputs (incremental) / {row['payback_full']:,.0f} (full)")

    pd.DataFrame(costs).to_csv(os.path.join(args.out_dir, "adaptation_cost.csv"), index=False)
    pd.DataFrame(paybacks).to_csv(os.path.join(args.out_dir, "adaptation_cost_payback.csv"), index=False)


if __name__ == "__main__":
    main()
