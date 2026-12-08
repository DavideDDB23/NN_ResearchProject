"""Reproduce the upstream Fast yet Safe risk-control experiment on precomputed ImageNet logits.

Writes `fys_reproduction.csv`, `models.json`, and `fys_reproduction.png` using
100 random calibration/test trials (`N_CAL = 100`, `DELTA = 0.1`) by default.
"""

import argparse
import json
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from eesavings.data import read_img_cls_data
from eesavings.fys import get_acc_per_exit, get_preds_per_exit, losses_and_exits, rc_main_fast

DATA_DIR = "data/fys"
MODELS = ["msdnet", "dvit", "l2wden", "dynperc"]
RISK_TYPES = ["prediction-consistency", "prediction-gt-gap", "confidence-brier", "confidence-brier-top-pred"]
RCP_TYPES = ["ucb-wsr", "crc"]
# Descending threshold grid from 1.0 to 0.0 in steps of 0.01, matching the upstream protocol.
LAMBDAS = np.arange(0.0, 1.001, 0.01)[::-1]
EPSILONS = np.arange(0.01, 0.51, 0.01)
DELTA = 0.1
N_CAL = 100


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--models", nargs="+", default=MODELS)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    out_dir = args.out_dir or f"outputs/fys/trials{args.trials}"
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    model_info = {}

    for model in args.models:
        logits, targets = read_img_cls_data(DATA_DIR, model, "imagenet")
        n_exits = logits.shape[1]
        accuracies = get_acc_per_exit(get_preds_per_exit(logits), targets)
        model_info[model] = {
            "n_exits": n_exits,
            "acc_per_exit": [round(float(accuracy), 4) for accuracy in accuracies],
        }
        print(model, "exits:", n_exits, "accuracy per exit:", np.round(accuracies, 3))

        for risk_type in RISK_TYPES:
            start = time.time()
            losses, exits = losses_and_exits(logits, targets, LAMBDAS, risk_type)
            mean_exit = exits.mean(axis=1)
            # Squared-error Brier loss on probabilities lies in [0, 2]; binary criteria lie in [0, 1].
            loss_bound = 2 if "brier" in risk_type else 1
            test_risk, eff_gains, _, lam_ids = rc_main_fast(
                losses, mean_exit, EPSILONS, RCP_TYPES, loss_bound=loss_bound,
                n_trials=args.trials, n_cal=N_CAL, delta=DELTA)

            for rcp in RCP_TYPES:
                risk = np.array(test_risk[rcp])
                efficiency = np.array(eff_gains[rcp])
                for eps_index, eps in enumerate(EPSILONS):
                    rows.append({
                        "model": model,
                        "risk_type": risk_type,
                        "rcp": rcp,
                        "eps": round(eps, 2),
                        "test_risk_mean": risk[:, eps_index].mean(),
                        "test_risk_std": risk[:, eps_index].std(),
                        "violation_rate": (risk[:, eps_index] > eps).mean(),
                        "mean_exit": efficiency[:, eps_index].mean(),
                        "savings_uniform_cost": 1 - efficiency[:, eps_index].mean() / n_exits,
                        "lambda_median": np.median(LAMBDAS[lam_ids[rcp][:, eps_index]]),
                    })
            print(f"  {risk_type}: {time.time() - start:.0f}s")

    table = pd.DataFrame(rows)
    table.to_csv(f"{out_dir}/fys_reproduction.csv", index=False)
    with open(f"{out_dir}/models.json", "w") as f:
        json.dump(model_info, f, indent=2)

    fig, axes = plt.subplots(2, len(RISK_TYPES), figsize=(16, 6.5), sharex=True)
    colors = {"msdnet": "tab:blue", "dvit": "tab:orange", "l2wden": "tab:green", "dynperc": "tab:red"}
    styles = {"ucb-wsr": "-", "crc": "--"}
    for col_index, risk_type in enumerate(RISK_TYPES):
        for model in args.models:
            for rcp in RCP_TYPES:
                subset = table[(table.model == model) & (table.risk_type == risk_type) & (table.rcp == rcp)]
                axes[0, col_index].plot(subset.eps, subset.test_risk_mean, styles[rcp],
                                        color=colors[model], label=f"{model} {rcp}")
                axes[1, col_index].plot(subset.eps, subset.mean_exit / model_info[model]["n_exits"],
                                        styles[rcp], color=colors[model])
        axes[0, col_index].plot([0, 0.5], [0, 0.5], color="grey", lw=0.8)
        axes[0, col_index].set_title(risk_type)
        axes[1, col_index].set_xlabel("eps")
    axes[0, 0].set_ylabel("test risk")
    axes[1, 0].set_ylabel("mean exit / L")
    axes[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(f"{out_dir}/fys_reproduction.png", dpi=150)
    plt.close(fig)

    ucb = table[table.rcp == "ucb-wsr"]
    print(f"\nUCB violation rate over eps (mean and max, delta={DELTA}):")
    print(ucb.groupby(["model", "risk_type"]).violation_rate.agg(["mean", "max"]).round(3).to_string())
    print("\nsaved in", out_dir)


if __name__ == "__main__":
    main()
