"""Compute accuracy-compute frontiers of the four training regimes for Figure 3.

Evaluates all 24 models on clean data and severities 3 and 5, interpolating
system accuracy at fixed MAC savings levels `0.1..0.5`.
"""

import argparse
import os

import numpy as np
import pandas as pd

from eesavings.analysis import CIFAR_DIR, all_runs, exits_all_lambdas, fractions_of, load_labels, load_logits
from eesavings.data import CORRUPTIONS
from eesavings.fys import softmax

LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5]


def frontier(logits, labels, fractions):
    """Sweep `LAMBDAS` and linearly interpolate system accuracy at fixed MAC savings `LEVELS`."""
    predictions = logits.argmax(axis=2)
    confidences = softmax(logits, axis=-1).max(axis=2)
    exits = exits_all_lambdas(confidences)
    exit_predictions = predictions[np.arange(len(labels))[None, :], exits - 1]
    accuracy = (exit_predictions == labels[None, :]).mean(axis=1)
    savings = 1.0 - fractions[exits - 1].mean(axis=1)
    order = np.argsort(savings)
    sorted_savings = savings[order]
    sorted_accuracy = accuracy[order]
    # Return NaN outside the achieved savings range instead of extrapolating flat endpoints.
    result = {
        f"acc@{level}": float(np.interp(level, sorted_savings, sorted_accuracy, left=np.nan, right=np.nan))
        for level in LEVELS
    }
    result["acc9"] = float((predictions[:, -1] == labels).mean())
    result["max_sav"] = float(sorted_savings.max())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar-dir", default=CIFAR_DIR)
    parser.add_argument("--out", default="outputs/diagnosis/frontier.csv")
    args = parser.parse_args()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    rows = []
    for dataset, regime, seed in all_runs():
        labels = load_labels(dataset, regime, seed, args.cifar_dir)
        fractions = fractions_of(dataset)
        rows.append({
            "dataset": dataset,
            "regime": regime,
            "seed": f"seed{seed}",
            "corruption": "clean",
            "severity": 0,
            **frontier(load_logits(dataset, regime, seed, cifar_dir=args.cifar_dir), labels, fractions),
        })
        for corruption in CORRUPTIONS:
            for severity in [3, 5]:
                logits = load_logits(dataset, regime, seed, corruption, severity, args.cifar_dir)
                rows.append({
                    "dataset": dataset,
                    "regime": regime,
                    "seed": f"seed{seed}",
                    "corruption": corruption,
                    "severity": severity,
                    **frontier(logits, labels, fractions),
                })
        print(f"done {dataset}/{regime}/seed{seed}", flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    print(f"saved {args.out} ({len(table)} rows)")


if __name__ == "__main__":
    main()
