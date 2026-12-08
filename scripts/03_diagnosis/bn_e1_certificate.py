# Effect of consistency vs harmful-disagreement (E1) certificates on BatchNorm adaptation.
# Reads BN-adapted logits cached by bn_vs_heads.py (seed 0, joint and joint_sd, split 0, severities 3 and 5).
# Usage: python scripts/03_diagnosis/bn_e1_certificate.py

import argparse
import glob
import os

import numpy as np
import pandas as pd

from eesavings.analysis import CIFAR_DIR, exits_all_lambdas, fractions_of, make_splits, ucb_index_fast
from eesavings.fys import softmax

EPS, DELTA = 0.05, 0.1


def eval_certificate(logits, labels, cal_rows, eval_rows, fractions):
    # Compare UCB calibration on consistency (cons) vs oracle harmful disagreement (e1 = disagree & exit 9 right)
    predictions = logits.argmax(axis=2)
    confidences = softmax(logits, axis=-1).max(axis=2)
    exits = exits_all_lambdas(confidences)
    exit_predictions = predictions[np.arange(len(labels))[None, :], exits - 1]
    disagree = exit_predictions != predictions[:, -1][None, :]
    right_exit9 = predictions[:, -1][None, :] == labels[None, :]
    losses = {
        "cons": disagree.astype(np.float64),
        "e1": (disagree & right_exit9).astype(np.float64),
    }
    results = {}
    for name, loss in losses.items():
        threshold_index = ucb_index_fast(loss[:, cal_rows], EPS, DELTA)
        chosen_exits = exits[threshold_index, eval_rows]
        results[name] = {
            "sav": float(1.0 - fractions[chosen_exits - 1].mean()),
            "acc_sys": float((predictions[eval_rows, chosen_exits - 1] == labels[eval_rows]).mean()),
            "acc9": float((predictions[eval_rows, -1] == labels[eval_rows]).mean()),
            "cons": float(losses["cons"][threshold_index, eval_rows].mean()),
            "E1": float(losses["e1"][threshold_index, eval_rows].mean()),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache-dir", default="outputs/diagnosis/bn_vs_heads/cache_bn")
    parser.add_argument("--cifar-dir", default=CIFAR_DIR)
    parser.add_argument("--out", default="outputs/diagnosis/bn_e1.csv")
    args = parser.parse_args()

    _, cal_rows, eval_rows = make_splits(5)[0]
    rows = []
    for path in sorted(glob.glob(f"{args.cache_dir}/*_logits.npy")):
        base = os.path.basename(path).replace("_logits.npy", "")
        dataset, rest = base.split("_", 1)
        regime, corruption_and_sev = rest.split("_seed0_", 1)
        corruption, severity_text = corruption_and_sev.replace("_split0", "").rsplit("_sev", 1)
        severity = int(severity_text)
        preds_dir = f"{args.cifar_dir}/{dataset}/{regime}/seed0/preds"
        labels = np.load(f"{preds_dir}/test_labels.npy")
        source_logits = np.asarray(np.load(f"{preds_dir}/cifar_c/{corruption}_logits.npy", mmap_mode="r")[severity - 1])
        bn_logits = np.load(path)
        fractions = fractions_of(dataset)
        for tag, logits in [("source", source_logits), ("bn", bn_logits)]:
            evaluated = eval_certificate(logits, labels, cal_rows, eval_rows, fractions)
            for loss_name, values in evaluated.items():
                rows.append({
                    "dataset": dataset,
                    "regime": regime,
                    "corruption": corruption,
                    "severity": severity,
                    "adapt": tag,
                    "loss": loss_name,
                    **values,
                })

    table = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    table.to_csv(args.out, index=False)
    summary = table.groupby(["dataset", "severity", "loss", "adapt"])[["sav", "acc_sys", "acc9"]].mean()
    print(summary.round(3).unstack("adapt").to_string())


if __name__ == "__main__":
    main()
