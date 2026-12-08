# Offline analysis and base-rate disagreement check on the ImageNet Colab tables (outputs/reality_check/imagenet/).
# Evaluates clean ImageNet val and the 4 ImageNet-C severity-3 corruptions: clean savings, M1/M2 risk & savings,
# exit-8 held-out train vs val accuracy, and P(dis | exit 9 wrong) / P(dis | exit 9 right) at M2 (0.83 / 0.77).
# Usage: python scripts/05_reality_check/imagenet_analysis.py

import argparse
import json
import os

import numpy as np

from eesavings.analysis import LAMBDAS, ucb_index_fast

EPS, DELTA = 0.05, 0.1
DOMAINS = ["clean", "defocus_blur_3", "fog_3", "gaussian_noise_3", "jpeg_compression_3"]


def exits_of(scores, threshold):
    # First 0-based exit (0..7) with score > threshold, or 8 (exit 9) if none exceeds it
    above = scores > threshold
    return np.where(above.any(axis=1), above.argmax(axis=1), 8)


def consistency_grid(scores, predictions):
    # Binary consistency loss (exit used != exit 9) over every threshold in LAMBDAS: (K, N)
    grid = np.empty((len(LAMBDAS), len(scores)), dtype=np.float64)
    for threshold_index, threshold in enumerate(LAMBDAS):
        exits = exits_of(scores, threshold)
        grid[threshold_index] = predictions[np.arange(len(exits)), exits] != predictions[:, 8]
    return grid


def evaluate_at(scores, predictions, labels, threshold, mac_fractions):
    # Compute savings, consistency risk, E1 harmful share, exit-9 accuracy, and disagreement-rate ratio at one threshold
    exits = exits_of(scores, threshold)
    used_predictions = predictions[np.arange(len(exits)), exits]
    right_exit9 = predictions[:, 8] == labels
    disagree = used_predictions != predictions[:, 8]
    harmful = disagree & (used_predictions != labels) & right_exit9
    histogram = np.bincount(exits, minlength=9) / len(exits)
    if right_exit9.any() and (~right_exit9).any():
        dis_ratio = float(disagree[~right_exit9].mean() / max(disagree[right_exit9].mean(), 1e-12))
    else:
        dis_ratio = float("nan")
    return {
        "savings": 1.0 - float(histogram @ mac_fractions),
        "risk": float(disagree.mean()),
        "share_e1": float(harmful.sum() / max(disagree.sum(), 1)),
        "acc9": float(right_exit9.mean()),
        "dis_ratio": dis_ratio,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="outputs/reality_check/imagenet")
    args = parser.parse_args()

    with open(os.path.join(args.dir, "mac_fractions.json")) as f:
        mac_fractions = np.array(json.load(f))
    with open(os.path.join(args.dir, "heads_log.json")) as f:
        heads_log = json.load(f)
    with open(os.path.join(args.dir, "summary_clean.json")) as f:
        clean_summary = json.load(f)
    print(f"Exit 8 accuracy: held-out head-train {heads_log[-1]['held_out_accuracy']:.3f} -> "
          f"ImageNet val {clean_summary['accuracy_per_exit'][7]:.3f}\n")

    # Load clean and the 4 ImageNet-C domains, splitting each 50/50 into calibration and evaluation folds
    tables_dir = os.path.join(args.dir, "tables")
    domains = {}
    for name in DOMAINS:
        path = os.path.join(tables_dir, f"{name}.npz")
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing ImageNet table: {path}")
        with np.load(path) as table:
            scores = table["scores"].astype(np.float32)
            preds = table["preds"].astype(np.int64)
            labels = table["labels"]
        order = np.random.default_rng(0).permutation(len(labels))
        half = len(order) // 2
        domains[name] = {
            "cal": (scores[order[:half]], preds[order[:half]], labels[order[:half]]),
            "eval": (scores[order[half:]], preds[order[half:]], labels[order[half:]]),
        }

    # M1 calibrates lambda once on clean cal; M2 recalibrates lambda on each domain's own cal half
    clean_cal_scores, clean_cal_preds, _ = domains["clean"]["cal"]
    threshold_m1 = float(LAMBDAS[ucb_index_fast(consistency_grid(clean_cal_scores, clean_cal_preds), EPS, DELTA)])
    print(f"{'domain':18s} {'M1 sav':>8s} {'M1 risk':>8s} {'M2 sav':>8s} {'M2 risk':>8s} "
          f"{'E1 share':>9s} {'acc 9':>7s} {'P(dis|9w)/P(dis|9r)':>20s}")
    for name in DOMAINS:
        cal_scores, cal_preds, _ = domains[name]["cal"]
        threshold_m2 = float(LAMBDAS[ucb_index_fast(consistency_grid(cal_scores, cal_preds), EPS, DELTA)])
        eval_scores, eval_preds, eval_labels = domains[name]["eval"]
        metrics_m1 = evaluate_at(eval_scores, eval_preds, eval_labels, threshold_m1, mac_fractions)
        metrics_m2 = evaluate_at(eval_scores, eval_preds, eval_labels, threshold_m2, mac_fractions)
        print(f"{name:18s} {metrics_m1['savings']:8.4f} {metrics_m1['risk']:8.4f} "
              f"{metrics_m2['savings']:8.4f} {metrics_m2['risk']:8.4f} "
              f"{metrics_m2['share_e1']:9.3f} {metrics_m2['acc9']:7.3f} {metrics_m2['dis_ratio']:20.2f}")


if __name__ == "__main__":
    main()
