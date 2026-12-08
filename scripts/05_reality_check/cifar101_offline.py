# Offline evaluation on CIFAR-10.1 (natural shift) across the 12 CIFAR-10 networks:
#   M1    clean UCB threshold applied to CIFAR-10.1
#   M2    UCB on one half (1,000 images), evaluated on the other half, both folds, against the same protocol on
#         1,000 + 1,000 clean images
#   maps  per-class vector scaling fitted on one half, gain at the empirical oracle threshold on the other half
# Usage: python scripts/05_reality_check/cifar101_offline.py

import argparse

import numpy as np

from eesavings.analysis import REGIMES, SEEDS, fractions_of, load_logits
from eesavings.online import EPS, fit_vector_scaling, half_pools, restart_lambda, tables, ucb_lambda

FRACTIONS = fractions_of("cifar10")


def savings_and_risk(logits, threshold, scale=None, bias=None):
    # Savings (1 - mean cost fraction) and consistency risk (disagreement with exit 9) at one threshold
    scores, predictions = tables(logits, scale, bias)
    above = scores > threshold
    exits = np.where(above.any(axis=1), above.argmax(axis=1), 8)
    disagree = predictions[np.arange(len(exits)), exits] != predictions[:, 8]
    return 1.0 - FRACTIONS[exits].mean(), float(disagree.mean())


def two_folds(half_a, half_b):
    # Calibrates on one half and evaluates on the other, in both directions. Returns the M2 savings and risk and the
    # savings gained by the maps at the oracle threshold (largest savings with empirical risk <= EPS)
    m2_savings, m2_risks, map_gains = [], [], []
    for calibration, evaluation in [(half_a, half_b), (half_b, half_a)]:
        savings, risk = savings_and_risk(evaluation, ucb_lambda(calibration))
        m2_savings.append(savings)
        m2_risks.append(risk)
        uniform = np.ones(len(evaluation))
        plain = savings_and_risk(evaluation, restart_lambda(evaluation, uniform, FRACTIONS, None, None))[0]
        scale, bias, _ = fit_vector_scaling(calibration)
        oracle_threshold = restart_lambda(evaluation, uniform, FRACTIONS, scale, bias)
        mapped = savings_and_risk(evaluation, oracle_threshold, scale, bias)[0]
        map_gains.append(mapped - plain)
    return np.mean(m2_savings), np.mean(m2_risks), np.mean(map_gains)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cifar101-dir", default="outputs/reality_check/cifar101")
    args = parser.parse_args()

    labels = np.load(f"{args.cifar101_dir}/labels.npy")
    order = np.random.default_rng(0).permutation(len(labels))
    half_a, half_b = order[:len(order) // 2], order[len(order) // 2:]
    calibration_rows, stream_rows = half_pools()
    results = []
    for regime in REGIMES:
        for seed in SEEDS:
            clean = load_logits("cifar10", regime, seed)
            shifted = np.load(f"{args.cifar101_dir}/{regime}_seed{seed}_logits.npy")
            m1_threshold = ucb_lambda(clean[calibration_rows])
            m1_clean = savings_and_risk(clean[stream_rows], m1_threshold)
            m1_shifted = savings_and_risk(shifted, m1_threshold)
            folds_clean = two_folds(clean[calibration_rows[:1000]], clean[stream_rows[:1000]])
            folds_shifted = two_folds(shifted[half_a], shifted[half_b])
            results.append([*m1_clean, *m1_shifted, folds_clean[0], folds_clean[1], folds_shifted[0],
                            folds_shifted[1], folds_clean[2], folds_shifted[2]])
            print(f"{regime:8s} seed{seed}: M1 risk {m1_shifted[1]:.3f}, M2 clean {folds_clean[0]:.3f} -> "
                  f"C10.1 {folds_shifted[0]:.3f}, maps gain {folds_shifted[2]:+.4f}", flush=True)

    (m1_clean_savings, m1_clean_risk, m1_shifted_savings, m1_shifted_risk,
     m2_clean_savings, m2_clean_risk, m2_shifted_savings, m2_shifted_risk,
     gain_clean, gain_shifted) = np.array(results).mean(axis=0)
    print(f"\nMean over 12 networks (eps = {EPS}):")
    print(f"  M1 clean: {m1_clean_savings:.4f} (risk {m1_clean_risk:.4f}); "
          f"CIFAR-10.1: {m1_shifted_savings:.4f} (risk {m1_shifted_risk:.4f})")
    print(f"  M2 (1,000 cal rows) clean: {m2_clean_savings:.4f} (risk {m2_clean_risk:.4f}); "
          f"CIFAR-10.1: {m2_shifted_savings:.4f} (risk {m2_shifted_risk:.4f}); "
          f"retained {m2_shifted_savings / m2_clean_savings:.3f}")
    print(f"  Offline logit maps gain at oracle threshold: clean {gain_clean:+.4f}, CIFAR-10.1 {gain_shifted:+.4f}")


if __name__ == "__main__":
    main()
