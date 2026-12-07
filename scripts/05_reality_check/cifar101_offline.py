# Offline evaluation on CIFAR-10.1 (natural shift) across the 12 CIFAR-10 networks:
#   M1    clean UCB threshold on CIFAR-10.1
#   M2    UCB on one half (1,000 images), evaluated on the other half, both folds, vs matched clean 1,000-row M2
#   maps  per-class vector-scaling maps fitted on one half, gain at empirical oracle threshold on the other half
# Usage: python scripts/05_reality_check/cifar101_offline.py

import argparse

import numpy as np

from eesavings.analysis import REGIMES, SEEDS, fractions_of, load_logits
from eesavings.online import EPS, fit_diag, half_pools, restart_lambda, tables, ucb_lambda

FR = fractions_of("cifar10")


def at(logits, lam, scale=None, bias=None):
    s, p = tables(logits, scale, bias)
    above = s > lam
    e = np.where(above.any(axis=1), above.argmax(axis=1), 8)
    return 1.0 - FR[e].mean(), float((p[np.arange(len(e)), e] != p[:, 8]).mean())


def two_folds(a, b):
    m2, gain, oracle = [], [], []
    for cal, ev in [(a, b), (b, a)]:
        m2.append(at(ev, ucb_lambda(cal)))
        ones = np.ones(len(ev))
        plain = at(ev, restart_lambda(ev, ones, FR, None, None))[0]
        scale, bias, _ = fit_diag(cal)
        mapped = at(ev, restart_lambda(ev, ones, FR, scale, bias), scale, bias)[0]
        oracle.append(plain)
        gain.append(mapped - plain)
    return np.mean([x[0] for x in m2]), np.mean([x[1] for x in m2]), np.mean(oracle), np.mean(gain)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--c101-dir", default="outputs/reality_check/cifar101")
    args = parser.parse_args()

    labels = np.load(f"{args.c101_dir}/labels.npy")
    perm = np.random.default_rng(0).permutation(len(labels))
    half_a, half_b = perm[:len(perm) // 2], perm[len(perm) // 2:]
    cal_rows, stream_rows = half_pools()
    rows = []
    for regime in REGIMES:
        for seed in SEEDS:
            clean = load_logits("cifar10", regime, seed)
            shifted = np.load(f"{args.c101_dir}/{regime}_seed{seed}_logits.npy")
            lam1 = ucb_lambda(clean[cal_rows])
            m1_clean, m1_shift = at(clean[stream_rows], lam1), at(shifted, lam1)
            c = two_folds(clean[cal_rows[:1000]], clean[stream_rows[:1000]])
            q = two_folds(shifted[half_a], shifted[half_b])
            rows.append([m1_clean[0], m1_clean[1], m1_shift[0], m1_shift[1],
                         c[0], c[1], q[0], q[1], c[2], q[2], c[3], q[3]])
            print(f"{regime:8s} seed{seed}: M1 risk {m1_shift[1]:.3f}, M2 clean {c[0]:.3f} -> C10.1 {q[0]:.3f}, "
                  f"maps gain {q[3]:+.4f}", flush=True)
    r = np.array(rows)
    m = r.mean(axis=0)
    print(f"\nMean over 12 networks (eps = {EPS}):")
    print(f"  M1 clean: {m[0]:.4f} (risk {m[1]:.4f}); CIFAR-10.1: {m[2]:.4f} (risk {m[3]:.4f})")
    print(f"  M2 (1,000 cal rows) clean: {m[4]:.4f} (risk {m[5]:.4f}); CIFAR-10.1: {m[6]:.4f} (risk {m[7]:.4f}); "
          f"retained {m[6] / m[4]:.3f}")
    print(f"  Offline logit maps gain at oracle threshold: clean {m[10]:+.4f}, CIFAR-10.1 {m[11]:+.4f}")


if __name__ == "__main__":
    main()
