# Print all offline numbers reported in Section 1 of the final report:
#   1. M1 mean consistency risk by severity (up to 0.127 / 0.070 at severity 5)
#   2. M2 share of clean savings retained at severity 3 with 95% hierarchical bootstrap CI
#   3. M8b median recovery (severity >= 3) and 1/4-drop criterion per seed and overall
#   4. M8b compute payback at severity 3 (if adaptation_cost_payback.csv exists)
#   5. Per-input oracle vs M2 savings at severity 3 (if per_input_oracle.csv exists)
# Usage: python scripts/02_offline/summarize_offline.py

import argparse
import os

import numpy as np
import pandas as pd

from eesavings.analysis import DATASETS


def hierarchical_bootstrap(cube, clean, rng, n_boot=50000):
    # Crossed corruptions & splits shared across networks; seeds resampled within each regime.
    # Vectorized over bootstrap replicates for low Monte Carlo variance.
    n_regimes, n_seeds, n_corruptions, n_splits = cube.shape
    corruption_draws = rng.integers(0, n_corruptions, size=(n_boot, n_corruptions))
    split_draws = rng.integers(0, n_splits, size=(n_boot, n_splits))
    seed_draws = rng.integers(0, n_seeds, size=(n_boot, n_regimes, n_seeds))

    # Mean over resampled splits for each replicate, processed in chunks to keep memory small.
    ratios = np.empty(n_boot, dtype=np.float64)
    chunk_size = 5000
    regime_index = np.arange(n_regimes)[None, :, None]
    for start in range(0, n_boot, chunk_size):
        end = min(start + chunk_size, n_boot)
        batch_size = end - start
        split_batch = split_draws[start:end]
        corruption_batch = corruption_draws[start:end]
        seed_batch = seed_draws[start:end]
        split_weights = np.zeros((batch_size, n_splits), dtype=np.float64)
        np.add.at(split_weights, (np.arange(batch_size)[:, None], split_batch), 1.0 / n_splits)
        corruption_weights = np.zeros((batch_size, n_corruptions), dtype=np.float64)
        np.add.at(corruption_weights, (np.arange(batch_size)[:, None], corruption_batch), 1.0 / n_corruptions)
        numerator_per_network = np.einsum("rscp,bc,bp->brs", cube, corruption_weights, split_weights)
        denominator_per_network = np.einsum("rsp,bp->brs", clean, split_weights)
        batch_index = np.arange(batch_size)[:, None, None]
        numerator = numerator_per_network[batch_index, regime_index, seed_batch].sum(axis=(1, 2))
        denominator = denominator_per_network[batch_index, regime_index, seed_batch].sum(axis=(1, 2))
        ratios[start:end] = numerator / denominator
    return np.percentile(ratios, [2.5, 97.5])


def recovery_table(results, min_drop=0.01):
    # Share of the M2 drop (clean - M2) recovered by M8b on matched splits, ignoring negligible drops (< 1%).
    run_keys = ["dataset", "regime", "seed", "split"]
    matched = results.merge(results[results.method == "M8b"][run_keys].drop_duplicates(), on=run_keys)
    clean_means = matched[matched.method == "clean"].groupby(["dataset", "regime", "seed"]).savings.mean()
    paired = matched[matched.method.isin(["M2", "M8b"])].groupby(
        ["dataset", "regime", "seed", "corruption", "severity", "method"]
    ).savings.mean().unstack("method").reset_index()
    paired["clean"] = [
        clean_means[dataset, regime, seed]
        for dataset, regime, seed in zip(paired.dataset, paired.regime, paired.seed)
    ]
    paired["drop"] = paired.clean - paired.M2
    paired["recovery"] = np.where(paired["drop"] >= min_drop, (paired.M8b - paired.M2) / paired["drop"], np.nan)
    severe = paired[(paired.severity >= 3) & paired.recovery.notna()]
    rows = []
    for (dataset, regime), group in severe.groupby(["dataset", "regime"]):
        subgroups = [(str(seed), seed_group) for seed, seed_group in group.groupby("seed")]
        if group.seed.nunique() > 1:
            subgroups.append(("all", group))
        for seed_label, seed_group in subgroups:
            share = float((seed_group.recovery >= 0.25).mean())
            rows.append({
                "dataset": dataset,
                "regime": regime,
                "seed": seed_label,
                "cases": len(seed_group),
                "median_recovery": float(seed_group.recovery.median()),
                "share_ge_quarter": share,
                "passes": share >= 0.5,
            })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="outputs/offline/results.csv")
    args = parser.parse_args()
    results = pd.read_csv(args.results, dtype={"l2": str})
    results = results[(results.score == "max_softmax") & np.isclose(results.eps, 0.05)]

    print("1. M1 mean consistency risk by severity:")
    print(results[results.method == "M1"].groupby(["dataset", "severity"]).risk.mean().unstack().round(3).to_string())

    print("\n2. M2 share of clean savings retained (95% hierarchical bootstrap CI):")
    for dataset in DATASETS:
        subset = results[results.dataset == dataset]
        clean_table = (
            subset[subset.method == "clean"]
            .set_index(["regime", "seed", "split"])
            .savings.unstack("split")
            .sort_index()
        )
        n_regimes = clean_table.index.get_level_values("regime").nunique()
        n_seeds = clean_table.index.get_level_values("seed").nunique()
        n_splits = clean_table.shape[1]
        clean_array = clean_table.to_numpy().reshape(n_regimes, n_seeds, n_splits)
        for severity in [1, 3, 5]:
            m2 = subset[(subset.method == "M2") & (subset.severity == severity)]
            n_corruptions = m2.corruption.nunique()
            cube = m2.set_index(["regime", "seed", "corruption", "split"]).savings.unstack("split").sort_index()
            cube_array = cube.to_numpy().reshape(n_regimes, n_seeds, n_corruptions, n_splits)
            share = (m2.groupby(["regime", "seed"]).savings.mean().mean()
                     / subset[subset.method == "clean"].groupby(["regime", "seed"]).savings.mean().mean())
            low, high = hierarchical_bootstrap(cube_array, clean_array, np.random.default_rng(0))
            print(f"   {dataset:8s} severity {severity}: {share:.3f} [{low:.3f}, {high:.3f}] "
                  f"({share:.0%} [{low:.0%}, {high:.0%}])")

    print("\n3. M8b recovery (severity >= 3, criterion: >= 25% of drop in >= 50% of cases):")
    recovery = recovery_table(results)
    print(recovery[recovery.seed == "all"].round(3).to_string(index=False))
    print("\n   CIFAR-10 joint_sd by seed:")
    print(recovery[(recovery.dataset == "cifar10") & (recovery.regime == "joint_sd")].round(3).to_string(index=False))

    out_dir = os.path.dirname(args.results)
    payback_path = os.path.join(out_dir, "adaptation_cost_payback.csv")
    if os.path.exists(payback_path):
        print("\n4. M8b payback at severity 3:")
        payback = pd.read_csv(payback_path)[["dataset", "M2", "M8b", "gain", "payback_incremental"]]
        print(payback.round(3).to_string(index=False))

    oracle_path = os.path.join(out_dir, "per_input_oracle.csv")
    if os.path.exists(oracle_path):
        oracle = pd.read_csv(oracle_path).groupby("dataset").oracle_savings.mean()
        m2_sev3 = results[(results.method == "M2") & (results.severity == 3)].groupby("dataset").savings.mean()
        print("\n5. Per-input oracle vs M2 savings at severity 3:")
        print(pd.DataFrame({"per_input_oracle": oracle, "M2": m2_sev3}).round(3).to_string())


if __name__ == "__main__":
    main()
