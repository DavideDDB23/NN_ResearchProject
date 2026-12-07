# Print all offline numbers reported in Section 1 of the final report:
#   - M1 consistency risk at severity 5
#   - M2 share of clean savings retained at severity 3 with 95% hierarchical bootstrap CI
#   - M8b median recovery (severity >= 3) and 1/4-drop recovery criterion per seed and overall
# Usage: python scripts/02_offline/summarize_offline.py

import argparse
import os

import numpy as np
import pandas as pd

from eesavings.analysis import DATASETS


def hierarchical_bootstrap(cube, clean, rng, n_boot=50000):
    # Crossed corruptions & splits shared across networks; seeds resampled within each regime.
    # Vectorized over bootstrap replicates for low Monte Carlo variance.
    n_reg, n_seeds, n_corrs, n_splits = cube.shape
    cs = rng.integers(0, n_corrs, size=(n_boot, n_corrs))
    sp = rng.integers(0, n_splits, size=(n_boot, n_splits))
    sd = rng.integers(0, n_seeds, size=(n_boot, n_reg, n_seeds))

    # Mean over resampled splits for each replicate:
    #   cube_sp: (n_boot, n_reg, n_seeds, n_corrs), clean_sp: (n_boot, n_reg, n_seeds)
    # Process in chunks to keep peak memory small.
    out = np.empty(n_boot, dtype=np.float64)
    chunk = 5000
    reg_idx = np.arange(n_reg)[None, :, None]
    for a in range(0, n_boot, chunk):
        b = min(a + chunk, n_boot)
        # Weight matrix over splits & corruptions per replicate via bincount / direct indexing
        sp_c = sp[a:b]  # (B, n_splits)
        cs_c = cs[a:b]  # (B, n_corrs)
        sd_c = sd[a:b]  # (B, n_reg, n_seeds)
        # Split weights (B, n_splits) and corruption weights (B, n_corrs)
        w_sp = np.zeros((b - a, n_splits), dtype=np.float64)
        np.add.at(w_sp, (np.arange(b - a)[:, None], sp_c), 1.0 / n_splits)
        w_cs = np.zeros((b - a, n_corrs), dtype=np.float64)
        np.add.at(w_cs, (np.arange(b - a)[:, None], cs_c), 1.0 / n_corrs)
        # cube (R, S, C, P) contracted over C and P -> (B, R, S)
        num_rs = np.einsum("rscp,bc,bp->brs", cube, w_cs, w_sp)
        den_rs = np.einsum("rsp,bp->brs", clean, w_sp)
        b_idx = np.arange(b - a)[:, None, None]
        num = num_rs[b_idx, reg_idx, sd_c].sum(axis=(1, 2))
        den = den_rs[b_idx, reg_idx, sd_c].sum(axis=(1, 2))
        out[a:b] = num / den
    return np.percentile(out, [2.5, 97.5])


def recovery_table(df, min_drop=0.01):
    runs = ["dataset", "regime", "seed", "split"]
    d = df.merge(df[df.method == "M8b"][runs].drop_duplicates(), on=runs)
    clean = d[d.method == "clean"].groupby(["dataset", "regime", "seed"]).savings.mean()
    m = d[d.method.isin(["M2", "M8b"])].groupby(
        ["dataset", "regime", "seed", "corruption", "severity", "method"]
    ).savings.mean().unstack("method").reset_index()
    m["clean"] = [clean[a, b, s] for a, b, s in zip(m.dataset, m.regime, m.seed)]
    m["drop"] = m.clean - m.M2
    m["recovery"] = np.where(m["drop"] >= min_drop, (m.M8b - m.M2) / m["drop"], np.nan)
    hard = m[(m.severity >= 3) & m.recovery.notna()]
    rows = []
    for (dataset, regime), g in hard.groupby(["dataset", "regime"]):
        groups = [(str(seed), s) for seed, s in g.groupby("seed")]
        if g.seed.nunique() > 1:
            groups.append(("all", g))
        for seed, s in groups:
            share = float((s.recovery >= 0.25).mean())
            rows.append({"dataset": dataset, "regime": regime, "seed": seed, "cases": len(s),
                         "median_recovery": float(s.recovery.median()),
                         "share_ge_quarter": share, "passes": share >= 0.5})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="outputs/offline/results.csv")
    args = parser.parse_args()
    df = pd.read_csv(args.results, dtype={"l2": str})
    df = df[(df.score == "max_softmax") & np.isclose(df.eps, 0.05)]

    print("1. M1 mean consistency risk by severity:")
    print(df[df.method == "M1"].groupby(["dataset", "severity"]).risk.mean().unstack().round(3).to_string())

    print("\n2. M2 share of clean savings retained (95% hierarchical bootstrap CI):")
    for ds in DATASETS:
        d = df[df.dataset == ds]
        clean_mat = d[d.method == "clean"].set_index(["regime", "seed", "split"]).savings.unstack("split").sort_index()
        n_reg = clean_mat.index.get_level_values("regime").nunique()
        n_seeds = clean_mat.index.get_level_values("seed").nunique()
        n_splits = clean_mat.shape[1]
        clean_arr = clean_mat.to_numpy().reshape(n_reg, n_seeds, n_splits)
        for sev in [1, 3, 5]:
            m2 = d[(d.method == "M2") & (d.severity == sev)]
            n_corrs = m2.corruption.nunique()
            cube = m2.set_index(["regime", "seed", "corruption", "split"]).savings.unstack("split").sort_index()
            cube_arr = cube.to_numpy().reshape(n_reg, n_seeds, n_corrs, n_splits)
            share = (m2.groupby(["regime", "seed"]).savings.mean().mean()
                     / d[d.method == "clean"].groupby(["regime", "seed"]).savings.mean().mean())
            lo, hi = hierarchical_bootstrap(cube_arr, clean_arr, np.random.default_rng(0))
            print(f"   {ds:8s} severity {sev}: {share:.3f} [{lo:.3f}, {hi:.3f}] ({share:.0%} [{lo:.0%}, {hi:.0%}])")

    print("\n3. M8b recovery (severity >= 3, criterion: >= 25% of drop in >= 50% of cases):")
    rec = recovery_table(df)
    print(rec[rec.seed == "all"].round(3).to_string(index=False))
    print("\n   CIFAR-10 joint_sd by seed:")
    print(rec[(rec.dataset == "cifar10") & (rec.regime == "joint_sd")].round(3).to_string(index=False))

    out_dir = os.path.dirname(args.results)
    payback_path = os.path.join(out_dir, "adaptation_cost_payback.csv")
    if os.path.exists(payback_path):
        print("\n4. M8b payback at severity 3:")
        print(pd.read_csv(payback_path)[["dataset", "M2", "M8b", "gain", "payback_incremental"]].round(3).to_string(index=False))

    oracle_path = os.path.join(out_dir, "per_input_oracle.csv")
    if os.path.exists(oracle_path):
        oracle = pd.read_csv(oracle_path).groupby("dataset").oracle_savings.mean()
        m2_s3 = df[(df.method == "M2") & (df.severity == 3)].groupby("dataset").savings.mean()
        print("\n5. Per-input oracle vs M2 savings at severity 3:")
        print(pd.DataFrame({"per_input_oracle": oracle, "M2": m2_s3}).round(3).to_string())


if __name__ == "__main__":
    main()
