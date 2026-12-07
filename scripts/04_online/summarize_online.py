# Print all online results reported in Sections 3-4 of the final report:
#   1. Step shift (24 nets, 15 corruptions, sev 3 & 5): M4 steady state, M7w vs M4 & M8c + 95% two-way bootstrap CI,
#      30k net gain & payback share, M7wgd detector delay/false alarms/gap to M7w, M4h vs M4 & M7w, Freedman bound.
#   2. Return to clean & mixed corruptions (seed 0, sev 3): risk spike drop in first 5k clean inputs & full-stream net.
#   3. 4 extra corruptions: M7w net gain over 30k post-shift inputs & Freedman bound.
#   4. CIFAR-10.1 online (if outputs/online/cifar101 exists): M4 risk & net savings.
# Usage: python scripts/04_online/summarize_online.py [--dir outputs/online]

import argparse
import glob
import os

import numpy as np
import pandas as pd

from eesavings.controller import long_run_bound

CASE = ["dataset", "regime", "seed", "domain"]
KEY = CASE + ["rep"]
EPS, GAMMA, PI, BLOCK, REPS = 0.05, 2e-4, 0.05, 100, 2000


def load_csvs(folder, kind):
    files = sorted(glob.glob(f"{folder}/{kind}/*.csv"))
    frames = [pd.read_csv(f) for f in files if os.path.getsize(f) > 1]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def boot2d(table, reps=REPS, seed=0):
    a = table.to_numpy()
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for r in range(reps):
        i = rng.integers(a.shape[0], size=a.shape[0])
        j = rng.integers(a.shape[1], size=a.shape[1])
        out[r] = np.nanmean(a[np.ix_(i, j)])
    return np.percentile(out, [2.5, 97.5])


def paired_diff(s, a, b, window, col="net"):
    w = s[s.window == window].groupby(CASE + ["method"])[col].mean().unstack("method")
    d = (w[a] - w[b]).rename("d").reset_index()
    d["network"] = d.dataset + "/" + d.regime + "/" + d.seed.astype(str)
    d["severity"] = d.domain.str.split(":").str[1].astype(int)
    return d


def print_paired(s, pairs):
    for a, b, w in pairs:
        d = paired_diff(s, a, b, w)
        r = paired_diff(s, a, b, w, col="risk")
        for (ds, sev), g in d.groupby(["dataset", "severity"]):
            lo, hi = boot2d(g.pivot_table(index="network", columns="domain", values="d"))
            dr = r[(r.dataset == ds) & (r.severity == sev)].d.mean()
            print(f"   {a:5s} - {b:3s} {w:13s} {ds:8s} sev {sev}: "
                  f"{g.d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}] (pos {(g.d > 0).mean():.2f}, drisk {dr:+.4f})")


def payback_summary(folder, s, t0=10000, t1=30000):
    names = sorted({f"{r.dataset}_{r.regime}_seed{r.seed}_{r.domain.replace(':', '_')}"
                    for r in s[CASE].drop_duplicates().itertuples()})
    rows = []
    for name in names:
        c7 = np.load(f"{folder}/curves/{name}_M7w.npz")
        c4 = np.load(f"{folder}/curves/{name}_M4.npz")
        diff = np.cumsum((c4["cost"] - c7["cost"])[t0 // BLOCK:]) * BLOCK
        neg = np.flatnonzero(diff < 0)
        h = np.nan if diff[-1] <= 0 else ((neg[-1] + 1) * BLOCK if len(neg) else 0)
        rows.append({"dataset": name.split("_")[0], "severity": int(name.rsplit("_", 1)[1]),
                     "paid": not np.isnan(h), "net_gain_30k": diff[-1] / t1})
    df = pd.DataFrame(rows)
    return df.groupby(["dataset", "severity"]).agg(share_paid=("paid", "mean"),
                                                   mean_net_gain_30k=("net_gain_30k", "mean"))


def check_bound(folder, s, methods, T=40000):
    a = s[(s.window == "all") & s.method.isin(methods)].copy()
    ev = load_csvs(folder, "events")
    a["restart"] = 0.0
    if len(ev) and "kind" in ev:
        jumps = ev[ev.kind.isin(["fit", "swap", "guard_fire"])].copy()
        if len(jumps):
            jumps["drop"] = np.maximum(0.0, jumps.lam_before - jumps.lam_after)
            extra = jumps.groupby(KEY + ["method"])["drop"].sum().rename("restart_sum").reset_index()
            a = a.merge(extra, on=KEY + ["method"], how="left")
            a["restart"] = a.restart_sum.fillna(0.0)
    a["bound"] = long_run_bound(T, EPS, GAMMA, PI, 0.1) + a.restart / (GAMMA * T)
    for (ds, m), g in a.groupby(["dataset", "method"]):
        print(f"   {ds:8s} {m:5s}: mean risk {g.risk.mean():.4f} (max {g.risk.max():.4f}), "
              f"bound {g.bound.mean():.4f}, under bound {(g.risk <= g.bound).mean():.3f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="outputs/online")
    args = parser.parse_args()

    # 1. Step shift
    step_dir = f"{args.dir}/step_shift"
    s = load_csvs(step_dir, "summary")
    s["severity"] = s.domain.str.split(":").str[1].astype(int)
    print("1. STEP SHIFT (24 networks, 15 corruptions, 10 repetitions):")
    wins = ["pre", "post_last_10k", "post_all"]
    for col in ["net", "gross", "risk"]:
        t = s[s.window.isin(wins)].groupby(["dataset", "severity", "method", "window"])[col].mean().unstack("window")
        print(f"\n   {col}\n" + t[wins].round(4).to_string())

    m4_ss = s[(s.window == "post_last_10k") & (s.method == "M4")].groupby(["dataset", "severity"])[
        ["net", "gross", "risk"]].mean()
    m4_ss["net_over_gross"] = m4_ss["net"] / m4_ss["gross"]
    print("\n   M4 steady state (last 10,000 inputs; ~95% of gross retained after 5% audits):\n"
          + m4_ss.round(4).to_string())

    print("\n   Paired comparisons (95% two-way bootstrap over networks and corruptions):")
    print_paired(s, [
        ("M7w", "M4", "post_last_10k"), ("M7w", "M8c", "post_last_10k"),
        ("M7wgd", "M7w", "post_all"),
        ("M4h", "M4", "pre"), ("M4h", "M4", "post_last_10k"),
        ("M4h", "M7w", "post_all"), ("M4h", "M7w", "post_last_10k"),
    ])

    print("\n   M7w payback over 30,000 post-shift inputs:")
    print(payback_summary(step_dir, s).round(3).to_string())

    ev = load_csvs(step_dir, "events")
    st = ev[(ev.method == "M7wgd") & (ev.kind == "phase_start")]
    print(f"\n   M7wgd pre-shift false alarms: {(st.t < 10000).sum()} of {len(st)} starts")

    print("\n   Freedman long-run bound check (40,000 inputs, delta = 0.1):")
    check_bound(step_dir, s, ["M4", "M4h", "M7w", "M7wgd", "M8c"])

    # 2. Return to clean & mixed corruptions
    print("\n2. RETURN TO CLEAN & MIXED CORRUPTIONS (seed 0, severity 3, 6 repetitions):")
    for name, wins in [("return_to_clean", ["back_0_5k", "all"]), ("mixed_corruptions", ["post_all", "all"])]:
        folder = f"{args.dir}/{name}"
        sm = load_csvs(folder, "summary")
        t = sm[sm.window.isin(wins)].groupby(["dataset", "method", "window"])[["net", "risk"]].mean().unstack("window")
        print(f"\n   {name}\n" + t.round(4).to_string())
        print(f"   Freedman bound ({name}):")
        check_bound(folder, sm, ["M4", "M7w", "M7wg", "M7wgd"])

    # 3. 4 extra corruptions
    ext_dir = f"{args.dir}/extra_corruptions"
    se = load_csvs(ext_dir, "summary")
    se["severity"] = se.domain.str.split(":").str[1].astype(int)
    print("\n3. FOUR EXTRA CORRUPTIONS (24 networks, 10 repetitions):")
    print(payback_summary(ext_dir, se).round(3).to_string())
    check_bound(ext_dir, se, ["M4", "M7w", "M8c"])

    # 4. CIFAR-10.1 online (optional, present once cifar101 online run is executed)
    c101_dir = f"{args.dir}/cifar101"
    if os.path.isdir(f"{c101_dir}/summary"):
        sc = load_csvs(c101_dir, "summary")
        t = sc[sc.window.isin(["post_last_10k", "post_all"])].groupby(["method", "window"])[["net", "risk"]].mean().unstack("window")
        print("\n4. CIFAR-10.1 ONLINE (12 CIFAR-10 networks, 10 repetitions):")
        print(t.round(4).to_string())
        check_bound(c101_dir, sc, ["M4"])


if __name__ == "__main__":
    main()
