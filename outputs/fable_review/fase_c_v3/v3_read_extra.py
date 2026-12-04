# Phase C v3 (outputs/fable_review/fase_c_v3/SPEC.md): readings that c_read.py and c_variants_read.py do not print.
#   1. when the fits happen: share before t_switch (the maps never see the evaluation pool) by folder and method
#   2. M7w against M8c (oracle maps with the same controller) and against M4, last 10,000 inputs, two-way bootstrap
#   3. M7w against M4 by regime, last 10,000 inputs
#   4. the controller without the clip: share of runs whose lambda goes above 1 (curves, mean over repetitions)
#   5. the guard of M7wg on the jump, return and mixed streams (fires, false alarms, savings and risk)
# It only prints. Usage (from the repository root):
#   python outputs/fable_review/fase_c_v3/v3_read_extra.py > outputs/fable_review/fase_c_v3/read_extra.txt

import glob
import os

import numpy as np
import pandas as pd

V3 = "outputs/fable_review/fase_c_v3"
CASE = ["dataset", "regime", "seed", "domain"]
KEY = CASE + ["rep"]
REPS = 2000


def load(folder, kind):
    files = sorted(glob.glob(f"{V3}/{folder}/{kind}/*.csv"))
    return pd.concat([pd.read_csv(f) for f in files if os.path.getsize(f) > 0], ignore_index=True)


def boot(table, reps=REPS, seed=0):
    # two-way bootstrap of the mean over networks (rows) and domains (columns)
    a = table.to_numpy()
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for r in range(reps):
        i, j = rng.integers(a.shape[0], size=a.shape[0]), rng.integers(a.shape[1], size=a.shape[1])
        out[r] = np.nanmean(a[np.ix_(i, j)])
    return np.percentile(out, [2.5, 97.5])


def paired(s, a, b, window="post_last_10k", col="net"):
    # per (network, domain): mean over repetitions of method a minus method b
    w = s[s.window == window].groupby(CASE + ["method"])[col].mean().unstack("method")
    d = (w[a] - w[b]).rename("d").reset_index()
    d["network"] = d.dataset + "/" + d.regime + "/" + d.seed.astype(str)
    return d


def fits():
    print("1. Fits: share before t_switch (the stream moves to the evaluation pool), and inputs after the shift")
    for folder in ["main", "confirm", "variants"]:
        ev = load(folder, "events")
        f = ev[ev.kind == "fit"].copy()
        f["since_shift"] = f.t - 10000
        t = f.groupby(["dataset", "method"]).agg(fits=("t", "size"), before_switch=("before_switch", "mean"),
                                                 median_since_shift=("since_shift", "median"),
                                                 p90_since_shift=("since_shift", lambda x: np.quantile(x, 0.9)))
        print(f"\n   {folder}\n", t.round(3).to_string())


def oracle():
    print("\n2. Last 10,000 inputs, net savings: M7w - M8c and M7w - M4 (mean over cases, two-way bootstrap)")
    for folder in ["main", "confirm"]:
        s = load(folder, "summary")
        for b in ["M8c", "M4"]:
            d = paired(s, "M7w", b)
            d["severity"] = d.domain.str.split(":").str[1].astype(int)
            for (dataset, sev), g in d.groupby(["dataset", "severity"]):
                lo, hi = boot(g.pivot_table(index="network", columns="domain", values="d"))
                print(f"   {folder} {dataset} severity {sev}: M7w - {b} {g.d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], "
                      f"positive in {(g.d > 0).mean():.2f} of the cases")


def regimes():
    print("\n3. M7w - M4 by regime, last 10,000 inputs (main), net savings and risk")
    s = load("main", "summary")
    net = paired(s, "M7w", "M4")
    risk = paired(s, "M7w", "M4", col="risk")
    net["severity"] = net.domain.str.split(":").str[1].astype(int)
    net["d_risk"] = risk.d.to_numpy()
    print(net.groupby(["dataset", "severity", "regime"])[["d", "d_risk"]].mean().round(4).unstack("regime").to_string())


def lam_above_one():
    print("\n4. Controller without the clip: share of (network, domain) whose mean lambda over the repetitions goes "
          "above 1 in some block of 100 inputs, and the largest value")
    for folder in ["main", "confirm"]:
        rows = []
        for path in sorted(glob.glob(f"{V3}/{folder}/curves/*.npz")):
            method = path.rsplit("_", 1)[1][:-4]
            if method not in ("M4", "M7", "M7w", "M8c"):
                continue
            lam = np.load(path)["lam"]
            rows.append({"dataset": os.path.basename(path).split("_")[0], "method": method,
                         "above": bool((lam > 1).any()), "max": float(lam.max())})
        df = pd.DataFrame(rows)
        print(f"   {folder}\n", df.groupby(["dataset", "method"]).agg(share_above=("above", "mean"),
                                                                       largest=("max", "max")).round(4).to_string())


def guard_fires(folder, change):
    ev = load(folder, "events")
    runs = load(folder, "summary")
    runs = runs[runs.method == "M7wg"][KEY].drop_duplicates()
    g = ev[(ev.method == "M7wg") & (ev.kind == "guard_fire")].groupby(KEY).t.min().rename("t").reset_index()
    j = runs.merge(g, on=KEY, how="left")
    fired = j.t.notna()
    after = fired & (j.t >= change)
    return {"runs": len(j), "fired_before_change": round(float((fired & (j.t < change)).mean()), 3),
            "fired_after_change": round(float(after.mean()), 3),
            "median_inputs_after_change": float((j.t - change)[after].median()) if after.any() else None,
            "p90_inputs_after_change": float((j.t - change)[after].quantile(0.9)) if after.any() else None}


def guard():
    print("\n5. Guard of M7wg (seed 0 networks, severity 3, 6 repetitions, same draws for M4, M7w, M7wg)")
    for ds in ["cifar10", "cifar100"]:
        print(f"\n   {ds}")
        r = guard_fires(f"guard_jump_{ds}", 10 ** 9)
        print(f"   jump: runs {r['runs']}, false alarms after the fit {r['fired_before_change']}")
        r = guard_fires(f"guard_return_{ds}", 25000)
        print(f"   return (clean again at 25,000): {r}")
        r = guard_fires(f"guard_mixed_{ds}", 20000)
        print(f"   mixed (second corruption at 20,000): {r}")
        for stream, wins in [("jump", ["post_last_10k", "post_all"]), ("return", ["back_0_5k", "back_all", "all"]),
                             ("mixed", ["seg2", "seg3", "post_all", "all"])]:
            s = load(f"guard_{stream}_{ds}", "summary")
            t = s[s.window.isin(wins)].groupby(["method", "window"])[["net", "risk"]].mean().unstack("window")
            print(f"   {stream}\n", t.round(4).to_string())


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    fits()
    oracle()
    regimes()
    lam_above_one()
    guard()


if __name__ == "__main__":
    main()
