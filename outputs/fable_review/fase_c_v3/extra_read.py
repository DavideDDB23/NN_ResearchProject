# Phase C v3, reading of the two checks of SPEC.md ("Due controlli in più", 4 December 2026): M7wgd (the phase started
# by the detector on the exit-1 probabilities) and M1h, M2h, M4h (the static cost-aware score of pilot B3), against the
# methods of main and guard_* run on the same draws (common random numbers: same stream rows and audit draws).
#   0. reproducibility: M4 of the new folders against M4 of main and guard_*
#   1. jump, 24 networks: net savings and risk by window; paired differences with a two-way bootstrap
#   2. the detector of M7wgd: when the phase starts, missed and late cases, fits after the stream moves pool
#   3. the long-run bound for M4h and M7wgd
#   4. return and mixed streams (seed 0, severity 3): M7wgd against M4, M7w and M7wg
# It only prints. Usage (from the repository root):
#   python outputs/fable_review/fase_c_v3/extra_read.py > outputs/fable_review/fase_c_v3/read_extra_checks.txt

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from eesavings.controller import long_run_bound  # noqa: E402

V3 = "outputs/fable_review/fase_c_v3"
CASE = ["dataset", "regime", "seed", "domain"]
KEY = CASE + ["rep"]
EPS, GAMMA, PI, REPS = 0.05, 2e-4, 0.05, 2000


def load(folder, kind):
    files = sorted(glob.glob(f"{V3}/{folder}/{kind}/*.csv"))
    return pd.concat([pd.read_csv(f) for f in files if os.path.getsize(f) > 1], ignore_index=True)


def boot(table, reps=REPS, seed=0):
    a = table.to_numpy()
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for r in range(reps):
        i, j = rng.integers(a.shape[0], size=a.shape[0]), rng.integers(a.shape[1], size=a.shape[1])
        out[r] = np.nanmean(a[np.ix_(i, j)])
    return np.percentile(out, [2.5, 97.5])


def diff(s, a, b, window, col="net"):
    # per (network, domain) mean over repetitions of a minus b, with the severity
    w = s[s.window == window].groupby(CASE + ["method"])[col].mean().unstack("method")
    d = (w[a] - w[b]).rename("d").reset_index()
    d["network"] = d.dataset + "/" + d.regime + "/" + d.seed.astype(str)
    d["severity"] = d.domain.str.split(":").str[1].astype(int)
    return d


def reproducibility():
    print("0. Reproducibility of M4 (largest absolute difference of net, gross and risk over all rows)")
    for new, old in [("extra_jump", "main")] + [(f"extra_{s}_{d}", f"guard_{s}_{d}") for s in ("return", "mixed")
                                                 for d in ("cifar10", "cifar100")]:
        a, b = load(new, "summary"), load(old, "summary")
        j = a[a.method == "M4"].merge(b[b.method == "M4"], on=KEY + ["window"], suffixes=("_a", "_b"))
        print(f"   {new} against {old}: {len(j)} rows, "
              f"{max(float((j[c + '_a'] - j[c + '_b']).abs().max()) for c in ['net', 'gross', 'risk'])}")


def jump():
    s = pd.concat([load("extra_jump", "summary"), load("main", "summary").query("method in ['M2', 'M7w']")])
    s["severity"] = s.domain.str.split(":").str[1].astype(int)
    wins = ["pre", "post_1k_5k", "post_last_10k", "post_all"]
    print("\n1. Jump, 24 networks, 15 corruptions, 10 repetitions: means over cases")
    for col in ["net", "risk"]:
        t = s[s.window.isin(wins)].groupby(["dataset", "severity", "method", "window"])[col].mean().unstack("window")
        print(f"\n   {col}\n", t[wins].round(4).to_string())
    print("\n   paired differences, two-way bootstrap over networks and corruptions")
    pairs = [("M7wgd", "M4", "post_last_10k"), ("M7wgd", "M7w", "post_last_10k"), ("M7wgd", "M4", "post_all"),
             ("M7wgd", "M7w", "post_all"), ("M4h", "M4", "pre"), ("M4h", "M4", "post_last_10k"),
             ("M4h", "M4", "post_all"), ("M4h", "M7w", "post_last_10k"), ("M4h", "M7w", "post_all"),
             ("M2h", "M2", "post_last_10k")]
    for a, b, w in pairs:
        d = diff(s, a, b, w)
        r = diff(s, a, b, w, col="risk")
        for (dataset, sev), g in d.groupby(["dataset", "severity"]):
            lo, hi = boot(g.pivot_table(index="network", columns="domain", values="d"))
            rr = r[(r.dataset == dataset) & (r.severity == sev)].d.mean()
            print(f"   {a} - {b} {w:13s} {dataset:8s} sev {sev}: {g.d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}], "
                  f"positive in {(g.d > 0).mean():.2f}; risk difference {rr:+.4f}")
    d = diff(s, "M4h", "M7w", "post_all")
    print("\n   M4h - M7w over the 30,000 inputs after the shift, by corruption (severity 3 and 5 together)")
    d["corruption"] = d.domain.str.split(":").str[0]
    print(d.groupby(["dataset", "corruption"]).d.mean().unstack("dataset").round(4).to_string())


def detector():
    print("\n2. The detector of M7wgd on the jump stream (shift at input 10,000, pool switch at 25,000)")
    s = load("extra_jump", "summary")
    runs = s[s.method == "M7wgd"][KEY].drop_duplicates()
    ev = load("extra_jump", "events")
    ev = ev[ev.method == "M7wgd"]
    st = ev[ev.kind == "phase_start"][KEY + ["t"]].rename(columns={"t": "t_start"})
    fit = ev[ev.kind == "fit"][KEY + ["t", "before_switch"]].rename(columns={"t": "t_fit"})
    j = runs.merge(st, on=KEY, how="left").merge(fit, on=KEY, how="left")
    j["severity"] = j.domain.str.split(":").str[1].astype(int)
    j["corruption"] = j.domain.str.split(":").str[0]
    j["delay"] = j.t_start - 10000
    out = j.groupby(["dataset", "severity"]).agg(
        runs=("delay", "size"), started=("t_start", lambda x: x.notna().mean()),
        before_shift=("delay", lambda x: (x < 0).mean()), median_delay=("delay", "median"),
        within_1k=("delay", lambda x: (x < 1000).mean()), fit=("t_fit", lambda x: x.notna().mean()),
        fit_after_switch=("before_switch", lambda x: (x == False).mean()))  # noqa: E712
    print(out.round(3).to_string())
    late = j[~(j.delay < 1000)]
    print("\n   runs started late (1,000 inputs or more after the shift) or never, by corruption")
    print(late.groupby(["dataset", "corruption"]).size().unstack("dataset").fillna(0).astype(int).to_string())


def bound():
    print("\n3. Long-run bound over the 40,000 inputs (delta 0.1), per repetition")
    s = load("extra_jump", "summary")
    a = s[(s.window == "all") & s.method.isin(["M4", "M4h", "M7wgd"])].copy()
    ev = load("extra_jump", "events")
    jumps = ev[ev.kind.isin(["fit", "swap", "guard_fire"])].copy()
    jumps["drop"] = np.maximum(0, jumps.lam_before - jumps.lam_after)
    extra = jumps.groupby(KEY + ["method"])["drop"].sum().rename("restart").reset_index()
    a = a.merge(extra, on=KEY + ["method"], how="left").fillna({"restart": 0.0})
    T = 40000
    a["bound"] = long_run_bound(T, EPS, GAMMA, PI, 0.1) + a.restart / (GAMMA * T)
    for (dataset, m), g in a.groupby(["dataset", "method"]):
        print(f"   {dataset} {m}: mean risk {g.risk.mean():.4f} (max {g.risk.max():.4f}); bound {g.bound.mean():.4f}; "
              f"under the bound {(g.risk <= g.bound).mean():.3f}; under eps + 0.01 {(g.risk <= EPS + 0.01).mean():.3f}")


def other_streams():
    print("\n4. Return and mixed streams (seed 0 networks, severity 3, 6 repetitions)")
    for stream, change, wins in [("return", 25000, ["post_all", "back_0_5k", "back_all", "all"]),
                                 ("mixed", 20000, ["seg1", "seg2", "seg3", "post_all", "all"])]:
        for ds in ["cifar10", "cifar100"]:
            new, old = load(f"extra_{stream}_{ds}", "summary"), load(f"guard_{stream}_{ds}", "summary")
            s = pd.concat([new[new.method == "M7wgd"], old])
            t = s[s.window.isin(wins)].groupby(["method", "window"])[["net", "risk"]].mean().unstack("window")
            print(f"\n   {stream} {ds}\n", t.round(4).to_string())
            ev = load(f"extra_{stream}_{ds}", "events")
            ev = ev[ev.method == "M7wgd"]
            runs = new[new.method == "M7wgd"][KEY].drop_duplicates()
            st = ev[ev.kind == "phase_start"].groupby(KEY).t.min().rename("t_start").reset_index()
            gf = ev[ev.kind == "guard_fire"].groupby(KEY).t.min().rename("t_guard").reset_index()
            j = runs.merge(st, on=KEY, how="left").merge(gf, on=KEY, how="left")
            after = j.t_guard >= change
            print(f"   phase started in {j.t_start.notna().mean():.3f} of {len(j)} runs (before the shift "
                  f"{(j.t_start < 10000).mean():.3f}, median delay {float((j.t_start - 10000).median()):.0f}); guard "
                  f"fired after the change in {after.mean():.3f}, median {float((j.t_guard - change)[after].median()):.0f} "
                  f"inputs later; before the change {(j.t_guard < change).mean():.3f}")


def main():
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    pd.set_option("display.max_rows", 200)
    reproducibility()
    jump()
    detector()
    bound()
    other_streams()


if __name__ == "__main__":
    main()
