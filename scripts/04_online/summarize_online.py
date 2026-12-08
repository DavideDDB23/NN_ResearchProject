"""Print online stream summaries, paired bootstrap intervals, and post-shift payback tables."""

import argparse
import glob
import os

import numpy as np
import pandas as pd

CASE = ["dataset", "regime", "seed", "domain"]
BLOCK = 100
BOOTSTRAP_SAMPLES = 2000


def load_csvs(folder, kind):
    # Skip empty placeholder files (for example event logs with no recorded events).
    files = sorted(glob.glob(f"{folder}/{kind}/*.csv"))
    frames = [pd.read_csv(file) for file in files if os.path.getsize(file) > 1]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def bootstrap_interval(table, samples=BOOTSTRAP_SAMPLES, seed=0):
    """Return a 95% two-way bootstrap interval by resampling network rows and corruption columns independently."""
    values = table.to_numpy()
    rng = np.random.default_rng(seed)
    means = np.empty(samples)
    for sample in range(samples):
        rows = rng.integers(values.shape[0], size=values.shape[0])
        columns = rng.integers(values.shape[1], size=values.shape[1])
        means[sample] = np.nanmean(values[np.ix_(rows, columns)])
    return np.percentile(means, [2.5, 97.5])


def paired_difference(summary, method_a, method_b, window, column="net"):
    """Return per-`(network, domain)` differences `method_a - method_b` averaged over stream repetitions."""
    means = summary[summary.window == window].groupby(CASE + ["method"])[column].mean().unstack("method")
    difference = (means[method_a] - means[method_b]).rename("diff").reset_index()
    difference["network"] = difference.dataset + "/" + difference.regime + "/" + difference.seed.astype(str)
    difference["severity"] = difference.domain.str.split(":").str[1].astype(int)
    return difference


def print_paired(summary, comparisons):
    for method_a, method_b, window in comparisons:
        net = paired_difference(summary, method_a, method_b, window)
        risk = paired_difference(summary, method_a, method_b, window, column="risk")
        for (dataset, severity), group in net.groupby(["dataset", "severity"]):
            low, high = bootstrap_interval(group.pivot_table(index="network", columns="domain", values="diff"))
            risk_difference = risk[(risk.dataset == dataset) & (risk.severity == severity)]["diff"].mean()
            print(f"   {method_a:5s} - {method_b:3s} {window:13s} {dataset:8s} sev {severity}: "
                  f"{group['diff'].mean():+.4f} [{low:+.4f}, {high:+.4f}] "
                  f"(pos {(group['diff'] > 0).mean():.2f}, drisk {risk_difference:+.4f})")


def payback_summary(folder, summary, t_shift=10000, n_post=30000):
    """Compute share of `(network, domain)` cases with positive cumulative post-shift savings over `M4`."""
    jobs = set()
    for case in summary[CASE].drop_duplicates().itertuples():
        jobs.add(f"{case.dataset}_{case.regime}_seed{case.seed}_{case.domain.replace(':', '_')}")
    rows = []
    for job in sorted(jobs):
        with np.load(f"{folder}/curves/{job}_M7w.npz") as m7w, np.load(f"{folder}/curves/{job}_M4.npz") as m4:
            # Saved curves average over repetitions and BLOCK-input bins, so multiplying by BLOCK gives total cost.
            saved = np.cumsum((m4["cost"] - m7w["cost"])[t_shift // BLOCK:]) * BLOCK
        rows.append({"dataset": job.split("_")[0], "severity": int(job.rsplit("_", 1)[1]),
                     "paid": saved[-1] > 0, "net_gain_30k": saved[-1] / n_post})
    table = pd.DataFrame(rows)
    return table.groupby(["dataset", "severity"]).agg(share_paid=("paid", "mean"),
                                                      mean_net_gain_30k=("net_gain_30k", "mean"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="outputs/online")
    args = parser.parse_args()

    step_dir = f"{args.dir}/step_shift"
    summary = load_csvs(step_dir, "summary")
    summary["severity"] = summary.domain.str.split(":").str[1].astype(int)
    print("1. STEP SHIFT (24 networks, 15 corruptions, 10 repetitions):")
    windows = ["pre", "post_last_10k", "post_all"]
    for column in ["net", "gross", "risk"]:
        table = (summary[summary.window.isin(windows)]
                 .groupby(["dataset", "severity", "method", "window"])[column].mean().unstack("window"))
        print(f"\n   {column}\n" + table[windows].round(4).to_string())

    steady = summary[(summary.window == "post_last_10k") & (summary.method == "M4")]
    m4_steady = steady.groupby(["dataset", "severity"])[["net", "gross", "risk"]].mean()
    m4_steady["net_over_gross"] = m4_steady["net"] / m4_steady["gross"]
    print("\n   M4 steady state (last 10,000 inputs; ~95% of gross retained after 5% audits):\n"
          + m4_steady.round(4).to_string())

    print("\n   Paired comparisons (95% two-way bootstrap over networks and corruptions):")
    print_paired(summary, [
        ("M7w", "M4", "post_last_10k"), ("M7w", "M8c", "post_last_10k"),
        ("M7wgd", "M7w", "post_all"),
        ("M4h", "M4", "pre"), ("M4h", "M4", "post_last_10k"),
        ("M4h", "M7w", "post_all"), ("M4h", "M7w", "post_last_10k"),
    ])

    print("\n   M7w payback over 30,000 post-shift inputs:")
    print(payback_summary(step_dir, summary).round(3).to_string())

    events = load_csvs(step_dir, "events")
    starts = events[(events.method == "M7wgd") & (events.kind == "phase_start")]
    print(f"\n   M7wgd pre-shift false alarms: {(starts.t < 10000).sum()} of {len(starts)} starts")

    print("\n2. RETURN TO CLEAN & MIXED CORRUPTIONS (seed 0, severity 3, 6 repetitions):")
    for name, windows in [("return_to_clean", ["back_0_5k", "all"]), ("mixed_corruptions", ["post_all", "all"])]:
        folder = f"{args.dir}/{name}"
        stream_summary = load_csvs(folder, "summary")
        table = (stream_summary[stream_summary.window.isin(windows)]
                 .groupby(["dataset", "method", "window"])[["net", "risk"]].mean().unstack("window"))
        print(f"\n   {name}\n" + table.round(4).to_string())

    extra_dir = f"{args.dir}/extra_corruptions"
    extra_summary = load_csvs(extra_dir, "summary")
    extra_summary["severity"] = extra_summary.domain.str.split(":").str[1].astype(int)
    print("\n3. FOUR EXTRA CORRUPTIONS (24 networks, 10 repetitions):")
    print(payback_summary(extra_dir, extra_summary).round(3).to_string())

    cifar101_dir = f"{args.dir}/cifar101"
    if os.path.isdir(f"{cifar101_dir}/summary"):
        cifar101_summary = load_csvs(cifar101_dir, "summary")
        table = (cifar101_summary[cifar101_summary.window.isin(["post_last_10k", "post_all"])]
                 .groupby(["method", "window"])[["net", "risk"]].mean().unstack("window"))
        print("\n4. CIFAR-10.1 ONLINE (12 CIFAR-10 networks, 10 repetitions):")
        print(table.round(4).to_string())


if __name__ == "__main__":
    main()
