# Online streams for all the methods of the report:
#   M1     fixed clean UCB threshold (offline reference)
#   M2     fixed UCB threshold of each segment's own domain (offline oracle)
#   M4     online threshold controller with 5% random audits
#   M4h    M4 with the static cost-aware exit rule, trained once on clean val data (no adaptation cost)
#   M7w    M4 + importance-weighted vector-scaling adaptation phase started at the shift (oracle start)
#   M7wg   M7w + total-variation domain-change guard
#   M7wgd  M7wg + total-variation start detector (fully label-free)
#   M8c    M4 with offline oracle vector-scaling maps swapped in at the shift
# One job is one network and one shifted domain; all the methods of a job see the same stream. M7wg and M7wgd read
# their thresholds from outputs/online/detectors.json (scripts/04_online/calibrate_detectors.py).
# The commands of the report are in README.md, for example:
#   python scripts/04_online/run_online.py --out outputs/online/step_shift

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eesavings.analysis import DATASETS, REGIMES, SEEDS, fractions_of, load_labels, load_logits, run_dir
from eesavings.data import CORRUPTIONS, EXTRA_CORRUPTIONS
from eesavings.online import (AUDIT_RATE, GAMMA, N_POOL, Stream, disjoint_pools, fit_vector_scaling, simulate,
                              ucb_lambda)
from eesavings.scores import cost_aware_scores, fit_cost_aware

BLOCK = 100          # inputs per point of the saved curves
WORST_WINDOW = 1000  # window of the worst moving risk after the shift
STREAM_SEED, AUDIT_SEED = 0, 1
CIFAR101_DIR = "outputs/reality_check/cifar101"
DETECTORS = "outputs/online/detectors.json"


def job_name(run, domain):
    dataset, regime, seed = run
    return f"{dataset}_{regime}_seed{seed}_{domain.replace(':', '_')}"


def load_domains(dataset, regime, seed, names):
    # Logits and labels of every domain of the stream: pool rows (adaptation + evaluation) and calibration rows
    calibration_rows, stream_rows = disjoint_pools()
    labels = load_labels(dataset, regime, seed)
    base = {"logits": {}, "labels": {}, "cal": {}}
    for name in names:
        if name == "cifar101":
            # half of CIFAR-10.1 for calibration, the other half repeated to fill the pool
            logits = np.load(f"{CIFAR101_DIR}/{regime}_seed{seed}_logits.npy")
            cifar101_labels = np.load(f"{CIFAR101_DIR}/labels.npy")
            order = np.random.default_rng(0).permutation(len(logits))
            calibration, pool = order[:len(order) // 2], order[len(order) // 2:]
            pool_rows = np.tile(pool, int(np.ceil(N_POOL / len(pool))))[:N_POOL]
            base["logits"][name] = logits[pool_rows]
            base["labels"][name] = cifar101_labels[pool_rows]
            base["cal"][name] = logits[calibration]
            continue
        if name == "clean":
            logits = load_logits(dataset, regime, seed)
        else:
            corruption, severity = name.rsplit(":", 1)
            logits = load_logits(dataset, regime, seed, corruption, int(severity))
        base["logits"][name] = logits[stream_rows]
        base["labels"][name] = labels[stream_rows]
        base["cal"][name] = logits[calibration_rows]
    return base


def segments_of(args, domain):
    # [(domain, number of inputs), ...] of the stream
    if args.stream == "jump":
        return [("clean", args.t0), (domain, args.t1)]
    if args.stream == "return":
        return [("clean", args.t0), (domain, args.t1), ("clean", args.t2)]
    # mixed: three corruptions, five apart in CORRUPTIONS, at the same severity
    corruption, severity = domain.rsplit(":", 1)
    first = CORRUPTIONS.index(corruption)
    return [("clean", args.t0)] + [(f"{CORRUPTIONS[(first + step) % 15]}:{severity}", args.t1 // 3)
                                   for step in (0, 5, 10)]


def method_spec(method, references, segments, kappas):
    # The parts of each method, as read by eesavings.online.simulate
    t_shift = segments[0][1]
    adapt_at_shift = {"start": "oracle", "t_start": t_shift}
    if method == "M1":
        return {"fixed_thresholds": [references["lam1"]] * len(segments)}
    if method == "M2":
        return {"fixed_thresholds": [references["lam2"][domain] for domain, _ in segments]}
    if method == "M4":
        return {"controller": True}
    if method == "M4h":
        return {"controller": True, "score_tables": references["h_pool"], "lam_init": references["lam1h"]}
    if method == "M8c":
        domain = segments[1][0]
        if references["maps8"][domain] is None:
            raise ValueError(f"M8c needs >= 4,000 calibration rows for {domain}")
        swap = {"t": t_shift, "maps": references["maps8"][domain], "lam": references["lam8"][domain]}
        return {"controller": True, "swap": swap}
    if method == "M7w":
        return {"controller": True, "adapt": adapt_at_shift}
    if method == "M7wg":
        return {"controller": True, "adapt": adapt_at_shift, "guard": {"kappa": kappas["guard_kappa"]}}
    if method == "M7wgd":
        return {"controller": True, "adapt": {"start": "detector", "kappa": kappas["start_kappa"]},
                "guard": {"kappa": kappas["guard_kappa"]}}
    raise ValueError(f"Unknown method: {method}")


def offline_references(base, names, need_m8c):
    # Offline thresholds from the calibration rows: clean UCB (lam1), UCB of each domain (lam2) and, for M8c,
    # maps fitted on 3,000 calibration rows of the shifted domain with the UCB threshold of the other rows (lam8)
    references = {"lam1": ucb_lambda(base["cal"]["clean"]), "lam2": {}, "lam8": {}, "maps8": {}}
    for name in names:
        calibration = base["cal"][name]
        references["lam2"][name] = ucb_lambda(calibration)
        if not need_m8c or name == "clean" or len(calibration) < 4000:
            references["lam8"][name] = references["lam1"] if name == "clean" else None
            references["maps8"][name] = None
        else:
            scale, bias, _ = fit_vector_scaling(calibration[:3000])
            references["lam8"][name] = ucb_lambda(calibration[3000:], scale, bias)
            references["maps8"][name] = (scale, bias)
    return references


def windows_of(args, segments):
    # Named windows [start, end) of the stream over which the summary is averaged
    t0, t1 = args.t0, args.t1
    end = t0 + t1 + (args.t2 if args.stream == "return" else 0)
    windows = {"all": (0, end), "first_5k": (0, 5000),
               "pre": (t0 - 5000, t0), "post_0_1k": (t0, t0 + 1000), "post_1k_5k": (t0 + 1000, t0 + 5000),
               "post_5k_10k": (t0 + 5000, t0 + 10000), "post_10k_20k": (t0 + 10000, t0 + 20000),
               "post_last_10k": (t0 + t1 - 10000, t0 + t1), "post_all": (t0, t0 + t1)}
    if args.stream == "return":
        windows["back_0_5k"] = (t0 + t1, t0 + t1 + 5000)
        windows["back_all"] = (t0 + t1, t0 + t1 + args.t2)
    if args.stream == "mixed":
        start = t0
        for segment_index, (_, length) in enumerate(segments[1:], 1):
            windows[f"seg{segment_index}"] = (start, start + length)
            start += length
        windows["last_5k"] = (t0 + t1 - 5000, t0 + t1)
    return windows


def summarize_stream(out, windows, t_shift):
    # One row per repetition and window, plus the worst moving risk over WORST_WINDOW inputs after the shift
    rows = []
    n_inputs = out["cost"].shape[1]
    for rep in range(out["cost"].shape[0]):
        for window, (start, end) in windows.items():
            if start < 0 or end > n_inputs or start >= end:
                continue
            rows.append({"rep": rep, "window": window, "net": 1.0 - out["cost"][rep, start:end].mean(),
                         "gross": out["gross"][rep, start:end].mean(), "risk": out["z"][rep, start:end].mean(),
                         "acc": out["correct"][rep, start:end].mean(), "audit": out["audit"][rep, start:end].mean(),
                         "lam": out["lam"][rep, start:end].mean(), "exit9": (out["exit"][rep, start:end] == 8).mean()})
        disagree = out["z"][rep, t_shift:]
        if len(disagree) >= WORST_WINDOW:
            moving_risk = np.convolve(disagree, np.ones(WORST_WINDOW) / WORST_WINDOW, mode="valid")
            rows.append({"rep": rep, "window": "worst_1k_post", "risk": moving_risk.max()})
    return rows


def block_curves(out):
    # Mean of every per-input record over the repetitions and over blocks of BLOCK inputs
    n_blocks = out["cost"].shape[1] // BLOCK
    return {key: values[:, :n_blocks * BLOCK].reshape(values.shape[0], n_blocks, BLOCK).mean(axis=(0, 2))
            for key, values in out.items()}


def one_job(job):
    # Run all requested online methods on the same stream for one (network, domain) and save summary, events, and curves
    (dataset, regime, seed), domain, args = job
    start_time = time.time()
    fractions = fractions_of(dataset)
    segments = segments_of(args, domain)
    names = list(dict.fromkeys(name for name, _ in segments))
    base = load_domains(dataset, regime, seed, names)
    references = offline_references(base, names, need_m8c="M8c" in args.methods)
    if "M4h" in args.methods:
        val_logits = np.load(os.path.join(run_dir(dataset, regime, seed), "preds", "val_logits.npy"))
        models = fit_cost_aware(val_logits)
        references["h_pool"] = {name: cost_aware_scores(models, base["logits"][name], fractions) for name in names}
        clean_scores = cost_aware_scores(models, base["cal"]["clean"], fractions)
        references["lam1h"] = ucb_lambda(base["cal"]["clean"], scores=clean_scores)
    kappas = None
    if "M7wg" in args.methods or "M7wgd" in args.methods:
        with open(args.detectors) as f:
            kappas = json.load(f)[dataset]
    stream = Stream(segments, args.reps, seed=STREAM_SEED)
    t_shift = segments[0][1]
    job_key = {"dataset": dataset, "regime": regime, "seed": seed, "domain": domain, "stream": args.stream}
    job_id = job_name((dataset, regime, seed), domain)
    summary, events = [], []

    for method in args.methods:
        spec = method_spec(method, references, segments, kappas)
        threshold_init = spec.get("lam_init", references["lam1"])
        out, method_events = simulate(stream, base, fractions, dataset, spec, threshold_init, seed=AUDIT_SEED)
        for row in summarize_stream(out, windows_of(args, segments), t_shift):
            summary.append({**job_key, "method": method, "gamma": GAMMA, "pi": AUDIT_RATE, **row})
        events += [{**job_key, "method": method, **event} for event in method_events]
        curve_path = os.path.join(args.out, "curves", f"{job_id}_{method}.npz")
        os.makedirs(os.path.dirname(curve_path), exist_ok=True)
        np.savez_compressed(curve_path, **block_curves(out))

    for folder, rows in [("summary", summary), ("events", events)]:
        path = os.path.join(args.out, folder, f"{job_id}.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
    references_row = {**job_key, "t_switch": stream.t_switch, "lam1": references["lam1"]}
    for name, threshold in references["lam2"].items():
        references_row[f"lam2_{name}"] = threshold
    for name, threshold in references["lam8"].items():
        references_row[f"lam8_{name}"] = threshold
    if "lam1h" in references:
        references_row["lam1h"] = references["lam1h"]
    references_path = os.path.join(args.out, "refs", f"{job_id}.json")
    os.makedirs(os.path.dirname(references_path), exist_ok=True)
    with open(references_path, "w") as f:
        json.dump(references_row, f)
    print(f"{job_id} done in {time.time() - start_time:.1f}s", flush=True)
    return job_id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--stream", default="jump", choices=["jump", "return", "mixed"])
    parser.add_argument("--methods", nargs="+", default=["M1", "M2", "M4", "M4h", "M7w", "M7wgd", "M8c"])
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--regimes", nargs="+", default=REGIMES)
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--severities", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--extra", action="store_true", help="the 4 extra corruptions instead of the 15 standard ones")
    parser.add_argument("--domains", nargs="+", default=None, help="explicit domains instead, e.g. cifar101 or fog:3")
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--t0", type=int, default=10000, help="clean inputs before the shift")
    parser.add_argument("--t1", type=int, default=30000, help="shifted inputs")
    parser.add_argument("--t2", type=int, default=15000, help="clean inputs after the shift (return stream)")
    parser.add_argument("--detectors", default=DETECTORS, help="JSON file with guard_kappa and start_kappa")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true", help="run again the jobs that already have a summary")
    args = parser.parse_args()

    if args.domains is None:
        corruptions = EXTRA_CORRUPTIONS if args.extra else CORRUPTIONS
        args.domains = [f"{corruption}:{severity}" for corruption in corruptions for severity in args.severities]
    runs = [(dataset, regime, seed) for dataset in args.datasets for regime in args.regimes for seed in args.seeds]
    jobs = []
    for run in runs:
        for domain in args.domains:
            summary_path = os.path.join(args.out, "summary", f"{job_name(run, domain)}.csv")
            if args.force or not os.path.exists(summary_path):
                jobs.append((run, domain, args))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump({"stream": args.stream, "t0": args.t0, "t1": args.t1, "t2": args.t2,
                   "gamma": GAMMA, "pi": AUDIT_RATE, "reps": args.reps}, f, indent=2)
    start_time = time.time()
    if jobs:
        if args.workers > 1:
            with Pool(args.workers) as pool:
                for _ in pool.imap_unordered(one_job, jobs, chunksize=1):
                    pass
        else:
            for job in jobs:
                one_job(job)
    print(f"done in {time.time() - start_time:.0f}s", flush=True)


if __name__ == "__main__":
    main()
