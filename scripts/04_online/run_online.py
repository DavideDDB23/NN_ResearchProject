# Online stream simulator runner for all report methods:
#   M1     fixed clean UCB threshold (offline reference)
#   M2     fixed per-segment target UCB threshold (offline oracle)
#   M4     online threshold controller with 5% random audits
#   M4h    M4 with static cost-aware exit rule trained once on clean val data (zero adaptation cost)
#   M7w    M4 + importance-weighted vector-scaling logit-map adaptation phase (oracle trigger)
#   M7wg   M7w + total-variation domain-change guard
#   M7wgd  M7wg + total-variation shift-start detector (fully label-free)
#   M8c    M4 with offline oracle logit maps swapped in at the shift
#
# Usage:
#   python scripts/04_online/run_online.py --out outputs/online/step_shift --stream jump \
#       --methods M1 M2 M4 M4h M7w M7wgd M8c --runs cifar10/joint/seed0 --domains gaussian_noise:3 \
#       --reps 10 --gamma 0.0002 --guard-kappa 0.08 --start-kappa 0.08 --workers 3

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eesavings.analysis import fractions_of, load_labels, load_logits, run_dir
from eesavings.data import CORRUPTIONS
from eesavings.online import N_POOL, Stream, disjoint_pools, fit_diag, simulate, ucb_lambda
from eesavings.scores import cost_aware_scores, fit_cost_aware

BLOCK = 100
WORST = 1000
CIFAR101_DIR = "outputs/reality_check/cifar101"


def load_domains(dataset, regime, seed, names):
    cal_rows, stream_rows = disjoint_pools()
    labels = load_labels(dataset, regime, seed)
    base = {"logits": {}, "labels": {}, "cal": {}}
    for name in names:
        if name == "cifar101":
            logits = np.load(f"{CIFAR101_DIR}/{regime}_seed{seed}_logits.npy")
            lab = np.load(f"{CIFAR101_DIR}/labels.npy")
            perm = np.random.default_rng(0).permutation(len(logits))
            cal, pool = perm[:len(perm) // 2], perm[len(perm) // 2:]
            tiled = np.tile(pool, int(np.ceil(N_POOL / len(pool))))[:N_POOL]
            base["logits"][name], base["labels"][name], base["cal"][name] = logits[tiled], lab[tiled], logits[cal]
            continue
        if name == "clean":
            logits = load_logits(dataset, regime, seed)
        else:
            corr, sev = name.rsplit(":", 1)
            logits = load_logits(dataset, regime, seed, corr, int(sev))
        base["logits"][name], base["labels"][name], base["cal"][name] = (
            logits[stream_rows], labels[stream_rows], logits[cal_rows]
        )
    return base


def segments_of(args, q):
    if args.stream == "jump":
        return [("clean", args.t0), (q, args.t1)]
    if args.stream == "return":
        return [("clean", args.t0), (q, args.t1), ("clean", args.t2)]
    if args.stream == "mixed":
        c, s = q.rsplit(":", 1)
        i = CORRUPTIONS.index(c)
        return [("clean", args.t0)] + [(f"{CORRUPTIONS[(i + k) % 15]}:{s}", args.t1 // 3) for k in (0, 5, 10)]
    raise ValueError(args.stream)


def method_spec(name, args, refs, segs):
    t_shift = segs[0][1]
    phase = {"trigger": "oracle", "t_start": t_shift, "pi_a": args.pi_a, "n_target": args.n_target,
             "restart": True, "restart_holdout": args.restart_holdout, "restart_test": args.restart_test,
             "weighted": True}
    if name == "M1":
        return {"lam_segments": [refs["lam1"]] * len(segs)}
    if name == "M2":
        return {"lam_segments": [refs["lam2"][q] for q, _ in segs]}
    if name == "M4":
        return {"controller": True}
    if name == "M4h":
        return {"controller": True, "score_tables": refs["h_pool"], "lam_init": refs["lam1h"]}
    if name == "M8c":
        q = segs[1][0]
        if refs["maps8"][q] is None:
            raise ValueError(f"M8c needs >= 4,000 calibration rows for {q}")
        return {"controller": True, "swap": {"t": t_shift, "maps": refs["maps8"][q], "lam": refs["lam8"][q]}}
    if name == "M7w":
        return {"controller": True, "phase": phase}
    if name == "M7wg":
        if args.guard_kappa is None:
            raise ValueError("M7wg needs --guard-kappa")
        return {"controller": True, "phase": phase, "guard": {"kappa": args.guard_kappa, "window": args.guard_window}}
    if name == "M7wgd":
        if args.guard_kappa is None or args.start_kappa is None:
            raise ValueError("M7wgd needs --guard-kappa and --start-kappa")
        return {"controller": True,
                "phase": {**phase, "trigger": "tv", "kappa": args.start_kappa, "window": args.guard_window, "t_min": 0},
                "guard": {"kappa": args.guard_kappa, "window": args.guard_window}}
    raise ValueError(f"Unknown method: {name}")


def references(base, names, need_m8c):
    refs = {"lam1": ucb_lambda(base["cal"]["clean"]), "lam2": {}, "lam8": {}, "maps8": {}}
    for n in names:
        cal = base["cal"][n]
        refs["lam2"][n] = ucb_lambda(cal)
        if not need_m8c or n == "clean" or len(cal) < 4000:
            refs["lam8"][n], refs["maps8"][n] = (refs["lam1"] if n == "clean" else None), None
        else:
            scale, bias, _ = fit_diag(cal[:3000])
            refs["lam8"][n], refs["maps8"][n] = ucb_lambda(cal[3000:], scale, bias), (scale, bias)
    return refs


def windows_of(args, segs):
    t0, t1 = args.t0, args.t1
    w = {"all": (0, t0 + t1 + (args.t2 if args.stream == "return" else 0)), "first_5k": (0, 5000),
         "pre": (t0 - 5000, t0), "post_0_1k": (t0, t0 + 1000), "post_1k_5k": (t0 + 1000, t0 + 5000),
         "post_5k_10k": (t0 + 5000, t0 + 10000), "post_10k_20k": (t0 + 10000, t0 + 20000),
         "post_last_10k": (t0 + t1 - 10000, t0 + t1), "post_all": (t0, t0 + t1)}
    if args.stream == "return":
        w.update({"back_0_5k": (t0 + t1, t0 + t1 + 5000), "back_all": (t0 + t1, t0 + t1 + args.t2)})
    if args.stream == "mixed":
        start = t0
        for k, (_, n) in enumerate(segs[1:], 1):
            w[f"seg{k}"] = (start, start + n)
            start += n
        w["last_5k"] = (t0 + t1 - 5000, t0 + t1)
    return w


def summarize_stream(out, wins, t_shift):
    rows = []
    T = out["cost"].shape[1]
    for r in range(out["cost"].shape[0]):
        for wname, (a, b) in wins.items():
            if a < 0 or b > T or a >= b:
                continue
            rows.append({"rep": r, "window": wname, "net": 1.0 - out["cost"][r, a:b].mean(),
                         "gross": out["gross"][r, a:b].mean(), "risk": out["z"][r, a:b].mean(),
                         "acc": out["correct"][r, a:b].mean(), "audit": out["audit"][r, a:b].mean(),
                         "lam": out["lam"][r, a:b].mean(), "exit9": (out["exit"][r, a:b] == 8).mean()})
        z = out["z"][r, t_shift:]
        if len(z) >= WORST:
            mov = np.convolve(z, np.ones(WORST) / WORST, mode="valid")
            rows.append({"rep": r, "window": "worst_1k_post", "risk": mov.max()})
    return rows


def block_curves(out):
    T = out["cost"].shape[1]
    n = T // BLOCK
    return {k: v[:, :n * BLOCK].reshape(v.shape[0], n, BLOCK).mean(axis=(0, 2)) for k, v in out.items()}


def one_job(job):
    (dataset, regime, seed), q, args = job
    start = time.time()
    fr = fractions_of(dataset)
    segs = segments_of(args, q)
    names = list(dict.fromkeys(n for n, _ in segs))
    base = load_domains(dataset, regime, seed, names)
    refs = references(base, names, need_m8c="M8c" in args.methods)
    if "M4h" in args.methods:
        val = np.load(os.path.join(run_dir(dataset, regime, seed), "preds", "val_logits.npy"))
        models = fit_cost_aware(val)
        refs["h_pool"] = {n: cost_aware_scores(models, base["logits"][n], fr) for n in names}
        refs["h_cal"] = {n: cost_aware_scores(models, base["cal"][n], fr) for n in names}
        refs["lam1h"] = ucb_lambda(base["cal"]["clean"], scores=refs["h_cal"]["clean"])
    stream = Stream(segs, args.reps, seed=args.seed)
    t_shift = segs[0][1]
    key = {"dataset": dataset, "regime": regime, "seed": seed, "domain": q, "stream": args.stream}
    summary, events = [], []

    for m in args.methods:
        spec = method_spec(m, args, refs, segs)
        out, ev = simulate(stream, base, fr, dataset, spec, spec.get("lam_init", refs["lam1"]), args.pi, args.gamma,
                           seed=args.seed + 1)
        for row in summarize_stream(out, windows_of(args, segs), t_shift):
            summary.append({**key, "method": m, "gamma": args.gamma, "pi": args.pi, **row})
        events += [{**key, "method": m, **e} for e in ev]
        cpath = os.path.join(args.out, "curves", f"{dataset}_{regime}_seed{seed}_{q.replace(':', '_')}_{m}.npz")
        os.makedirs(os.path.dirname(cpath), exist_ok=True)
        np.savez_compressed(cpath, **block_curves(out))

    name = f"{dataset}_{regime}_seed{seed}_{q.replace(':', '_')}"
    for sub, rows in [("summary", summary), ("events", events)]:
        path = os.path.join(args.out, sub, f"{name}.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        pd.DataFrame(rows).to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
    refs_row = {**key, "t_switch": stream.t_switch, "lam1": refs["lam1"],
                **{f"lam2_{n}": v for n, v in refs["lam2"].items()},
                **{f"lam8_{n}": v for n, v in refs["lam8"].items()}}
    if "lam1h" in refs:
        refs_row["lam1h"] = refs["lam1h"]
    rpath = os.path.join(args.out, "refs", f"{name}.json")
    os.makedirs(os.path.dirname(rpath), exist_ok=True)
    with open(rpath, "w") as f:
        json.dump(refs_row, f)
    print(f"{name} done in {time.time() - start:.1f}s", flush=True)
    return name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    parser.add_argument("--stream", default="jump", choices=["jump", "return", "mixed"])
    parser.add_argument("--methods", nargs="+", default=["M1", "M2", "M4", "M4h", "M7w", "M7wgd", "M8c"])
    parser.add_argument("--runs", nargs="+", default=["cifar10/joint/seed0"])
    parser.add_argument("--domains", nargs="+", default=["gaussian_noise:3"])
    parser.add_argument("--reps", type=int, default=10)
    parser.add_argument("--pi", type=float, default=0.05)
    parser.add_argument("--gamma", type=float, default=2e-4)
    parser.add_argument("--pi-a", type=float, default=0.25)
    parser.add_argument("--n-target", type=int, default=3000)
    parser.add_argument("--restart-test", type=float, default=2.0)
    parser.add_argument("--restart-holdout", type=float, default=0.25)
    parser.add_argument("--guard-kappa", type=float, default=None)
    parser.add_argument("--guard-window", type=int, default=1000)
    parser.add_argument("--start-kappa", type=float, default=None)
    parser.add_argument("--t0", type=int, default=10000)
    parser.add_argument("--t1", type=int, default=30000)
    parser.add_argument("--t2", type=int, default=15000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    runs = [(p[0], p[1], int(p[2].removeprefix("seed"))) for p in (r.strip("/").split("/") for r in args.runs)]
    jobs = []
    for run in runs:
        for q in args.domains:
            name = f"{run[0]}_{run[1]}_seed{run[2]}_{q.replace(':', '_')}"
            if args.force or not os.path.exists(os.path.join(args.out, "summary", f"{name}.csv")):
                jobs.append((run, q, args))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump({"stream": args.stream, "t0": args.t0, "t1": args.t1, "t2": args.t2,
                   "gamma": args.gamma, "pi": args.pi, "reps": args.reps}, f, indent=2)
    start = time.time()
    if jobs:
        if args.workers > 1:
            with Pool(args.workers) as pool:
                for _ in pool.imap_unordered(one_job, jobs, chunksize=1):
                    pass
        else:
            for job in jobs:
                one_job(job)
    print(f"done in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
