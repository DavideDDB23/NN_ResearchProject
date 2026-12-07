# Offline BatchNorm vs head adaptation on 2 networks per dataset (seed 0, joint and joint_sd, split 0,
# 15 standard corruptions, severities 3 and 5): the 5 configurations of Figure 4.
#   m2                 source network, UCB threshold recalibrated on target cal rows
#   bn_n4000           BatchNorm statistics recomputed on 4,000 unlabeled adapt images (cached in cache_bn/)
#   head_grid_n4000    M8b head distillation (3,000 fit + 1,000 held-out for L2 grid)
#   head_k10_n1000     lightweight head distillation (750 fit rows of adapt[:1000], L2 = 0.01, 10 L-BFGS iters)
#   c_head_grid_n4000  combined bn_n4000 + head_grid_n4000 (from cache_bn/)
#
# Usage:
#   python scripts/03_diagnosis/bn_vs_heads.py [--workers 3] [--stage all|bn|heads] [--force]

import argparse
import copy
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from eesavings.adaptation import L2_GRID, adapt_heads, fit_head, head_logits, head_weights, split_by_exit
from eesavings.analysis import (CIFAR_DIR, N_CAL, consistency_losses, fractions_of, make_splits, measure,
                                ucb_index_fast)
from eesavings.data import CORRUPTIONS, NUM_CLASSES, load_cifar_c, to_tensor_batch
from eesavings.models import MultiExitResNet20, default_device, predict
from eesavings.scores import max_softmax
from eesavings.train import load_model

DEFAULT_RUNS = [f"{CIFAR_DIR}/{d}/{r}/seed0" for d in ["cifar10", "cifar100"] for r in ["joint", "joint_sd"]]
SEVERITIES = [3, 5]
EPS, DELTA = 0.05, 0.1
ADAPT, CAL, EVAL = make_splits(5)[0]
MEAS_ROWS = np.concatenate([CAL, EVAL])


def run_info(run_dir):
    dataset, regime, seed = run_dir.rstrip(os.sep).split(os.sep)[-3:]
    return {"dataset": dataset, "regime": regime, "seed": int(seed[4:])}


def run_name(run_dir):
    i = run_info(run_dir)
    return f"{i['dataset']}_{i['regime']}_seed{i['seed']}"


def cache_paths(cache_dir, name, corruption, severity):
    stem = os.path.join(cache_dir, f"{name}_{corruption}_sev{severity}_split0")
    return stem + "_logits.npy", stem + "_features.npy"


def bn_statistics(model, x):
    # Recompute running mean/var of every BatchNorm layer in one pass over unlabeled target images x
    adapted = copy.deepcopy(model).eval()

    def normalize(bn, h):
        n = h.numel() // h.shape[1]
        var, mean = torch.var_mean(h, dim=(0, 2, 3), correction=0)
        bn.running_mean.copy_(mean)
        bn.running_var.copy_(var * n / (n - 1))
        return F.batch_norm(h, mean, var, bn.weight, bn.bias, False, 0.0, bn.eps)

    with torch.no_grad():
        out = F.relu(normalize(adapted.bn1, adapted.conv1(x)))
        for block in adapted.blocks():
            h = normalize(block.bn1, block.conv1(out))
            h = normalize(block.bn2, block.conv2(F.relu(h)))
            out = F.relu(h + block.shortcut(out))
    return adapted


def measure_config(new, src, labels, fr):
    # new, src: (6000, 9, C) on concatenate([CAL, EVAL]); returns (scalars, head_records, curve)
    ev = np.arange(N_CAL, len(new))
    losses, exits = consistency_losses(new, max_softmax(new))
    k = ucb_index_fast(losses[:, :N_CAL], EPS, DELTA)
    m = measure(losses, exits, k, ev, fr)
    preds, preds_src = new.argmax(axis=2), src.argmax(axis=2)
    used = np.take_along_axis(preds, exits.T - 1, axis=1).T
    right_used = used == labels
    y = labels[ev]
    scalars = {
        "lambda": m["lambda"], "k": int(k), "risk": m["risk"], "savings": m["savings"],
        "acc_system": float(right_used[k, ev].mean()),
        "acc_exit9": float((preds[ev, -1] == y).mean()),
        "acc_exit9_src": float((preds_src[ev, -1] == y).mean()),
    }
    ref, ref_src = preds[ev, -1], preds_src[ev, -1]
    heads = []
    for l in range(preds.shape[1] - 1):
        agree, agree_src = preds[ev, l] == ref, preds_src[ev, l] == ref_src
        new_agree = agree & ~agree_src
        heads.append({
            "head": l + 1, "acc": float((preds[ev, l] == y).mean()), "agree": float(agree.mean()),
            "acc_src": float((preds_src[ev, l] == y).mean()), "agree_src": float(agree_src.mean()),
            "new_agree": float(new_agree.mean()),
            "new_agree_ref_wrong": float((new_agree & (ref != y)).mean()),
            "lost_agree": float((agree_src & ~agree).mean()),
        })
    curve = {
        "cost": np.asarray(fr)[exits[:, ev] - 1].mean(axis=1).astype(np.float32),
        "acc": right_used[:, ev].mean(axis=1).astype(np.float32),
        "risk": losses[:, ev].mean(axis=1).astype(np.float32),
    }
    return scalars, heads, curve


def fit_k10(features, exit9_logits, weights, biases, l2=0.01, max_iter=10):
    teacher = F.softmax(torch.as_tensor(np.asarray(exit9_logits), dtype=torch.float32), dim=1)
    new_w, new_b = [], []
    for x, w0, b0 in zip(split_by_exit(features), weights, biases):
        w, b = fit_head(torch.as_tensor(x), teacher, w0, b0, l2, max_iter=max_iter)
        new_w.append(w.numpy())
        new_b.append(b.numpy())
    return new_w, new_b


def run_bn_cache(run_dirs, corruptions, out_dir, data_dir, force):
    # Stage 1 (MPS/CPU): compute bn_n4000 logits and features for all 10,000 images into cache_bn/
    cache_dir = os.path.join(out_dir, "cache_bn")
    os.makedirs(cache_dir, exist_ok=True)
    device = torch.device(default_device())
    for run_dir in run_dirs:
        info, name = run_info(run_dir), run_name(run_dir)
        dataset = info["dataset"]
        model = None
        for corruption in corruptions:
            needed = [s for s in SEVERITIES
                      if force or not all(os.path.exists(p) for p in cache_paths(cache_dir, name, corruption, s))]
            if not needed:
                continue
            if model is None:
                model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]),
                                   os.path.join(run_dir, "model.pt")).to(device).eval()
            images, _ = load_cifar_c(dataset, corruption, data_dir)
            for s in needed:
                x_all = np.array(images[s - 1])
                adapted = bn_statistics(model, to_tensor_batch(x_all[ADAPT], dataset).to(device))
                z_all, _, f_all = predict(adapted, x_all, dataset, device, return_features=True)
                p_logits, p_feats = cache_paths(cache_dir, name, corruption, s)
                for path, arr in [(p_logits, z_all.astype(np.float32)), (p_feats, f_all.astype(np.float16))]:
                    with open(path + ".tmp", "wb") as f:
                        np.save(f, arr)
                    os.replace(path + ".tmp", path)
                print(f"BN cached {name} {corruption} sev {s}", flush=True)


def run_case(job):
    # Stage 2 (CPU): evaluate all 5 configs (m2, bn_n4000, head_grid_n4000, head_k10_n1000, c_head_grid_n4000)
    run_dir, corruption, out_dir, data_dir, force = job
    torch.set_num_threads(1)
    info, name = run_info(run_dir), run_name(run_dir)
    stem = f"{name}_{corruption}"
    p_runs = os.path.join(out_dir, "runs", f"{stem}.csv")
    p_heads = os.path.join(out_dir, "heads", f"{stem}.csv")
    p_curves = os.path.join(out_dir, "curves", f"{stem}.npz")
    if not force and all(os.path.exists(p) for p in (p_runs, p_heads, p_curves)):
        return stem

    t0 = time.time()
    dataset = info["dataset"]
    fr = fractions_of(dataset)
    weights, biases = head_weights(torch.load(os.path.join(run_dir, "model.pt"), map_location="cpu", weights_only=True))
    _, labels = load_cifar_c(dataset, corruption, data_dir)
    preds_dir = os.path.join(run_dir, "preds", "cifar_c")
    logits_c = np.load(os.path.join(preds_dir, f"{corruption}_logits.npy"), mmap_mode="r")
    feats_c = np.load(os.path.join(preds_dir, f"{corruption}_features.npy"), mmap_mode="r")
    cache_dir = os.path.join(out_dir, "cache_bn")

    runs_rows, head_rows, curve_list = [], [], []
    fit_4k, held_4k = ADAPT[:3000], ADAPT[3000:]
    fit_1k = ADAPT[:750]  # first 3/4 of adapt[:1000]

    for s in SEVERITIES:
        logits, feats = np.asarray(logits_c[s - 1]), np.asarray(feats_c[s - 1])
        src, y = logits[MEAS_ROWS], labels[MEAS_ROWS]
        p_bn_z, p_bn_f = cache_paths(cache_dir, name, corruption, s)
        bn_z, bn_f = np.load(p_bn_z), np.load(p_bn_f)

        configs = [("m2", src), ("bn_n4000", bn_z[MEAS_ROWS])]

        w_g, b_g, _ = adapt_heads(feats[fit_4k], logits[fit_4k, -1], feats[held_4k], logits[held_4k, -1],
                                  weights, biases, l2_grid=L2_GRID)
        hg = np.concatenate([head_logits(feats[MEAS_ROWS], w_g, b_g), src[:, -1:]], axis=1)
        configs.append(("head_grid_n4000", hg))

        w_k, b_k = fit_k10(feats[fit_1k], logits[fit_1k, -1], weights, biases)
        hk = np.concatenate([head_logits(feats[MEAS_ROWS], w_k, b_k), src[:, -1:]], axis=1)
        configs.append(("head_k10_n1000", hk))

        w_c, b_c, _ = adapt_heads(bn_f[fit_4k], bn_z[fit_4k, -1], bn_f[held_4k], bn_z[held_4k, -1],
                                  weights, biases, l2_grid=L2_GRID)
        chg = np.concatenate([head_logits(bn_f[MEAS_ROWS], w_c, b_c), bn_z[MEAS_ROWS, -1:]], axis=1)
        configs.append(("c_head_grid_n4000", chg))

        for cfg, new_logits in configs:
            scalars, hrecs, curve = measure_config(new_logits, src, y, fr)
            key = {**info, "corruption": corruption, "severity": s, "split": 0, "config": cfg}
            runs_rows.append({**key, **scalars})
            head_rows.extend({**key, **h} for h in hrecs)
            curve_list.append({"config": cfg, "severity": s, "split": 0, **curve})

    for sub in ("runs", "heads", "curves"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    pd.DataFrame(runs_rows).to_csv(p_runs + ".tmp", index=False)
    os.replace(p_runs + ".tmp", p_runs)
    pd.DataFrame(head_rows).to_csv(p_heads + ".tmp", index=False)
    os.replace(p_heads + ".tmp", p_heads)
    arrays = {k: np.asarray([c[k] for c in curve_list]) for k in ("config", "severity", "split")}
    arrays.update({k: np.stack([c[k] for c in curve_list]) for k in ("cost", "acc", "risk")})
    with open(p_curves + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(p_curves + ".tmp", p_curves)
    print(f"done {stem} ({time.time() - t0:.1f}s)", flush=True)
    return stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
    parser.add_argument("--corruptions", nargs="*", default=CORRUPTIONS)
    parser.add_argument("--out-dir", default="outputs/diagnosis/bn_vs_heads")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--stage", choices=["all", "bn", "heads"], default="all")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    if args.stage in ("all", "bn"):
        run_bn_cache(args.runs, args.corruptions, args.out_dir, args.data_dir, args.force)
    if args.stage in ("all", "heads"):
        jobs = [(r, c, args.out_dir, args.data_dir, args.force) for r in args.runs for c in args.corruptions]
        if args.workers > 1:
            with Pool(args.workers) as pool:
                pool.map(run_case, jobs, chunksize=1)
        else:
            for job in jobs:
                run_case(job)


if __name__ == "__main__":
    main()
