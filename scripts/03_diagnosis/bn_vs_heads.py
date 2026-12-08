"""Compare offline BatchNorm adaptation and head adaptation for Figure 4.

Evaluates baseline, BatchNorm, head-adaptation, and combined configurations on
seed-0 `joint` and `joint_sd` split 0 across severities 3 and 5.
"""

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

DEFAULT_RUNS = [
    f"{CIFAR_DIR}/{dataset}/{regime}/seed0"
    for dataset in ["cifar10", "cifar100"]
    for regime in ["joint", "joint_sd"]
]
SEVERITIES = [3, 5]
EPS, DELTA = 0.05, 0.1
ADAPT, CAL, EVAL = make_splits(5)[0]
MEAS_ROWS = np.concatenate([CAL, EVAL])


def run_info(network_dir):
    dataset, regime, seed = network_dir.rstrip(os.sep).split(os.sep)[-3:]
    return {"dataset": dataset, "regime": regime, "seed": int(seed[4:])}


def run_name(network_dir):
    info = run_info(network_dir)
    return f"{info['dataset']}_{info['regime']}_seed{info['seed']}"


def cache_paths(cache_dir, name, corruption, severity):
    stem = os.path.join(cache_dir, f"{name}_{corruption}_sev{severity}_split0")
    return stem + "_logits.npy", stem + "_features.npy"


def bn_statistics(model, images):
    """Return a copy of `model` with BatchNorm running statistics recomputed on unlabeled `images`."""
    adapted = copy.deepcopy(model).eval()

    def normalize(bn_layer, activations):
        """Update one BatchNorm layer with exact batch mean and Bessel-corrected running variance."""
        n_elements = activations.numel() // activations.shape[1]
        # Normalize with biased batch variance and store Bessel-corrected variance to match PyTorch BatchNorm2d.
        variance, mean = torch.var_mean(activations, dim=(0, 2, 3), correction=0)
        bn_layer.running_mean.copy_(mean)
        bn_layer.running_var.copy_(variance * n_elements / (n_elements - 1))
        return F.batch_norm(activations, mean, variance, bn_layer.weight, bn_layer.bias, False, 0.0, bn_layer.eps)

    with torch.no_grad():
        out = F.relu(normalize(adapted.bn1, adapted.conv1(images)))
        for block in adapted.blocks():
            hidden = normalize(block.bn1, block.conv1(out))
            hidden = normalize(block.bn2, block.conv2(F.relu(hidden)))
            out = F.relu(hidden + block.shortcut(out))
    return adapted


def measure_config(new_logits, source_logits, labels, fractions):
    """Calibrate UCB-WSR on the first `N_CAL` rows and return scalars, head error-copying stats, and frontier curve."""
    eval_slice = np.arange(N_CAL, len(new_logits))
    losses, exits = consistency_losses(new_logits, max_softmax(new_logits))
    threshold_index = ucb_index_fast(losses[:, :N_CAL], EPS, DELTA)
    metrics = measure(losses, exits, threshold_index, eval_slice, fractions)
    predictions = new_logits.argmax(axis=2)
    source_predictions = source_logits.argmax(axis=2)
    used_predictions = np.take_along_axis(predictions, exits.T - 1, axis=1).T
    right_used = used_predictions == labels
    eval_labels = labels[eval_slice]
    scalars = {
        "lambda": metrics["lambda"],
        "k": int(threshold_index),
        "risk": metrics["risk"],
        "savings": metrics["savings"],
        "acc_system": float(right_used[threshold_index, eval_slice].mean()),
        "acc_exit9": float((predictions[eval_slice, -1] == eval_labels).mean()),
        "acc_exit9_src": float((source_predictions[eval_slice, -1] == eval_labels).mean()),
    }
    reference = predictions[eval_slice, -1]
    source_reference = source_predictions[eval_slice, -1]
    heads = []
    for exit_index in range(predictions.shape[1] - 1):
        # Measure how many newly gained exit-9 agreements occur when exit 9 is wrong.
        agree = predictions[eval_slice, exit_index] == reference
        source_agree = source_predictions[eval_slice, exit_index] == source_reference
        new_agree = agree & ~source_agree
        heads.append({
            "head": exit_index + 1,
            "acc": float((predictions[eval_slice, exit_index] == eval_labels).mean()),
            "agree": float(agree.mean()),
            "acc_src": float((source_predictions[eval_slice, exit_index] == eval_labels).mean()),
            "agree_src": float(source_agree.mean()),
            "new_agree": float(new_agree.mean()),
            "new_agree_ref_wrong": float((new_agree & (reference != eval_labels)).mean()),
            "lost_agree": float((source_agree & ~agree).mean()),
        })
    curve = {
        "cost": np.asarray(fractions)[exits[:, eval_slice] - 1].mean(axis=1).astype(np.float32),
        "acc": right_used[:, eval_slice].mean(axis=1).astype(np.float32),
        "risk": losses[:, eval_slice].mean(axis=1).astype(np.float32),
    }
    return scalars, heads, curve


def fit_k10(features, exit9_logits, weights, biases, l2=0.01, max_iter=10):
    """Fit exits 1..8 with fixed `l2 = 0.01` and 10 L-BFGS iterations (`head_k10_n1000`)."""
    teacher = F.softmax(torch.as_tensor(np.asarray(exit9_logits), dtype=torch.float32), dim=1)
    new_weights, new_biases = [], []
    for block_features, source_weight, source_bias in zip(split_by_exit(features), weights, biases):
        weight, bias, _ = fit_head(torch.as_tensor(block_features), teacher, source_weight, source_bias,
                                   l2, max_iter=max_iter)
        new_weights.append(weight.numpy())
        new_biases.append(bias.numpy())
    return new_weights, new_biases


def run_bn_cache(run_dirs, corruptions, out_dir, data_dir, force):
    """Cache BN-adapted logits and float16 pooled head features on all 10,000 images into `cache_bn/`."""
    cache_dir = os.path.join(out_dir, "cache_bn")
    os.makedirs(cache_dir, exist_ok=True)
    device = torch.device(default_device())
    for network_dir in run_dirs:
        info = run_info(network_dir)
        name = run_name(network_dir)
        dataset = info["dataset"]
        model = None
        for corruption in corruptions:
            needed = [
                severity for severity in SEVERITIES
                if force or not all(os.path.exists(path) for path in cache_paths(cache_dir, name, corruption, severity))
            ]
            if not needed:
                continue
            if model is None:
                model = load_model(
                    MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(network_dir, "model.pt")
                ).to(device).eval()
            images, _ = load_cifar_c(dataset, corruption, data_dir)
            for severity in needed:
                all_images = np.array(images[severity - 1])
                adapted = bn_statistics(model, to_tensor_batch(all_images[ADAPT], dataset).to(device))
                bn_logits, _, bn_features = predict(adapted, all_images, dataset, device, return_features=True)
                logits_path, features_path = cache_paths(cache_dir, name, corruption, severity)
                for path, array in [(logits_path, bn_logits.astype(np.float32)),
                                    (features_path, bn_features.astype(np.float16))]:
                    with open(path + ".tmp", "wb") as f:
                        np.save(f, array)
                    os.replace(path + ".tmp", path)
                print(f"BN cached {name} {corruption} sev {severity}", flush=True)


def run_case(job):
    """Evaluate all five Figure-4 adaptation configurations for one `(model, corruption)` job."""
    network_dir, corruption, out_dir, data_dir, force = job
    torch.set_num_threads(1)
    info = run_info(network_dir)
    name = run_name(network_dir)
    stem = f"{name}_{corruption}"
    runs_path = os.path.join(out_dir, "runs", f"{stem}.csv")
    heads_path = os.path.join(out_dir, "heads", f"{stem}.csv")
    curves_path = os.path.join(out_dir, "curves", f"{stem}.npz")
    if not force and all(os.path.exists(path) for path in (runs_path, heads_path, curves_path)):
        return stem

    start_time = time.time()
    dataset = info["dataset"]
    fractions = fractions_of(dataset)
    weights, biases = head_weights(
        torch.load(os.path.join(network_dir, "model.pt"), map_location="cpu", weights_only=True)
    )
    _, labels = load_cifar_c(dataset, corruption, data_dir)
    preds_dir = os.path.join(network_dir, "preds", "cifar_c")
    all_logits = np.load(os.path.join(preds_dir, f"{corruption}_logits.npy"), mmap_mode="r")
    all_features = np.load(os.path.join(preds_dir, f"{corruption}_features.npy"), mmap_mode="r")
    cache_dir = os.path.join(out_dir, "cache_bn")

    runs_rows, head_rows, curve_list = [], [], []
    fit_4k, held_4k = ADAPT[:3000], ADAPT[3000:]
    # Budget variant uses the same 3/4 training share from the first 1,000 adaptation rows.
    fit_1k = ADAPT[:750]

    for severity in SEVERITIES:
        logits = np.asarray(all_logits[severity - 1])
        features = np.asarray(all_features[severity - 1])
        source_meas = logits[MEAS_ROWS]
        meas_labels = labels[MEAS_ROWS]
        bn_logits_path, bn_features_path = cache_paths(cache_dir, name, corruption, severity)
        bn_logits = np.load(bn_logits_path)
        bn_features = np.load(bn_features_path)

        configs = [("m2", source_meas), ("bn_n4000", bn_logits[MEAS_ROWS])]

        grid_weights, grid_biases, _ = adapt_heads(
            features[fit_4k], logits[fit_4k, -1], features[held_4k], logits[held_4k, -1],
            weights, biases, l2_grid=L2_GRID,
        )
        head_grid_logits = np.concatenate([head_logits(features[MEAS_ROWS], grid_weights, grid_biases),
                                           source_meas[:, -1:]], axis=1)
        configs.append(("head_grid_n4000", head_grid_logits))

        k10_weights, k10_biases = fit_k10(features[fit_1k], logits[fit_1k, -1], weights, biases)
        head_k10_logits = np.concatenate([head_logits(features[MEAS_ROWS], k10_weights, k10_biases),
                                          source_meas[:, -1:]], axis=1)
        configs.append(("head_k10_n1000", head_k10_logits))

        combined_weights, combined_biases, _ = adapt_heads(
            bn_features[fit_4k], bn_logits[fit_4k, -1], bn_features[held_4k], bn_logits[held_4k, -1],
            weights, biases, l2_grid=L2_GRID,
        )
        combined_logits = np.concatenate([head_logits(bn_features[MEAS_ROWS], combined_weights, combined_biases),
                                          bn_logits[MEAS_ROWS, -1:]], axis=1)
        configs.append(("c_head_grid_n4000", combined_logits))

        for config_name, config_logits in configs:
            scalars, head_records, curve = measure_config(config_logits, source_meas, meas_labels, fractions)
            key = {**info, "corruption": corruption, "severity": severity, "split": 0, "config": config_name}
            runs_rows.append({**key, **scalars})
            head_rows.extend({**key, **record} for record in head_records)
            curve_list.append({"config": config_name, "severity": severity, "split": 0, **curve})

    for subfolder in ("runs", "heads", "curves"):
        os.makedirs(os.path.join(out_dir, subfolder), exist_ok=True)
    pd.DataFrame(runs_rows).to_csv(runs_path + ".tmp", index=False)
    os.replace(runs_path + ".tmp", runs_path)
    pd.DataFrame(head_rows).to_csv(heads_path + ".tmp", index=False)
    os.replace(heads_path + ".tmp", heads_path)
    arrays = {key: np.asarray([entry[key] for entry in curve_list]) for key in ("config", "severity", "split")}
    arrays.update({key: np.stack([entry[key] for entry in curve_list]) for key in ("cost", "acc", "risk")})
    with open(curves_path + ".tmp", "wb") as f:
        np.savez(f, **arrays)
    os.replace(curves_path + ".tmp", curves_path)
    print(f"done {stem} ({time.time() - start_time:.1f}s)", flush=True)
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
        jobs = [
            (network_dir, corruption, args.out_dir, args.data_dir, args.force)
            for network_dir in args.runs
            for corruption in args.corruptions
        ]
        if args.workers > 1:
            with Pool(args.workers) as pool:
                pool.map(run_case, jobs, chunksize=1)
        else:
            for job in jobs:
                run_case(job)


if __name__ == "__main__":
    main()
