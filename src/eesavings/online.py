# Online stream simulator over the exported ResNet-20 logits.
#   - Disjoint pools (`disjoint_pools`): 4,000 calibration images (offline references M1, M2, M8c), 3,000 adaptation
#     images (seen before t_switch) and 3,000 evaluation images (seen from t_switch on, so the steady state never
#     reuses the images the maps were fitted on).
#   - Threshold controller with random audits (Kiyani et al. 2026; Gibbs et al. 2026), without an upper clip on
#     the threshold.
#   - Label-free adaptation (M7w, M7wg, M7wgd): per-class vector scaling of the heads (Guo et al. 2017) fitted by
#     importance-weighted distillation towards exit 9, with an optional total-variation start detector and
#     domain-change guard on the exit-1 probabilities.
#   - Static cost-aware exit rule (M4h): trained once on clean val data, no adaptation cost.
# All repetitions of a stream advance together: every state array has the repetitions on its first axis.

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.adaptation import MAX_ITER
from eesavings.analysis import LAMBDAS, consistency_losses, ucb_index_fast
from eesavings.savings import RESNET20_FULL_MACS

EPS, DELTA = 0.05, 0.1
N_CAL, N_ADAPT, N_EVAL = 4000, 3000, 3000
N_POOL = N_ADAPT + N_EVAL

# Threshold controller (M4 and every method built on it). After every input
#   lambda <- max(0, lambda + GAMMA * (audited * z / audit rate - EPS))
# where z = 1 if the exit used disagrees with exit 9 (known only when the input is audited).
AUDIT_RATE = 0.05
GAMMA = 2e-4
# adaptation phase (M7w, M7wg, M7wgd)
AUDIT_RATE_ADAPT = 0.25  # audit rate while the phase collects rows
N_TARGET = 3000          # rows used to fit the maps
HOLDOUT_EVERY = 4        # one image in 4 is kept out of the fit and used to restart the threshold
RESTART_TEST = 2.0       # restart only if the held-out risk is more than 2 standard errors away from EPS
EMA_WINDOW = 1000        # moving average of the exit-1 probabilities (start detector and guard)


def half_pools(n=10000, seed=0):
    # Deterministic 50/50 split (used by the CIFAR-10.1 offline check and by the batch-1 latency)
    order = np.random.default_rng(seed).permutation(n)
    return np.sort(order[:n // 2]), np.sort(order[n // 2:])


def disjoint_pools(n=10000, seed=0):
    # Calibration rows and stream rows (adaptation pool followed by evaluation pool) of the 10,000 test images
    order = np.random.default_rng(seed).permutation(n)
    calibration = order[:N_CAL]
    adaptation = order[N_CAL:N_CAL + N_ADAPT]
    evaluation = order[N_CAL + N_ADAPT:]
    return np.sort(calibration), np.concatenate([np.sort(adaptation), np.sort(evaluation)])


HOLDOUT_RANK = np.random.default_rng(1).permutation(N_POOL)


def is_holdout(row):
    # Fixed property of each pool image, so the same image never enters both the map fit and the threshold restart
    return HOLDOUT_RANK[row] % HOLDOUT_EVERY == HOLDOUT_EVERY - 1


def split_holdout(buffer):
    # Buffer entries are (domain, pool row, audited, audit rate). Returns (rows for the fit, held-out rows).
    fit_rows = [entry for entry in buffer if not is_holdout(entry[1])]
    holdout_rows = [entry for entry in buffer if is_holdout(entry[1])]
    return fit_rows, holdout_rows


def softmax_max(logits):
    # Max softmax probability and predicted class of every exit: logits (N, 9, C) -> (N, 9), (N, 9)
    shifted = logits - logits.max(axis=-1, keepdims=True)
    probabilities = np.exp(shifted)
    probabilities /= probabilities.sum(axis=-1, keepdims=True)
    return probabilities.max(axis=-1), logits.argmax(axis=-1)


def apply_vector_scaling(logits, scale, bias):
    # Per-class scale and bias on the logits of heads 1..8 (exit 9 is never changed)
    if scale is None:
        return logits
    mapped = logits.copy()
    mapped[:, :8] = logits[:, :8] * scale[None] + bias[None]
    return mapped


def tables(logits, scale=None, bias=None):
    # Max softmax scores of heads 1..8 (N, 8) and predicted classes of the 9 exits (N, 9), after the maps if given
    scores, predictions = softmax_max(apply_vector_scaling(logits, scale, bias))
    return scores[:, :8].astype(np.float32), predictions.astype(np.int16)


def fit_vector_scaling(logits, weights=None):
    # Per-class scale and bias of each head 1..8, fitted by distillation towards the softmax of exit 9
    # (full-batch L-BFGS, optionally importance-weighted). Returns scales (8, C), biases (8, C) and the number of
    # loss evaluations, which gives the cost of the fit.
    torch.set_num_threads(1)
    teacher = F.softmax(torch.as_tensor(logits[:, 8], dtype=torch.float32), dim=1)
    if weights is not None:
        weights = torch.as_tensor(np.asarray(weights, np.float64) / np.sum(weights), dtype=torch.float32)
    n_classes = logits.shape[2]
    scales = np.ones((8, n_classes), np.float32)
    biases = np.zeros((8, n_classes), np.float32)
    evaluations = 0
    for head in range(8):
        head_logits = torch.as_tensor(np.ascontiguousarray(logits[:, head]), dtype=torch.float32)
        scale = torch.ones(n_classes, requires_grad=True)
        bias = torch.zeros(n_classes, requires_grad=True)
        optimizer = torch.optim.LBFGS([scale, bias], max_iter=MAX_ITER, line_search_fn="strong_wolfe")

        def closure():
            nonlocal evaluations
            evaluations += 1
            optimizer.zero_grad()
            log_probabilities = F.log_softmax(head_logits * scale + bias, dim=1)
            if weights is None:
                loss = F.kl_div(log_probabilities, teacher, reduction="batchmean")
            else:
                loss = (weights * F.kl_div(log_probabilities, teacher, reduction="none").sum(dim=1)).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        scales[head], biases[head] = scale.detach().numpy(), bias.detach().numpy()
    return scales, biases, evaluations


def exit1_probabilities(logits):
    # Softmax of exit 1 with the source head (N, C): the label-free signal of the start detector and of the guard
    shifted = logits[:, 0].astype(np.float64)
    shifted -= shifted.max(axis=1, keepdims=True)
    probabilities = np.exp(shifted)
    return (probabilities / probabilities.sum(axis=1, keepdims=True)).astype(np.float32)


def fit_cost(evaluations, n_rows, n_classes, dataset):
    # Cost of a map fit, in full ResNet-20 forward passes
    return evaluations * 2 * n_rows * n_classes / RESNET20_FULL_MACS[dataset]


def risk_at(logits, weights, scale, bias, threshold):
    # Importance-weighted consistency risk at one threshold and its standard error
    scores, predictions = tables(logits, scale, bias)
    above = scores > threshold
    exits = np.where(above.any(axis=1), above.argmax(axis=1), 8)
    disagree = (predictions[np.arange(len(exits)), exits] != predictions[:, 8]).astype(float)
    normalized = weights / weights.sum()
    risk = float((normalized * disagree).sum())
    return risk, float(np.sqrt(((disagree - risk) ** 2 * normalized ** 2).sum()))


def restart_lambda(logits, weights, fractions, scale, bias):
    # Threshold with the largest importance-weighted savings among those with weighted risk <= EPS
    scores, predictions = tables(logits, scale, bias)
    above = scores[None, :, :] > LAMBDAS[:, None, None]
    exits = np.where(above.any(axis=2), above.argmax(axis=2), 8)
    exit_predictions = np.take_along_axis(predictions[None, :, :], exits[..., None], axis=2)[..., 0]
    disagree = (exit_predictions != predictions[None, :, 8]).astype(float)
    normalized = weights / weights.sum()
    risk = (disagree * normalized[None]).sum(axis=1)
    savings = 1.0 - (fractions[exits] * normalized[None]).sum(axis=1)
    best = int(np.argmax(np.where(risk <= EPS, savings, -np.inf)))
    return float(LAMBDAS[best])


def ucb_lambda(logits, scale=None, bias=None, scores=None):
    # Fast yet Safe threshold (WSR upper confidence bound on the consistency risk) from calibration logits.
    # `scores` replaces the max softmax of the heads (static cost-aware rule of M4h).
    mapped = apply_vector_scaling(logits, scale, bias)
    if scores is None:
        scores = tables(logits, scale, bias)[0]
    else:
        scores = np.asarray(scores, np.float32)
    confidences = np.concatenate([scores, np.ones((len(scores), 1), np.float32)], axis=1)
    losses, _ = consistency_losses(mapped, confidences)
    return float(LAMBDAS[ucb_index_fast(losses, EPS, DELTA)])


class Stream:
    # Segments [(domain, number of inputs), ...] seen by n_reps repetitions. rows[r, t] is the pool row of input t in
    # repetition r: from the adaptation pool before t_switch, from the evaluation pool after.
    def __init__(self, segments, n_reps, seed):
        self.names = list(dict.fromkeys(name for name, _ in segments))
        self.domains = np.concatenate([np.full(length, self.names.index(name)) for name, length in segments])
        n_inputs = len(self.domains)
        self.starts = list(np.cumsum([0] + [length for _, length in segments])[:-1])
        later_starts = [int(start) for start in self.starts if start >= 20000]
        self.t_switch = later_starts[0] if later_starts else min(25000, n_inputs)
        rng = np.random.default_rng(seed)
        self.rows = rng.integers(N_ADAPT, size=(n_reps, n_inputs))
        self.rows[:, self.t_switch:] = N_ADAPT + rng.integers(N_EVAL, size=(n_reps, n_inputs - self.t_switch))


def simulate(stream, base, fractions, dataset, method, threshold_init, seed):
    # Runs one method on every repetition of the stream. `method` holds the parts of the method:
    #   fixed_thresholds  one fixed threshold per segment, no audits (M1, M2)
    #   controller        threshold controller with audits (M4 and the methods built on it)
    #   score_tables      static cost-aware scores instead of the max softmax (M4h)
    #   swap              offline maps and threshold swapped in at a given input (M8c)
    #   adapt             adaptation phase, started at the shift ("oracle") or by the detector (M7w, M7wg, M7wgd)
    #   guard             back to the source heads when the inputs drift away after a fit (M7wg, M7wgd)
    # Returns per-input records (repetitions x inputs) and the list of events.
    # 1. Setup tables and state
    rng = np.random.default_rng(seed)
    n_reps, n_inputs = stream.rows.shape
    all_reps = np.arange(n_reps)
    names = stream.names
    labels = [base["labels"][name] for name in names]
    score_tables, prediction_tables = [], []
    for name in names:
        scores, predictions = tables(base["logits"][name])
        score_tables.append(np.broadcast_to(scores, (n_reps,) + scores.shape).copy())
        prediction_tables.append(np.broadcast_to(predictions, (n_reps,) + predictions.shape).copy())
    fixed_thresholds = method.get("fixed_thresholds")
    swap = method.get("swap")
    adapt = method.get("adapt")
    guard = method.get("guard")
    if method.get("score_tables") is not None and (adapt is not None or guard is not None or swap is not None):
        raise ValueError("static score_tables cannot be combined with adapt, guard, or swap")
    if method.get("score_tables") is not None:
        for domain_index, name in enumerate(names):
            score_tables[domain_index][:] = np.asarray(method["score_tables"][name], np.float32)[None]
    thresholds = np.full(n_reps, threshold_init, dtype=np.float64)
    record_keys = ["cost", "gross", "z", "audit", "correct", "lam"]
    out = {key: np.zeros((n_reps, n_inputs), dtype=np.float32) for key in record_keys}
    out["exit"] = np.zeros((n_reps, n_inputs), dtype=np.int8)
    events = []

    in_phase = np.zeros(n_reps, dtype=bool)
    phase_done = np.zeros(n_reps, dtype=bool)
    buffers = [[] for _ in range(n_reps)]
    n_fit_rows = np.zeros(n_reps, dtype=int)

    detector_start = adapt is not None and adapt["start"] == "detector"
    if guard is not None or detector_start:
        exit1_tables = [exit1_probabilities(base["logits"][name]) for name in names]
        clean_mean = exit1_probabilities(base["cal"]["clean"]).mean(axis=0).astype(np.float64)
        moving_mean = np.tile(clean_mean, (n_reps, 1))
    if guard is not None:
        source_tables = [tables(base["logits"][name]) for name in names]
        guard_reference = np.zeros_like(moving_mean)
        guard_armed = np.zeros(n_reps, dtype=bool)
        threshold_before_fit = np.zeros(n_reps)

    for t in range(n_inputs):
        # 2. Domain swap, start detector, and guard
        domain = stream.domains[t]
        if swap is not None and t == swap["t"]:
            for domain_index, name in enumerate(names):
                scores, predictions = tables(base["logits"][name], *swap["maps"])
                score_tables[domain_index][:], prediction_tables[domain_index][:] = scores[None], predictions[None]
            for rep in range(n_reps):
                events.append({"rep": rep, "t": t, "kind": "swap", "lam_before": float(thresholds[rep]),
                               "lam_after": float(swap["lam"])})
            thresholds[:] = swap["lam"]
        if fixed_thresholds is not None:
            segment = int(np.searchsorted(stream.starts, t, side="right") - 1)
            thresholds[:] = fixed_thresholds[segment]
        if adapt is not None:
            if adapt["start"] == "oracle":
                start = np.full(n_reps, t == adapt["t_start"])
            else:
                # Total variation distance between the moving exit-1 distribution and the clean calibration mean
                start = 0.5 * np.abs(moving_mean - clean_mean).sum(axis=1) > adapt["kappa"]
            new_phase = start & ~in_phase & ~phase_done
            in_phase |= new_phase
            for rep in np.flatnonzero(new_phase):
                events.append({"rep": int(rep), "t": t, "kind": "phase_start"})
        rows = stream.rows[:, t]
        if guard is not None or detector_start:
            moving_mean += (exit1_tables[domain][rows] - moving_mean) / EMA_WINDOW
        if guard is not None and guard_armed.any():
            # Roll back to source heads if exit-1 probabilities drift away from the post-fit reference
            distance = 0.5 * np.abs(moving_mean - guard_reference).sum(axis=1)
            for rep in np.flatnonzero(guard_armed & (distance > guard["kappa"])):
                for domain_index in range(len(names)):
                    score_tables[domain_index][rep], prediction_tables[domain_index][rep] = source_tables[domain_index]
                threshold_at_fire = float(thresholds[rep])
                thresholds[rep] = threshold_before_fit[rep]
                guard_armed[rep] = False
                events.append({"rep": int(rep), "t": t, "kind": "guard_fire", "tv": float(distance[rep]),
                               "lam_before": threshold_at_fire, "lam_after": float(thresholds[rep])})

        # 3. Exit decision, audit, and threshold update
        scores = score_tables[domain][all_reps, rows]
        predictions = prediction_tables[domain][all_reps, rows]
        above = scores > thresholds[:, None]
        exits = np.where(above.any(axis=1), above.argmax(axis=1), 8)
        predicted = predictions[all_reps, exits]
        disagree = (predicted != predictions[:, 8]) & (exits < 8)
        if adapt is not None:
            audit_rate = np.where(in_phase, AUDIT_RATE_ADAPT, AUDIT_RATE)
        else:
            audit_rate = np.full(n_reps, AUDIT_RATE)
        audited = (rng.random(n_reps) < audit_rate) & (exits < 8) & (fixed_thresholds is None)
        out["cost"][:, t] = fractions[exits] + audited * (fractions[8] - fractions[exits])
        out["gross"][:, t] = 1.0 - fractions[exits]
        out["z"][:, t] = disagree
        out["audit"][:, t] = audited
        out["correct"][:, t] = predicted == labels[domain][rows]
        out["lam"][:, t] = thresholds
        out["exit"][:, t] = exits
        if method.get("controller"):
            thresholds = np.maximum(0.0, thresholds + GAMMA * (audited * disagree / audit_rate - EPS))
        if adapt is None:
            continue

        # 4. Adaptation buffer and vector-scaling fit
        for rep in np.flatnonzero((audited | (exits == 8)) & in_phase):
            row = int(rows[rep])
            rate = float(audit_rate[rep]) if audited[rep] else 1.0
            buffers[rep].append((domain, row, bool(audited[rep]), rate))
            if not is_holdout(row):
                n_fit_rows[rep] += 1
        for rep in [rep for rep in np.flatnonzero(in_phase) if n_fit_rows[rep] >= N_TARGET]:
            fit_rows, holdout_rows = split_holdout(buffers[rep])
            logits = np.stack([base["logits"][names[domain_index]][row] for domain_index, row, _, _ in fit_rows])
            weights = np.array([1.0 / rate for _, _, _, rate in fit_rows])
            scale, bias, evaluations = fit_vector_scaling(logits, weights)
            train_cost = fit_cost(evaluations, len(fit_rows), logits.shape[2], dataset)
            out["cost"][rep, t] += train_cost
            for domain_index, name in enumerate(names):
                score_tables[domain_index][rep], prediction_tables[domain_index][rep] = tables(
                    base["logits"][name], scale, bias)
            threshold_before = float(thresholds[rep])
            if holdout_rows:
                holdout_logits = np.stack(
                    [base["logits"][names[domain_index]][row] for domain_index, row, _, _ in holdout_rows])
                holdout_weights = np.array([1.0 / rate for _, _, _, rate in holdout_rows])
                risk, standard_error = risk_at(holdout_logits, holdout_weights, scale, bias, thresholds[rep])
                if abs(risk - EPS) > RESTART_TEST * standard_error:
                    thresholds[rep] = restart_lambda(holdout_logits, holdout_weights, fractions, scale, bias)
            if guard is not None:
                guard_reference[rep] = moving_mean[rep]
                guard_armed[rep] = True
                threshold_before_fit[rep] = threshold_before
            events.append({"rep": int(rep), "t": t, "kind": "fit", "before_switch": bool(t < stream.t_switch),
                           "n_rows": len(fit_rows), "n_audit": int(sum(entry[2] for entry in fit_rows)),
                           "n_observed": len(buffers[rep]), "n_restart": len(holdout_rows),
                           "train_fwd": float(train_cost), "lam_before": threshold_before,
                           "lam_after": float(thresholds[rep])})
            in_phase[rep], phase_done[rep] = False, True
            buffers[rep], n_fit_rows[rep] = [], 0
    return out, events
