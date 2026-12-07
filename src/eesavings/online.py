# Online stream simulator over exported ResNet-20 logits:
#   - Disjoint pools (`disjoint_pools`): 4,000 calibration (offline references M1, M2, M8c), 3,000 adaptation (drawn before
#     t_switch), and 3,000 evaluation (drawn from t_switch onward, so steady-state inputs never reuse fit images).
#   - Threshold controller with random audits (Kiyani et al. 2026; Gibbs et al. 2026), no upper clip so the Freedman
#     long-run bound of docs/controller_bound.md holds.
#   - Lightweight label-free adaptation (M7w, M7wg, M7wgd): per-class vector scaling (Guo et al. 2017) fitted by
#     importance-weighted distillation towards exit 9, optional total-variation start detector and domain-change guard
#     on exit-1 probabilities.
#   - Static cost-aware exit rule (M4h): trained once on clean val data, zero adaptation cost.
# Vectorized over R repetitions (first axis of every state array).

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.adaptation import MAX_ITER
from eesavings.analysis import LAMBDAS, consistency_losses, ucb_index_fast
from eesavings.savings import RESNET20_FULL_MACS

EPS, DELTA = 0.05, 0.1
N_CAL, N_ADAPT, N_EVAL = 4000, 3000, 3000
N_POOL = N_ADAPT + N_EVAL


def half_pools(n=10000, seed=0):
    # Deterministic 50/50 split (used by the CIFAR-10.1 offline check and batch-1 latency)
    perm = np.random.default_rng(seed).permutation(n)
    half = n // 2
    return np.sort(perm[:half]), np.sort(perm[half:])


def disjoint_pools(n=10000, seed=0):
    perm = np.random.default_rng(seed).permutation(n)
    cal, adapt, ev = perm[:N_CAL], perm[N_CAL:N_CAL + N_ADAPT], perm[N_CAL + N_ADAPT:]
    return np.sort(cal), np.concatenate([np.sort(adapt), np.sort(ev)])


HOLD_RANK = np.random.default_rng(1).permutation(N_POOL)


def is_holdout(row, k):
    # Fixed property of each image index so the same image never enters both map training and lambda restart
    return HOLD_RANK[row] % k == k - 1


def softmax_max(logits):
    z = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    return p.max(axis=-1), logits.argmax(axis=-1)


def apply_diag(logits, scale, bias):
    if scale is None:
        return logits
    out = logits.copy()
    out[:, :8] = logits[:, :8] * scale[None] + bias[None]
    return out


def tables(logits, scale=None, bias=None):
    s, p = softmax_max(apply_diag(logits, scale, bias))
    return s[:, :8].astype(np.float32), p.astype(np.int16)


def fit_diag(logits, weights=None):
    # Per-class vector scaling (scale, bias) per head by distillation towards exit 9 (full-batch L-BFGS)
    torch.set_num_threads(1)
    teacher = F.softmax(torch.as_tensor(logits[:, 8], dtype=torch.float32), dim=1)
    w = None if weights is None else torch.as_tensor(np.asarray(weights, np.float64) / np.sum(weights),
                                                      dtype=torch.float32)
    c = logits.shape[2]
    scales, biases, evals = np.ones((8, c), np.float32), np.zeros((8, c), np.float32), 0
    for l in range(8):
        z = torch.as_tensor(np.ascontiguousarray(logits[:, l]), dtype=torch.float32)
        d, a = torch.ones(c, requires_grad=True), torch.zeros(c, requires_grad=True)
        opt = torch.optim.LBFGS([d, a], max_iter=MAX_ITER, line_search_fn="strong_wolfe")
        count = [0]

        def closure():
            count[0] += 1
            opt.zero_grad()
            log_p = F.log_softmax(z * d + a, dim=1)
            if w is None:
                loss = F.kl_div(log_p, teacher, reduction="batchmean")
            else:
                loss = (w * F.kl_div(log_p, teacher, reduction="none").sum(dim=1)).sum()
            loss.backward()
            return loss

        opt.step(closure)
        scales[l], biases[l], evals = d.detach().numpy(), a.detach().numpy(), evals + count[0]
    return scales, biases, evals


def exit1_probs(logits):
    # Source exit-1 softmax probabilities (N, C): label-free signal for start detector and domain-change guard
    z = logits[:, 0].astype(np.float64)
    z -= z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return (p / p.sum(axis=1, keepdims=True)).astype(np.float32)


def fit_cost(evals, n_rows, n_classes, dataset):
    return evals * 2 * n_rows * n_classes / RESNET20_FULL_MACS[dataset]


def risk_at(logits, weights, scale, bias, lam):
    s, p = tables(logits, scale, bias)
    above = s > lam
    e = np.where(above.any(axis=1), above.argmax(axis=1), 8)
    z = (p[np.arange(len(e)), e] != p[:, 8]).astype(float)
    w = weights / weights.sum()
    r = float((w * z).sum())
    return r, float(np.sqrt(((z - r) ** 2 * w ** 2).sum()))


def restart_lambda(logits, weights, fr, scale, bias):
    s, p = tables(logits, scale, bias)
    above = s[None, :, :] > LAMBDAS[:, None, None]
    exits = np.where(above.any(axis=2), above.argmax(axis=2), 8)
    z = (np.take_along_axis(p[None, :, :], exits[..., None], axis=2)[..., 0] != p[None, :, 8]).astype(float)
    w = weights / weights.sum()
    risk = (z * w[None]).sum(axis=1)
    savings = 1.0 - (fr[exits] * w[None]).sum(axis=1)
    k = int(np.argmax(np.where(risk <= EPS, savings, -np.inf)))
    return float(LAMBDAS[k])


def ucb_lambda(logits, scale=None, bias=None, scores=None):
    mapped = apply_diag(logits, scale, bias)
    s = tables(logits, scale, bias)[0] if scores is None else np.asarray(scores, np.float32)
    conf = np.concatenate([s, np.ones((len(s), 1), np.float32)], axis=1)
    losses, _ = consistency_losses(mapped, conf)
    return float(LAMBDAS[ucb_index_fast(losses, EPS, DELTA)])


class Stream:
    def __init__(self, segments, n_rep, seed):
        self.segments = segments
        self.names = []
        for name, _ in segments:
            if name not in self.names:
                self.names.append(name)
        self.dom = np.concatenate([np.full(n, self.names.index(name)) for name, n in segments])
        self.T = len(self.dom)
        self.starts = list(np.cumsum([0] + [n for _, n in segments])[:-1])
        later = [int(s) for s in self.starts if s >= 20000]
        self.t_switch = later[0] if later else min(25000, self.T)
        rng = np.random.default_rng(seed)
        self.idx = rng.integers(N_ADAPT, size=(n_rep, self.T))
        self.idx[:, self.t_switch:] = N_ADAPT + rng.integers(N_EVAL, size=(n_rep, self.T - self.t_switch))


def simulate(stream, base, fr, dataset, method, lam_init, pi, gamma, seed):
    rng = np.random.default_rng(seed)
    R, T = stream.idx.shape
    rep = np.arange(R)
    names = stream.names
    labels = [base["labels"][n] for n in names]
    S, P = [], []
    for n in names:
        s, p = tables(base["logits"][n])
        S.append(np.broadcast_to(s, (R,) + s.shape).copy())
        P.append(np.broadcast_to(p, (R,) + p.shape).copy())
    if method.get("score_tables") is not None:
        if any(method.get(k) is not None for k in ("phase", "swap", "guard")):
            raise ValueError("score_tables replaces the max softmax of the source heads: no maps with it")
        for k, n in enumerate(names):
            S[k][:] = np.asarray(method["score_tables"][n], np.float32)[None]
    lam = np.full(R, lam_init, dtype=np.float64)
    out = {k: np.zeros((R, T), dtype=np.float32) for k in ["cost", "gross", "z", "audit", "correct", "lam"]}
    out["exit"] = np.zeros((R, T), dtype=np.int8)
    events = []
    ph = method.get("phase")
    in_phase = np.zeros(R, dtype=bool)
    done_phase = np.zeros(R, dtype=bool)
    buffers = [[] for _ in range(R)]
    no_audit = method.get("lam_segments") is not None
    hold = ph.get("restart_holdout", 0.0) if ph is not None else 0.0
    k_hold = int(round(1 / hold)) if hold else 0
    n_train = np.zeros(R, dtype=int)

    def split_rows(rows):
        if not hold:
            return rows, rows
        return ([row for row in rows if not is_holdout(row[1], k_hold)],
                [row for row in rows if is_holdout(row[1], k_hold)])

    swap = method.get("swap")
    guard = method.get("guard")
    tv_start = ph is not None and ph["trigger"] == "tv"
    if guard is not None or tv_start:
        if guard is not None and tv_start and guard["window"] != ph["window"]:
            raise ValueError("guard and start detector share one EMA: give them the same window")
        window_p = guard["window"] if guard is not None else ph["window"]
        P1 = [exit1_probs(base["logits"][n]) for n in names]
        clean_p = exit1_probs(base["cal"]["clean"]).mean(axis=0).astype(np.float64)
        ema_p = np.tile(clean_p, (R, 1))
    if guard is not None:
        src_tables = [tables(base["logits"][n]) for n in names]
        ref_p = np.zeros_like(ema_p)
        armed = np.zeros(R, dtype=bool)
        lam_pre = np.zeros(R)

    for t in range(T):
        d = stream.dom[t]
        if swap is not None and t == swap["t"]:
            for k, n in enumerate(names):
                s, p = tables(base["logits"][n], *swap["maps"])
                S[k][:], P[k][:] = s[None], p[None]
            for r in range(R):
                events.append({"rep": r, "t": t, "kind": "swap", "lam_before": float(lam[r]),
                               "lam_after": float(swap["lam"])})
            lam[:] = swap["lam"]
        if method.get("lam_segments") is not None:
            seg = int(np.searchsorted(stream.starts, t, side="right") - 1)
            lam[:] = method["lam_segments"][seg]
        if ph is not None:
            if ph["trigger"] == "oracle":
                start = np.full(R, t == ph["t_start"])
            else:
                start = (0.5 * np.abs(ema_p - clean_p).sum(axis=1) > ph["kappa"]) & (t >= ph["t_min"])
            new = start & ~in_phase & ~done_phase
            in_phase |= new
            for r in np.flatnonzero(new):
                events.append({"rep": int(r), "t": t, "kind": "phase_start"})
        idx = stream.idx[:, t]
        if guard is not None or tv_start:
            ema_p += (P1[d][idx] - ema_p) / window_p
        if guard is not None and armed.any():
            tv = 0.5 * np.abs(ema_p - ref_p).sum(axis=1)
            for r in np.flatnonzero(armed & (tv > guard["kappa"])):
                for k in range(len(names)):
                    S[k][r], P[k][r] = src_tables[k]
                lam_fire = float(lam[r])
                lam[r] = lam_pre[r]
                armed[r] = False
                events.append({"rep": int(r), "t": t, "kind": "guard_fire", "tv": float(tv[r]),
                               "lam_before": lam_fire, "lam_after": float(lam[r])})
        s = S[d][rep, idx]
        p = P[d][rep, idx]
        above = s > lam[:, None]
        e = np.where(above.any(axis=1), above.argmax(axis=1), 8)
        pe = p[rep, e]
        z = (pe != p[:, 8]) & (e < 8)
        pi_t = np.where(in_phase, ph["pi_a"], pi) if ph is not None else np.full(R, pi)
        audit = (rng.random(R) < pi_t) & (e < 8) & (not no_audit)
        out["cost"][:, t] = fr[e] + audit * (fr[8] - fr[e])
        out["gross"][:, t] = 1.0 - fr[e]
        out["z"][:, t] = z
        out["audit"][:, t] = audit
        out["correct"][:, t] = pe == labels[d][idx]
        out["lam"][:, t] = lam
        out["exit"][:, t] = e
        x = audit * z / pi_t
        if method.get("controller"):
            lam = np.maximum(0.0, lam + gamma * (x - EPS))
        if ph is None:
            continue
        for r in np.flatnonzero((audit | (e == 8)) & in_phase):
            buffers[r].append((d, int(idx[r]), bool(audit[r]), float(pi_t[r]) if audit[r] else 1.0))
            if not hold or not is_holdout(int(idx[r]), k_hold):
                n_train[r] += 1
        for r in [r for r in np.flatnonzero(in_phase) if n_train[r] >= ph["n_target"]]:
            rows = split_rows(buffers[r])[0]
            logits = np.stack([base["logits"][names[dd]][ii] for dd, ii, _, _ in rows])
            weights = np.array([1.0 / q for _, _, _, q in rows]) if ph.get("weighted") else None
            scale, bias, evals = fit_diag(logits, weights)
            train = fit_cost(evals, len(rows), logits.shape[2], dataset)
            out["cost"][r, t] += train
            for k, n in enumerate(names):
                S[k][r], P[k][r] = tables(base["logits"][n], scale, bias)
            lam_before = float(lam[r])
            obs = split_rows(buffers[r])[1] if ph.get("restart") else []
            if ph.get("restart") and obs:
                logits_obs = np.stack([base["logits"][names[dd]][ii] for dd, ii, _, _ in obs])
                weights = np.array([1.0 / q for _, _, _, q in obs])
                test = ph.get("restart_test", 0.0)
                r_cur, se_cur = risk_at(logits_obs, weights, scale, bias, lam[r]) if test else (np.inf, 0.0)
                if abs(r_cur - EPS) > test * se_cur:
                    lam[r] = restart_lambda(logits_obs, weights, fr, scale, bias)
            if guard is not None:
                ref_p[r], armed[r], lam_pre[r] = ema_p[r], True, lam_before
            events.append({"rep": int(r), "t": t, "kind": "fit", "before_switch": bool(t < stream.t_switch),
                           "n_rows": len(rows), "n_audit": int(sum(row[2] for row in rows)),
                           "n_observed": len(buffers[r]),
                           "n_restart": len(obs) if hold else 0,
                           "train_fwd": float(train), "lam_before": lam_before, "lam_after": float(lam[r])})
            in_phase[r], done_phase[r] = False, True
            buffers[r], n_train[r] = [], 0
    return out, events
