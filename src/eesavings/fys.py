# Fast yet Safe (Jazbec et al. 2024): risk control of an early-exit network with one shared threshold.
# Ported from metodj/RC-EENN (commit 3db9a52: img_cls/utils.py, rc/risk_control.py, rc/bounds.py).
#
# Conventions:
#   logits (N, L, C), confidences (N, L); exits are 1-indexed (1..L, L is the final exit).
#   An input leaves at the first exit whose confidence is strictly above lambda.
#   losses (K, N): row k is the k-th lambda of a DESCENDING grid (row 0 is lambda = 1, no early exit).

import numpy as np
from scipy.optimize import brentq


def softmax(x, axis=None):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def conf_measures(input_tensor, input_type="logits", conf_measure="top_softmax"):
    assert len(input_tensor.shape) == 3
    assert input_type in ["logits", "probs"]
    if conf_measure != "top_softmax":
        raise ValueError(f"conf_measure: {conf_measure} not implemented")
    if input_type == "logits":
        input_tensor = softmax(input_tensor, axis=2)
    return np.max(input_tensor, axis=2)


def compute_exits(conf, threshold):
    assert len(conf.shape) == 2
    assert 0 <= threshold <= 1
    mask = (conf > threshold).astype(np.int32)
    exits = np.argmax(mask, axis=1)
    exits[np.sum(mask, axis=1) == 0] = mask.shape[1] - 1
    return exits + 1


def get_preds_per_exit(logits):
    preds = np.argmax(logits, axis=2)
    return {l: preds[:, l] for l in range(logits.shape[1])}


def get_acc_per_exit(preds, targets):
    return [(targets == preds[l]).sum() / len(targets) for l in range(len(preds))]


def brier_score(conf, labels, mean=False, C=1.0):
    labels_one_hot = np.eye(conf.shape[1])[labels]
    brier = np.mean((conf - labels_one_hot) ** 2, axis=1) if mean else np.sum((conf - labels_one_hot) ** 2, axis=1)
    return C * brier


def compute_risk(output_early, output_full, criterion, gt_labels=None, non_negative=True):
    assert output_early.shape == output_full.shape, "Prediction shapes must match."
    if criterion == "prediction-consistency":
        loss = 1.0 - (output_full == output_early).astype(np.float32)
    elif criterion == "prediction-gt-gap":
        assert gt_labels is not None, "Ground truth labels must be provided."
        loss = (output_early != gt_labels).astype(np.float32) - (output_full != gt_labels).astype(np.float32)
    elif criterion == "confidence-brier":
        assert gt_labels is not None, "Ground truth labels must be provided."
        loss = brier_score(output_early, gt_labels) - brier_score(output_full, gt_labels)
    elif criterion == "confidence-brier-top-pred":
        top = output_full.argmax(axis=1)
        loss = brier_score(output_early, top) - brier_score(output_full, top)
    else:
        raise ValueError(f"Invalid risk measure: {criterion}")
    if non_negative:
        loss = np.maximum(loss, 0.0)
    return loss.mean(), loss


def ucb_wsr(x, delta, maxiters=1000, B=1, eps=1e-10):
    # Waudby-Smith-Ramdas upper confidence bound on the mean of x, valid with probability 1 - delta
    n = x.shape[0]
    muhat = (np.cumsum(x) + 0.5) / (1 + np.array(range(1, n + 1)))
    sigma2hat = (np.cumsum((x - muhat) ** 2) + 0.25) / (1 + np.array(range(1, n + 1)))
    sigma2hat[1:] = sigma2hat[:-1]
    sigma2hat[0] = 0.25
    nu = np.minimum(np.sqrt(2 * np.log(1 / delta) / n / sigma2hat), 1 / B)

    def _Kn(mu):
        return np.max(np.cumsum(np.log(1 - nu * (x - mu)))) + np.log(delta)

    if _Kn(1) < 0:
        return B
    if _Kn(eps) > 0:
        return eps
    return brentq(_Kn, eps, 1 - eps, maxiter=maxiters)


def crc_lam(losses, epsilon, loss_bound=1.0):
    _, n_cal = losses.shape
    risk = losses.mean(axis=1)
    ucb = (n_cal + 1) * epsilon / n_cal - loss_bound / n_cal
    lams = (risk <= ucb).nonzero()[0]
    return int(lams.max()) if len(lams) else 0


def find_first_gap(arr):
    if len(arr) == 0:
        return 0
    for i in range(len(arr)):
        if arr[i] != i:
            return max(0, i - 1)
    return len(arr) - 1


def rc_main_fast(losses, exits, eps_grid, rcp_types, loss_bound=1, n_trials=5, n_cal=100, delta=0.1, seed=42):
    for rcp in rcp_types:
        assert rcp in ["ucb-wsr", "crc"], rcp
    assert losses.shape[0] == exits.shape[0]
    np.random.seed(seed)
    K, N = losses.shape
    test_risk = {r: [] for r in rcp_types}
    eff_gains = {r: [] for r in rcp_types}
    lam_ids = {r: [] for r in rcp_types}

    for _ in range(n_trials):
        cal_ids = np.random.choice(N, n_cal, replace=False)
        test_ids = np.setdiff1d(np.arange(N), cal_ids)
        cal_losses = losses[:, cal_ids]
        test_means = losses[:, test_ids].mean(axis=1)
        if "ucb-wsr" in rcp_types:
            ucbs = np.array([ucb_wsr(cal_losses[k], delta=delta, B=loss_bound) for k in range(K)])
        for rcp in rcp_types:
            ids = [
                find_first_gap((ucbs < eps).nonzero()[0]) if rcp == "ucb-wsr"
                else crc_lam(cal_losses, eps, loss_bound=loss_bound)
                for eps in eps_grid
            ]
            test_risk[rcp].append([test_means[i] for i in ids])
            eff_gains[rcp].append([exits[i] for i in ids])
            lam_ids[rcp].append(ids)

    last_lams = {r: lam_ids[r][-1] for r in rcp_types}
    lam_ids = {r: np.array(v) for r, v in lam_ids.items()}
    return test_risk, eff_gains, last_lams, lam_ids


def losses_and_exits(logits, targets, lambdas, risk_type, non_negative=False, conf=None):
    if conf is None:
        conf = conf_measures(logits)
    preds = np.argmax(logits, axis=2)
    preds_full = preds[:, -1]
    probs_full = softmax(logits[:, -1], axis=1)

    lam_losses, lam_exits = [], []
    for lam in lambdas:
        exits = compute_exits(conf, threshold=lam)
        if "confidence" in risk_type:
            outputs_early = softmax(logits[np.arange(len(logits)), exits - 1], axis=1)
            outputs_full = probs_full
        else:
            outputs_early = preds[np.arange(len(preds)), exits - 1]
            outputs_full = preds_full
        gt_labels = targets if risk_type in {"prediction-gt-gap", "confidence-brier"} else None
        _, losses = compute_risk(outputs_early, outputs_full, criterion=risk_type,
                                 gt_labels=gt_labels, non_negative=non_negative)
        lam_losses.append(losses)
        lam_exits.append(exits)
    return np.array(lam_losses), np.array(lam_exits)
