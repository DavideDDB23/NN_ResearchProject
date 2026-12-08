# Fast yet Safe (Jazbec et al., NeurIPS 2024): risk control of an early-exit network with one shared threshold.
#
# Conventions:
#   logits (N, L, C), confidences (N, L); exits are 1-indexed (1..L, L is the final exit).
#   An input leaves at the first exit whose confidence is strictly above lambda.
#   losses (K, N): row k is the k-th lambda of a DESCENDING grid (row 0 is lambda = 1, no early exit).

from typing import Tuple

import numpy as np
from scipy.optimize import brentq


# ---- Imported verbatim from metodj/RC-EENN (commit 3db9a52, img_cls/utils.py) ----

def compute_risk(
    output_early: np.ndarray,
    output_full: np.ndarray,
    criterion: str,
    gt_labels: np.ndarray = None,
    non_negative: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    assert output_early.shape == output_full.shape, "Prediction shapes must match."
    if criterion in [
        "confidence-brier",
        "confidence-hellinger",
        "confidence-brier-top-pred",
    ]:
        assert output_early.ndim == 2, "Prediction must be 2D (N, C)."
    else:
        assert output_early.ndim == 1, "Prediction must be 1D (N, )."
    if "confidence" in criterion:
        assert 0 <= output_full.min() and output_full.max() <= 1
        assert 0 <= output_early.min() and output_early.max() <= 1

    n = output_full.shape[0]

    if criterion == "prediction-consistency":
        loss = 1.0 - (output_full == output_early).astype(np.float32)

    elif criterion == "prediction-gt-gap":
        assert gt_labels is not None, "Ground truth labels must be provided."
        loss = (output_early != gt_labels).astype(np.float32) - (
            output_full != gt_labels
        ).astype(np.float32)

    elif criterion == "confidence-hellinger":
        loss = hellinger_distance(output_early, output_full)

    elif criterion == "confidence-brier":
        assert gt_labels is not None, "Ground truth labels must be provided."
        loss = brier_score(output_early, gt_labels) - brier_score(
            output_full, gt_labels
        )

    elif criterion == "confidence-brier-top-pred":
        loss = brier_score(output_early, output_full.argmax(axis=1)) - brier_score(
            output_full, output_full.argmax(axis=1)
        )

    else:
        raise ValueError("Invalid risk measure.")

    if non_negative:
        loss = np.maximum(loss, 0.0)

    risk = loss.mean()

    assert risk <= 1

    return risk, loss


def conf_measures(
    input_tensor: np.ndarray,
    input_type: str = "logits",
    conf_measure: str = "top_softmax",
) -> np.ndarray:
    assert len(input_tensor.shape) == 3
    assert input_type in ["logits", "probs"]

    if conf_measure == "top_softmax":
        if input_type == "logits":
            input_tensor = softmax(input_tensor, axis=2)
        conf = np.max(input_tensor, axis=2)

    else:
        raise ValueError(f"conf_measure: {conf_measure} not implemented")

    return conf


def compute_exits(conf: np.ndarray, threshold: float) -> np.ndarray:
    assert len(conf.shape) == 2
    assert 0 <= threshold <= 1

    mask = (conf > threshold).astype(np.int32)
    exits = np.argmax(mask, axis=1)
    rows_with_no_threshold = np.sum(mask, axis=1) == 0
    exits[rows_with_no_threshold] = mask.shape[1] - 1
    exits = exits + 1

    assert exits.shape == (conf.shape[0],)
    assert np.all(exits >= 1) and np.all(exits <= conf.shape[1])

    return exits


def brier_score(
    conf: np.ndarray, labels: np.ndarray, mean: bool = False, C: float = 1.0
) -> np.ndarray:
    assert len(conf.shape) == 2
    assert len(labels.shape) == 1
    assert conf.shape[0] == labels.shape[0]

    labels_one_hot = np.eye(conf.shape[1])[labels]

    if mean:
        brier = np.mean((conf - labels_one_hot) ** 2, axis=1)
    else:
        brier = np.sum((conf - labels_one_hot) ** 2, axis=1)
    return C * brier


def hellinger_distance(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    assert len(p.shape) == 2
    assert len(q.shape) == 2
    assert p.shape == q.shape

    hd = np.sqrt(np.sum((np.sqrt(p) - np.sqrt(q)) ** 2, axis=1)) / np.sqrt(2)
    return hd


def get_preds_per_exit(logits: np.ndarray):
    L = logits.shape[1]
    preds = np.argmax(logits, axis=2)
    return {l: preds[:, l] for l in range(L)}


def get_acc_per_exit(preds, targets: np.ndarray):
    L = len(preds)
    return [(targets == preds[l]).sum() / len(targets) for l in range(L)]


def softmax(x, axis=None):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


# ---- Imported verbatim from metodj/RC-EENN (commit 3db9a52, rc/bounds.py) ----

# adapted from https://github.com/aangelopoulos/rcps/blob/main/core/bounds.py
def ucb_wsr(x, delta, maxiters=1000, B=1, eps=1e-10):
    """
    Compute the upper confidence bound (UCB) based on the Waudby-Smith Ramdas (WSR) bound.

    Args:
        TODO

    Returns:
        TODO
    """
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


# ---- Imported verbatim from metodj/RC-EENN (commit 3db9a52, rc/risk_control.py) ----

def crc_lam(losses: np.array, epsilon: float, loss_bound: float = 1.0) -> int:
    """
    Find risk controlling lambda based on Conformal Risk Control (CRC, Eq. 10)

    Args:
        losses: (K, n_cal) where K is the size of the lambda grid. 
                 Rows in losses array correspond to the descending ordering of lambdas.
        epsilon: tolerated risk level 
        loss_bound: upper bound on the loss
    
    """
    _, n_cal = losses.shape

    risk = losses.mean(axis=1)

    ucb = (n_cal + 1) * epsilon / n_cal - loss_bound / n_cal

    lams = (risk <= ucb).nonzero()[0]

    if len(lams) == 0:
        return 0
    else:
        return lams.max()


def find_first_gap(arr: np.array) -> int:
    if len(arr) == 0:
        return 0
    for i in range(len(arr)):
        if arr[i] != i:
            return max(0, i - 1)
    return len(arr) - 1


# ---- Project helpers wrapping the imported Fast yet Safe functions above ----

def rc_main_fast(losses, exits, eps_grid, rcp_types, loss_bound=1, n_trials=5, n_cal=100, delta=0.1, seed=42):
    # Equivalent to rc_main in metodj/RC-EENN (rc/risk_control.py), but computes ucb_wsr once per trial
    # instead of repeating it for every epsilon in eps_grid, and also returns the chosen threshold indices.
    for rcp in rcp_types:
        assert rcp in ["ucb-wsr", "crc"], rcp
    assert losses.shape[0] == exits.shape[0]
    np.random.seed(seed)
    n_thresholds, n_inputs = losses.shape
    test_risk = {rcp: [] for rcp in rcp_types}
    eff_gains = {rcp: [] for rcp in rcp_types}
    lam_ids = {rcp: [] for rcp in rcp_types}

    for _ in range(n_trials):
        cal_ids = np.random.choice(n_inputs, n_cal, replace=False)
        test_ids = np.setdiff1d(np.arange(n_inputs), cal_ids)
        cal_losses = losses[:, cal_ids]
        test_means = losses[:, test_ids].mean(axis=1)
        if "ucb-wsr" in rcp_types:
            ucbs = np.array([ucb_wsr(cal_losses[index], delta=delta, B=loss_bound) for index in range(n_thresholds)])
        for rcp in rcp_types:
            chosen_ids = []
            for eps in eps_grid:
                if rcp == "ucb-wsr":
                    chosen_ids.append(find_first_gap((ucbs < eps).nonzero()[0]))
                else:
                    chosen_ids.append(int(crc_lam(cal_losses, eps, loss_bound=loss_bound)))
            test_risk[rcp].append([test_means[index] for index in chosen_ids])
            eff_gains[rcp].append([exits[index] for index in chosen_ids])
            lam_ids[rcp].append(chosen_ids)

    last_lams = {rcp: lam_ids[rcp][-1] for rcp in rcp_types}
    lam_ids = {rcp: np.array(values) for rcp, values in lam_ids.items()}
    return test_risk, eff_gains, last_lams, lam_ids


def losses_and_exits(logits, targets, lambdas, risk_type, non_negative=False, conf=None):
    # Equivalent to img_cls_main in metodj/RC-EENN (img_cls/utils.py), operating on in-memory logits
    # and optionally accepting precomputed confidence scores.
    if conf is None:
        conf = conf_measures(logits)
    predictions = np.argmax(logits, axis=2)
    predictions_full = predictions[:, -1]
    probabilities_full = softmax(logits[:, -1], axis=1)

    lam_losses, lam_exits = [], []
    for threshold in lambdas:
        exits = compute_exits(conf, threshold=threshold)
        if "confidence" in risk_type:
            outputs_early = softmax(logits[np.arange(len(logits)), exits - 1], axis=1)
            outputs_full = probabilities_full
        else:
            outputs_early = predictions[np.arange(len(predictions)), exits - 1]
            outputs_full = predictions_full
        gt_labels = targets if risk_type in {"prediction-gt-gap", "confidence-brier"} else None
        _, losses = compute_risk(outputs_early, outputs_full, criterion=risk_type,
                                 gt_labels=gt_labels, non_negative=non_negative)
        lam_losses.append(losses)
        lam_exits.append(exits)
    return np.array(lam_losses), np.array(lam_exits)
