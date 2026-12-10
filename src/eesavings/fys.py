"""Funzioni di Fast yet Safe (metodj/RC-EENN, commit 3db9a52) usate dal progetto, copiate senza modifiche.

Il progetto calibra la threshold con conf_measures, compute_exits e ucb_lam (che usa ucb_wsr e find_first_gap) e
calcola le probabilità con softmax; `export_outputs.py` misura l'accuracy di ogni exit con get_preds_per_exit e
get_acc_per_exit. ucb_hb e hb_p_value restano perché ucb_lam le chiama per il bound di Hoeffding-Bentkus, che il
progetto non usa. Le altre funzioni del file originale (riproduzione del paper, CRC, LTT) non servono e non sono
incluse. Gli exit sono 1-based (`1..L`), il confronto è stretto (`confidence > threshold`) e le grid di threshold sono
in ordine decrescente.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binom


# Confidence top-softmax: dai logits (N, L, C) restituisce la probabilità massima di ogni exit, shape (N, L).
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


# Per ogni input sceglie il primo exit con confidence > threshold; se nessuno la supera, l'input esce all'ultimo.
# Da conf (N, L) restituisce gli exit 1-based, shape (N,).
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


# Dai logits (N, L, C) restituisce un dizionario {exit 0-based: classi predette con shape (N,)}.
def get_preds_per_exit(logits: np.ndarray):
    L = logits.shape[1]
    preds = np.argmax(logits, axis=2)
    return {l: preds[:, l] for l in range(L)}


# Accuracy top-1 di ogni exit, a partire dal dizionario di get_preds_per_exit.
def get_acc_per_exit(preds, targets: np.ndarray):
    L = len(preds)
    return [(targets == preds[l]).sum() / len(targets) for l in range(L)]


# Softmax numpy lungo axis; sottrarre il massimo prima dell'esponenziale evita overflow.
def softmax(x, axis=None):
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


# Upper confidence bound sul risk medio delle loss x con il bound di Waudby-Smith e Ramdas (WSR) a level delta:
# brentq cerca il mu in cui il log-capital massimo vale log(1/delta). Restituisce B se nemmeno mu = 1 viene
# escluso, eps se già mu = eps viene escluso.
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


# Upper confidence bound di Hoeffding-Bentkus sul risk medio (alternativa a WSR, non usata dal progetto).
def ucb_hb(risk, delta, n_cal, binary_loss, step=0.01):
    """
    Compute the upper confidence bound (UCB) based on the Hoeffding-Bentkus (HB) bound.

    Args:
        TODO

    Returns:
        TODO
    """
    alphas = np.arange(0.01, 1.0 + step, step)[::-1]
    for i in range(len(alphas)):
        if (
            hb_p_value(risk=risk, n=n_cal, alpha=alphas[i], binary_loss=binary_loss)
            >= delta
        ):
            return alphas[i]
    return 0.0


# p-value di Hoeffding-Bentkus per l'ipotesi risk > alpha, usato da ucb_hb.
def hb_p_value(
    risk: float,
    n: int,
    alpha: float = 0.05,
    eps: float = 1e-3,
    binary_loss: bool = False,
):
    """
    Compute the p-value of the Hoeffding-Bentkus bound.

    Args:
        risk: Computed risk estimate.
        n: Number of calibration samples.
        alpha: Tolerated risk level.

    Returns:
        p-value.
    """
    if binary_loss:
        p_value = binom.cdf(np.ceil(n * risk), n, alpha)
    else:
        bentkus_p_value = np.e * binom.cdf(np.ceil(n * risk), n, alpha)
        a, b = min(risk, alpha), alpha
        h1 = a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
        hoeffding_p_value = np.exp(-n * h1)
        p_value = min(bentkus_p_value, hoeffding_p_value)

    assert 0 - eps <= p_value <= 1 + eps, "p-value must be in [0, 1]: {}".format(
        p_value
    )
    return p_value


# Threshold certificata: upper confidence bound (WSR di default) per ogni threshold, poi fixed-sequence testing con
# find_first_gap. Restituisce l'indice della threshold più bassa la cui sequenza da 1.0 in giù è tutta sotto epsilon.
def ucb_lam(
    losses: np.array,
    epsilon: float,
    delta: float,
    ucb_type: str = "wsr",
    binary_loss: bool = False,
    loss_bound: float = 1,
) -> int:
    """
    Find risk-controlling lambda using upper confidence bound (UCB) calibration (Eq. 12)

    Args:
        losses: (K, n_cal) where K is the size of the lambda grid. 
                 Rows in losses array correspond to the descending ordering of lambdas.
        epsilon: tolerated risk level 
        delta: confidence level
        ucb_type: type of UCB. Options: "wsr", "hb"
        binary_loss: whether the loss is binary
        loss_bound: upper bound on the loss
    
    """
    K, n_cal = losses.shape

    ucb = []
    for k in range(K):
        if ucb_type == "wsr":
            ucb.append(ucb_wsr(losses[k], delta=delta, B=loss_bound))
        elif ucb_type == "hb":
            ucb.append(
                ucb_hb(
                    risk=losses[k].mean(),
                    delta=delta,
                    n_cal=n_cal,
                    binary_loss=binary_loss,
                )
            )
        else:
            raise ValueError(f"Invalid UCB type: {ucb_type}")

    lams = (np.array(ucb) < epsilon).nonzero()[0]

    # find the smallest lambda for which the UCB for all the larger lambdas is smaller than epsilon (Eq. 12)
    rc_lam = find_first_gap(lams)
    return rc_lam


# Fixed-sequence testing: dati gli indici ordinati delle threshold certificate, restituisce l'ultimo indice della
# sequenza senza buchi 0, 1, 2, ...; restituisce 0 anche quando l'indice 0 manca. Nella grid del progetto l'indice 0
# è la threshold 1.0, con cui nessun input esce prima dell'ultimo exit.
def find_first_gap(arr: np.array) -> int:
    if len(arr) == 0:
        return 0
    for i in range(len(arr)):
        if arr[i] != i:
            return max(0, i - 1)
    return len(arr) - 1
