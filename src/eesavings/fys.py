"""Funzioni adattate da Fast yet Safe (metodj/RC-EENN, commit 3db9a52).

N, L e C indicano il numero di input, di exit e di classi.
Le istruzioni di softmax e ucb_wsr sono quelle originali. Delle altre
funzioni teniamo solo la max softmax, la regola di early exit e il
fixed-sequence testing con il bound di Waudby-Smith e Ramdas (WSR).
"""

import numpy as np
from scipy.optimize import brentq


def softmax(x, axis=None):
    """Converte i logits in probabilità lungo l'asse delle classi."""
    # Sottrarre il massimo evita l'overflow senza cambiare le probabilità.
    exp_x = np.exp(x - np.max(x, axis=axis, keepdims=True))
    return exp_x / np.sum(exp_x, axis=axis, keepdims=True)


def conf_measures(logits):
    """Dai logits (N, L, C) ricava la confidence (N, L), cioè la max softmax per input ed exit."""
    return softmax(logits, axis=2).max(axis=2)


def first_exit(scores, threshold):
    """Sceglie il primo exit con score > threshold. Se nessuno la supera, usa l'indice 8 (exit 9).
    Con score (N, 8) otteniamo indici (N,) per una threshold o (K, N) per K threshold di shape (K, 1, 1).
    """
    above = scores > threshold
    # argmax da solo restituirebbe 0 anche se tutti i valori fossero falsi.
    return np.where(above.any(axis=-1), above.argmax(axis=-1), scores.shape[-1])


def ucb_wsr(x, delta, maxiters=1000, B=1, eps=1e-10):
    """Calcola l'upper confidence bound WSR sul risk medio delle loss x di shape (n_cal,)."""
    n = x.shape[0]
    # Le costanti 0,5 e 0,25 stabilizzano le stime iniziali di media e varianza.
    muhat = (np.cumsum(x) + 0.5) / (1 + np.array(range(1, n + 1)))
    sigma2hat = (np.cumsum((x - muhat) ** 2) + 0.25) / (1 + np.array(range(1, n + 1)))
    # Spostiamo le varianze di un passo. Il peso nu[i] può dipendere solo dalle loss precedenti a i.
    sigma2hat[1:] = sigma2hat[:-1]
    sigma2hat[0] = 0.25
    nu = np.minimum(np.sqrt(2 * np.log(1 / delta) / n / sigma2hat), 1 / B)

    # Testiamo l'ipotesi che il risk sia almeno mu. Il capitale cresce con gli agreement.
    # Se supera 1/delta almeno una volta, _Kn è positivo e rifiutiamo l'ipotesi.
    # La somma dei logaritmi evita di moltiplicare tra loro molti fattori.
    def _Kn(mu):
        return np.max(np.cumsum(np.log(1 - nu * (x - mu)))) + np.log(delta)

    # Se il bound cade a un estremo, si restituisce quel valore. Altrimenti brentq cerca lo zero di _Kn.
    if _Kn(1) < 0:
        return B
    if _Kn(eps) > 0:
        return eps
    return brentq(_Kn, eps, 1 - eps, maxiter=maxiters)


def ucb_lam(losses, epsilon, delta):
    """Testa le K threshold dalla più alta alla più bassa sulle loss di calibration (K, n_cal)."""
    # Nel fixed-sequence testing il primo fallimento interrompe la sequenza, anche se un test successivo passerebbe.
    # Se il primo test fallisce, resta la threshold 1, che porta tutti gli input all'exit 9.
    last_safe = 0
    for index, row in enumerate(losses):
        if ucb_wsr(row, delta) >= epsilon:
            break
        last_safe = index
    return last_safe
