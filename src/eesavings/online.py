"""Simula l'early exit online prima e dopo uno shift, con gli stessi input per tutti i metodi."""

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.adaptation import MAX_ITER
from eesavings.analysis import EPS, LAMBDAS, consistency_losses, macs_of, ucb_index
from eesavings.fys import conf_measures, first_exit

# Il test set è diviso in tre pool disgiunti. A T_SWITCH lo stream passa dal pool
# di adaptation a quello di evaluation. Lo shift avviene prima, dopo il tratto clean.
N_CAL, N_ADAPT, N_EVAL = 4000, 3000, 3000
N_POOL = N_ADAPT + N_EVAL
T_SWITCH = 25000

# A ogni early exit il controller ha il 5% di probabilità di fare un audit fino all'exit 9.
# GAMMA regola quanto cambia la threshold a ogni step.
AUDIT_RATE = 0.05
GAMMA = 2e-4
# Durante l'adaptation la probabilità di audit sale al 25%.
AUDIT_RATE_ADAPT = 0.25
N_TARGET = 3000
HOLDOUT_EVERY = 4
RESTART_TEST = 2.0


def disjoint_pools(n=10000, seed=0):
    """Separa le 4.000 immagini di calibration dalle 6.000 immagini dello stream."""
    order = np.random.default_rng(seed).permutation(n)
    calibration = order[:N_CAL]
    adaptation = order[N_CAL:N_CAL + N_ADAPT]
    evaluation = order[N_CAL + N_ADAPT:]
    # Nel pool gli indici 0–2999 servono per l'adaptation e 3000–5999 per l'evaluation.
    return np.sort(calibration), np.concatenate([np.sort(adaptation), np.sort(evaluation)])


# Il seed è fisso. Anche se lo stream ripete un'immagine, questa resta sempre nello stesso split.
HOLDOUT_RANK = np.random.default_rng(1).permutation(N_POOL)


def is_holdout(row):
    """Riserva una riga su quattro al test di restart della threshold."""
    return HOLDOUT_RANK[row] % HOLDOUT_EVERY == HOLDOUT_EVERY - 1


def apply_vector_scaling(logits, scale, bias):
    """Applica scale e bias per classe agli exit 1–8 e lascia invariato l'exit 9."""
    if scale is None:
        return logits
    mapped = logits.copy()
    # Il broadcasting tratta scale e bias (8, C) come (1, 8, C) e li applica ai logits (N, 8, C).
    mapped[:, :8] = logits[:, :8] * scale + bias
    return mapped


def tables(logits, scale=None, bias=None, scores=None):
    """Dai logits (N, 9, C) ricava gli score float32 (N, 8) e le classi predette int16 (N, 9)."""
    mapped = apply_vector_scaling(logits, scale, bias)
    # Gli score servono solo per gli exit 1–8. Il controller cost-aware li fornisce già calcolati.
    if scores is None:
        scores = conf_measures(mapped[:, :8])
    return scores, mapped.argmax(axis=-1).astype(np.int16)


def fit_vector_scaling(logits, weights=None):
    """Impara scale e bias per avvicinare le probabilità delle head a quelle del teacher. La rete resta fissa."""
    # I job girano già su processi separati.
    torch.set_num_threads(1)
    # La softmax dell'exit 9 è il teacher (N, C) per tutte le head.
    teacher = F.softmax(torch.as_tensor(logits[:, 8], dtype=torch.float32), dim=1)
    if weights is not None:
        # Normalizziamo i pesi inversi alla probabilità di inclusione in modo che la loro somma sia 1.
        weights = torch.as_tensor(weights / weights.sum(), dtype=torch.float32)
    n_classes = logits.shape[2]
    # Le due matrici (8, C) contengono una coppia di parametri per exit intermedio e classe.
    scales = np.ones((8, n_classes), np.float32)
    biases = np.zeros((8, n_classes), np.float32)
    evaluations = 0
    # Ogni head parte dalla mappa identità (scale 1, bias 0) e minimizza la KL tra teacher e head.
    for head in range(8):
        head_logits = torch.as_tensor(np.ascontiguousarray(logits[:, head]), dtype=torch.float32)
        scale = torch.ones(n_classes, requires_grad=True)
        bias = torch.zeros(n_classes, requires_grad=True)
        optimizer = torch.optim.LBFGS([scale, bias], max_iter=MAX_ITER, line_search_fn="strong_wolfe")

        # L-BFGS può ricalcolare loss e gradiente più volte per step. Ogni chiamata ha un costo.
        def closure():
            nonlocal evaluations
            evaluations += 1
            optimizer.zero_grad()
            log_probabilities = F.log_softmax(head_logits * scale + bias, dim=1)
            if weights is None:
                loss = F.kl_div(log_probabilities, teacher, reduction="batchmean")
            else:
                # La somma sulle C classi dà una KL per input (N,), poi si calcola la media pesata.
                loss = (weights * F.kl_div(log_probabilities, teacher, reduction="none").sum(dim=1)).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        scales[head], biases[head] = scale.detach().numpy(), bias.detach().numpy()
    return scales, biases, evaluations


def fit_cost(evaluations, n_rows, n_classes, dataset):
    """Esprime il costo del fit in forward pass equivalenti della ResNet-20 plain."""
    # Il fattore 2 conta il forward e il backward su n_rows × n_classes valori.
    return evaluations * 2 * n_rows * n_classes / macs_of(dataset)[1]


def risk_at(logits, weights, scale, bias, threshold):
    """Stima il consistency risk e il suo standard error sull'holdout, usando i pesi di campionamento."""
    scores, predictions = tables(logits, scale, bias)
    exits = first_exit(scores, threshold)
    disagree = (predictions[np.arange(len(exits)), exits] != predictions[:, 8]).astype(float)
    normalized = weights / weights.sum()
    # Il risk è la quota pesata di input per cui la classe scelta cambia rispetto all'exit 9.
    risk = float((normalized * disagree).sum())
    # Lo standard error pesa gli scarti quadratici con i pesi normalizzati al quadrato.
    return risk, float(np.sqrt(((disagree - risk) ** 2 * normalized ** 2).sum()))


def restart_lambda(logits, weights, fractions, scale, bias):
    """Massimizza i savings pesati tra le threshold con risk empirico pesato ≤ EPS."""
    scores, predictions = tables(logits, scale, bias)
    # Dalla grid LAMBDAS (K,) e dagli score (N, 8) si ottengono gli indici degli exit (K, N).
    exits = first_exit(scores, LAMBDAS[:, None, None])
    # Per ogni threshold e input si legge la classe dell'exit scelto, con shape (K, N).
    exit_predictions = predictions[np.arange(len(logits)), exits]
    disagree = (exit_predictions != predictions[:, 8]).astype(float)
    normalized = weights / weights.sum()
    # Le medie pesate sugli N input danno risk e savings di shape (K,).
    risk = (disagree * normalized).sum(axis=1)
    savings = 1.0 - (fractions[exits] * normalized).sum(axis=1)
    # Dove il risk pesato supera EPS, sostituiamo i savings con −inf per escludere la threshold da argmax.
    # Se nessuna threshold è ammessa, argmax restituisce 0 e resta lambda = 1, la scelta sicura.
    best = int(np.argmax(np.where(risk <= EPS, savings, -np.inf)))
    return float(LAMBDAS[best])


def ucb_lambda(logits, scores=None):
    """Calibra la threshold con UCB-WSR usando la max softmax o gli score cost-aware (N, 8)."""
    losses, _ = consistency_losses(logits, scores)
    return float(LAMBDAS[ucb_index(losses)])


class Stream:
    """Genera uno stream per repetition, con un segmento clean seguito da uno shifted."""

    def __init__(self, domain, n_clean, n_shifted, n_reps, seed):
        self.names = ["clean", domain]
        self.shift = n_clean
        n_inputs = n_clean + n_shifted
        rng = np.random.default_rng(seed)
        # Estraiamo le immagini con reinserimento, quindi la stessa immagine può ricomparire.
        # Ogni riga della matrice (n_reps, n_inputs) è una repetition dello stream.
        self.rows = rng.integers(N_ADAPT, size=(n_reps, n_inputs))
        # Da T_SWITCH si estraggono solo righe del pool di evaluation.
        self.rows[:, T_SWITCH:] = N_ADAPT + rng.integers(N_EVAL, size=(n_reps, n_inputs - T_SWITCH))


def simulate(stream, base, fractions, dataset, method, threshold_init, seed):
    """Restituisce costo e disagreement per ogni repetition e step, entrambi di shape (n_reps, n_inputs)."""
    rng = np.random.default_rng(seed)
    n_reps, n_inputs = stream.rows.shape
    all_reps = np.arange(n_reps)
    # Una copia per repetition permette fit indipendenti. Per ciascun dominio gli score hanno
    # shape (n_reps, N_POOL, 8) e le predizioni (n_reps, N_POOL, 9).
    custom_scores = method.get("scores", {})
    score_tables, prediction_tables = [], []
    for name in stream.names:
        scores, predictions = tables(base["logits"][name], scores=custom_scores.get(name))
        score_tables.append(np.broadcast_to(scores, (n_reps,) + scores.shape).copy())
        prediction_tables.append(np.broadcast_to(predictions, (n_reps,) + predictions.shape).copy())
    fixed_threshold = method.get("fixed")
    adapt = method.get("adapt", False)
    thresholds = np.full(n_reps, threshold_init, dtype=np.float64)
    # cost include audit e fit. z vale 1 se l'exit scelto e l'exit 9 predicono classi diverse.
    out = {key: np.zeros((n_reps, n_inputs), dtype=np.float32) for key in ["cost", "z"]}

    in_phase = np.zeros(n_reps, dtype=bool)
    fit_rows = [[] for _ in range(n_reps)]
    holdout_rows = [[] for _ in range(n_reps)]

    for t in range(n_inputs):
        # Il dominio vale 0 per il tratto clean e 1 dopo lo shift.
        domain = int(t >= stream.shift)
        if t == stream.shift:
            # I riferimenti offline usano una threshold fissa per segmento.
            if fixed_threshold is not None:
                thresholds[:] = fixed_threshold
            # Solo il metodo oracle avvia l'adaptation esattamente allo shift.
            in_phase[:] = adapt
        # Una riga del pool per ogni repetition, con shape (n_reps,).
        rows = stream.rows[:, t]

        # Gli score (n_reps, 8) determinano gli exit (n_reps,). Nelle predizioni (n_reps, 9)
        # la colonna 8 corrisponde all'exit 9, usato se nessuno score supera la threshold.
        scores = score_tables[domain][all_reps, rows]
        predictions = prediction_tables[domain][all_reps, rows]
        exits = first_exit(scores, thresholds[:, None])
        # Il simulatore conosce l'exit 9 per ogni input e può misurare il risk su tutto lo stream.
        # Per aggiornare la threshold, il controller osserva il disagreement solo tramite gli audit.
        disagree = predictions[all_reps, exits] != predictions[:, 8]
        out["z"][:, t] = disagree
        out["cost"][:, t] = fractions[exits]
        # I due metodi a threshold fissa non fanno audit né aggiornamenti online.
        if fixed_threshold is not None:
            continue

        audit_rate = np.where(in_phase, AUDIT_RATE_ADAPT, AUDIT_RATE)
        audited = (rng.random(n_reps) < audit_rate) & (exits < 8)
        # In caso di audit si paga l'intero forward fino all'exit 9.
        out["cost"][audited, t] = fractions[8]
        # L'audit osserva solo una frazione degli early exit. Dividere per la probabilità
        # di audit dà una stima non distorta del disagreement (Horvitz-Thompson).
        estimate = audited * disagree / audit_rate
        # Se la stima supera EPS, la threshold sale e diventa più difficile uscire prima.
        # Sopra 1 tutti gli input arrivano all'exit 9 e la threshold torna a scendere.
        thresholds = np.maximum(0.0, thresholds + GAMMA * (estimate - EPS))
        if not adapt:
            continue

        # I logits del teacher sono disponibili per gli early exit con audit e per chi arriva all'exit 9.
        for rep in np.flatnonzero((audited | (exits == 8)) & in_phase):
            row = int(rows[rep])
            # Un early exit entra nel campione solo con un audit. Il peso 1 / audit_rate compensa
            # questa selezione. Chi arriva direttamente all'exit 9 ha sempre peso 1.
            weight = 1.0 / audit_rate[rep] if audited[rep] else 1.0
            if is_holdout(row):
                holdout_rows[rep].append((row, weight))
                continue

            fit_rows[rep].append((row, weight))
            if len(fit_rows[rep]) < N_TARGET:
                continue

            # Il fit parte una sola volta, dopo 3.000 osservazioni fuori dall'holdout.
            # Contiamo anche le ripetizioni della stessa immagine.
            logits = base["logits"][stream.names[domain]]
            indices, weights = zip(*fit_rows[rep])
            scale, bias, evaluations = fit_vector_scaling(logits[list(indices)], np.array(weights))
            out["cost"][rep, t] += fit_cost(evaluations, N_TARGET, logits.shape[2], dataset)
            score_tables[domain][rep], prediction_tables[domain][rep] = tables(logits, scale, bias)

            # Il restart scatta se il risk sull'holdout dista da EPS più di due standard error.
            # È una regola empirica e non fornisce la certificazione WSR.
            if holdout_rows[rep]:
                indices, weights = zip(*holdout_rows[rep])
                held_logits = logits[list(indices)]
                held_weights = np.array(weights)
                risk, standard_error = risk_at(held_logits, held_weights, scale, bias, thresholds[rep])
                if abs(risk - EPS) > RESTART_TEST * standard_error:
                    thresholds[rep] = restart_lambda(held_logits, held_weights, fractions, scale, bias)
            in_phase[rep] = False
    return out
