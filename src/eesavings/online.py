"""Simula stream online di early exit su pool disgiunti di calibration, adaptation ed evaluation.

Questo modulo usa exit 0-based (`0..8`, dove `8` è exit 9) e fa avanzare tutte le
repetition dello stream in parallelo sull'asse 0.
"""

import numpy as np
import torch
import torch.nn.functional as F

from eesavings.adaptation import MAX_ITER
from eesavings.analysis import EPS, LAMBDAS, consistency_losses, macs_of, ucb_index
from eesavings.fys import conf_measures, softmax

# I 10.000 input di test di ogni domain: 4.000 per la calibration, 3.000 per il pool di adaptation
# e 3.000 per il pool di evaluation. Lo stream pesca dai 6.000 input del pool e passa dal pool di adaptation a quello
# di evaluation all'input T_SWITCH, così gli ultimi input non riusano immagini viste da un fit finito prima di
# T_SWITCH. Se il detector parte tardi, il fit usa anche immagini del pool di evaluation.
N_CAL, N_ADAPT, N_EVAL = 4000, 3000, 3000
N_POOL = N_ADAPT + N_EVAL
T_SWITCH = 25000

# Parametri sperimentali del controller online della threshold: probabilità di audit e step size dell'aggiornamento.
AUDIT_RATE = 0.05
GAMMA = 2e-4
# Parametri sperimentali della fase di adaptation con vector scaling: probabilità di audit durante la fase,
# righe necessarie per il fit, una riga ogni HOLDOUT_EVERY tenuta da parte per il restart, threshold del test di restart
# (in standard error) e window della moving average delle probabilità di exit 1.
AUDIT_RATE_ADAPT = 0.25
N_TARGET = 3000
HOLDOUT_EVERY = 4
RESTART_TEST = 2.0
EMA_WINDOW = 1000


# Divide i 10.000 input di test in 4.000 di calibration e 6.000 di pool. Restituisce gli indici di calibration
# e quelli del pool: prima i 3.000 di adaptation, poi i 3.000 di evaluation.
def disjoint_pools(n=10000, seed=0):
    order = np.random.default_rng(seed).permutation(n)
    calibration = order[:N_CAL]
    adaptation = order[N_CAL:N_CAL + N_ADAPT]
    evaluation = order[N_CAL + N_ADAPT:]
    # Le due parti restano separate: le righe 0..2999 del pool sono di adaptation, 3000..5999 di evaluation.
    return np.sort(calibration), np.concatenate([np.sort(adaptation), np.sort(evaluation)])


# Rango casuale fisso (seed 1) di ogni riga del pool: decide se la riga va nel holdout. Dipende dalla riga e non
# dall'ordine di arrivo, quindi la stessa immagine pescata più volte resta sempre nello stesso split.
HOLDOUT_RANK = np.random.default_rng(1).permutation(N_POOL)


# Dice se la riga del pool appartiene al holdout (una riga su 4) usato per decidere il restart della threshold.
def is_holdout(row):
    return HOLDOUT_RANK[row] % HOLDOUT_EVERY == HOLDOUT_EVERY - 1


# Applica scale e bias per classe agli exit 1..8 e lascia invariato exit 9; senza map restituisce i logits originali.
def apply_vector_scaling(logits, scale, bias):
    if scale is None:
        return logits
    mapped = logits.copy()
    # scale e bias (8, C) -> (1, 8, C), in broadcasting su tutti gli N input di logits[:, :8] (N, 8, C).
    mapped[:, :8] = logits[:, :8] * scale[None] + bias[None]
    return mapped


# Tabelle usate dalla simulazione, con vector scaling opzionale: score degli exit 1..8 (N, 8) in float32
# e classi predette dei 9 exit (N, 9) in int16.
def tables(logits, scale=None, bias=None):
    mapped = apply_vector_scaling(logits, scale, bias)
    # Score max softmax di Fast yet Safe (fys.conf_measures). Lo score di exit 9 non serve: chi arriva a exit 9
    # esce comunque lì.
    return conf_measures(mapped)[:, :8].astype(np.float32), mapped.argmax(axis=-1).astype(np.int16)


# Primo exit 0-based con score > threshold lungo l'ultimo asse di scores, oppure 8 (exit 9) se nessuno la supera.
# È la regola di fys.compute_exits, ma vettorializzata con una threshold per repetition (compute_exits ne accetta
# una sola per chiamata) e senza il vincolo threshold <= 1, perché il controller online può portarla sopra 1.
def first_exit(scores, threshold):
    above = scores > threshold
    return np.where(above.any(axis=-1), above.argmax(axis=-1), 8)


# Fit del vector scaling per classe sugli exit 1..8 con distillation KL verso exit 9.
# Con weights usa weight self-normalized; restituisce (scales, biases, numero di chiamate della closure).
def fit_vector_scaling(logits, weights=None):
    # Un solo thread per processo, perché i job girano già in parallelo su più processi.
    torch.set_num_threads(1)
    # Il teacher è la softmax di exit 9, shape (N, C), uguale per tutte le 8 head.
    teacher = F.softmax(torch.as_tensor(logits[:, 8], dtype=torch.float32), dim=1)
    if weights is not None:
        # Weight inversi alla inclusion probability, normalizzati a somma 1 (self-normalized estimator).
        weights = torch.as_tensor(np.asarray(weights, np.float64) / np.sum(weights), dtype=torch.float32)
    n_classes = logits.shape[2]
    scales = np.ones((8, n_classes), np.float32)
    biases = np.zeros((8, n_classes), np.float32)
    evaluations = 0
    # Un fit indipendente per ciascuna delle 8 head, partendo dalla map identità (scale 1, bias 0).
    for head in range(8):
        head_logits = torch.as_tensor(np.ascontiguousarray(logits[:, head]), dtype=torch.float32)
        scale = torch.ones(n_classes, requires_grad=True)
        bias = torch.zeros(n_classes, requires_grad=True)
        optimizer = torch.optim.LBFGS([scale, bias], max_iter=MAX_ITER, line_search_fn="strong_wolfe")

        # Calcola la weighted KL tra teacher e head scalata e conta la chiamata (L-BFGS la richiama più volte per step).
        def closure():
            nonlocal evaluations
            evaluations += 1
            optimizer.zero_grad()
            log_probabilities = F.log_softmax(head_logits * scale + bias, dim=1)
            if weights is None:
                loss = F.kl_div(log_probabilities, teacher, reduction="batchmean")
            else:
                # KL per riga (somma sulle classi, shape (N,)), poi weighted sum con i weight normalizzati.
                loss = (weights * F.kl_div(log_probabilities, teacher, reduction="none").sum(dim=1)).sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        scales[head], biases[head] = scale.detach().numpy(), bias.detach().numpy()
    return scales, biases, evaluations


# Probabilità softmax di exit 1 senza vector scaling, shape (N, C) in float32: le usano il detector e il guard.
def exit1_probabilities(logits):
    # Calcolo in float64; il risultato torna in float32.
    return softmax(logits[:, 0].astype(np.float64), axis=1).astype(np.float32)


# Distanza di total variation tra righe di probabilità (n_reps, C) e un riferimento: metà della distanza L1, (n_reps,).
def tv_distance(probabilities, reference):
    return 0.5 * np.abs(probabilities - reference).sum(axis=1)


# Converte le chiamate della closure di L-BFGS in forward pass equivalenti della ResNet-20 plain.
def fit_cost(evaluations, n_rows, n_classes, dataset):
    # Ogni chiamata fa scale e bias elemento per elemento su n_rows x n_classes valori, in forward e in backward
    # (factor 2); il totale è diviso per i MAC di una forward della ResNet-20 plain.
    return evaluations * 2 * n_rows * n_classes / macs_of(dataset)[1]


# Consistency risk alla threshold data, stimato con importance weighting self-normalized, e il suo standard error.
def risk_at(logits, weights, scale, bias, threshold):
    scores, predictions = tables(logits, scale, bias)
    exits = first_exit(scores, threshold)
    # 1 se la prediction all'exit scelto differisce da quella di exit 9.
    disagree = (predictions[np.arange(len(exits)), exits] != predictions[:, 8]).astype(float)
    normalized = weights / weights.sum()
    risk = float((normalized * disagree).sum())
    return risk, float(np.sqrt(((disagree - risk) ** 2 * normalized ** 2).sum()))


# Sceglie in LAMBDAS la threshold con i savings pesati più alti tra quelle con risk pesato <= EPS.
# Se nessuna rispetta EPS, argmax su soli -inf restituisce l'indice 0, cioè lambda = 1.0.
def restart_lambda(logits, weights, fractions, scale, bias):
    scores, predictions = tables(logits, scale, bias)
    # Tutte le threshold insieme: scores (N, 8) contro LAMBDAS (K,) -> exits (K, N).
    exits = first_exit(scores[None, :, :], LAMBDAS[:, None, None])
    # Per ogni threshold e input, la prediction all'exit scelto: (K, N).
    exit_predictions = np.take_along_axis(predictions[None, :, :], exits[..., None], axis=2)[..., 0]
    disagree = (exit_predictions != predictions[None, :, 8]).astype(float)
    normalized = weights / weights.sum()
    # risk e savings pesati per ogni threshold, shape (K,).
    risk = (disagree * normalized[None]).sum(axis=1)
    savings = 1.0 - (fractions[exits] * normalized[None]).sum(axis=1)
    best = int(np.argmax(np.where(risk <= EPS, savings, -np.inf)))
    return float(LAMBDAS[best])


# Threshold certificata con UCB-WSR sulla consistency per i logits dati. Con scores (N, 8) si usa uno score
# personalizzato al posto della max softmax degli exit 1..8 (quello di controller_cost_aware).
def ucb_lambda(logits, scores=None):
    if scores is not None:
        # Score 1.0 per exit 9 in coda: analysis.consistency_losses vuole 9 colonne, (N, 8) -> (N, 9).
        scores = np.concatenate([scores, np.ones((len(scores), 1), np.float32)], axis=1)
    losses, _ = consistency_losses(logits, scores)
    return float(LAMBDAS[ucb_index(losses)])


# Stream deterministico per n_reps repetition parallele: domain di ogni step e riga del pool pescata.
class Stream:

    # segments è una lista [(domain, lunghezza), ...]; rows ha shape (n_reps, n_inputs) e passa dal pool di
    # adaptation a quello di evaluation a T_SWITCH.
    def __init__(self, segments, n_reps, seed):
        # Nomi dei domain senza duplicati, nell'ordine di comparsa (lo stream "return" torna a clean).
        self.names = list(dict.fromkeys(name for name, _ in segments))
        # Indice del domain a ogni step, shape (n_inputs,).
        self.domains = np.concatenate([np.full(length, self.names.index(name)) for name, length in segments])
        n_inputs = len(self.domains)
        # Step di inizio di ogni segmento.
        self.starts = list(np.cumsum([0] + [length for _, length in segments])[:-1])
        self.t_switch = min(T_SWITCH, n_inputs)
        rng = np.random.default_rng(seed)
        # Sampling with replacement: righe 0..2999 (adaptation) prima di t_switch, 3000..5999 (evaluation) dopo.
        self.rows = rng.integers(N_ADAPT, size=(n_reps, n_inputs))
        self.rows[:, self.t_switch:] = N_ADAPT + rng.integers(N_EVAL, size=(n_reps, n_inputs - self.t_switch))


# Simula un metodo su tutte le repetition dello stream. method è il dizionario di run_online.method_spec:
# - "fixed": una threshold fissa per segmento (clean_threshold, recalibrated_threshold), senza controller né audit;
# - altrimenti il controller con audit (controller); "scores" sostituisce la max softmax con score fissi
#   (controller_cost_aware); "adapt" aggiunge la fase di adaptation, che parte allo shift ("oracle",
#   controller_maps_oracle) oppure dal detector con il guard ("detector", controller_maps_detector).
# Restituisce per ogni step il costo netto (cost) e il disagreement con exit 9 (z), array (n_reps, n_inputs), e gli step
# in cui ogni repetition ha iniziato la fase di adaptation. Ogni repetition fa al più una fase.
def simulate(stream, base, fractions, dataset, method, threshold_init, seed):
    rng = np.random.default_rng(seed)
    n_reps, n_inputs = stream.rows.shape
    all_reps = np.arange(n_reps)
    names = stream.names
    # Una copia delle tabelle per ogni repetition, perché adaptation e guard le cambiano repetition per
    # repetition: score (n_reps, N_POOL, 8) e prediction (n_reps, N_POOL, 9) per ogni domain.
    score_tables, prediction_tables = [], []
    for name in names:
        scores, predictions = tables(base["logits"][name])
        if "scores" in method:
            scores = np.asarray(method["scores"][name], np.float32)
        score_tables.append(np.broadcast_to(scores, (n_reps,) + scores.shape).copy())
        prediction_tables.append(np.broadcast_to(predictions, (n_reps,) + predictions.shape).copy())
    fixed_thresholds = method.get("fixed")
    adapt = method.get("adapt")
    label_free = adapt == "detector"
    thresholds = np.full(n_reps, threshold_init, dtype=np.float64)
    out = {key: np.zeros((n_reps, n_inputs), dtype=np.float32) for key in ["cost", "z"]}
    starts = []

    # Stato della fase di adaptation per repetition: fase in corso, fase già fatta, buffer delle righe osservate
    # e numero di righe utili al fit (quelle non di holdout).
    in_phase = np.zeros(n_reps, dtype=bool)
    phase_done = np.zeros(n_reps, dtype=bool)
    buffers = [[] for _ in range(n_reps)]
    n_fit_rows = np.zeros(n_reps, dtype=int)

    if label_free:
        # Le probabilità di exit 1 vengono dai logits originali, senza map: così le map fittate non cambiano
        # il segnale che le fa partire o annullare.
        exit1_tables = [exit1_probabilities(base["logits"][name]) for name in names]
        # Media di riferimento sul clean (calibration) e moving average per repetition, shape (n_reps, C).
        clean_mean = exit1_probabilities(base["cal"]["clean"]).mean(axis=0).astype(np.float64)
        moving_mean = np.tile(clean_mean, (n_reps, 1))
        # Tabelle senza map, per tornare indietro quando il guard scatta.
        source_tables = [tables(base["logits"][name]) for name in names]
        guard_reference = np.zeros_like(moving_mean)
        guard_armed = np.zeros(n_reps, dtype=bool)
        threshold_before_fit = np.zeros(n_reps)

    for t in range(n_inputs):
        domain = stream.domains[t]
        # clean_threshold e recalibrated_threshold: threshold fissa del segmento in cui cade lo step t.
        if fixed_thresholds is not None:
            segment = int(np.searchsorted(stream.starts, t, side="right") - 1)
            thresholds[:] = fixed_thresholds[segment]
        if adapt is not None:
            if adapt == "oracle":
                # Partenza oracle: la fase inizia esattamente allo step dello shift (fine del primo segmento).
                start = np.full(n_reps, t == stream.starts[1])
            else:
                # Detector: la fase parte quando la total variation tra moving average e media clean delle
                # probabilità di exit 1 supera la threshold calibrated sul clean.
                start = tv_distance(moving_mean, clean_mean) > method["start_kappa"]
            new_phase = start & ~in_phase & ~phase_done
            in_phase |= new_phase
            starts += [(int(rep), t) for rep in np.flatnonzero(new_phase)]
        # Riga del pool pescata da ogni repetition allo step t, shape (n_reps,).
        rows = stream.rows[:, t]
        if label_free:
            # Exponential moving average con weight 1 / EMA_WINDOW per il nuovo input.
            moving_mean += (exit1_tables[domain][rows] - moving_mean) / EMA_WINDOW
            # Guard: se le probabilità di exit 1 si allontanano dal riferimento salvato al fit, si torna alle head
            # originali e alla threshold di prima del fit.
            distance = tv_distance(moving_mean, guard_reference)
            for rep in np.flatnonzero(guard_armed & (distance > method["guard_kappa"])):
                for domain_index in range(len(names)):
                    score_tables[domain_index][rep], prediction_tables[domain_index][rep] = source_tables[domain_index]
                thresholds[rep] = threshold_before_fit[rep]
                guard_armed[rep] = False

        # Exit dell'input corrente per ogni repetition: scores (n_reps, 8), predictions (n_reps, 9),
        # exits (n_reps,) con 8 = exit 9 se nessuna head supera la threshold.
        scores = score_tables[domain][all_reps, rows]
        predictions = prediction_tables[domain][all_reps, rows]
        exits = first_exit(scores, thresholds[:, None])
        # Chi arriva a exit 9 concorda sempre con exit 9, quindi il disagreement è possibile solo per exits < 8.
        disagree = (predictions[all_reps, exits] != predictions[:, 8]) & (exits < 8)
        audit_rate = np.where(in_phase, AUDIT_RATE_ADAPT, AUDIT_RATE)
        # Audit casuale solo sugli early exit e mai con threshold fisse (clean_threshold, recalibrated_threshold).
        audited = (rng.random(n_reps) < audit_rate) & (exits < 8) & (fixed_thresholds is None)
        # Un early exit sottoposto ad audit paga anche il resto della network fino a exit 9.
        out["cost"][:, t] = fractions[exits] + audited * (fractions[8] - fractions[exits])
        out["z"][:, t] = disagree
        if fixed_thresholds is None:
            # audited * disagree / audit_rate stima il disagreement senza bias (Horvitz-Thompson): la threshold sale
            # se la stima supera EPS e scende altrimenti. Non c'è limite sopra 1.0: con threshold > 1 tutti gli
            # input arrivano a exit 9, non c'è disagreement e la threshold torna a scendere.
            thresholds = np.maximum(0.0, thresholds + GAMMA * (audited * disagree / audit_rate - EPS))
        if adapt is None:
            continue

        # Nel buffer vanno solo gli input di cui si conoscono i logits di exit 9: gli early exit con audit
        # e input arrivati naturalmente a exit 9.
        for rep in np.flatnonzero((audited | (exits == 8)) & in_phase):
            row = int(rows[rep])
            # Inclusion probability (audit_rate oppure 1.0): il weight 1 / rate corregge il bias verso gli input
            # che arrivano a exit 9.
            rate = float(audit_rate[rep]) if audited[rep] else 1.0
            buffers[rep].append((domain, row, rate))
            if not is_holdout(row):
                n_fit_rows[rep] += 1
        # Fit delle map per le repetition in fase che hanno raccolto N_TARGET righe (escluso il holdout).
        for rep in [rep for rep in np.flatnonzero(in_phase) if n_fit_rows[rep] >= N_TARGET]:
            fit_rows = [entry for entry in buffers[rep] if not is_holdout(entry[1])]
            holdout_rows = [entry for entry in buffers[rep] if is_holdout(entry[1])]
            logits = np.stack([base["logits"][names[domain_index]][row] for domain_index, row, _ in fit_rows])
            weights = np.array([1.0 / rate for _, _, rate in fit_rows])
            scale, bias, evaluations = fit_vector_scaling(logits, weights)
            # Il costo del fit, in forward pass equivalenti, viene addebitato allo step t.
            out["cost"][rep, t] += fit_cost(evaluations, len(fit_rows), logits.shape[2], dataset)
            # Da qui la repetition usa le tabelle ricalcolate con le nuove map, per tutti i domain.
            for domain_index, name in enumerate(names):
                score_tables[domain_index][rep], prediction_tables[domain_index][rep] = tables(
                    base["logits"][name], scale, bias)
            threshold_before = float(thresholds[rep])
            if holdout_rows:
                holdout_logits = np.stack(
                    [base["logits"][names[domain_index]][row] for domain_index, row, _ in holdout_rows])
                holdout_weights = np.array([1.0 / rate for _, _, rate in holdout_rows])
                risk, standard_error = risk_at(holdout_logits, holdout_weights, scale, bias, thresholds[rep])
                # Regola operativa sul holdout: la threshold si ricalcola solo se il risk pesato dista da EPS
                # più di RESTART_TEST standard error.
                if abs(risk - EPS) > RESTART_TEST * standard_error:
                    thresholds[rep] = restart_lambda(holdout_logits, holdout_weights, fractions, scale, bias)
            if label_free:
                # Il guard si arma con la moving average al momento del fit e ricorda la threshold di prima.
                guard_reference[rep] = moving_mean[rep]
                guard_armed[rep] = True
                threshold_before_fit[rep] = threshold_before
            # Fase chiusa: niente altri fit per questa repetition.
            in_phase[rep], phase_done[rep] = False, True
            buffers[rep], n_fit_rows[rep] = [], 0
    return out, starts
