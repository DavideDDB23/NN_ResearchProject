"""Confronta cinque metodi sullo stesso stream e salva le tabelle dei risultati online."""

import argparse
import os
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eesavings.analysis import all_runs, fractions_of, load_logits, run_dir
from eesavings.data import CORRUPTIONS
from eesavings.online import Stream, disjoint_pools, simulate, ucb_lambda
from eesavings.scores import cost_aware_scores, fit_cost_aware

OUT_DIR = "outputs/online"
# Lo shift avviene dopo i primi 10.000 input. Ogni job ripete lo stream dieci volte.
N_CLEAN, N_SHIFTED = 10000, 30000
SEVERITIES = [3, 5]
REPS = 10
METHODS = ["clean_threshold", "recalibrated_threshold", "controller", "controller_cost_aware", "controller_maps_oracle"]
# pre copre la fine del tratto clean, post_all l'intero tratto dopo lo shift
# e post_last_10k solo gli ultimi 10.000 input. L'indice finale è escluso.
WINDOWS = {"pre": (5000, 10000), "post_all": (10000, 40000), "post_last_10k": (30000, 40000)}
BLOCK = 100
# Per il confronto paired, tutti i metodi vedono gli stessi input nello stesso ordine.
# I controller usano anche gli stessi numeri casuali per decidere gli audit.
STREAM_SEED, AUDIT_SEED = 0, 1


def job_name(run, domain):
    """Identifica un job con dataset, regime, seed, corruption e severity."""
    dataset, regime, seed = run
    return f"{dataset}_{regime}_seed{seed}_{domain.replace(':', '_')}"


def load_domains(run, names):
    """Per ogni dominio separa i logits di calibration (4000, 9, C) da quelli dello stream (6000, 9, C)."""
    calibration_rows, stream_rows = disjoint_pools()
    base = {"logits": {}, "cal": {}}
    for name in names:
        if name == "clean":
            logits = load_logits(*run)
        else:
            corruption, severity = name.rsplit(":", 1)
            logits = load_logits(*run, corruption, int(severity))
        base["logits"][name] = logits[stream_rows]
        base["cal"][name] = logits[calibration_rows]
    return base


def method_spec(method, base, domain, clean_lam, run, fractions):
    """Restituisce le opzioni del metodo e la threshold iniziale calibrata sui dati clean."""
    if method == "clean_threshold":
        return {"fixed": clean_lam}, clean_lam
    # Questo riferimento offline usa la threshold clean fino allo shift. Poi passa alla threshold
    # calibrata sul nuovo dominio usando immagini separate dallo stream.
    if method == "recalibrated_threshold":
        return {"fixed": ucb_lambda(base["cal"][domain])}, clean_lam
    if method == "controller_cost_aware":
        # Lo score cost-aware si impara sul validation set clean, separato dal test set.
        models = fit_cost_aware(np.load(os.path.join(run_dir(*run), "preds", "val_logits.npy")))
        scores = {name: cost_aware_scores(models, base["logits"][name], fractions) for name in base["logits"]}
        # Cambiando lo score, serve una nuova threshold di partenza calibrata con lo stesso score.
        clean_scores = cost_aware_scores(models, base["cal"]["clean"], fractions)
        return {"scores": scores}, ucb_lambda(base["cal"]["clean"], scores=clean_scores)
    if method == "controller_maps_oracle":
        return {"adapt": True}, clean_lam
    # Il controller di base usa la max softmax e gli audit, senza adaptation.
    return {}, clean_lam


def one_job(job):
    """Simula tutti i metodi per una coppia (rete, dominio) e salva le medie per finestra."""
    run, domain = job
    dataset, regime, seed = run
    fractions = fractions_of(dataset)
    stream = Stream(domain, N_CLEAN, N_SHIFTED, REPS, seed=STREAM_SEED)
    base = load_domains(run, stream.names)
    job_key = {"dataset": dataset, "regime": regime, "seed": seed, "domain": domain}
    job_id = job_name(run, domain)
    clean_lam = ucb_lambda(base["cal"]["clean"])
    summary = []
    for method in METHODS:
        spec, threshold_init = method_spec(method, base, domain, clean_lam, run, fractions)
        out = simulate(stream, base, fractions, dataset, spec, threshold_init, seed=AUDIT_SEED)
        # Il costo medio include audit e fit. Il risk è la frequenza dei disagreement con l'exit 9.
        for rep in range(REPS):
            for window, (start, end) in WINDOWS.items():
                summary.append({**job_key, "method": method, "rep": rep, "window": window,
                                "net": 1.0 - out["cost"][rep, start:end].mean(),
                                "risk": out["z"][rep, start:end].mean()})
        # Solo la Figura 3 usa le curve a severity 3. Ogni blocco riassume 100 input
        # su tutte le repetition, da (n_reps, n_inputs) a (n_inputs // BLOCK,).
        if domain.endswith(":3"):
            curve_path = os.path.join(OUT_DIR, "curves", f"{job_id}_{method}.npz")
            os.makedirs(os.path.dirname(curve_path), exist_ok=True)
            curves = {key: values.reshape(REPS, -1, BLOCK).mean(axis=(0, 2)) for key, values in out.items()}
            np.savez_compressed(curve_path, **curves)

    # La presenza del CSV indica che il job è completo, comprese le eventuali curve.
    path = os.path.join(OUT_DIR, "summary", f"{job_id}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(summary).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    print(f"{job_id} done", flush=True)


def collect(jobs):
    """Unisce i risultati dei job e calcola le curve medie a severity 3 per la Figura 3."""
    names = [job_name(run, domain) for run, domain in jobs]
    summary = pd.concat([pd.read_csv(os.path.join(OUT_DIR, "summary", f"{name}.csv")) for name in names])
    case = ["dataset", "regime", "seed", "domain", "method", "window"]
    # In ogni finestra si fa la media sulle repetition dello stesso caso.
    table = summary.groupby(case, sort=False)[["net", "risk"]].mean().reset_index()
    os.makedirs("results", exist_ok=True)
    table.to_csv("results/online.csv.gz", index=False)

    curves = {}
    for ((dataset, _, _), domain), name in zip(jobs, names):
        if domain.endswith(":3"):
            for method in METHODS:
                with np.load(os.path.join(OUT_DIR, "curves", f"{name}_{method}.npz")) as data:
                    # data["cost"] è il costo medio del blocco: 1 − cost è il suo net saving. z è già una frequenza.
                    curves.setdefault((dataset, method), []).append((1.0 - data["cost"], data["z"]))
    rows = []
    for (dataset, method), entries in curves.items():
        # Ogni coppia (net, risk) contiene due vettori di shape (n_inputs // BLOCK,).
        net, risk = np.mean(entries, axis=0)
        rows += [{"dataset": dataset, "method": method, "start": block * BLOCK, "net": net_value, "risk": risk_value}
                 for block, (net_value, risk_value) in enumerate(zip(net, risk))]
    pd.DataFrame(rows).to_csv("results/online_curves.csv.gz", index=False)


def main():
    """Esegue in parallelo i job mancanti e poi aggiorna entrambe le tabelle online."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    domains = [f"{corruption}:{severity}" for corruption in CORRUPTIONS for severity in SEVERITIES]
    jobs = [(run, domain) for run in all_runs() for domain in domains]
    pending = [job for job in jobs
               if args.force or not os.path.exists(os.path.join(OUT_DIR, "summary", f"{job_name(*job)}.csv"))]
    if pending:
        with Pool(args.workers) as pool:
            pool.map(one_job, pending, chunksize=1)
    collect(jobs)


if __name__ == "__main__":
    main()
