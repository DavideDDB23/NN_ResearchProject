"""Simula lo stream online con shift a gradino e ne unisce i risultati nelle tabelle di `results/`.

Lo stream ha 10.000 input clean e poi 30.000 shiftati (Figura 3), su tutte le 24 network, a severity 3 e 5, con 10
repetition. Dentro un job `(network, domain)` tutti i metodi girano sulla stessa identica sequenza casuale dello
stream, così i confronti tra metodi sono appaiati. Ogni job salva in `outputs/online` il summary per window e le curve;
i job già calcolati si saltano. Alla fine le medie per caso finiscono in `results/online.csv.gz` e le curve medie a
severity 3 in `results/online_curves.csv.gz`.
"""

import argparse
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eesavings.analysis import all_runs, fractions_of, load_logits, run_dir
from eesavings.data import CORRUPTIONS
from eesavings.online import Stream, disjoint_pools, simulate, ucb_lambda
from eesavings.scores import cost_aware_scores, fit_cost_aware

OUT_DIR = "outputs/online"
# Input clean prima dello shift e input shiftati dopo, severity simulate e repetition di ogni job.
N_CLEAN, N_SHIFTED = 10000, 30000
SEVERITIES = [3, 5]
REPS = 10
METHODS = ["clean_threshold", "recalibrated_threshold", "controller", "controller_cost_aware", "controller_maps_oracle"]
# Window di evaluation [start, end) riportate nei summary: ultimi 5.000 input clean, tutti i 30.000 input shiftati e
# ultimi 10.000.
WINDOWS = {"pre": (5000, 10000), "post_all": (10000, 40000), "post_last_10k": (30000, 40000)}
# Ampiezza dei blocchi di input su cui si mediano le curve salvate.
BLOCK = 100
# Seed della sequenza dello stream e dei lanci di moneta degli audit, uguali per tutti i metodi.
STREAM_SEED, AUDIT_SEED = 0, 1


# Nome del job usato nei file di output, per esempio "cifar10_joint_seed0_fog_3".
def job_name(run, domain):
    dataset, regime, seed = run
    return f"{dataset}_{regime}_seed{seed}_{domain.replace(':', '_')}"


# Carica, per ogni domain in names, i logits del pool dello stream (6.000 righe) e quelli di calibration
# (4.000 righe), usando gli indici disgiunti di disjoint_pools. I domain CIFAR-C hanno nome "corruption:severity".
def load_domains(dataset, regime, seed, names):
    calibration_rows, stream_rows = disjoint_pools()
    base = {"logits": {}, "cal": {}}
    for name in names:
        if name == "clean":
            logits = load_logits(dataset, regime, seed)
        else:
            corruption, severity = name.rsplit(":", 1)
            logits = load_logits(dataset, regime, seed, corruption, int(severity))
        base["logits"][name] = logits[stream_rows]
        base["cal"][name] = logits[calibration_rows]
    return base


# Dizionario che online.simulate riceve per il metodo e threshold iniziale; clean_lam è la threshold certificata sul
# clean. clean_threshold: threshold clean fissa; recalibrated_threshold: threshold calibrated su ogni domain
# (riferimento offline); controller: controller con audit; controller_cost_aware: controller con la regola
# cost-aware; controller_maps_oracle: controller con la fase di adaptation che parte allo shift.
def method_spec(method, base, segments, clean_lam, dataset, regime, seed, fractions):
    if method == "clean_threshold":
        return {"fixed": [clean_lam] * len(segments)}, clean_lam
    if method == "recalibrated_threshold":
        return {"fixed": [ucb_lambda(base["cal"][domain]) for domain, _ in segments]}, clean_lam
    if method == "controller_cost_aware":
        # La regola cost-aware si fitta sui logits di validation clean, così i pool di test restano intatti.
        models = fit_cost_aware(np.load(os.path.join(run_dir(dataset, regime, seed), "preds", "val_logits.npy")))
        scores = {name: cost_aware_scores(models, base["logits"][name], fractions) for name in base["logits"]}
        clean_scores = cost_aware_scores(models, base["cal"]["clean"], fractions)
        return {"scores": scores}, ucb_lambda(base["cal"]["clean"], scores=clean_scores)
    if method == "controller_maps_oracle":
        return {"adapt": True}, clean_lam
    return {}, clean_lam


# Esegue tutti i metodi su un job (network, domain) e salva il summary per window e le curve.
def one_job(job):
    run, domain = job
    dataset, regime, seed = run
    start_time = time.time()
    fractions = fractions_of(dataset)
    segments = [("clean", N_CLEAN), (domain, N_SHIFTED)]
    stream = Stream(segments, REPS, seed=STREAM_SEED)
    base = load_domains(dataset, regime, seed, stream.names)
    job_key = {"dataset": dataset, "regime": regime, "seed": seed, "domain": domain}
    job_id = job_name(run, domain)
    clean_lam = ucb_lambda(base["cal"]["clean"])
    summary = []
    for method in METHODS:
        spec, threshold_init = method_spec(method, base, segments, clean_lam, dataset, regime, seed, fractions)
        # Lo stesso seed di audit per tutti i metodi: i run appaiati hanno gli stessi lanci di moneta.
        out = simulate(stream, base, fractions, dataset, spec, threshold_init, seed=AUDIT_SEED)
        # Per ogni repetition e window: net savings (1 - costo medio) e consistency risk medio.
        for rep in range(REPS):
            for window, (start, end) in WINDOWS.items():
                summary.append({**job_key, "method": method, "rep": rep, "window": window,
                                "net": 1.0 - out["cost"][rep, start:end].mean(),
                                "risk": out["z"][rep, start:end].mean()})
        # Curve per blocchi di BLOCK input, mediate sulle repetition: (n_reps, n_inputs) -> (n_inputs // BLOCK,).
        curve_path = os.path.join(OUT_DIR, "curves", f"{job_id}_{method}.npz")
        os.makedirs(os.path.dirname(curve_path), exist_ok=True)
        np.savez_compressed(curve_path, **{key: values.reshape(values.shape[0], -1, BLOCK).mean(axis=(0, 2))
                                           for key, values in out.items()})

    # Summary in CSV, con scrittura atomica (.tmp e poi rinomina).
    path = os.path.join(OUT_DIR, "summary", f"{job_id}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(summary).to_csv(path + ".tmp", index=False)
    os.replace(path + ".tmp", path)
    print(f"{job_id} done in {time.time() - start_time:.1f}s", flush=True)
    return job_id


# Unisce i file per job in due tabelle. online.csv.gz: per caso (network, domain), metodo e window, medie sulle
# repetition di net savings e risk. online_curves.csv.gz: curve a blocchi di BLOCK input a severity 3, mediate per
# dataset e metodo su network e corruption.
def collect(jobs):
    names = [job_name(run, domain) for run, domain in jobs]
    summary = pd.concat([pd.read_csv(os.path.join(OUT_DIR, "summary", f"{name}.csv")) for name in names])
    case = ["dataset", "regime", "seed", "domain", "method", "window"]
    table = summary.groupby(case, sort=False)[["net", "risk"]].mean().reset_index()
    table.to_csv("results/online.csv.gz", index=False)

    curves = {}
    for ((dataset, _, _), domain), name in zip(jobs, names):
        if domain.endswith(":3"):
            for method in METHODS:
                with np.load(os.path.join(OUT_DIR, "curves", f"{name}_{method}.npz")) as data:
                    curves.setdefault((dataset, method), []).append((1.0 - data["cost"], data["z"]))
    rows = []
    for (dataset, method), entries in curves.items():
        # entries: coppie (net, risk) con shape (n_inputs // BLOCK,); la media sui job dà due curve.
        net, risk = np.mean(entries, axis=0)
        rows += [{"dataset": dataset, "method": method, "start": block * BLOCK, "net": net_value, "risk": risk_value}
                 for block, (net_value, risk_value) in enumerate(zip(net, risk))]
    pd.DataFrame(rows).to_csv("results/online_curves.csv.gz", index=False)


# Costruisce la lista dei job (network x domain), esegue in parallelo su --workers processi quelli che non hanno ancora
# un summary (o tutti con --force) e poi unisce i risultati di tutti i job in results/.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    domains = [f"{corruption}:{severity}" for corruption in CORRUPTIONS for severity in SEVERITIES]
    jobs = [(run, domain) for run in all_runs() for domain in domains]
    todo = [job for job in jobs
            if args.force or not os.path.exists(os.path.join(OUT_DIR, "summary", f"{job_name(*job)}.csv"))]
    with Pool(args.workers) as pool:
        for _ in pool.imap_unordered(one_job, todo, chunksize=1):
            pass
    collect(jobs)


if __name__ == "__main__":
    main()
