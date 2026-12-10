"""Simula gli stream online di early exit e ne unisce i risultati nelle tabelle di `results/`.

Due stream, ciascuno con i propri metodi:
- `step` (Figura 5): 10.000 input clean e poi 30.000 shiftati, su tutte le 24 network, severity 3 e 5, 10 repetition;
- `return` (Figura 6): 10.000 clean, 15.000 shiftati e di nuovo 15.000 clean, sulle network con seed 0, severity 3,
  6 repetition.
Dentro un job `(network, domain)` tutti i metodi girano sulla stessa identica sequenza casuale dello stream, così i
confronti tra metodi sono appaiati. Ogni job salva in `outputs/online/<stream>` summary per window, partenze della fase
di adaptation e curve; i job già calcolati si saltano. Alla fine le medie per caso finiscono in
`results/online_<stream>.csv.gz` e le curve medie a severity 3 in `results/curves_<stream>.csv.gz`.
"""

import argparse
import json
import os
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from eesavings.analysis import all_runs, fractions_of, load_logits, run_dir
from eesavings.data import CORRUPTIONS
from eesavings.online import T_SWITCH, Stream, disjoint_pools, simulate, ucb_lambda
from eesavings.scores import cost_aware_scores, fit_cost_aware

# Configurazione dei due stream: cartella di output, segmenti [(domain, lunghezza)], network, severity, repetition,
# metodi e window di evaluation [start, end) riportate nei summary.
STREAMS = {
    "step": {
        "out": "outputs/online/step_shift",
        "segments": lambda domain: [("clean", 10000), (domain, 30000)],
        "runs": all_runs(),
        "severities": [3, 5],
        "reps": 10,
        "methods": ["clean_threshold", "recalibrated_threshold", "controller", "controller_cost_aware",
                    "controller_maps_oracle", "controller_maps_detector"],
        "windows": {"pre": (5000, 10000), "post_all": (10000, 40000), "post_last_10k": (30000, 40000)},
    },
    "return": {
        "out": "outputs/online/return_to_clean",
        "segments": lambda domain: [("clean", 10000), (domain, 15000), ("clean", 15000)],
        "runs": [run for run in all_runs() if run[2] == 0],
        "severities": [3],
        "reps": 6,
        "methods": ["controller", "controller_maps_oracle", "controller_maps_detector"],
        "windows": {"back_0_5k": (25000, 30000), "all": (0, 40000)},
    },
}
# Ampiezza dei blocchi di input su cui si mediano le curve salvate.
BLOCK = 100
# Seed della sequenza dello stream e dei lanci di moneta degli audit, uguali per tutti i metodi.
STREAM_SEED, AUDIT_SEED = 0, 1
# Entrambi gli stream iniziano con 10.000 input clean: una fase partita prima è un false alarm del detector.
T_SHIFT = 10000
DETECTORS = "results/detectors.json"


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
# cost-aware; controller_maps_oracle: controller con adaptation che parte allo shift; controller_maps_detector:
# adaptation che parte dal detector label-free, con il guard che la annulla quando il domain cambia di nuovo.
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
        return {"adapt": "oracle"}, clean_lam
    if method == "controller_maps_detector":
        with open(DETECTORS) as f:
            kappas = json.load(f)[dataset]
        return {"adapt": "detector", "start_kappa": kappas["start_kappa"],
                "guard_kappa": kappas["guard_kappa"]}, clean_lam
    return {}, clean_lam


# Esegue tutti i metodi dello stream su un job (network, domain) e salva summary, partenze della fase e curve.
def one_job(job):
    (dataset, regime, seed), domain, stream_name = job
    config = STREAMS[stream_name]
    start_time = time.time()
    fractions = fractions_of(dataset)
    segments = config["segments"](domain)
    stream = Stream(segments, config["reps"], seed=STREAM_SEED)
    base = load_domains(dataset, regime, seed, stream.names)
    job_key = {"dataset": dataset, "regime": regime, "seed": seed, "domain": domain}
    job_id = job_name((dataset, regime, seed), domain)
    clean_lam = ucb_lambda(base["cal"]["clean"])
    summary, starts = [], []
    for method in config["methods"]:
        spec, threshold_init = method_spec(method, base, segments, clean_lam, dataset, regime, seed, fractions)
        # Lo stesso seed di audit per tutti i metodi: i run appaiati hanno gli stessi lanci di moneta.
        out, method_starts = simulate(stream, base, fractions, dataset, spec, threshold_init, seed=AUDIT_SEED)
        # Per ogni repetition e window: net savings (1 - costo medio) e consistency risk medio.
        for rep in range(config["reps"]):
            for window, (start, end) in config["windows"].items():
                summary.append({**job_key, "method": method, "rep": rep, "window": window,
                                "net": 1.0 - out["cost"][rep, start:end].mean(),
                                "risk": out["z"][rep, start:end].mean()})
        starts += [{**job_key, "method": method, "rep": rep, "t": t} for rep, t in method_starts]
        # Curve per blocchi di BLOCK input, mediate sulle repetition: (n_reps, n_inputs) -> (n_inputs // BLOCK,).
        curve_path = os.path.join(config["out"], "curves", f"{job_id}_{method}.npz")
        os.makedirs(os.path.dirname(curve_path), exist_ok=True)
        np.savez_compressed(curve_path, **{key: values.reshape(values.shape[0], -1, BLOCK).mean(axis=(0, 2))
                                           for key, values in out.items()})

    # Summary e partenze in CSV, con scrittura atomica (.tmp e poi rinomina). Le colonne delle partenze sono fisse
    # perché un job può non avere partenze.
    tables = [("summary", pd.DataFrame(summary)),
              ("starts", pd.DataFrame(starts, columns=[*job_key, "method", "rep", "t"]))]
    for folder, table in tables:
        path = os.path.join(config["out"], folder, f"{job_id}.csv")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        table.to_csv(path + ".tmp", index=False)
        os.replace(path + ".tmp", path)
    print(f"{job_id} done in {time.time() - start_time:.1f}s", flush=True)
    return job_id


# Unisce i file per job di uno stream in due tabelle. online_<stream>: per caso (network, domain), metodo e window,
# medie sulle repetition di net savings e risk, con il numero di fasi di adaptation partite (starts), di quelle
# partite prima dello shift (early_starts) e di quelle partite dall'input T_SWITCH, che fittano su immagini del pool
# di evaluation (late_starts). curves_<stream>: curve a blocchi di BLOCK input a severity 3, mediate per dataset e
# metodo su network e corruption.
def collect(stream_name, jobs):
    config = STREAMS[stream_name]
    names = [job_name(run, domain) for run, domain, _ in jobs]
    summary = pd.concat([pd.read_csv(os.path.join(config["out"], "summary", f"{name}.csv")) for name in names])
    starts = pd.concat([pd.read_csv(os.path.join(config["out"], "starts", f"{name}.csv")) for name in names])
    case = ["dataset", "regime", "seed", "domain", "method"]
    table = summary.groupby(case + ["window"], sort=False)[["net", "risk"]].mean().reset_index()
    counts = starts.groupby(case).t.agg(starts="size", early_starts=lambda t: (t < T_SHIFT).sum(),
                                        late_starts=lambda t: (t >= T_SWITCH).sum())
    count_types = {"starts": int, "early_starts": int, "late_starts": int}
    table = table.merge(counts.reset_index(), on=case, how="left").fillna(dict.fromkeys(count_types, 0))
    table.astype(count_types).to_csv(f"results/online_{stream_name}.csv.gz", index=False)

    curves = {}
    for (run, domain, _), name in zip(jobs, names):
        if domain.endswith(":3"):
            for method in config["methods"]:
                with np.load(os.path.join(config["out"], "curves", f"{name}_{method}.npz")) as data:
                    curves.setdefault((run[0], method), []).append((1.0 - data["cost"], data["z"]))
    rows = []
    for (dataset, method), entries in curves.items():
        # entries: coppie (net, risk) con shape (n_inputs // BLOCK,); la media sui job dà due curve.
        net, risk = np.mean(entries, axis=0)
        rows += [{"dataset": dataset, "method": method, "start": block * BLOCK, "net": net_value, "risk": risk_value}
                 for block, (net_value, risk_value) in enumerate(zip(net, risk))]
    pd.DataFrame(rows).to_csv(f"results/curves_{stream_name}.csv.gz", index=False)


# Costruisce la lista dei job (network x domain) dello stream scelto, esegue in parallelo su --workers processi quelli
# che non hanno ancora un summary (o tutti con --force) e poi unisce i risultati di tutti i job in results/.
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stream", choices=list(STREAMS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    config = STREAMS[args.stream]
    domains = [f"{corruption}:{severity}" for corruption in CORRUPTIONS for severity in config["severities"]]
    jobs = [(run, domain, args.stream) for run in config["runs"] for domain in domains]
    todo = [job for job in jobs if args.force or not os.path.exists(
        os.path.join(config["out"], "summary", f"{job_name(job[0], job[1])}.csv"))]
    with Pool(args.workers) as pool:
        for _ in pool.imap_unordered(one_job, todo, chunksize=1):
            pass
    collect(args.stream, jobs)


if __name__ == "__main__":
    main()
