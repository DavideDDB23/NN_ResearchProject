# Run all 24 CIFAR trainings (datasets x seeds x regimes), sharing the phase-1 backbone between disjoint and mixed.
# Usage: python scripts/01_setup/run_trainings.py --seeds 0 1 2 --jobs 1

import argparse
import os
import subprocess
import sys
import time

from eesavings.train import REGIMES

TRAIN_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_multiexit.py")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", default=["cifar10", "cifar100"])
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="outputs/cifar")
    args = parser.parse_args()

    log_dir = os.path.join(args.out_dir, "logs")
    os.makedirs(log_dir, exist_ok=True)

    # Queue backbone first for each (dataset, seed) so disjoint and mixed can reuse the saved phase-1 checkpoint
    pending = []
    for seed in args.seeds:
        pending += [(dataset, seed, "backbone") for dataset in args.datasets]
        pending += [(dataset, seed, regime) for dataset in args.datasets for regime in REGIMES]
    running, failed = {}, []

    def backbone_ready(dataset, seed):
        return os.path.exists(os.path.join(args.out_dir, dataset, "backbone", f"seed{seed}", "model.pt"))

    try:
        while pending or running:
            for job in list(pending):
                dataset, seed, regime = job
                # Wait until the shared phase-1 backbone finishes before launching disjoint or mixed
                if regime in ("disjoint", "mixed"):
                    if (dataset, seed, "backbone") in failed:
                        pending.remove(job)
                        failed.append(job)
                        continue
                    if not backbone_ready(dataset, seed):
                        continue
                if len(running) >= args.jobs:
                    break
                pending.remove(job)
                log = open(os.path.join(log_dir, f"{dataset}_{regime}_seed{seed}.log"), "a")
                command = [sys.executable, TRAIN_SCRIPT, "--dataset", dataset, "--regime", regime, "--seed", str(seed),
                           "--epochs", str(args.epochs), "--workers", str(args.workers),
                           "--data-dir", args.data_dir, "--out-dir", args.out_dir]
                try:
                    process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT)
                except Exception:
                    log.close()
                    raise
                running[job] = (process, log)
                print(time.strftime("%H:%M"), "start", dataset, regime, f"seed{seed}", flush=True)

            for job, (process, log) in list(running.items()):
                if process.poll() is not None:
                    log.close()
                    del running[job]
                    dataset, seed, regime = job
                    status = "end" if process.returncode == 0 else f"FAILED (see {log.name})"
                    print(time.strftime("%H:%M"), status, dataset, regime, f"seed{seed}", flush=True)
                    if process.returncode != 0:
                        failed.append(job)
            if pending or running:
                time.sleep(10)
    finally:
        for _, log in running.values():
            log.close()

    print("failed jobs:", failed if failed else "none")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
