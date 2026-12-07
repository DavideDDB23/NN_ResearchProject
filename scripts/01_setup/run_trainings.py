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

    pending = []
    for seed in args.seeds:
        pending += [(dataset, seed, "backbone") for dataset in args.datasets]
        pending += [(dataset, seed, regime) for dataset in args.datasets for regime in REGIMES]
    running, failed = {}, []

    def backbone_ready(dataset, seed):
        return os.path.exists(os.path.join(args.out_dir, dataset, "backbone", f"seed{seed}", "model.pt"))

    while pending or running:
        for job in list(pending):
            dataset, seed, regime = job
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
            cmd = [sys.executable, TRAIN_SCRIPT, "--dataset", dataset, "--regime", regime, "--seed", str(seed),
                   "--epochs", str(args.epochs), "--workers", str(args.workers),
                   "--data-dir", args.data_dir, "--out-dir", args.out_dir]
            running[job] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), log)
            print(time.strftime("%H:%M"), "start", dataset, regime, f"seed{seed}", flush=True)

        for job, (proc, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                del running[job]
                status = "end" if proc.returncode == 0 else f"FAILED (see {log.name})"
                print(time.strftime("%H:%M"), status, *job, flush=True)
                if proc.returncode != 0:
                    failed.append(job)
        time.sleep(10)

    print("failed jobs:", failed if failed else "none")


if __name__ == "__main__":
    main()
