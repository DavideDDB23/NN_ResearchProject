# Train one multi-exit ResNet-20 (dataset, regime, seed).
# Usage: python scripts/01_setup/train_multiexit.py --dataset cifar100 --regime mixed --seed 0

import argparse
import json
import os
import subprocess

import torch
from torch.utils.data import DataLoader, Subset

from eesavings.data import NUM_CLASSES, cifar_datasets
from eesavings.models import MultiExitResNet20, default_device
from eesavings.train import REGIMES, train_backbone, train_regime


def git_commit():
    try:
        result = subprocess.run(["git", "describe", "--always", "--dirty", "--abbrev=40"],
                                cwd=os.path.dirname(os.path.abspath(__file__)), capture_output=True, text=True)
    except OSError:
        return "unknown"
    return result.stdout.strip() if result.returncode == 0 else "unknown"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["cifar10", "cifar100"], required=True)
    parser.add_argument("--regime", choices=REGIMES + ["backbone"], required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default="outputs/cifar")
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    backbone_dir = os.path.join(args.out_dir, args.dataset, "backbone", f"seed{args.seed}")
    run_dir = backbone_dir if args.regime == "backbone" else os.path.join(
        args.out_dir, args.dataset, args.regime, f"seed{args.seed}")

    train_set, val_set, _ = cifar_datasets(args.dataset, args.data_dir)
    if args.limit is not None:
        train_set = Subset(train_set, range(args.limit))
        val_set = Subset(val_set, range(min(args.limit, len(val_set))))

    torch.manual_seed(args.seed)
    if args.device == "cuda":
        torch.backends.cudnn.benchmark = True
    generator = torch.Generator().manual_seed(args.seed)
    loader_args = dict(num_workers=args.workers, persistent_workers=args.workers > 0,
                       pin_memory=args.device == "cuda")
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_set, batch_size=500, shuffle=False, **loader_args)

    def make_model():
        # Factory passed to train_regime so phase 1 and phase 2 build clean CPU instances with identical layout
        return MultiExitResNet20(NUM_CLASSES[args.dataset])

    # Save run metadata (including git commit and device) before training; disjoint/mixed also log the shared backbone
    info = dict(vars(args), git_commit=git_commit(), torch=torch.__version__, cuda=torch.version.cuda,
                gpu=torch.cuda.get_device_name() if args.device == "cuda" else args.device)
    dirs = [(run_dir, args.regime)]
    if args.regime in ("disjoint", "mixed"):
        dirs.append((backbone_dir, "backbone"))
    for target_dir, regime in dirs:
        if not os.path.exists(os.path.join(target_dir, "model.pt")):
            os.makedirs(target_dir, exist_ok=True)
            with open(os.path.join(target_dir, "args.json"), "w") as f:
                json.dump(dict(info, regime=regime), f, indent=2)

    if args.regime == "backbone":
        train_backbone(make_model, train_loader, val_loader, args.epochs, args.device, backbone_dir, seed=args.seed)
    else:
        train_regime(make_model, args.regime, train_loader, val_loader, args.epochs, args.device, run_dir,
                     backbone_dir, seed=args.seed)
    print("saved in", run_dir)


if __name__ == "__main__":
    main()
