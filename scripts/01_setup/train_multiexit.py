"""Training di 24 reti, una per ogni combinazione di 2 dataset, 4 regimi e 3 seed."""

import argparse
import os

import torch
from torch.utils.data import DataLoader

from eesavings.analysis import DATASETS, REGIMES, SEEDS, run_dir
from eesavings.data import NUM_CLASSES, cifar_datasets
from eesavings.models import MultiExitResNet20, default_device
from eesavings.train import train_regime

# Due fasi da 160 epoche o una sola da 320, a seconda del regime.
EPOCHS = 160
BATCH_SIZE = 128


def train_one(dataset, regime, seed, device, workers):
    """Prepara i dati e avvia il training per un dataset, un regime e un seed."""
    # Il training usa 45.000 immagini con data augmentation. La validation ne usa 5.000 senza augmentation.
    train_set, val_set = cifar_datasets(dataset)
    # Il seed iniziale determina i pesi di partenza.
    torch.manual_seed(seed)
    if device == "cuda":
        # cuDNN seleziona l'algoritmo di convoluzione più veloce per le shape del modello.
        torch.backends.cudnn.benchmark = True
    # Un generatore dedicato controlla l'ordine dei batch. Ogni fase reimposta il proprio seed.
    # I worker non persistenti ripartono da questo generatore a ogni epoca: ordine e augmentation dipendono solo dal seed di fase.
    generator = torch.Generator().manual_seed(seed)
    loader_args = dict(num_workers=workers, pin_memory=device == "cuda")
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_set, batch_size=500, shuffle=False, **loader_args)

    def make_model():
        """Crea una rete con un logit per classe a ogni exit."""
        return MultiExitResNet20(NUM_CLASSES[dataset])

    # disjoint e mixed condividono la prima fase a parità di dataset e seed.
    backbone_dir = run_dir(dataset, "backbone", seed)
    train_regime(make_model, regime, train_loader, val_loader, EPOCHS, device, run_dir(dataset, regime, seed),
                 backbone_dir, seed=seed)


def main():
    """Salta le reti già salvate. Se una fase si interrompe, riparte dalla prima epoca."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=default_device())
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    for dataset in DATASETS:
        for seed in SEEDS:
            for regime in REGIMES:
                if not os.path.exists(os.path.join(run_dir(dataset, regime, seed), "model.pt")):
                    train_one(dataset, regime, seed, args.device, args.workers)
                    print("trained", dataset, regime, seed, flush=True)


if __name__ == "__main__":
    main()
