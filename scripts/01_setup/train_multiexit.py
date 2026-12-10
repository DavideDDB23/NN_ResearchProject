"""Training delle 24 ResNet-20 multi-exit: 2 dataset x 4 training regime x 3 seed.

Ogni run salva `model.pt` e `log.csv` in `outputs/cifar/<dataset>/<regime>/seed<seed>`. `disjoint` e `mixed` partono
dallo stesso backbone di fase 1, allenato una sola volta per dataset e seed in `outputs/cifar/<dataset>/backbone`.
I run che hanno già `model.pt` vengono saltati, così lo script interrotto riparte da dove era arrivato.
"""

import argparse
import os

import torch
from torch.utils.data import DataLoader

from eesavings.analysis import CIFAR_DIR, DATASETS, REGIMES, SEEDS, run_dir
from eesavings.data import NUM_CLASSES, cifar_datasets
from eesavings.models import MultiExitResNet20, default_device
from eesavings.train import train_regime

# Epoch per fase (ogni regime ne fa 2 * EPOCHS in totale) e batch size del training.
EPOCHS = 160
BATCH_SIZE = 128


# Prepara dati e DataLoader di un run (dataset, regime, seed) e lancia il training del regime.
def train_one(dataset, regime, seed, device, workers):
    # Training (45.000 immagini, con augmentation) e validation (5.000); il test set non serve qui.
    train_set, val_set, _ = cifar_datasets(dataset)
    # Seed globale: fissa l'initialization dei weight del model creato da make_model.
    torch.manual_seed(seed)
    if device == "cuda":
        # Su GPU cudnn sceglie l'algoritmo di convoluzione più veloce per le shape usate.
        torch.backends.cudnn.benchmark = True
    # Generator dedicato allo shuffle del train_loader; train_phase lo ri-semina all'inizio di ogni fase. I worker non
    # sono persistenti: a ogni epoch ripartono con un seed preso dal generator, quindi ordine e augmentation di una fase
    # dipendono solo dal suo seed, anche quando disjoint o mixed allena prima il backbone nello stesso processo.
    generator = torch.Generator().manual_seed(seed)
    loader_args = dict(num_workers=workers, pin_memory=device == "cuda")
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, generator=generator, **loader_args)
    val_loader = DataLoader(val_set, batch_size=500, shuffle=False, **loader_args)

    # Crea una MultiExitResNet20 nuova con il numero di classi del dataset.
    def make_model():
        return MultiExitResNet20(NUM_CLASSES[dataset])

    # Backbone di fase 1 di disjoint e mixed: train_regime lo allena se manca, altrimenti lo riusa.
    backbone_dir = os.path.join(CIFAR_DIR, dataset, "backbone", f"seed{seed}")
    train_regime(make_model, regime, train_loader, val_loader, EPOCHS, device, run_dir(dataset, regime, seed),
                 backbone_dir, seed=seed)


# Allena in sequenza tutti i run che non hanno ancora un checkpoint.
def main():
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
