"""Carica i dataset CIFAR-10, CIFAR-100, CIFAR-C e i logits ImageNet di Fast yet Safe.

Ogni training CIFAR usa lo stesso split fisso 45.000/5.000 tra train e validation,
così il validation non viene mai visto durante il training.
"""

import os
import pickle
from typing import Tuple

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

NUM_CLASSES = {"cifar10": 10, "cifar100": 100}
# Media e deviazione standard dei canali RGB calcolate sul training set di CIFAR,
# riusate identiche per tutti i domini (anche per le immagini corrotte).
MEAN = {"cifar10": (0.4914, 0.4822, 0.4465), "cifar100": (0.5071, 0.4865, 0.4409)}
STD = {"cifar10": (0.2470, 0.2435, 0.2616), "cifar100": (0.2673, 0.2564, 0.2762)}

# Le 50.000 immagini di training si dividono in 45.000 train e 5.000 validation (con seed fisso). Il test ha 10.000 immagini.
N_TRAIN_FULL = 50000
N_VAL = 5000
N_TEST = 10000
SPLIT_SEED = 0

# Le 15 corruzioni standard di CIFAR-C + 4 corruzioni extra, tenute da parte come controllo esterno
# (non vengono mai usate per scegliere gli hyperparameters).
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
EXTRA_CORRUPTIONS = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]
ALL_CORRUPTIONS = CORRUPTIONS + EXTRA_CORRUPTIONS
# Intensità della corruzione delle immagini: da 1 (leggera) a 5 (molto forte).
SEVERITIES = [1, 2, 3, 4, 5]

# Nome della cartella di CIFAR-C dentro data/, per ciascun dataset.
CIFAR_C_FOLDER = {"cifar10": "CIFAR-10-C", "cifar100": "CIFAR-100-C"}


# Divide le 50.000 immagini di training in train (45.000) e validation (5.000), restituendo i due array di indici.
# Il seed è fisso, così tutte le 24 network usano le stesse immagini per train e validation.
def train_val_indices(n=N_TRAIN_FULL, n_val=N_VAL, seed=SPLIT_SEED):
    # Permutazione casuale ma riproducibile (seed fisso) degli indici di tutte le immagini.
    order = np.random.default_rng(seed).permutation(n)
    # Le prime n_val posizioni sono il validation, le altre il train; ordiniamo gli indici per avere sempre lo stesso ordine.
    return np.sort(order[n_val:]), np.sort(order[:n_val])


# Pipeline di training: data augmentation (ritaglio e specchio casuali), poi tensor normalizzato (3, 32, 32).
def train_transform(dataset):
    return transforms.Compose([
        # Data augmentation: aggiunge 4 pixel di bordo, random crop di una finestra 32x32, poi flip con probabilità 50%.
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        # ToTensor porta i valori da 0-255 a 0-1; Normalize toglie la media e divide per la std di ogni canale.
        transforms.ToTensor(),
        transforms.Normalize(MEAN[dataset], STD[dataset]),
    ])


# Pipeline di validation e test: solo normalizzazione, no augmentation, così validation e test
# usano le immagini originali e danno sempre lo stesso risultato.
def eval_transform(dataset):
    return transforms.Compose([
        # Stesse conversioni del training (0-255 -> 0-1, poi media e std per canale), ma senza crop né flip.
        transforms.ToTensor(),
        transforms.Normalize(MEAN[dataset], STD[dataset]),
    ])


# Restituisce la classe torchvision giusta in base al dataset richiesto (CIFAR-10 o CIFAR-100).
def _cifar_class(dataset):
    return datasets.CIFAR10 if dataset == "cifar10" else datasets.CIFAR100


# Restituisce (train, validation, test) da 45.000, 5.000 e 10.000 immagini. L'augmentation è solo sul train.
def cifar_datasets(dataset, data_dir="data", download=True):
    cifar_class = _cifar_class(dataset)
    root = os.path.join(data_dir, dataset)
    # Train e validation escono dallo stesso file di training, ma solo il train deve avere augmentation.
    # Quindi creiamo due dataset sugli stessi dati: con augmentation e senza.
    train_full = cifar_class(root, train=True, transform=train_transform(dataset), download=download)
    train_full_eval = cifar_class(root, train=True, transform=eval_transform(dataset), download=download)
    test = cifar_class(root, train=False, transform=eval_transform(dataset), download=download)
    train_indices, val_indices = train_val_indices()
    # Subset tiene, di ciascun dataset, solo le immagini del proprio split (train o validation).
    return Subset(train_full, train_indices), Subset(train_full_eval, val_indices), test


# Restituisce le immagini originali come numeri interi 0-255 (uint8, shape (N, 32, 32, 3)) e le label del validation o test.
# Non sono ancora normalizzate: lo fa to_tensor_batch.
def cifar_arrays(dataset, split, data_dir="data"):
    if split not in ("val", "test"):
        raise ValueError(f"split must be 'val' or 'test', got {split!r}")
    cifar_class = _cifar_class(dataset)
    root = os.path.join(data_dir, dataset)
    if split == "test":
        test = cifar_class(root, train=False, download=True)
        return test.data, np.array(test.targets)
    # Il validation non ha un file proprio: lo ricaviamo dal file di training con gli stessi indici di cifar_datasets.
    train_full = cifar_class(root, train=True, download=True)
    _, val_indices = train_val_indices()
    return train_full.data[val_indices], np.array(train_full.targets)[val_indices]


# Restituisce le immagini di CIFAR-C per UNA corruzione, con shape (severity, N, 32, 32, 3), e le 10.000 label.
# Es. images[2] contiene le 10.000 immagini di severity 3.
def load_cifar_c(dataset, corruption, data_dir="data"):
    folder = os.path.join(data_dir, CIFAR_C_FOLDER[dataset])
    # mmap_mode="r": il file è grande (circa 150 MB) e viene letto dal disco solo nelle parti che servono, non tutto in RAM.
    images = np.load(os.path.join(folder, f"{corruption}.npy"), mmap_mode="r")
    labels = np.load(os.path.join(folder, "labels.npy"))
    # CIFAR-C salva le 5 severity una dopo l'altra in un unico array da 50.000 immagini (5 blocchi da 10.000).
    # Facciamo reshape in (5, 10000, ...); le label sono le stesse 10.000 ripetute 5 volte, quindi teniamo le prime 10.000.
    return images.reshape(len(SEVERITIES), N_TEST, 32, 32, 3), labels[:N_TEST].astype(int)


# Converte immagini uint8 con shape (B, 32, 32, 3) in un tensor float normalizzato (B, 3, 32, 32), pronto per la network.
# Fa lo stesso lavoro di eval_transform, ma su array numpy (le immagini di CIFAR-C arrivano già come array).
def to_tensor_batch(images, dataset):
    # permute porta i canali davanti, da (B, 32, 32, 3) a (B, 3, 32, 32); dividere per 255 porta i valori da 0-255 a 0-1.
    pixels = torch.from_numpy(np.array(images, copy=True)).permute(0, 3, 1, 2).float() / 255.0
    # Stessa normalizzazione per canale di eval_transform: shape (1, 3, 1, 1) per il broadcasting sui 3 canali del batch.
    mean = torch.tensor(MEAN[dataset]).view(1, 3, 1, 1)
    std = torch.tensor(STD[dataset]).view(1, 3, 1, 1)
    return (pixels - mean) / std


# Legge i logits pre-calcolati di Fast yet Safe (file .p) e le label, portando i logits da (n_exit, N, classi)
# a shape (N, n_exit, classi) tramite transpose(1, 0, 2). Funzione copiata da metodj/RC-EENN e non modificata.
def read_img_cls_data(path: str, model: str, dataset: str) -> Tuple[np.array, np.array]:
    with open(f"{path}/{model}/{dataset}.p", "rb") as f:
        data = pickle.load(f)

    if len(data) == 2:
        logits, targets = data
    else:
        logits, targets, _ = data

    logits = np.transpose(logits, (1, 0, 2))
    targets = targets.astype(int)

    return logits, targets