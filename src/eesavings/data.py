"""Dataset CIFAR, split tra training e validation e normalizzazione RGB."""

import os

import numpy as np
import torch
from torch.utils.data import Subset
from torchvision import datasets, transforms

NUM_CLASSES = {"cifar10": 10, "cifar100": 100}
CIFAR = {"cifar10": datasets.CIFAR10, "cifar100": datasets.CIFAR100}
CIFAR_C_FOLDER = {"cifar10": "CIFAR-10-C", "cifar100": "CIFAR-100-C"}

# Si usano le stesse medie e deviazioni standard del training anche sulle immagini alterate.
MEAN = {"cifar10": (0.4914, 0.4822, 0.4465), "cifar100": (0.5071, 0.4865, 0.4409)}
STD = {"cifar10": (0.2470, 0.2435, 0.2616), "cifar100": (0.2673, 0.2564, 0.2762)}

N_TRAIN_FULL = 50000
N_VAL = 5000
N_TEST = 10000

# Le 15 corruption standard di CIFAR-C, ciascuna disponibile a cinque livelli di severity.
CORRUPTIONS = [
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
]
SEVERITIES = [1, 2, 3, 4, 5]


def train_val_indices():
    """Riserva sempre le stesse 5.000 immagini al validation set, per tutte le reti."""
    order = np.random.default_rng(0).permutation(N_TRAIN_FULL)
    return np.sort(order[N_VAL:]), np.sort(order[:N_VAL])


def cifar_datasets(dataset):
    """Prepara 45.000 immagini per il training e 5.000 per la validation."""
    root = os.path.join("data", dataset)
    normalize = transforms.Normalize(MEAN[dataset], STD[dataset])
    # La data augmentation (crop e flip casuali) si applica solo al training set.
    # In entrambi gli split ogni immagine diventa un tensore normalizzato (3, 32, 32).
    train_transform = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        normalize,
    ])
    eval_transform = transforms.Compose([transforms.ToTensor(), normalize])
    # Training e validation usano immagini distinte dello stesso training set CIFAR.
    train = CIFAR[dataset](root, train=True, transform=train_transform, download=True)
    val = CIFAR[dataset](root, train=True, transform=eval_transform, download=True)
    train_indices, val_indices = train_val_indices()
    return Subset(train, train_indices), Subset(val, val_indices)


def cifar_arrays(dataset):
    """Restituisce immagini uint8 di validation e test (N, 32, 32, 3) e label del test (10000,)."""
    root = os.path.join("data", dataset)
    train = CIFAR[dataset](root, train=True, download=True)
    test = CIFAR[dataset](root, train=False, download=True)
    _, val_indices = train_val_indices()
    return train.data[val_indices], test.data, np.array(test.targets)


def load_cifar_c(dataset, corruption):
    """Legge una corruption di CIFAR-C con shape (severity, N, 32, 32, 3)."""
    path = os.path.join("data", CIFAR_C_FOLDER[dataset], f"{corruption}.npy")
    # Nel tensore (5, 10000, 32, 32, 3) ogni severity segue l'ordine del test clean.
    # Possiamo quindi riusare le stesse label per tutte e cinque le severity.
    images = np.load(path, mmap_mode="r")
    return images.reshape(len(SEVERITIES), N_TEST, 32, 32, 3)


def to_tensor_batch(images, dataset):
    """Normalizza un batch di immagini uint8 (B, 32, 32, 3) e restituisce un tensore float (B, 3, 32, 32)."""
    # permute sposta i canali al secondo asse. La divisione per 255 porta i valori tra 0 e 1.
    pixels = torch.tensor(images).permute(0, 3, 1, 2).float() / 255.0
    # La shape (1, 3, 1, 1) applica media e deviazione standard di ogni canale a tutto il batch per broadcasting.
    mean = torch.tensor(MEAN[dataset]).view(1, 3, 1, 1)
    std = torch.tensor(STD[dataset]).view(1, 3, 1, 1)
    return (pixels - mean) / std
