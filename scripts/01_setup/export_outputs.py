"""Esporta i logits dei nove exit per validation, test clean e CIFAR-C."""

import argparse
import os

import numpy as np

from eesavings.adaptation import cast_features
from eesavings.analysis import all_runs, run_dir
from eesavings.data import CORRUPTIONS, N_TEST, NUM_CLASSES, SEVERITIES, cifar_arrays, load_cifar_c
from eesavings.models import N_EXITS, MultiExitResNet20, default_device, predict
from eesavings.train import load_model


def export_network(network_dir, dataset, device, save_features):
    """Esegue una rete già addestrata e salva i dati necessari alle analisi successive."""
    model = load_model(MultiExitResNet20(NUM_CLASSES[dataset]), os.path.join(network_dir, "model.pt"))
    model = model.to(device)
    out = os.path.join(network_dir, "preds")
    os.makedirs(os.path.join(out, "cifar_c"), exist_ok=True)

    # I logits clean hanno shape (N, 9, C) per N immagini, 9 exit e C classi.
    # Lo score cost-aware si impara dai logits di validation.
    # Le label del test servono solo a scomporre il consistency risk e a misurare l'accuracy.
    val, test, labels = cifar_arrays(dataset)
    for split, images in [("val", val), ("test", test)]:
        logits, _ = predict(model, images, dataset, device)
        np.save(os.path.join(out, f"{split}_logits.npy"), logits)

    for corruption in CORRUPTIONS:
        # Si raggruppano le cinque severity passando da (5, 10000, 32, 32, 3) a (50000, 32, 32, 3).
        # Per il salvataggio si ripristina la dimensione delle severity nei logits (5, 10000, 9, C).
        images = load_cifar_c(dataset, corruption)
        logits, features = predict(model, images.reshape(-1, 32, 32, 3), dataset, device, return_features=save_features)
        shape = (len(SEVERITIES), N_TEST)
        np.save(os.path.join(out, "cifar_c", f"{corruption}_logits.npy"), logits.reshape(*shape, N_EXITS, -1))
        if save_features:
            # Le feature pooled hanno shape (5, 10000, 4352), un vettore per immagine e severity.
            levels = features.reshape(*shape, -1)
            features = np.stack([cast_features(level) for level in levels])
            np.save(os.path.join(out, "cifar_c", f"{corruption}_features.npy"), features)

    # Al riavvio lo script salta la rete se trova questo file, quindi lo scriviamo per ultimo.
    np.save(os.path.join(out, "test_labels.npy"), labels)
    print("saved in", out, flush=True)


def main():
    """Esporta solo le reti complete per cui mancano ancora le predizioni."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default=default_device())
    args = parser.parse_args()

    for dataset, regime, seed in all_runs():
        network_dir = run_dir(dataset, regime, seed)
        if not os.path.exists(os.path.join(network_dir, "model.pt")):
            continue
        if os.path.exists(os.path.join(network_dir, "preds", "test_labels.npy")):
            continue
        # Salviamo le feature solo per il seed 0. Per gli altri seed le ricalcoliamo durante la head adaptation.
        export_network(network_dir, dataset, args.device, save_features=seed == 0)


if __name__ == "__main__":
    main()
