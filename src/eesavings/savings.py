"""Calcola i costi relativi in MAC e i compute savings a partire dagli indici di exit (1-based).

Il denominatore di riferimento è la ResNet-20 plain senza exit head intermedie.
"""

import numpy as np

# MAC cumulativi per exit pre-calcolati da models.exit_costs (blocchi 1..l più exit head 1..l).
RESNET20_EXIT_MACS = {
    "cifar10": np.array([5163776, 9885184, 14606592, 18151168, 22875392, 27599616, 31149824, 35879680, 40598912]),
    "cifar100": np.array([5186816, 9931264, 14675712, 18266368, 23036672, 27806976, 31449344, 36271360, 40996352]),
}
# MAC della ResNet-20 plain senza exit head intermedie, usata come denominatore dei savings.
RESNET20_FULL_MACS = {"cifar10": 40551040, "cifar100": 40556800}


# Restituisce il costo cumulativo di ogni exit normalizzato rispetto a full_cost (o all'ultimo exit se omesso).
def cost_fractions(cumulative_costs, full_cost=None):
    cumulative_costs = np.asarray(cumulative_costs, dtype=float)
    if full_cost is None:
        full_cost = cumulative_costs[-1]
    return cumulative_costs / full_cost


# Calcola i compute savings medi (1 - costo medio relativo) per un array di exit 1-based (1..9).
# Con exits di shape (K, N) la media è sull'ultimo asse, quindi si ottiene un valore per ogni riga (threshold).
def savings_from_exits(exits, fractions):
    exits = np.asarray(exits)
    fractions = np.asarray(fractions, dtype=float)
    # exits - 1 converte gli indici da 1-based (1..9) a 0-based (0..8) per indicizzare fractions.
    return 1.0 - fractions[exits - 1].mean(axis=-1)


# Calcola la frazione di input usciti a ciascun exit 1-based (1..n_exits).
def exit_distribution(exits, n_exits):
    exits = np.asarray(exits)
    # bincount conta gli input usciti a ogni exit (0-based dopo exits - 1); minlength tiene anche gli exit mai usati.
    return np.bincount(exits - 1, minlength=n_exits) / exits.size
