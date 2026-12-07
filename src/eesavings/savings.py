# Compute savings of an early-exit network in MACs relative to the plain ResNet-20 without intermediate heads.
# Exits are 1-indexed (1..L).

import numpy as np

# Cumulative MACs of each exit of our multi-exit ResNet-20 (models.exit_costs): blocks 1..l and pooled heads 1..l;
# exit 9 also pays the final layer. RESNET20_FULL_MACS is the plain ResNet-20 without intermediate heads.
RESNET20_EXIT_MACS = {
    "cifar10": np.array([5163776, 9885184, 14606592, 18151168, 22875392, 27599616, 31149824, 35879680, 40598912]),
    "cifar100": np.array([5186816, 9931264, 14675712, 18266368, 23036672, 27806976, 31449344, 36271360, 40996352]),
}
RESNET20_FULL_MACS = {"cifar10": 40551040, "cifar100": 40556800}


def cost_fractions(cum_costs, full_cost=None):
    cum_costs = np.asarray(cum_costs, dtype=float)
    if full_cost is None:
        full_cost = cum_costs[-1]
    return cum_costs / full_cost


def savings_from_exits(exits, fractions):
    exits = np.asarray(exits)
    fractions = np.asarray(fractions, dtype=float)
    return 1.0 - fractions[exits - 1].mean(axis=-1)


def exit_distribution(exits, n_exits):
    exits = np.asarray(exits)
    return np.bincount(exits - 1, minlength=n_exits) / exits.size


def per_exit_disagreement(exits, losses, n_exits):
    exits = np.asarray(exits)
    q = np.full(n_exits, np.nan)
    for l in range(n_exits):
        mask = exits == l + 1
        if mask.any():
            q[l] = np.mean(losses[mask])
    return q
