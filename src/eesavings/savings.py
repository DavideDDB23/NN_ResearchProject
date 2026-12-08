"""Compute relative MAC costs and compute savings from 1-indexed exit indices.

Costs use the plain ResNet-20 backbone without intermediate exit heads as the
reference denominator.
"""

import numpy as np

# Precomputed cumulative MACs per exit from models.exit_costs (blocks 1..l plus intermediate heads 1..l).
RESNET20_EXIT_MACS = {
    "cifar10": np.array([5163776, 9885184, 14606592, 18151168, 22875392, 27599616, 31149824, 35879680, 40598912]),
    "cifar100": np.array([5186816, 9931264, 14675712, 18266368, 23036672, 27806976, 31449344, 36271360, 40996352]),
}
# Reference MACs of the plain ResNet-20 backbone without intermediate exit heads.
RESNET20_FULL_MACS = {"cifar10": 40551040, "cifar100": 40556800}


def cost_fractions(cumulative_costs, full_cost=None):
    """Return cumulative exit costs relative to `full_cost`, or to the last exit if omitted."""
    cumulative_costs = np.asarray(cumulative_costs, dtype=float)
    if full_cost is None:
        full_cost = cumulative_costs[-1]
    return cumulative_costs / full_cost


def savings_from_exits(exits, fractions):
    """Return compute savings `1 - mean(cost fraction)` for 1-indexed exit arrays."""
    exits = np.asarray(exits)
    fractions = np.asarray(fractions, dtype=float)
    return 1.0 - fractions[exits - 1].mean(axis=-1)


def exit_distribution(exits, n_exits):
    """Return the fraction of inputs leaving at each 1-indexed exit `1..n_exits`."""
    exits = np.asarray(exits)
    return np.bincount(exits - 1, minlength=n_exits) / exits.size
