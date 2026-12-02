"""Small numerical helpers used by the revised SIDEA experiment entry point."""

import numpy as np
from scipy.stats import entropy


def histogram_kl(source, target, dim):
    """Mean directional KL over fixed [-1, 1], 10-bin marginal histograms.

    Each bin receives Laplace smoothing of one count. Different subgroup
    sizes are allowed; no individuals are removed to match sample counts.
    Empty groups return None so the caller can skip knowledge transfer.
    """
    if len(source) == 0 or len(target) == 0:
        return None
    source = np.asarray(source, dtype=float).reshape(-1, dim)
    target = np.asarray(target, dtype=float).reshape(-1, dim)
    probabilities = []
    for group in (source, target):
        counts = np.array([
            np.histogram(group[:, j], bins=10, range=(-1, 1))[0]
            for j in range(dim)
        ], dtype=float) + 1.0
        probabilities.append(counts / counts.sum(axis=1, keepdims=True))
    return float(np.mean(entropy(probabilities[0], probabilities[1], axis=1)))


def numpy_elite_tournament(costs, number):
    """Explicit fallback: binary tournaments with replacement, force best.

    This is not claimed to reproduce geatpy.etour's random sampling exactly.
    """
    costs = np.asarray(costs, dtype=float).reshape(-1)
    if number <= 0:
        return np.empty(0, dtype=int)
    competitors = np.random.randint(0, len(costs), size=(number, 2))
    winners = competitors[np.arange(number),
                          np.argmin(costs[competitors], axis=1)]
    best = int(np.argmin(costs))
    if best not in winners:
        winners[np.argmax(costs[winners])] = best
    return winners
