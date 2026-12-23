"""Fairness measures."""

import numpy as np


def gini(rates):
    """Gini coefficient of zone coverage rates: 0 is equal, near 1 is very unequal."""
    rates = np.sort(np.asarray(rates, float))
    n = len(rates)
    if rates.sum() == 0:
        return 0.0
    return float((2 * np.arange(1, n + 1) - n - 1) @ rates / (n * rates.sum()))
