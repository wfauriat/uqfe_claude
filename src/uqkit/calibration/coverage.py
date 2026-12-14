"""Empirical coverage of central credible intervals over repeated synthetic truths."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def empirical_coverage(
    truths: np.ndarray,
    posterior_samples: Sequence[np.ndarray] | np.ndarray,
    levels: Sequence[float] = (0.5, 0.8, 0.95),
) -> np.ndarray:
    """Fraction of truths inside the central credible interval, per level and parameter.

    truths (J, d); posterior_samples: J arrays (n_j, d) (or one (J, n, d) array), the posterior for
    each synthetic data set. Returns (len(levels), d). Calibrated inference gives ~ level.
    """
    truths = np.atleast_2d(np.asarray(truths, float))
    J, d = truths.shape
    if len(posterior_samples) != J:
        raise ValueError("need one posterior sample set per truth")
    hits = np.zeros((len(levels), d))
    for j in range(J):
        s = np.asarray(posterior_samples[j], float).reshape(-1, d)
        for li, lev in enumerate(levels):
            lo, hi = np.quantile(s, [(1 - lev) / 2, (1 + lev) / 2], axis=0)
            hits[li] += (truths[j] >= lo) & (truths[j] <= hi)
    return hits / J
