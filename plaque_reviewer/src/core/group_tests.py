"""Exact two-group comparison of mouse-level burden (5xFAD against wild-type).

The same tests the study's statistics report: an exact two-sided Mann-Whitney test,
Cliff's delta, and the Hodges-Lehmann shift with its distribution-free
interval. With 6 or 7 transgenic mice against 3 wild-type there are only 84 or
120 ways to assign the pooled values to the two groups, so everything here is
computed by enumerating them; nothing is approximated.

The Mann-Whitney p-value is computed here rather than taken from
scipy.stats.mannwhitneyu for two reasons:

* Ties. At strict cuts several mice read exactly 0, so values tie. With
  mid-ranks and full enumeration the p-value stays exact with ties; how
  scipy's ``method='exact'`` treats ties has differed between releases.
* Version independence. The scikit-image size-filter change (0.24 -> 0.26) moved
  published numbers once; the statistics should not depend on a library
  release either. Without ties this equals scipy's exact p-value (tested).

Pure numpy and the standard library, so it runs in the Windows review package,
which does not ship statsmodels (``statistics.py`` imports it).
"""

from __future__ import annotations

import itertools
import math
from functools import lru_cache
from typing import Dict, Sequence, Tuple

import numpy as np


def p_floor(n1: int, n2: int) -> float:
    """Smallest two-sided p-value an exact rank test can reach with n1 vs n2 subjects."""
    return 2.0 / math.comb(n1 + n2, n2)


def _midranks(values: np.ndarray) -> np.ndarray:
    """Ranks 1..N, with tied values sharing the mean of their ranks."""
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=float)
    sorted_vals = values[order]
    i = 0
    while i < len(values):
        j = i
        while j + 1 < len(values) and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return ranks


def mann_whitney_exact(x: Sequence[float], y: Sequence[float]) -> Tuple[float, float]:
    """Exact two-sided Mann-Whitney test, ``(U, p)``, valid with ties.

    U counts pairs (a in x, b in y) with a > b, ties counting one half. The null
    distribution is enumerated over every split of the pooled mid-ranks into
    groups of len(x) and len(y); p = min(1, 2 * min(P(U <= u), P(U >= u))),
    scipy's convention, so the two agree whenever there are no ties.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        raise ValueError("both groups need at least one value")
    ranks = _midranks(np.concatenate([x, y]))
    offset = n1 * (n1 + 1) / 2.0
    u_obs = ranks[:n1].sum() - offset
    total = ranks.sum()
    us = np.array([ranks[list(c)].sum() - offset
                   for c in itertools.combinations(range(n1 + n2), n1)])
    eps = 1e-9 * max(1.0, total)
    lower = float(np.mean(us <= u_obs + eps))
    upper = float(np.mean(us >= u_obs - eps))
    return float(u_obs), float(min(1.0, 2.0 * min(lower, upper)))


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> float:
    """P(a > b) - P(a < b) over all pairs: +1 = every x above every y."""
    gt = sum(a > b for a in x for b in y)
    lt = sum(a < b for a in x for b in y)
    return (gt - lt) / (len(x) * len(y))


@lru_cache(maxsize=None)
def _null_u(n1: int, n2: int) -> Tuple[int, ...]:
    """Null distribution of U for untied data (as in run_all.py's null_U)."""
    us = []
    for c in itertools.combinations(range(n1 + n2), n1):
        s = set(c)
        g1 = [p for p in range(n1 + n2) if p in s]
        g2 = [p for p in range(n1 + n2) if p not in s]
        us.append(sum(1 for i in g1 for j in g2 if i > j))
    return tuple(us)


def hodges_lehmann(x: Sequence[float], y: Sequence[float],
                   alpha: float = 0.05) -> Tuple[float, float, float, float]:
    """Hodges-Lehmann shift (median of all x - y) with its distribution-free interval.

    Returns ``(shift, lo, hi, achieved_level)``; the interval is NaN when the
    sample is too small for any interval at ``alpha``. Identical to the thesis
    computation (run_all.py, hl_ci).
    """
    d = np.sort(np.array([a - b for a in x for b in y], dtype=float))
    n = len(d)
    null = np.array(_null_u(len(x), len(y)))
    cum = np.array([(null <= c).mean() for c in range(n + 1)])
    k = 0
    for c in range(n + 1):
        if cum[c] <= alpha / 2:
            k = c + 1
        else:
            break
    if k == 0 or k > n // 2:
        return float(np.median(d)), float("nan"), float("nan"), float("nan")
    return float(np.median(d)), float(d[k - 1]), float(d[n - k]), float(1 - 2 * cum[k - 1])


def genotype_contrast(fad: Sequence[float], wt: Sequence[float]) -> Dict[str, float]:
    """Everything the cohort view and the thesis report for one tissue at one cut."""
    fad = np.asarray(fad, dtype=float)
    wt = np.asarray(wt, dtype=float)
    u, p = mann_whitney_exact(fad, wt)
    shift, lo, hi, level = hodges_lehmann(fad, wt)
    return {
        "n_FAD": int(len(fad)), "n_WT": int(len(wt)),
        "FAD_mean": float(fad.mean()), "WT_mean": float(wt.mean()),
        "U": u, "p_exact": p, "p_floor": p_floor(len(fad), len(wt)),
        "cliffs_delta": float(cliffs_delta(fad, wt)),
        "HL_shift": shift, "HL_lo": lo, "HL_hi": hi, "HL_level": level,
    }
