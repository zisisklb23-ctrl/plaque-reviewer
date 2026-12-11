"""Exact 5xFAD-vs-wild-type statistics used by the Cohort page (src/core/group_tests.py).

They must agree with scipy's exact Mann-Whitney test when there are no ties,
and stay exact when there are (at strict cuts several mice read exactly 0).
"""

import itertools
import math
import os
import sys

import numpy as np
import pytest
from scipy import stats

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from plaque_reviewer.src.core.group_tests import (  # noqa: E402
    cliffs_delta, genotype_contrast, hodges_lehmann, mann_whitney_exact, p_floor,
)



def _brute_force_p(x, y):
    """Reference: two-sided exact p over every relabelling, U with half-counted ties."""
    pooled = list(x) + list(y)
    n1 = len(x)

    def u(a, b):
        return sum((p > q) + 0.5 * (p == q) for p in a for q in b)

    obs = u(x, y)
    us = []
    for c in itertools.combinations(range(len(pooled)), n1):
        a = [pooled[i] for i in c]
        b = [pooled[i] for i in range(len(pooled)) if i not in c]
        us.append(u(a, b))
    us = np.array(us)
    return min(1.0, 2 * min(np.mean(us <= obs + 1e-12), np.mean(us >= obs - 1e-12)))


def test_p_floor_matches_the_cohort_sizes():
    assert p_floor(6, 3) == pytest.approx(2 / 84)
    assert p_floor(7, 3) == pytest.approx(2 / 120)


@pytest.mark.parametrize("seed", range(20))
def test_equals_scipy_exact_without_ties(seed):
    rng = np.random.default_rng(seed)
    n1 = int(rng.choice([6, 7]))
    x, y = rng.normal(1.0, 1.0, n1), rng.normal(0.0, 1.0, 3)
    u, p = mann_whitney_exact(x, y)
    ref = stats.mannwhitneyu(x, y, alternative="two-sided", method="exact")
    assert u == pytest.approx(float(ref.statistic))
    assert p == pytest.approx(float(ref.pvalue), abs=1e-12)


@pytest.mark.parametrize("x,y", [
    ([0.0, 0.0, 0.5, 1.2, 0.0, 2.0], [0.0, 0.0, 0.0]),          # strict cut: wild-type all 0
    ([0.0, 0.0, 0.0, 0.0, 0.0, 0.3, 0.0], [0.0, 0.1, 0.0]),     # mostly zeros in both
    ([1.0, 1.0, 2.0, 2.0, 3.0, 3.0], [1.0, 2.0, 3.0]),          # heavy ties
])
def test_exact_with_ties_matches_brute_force(x, y):
    assert mann_whitney_exact(x, y)[1] == pytest.approx(_brute_force_p(x, y), abs=1e-12)


def test_identical_groups_give_no_evidence():
    r = genotype_contrast([0.0] * 6, [0.0] * 3)
    assert r["p_exact"] == 1.0
    assert r["cliffs_delta"] == 0.0
    assert r["HL_shift"] == 0.0


def test_complete_separation_reaches_the_floor():
    r = genotype_contrast([5, 6, 7, 8, 9, 10], [1, 2, 3])
    assert r["p_exact"] == pytest.approx(p_floor(6, 3))
    assert r["cliffs_delta"] == 1.0
    assert cliffs_delta([1, 2, 3], [5, 6, 7, 8, 9, 10]) == -1.0


def test_hodges_lehmann_interval_is_nan_when_too_few_mice():
    shift, lo, hi, level = hodges_lehmann([2.0, 3.0], [1.0])
    assert shift == 1.5
    assert math.isnan(lo) and math.isnan(hi) and math.isnan(level)
