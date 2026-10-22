"""Known-value checks for the three helpers every reported interval rests on."""
import numpy as np
import pytest
from scipy import stats

from experiments.common import auc, cluster_bootstrap_ci, mean_ci


def test_auc_is_one_for_perfect_ranking_and_zero_when_reversed():
    y = np.array([0, 0, 0, 1, 1])
    score = np.array([.1, .2, .3, .8, .9])
    assert auc(y, score) == 1.0
    assert auc(y, -score) == 0.0


def test_auc_counts_a_tie_as_half_a_win():
    # One positive beats one negative and ties the other: (1 + 0.5) / 2.
    assert auc([0, 0, 1], [0., 1., 1.]) == pytest.approx(.75)
    # Every positive ties one negative and beats or loses the other evenly.
    assert auc([0, 1, 0, 1], [1., 1., 2., 2.]) == pytest.approx(.5)


def test_auc_equals_normalised_mann_whitney_u():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 300)
    score = rng.normal(size=300) + y
    u = stats.mannwhitneyu(score[y == 1], score[y == 0]).statistic
    assert auc(y, score) == pytest.approx(u / ((y == 1).sum() * (y == 0).sum()))


def test_auc_is_near_half_for_an_uninformative_score():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 20000)
    assert abs(auc(y, rng.normal(size=20000)) - .5) < .01


def test_auc_is_undefined_with_a_single_class():
    assert np.isnan(auc([1, 1, 1], [0., 1., 2.]))


def test_mean_ci_matches_scipy_t_interval():
    x = np.array([1.2, .7, 2.3, 1.9, .4, 1.1])
    low, high = stats.t.interval(.95, len(x) - 1, loc=x.mean(), scale=stats.sem(x))
    d = mean_ci(x)
    assert d['mean'] == pytest.approx(x.mean())
    assert d['low'] == pytest.approx(low)
    assert d['high'] == pytest.approx(high)
    assert d['n'] == len(x)


def test_mean_ci_drops_non_finite_values_and_refuses_one_point():
    d = mean_ci([1., np.nan, 3.])
    assert d['n'] == 2 and d['mean'] == pytest.approx(2.)
    single = mean_ci([5.])
    assert single['mean'] == 5. and single['low'] is None and single['high'] is None


def test_cluster_bootstrap_ci_is_deterministic_and_brackets_the_mean():
    x = np.arange(10.)
    first, second = cluster_bootstrap_ci(x), cluster_bootstrap_ci(x)
    assert first == second
    assert first['mean'] == pytest.approx(4.5)
    assert first['low'] < 4.5 < first['high']


def test_cluster_bootstrap_ci_covers_the_true_mean_near_nominal_rate():
    rng = np.random.default_rng(1)
    trials, hits = 200, 0
    for _ in range(trials):
        sample = rng.normal(0., 1., 25)
        d = cluster_bootstrap_ci(sample, replicates=2000, seed=int(rng.integers(1 << 30)))
        hits += d['low'] <= 0. <= d['high']
    # Percentile intervals undercover slightly at n = 25; the band allows that.
    assert .88 <= hits / trials <= .99
