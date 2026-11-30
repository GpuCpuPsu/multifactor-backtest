"""Probabilistic and deflated Sharpe ratio: is the best setting skill, or the luckiest trial?"""
import math
from statistics import NormalDist

import numpy as np
import pytest

from helpers import bt


def _returns(n, mean=0.001, sd=0.01, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(n)
    x = (x - x.mean()) / x.std(ddof=1)                     # exact sample mean and sd
    return mean + sd * x


def test_psr_matches_the_bailey_lopez_de_prado_formula():
    r = _returns(500, mean=0.0008, sd=0.01)
    s = bt.pd.Series(r)
    sr, skew, kurt = s.mean() / s.std(), s.skew(), s.kurt() + 3
    z = sr * math.sqrt(len(r) - 1) / math.sqrt(1 - skew * sr + (kurt - 1) / 4 * sr ** 2)
    assert bt.probabilistic_sharpe(r) == pytest.approx(NormalDist().cdf(z))


def test_psr_is_a_coin_flip_with_zero_mean_and_rises_with_track_record_length():
    assert bt.probabilistic_sharpe(_returns(500, mean=0.0)) == pytest.approx(0.5, abs=1e-9)
    short = bt.probabilistic_sharpe(_returns(60))
    long_ = bt.probabilistic_sharpe(_returns(1000))
    assert 0.5 < short < long_                            # same Sharpe, more evidence


def test_psr_handles_flat_returns():
    assert bt.probabilistic_sharpe(np.zeros(50)) == 0.5


def test_expected_max_sharpe_grows_with_the_number_of_trials():
    assert bt.expected_max_sharpe(1, 1.0) == 0.0
    assert bt.expected_max_sharpe(10, 0.0) == 0.0
    z = NormalDist().inv_cdf
    g = bt.EULER_GAMMA
    assert bt.expected_max_sharpe(10, 1.0) == pytest.approx(
        (1 - g) * z(0.9) + g * z(1 - 1 / (10 * math.e)))
    assert bt.expected_max_sharpe(10, 1.0) < bt.expected_max_sharpe(100, 1.0)


def test_deflated_sharpe_penalises_picking_the_best_of_many_trials():
    best = _returns(500, mean=0.001)
    trial_sr = [0.02, 0.05, 0.08, 0.1]                     # per-day Sharpes of the sweep
    psr = bt.probabilistic_sharpe(best)
    assert bt.deflated_sharpe(best, 1, trial_sr) == pytest.approx(psr)
    few = bt.deflated_sharpe(best, 4, trial_sr)
    many = bt.deflated_sharpe(best, 200, trial_sr)
    assert psr > few > many


def test_metrics_report_psr():
    equity = 100 * np.cumprod(1 + _returns(300))
    m = bt.metrics({"equity": list(equity), "trades": []}, 100.0)
    assert 0.5 < m["psr"] <= 1.0
