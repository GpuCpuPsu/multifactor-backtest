"""Performance metrics: hand-checked numbers for return, Sharpe, drawdown and trade stats."""
import math

import numpy as np
import pytest

from helpers import bt

CAPITAL = 100.0


def _metrics(equity, trades=()):
    return bt.metrics({"equity": list(equity), "trades": list(trades)}, CAPITAL)


def _trade(day, tid, side, px, qty, sym="AAA"):
    return {"trade_date": str(day), "trade_id": tid, "contract_code": sym,
            "price": px, "volume": qty, "direction": side}


def test_flat_equity_has_no_return_risk_or_drawdown():
    m = _metrics([CAPITAL] * 20)
    assert m["net_yield"] == 0
    assert m["sharpe"] == 0
    assert m["max_dd"] == 0
    assert m["round_trips"] == 0


def test_net_return_and_max_drawdown_from_the_running_peak():
    m = _metrics([110, 99, 121])
    assert m["net_yield"] == pytest.approx(0.21)
    assert m["max_dd"] == pytest.approx(99 / 110 - 1)        # peak 110 -> trough 99


def test_drawdown_counts_losses_below_starting_capital():
    # the peak starts at the capital, so an immediate loss is a drawdown too
    m = _metrics([90, 95])
    assert m["max_dd"] == pytest.approx(-0.10)


def test_one_year_of_ten_percent_annualises_to_ten_percent():
    equity = CAPITAL * 1.10 ** (np.arange(1, 253) / 252)    # 252 sessions = one year
    m = _metrics(equity)
    assert m["net_yield"] == pytest.approx(0.10, abs=1e-4)
    assert m["annualised"] == pytest.approx(0.10, abs=1e-4)


def test_sharpe_is_annualised_mean_over_std_of_daily_returns_including_day_one():
    daily = np.array([0.01, -0.005, 0.02, 0.0, -0.01, 0.015])
    equity = CAPITAL * np.cumprod(1 + daily)
    expected = daily.mean() / daily.std(ddof=1) * math.sqrt(252)
    assert _metrics(equity)["sharpe"] == pytest.approx(expected, abs=1e-4)


def test_win_rate_and_profit_factor_use_fifo_round_trips():
    trades = [
        _trade(20240102, 1, 0, 10.0, 10), _trade(20240103, 2, 1, 12.0, 10),  # +20
        _trade(20240104, 3, 0, 10.0, 10),
        _trade(20240105, 4, 1, 9.0, 5),                                       # -5
        _trade(20240108, 5, 1, 8.0, 5),                                       # -10
    ]
    m = _metrics([CAPITAL, CAPITAL + 5], trades)
    assert m["round_trips"] == 3
    assert m["win_rate"] == pytest.approx(1 / 3, abs=1e-4)
    assert m["profit_factor"] == pytest.approx(20 / 15, abs=1e-4)


def test_profit_factor_is_capped_when_there_are_no_losses():
    trades = [_trade(20240102, 1, 0, 10.0, 1), _trade(20240103, 2, 1, 11.0, 1)]
    assert _metrics([CAPITAL, CAPITAL + 1], trades)["profit_factor"] == 10.0
