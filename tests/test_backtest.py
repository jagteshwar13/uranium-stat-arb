import numpy as np
import pandas as pd
from uranium_arb.backtest import run_walk_forward_pair

def test_no_lookahead_future_shock_does_not_change_earlier_returns():
    rng = np.random.default_rng(7)
    n = 420
    idx = pd.date_range("2022-01-01", periods=n, freq="B")
    x = 50.0 + np.cumsum(rng.normal(0, 0.4, n))
    y = 30.0 + 0.8 * x + rng.normal(0, 0.5, n)
    prices_a = pd.DataFrame({"Y": y, "X": x}, index=idx)

    prices_b = prices_a.copy()
    prices_b.iloc[-1, 0] *= 5.0  # massive shock on final day

    out_a, _ = run_walk_forward_pair(prices_a, "Y", "X", formation_days=200, trading_days=60, max_coint_pvalue=1.0, max_half_life_days=1e9)
    out_b, _ = run_walk_forward_pair(prices_b, "Y", "X", formation_days=200, trading_days=60, max_coint_pvalue=1.0, max_half_life_days=1e9)

    pd.testing.assert_series_equal(out_a["net_ret"].iloc[:-1], out_b["net_ret"].iloc[:-1])

def test_higher_cost_multiplier_reduces_net_return():
    rng = np.random.default_rng(11)
    n = 420
    idx = pd.date_range("2022-01-01", periods=n, freq="B")
    x = 50.0 + np.cumsum(rng.normal(0, 0.4, n))
    y = 30.0 + 0.8 * x + rng.normal(0, 0.5, n)
    prices = pd.DataFrame({"Y": y, "X": x}, index=idx)

    _, m0 = run_walk_forward_pair(prices, "Y", "X", formation_days=200, trading_days=60, max_coint_pvalue=1.0, max_half_life_days=1e9, cost_multiplier=0.0)
    _, m2 = run_walk_forward_pair(prices, "Y", "X", formation_days=200, trading_days=60, max_coint_pvalue=1.0, max_half_life_days=1e9, cost_multiplier=2.0)

    assert m2.total_return <= m0.total_return
