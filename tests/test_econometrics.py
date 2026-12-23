import numpy as np
import pandas as pd
from uranium_arb.econometrics import estimate_ou_half_life, rank_universe_pairs

def test_ou_half_life_positive_for_mean_reverting_series():
    rng = np.random.default_rng(42)
    n = 400
    s = np.zeros(n)
    phi = -0.15
    for t in range(1, n):
        s[t] = s[t - 1] + phi * s[t - 1] + rng.normal(0, 0.01)
    hl = estimate_ou_half_life(pd.Series(s))
    assert 2.0 < hl < 12.0

def test_rank_universe_pairs_detects_cointegrated_pair():
    rng = np.random.default_rng(123)
    n = 500
    idx = pd.date_range("2022-01-01", periods=n, freq="B")
    x = np.cumsum(rng.normal(0, 0.01, n)) + 3.0
    noise = np.zeros(n)
    for t in range(1, n):
        noise[t] = 0.7 * noise[t - 1] + rng.normal(0, 0.005)
    y = 0.2 + 1.2 * x + noise
    noise_asset = np.cumsum(rng.normal(0, 0.015, n)) + 2.0

    df = pd.DataFrame({"Y": y, "X": x, "Z": noise_asset}, index=idx)
    ranked = rank_universe_pairs(df, max_coint_pvalue=0.05, max_half_life_days=60.0)
    top = ranked.iloc[0]
    assert {top["y"], top["x"]} == {"Y", "X"}
    assert bool(top["passed_screen"]) is True
