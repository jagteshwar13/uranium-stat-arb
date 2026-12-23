from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint

@dataclass(frozen=True)
class PairScreenResult:
    y: str
    x: str
    intercept: float
    beta: float
    coint_pvalue: float
    adf_pvalue: float
    half_life_days: float

def estimate_ou_half_life(spread: pd.Series) -> float:
    s = pd.Series(spread, dtype=float).dropna()
    if len(s) < 20:
        return float("inf")
    lag = s.shift(1).iloc[1:]
    delta = s.diff().iloc[1:]
    X = sm.add_constant(lag.to_numpy())
    phi = float(sm.OLS(delta.to_numpy(), X).fit().params[1])
    if phi >= 0.0 or (1.0 + phi) <= 0.0:
        return float("inf")
    return float(-np.log(2.0) / np.log(1.0 + phi))

def screen_pair_formation(
    log_prices: pd.DataFrame,
    y: str,
    x: str,
    adf_maxlag: int | None = None,
) -> PairScreenResult:
    py = log_prices[y].dropna()
    px = log_prices[x].reindex(py.index).dropna()
    py = py.reindex(px.index)

    _, coint_p, _ = coint(py.to_numpy(), px.to_numpy())
    X = sm.add_constant(px.to_numpy())
    fit = sm.OLS(py.to_numpy(), X).fit()
    intercept = float(fit.params[0])
    beta = float(fit.params[1])

    spread = py - (intercept + beta * px)
    adf_p = float(adfuller(spread.to_numpy(), maxlag=adf_maxlag, autolag="AIC", result_object=False)[1])
    hl = estimate_ou_half_life(spread)

    return PairScreenResult(
        y=y,
        x=x,
        intercept=intercept,
        beta=beta,
        coint_pvalue=float(coint_p),
        adf_pvalue=adf_p,
        half_life_days=hl,
    )

def rank_universe_pairs(
    log_prices: pd.DataFrame,
    max_coint_pvalue: float = 0.05,
    max_half_life_days: float = 30.0,
) -> pd.DataFrame:
    cols = list(log_prices.columns)
    rows: list[dict] = []
    for i, y in enumerate(cols):
        for j, x in enumerate(cols):
            if i == j:
                continue
            r = screen_pair_formation(log_prices, y, x)
            passed = (r.coint_pvalue <= max_coint_pvalue) and (r.half_life_days <= max_half_life_days)
            rows.append({
                "y": r.y,
                "x": r.x,
                "intercept": r.intercept,
                "beta": r.beta,
                "coint_pvalue": r.coint_pvalue,
                "adf_pvalue": r.adf_pvalue,
                "half_life_days": r.half_life_days,
                "passed_screen": bool(passed),
            })
    out = pd.DataFrame(rows)
    return out.sort_values(["passed_screen", "coint_pvalue", "half_life_days"], ascending=[False, True, True]).reset_index(drop=True)
