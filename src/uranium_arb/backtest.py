from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
from uranium_arb.econometrics import screen_pair_formation

@dataclass(frozen=True)
class BacktestMetrics:
    total_return: float
    annualized_return: float
    annualized_vol: float
    sharpe: float
    max_drawdown: float
    turnover_annualized: float
    trading_days: int

def compute_metrics(returns: pd.Series, turnover: pd.Series, periods_per_year: int = 252) -> BacktestMetrics:
    r = pd.Series(returns, dtype=float).dropna()
    to = pd.Series(turnover, dtype=float).reindex(r.index).fillna(0.0)
    n = len(r)
    if n == 0:
        return BacktestMetrics(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)

    cum = (1.0 + r).cumprod()
    total_ret = float(cum.iloc[-1] - 1.0)
    ann_ret = float(cum.iloc[-1] ** (periods_per_year / n) - 1.0) if cum.iloc[-1] > 0 else -1.0
    vol = float(r.std(ddof=1) * np.sqrt(periods_per_year)) if n > 1 else 0.0
    sharpe = float((r.mean() / r.std(ddof=1)) * np.sqrt(periods_per_year)) if vol > 0 else 0.0

    running_max = np.maximum.accumulate(cum.to_numpy())
    dd = cum.to_numpy() / np.where(running_max == 0, 1.0, running_max) - 1.0
    max_dd = float(dd.min()) if len(dd) else 0.0
    ann_turnover = float(to.mean() * periods_per_year)

    return BacktestMetrics(
        total_return=total_ret,
        annualized_return=ann_ret,
        annualized_vol=vol,
        sharpe=sharpe,
        max_drawdown=max_dd,
        turnover_annualized=ann_turnover,
        trading_days=n,
    )

def run_walk_forward_pair(
    prices: pd.DataFrame,
    y: str,
    x: str,
    formation_days: int = 252,
    trading_days: int = 63,
    z_lookback: int = 20,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    max_coint_pvalue: float = 0.05,
    max_half_life_days: float = 30.0,
    slippage_bps: float = 10.0,
    annual_borrow_rate: float = 0.03,
    cost_multiplier: float = 1.0,
) -> tuple[pd.DataFrame, BacktestMetrics]:
    p = prices[[y, x]].dropna().copy()
    log_p = np.log(p)
    ret_y = p[y].pct_change().fillna(0.0)
    ret_x = p[x].pct_change().fillna(0.0)

    n = len(p)
    records: list[pd.DataFrame] = []

    start = formation_days
    while start < n:
        end = min(start + trading_days, n)
        form_slice = log_p.iloc[start - formation_days : start]
        screen = screen_pair_formation(form_slice, y, x)
        eligible = (screen.coint_pvalue <= max_coint_pvalue) and (screen.half_life_days <= max_half_life_days)

        # Compute spread using formation hedge ratio on full history up to `end` for rolling z-score,
        # then slice strictly to the out-of-sample trading window [start:end].
        hist_log = log_p.iloc[:end]
        spread = hist_log[y] - (screen.intercept + screen.beta * hist_log[x])
        mean = spread.rolling(z_lookback, min_periods=z_lookback).mean()
        std = spread.rolling(z_lookback, min_periods=z_lookback).std()
        z = (spread - mean) / std.replace(0.0, np.nan)

        signal = pd.Series(0.0, index=hist_log.index)
        pos = 0.0
        for idx_i, z_val in enumerate(z.to_numpy()):
            if not eligible or np.isnan(z_val):
                pos = 0.0
            elif z_val > entry_z:
                pos = -1.0
            elif z_val < -entry_z:
                pos = 1.0
            elif abs(z_val) < exit_z:
                pos = 0.0
            signal.iloc[idx_i] = pos

        # Strict t -> t+1 execution lag inside trading slice
        exec_pos = signal.shift(1).reindex(p.index[start:end]).fillna(0.0)
        prev_exec_pos = signal.shift(2).reindex(p.index[start:end]).fillna(0.0)
        turnover = (exec_pos - prev_exec_pos).abs()

        # Dollar-neutralized leg weights scaled by beta for spread direction
        hedge_scale = 1.0 + abs(screen.beta)
        w_y = exec_pos / hedge_scale
        w_x = -(screen.beta * exec_pos) / hedge_scale

        gross_ret = w_y * ret_y.iloc[start:end] + w_x * ret_x.iloc[start:end]
        short_notional = w_y.clip(upper=0.0).abs() + w_x.clip(upper=0.0).abs()
        borrow_cost = short_notional * (annual_borrow_rate / 252.0) * cost_multiplier
        tx_cost = turnover * (slippage_bps / 10000.0) * cost_multiplier
        net_ret = gross_ret - borrow_cost - tx_cost

        chunk = pd.DataFrame({
            "eligible": eligible,
            "beta": screen.beta,
            "coint_pvalue": screen.coint_pvalue,
            "half_life_days": screen.half_life_days,
            "exec_pos": exec_pos,
            "turnover": turnover,
            "gross_ret": gross_ret,
            "borrow_cost": borrow_cost,
            "tx_cost": tx_cost,
            "net_ret": net_ret,
        }, index=p.index[start:end])
        records.append(chunk)
        start = end

    out = pd.concat(records) if records else pd.DataFrame()
    metrics = compute_metrics(out["net_ret"], out["turnover"]) if not out.empty else compute_metrics(pd.Series(dtype=float), pd.Series(dtype=float))
    return out, metrics
