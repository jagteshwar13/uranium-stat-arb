from __future__ import annotations
import argparse
import json
import math
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from scipy.stats import norm
from uranium_arb.backtest import run_walk_forward_pair
from uranium_arb.data import align_universe
from uranium_arb.econometrics import rank_universe_pairs

def probabilistic_sharpe_ratio(
    sr_hat: float,
    sr_benchmark: float,
    n_obs: int,
    skew: float = 0.0,
    kurtosis: float = 3.0,
) -> float:
    if n_obs <= 1:
        return 0.0
    denom_sq = 1.0 - skew * sr_hat + ((kurtosis - 1.0) / 4.0) * (sr_hat ** 2)
    if denom_sq <= 0.0:
        return 0.0
    z = ((sr_hat - sr_benchmark) * math.sqrt(n_obs - 1)) / math.sqrt(denom_sq)
    return float(norm.cdf(z))

def deflated_sharpe_ratio(
    returns: pd.Series,
    n_trials: int,
    periods_per_year: int = 252,
) -> float:
    r = pd.Series(returns, dtype=float).dropna()
    n = len(r)
    if n < 10 or r.std(ddof=1) == 0.0:
        return 0.0
    sr_daily = float(r.mean() / r.std(ddof=1))
    sr_ann = sr_daily * math.sqrt(periods_per_year)
    skew = float(r.skew())
    kurt = float(r.kurtosis() + 3.0)  # Pearson kurtosis

    # Bailey & López de Prado expected max SR under n_trials noise draws (approx)
    emc = 0.5772156649
    trials = max(int(n_trials), 1)
    if trials == 1:
        sr_star_daily = 0.0
    else:
        z1 = norm.ppf(1.0 - 1.0 / trials)
        z2 = norm.ppf(1.0 - 1.0 / (trials * math.e))
        sr_star_daily = ((1.0 - emc) * z1 + emc * z2) / math.sqrt(n)
    sr_star_ann = sr_star_daily * math.sqrt(periods_per_year)
    return probabilistic_sharpe_ratio(sr_ann, sr_star_ann, n, skew=skew, kurtosis=kurt)

def main() -> None:
    parser = argparse.ArgumentParser(description="Run uranium statistical arbitrage research pipeline.")
    sub = parser.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run")
    run_p.add_argument("--config", required=True)
    run_p.add_argument("--data-dir", required=True)
    run_p.add_argument("--output-dir", default="reports")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    tickers: list[str] = cfg["universe"]["tickers"]
    data_dir = Path(args.data_dir)
    files = {t: next(data_dir.glob(f"{t.lower()}_*.csv")) for t in tickers}

    prices, _ = align_universe(files)
    formation_days = int(cfg["windows"]["formation_days"])
    trading_days = int(cfg["windows"]["trading_days"])
    max_hl = float(cfg["windows"]["max_half_life_days"])

    form_log = np.log(prices.iloc[:formation_days])
    screen_df = rank_universe_pairs(form_log, max_coint_pvalue=0.05, max_half_life_days=max_hl)

    # Candidate pairs: top 3 by screen (plus CCJ/UEC reference if present)
    candidates = [(r["y"], r["x"]) for _, r in screen_df.head(3).iterrows()]
    if ("CCJ", "UEC") not in candidates and {"CCJ", "UEC"}.issubset(prices.columns):
        candidates.append(("CCJ", "UEC"))

    multipliers = [float(m) for m in cfg["costs"]["multipliers"]]
    borrow_rate = float(cfg["costs"]["annual_borrow_rate"])
    slippage_bps = float(cfg["costs"]["slippage_bps"])
    n_trials = max(len(tickers) * (len(tickers) - 1), 1)

    grid_rows: list[dict] = []
    for y, x in candidates:
        for mult in multipliers:
            bt, m = run_walk_forward_pair(
                prices=prices,
                y=y,
                x=x,
                formation_days=formation_days,
                trading_days=trading_days,
                max_half_life_days=max_hl,
                slippage_bps=slippage_bps,
                annual_borrow_rate=borrow_rate,
                cost_multiplier=mult,
            )
            dsr = deflated_sharpe_ratio(bt["net_ret"], n_trials=n_trials) if not bt.empty else 0.0
            grid_rows.append({
                "y": y,
                "x": x,
                "cost_multiplier": mult,
                "total_return": m.total_return,
                "annualized_return": m.annualized_return,
                "annualized_vol": m.annualized_vol,
                "sharpe": m.sharpe,
                "dsr": dsr,
                "max_drawdown": m.max_drawdown,
                "turnover_annualized": m.turnover_annualized,
                "trading_days": m.trading_days,
            })

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    grid_df = pd.DataFrame(grid_rows)
    grid_df.to_csv(out_dir / "friction_grid.csv", index=False)

    summary = {
        "sample_start": str(prices.index.min().date()),
        "sample_end": str(prices.index.max().date()),
        "n_aligned_days": int(len(prices)),
        "formation_screen_top5": screen_df.head(5).to_dict(orient="records"),
        "friction_grid": grid_rows,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"Wrote {out_dir / 'summary.json'} and {out_dir / 'friction_grid.csv'}")

if __name__ == "__main__":
    main()
