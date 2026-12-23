# Uranium Statistical Arbitrage Research Engine

A reproducible, leak-free research pipeline for testing cointegration-based statistical arbitrage across uranium equities and ETFs (`CCJ`, `UEC`, `URA`, `DNN`, `NXE`, `UUUU`). Built as a walk-forward refactor of an Engle-Granger pairs workflow, with emphasis on execution lag, borrow/slippage sensitivity, and multiple-testing-adjusted inference.

- **Full Audit & Diagnostics:** [reports/POSTMORTEM.md](reports/POSTMORTEM.md)

## Research Scope & Integrity Controls
- **No full-sample selection:** Cointegration tests and Ornstein-Uhlenbeck half-life filters are estimated strictly inside formation windows rather than over the full sample.
- **Execution lag:** Signals are lagged by one bar (`t -> t+1`) prior to computing P&L, drawdown, and annualized turnover.
- **Friction sensitivity:** Backtests are evaluated across `0x`, `1x`, and `2x` cost multipliers, paired with **Deflated Sharpe Ratio (DSR)** to penalize directed-pair search multiplicity.
- **Known caveats:** Public daily bars staged from `yfinance` into Barchart schema (`%m/%d/%Y`, `Last`, `Volume`) do not capture point-in-time delistings, intraday borrow availability, hard-to-borrow locates, or MOC/VWAP slippage.

## Latest Run Snapshot (`1,500` Out-of-Sample Days)

| Pair (`y`/`x`) | `0x` Sharpe | `1x` Sharpe | `2x` Sharpe | `1x` DSR | `2x` DSR | `1x` Max DD | `1x` Turnover |
|---|---:|---:|---:|---:|---:|---:|---:|
| **URA / UEC** | 0.971 | 0.860 | 0.744 | 0.543 | 0.099 | -3.88% | 3.86x/yr |
| **UEC / CCJ** | 0.625 | 0.544 | 0.461 | 3.95e-7 | 3.78e-13 | -11.98% | 4.37x/yr |
| **DNN / UEC** | 0.220 | 0.172 | 0.124 | 5.85e-39 | 1.95e-62 | -22.82% | 4.20x/yr |
| **CCJ / UEC** | -0.061 | -0.131 | -0.201 | ~0 | ~0 | -14.38% | 2.69x/yr |

## Repository Layout
```text
uranium-stat-arb/
├── configs/uranium_stat_arb.yaml
├── data/
│   ├── raw/                  # Ignored raw downloads
│   └── staged/               # Ignored Barchart-formatted staging CSVs
├── reports/
│   └── POSTMORTEM.md         # Friction grid analysis, failure modes, next steps
├── src/uranium_arb/
│   ├── data.py               # Barchart CSV loader & calendar alignment
│   ├── econometrics.py       # Formation-window screening & OU half-life
│   ├── backtest.py           # Lagged execution, friction engine, PSR/DSR
│   └── cli.py                # Reproducible CLI runner
└── tests/
