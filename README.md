# Uranium Statistical Arbitrage Research Engine

A reproducible, leak-free research pipeline for testing cointegration-based statistical arbitrage across uranium equities and ETFs (`CCJ`, `UEC`, `URA`, `DNN`, `NXE`, `UUUU`).

## Research Scope & Integrity Controls
- **No full-sample selection:** Cointegration p-values and Ornstein-Uhlenbeck half-lives are evaluated inside formation windows rather than over the entire sample.
- **Execution lag:** Signals are shifted by one bar (`t -> t+1`) before computing P&L and turnover.
- **Friction sensitivity:** Results are reported across `0x`, `1x`, and `2x` borrow and slippage multipliers, plus Deflated Sharpe Ratio (DSR) to account for multiple-pair screening trials.
- **Known caveats:** Public daily CSV exports do not guarantee point-in-time delisting coverage or intraday borrow availability; treat outputs as research diagnostics, not live allocation advice.

## Quickstart
```bash
pip install -e ".[dev]"
pytest -q
python -m uranium_arb.cli run --config configs/uranium_stat_arb.yaml --data-dir /path/to/csvs --output-dir reports
