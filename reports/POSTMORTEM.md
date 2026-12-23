# Strategy Postmortem: Uranium Statistical Arbitrage (Walk-Forward Audit)

## Executive Summary
Transitioning a static EPAT-style pairs script into a walk-forward, friction-aware research engine (`1,500` out-of-sample trading days across `CCJ`, `UEC`, `URA`, `DNN`, `NXE`, and `UUUU`) materially changes which candidates survive scrutiny. While gross/zero-friction returns appear constructive on multiple pairs, **Deflated Sharpe Ratio (DSR)** penalization for multiple-pair screening leaves **`URA/UEC`** as the only pair with non-negligible statistical support at `1x` friction—and even it weakens materially at `2x`.

## Friction & Selection Grid (`1,500` Trading Days)
- **URA / UEC:** Sharpe `0.971` (`0x`) -> `0.860` (`1x`) -> `0.744` (`2x`) | DSR `0.543` (`1x`), `0.099` (`2x`) | Max DD `-3.88%` (`1x`) | Turnover `3.86x/yr`
- **UEC / CCJ:** Sharpe `0.625` (`0x`) -> `0.544` (`1x`) -> `0.461` (`2x`) | DSR `3.95e-7` (`1x`), `3.78e-13` (`2x`) | Max DD `-11.98%` (`1x`) | Turnover `4.37x/yr`
- **DNN / UEC:** Sharpe `0.220` (`0x`) -> `0.172` (`1x`) -> `0.124` (`2x`) | DSR `5.85e-39` (`1x`), `1.95e-62` (`2x`) | Max DD `-22.82%` (`1x`) | Turnover `4.20x/yr`
- **CCJ / UEC:** Sharpe `-0.061` (`0x`) -> `-0.131` (`1x`) -> `-0.201` (`2x`) | DSR `~0` | Max DD `-14.38%` (`1x`) | Turnover `2.69x/yr`

## Failure Modes & Structural Findings
1. **Selection Bias / Multiple Testing:** Evaluating directed pairs across a 6-ticker universe inflates false-discovery risk. `UEC/CCJ` passes a naive Sharpe eyeball test (`0.544` at `1x`) but fails DSR once trial multiplicity is accounted for.
2. **Directional Asymmetry:** `UEC/CCJ` and `CCJ/UEC` diverge sharply (`+0.544` vs. `-0.131` Sharpe at `1x`), reflecting unstable cointegration regimes and hedge-ratio drift in uranium equities.
3. **Friction & Borrow Drag:** Annualized turnover around `2.7x–4.4x` steadily compresses annualized returns by roughly `0.55%–0.58%` per `1.0x` friction step, eroding thin mean-reversion edges.
4. **Data & Staging Caveats:** Historical daily bars were staged from public adjusted close/volume series into a Barchart-compatible schema (`%m/%d/%Y`, `Last`, `Volume`). Point-in-time borrow availability, hard-to-borrow locates, corporate actions, and intraday execution slippage are not modeled.

## Next Research Iterations
- Replace pairwise Engle-Granger screening with a Johansen VECM or sector-factor residualization framework to reduce directional fragility.
- Add regime/volatility conditioning (e.g., sizing down when realized spread volatility spikes) to address `DNN/UEC`-style drawdowns.
- Benchmark `t -> t+1` close-to-close execution against VWAP/MOC fills and empirical borrow-fee schedules.
