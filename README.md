# Shivalik Research — Quantitative Strategy & Microstructure Engine

> *Formerly titled `shivalik-capital-engine` during Q2–Q3 2026; renamed **Shivalik Research** in Q4 2026 to emphasize strictly non-commercial, independent academic finance research. No real money or external client capital is managed.*

🌐 **Research Portal:** https://shivalik-capital.github.io

---

## Modules Overview

### Q4 / V3 — Short-Horizon Mean Reversion, Market Microstructure & Friction Study (`2016–2026`)
- **`data/pit_constituents_v3.py`**: Point-in-time historical constituent resolver through December 2026 for NSE Nifty 50 (80 unique tickers, 98.59% coverage) and NYSE S&P 500 (756 unique tickers, 92.21% coverage), documenting delisted-ticker attrition and corporate renames.
- **`data/daily_cache.py`**: Daily OHLCV cache builder aligned strictly to official exchange trading calendars (`^NSEI`, `^GSPC`), repairing documented Yahoo Finance spin-off and bonus-date feed discontinuities (`DHR`, `XRX`, `TMPV.NS`, `TRENT.NS`).
- **`data/factor_loader.py`**: Loads survivorship-bias-adjusted Indian 4-factor data (`MKT-RF, SMB, HML, WML, RF`) from the **IIM Ahmedabad Data Library** alongside **Kenneth R. French** US 4-factor benchmarks.
- **`signals/mean_reversion.py`**: Rolling 60-day beta-stripped residual returns, vectorized AR(1) Ornstein-Uhlenbeck half-life and $S$-score estimation, raw 20-day price Z-scores, and abnormal volume ratios.
- **`backtest/empirical_diagnostics.py`**: Newey-West HAC hypothesis tests covering overnight-gap decay (`Close` vs. `$T+1$` Open), Campbell–Grossman–Wang (1993) vs. Medhat–Schmeling (2022) volume conditioning, Nagel (2012) VIX state dependence, and OU half-lives.
- **`backtest/mr_engine.py` & `backtest/run_q4_suite.py`**: Strictly `$T+1$` Open execution engine, staggered Jegadeesh (1990) cross-sectional cohorts, 0–30 bps break-even friction curves (modeling 14 bps Indian delivery STT+fees vs. 5 bps US costs + 20% STCG tax sensitivity), and Q3 TCCM + Q4 multi-horizon blending.
- **`charts/build_q4_charts.py` & `charts/render_q4_site.py`**: Generates verified JSON time series (`charts/q4_chart_data.json`) and interactive Plotly visualizations (`charts/q4_analytics.html`).

### Q3 / V2 — Tri-Factor Cross-Sectional Composite Momentum (Archived Baseline)
- **`signals/`** (`momentum.py`, `volatility.py`, `volume.py`), **`portfolio/ranking.py`**, and **`backtest/engine.py`**: Monthly TCCM composite momentum backtester and archived **`backtest/live_tracking.json`** (72 live paper-tracking sessions recorded July 30 – November 14, 2026; automated daily GitHub workflow paused in November 2026).

---

## Reproducing Q4 Results

```bash
# 1. Populate local daily OHLCV & factor caches (internet required once)
python data/daily_cache.py

# 2. Run Newey-West empirical microstructure diagnostics (H1-H4)
python backtest/empirical_diagnostics.py

# 3. Run full 2016-2026 Q4 strategy, friction, and Q3 comparative suite
python backtest/run_q4_suite.py

# 4. Rebuild chart JSON and interactive HTML report
python charts/build_q4_charts.py
python charts/render_q4_site.py
```

---

*Disclaimer: All backtests, econometric outputs, and paper-trading logs are for educational and academic research purposes only and do not constitute financial or investment advice.*
