"""Econometric regression, regime decomposition, and performance analytics
for Shivalik Capital V3 (Q4).

Supports:
- Dual-market 4-Factor Carhart / Fama-French regressions using Ken French (US)
  and IIM Ahmedabad Survivorship-Bias-Adjusted (India) factor libraries, with
  Newey-West (HAC) standard errors.
- Realistic statutory cost schedules (US institutional slippage vs. Indian NSE
  equity delivery STT + stamp duty + exchange charges + slippage).
- Ex-ante VIX / India VIX regime decomposition and Bull/Bear/Sideways monthly checks.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.factor_loader import load_india_ff4, load_us_ff4

# Realistic all-in one-way transaction cost components (decimal fraction of traded notional)
COST_COMPONENTS = {
    "us": {
        "commission_and_fees": 0.0001,  # ~1 bp SEC/FINRA/routing
        "slippage_impact": 0.0004,      # ~4 bps large-cap spread/impact
    },
    "india": {
        "stt_delivery": 0.0010,         # 0.10% Securities Transaction Tax (each side on delivery)
        "stamp_and_exchange": 0.00015,  # ~1.5 bps blended stamp duty (buy) + NSE/SEBI/GST
        "slippage_impact": 0.00025,     # ~2.5 bps Nifty 50 impact/spread
    },
}


def get_default_one_way_cost(market: str) -> float:
    """Return total realistic one-way cost fraction for `india` or `us`."""
    key = "india" if market.lower() in ("nifty", "nifty50", "india") else "us"
    return float(sum(COST_COMPONENTS[key].values()))


def compute_performance_metrics(
    daily_returns: pd.Series,
    benchmark_returns: Optional[pd.Series] = None,
    annual_rf: float = 0.0,
) -> Dict[str, float]:
    """Calculate standard annualized institutional performance and risk ratios."""
    r = daily_returns.dropna()
    n = len(r)
    if n < 2:
        return {}

    cum = (1.0 + r).cumprod()
    total_ret = float(cum.iloc[-1] - 1.0)
    years = n / 252.0
    cagr = float((1.0 + total_ret) ** (1.0 / years) - 1.0) if total_ret > -1.0 and years > 0 else -1.0

    daily_rf = annual_rf / 252.0
    excess_r = r - daily_rf
    ann_vol = float(r.std() * np.sqrt(252.0))
    sharpe = float((excess_r.mean() * 252.0) / ann_vol) if ann_vol > 0 else 0.0

    downside = np.minimum(excess_r.to_numpy(dtype=np.float64), 0.0)
    down_dev = float(np.sqrt(np.mean(downside ** 2)) * np.sqrt(252.0))
    sortino = float((excess_r.mean() * 252.0) / down_dev) if down_dev > 0 else 0.0

    peak = cum.cummax()
    dd = (cum - peak) / peak
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else np.nan

    res = {
        "n_days": float(n),
        "total_return": total_ret,
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "sortino": sortino,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "daily_win_rate": float((r > 0).mean()),
    }

    if benchmark_returns is not None:
        b = benchmark_returns.reindex(r.index).dropna()
        if len(b) > 0:
            bench_total = float((1.0 + b).prod() - 1.0)
            bench_years = len(b) / 252.0
            bench_cagr = float((1.0 + bench_total) ** (1.0 / bench_years) - 1.0)
            res["bench_total_return"] = bench_total
            res["bench_cagr"] = bench_cagr
            res["excess_cagr"] = cagr - bench_cagr

    return res


def run_carhart_4factor_regression(
    returns: pd.Series,
    market: str = "sp500",
    freq: str = "daily",
    hac_lags: int = 5,
) -> Dict[str, float]:
    """Run Fama-French + Momentum (Carhart 4-factor) OLS regression with Newey-West SEs."""
    is_india = market.lower() in ("nifty", "nifty50", "india")
    factors = load_india_ff4(freq=freq) if is_india else load_us_ff4(freq=freq)

    ret_copy = returns.copy()
    if freq == "monthly":
        if not isinstance(ret_copy.index, pd.PeriodIndex):
            ret_copy.index = pd.to_datetime(ret_copy.index).to_period("M")
        scale_ann = 12.0
    else:
        ret_copy.index = pd.to_datetime(ret_copy.index).tz_localize(None)
        scale_ann = 252.0

    df = pd.DataFrame({"RET": ret_copy}).join(factors, how="inner").dropna()
    if len(df) < 25:
        return {"n_obs": float(len(df))}

    y = df["RET"] - df["RF"]
    X = sm.add_constant(df[["MKT_RF", "SMB", "HML", "MOM"]])
    model = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})

    alpha_period = float(model.params["const"])
    return {
        "n_obs": float(len(df)),
        "alpha_period": alpha_period,
        "alpha_annualized": alpha_period * scale_ann,
        "alpha_tstat": float(model.tvalues["const"]),
        "alpha_pvalue": float(model.pvalues["const"]),
        "beta_mkt": float(model.params["MKT_RF"]),
        "t_mkt": float(model.tvalues["MKT_RF"]),
        "beta_smb": float(model.params["SMB"]),
        "t_smb": float(model.tvalues["SMB"]),
        "beta_hml": float(model.params["HML"]),
        "t_hml": float(model.tvalues["HML"]),
        "beta_mom": float(model.params["MOM"]),
        "t_mom": float(model.tvalues["MOM"]),
        "r_squared": float(model.rsquared),
    }


def compound_daily_to_monthly(daily_returns: pd.Series) -> pd.Series:
    """Compound daily simple returns into clean Period('M') monthly returns."""
    r = daily_returns.dropna().copy()
    r.index = pd.to_datetime(r.index)
    return (1.0 + r).groupby(r.index.to_period("M")).prod() - 1.0


def analyze_monthly_regimes(
    strategy_monthly: pd.Series,
    benchmark_monthly: pd.Series,
) -> Dict[str, Dict[str, float]]:
    """Decompose monthly performance across Bull (>+2%), Bear (<-2%), and Sideways."""
    df = pd.DataFrame({
        "Strategy": strategy_monthly,
        "Benchmark": benchmark_monthly,
    }).dropna()

    masks = {
        "bull": df["Benchmark"] > 0.02,
        "bear": df["Benchmark"] < -0.02,
        "sideways": (df["Benchmark"] >= -0.02) & (df["Benchmark"] <= 0.02),
    }
    out: Dict[str, Dict[str, float]] = {}
    for name, mask in masks.items():
        sub = df[mask]
        if sub.empty:
            out[name] = {"n": 0, "strat_avg": 0.0, "bench_avg": 0.0, "alpha": 0.0}
        else:
            s_m = float(sub["Strategy"].mean())
            b_m = float(sub["Benchmark"].mean())
            out[name] = {
                "n": int(len(sub)),
                "strat_avg": s_m,
                "bench_avg": b_m,
                "alpha": s_m - b_m,
            }
    return out
