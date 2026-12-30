"""Full Q4 (Shivalik Capital V3) comparative research & backtest suite.

Runs end-to-end on cleaned cached daily OHLCV matrices (`2015-06` warmup, `2016-2026` eval):
1. Five short-horizon Mean-Reversion specifications (T+1 Open execution, strict PIT universe):
   - MR_Raw_Z:      Baseline 20d raw price Z-score <= -2.0 (Q3 Section 6 baseline)
   - MR_Res_Z5:     Market-stripped 5d cumulative residual Z-score <= -2.0
   - MR_OU_S:       Avellaneda & Lee (2010) AR(1) OU residual S-score <= -1.5 (T_1/2 <= 12d)
   - MR_VIX_Cond:   Volatility-conditioned residual model (Nagel 2012)
   - MR_XS_K10:     Jegadeesh (1990) overlapping 10-day cross-sectional bottom-decile cohort
   - MR_OU_LS (US): Dollar-neutral Long/Short OU S-score sensitivity
2. Friction Break-Even Stress Test (0 to 30 bps one-way cost per trade) + RF cash accounting.
3. Q3 TCCM Momentum re-evaluated on the identical updated PIT universe (2016-2025 & 2016-2026).
4. Multi-Horizon Orthogonality (raw + market-excess correlation), 50/50 & Risk-Parity Blends,
   Regime Decomposition, and 4-Factor Carhart Regressions (IIMA India + Ken French US).
"""

from __future__ import annotations

import json
import os
import sys
from typing import Dict, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtest.factor_analytics_v3 import (
    analyze_monthly_regimes,
    compound_daily_to_monthly,
    compute_performance_metrics,
    get_default_one_way_cost,
    run_carhart_4factor_regression,
)
from backtest.mr_engine import (
    apply_friction_and_summarize,
    simulate_event_portfolio,
    simulate_staggered_cross_sectional,
)
from data.daily_cache import build_adjusted_ohlc, load_cache
from data.factor_loader import load_india_ff4, load_us_ff4
from data.pit_constituents_v3 import get_pit_constituents
from portfolio.ranking import calculate_composite_score
from signals.mean_reversion import (
    compute_pit_mask,
    compute_raw_price_zscore,
    compute_residual_zscore,
    compute_rolling_beta_and_residuals,
    estimate_ou_parameters,
)


def run_q3_tccm_on_pit_cache(
    market: str,
    ohlc: Dict[str, pd.DataFrame],
    bench_close_monthly: pd.Series,
    eval_start: str = "2016-01-01",
    eval_end: str = "2026-12-30",
    one_way_cost: float = 0.001,
) -> Tuple[pd.Series, pd.Series]:
    """Replicate Q3 TCCM monthly composite momentum strictly on the updated PIT cache."""
    m_close = ohlc["close"].resample("ME").last()
    m_vol = ohlc["volume"].resample("ME").sum()

    composite = calculate_composite_score(m_close, m_vol)
    weights = pd.DataFrame(0.0, index=m_close.index, columns=m_close.columns)

    for dt in composite.index:
        active = get_pit_constituents(market, dt)
        row = composite.loc[dt].dropna()
        avail = row.index.intersection(active)
        if len(avail) > 0:
            top10 = row.loc[avail].sort_values(ascending=False).head(10).index
            weights.loc[dt, top10] = 0.10

    held_w = weights.shift(1).fillna(0.0)
    m_ret = m_close.pct_change(fill_method=None).fillna(0.0)
    gross = (m_ret * held_w).sum(axis=1)
    turnover = weights.diff().abs().sum(axis=1).fillna(0.0) / 2.0
    net = gross - turnover * one_way_cost

    net.index = net.index.to_period("M")
    bench_ret = bench_close_monthly.pct_change(fill_method=None).dropna()
    bench_ret.index = bench_ret.index.to_period("M")

    start_p = pd.Period(eval_start[:7], freq="M")
    end_p = pd.Period(eval_end[:7], freq="M")
    common = net.index.intersection(bench_ret.index)
    common = common[(common >= start_p) & (common <= end_p)]
    return net.loc[common], bench_ret.loc[common]


def build_and_run_market(
    market: str,
    idx_sym: str,
    total_bench_sym: str,
    vix_sym: str,
    bench_ohlc: Dict[str, pd.DataFrame],
    eval_start: str = "2016-01-01",
    eval_end: str = "2026-12-30",
) -> Dict[str, object]:
    """Run all Q4 mean-reversion models and Q3 comparative analysis for one market."""
    print(f"\n{'=' * 78}\nRUNNING Q4 SUITE: {market.upper()} ({eval_start} to {eval_end})\n{'=' * 78}")
    mats = load_cache(market)
    cal = bench_ohlc["close"][idx_sym].dropna().index
    ohlc = build_adjusted_ohlc(mats, exchange_calendar=cal, clean_corp_actions=True)

    close = ohlc["close"]
    stock_rets = close.pct_change(fill_method=None)

    mkt_close = bench_ohlc["close"][idx_sym].reindex(cal)
    mkt_rets = mkt_close.pct_change(fill_method=None)
    bench_total_daily = bench_ohlc["close"][total_bench_sym].reindex(cal).pct_change(fill_method=None)
    vix_daily = bench_ohlc["close"][vix_sym].reindex(cal).ffill()

    ff_daily = load_india_ff4("daily") if market == "nifty" else load_us_ff4("daily")
    rf_daily = ff_daily["RF"]
    ann_rf = float(rf_daily.loc[eval_start:].mean() * 252.0)

    pit_mask = compute_pit_mask(market, close.index, close.columns, get_pit_constituents)
    _, residuals = compute_rolling_beta_and_residuals(stock_rets, mkt_rets, beta_window=60)

    raw_z20 = compute_raw_price_zscore(close, window=20)
    res_z5 = compute_residual_zscore(residuals, horizon_days=5, norm_window=60)
    s_score, halflife = estimate_ou_parameters(residuals, window=60)
    vix_pct = vix_daily.rolling(252, min_periods=126).rank(pct=True)

    specs = {
        "MR_Raw_Z": {
            "kind": "event",
            "entry": raw_z20 <= -2.0,
            "exit": raw_z20 >= 0.0,
            "prio": -raw_z20,
            "max_hold": 10,
            "cooldown": 2,
        },
        "MR_Res_Z5": {
            "kind": "event",
            "entry": res_z5 <= -2.0,
            "exit": res_z5 >= 0.0,
            "prio": -res_z5,
            "max_hold": 10,
            "cooldown": 2,
        },
        "MR_OU_S": {
            "kind": "event",
            "entry": (s_score <= -1.5) & (halflife <= 12.0),
            "exit": s_score >= -0.25,
            "prio": -s_score,
            "max_hold": 10,
            "cooldown": 2,
        },
        "MR_VIX_Cond": {
            "kind": "event",
            "entry": (
                ((res_z5 <= -1.75) & vix_pct.gt(0.33).to_numpy()[:, None])
                | (res_z5 <= -2.5)
            ),
            "exit": res_z5 >= 0.0,
            "prio": -res_z5,
            "max_hold": 10,
            "cooldown": 2,
        },
        "MR_XS_K10": {
            "kind": "staggered",
            "score": -res_z5,
            "top_pct": 0.10,
            "hold_days": 10,
        },
    }

    if market == "sp500":
        specs["MR_OU_LS"] = {
            "kind": "event",
            "entry": (s_score <= -1.5) & (halflife <= 12.0),
            "exit": s_score >= -0.25,
            "prio": -s_score,
            "short_entry": (s_score >= 1.5) & (halflife <= 12.0),
            "short_exit": s_score <= 0.25,
            "short_prio": s_score,
            "max_hold": 10,
            "cooldown": 2,
        }

    default_cost = get_default_one_way_cost(market)
    results_out: Dict[str, object] = {
        "market": market,
        "default_one_way_bps": round(default_cost * 1e4, 2),
        "ann_rf_sample": ann_rf,
        "models": {},
    }

    for mname, cfg in specs.items():
        if cfg["kind"] == "staggered":
            _, stats_df = simulate_staggered_cross_sectional(
                signal_score=cfg["score"],
                pit_mask=pit_mask,
                ohlc=ohlc,
                eval_start=eval_start,
                eval_end=eval_end,
                top_pct=cfg["top_pct"],
                hold_days=cfg["hold_days"],
            )
        else:
            _, stats_df = simulate_event_portfolio(
                entry_signal=cfg["entry"],
                exit_signal=cfg["exit"],
                priority_score=cfg["prio"],
                pit_mask=pit_mask,
                ohlc=ohlc,
                eval_start=eval_start,
                eval_end=eval_end,
                max_positions=10,
                max_hold_days=cfg["max_hold"],
                cooldown_days=cfg["cooldown"],
                short_entry_signal=cfg.get("short_entry"),
                short_exit_signal=cfg.get("short_exit"),
                short_priority_score=cfg.get("short_prio"),
            )

        cost_grid_df, net_daily, net_daily_rf_cash = apply_friction_and_summarize(
            stats_df, market=market, benchmark_daily=bench_total_daily, rf_daily=rf_daily
        )
        gross_m = compute_performance_metrics(stats_df["gross_ret_oo"], bench_total_daily, annual_rf=ann_rf)
        cc_m = compute_performance_metrics(stats_df["gross_ret_cc"], bench_total_daily, annual_rf=ann_rf)
        net_m = compute_performance_metrics(net_daily, bench_total_daily, annual_rf=ann_rf)
        net_rf_m = compute_performance_metrics(net_daily_rf_cash, bench_total_daily, annual_rf=ann_rf)

        net_monthly = compound_daily_to_monthly(net_daily)
        net_rf_monthly = compound_daily_to_monthly(net_daily_rf_cash)
        ff4_monthly = run_carhart_4factor_regression(net_rf_monthly, market=market, freq="monthly", hac_lags=3)
        ff4_daily = run_carhart_4factor_regression(net_daily_rf_cash, market=market, freq="daily", hac_lags=5)

        net_2016_25 = compute_performance_metrics(
            net_daily.loc["2016-01-01":"2025-12-31"],
            bench_total_daily.loc["2016-01-01":"2025-12-31"],
            annual_rf=ann_rf,
        )
        net_2026 = compute_performance_metrics(
            net_daily.loc["2026-01-01":"2026-12-30"],
            bench_total_daily.loc["2026-01-01":"2026-12-30"],
            annual_rf=ann_rf,
        )

        print(
            f"\n[{mname}] Exp={stats_df['gross_exposure'].mean():.1%}, "
            f"AnnTO={stats_df['turnover'].mean()*252:.1%}"
        )
        print(
            f"  Gross(CC): CAGR={cc_m['cagr']:.2%} | Gross(T+1 Open): CAGR={gross_m['cagr']:.2%}, "
            f"Net(0%-cash,{default_cost*1e4:.1f}bps): CAGR={net_m['cagr']:.2%}, ExSharpe={net_m['sharpe']:.2f}, MaxDD={net_m['max_drawdown']:.2%}"
        )
        print(
            f"  Net(RF-cash): CAGR={net_rf_m['cagr']:.2%}, ExSharpe={net_rf_m['sharpe']:.2f} | "
            f"Carhart 4F Alpha={ff4_monthly.get('alpha_annualized', 0):.2%}/yr (p={ff4_monthly.get('alpha_pvalue', 1):.3f}), "
            f"MKT={ff4_monthly.get('beta_mkt', 0):.2f}, MOM={ff4_monthly.get('beta_mom', 0):.2f}"
        )
        print(
            f"  Sub-periods (0%-cash Net): 2016-2025 CAGR={net_2016_25.get('cagr', 0):.2%}, ExSh={net_2016_25.get('sharpe', 0):.2f} | "
            f"2026 OOS CAGR={net_2026.get('cagr', 0):.2%}, ExSh={net_2026.get('sharpe', 0):.2f}"
        )

        results_out["models"][mname] = {
            "exposure": float(stats_df["gross_exposure"].mean()),
            "ann_turnover": float(stats_df["turnover"].mean() * 252.0),
            "gross_cc": cc_m,
            "gross_oo": gross_m,
            "net_0cash": net_m,
            "net_rf_cash": net_rf_m,
            "net_2016_25": net_2016_25,
            "net_2026_oos": net_2026,
            "ff4_monthly": ff4_monthly,
            "ff4_daily": ff4_daily,
            "cost_curve": cost_grid_df[["one_way_bps", "cagr", "sharpe", "total_return", "max_drawdown"]].to_dict("records"),
            "_monthly_series": net_monthly,
            "_monthly_rf_series": net_rf_monthly,
        }

    # 2. Q3 TCCM vs Q4 MRSA Comparative & Blends
    bench_m_close = bench_ohlc["close"][total_bench_sym].resample("ME").last().dropna()
    tccm_m, bench_m = run_q3_tccm_on_pit_cache(
        market, ohlc, bench_m_close, eval_start=eval_start, eval_end=eval_end, one_way_cost=default_cost
    )

    print(f"\n--- Q3 TCCM vs Q4 MRSA COMPARATIVE STUDY ({market.upper()}) ---")
    tccm_cum = (1.0 + tccm_m).cumprod()
    tccm_ann = float(tccm_cum.iloc[-1] ** (12.0 / len(tccm_m)) - 1.0)
    tccm_sh = float(((tccm_m.mean() * 12.0 - ann_rf) / (tccm_m.std() * np.sqrt(12.0))))
    tccm_dd = float(((tccm_cum - tccm_cum.cummax()) / tccm_cum.cummax()).min())
    tccm_ff4 = run_carhart_4factor_regression(tccm_m, market=market, freq="monthly", hac_lags=3)
    bench_cum = (1.0 + bench_m.loc[tccm_m.index]).cumprod()
    bench_ann = float(bench_cum.iloc[-1] ** (12.0 / len(tccm_m)) - 1.0)
    print(f"Benchmark ({total_bench_sym}): CAGR={bench_ann:.2%}, Total={bench_cum.iloc[-1]-1:.2%}")
    print(f"Q3 TCCM (PIT Updated): CAGR={tccm_ann:.2%}, ExSharpe={tccm_sh:.2f}, MaxDD={tccm_dd:.2%}, 4F Alpha={tccm_ff4.get('alpha_annualized', 0):.2%}/yr (p={tccm_ff4.get('alpha_pvalue', 1):.3f})")

    comp_summary = {}
    for mr_name in ("MR_Raw_Z", "MR_Res_Z5", "MR_OU_S", "MR_VIX_Cond", "MR_XS_K10"):
        mr_m = results_out["models"][mr_name]["_monthly_rf_series"]
        common = tccm_m.index.intersection(mr_m.index).intersection(bench_m.index)
        t_al = tccm_m.loc[common]
        m_al = mr_m.loc[common]
        b_al = bench_m.loc[common]

        corr_raw = float(t_al.corr(m_al))
        # Excess-over-benchmark correlation strips out shared equity beta
        corr_excess = float((t_al - b_al).corr(m_al - b_al))

        blend50 = 0.5 * t_al + 0.5 * m_al
        vol_t = t_al.rolling(12, min_periods=6).std().shift(1)
        vol_m = m_al.rolling(12, min_periods=6).std().shift(1)
        inv_t = 1.0 / vol_t.replace(0.0, np.nan)
        inv_m = 1.0 / vol_m.replace(0.0, np.nan)
        w_t = (inv_t / (inv_t + inv_m)).fillna(0.5)
        blend_rp = w_t * t_al + (1.0 - w_t) * m_al

        def _m_stats(s: pd.Series) -> Dict[str, float]:
            cum = (1.0 + s).cumprod()
            cagr = float(cum.iloc[-1] ** (12.0 / len(s)) - 1.0)
            sh = float((s.mean() * 12.0 - ann_rf) / (s.std() * np.sqrt(12.0))) if s.std() > 0 else 0.0
            dd = float(((cum - cum.cummax()) / cum.cummax()).min())
            cal = float(cagr / abs(dd)) if dd < 0 else 0.0
            return {"total_return": float(cum.iloc[-1] - 1.0), "cagr": cagr, "ex_sharpe": sh, "max_drawdown": dd, "calmar": cal}

        st_mr = _m_stats(m_al)
        st_b50 = _m_stats(blend50)
        st_brp = _m_stats(blend_rp)
        reg_mr = analyze_monthly_regimes(m_al, b_al)
        reg_tccm = analyze_monthly_regimes(t_al, b_al)
        reg_b50 = analyze_monthly_regimes(blend50, b_al)

        print(
            f"  vs {mr_name:<12}: Corr(raw)={corr_raw:+.3f}, Corr(exBench)={corr_excess:+.3f} | "
            f"50/50 Blend (RF-cash): CAGR={st_b50['cagr']:.2%}, ExSharpe={st_b50['ex_sharpe']:.2f}, MaxDD={st_b50['max_drawdown']:.2%}, Calmar={st_b50['calmar']:.2f}"
        )
        comp_summary[mr_name] = {
            "corr_raw": corr_raw,
            "corr_excess_bench": corr_excess,
            "mr_monthly_rf_stats": st_mr,
            "blend_50_50_stats": st_b50,
            "blend_rp_stats": st_brp,
            "regimes_mr": reg_mr,
            "regimes_tccm": reg_tccm,
            "regimes_blend50": reg_b50,
        }

    results_out["benchmark_monthly_cagr"] = bench_ann
    results_out["tccm_monthly"] = {
        "cagr": tccm_ann,
        "ex_sharpe": tccm_sh,
        "max_drawdown": tccm_dd,
        "ff4": tccm_ff4,
    }
    results_out["comparative"] = comp_summary

    for m in results_out["models"].values():
        m.pop("_monthly_series", None)
        m.pop("_monthly_rf_series", None)
    return results_out


def main() -> None:
    bench_ohlc = build_adjusted_ohlc(load_cache("benchmarks"), clean_corp_actions=False)
    all_res = {
        "nifty": build_and_run_market("nifty", "^NSEI", "NIFTYBEES.NS", "^INDIAVIX", bench_ohlc),
        "sp500": build_and_run_market("sp500", "^GSPC", "SPY", "^VIX", bench_ohlc),
    }
    out_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "q4_results.json")
    with open(out_path, "w") as f:
        json.dump(all_res, f, indent=2, default=str)
    print(f"\nSaved structured Q4 empirical results to {out_path}")


if __name__ == "__main__":
    main()
