"""Empirical microstructure and hypothesis testing suite for Shivalik Capital V3 (Q4).

Tests competing academic hypotheses using strictly point-in-time (PIT) universes
and Newey-West (HAC) standard errors to account for overlapping holding periods:
  H1 (Horizon & Bid-Ask/Overnight Gap): Short-horizon reversal strength across
     k in {1, 5, 21}-day formation and h in {1, 5, 10, 21}-day holding windows,
     comparing Close-to-Close vs. Tradeable T+1-Open execution.
  H2 (CGW 1993 vs. Medhat & Schmeling 2022): Volume-conditioned sorting on
     market-stripped idiosyncratic returns (Low-Volume vs. High-Volume Losers/Winners).
  H3 (Nagel 2012): Conditioning reversal spreads on ex-ante volatility states
     (India VIX for NSE; CBOE VIX for S&P 500).
  H4 (Avellaneda & Lee 2010): Distribution of empirical Ornstein-Uhlenbeck
     residual half-lives across both markets.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import statsmodels.api as sm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.daily_cache import build_adjusted_ohlc, load_cache
from data.pit_constituents_v3 import get_pit_constituents
from signals.mean_reversion import (
    compute_abnormal_volume,
    compute_pit_mask,
    compute_rolling_beta_and_residuals,
    estimate_ou_parameters,
)


def newey_west_mean_test(series: pd.Series, maxlags: int) -> Tuple[float, float, float, int]:
    """Compute sample mean, Newey-West HAC t-stat, and two-sided p-value."""
    clean = series.dropna().to_numpy(dtype=np.float64)
    n = len(clean)
    if n < max(20, maxlags + 5):
        return np.nan, np.nan, np.nan, n
    x = np.ones((n, 1))
    model = sm.OLS(clean, x).fit(cov_type="HAC", cov_kwds={"maxlags": max(1, maxlags)})
    return float(model.params[0]), float(model.tvalues[0]), float(model.pvalues[0]), n


def compute_forward_returns(
    ohlc: Dict[str, pd.DataFrame],
    horizon: int,
    execution: str = "next_open",
) -> pd.DataFrame:
    """Compute h-day forward return known after decision at close `t`.

    - `close_to_close`: (Close_{t+h} / Close_t) - 1   [includes overnight gap t -> t+1]
    - `next_open`:      (Close_{t+h} / Open_{t+1}) - 1 [strictly tradeable at T+1 Open]
    """
    close = ohlc["close"]
    if execution == "close_to_close":
        return close.shift(-horizon) / close - 1.0
    if execution == "next_open":
        open_t1 = ohlc["open"].shift(-1)
        return close.shift(-horizon) / open_t1 - 1.0
    raise ValueError(f"Unknown execution mode: {execution}")


def test_horizon_and_execution_gap(
    market: str,
    residuals: pd.DataFrame,
    ohlc: Dict[str, pd.DataFrame],
    pit_mask: pd.DataFrame,
    eval_start: str = "2016-01-01",
    eval_end: str = "2026-12-15",
) -> pd.DataFrame:
    """Compare raw vs. residual reversal across formation k and holding h, Close vs T+1 Open."""
    close = ohlc["close"]
    raw_ret = close.pct_change()
    rows = []

    for sig_name, daily_src in [("Raw Return", raw_ret), ("Market Residual", residuals)]:
        for k in (1, 5, 21):
            cum_sig = daily_src.rolling(k, min_periods=k).sum()
            sig_masked = cum_sig.where(pit_mask).loc[eval_start:eval_end]

            for h in (1, 5, 10, 21):
                for exec_mode in ("close_to_close", "next_open"):
                    fwd = compute_forward_returns(ohlc, horizon=h, execution=exec_mode)
                    fwd_masked = fwd.where(pit_mask).reindex(sig_masked.index)

                    # Bottom decile (Losers) minus Top decile (Winners)
                    # Vectorized quantile rank across cross-section per day
                    pct_rank = sig_masked.rank(axis=1, pct=True)
                    losers = fwd_masked.where(pct_rank <= 0.15).mean(axis=1)
                    winners = fwd_masked.where(pct_rank >= 0.85).mean(axis=1)
                    spread = losers - winners

                    mean_l, t_l, p_l, n_l = newey_west_mean_test(losers, maxlags=h)
                    mean_s, t_s, p_s, n_s = newey_west_mean_test(spread, maxlags=h)

                    rows.append({
                        "market": market,
                        "signal": sig_name,
                        "formation_k": k,
                        "hold_h": h,
                        "exec": exec_mode,
                        "losers_bps": mean_l * 1e4,
                        "losers_t": t_l,
                        "lmw_bps": mean_s * 1e4,
                        "lmw_t": t_s,
                        "lmw_p": p_s,
                        "n_days": n_s,
                    })

    return pd.DataFrame(rows)


def test_volume_conditioning(
    market: str,
    residuals: pd.DataFrame,
    ohlc: Dict[str, pd.DataFrame],
    pit_mask: pd.DataFrame,
    eval_start: str = "2016-01-01",
    eval_end: str = "2026-12-15",
) -> pd.DataFrame:
    """Double-sort Losers/Winners by Low vs. High abnormal volume (CGW vs Medhat-Schmeling)."""
    rows = []
    volume = ohlc["volume"]

    for k, h in [(1, 1), (1, 5), (5, 5), (5, 10), (21, 21)]:
        cum_res = residuals.rolling(k, min_periods=k).sum().where(pit_mask).loc[eval_start:eval_end]
        abn_vol = compute_abnormal_volume(volume, short_window=k, baseline_window=40).where(pit_mask).loc[eval_start:eval_end]

        for exec_mode in ("close_to_close", "next_open"):
            fwd = compute_forward_returns(ohlc, horizon=h, execution=exec_mode).where(pit_mask).reindex(cum_res.index)

            ret_pct = cum_res.rank(axis=1, pct=True)
            vol_pct = abn_vol.rank(axis=1, pct=True)

            # 2x3 or 3x2 sort: Losers (bottom 20%) & Winners (top 20%) x Low/Mid/High Vol
            low_vol_loser = fwd.where((ret_pct <= 0.20) & (vol_pct <= 0.33)).mean(axis=1)
            high_vol_loser = fwd.where((ret_pct <= 0.20) & (vol_pct >= 0.67)).mean(axis=1)

            low_vol_win = fwd.where((ret_pct >= 0.80) & (vol_pct <= 0.33)).mean(axis=1)
            high_vol_win = fwd.where((ret_pct >= 0.80) & (vol_pct >= 0.67)).mean(axis=1)

            lmw_low_vol = low_vol_loser - low_vol_win
            lmw_high_vol = high_vol_loser - high_vol_win
            cgw_diff = high_vol_loser - low_vol_loser  # + supports CGW for long-only; - supports Medhat-Schmeling
            spread_diff = lmw_high_vol - lmw_low_vol

            for label, s in [
                ("LowVol_Loser", low_vol_loser),
                ("HighVol_Loser", high_vol_loser),
                ("HiMinusLoVol_Loser", cgw_diff),
                ("LMW_LowVol", lmw_low_vol),
                ("LMW_HighVol", lmw_high_vol),
                ("LMW_HiMinusLoVol", spread_diff),
            ]:
                mu, tval, pval, n = newey_west_mean_test(s, maxlags=h)
                rows.append({
                    "market": market,
                    "k": k,
                    "h": h,
                    "exec": exec_mode,
                    "bucket": label,
                    "mean_bps": mu * 1e4,
                    "t_nw": tval,
                    "p_nw": pval,
                    "n_days": n,
                })

    return pd.DataFrame(rows)


def test_vix_regime_conditioning(
    market: str,
    residuals: pd.DataFrame,
    ohlc: Dict[str, pd.DataFrame],
    pit_mask: pd.DataFrame,
    vix_series: pd.Series,
    eval_start: str = "2016-01-01",
    eval_end: str = "2026-12-15",
) -> pd.DataFrame:
    """Test Nagel (2012): do reversal payoffs expand in high-VIX regimes?"""
    rows = []
    vix = vix_series.reindex(residuals.index).ffill()
    # Ex-ante rolling 252-day percentile of VIX (no future leakage)
    vix_pct = vix.rolling(252, min_periods=126).rank(pct=True)

    for k, h in [(1, 5), (5, 5), (5, 10), (21, 21)]:
        cum_res = residuals.rolling(k, min_periods=k).sum().where(pit_mask).loc[eval_start:eval_end]
        fwd = compute_forward_returns(ohlc, horizon=h, execution="next_open").where(pit_mask).reindex(cum_res.index)

        ret_pct = cum_res.rank(axis=1, pct=True)
        losers = fwd.where(ret_pct <= 0.15).mean(axis=1)
        winners = fwd.where(ret_pct >= 0.85).mean(axis=1)
        lmw = losers - winners

        vp = vix_pct.reindex(cum_res.index)
        for reg_name, mask in [
            ("Low VIX (<33%)", vp < 0.33),
            ("Mid VIX (33-67%)", (vp >= 0.33) & (vp <= 0.67)),
            ("High VIX (>67%)", vp > 0.67),
        ]:
            mu_l, t_l, _, n_l = newey_west_mean_test(losers[mask], maxlags=h)
            mu_s, t_s, p_s, n_s = newey_west_mean_test(lmw[mask], maxlags=h)
            rows.append({
                "market": market,
                "k": k,
                "h": h,
                "regime": reg_name,
                "losers_bps": mu_l * 1e4,
                "losers_t": t_l,
                "lmw_bps": mu_s * 1e4,
                "lmw_t": t_s,
                "lmw_p": p_s,
                "n_days": n_s,
            })
    return pd.DataFrame(rows)


def run_all_diagnostics() -> None:
    bench = build_adjusted_ohlc(load_cache("benchmarks"))

    configs = [
        ("nifty", "^NSEI", "^INDIAVIX"),
        ("sp500", "^GSPC", "^VIX"),
    ]

    for mkt, idx_sym, vix_sym in configs:
        print("\n" + "=" * 80)
        print(f"EMPIRICAL MICROSTRUCTURE DIAGNOSTICS: {mkt.upper()} (2016-2026)")
        print("=" * 80)

        mats = load_cache(mkt)
        cal = bench["close"][idx_sym].dropna().index
        ohlc = build_adjusted_ohlc(mats, exchange_calendar=cal, clean_corp_actions=True)
        close = ohlc["close"]
        stock_rets = close.pct_change(fill_method=None)
        mkt_rets = bench["close"][idx_sym].dropna().pct_change(fill_method=None)
        vix = bench["close"][vix_sym]

        print("Building point-in-time constituent mask...")
        pit_mask = compute_pit_mask(mkt, close.index, close.columns, get_pit_constituents)

        print("Estimating rolling 60d betas & residual returns...")
        _, residuals = compute_rolling_beta_and_residuals(stock_rets, mkt_rets, beta_window=60)

        print("\n--- H1: Formation/Holding Horizon & Overnight Gap (Close vs T+1 Open) ---")
        h1_df = test_horizon_and_execution_gap(mkt, residuals, ohlc, pit_mask)
        sub_h1 = h1_df[h1_df["signal"] == "Market Residual"]
        print(sub_h1.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

        print("\n--- H2: CGW (1993) vs Medhat-Schmeling (2022) Volume Conditioning (T+1 Open) ---")
        h2_df = test_volume_conditioning(mkt, residuals, ohlc, pit_mask)
        sub_h2 = h2_df[h2_df["exec"] == "next_open"]
        print(sub_h2.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

        print("\n--- H3: Nagel (2012) VIX Regime Conditioning (T+1 Open) ---")
        h3_df = test_vix_regime_conditioning(mkt, residuals, ohlc, pit_mask, vix)
        print(h3_df.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

        print("\n--- H4: Ornstein-Uhlenbeck Residual Half-Life Summary ---")
        s_df, hl_df = estimate_ou_parameters(residuals, window=60)
        hl_pit = hl_df.where(pit_mask).loc["2016-01-01":"2026-12-15"]
        vals = hl_pit.to_numpy().ravel()
        vals = vals[~np.isnan(vals)]
        valid_ratio = len(vals) / pit_mask.loc["2016-01-01":"2026-12-15"].sum().sum()
        print(f"Mean-reverting stock-days (0.01 < b < 0.98): {valid_ratio:.2%}")
        print(
            f"Half-Life (days): mean={np.mean(vals):.2f}, median={np.median(vals):.2f}, "
            f"25th={np.percentile(vals, 25):.2f}, 75th={np.percentile(vals, 75):.2f}"
        )


if __name__ == "__main__":
    run_all_diagnostics()
