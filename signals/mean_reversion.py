"""Short-horizon mean-reversion, residual decomposition, and liquidity signals
for Shivalik Capital V3 (Q4).

Implements three distinct econometric specifications:
1. Raw price rolling Z-score (baseline from Q3 Section 6).
2. Market-stripped idiosyncratic residual returns, rolling residual Z-score,
   and Ornstein-Uhlenbeck (AR(1)) mean-reversion half-life & S-score
   (following Avellaneda & Lee, 2010).
3. Abnormal volume / turnover shock ratio (testing Campbell, Grossman & Wang,
   1993 vs. Medhat & Schmeling, 2022).
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import pandas as pd


def compute_pit_mask(
    market: str,
    dates: pd.DatetimeIndex,
    columns: pd.Index,
    get_pit_constituents_fn,
) -> pd.DataFrame:
    """Build a boolean `(dates x tickers)` matrix of point-in-time index membership."""
    mask = pd.DataFrame(False, index=dates, columns=columns)
    col_set = set(columns)

    # Re-evaluate membership whenever month changes or on daily snapshots for US
    # Calling by unique calendar date mapped via forward-fill on snapshot dates is fast
    prev_key = None
    active_cols: list[str] = []
    for dt in dates:
        key = dt.strftime("%Y-%m-%d") if market.lower() in ("sp500", "us") else dt.strftime("%Y-%m")
        if key != prev_key:
            constituents = get_pit_constituents_fn(market, dt)
            active_cols = [c for c in constituents if c in col_set]
            prev_key = key
        if active_cols:
            mask.loc[dt, active_cols] = True
    return mask


def compute_rolling_beta_and_residuals(
    stock_returns: pd.DataFrame,
    market_returns: pd.Series,
    beta_window: int = 60,
    min_periods: int = 40,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Compute rolling market beta and daily idiosyncratic residual returns.

    Beta estimated at close `t` uses returns over `[t - beta_window + 1, t]`.
    Residual return on day `t` is `r_{i,t} - beta_{i,t-1} * r_{m,t}` so beta
    estimation strictly precedes the day's return (no contemporaneous leakage).
    """
    aligned_mkt = market_returns.reindex(stock_returns.index).astype(float)
    mkt_var = aligned_mkt.rolling(window=beta_window, min_periods=min_periods).var()
    cov = stock_returns.rolling(window=beta_window, min_periods=min_periods).cov(aligned_mkt)

    raw_beta = cov.div(mkt_var.replace(0.0, np.nan), axis=0)
    # Clip extreme beta estimation noise in short windows, then lag by 1 day
    beta_lagged = raw_beta.clip(lower=-0.5, upper=3.5).shift(1)
    market_component = beta_lagged.mul(aligned_mkt, axis=0)
    residuals = stock_returns - market_component
    return beta_lagged, residuals


def compute_raw_price_zscore(
    close_prices: pd.DataFrame,
    window: int = 20,
) -> pd.DataFrame:
    """Compute rolling n-day raw price Z-score: (P - mean) / std."""
    mu = close_prices.rolling(window=window, min_periods=window).mean()
    sd = close_prices.rolling(window=window, min_periods=window).std()
    return (close_prices - mu) / sd.replace(0.0, np.nan)


def compute_residual_zscore(
    residuals: pd.DataFrame,
    horizon_days: int = 5,
    norm_window: int = 60,
) -> pd.DataFrame:
    """Compute standardized cumulative k-day idiosyncratic shock relative to its
    own trailing volatility over `norm_window` days.
    """
    cum_res = residuals.rolling(window=horizon_days, min_periods=horizon_days).sum()
    res_std = residuals.rolling(window=norm_window, min_periods=40).std()
    denom = res_std * np.sqrt(float(horizon_days))
    return cum_res / denom.replace(0.0, np.nan)


def estimate_ou_parameters(
    residuals: pd.DataFrame,
    window: int = 60,
    min_periods: int = 45,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Estimate Ornstein-Uhlenbeck S-score and implied half-life (days) via rolling AR(1).

    Vectorized per ticker using NumPy sliding windows over `window`-day slices of
    daily residuals: builds cumulative centered residual process X_tau, fits
    X_{tau+1} = a + b * X_tau + eps, and returns S-score and half-life = -ln(2)/ln(b).
    """
    from numpy.lib.stride_tricks import sliding_window_view

    dates = residuals.index
    tickers = residuals.columns
    arr = residuals.to_numpy(dtype=np.float64)
    n_rows, n_cols = arr.shape

    s_score_arr = np.full((n_rows, n_cols), np.nan, dtype=np.float64)
    halflife_arr = np.full((n_rows, n_cols), np.nan, dtype=np.float64)

    if n_rows < window + 1:
        return (
            pd.DataFrame(s_score_arr, index=dates, columns=tickers),
            pd.DataFrame(halflife_arr, index=dates, columns=tickers),
        )

    for col in range(n_cols):
        series = arr[:, col]
        if np.count_nonzero(~np.isnan(series)) < min_periods:
            continue

        # Shape: (n_rows - window + 1, window), ending at row `window - 1 .. n_rows - 1`
        wins = sliding_window_view(series, window)
        nan_counts = np.isnan(wins).sum(axis=1)
        valid_win = nan_counts <= (window - min_periods)
        if not np.any(valid_win):
            continue

        w_sub = wins[valid_win]
        w_means = np.nanmean(w_sub, axis=1, keepdims=True)
        centered = np.where(np.isnan(w_sub), 0.0, w_sub - w_means)
        x = np.cumsum(centered, axis=1)

        x_lag = x[:, :-1]
        x_lead = x[:, 1:]
        x_lag_m = x_lag.mean(axis=1, keepdims=True)
        x_lead_m = x_lead.mean(axis=1, keepdims=True)
        dx_lag = x_lag - x_lag_m
        dx_lead = x_lead - x_lead_m

        var_x = np.mean(dx_lag * dx_lag, axis=1)
        cov_xy = np.mean(dx_lag * dx_lead, axis=1)

        with np.errstate(divide="ignore", invalid="ignore"):
            b = cov_xy / np.where(var_x > 1e-12, var_x, np.nan)
        good_b = (b > 0.01) & (b < 0.98)

        a = x_lead_m[:, 0] - b * x_lag_m[:, 0]
        resid_ar = x_lead - (a[:, None] + b[:, None] * x_lag)
        sigma_eps2 = np.var(resid_ar, axis=1, ddof=2)

        with np.errstate(divide="ignore", invalid="ignore"):
            sigma_eq = np.sqrt(np.maximum(sigma_eps2 / np.maximum(1.0 - b * b, 1e-12), 1e-12))
            mu_eq = a / (1.0 - b)
            hl = np.where(good_b, -np.log(2.0) / np.log(b), np.nan)
            s_sc = np.where(good_b, (x[:, -1] - mu_eq) / sigma_eq, np.nan)

        row_indices = np.where(valid_win)[0] + (window - 1)
        halflife_arr[row_indices, col] = hl
        s_score_arr[row_indices, col] = s_sc

    s_df = pd.DataFrame(s_score_arr, index=dates, columns=tickers)
    hl_df = pd.DataFrame(halflife_arr, index=dates, columns=tickers)
    return s_df, hl_df


def compute_abnormal_volume(
    volume: pd.DataFrame,
    short_window: int = 1,
    baseline_window: int = 20,
) -> pd.DataFrame:
    """Compute volume shock ratio: recent short_window avg volume / trailing baseline."""
    recent = (
        volume if short_window == 1
        else volume.rolling(window=short_window, min_periods=short_window).mean()
    )
    # Exclude the short window from baseline so spike isn't diluted by itself
    baseline = volume.shift(short_window).rolling(
        window=baseline_window, min_periods=max(10, baseline_window // 2)
    ).mean()
    return recent / baseline.replace(0.0, np.nan)
