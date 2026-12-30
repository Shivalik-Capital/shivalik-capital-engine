"""Daily $T+1$ Open portfolio backtesting engine for Shivalik Capital V3 (Q4).

Simulates rule-based short-horizon mean-reversion strategies with:
- Strict point-in-time (PIT) index membership masking (no survivorship bias)
- Strict $T+1$ Open execution (signals computed at Close `t` trade at Open `t+1`)
- Fixed slot allocation (`max_positions` slots at `1/max_positions` weight each)
- Configurable holding-period limits (`max_hold`), mean-reversion exits, and
  re-entry cooldowns to curb whipsaw turnover
- Comprehensive transaction friction curves (`0` to `30` bps per side)
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from backtest.factor_analytics_v3 import (
    compute_performance_metrics,
    get_default_one_way_cost,
)


def simulate_event_portfolio(
    entry_signal: pd.DataFrame,
    exit_signal: pd.DataFrame,
    priority_score: pd.DataFrame,
    pit_mask: pd.DataFrame,
    ohlc: Dict[str, pd.DataFrame],
    eval_start: str = "2016-01-01",
    eval_end: str = "2026-12-30",
    max_positions: int = 10,
    max_hold_days: int = 10,
    cooldown_days: int = 2,
    short_entry_signal: Optional[pd.DataFrame] = None,
    short_exit_signal: Optional[pd.DataFrame] = None,
    short_priority_score: Optional[pd.DataFrame] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Run stateful daily slot simulation over `[eval_start, eval_end]`.

    At close of trading day `t`:
      1. Existing positions are checked for exit (`exit_signal` True, `hold >= max_hold_days`,
         or ticker leaves PIT universe / price missing).
      2. Open slots are filled by eligible PIT candidates (`entry_signal` True, not
         currently held, not in cooldown), ranked by `priority_score` descending.
      3. Target weights `w[t]` are executed at Open `t+1` and held to Open `t+2`.

    Returns:
      - `weights`: DataFrame `(eval_dates x tickers)` of target weights set at Close `t`.
      - `trade_stats`: DataFrame with daily `gross_ret_oo`, `gross_ret_cc`, `turnover`,
        `n_longs`, `n_shorts`, `exposure`.
    """
    dates_all = ohlc["close"].index
    start_pos = max(0, dates_all.searchsorted(pd.Timestamp(eval_start)))
    end_pos = min(len(dates_all) - 2, dates_all.searchsorted(pd.Timestamp(eval_end), side="right"))
    eval_dates = dates_all[start_pos:end_pos]
    tickers = list(ohlc["close"].columns)
    n_t = len(eval_dates)
    n_s = len(tickers)

    entry_arr = entry_signal.reindex(index=eval_dates, columns=tickers).fillna(False).to_numpy(dtype=bool)
    exit_arr = exit_signal.reindex(index=eval_dates, columns=tickers).fillna(False).to_numpy(dtype=bool)
    prio_arr = priority_score.reindex(index=eval_dates, columns=tickers).fillna(-np.inf).to_numpy(dtype=np.float64)
    pit_arr = pit_mask.reindex(index=eval_dates, columns=tickers).fillna(False).to_numpy(dtype=bool)

    do_ls = short_entry_signal is not None
    if do_ls:
        s_entry_arr = short_entry_signal.reindex(index=eval_dates, columns=tickers).fillna(False).to_numpy(dtype=bool)
        s_exit_arr = short_exit_signal.reindex(index=eval_dates, columns=tickers).fillna(False).to_numpy(dtype=bool)
        s_prio_arr = short_priority_score.reindex(index=eval_dates, columns=tickers).fillna(-np.inf).to_numpy(dtype=np.float64)

    open_df = ohlc["open"]
    close_df = ohlc["close"]

    # Open_{t+2} / Open_{t+1} - 1 aligned to decision date `t` (representing return on t+1 Open -> t+2 Open)
    ret_oo_df = (open_df.shift(-2) / open_df.shift(-1) - 1.0).reindex(index=eval_dates, columns=tickers).fillna(0.0)
    # Theoretical Close_{t+1} / Close_t - 1 for overnight-gap comparison
    ret_cc_df = (close_df.shift(-1) / close_df - 1.0).reindex(index=eval_dates, columns=tickers).fillna(0.0)
    # Tradability check: Open_{t+1} and Open_{t+2} must both be valid positive prices
    valid_exec_arr = (
        open_df.shift(-1).reindex(index=eval_dates, columns=tickers).gt(0.0)
        & open_df.shift(-2).reindex(index=eval_dates, columns=tickers).gt(0.0)
    ).to_numpy(dtype=bool)

    ret_oo_arr = ret_oo_df.to_numpy(dtype=np.float64)
    ret_cc_arr = ret_cc_df.to_numpy(dtype=np.float64)

    weights_arr = np.zeros((n_t, n_s), dtype=np.float64)
    slot_w = 1.0 / float(max_positions)

    # Stateful trackers
    pos_side = np.zeros(n_s, dtype=np.int8)      # +1 long, -1 short, 0 flat
    hold_days = np.zeros(n_s, dtype=np.int32)
    cooldown = np.zeros(n_s, dtype=np.int32)

    for row in range(n_t):
        # Decrement cooldowns
        cooldown = np.maximum(0, cooldown - 1)

        # 1. Check exits on currently held positions
        just_exited = np.zeros(n_s, dtype=bool)
        held_idx = np.where(pos_side != 0)[0]
        for j in held_idx:
            hold_days[j] += 1
            should_exit = (
                (not pit_arr[row, j])
                or (not valid_exec_arr[row, j])
                or (hold_days[j] >= max_hold_days)
                or (pos_side[j] == 1 and exit_arr[row, j])
                or (do_ls and pos_side[j] == -1 and s_exit_arr[row, j])
            )
            if should_exit:
                pos_side[j] = 0
                hold_days[j] = 0
                cooldown[j] = cooldown_days
                just_exited[j] = True

        # 2. Fill open long slots
        n_longs = int((pos_side == 1).sum())
        free_longs = max_positions - n_longs
        if free_longs > 0:
            cand = np.where(
                (pos_side == 0)
                & (~just_exited)
                & (cooldown == 0)
                & pit_arr[row]
                & valid_exec_arr[row]
                & entry_arr[row]
                & np.isfinite(prio_arr[row])
            )[0]
            if len(cand) > 0:
                order = cand[np.argsort(-prio_arr[row, cand])]
                for j in order[:free_longs]:
                    pos_side[j] = 1
                    hold_days[j] = 0

        # 3. Fill open short slots if long/short
        if do_ls:
            n_shorts = int((pos_side == -1).sum())
            free_shorts = max_positions - n_shorts
            if free_shorts > 0:
                cand_s = np.where(
                    (pos_side == 0)
                    & (~just_exited)
                    & (cooldown == 0)
                    & pit_arr[row]
                    & valid_exec_arr[row]
                    & s_entry_arr[row]
                    & np.isfinite(s_prio_arr[row])
                )[0]
                if len(cand_s) > 0:
                    order_s = cand_s[np.argsort(-s_prio_arr[row, cand_s])]
                    for j in order_s[:free_shorts]:
                        pos_side[j] = -1
                        hold_days[j] = 0

        if do_ls:
            # Allocate 50% gross long, 50% gross short (100% gross, 0% net target)
            weights_arr[row] = pos_side.astype(np.float64) * (slot_w * 0.5)
        else:
            weights_arr[row] = pos_side.astype(np.float64) * slot_w

    weights_df = pd.DataFrame(weights_arr, index=eval_dates, columns=tickers)

    # Gross returns
    gross_oo = np.sum(weights_arr * ret_oo_arr, axis=1)
    gross_cc = np.sum(weights_arr * ret_cc_arr, axis=1)

    # One-way daily turnover: sum(|w_t - w_{t-1}|) / 2
    prev_w = np.vstack([np.zeros((1, n_s)), weights_arr[:-1]])
    turnover = np.sum(np.abs(weights_arr - prev_w), axis=1) * 0.5

    # Index outputs by execution date (t+1) so monthly alignment is exact
    exec_dates = dates_all[start_pos + 1 : end_pos + 1]
    stats_df = pd.DataFrame(
        {
            "gross_ret_oo": gross_oo,
            "gross_ret_cc": gross_cc,
            "turnover": turnover,
            "n_longs": np.sum(weights_arr > 0, axis=1),
            "n_shorts": np.sum(weights_arr < 0, axis=1),
            "gross_exposure": np.sum(np.abs(weights_arr), axis=1),
        },
        index=exec_dates,
    )
    return weights_df, stats_df


def simulate_staggered_cross_sectional(
    signal_score: pd.DataFrame,
    pit_mask: pd.DataFrame,
    ohlc: Dict[str, pd.DataFrame],
    eval_start: str = "2016-01-01",
    eval_end: str = "2026-12-30",
    top_pct: float = 0.10,
    hold_days: int = 10,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Simulate Jegadeesh (1990) overlapping K-day staggered cross-sectional portfolio.

    On each trading day `t`, forms an equal-weight sleeve of the top `top_pct`
    active PIT securities ranked descending by `signal_score` (e.g. `-res_z5`),
    executes at Open `t+1`, and holds that sleeve for `hold_days` sessions.
    Total portfolio weight is the equal-weight average across the `hold_days`
    concurrent overlapping cohorts (100% gross exposure regardless of N=50 vs 500).
    """
    dates_all = ohlc["close"].index
    start_pos = max(0, dates_all.searchsorted(pd.Timestamp(eval_start)))
    end_pos = min(len(dates_all) - 2, dates_all.searchsorted(pd.Timestamp(eval_end), side="right"))
    eval_dates = dates_all[start_pos:end_pos]
    tickers = list(ohlc["close"].columns)
    n_t = len(eval_dates)
    n_s = len(tickers)

    sig_arr = signal_score.reindex(index=eval_dates, columns=tickers).to_numpy(dtype=np.float64)
    pit_arr = pit_mask.reindex(index=eval_dates, columns=tickers).fillna(False).to_numpy(dtype=bool)
    open_df = ohlc["open"]
    close_df = ohlc["close"]

    ret_oo_arr = (open_df.shift(-2) / open_df.shift(-1) - 1.0).reindex(index=eval_dates, columns=tickers).fillna(0.0).to_numpy(dtype=np.float64)
    ret_cc_arr = (close_df.shift(-1) / close_df - 1.0).reindex(index=eval_dates, columns=tickers).fillna(0.0).to_numpy(dtype=np.float64)
    valid_exec_arr = (
        open_df.shift(-1).reindex(index=eval_dates, columns=tickers).gt(0.0)
        & open_df.shift(-2).reindex(index=eval_dates, columns=tickers).gt(0.0)
    ).to_numpy(dtype=bool)

    cohort_w = np.zeros((n_t, n_s), dtype=np.float64)
    for row in range(n_t):
        elig = np.where(pit_arr[row] & valid_exec_arr[row] & np.isfinite(sig_arr[row]))[0]
        if len(elig) == 0:
            continue
        k = max(1, int(np.round(len(elig) * top_pct)))
        chosen = elig[np.argsort(-sig_arr[row, elig])[:k]]
        cohort_w[row, chosen] = 1.0 / float(k)

    # Average across trailing `hold_days` cohorts
    weights_arr = np.zeros((n_t, n_s), dtype=np.float64)
    for row in range(n_t):
        lo = max(0, row - hold_days + 1)
        active_cohorts = cohort_w[lo : row + 1]
        # Only normalize over cohorts with valid positions so ramp-up stays <=100%
        weights_arr[row] = active_cohorts.mean(axis=0)

    weights_df = pd.DataFrame(weights_arr, index=eval_dates, columns=tickers)
    gross_oo = np.sum(weights_arr * ret_oo_arr, axis=1)
    gross_cc = np.sum(weights_arr * ret_cc_arr, axis=1)

    prev_w = np.vstack([np.zeros((1, n_s)), weights_arr[:-1]])
    turnover = np.sum(np.abs(weights_arr - prev_w), axis=1) * 0.5

    exec_dates = dates_all[start_pos + 1 : end_pos + 1]
    stats_df = pd.DataFrame(
        {
            "gross_ret_oo": gross_oo,
            "gross_ret_cc": gross_cc,
            "turnover": turnover,
            "n_longs": np.sum(weights_arr > 0, axis=1),
            "n_shorts": np.zeros(n_t, dtype=int),
            "gross_exposure": np.sum(np.abs(weights_arr), axis=1),
        },
        index=exec_dates,
    )
    return weights_df, stats_df


def apply_friction_and_summarize(
    stats_df: pd.DataFrame,
    market: str,
    benchmark_daily: Optional[pd.Series] = None,
    rf_daily: Optional[pd.Series] = None,
    cost_bps_grid: Tuple[float, ...] = (0.0, 2.5, 5.0, 10.0, 14.0, 20.0, 30.0),
) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Apply realistic one-way cost grid (bps) and compute performance metrics.

    Returns `(cost_grid_df, default_net_0cash, default_net_rf_cash)`.
    """
    default_bps = get_default_one_way_cost(market) * 1e4
    rows: List[Dict[str, float]] = []

    idle_cash = np.maximum(0.0, 1.0 - stats_df["gross_exposure"])
    rf_aligned = (
        rf_daily.reindex(stats_df.index).ffill().fillna(0.0)
        if rf_daily is not None
        else pd.Series(0.0, index=stats_df.index)
    )
    cash_yield = idle_cash * rf_aligned

    default_net = stats_df["gross_ret_oo"] - stats_df["turnover"] * (default_bps / 1e4)
    default_net_rf = default_net + cash_yield
    ann_to = float(stats_df["turnover"].mean() * 252.0)
    avg_exp = float(stats_df["gross_exposure"].mean())
    ann_rf = float(rf_aligned.mean() * 252.0) if rf_daily is not None else 0.0

    for bps in cost_bps_grid:
        net = stats_df["gross_ret_oo"] - stats_df["turnover"] * (bps / 1e4)
        m = compute_performance_metrics(net, benchmark_daily, annual_rf=ann_rf)
        m["one_way_bps"] = bps
        m["ann_turnover"] = ann_to
        m["avg_exposure"] = avg_exp
        rows.append(m)

    m_def = compute_performance_metrics(default_net, benchmark_daily, annual_rf=ann_rf)
    m_def["one_way_bps"] = round(default_bps, 2)
    m_def["ann_turnover"] = ann_to
    m_def["avg_exposure"] = avg_exp
    rows.append(m_def)

    summary = pd.DataFrame(rows).drop_duplicates(subset=["one_way_bps"]).sort_values("one_way_bps")
    return summary, default_net, default_net_rf
