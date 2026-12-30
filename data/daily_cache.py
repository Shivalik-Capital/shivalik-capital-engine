"""Daily OHLCV downloader and local cache for Shivalik Capital V3 (Q4).

Caches unadjusted Open/High/Low/Close/Volume plus Adj Close in gzipped CSV
matrices (`data/cache_daily/{market}/`) so backtests and econometric tests
run deterministically offline without repeated Yahoo Finance calls.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import yfinance as yf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.pit_constituents_v3 import (
    audit_pit_coverage,
    get_all_unique_pit_tickers,
)

CACHE_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache_daily")
DEFAULT_START = "2015-06-01"
DEFAULT_END = "2026-12-31"

BENCHMARK_TICKERS = [
    "^NSEI",       # Nifty 50 Price Index
    "NIFTYBEES.NS",
    "^INDIAVIX",   # India VIX volatility gauge
    "^GSPC",       # S&P 500 Price Index
    "SPY",         # SPDR S&P 500 ETF (total-return proxy incl. dividends via Adj Close)
    "^VIX",        # CBOE VIX volatility gauge
]


def _extract_ohlcv_from_download(
    df: pd.DataFrame,
    tickers_chunk: List[str],
) -> Dict[str, Dict[str, pd.Series]]:
    """Parse yfinance multi- or single-ticker download output into clean Series dicts."""
    fields = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
    out: Dict[str, Dict[str, pd.Series]] = {f: {} for f in fields}

    if df is None or df.empty:
        return out

    if isinstance(df.columns, pd.MultiIndex):
        lvl0 = set(df.columns.get_level_values(0))
        lvl1 = set(df.columns.get_level_values(1))
        # yfinance>=0.2.40 defaults to group_by='column': (Price, Ticker)
        if "Close" in lvl0:
            for field in fields:
                if field in lvl0:
                    sub = df[field]
                    for t in sub.columns:
                        s = sub[t].dropna()
                        if len(s) >= 20:
                            out[field][str(t)] = s
        else:
            # group_by='ticker': (Ticker, Price)
            for t in lvl0:
                sub = df[t]
                for field in fields:
                    if field in sub.columns:
                        s = sub[field].dropna()
                        if len(s) >= 20:
                            out[field][str(t)] = s
    else:
        # Single ticker DataFrame
        t = tickers_chunk[0]
        for field in fields:
            if field in df.columns:
                s = df[field].squeeze().dropna()
                if len(s) >= 20:
                    out[field][t] = s

    return out


def download_universe_daily(
    tickers: List[str],
    start_date: str = DEFAULT_START,
    end_date: str = DEFAULT_END,
    chunk_size: int = 50,
) -> Dict[str, pd.DataFrame]:
    """Download daily OHLCV + Adj Close in chunks and combine into aligned matrices."""
    fields = ("Open", "High", "Low", "Close", "Adj Close", "Volume")
    collected: Dict[str, Dict[str, pd.Series]] = {f: {} for f in fields}

    total_chunks = (len(tickers) + chunk_size - 1) // chunk_size
    for idx in range(0, len(tickers), chunk_size):
        chunk = tickers[idx : idx + chunk_size]
        chunk_num = idx // chunk_size + 1
        print(f"  Chunk {chunk_num}/{total_chunks} ({len(chunk)} tickers)...")
        try:
            raw = yf.download(
                chunk,
                start=start_date,
                end=end_date,
                interval="1d",
                auto_adjust=False,
                progress=False,
                threads=True,
            )
            parsed = _extract_ohlcv_from_download(raw, chunk)
            for field in fields:
                collected[field].update(parsed[field])
        except Exception as exc:
            print(f"    Chunk {chunk_num} batch failed ({exc}); falling back to serial...")
            for t in chunk:
                try:
                    raw_single = yf.download(
                        t,
                        start=start_date,
                        end=end_date,
                        interval="1d",
                        auto_adjust=False,
                        progress=False,
                    )
                    parsed_single = _extract_ohlcv_from_download(raw_single, [t])
                    for field in fields:
                        collected[field].update(parsed_single[field])
                except Exception:
                    continue
        time.sleep(0.3)

    matrices: Dict[str, pd.DataFrame] = {}
    for field in fields:
        mat = pd.DataFrame(collected[field]).sort_index()
        mat.index = pd.to_datetime(mat.index).tz_localize(None)
        matrices[field] = mat

    return matrices


def save_cache(name: str, matrices: Dict[str, pd.DataFrame]) -> str:
    """Save OHLCV DataFrames as gzipped CSV files under `data/cache_daily/{name}/`."""
    target_dir = os.path.join(CACHE_ROOT, name)
    os.makedirs(target_dir, exist_ok=True)
    name_map = {
        "Open": "open.csv.gz",
        "High": "high.csv.gz",
        "Low": "low.csv.gz",
        "Close": "close.csv.gz",
        "Adj Close": "adj_close.csv.gz",
        "Volume": "volume.csv.gz",
    }
    for field, fname in name_map.items():
        if field in matrices and not matrices[field].empty:
            matrices[field].to_csv(os.path.join(target_dir, fname), compression="gzip")
    return target_dir


def load_cache(name: str) -> Dict[str, pd.DataFrame]:
    """Load cached daily OHLCV DataFrames for a market (`nifty`, `sp500`, `benchmarks`)."""
    target_dir = os.path.join(CACHE_ROOT, name)
    name_map = {
        "Open": "open.csv.gz",
        "High": "high.csv.gz",
        "Low": "low.csv.gz",
        "Close": "close.csv.gz",
        "Adj Close": "adj_close.csv.gz",
        "Volume": "volume.csv.gz",
    }
    matrices: Dict[str, pd.DataFrame] = {}
    for field, fname in name_map.items():
        fpath = os.path.join(target_dir, fname)
        if not os.path.exists(fpath):
            raise FileNotFoundError(f"Missing cache file: {fpath}. Run `python data/daily_cache.py` first.")
        df = pd.read_csv(fpath, index_col=0, parse_dates=True)
        matrices[field] = df.sort_index()
    return matrices


def build_adjusted_ohlc(
    matrices: Dict[str, pd.DataFrame],
    exchange_calendar: Optional[pd.DatetimeIndex] = None,
    clean_corp_actions: bool = True,
) -> Dict[str, pd.DataFrame]:
    """Apply split/dividend adjustment ratio (`Adj Close / Close`) uniformly to OHLC.

    If `exchange_calendar` is provided (e.g. non-NaN trading dates of `^NSEI` or
    `^GSPC`), strictly reindex to official exchange sessions so stray holiday
    prints cannot insert NaN gaps into daily returns and rolling windows.

    If `clean_corp_actions` is True, repairs documented Yahoo Finance feed
    corporate-action discontinuities:
      - `DHR` (2016-07-05) & `XRX` (2017-01-03): double-adjusted spin-off ratio
        on `Adj Close` where split-adjusted `Close` is continuous.
      - `TMPV.NS` (2025-10-14): Tata Motors demerger ex-date (`TMCV.NS` spin-off
        value adjustment pre-ex-date).
      - `TRENT.NS` (2026-01-01): Yahoo mis-dated 1:2 bonus split factor (1.5x).
    """
    close = matrices["Close"].copy()
    adj_close = matrices["Adj Close"].copy()
    open_p = matrices["Open"].copy()
    high_p = matrices["High"].copy()
    low_p = matrices["Low"].copy()
    vol = matrices["Volume"].copy()

    if exchange_calendar is not None:
        valid_dates = close.index.intersection(pd.DatetimeIndex(exchange_calendar)).sort_values()
        close = close.reindex(valid_dates)
        adj_close = adj_close.reindex(valid_dates)
        open_p = open_p.reindex(valid_dates)
        high_p = high_p.reindex(valid_dates)
        low_p = low_p.reindex(valid_dates)
        vol = vol.reindex(valid_dates)

    if clean_corp_actions:
        # 1. Repair Yahoo Finance Adj/Close spin-off double-counting (e.g. DHR 2016-07-05)
        for sym, ex_dt in [("DHR", "2016-07-05"), ("XRX", "2017-01-03")]:
            if sym in adj_close.columns and pd.Timestamp(ex_dt) in adj_close.index:
                ts = pd.Timestamp(ex_dt)
                pos = adj_close.index.get_loc(ts)
                if pos > 0:
                    prev_ts = adj_close.index[pos - 1]
                    r_prev = adj_close.loc[prev_ts, sym] / close.loc[prev_ts, sym]
                    r_curr = adj_close.loc[ts, sym] / close.loc[ts, sym]
                    if pd.notna(r_prev) and pd.notna(r_curr) and r_prev > 0:
                        scale = r_curr / r_prev
                        adj_close.loc[:prev_ts, sym] = adj_close.loc[:prev_ts, sym] * scale

        # 2. Repair Tata Motors CV demerger ex-date discontinuity in TMPV.NS (2025-10-14)
        if "TMPV.NS" in close.columns and pd.Timestamp("2025-10-14") in close.index:
            ex_pos = close.index.get_loc(pd.Timestamp("2025-10-14"))
            if ex_pos > 0:
                prev_dt = close.index[ex_pos - 1]
                curr_dt = close.index[ex_pos]
                # Continuity ratio using open/prev close on demerger ex-date
                p_prev = close.loc[prev_dt, "TMPV.NS"]
                p_open = open_p.loc[curr_dt, "TMPV.NS"]
                if pd.notna(p_prev) and pd.notna(p_open) and p_prev > 0:
                    demerger_factor = p_open / p_prev
                    for df_m in (open_p, high_p, low_p, close, adj_close):
                        df_m.loc[:prev_dt, "TMPV.NS"] = df_m.loc[:prev_dt, "TMPV.NS"] * demerger_factor

        # 3. Repair TRENT.NS Yahoo mis-dated 1:2 bonus split on 2026-01-01
        if "TRENT.NS" in close.columns and pd.Timestamp("2026-01-01") in close.index:
            ex_pos = close.index.get_loc(pd.Timestamp("2026-01-01"))
            if ex_pos > 0:
                prev_dt = close.index[ex_pos - 1]
                curr_dt = close.index[ex_pos]
                p_prev = close.loc[prev_dt, "TRENT.NS"]
                p_open = open_p.loc[curr_dt, "TRENT.NS"]
                if pd.notna(p_prev) and pd.notna(p_open) and p_prev > 0 and (p_open / p_prev) < 0.75:
                    bonus_factor = p_open / p_prev
                    for df_m in (open_p, high_p, low_p, close, adj_close):
                        df_m.loc[:prev_dt, "TRENT.NS"] = df_m.loc[:prev_dt, "TRENT.NS"] * bonus_factor

    ratio = (adj_close / close.replace(0.0, np.nan)).replace([np.inf, -np.inf], np.nan)
    return {
        "open": open_p * ratio,
        "high": high_p * ratio,
        "low": low_p * ratio,
        "close": adj_close,
        "raw_close": close,
        "volume": vol,
    }


def patch_cache_tickers(
    name: str,
    extra_tickers: List[str],
    start_date: str = DEFAULT_START,
    end_date: str = DEFAULT_END,
) -> None:
    """Download specific missing/renamed tickers and merge into an existing cache."""
    existing = load_cache(name)
    new_mats = download_universe_daily(extra_tickers, start_date, end_date, chunk_size=20)
    merged: Dict[str, pd.DataFrame] = {}
    for field, old_df in existing.items():
        add_df = new_mats.get(field)
        if add_df is not None and not add_df.empty:
            cols_to_drop = [c for c in add_df.columns if c in old_df.columns]
            base = old_df.drop(columns=cols_to_drop) if cols_to_drop else old_df
            combined = pd.concat([base, add_df], axis=1).sort_index()
            merged[field] = combined.reindex(sorted(combined.columns), axis=1)
        else:
            merged[field] = old_df
    save_cache(name, merged)


def build_all_caches(
    start_date: str = DEFAULT_START,
    end_date: str = DEFAULT_END,
) -> None:
    """Download, cache, and audit daily data for benchmarks, Nifty 50, and S&P 500."""
    print("=== 1. BENCHMARKS & VOLATILITY INDICES ===")
    bench_mats = download_universe_daily(BENCHMARK_TICKERS, start_date, end_date, chunk_size=10)
    save_cache("benchmarks", bench_mats)
    print(f"Benchmarks cached: {bench_mats['Close'].shape}")

    for mkt in ("nifty", "sp500"):
        print(f"\n=== 2. {mkt.upper()} PIT UNIVERSE ===")
        tickers = get_all_unique_pit_tickers(mkt, start_date, end_date)
        print(f"Total unique PIT tickers ({start_date} to {end_date}): {len(tickers)}")
        mats = download_universe_daily(tickers, start_date, end_date, chunk_size=50)
        save_cache(mkt, mats)

        avail = mats["Close"].columns.tolist()
        rep = audit_pit_coverage(mkt, avail, start_date="2016-01-01", end_date="2026-12-30")
        print(f"Cached Close shape: {mats['Close'].shape}")
        print(
            f"PIT Coverage (2016-2026): mean={rep['mean_monthly_coverage']:.2%}, "
            f"min={rep['min_monthly_coverage']:.2%}, "
            f"missing unique tickers={rep['unique_missing_tickers']}"
        )
        if rep["top_missing_by_months"]:
            print("Top missing tickers (ticker, months active but missing from Yahoo):")
            for sym, cnt in rep["top_missing_by_months"][:10]:
                print(f"  {sym:<12} {cnt} months")


if __name__ == "__main__":
    build_all_caches()
