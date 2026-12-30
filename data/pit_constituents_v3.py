"""Point-in-time (PIT) historical constituent resolver for Shivalik Capital V3 (Q4).

Extends the Q3 constituent pipeline through December 2026 without altering Q3 files:
- S&P 500: uses the updated fja05680/sp500 snapshot through 2026-12-21 with
  corporate-rename normalization so historical tickers map to surviving Yahoo symbols.
- Nifty 50: uses Historical_Nifty_50_Constituent_Weights.csv (through 2025-08-31)
  plus verified NSE semi-annual index reshuffles through December 2026 and
  Yahoo Finance `.NS` ticker normalizations.
"""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Dict, Iterable, List, Set

import pandas as pd

DATA_DIR = os.path.dirname(os.path.abspath(__file__))
SP500_UPDATED_CSV = os.path.join(DATA_DIR, "sp500_historical_updated.csv")
NIFTY_WEIGHTS_CSV = os.path.join(DATA_DIR, "Historical_Nifty_50_Constituent_Weights.csv")

# Verified post-August-2025 NSE Nifty 50 semi-annual index adjustments
NIFTY_POST_AUG2025_CHANGES = [
    ("2025-09-30", ["INDIGO", "MAXHEALTH"], ["HEROMOTOCO", "INDUSINDBK"]),
    # March 2026 semi-annual review: no additions or removals
    ("2026-09-30", ["BSE"], ["WIPRO"]),
]

# Map historical NSE symbol names -> active Yahoo Finance `.NS` tickers
NIFTY_SYMBOL_MAP: Dict[str, str] = {
    "BAJAJAUTO": "BAJAJ-AUTO.NS",
    "TATAMOTORS": "TMPV.NS",
    "ZOMATO": "ETERNAL.NS",
    "IBULHSGFIN": "SAMMAANCAP.NS",
    "INFRATEL": "INDUSTOWER.NS",
    "MINDTREE": "LTM.NS",
    "CADILAHC": "ZYDUSLIFE.NS",
    "NIITTECH": "COFORGE.NS",
    "LTI": "LTM.NS",
    "LTIM": "LTM.NS",
}

# Map historical S&P 500 ticker variants/renames -> active Yahoo Finance symbols
SP500_SYMBOL_MAP: Dict[str, str] = {
    "BRK.B": "BRK-B",
    "BF.B": "BF-B",
    "UA.C": "UA",
    "FB": "META",
    "ANTM": "ELV",
    "ABC": "COR",
    "PKI": "RVTY",
    "RE": "EG",
    "FLT": "CPAY",
    "PEAK": "DOC",
    "BLL": "BALL",
    "JEC": "J",
    "WLTW": "WTW",
    "MMC": "MRSH",
    "BK": "BNY",
    "FI": "FISV",
    "PARA": "PSKY",
    "MYL": "VTRS",
    "LB": "BBWI",
    "COG": "CTRA",
    "DISCA": "WBD",
    "DISCK": "WBD",
    "VIAB": "PSKY",
    "CBS": "PSKY",
    "KSU": "CP",
    "HFC": "DINO",
    "DRE": "PLD",
    "BHI": "BKR",
    "ADS": "BFH",
    "CTL": "LUMN",
    "SYMC": "GEN",
    "NLOK": "GEN",
    "HCBK": "MTB",
    "FLIR": "TDY",
    "ARNC": "HWM",
    "AGN": "ABBV",
    "UTX": "RTX",
    "RTN": "RTX",
    "TSS": "GPN",
    "STI": "TFC",
    "BBT": "TFC",
    "NBL": "CVX",
    "CXO": "COP",
    "XEC": "CTRA",
    "MHFI": "SPGI",
    "TMK": "GL",
    "HRS": "LHX",
    "PX": "LIN",
    "DWDP": "DD",
    "CBG": "CBRE",
    "KORS": "CPRI",
    "HCN": "WELL",
    "HCP": "DOC",
    "ZMH": "ZBH",
    "COH": "TPR",
    "LUK": "JEF",
    "VAR": "SHL.DE",  # acquired by Siemens Healthineers; excluded if unavailable
}


def normalize_nifty_symbol(raw_symbol: str) -> str:
    """Normalize a raw NSE constituent code into a Yahoo Finance `.NS` symbol."""
    clean = str(raw_symbol).strip().upper()
    if clean.endswith(".NS"):
        clean = clean[:-3]
    if clean in NIFTY_SYMBOL_MAP:
        return NIFTY_SYMBOL_MAP[clean]
    return f"{clean}.NS"


def normalize_sp500_symbol(raw_symbol: str) -> str:
    """Normalize a historical S&P 500 ticker into a Yahoo Finance symbol."""
    clean = str(raw_symbol).strip().upper()
    if clean in SP500_SYMBOL_MAP:
        return SP500_SYMBOL_MAP[clean]
    return clean.replace(".", "-")


@lru_cache(maxsize=1)
def _load_sp500_table() -> pd.DataFrame:
    df = pd.read_csv(SP500_UPDATED_CSV)
    df["dt"] = pd.to_datetime(df["date"])
    return df.sort_values("dt").reset_index(drop=True)


@lru_cache(maxsize=1)
def _load_nifty_snapshots() -> pd.DataFrame:
    """Build monthly/event-date Nifty 50 membership table through December 2026."""
    df = pd.read_csv(NIFTY_WEIGHTS_CSV)
    date_col = next(c for c in df.columns if c.lower() in ("date", "month", "period"))
    df = df.copy()
    dt_vals = pd.to_datetime(df[date_col])
    ticker_cols = [c for c in df.columns if c != date_col]
    rows: List[Dict[str, object]] = []
    for idx, row in df.iterrows():
        active = {
            normalize_nifty_symbol(c)
            for c in ticker_cols
            if pd.notna(row[c]) and float(row[c]) > 0
        }
        rows.append({"dt": dt_vals.iloc[idx], "tickers": sorted(active)})

    # Extend forward with verified semi-annual reshuffles post-August 2025
    latest_set: Set[str] = set(rows[-1]["tickers"])
    for eff_date_str, additions, removals in NIFTY_POST_AUG2025_CHANGES:
        updated = set(latest_set)
        for rem in removals:
            updated.discard(normalize_nifty_symbol(rem))
        for add in additions:
            updated.add(normalize_nifty_symbol(add))
        rows.append({"dt": pd.to_datetime(eff_date_str), "tickers": sorted(updated)})
        latest_set = updated

    return pd.DataFrame(rows).sort_values("dt").reset_index(drop=True)


def get_pit_constituents(market: str, target_date: str | pd.Timestamp) -> List[str]:
    """Return active normalized Yahoo Finance tickers for `market` on `target_date`."""
    dt = pd.to_datetime(target_date)
    mkt = market.lower()

    if mkt in ("sp500", "us"):
        df = _load_sp500_table()
        past = df[df["dt"] <= dt]
        if past.empty:
            row = df.iloc[0]
        else:
            row = past.iloc[-1]
        raw = [t.strip() for t in str(row["tickers"]).split(",") if t.strip()]
        # Deduplicate while preserving order
        return list(dict.fromkeys(normalize_sp500_symbol(t) for t in raw))

    if mkt in ("nifty", "nifty50", "india"):
        df = _load_nifty_snapshots()
        past = df[df["dt"] <= dt]
        if past.empty:
            return list(df.iloc[0]["tickers"])
        return list(past.iloc[-1]["tickers"])

    raise ValueError(f"Unsupported market: {market}")


def get_all_unique_pit_tickers(
    market: str,
    start_date: str = "2015-06-01",
    end_date: str = "2026-12-31",
) -> List[str]:
    """Return sorted union of all normalized PIT constituents over [start_date, end_date]."""
    start_dt = pd.to_datetime(start_date)
    end_dt = pd.to_datetime(end_date)
    mkt = market.lower()

    unique: Set[str] = set()
    if mkt in ("sp500", "us"):
        df = _load_sp500_table()
        # Include the snapshot immediately active at start_dt plus all snapshots through end_dt
        prior = df[df["dt"] <= start_dt]
        window = df[(df["dt"] > start_dt) & (df["dt"] <= end_dt)]
        relevant = pd.concat([prior.tail(1), window], ignore_index=True)
        for tickers_str in relevant["tickers"].dropna():
            for raw in str(tickers_str).split(","):
                if raw.strip():
                    unique.add(normalize_sp500_symbol(raw))
    elif mkt in ("nifty", "nifty50", "india"):
        df = _load_nifty_snapshots()
        prior = df[df["dt"] <= start_dt]
        window = df[(df["dt"] > start_dt) & (df["dt"] <= end_dt)]
        relevant = pd.concat([prior.tail(1), window], ignore_index=True)
        for ticker_list in relevant["tickers"]:
            unique.update(ticker_list)
    else:
        raise ValueError(f"Unsupported market: {market}")

    return sorted(unique)


def audit_pit_coverage(
    market: str,
    available_tickers: Iterable[str],
    start_date: str = "2016-01-01",
    end_date: str = "2026-12-30",
) -> Dict[str, object]:
    """Measure monthly PIT constituent coverage against actually downloaded price series."""
    avail_set = set(available_tickers)
    eval_dates = pd.date_range(start=start_date, end=end_date, freq="MS")

    monthly_coverages: List[float] = []
    missing_counts: Dict[str, int] = {}

    for dt in eval_dates:
        expected = get_pit_constituents(market, dt)
        if not expected:
            continue
        present = [t for t in expected if t in avail_set]
        missing = [t for t in expected if t not in avail_set]
        monthly_coverages.append(len(present) / len(expected))
        for m in missing:
            missing_counts[m] = missing_counts.get(m, 0) + 1

    top_missing = sorted(missing_counts.items(), key=lambda x: x[1], reverse=True)
    return {
        "market": market,
        "months_evaluated": len(monthly_coverages),
        "mean_monthly_coverage": float(pd.Series(monthly_coverages).mean()) if monthly_coverages else 0.0,
        "min_monthly_coverage": float(pd.Series(monthly_coverages).min()) if monthly_coverages else 0.0,
        "unique_missing_tickers": len(missing_counts),
        "top_missing_by_months": top_missing[:15],
    }


if __name__ == "__main__":
    for mkt in ("nifty", "sp500"):
        u = get_all_unique_pit_tickers(mkt, "2015-06-01", "2026-12-31")
        print(f"{mkt.upper()} unique PIT tickers (2015-06 to 2026-12): {len(u)}")
        print(f"  Sample 2016-01-04 count: {len(get_pit_constituents(mkt, '2016-01-04'))}")
        print(f"  Sample 2026-12-28 count: {len(get_pit_constituents(mkt, '2026-12-28'))}")
