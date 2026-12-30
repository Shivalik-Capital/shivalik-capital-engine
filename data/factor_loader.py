"""Factor data loader for Shivalik Capital V3 (Q4).

Loads survivorship-bias-adjusted Indian 4-factor (MKT-RF, SMB, HML, WML, RF)
data from the IIM Ahmedabad Indian Fama-French and Momentum Data Library, and
US Fama-French 3-factor + Momentum (Mkt-RF, SMB, HML, Mom, RF) data from the
Kenneth R. French Data Library. All factor returns are returned as decimal
returns (e.g., 0.01 = 1.00%).
"""

from __future__ import annotations

import io
import os
import zipfile
from typing import Literal

import pandas as pd

FACTORS_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "cache_daily", "factors"
)


def load_india_ff4(freq: Literal["daily", "monthly"] = "daily") -> pd.DataFrame:
    """Load IIMA Indian Fama-French 4-factor returns in decimal units."""
    fname = f"iima_ff4_{freq}.csv"
    fpath = os.path.join(FACTORS_DIR, fname)
    if not os.path.exists(fpath):
        raise FileNotFoundError(f"Missing IIMA factor file: {fpath}")

    df = pd.read_csv(fpath)
    if freq == "daily":
        df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d", errors="coerce")
        df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    else:
        df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m", errors="coerce")
        df = df.dropna(subset=["Date"])
        df["YearMonth"] = df["Date"].dt.to_period("M")
        df = df.set_index("YearMonth").drop(columns=["Date"]).sort_index()

    # Standardize column names to match US convention: MKT_RF, SMB, HML, MOM, RF
    # Note: In IIMA files, `MF` is Market Factor (excess market return Rm - Rf)
    rename_map = {"MF": "MKT_RF", "WML": "MOM"}
    df = df.rename(columns=rename_map)
    cols = [c for c in ["MKT_RF", "SMB", "HML", "MOM", "RF"] if c in df.columns]
    df = df[cols].apply(pd.to_numeric, errors="coerce") / 100.0
    return df.dropna()


def _parse_ken_french_csv(raw_bytes: bytes, daily: bool) -> pd.DataFrame:
    """Parse standard Ken French ZIP CSV text, stopping before annual summaries."""
    lines = raw_bytes.decode("latin1").splitlines()
    header_idx = None
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith(",") and ("Mkt-RF" in stripped or "Mom" in stripped):
            header_idx = idx
            break
    if header_idx is None:
        raise ValueError("Could not locate Ken French factor table header.")

    end_idx = len(lines)
    for idx in range(header_idx + 1, len(lines)):
        stripped = lines[idx].strip()
        if not stripped or "Annual" in stripped or "Copyright" in stripped:
            end_idx = idx
            break

    csv_block = "\n".join(lines[header_idx:end_idx])
    df = pd.read_csv(io.StringIO(csv_block))
    date_col = df.columns[0]
    df = df.rename(columns={date_col: "Date"})
    date_strs = df["Date"].astype(str).str.strip()

    if daily:
        df["Date"] = pd.to_datetime(date_strs, format="%Y%m%d", errors="coerce")
        df = df.dropna(subset=["Date"]).set_index("Date").sort_index()
    else:
        df["Date"] = pd.to_datetime(date_strs, format="%Y%m", errors="coerce")
        df = df.dropna(subset=["Date"])
        df["YearMonth"] = df["Date"].dt.to_period("M")
        df = df.set_index("YearMonth").drop(columns=["Date"]).sort_index()

    df.columns = [str(c).strip() for c in df.columns]
    return df.apply(pd.to_numeric, errors="coerce") / 100.0


def load_us_ff4(freq: Literal["daily", "monthly"] = "daily") -> pd.DataFrame:
    """Load Ken French US Fama-French 3-factor + Momentum in decimal units."""
    ff3_path = os.path.join(FACTORS_DIR, f"us_ff3_{freq}.zip")
    mom_path = os.path.join(FACTORS_DIR, f"us_mom_{freq}.zip")
    for p in (ff3_path, mom_path):
        if not os.path.exists(p):
            raise FileNotFoundError(f"Missing Ken French factor zip: {p}")

    is_daily = freq == "daily"
    with zipfile.ZipFile(ff3_path) as zf:
        ff3 = _parse_ken_french_csv(zf.open(zf.namelist()[0]).read(), daily=is_daily)
    with zipfile.ZipFile(mom_path) as zm:
        mom = _parse_ken_french_csv(zm.open(zm.namelist()[0]).read(), daily=is_daily)

    combined = ff3.join(mom, how="inner").rename(columns={"Mkt-RF": "MKT_RF", "Mom": "MOM"})
    cols = [c for c in ["MKT_RF", "SMB", "HML", "MOM", "RF"] if c in combined.columns]
    return combined[cols].dropna()


if __name__ == "__main__":
    for mkt_name, loader in [("INDIA (IIMA)", load_india_ff4), ("US (KEN FRENCH)", load_us_ff4)]:
        for f in ("daily", "monthly"):
            df = loader(f)
            print(f"{mkt_name} {f:<7}: shape={df.shape}, cols={df.columns.tolist()}, range={df.index[0]} .. {df.index[-1]}")
