"""
Data utilities: parsing, validation, and feature detection for BTC CSV files.
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from pandas.api.types import is_numeric_dtype


# ── Column-name heuristics ──────────────────────────────────────────────────

TIMESTAMP_KEYWORDS = ["date", "time", "timestamp", "datetime", "period", "index"]
PRICE_KEYWORDS     = ["close", "open", "high", "low", "price", "last", "bid", "ask"]


def detect_timestamp_column(df: pd.DataFrame) -> Optional[str]:
    """Return the most likely timestamp column name, or None."""
    for col in df.columns:
        lower = col.lower()
        if any(kw in lower for kw in TIMESTAMP_KEYWORDS):
            return col
    # Fallback: try to parse the first column as dates
    try:
        pd.to_datetime(df.iloc[:, 0])
        return df.columns[0]
    except Exception:
        return None


def detect_price_columns(df: pd.DataFrame, exclude: str) -> list[str]:
    """Return numeric columns that look like price columns."""
    candidates = []
    for col in df.columns:
        if col == exclude:
            continue
        lower = col.lower()
        if is_numeric_dtype(df[col]):
            candidates.append(col)
    # Prefer OHLC-named columns first
    preferred = [c for c in candidates if any(kw in c.lower() for kw in PRICE_KEYWORDS)]
    others    = [c for c in candidates if c not in preferred]
    return preferred + others


def infer_frequency(df: pd.DataFrame, ts_col: str) -> str:
    """Infer the data frequency (e.g., '1 minute', '1 hour', '1 day')."""
    try:
        times = pd.to_datetime(df[ts_col]).sort_values().dropna()
        if len(times) < 2:
            return "unknown"
        diffs = times.diff().dropna()
        median_diff = diffs.median()
        seconds = median_diff.total_seconds()
        if seconds < 120:
            return f"{int(seconds)} second{'s' if seconds != 1 else ''}"
        if seconds < 7200:
            return f"{int(seconds/60)} minute{'s' if seconds/60 != 1 else ''}"
        if seconds < 172800:
            return f"{int(seconds/3600)} hour{'s' if seconds/3600 != 1 else ''}"
        days = seconds / 86400
        return f"{int(days)} day{'s' if days != 1 else ''}"
    except Exception:
        return "unknown"


# ── Validation ──────────────────────────────────────────────────────────────

class ValidationResult:
    def __init__(self):
        self.success = True
        self.errors: list[str]   = []
        self.warnings: list[str] = []
        self.info: dict          = {}

    def add_error(self, msg: str):
        self.success = False
        self.errors.append(msg)

    def add_warning(self, msg: str):
        self.warnings.append(msg)


def validate_dataframe(df: pd.DataFrame) -> ValidationResult:
    """Run all validation checks and return a ValidationResult."""
    result = ValidationResult()

    # Must have at least 2 columns
    if df.shape[1] < 2:
        result.add_error("CSV must contain at least two columns (timestamp + price).")
        return result

    # Timestamp detection
    ts_col = detect_timestamp_column(df)
    if ts_col is None:
        result.add_error(
            "Could not detect a timestamp/date column. "
            "Make sure the file contains a column named 'Date', 'Timestamp', or similar."
        )
        return result

    # Parse timestamps
    try:
        df[ts_col] = pd.to_datetime(df[ts_col])
    except Exception as e:
        result.add_error(f"Failed to parse column '{ts_col}' as dates: {e}")
        return result

    # Price columns
    price_cols = detect_price_columns(df, exclude=ts_col)
    if not price_cols:
        result.add_error(
            "No numeric price columns found. "
            "The CSV must include at least one numeric column (Close, Open, High, Low, etc.)."
        )
        return result

    # Minimum row count
    if len(df) < 100:
        result.add_error(
            f"Dataset has only {len(df)} rows. At least 100 rows are required for forecasting."
        )
        return result

    # Check for missing timestamps
    missing_ts = df[ts_col].isna().sum()
    if missing_ts > 0:
        result.add_warning(f"{missing_ts} rows have missing timestamps and will be dropped.")

    # Chronological order check
    ts_values = df[ts_col].dropna().reset_index(drop=True)
    sorted_ts = ts_values.sort_values().reset_index(drop=True)
    if not ts_values.equals(sorted_ts):
        result.add_warning("Data is not in chronological order — it will be sorted automatically.")

    freq = infer_frequency(df, ts_col)
    result.info = {
        "ts_col":     ts_col,
        "price_cols": price_cols,
        "freq":       freq,
        "n_rows":     len(df),
    }
    return result


# ── Preprocessing ────────────────────────────────────────────────────────────

def prepare_series(df: pd.DataFrame, ts_col: str, price_col: str) -> pd.DataFrame:
    """
    Return a clean DataFrame with columns [ds, y] sorted by ds.
    Missing price values are forward-filled then backward-filled.
    """
    out = df[[ts_col, price_col]].copy()
    out.columns = ["ds", "y"]
    out["ds"] = pd.to_datetime(out["ds"])
    out = out.dropna(subset=["ds"])
    out = out.sort_values("ds").reset_index(drop=True)
    out["y"] = out["y"].ffill().bfill()
    out = out.dropna(subset=["y"])
    return out


def train_test_split(df: pd.DataFrame, train_ratio: float) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split a [ds, y] DataFrame into train / test parts."""
    split_idx = int(len(df) * train_ratio)
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()
    