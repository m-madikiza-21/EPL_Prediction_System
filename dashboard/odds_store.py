"""Odds typed into the dashboard. Kept in session state and saved best-effort to a local CSV.
On hosts without a writable disk (e.g. Streamlit Community Cloud) use the download/upload buttons."""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["match_id", "market", "line", "over_odds", "under_odds", "bookmaker", "entered_at"]


def empty() -> pd.DataFrame:
    return pd.DataFrame(columns=COLUMNS)


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in COLUMNS:
        if c not in df:
            df[c] = np.nan
    df = df[COLUMNS]
    for c in ("line", "over_odds", "under_odds"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["bookmaker"] = df["bookmaker"].fillna("").astype(str)
    return df.dropna(subset=["match_id", "market", "line"]).reset_index(drop=True)


def load(path: Path) -> pd.DataFrame:
    try:
        return normalise(pd.read_csv(path)) if Path(path).exists() else empty()
    except Exception:
        return empty()


def save(df: pd.DataFrame, path: Path) -> bool:
    try:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(path, index=False)
        return True
    except OSError:
        return False


def upsert_match(odds: pd.DataFrame, match_id: str, grid: pd.DataFrame, bookmaker: str) -> pd.DataFrame:
    """Replace this match+bookmaker's rows with the grid rows that have at least one price."""
    odds = normalise(odds) if len(odds) else empty()
    keep = odds[~((odds["match_id"] == match_id) & (odds["bookmaker"] == bookmaker))]
    new = grid.dropna(subset=["over_odds", "under_odds"], how="all")[["market", "line", "over_odds", "under_odds"]].copy()
    new["match_id"], new["bookmaker"] = match_id, bookmaker
    new["entered_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    parts = [d for d in (keep, new) if len(d)]            # never concat empty frames (pandas FutureWarning)
    return normalise(pd.concat(parts, ignore_index=True)) if parts else empty()
