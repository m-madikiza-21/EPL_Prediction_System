"""Cached data loading. Every table the dashboard needs is read once into pandas and the database
file is closed straight away, so the app never holds a lock (you can refresh data while it runs)."""
import duckdb
import pandas as pd
import streamlit as st

import config

TABLES = ["matches", "features", "predictions", "oos_predictions", "market_odds_hist",
          "ctx_injuries", "ctx_lineups", "api_fixtures", "ingest_log"]


def db_path():
    for p in (config.DASHBOARD_DB, config.DB_PATH):
        if p.exists():
            return p
    return None


@st.cache_data(ttl=600, show_spinner="Loading data...")
def _load(path: str, mtime: float) -> dict:
    con = duckdb.connect(path, read_only=True)
    try:
        have = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        return {t: con.execute(f"SELECT * FROM {t}").df() for t in TABLES if t in have}
    finally:
        con.close()


def load_data() -> dict[str, pd.DataFrame]:
    p = db_path()
    if p is None:
        st.error("No database found. Run `python -m scripts.ingest_all`, `scripts.build_features` and "
                 "`scripts.train_evaluate` first (see README).")
        st.stop()
    data = dict(_load(str(p), p.stat().st_mtime))
    for t in TABLES:
        data.setdefault(t, pd.DataFrame())
    return data
