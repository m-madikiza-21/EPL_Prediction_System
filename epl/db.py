"""DuckDB connection, schema and upsert helpers.

Leakage rule baked into the schema: bookmaker odds live in their own tables
(`market_odds_hist`, `manual_odds`) and never in `matches`, so feature code
that only reads `matches`/`understat_*`/`weather`/`elo` cannot touch them.
"""
import logging
from pathlib import Path

import duckdb
import pandas as pd

from config import DB_PATH

log = logging.getLogger(__name__)

SCHEMA = """
-- One row per match (played or scheduled). match_id = '<season>|<home>|<away>'.
CREATE TABLE IF NOT EXISTS matches (
    match_id      VARCHAR PRIMARY KEY,
    season        VARCHAR NOT NULL,
    match_date    DATE NOT NULL,
    kickoff_utc   TIMESTAMP,
    home          VARCHAR NOT NULL,
    away          VARCHAR NOT NULL,
    status        VARCHAR NOT NULL,          -- FINISHED | SCHEDULED
    ft_hg INTEGER, ft_ag INTEGER,            -- full-time goals
    ht_hg INTEGER, ht_ag INTEGER,            -- half-time goals (1H)
    h2_hg INTEGER, h2_ag INTEGER,            -- second-half goals = FT - HT
    referee       VARCHAR,
    h_shots INTEGER, a_shots INTEGER,
    h_sot INTEGER,   a_sot INTEGER,
    h_corners INTEGER, a_corners INTEGER,
    h_fouls INTEGER, a_fouls INTEGER,
    h_yellow INTEGER, a_yellow INTEGER,
    h_red INTEGER,    a_red INTEGER
);

-- Historical bookmaker odds (FT over/under 2.5 only). EVALUATION ONLY - never a model feature.
CREATE TABLE IF NOT EXISTS market_odds_hist (
    match_id VARCHAR PRIMARY KEY,
    b365_o25 DOUBLE, b365_u25 DOUBLE,
    pin_o25  DOUBLE, pin_u25  DOUBLE,
    pinc_o25 DOUBLE, pinc_u25 DOUBLE,        -- Pinnacle closing
    avg_o25  DOUBLE, avg_u25  DOUBLE,
    avgc_o25 DOUBLE, avgc_u25 DOUBLE         -- market-average closing
);

CREATE TABLE IF NOT EXISTS understat_matches (
    us_match_id INTEGER PRIMARY KEY,
    season VARCHAR NOT NULL,
    match_id VARCHAR,                        -- links to matches.match_id
    home VARCHAR, away VARCHAR,
    kickoff_local TIMESTAMP,
    is_result BOOLEAN,
    home_goals INTEGER, away_goals INTEGER,
    home_xg DOUBLE, away_xg DOUBLE
);

CREATE TABLE IF NOT EXISTS understat_shots (
    us_shot_id BIGINT PRIMARY KEY,
    us_match_id INTEGER NOT NULL,
    team_side VARCHAR NOT NULL,              -- 'h' | 'a'
    team VARCHAR,
    minute INTEGER,
    xg DOUBLE,
    result VARCHAR,
    situation VARCHAR,
    shot_type VARCHAR,
    player VARCHAR
);

-- 1H/2H xG per side. Understat has no stoppage-time field, so first-half injury-time
-- shots (minute > 45) land in 2H. Approximate; scripts/check_data.py measures the error.
CREATE OR REPLACE VIEW v_understat_half_xg AS
SELECT us_match_id, team_side,
       SUM(CASE WHEN minute <= 45 THEN xg ELSE 0 END) AS xg_1h,
       SUM(CASE WHEN minute >  45 THEN xg ELSE 0 END) AS xg_2h,
       SUM(xg) AS xg_ft,
       COUNT(*) AS shots
FROM understat_shots
GROUP BY us_match_id, team_side;

CREATE TABLE IF NOT EXISTS stadiums (
    team VARCHAR PRIMARY KEY, stadium VARCHAR, lat DOUBLE, lon DOUBLE
);

CREATE TABLE IF NOT EXISTS weather (
    match_id VARCHAR PRIMARY KEY,
    kickoff_utc TIMESTAMP,
    temp_c DOUBLE, humidity_pct DOUBLE, precip_mm DOUBLE, wind_kmh DOUBLE,
    source VARCHAR,                          -- archive | forecast
    fetched_at TIMESTAMP DEFAULT now()
);

CREATE TABLE IF NOT EXISTS elo (
    team VARCHAR NOT NULL, date_from DATE NOT NULL, date_to DATE, elo DOUBLE,
    PRIMARY KEY (team, date_from)
);

-- Dashboard context only (no free historical data -> not usable as training features).
CREATE TABLE IF NOT EXISTS api_fixtures (
    af_fixture_id INTEGER PRIMARY KEY,
    season VARCHAR, match_id VARCHAR, home VARCHAR, away VARCHAR, kickoff_utc TIMESTAMP
);
CREATE TABLE IF NOT EXISTS ctx_injuries (
    af_fixture_id INTEGER NOT NULL, team VARCHAR, player_id INTEGER NOT NULL,
    player VARCHAR, type VARCHAR, reason VARCHAR, fetched_at TIMESTAMP DEFAULT now(),
    PRIMARY KEY (af_fixture_id, player_id)
);
CREATE TABLE IF NOT EXISTS ctx_lineups (
    af_fixture_id INTEGER NOT NULL, team VARCHAR NOT NULL, formation VARCHAR,
    start_xi VARCHAR, fetched_at TIMESTAMP DEFAULT now(),
    PRIMARY KEY (af_fixture_id, team)
);

-- Odds typed in by the user in the dashboard (market: '1H' | '2H' | 'FT').
CREATE SEQUENCE IF NOT EXISTS manual_odds_seq;
CREATE TABLE IF NOT EXISTS manual_odds (
    id INTEGER PRIMARY KEY DEFAULT nextval('manual_odds_seq'),
    match_id VARCHAR NOT NULL, market VARCHAR NOT NULL, line DOUBLE NOT NULL,
    over_odds DOUBLE, under_odds DOUBLE, bookmaker VARCHAR,
    entered_at TIMESTAMP DEFAULT now()
);

-- Model output (filled in Phase 4).
CREATE TABLE IF NOT EXISTS predictions (
    match_id VARCHAR NOT NULL, model VARCHAR NOT NULL, market VARCHAR NOT NULL,
    line DOUBLE NOT NULL, p_over DOUBLE, created_at TIMESTAMP DEFAULT now(),
    PRIMARY KEY (match_id, model, market, line)
);

-- Walk-forward out-of-sample predictions (Phase 4) used by the Phase 5 backtest.
CREATE TABLE IF NOT EXISTS oos_predictions (
    match_id VARCHAR NOT NULL, model VARCHAR NOT NULL, target VARCHAR NOT NULL,
    p DOUBLE, y DOUBLE
);

CREATE TABLE IF NOT EXISTS api_budget (
    api VARCHAR NOT NULL, day DATE NOT NULL, calls INTEGER NOT NULL,
    PRIMARY KEY (api, day)
);
CREATE TABLE IF NOT EXISTS ingest_log (
    run_at TIMESTAMP DEFAULT now(), source VARCHAR, season VARCHAR, rows INTEGER, note VARCHAR
);
"""


def get_con(path: str | Path | None = None, read_only: bool = False) -> duckdb.DuckDBPyConnection:
    path = Path(path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    return duckdb.connect(str(path), read_only=read_only)


def init_db(con: duckdb.DuckDBPyConnection) -> None:
    con.execute(SCHEMA)


def upsert(con: duckdb.DuckDBPyConnection, table: str, df: pd.DataFrame, keys: list[str]) -> int:
    """Delete rows whose key exists in df, then insert df. Returns rows written."""
    if df is None or df.empty:
        return 0
    cols = list(df.columns)
    key_sql = ", ".join(keys)
    col_sql = ", ".join(cols)
    con.register("_upsert_tmp", df)
    try:
        con.execute("BEGIN")
        con.execute(f"DELETE FROM {table} WHERE ({key_sql}) IN (SELECT {key_sql} FROM _upsert_tmp)")
        con.execute(f"INSERT INTO {table} ({col_sql}) SELECT {col_sql} FROM _upsert_tmp")
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    finally:
        con.unregister("_upsert_tmp")
    return len(df)


def log_ingest(con, source: str, season: str | None, rows: int, note: str = "") -> None:
    con.execute(
        "INSERT INTO ingest_log (source, season, rows, note) VALUES (?, ?, ?, ?)",
        [source, season, rows, note],
    )
    log.info("%s %s: %d rows %s", source, season or "", rows, note)
