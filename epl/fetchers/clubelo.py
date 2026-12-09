"""ClubElo ratings (free, no key). One request per club returns its full Elo history.

Elo is a pre-match-safe strength feature: for a match on date D, use the row with
date_from <= D <= date_to (ClubElo's rating *before* that day's results).
"""
import io
import logging

import pandas as pd

from epl.cache import cached_get
from epl.db import log_ingest, upsert
from epl.teams import CLUBELO_NAMES

log = logging.getLogger(__name__)

BASE = "http://api.clubelo.com"


def parse_history(team: str, text: str) -> pd.DataFrame:
    df = pd.read_csv(io.StringIO(text))
    if df.empty or not {"Elo", "From", "To"}.issubset(df.columns):
        return pd.DataFrame()
    return pd.DataFrame({
        "team": team,
        "date_from": pd.to_datetime(df["From"]).dt.date,
        "date_to": pd.to_datetime(df["To"]).dt.date,
        "elo": pd.to_numeric(df["Elo"], errors="coerce"),
    }).dropna(subset=["elo"])


def ingest(con, teams: list[str] | None = None) -> None:
    if teams is None:
        teams = [r[0] for r in con.execute(
            "SELECT DISTINCT home FROM matches UNION SELECT DISTINCT away FROM matches").fetchall()]
    total = 0
    consecutive_fail = 0
    for team in sorted(teams):
        if consecutive_fail >= 2:
            log.error("ClubElo unreachable (2 failures in a row) - skipping the rest. "
                      "Elo is optional; Phase 3 can compute its own Elo from match results.")
            break
        name = CLUBELO_NAMES.get(team)
        if not name:
            log.warning("No ClubElo name for %r - add to epl/teams.py CLUBELO_NAMES", team)
            continue
        try:
            resp = cached_get(f"{BASE}/{name}", ttl_hours=24, kind="clubelo", min_interval=1.0,
                              timeout=10, retries=2, validate=lambda t: t.lstrip().startswith("Rank"))
            df = parse_history(team, resp.text)
            consecutive_fail = 0
        except Exception as e:
            consecutive_fail += 1
            log.warning("ClubElo failed for %s (%s): %s", team, name, e)
            continue
        if df.empty:
            log.warning("ClubElo returned no rows for %s (tried %r) - check the name", team, name)
            continue
        total += upsert(con, "elo", df, ["team", "date_from"])
    log_ingest(con, "clubelo", None, total)
