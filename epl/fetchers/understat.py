"""Understat: match-level xG and shot-level data (with minutes -> 1H/2H xG split).

Understat is an unofficial source: we call the same JSON endpoints its website uses.
If it ever changes, the parse functions below fail loudly with a clear message, and
soccerdata's Understat reader is the fallback.
"""
import logging

import pandas as pd

from config import current_season, start_year_of
from epl.cache import cached_get, is_json
from epl.db import log_ingest, upsert
from epl.teams import canon, make_match_id

log = logging.getLogger(__name__)

BASE = "https://understat.com"


def _headers(year: int) -> dict:
    return {"X-Requested-With": "XMLHttpRequest", "Referer": f"{BASE}/league/EPL/{year}"}


def _i(v):
    return None if v in (None, "") else int(float(v))


def _f(v):
    return None if v in (None, "") else float(v)


def parse_league_data(payload: dict, season: str) -> pd.DataFrame:
    dates = payload.get("dates") if isinstance(payload, dict) else None
    if dates is None:
        raise ValueError(
            "Unexpected Understat league payload (no 'dates' key). The site format may have changed; "
            "inspect data/raw/understat/*.txt or use soccerdata's Understat reader instead."
        )
    rows = []
    for d in dates:
        rows.append({
            "us_match_id": int(d["id"]),
            "season": season,
            "home": canon(d["h"]["title"]),
            "away": canon(d["a"]["title"]),
            "kickoff_local": pd.to_datetime(d.get("datetime"), errors="coerce"),
            "is_result": bool(d.get("isResult")),
            "home_goals": _i((d.get("goals") or {}).get("h")),
            "away_goals": _i((d.get("goals") or {}).get("a")),
            "home_xg": _f((d.get("xG") or {}).get("h")),
            "away_xg": _f((d.get("xG") or {}).get("a")),
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["match_id"] = [make_match_id(season, h, a) for h, a in zip(df["home"], df["away"])]
    for c in ("home_goals", "away_goals"):
        df[c] = df[c].astype("Int64")
    return df


def parse_shots(us_match_id: int, payload: dict) -> pd.DataFrame:
    shots = payload.get("shots") if isinstance(payload, dict) else None
    if shots is None:
        raise ValueError("Unexpected Understat match payload (no 'shots' key).")
    rows = []
    for side in ("h", "a"):
        for s in shots.get(side) or []:
            rows.append({
                "us_shot_id": int(s["id"]),
                "us_match_id": us_match_id,
                "team_side": side,
                "team": canon(s.get(f"{side}_team")),
                "minute": _i(s.get("minute")),
                "xg": _f(s.get("xG")),
                "result": s.get("result"),
                "situation": s.get("situation"),
                "shot_type": s.get("shotType"),
                "player": s.get("player"),
            })
    return pd.DataFrame(rows)


def ingest_matches(con, seasons: list[str]) -> None:
    cur = current_season()
    for s in seasons:
        year = start_year_of(s)
        resp = cached_get(f"{BASE}/getLeagueData/EPL/{year}", headers=_headers(year),
                          ttl_hours=6 if s == cur else 24 * 30, kind="understat", min_interval=1.5, validate=is_json)
        df = parse_league_data(resp.json(), s)
        n = upsert(con, "understat_matches", df, ["us_match_id"])
        log_ingest(con, "understat-matches", s, n, "cache" if resp.from_cache else "downloaded")


def ingest_shots(con, max_matches: int | None = None) -> None:
    """One request per played match (about 380 per season). Finished matches are cached forever,
    so only the first run is slow (~1.5 s per match); later runs only fetch new matches."""
    todo = con.execute("""
        SELECT us_match_id, season FROM understat_matches
        WHERE is_result AND us_match_id NOT IN (SELECT DISTINCT us_match_id FROM understat_shots)
        ORDER BY season DESC, us_match_id DESC
    """).fetchall()
    if max_matches:
        todo = todo[:max_matches]
    log.info("Understat shots to fetch: %d matches", len(todo))
    done = 0
    for us_id, season in todo:
        year = start_year_of(season)
        try:
            resp = cached_get(f"{BASE}/getMatchData/{us_id}", headers=_headers(year),
                              ttl_hours=None, kind="understat", min_interval=1.5, validate=is_json)
            df = parse_shots(us_id, resp.json())
        except Exception as e:  # keep going; one bad match should not stop the run
            log.warning("Shots failed for match %s: %s", us_id, e)
            continue
        upsert(con, "understat_shots", df, ["us_shot_id"])
        done += 1
        if done % 50 == 0:
            log.info("  ...%d/%d matches", done, len(todo))
    log_ingest(con, "understat-shots", None, done, f"of {len(todo)} pending")
