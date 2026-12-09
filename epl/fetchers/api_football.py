"""API-Football free tier: upcoming-fixture ids, injuries, lineups (dashboard context only).

Budget guard: every real network call is counted per day in the `api_budget` table and the
client refuses to call once the daily limit minus a safety margin is reached. Cache hits are free.
The free plan restricts which seasons are accessible; if the API returns an 'errors' payload
(e.g. season not available) we log it and return nothing instead of crashing.
"""
import json
import logging
from datetime import date

import pandas as pd

from config import (API_FOOTBALL_DAILY_LIMIT, API_FOOTBALL_KEY, API_FOOTBALL_LEAGUE_ID,
                    API_FOOTBALL_SAFETY_MARGIN, current_season, start_year_of)
from epl.cache import cached_get, is_json
from epl.db import log_ingest, upsert
from epl.teams import canon, make_match_id

log = logging.getLogger(__name__)

BASE = "https://v3.football.api-sports.io"


class BudgetExceeded(RuntimeError):
    pass


class ApiFootball:
    def __init__(self, con, key: str | None = None):
        self.con = con
        self.key = key or API_FOOTBALL_KEY
        if not self.key:
            raise RuntimeError("API_FOOTBALL_KEY not set (free key: https://dashboard.api-football.com/register)")

    def calls_today(self) -> int:
        row = self.con.execute("SELECT calls FROM api_budget WHERE api='api-football' AND day=?",
                               [date.today()]).fetchone()
        return int(row[0]) if row else 0

    def _spend(self) -> None:
        used = self.calls_today()
        if used >= API_FOOTBALL_DAILY_LIMIT - API_FOOTBALL_SAFETY_MARGIN:
            raise BudgetExceeded(f"API-Football budget reached ({used} calls today)")
        self.con.execute("DELETE FROM api_budget WHERE api='api-football' AND day=?", [date.today()])
        self.con.execute("INSERT INTO api_budget VALUES ('api-football', ?, ?)", [date.today(), used + 1])

    def get(self, path: str, params: dict, ttl_hours: float):
        resp = cached_get(f"{BASE}/{path}", params=params, headers={"x-apisports-key": self.key},
                          ttl_hours=ttl_hours, kind="api_football", min_interval=7.0,  # free tier: 10 req/min
                          on_network=self._spend, validate=is_json)
        payload = resp.json()
        if payload.get("errors"):
            log.warning("API-Football %s returned errors: %s", path, payload["errors"])
            return []
        return payload.get("response", [])

    # ---- endpoints -------------------------------------------------------------------------
    def refresh_fixture_map(self, season: str | None = None, n_next: int = 15) -> int:
        season = season or current_season()
        items = self.get("fixtures", {"league": API_FOOTBALL_LEAGUE_ID, "season": start_year_of(season),
                                      "next": n_next}, ttl_hours=6)
        rows = []
        for it in items:
            h, a = canon(it["teams"]["home"]["name"]), canon(it["teams"]["away"]["name"])
            rows.append({"af_fixture_id": int(it["fixture"]["id"]), "season": season,
                         "match_id": make_match_id(season, h, a), "home": h, "away": a,
                         "kickoff_utc": pd.to_datetime(it["fixture"]["date"], utc=True).tz_localize(None)})
        n = upsert(self.con, "api_fixtures", pd.DataFrame(rows), ["af_fixture_id"])
        log_ingest(self.con, "api-football-fixtures", season, n)
        return n

    def fetch_injuries(self, af_fixture_id: int) -> int:
        items = self.get("injuries", {"fixture": af_fixture_id}, ttl_hours=6)
        rows = [{"af_fixture_id": af_fixture_id, "team": canon(it["team"]["name"]),
                 "player_id": int(it["player"]["id"]), "player": it["player"].get("name"),
                 "type": it["player"].get("type"), "reason": it["player"].get("reason")} for it in items]
        n = upsert(self.con, "ctx_injuries", pd.DataFrame(rows), ["af_fixture_id", "player_id"])
        return n

    def fetch_lineups(self, af_fixture_id: int) -> int:
        """Lineups are normally published ~1 hour before kickoff; earlier calls return nothing."""
        items = self.get("fixtures/lineups", {"fixture": af_fixture_id}, ttl_hours=0.25)
        rows = [{"af_fixture_id": af_fixture_id, "team": canon(it["team"]["name"]),
                 "formation": it.get("formation"),
                 "start_xi": json.dumps([p["player"]["name"] for p in it.get("startXI", [])])} for it in items]
        return upsert(self.con, "ctx_lineups", pd.DataFrame(rows), ["af_fixture_id", "team"])


def ingest_context(con, days_ahead: int = 4, lineups: bool = False) -> None:
    """Refresh fixture ids, then injuries (and optionally lineups) for matches in the next few days."""
    try:
        api = ApiFootball(con)
    except RuntimeError as e:
        log.warning("Skipping API-Football: %s", e)
        return
    try:
        api.refresh_fixture_map()
        ids = [r[0] for r in con.execute(
            "SELECT af_fixture_id FROM api_fixtures WHERE kickoff_utc < now() + (? * INTERVAL 1 DAY) "
            "AND kickoff_utc > now() - INTERVAL 3 HOUR ORDER BY kickoff_utc", [days_ahead]).fetchall()]
        for fid in ids:
            api.fetch_injuries(fid)
            if lineups:
                api.fetch_lineups(fid)
    except BudgetExceeded as e:
        log.warning("%s - stopping context refresh for today", e)
