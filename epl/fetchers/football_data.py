"""football-data.co.uk: results, half-time scores, match stats, historical O/U 2.5 odds, fixtures."""
import io
import logging

import pandas as pd

from config import LEAGUE_DIV, current_season, fd_code, season_name
from epl.cache import cached_get
from epl.db import log_ingest, upsert
from epl.teams import canon, make_match_id

log = logging.getLogger(__name__)

BASE = "https://www.football-data.co.uk"
FIXTURES_URL = f"{BASE}/fixtures.csv"

STAT_COLS = {
    "HS": "h_shots", "AS": "a_shots", "HST": "h_sot", "AST": "a_sot",
    "HC": "h_corners", "AC": "a_corners", "HF": "h_fouls", "AF": "a_fouls",
    "HY": "h_yellow", "AY": "a_yellow", "HR": "h_red", "AR": "a_red",
}
ODDS_COLS = {
    "B365>2.5": "b365_o25", "B365<2.5": "b365_u25",
    "P>2.5": "pin_o25", "P<2.5": "pin_u25",
    "PC>2.5": "pinc_o25", "PC<2.5": "pinc_u25",
    "Avg>2.5": "avg_o25", "Avg<2.5": "avg_u25",
    "AvgC>2.5": "avgc_o25", "AvgC<2.5": "avgc_u25",
}
MATCH_COLS = [
    "match_id", "season", "match_date", "kickoff_utc", "home", "away", "status",
    "ft_hg", "ft_ag", "ht_hg", "ht_ag", "h2_hg", "h2_ag", "referee",
    *STAT_COLS.values(),
]


def season_url(season: str) -> str:
    return f"{BASE}/mmz4281/{fd_code(season)}/{LEAGUE_DIV}.csv"


def _int(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").astype("Int64")


def parse_matches_csv(text: str, season: str | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse a football-data CSV into (matches, odds). If season is None it is derived from the date."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().lstrip("\ufeff") for c in df.columns]
    if "Div" in df.columns:
        df = df[df["Div"] == LEAGUE_DIV]
    df = df.dropna(subset=["HomeTeam", "AwayTeam"]).copy()
    df["_date"] = pd.to_datetime(df["Date"], dayfirst=True, format="mixed", errors="coerce")
    df = df.dropna(subset=["_date"]).reset_index(drop=True)
    if df.empty:
        return pd.DataFrame(columns=MATCH_COLS), pd.DataFrame()

    out = pd.DataFrame()
    out["match_date"] = df["_date"].dt.date
    if season is None:
        out["season"] = [season_name(d.year if d.month >= 7 else d.year - 1) for d in out["match_date"]]
    else:
        out["season"] = season
    out["home"] = df["HomeTeam"].map(canon)
    out["away"] = df["AwayTeam"].map(canon)
    out["match_id"] = [make_match_id(s, h, a) for s, h, a in zip(out["season"], out["home"], out["away"])]

    # football-data kickoff times are UK local time -> store UTC.
    if "Time" in df.columns:
        ts = pd.to_datetime(df["_date"].dt.strftime("%Y-%m-%d") + " " + df["Time"].astype(str), errors="coerce")
        ts = ts.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
        out["kickoff_utc"] = ts.dt.tz_localize(None)
    else:
        out["kickoff_utc"] = pd.NaT

    for src, dst in (("FTHG", "ft_hg"), ("FTAG", "ft_ag"), ("HTHG", "ht_hg"), ("HTAG", "ht_ag")):
        out[dst] = _int(df[src]) if src in df.columns else pd.array([pd.NA] * len(df), dtype="Int64")
    out["status"] = ["FINISHED" if pd.notna(v) else "SCHEDULED" for v in out["ft_hg"]]

    out["h2_hg"] = out["ft_hg"] - out["ht_hg"]
    out["h2_ag"] = out["ft_ag"] - out["ht_ag"]
    bad = (out["h2_hg"] < 0) | (out["h2_ag"] < 0)
    if bad.any():
        log.warning("%d rows with HT goals > FT goals; setting half-time fields to NA", int(bad.sum()))
        for c in ("ht_hg", "ht_ag", "h2_hg", "h2_ag"):
            out.loc[bad, c] = pd.NA

    out["referee"] = df["Referee"] if "Referee" in df.columns else None
    for src, dst in STAT_COLS.items():
        out[dst] = _int(df[src]) if src in df.columns else pd.array([pd.NA] * len(df), dtype="Int64")

    # Odds are built from the same rows (same index) so ids always line up with `matches`.
    odds = pd.DataFrame({"match_id": out["match_id"]})
    for src, dst in ODDS_COLS.items():
        if src in df.columns:
            odds[dst] = pd.to_numeric(df[src], errors="coerce")

    out = out.drop_duplicates("match_id", keep="last")[MATCH_COLS].reset_index(drop=True)
    odds = odds.drop_duplicates("match_id", keep="last")
    value_cols = [c for c in odds.columns if c != "match_id"]
    odds = odds.dropna(subset=value_cols, how="all") if value_cols else odds.iloc[0:0]
    return out, odds.reset_index(drop=True)


def ingest(con, seasons: list[str], include_fixtures: bool = True) -> None:
    cur = current_season()
    for s in seasons:
        ttl = 6 if s == cur else 24 * 30   # finished seasons: refresh monthly at most
        resp = cached_get(season_url(s), ttl_hours=ttl, kind="football_data", min_interval=1.0)
        matches, odds = parse_matches_csv(resp.text, s)
        n = upsert(con, "matches", matches, ["match_id"])
        upsert(con, "market_odds_hist", odds, ["match_id"])
        log_ingest(con, "football-data", s, n, "cache" if resp.from_cache else "downloaded")

    if include_fixtures:
        resp = cached_get(FIXTURES_URL, ttl_hours=3, kind="football_data", min_interval=1.0)
        fx, _ = parse_matches_csv(resp.text, None)
        fx = fx[fx["status"] == "SCHEDULED"]
        if not fx.empty:
            finished = set(con.execute("SELECT match_id FROM matches WHERE status='FINISHED'").df()["match_id"])
            fx = fx[~fx["match_id"].isin(finished)]   # never overwrite a played match
        n = upsert(con, "matches", fx, ["match_id"])
        log_ingest(con, "football-data-fixtures", None, n)
