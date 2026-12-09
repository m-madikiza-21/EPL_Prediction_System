"""Offline tests: no network needed. Run with: pytest -q"""
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config  # noqa: E402
from epl.db import get_con, init_db, upsert  # noqa: E402
from epl.fetchers import football_data, understat, weather  # noqa: E402
from epl.teams import canon  # noqa: E402

FD_CSV = """Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,FTR,HTHG,HTAG,HTR,Referee,HS,AS,HST,AST,HF,AF,HC,AC,HY,AY,HR,AR,B365>2.5,B365<2.5,PC>2.5,PC<2.5
E0,15/08/2025,20:00,Liverpool,Bournemouth,4,2,H,1,0,H,M Oliver,22,9,8,3,10,12,7,3,1,2,0,0,1.5,2.7,1.52,2.6
E0,16/08/2025,12:30,Man United,Arsenal,0,1,A,0,0,D,A Taylor,10,15,2,5,11,9,5,6,2,1,0,0,2.0,1.8,2.05,1.78
E0,17/08/2025,15:00,Nott'm Forest,Brentford,3,1,H,2,0,H,S Attwell,8,10,4,3,9,11,3,4,1,1,0,0,1.9,1.9,,
,,,,,,,,,,,,,,,,,,,,,,,,,,,
"""

FD_FIXTURES = """Div,Date,Time,HomeTeam,AwayTeam,Referee
E0,06/12/2026,16:30,Man City,Tottenham,
E0,16/08/2025,12:30,Man United,Arsenal,A Taylor
"""


@pytest.fixture()
def con(tmp_path):
    c = get_con(tmp_path / "t.duckdb")
    init_db(c)
    return c


def test_season_helpers():
    assert config.current_season(date(2026, 12, 2)) == "2026-27"
    assert config.current_season(date(2027, 3, 1)) == "2026-27"
    assert config.season_list(5, date(2026, 12, 2))[0] == "2021-22"
    assert config.fd_code("2025-26") == "2526"


def test_team_aliases():
    assert canon("Manchester City") == "Man City"
    assert canon("Nottingham Forest") == "Nott'm Forest"
    assert canon("Wolverhampton Wanderers") == "Wolves"
    assert canon("ManUnited") == "Man United"


def test_parse_football_data():
    m, o = football_data.parse_matches_csv(FD_CSV, "2025-26")
    assert len(m) == 3
    liv = m[m.home == "Liverpool"].iloc[0]
    assert (liv.ft_hg, liv.ht_hg, liv.h2_hg) == (4, 1, 3)        # 2H goals = FT - HT
    assert (liv.ft_ag, liv.ht_ag, liv.h2_ag) == (2, 0, 2)
    assert liv.status == "FINISHED"
    assert str(liv.kickoff_utc) == "2025-08-15 19:00:00"        # 20:00 BST -> 19:00 UTC
    assert set(m.match_id) == {"2025-26|Liverpool|Bournemouth", "2025-26|Man United|Arsenal",
                               "2025-26|Nott'm Forest|Brentford"}
    assert len(o) == 3 and o.set_index("match_id").loc["2025-26|Liverpool|Bournemouth", "pinc_o25"] == 1.52


def test_odds_never_in_matches_table(con):
    cols = {r[0] for r in con.execute("DESCRIBE matches").fetchall()}
    assert not any("o25" in c or "odds" in c for c in cols)


def test_upsert_idempotent_and_fixtures_do_not_overwrite_results(con, monkeypatch):
    m, o = football_data.parse_matches_csv(FD_CSV, "2025-26")
    upsert(con, "matches", m, ["match_id"])
    upsert(con, "matches", m, ["match_id"])                        # twice -> still 3 rows
    assert con.execute("SELECT COUNT(*) FROM matches").fetchone()[0] == 3

    class R:  # fake cached_get response
        text, from_cache = FD_FIXTURES, True
    monkeypatch.setattr(football_data, "cached_get", lambda *a, **k: R())
    monkeypatch.setattr(football_data, "season_url", lambda s: "x")
    football_data.ingest(con, [], include_fixtures=True)
    status = dict(con.execute("SELECT match_id, status FROM matches").fetchall())
    assert status["2025-26|Man United|Arsenal"] == "FINISHED"      # not clobbered by fixtures.csv
    assert status["2026-27|Man City|Tottenham"] == "SCHEDULED"


def test_understat_parsing_and_half_xg_view(con):
    league = {"dates": [{"id": "101", "isResult": True, "h": {"title": "Liverpool"},
                         "a": {"title": "Bournemouth"}, "goals": {"h": "4", "a": "2"},
                         "xG": {"h": "2.9", "a": "1.1"}, "datetime": "2025-08-15 20:00:00"}]}
    um = understat.parse_league_data(league, "2025-26")
    assert um.iloc[0].match_id == "2025-26|Liverpool|Bournemouth"
    upsert(con, "understat_matches", um, ["us_match_id"])

    shots = {"shots": {"h": [{"id": "1", "minute": "10", "xG": "0.5", "result": "Goal", "h_team": "Liverpool"},
                             {"id": "2", "minute": "60", "xG": "0.25", "result": "SavedShot", "h_team": "Liverpool"}],
                       "a": [{"id": "3", "minute": "44", "xG": "0.1", "result": "MissedShots", "a_team": "Bournemouth"}]}}
    upsert(con, "understat_shots", understat.parse_shots(101, shots), ["us_shot_id"])
    v = con.execute("SELECT team_side, xg_1h, xg_2h FROM v_understat_half_xg ORDER BY team_side").fetchall()
    assert v == [("a", 0.1, 0.0), ("h", 0.5, 0.25)]

    with pytest.raises(ValueError):
        understat.parse_league_data({"unexpected": 1}, "2025-26")


def test_weather_window_and_source_selection():
    idx = pd.date_range("2025-08-15 17:00", periods=6, freq="h")
    h = pd.DataFrame({"temp_c": [10, 12, 14, 16, 18, 20], "humidity_pct": [80] * 6,
                      "precip_mm": [0.0, 0.5, 0.5, 0.0, 0.0, 0.0], "wind_kmh": [10, 12, 14, 16, 18, 20],
                      "source": "archive"}, index=idx)
    w = weather.weather_at(h, pd.Timestamp("2025-08-15 18:05"))   # rounds to 18:00; uses 18:00 and 19:00
    assert w["temp_c"] == 13.0 and w["precip_mm"] == 1.0 and w["wind_kmh"] == 13.0
    assert weather.weather_at(h, pd.Timestamp("2025-08-20 18:00")) is None


def test_cache_rejects_and_heals_bad_bodies(tmp_path, monkeypatch):
    from epl import cache

    monkeypatch.setattr(cache, "RAW_DIR", tmp_path)
    monkeypatch.setattr(cache.time, "sleep", lambda *_: None)

    class FakeResp:
        def __init__(self, body): self.status_code, self.content, self.headers, self.url = 200, body, {}, "u"

    bodies = iter([b"", b"<html>blocked</html>", b'{"ok": 1}'])
    monkeypatch.setattr(cache.requests, "get", lambda *a, **k: FakeResp(next(bodies)))
    r = cache.cached_get("http://x", kind="t", validate=cache.is_json, retries=3)
    assert r.json() == {"ok": 1} and not r.from_cache          # bad bodies retried, not cached

    f = cache._cache_file("http://x", None, "t")
    f.write_text("<html>poisoned</html>")                        # simulate an old poisoned cache
    monkeypatch.setattr(cache.requests, "get", lambda *a, **k: FakeResp(b'{"ok": 2}'))
    assert cache.cached_get("http://x", kind="t", validate=cache.is_json).json() == {"ok": 2}


def test_hull_known():
    assert canon("Hull City") == "Hull"
