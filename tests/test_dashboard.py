import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

import config  # noqa: E402
from dashboard import logic as L  # noqa: E402
from dashboard import odds_store as OS  # noqa: E402
from epl import features as F  # noqa: E402
from epl.db import get_con, init_db, upsert  # noqa: E402
from epl.goal_model import HalfGoalModel  # noqa: E402
from epl.value import BetConfig  # noqa: E402
from scripts.export_dashboard_db import export  # noqa: E402
from test_features import synthetic  # noqa: E402

INT_COLS = ["ht_hg", "ht_ag", "h2_hg", "h2_ag", "ft_hg", "ft_ag", "h_shots", "a_shots", "h_sot", "a_sot",
            "h_corners", "a_corners", "h_yellow", "a_yellow", "h_red", "a_red"]


def build_full_db(path):
    """A small but complete database (what the pipeline would produce) from synthetic matches."""
    con = get_con(path)
    init_db(con)
    m = synthetic()
    mm = m.copy()
    mm["match_date"] = mm["match_date"].dt.date
    for c in INT_COLS:
        mm[c] = mm[c].astype("Int64")
    upsert(con, "matches", mm, ["match_id"])
    feats = F.build_features(m)
    F.save_features(con, feats)

    fin, up = m[m.status == "FINISHED"], m[m.status == "SCHEDULED"]
    pa = HalfGoalModel().fit(fin).predict_frame(up)
    rows = []
    for tgt in pa.columns:
        mk = tgt.split("_")[1].upper()
        line = float(f"{tgt[-2]}.{tgt[-1]}")
        for name, shift in (("goal_model", 0.0), ("blend", 0.01)):
            rows += [dict(match_id=mid, model=name, market=mk, line=line, p_over=float(np.clip(p + shift, 0.01, 0.99)))
                     for mid, p in zip(up["match_id"], pa[tgt])]
    upsert(con, "predictions", pd.DataFrame(rows), ["match_id", "model", "market", "line"])

    rng = np.random.default_rng(0)
    done = feats[feats.status == "FINISHED"].iloc[40:]
    oos = []
    for tgt in ("y_ft_o25", "y_1h_o05"):
        y = done[tgt].to_numpy(float)
        for name, noise in (("baseline", 0.0), ("goal_model", 0.05), ("blend", 0.04)):
            p = np.clip(np.full(len(y), np.nanmean(y)) + (rng.normal(0, noise, len(y)) if noise else 0), 0.05, 0.95)
            oos += [(a, name, tgt, float(b), float(c)) for a, b, c in zip(done["match_id"], p, y)]
    upsert(con, "oos_predictions", pd.DataFrame(oos, columns=["match_id", "model", "target", "p", "y"]),
           ["match_id", "model", "target"])
    q = np.clip(0.55 + rng.normal(0, 0.04, len(done)), 0.2, 0.8)
    odds = pd.DataFrame({"match_id": done["match_id"].to_numpy(), "b365_o25": (1 / q) / 1.05,
                         "b365_u25": (1 / (1 - q)) / 1.05, "avgc_o25": (1 / q) / 1.05, "avgc_u25": (1 / (1 - q)) / 1.05})
    upsert(con, "market_odds_hist", odds, ["match_id"])
    con.close()
    return up


@pytest.fixture(scope="module")
def slim_db(tmp_path_factory):
    d = tmp_path_factory.mktemp("dash")
    full, slim = d / "epl.duckdb", d / "dashboard.duckdb"
    up = build_full_db(full)
    export(full, slim)
    return slim, up


# ------------------------------------------------------------------ pure logic
def test_export_contains_only_dashboard_tables(slim_db):
    slim, _ = slim_db
    con = get_con(slim, read_only=True)
    names = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    con.close()
    assert {"matches", "features", "predictions", "oos_predictions", "market_odds_hist"} <= names
    assert "manual_odds" not in names and slim.stat().st_size < 5e6


def _tables(slim):
    con = get_con(slim, read_only=True)
    out = {t: con.execute(f"SELECT * FROM {t}").df() for t in ("matches", "features", "predictions",
                                                                 "oos_predictions", "market_odds_hist")}
    con.close()
    return out


def test_prob_grid_covers_all_nine_lines_and_falls_back(slim_db):
    slim, up = slim_db
    t = _tables(slim)
    mid = up["match_id"].iloc[0]
    g = L.prob_grid(t["predictions"], mid, "blend")
    assert len(g) == 9 and g["p_over"].between(0, 1).all()
    t["predictions"] = t["predictions"][~((t["predictions"].model == "blend") & (t["predictions"].market == "2H"))]
    g2 = L.prob_grid(t["predictions"], mid, "blend")
    assert set(g2.loc[g2.market == "2H", "source"]) == {"goal_model"}
    assert L.model_names(t["predictions"])[0] == "blend"


def test_value_view_flags_only_real_edges():
    grid = pd.DataFrame({"market": ["FT", "FT", "1H"], "line": [2.5, 1.5, 0.5], "p_over": [0.65, 0.80, 0.78],
                         "over_odds": [1.90, np.nan, 1.30], "under_odds": [1.95, np.nan, 3.40]})
    res = L.value_view(grid, BetConfig(min_ev=0.03), bankroll=1000)
    assert list(res["line"]) == [2.5, 0.5]                      # the blank row is ignored
    assert bool(res.loc[0, "is_bet"]) and res.loc[0, "side"] == "over"
    assert res.loc[0, "stake"] == pytest.approx(1000 * res.loc[0, "stake_frac"])
    assert not bool(res.loc[1, "is_bet"])                       # 0.78 x 1.30 - 1 = +1.4% < 3% floor


def test_odds_store_roundtrip_and_replacement(tmp_path):
    grid = pd.DataFrame({"market": ["FT", "1H"], "line": [2.5, 0.5], "over_odds": [1.9, np.nan],
                         "under_odds": [1.95, np.nan]})
    o = OS.upsert_match(OS.empty(), "s|A|B", grid, "BookX")
    assert len(o) == 1 and o.loc[0, "over_odds"] == 1.9           # rows without any price are dropped
    grid.loc[0, "over_odds"] = 2.0
    o = OS.upsert_match(o, "s|A|B", grid, "BookX")
    assert len(o) == 1 and o.loc[0, "over_odds"] == 2.0           # same match+bookmaker is replaced
    o = OS.upsert_match(o, "s|A|B", grid, "BookY")
    assert len(o) == 2                                             # another bookmaker is kept separately
    f = tmp_path / "odds.csv"
    assert OS.save(o, f) and len(OS.load(f)) == 2
    assert OS.save(o, tmp_path / "missing_dir" / "x.csv")          # creates the folder
    assert OS.load(tmp_path / "nope.csv").empty


def test_reliability_statuses():
    def cmp(lo, hi):
        return pd.DataFrame([{"who": "market (avg close, Shin)", "n": 100, "logloss": 0.67, "brier": .24,
                              "diff_vs_market": 0.0, "ci_low": np.nan, "ci_high": np.nan},
                             {"who": "m", "n": 100, "logloss": 0.68, "brier": .24, "diff_vs_market": (lo + hi) / 2,
                              "ci_low": lo, "ci_high": hi}])
    assert L.reliability(cmp(0.001, 0.01), "m")["status"] == "worse"
    assert L.reliability(cmp(-0.01, 0.01), "m")["status"] == "level"
    assert L.reliability(cmp(-0.02, -0.005), "m")["status"] == "better"
    assert L.reliability(cmp(0, 1), "other")["status"] == "unknown"


def test_team_explorer_summaries(slim_db):
    slim, _ = slim_db
    m = _tables(slim)["matches"]
    long = L.team_long(m)
    s = L.half_split_summary(long, ["A", "B"], "All")
    assert list(s["team"]) == ["A", "B", "League average"]
    league = s.iloc[-1]
    assert league["1H for"] == pytest.approx(league["1H against"])   # every goal is both for and against
    assert 0 < league["1H share of goals"] < 1
    t = L.league_split_table(long)
    assert len(t) == 8 and t["1H O0.5 %"].between(0, 100).all()
    r = L.rolling_series(long, "A", "gf_ft", 5)
    assert r["rolling"].notna().sum() > 0


# ------------------------------------------------------------------ the pages actually run
@pytest.fixture()
def app_env(slim_db, monkeypatch, tmp_path):
    slim, up = slim_db
    monkeypatch.setattr(config, "DASHBOARD_DB", slim)
    monkeypatch.setattr(config, "MANUAL_ODDS_CSV", tmp_path / "odds.csv")
    return up


def _run(page, **session):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / page), default_timeout=180)
    for k, v in session.items():
        at.session_state[k] = v
    return at.run()


def test_home_page_runs(app_env):
    at = _run("app.py")
    assert not at.exception, at.exception
    assert any("EPL Over/Under" in t.value for t in at.title)


def test_value_finder_runs_and_summarises_saved_odds(app_env):
    up = app_env
    mid = up["match_id"].iloc[0]
    saved = OS.normalise(pd.DataFrame([{"match_id": mid, "market": "FT", "line": 2.5, "over_odds": 4.0,
                                        "under_odds": 1.25, "bookmaker": "T", "entered_at": "2026-12-03"}]))
    at = _run("pages/1_Value_Finder.py", odds=saved)
    assert not at.exception, at.exception
    assert any("saved odds" in s.value.lower() for s in at.subheader)
    assert len(at.selectbox) >= 2                                   # model + match pickers
    banners = [e.value.lower() for e in list(at.warning) + list(at.info) + list(at.success)]
    assert any("closing market" in b for b in banners)                 # reliability banner is shown
    assert any("saved lines exceed" in m.value for m in at.markdown)   # value summary computed from saved odds


def test_team_explorer_runs(app_env):
    at = _run("pages/2_Team_Explorer.py")
    assert not at.exception, at.exception
    assert len(at.tabs) == 3


def test_backtest_tracker_runs(app_env):
    at = _run("pages/3_Backtest_Tracker.py")
    assert not at.exception, at.exception
    assert len(at.tabs) == 3


def test_export_handles_apostrophes_in_folder_names(tmp_path):
    folder = tmp_path / "Someone's personal things"
    folder.mkdir()
    full, slim = folder / "epl.duckdb", folder / "dashboard.duckdb"
    build_full_db(full)
    export(full, slim)
    con = get_con(slim, read_only=True)
    assert con.execute("SELECT COUNT(*) FROM matches").fetchone()[0] > 0
    con.close()
