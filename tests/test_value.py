import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epl import backtest as B  # noqa: E402
from epl.db import get_con, init_db  # noqa: E402
from epl.value import (BetConfig, assess, devig_proportional, devig_shin, evaluate_manual_odds,  # noqa: E402
                       expected_value, kelly_full, overround, stake_fraction)


def test_devig_methods():
    o, u = 1.50, 2.70                                   # favourite = over
    prop, shin = devig_proportional(o, u), devig_shin(o, u)
    assert 0 < prop < 1 and 0 < shin < 1
    assert overround(o, u) == pytest.approx(1 / 1.5 + 1 / 2.7 - 1)
    assert shin > prop                                  # Shin puts more of the margin on the longshot
    assert devig_shin(2.0, 2.0) == pytest.approx(0.5)
    assert devig_shin(2.1, 1.9) + (1 - devig_shin(2.1, 1.9)) == pytest.approx(1)


def test_ev_and_kelly():
    assert expected_value(0.6, 2.0) == pytest.approx(0.2)
    assert kelly_full(0.6, 2.0) == pytest.approx(0.2)           # (0.6*2-1)/(2-1)
    assert kelly_full(0.4, 2.0) == 0.0                           # negative edge -> no bet
    cfg = BetConfig(kelly_fraction=0.25, max_stake_frac=0.03)
    assert stake_fraction(0.6, 2.0, cfg) == pytest.approx(0.03)  # 0.25*0.2=0.05 capped to 0.03
    assert stake_fraction(0.52, 2.0, cfg) == pytest.approx(0.01) # 0.25*0.04


def test_assess_chooses_the_right_side_and_respects_threshold():
    a = assess(0.65, 1.90, 1.95)                                 # model likes the over
    assert a["side"] == "over" and a["is_bet"] and a["ev"] == pytest.approx(0.65 * 1.9 - 1)
    b = assess(0.35, 1.90, 1.95)                                 # model likes the under
    assert b["side"] == "under" and b["is_bet"]
    c = assess(0.52, 1.90, 1.95, BetConfig(min_ev=0.03))         # tiny edge -> no bet
    assert not c["is_bet"] and c["stake_frac"] == 0.0
    d = assess(0.65, 1.90, None)                                 # only over price known
    assert d["side"] == "over" and np.isnan(d["ev_under"]) and np.isnan(d["margin"])


def _synthetic_market(n=6000, margin=0.04, seed=0):
    """Outcomes follow true_p, but the bookmaker prices off a noisy estimate q plus a margin, so
    someone who knows true_p has a genuine (but margin-eroded) edge on the mispriced games."""
    rng = np.random.default_rng(seed)
    true_p = rng.uniform(0.35, 0.75, n)
    y = (rng.uniform(size=n) < true_p).astype(float)
    q = np.clip(true_p + rng.normal(0, 0.05, n), 0.05, 0.95)
    o, u = (1 / q) / (1 + margin), (1 / (1 - q)) / (1 + margin)
    return pd.DataFrame({"match_id": [f"m{i}" for i in range(n)],
                         "match_date": pd.Timestamp("2022-01-01") + pd.to_timedelta(np.arange(n) // 5, "D"),
                         "home": "H", "away": "A", "y": y, "true_p": true_p,
                         "b365_o25": o, "b365_u25": u, "avgc_o25": o, "avgc_u25": u})


def test_engine_makes_money_with_true_probabilities_and_loses_to_the_margin_without_edge():
    df = _synthetic_market()
    oracle = df.assign(p=df["true_p"])
    _, s = B.simulate(B.build_bets(oracle, "b365", BetConfig(min_ev=0.0)))
    assert s["flat_roi"] > 0 and s["roi_ci_low"] > 0               # genuine edge is detected
    market = df.assign(p=[B.fair_over(a, b) for a, b in zip(df.b365_o25, df.b365_u25)])
    _, s2 = B.simulate(B.build_bets(market, "b365", BetConfig(min_ev=0.0)))
    assert s2["n_bets"] == 0 or s2["flat_roi"] < 0.01              # copying the market cannot beat its margin
    noise = df.assign(p=np.clip(df["true_p"] + np.random.default_rng(3).normal(0, 0.10, len(df)), 0.05, 0.95))
    _, s3 = B.simulate(B.build_bets(noise, "b365", BetConfig(min_ev=0.03)))
    assert s3["flat_roi"] < s["flat_roi"]                          # noisy model is much worse than oracle


def test_market_comparison_ranks_oracle_above_noise():
    df = _synthetic_market(2000)
    f_good = df.assign(p=df["true_p"])
    f_bad = df.assign(p=np.clip(df["true_p"] + np.random.default_rng(1).normal(0, 0.15, len(df)), 0.05, 0.95))
    cmp = B.compare_with_market({"oracle": f_good, "noisy": f_bad}, n_boot=300).set_index("who")
    assert cmp.loc["oracle", "logloss"] < cmp.loc["noisy", "logloss"]
    assert cmp.loc["noisy", "diff_vs_market"] > 0


def test_kelly_bankroll_and_drawdown_are_consistent():
    bets = pd.DataFrame({"match_date": pd.to_datetime(["2022-01-01", "2022-01-02", "2022-01-03"]),
                         "odds": [2.0, 2.0, 2.0], "won": [True, False, True], "ev": [.1] * 3,
                         "stake_frac": [0.1] * 3, "clv": [0.0] * 3})
    b, s = B.simulate(bets, bankroll0=100)
    assert b["pnl_kelly"].tolist() == pytest.approx([10.0, -11.0, 9.9])
    assert s["kelly_final"] == pytest.approx(108.9)
    assert s["kelly_max_dd"] == pytest.approx(0.1)                # 110 -> 99


def test_manual_odds_are_joined_to_predictions(tmp_path):
    con = get_con(tmp_path / "v.duckdb")
    init_db(con)
    con.execute("INSERT INTO predictions VALUES ('s|A|B','blend','1H',0.5,0.80,now()), "
                "('s|A|B','goal_model','1H',0.5,0.78,now()), ('s|A|B','goal_model','2H',1.5,0.40,now())")
    con.execute("INSERT INTO manual_odds (match_id, market, line, over_odds, under_odds, bookmaker) VALUES "
                "('s|A|B','1H',0.5,1.40,3.10,'x'), ('s|A|B','2H',1.5,2.80,1.45,'x')")
    out = evaluate_manual_odds(con, "blend").set_index("market")
    assert out.loc["1H", "model"] == "blend" and out.loc["1H", "p_over"] == pytest.approx(0.80)
    assert out.loc["2H", "model"] == "goal_model"                 # falls back when blend has no 2H row
    assert out.loc["1H", "ev_over"] == pytest.approx(0.80 * 1.40 - 1)


def test_vectorised_bet_builder_matches_row_by_row_assess():
    df = _synthetic_market(800, seed=5)
    df = df.assign(p=np.clip(df["true_p"] + np.random.default_rng(9).normal(0, 0.08, len(df)), 0.05, 0.95))
    cfg = BetConfig(min_ev=0.02, kelly_fraction=0.25, max_stake_frac=0.03)
    fast = B.build_bets(df, "b365", cfg).set_index("match_id")
    rows = {}
    for _, r in df.iterrows():
        a = assess(r["p"], r["b365_o25"], r["b365_u25"], cfg)
        if a["is_bet"]:
            rows[r["match_id"]] = a
    assert set(fast.index) == set(rows)
    for mid, a in rows.items():
        assert fast.loc[mid, "side"] == a["side"]
        assert fast.loc[mid, "ev"] == pytest.approx(a["ev"])
        assert fast.loc[mid, "stake_frac"] == pytest.approx(a["stake_frac"])
        assert fast.loc[mid, "edge"] == pytest.approx(a["edge"])
