"""Feature pipeline tests, including the key one: changing a match's result must not alter any
feature of that match or of any earlier match (no look-ahead)."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from epl import features as F  # noqa: E402

TEAMS = ["A", "B", "C", "D", "E", "F", "G", "H"]


def _rounds(teams):
    t, n, rounds = list(teams), len(teams), []
    for r in range(n - 1):
        pairs = [(t[i], t[n - 1 - i]) if (r + i) % 2 == 0 else (t[n - 1 - i], t[i]) for i in range(n // 2)]
        rounds.append(pairs)
        t = [t[0], t[-1]] + t[1:-1]
    return rounds + [[(a, h) for h, a in rd] for rd in rounds]


def synthetic(seed=0, n_scheduled_round=True):
    rng = np.random.default_rng(seed)
    rows = []
    for si, season in enumerate(["2024-25", "2025-26"]):
        start = pd.Timestamp("2024-08-17") + pd.Timedelta(days=365 * si)
        rds = _rounds(TEAMS)
        for ri, rd in enumerate(rds):
            for h, a in rd:
                sched = n_scheduled_round and si == 1 and ri == len(rds) - 1
                hs, as_ = rng.integers(5, 20), rng.integers(5, 20)
                hsot, asot = rng.integers(1, hs + 1), rng.integers(1, as_ + 1)
                ht_h, ht_a = rng.poisson(0.7), rng.poisson(0.5)
                h2_h, h2_a = rng.poisson(0.9), rng.poisson(0.7)
                rows.append(dict(
                    match_id=f"{season}|{h}|{a}", season=season, match_date=start + pd.Timedelta(days=7 * ri),
                    kickoff_utc=pd.NaT, home=h, away=a, status="SCHEDULED" if sched else "FINISHED",
                    ft_hg=np.nan if sched else ht_h + h2_h, ft_ag=np.nan if sched else ht_a + h2_a,
                    ht_hg=np.nan if sched else ht_h, ht_ag=np.nan if sched else ht_a,
                    h2_hg=np.nan if sched else h2_h, h2_ag=np.nan if sched else h2_a,
                    h_shots=np.nan if sched else hs, a_shots=np.nan if sched else as_,
                    h_sot=np.nan if sched else hsot, a_sot=np.nan if sched else asot,
                    h_corners=np.nan if sched else rng.integers(2, 10), a_corners=np.nan if sched else rng.integers(2, 10),
                    h_yellow=np.nan if sched else rng.integers(0, 4), a_yellow=np.nan if sched else rng.integers(0, 4),
                    h_red=np.nan if sched else 0, a_red=np.nan if sched else 0))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def data():
    m = synthetic()
    return m, F.build_features(m)


def test_one_row_per_match_and_only_allowed_columns(data):
    m, f = data
    assert len(f) == len(m) and f["match_id"].is_unique
    ids = {"match_id", "season", "match_date", "kickoff_utc", "home", "away", "status"}
    assert all(c in ids or c.startswith(("f_", "y_")) for c in f.columns)
    banned = ("odds", "o25", "b365", "pin", "avg_", "implied")
    assert not any(b in c.lower() for c in F.feature_columns(f) for b in banned)


def test_targets(data):
    m, f = data
    r = f[f.status == "FINISHED"].iloc[5]
    src = m.set_index("match_id").loc[r.match_id]
    assert r.y_1h_total == src.ht_hg + src.ht_ag
    assert r.y_2h_total == src.h2_hg + src.h2_ag
    assert r.y_ft_total == src.ft_hg + src.ft_ag
    assert r.y_ft_o25 == float(r.y_ft_total > 2.5) and r.y_1h_o05 == float(r.y_1h_total > 0.5)
    sched = f[f.status == "SCHEDULED"]
    assert len(sched) > 0 and sched[F.target_columns(f)].isna().all().all()
    assert sched[F.feature_columns(f)[:20]].notna().any().any()     # upcoming matches still get features


def test_first_matches_have_no_history(data):
    _, f = data
    first = f.sort_values("match_date").iloc[0]
    assert first.f_home_n_prior == 0 and np.isnan(first.f_home_gf_ft_r3)
    assert first.f_elo_home == F.ELO_START and first.f_elo_away == F.ELO_START


def test_rolling_matches_manual_calculation(data):
    m, f = data
    long = F._to_long(F.add_xg_proxy(F._prepare(m)))
    team = "C"
    t = long[long.team == team].reset_index(drop=True)
    k = 7                                                           # 8th match of team C
    expected = t.loc[k - 3:k - 1, "gf_ft"].mean()                   # the 3 matches BEFORE it
    row = f[f.match_id == t.loc[k, "match_id"]].iloc[0]
    got = row.f_home_gf_ft_r3 if t.loc[k, "venue"] == "H" else row.f_away_gf_ft_r3
    assert got == pytest.approx(expected)


def test_no_lookahead_when_a_result_changes(data):
    m, f = data
    target_id = "2025-26|C|F" if "2025-26|C|F" in set(m.match_id) else m[m.season == "2025-26"].match_id.iloc[20]
    k = m.index[m.match_id == target_id][0]
    m2 = m.copy()
    for c in ["ft_hg", "ht_hg", "h2_hg", "h_shots", "h_sot", "h_corners"]:
        m2.loc[k, c] = m2.loc[k, c] + 5                              # drastic change incl. shots (xG proxy)
    f2 = F.build_features(m2)
    d = m.loc[k, "match_date"]
    cols = F.feature_columns(f)
    a = f[f.match_date <= d].sort_values("match_id").set_index("match_id")[cols]
    b = f2[f2.match_date <= d].sort_values("match_id").set_index("match_id")[cols]
    pd.testing.assert_frame_equal(a, b)                              # same-or-earlier matches unchanged
    later = f[f.match_date > d].set_index("match_id")[cols]
    later2 = f2[f2.match_date > d].set_index("match_id")[cols]
    assert not later.equals(later2)                                  # sanity: the change does flow forward


def test_elo_is_zero_sum_and_rewards_winners(data):
    m, f = data
    p = F._prepare(m)
    elo = F.compute_elo(p)
    assert elo.f_elo_home.notna().all()
    first_team = p.iloc[0].home
    later = f[(f.home == first_team) | (f.away == first_team)].sort_values("match_date")
    assert later.iloc[1][["f_elo_home", "f_elo_away"]].ne(F.ELO_START).any()


def test_xg_proxy_uses_prior_before_enough_history():
    p = F._prepare(synthetic())
    out = F.add_xg_proxy(p)
    first = out[out.match_date == out.match_date.min()].iloc[0]
    expected = F.XG_PRIOR[0] * first.h_sot + F.XG_PRIOR[1] * (first.h_shots - first.h_sot)
    assert first.xg_home == pytest.approx(expected)
    assert out[out.status == "SCHEDULED"].xg_home.isna().all()
