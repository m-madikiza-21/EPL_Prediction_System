import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import check_grad

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from epl import features as F  # noqa: E402
from epl.evaluate import iter_blocks, metrics  # noqa: E402
from epl.goal_model import HalfGoalModel, _period_loss, _score_matrix, prob_over  # noqa: E402
from epl.ml_models import core_feature_columns, fit_predict  # noqa: E402
from test_features import synthetic  # noqa: E402


def simulate(n_matches=1500, seed=1, gamma=0.0):
    rng = np.random.default_rng(seed)
    teams = [f"T{i}" for i in range(10)]
    att = rng.normal(0, 0.25, 10); dfn = rng.normal(0, 0.25, 10)
    rows = []
    for k in range(n_matches):
        h, a = rng.choice(10, 2, replace=False)
        r = {"home": teams[h], "away": teams[a], "match_date": pd.Timestamp("2024-08-01") + pd.Timedelta(days=k // 5)}
        l1h, l1a = np.exp(-0.5 + 0.25 + att[h] - dfn[a]), np.exp(-0.5 + att[a] - dfn[h])
        r["ht_hg"], r["ht_ag"] = rng.poisson(l1h), rng.poisson(l1a)
        s = np.clip(r["ht_hg"] - r["ht_ag"], -2, 2)
        l2h, l2a = np.exp(-0.2 + 0.25 + att[h] - dfn[a] + gamma * s), np.exp(-0.2 + att[a] - dfn[h] - gamma * s)
        r["h2_hg"], r["h2_ag"] = rng.poisson(l2h), rng.poisson(l2a)
        rows.append(r)
    return pd.DataFrame(rows), att - dfn, teams


def test_gradient_is_correct():
    rng = np.random.default_rng(0)
    n, m = 5, 60
    hi, ai = rng.integers(0, n, m), rng.integers(0, n, m)
    gh, ga, w = rng.poisson(1, m).astype(float), rng.poisson(1, m).astype(float), rng.uniform(0.3, 1, m)
    x0 = rng.normal(0, 0.1, 2 + 2 * n)
    args = (hi, ai, gh, ga, w, n, 2.0)
    err = check_grad(lambda x: _period_loss(x, *args)[0], lambda x: _period_loss(x, *args)[1], x0)
    assert err < 1e-4


def test_recovers_team_strength_and_game_state():
    d, truth, teams = simulate(gamma=0.15)
    gm = HalfGoalModel(half_life_days=10_000, ridge=1.0).fit(d)
    est = np.array([gm.par["1h"]["att"][t] - gm.par["1h"]["dfn"][t] for t in teams])
    assert np.corrcoef(est, truth)[0, 1] > 0.8
    assert 0.03 < gm.gamma < 0.3                      # true value 0.15
    assert gm.par["1h"]["ha"] > 0 and gm.par["2h"]["ha"] > 0


def test_probabilities_are_valid_and_monotone():
    d, _, _ = simulate(600)
    gm = HalfGoalModel().fit(d)
    p = gm.predict_frame(pd.DataFrame({"home": ["T1", "T2", "NEW"], "away": ["T3", "T4", "T1"]}))
    assert ((p >= 0) & (p <= 1)).all().all()          # unseen team 'NEW' is handled
    for h in ("1h", "2h", "ft"):
        assert (p[f"y_{h}_o05"] >= p[f"y_{h}_o15"]).all() and (p[f"y_{h}_o15"] >= p[f"y_{h}_o25"]).all()
    assert (p["y_ft_o25"] >= p["y_1h_o25"]).all()
    t1, t2, tf = gm.distributions("T1", "T3")
    assert t1.sum() == pytest.approx(1) and t2.sum() == pytest.approx(1) and tf.sum() == pytest.approx(1)


def test_exact_enumeration_matches_monte_carlo():
    d, _, _ = simulate(gamma=0.2)
    gm = HalfGoalModel(use_game_state=True).fit(d)
    gm.par["2h"]["rho"] = 0.0                          # MC samples the 2H as plain Poisson
    _, t2, tf = gm.distributions("T1", "T2")
    mc = gm.monte_carlo("T1", "T2", n=300_000)
    assert prob_over(tf, 2.5) == pytest.approx(mc["ft_o25"], abs=0.01)


def test_dixon_coles_matrix_normalised():
    P = _score_matrix(1.3, 1.1, -0.1, 10)
    assert P.sum() == pytest.approx(1) and (P >= 0).all()


def test_metrics_sanity():
    y = np.array([1, 0, 1, 0, 1, 1, 0, 0] * 10, float)
    perfect = metrics(y, np.where(y == 1, 0.999, 0.001))
    base = metrics(y, np.full_like(y, y.mean()))
    assert perfect["brier"] < 0.001 and perfect["auc"] == 1 and perfect["nmcc"] == pytest.approx(1)
    assert base["brier_skill"] == pytest.approx(0, abs=1e-9)


def test_walk_forward_blocks_never_train_on_the_future():
    m = synthetic()
    dates = m["match_date"].sort_values().reset_index(drop=True)
    n_blocks = 0
    for t0, tr, te in iter_blocks(dates, min_train=40, block_days=28):
        assert dates[tr].max() < t0 <= dates[te].min()
        assert len(set(tr) & set(te)) == 0
        n_blocks += 1
    assert n_blocks > 3


def test_ml_models_run_and_return_probabilities():
    f = F.build_features(synthetic())
    fin = f[(f.status == "FINISHED") & f.f_home_n_prior.ge(5) & f.f_away_n_prior.ge(5)]
    cols = core_feature_columns(f)
    assert 20 < len(cols) < 80 and not any("odds" in c for c in cols)
    tr, te = fin.iloc[:-20], fin.iloc[-20:]
    out = fit_predict(tr[cols].to_numpy(float), tr["y_ft_o25"].to_numpy(float), te[cols].to_numpy(float))
    assert set(out) == {"lr", "rf", "xgb", "lgbm", "vote", "stack"}
    assert all(len(p) == 20 and ((p > 0) & (p < 1)).all() for p in out.values())
    flat = fit_predict(tr[cols].to_numpy(float), np.ones(len(tr)), te[cols].to_numpy(float), ["lr"])
    assert flat["lr"].tolist() == [1.0] * 20           # single-class training -> base-rate fallback
