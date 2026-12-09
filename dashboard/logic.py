"""Pure functions behind the dashboard pages (no Streamlit imports, so they are unit-tested)."""
import numpy as np
import pandas as pd

from epl import features as F
from epl.evaluate import calibration_table
from epl.value import BetConfig, assess_frame

MARKETS = ["1H", "2H", "FT"]
LINES = [0.5, 1.5, 2.5]
MODEL_PREFERENCE = ["blend", "stack", "vote", "goal_model"]
PERIOD_LABEL = {"1H": "1st half", "2H": "2nd half", "FT": "Full time"}


# ------------------------------------------------------------------ fixtures and probabilities
def model_names(preds: pd.DataFrame) -> list[str]:
    if preds.empty:
        return []
    have = list(preds["model"].unique())
    first = [m for m in MODEL_PREFERENCE if m in have]
    return first + sorted(m for m in have if m not in first)


def upcoming_matches(matches: pd.DataFrame, preds: pd.DataFrame) -> pd.DataFrame:
    up = matches[matches["status"] == "SCHEDULED"].copy()
    if not preds.empty:
        up = up[up["match_id"].isin(set(preds["match_id"]))]
    up["match_date"] = pd.to_datetime(up["match_date"])
    up["label"] = (up["match_date"].dt.strftime("%a %d %b") + "  " + up["home"] + " v " + up["away"])
    return up.sort_values(["match_date", "kickoff_utc", "match_id"]).reset_index(drop=True)


def prob_grid(preds: pd.DataFrame, match_id: str, model: str) -> pd.DataFrame:
    """All 9 market/line probabilities for one match; goal model fills any gap."""
    p = preds[preds["match_id"] == match_id]
    pref = p[p["model"] == model].set_index(["market", "line"])["p_over"]
    fb = p[p["model"] == "goal_model"].set_index(["market", "line"])["p_over"]
    rows = []
    for mk in MARKETS:
        for ln in LINES:
            val = pref.get((mk, ln), np.nan)
            src = model
            if not np.isfinite(val):
                val, src = fb.get((mk, ln), np.nan), "goal_model"
            rows.append({"market": mk, "line": ln, "p_over": val, "source": src if np.isfinite(val) else None})
    g = pd.DataFrame(rows)
    g["fair_over_odds"] = 1 / g["p_over"]
    g["fair_under_odds"] = 1 / (1 - g["p_over"])
    return g


def overview_table(preds: pd.DataFrame, up: pd.DataFrame, model: str) -> pd.DataFrame:
    rows = []
    for r in up.itertuples():
        g = prob_grid(preds, r.match_id, model).set_index(["market", "line"])["p_over"]
        rows.append({"Match": r.label, "1H O0.5": g[("1H", 0.5)], "1H O1.5": g[("1H", 1.5)],
                     "2H O0.5": g[("2H", 0.5)], "2H O1.5": g[("2H", 1.5)],
                     "FT O1.5": g[("FT", 1.5)], "FT O2.5": g[("FT", 2.5)]})
    return pd.DataFrame(rows)


def match_context(features: pd.DataFrame, match_id: str) -> dict:
    r = features[features["match_id"] == match_id]
    if r.empty:
        return {}
    r = r.iloc[0]
    get = lambda c: (None if c not in r or pd.isna(r[c]) else float(r[c]))  # noqa: E731
    return {"temp_c": get("f_temp_c"), "precip_mm": get("f_precip_mm"), "wind_kmh": get("f_wind_kmh"),
            "humidity_pct": get("f_humidity_pct"), "rest_home": get("f_home_rest_days"),
            "rest_away": get("f_away_rest_days"), "elo_home": get("f_elo_home"), "elo_away": get("f_elo_away"),
            "xg_home_r5": get("f_home_xg_f_r5"), "xg_away_r5": get("f_away_xg_f_r5"),
            "h1share_home": get("f_home_h1share_r10"), "h1share_away": get("f_away_h1share_r10")}


def injuries_for(ctx_inj: pd.DataFrame, api_fx: pd.DataFrame, match_id: str) -> pd.DataFrame:
    if ctx_inj.empty or api_fx.empty:
        return pd.DataFrame()
    ids = api_fx.loc[api_fx["match_id"] == match_id, "af_fixture_id"]
    return ctx_inj[ctx_inj["af_fixture_id"].isin(ids)][["team", "player", "type", "reason"]].reset_index(drop=True)


# ------------------------------------------------------------------ odds grid -> value view
def odds_grid(probs: pd.DataFrame, saved: pd.DataFrame, match_id: str, bookmaker: str) -> pd.DataFrame:
    g = probs[["market", "line", "p_over"]].copy()
    s = saved[(saved["match_id"] == match_id) & (saved["bookmaker"] == bookmaker)] if len(saved) else saved
    g = g.merge(s[["market", "line", "over_odds", "under_odds"]], on=["market", "line"], how="left") if len(s) else \
        g.assign(over_odds=np.nan, under_odds=np.nan)
    g["over_odds"] = pd.to_numeric(g["over_odds"], errors="coerce")
    g["under_odds"] = pd.to_numeric(g["under_odds"], errors="coerce")
    return g


def value_view(grid: pd.DataFrame, cfg: BetConfig, bankroll: float | None = None) -> pd.DataFrame:
    """One row per market line that has at least one price entered."""
    g = grid.dropna(subset=["over_odds", "under_odds"], how="all").reset_index(drop=True)
    if g.empty:
        return g
    r = assess_frame(g, cfg, "p_over", "over_odds", "under_odds")
    r["implied_over"] = 1 / r["over_odds"]                      # raw, margin included
    r["stake"] = r["stake_frac"] * bankroll if bankroll else np.nan
    return r


# ------------------------------------------------------------------ reliability
def reliability(compare: pd.DataFrame, model: str) -> dict:
    """Summarise 'is this model better than the market?' from backtest.compare_with_market output."""
    c = compare.set_index("who")
    if model not in c.index:
        return {"status": "unknown"}
    mkt = c.loc[c.index.str.startswith("market")].iloc[0]
    row = c.loc[model]
    status = "better" if row["ci_high"] < 0 else "worse" if row["ci_low"] > 0 else "level"
    return {"status": status, "model_logloss": float(row["logloss"]), "market_logloss": float(mkt["logloss"]),
            "diff": float(row["diff_vs_market"]), "ci_low": float(row["ci_low"]), "ci_high": float(row["ci_high"]),
            "n": int(row["n"])}


def backtest_frame(oos: pd.DataFrame, matches: pd.DataFrame, odds: pd.DataFrame, model: str,
                   target: str = "y_ft_o25") -> pd.DataFrame:
    o = oos[(oos["model"] == model) & (oos["target"] == target)]
    m = matches[["match_id", "match_date", "home", "away"]]
    out = o.merge(m, on="match_id").merge(odds, on="match_id")
    return out.sort_values(["match_date", "match_id"]).reset_index(drop=True)


def calibration_points(oos: pd.DataFrame, model: str, target: str, bins: int = 8) -> pd.DataFrame:
    g = oos[(oos["model"] == model) & (oos["target"] == target)]
    return calibration_table(g["y"], g["p"], bins) if len(g) >= bins * 5 else pd.DataFrame()


# ------------------------------------------------------------------ team explorer
def team_long(matches: pd.DataFrame) -> pd.DataFrame:
    """One row per team per played match with goals by half and the shot-based xG proxy."""
    m = F.add_xg_proxy(F._prepare(matches[matches["status"] == "FINISHED"]))
    long = F._to_long(m).merge(m[["match_id", "season"]], on="match_id")
    return long.sort_values(["team", "match_date", "match_id"]).reset_index(drop=True)


def half_split_summary(long: pd.DataFrame, teams: list[str], venue: str = "All", last_n: int | None = None) -> pd.DataFrame:
    """Average goals for/against per half for the chosen teams plus the league average."""
    def agg(df, name):
        return {"team": name, "matches": len(df),
                "1H for": df["gf_1h"].mean(), "1H against": df["ga_1h"].mean(),
                "2H for": df["gf_2h"].mean(), "2H against": df["ga_2h"].mean(),
                "1H share of goals": df["tot_1h"].sum() / df["tot_ft"].sum() if df["tot_ft"].sum() else np.nan,
                "xG proxy for": df["xg_f"].mean(), "xG proxy against": df["xg_a"].mean()}
    v = long if venue == "All" else long[long["venue"] == ("H" if venue == "Home" else "A")]
    rows = []
    for t in teams:
        d = v[v["team"] == t]
        rows.append(agg(d.tail(last_n) if last_n else d, t))
    rows.append(agg(v, "League average"))
    return pd.DataFrame(rows)


def league_split_table(long: pd.DataFrame, last_n: int | None = None) -> pd.DataFrame:
    rows = []
    for t, d in long.groupby("team"):
        d = d.tail(last_n) if last_n else d
        rows.append({"Team": t, "Matches": len(d),
                     "1H GF": d["gf_1h"].mean(), "1H GA": d["ga_1h"].mean(),
                     "2H GF": d["gf_2h"].mean(), "2H GA": d["ga_2h"].mean(),
                     "1H share": d["tot_1h"].sum() / d["tot_ft"].sum(),
                     "1H O0.5 %": (d["tot_1h"] > 0.5).mean() * 100,
                     "2H O1.5 %": ((d["gf_2h"] + d["ga_2h"]) > 1.5).mean() * 100,
                     "FT O2.5 %": (d["tot_ft"] > 2.5).mean() * 100,
                     "xG proxy diff": (d["xg_f"] - d["xg_a"]).mean()})
    return pd.DataFrame(rows).sort_values("Team").reset_index(drop=True)


def rolling_series(long: pd.DataFrame, team: str, col: str, window: int, venue: str = "All") -> pd.DataFrame:
    d = long[long["team"] == team]
    if venue != "All":
        d = d[d["venue"] == ("H" if venue == "Home" else "A")]
    d = d.sort_values("match_date")[["match_date", col]].copy()
    d["rolling"] = d[col].rolling(window, min_periods=max(2, window // 2)).mean()
    return d.reset_index(drop=True)
