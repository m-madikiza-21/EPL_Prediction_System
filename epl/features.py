"""Phase 3: leakage-free, strictly pre-match feature engineering.

Output: one row per match (played and upcoming) with
  * f_*  pre-match features   (the ONLY columns a model may read as inputs)
  * y_*  targets              (NaN for upcoming matches)

Leakage rules enforced here (and tested in tests/test_features.py):
  1. Every rolling stat is shifted by one match within its group, so a match never sees itself.
  2. Elo is the rating BEFORE the match; ratings update only after it.
  3. The xG proxy's coefficients for a match are fitted only on matches before that match's
     28-day block, so no result ever influences its own or earlier features.
  4. Bookmaker odds are never read here (they live in separate tables).
"""
import logging

import numpy as np
import pandas as pd
from scipy.optimize import nnls

log = logging.getLogger(__name__)

WINDOWS = (3, 5, 10)          # all-venue rolling windows (last N matches, any ground)
VENUE_WINDOWS = (5,)          # home-only for the home side / away-only for the away side
MIN_PERIODS = {3: 2, 5: 3, 10: 5}
LINES = (0.5, 1.5, 2.5)
PERIODS = {"1h": ("ht_hg", "ht_ag"), "2h": ("h2_hg", "h2_ag"), "ft": ("ft_hg", "ft_ag")}

# for/against per-team metrics (suffix _f = for, _a = against)
METRICS = ["gf_1h", "ga_1h", "gf_2h", "ga_2h", "gf_ft", "ga_ft",
           "shots_f", "shots_a", "sot_f", "sot_a", "corn_f", "corn_a",
           "yel_f", "red_f", "xg_f", "xg_a"]

NUMERIC_COLS = ["ft_hg", "ft_ag", "ht_hg", "ht_ag", "h2_hg", "h2_ag",
                "h_shots", "a_shots", "h_sot", "a_sot", "h_corners", "a_corners",
                "h_yellow", "a_yellow", "h_red", "a_red"]

# Elo (club-football convention)
ELO_K, ELO_HFA, ELO_START, ELO_START_PROMOTED = 20.0, 65.0, 1500.0, 1450.0

# xG proxy: goals ~ a*SOT + b*(off-target shots) + c*corners, fitted by non-negative least squares
XG_PRIOR = np.array([0.30, 0.04, 0.0])
XG_BLOCK_DAYS, XG_MIN_ROWS = 28, 300


# --------------------------------------------------------------------------- helpers
def _prepare(m: pd.DataFrame) -> pd.DataFrame:
    m = m.copy()
    m["match_date"] = pd.to_datetime(m["match_date"])
    if "kickoff_utc" not in m:
        m["kickoff_utc"] = pd.NaT
    m["kickoff_utc"] = pd.to_datetime(m["kickoff_utc"])
    for c in NUMERIC_COLS:
        m[c] = pd.to_numeric(m[c], errors="coerce").astype(float) if c in m else np.nan
    return m.sort_values(["match_date", "kickoff_utc", "match_id"]).reset_index(drop=True)


def _design(shots, sot, corners) -> np.ndarray:
    off = np.clip(shots - sot, 0, None)
    return np.column_stack([sot, off, corners])


def add_xg_proxy(m: pd.DataFrame) -> pd.DataFrame:
    """Shot-based expected-goals proxy (NOT real xG). Coefficients refit every 28 days on past data."""
    m = m.copy()
    cols = ["h_shots", "a_shots", "h_sot", "a_sot", "h_corners", "a_corners"]
    has = m[cols].notna().all(axis=1) & m["ft_hg"].notna() & m["ft_ag"].notna()
    d0 = m["match_date"].min()
    block = (m["match_date"] - d0).dt.days // XG_BLOCK_DAYS
    m["xg_home"], m["xg_away"] = np.nan, np.nan
    for b in sorted(block.unique()):
        start = d0 + pd.Timedelta(days=int(b) * XG_BLOCK_DAYS)
        tr = m[has & (m["match_date"] < start)]
        coef = XG_PRIOR
        if 2 * len(tr) >= XG_MIN_ROWS:
            X = np.vstack([_design(tr.h_shots, tr.h_sot, tr.h_corners),
                           _design(tr.a_shots, tr.a_sot, tr.a_corners)])
            y = np.concatenate([tr.ft_hg, tr.ft_ag])
            coef, _ = nnls(X, y)
        idx = (block == b) & has
        sub = m[idx]
        m.loc[idx, "xg_home"] = _design(sub.h_shots, sub.h_sot, sub.h_corners) @ coef
        m.loc[idx, "xg_away"] = _design(sub.a_shots, sub.a_sot, sub.a_corners) @ coef
    return m


def compute_elo(m: pd.DataFrame) -> pd.DataFrame:
    """Pre-match Elo for every match (m must be sorted by date). Updates only from finished matches."""
    first_season = m["season"].min()
    ratings: dict[str, float] = {}
    out = []
    for r in m.itertuples():
        for t in (r.home, r.away):
            ratings.setdefault(t, ELO_START if r.season == first_season else ELO_START_PROMOTED)
        rh, ra = ratings[r.home], ratings[r.away]
        out.append((r.match_id, rh, ra))
        if pd.notna(r.ft_hg) and pd.notna(r.ft_ag):
            exp_h = 1.0 / (1.0 + 10 ** (-(rh + ELO_HFA - ra) / 400.0))
            s_h = 1.0 if r.ft_hg > r.ft_ag else 0.5 if r.ft_hg == r.ft_ag else 0.0
            gd = abs(r.ft_hg - r.ft_ag)
            mult = 1.0 if gd <= 1 else 1.5 if gd == 2 else (11 + gd) / 8
            delta = ELO_K * mult * (s_h - exp_h)
            ratings[r.home] += delta
            ratings[r.away] -= delta
    return pd.DataFrame(out, columns=["match_id", "f_elo_home", "f_elo_away"])


def _to_long(m: pd.DataFrame) -> pd.DataFrame:
    def side(me, opp, venue):
        p, q = ("h", "a") if venue == "H" else ("a", "h")
        return pd.DataFrame({
            "match_id": m["match_id"], "match_date": m["match_date"], "kickoff_utc": m["kickoff_utc"],
            "team": m[me], "venue": venue,
            "gf_1h": m[f"ht_{p}g"], "ga_1h": m[f"ht_{q}g"],
            "gf_2h": m[f"h2_{p}g"], "ga_2h": m[f"h2_{q}g"],
            "gf_ft": m[f"ft_{p}g"], "ga_ft": m[f"ft_{q}g"],
            "shots_f": m[f"{p}_shots"], "shots_a": m[f"{q}_shots"],
            "sot_f": m[f"{p}_sot"], "sot_a": m[f"{q}_sot"],
            "corn_f": m[f"{p}_corners"], "corn_a": m[f"{q}_corners"],
            "yel_f": m[f"{p}_yellow"], "red_f": m[f"{p}_red"],
            "xg_f": m[f"xg_{'home' if venue == 'H' else 'away'}"],
            "xg_a": m[f"xg_{'away' if venue == 'H' else 'home'}"],
        })
    long = pd.concat([side("home", "away", "H"), side("away", "home", "A")], ignore_index=True)
    long["tot_1h"] = long["gf_1h"] + long["ga_1h"]
    long["tot_ft"] = long["gf_ft"] + long["ga_ft"]
    return long.sort_values(["team", "match_date", "kickoff_utc", "match_id"]).reset_index(drop=True)


def _roll(series: pd.Series, keys: list, w: int, mp: int, how: str = "mean") -> pd.Series:
    r = series.groupby(keys, sort=False).rolling(w, min_periods=mp)
    out = getattr(r, how)()
    return out.droplevel(list(range(len(keys)))).reindex(series.index)


def _team_features(long: pd.DataFrame) -> pd.DataFrame:
    team, venue = long["team"], long["venue"]
    cols: dict[str, pd.Series] = {}
    for met in METRICS:
        s_team = long[met].groupby(team, sort=False).shift(1)             # strictly before this match
        s_venue = long[met].groupby([team, venue], sort=False).shift(1)
        for w in WINDOWS:
            cols[f"{met}_r{w}"] = _roll(s_team, [team], w, MIN_PERIODS[w])
        for w in VENUE_WINDOWS:
            cols[f"{met}_v{w}"] = _roll(s_venue, [team, venue], w, MIN_PERIODS[w])
    # share of goals scored in the 1st half over the last 10 matches (both teams' goals)
    s1 = long["tot_1h"].groupby(team, sort=False).shift(1)
    sf = long["tot_ft"].groupby(team, sort=False).shift(1)
    num, den = _roll(s1, [team], 10, 5, "sum"), _roll(sf, [team], 10, 5, "sum")
    cols["h1share_r10"] = num / den.where(den > 0)
    # rest / fatigue proxies (league matches only: no cup or European data is available)
    rest = long.groupby("team", sort=False)["match_date"].diff().dt.days.clip(upper=14)
    cols["rest_days"] = rest
    cols["rest_avg3"] = _roll(rest, [team], 3, 1)
    cols["n_prior"] = long.groupby("team", sort=False).cumcount().astype(float)
    return pd.DataFrame(cols, index=long.index)


def add_targets(out: pd.DataFrame, m: pd.DataFrame) -> pd.DataFrame:
    for p, (a, b) in PERIODS.items():
        total = m[a] + m[b]
        out[f"y_{p}_total"] = total
        for line in LINES:
            out[f"y_{p}_o{str(line).replace('.', '')}"] = (total > line).astype(float).where(total.notna())
    return out


# --------------------------------------------------------------------------- public API
def build_features(matches: pd.DataFrame, weather: pd.DataFrame | None = None) -> pd.DataFrame:
    m = add_xg_proxy(_prepare(matches))
    long = _to_long(m)
    tf = _team_features(long)
    tf.insert(0, "venue", long["venue"])
    tf.insert(0, "match_id", long["match_id"])
    home = tf[tf["venue"] == "H"].drop(columns="venue").set_index("match_id").add_prefix("f_home_")
    away = tf[tf["venue"] == "A"].drop(columns="venue").set_index("match_id").add_prefix("f_away_")

    out = m[["match_id", "season", "match_date", "kickoff_utc", "home", "away", "status"]].copy()
    out = add_targets(out, m).set_index("match_id")
    out = out.join(home).join(away).join(compute_elo(m).set_index("match_id"))
    out["f_elo_diff"] = out["f_elo_home"] - out["f_elo_away"]
    out["f_rest_diff"] = out["f_home_rest_days"] - out["f_away_rest_days"]
    if weather is not None and not weather.empty:
        w = weather.set_index("match_id")[["temp_c", "humidity_pct", "precip_mm", "wind_kmh"]].add_prefix("f_")
        out = out.join(w)
    else:
        for c in ("temp_c", "humidity_pct", "precip_mm", "wind_kmh"):
            out[f"f_{c}"] = np.nan
    return out.reset_index()


def feature_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("f_")]


def target_columns(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith("y_")]


def load_inputs(con) -> tuple[pd.DataFrame, pd.DataFrame]:
    matches = con.execute("SELECT * FROM matches ORDER BY match_date, kickoff_utc, match_id").df()
    weather = con.execute("SELECT match_id, temp_c, humidity_pct, precip_mm, wind_kmh FROM weather").df()
    return matches, weather


def save_features(con, feats: pd.DataFrame) -> None:
    con.register("_feats_tmp", feats)
    con.execute("CREATE OR REPLACE TABLE features AS SELECT * FROM _feats_tmp")
    con.unregister("_feats_tmp")
