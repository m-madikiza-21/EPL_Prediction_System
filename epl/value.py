"""Phase 5: value-betting engine (margin removal, EV, fractional Kelly).

Works for any two-way over/under market. Odds are decimal. 'p' is always the model's P(Over).
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class BetConfig:
    min_ev: float = 0.03            # only bet when EV >= 3% (a bare EV > 0 is mostly model noise)
    kelly_fraction: float = 0.25    # quarter Kelly: model error makes full Kelly dangerous
    max_stake_frac: float = 0.03    # never stake more than 3% of bankroll on one bet
    devig: str = "shin"             # 'shin' | 'proportional'


# --------------------------------------------------------------------------- margin removal
def overround(over_odds: float, under_odds: float) -> float:
    return 1 / over_odds + 1 / under_odds - 1


def devig_proportional(over_odds: float, under_odds: float) -> float:
    """Fair P(Over) by scaling the implied probabilities to sum to 1."""
    a, b = 1 / over_odds, 1 / under_odds
    return a / (a + b)


def devig_shin(over_odds: float, under_odds: float) -> float:
    """Fair P(Over) with Shin's method: assumes a share z of insider money, solved so the
    probabilities sum to 1. Shifts more of the margin onto the longshot than proportional."""
    pi = np.array([1 / over_odds, 1 / under_odds])
    s = pi.sum()
    if s <= 1.0:
        return float(pi[0] / s)

    def total(z):
        return float(((np.sqrt(z * z + 4 * (1 - z) * pi ** 2 / s) - z) / (2 * (1 - z))).sum())

    lo, hi = 0.0, 0.9
    if total(hi) > 1:                                  # cannot solve -> fall back
        return devig_proportional(over_odds, under_odds)
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if total(mid) > 1 else (lo, mid)
    z = (lo + hi) / 2
    p = (np.sqrt(z * z + 4 * (1 - z) * pi ** 2 / s) - z) / (2 * (1 - z))
    return float(p[0] / p.sum())


def devig_shin_array(over_odds, under_odds) -> np.ndarray:
    """Vectorised `devig_shin` (same maths, solved for every row at once). NaN where odds are invalid."""
    o, u = np.asarray(over_odds, float), np.asarray(under_odds, float)
    valid = np.isfinite(o) & np.isfinite(u) & (o > 1) & (u > 1)
    o, u = np.where(valid, o, 2.0), np.where(valid, u, 2.0)
    p1, p2 = 1 / o, 1 / u
    s = p1 + p2

    def parts(z):
        d = 2 * (1 - z)
        return ((np.sqrt(z * z + 4 * (1 - z) * p1 ** 2 / s) - z) / d,
                (np.sqrt(z * z + 4 * (1 - z) * p2 ** 2 / s) - z) / d)

    lo, hi = np.zeros_like(s), np.full_like(s, 0.9)
    for _ in range(60):
        mid = (lo + hi) / 2
        a, b = parts(mid)
        too_high = (a + b) > 1
        lo, hi = np.where(too_high, mid, lo), np.where(too_high, hi, mid)
    a, b = parts((lo + hi) / 2)
    out = a / (a + b)
    out = np.where(s <= 1.0, p1 / s, out)                     # no margin: nothing to remove
    return np.where(valid, out, np.nan)


def fair_over_array(over_odds, under_odds, method: str = "shin") -> np.ndarray:
    if method == "shin":
        return devig_shin_array(over_odds, under_odds)
    o, u = np.asarray(over_odds, float), np.asarray(under_odds, float)
    ok = np.isfinite(o) & np.isfinite(u) & (o > 1) & (u > 1)
    with np.errstate(all="ignore"):
        return np.where(ok, (1 / o) / (1 / o + 1 / u), np.nan)


def fair_over(over_odds: float, under_odds: float, method: str = "shin") -> float:
    if not (np.isfinite(over_odds) and np.isfinite(under_odds)) or over_odds <= 1 or under_odds <= 1:
        return np.nan
    return devig_shin(over_odds, under_odds) if method == "shin" else devig_proportional(over_odds, under_odds)


# --------------------------------------------------------------------------- EV and staking
def expected_value(p: float, odds: float) -> float:
    return p * odds - 1.0


def kelly_full(p: float, odds: float) -> float:
    if not np.isfinite(odds) or odds <= 1:
        return 0.0
    return max((p * odds - 1.0) / (odds - 1.0), 0.0)


def stake_fraction(p: float, odds: float, cfg: BetConfig) -> float:
    return min(cfg.max_stake_frac, cfg.kelly_fraction * kelly_full(p, odds))


def assess(p_over: float, over_odds: float, under_odds: float | None, cfg: BetConfig = BetConfig()) -> dict:
    """Evaluate both sides of one over/under market. If only the over price is known, the under
    side and the margin-free probability are left NaN."""
    under_ok = under_odds is not None and np.isfinite(under_odds) and under_odds > 1
    fair = fair_over(over_odds, under_odds, cfg.devig) if under_ok else np.nan
    ev_o = expected_value(p_over, over_odds) if np.isfinite(over_odds) and over_odds > 1 else np.nan
    ev_u = expected_value(1 - p_over, under_odds) if under_ok else np.nan
    options = [("over", ev_o, over_odds, p_over, fair), ("under", ev_u, under_odds, 1 - p_over, 1 - fair)]
    options = [o for o in options if np.isfinite(o[1])]
    out = dict(p_over=p_over, fair_over=fair, ev_over=ev_o, ev_under=ev_u,
               margin=overround(over_odds, under_odds) if under_ok else np.nan,
               side=None, ev=np.nan, odds=np.nan, edge=np.nan, stake_frac=0.0, is_bet=False)
    if not options:
        return out
    side, ev, odds, p_side, fair_side = max(options, key=lambda o: o[1])
    out.update(side=side, ev=ev, odds=odds,
               edge=p_side - (fair_side if np.isfinite(fair_side) else 1 / odds))
    if ev >= cfg.min_ev:
        out.update(is_bet=True, stake_frac=stake_fraction(p_side, odds, cfg))
    return out


def assess_frame(df: pd.DataFrame, cfg: BetConfig = BetConfig(), p_col="p_over",
                 over_col="over_odds", under_col="under_odds") -> pd.DataFrame:
    rows = [assess(r[p_col], r[over_col], r.get(under_col), cfg) for _, r in df.iterrows()]
    res = pd.DataFrame(rows, index=df.index).drop(columns=["p_over"])
    return pd.concat([df, res], axis=1)


# --------------------------------------------------------------------------- odds + probabilities -> value table
KEYS = ["match_id", "market", "line"]


def attach_probabilities(odds: pd.DataFrame, preds: pd.DataFrame, model: str) -> pd.DataFrame:
    """Add the model's P(Over) to each odds row. Falls back to the goal model, which covers every line,
    when the requested model has no prediction for that market."""
    if odds.empty or preds.empty:
        return odds.iloc[0:0].assign(model=None, p_over=np.nan)
    pref = preds.loc[preds["model"] == model, KEYS + ["p_over"]]
    fb = preds.loc[preds["model"] == "goal_model", KEYS + ["p_over"]].rename(columns={"p_over": "p_fb"})
    m = odds.merge(pref, on=KEYS, how="left").merge(fb, on=KEYS, how="left")
    m["model"] = np.where(m["p_over"].notna(), model, np.where(m["p_fb"].notna(), "goal_model", None))
    m["p_over"] = m["p_over"].fillna(m["p_fb"])
    return m.drop(columns="p_fb").dropna(subset=["p_over"]).reset_index(drop=True)


def evaluate_odds_frame(odds: pd.DataFrame, preds: pd.DataFrame, model: str = "blend",
                        cfg: BetConfig = BetConfig()) -> pd.DataFrame:
    m = attach_probabilities(odds, preds, model)
    return assess_frame(m, cfg, "p_over", "over_odds", "under_odds") if not m.empty else m


def evaluate_manual_odds(con, model: str = "blend", cfg: BetConfig = BetConfig()) -> pd.DataFrame:
    """Odds saved in the `manual_odds` table joined with model probabilities."""
    odds = con.execute("""
        SELECT * FROM manual_odds
        QUALIFY ROW_NUMBER() OVER (PARTITION BY match_id, market, line, bookmaker ORDER BY entered_at DESC) = 1
    """).df()
    preds = con.execute("SELECT match_id, model, market, line, p_over FROM predictions").df()
    return evaluate_odds_frame(odds, preds, model, cfg)
