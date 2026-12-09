"""Phase 5: out-of-sample backtest on FT Over/Under 2.5 (the only market with free historical odds).

Two separate questions are answered:
  1. Is the model better than the MARKET at predicting outcomes? (log-loss / Brier vs the de-vigged
     closing price, with a paired bootstrap confidence interval)
  2. Would betting it have made money? (flat stake and fractional Kelly, with a bootstrap CI on ROI
     and closing-line value)
Predictions come from `oos_predictions` (walk-forward, trained strictly before each match).
"""
import numpy as np
import pandas as pd

from epl.value import BetConfig, assess, fair_over, fair_over_array

PRICE_COLS = {"b365": ("b365_o25", "b365_u25"), "avg": ("avg_o25", "avg_u25"),
              "avgc": ("avgc_o25", "avgc_u25"), "pin": ("pin_o25", "pin_u25"),
              "pinc": ("pinc_o25", "pinc_u25")}
CLOSE_REF = "avgc"            # closing market-average price = benchmark for CLV and for 'the market'
TARGET = "y_ft_o25"


def load_frame(con, model: str, target: str = TARGET) -> pd.DataFrame:
    return con.execute("""
        SELECT o.match_id, m.match_date, m.home, m.away, o.p, o.y,
               h.b365_o25, h.b365_u25, h.avg_o25, h.avg_u25, h.avgc_o25, h.avgc_u25,
               h.pin_o25, h.pin_u25, h.pinc_o25, h.pinc_u25
        FROM oos_predictions o
        JOIN matches m USING (match_id)
        JOIN market_odds_hist h USING (match_id)
        WHERE o.model = ? AND o.target = ?
        ORDER BY m.match_date, o.match_id
    """, [model, target]).df()


def _logloss(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def market_prob(df: pd.DataFrame, price: str = CLOSE_REF, method: str = "shin") -> pd.Series:
    o, u = PRICE_COLS[price]
    return pd.Series(fair_over_array(df[o], df[u], method), index=df.index)


def compare_with_market(frames: dict[str, pd.DataFrame], n_boot: int = 3000, seed: int = 0) -> pd.DataFrame:
    """frames: {model_name: load_frame(...)}. All are restricted to matches present in every frame
    and with a closing price. Reports log-loss / Brier per model, the market, and the paired
    bootstrap CI of (model - market) log-loss (negative = model beats the market)."""
    common = None
    for f in frames.values():
        ids = set(f.dropna(subset=list(PRICE_COLS[CLOSE_REF]))["match_id"])
        common = ids if common is None else common & ids
    base = next(iter(frames.values()))
    base = base[base["match_id"].isin(common)].reset_index(drop=True)
    y = base["y"].to_numpy(float)
    pm = market_prob(base).to_numpy()
    ll_mkt = _logloss(y, pm)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    rows = [{"who": "market (avg close, Shin)", "n": len(y), "logloss": ll_mkt.mean(),
             "brier": np.mean((pm - y) ** 2), "diff_vs_market": 0.0, "ci_low": np.nan, "ci_high": np.nan}]
    for name, f in frames.items():
        f = f[f["match_id"].isin(common)].set_index("match_id").loc[base["match_id"]]
        p = f["p"].to_numpy(float)
        d = _logloss(y, p) - ll_mkt
        boots = d[idx].mean(axis=1)
        rows.append({"who": name, "n": len(y), "logloss": _logloss(y, p).mean(),
                     "brier": np.mean((p - y) ** 2), "diff_vs_market": d.mean(),
                     "ci_low": np.quantile(boots, 0.025), "ci_high": np.quantile(boots, 0.975)})
    return pd.DataFrame(rows)


def build_bets(df: pd.DataFrame, price: str = "b365", cfg: BetConfig = BetConfig()) -> pd.DataFrame:
    """Evaluate every match at the chosen price and flag bets (vectorised; same rules as `assess`).
    `clv` compares the price taken with the closing market's margin-free probability of OUR side."""
    o, u = PRICE_COLS[price]
    d = df.dropna(subset=[o, u]).copy()
    p = d["p"].to_numpy(float)
    over, under = d[o].to_numpy(float), d[u].to_numpy(float)
    ev_o, ev_u = p * over - 1, (1 - p) * under - 1
    is_over = ev_o >= ev_u
    ev = np.where(is_over, ev_o, ev_u)
    odds = np.where(is_over, over, under)
    p_side = np.where(is_over, p, 1 - p)
    keep = ev >= cfg.min_ev
    fair_book = fair_over_array(over, under, cfg.devig)
    fair_side = np.where(is_over, fair_book, 1 - fair_book)
    close = market_prob(d).to_numpy()
    close_side = np.where(is_over, close, 1 - close)
    kelly = np.clip((p_side * odds - 1) / (odds - 1), 0, None)
    won = np.where(is_over, d["y"].to_numpy() == 1, d["y"].to_numpy() == 0)
    out = pd.DataFrame({
        "match_id": d["match_id"].to_numpy(), "match_date": d["match_date"].to_numpy(),
        "home": d["home"].to_numpy(), "away": d["away"].to_numpy(),
        "side": np.where(is_over, "over", "under"), "odds": odds, "p_model": p, "ev": ev,
        "edge": p_side - np.where(np.isfinite(fair_side), fair_side, 1 / odds),
        "stake_frac": np.minimum(cfg.max_stake_frac, cfg.kelly_fraction * kelly),
        "won": won, "clv": odds * close_side - 1})
    return out[keep].reset_index(drop=True)


def simulate(bets: pd.DataFrame, bankroll0: float = 100.0) -> tuple[pd.DataFrame, dict]:
    """Flat 1-unit staking and fractional Kelly. Kelly stakes are sized from the bankroll at the start
    of each match-day (bets on one day settle together)."""
    if bets.empty:
        return bets, {"n_bets": 0}
    b = bets.sort_values("match_date").reset_index(drop=True).copy()
    b["pnl_flat"] = np.where(b["won"], b["odds"] - 1, -1.0)
    bank, peak, max_dd = bankroll0, bankroll0, 0.0
    stake, pnl, bank_after = np.zeros(len(b)), np.zeros(len(b)), np.zeros(len(b))
    for _, g in b.groupby("match_date", sort=True):
        start = bank
        for i in g.index:
            stake[i] = start * b.loc[i, "stake_frac"]
            pnl[i] = stake[i] * (b.loc[i, "odds"] - 1) if b.loc[i, "won"] else -stake[i]
        bank += pnl[g.index].sum()
        bank_after[g.index] = bank
        peak = max(peak, bank)
        max_dd = max(max_dd, (peak - bank) / peak)
    b["stake_kelly"], b["pnl_kelly"], b["bankroll"] = stake, pnl, bank_after
    summ = {
        "n_bets": len(b), "hit_rate": b["won"].mean(), "avg_odds": b["odds"].mean(),
        "avg_ev_claimed": b["ev"].mean(),
        "flat_roi": b["pnl_flat"].sum() / len(b), "flat_profit": b["pnl_flat"].sum(),
        "mean_clv": b["clv"].mean(),
        "kelly_final": bank, "kelly_return": bank / bankroll0 - 1, "kelly_max_dd": max_dd,
    }
    lo, hi = bootstrap_roi(b["pnl_flat"].to_numpy())
    summ.update(roi_ci_low=lo, roi_ci_high=hi)
    return b, summ


def bootstrap_roi(pnl: np.ndarray, n_boot: int = 5000, seed: int = 0) -> tuple[float, float]:
    if len(pnl) < 2:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    means = pnl[rng.integers(0, len(pnl), (n_boot, len(pnl)))].mean(axis=1)
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def sweep(df: pd.DataFrame, prices=("b365", "avgc"), thresholds=(0.0, 0.03, 0.05, 0.08),
          kelly_fraction: float = 0.25, max_stake_frac: float = 0.03) -> pd.DataFrame:
    rows = []
    for price in prices:
        for thr in thresholds:
            cfg = BetConfig(min_ev=thr, kelly_fraction=kelly_fraction, max_stake_frac=max_stake_frac)
            _, s = simulate(build_bets(df.dropna(subset=list(PRICE_COLS[price]) + list(PRICE_COLS[CLOSE_REF])), price, cfg))
            rows.append({"price": price, "min_ev": thr, **s})
    return pd.DataFrame(rows)


def verdict(summary_row: pd.Series) -> str:
    if summary_row.get("n_bets", 0) < 30:
        return "too few bets to judge"
    if summary_row["roi_ci_low"] > 0:
        return "profit is statistically distinguishable from zero (still re-test on fresh data)"
    if summary_row["roi_ci_high"] < 0:
        return "loses money beyond the bookmaker margin"
    return "no demonstrable edge: the ROI interval includes zero"
