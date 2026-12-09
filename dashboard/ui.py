"""Shared Streamlit UI pieces."""
import pandas as pd
import streamlit as st

from epl import backtest as B
from epl.value import BetConfig


def reliability_banner(rel: dict, model: str) -> None:
    """The headline evidence on whether this model has beaten the closing market out of sample."""
    if rel.get("status") in (None, "unknown"):
        st.info(f"No out-of-sample backtest found for **{model}** yet - run `python -m scripts.train_evaluate`.")
        return
    nums = (f"On {rel['n']:,} out-of-sample matches (FT Over/Under 2.5), the model's log-loss is "
            f"**{rel['model_logloss']:.4f}** versus **{rel['market_logloss']:.4f}** for the margin-free closing "
            f"market (gap {rel['diff']:+.4f}, 95% interval {rel['ci_low']:+.4f} to {rel['ci_high']:+.4f}).")
    if rel["status"] == "better":
        st.success(f"**{model}** beat the closing market in the backtest. {nums} Re-test on fresh data before "
                   "trusting it with money.")
    elif rel["status"] == "level":
        st.info(f"**{model}** is statistically indistinguishable from the closing market. {nums}")
    else:
        st.warning(f"**{model}** has **not** beaten the closing market. {nums} Treat any '+EV' flag below as "
                   "unverified: most apparent edges are model error.")
    st.caption("1st-half, 2nd-half and the 0.5 / 1.5 lines cannot be backtested against bookmaker odds (no free "
               "historical prices), so those probabilities are checked for calibration only.")


@st.cache_data(show_spinner="Comparing models with the market...", ttl=3600)
def cached_compare(frames: dict, n_boot: int = 2000) -> pd.DataFrame:
    return B.compare_with_market(frames, n_boot=n_boot)


@st.cache_data(show_spinner="Simulating bets...", ttl=3600)
def cached_sim(frame: pd.DataFrame, price: str, min_ev: float, kelly: float, cap: float):
    cfg = BetConfig(min_ev=min_ev, kelly_fraction=kelly, max_stake_frac=cap)
    return B.simulate(B.build_bets(frame, price, cfg))


@st.cache_data(show_spinner=False, ttl=3600)
def cached_sweep(frame: pd.DataFrame, price: str, kelly: float, cap: float) -> pd.DataFrame:
    return B.sweep(frame, prices=(price,), kelly_fraction=kelly, max_stake_frac=cap)


def sidebar_settings(prefix: str = "") -> BetConfig:
    st.sidebar.header("Betting rules")
    min_ev = st.sidebar.slider("Minimum EV to flag a bet", 0.0, 0.15, 0.03, 0.01, format="%.2f",
                               key=prefix + "ev", help="A bare EV > 0 is mostly model noise; 3-5% is a sensible floor.")
    kelly = st.sidebar.slider("Kelly fraction", 0.05, 1.0, 0.25, 0.05, key=prefix + "kf",
                              help="Full Kelly is far too aggressive when model probabilities are uncertain.")
    cap = st.sidebar.slider("Max stake per bet (% of bankroll)", 0.5, 10.0, 3.0, 0.5, key=prefix + "cap") / 100
    return BetConfig(min_ev=min_ev, kelly_fraction=kelly, max_stake_frac=cap)
