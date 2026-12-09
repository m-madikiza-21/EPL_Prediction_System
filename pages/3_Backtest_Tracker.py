"""Backtest and calibration tracker."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from dashboard import logic as L
from dashboard.data import load_data
from dashboard.ui import cached_compare, cached_sim, cached_sweep, reliability_banner, sidebar_settings
from epl.backtest import PRICE_COLS, TARGET, verdict
from epl.evaluate import summarise

st.set_page_config(page_title="Backtest Tracker", page_icon="🧪", layout="wide")
st.title("🧪 Backtest and Calibration Tracker")
st.caption("Every prediction here was made out of sample: the model was trained only on matches before each block.")

data = load_data()
matches, oos, odds = data["matches"], data["oos_predictions"], data["market_odds_hist"]
if oos.empty:
    st.info("No out-of-sample predictions yet. Run `python -m scripts.train_evaluate`.")
    st.stop()

models = [m for m in L.model_names(oos) if m != "baseline"] or ["baseline"]
cfg = sidebar_settings("bt_")
model = st.sidebar.selectbox("Model", models)
price = st.sidebar.radio("Bet at", ["b365", "avgc"], format_func=lambda k: {
    "b365": "Bet365 pre-match price", "avgc": "Market-average closing price (hard mode)"}[k])

tab_mkt, tab_cal, tab_bets = st.tabs(["Model vs market", "Calibration & scores", "Simulated betting"])

with tab_mkt:
    all_models = list(dict.fromkeys(["baseline", *models]))
    frames = {m: L.backtest_frame(oos, matches, odds, m, TARGET) for m in all_models if m in set(oos["model"])}
    frames = {m: f for m, f in frames.items() if len(f)}
    if not frames or not len(odds):
        st.info("Needs historical odds in the database (market_odds_hist).")
    else:
        cmp = cached_compare(frames)
        if model in set(cmp["who"]):
            reliability_banner(L.reliability(cmp, model), model)
        st.write("**Log-loss on FT Over/Under 2.5** (lower is better). The market is the closing average price with the "
                 "bookmaker margin removed. Error bars are the 95% interval of the model's gap to the market.")
        fig = go.Figure()
        fig.add_bar(x=cmp["who"], y=cmp["logloss"], marker_color=["#e67e22" if w.startswith("market") else "#3498db" for w in cmp["who"]])
        fig.update_layout(yaxis_range=[cmp["logloss"].min() - 0.01, cmp["logloss"].max() + 0.01], height=360,
                          yaxis_title="log-loss", margin=dict(t=20))
        st.plotly_chart(fig, width="stretch")
        st.dataframe(cmp.rename(columns={"diff_vs_market": "gap to market", "ci_low": "gap 2.5%", "ci_high": "gap 97.5%"})
                     .style.format({c: "{:.4f}" for c in ("logloss", "brier", "gap to market", "gap 2.5%", "gap 97.5%")}, na_rep="-"),
                     width="stretch", hide_index=True)

with tab_cal:
    targets = sorted(oos["target"].unique())
    target = st.selectbox("Target", targets, index=targets.index(TARGET) if TARGET in targets else 0,
                          format_func=lambda t: t.replace("y_", "").replace("_o", " Over ").replace("1h", "1H").replace("2h", "2H")
                          .replace("ft", "FT").replace("Over 05", "Over 0.5").replace("Over 15", "Over 1.5").replace("Over 25", "Over 2.5"))
    cal = L.calibration_points(oos, model, target)
    if cal.empty:
        st.info("Not enough predictions for a calibration curve.")
    else:
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect", line=dict(dash="dash", color="grey"))
        fig.add_scatter(x=cal["mean_pred"], y=cal["observed"], mode="lines+markers", name=model,
                        text=cal["n"], hovertemplate="predicted %{x:.2f}<br>observed %{y:.2f}<br>n=%{text}")
        lo, hi = min(cal["mean_pred"].min(), cal["observed"].min()) - 0.05, max(cal["mean_pred"].max(), cal["observed"].max()) + 0.05
        fig.update_layout(xaxis_title="Predicted probability", yaxis_title="Observed frequency", height=420,
                          xaxis_range=[max(0, lo), min(1, hi)], yaxis_range=[max(0, lo), min(1, hi)])
        st.plotly_chart(fig, width="stretch")
        st.caption("Points on the dashed line mean predictions are well calibrated. Each point is an equal-sized bin of matches.")
    sc = summarise(oos[oos["target"] == target]).drop(columns=["target"])
    st.write("**Scores for this target** (Brier skill > 0 beats the always-predict-the-base-rate baseline).")
    st.dataframe(sc.style.format({c: "{:.4f}" for c in ("brier", "brier_skill", "logloss", "auc", "nmcc", "ece")}, na_rep="-"),
                 width="stretch", hide_index=True)

with tab_bets:
    frame = L.backtest_frame(oos, matches, odds, model, TARGET)
    if frame.empty:
        st.info("No matches with both predictions and odds for this model.")
        st.stop()
    bets, s = cached_sim(frame, price, cfg.min_ev, cfg.kelly_fraction, cfg.max_stake_frac)
    if bets.empty:
        st.info("No bets triggered at these settings.")
    else:
        st.write(f"**{model}**: {int(s['n_bets']):,} bets on FT Over/Under 2.5, min EV {cfg.min_ev:.0%}, "
                 f"{cfg.kelly_fraction:g}x Kelly capped at {cfg.max_stake_frac:.0%}.")
        c = st.columns(5)
        c[0].metric("Flat-stake ROI", f"{s['flat_roi']:+.1%}", f"95%: {s['roi_ci_low']:+.1%} to {s['roi_ci_high']:+.1%}", delta_color="off")
        c[1].metric("Avg claimed EV", f"{s['avg_ev_claimed']:+.1%}")
        c[2].metric("Closing-line value", f"{s['mean_clv']:+.1%}")
        c[3].metric("Kelly return", f"{s['kelly_return']:+.0%}")
        c[4].metric("Kelly max drawdown", f"{s['kelly_max_dd']:.0%}")
        st.info("Verdict: " + verdict(pd.Series(s)))
        left, right = st.columns(2)
        f1 = go.Figure(go.Scatter(x=bets["match_date"], y=bets["pnl_flat"].cumsum(), mode="lines"))
        f1.update_layout(title="Cumulative profit, 1 unit flat stake", height=330, margin=dict(t=40), yaxis_title="units")
        left.plotly_chart(f1, width="stretch")
        f2 = go.Figure(go.Scatter(x=bets["match_date"], y=bets["bankroll"], mode="lines"))
        f2.update_layout(title="Bankroll with fractional Kelly (start 100)", height=330, margin=dict(t=40), yaxis_title="bankroll")
        right.plotly_chart(f2, width="stretch")
        st.caption("Claimed EV far above realised ROI means the model's 'edges' were mostly its own error. Closing-line "
                   "value (CLV) below zero means the price moved against the bets after they were struck.")
    sw = cached_sweep(frame, price, cfg.kelly_fraction, cfg.max_stake_frac)
    sw["verdict"] = sw.apply(verdict, axis=1)
    st.write("**Sensitivity to the EV floor**")
    st.dataframe(sw[["min_ev", "n_bets", "hit_rate", "avg_odds", "avg_ev_claimed", "flat_roi", "roi_ci_low", "roi_ci_high",
                     "mean_clv", "kelly_return", "kelly_max_dd", "verdict"]]
                 .style.format({"min_ev": "{:.0%}", "hit_rate": "{:.1%}", "avg_odds": "{:.2f}", "avg_ev_claimed": "{:+.1%}",
                                "flat_roi": "{:+.1%}", "roi_ci_low": "{:+.1%}", "roi_ci_high": "{:+.1%}",
                                "mean_clv": "{:+.1%}", "kelly_return": "{:+.0%}", "kelly_max_dd": "{:.0%}"}, na_rep="-"),
                 width="stretch", hide_index=True)
