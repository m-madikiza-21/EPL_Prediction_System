"""Matchday Value Finder."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import config
from dashboard import logic as L
from dashboard import odds_store as OS
from dashboard.data import load_data
from dashboard.ui import cached_compare, reliability_banner, sidebar_settings
from epl.backtest import TARGET
from epl.value import evaluate_odds_frame

st.set_page_config(page_title="Value Finder", page_icon="🎯", layout="wide")
st.title("🎯 Matchday Value Finder")

data = load_data()
matches, preds, feats, oos = data["matches"], data["predictions"], data["features"], data["oos_predictions"]
models = L.model_names(preds)
if not models:
    st.info("No predictions yet. Run `python -m scripts.train_evaluate` to generate probabilities for upcoming fixtures.")
    st.stop()

cfg = sidebar_settings("vf_")
model = st.sidebar.selectbox("Model", models, help="'blend' averages the goal model and the ML stack.")
bankroll = None
if st.sidebar.toggle("Show stake suggestions", value=False,
                     help="Off by default: the backtest shows stake sizing on these edges has not been profitable."):
    bankroll = st.sidebar.number_input("Bankroll", min_value=10.0, value=1000.0, step=50.0)

# ---- reliability banner (computed on the FT Over/Under 2.5 backtest)
rel = {"status": "unknown"}
oos_models = set(oos["model"]) if len(oos) else set()
if model in oos_models and len(data["market_odds_hist"]):
    frames = {m: L.backtest_frame(oos, matches, data["market_odds_hist"], m, TARGET) for m in (model,)}
    cmp = cached_compare(frames)
    rel = L.reliability(cmp, model)
reliability_banner(rel, model)

# ---- odds store in session
if "odds" not in st.session_state:
    st.session_state["odds"] = OS.load(config.MANUAL_ODDS_CSV)

up = L.upcoming_matches(matches, preds)
if up.empty:
    st.info("No upcoming fixtures with predictions. The fixtures file usually lists only the next round; "
            "refresh the data closer to the matchweek.")
    st.stop()

st.subheader("Upcoming fixtures: model probability of Over")
ov = L.overview_table(preds, up, model)
st.dataframe(ov.style.format({c: "{:.1%}" for c in ov.columns if c != "Match"})
             .background_gradient(subset=[c for c in ov.columns if c != "Match"], cmap="Greens", vmin=0.2, vmax=0.95),
             width="stretch", hide_index=True)

st.divider()
label = st.selectbox("Match", up["label"])
row = up[up["label"] == label].iloc[0]
mid = row["match_id"]
probs = L.prob_grid(preds, mid, model)
tab_odds, tab_probs, tab_ctx = st.tabs(["Odds and value", "Model probabilities", "Context"])

with tab_odds:
    st.write("Enter the bookmaker's decimal odds (leave blank for lines you are not checking). "
             "You can enter just the Over price, but the margin-free probability needs both sides.")
    book = st.text_input("Bookmaker", value="Bookmaker 1", key=f"book_{mid}")
    grid = L.odds_grid(probs, st.session_state["odds"], mid, book)
    edited = st.data_editor(
        grid, hide_index=True, width="stretch", key=f"grid_{mid}_{book}", num_rows="fixed",
        disabled=["market", "line", "p_over"],
        column_config={
            "market": st.column_config.TextColumn("Market"),
            "line": st.column_config.NumberColumn("Line", format="%.1f"),
            "p_over": st.column_config.NumberColumn("Model P(Over)", format="%.3f"),
            "over_odds": st.column_config.NumberColumn("Over odds", min_value=1.01, max_value=100.0, step=0.01, format="%.2f"),
            "under_odds": st.column_config.NumberColumn("Under odds", min_value=1.01, max_value=100.0, step=0.01, format="%.2f"),
        })
    res = L.value_view(edited, cfg, bankroll)
    if res.empty:
        st.info("Enter at least one price to see implied probabilities, edge and EV.")
    else:
        show = pd.DataFrame({
            "Market": res["market"], "Line": res["line"], "Model P(Over)": res["p_over"],
            "Book implied (raw)": res["implied_over"], "Margin-free P(Over)": res["fair_over"],
            "Book margin": res["margin"], "Best side": res["side"], "Edge": res["edge"], "EV": res["ev"],
            "Flag": np.where(res["is_bet"], "+EV", "")})
        if bankroll:
            show["Stake"] = res["stake"].where(res["is_bet"])
        fmt = {"Model P(Over)": "{:.1%}", "Book implied (raw)": "{:.1%}", "Margin-free P(Over)": "{:.1%}",
               "Book margin": "{:.1%}", "Edge": "{:+.1%}", "EV": "{:+.1%}", "Stake": "{:.2f}"}
        st.dataframe(show.style.format(fmt, na_rep="-")
                     .apply(lambda r: ["background-color: rgba(46,204,113,0.25)" if r["Flag"] == "+EV" else "" for _ in r], axis=1),
                     width="stretch", hide_index=True)
        st.caption("Edge = model probability of the better side minus the margin-free bookmaker probability. "
                   "EV = probability x odds - 1. '+EV' needs EV above your minimum. "
                   "The 1H, 2H and 0.5/1.5 lines are not validated against historical odds.")
        fig = go.Figure()
        both = res.dropna(subset=["fair_over"])
        x = (both["market"] + " O" + both["line"].astype(str)).tolist()
        fig.add_bar(x=x, y=both["p_over"], name="Model")
        fig.add_bar(x=x, y=both["fair_over"], name="Bookmaker (margin-free)")
        fig.update_layout(barmode="group", yaxis_tickformat=".0%", height=320, margin=dict(t=20, b=20),
                          yaxis_title="P(Over)")
        if len(both):
            st.plotly_chart(fig, width="stretch")
    b1, b2 = st.columns([1, 3])
    if b1.button("Save these odds", key=f"save_{mid}"):
        st.session_state["odds"] = OS.upsert_match(st.session_state["odds"], mid, edited, book)
        ok = OS.save(st.session_state["odds"], config.MANUAL_ODDS_CSV)
        b2.success("Saved." if ok else "Saved for this session only (read-only disk): use the download button below.")

with tab_probs:
    show = probs.copy()
    show["Period"] = show["market"].map(L.PERIOD_LABEL)
    st.dataframe(show[["Period", "line", "p_over", "fair_over_odds", "fair_under_odds", "source"]]
                 .rename(columns={"line": "Line", "p_over": "P(Over)", "fair_over_odds": "Fair Over odds",
                                  "fair_under_odds": "Fair Under odds", "source": "Model used"})
                 .style.format({"P(Over)": "{:.1%}", "Fair Over odds": "{:.2f}", "Fair Under odds": "{:.2f}"}),
                 width="stretch", hide_index=True)
    st.caption("Fair odds are 1 / probability. A bookmaker price above the fair odds is where the model sees value.")

with tab_ctx:
    ctx = L.match_context(feats, mid)
    c1, c2, c3 = st.columns(3)
    fmt = lambda v, f: "n/a" if v is None else f.format(v)  # noqa: E731
    c1.metric("Kickoff weather", fmt(ctx.get("temp_c"), "{:.0f} °C"),
              f"rain {fmt(ctx.get('precip_mm'), '{:.1f} mm')}, wind {fmt(ctx.get('wind_kmh'), '{:.0f} km/h')}", delta_color="off")
    c2.metric(f"Rest days: {row['home']}", fmt(ctx.get("rest_home"), "{:.0f}"),
              f"{row['away']}: {fmt(ctx.get('rest_away'), '{:.0f}')}", delta_color="off")
    c3.metric("Elo (home / away)", fmt(ctx.get("elo_home"), "{:.0f}"), fmt(ctx.get("elo_away"), "{:.0f}"), delta_color="off")
    st.caption("Rest counts league matches only (no cup or European fixtures). Elo is computed from results.")
    inj = L.injuries_for(data["ctx_injuries"], data["api_fixtures"], mid)
    st.markdown("**Injuries and availability**")
    if inj.empty:
        st.write("No injury data loaded for this match (needs an API-Football key, or none reported). "
                 "These are shown for context only; they are not inputs to the model.")
    else:
        st.dataframe(inj, width="stretch", hide_index=True)

st.divider()
st.subheader("Your saved odds: value summary")
saved = st.session_state["odds"]
saved_up = saved[saved["match_id"].isin(set(up["match_id"]))] if len(saved) else saved
if len(saved_up):
    ev = evaluate_odds_frame(saved_up, preds, model, cfg)
    lab = dict(zip(up["match_id"], up["label"]))
    ev["Match"] = ev["match_id"].map(lab)
    flagged = ev[ev["is_bet"]].sort_values("ev", ascending=False)
    st.write(f"{len(flagged)} of {len(ev)} saved lines exceed your {cfg.min_ev:.0%} EV floor.")
    if len(flagged):
        st.dataframe(flagged[["Match", "market", "line", "bookmaker", "side", "odds", "p_over", "fair_over", "edge", "ev"]]
                     .style.format({"p_over": "{:.1%}", "fair_over": "{:.1%}", "edge": "{:+.1%}", "ev": "{:+.1%}", "odds": "{:.2f}"}, na_rep="-"),
                     width="stretch", hide_index=True)
else:
    st.write("Nothing saved yet.")

d1, d2 = st.columns(2)
d1.download_button("Download saved odds (CSV)", saved.to_csv(index=False).encode(), "manual_odds.csv", "text/csv")
up_file = d2.file_uploader("Restore saved odds (CSV)", type="csv", label_visibility="collapsed")
if up_file is not None and st.session_state.get("_uploaded") != up_file.name:
    st.session_state["odds"] = OS.normalise(pd.read_csv(up_file))
    st.session_state["_uploaded"] = up_file.name
    st.rerun()
