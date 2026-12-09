"""EPL Over/Under analytics: home page.   Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

from dashboard import logic as L
from dashboard.data import db_path, load_data

st.set_page_config(page_title="EPL Over/Under Analytics", page_icon="⚽", layout="wide")
st.title("⚽ EPL Over/Under Analytics")
st.caption("Free-data model for 1st-half, 2nd-half and full-time goals markets. An analysis tool, not betting advice.")

data = load_data()
matches, preds, oos = data["matches"], data["predictions"], data["oos_predictions"]

fin = matches[matches["status"] == "FINISHED"]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Matches in database", f"{len(fin):,}")
c2.metric("Latest result", pd.to_datetime(fin["match_date"]).max().strftime("%d %b %Y") if len(fin) else "-")
c3.metric("Upcoming with predictions", len(L.upcoming_matches(matches, preds)))
c4.metric("Models available", ", ".join(L.model_names(preds)) or "none yet")
st.caption(f"Data file: `{db_path()}`")

st.subheader("Where to go")
a, b, c = st.columns(3)
with a:
    st.page_link("pages/1_Value_Finder.py", label="Matchday Value Finder", icon="🎯")
    st.write("Upcoming fixtures with model probabilities for 1H / 2H / FT Over-Under lines. Type in a bookmaker's "
             "prices to see the margin-free probability, edge and EV.")
with b:
    st.page_link("pages/2_Team_Explorer.py", label="Team Half-Split Explorer", icon="📊")
    st.write("How teams score and concede in each half, rolling trends, and a shot-based xG proxy.")
with c:
    st.page_link("pages/3_Backtest_Tracker.py", label="Backtest & Calibration", icon="🧪")
    st.write("Is the model better than the market? Calibration curves, scores and simulated flat / Kelly results.")

st.subheader("How to read this honestly")
st.markdown(
    "- The model predicts goals well enough to beat a no-skill baseline on full-time Over 2.5, but in the backtest "
    "it has **not** beaten the bookmakers' closing prices, which also reflect lineups, injuries and news it cannot see.\n"
    "- Edges flagged as '+EV' are therefore best read as *disagreements with the market to investigate*, not as "
    "proven value.\n"
    "- First-half and second-half lines are calibration-checked only; free historical odds for them do not exist.\n"
    "- Never stake money you cannot afford to lose. If gambling is a problem, free help is available from local "
    "support services.")

log = data["ingest_log"]
if len(log):
    with st.expander("Recent data refreshes"):
        st.dataframe(log.sort_values("run_at", ascending=False).head(12), width="stretch", hide_index=True)
