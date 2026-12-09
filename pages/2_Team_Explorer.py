"""Team half-split explorer."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from dashboard import logic as L
from dashboard.data import load_data

st.set_page_config(page_title="Team Explorer", page_icon="📊", layout="wide")
st.title("📊 Team Half-Split Explorer")

data = load_data()
matches = data["matches"]
if matches.empty or (matches["status"] == "FINISHED").sum() < 50:
    st.info("Not enough played matches in the database yet.")
    st.stop()


@st.cache_data(show_spinner="Building team histories...")
def get_long(m: pd.DataFrame) -> pd.DataFrame:
    return L.team_long(m)


long = get_long(matches)
seasons = sorted(long["season"].unique())
st.sidebar.header("Filters")
chosen_seasons = st.sidebar.multiselect("Seasons", seasons, default=seasons[-2:])
venue = st.sidebar.radio("Venue", ["All", "Home", "Away"], horizontal=True)
last_n = st.sidebar.slider("Only each team's last N matches (0 = all)", 0, 40, 0)
long = long[long["season"].isin(chosen_seasons)] if chosen_seasons else long
teams_all = sorted(long["team"].unique())
default_team = [teams_all[0]] if teams_all else []
teams = st.sidebar.multiselect("Teams to compare", teams_all, default=default_team, max_selections=4)
n = last_n or None

tab1, tab2, tab3 = st.tabs(["1st vs 2nd half", "Trends", "League table of splits"])

with tab1:
    if not teams:
        st.info("Pick at least one team in the sidebar.")
    else:
        s = L.half_split_summary(long, teams, venue, n)
        melt = s.melt(id_vars="team", value_vars=["1H for", "1H against", "2H for", "2H against"],
                      var_name="measure", value_name="goals per match")
        fig = px.bar(melt, x="measure", y="goals per match", color="team", barmode="group", height=380)
        st.plotly_chart(fig, width="stretch")
        st.dataframe(s.style.format({c: "{:.2f}" for c in s.columns if c not in ("team", "matches", "1H share of goals")}
                                    | {"1H share of goals": "{:.1%}"}, na_rep="-"),
                     width="stretch", hide_index=True)
        st.caption("'xG proxy' is a shot-based estimate (goals regressed on shots on target, other shots and "
                   "corners), not true expected goals. Across the league roughly 40-45% of goals come before half-time.")

with tab2:
    if not teams:
        st.info("Pick at least one team in the sidebar.")
    else:
        window = st.slider("Rolling window (matches)", 3, 15, 6)
        metric = st.radio("Metric", ["Goals: 1st half", "Goals: 2nd half", "xG proxy (full time)"], horizontal=True)
        cols = {"Goals: 1st half": ("gf_1h", "ga_1h"), "Goals: 2nd half": ("gf_2h", "ga_2h"),
                "xG proxy (full time)": ("xg_f", "xg_a")}[metric]
        for t in teams:
            fig = go.Figure()
            for col, name, dash in ((cols[0], "For", "solid"), (cols[1], "Against", "dot")):
                d = L.rolling_series(long, t, col, window, venue)
                fig.add_scatter(x=d["match_date"], y=d["rolling"], name=name, line=dict(dash=dash))
            fig.update_layout(title=f"{t}: rolling {window}-match average ({metric})", height=320,
                              margin=dict(t=50, b=20), yaxis_title="per match")
            st.plotly_chart(fig, width="stretch")

with tab3:
    tbl = L.league_split_table(long if venue == "All" else long[long["venue"] == ("H" if venue == "Home" else "A")], n)
    st.dataframe(tbl.style.format({c: "{:.2f}" for c in ("1H GF", "1H GA", "2H GF", "2H GA", "xG proxy diff")}
                                  | {"1H share": "{:.1%}", "1H O0.5 %": "{:.0f}", "2H O1.5 %": "{:.0f}", "FT O2.5 %": "{:.0f}"})
                 .background_gradient(subset=["FT O2.5 %"], cmap="Greens"),
                 width="stretch", hide_index=True)
    fig = px.scatter(tbl, x="1H GF", y="2H GF", text="Team", size="Matches", height=480,
                     title="Goals scored per match: 1st half vs 2nd half")
    fig.update_traces(textposition="top center")
    st.plotly_chart(fig, width="stretch")
