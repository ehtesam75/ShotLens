import streamlit as st
from utils.data_loader import load_phase6_csv
from utils.charts import bar_chart
from utils.page_layout import apply_page_layout

apply_page_layout()
st.title("Player Analytics")
st.caption("Historical player-season-team xG records from the held-out test competitions.")
upload = st.file_uploader("Upload player_xg_min10_test_records.csv", type=["csv"])
df = load_phase6_csv("player_xg_min10_test_records.csv", upload)
if df is None:
    st.info("Place player_xg_min10_test_records.csv in data/phase6/ or upload it above."); st.stop()
required={"player_name","shots","actual_goals","predicted_xg","goals_minus_xg"}
if not required.issubset(df.columns):
    st.error(f"Missing columns: {sorted(required-set(df.columns))}"); st.stop()
filtered=df.copy()
for field,label in [("competition_name","Competition"),("season_name","Season"),("team_name","Team")]:
    if field in filtered:
        opts=sorted(filtered[field].dropna().unique())
        choice=st.selectbox(label,["All"]+opts,key=field)
        if choice!="All": filtered=filtered[filtered[field]==choice]
metric=st.selectbox("Rank by",["predicted_xg","actual_goals","goals_minus_xg","shots"])
ranked=filtered.sort_values(metric,ascending=False)
if len(ranked):
    st.plotly_chart(bar_chart(ranked.head(20).sort_values(metric),metric,"player_name",f"Top player records by {metric}",True),use_container_width=True)
    st.dataframe(ranked,use_container_width=True)
    st.download_button("Download filtered player records",ranked.to_csv(index=False).encode(),file_name="goalmetrics_player_analytics.csv")
st.caption("Historical test-competition records, not live or career statistics. Goals minus xG is descriptive, not a standalone measure of finishing skill.")
