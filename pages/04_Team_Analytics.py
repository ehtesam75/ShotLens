import streamlit as st
from utils.data_loader import load_phase6_csv
from utils.charts import bar_chart
from utils.page_layout import apply_page_layout

apply_page_layout()
st.title("Team Analytics")
st.caption("Historical team-season xG records from held-out test competitions.")
upload=st.file_uploader("Upload team_xg_by_competition_season.csv",type=["csv"])
df=load_phase6_csv("team_xg_by_competition_season.csv",upload)
if df is None:
    st.info("Place team_xg_by_competition_season.csv in data/phase6/ or upload it above."); st.stop()
required={"team_name","shots","actual_goals","predicted_xg","goals_minus_xg"}
if not required.issubset(df.columns):
    st.error(f"Missing columns: {sorted(required-set(df.columns))}"); st.stop()
filtered=df.copy()
for field,label in [("competition_name","Competition"),("season_name","Season")]:
    if field in filtered:
        opts=sorted(filtered[field].dropna().unique())
        choice=st.selectbox(label,["All"]+opts,key=field)
        if choice!="All": filtered=filtered[filtered[field]==choice]
metric=st.selectbox("Rank by",["predicted_xg","actual_goals","goals_minus_xg","shots"])
ranked=filtered.sort_values(metric,ascending=False)
if len(ranked):
    ranked=ranked.copy()
    ranked["team_label"]=ranked["team_name"].astype(str)
    if "competition_name" in ranked: ranked["team_label"] += " — "+ranked["competition_name"].astype(str)
    st.plotly_chart(bar_chart(ranked.head(20).sort_values(metric),metric,"team_label",f"Top team-season records by {metric}",True),use_container_width=True)
    st.dataframe(ranked,use_container_width=True)
    st.download_button("Download filtered team records",ranked.to_csv(index=False).encode(),file_name="goalmetrics_team_analytics.csv")
st.caption("Historical test-competition records only; no live league tables are included.")
