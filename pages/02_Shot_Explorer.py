import streamlit as st
from utils.data_loader import load_shots, load_test_predictions, make_test_shot_table, data_upload_help
from utils.charts import pitch_scatter
from utils.page_layout import apply_page_layout

apply_page_layout()
st.title("Shot Explorer")
st.caption("Explore historical non-penalty shots from the held-out test competitions.")
with st.expander("Upload files if not installed locally"):
    shot_upload = st.file_uploader("Phase 3 shots.parquet", type=["parquet"], key="shot")
    pred_upload = st.file_uploader("Phase 5 test_predictions.parquet", type=["parquet"], key="pred")
shots = load_shots(shot_upload)
predictions = load_test_predictions(pred_upload)
if shots is None or predictions is None:
    data_upload_help()
    st.stop()
try:
    frame = make_test_shot_table(shots,predictions)
except Exception as e:
    st.error(str(e)); st.stop()

cols = st.columns(3)
for col, field, label in zip(cols, ["competition_name","season_name","team_name"], ["Competition","Season","Team"]):
    if field in frame:
        opts = sorted(frame[field].dropna().unique())
        choice = col.multiselect(label, opts)
        if choice:
            frame = frame[frame[field].isin(choice)]
outcome = st.radio("Outcome", ["All","Goals only","Non-goals only"], horizontal=True)
if outcome == "Goals only": frame = frame[frame.actual_goal == 1]
if outcome == "Non-goals only": frame = frame[frame.actual_goal == 0]
a,b,c = st.columns(3)
a.metric("Shots in view",f"{len(frame):,}")
b.metric("Goals",f"{int(frame.actual_goal.sum()):,}")
c.metric("Mean RF xG",f"{frame.p_goal_random_forest.mean():.2%}" if len(frame) else "—")
if len(frame):
    plotted = frame.sample(8000,random_state=42) if len(frame)>8000 else frame
    st.plotly_chart(pitch_scatter(plotted),use_container_width=True)
    show = [c for c in ["competition_name","season_name","team_name","player_name","distance","angle","actual_goal","p_goal_random_forest","p_goal_statsbomb"] if c in frame]
    st.dataframe(frame[show].head(500),use_container_width=True)
    st.download_button("Download filtered shots",frame[show].to_csv(index=False).encode(),
        file_name="goalmetrics_filtered_shots.csv",mime="text/csv")
