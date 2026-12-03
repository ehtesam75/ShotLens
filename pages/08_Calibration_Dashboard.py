import streamlit as st
import pandas as pd
import plotly.express as px
from config.project_results import CALIBRATION_SUMMARY
from utils.data_loader import load_phase6_csv
from utils.charts import DARK_LAYOUT
from utils.page_layout import apply_page_layout

apply_page_layout()
st.title("Calibration Dashboard")
st.caption("Compare predicted scoring probabilities with observed goal frequencies.")

summary = pd.DataFrame(CALIBRATION_SUMMARY)
st.subheader("Aggregate probability metrics")

st.dataframe(
    summary[
        [
            "model",
            "mean_predicted_xg",
            "observed_goal_rate",
            "brier_score",
            "log_loss"
        ]
    ],
    hide_index=True,
    use_container_width=True
)


st.subheader("Aggregate calibration gap")
summary["mean_xg_minus_goal_rate"] = summary["mean_predicted_xg"] - summary["observed_goal_rate"]
fig = px.bar(summary, x="model", y="mean_xg_minus_goal_rate", color="model",
             title="Mean predicted xG minus observed goal rate")
fig.add_hline(y=0,line_dash="dash",line_color="#34D399")
fig.update_layout(**DARK_LAYOUT,showlegend=False)
st.plotly_chart(fig,use_container_width=True)

upload = st.file_uploader("Upload Phase 6 calibration_bins_all_models.csv for reliability curves",type=["csv"])
bins = load_phase6_csv("calibration_bins_all_models.csv",upload)
if bins is not None:
    needed={"model","mean_predicted_xg","observed_goal_rate"}
    if not needed.issubset(bins.columns):
        st.error(f"Calibration bins file is missing: {sorted(needed-set(bins.columns))}")
    else:
        curve=px.line(bins,x="mean_predicted_xg",y="observed_goal_rate",color="model",markers=True,
                      title="Reliability curves — held-out test competitions")
        curve.add_shape(type="line",x0=0,y0=0,x1=1,y1=1,line=dict(color="#A7F3D0",dash="dash"))
        curve.update_layout(**DARK_LAYOUT)
        st.plotly_chart(curve,use_container_width=True)
        st.dataframe(bins,use_container_width=True)
else:
    st.info("Place calibration_bins_all_models.csv in data/phase6/ or upload it above.")

st.markdown("Random Forest mean predicted xG was 9.67%, compared with the 8.73% observed test goal rate. StatsBomb's mean xG was 8.91%. The Random Forest therefore shows modest aggregate overprediction on this held-out test set.")
