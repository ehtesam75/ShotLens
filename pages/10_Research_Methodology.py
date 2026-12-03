import streamlit as st
import pandas as pd
from config.feature_schema import FEATURES,EXCLUDED_FEATURES,FEATURE_GROUPS
from config.project_results import PROJECT_KPIS,MODEL_CONFIGS,TEST_METRICS
from utils.paths import REPORT_DIR
from utils.page_layout import apply_page_layout

apply_page_layout()
st.title("Research & Methodology")
st.subheader("Research objective")
st.write("Estimate the probability that a non-penalty football shot becomes a goal using Decision Tree, KNN, SVM and Random Forest.")
st.subheader("Dataset")
st.write("StatsBomb/Open-xG data: 100,864 match-play shots, 1,118 penalties excluded, 99,746 non-penalty modelling rows, 24 competitions and 3,961 matches.")
st.subheader("Competition-based partitions")
st.dataframe(pd.DataFrame([
 {"split":"Training","matches":2560,"shots":64649,"goals":6914,"goal_rate":"10.6947%"},
 {"split":"Validation","matches":629,"shots":15234,"goals":1585,"goal_rate":"10.4044%"},
 {"split":"Test","matches":772,"shots":19863,"goals":1734,"goal_rate":"8.7298%"},
]),hide_index=True,use_container_width=True)
st.subheader("Final feature groups")
st.write(f"{len(FEATURES)} approved features. Excluded potential hindsight-bias features: {', '.join(EXCLUDED_FEATURES)}.")
for group,fields in FEATURE_GROUPS.items():
    with st.expander(f"{group} ({len(fields)})"): st.write(", ".join(fields))
st.subheader("Model configurations")
st.json(MODEL_CONFIGS)
st.subheader("Evaluation protocol")
st.markdown("- Training: fit models and preprocessing.\\n- Validation: tune hyperparameters and select thresholds.\\n- Test: final held-out competition evaluation.\\n- StatsBomb xG: external benchmark only.")
st.subheader("Final test metrics")
st.dataframe(pd.DataFrame(TEST_METRICS),hide_index=True,use_container_width=True)
report=REPORT_DIR/"Football_xG_Machine_Learning_Final_Academic_Report.docx"
if report.exists():
    st.download_button("Download academic report",report.read_bytes(),file_name=report.name,mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
else:
    st.info("Copy the final DOCX report into reports/ to enable download.")
st.caption("Follow the StatsBomb Open Data attribution and public-data terms before publishing.")
