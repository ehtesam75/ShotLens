import streamlit as st
import pandas as pd
from config.project_results import PROJECT_KPIS, TEST_METRICS
from utils.page_layout import apply_page_layout
from utils.paths import REPORT_DIR

st.set_page_config(page_title="GoalMetrics | Football xG Analytics", page_icon="⚽", layout="wide")
apply_page_layout()
with open("assets/custom.css", encoding="utf-8") as f:
    st.markdown(f.read(), unsafe_allow_html=True)

st.markdown("""
<div class="hero">
 <div class="hero-kicker">MACHINE LEARNING · FOOTBALL INTELLIGENCE</div>
 <div class="hero-title">GOALMETRICS</div>
 <div class="hero-copy">Explore expected goals, understand shot quality, compare machine-learning
 models and investigate the football factors behind every prediction.</div>
</div>
""", unsafe_allow_html=True)
st.caption("Historical academic research demonstrator using StatsBomb Open Data and the 60-feature Open-xG pipeline. Not a live scores platform.")

st.subheader("Project at a glance")
cols = st.columns(5)
for col, label, value in zip(cols,
    ["Shots collected","Non-penalty shots","Goals","Competitions","Model inputs"],
    [f"{PROJECT_KPIS['all_shots']:,}",f"{PROJECT_KPIS['non_penalty_shots']:,}",
     f"{PROJECT_KPIS['non_penalty_goals']:,}",str(PROJECT_KPIS['competitions']),str(PROJECT_KPIS['model_features'])]):
    col.metric(label, value)

st.divider()
left, right = st.columns([1.1, 1])
rf = next(r for r in TEST_METRICS if r["model"] == "Random Forest")
with left:
    st.subheader("Primary model — Random Forest")
    a,b,c = st.columns(3)
    a.metric("ROC-AUC", f"{rf['roc_auc']:.4f}")
    b.metric("Log Loss", f"{rf['log_loss']:.5f}")
    c.metric("F1-score", f"{rf['f1']:.4f}")
    st.write("Validation-selected classification threshold: **0.249407**.")
    st.write("The model estimates continuous scoring probabilities. The threshold is used only to convert them into Goal/No Goal labels.")
with right:
    st.subheader("Held-out test comparison")
    st.dataframe(pd.DataFrame(TEST_METRICS)[["model","roc_auc","pr_auc","brier_score","log_loss"]],
                 hide_index=True, use_container_width=True)

st.divider()
st.subheader("Explore GoalMetrics")
st.write("Use the pages in the sidebar to open the xG Predictor, Shot Explorer, Player and Team Analytics, Model Laboratory, Explainable AI, Threshold Explorer, Dataset Explorer and Research & Methodology.")

st.info("To activate interactive predictions, copy the saved Phase 5 model bundle into `models/`, the Phase 3 dataset into `data/phase3/`, and the Phase 5/6 outputs into their documented folders. See README.md.")

report = REPORT_DIR / "Football_xG_Machine_Learning_Final_Academic_Report.docx"
if report.exists():
    st.download_button("Download academic report", report.read_bytes(), file_name=report.name,
                       mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document")
