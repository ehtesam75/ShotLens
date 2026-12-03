import streamlit as st
import pandas as pd
import plotly.express as px
from config.project_results import TEST_METRICS,VALIDATION_METRICS,MODEL_CONFIGS
from utils.charts import DARK_LAYOUT
from utils.page_layout import apply_page_layout

apply_page_layout()
st.title("Machine Learning Model Laboratory")
st.caption("Compare the four trained algorithms against StatsBomb's external xG benchmark.")
test=pd.DataFrame(TEST_METRICS)
validation=pd.DataFrame(VALIDATION_METRICS)
st.subheader("Held-out test performance")
st.dataframe(test[["model","accuracy","precision","recall","f1","roc_auc","pr_auc","brier_score","log_loss"]],hide_index=True,use_container_width=True)
metric=st.selectbox("Metric",["roc_auc","pr_auc","brier_score","log_loss","f1","accuracy"])
ordered=test.sort_values(metric,ascending=metric in ["brier_score","log_loss"])
fig=px.bar(ordered,x=metric,y="model",orientation="h",color="model",title=f"Test comparison — {metric}",text=ordered[metric].map(lambda x:f"{x:.4f}"))
fig.update_layout(**DARK_LAYOUT,showlegend=False)
st.plotly_chart(fig,use_container_width=True)
st.subheader("Validation results")
st.dataframe(validation[["model","brier_score","log_loss","roc_auc","pr_auc","f1"]],hide_index=True,use_container_width=True)
st.subheader("Selected configurations")
st.json(MODEL_CONFIGS)
st.markdown("Random Forest was selected using validation results. On the held-out test set it achieved the best ROC-AUC (0.8168) and Log Loss (0.2353) among the four ML models. StatsBomb is an external benchmark, not a fifth algorithm.")
st.caption("Test goal prevalence is 8.73%; accuracy should be interpreted alongside F1, PR-AUC and probability metrics.")
