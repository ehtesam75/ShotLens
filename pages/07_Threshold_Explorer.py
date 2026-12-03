import streamlit as st
import pandas as pd
import plotly.express as px
from config.project_results import THRESHOLD_SENSITIVITY
from utils.charts import DARK_LAYOUT
from utils.page_layout import apply_page_layout

apply_page_layout()
st.title("Threshold Explorer")
st.caption("Explore how the Random Forest threshold changes Goal/No Goal classifications.")
df=pd.DataFrame(THRESHOLD_SENSITIVITY)
selected=st.selectbox("Tested threshold",df.threshold.tolist(),format_func=lambda x:f"{x:.6f}" if abs(x-0.249407)<1e-6 else f"{x:.2f}")
row=df.loc[df.threshold==selected].iloc[0]
cols=st.columns(4)
for col,label,key in zip(cols,["Accuracy","Precision","Recall","F1-score"],["test_accuracy","test_precision","test_recall","test_f1"]):
    col.metric(label,f"{row[key]:.2%}" if key!="test_f1" else f"{row[key]:.4f}")
a,b=st.columns(2)
a.metric("False positives",f"{int(row.test_fp):,}")
b.metric("False negatives",f"{int(row.test_fn):,}")
melt=df.melt(id_vars="threshold",value_vars=["validation_f1","test_f1"],var_name="split",value_name="f1")
melt["split"]=melt.split.map({"validation_f1":"Validation","test_f1":"Test (descriptive)"})
fig=px.line(melt,x="threshold",y="f1",color="split",markers=True,title="F1-score across tested thresholds")
fig.add_vline(x=0.249407,line_dash="dash",line_color="#34D399",annotation_text="Selected using validation")
fig.update_layout(**DARK_LAYOUT)
st.plotly_chart(fig,use_container_width=True)
st.dataframe(df,hide_index=True,use_container_width=True)
st.markdown("0.249407 remains selected because it achieved the highest validation F1 among the six tested thresholds. Test results were not used to choose it.")
st.caption("Thresholds change binary labels only; continuous xG probabilities remain unchanged.")
