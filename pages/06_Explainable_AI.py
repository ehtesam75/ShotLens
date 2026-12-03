import streamlit as st
import pandas as pd
import plotly.express as px
from config.project_results import SHAP_TOP15
from utils.charts import DARK_LAYOUT
from utils.page_layout import apply_page_layout

apply_page_layout()
st.title("Explainable AI — SHAP")
st.caption("Understand how the Random Forest uses the 60 approved shot features.")
df=pd.DataFrame(SHAP_TOP15).sort_values("mean_abs_shap")
fig=px.bar(df,x="mean_abs_shap",y="feature",orientation="h",title="Top Random Forest features by mean absolute SHAP",color="mean_abs_shap",color_continuous_scale=["#1F4D3E","#34D399","#D9F99D"])
fig.update_layout(**DARK_LAYOUT,height=650)
st.plotly_chart(fig,use_container_width=True)
st.dataframe(df.sort_values("mean_abs_shap",ascending=False),hide_index=True,use_container_width=True)
st.subheader("Interpretation")
st.markdown("""
- **Goalkeeper distance to shot:** goalkeeper position relative to the shooter.
- **Shooting angle and shot distance:** central components of shot geometry.
- **Defenders goal-side:** defensive obstruction between shooter and goal.
- **Goal visibility:** how much of the goal is visible from the shot location.
""")
c1,c2=st.columns(2)
with c1:
    image=st.file_uploader("Upload the Phase 6 SHAP beeswarm image",type=["png","jpg","jpeg"],key="bee")
    if image: st.image(image,caption="Random Forest SHAP beeswarm")
with c2:
    image2=st.file_uploader("Upload the local SHAP waterfall image",type=["png","jpg","jpeg"],key="water")
    if image2: st.image(image2,caption="Individual-shot SHAP explanation")
st.markdown("SHAP values explain model contributions, not causal effects. The Phase 6 analysis used a reproducible sample of 1,000 held-out test shots.")
