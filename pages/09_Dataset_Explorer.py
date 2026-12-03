import streamlit as st
import pandas as pd
from utils.data_loader import load_shots
from utils.page_layout import apply_page_layout

apply_page_layout()
st.title("Dataset Explorer")
st.caption("Inspect the shot-level StatsBomb/Open-xG dataset.")
uploaded=st.file_uploader("Upload Phase 3 shots.parquet",type=["parquet"])
df=load_shots(uploaded)
if df is None:
    st.info("Place shots.parquet in data/phase3/ or upload it above."); st.stop()
a,b,c=st.columns(3)
a.metric("Rows",f"{len(df):,}")
b.metric("Columns",f"{len(df.columns):,}")
c.metric("Matches",f"{df.match_id.nunique():,}" if "match_id" in df else "—")
if "split" in df:
    split=df.assign(split=df.split.astype(str).str.lower()).groupby("split").agg(shots=("shot_id","size"),goals=("is_goal","sum")).reset_index()
    st.subheader("Data partitions")
    st.dataframe(split,hide_index=True,use_container_width=True)
cols=[c for c in ["competition_name","season_name","match_date","team_name","player_name","x","y","distance","angle","under_pressure","is_goal","statsbomb_xg","split"] if c in df]
st.subheader("Sample records")
st.dataframe(df[cols].head(100),use_container_width=True)
st.subheader("Missing values")
missing=df[cols].isna().sum().rename("missing_count").to_frame()
missing["missing_percent"]=missing.missing_count/len(df)*100
st.dataframe(missing.sort_values("missing_count",ascending=False),use_container_width=True)
st.download_button("Download sample CSV",df[cols].head(5000).to_csv(index=False).encode(),file_name="goalmetrics_dataset_sample.csv")
