import pandas as pd
import streamlit as st
from utils.paths import DATASET_PATH, TEST_PREDICTIONS_PATH, PHASE6_DIR

@st.cache_data(show_spinner=False)
def _read_parquet(path):
    return pd.read_parquet(path)

@st.cache_data(show_spinner=False)
def _read_csv(path):
    return pd.read_csv(path)

def load_shots(uploaded=None):
    if uploaded is not None:
        return pd.read_parquet(uploaded)
    return _read_parquet(str(DATASET_PATH)) if DATASET_PATH.exists() else None

def load_test_predictions(uploaded=None):
    if uploaded is not None:
        return pd.read_parquet(uploaded)
    return _read_parquet(str(TEST_PREDICTIONS_PATH)) if TEST_PREDICTIONS_PATH.exists() else None

def load_phase6_csv(filename, uploaded=None):
    if uploaded is not None:
        return pd.read_csv(uploaded)
    path = PHASE6_DIR / filename
    return _read_csv(str(path)) if path.exists() else None

def make_test_shot_table(shots, predictions):
    required_shots = {"shot_id", "match_id", "split", "is_penalty", "is_goal"}
    required_predictions = {
        "shot_id", "match_id", "p_goal_decision_tree", "p_goal_knn",
        "p_goal_svm", "p_goal_random_forest", "p_goal_statsbomb",
    }
    if not required_shots.issubset(shots.columns):
        raise ValueError(f"shots.parquet missing: {sorted(required_shots - set(shots.columns))}")
    if not required_predictions.issubset(predictions.columns):
        raise ValueError(f"test_predictions.parquet missing: {sorted(required_predictions - set(predictions.columns))}")
    test = shots[(shots.is_penalty == 0) & (shots.split.astype(str).str.lower() == "test")].copy()
    if test.shot_id.duplicated().any() or predictions.shot_id.duplicated().any():
        raise ValueError("Duplicate shot IDs found; cannot safely join predictions.")
    joined = test.merge(predictions[list(required_predictions)], on=["shot_id", "match_id"],
                        how="inner", validate="one_to_one")
    if len(joined) != 19863:
        raise ValueError(f"Expected 19,863 held-out test shots after join; found {len(joined)}.")
    joined["actual_goal"] = joined["is_goal"].astype(int)
    return joined

def data_upload_help():
    st.info("Attach Phase 3 `shots.parquet` and Phase 5 `test_predictions.parquet`, or place them in data/phase3/ and data/phase5/.")
