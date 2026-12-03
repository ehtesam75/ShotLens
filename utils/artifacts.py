import json
from pathlib import Path
import joblib
import numpy as np
import streamlit as st
from utils.paths import MODEL_DIR, PHASE5_SUMMARY_PATH

EXPECTED_FILES = [
    "decision_tree.joblib", "random_forest.joblib", "linear_svm_calibrated.joblib",
    "knn_nearest_neighbors_index.joblib", "tree_rf_imputer.joblib",
    "knn_svm_preprocessor.joblib", "knn_training_labels.npy",
]

def artifact_status():
    return {name: (MODEL_DIR / name).exists() for name in EXPECTED_FILES}

@st.cache_resource(show_spinner="Loading saved xG models...")
def load_artifacts():
    missing = [name for name in EXPECTED_FILES if not (MODEL_DIR / name).exists()]
    if not PHASE5_SUMMARY_PATH.exists():
        missing.append("data/phase5/phase5_summary.json")
    if missing:
        return None, missing
    with PHASE5_SUMMARY_PATH.open("r", encoding="utf-8") as f:
        summary = json.load(f)
    if summary.get("feature_count") != 60 or set(summary.get("excluded_features", [])) != {"one_on_one", "open_goal"}:
        raise ValueError("Only the corrected Phase 5 60-feature model bundle is supported.")
    bundle = {
        "decision_tree": joblib.load(MODEL_DIR / "decision_tree.joblib"),
        "random_forest": joblib.load(MODEL_DIR / "random_forest.joblib"),
        "svm": joblib.load(MODEL_DIR / "linear_svm_calibrated.joblib"),
        "knn_index": joblib.load(MODEL_DIR / "knn_nearest_neighbors_index.joblib"),
        "tree_imputer": joblib.load(MODEL_DIR / "tree_rf_imputer.joblib"),
        "scaled_preprocessor": joblib.load(MODEL_DIR / "knn_svm_preprocessor.joblib"),
        "knn_training_labels": np.load(MODEL_DIR / "knn_training_labels.npy"),
        "summary": summary,
    }
    return bundle, []

