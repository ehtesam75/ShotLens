import pandas as pd
import streamlit as st
from config.feature_schema import FEATURES, FEATURE_GROUPS
from utils.artifacts import load_artifacts, artifact_status
from utils.prediction import predict_all_models, add_classifications

st.title("⚽ xG Predictor")
st.caption("Use the saved 60-feature models to estimate the probability that a shot becomes a goal.")
st.warning("The original models require all 60 engineered inputs. This page does not invent missing freeze-frame or goalkeeper context. Leave a value blank only when it is genuinely unavailable; the training-fitted imputer will handle it, but extensive missing context reduces reliability.")

missing = [name for name, exists in artifact_status().items() if not exists]
if missing:
    st.error("Missing Phase 5 model artifacts:")
    for name in missing:
        st.code(f"models/{name}")
bundle, missing_bundle = load_artifacts()
if bundle is None:
    st.info("Copy the corrected Phase 5 60-feature model bundle and data/phase5/phase5_summary.json into the project.")
    st.stop()

thresholds = bundle["summary"]["validation_selected_thresholds"]
mode = st.radio("Input method", ["Manual feature table (one shot)", "Upload CSV (batch)"], horizontal=True)

if mode == "Manual feature table (one shot)":
    rows = [{"feature": f, "value": None, "group": g}
            for g, fs in FEATURE_GROUPS.items() for f in fs]
    with st.form("manual_shot"):
        edited = st.data_editor(pd.DataFrame(rows), hide_index=True, use_container_width=True,
            num_rows="fixed", disabled=["feature","group"],
            column_config={"feature": st.column_config.TextColumn("Feature"),
                           "value": st.column_config.NumberColumn("Numeric value"),
                           "group": st.column_config.TextColumn("Feature group")})
        submitted = st.form_submit_button("Predict xG", type="primary", use_container_width=True)
    if submitted:
        vector = pd.DataFrame([{r["feature"]: r["value"] for _, r in edited.iterrows()}])
        filled = int(vector.notna().sum(axis=1).iloc[0])
        st.caption(f"Provided features: {filled}/60 ({filled/60:.1%})")
        if filled == 0:
            st.error("Enter at least some shot information before requesting a prediction.")
        else:
            if filled < 45:
                st.warning("Many features are blank. The saved training-fitted imputer will fill them, but this prediction may be less representative of a fully observed shot.")
            probs = predict_all_models(vector, bundle)
            probs = add_classifications(probs, thresholds)
            st.subheader("Predicted scoring probabilities")
            cols = st.columns(4)
            items = [("Decision Tree","p_goal_decision_tree"),("KNN","p_goal_knn"),
                     ("SVM","p_goal_svm"),("Random Forest","p_goal_random_forest")]
            for col,(name,field) in zip(cols,items):
                col.metric(name, f"{float(probs[field].iloc[0]):.1%}")
                col.caption(f"Threshold: {thresholds[name]:.3f}")
            st.success(f"Primary model — Random Forest xG: {float(probs['p_goal_random_forest'].iloc[0]):.1%}")
            st.dataframe(probs, use_container_width=True)
else:
    uploaded = st.file_uploader("Upload CSV with all 60 feature columns", type=["csv"])
    st.download_button("Download blank 60-feature CSV template",
        data=",".join(FEATURES)+"\n", file_name="goalmetrics_60_feature_template.csv", mime="text/csv")
    if uploaded:
        batch = pd.read_csv(uploaded)
        absent = sorted(set(FEATURES)-set(batch.columns))
        if absent:
            st.error(f"CSV is missing {len(absent)} required columns.")
            st.code(", ".join(absent))
        elif len(batch) > 5000:
            st.error("Batch uploads are limited to 5,000 shots in this first version.")
        elif st.button("Predict uploaded shots", type="primary"):
            probs = predict_all_models(batch, bundle)
            out = add_classifications(pd.concat([batch.reset_index(drop=True),probs.reset_index(drop=True)],axis=1), thresholds)
            st.dataframe(out.head(100), use_container_width=True)
            st.download_button("Download predictions", out.to_csv(index=False).encode(),
                file_name="goalmetrics_batch_predictions.csv", mime="text/csv")
