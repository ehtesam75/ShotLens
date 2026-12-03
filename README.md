# GoalMetrics — Football xG Analytics

A dark-themed Streamlit website that reuses the existing Football xG project. It does **not** retrain the models.

## Project facts embedded in the dashboard

- 100,864 total match-play shots
- 99,746 non-penalty modelling shots
- 10,233 non-penalty goals
- 24 competitions and 3,961 matches
- 60 model input features
- Excluded potential hindsight-bias fields: `one_on_one`, `open_goal`
- Four algorithms: Decision Tree, KNN, SVM, Random Forest
- Primary model: Random Forest
- Validation-selected Random Forest threshold: 0.2494067882

StatsBomb xG is an external benchmark, not a fifth algorithm. All displayed project metrics are taken from the user's Phase 5 and Phase 6 summaries.

## Pages

1. Overview dashboard
2. xG Predictor
3. Shot Explorer
4. Player Analytics
5. Team Analytics
6. Machine Learning Model Laboratory
7. Explainable AI (SHAP)
8. Threshold Explorer
9. Dataset Explorer
10. Research & Methodology
11. Feature Guide

## Folder structure

```text
GoalMetrics_Streamlit/
├── app.py
├── requirements.txt
├── README.md
├── IMPLEMENTATION_PLAN.md
├── .streamlit/config.toml
├── assets/custom.css
├── config/feature_schema.py
├── config/project_results.py
├── data/
│   ├── phase3/shots.parquet
│   ├── phase5/phase5_summary.json
│   ├── phase5/test_predictions.parquet
│   └── phase6/*.csv
├── models/*.joblib and *.npy
├── pages/
└── utils/
```

## 1. Install

Use Python 3.10 or 3.11.

### Windows PowerShell

```powershell
cd GoalMetrics_Streamlit
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### macOS / Linux

```bash
cd GoalMetrics_Streamlit
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 2. Copy the existing Kaggle outputs

Kaggle paths such as `/kaggle/input/...` do not exist on your local computer or on Streamlit hosting. Download the required output files from your saved Kaggle notebook versions.

### Phase 3

Copy:
- `shots.parquet` → `data/phase3/shots.parquet`

### Phase 5 — corrected 60-feature version only

Copy:
- `phase5_summary.json` → `data/phase5/phase5_summary.json`
- `test_predictions.parquet` → `data/phase5/test_predictions.parquet`

Copy these saved model artifacts into `models/`:
- `decision_tree.joblib`
- `random_forest.joblib`
- `linear_svm_calibrated.joblib`
- `knn_nearest_neighbors_index.joblib`
- `tree_rf_imputer.joblib`
- `knn_svm_preprocessor.joblib`
- `knn_training_labels.npy`

These names and the KNN inference procedure follow the saved Phase 5 notebook. The KNN file is a fitted `NearestNeighbors` index, not a standard KNN classifier; the application reuses the training labels and inverse-distance weighting used in Phase 5.

### Phase 6 — final refined output

Copy these files from `/kaggle/working/phase6_final_outputs/` into `data/phase6/`:
- `team_xg_by_competition_season.csv`
- `player_xg_min10_test_records.csv`
- `player_xg_all_test_records.csv`
- `calibration_metrics_all_models.csv`
- `calibration_bins_all_models.csv`
- `shap_feature_importance.csv`

Optional: copy the final academic report into `reports/Football_xG_Machine_Learning_Final_Academic_Report.docx`.

## 3. Important scikit-learn compatibility check

The saved estimators were serialized in the Kaggle training environment. Scikit-learn does not guarantee that serialized models will load correctly across arbitrary versions.

Run this in the Kaggle Phase 5 environment and record the exact version:

```python
import sklearn, numpy, pandas, joblib
print("scikit-learn:", sklearn.__version__)
print("NumPy:", numpy.__version__)
print("Pandas:", pandas.__version__)
print("Joblib:", joblib.__version__)
```

Install the same scikit-learn version locally before loading the `.joblib` files. Do not assume the newest release is compatible.

## 4. Run

```bash
streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

## 5. Prediction integrity

The Phase 5 models require the full 60-feature engineered vector. The Predictor builds that vector from the pitch positions and shot-context controls; batch CSV prediction is not part of this interactive page.

The xG Predictor now includes an interactive StatsBomb 120 × 80 SVG pitch. Screen pointer positions are transformed through the SVG viewBox into StatsBomb coordinates and rounded to 0.01 pitch yards to avoid floating-point noise at exact distance cutoffs. Place the shooter, up to 10 defenders, up to 10 teammates and one goalkeeper; drag, select, remove or reset markers. The adjacent panel accepts shot, pass and possession context, displays automatic geometry and freeze-frame calculations, and shows all four saved model probabilities.

Pitch geometry and freeze-frame calculations follow the Open-xG feature definitions in [`features.py`](https://github.com/NoahKasdorf/open-xg/blob/c1f19d961b298ae8b0399db8526a0236b918ae8f/src/data/features.py) and [`Data.md`](https://github.com/NoahKasdorf/open-xg/blob/c1f19d961b298ae8b0399db8526a0236b918ae8f/docs/Data.md), reimplemented locally. This preserves the shooting direction and goal posts, the inclusive shooting triangle, 2/5-yard defender radii, goal-side comparison, and sampled goal-visibility radii. Unknown manual inputs stay missing. The pitch-placement frame is used by default; unplaced players are absent from that scenario. Uncheck the frame option to send position-derived features as unknown instead.

The app does not infer unavailable preceding-pass or shot context. Blank values are processed by the saved training-fitted imputation objects; predictions with many unknown features should be treated cautiously. Phase 6 provides global mean-absolute SHAP values only, so the Predictor labels them as global context rather than per-shot explanations.

Inference reuses:
- Decision Tree and Random Forest: saved tree imputer followed by `predict_proba`.
- SVM: saved imputation/scaling pipeline and calibrated `predict_proba`.
- KNN: saved scaled nearest-neighbour index, training labels, 51 neighbours and inverse-distance weighting.

The app reads validation-selected thresholds from the Phase 5 summary. Thresholds affect binary Goal/No Goal labels only; xG remains the continuous probability.

## 6. Historical-data notice

The current data and player/team summaries are historical test-competition records. This version has no live match feed, current player data or live league tables.

## 7. Attribution

The project uses StatsBomb Open Data. Review and follow the current StatsBomb Public Data User Agreement and attribution requirements before publishing or sharing the website. Do not redistribute underlying data outside the applicable terms.

## 8. Implementation status

The starter includes the full navigation and page structure, actual Phase 5/6 result dashboards, threshold explorer, SHAP feature importance, data upload interfaces and saved-artifact inference code. Pages that need source data or trained artifacts become fully interactive after the files above are copied into the project folders.

## 9. Pitch simulator checks

Run the focused geometry, schema, unknown-value and saved-prediction parity tests from the project root:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

For manual UI testing, run `streamlit run app.py`, open **xG Predictor**, place a shooter and player markers, try dragging/removal/reset, and confirm the feature input and four probabilities update. The debug expander shows the exact 60 inputs sent to the models, and the scenario comparison shows feature and probability changes from the previous input. Add every player you want represented; unplaced players are not included. Compare predictions from a fully entered test shot with the automated Phase 5 parity test; manually assembled scenarios are not expected to match a historical shot unless all 60 inputs match.

The **Feature diagnostics** expander compares baseline/current values, source and status for all 60 inputs, reports available versus imputed fields, and shows baseline/current plus previous/current probabilities for all four models. The first scored scenario becomes the diagnostic baseline; use the baseline button to replace it. The controlled one-feature sensitivity and UI-mapping results are in `reports/feature_sensitivity_audit.csv`. The sensitivity probes use training-observed alternatives where available; `ff_available` is constant in the training split, so its alternate value is explicitly marked out of support.

The **Feature Guide** sidebar page provides a searchable, category-filtered explanation of each canonical model input, its source, units or encoding, missing-value meaning, and the reason `one_on_one` and `open_goal` are excluded.
