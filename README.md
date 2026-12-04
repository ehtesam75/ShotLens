# Shot Lens

Shot Lens is a local Streamlit dashboard for exploring historical football shot quality and the saved Phase 5 expected-goals models. It is an academic research demonstrator: it does not provide live scores, current player data, or model training.

## What is included

- **Interactive xG Predictor:** place a shooter, up to 10 defenders, up to 10 teammates, and one goalkeeper on a responsive StatsBomb 120 × 80 pitch. Enter shot and possession context and compare Decision Tree, KNN, SVM, and Random Forest probabilities.
- **Feature diagnostics:** inspect the exact 60-feature model input, missing values, scenario changes, and model probabilities.
- **Feature Guide:** search and filter the 60 model features by category, explanation, or input source.
- **Historical analytics:** Shot Explorer, Player Analytics, Team Analytics, Model Lab, Explainable AI, Threshold Explorer, Calibration Dashboard, and Dataset Explorer.
- **Research & Methodology:** review the dataset partitions, feature groups, saved model configurations, and evaluation approach.

## Project facts

- 100,864 match-play shots across 24 competitions and 3,961 matches.
- 99,746 non-penalty shots are included in the modelling population; 10,233 were goals.
- The final model schema contains 60 features.
- `one_on_one` and `open_goal` are excluded from model inputs to avoid potential hindsight leakage.
- The four saved algorithms are Decision Tree, KNN, SVM, and Random Forest. Random Forest is the primary model.
- The Random Forest validation-selected classification threshold is approximately `0.249407`. Thresholds affect binary classifications, not continuous xG probabilities.
- StatsBomb xG is shown as an external benchmark, not as a fifth trained model.

## Requirements

Use Python 3.13. The dependency manifest pins the core model/runtime versions:

| Package | Version |
| --- | --- |
| NumPy | 2.1.3 |
| Pandas | 2.3.3 |
| scikit-learn | 1.6.1 |
| Joblib | 1.6.0 |

Streamlit, PyArrow, Plotly, Matplotlib, and Pillow are also listed in `requirements.txt`.

## Install on Windows

Run these commands from the project root in PowerShell. They install packages only in the project-local `.venv`.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Verify Python and the pinned packages:

```powershell
.\.venv\Scripts\python.exe --version
.\.venv\Scripts\python.exe -c "import numpy, pandas, sklearn, joblib; print('NumPy', numpy.__version__); print('Pandas', pandas.__version__); print('scikit-learn', sklearn.__version__); print('Joblib', joblib.__version__)"
```

## Run locally

From the project root:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local address printed by Streamlit, normally [http://localhost:8501](http://localhost:8501).

## Data and saved artifacts

The app reads the existing Phase 3, Phase 5, and Phase 6 outputs from these locations:

```text
data/
  phase3/
    shots.parquet
  phase5/
    phase5_summary.json
    test_predictions.parquet
  phase6/
    calibration_bins_all_models.csv
    calibration_metrics_all_models.csv
    player_xg_all_test_records.csv
    player_xg_min10_test_records.csv
    shap_feature_importance.csv
    team_xg_by_competition_season.csv
models/
  decision_tree.joblib
  knn_nearest_neighbors_index.joblib
  knn_svm_preprocessor.joblib
  knn_training_labels.npy
  linear_svm_calibrated.joblib
  random_forest.joblib
  tree_rf_imputer.joblib
```

These are saved outputs, not training inputs. If a data file is unavailable, some analytics pages offer an upload control. The Predictor requires the complete saved model bundle and `data/phase5/phase5_summary.json`; it reports missing artifacts rather than silently substituting models.

The `models/` folder must contain the corrected **60-feature** Phase 5 bundle. Do not substitute the earlier 62-feature artifacts. The KNN artifact is a fitted nearest-neighbor index; inference also requires its saved labels and preprocessing object.

## Prediction behavior

- The Predictor builds features from the pitch and manual shot, pass, and possession controls. It does not infer unavailable context.
- Pitch calculations follow the original [Open-xG feature definitions](https://github.com/NoahKasdorf/open-xg/blob/c1f19d961b298ae8b0399db8526a0236b918ae8f/src/data/features.py) and [data conventions](https://github.com/NoahKasdorf/open-xg/blob/c1f19d961b298ae8b0399db8526a0236b918ae8f/docs/Data.md), using StatsBomb's 120 × 80 coordinates.
- Unknown inputs remain missing and are handled by the saved training-fitted preprocessors; they are not guessed as zero. A known zero remains distinct from an unknown value.
- The Predictor's context card reports known/unknown inputs and highlights missing features using the Phase 6 global Random Forest SHAP ranking. Input completeness describes availability, not confidence; global feature importance is not an individual-shot explanation.
- The tree models use the saved tree imputer. SVM uses the saved calibrated estimator and preprocessing. KNN uses the saved nearest-neighbor index, training labels, and the Phase 5 distance-weighted inference procedure.
- The application reuses the saved models and thresholds. It does not retrain or alter model artifacts.
- SHAP content is the saved global feature-importance analysis; it is not a causal explanation or a per-shot SHAP calculation.

## Tests

Run the project tests from the root directory:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite covers pitch geometry and freeze-frame calculations, feature schema and missing-value handling, player IDs, saved-model prediction parity, and the requested pitch-scenario regression checks. Tests that compare saved predictions require the Phase 3/Phase 5 data and model artifacts described above.

## Project structure

```text
app.py                  Home dashboard
pages/                  Streamlit pages
components/              Interactive pitch component
config/                  Feature schema, explanations, and reported results
utils/                   Data loading, features, inference, and shared layout
assets/                  Shared visual styling
data/                    Phase 3, Phase 5, and Phase 6 outputs
models/                  Saved Phase 5 inference artifacts
reports/                 Audit and research deliverables
sample_inputs/           Example input template
tests/                   Geometry, feature, and prediction regression tests
```

## Data attribution

The project uses StatsBomb Open Data and Open-xG feature definitions. Follow the applicable StatsBomb Open Data terms and attribution requirements when using or publishing the data. The dashboard is based on historical records and is not an official StatsBomb product.
