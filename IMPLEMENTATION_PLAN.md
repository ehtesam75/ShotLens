# GoalMetrics Implementation Plan

## Architecture
- Frontend: Streamlit multipage application with a dark football-analytics theme.
- Model inference: the saved Phase 5 scikit-learn artifacts; no retraining.
- Data: Phase 3 `shots.parquet`, Phase 5 predictions/model bundle, Phase 6 CSV outputs.
- Visualization: Plotly for interactive charts and shot maps; SHAP summary values from Phase 6.
- Deployment: local development first; hosted deployment after model compatibility, memory, and data licensing checks.

## Build sequence
1. Foundation: theme, dashboard, navigation, project metadata.
2. Artifact integration: copy Phase 3, Phase 5 and Phase 6 outputs into their documented folders.
3. Prediction: exact 60-feature single-shot and batch inference for all four models.
4. Historical analytics: shot map, dataset explorer, player xG and team xG.
5. Model transparency: model comparison, StatsBomb benchmark, SHAP and threshold explorer.
6. Research page: methodology, dataset, model details, attribution and academic report.
7. QA: compare app probabilities with saved Phase 5 predictions for a known test batch; test missing-feature handling and all pages.
8. Deployment: deploy only after dependency pinning and artifact-size checks.

## Acceptance checks
- Corrected 60-feature bundle loads using the same scikit-learn version as training.
- A sample batch reproduces saved Phase 5 probabilities within numerical tolerance.
- Input order follows the exact 60-feature schema.
- `one_on_one`, `open_goal`, `is_goal`, `outcome`, and `statsbomb_xg` are not accepted as predictors.
- xG displays continuous probabilities; thresholds are separate classification controls.
- Player/team totals are clearly labelled as historical held-out-test records.
