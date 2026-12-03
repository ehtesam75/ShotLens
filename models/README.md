# Saved Phase 5 model bundle

Copy these seven files from the corrected Phase 5 60-feature Kaggle output:

- decision_tree.joblib
- random_forest.joblib
- linear_svm_calibrated.joblib
- knn_nearest_neighbors_index.joblib
- tree_rf_imputer.joblib
- knn_svm_preprocessor.joblib
- knn_training_labels.npy

Also copy `phase5_summary.json` into `data/phase5/`.

Do not use the earlier 62-feature model bundle. The KNN artifact is a fitted nearest-neighbour search index; its training labels and scaled preprocessing object are also required.
