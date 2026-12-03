import numpy as np
import pandas as pd
from config.feature_schema import FEATURES

def _positive_probability(model, matrix):
    classes = list(model.classes_)
    if 1 not in classes:
        raise ValueError(f"Positive class 1 absent from classes: {classes}")
    return model.predict_proba(matrix)[:, classes.index(1)]

def _knn_distance_probability(index, scaled, labels, k=51):
    distances, indices = index.kneighbors(scaled, n_neighbors=k, return_distance=True)
    neighbour_labels = np.asarray(labels, dtype=int)[indices]
    zero = distances <= 1e-12
    weights = 1.0 / np.maximum(distances, 1e-12)
    has_zero = zero.any(axis=1)
    if has_zero.any():
        weights[has_zero] = zero[has_zero].astype(float)
    p = (weights * neighbour_labels).sum(axis=1) / np.maximum(weights.sum(axis=1), 1e-12)
    return np.clip(p, 1e-6, 1 - 1e-6)

def predict_all_models(frame: pd.DataFrame, bundle):
    missing = sorted(set(FEATURES) - set(frame.columns))
    if missing:
        raise ValueError(f"Input missing {len(missing)} required features: {missing}")
    X = frame[FEATURES].copy()
    for col in FEATURES:
        X[col] = pd.to_numeric(X[col], errors="coerce")
    tree_X = bundle["tree_imputer"].transform(X)
    scaled_X = bundle["scaled_preprocessor"].transform(X)
    return pd.DataFrame({
        "p_goal_decision_tree": _positive_probability(bundle["decision_tree"], tree_X),
        "p_goal_random_forest": _positive_probability(bundle["random_forest"], tree_X),
        "p_goal_svm": _positive_probability(bundle["svm"], scaled_X),
        "p_goal_knn": _knn_distance_probability(bundle["knn_index"], scaled_X, bundle["knn_training_labels"], 51),
    }, index=frame.index)

def add_classifications(probabilities, thresholds):
    out = probabilities.copy()
    names = {
        "Decision Tree": "p_goal_decision_tree", "KNN": "p_goal_knn",
        "SVM": "p_goal_svm", "Random Forest": "p_goal_random_forest",
    }
    for name, column in names.items():
        out[f"{name.lower().replace(' ', '_')}_class"] = (out[column] >= float(thresholds[name])).astype(int)
    return out
