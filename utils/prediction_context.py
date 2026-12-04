"""Prediction input availability and Phase 6 global-importance context."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import pandas as pd

from config.feature_schema import FEATURE_GROUPS, FEATURES

HIGH_IMPORTANCE_FEATURES = (
    ("gk_dist_to_shot", 0.017081006872971715),
    ("angle", 0.01703302345393355),
    ("distance", 0.015034158100750693),
    ("n_def_goal_side", 0.013367519015954324),
    ("goal_visible_frac_no_gk", 0.011836436028546598),
    ("dx", 0.008801072421468008),
    ("goal_visible_frac", 0.00793106258205215),
    ("dy_abs", 0.007539926480034342),
    ("gk_dist_to_goal_line", 0.005928841872204098),
    ("nearest_def_dist", 0.005346771502716036),
)
CONTEXT_ACTIONS = {
    "gk_dist_to_shot": ("Place goalkeeper on pitch", "interactive-pitch"),
    "angle": ("Set shot position or angle", "shooting-angle"),
    "distance": ("Place shooter on pitch", "interactive-pitch"),
    "n_def_goal_side": ("Add defenders to pitch", "interactive-pitch"),
    "goal_visible_frac_no_gk": ("Add defenders to pitch", "interactive-pitch"),
    "dx": ("Place shooter on pitch", "interactive-pitch"),
    "goal_visible_frac": ("Add goalkeeper and defenders", "interactive-pitch"),
    "dy_abs": ("Place shooter on pitch", "interactive-pitch"),
    "gk_dist_to_goal_line": ("Place goalkeeper on pitch", "interactive-pitch"),
    "nearest_def_dist": ("Add defenders to pitch", "interactive-pitch"),
}


@dataclass(frozen=True)
class PredictionContext:
    known_features: tuple[str, ...]
    unknown_features: tuple[str, ...]
    high_importance_missing: tuple[str, ...]
    status: str

    @property
    def known_count(self) -> int:
        return len(self.known_features)

    @property
    def unknown_count(self) -> int:
        return len(self.unknown_features)

    @property
    def completeness_percent(self) -> float:
        return self.known_count / len(FEATURES) * 100


def context_action(feature: str) -> tuple[str, str]:
    """Return a short remediation action and the corresponding Predictor anchor."""
    if feature in CONTEXT_ACTIONS:
        return CONTEXT_ACTIONS[feature]
    for group, group_features in FEATURE_GROUPS.items():
        if feature in group_features:
            if group in {"Freeze-frame context", "Goalkeeper context", "Goal visibility"}:
                return "Complete freeze-frame on pitch", "interactive-pitch"
            return "Review shot information", "shot-information"
    return "Review shot information", "shot-information"


def summarize_prediction_context(
    feature_vector: Mapping[str, object],
) -> PredictionContext:
    """Summarize known inputs before preprocessing, keeping NaN as unknown."""
    unknown = tuple(
        name
        for name in FEATURES
        if name not in feature_vector or bool(pd.isna(feature_vector[name]))
    )
    unknown_set = set(unknown)
    known = tuple(name for name in FEATURES if name not in unknown_set)
    important_missing = tuple(
        name
        for name, _ in HIGH_IMPORTANCE_FEATURES
        if name in unknown_set
    )

    if not unknown:
        status = "Complete Context"
    elif important_missing:
        status = "Important Context Missing"
    else:
        status = "Partial Context"

    return PredictionContext(
        known_features=known,
        unknown_features=unknown,
        high_importance_missing=important_missing,
        status=status,
    )
