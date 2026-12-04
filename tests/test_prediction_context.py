import unittest

import numpy as np
import pandas as pd

from config.feature_schema import FEATURES
from utils.paths import PHASE6_DIR
from utils.prediction_context import (
    HIGH_IMPORTANCE_FEATURES,
    context_action,
    summarize_prediction_context,
)


class PredictionContextTests(unittest.TestCase):
    def test_priority_features_match_phase6_random_forest_shap_ranking(self):
        shap = pd.read_csv(PHASE6_DIR / "shap_feature_importance.csv")
        actual = shap.sort_values(
            "mean_absolute_shap", ascending=False
        ).head(len(HIGH_IMPORTANCE_FEATURES))
        self.assertEqual(
            tuple(actual["feature"]),
            tuple(name for name, _ in HIGH_IMPORTANCE_FEATURES),
        )
        np.testing.assert_allclose(
            actual["mean_absolute_shap"].to_numpy(),
            [value for _, value in HIGH_IMPORTANCE_FEATURES],
            rtol=0,
            atol=1e-15,
        )

    def test_all_known_features_are_complete_and_zero_is_known(self):
        vector = dict.fromkeys(FEATURES, 0)
        context = summarize_prediction_context(vector)

        self.assertEqual(context.known_count, 60)
        self.assertEqual(context.unknown_count, 0)
        self.assertEqual(context.completeness_percent, 100)
        self.assertEqual(context.status, "Complete Context")
        self.assertEqual(context.high_importance_missing, ())

    def test_low_importance_unknown_is_partial_and_nan_is_unknown(self):
        vector = dict.fromkeys(FEATURES, 0)
        vector["under_pressure"] = None
        vector["first_time"] = np.nan
        context = summarize_prediction_context(vector)

        self.assertEqual(context.known_count, 58)
        self.assertEqual(context.unknown_count, 2)
        self.assertEqual(context.unknown_features, ("under_pressure", "first_time"))
        self.assertEqual(context.status, "Partial Context")
        self.assertEqual(context.high_importance_missing, ())

    def test_missing_high_importance_features_are_reported_in_shap_order(self):
        vector = dict.fromkeys(FEATURES, 0)
        vector["nearest_def_dist"] = None
        vector["gk_dist_to_shot"] = np.nan
        vector["angle"] = None
        context = summarize_prediction_context(vector)

        self.assertEqual(
            context.high_importance_missing,
            ("gk_dist_to_shot", "angle", "nearest_def_dist"),
        )
        self.assertEqual(context.status, "Important Context Missing")

    def test_remediation_links_match_missing_feature_source(self):
        self.assertEqual(
            context_action("gk_dist_to_shot"),
            ("Place goalkeeper on pitch", "interactive-pitch"),
        )
        self.assertEqual(
            context_action("n_def_goal_side"),
            ("Add defenders to pitch", "interactive-pitch"),
        )
        self.assertEqual(
            context_action("angle"),
            ("Set shot position or angle", "shooting-angle"),
        )
        self.assertEqual(
            context_action("under_pressure"),
            ("Review shot information", "shot-information"),
        )


if __name__ == "__main__":
    unittest.main()
