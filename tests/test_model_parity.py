import unittest

import numpy as np
import pandas as pd

from config.feature_schema import FEATURES
from utils.artifacts import load_artifacts
from utils.paths import DATASET_PATH, TEST_PREDICTIONS_PATH
from utils.prediction import predict_all_models


class SavedModelParityTests(unittest.TestCase):
    def test_all_saved_models_reproduce_phase5_test_predictions(self):
        bundle, missing = load_artifacts()
        self.assertIsNotNone(bundle, f"Missing saved model files: {missing}")

        shots = pd.read_parquet(DATASET_PATH)
        saved = pd.read_parquet(TEST_PREDICTIONS_PATH)
        held_out = shots.loc[
            (shots["is_penalty"] == 0)
            & (shots["split"].astype(str).str.lower() == "test")
        ].head(12)
        known = held_out.merge(
            saved,
            on=["shot_id", "match_id"],
            how="inner",
            validate="one_to_one",
        )
        self.assertEqual(len(known), 12)

        actual = predict_all_models(known[FEATURES], bundle)
        for column in (
            "p_goal_decision_tree",
            "p_goal_knn",
            "p_goal_svm",
            "p_goal_random_forest",
        ):
            with self.subTest(model=column):
                np.testing.assert_allclose(
                    actual[column].to_numpy(),
                    known[column].to_numpy(),
                    rtol=1e-8,
                    atol=1e-8,
                )


if __name__ == "__main__":
    unittest.main()
