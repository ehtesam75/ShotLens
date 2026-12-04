import unittest

import numpy as np
import pandas as pd

from config.feature_schema import FEATURES
from utils.artifacts import load_artifacts
from utils.pitch_component import validate_pitch_state
from utils.paths import DATASET_PATH, TEST_PREDICTIONS_PATH
from utils.prediction import predict_all_models
from utils.prediction_context import summarize_prediction_context
from utils.shot_features import build_feature_vector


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

    def test_requested_pitch_scenarios_update_features_and_all_predictions(self):
        bundle, missing = load_artifacts()
        self.assertIsNotNone(bundle, f"Missing saved model files: {missing}")
        model_columns = (
            "p_goal_decision_tree",
            "p_goal_knn",
            "p_goal_svm",
            "p_goal_random_forest",
        )
        scenarios = [
            [
                {"id": "gk", "role": "goalkeeper", "x": 118, "y": 40},
            ],
            [
                {"id": "gk", "role": "goalkeeper", "x": 118, "y": 40},
                {"id": "d1", "role": "defender", "x": 110, "y": 40},
                {"id": "d2", "role": "defender", "x": 113, "y": 40},
            ],
            [
                {"id": "gk", "role": "goalkeeper", "x": 116, "y": 40},
                {"id": "d1", "role": "defender", "x": 110, "y": 40},
                {"id": "d2", "role": "defender", "x": 113, "y": 40},
            ],
        ]
        features = []
        predictions = []

        for players in scenarios:
            state = validate_pitch_state(
                {"players": players, "selectedId": players[0]["id"]}
            )
            self.assertEqual(
                [(player["x"], player["y"]) for player in state["players"]],
                [(player["x"], player["y"]) for player in players],
            )
            vector = build_feature_vector(
                105, 40, {}, state["players"], frame_complete=True
            )
            features.append(vector)
            predictions.append(
                predict_all_models(
                    pd.DataFrame([vector], columns=FEATURES), bundle
                ).iloc[0]
            )

        initial, with_defenders, moved_goalkeeper = features
        self.assertEqual(initial["n_def_within_2y"], 0)
        self.assertEqual(initial["n_def_within_5y"], 0)
        self.assertEqual(initial["n_def_goal_side"], 0)
        self.assertEqual(initial["n_def_in_triangle"], 0)
        self.assertIsNone(initial["nearest_def_dist"])
        self.assertEqual(initial["gk_found"], 1)
        self.assertEqual(initial["gk_dist_to_shot"], 13)
        self.assertEqual(initial["gk_dist_to_goal_line"], 2)
        self.assertEqual(initial["gk_dist_to_goal_center"], 2)
        self.assertEqual(initial["gk_offset_from_shot_line"], 0)
        self.assertEqual(initial["gk_in_triangle"], 1)
        self.assertEqual(initial["gk_goal_side"], 1)
        self.assertAlmostEqual(initial["goal_visible_frac"], 24 / 33)
        self.assertEqual(initial["goal_visible_frac_no_gk"], 1)

        self.assertEqual(with_defenders["n_def_within_2y"], 0)
        self.assertEqual(with_defenders["n_def_within_5y"], 1)
        self.assertEqual(with_defenders["n_def_goal_side"], 2)
        self.assertEqual(with_defenders["n_def_in_triangle"], 2)
        self.assertEqual(with_defenders["nearest_def_dist"], 5)
        self.assertEqual(with_defenders["gk_found"], 1)
        self.assertEqual(with_defenders["gk_dist_to_shot"], 13)
        self.assertEqual(with_defenders["gk_dist_to_goal_line"], 2)
        self.assertEqual(with_defenders["gk_dist_to_goal_center"], 2)
        self.assertEqual(with_defenders["gk_offset_from_shot_line"], 0)
        self.assertEqual(with_defenders["gk_in_triangle"], 1)
        self.assertEqual(with_defenders["gk_goal_side"], 1)
        self.assertAlmostEqual(with_defenders["goal_visible_frac"], 20 / 33)
        self.assertAlmostEqual(with_defenders["goal_visible_frac_no_gk"], 20 / 33)

        self.assertEqual(moved_goalkeeper["n_def_within_2y"], 0)
        self.assertEqual(moved_goalkeeper["n_def_within_5y"], 1)
        self.assertEqual(moved_goalkeeper["n_def_goal_side"], 2)
        self.assertEqual(moved_goalkeeper["n_def_in_triangle"], 2)
        self.assertEqual(moved_goalkeeper["nearest_def_dist"], 5)
        self.assertEqual(moved_goalkeeper["gk_found"], 1)
        self.assertEqual(moved_goalkeeper["gk_dist_to_shot"], 11)
        self.assertEqual(moved_goalkeeper["gk_dist_to_goal_line"], 4)
        self.assertEqual(moved_goalkeeper["gk_dist_to_goal_center"], 4)
        self.assertEqual(moved_goalkeeper["gk_offset_from_shot_line"], 0)
        self.assertEqual(moved_goalkeeper["gk_in_triangle"], 1)
        self.assertEqual(moved_goalkeeper["gk_goal_side"], 1)
        self.assertAlmostEqual(moved_goalkeeper["goal_visible_frac"], 20 / 33)
        self.assertAlmostEqual(moved_goalkeeper["goal_visible_frac_no_gk"], 20 / 33)

        actual_predictions = np.asarray(
            [
                [float(prediction[column]) for column in model_columns]
                for prediction in predictions
            ]
        )
        expected_predictions = np.asarray(
            [
                [
                    0.32298136645962733,
                    0.32421980155559194,
                    0.6308222041858277,
                    0.238162572601454,
                ],
                [
                    0.18396946564885497,
                    0.1773391666347252,
                    0.15769168911769996,
                    0.18919700857250246,
                ],
                [
                    0.25360954174513495,
                    0.2167036480364249,
                    0.17707066551641573,
                    0.22994102777033598,
                ],
            ]
        )
        np.testing.assert_allclose(
            actual_predictions, expected_predictions, rtol=1e-8, atol=1e-8
        )

    def test_context_quality_scenarios_keep_all_model_predictions_available(self):
        bundle, missing = load_artifacts()
        self.assertIsNotNone(bundle, f"Missing saved model files: {missing}")
        model_columns = (
            "p_goal_decision_tree",
            "p_goal_knn",
            "p_goal_svm",
            "p_goal_random_forest",
        )
        manual = {
            "body_part": "Head",
            "technique": "Normal",
            "shot_type": "Open Play",
            "play_pattern": "Regular Play",
            "under_pressure": False,
            "first_time": False,
            "aerial_won": False,
            "follows_dribble": False,
            "redirect": False,
            "is_rebound": False,
            "kp_present": False,
            "prev_carry": False,
            "poss_duration_s": 0.0,
        }
        players = [
            {"id": "d1", "role": "defender", "x": 110, "y": 38},
            {"id": "gk", "role": "goalkeeper", "x": 118, "y": 40},
        ]
        complete = build_feature_vector(
            105, 40, manual, players, frame_complete=True
        )
        scenarios = [
            ("complete", complete, 60, 0, "Complete Context"),
            (
                "low-importance-missing",
                {**complete, "under_pressure": None},
                59,
                0,
                "Partial Context",
            ),
            (
                "high-importance-missing",
                {
                    **complete,
                    "gk_dist_to_shot": None,
                    "angle": None,
                    "n_def_goal_side": None,
                    "goal_visible_frac_no_gk": None,
                },
                56,
                4,
                "Important Context Missing",
            ),
        ]

        for label, feature_vector, known, important_missing, status in scenarios:
            with self.subTest(scenario=label):
                context = summarize_prediction_context(feature_vector)
                self.assertEqual(context.known_count, known)
                self.assertEqual(
                    len(context.high_importance_missing), important_missing
                )
                self.assertEqual(context.status, status)
                values = pd.DataFrame([feature_vector], columns=FEATURES)
                self.assertEqual(len(values.columns), 60)
                if important_missing:
                    self.assertTrue(
                        pd.isna(values.loc[0, "gk_dist_to_shot"])
                    )
                predictions = predict_all_models(values, bundle)
                self.assertSetEqual(set(predictions.columns), set(model_columns))
                self.assertTrue(np.isfinite(predictions.to_numpy()).all())


if __name__ == "__main__":
    unittest.main()
