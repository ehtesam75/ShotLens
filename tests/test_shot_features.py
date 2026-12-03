import math
import unittest

import numpy as np
import pandas as pd

from config.feature_schema import EXCLUDED_FEATURES, FEATURES
from config.feature_explanations import FEATURE_EXPLANATIONS
from utils.pitch_component import validate_pitch_state
from utils.paths import DATASET_PATH
from utils.shot_features import (
    FRAME_FEATURES,
    build_feature_vector,
    compute_frame_features,
    compute_geometry_features,
)


class ShotGeometryTests(unittest.TestCase):
    def test_geometry_matches_engineered_phase3_rows(self):
        shots = pd.read_parquet(DATASET_PATH)
        samples = shots.iloc[::997].head(60)
        for row in samples.itertuples():
            with self.subTest(shot_id=row.shot_id):
                actual = compute_geometry_features(row.x, row.y)
                np.testing.assert_allclose(
                    [actual[name] for name in ("distance", "angle", "dx", "dy_abs")],
                    [row.distance, row.angle, row.dx, row.dy_abs],
                    rtol=1e-10,
                    atol=1e-10,
                )

    def test_geometry_clips_positions_beyond_goal_line(self):
        on_goal_line = compute_geometry_features(120, 40)
        beyond_goal_line = compute_geometry_features(120.5, 40)
        self.assertEqual(on_goal_line, beyond_goal_line)
        self.assertEqual(on_goal_line["dx"], 0)
        self.assertAlmostEqual(on_goal_line["angle"], math.pi)

    def test_invalid_pitch_coordinates_are_rejected(self):
        with self.assertRaises(ValueError):
            compute_geometry_features(-1, 40)
        with self.assertRaises(ValueError):
            compute_geometry_features(50, 81)


class FreezeFrameTests(unittest.TestCase):
    def setUp(self):
        self.players = [
            {"id": "d1", "role": "defender", "x": 115, "y": 40},
            {"id": "d2", "role": "defender", "x": 110, "y": 36},
            {"id": "a1", "role": "teammate", "x": 112, "y": 40},
            {"id": "gk", "role": "goalkeeper", "x": 119, "y": 40},
        ]

    def test_player_context_uses_original_distance_and_triangle_rules(self):
        frame = compute_frame_features(110, 40, self.players)
        self.assertEqual(frame["ff_available"], 1)
        self.assertEqual(frame["ff_n_opponents"], 3)
        self.assertEqual(frame["ff_n_teammates"], 1)
        self.assertEqual(frame["n_def_in_triangle"], 1)
        self.assertEqual(frame["n_att_in_triangle"], 1)
        self.assertEqual(frame["n_def_within_2y"], 0)
        self.assertEqual(frame["n_def_within_5y"], 2)
        self.assertEqual(frame["n_def_goal_side"], 1)
        self.assertEqual(frame["nearest_def_dist"], 4)
        self.assertEqual(frame["gk_found"], 1)
        self.assertEqual(frame["gk_dist_to_shot"], 9)
        self.assertEqual(frame["gk_dist_to_goal_line"], 1)
        self.assertEqual(frame["gk_dist_to_goal_center"], 1)
        self.assertEqual(frame["gk_offset_from_shot_line"], 0)
        self.assertEqual(frame["gk_in_triangle"], 1)
        self.assertEqual(frame["gk_goal_side"], 1)

    def test_goalkeeper_visibility_is_separate_from_defender_visibility(self):
        frame = compute_frame_features(
            110,
            40,
            [{"id": "gk", "role": "goalkeeper", "x": 119, "y": 40}],
        )
        self.assertEqual(frame["goal_visible_frac_no_gk"], 1)
        self.assertAlmostEqual(frame["goal_visible_frac"], 24 / 33)

    def test_defender_visibility_uses_half_yard_blocking_radius(self):
        frame = compute_frame_features(
            110,
            40,
            [{"id": "d", "role": "defender", "x": 119, "y": 40}],
        )
        self.assertAlmostEqual(frame["goal_visible_frac_no_gk"], 28 / 33)
        self.assertAlmostEqual(frame["goal_visible_frac"], 28 / 33)

    def test_unavailable_frame_distinguishes_zero_counts_from_unknown_distances(self):
        frame = compute_frame_features(110, 40, [], frame_available=False)
        self.assertEqual(frame["ff_available"], 0)
        self.assertEqual(frame["ff_n_opponents"], 0)
        self.assertEqual(frame["n_def_in_triangle"], 0)
        self.assertEqual(frame["gk_found"], 0)
        self.assertIsNone(frame["nearest_def_dist"])
        self.assertIsNone(frame["gk_dist_to_shot"])
        self.assertIsNone(frame["goal_visible_frac"])


class FeatureVectorTests(unittest.TestCase):
    def test_vector_has_exact_schema_and_never_includes_excluded_columns(self):
        vector = build_feature_vector(108.4, 53.2, {}, [], frame_complete=False)
        self.assertEqual(tuple(vector), tuple(FEATURES))
        self.assertEqual(len(vector), 60)
        forbidden = set(EXCLUDED_FEATURES) | {"is_goal", "outcome", "statsbomb_xg"}
        self.assertFalse(set(vector) & forbidden)
        self.assertEqual(vector["ff_available"], 0)
        self.assertEqual(vector["n_def_within_2y"], 0)
        self.assertIsNone(vector["nearest_def_dist"])
        self.assertIsNone(vector["bp_head"])

    def test_manual_categories_and_angle_override_use_training_encodings(self):
        vector = build_feature_vector(
            108.4,
            53.2,
            {
                "body_part": "Head",
                "technique": "Volley",
                "shot_type": "Free Kick",
                "play_pattern": "From Corner",
                "under_pressure": False,
                "first_time": True,
            },
            [],
            frame_complete=False,
            angle_override=0.2,
        )
        self.assertEqual(vector["angle"], 0.2)
        self.assertEqual(vector["bp_head"], 1)
        self.assertEqual(vector["bp_other"], 0)
        self.assertEqual(vector["tech_volley"], 1)
        self.assertEqual(vector["st_free_kick"], 1)
        self.assertEqual(vector["pp_from_corner"], 1)
        self.assertEqual(vector["under_pressure"], 0)
        self.assertEqual(vector["first_time"], 1)

    def test_partial_frame_is_not_submitted_as_complete_context(self):
        vector = build_feature_vector(
            110,
            40,
            {"body_part": "Feet"},
            [
                {"id": "shooter", "role": "shooter", "x": 110, "y": 40},
                {"id": "defender", "role": "defender", "x": 115, "y": 40},
            ],
            frame_complete=False,
        )
        self.assertEqual(vector["ff_available"], 1)
        for name in FRAME_FEATURES:
            if name != "ff_available":
                self.assertIsNone(vector[name], name)
        self.assertEqual(vector["bp_head"], 0)
        self.assertEqual(vector["bp_other"], 0)

    def test_known_no_pass_sets_only_original_zero_baselines(self):
        vector = build_feature_vector(
            110,
            40,
            {"kp_present": False},
            [],
            frame_complete=False,
        )
        for name in (
            "kp_present",
            "kp_cross",
            "kp_cut_back",
            "kp_through_ball",
            "kp_switch",
            "kp_under_pressure",
            "kp_high",
            "kp_low",
            "kp_set_piece",
            "kp_headed",
        ):
            self.assertEqual(vector[name], 0)
        self.assertEqual(vector["kp_length"], 0)

    def test_invalid_manual_category_is_rejected(self):
        with self.assertRaises(ValueError):
            build_feature_vector(
                110,
                40,
                {"body_part": "Unknown value"},
                [],
                frame_complete=False,
            )


class PitchStateValidationTests(unittest.TestCase):
    def test_feature_explanations_cover_the_canonical_schema(self):
        self.assertEqual(set(FEATURE_EXPLANATIONS), set(FEATURES))

    def test_player_role_limits_are_enforced(self):
        defenders = [
            {"id": f"d{index}", "role": "defender", "x": 50, "y": 30}
            for index in range(11)
        ]
        with self.assertRaisesRegex(ValueError, "exceeds the 10 defender limit"):
            validate_pitch_state({"players": defenders, "selectedId": None})

    def test_pitch_coordinates_must_be_in_bounds(self):
        with self.assertRaisesRegex(ValueError, "within the 120 x 80 pitch"):
            validate_pitch_state(
                {
                    "players": [
                        {"id": "d1", "role": "defender", "x": 121, "y": 40}
                    ],
                    "selectedId": "d1",
                }
            )

    def test_display_ids_are_independent_stable_and_migrated(self):
        state = validate_pitch_state(
            {
                "players": [
                    {"id": "shooter", "role": "shooter", "x": 105, "y": 40},
                    {
                        "id": "d1",
                        "role": "defender",
                        "displayId": "D1",
                        "x": 110,
                        "y": 40,
                    },
                    {
                        "id": "d3",
                        "role": "defender",
                        "displayId": "D3",
                        "x": 113,
                        "y": 42,
                    },
                    {"id": "a1", "role": "teammate", "x": 111, "y": 37},
                    {"id": "gk", "role": "goalkeeper", "x": 118, "y": 40},
                ],
                "selectedId": "d3",
            }
        )
        identifiers = {
            player["id"]: player["displayId"] for player in state["players"]
        }
        self.assertEqual(
            identifiers,
            {"shooter": "S", "d1": "D1", "d3": "D3", "a1": "T1", "gk": "G"},
        )

        moved = [
            {**player, "x": 112}
            if player["id"] == "d3"
            else player
            for player in state["players"]
        ]
        moved_state = validate_pitch_state(
            {"players": moved, "selectedId": "d3"}
        )
        self.assertEqual(moved_state["players"][2]["displayId"], "D3")
        self.assertEqual(moved_state["players"][2]["x"], 112)

        after_removal_and_addition = [
            player for player in moved_state["players"] if player["id"] != "d1"
        ]
        after_removal_and_addition.append(
            {"id": "d2", "role": "defender", "x": 109, "y": 38}
        )
        final_state = validate_pitch_state(
            {"players": after_removal_and_addition, "selectedId": "d2"}
        )
        final_ids = {
            player["id"]: player["displayId"] for player in final_state["players"]
        }
        self.assertEqual(final_ids["d3"], "D3")
        self.assertEqual(final_ids["d2"], "D1")
        self.assertEqual(final_ids["a1"], "T1")
        self.assertEqual(final_ids["gk"], "G")

    def test_invalid_or_duplicate_display_ids_are_rejected(self):
        duplicate_defenders = [
            {
                "id": f"d{index}",
                "role": "defender",
                "displayId": "D1",
                "x": 50,
                "y": 30,
            }
            for index in range(2)
        ]
        with self.assertRaisesRegex(ValueError, "display IDs must be unique"):
            validate_pitch_state(
                {"players": duplicate_defenders, "selectedId": None}
            )

        with self.assertRaisesRegex(ValueError, "display ID must be G"):
            validate_pitch_state(
                {
                    "players": [
                        {
                            "id": "gk",
                            "role": "goalkeeper",
                            "displayId": "G1",
                            "x": 118,
                            "y": 40,
                        }
                    ],
                    "selectedId": "gk",
                }
            )


if __name__ == "__main__":
    unittest.main()
