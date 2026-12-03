"""Reproduce the project's StatsBomb shot and freeze-frame feature definitions."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from config.feature_schema import FEATURES

GOAL_X = 120.0
GOAL_Y = 40.0
POST_LOW = 36.0
POST_HIGH = 44.0
DEFENDER_BLOCK_RADIUS = 0.5
GOALKEEPER_BLOCK_RADIUS = 1.0
GOAL_SAMPLES = np.linspace(POST_LOW, POST_HIGH, 33)

FRAME_FEATURES = (
    "ff_available",
    "ff_n_opponents",
    "ff_n_teammates",
    "n_def_in_triangle",
    "n_att_in_triangle",
    "n_def_within_2y",
    "n_def_within_5y",
    "n_def_goal_side",
    "nearest_def_dist",
    "gk_found",
    "gk_dist_to_shot",
    "gk_dist_to_goal_line",
    "gk_dist_to_goal_center",
    "gk_offset_from_shot_line",
    "gk_in_triangle",
    "gk_goal_side",
    "goal_visible_frac",
    "goal_visible_frac_no_gk",
)

CATEGORICAL_FEATURES = {
    "body_part": {
        "Head": "bp_head",
        "Other": "bp_other",
    },
    "technique": {
        "Volley": "tech_volley",
        "Half Volley": "tech_half_volley",
        "Lob": "tech_lob",
        "Backheel": "tech_backheel",
        "Diving Header": "tech_diving_header",
        "Overhead Kick": "tech_overhead_kick",
    },
    "shot_type": {
        "Free Kick": "st_free_kick",
        "Corner": "st_corner",
        "Kick Off": "st_kick_off",
    },
    "play_pattern": {
        "From Corner": "pp_from_corner",
        "From Free Kick": "pp_from_free_kick",
        "From Throw In": "pp_from_throw_in",
        "From Counter": "pp_from_counter",
        "From Goal Kick": "pp_from_goal_kick",
        "From Keeper": "pp_from_keeper",
        "From Kick Off": "pp_from_kick_off",
        "Other": "pp_other",
    },
}

CATEGORY_BASELINES = {
    "body_part": "Feet",
    "technique": "Normal",
    "shot_type": "Open Play",
    "play_pattern": "Regular Play",
}

SHOT_FLAGS = (
    "under_pressure",
    "first_time",
    "aerial_won",
    "follows_dribble",
    "redirect",
    "is_rebound",
)

PASS_FLAGS = (
    "kp_cross",
    "kp_cut_back",
    "kp_through_ball",
    "kp_switch",
    "kp_under_pressure",
    "kp_set_piece",
    "kp_headed",
)


def _finite_number(value: object, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a finite number.") from error
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite number.")
    return number


def compute_geometry_features(x: float, y: float) -> dict[str, float]:
    """Return exact StatsBomb goal geometry in 120 x 80 pitch coordinates."""
    shot_x = min(_finite_number(x, "x"), GOAL_X)
    shot_y = _finite_number(y, "y")
    if shot_x < 0 or not 0 <= shot_y <= 80:
        raise ValueError("Shot position must lie within the 120 x 80 pitch.")

    dx = GOAL_X - shot_x
    return {
        "distance": math.hypot(dx, GOAL_Y - shot_y),
        "angle": abs(
            math.atan2(POST_HIGH - shot_y, dx)
            - math.atan2(POST_LOW - shot_y, dx)
        ),
        "dx": dx,
        "dy_abs": abs(shot_y - GOAL_Y),
    }


def _in_shooting_triangle(
    px: np.ndarray, py: np.ndarray, shot_x: float, shot_y: float
) -> np.ndarray:
    def side(ax: float, ay: float, bx: float, by: float) -> np.ndarray:
        return (px - ax) * (by - ay) - (py - ay) * (bx - ax)

    d1 = side(shot_x, shot_y, GOAL_X, POST_LOW)
    d2 = side(GOAL_X, POST_LOW, GOAL_X, POST_HIGH)
    d3 = side(GOAL_X, POST_HIGH, shot_x, shot_y)
    has_negative = (d1 < 0) | (d2 < 0) | (d3 < 0)
    has_positive = (d1 > 0) | (d2 > 0) | (d3 > 0)
    return ~(has_negative & has_positive)


def _blocked_goal_samples(
    px: np.ndarray,
    py: np.ndarray,
    radius: float,
    shot_x: float,
    shot_y: float,
) -> np.ndarray:
    if px.size == 0:
        return np.zeros(GOAL_SAMPLES.shape, dtype=bool)

    goal_y = GOAL_SAMPLES[None, :]
    px = px[:, None]
    py = py[:, None]
    line_dx = GOAL_X - shot_x
    line_dy = goal_y - shot_y
    length_squared = np.maximum(line_dx**2 + line_dy**2, 1e-12)
    closest_fraction = np.clip(
        ((px - shot_x) * line_dx + (py - shot_y) * line_dy) / length_squared,
        0,
        1,
    )
    closest_x = shot_x + closest_fraction * line_dx
    closest_y = shot_y + closest_fraction * line_dy
    return (np.hypot(px - closest_x, py - closest_y) < radius).any(axis=0)


def compute_frame_features(
    shot_x: float,
    shot_y: float,
    players: Sequence[Mapping[str, object]],
    frame_available: bool = True,
) -> dict[str, float | int | None]:
    """Compute the 18 freeze-frame inputs using the original frame semantics."""
    sx = min(_finite_number(shot_x, "shot_x"), GOAL_X)
    sy = _finite_number(shot_y, "shot_y")
    if sx < 0 or not 0 <= sy <= 80:
        raise ValueError("Shot position must lie within the 120 x 80 pitch.")

    if not frame_available:
        return {
            "ff_available": 0,
            "ff_n_opponents": 0,
            "ff_n_teammates": 0,
            "n_def_in_triangle": 0,
            "n_att_in_triangle": 0,
            "n_def_within_2y": 0,
            "n_def_within_5y": 0,
            "n_def_goal_side": 0,
            "nearest_def_dist": None,
            "gk_found": 0,
            "gk_dist_to_shot": None,
            "gk_dist_to_goal_line": None,
            "gk_dist_to_goal_center": None,
            "gk_offset_from_shot_line": None,
            "gk_in_triangle": None,
            "gk_goal_side": None,
            "goal_visible_frac": None,
            "goal_visible_frac_no_gk": None,
        }

    for player in players:
        role = player.get("role")
        if not isinstance(role, str) or role not in {
            "defender",
            "teammate",
            "goalkeeper",
        }:
            raise ValueError(f"Unsupported player role: {role!r}")

    px = np.asarray([_finite_number(p.get("x"), "player x") for p in players])
    py = np.asarray([_finite_number(p.get("y"), "player y") for p in players])
    if np.any((px < 0) | (px > GOAL_X) | (py < 0) | (py > 80)):
        raise ValueError("Player positions must lie within the 120 x 80 pitch.")

    roles = [p["role"] for p in players]
    teammate = np.asarray([role == "teammate" for role in roles], dtype=bool)
    keeper = np.asarray([role == "goalkeeper" for role in roles], dtype=bool)
    defender = ~(teammate | keeper)
    to_ball = np.hypot(px - sx, py - sy)
    to_goal = np.hypot(GOAL_X - px, GOAL_Y - py)
    ball_to_goal = math.hypot(GOAL_X - sx, GOAL_Y - sy)
    in_triangle = _in_shooting_triangle(px, py, sx, sy)
    goalkeeper_indices = np.flatnonzero(keeper)

    frame: dict[str, float | int | None] = {
        "ff_available": 1,
        "ff_n_opponents": int((~teammate).sum()),
        "ff_n_teammates": int(teammate.sum()),
        "n_def_in_triangle": int((defender & in_triangle).sum()),
        "n_att_in_triangle": int((teammate & in_triangle).sum()),
        "n_def_within_2y": int((defender & (to_ball <= 2)).sum()),
        "n_def_within_5y": int((defender & (to_ball <= 5)).sum()),
        "n_def_goal_side": int((defender & (to_goal < ball_to_goal)).sum()),
        "nearest_def_dist": float(to_ball[defender].min()) if defender.any() else None,
        "gk_found": int(bool(goalkeeper_indices.size)),
    }

    if goalkeeper_indices.size:
        keeper_index = goalkeeper_indices[np.argmin(to_goal[goalkeeper_indices])]
        keeper_x = px[keeper_index]
        keeper_y = py[keeper_index]
        cross = abs(
            (GOAL_X - sx) * (keeper_y - sy)
            - (GOAL_Y - sy) * (keeper_x - sx)
        )
        frame.update(
            {
                "gk_dist_to_shot": float(to_ball[keeper_index]),
                "gk_dist_to_goal_line": float(GOAL_X - keeper_x),
                "gk_dist_to_goal_center": float(to_goal[keeper_index]),
                "gk_offset_from_shot_line": (
                    float(cross / ball_to_goal)
                    if ball_to_goal > 0
                    else float(to_ball[keeper_index])
                ),
                "gk_in_triangle": float(in_triangle[keeper_index]),
                "gk_goal_side": float(to_goal[keeper_index] < ball_to_goal),
            }
        )
    else:
        frame.update(
            {
                "gk_dist_to_shot": None,
                "gk_dist_to_goal_line": None,
                "gk_dist_to_goal_center": None,
                "gk_offset_from_shot_line": None,
                "gk_in_triangle": None,
                "gk_goal_side": None,
            }
        )

    blocked_by_defenders = _blocked_goal_samples(
        px[defender], py[defender], DEFENDER_BLOCK_RADIUS, sx, sy
    )
    blocked_by_keeper = _blocked_goal_samples(
        px[keeper], py[keeper], GOALKEEPER_BLOCK_RADIUS, sx, sy
    )
    frame["goal_visible_frac"] = float(
        1 - (blocked_by_defenders | blocked_by_keeper).mean()
    )
    frame["goal_visible_frac_no_gk"] = float(1 - blocked_by_defenders.mean())
    return frame


def _category_values(selected: object, mapping: Mapping[str, str]) -> dict[str, int | None]:
    return {
        feature: None if selected is None else int(selected == category)
        for category, feature in mapping.items()
    }


def _optional_flag(value: object) -> int | None:
    if value is None:
        return None
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"Boolean input must be true, false, or unknown: {value!r}")
    return int(value)


def _optional_nonnegative(value: object, name: str) -> float | None:
    if value is None:
        return None
    number = _finite_number(value, name)
    if number < 0:
        raise ValueError(f"{name} cannot be negative.")
    return number


def build_feature_vector(
    shot_x: float,
    shot_y: float,
    manual: Mapping[str, object],
    players: Sequence[Mapping[str, object]],
    frame_complete: bool,
    angle_override: float | None = None,
) -> dict[str, float | int | None]:
    """Build the exact ordered 60-feature model vector, retaining unknowns as null."""
    geometry = compute_geometry_features(shot_x, shot_y)
    features: dict[str, float | int | None] = {name: None for name in FEATURES}
    features.update(geometry)
    if angle_override is not None:
        angle = _finite_number(angle_override, "angle")
        if not 0 <= angle <= math.pi:
            raise ValueError("Manual shooting angle must be between 0 and pi radians.")
        features["angle"] = angle

    for field, mapping in CATEGORICAL_FEATURES.items():
        selected = manual.get(field)
        allowed_values = {CATEGORY_BASELINES[field], *mapping.keys()}
        if selected is not None and (
            not isinstance(selected, str) or selected not in allowed_values
        ):
            raise ValueError(f"Unsupported {field} value: {selected!r}")
        features.update(_category_values(selected, mapping))
    for field in SHOT_FLAGS:
        features[field] = _optional_flag(manual.get(field))

    kp_present = manual.get("kp_present")
    if kp_present is False:
        features["kp_present"] = 0
        for field in PASS_FLAGS:
            features[field] = 0
        features["kp_high"] = 0
        features["kp_low"] = 0
        features["kp_length"] = 0.0
    elif kp_present is True:
        features["kp_present"] = 1
        for field in PASS_FLAGS:
            features[field] = _optional_flag(manual.get(field))
        pass_height = manual.get("kp_height")
        if pass_height is None:
            features["kp_high"] = None
            features["kp_low"] = None
        elif pass_height == "High Pass":
            features["kp_high"] = 1
            features["kp_low"] = 0
        elif pass_height == "Low Pass":
            features["kp_high"] = 0
            features["kp_low"] = 1
        elif pass_height == "Other":
            features["kp_high"] = 0
            features["kp_low"] = 0
        else:
            raise ValueError(f"Unsupported preceding pass height: {pass_height!r}")
        features["kp_length"] = _optional_nonnegative(
            manual.get("kp_length"), "kp_length"
        )
    elif kp_present is None:
        features["kp_present"] = None
        for field in PASS_FLAGS:
            features[field] = None
        features["kp_high"] = None
        features["kp_low"] = None
        features["kp_length"] = None
    else:
        raise ValueError("kp_present must be true, false, or unknown.")

    features["prev_carry"] = _optional_flag(manual.get("prev_carry"))
    features["poss_duration_s"] = _optional_nonnegative(
        manual.get("poss_duration_s"), "poss_duration_s"
    )

    frame_players = [player for player in players if player.get("role") != "shooter"]
    has_frame = bool(frame_players) or frame_complete
    computed_frame = compute_frame_features(
        shot_x, shot_y, frame_players, frame_available=has_frame
    )
    if has_frame and frame_players and not frame_complete:
        computed_frame = {name: None for name in FRAME_FEATURES}
        computed_frame["ff_available"] = 1
    features.update(computed_frame)

    if tuple(features) != tuple(FEATURES):
        raise AssertionError("Feature vector order differs from the canonical schema.")
    return features
