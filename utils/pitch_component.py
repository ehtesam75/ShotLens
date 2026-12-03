"""Python wrapper and state validation for the interactive SVG pitch component."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import streamlit.components.v1 as components

COMPONENT_DIR = Path(__file__).resolve().parents[1] / "components" / "goalmetrics_pitch"
_pitch_component = components.declare_component(
    "goalmetrics_interactive_pitch", path=str(COMPONENT_DIR)
)

ROLE_LIMITS = {
    "shooter": 1,
    "defender": 10,
    "teammate": 10,
    "goalkeeper": 1,
}


def validate_pitch_state(state: Any) -> dict[str, Any]:
    if not isinstance(state, dict):
        raise ValueError("Pitch component returned an invalid state object.")
    players = state.get("players")
    selected_id = state.get("selectedId")
    if not isinstance(players, list):
        raise ValueError("Pitch state must include a player list.")

    cleaned_players = []
    seen_ids: set[str] = set()
    role_counts = {role: 0 for role in ROLE_LIMITS}
    used_display_ids = {role: set() for role in ROLE_LIMITS}
    for player in players:
        if not isinstance(player, dict):
            raise ValueError("Each pitch player must be an object.")
        player_id = player.get("id")
        role = player.get("role")
        if not isinstance(player_id, str) or not player_id or player_id in seen_ids:
            raise ValueError("Pitch player IDs must be unique non-empty strings.")
        if not isinstance(role, str) or role not in ROLE_LIMITS:
            raise ValueError(f"Unsupported pitch player role: {role!r}")
        try:
            x = float(player.get("x"))
            y = float(player.get("y"))
        except (TypeError, ValueError) as error:
            raise ValueError("Player coordinates must be numbers.") from error
        if not math.isfinite(x) or not math.isfinite(y) or not (0 <= x <= 120 and 0 <= y <= 80):
            raise ValueError("Player coordinates must lie within the 120 x 80 pitch.")

        role_counts[role] += 1
        if role_counts[role] > ROLE_LIMITS[role]:
            raise ValueError(
                f"Pitch state exceeds the {ROLE_LIMITS[role]} {role} limit."
            )

        display_id = player.get("displayId")
        if role in {"shooter", "goalkeeper"}:
            expected_display_id = "S" if role == "shooter" else "G"
            if display_id is not None and display_id != expected_display_id:
                raise ValueError(f"{role.title()} display ID must be {expected_display_id}.")
            display_id = expected_display_id
        else:
            prefix = "D" if role == "defender" else "T"
            if display_id is None:
                number = 1
                while f"{prefix}{number}" in used_display_ids[role]:
                    number += 1
                display_id = f"{prefix}{number}"
            suffix = display_id[len(prefix):] if isinstance(display_id, str) else ""
            if (
                not isinstance(display_id, str)
                or not display_id.startswith(prefix)
                or not suffix.isascii()
                or not suffix.isdecimal()
                or str(int(suffix)) != suffix
                or not 1 <= int(suffix) <= ROLE_LIMITS[role]
            ):
                raise ValueError(f"{role.title()} display ID must be {prefix}1 through {prefix}{ROLE_LIMITS[role]}.")
            if display_id in used_display_ids[role]:
                raise ValueError(f"{role.title()} display IDs must be unique.")

        seen_ids.add(player_id)
        used_display_ids[role].add(display_id)
        cleaned_players.append(
            {
                "id": player_id,
                "role": role,
                "displayId": display_id,
                "x": x,
                "y": y,
            }
        )

    for role, count in role_counts.items():
        if count > ROLE_LIMITS[role]:
            raise ValueError(f"Pitch state exceeds the {ROLE_LIMITS[role]} {role} limit.")
    if selected_id is not None and (
        not isinstance(selected_id, str) or selected_id not in seen_ids
    ):
        raise ValueError("Selected player does not exist in the pitch state.")
    return {"players": cleaned_players, "selectedId": selected_id}


def interactive_pitch(
    state: dict[str, Any], key: str = "goalmetrics_pitch"
) -> dict[str, Any]:
    result = _pitch_component(
        state=state,
        key=key,
        default=state,
        height=690,
    )
    return validate_pitch_state(state if result is None else result)
