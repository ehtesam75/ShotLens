import math

import pandas as pd
import streamlit as st

from config.feature_schema import EXCLUDED_FEATURES, FEATURES, FEATURE_GROUPS
from utils.artifacts import load_artifacts
from utils.data_loader import load_phase6_csv
from utils.pitch_component import interactive_pitch
from utils.prediction import add_classifications, predict_all_models
from utils.shot_features import (
    build_feature_vector,
    compute_geometry_features,
)


def _unknown_label(value):
    return {
        None: "Unknown / not provided",
        False: "No",
        True: "Yes",
    }.get(value, value)


def _tri_state(label, key, disabled=False):
    return st.selectbox(
        label,
        [None, False, True],
        format_func=_unknown_label,
        key=key,
        disabled=disabled,
    )


_FEATURE_SOURCE_BY_GROUP = {
    "Shot geometry": "Pitch: shooter coordinates / shooting-angle control",
    "Body part": "Manual: body-part selector",
    "Shot technique": "Manual: shot-technique selector",
    "Shot type and play pattern": "Manual: shot-type and play-pattern selectors",
    "Shot context": "Manual: shot-context controls",
    "Preceding pass": "Manual: preceding-pass controls",
    "Possession context": "Manual: carry and possession-duration controls",
    "Freeze-frame context": "Pitch: player roles and positions / frame-completeness toggle",
    "Goalkeeper context": "Pitch: goalkeeper placement",
    "Goal visibility": "Pitch: defenders and goalkeeper placements",
}
FEATURE_SOURCES = {
    feature: _FEATURE_SOURCE_BY_GROUP[group]
    for group, group_features in FEATURE_GROUPS.items()
    for feature in group_features
}


def _feature_status(baseline, current):
    if current is None:
        return "Now unknown / imputed" if baseline is not None else "Unknown / imputed"
    if baseline is None:
        return "Now available"
    return "Changed since baseline" if baseline != current else "Unchanged"


st.title("⚽ Interactive xG Shot Simulator")
st.caption(
    "Place the shot and freeze-frame players on a StatsBomb 120 × 80 pitch, "
    "then score the shot with the saved Phase 5 models."
)

bundle, missing_bundle = load_artifacts()
left, right = st.columns([1.12, 1], gap="large")

with left:
    st.subheader("Shot and freeze frame")
    st.caption("Attacking toward the right-hand goal · coordinates and distances in StatsBomb pitch yards")
    current_pitch = st.session_state.get(
        "goalmetrics_pitch_state", {"players": [], "selectedId": None}
    )
    try:
        pitch_state = interactive_pitch(current_pitch)
    except ValueError as error:
        st.error(f"Invalid pitch state: {error}")
        st.stop()
    st.session_state["goalmetrics_pitch_state"] = pitch_state
    players = pitch_state["players"]
    frame_players = [
        player for player in players if player["role"] != "shooter"
    ]
    shooter = next(
        (player for player in players if player["role"] == "shooter"), None
    )

    frame_complete = st.checkbox(
        "Use current pitch placements as the complete freeze frame for prediction",
        value=st.session_state.get("use_placed_frame_features", True),
        key="use_placed_frame_features",
        help=(
            "When checked, the model uses the calculated features from the players "
            "currently on the pitch. Add all relevant players for the scenario. "
            "Uncheck this to send freeze-frame features as unknown."
        ),
    )
    if shooter is None:
        st.info("Choose Shooter, then click the pitch to place the shot.")
    if frame_players and not frame_complete:
        st.warning(
            "Freeze-frame features are excluded from the model and treated as "
            "unknown. Check the option above to score the current player placements."
        )
    elif frame_complete:
        st.caption(
            "Predictions use only the markers currently on the pitch; unplaced "
            "players are not included in this scenario."
        )

with right:
    st.subheader("Shot information")

    body_part = st.selectbox(
        "Body part",
        [None, "Feet", "Head", "Other"],
        format_func=lambda value: "Unknown / not provided" if value is None else value,
        key="shot_body_part",
    )
    technique = st.selectbox(
        "Shot technique",
        [
            None,
            "Normal",
            "Volley",
            "Half Volley",
            "Lob",
            "Backheel",
            "Diving Header",
            "Overhead Kick",
        ],
        format_func=lambda value: "Unknown / not provided" if value is None else value,
        key="shot_technique",
    )
    shot_type = st.selectbox(
        "Shot type",
        [None, "Open Play", "Free Kick", "Corner", "Kick Off"],
        format_func=lambda value: "Unknown / not provided" if value is None else value,
        key="shot_type",
        help="Penalty shots are outside the non-penalty Phase 5 training population.",
    )
    play_pattern = st.selectbox(
        "Play pattern",
        [
            None,
            "Regular Play",
            "From Corner",
            "From Free Kick",
            "From Throw In",
            "From Counter",
            "From Goal Kick",
            "From Keeper",
            "From Kick Off",
            "Other",
        ],
        format_func=lambda value: "Unknown / not provided" if value is None else value,
        key="play_pattern",
    )

    if shooter is not None:
        geometry = compute_geometry_features(shooter["x"], shooter["y"])
        geo_cols = st.columns(3)
        geo_cols[0].metric("Distance", f"{geometry['distance']:.2f} yd")
        geo_cols[1].metric("Goal-line distance", f"{geometry['dx']:.2f} yd")
        geo_cols[2].metric("Lateral distance", f"{geometry['dy_abs']:.2f} yd")
        angle_mode = st.radio(
            "Shooting angle",
            ["Automatic", "Manual override"],
            horizontal=True,
            key="angle_mode",
        )
        angle_override = None
        if angle_mode == "Manual override":
            angle_override = st.number_input(
                "Manual angle (radians)",
                min_value=0.0,
                max_value=math.pi,
                value=float(geometry["angle"]),
                step=0.01,
                format="%.4f",
                key="manual_angle",
                help="The model uses radians, matching the original feature definition.",
            )
        else:
            st.metric("Automatic shooting angle", f"{geometry['angle']:.4f} rad")
    else:
        angle_override = None
        angle_mode = "Automatic"
        st.caption("Place a shooter to calculate distance and shooting angle.")

    with st.expander("Additional shot and possession context"):
        flag_columns = st.columns(2)
        with flag_columns[0]:
            under_pressure = _tri_state("Under pressure", "under_pressure")
            first_time = _tri_state("First-time shot", "first_time")
            aerial_won = _tri_state("Aerial won", "aerial_won")
            follows_dribble = _tri_state("Follows a dribble", "follows_dribble")
        with flag_columns[1]:
            redirect = _tri_state("Redirect", "redirect")
            is_rebound = _tri_state("Rebound", "is_rebound")
            prev_carry = _tri_state("Previous action was a carry", "prev_carry")

        duration_known = st.checkbox(
            "Possession duration is known", key="duration_known", value=False
        )
        duration_value = st.number_input(
            "Possession duration (seconds)",
            min_value=0.0,
            value=0.0,
            step=0.1,
            disabled=not duration_known,
            key="poss_duration_s",
        )

        kp_present = _tri_state("Preceding key pass present", "kp_present")
        pass_disabled = kp_present is not True
        pass_columns = st.columns(2)
        with pass_columns[0]:
            kp_cross = _tri_state("Cross", "kp_cross", disabled=pass_disabled)
            kp_cut_back = _tri_state("Cut-back", "kp_cut_back", disabled=pass_disabled)
            kp_through_ball = _tri_state(
                "Through ball", "kp_through_ball", disabled=pass_disabled
            )
            kp_switch = _tri_state("Switch", "kp_switch", disabled=pass_disabled)
        with pass_columns[1]:
            kp_under_pressure = _tri_state(
                "Pass under pressure", "kp_under_pressure", disabled=pass_disabled
            )
            kp_set_piece = _tri_state(
                "Set-piece pass", "kp_set_piece", disabled=pass_disabled
            )
            kp_headed = _tri_state(
                "Headed pass", "kp_headed", disabled=pass_disabled
            )
            kp_height = st.selectbox(
                "Pass height",
                [None, "High Pass", "Low Pass", "Other"],
                format_func=lambda value: (
                    "Unknown / not provided" if value is None else value
                ),
                key="kp_height",
                disabled=pass_disabled,
            )
        pass_length_known = st.checkbox(
            "Pass length is known",
            key="pass_length_known",
            value=False,
            disabled=pass_disabled,
        )
        pass_length = st.number_input(
            "Pass length (pitch yards)",
            min_value=0.0,
            value=0.0,
            step=0.1,
            disabled=not (kp_present is True and pass_length_known),
            key="kp_length",
        )

    manual = {
        "body_part": body_part,
        "technique": technique,
        "shot_type": shot_type,
        "play_pattern": play_pattern,
        "under_pressure": under_pressure,
        "first_time": first_time,
        "aerial_won": aerial_won,
        "follows_dribble": follows_dribble,
        "redirect": redirect,
        "is_rebound": is_rebound,
        "prev_carry": prev_carry,
        "poss_duration_s": duration_value if duration_known else None,
        "kp_present": kp_present,
        "kp_cross": kp_cross,
        "kp_cut_back": kp_cut_back,
        "kp_through_ball": kp_through_ball,
        "kp_switch": kp_switch,
        "kp_under_pressure": kp_under_pressure,
        "kp_set_piece": kp_set_piece,
        "kp_headed": kp_headed,
        "kp_height": kp_height,
        "kp_length": pass_length if kp_present is True and pass_length_known else None,
    }

    if shooter is not None:
        feature_vector = build_feature_vector(
            shooter["x"],
            shooter["y"],
            manual,
            players,
            frame_complete=frame_complete,
            angle_override=angle_override,
        )
        values = pd.DataFrame([feature_vector], columns=FEATURES)
        available = [name for name in FEATURES if feature_vector[name] is not None]
        unavailable = [name for name in FEATURES if feature_vector[name] is None]

        st.subheader("Feature availability")
        st.metric("Known model inputs", f"{len(available)} / {len(FEATURES)}")
        if unavailable:
            st.warning(
                "Unknown fields are passed as missing values to the saved "
                "training-fitted imputers; they are not replaced with guessed zeros."
            )
            with st.expander(f"Unknown features ({len(unavailable)})"):
                st.code(", ".join(unavailable))

        if missing_bundle:
            st.error("Saved Phase 5 model files are missing:")
            st.code("\n".join(missing_bundle))
        elif bundle is not None:
            probabilities = predict_all_models(values, bundle)
            probabilities = add_classifications(
                probabilities, bundle["summary"]["validation_selected_thresholds"]
            )
            st.subheader("Predicted scoring probabilities")
            st.caption(
                "Random Forest is the primary xG model. Classification labels use "
                "the existing validation-selected thresholds; probabilities are unchanged."
            )
            result_columns = st.columns(4)
            model_fields = [
                ("Decision Tree", "p_goal_decision_tree", "decision_tree_class"),
                ("KNN", "p_goal_knn", "knn_class"),
                ("SVM", "p_goal_svm", "svm_class"),
                (
                    "Random Forest · Primary",
                    "p_goal_random_forest",
                    "random_forest_class",
                ),
            ]
            thresholds = bundle["summary"]["validation_selected_thresholds"]
            for column, (name, probability_field, class_field) in zip(
                result_columns, model_fields
            ):
                with column:
                    probability = float(probabilities[probability_field].iloc[0])
                    threshold_name = name.replace(" · Primary", "")
                    column.metric(name, f"{probability:.6f}")
                    column.caption(
                        f"Threshold {thresholds[threshold_name]:.3f} · "
                        f"{'Goal' if probabilities[class_field].iloc[0] else 'No goal'}"
                    )

            st.success(
                "Primary Random Forest xG: "
                f"{float(probabilities['p_goal_random_forest'].iloc[0]):.6f}"
            )

            model_probabilities = {
                name: float(probabilities[field].iloc[0])
                for name, field, _ in model_fields
            }
            current_snapshot = {
                "features": feature_vector,
                "probabilities": model_probabilities,
            }
            snapshot_key = "xg_pitch_scenario_snapshot"
            previous_snapshot = st.session_state.get(snapshot_key)
            baseline_key = "xg_pitch_diagnostic_baseline"
            baseline_snapshot = st.session_state.get(baseline_key)
            first_scenario = not (
                isinstance(baseline_snapshot, dict)
                and isinstance(baseline_snapshot.get("features"), dict)
                and isinstance(baseline_snapshot.get("probabilities"), dict)
            )
            if first_scenario:
                baseline_snapshot = current_snapshot
                st.session_state[baseline_key] = current_snapshot
            if st.button(
                "Set current scenario as diagnostic baseline",
                key="set_xg_diagnostic_baseline",
            ):
                baseline_snapshot = current_snapshot
                st.session_state[baseline_key] = current_snapshot

            baseline_features = baseline_snapshot["features"]
            baseline_probabilities = baseline_snapshot["probabilities"]
            feature_audit = pd.DataFrame(
                [
                    {
                        "Feature": name,
                        "Baseline": baseline_features.get(name),
                        "Current": feature_vector[name],
                        "Source": FEATURE_SOURCES[name],
                        "Status": _feature_status(
                            baseline_features.get(name), feature_vector[name]
                        ),
                    }
                    for name in FEATURES
                ]
            )
            previous_is_valid = (
                isinstance(previous_snapshot, dict)
                and isinstance(previous_snapshot.get("features"), dict)
                and isinstance(previous_snapshot.get("probabilities"), dict)
            )
            feature_changes = []
            probability_changes = []
            if previous_is_valid:
                previous_features = previous_snapshot["features"]
                for name in FEATURES:
                    before = previous_features.get(name)
                    after = feature_vector[name]
                    if before == after:
                        continue
                    delta = (
                        after - before
                        if isinstance(before, (int, float))
                        and isinstance(after, (int, float))
                        else None
                    )
                    feature_changes.append(
                        {
                            "Feature": name,
                            "Previous": before,
                            "Current": after,
                            "Change": delta,
                        }
                    )
                probability_changes = [
                    {
                        "Model": name,
                        "Previous": f"{previous_snapshot['probabilities'][name]:.6f}",
                        "Current": f"{value:.6f}",
                        "Change": f"{value - previous_snapshot['probabilities'][name]:+.6f}",
                    }
                    for name, value in model_probabilities.items()
                ]

            with st.expander("Feature diagnostics: baseline, current, and model inputs"):
                st.caption(
                    "The first scored scenario becomes the baseline. Use the button "
                    "above to replace it; every row follows the canonical 60-feature order."
                )
                if first_scenario:
                    st.info("This first scored scenario is now the diagnostic baseline.")
                st.caption(
                    f"Available inputs: {len(available)} / {len(FEATURES)} · "
                    f"Unknown/imputed inputs: {len(unavailable)}"
                )
                st.caption("Pitch coordinates received by Python (StatsBomb yards)")
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "Role": player["role"].title(),
                                "X": player["x"],
                                "Y": player["y"],
                            }
                            for player in players
                        ],
                        columns=["Role", "X", "Y"],
                    ),
                    hide_index=True,
                    use_container_width=True,
                )
                st.dataframe(
                    feature_audit,
                    hide_index=True,
                    use_container_width=True,
                    height=450,
                )
                st.caption("Exact current 60-feature values sent to the saved models")
                st.dataframe(
                    pd.DataFrame(
                        {
                            "Feature": FEATURES,
                            "Model input": [feature_vector[name] for name in FEATURES],
                            "Availability": [
                                "Known" if feature_vector[name] is not None else "Unknown / imputed"
                                for name in FEATURES
                            ],
                        }
                    ),
                    hide_index=True,
                    use_container_width=True,
                    height=450,
                )
                baseline_probability_changes = [
                    {
                        "Model": name,
                        "Baseline": f"{baseline_probabilities[name]:.6f}",
                        "Current": f"{value:.6f}",
                        "Change": f"{value - baseline_probabilities[name]:+.6f}",
                    }
                    for name, value in model_probabilities.items()
                ]
                st.markdown("**Probabilities: diagnostic baseline vs current**")
                st.dataframe(
                    pd.DataFrame(baseline_probability_changes),
                    hide_index=True,
                    use_container_width=True,
                )
                st.markdown(
                    f"**Features changed since the previous scenario: {len(feature_changes)}**"
                )
                if previous_is_valid:
                    if feature_changes:
                        st.dataframe(
                            pd.DataFrame(feature_changes),
                            hide_index=True,
                            use_container_width=True,
                        )
                    else:
                        st.caption("No model-input features changed.")
                    st.markdown("**Probabilities: previous scenario vs current**")
                    st.dataframe(
                        pd.DataFrame(probability_changes),
                        hide_index=True,
                        use_container_width=True,
                    )
                else:
                    st.caption("There is no previous scored scenario in this session yet.")
            st.session_state[snapshot_key] = current_snapshot

            with st.expander("Saved global SHAP context"):
                shap_importance = load_phase6_csv("shap_feature_importance.csv")
                if shap_importance is None:
                    st.info("Phase 6 SHAP summary file is not available.")
                else:
                    st.caption(
                        "Global mean absolute SHAP values from Phase 6; these are "
                        "not per-shot explanations."
                    )
                    st.dataframe(
                        shap_importance.head(10),
                        hide_index=True,
                        use_container_width=True,
                    )
    else:
        st.info("Place a shooter to build and score the 60-feature input.")

if not missing_bundle and bundle is not None:
    expected_features = bundle["summary"].get("feature_names", [])
    if expected_features and expected_features != FEATURES:
        st.error("Loaded model summary does not match the canonical 60-feature schema.")
    if set(FEATURES) & set(EXCLUDED_FEATURES):
        st.error("Excluded hindsight features must not enter the model vector.")
