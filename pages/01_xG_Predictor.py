import math

import pandas as pd
import streamlit as st

from config.feature_schema import EXCLUDED_FEATURES, FEATURES
from utils.artifacts import load_artifacts
from utils.data_loader import load_phase6_csv
from utils.pitch_component import interactive_pitch
from utils.prediction import add_classifications, predict_all_models
from utils.shot_features import (
    FRAME_FEATURES,
    build_feature_vector,
    compute_frame_features,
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
        "I entered the complete available freeze frame",
        value=st.session_state.get("frame_complete", False),
        key="frame_complete",
        help=(
            "Leave unchecked if you placed only some players. Partial-frame "
            "counts are shown for inspection but are sent to the model as unknown."
        ),
    )
    if shooter is None:
        st.info("Choose Shooter, then click the pitch to place the shot.")
    if frame_players and not frame_complete:
        st.warning(
            "The freeze frame is marked partial. Position-derived counts and "
            "visibility are withheld from the model rather than treated as zero."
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

        preview_frame = compute_frame_features(
            shooter["x"],
            shooter["y"],
            frame_players,
            frame_available=bool(frame_players) or frame_complete,
        )
        preview_rows = [
            ("distance", feature_vector["distance"], "pitch yards"),
            ("angle", feature_vector["angle"], "radians"),
            ("dx", feature_vector["dx"], "pitch yards"),
            ("dy_abs", feature_vector["dy_abs"], "pitch yards"),
        ]
        preview_rows.extend(
            (name, preview_frame[name], "feature value")
            for name in FRAME_FEATURES
        )
        st.dataframe(
            pd.DataFrame(preview_rows, columns=["Automatic feature", "Value", "Units"]),
            hide_index=True,
            use_container_width=True,
        )
        if frame_players and not frame_complete:
            st.caption(
                "Freeze-frame values above are a preview of the placed markers only; "
                "they remain unknown in the model input until the frame is marked complete."
            )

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
                    column.metric(name, f"{probability:.1%}")
                    column.caption(
                        f"Threshold {thresholds[threshold_name]:.3f} · "
                        f"{'Goal' if probabilities[class_field].iloc[0] else 'No goal'}"
                    )

            st.success(
                "Primary Random Forest xG: "
                f"{float(probabilities['p_goal_random_forest'].iloc[0]):.1%}"
            )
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
