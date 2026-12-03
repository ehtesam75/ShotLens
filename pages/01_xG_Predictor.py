import html
import math

import pandas as pd
import streamlit as st

from config.feature_explanations import FEATURE_EXPLANATIONS
from config.feature_schema import EXCLUDED_FEATURES, FEATURES, FEATURE_GROUPS
from utils.artifacts import load_artifacts
from utils.data_loader import load_phase6_csv
from utils.pitch_component import interactive_pitch
from utils.prediction import predict_all_models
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

PREDICTION_MODELS = (
    ("Decision Tree", "Decision Tree", "p_goal_decision_tree"),
    ("KNN", "KNN", "p_goal_knn"),
    ("SVM", "SVM", "p_goal_svm"),
    (
        "Random Forest",
        "Random Forest · Primary",
        "p_goal_random_forest",
    ),
)


def _feature_status(baseline, current):
    if current is None:
        return "Now unknown / imputed" if baseline is not None else "Unknown / imputed"
    if baseline is None:
        return "Now available"
    return "Changed since baseline" if baseline != current else "Unchanged"


def _section_heading(label, explanation, level=3):
    safe_label = html.escape(label)
    safe_explanation = html.escape(explanation, quote=True)
    return (
        f'<h{level} class="xg-section-heading xg-section-heading--{level}">'
        f"<span>{safe_label}</span>"
        f'<span class="xg-info-icon" role="img" tabindex="0" '
        f'title="{safe_explanation}" aria-label="{safe_explanation}">ⓘ</span>'
        f"</h{level}>"
    )


def _feature_name_html(name):
    safe_name = html.escape(str(name))
    explanation = FEATURE_EXPLANATIONS.get(str(name))
    if explanation is None:
        return safe_name
    safe_explanation = html.escape(explanation, quote=True)
    accessible_label = html.escape(f"{name}: {explanation}", quote=True)
    return (
        f'<span class="xg-feature-name" tabindex="0" data-tooltip="{safe_explanation}" '
        f'aria-label="{accessible_label}">{safe_name}</span>'
    )


def _diagnostic_cell_html(value):
    if value is None or pd.isna(value):
        return "—"
    if str(value) in FEATURE_EXPLANATIONS:
        return _feature_name_html(value)
    return html.escape(str(value))


def _diagnostic_table_html(dataframe, max_height=450):
    headers = "".join(
        f"<th scope='col'>{html.escape(str(column))}</th>"
        for column in dataframe.columns
    )
    rows = "".join(
        "<tr>"
        + "".join(f"<td>{_diagnostic_cell_html(value)}</td>" for value in row)
        + "</tr>"
        for row in dataframe.itertuples(index=False, name=None)
    )
    return (
        f'<div class="xg-diagnostic-table-wrap" style="max-height:{int(max_height)}px">'
        f"<table class='xg-diagnostic-table'><thead><tr>{headers}</tr></thead>"
        f"<tbody>{rows}</tbody></table></div>"
    )


def _feature_list_html(features):
    items = "".join(
        f'<span class="xg-feature-chip">{_feature_name_html(name)}</span>'
        for name in features
    )
    return f'<div class="xg-feature-list">{items}</div>'


def _prediction_cards_html(probabilities=None):
    cards = []
    for name, _, probability_field in PREDICTION_MODELS:
        value = None if probabilities is None else probabilities.get(probability_field)
        probability_text = "—" if value is None else f"{float(value):.2%}"
        primary = " xg-prediction-card--primary" if name == "Random Forest" else ""
        badge = (
            '<span class="xg-primary-badge">Primary xG</span>'
            if name == "Random Forest"
            else ""
        )
        cards.append(
            f'<div class="xg-prediction-card{primary}">'
            f'<div class="xg-prediction-card__heading">{name}{badge}</div>'
            '<div class="xg-prediction-card__label">Scoring probability · xG</div>'
            f'<div class="xg-prediction-card__value">{probability_text}</div>'
            "</div>"
        )
    return f'<div class="xg-prediction-grid">{"".join(cards)}</div>'


st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] {
      width: 100%;
      max-width: none !important;
      padding: 1.1rem clamp(1rem, 2.2vw, 2.6rem) 2.3rem;
    }
    .xg-prediction-grid {
      display: grid;
      grid-template-columns: repeat(4, minmax(0, 1fr));
      gap: .85rem;
      margin: .55rem 0 1.5rem;
    }
    .xg-prediction-card {
      min-width: 0;
      padding: 1rem 1.1rem;
      border: 1px solid #2b4038;
      border-radius: 14px;
      background: linear-gradient(145deg, #15211e, #111a18);
      box-shadow: 0 8px 24px rgba(0, 0, 0, .16);
    }
    .xg-prediction-card--primary {
      border-color: #3ccf89;
      background: linear-gradient(145deg, #153a2b, #14221c);
      box-shadow: 0 0 0 1px rgba(60, 207, 137, .18), 0 10px 28px rgba(0, 0, 0, .2);
    }
    .xg-prediction-card__heading {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: .45rem;
      min-height: 1.55rem;
      color: #e8f4ed;
      font-size: 1rem;
      font-weight: 750;
      line-height: 1.25;
      overflow-wrap: anywhere;
    }
    .xg-prediction-card--primary .xg-prediction-card__heading { color: #8ef0b8; }
    .xg-primary-badge {
      padding: .18rem .45rem;
      border: 1px solid #3ccf89;
      border-radius: 999px;
      color: #9af4bc;
      font-size: .64rem;
      font-weight: 750;
      letter-spacing: .04em;
      line-height: 1.2;
      text-transform: uppercase;
    }
    .xg-prediction-card__label {
      margin-top: .55rem;
      color: #a9beb3;
      font-size: .78rem;
      line-height: 1.3;
    }
    .xg-prediction-card__value {
      margin: .15rem 0 .65rem;
      color: #f0fff6;
      font-size: clamp(1.55rem, 2.3vw, 2.15rem);
      font-weight: 800;
      line-height: 1.15;
      white-space: nowrap;
    }
    .xg-prediction-card--primary .xg-prediction-card__value { color: #7ce9a8; }
    .xg-pitch-summary {
      display: flex;
      flex-wrap: wrap;
      gap: .65rem;
      margin: .35rem 0 .25rem;
    }
    .xg-pitch-summary span {
      padding: .35rem .65rem;
      border: 1px solid #29483b;
      border-radius: 999px;
      background: #14251e;
      color: #d7e8de;
      font-size: .82rem;
    }
    .xg-geometry-grid {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: .55rem;
      margin: .6rem 0 .85rem;
    }
    .xg-geometry-item {
      min-width: 0;
      padding: .65rem .7rem;
      border: 1px solid #2b4038;
      border-radius: 10px;
      background: #14201d;
    }
    .xg-geometry-item span {
      display: block;
      color: #a9beb3;
      font-size: .75rem;
      line-height: 1.3;
      overflow-wrap: anywhere;
    }
    .xg-geometry-item strong {
      display: block;
      margin-top: .25rem;
      color: #e8f2ee;
      font-size: clamp(.95rem, 1.35vw, 1.15rem);
      line-height: 1.25;
      white-space: nowrap;
    }
    .xg-section-heading {
      display: flex;
      align-items: center;
      gap: .65rem;
      margin: .25rem 0 .55rem;
      color: #e8f4ed;
      font-size: 1.2rem;
      font-weight: 650;
      line-height: 1.35;
    }
    .xg-section-heading--4 {
      margin: .45rem 0 .35rem;
      font-size: .98rem;
    }
    .xg-info-icon {
      display: inline-grid;
      place-items: center;
      width: 1rem;
      height: 1rem;
      flex: 0 0 1rem;
      border: 1px solid #6c8c7a;
      border-radius: 50%;
      color: #a9c5b4;
      font-size: .68rem;
      font-weight: 700;
      line-height: 1;
      cursor: help;
      opacity: .8;
      margin-left: .1rem;
    }
    .xg-info-icon:hover, .xg-info-icon:focus-visible {
      border-color: #9ce8b7;
      color: #b4f4c8;
      opacity: 1;
    }
    .xg-feature-name {
      position: relative;
      display: inline-block;
      cursor: help;
      text-decoration: underline dotted #789887;
      text-underline-offset: 2px;
    }
    .xg-feature-name::after {
      content: attr(data-tooltip);
      position: absolute;
      z-index: 1000;
      left: 0;
      bottom: calc(100% + .4rem);
      width: max-content;
      max-width: min(320px, calc(100vw - 24px));
      padding: .55rem .7rem;
      border: 1px solid #496555;
      border-radius: 8px;
      background: #101b17;
      box-shadow: 0 8px 24px rgba(0, 0, 0, .35);
      color: #edf7f0;
      font-size: .78rem;
      font-weight: 400;
      line-height: 1.45;
      text-align: left;
      text-decoration: none;
      white-space: normal;
      overflow-wrap: anywhere;
      opacity: 0;
      visibility: hidden;
      pointer-events: none;
      transform: translateY(.2rem);
      transition: opacity .12s ease, transform .12s ease, visibility .12s ease;
    }
    .xg-feature-name:hover::after,
    .xg-feature-name:focus-visible::after {
      opacity: 1;
      visibility: visible;
      transform: translateY(0);
    }
    .xg-feature-name:focus-visible {
      outline: 1px solid #9ce8b7;
      outline-offset: 2px;
    }
    .xg-feature-list {
      display: flex;
      flex-wrap: wrap;
      gap: .35rem;
      padding: .5rem 0;
    }
    .xg-feature-chip {
      padding: .22rem .45rem;
      border: 1px solid #344d41;
      border-radius: 6px;
      background: #14201d;
      color: #d2e3d9;
      font-size: .78rem;
    }
    .xg-diagnostic-table-wrap {
      max-width: 100%;
      overflow: auto;
      margin: .5rem 0 .9rem;
      border: 1px solid #2b4038;
      border-radius: 8px;
    }
    .xg-diagnostic-table-wrap:has(.xg-feature-name:hover),
    .xg-diagnostic-table-wrap:has(.xg-feature-name:focus-visible) {
      position: relative;
      z-index: 20;
      max-height: none !important;
      overflow: visible;
    }
    .xg-diagnostic-table {
      width: 100%;
      min-width: 540px;
      border-collapse: collapse;
      color: #dcebe3;
      font-size: .8rem;
      line-height: 1.4;
    }
    .xg-diagnostic-table th, .xg-diagnostic-table td {
      padding: .48rem .6rem;
      border-bottom: 1px solid #2b4038;
      text-align: left;
      vertical-align: top;
      white-space: nowrap;
    }
    .xg-diagnostic-table th {
      position: sticky;
      top: 0;
      background: #192720;
      color: #afc8b8;
      font-weight: 650;
    }
    div[data-testid="stMetricLabel"] { white-space: normal; overflow: visible; }
    div[data-testid="stMetricValue"] { overflow: visible; }
    div[data-testid="stMetricValue"] > div { white-space: normal; overflow-wrap: anywhere; }
    div[data-testid="stCheckbox"] label { align-items: flex-start; }
    div[data-testid="stCheckbox"] label p { line-height: 1.35; }
    @media (max-width: 1050px) {
      .xg-prediction-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    @media (max-width: 620px) {
      [data-testid="stMainBlockContainer"] { padding: .8rem .75rem 1.5rem; }
      .xg-prediction-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .55rem; }
      .xg-prediction-card { padding: .85rem 1rem; }
      .xg-prediction-card__heading { min-height: 0; }
      .xg-geometry-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


st.title("⚽ Interactive xG Shot Simulator")
st.caption(
    "Place the shot and freeze-frame players on a StatsBomb 120 × 80 pitch, "
    "then score the shot with the saved Phase 5 models."
)
st.markdown("### Latest predictions")
st.caption(
    "Probabilities are continuous xG estimates. Random Forest is the primary xG model."
)
prediction_placeholder = st.empty()
prediction_placeholder.markdown(
    _prediction_cards_html(),
    unsafe_allow_html=True,
)

bundle, missing_bundle = load_artifacts()
left, right = st.columns([1.42, 1], gap="large")

with left:
    st.markdown(
        _section_heading(
            "Interactive pitch",
            "Place the shooter and supporting players. Drag markers to reposition them; coordinates use the StatsBomb 120 × 80 pitch.",
        ),
        unsafe_allow_html=True,
    )
    st.caption(
        "Attacking toward the right-hand goal · StatsBomb coordinates (120 × 80 yards)"
    )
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
    st.markdown(
        _section_heading(
            "Goalkeeper Context",
            "Use the Goalkeeper tool to place the green G marker. Its position determines the goalkeeper distance, alignment, triangle and goal-visibility features.",
            level=4,
        ),
        unsafe_allow_html=True,
    )
    frame_players = [player for player in players if player["role"] != "shooter"]
    shooter = next(
        (player for player in players if player["role"] == "shooter"), None
    )

    frame_complete = st.checkbox(
        "Use placed players as the full freeze frame",
        value=st.session_state.get("use_placed_frame_features", True),
        key="use_placed_frame_features",
        help=(
            "When enabled, position-derived features use the players currently on "
            "the pitch. Add all relevant players; unplaced players are not included. "
            "Disable this to send freeze-frame features as unknown."
        ),
    )
    role_counts = {
        role: sum(player["role"] == role for player in players)
        for role in ("shooter", "defender", "teammate", "goalkeeper")
    }
    st.markdown(
        "<div class='xg-pitch-summary'>"
        f"<span>Shooter {role_counts['shooter']}/1</span>"
        f"<span>Defenders {role_counts['defender']}/10</span>"
        f"<span>Teammates {role_counts['teammate']}/10</span>"
        f"<span>Goalkeeper {role_counts['goalkeeper']}/1</span>"
        "</div>",
        unsafe_allow_html=True,
    )
    if players:
        coordinate_text = " · ".join(
            f"{player['role'].title()} ({player['x']:.2f}, {player['y']:.2f})"
            for player in players
        )
        st.caption(f"Placed coordinates (x, y): {coordinate_text}")
    if shooter is None:
        st.info("Choose Shooter, then click the pitch to place the shot.")
    if frame_players and not frame_complete:
        st.warning(
            "Freeze-frame features are excluded from the model and treated as "
            "unknown. Check the option above to score the current player placements."
        )
    elif frame_complete:
        st.caption("Only the players currently placed on the pitch are included.")

with right:
    st.markdown(
        _section_heading(
            "Shot Information",
            "Enter known shot and possession context. Leave unavailable details unknown rather than guessing values.",
        ),
        unsafe_allow_html=True,
    )
    detail_columns = st.columns(2)
    body_part = detail_columns[0].selectbox(
        "Body part",
        [None, "Feet", "Head", "Other"],
        format_func=lambda value: "Unknown / not provided" if value is None else value,
        key="shot_body_part",
    )
    technique = detail_columns[1].selectbox(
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
    type_columns = st.columns(2)
    shot_type = type_columns[0].selectbox(
        "Shot type",
        [None, "Open Play", "Free Kick", "Corner", "Kick Off"],
        format_func=lambda value: "Unknown / not provided" if value is None else value,
        key="shot_type",
        help="Penalty shots are outside the non-penalty Phase 5 training population.",
    )
    play_pattern = type_columns[1].selectbox(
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
        st.markdown(
            "<div class='xg-geometry-grid'>"
            "<div class='xg-geometry-item'><span>Distance to goal</span>"
            f"<strong>{geometry['distance']:.2f} yd</strong></div>"
            "<div class='xg-geometry-item'><span>Goal-line distance</span>"
            f"<strong>{geometry['dx']:.2f} yd</strong></div>"
            "<div class='xg-geometry-item'><span>Lateral distance</span>"
            f"<strong>{geometry['dy_abs']:.2f} yd</strong></div>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.markdown(
            _section_heading(
                "Shooting Angle",
                "Automatic mode uses the pitch-derived angle in radians. Manual override replaces only that feature value.",
                level=4,
            ),
            unsafe_allow_html=True,
        )
        angle_mode = st.radio(
            "Shooting angle",
            ["Automatic", "Manual override"],
            horizontal=True,
            key="angle_mode",
            label_visibility="collapsed",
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
            st.markdown(
                "<div class='xg-geometry-item'><span>Automatic shooting angle</span>"
                f"<strong>{geometry['angle']:.4f} rad</strong></div>",
                unsafe_allow_html=True,
            )
    else:
        angle_override = None
        angle_mode = "Automatic"
        st.caption("Place a shooter to calculate distance and shooting angle.")

    with st.expander("Shot context", expanded=False):
        flag_columns = st.columns(2)
        with flag_columns[0]:
            under_pressure = _tri_state("Under pressure", "under_pressure")
            first_time = _tri_state("First-time shot", "first_time")
            aerial_won = _tri_state("Aerial won", "aerial_won")
            follows_dribble = _tri_state("Follows a dribble", "follows_dribble")
        with flag_columns[1]:
            redirect = _tri_state("Redirect", "redirect")
            is_rebound = _tri_state("Rebound", "is_rebound")

    with st.expander("Preceding pass", expanded=False):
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

    with st.expander("Possession context", expanded=False):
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

    st.caption("Unknown inputs remain missing for the saved training-fitted imputers; they are not treated as zeros.")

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

        st.markdown(
            _section_heading(
                "Feature Availability",
                "Shows how many of the 60 model inputs are known. Unknown values remain missing and are handled by the saved preprocessing pipeline.",
            ),
            unsafe_allow_html=True,
        )
        st.metric("Known model inputs", f"{len(available)} / {len(FEATURES)}")
        if unavailable:
            st.warning(
                "Unknown fields are passed as missing values to the saved "
                "training-fitted imputers; they are not replaced with guessed zeros."
            )
            with st.expander(f"Unknown features ({len(unavailable)})"):
                st.markdown(_feature_list_html(unavailable), unsafe_allow_html=True)

        if missing_bundle:
            st.error("Saved Phase 5 model files are missing:")
            st.code("\n".join(missing_bundle))
        elif bundle is not None:
            probabilities = predict_all_models(values, bundle)
            prediction_placeholder.markdown(
                _prediction_cards_html(
                    probabilities.iloc[0].to_dict(),
                ),
                unsafe_allow_html=True,
            )
            model_probabilities = {
                snapshot_name: float(probabilities[field].iloc[0])
                for _, snapshot_name, field in PREDICTION_MODELS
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

            st.markdown(
                _section_heading(
                    "Feature Diagnostics",
                    "Compare the current 60-feature vector with the baseline and previous scenario, including feature values and all four model probabilities.",
                    level=4,
                ),
                unsafe_allow_html=True,
            )
            with st.expander("View diagnostic tables", expanded=False):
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
                st.markdown(
                    _diagnostic_table_html(feature_audit),
                    unsafe_allow_html=True,
                )
                st.caption("Exact current 60-feature values sent to the saved models")
                st.markdown(
                    _diagnostic_table_html(
                        pd.DataFrame(
                        {
                            "Feature": FEATURES,
                            "Model input": [feature_vector[name] for name in FEATURES],
                            "Availability": [
                                "Known" if feature_vector[name] is not None else "Unknown / imputed"
                                for name in FEATURES
                            ],
                        }
                        )
                    ),
                    unsafe_allow_html=True,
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
                        st.markdown(
                            _diagnostic_table_html(pd.DataFrame(feature_changes)),
                            unsafe_allow_html=True,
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
                    st.markdown(
                        _diagnostic_table_html(shap_importance.head(10), max_height=350),
                        unsafe_allow_html=True,
                    )
    else:
        st.info("Place a shooter to build and score the 60-feature input.")

if not missing_bundle and bundle is not None:
    expected_features = bundle["summary"].get("feature_names", [])
    if expected_features and expected_features != FEATURES:
        st.error("Loaded model summary does not match the canonical 60-feature schema.")
    if set(FEATURES) & set(EXCLUDED_FEATURES):
        st.error("Excluded hindsight features must not enter the model vector.")
