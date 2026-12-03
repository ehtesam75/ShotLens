import pandas as pd
import streamlit as st

from config.feature_schema import EXCLUDED_FEATURES, FEATURES, FEATURE_GROUPS


CATEGORY_LABELS = {
    "Shot geometry": "Shot Geometry",
    "Body part": "Body Part",
    "Shot technique": "Shot Technique",
    "Shot type and play pattern": "Shot Type and Play Pattern",
    "Shot context": "Shot Context",
    "Preceding pass": "Preceding Pass",
    "Possession context": "Possession Context",
    "Freeze-frame context": "Freeze-frame Context",
    "Goalkeeper context": "Goalkeeper Context",
    "Goal visibility": "Goal Visibility",
}

SOURCE_BY_GROUP = {
    "Shot geometry": "Pitch (automatically derived)",
    "Body part": "Manual input",
    "Shot technique": "Manual input",
    "Shot type and play pattern": "Manual input",
    "Shot context": "Manual input",
    "Preceding pass": "Manual input",
    "Possession context": "Manual input",
    "Freeze-frame context": "Pitch (automatically derived)",
    "Goalkeeper context": "Pitch (automatically derived)",
    "Goal visibility": "Pitch (automatically derived)",
}

FEATURE_EXPLANATIONS = {
    "distance": "Straight-line distance from the shot to the centre of the goal, in pitch yards.",
    "angle": "Width of the goal mouth as seen from the shot, in radians; automatic unless manually overridden.",
    "dx": "Horizontal distance from the shot to the goal line at x=120, in pitch yards.",
    "dy_abs": "Absolute sideways distance from the pitch centre line at y=40, in pitch yards.",
    "bp_head": "1 if the shot was taken with the head; otherwise 0.",
    "bp_other": "1 if the body part was categorized as Other; otherwise 0. Feet are the baseline category.",
    "tech_volley": "1 if the shot technique was a volley; otherwise 0.",
    "tech_half_volley": "1 if the shot technique was a half-volley; otherwise 0.",
    "tech_lob": "1 if the shot technique was a lob; otherwise 0.",
    "tech_backheel": "1 if the shot technique was a backheel; otherwise 0.",
    "tech_diving_header": "1 if the shot was a diving header; otherwise 0.",
    "tech_overhead_kick": "1 if the shot was an overhead kick; otherwise 0.",
    "st_free_kick": "1 if the shot type was a free kick; otherwise 0.",
    "st_corner": "1 if the shot type was a corner; otherwise 0.",
    "st_kick_off": "1 if the shot type was a kick-off; otherwise 0.",
    "pp_from_corner": "1 if the possession began from a corner; otherwise 0.",
    "pp_from_free_kick": "1 if the possession began from a free kick; otherwise 0.",
    "pp_from_throw_in": "1 if the possession began from a throw-in; otherwise 0.",
    "pp_from_counter": "1 if the possession was categorized as a counter-attack; otherwise 0.",
    "pp_from_goal_kick": "1 if the possession began from a goal kick; otherwise 0.",
    "pp_from_keeper": "1 if the possession began from the goalkeeper; otherwise 0.",
    "pp_from_kick_off": "1 if the possession began from a kick-off; otherwise 0.",
    "pp_other": "1 if the play pattern was categorized as Other; otherwise 0.",
    "under_pressure": "Whether the shooter was marked as under pressure when shooting (0/1).",
    "first_time": "Whether the shot was taken first-time, without controlling the ball first (0/1).",
    "aerial_won": "Whether an aerial duel was won in the shot context (0/1).",
    "follows_dribble": "Whether the shot followed a dribble (0/1).",
    "redirect": "Whether the shot was marked as a redirect (0/1).",
    "is_rebound": "Whether the same team had another shot within the previous 3 seconds (0/1).",
    "kp_present": "Whether a key pass set up the shot (0/1). A known absence is 0.",
    "kp_cross": "Whether the key pass was a cross (0/1).",
    "kp_cut_back": "Whether the key pass was a cut-back (0/1).",
    "kp_through_ball": "Whether the key pass was a through ball (0/1).",
    "kp_switch": "Whether the key pass switched play (0/1).",
    "kp_under_pressure": "Whether the passer was under pressure (0/1).",
    "kp_high": "Whether the key pass was high (0/1); paired with the low-pass flag.",
    "kp_low": "Whether the key pass was low (0/1); paired with the high-pass flag.",
    "kp_set_piece": "Whether the key pass came from a set piece (0/1).",
    "kp_headed": "Whether the key pass was played with the head (0/1).",
    "kp_length": "Length of the key pass, in StatsBomb pitch yards.",
    "prev_carry": "Whether the shooting team carried the ball immediately before the shot (0/1).",
    "poss_duration_s": "Seconds from the start of the possession to the shot.",
    "ff_available": "Whether freeze-frame player context is supplied to the model (0/1).",
    "ff_n_opponents": "Number of opposition players represented in the frame, including a goalkeeper if present.",
    "ff_n_teammates": "Number of attacking teammates in the frame, excluding the shooter.",
    "n_def_in_triangle": "Number of defenders in the inclusive triangle from the shot to the two goalposts.",
    "n_att_in_triangle": "Number of attacking teammates in that shot-to-post triangle, excluding the shooter.",
    "n_def_within_2y": "Number of defenders no more than 2 pitch yards from the shot.",
    "n_def_within_5y": "Number of defenders no more than 5 pitch yards from the shot.",
    "n_def_goal_side": "Number of defenders closer to the goal centre than the shooter is.",
    "nearest_def_dist": "Distance from the shot to the nearest defender, in pitch yards; missing if none is present.",
    "gk_found": "1 if a goalkeeper is present in the frame; otherwise 0.",
    "gk_dist_to_shot": "Straight-line distance from the goalkeeper to the shot, in pitch yards.",
    "gk_dist_to_goal_line": "Horizontal distance from the goalkeeper to the goal line at x=120, in pitch yards.",
    "gk_dist_to_goal_center": "Straight-line distance from the goalkeeper to the centre of the goal, in pitch yards.",
    "gk_offset_from_shot_line": "Perpendicular distance from the goalkeeper to the line from the shot to goal centre, in pitch yards.",
    "gk_in_triangle": "1 if the goalkeeper is inside the inclusive triangle between the shot and goalposts; otherwise 0.",
    "gk_goal_side": "1 if the goalkeeper is closer to the goal centre than the shooter is; otherwise 0.",
    "goal_visible_frac": "Share of 33 sampled points across the goal mouth with a clear line from the shot, accounting for defenders and goalkeeper.",
    "goal_visible_frac_no_gk": "Share of the same 33 goal-mouth points with a clear line when only defenders are counted as blockers.",
}

FEATURE_SOURCE_OVERRIDES = {
    "angle": "Pitch (automatic; manual override available)",
    "ff_available": "Pitch (frame-completeness setting)",
}


def build_feature_guide():
    rows = []
    for group, group_features in FEATURE_GROUPS.items():
        for feature in group_features:
            rows.append(
                {
                    "Feature name": feature,
                    "Category": CATEGORY_LABELS[group],
                    "Explanation": FEATURE_EXPLANATIONS[feature],
                    "Input source": FEATURE_SOURCE_OVERRIDES.get(
                        feature, SOURCE_BY_GROUP[group]
                    ),
                }
            )
    if [row["Feature name"] for row in rows] != FEATURES:
        raise AssertionError("Feature Guide rows must match the canonical ordered schema.")
    if len({row["Feature name"] for row in rows}) != 60:
        raise AssertionError("Feature Guide must contain each of the 60 features once.")
    return pd.DataFrame(rows)


st.markdown(
    """
    <style>
    .feature-guide-intro {
      padding: 1.1rem 1.3rem;
      border: 1px solid #2b493c;
      border-radius: 14px;
      background: linear-gradient(130deg, #142720, #121b18);
      color: #dcebe3;
      line-height: 1.55;
    }
    .feature-guide-note {
      padding: .8rem 1rem;
      border-left: 3px solid #3ccf89;
      border-radius: 6px;
      background: #14201d;
      color: #d0e0d7;
      line-height: 1.5;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Feature Guide")
st.caption("A plain-English guide to the exact 60 inputs used by the saved xG models.")
st.markdown(
    """
    <div class="feature-guide-intro">
      Together, these features describe where a shot was taken, how it was struck,
      the preceding play, nearby players and goalkeeper, and how much of the goal
      mouth was visible. They describe the situation before the outcome; they do
      not include whether the shot became a goal.
    </div>
    """,
    unsafe_allow_html=True,
)
st.caption(
    "Feature meanings follow the original "
    "[Open-xG definitions](https://github.com/NoahKasdorf/open-xg/blob/"
    "c1f19d961b298ae8b0399db8526a0236b918ae8f/src/data/features.py) and "
    "StatsBomb's 120 × 80 pitch coordinates."
)

st.subheader("Reading the inputs")
zero_col, unknown_col = st.columns(2)
with zero_col:
    st.markdown(
        "<div class='feature-guide-note'><strong>Zero</strong> means the value is "
        "known and the event/condition did not occur, or the measured count is "
        "zero. For example, a complete frame with no nearby defenders has a "
        "defender count of 0.</div>",
        unsafe_allow_html=True,
    )
with unknown_col:
    st.markdown(
        "<div class='feature-guide-note'><strong>Unknown / missing</strong> means "
        "the context was not provided or cannot be measured. It is not replaced "
        "with zero; the saved training-fitted preprocessing handles missing "
        "values and their indicators.</div>",
        unsafe_allow_html=True,
    )

with st.expander("Why are one_on_one and open_goal excluded?", expanded=False):
    st.write(
        "`one_on_one` and `open_goal` are not part of the final 60-feature schema. "
        "The original Open-xG notes that these tags were manually annotated from "
        "video, where the tagger could see how the shot ended. That creates a risk "
        "of hindsight information leaking into a prediction made before the shot, "
        "so both are excluded."
    )

st.divider()
guide = build_feature_guide()
categories = list(dict.fromkeys(guide["Category"].tolist()))
search_col, category_col = st.columns([1.25, 1])
search = search_col.text_input(
    "Search features",
    placeholder="Feature name, explanation, or input source",
    key="feature_guide_search",
)
selected_categories = category_col.multiselect(
    "Filter by category",
    categories,
    default=categories,
    key="feature_guide_categories",
)

filtered = guide.loc[guide["Category"].isin(selected_categories)].copy()
if search.strip():
    query = search.strip().casefold()
    searchable = filtered.astype(str).apply(
        lambda column: column.str.casefold().str.contains(query, regex=False)
    )
    filtered = filtered.loc[searchable.any(axis=1)]

st.caption(f"Showing {len(filtered)} of {len(FEATURES)} features")
st.dataframe(
    filtered,
    hide_index=True,
    width="stretch",
    height=690,
    column_config={
        "Feature name": st.column_config.TextColumn("Feature name", width="medium"),
        "Category": st.column_config.TextColumn("Category", width="medium"),
        "Explanation": st.column_config.TextColumn("Explanation", width="large"),
        "Input source": st.column_config.TextColumn("Input source", width="medium"),
    },
)
