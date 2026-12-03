import pandas as pd
import streamlit as st

from config.feature_explanations import FEATURE_EXPLANATIONS
from config.feature_schema import EXCLUDED_FEATURES, FEATURES, FEATURE_GROUPS
from utils.page_layout import apply_page_layout

apply_page_layout()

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
