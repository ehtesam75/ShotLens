import math

import pandas as pd
import streamlit as st
from pandas.api.types import is_bool_dtype, is_numeric_dtype, is_string_dtype

from utils.data_loader import load_shots
from utils.page_layout import apply_page_layout


apply_page_layout()
st.title("Dataset Explorer")
st.caption("Browse and filter every row and column in the shot-level StatsBomb/Open-xG dataset.")

uploaded = st.file_uploader("Upload Phase 3 shots.parquet", type=["parquet"])
df = load_shots(uploaded)
if df is None:
    st.info("Place shots.parquet in data/phase3/ or upload it above.")
    st.stop()
if df.empty:
    st.warning("The selected dataset contains no rows.")
    st.stop()

metric_columns = st.columns(3)
metric_columns[0].metric("Rows", f"{len(df):,}")
metric_columns[1].metric("Columns", f"{len(df.columns):,}")
metric_columns[2].metric(
    "Matches",
    f"{df['match_id'].nunique():,}" if "match_id" in df.columns else "—",
)

if {"split", "shot_id", "is_goal"}.issubset(df.columns):
    split_summary = (
        df.assign(split=df["split"].astype(str).str.lower())
        .groupby("split")
        .agg(shots=("shot_id", "size"), goals=("is_goal", "sum"))
        .reset_index()
    )
    st.subheader("Data partitions")
    st.dataframe(split_summary, hide_index=True, width="stretch")

st.subheader("Filter rows")
text_columns = df.select_dtypes(include=["object", "string"]).columns.tolist()
search_text = st.text_input(
    "Search text columns",
    placeholder="For example, a player, team, competition, or shot ID",
    help="Searches all text columns; other filters can be combined with this search.",
)

categorical_columns = [
    column
    for column in df.columns
    if (is_string_dtype(df[column].dtype) or is_bool_dtype(df[column].dtype))
    and 0 < df[column].nunique(dropna=True) <= 50
]
numeric_columns = [
    column
    for column in df.columns
    if is_numeric_dtype(df[column].dtype)
    and not is_bool_dtype(df[column].dtype)
    and df[column].notna().any()
]

categorical_filters = {}
with st.expander("Categorical filters", expanded=False):
    selected_categorical_columns = st.multiselect(
        "Choose categorical columns",
        categorical_columns,
        key="dataset_explorer_categorical_columns",
    )
    for column in selected_categorical_columns:
        options = sorted(df[column].dropna().unique().tolist(), key=str)
        if df[column].isna().any():
            options.append(None)
        selected_values = st.multiselect(
            column,
            options,
            format_func=lambda value: "Missing / empty" if value is None else str(value),
            key=f"dataset_explorer_category_{column}",
        )
        if selected_values:
            categorical_filters[column] = selected_values

numeric_filters = {}
with st.expander("Numeric range filters", expanded=False):
    selected_numeric_columns = st.multiselect(
        "Choose numeric columns",
        numeric_columns,
        key="dataset_explorer_numeric_columns",
    )
    for column in selected_numeric_columns:
        series = df[column]
        minimum = series.min()
        maximum = series.max()
        if pd.isna(minimum) or pd.isna(maximum) or minimum == maximum:
            st.caption(f"{column} has no range to filter.")
            continue

        lower_column, upper_column, missing_column = st.columns([1, 1, 1.2])
        is_integer = pd.api.types.is_integer_dtype(series.dtype)
        if is_integer:
            lower = lower_column.number_input(
                f"{column} minimum",
                min_value=int(minimum),
                max_value=int(maximum),
                value=int(minimum),
                step=1,
                key=f"dataset_explorer_min_{column}_{minimum}_{maximum}",
            )
            upper = upper_column.number_input(
                f"{column} maximum",
                min_value=int(minimum),
                max_value=int(maximum),
                value=int(maximum),
                step=1,
                key=f"dataset_explorer_max_{column}_{minimum}_{maximum}",
            )
        else:
            minimum_value = float(minimum)
            maximum_value = float(maximum)
            step = max((maximum_value - minimum_value) / 1000, 0.000001)
            lower = lower_column.number_input(
                f"{column} minimum",
                min_value=minimum_value,
                max_value=maximum_value,
                value=minimum_value,
                step=step,
                format="%.6f",
                key=f"dataset_explorer_min_{column}_{minimum}_{maximum}",
            )
            upper = upper_column.number_input(
                f"{column} maximum",
                min_value=minimum_value,
                max_value=maximum_value,
                value=maximum_value,
                step=step,
                format="%.6f",
                key=f"dataset_explorer_max_{column}_{minimum}_{maximum}",
            )

        include_missing = False
        if series.isna().any():
            include_missing = missing_column.checkbox(
                f"Include missing {column}",
                value=False,
                key=f"dataset_explorer_missing_{column}_{minimum}_{maximum}",
            )
        if lower != minimum or upper != maximum:
            numeric_filters[column] = (lower, upper, include_missing)

filtered_df = df
if search_text:
    text_match = pd.Series(False, index=df.index)
    for column in text_columns:
        text_match |= (
            df[column]
            .astype("string")
            .str.contains(search_text, case=False, regex=False, na=False)
        )
    filtered_df = filtered_df.loc[text_match]

for column, selected_values in categorical_filters.items():
    selected_non_missing = [value for value in selected_values if value is not None]
    matches = filtered_df[column].isin(selected_non_missing)
    if any(value is None for value in selected_values):
        matches |= filtered_df[column].isna()
    filtered_df = filtered_df.loc[matches]

for column, (lower, upper, include_missing) in numeric_filters.items():
    matches = filtered_df[column].between(lower, upper)
    if include_missing:
        matches |= filtered_df[column].isna()
    filtered_df = filtered_df.loc[matches]

st.caption(
    f"{len(filtered_df):,} of {len(df):,} rows match. "
    "Filters combine, and every dataset column is included in the table."
)

page_size = st.selectbox(
    "Rows per page",
    [25, 50, 100, 250, 500],
    index=2,
    key="dataset_explorer_page_size",
)
page_count = max(1, math.ceil(len(filtered_df) / page_size))
page_key = "dataset_explorer_page"
current_page = int(st.session_state.get(page_key, 1))
current_page = min(max(current_page, 1), page_count)
st.session_state[page_key] = current_page
page_number = st.number_input(
    "Page",
    min_value=1,
    max_value=page_count,
    step=1,
    key=page_key,
)

start = (page_number - 1) * page_size
end = min(start + page_size, len(filtered_df))
page_df = filtered_df.iloc[start:end]
if len(filtered_df):
    st.caption(
        f"Showing rows {start + 1:,}–{end:,} of {len(filtered_df):,}. "
        "Use the page control to browse the complete filtered result."
    )
else:
    st.caption("No rows match the selected filters.")

st.dataframe(page_df, hide_index=True, width="stretch", height=650)
st.download_button(
    "Download current page as CSV",
    data=page_df.to_csv(index=False).encode("utf-8"),
    file_name=f"shot_lens_dataset_page_{page_number}.csv",
    mime="text/csv",
)

st.subheader("Missing values")
missing = df.isna().sum().rename("missing_count").to_frame()
missing["missing_percent"] = missing["missing_count"] / len(df) * 100
st.dataframe(
    missing.sort_values("missing_count", ascending=False),
    hide_index=False,
    width="stretch",
)
