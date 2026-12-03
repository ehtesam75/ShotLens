import streamlit as st


def apply_page_layout():
    st.markdown(
        """
        <style>
        [data-testid="stMainBlockContainer"] {
          padding-left: clamp(2rem, 4.2vw, 4.5rem) !important;
          padding-right: clamp(2rem, 4.2vw, 4.5rem) !important;
        }
        @media (max-width: 620px) {
          [data-testid="stMainBlockContainer"] {
            padding-left: 1.5rem !important;
            padding-right: 1.5rem !important;
          }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
