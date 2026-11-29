
"""Entry point: page setup, top navigation, shared sidebar."""

import streamlit as st

st.set_page_config(
    page_title="Fashion Review Predictor",
    page_icon="🛍️",
    layout="wide"
)

# Initialize bundled NLTK datasets before importing views.
from src.nlp import get_missing_data

missing = get_missing_data()

if missing:
    st.error(
        "NLTK data is missing: "
        + ", ".join(missing)
        + ". Please check the bundled NLTK datasets."
    )
    st.stop()

from src.ui import load_css
from views import batch, insights, model_info, predict

load_css()
