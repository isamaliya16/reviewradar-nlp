"""Entry point: page setup, top navigation, shared sidebar."""

import os
import streamlit as st
import nltk

st.set_page_config(
    page_title="Fashion Review Predictor",
    page_icon="🛍️",
    layout="wide"
)

NLTK_DATA_DIR = os.path.join(os.path.expanduser("~"), "nltk_data")

os.makedirs(NLTK_DATA_DIR, exist_ok=True)

if NLTK_DATA_DIR not in nltk.data.path:
    nltk.data.path.insert(0, NLTK_DATA_DIR)

@st.cache_resource
def download_nltk_data():

    required_packages = [
        "stopwords",
        "wordnet",
        "punkt_tab",
        "averaged_perceptron_tagger_eng",
    ]

    for package in required_packages:

        try:
            nltk.download(
                package,
                download_dir=NLTK_DATA_DIR,
                quiet=True
            )

        except Exception as e:
            raise RuntimeError(
                f"Failed to download NLTK dataset: {package}"
            ) from e

    return True

# Download resources before importing your NLP module
try:
    download_nltk_data()

except Exception as e:
    st.error(f"NLTK initialization failed: {e}")
    st.stop()

from src.nlp import get_missing_data  # noqa: E402
from src.ui import load_css  # noqa: E402
from views import batch, insights, model_info, predict  # noqa: E402

load_css()

missing = get_missing_data()

if missing:
    st.error(
        "NLTK data is missing: "
        + ", ".join(missing)
        + ". Please reload the page."
    )
    st.stop()
    
pages = [
    st.Page(
        predict.render,
        title="Predict",
        icon="🔮",
        url_path="predict",
        default=True
    ),

    st.Page(
        batch.render,
        title="Batch",
        icon="📦",
        url_path="batch"
    ),

    st.Page(
        insights.render,
        title="Insights",
        icon="📊",
        url_path="insights"
    ),

    st.Page(
        model_info.render,
        title="Model Lab",
        icon="🧪",
        url_path="model"
    ),
]

navigation = st.navigation(pages, position="top")

with st.sidebar:

    st.subheader("⚙️ Settings")

    st.slider(
        'Threshold for "not recommended"',
        0.1,
        0.9,
        0.5,
        0.05,
        key="threshold",
        help="Flag a review when P(not recommended) is above this value."
    )

    st.caption(
        "Lower = catches more unhappy customers, "
        "but flags more reviews."
    )

    st.divider()

    st.caption(
        "NLP practical exam (Set C) · TF-IDF + Logistic Regression "
        "trained on women's clothing reviews."
    )


navigation.run()

st.markdown(
    '<div class="site-footer">'
    '🛍️ Fashion Review Predictor · Built with Streamlit'
    '</div>',
    unsafe_allow_html=True
)
