"""Page 4: how the model was built and how good it is."""
import pandas as pd
import streamlit as st

from src.config import IMAGES_DIR
from src.ui import hero

# Results from the notebook (test set, class 0 = not recommended)
MODELS = pd.DataFrame({
    "Model": ["Baseline (always recommends)", "Bag-of-Words", "TF-IDF",
              "TF-IDF + N-grams (deployed) 🏆", "Averaged Word2Vec"],
    "Accuracy": [0.819, 0.884, 0.879, 0.890, 0.866],
    "Precision (0)": [0.000, 0.646, 0.617, 0.643, 0.586],
    "Recall (0)": [0.000, 0.794, 0.871, 0.877, 0.885],
    "F1 (0)": [0.000, 0.713, 0.722, 0.742, 0.706],
    "ROC-AUC": [0.500, 0.925, 0.944, 0.948, 0.941],
})

THRESHOLDS = pd.DataFrame({
    "Threshold": [0.3, 0.5, 0.7],
    "Precision (0)": [0.506, 0.643, 0.765],
    "Recall (0)": [0.961, 0.877, 0.679],
    "Reviews flagged": [1557, 1118, 728],
})

CHARTS = {
    "ROC curves": ("06_roc_curves.png", "TF-IDF + N-grams sits highest."),
    "Confusion matrix": ("07_confusion_matrix.png", "Best model on the test set."),
    "Top words": ("04_top_words_by_class.png", "Top 15 words in each class."),
    "Word2Vec": ("05_skipgram_pca.png", "PCA plot of Skip-gram word vectors."),
    "Complaint phrases": ("08_pos_complaint_phrases.png", "Top adjective + noun phrases in unhappy reviews."),
}


def render():
    hero("Model Lab", "TF-IDF + N-grams with Logistic Regression: the model behind the app.", "🧪",
         pills=("18,112 training reviews", "class_weight = balanced", "Recall 0.88"))

    st.subheader("Model comparison")
    st.dataframe(MODELS, width="stretch", hide_index=True)
    st.caption("Recall of the unhappy class (0) matters most: only about 18% of customers do not recommend.")

    st.subheader("Charts from the notebook")
    for tab, (name, (file, caption)) in zip(st.tabs(list(CHARTS)), CHARTS.items()):
        with tab:
            st.image(str(IMAGES_DIR / file), caption=caption)

    st.subheader("Choosing the threshold")
    st.dataframe(THRESHOLDS, width="stretch", hide_index=True)
    st.caption("A lower threshold catches more unhappy customers but gives the quality team more reviews to check.")

    with st.expander("How the pipeline works"):
        st.markdown(
            "1. **Clean**: lowercase, expand `n't`, keep letters only\n"
            "2. **Tokenise + stop-words**: `not`, `no`, `nor` are kept so negation survives\n"
            "3. **Lemmatize**: *dresses* becomes *dress*\n"
            "4. **TF-IDF** with unigrams + bigrams (10,000 features)\n"
            "5. **Logistic Regression** with `class_weight='balanced'`"
        )
