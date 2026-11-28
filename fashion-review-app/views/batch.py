"""Page 2: score many reviews at once."""
import pandas as pd
import streamlit as st

from src.config import DATA_FILE, MAX_BATCH_ROWS
from src.model import load_model, prob_not_recommend
from src.nlp import clean_text
from src.ui import hero


@st.cache_data(show_spinner="Scoring reviews...")
def score(texts):
    """Clean + predict. Cached, so moving the threshold slider is instant."""
    cleaned = [clean_text(t) for t in texts]
    return cleaned, prob_not_recommend(load_model(), cleaned)


def read_input(source):
    """Return a tuple of review texts for the chosen source (or None)."""
    if source == "Paste reviews":
        text = st.text_area("One review per line", height=180)
        return tuple(line.strip() for line in text.splitlines() if line.strip())

    if source == "Upload CSV":
        file = st.file_uploader("CSV file", type="csv")
        if file is None:
            return None
        try:
            df = pd.read_csv(file)
        except Exception:
            st.error("Could not read this file. Please upload a valid CSV.")
            return None
        guess = list(df.columns).index("Review Text") if "Review Text" in df.columns else 0
        column = st.selectbox("Column that holds the review text", df.columns, index=guess)
        return tuple(df[column].fillna("").astype(str))

    sample = pd.read_csv(DATA_FILE).dropna(subset=["Review Text"]).sample(200, random_state=1)
    return tuple(sample["Review Text"])


def render():
    hero("Batch Analysis", "Score many reviews and send the risky ones to the quality team.", "📦",
         pills=("Up to 3,000 reviews", "CSV in, CSV out"))
    source = st.radio("Where are the reviews?", ["Paste reviews", "Upload CSV", "Dataset sample (200)"],
                      horizontal=True)
    texts = read_input(source)

    if st.button("Run analysis 🚀", type="primary"):
        st.session_state["batch_ran"] = True
    if not st.session_state.get("batch_ran") or texts is None:
        return
    if not texts:
        st.warning("Please add some reviews first.")
        return
    if len(texts) > MAX_BATCH_ROWS:
        st.info(f"Only the first {MAX_BATCH_ROWS:,} reviews are scored.")
        texts = texts[:MAX_BATCH_ROWS]

    cleaned, prob_not = score(texts)
    no_text = pd.Series([not c for c in cleaned])  # nothing left after cleaning
    flagged = (prob_not > st.session_state["threshold"]) & ~no_text.to_numpy()
    result = pd.DataFrame({"Review": [t[:120] for t in texts],
                           "Chance of recommending": (1 - prob_not).round(3),
                           "Verdict": ["⚠️ Not recommended" if f else "✅ Recommended" for f in flagged]})
    result.loc[no_text, ["Chance of recommending", "Verdict"]] = [None, "❔ No usable text"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Reviews scored", f"{len(result):,}")
    c2.metric("Flagged for quality team", f"{flagged.sum():,}")
    c3.metric("Share flagged", f"{flagged.mean():.1%}")

    st.dataframe(result.sort_values("Chance of recommending"), width="stretch", hide_index=True)
    st.download_button("Download results (CSV)", result.to_csv(index=False).encode("utf-8"),
                       "review_predictions.csv", "text/csv", on_click="ignore")
