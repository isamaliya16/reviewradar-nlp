"""Page 1: predict one review."""
import streamlit as st

from src.config import BAD, GOOD
from src.model import explain, load_model, prob_not_recommend
from src.nlp import clean_text, count_caps, get_phrases
from src.ui import chips, hero, result_card, steps


def render():
    hero("Fashion Review Predictor",
         "Paste a customer review and see if the customer would recommend the product.",
         pills=("TF-IDF + Logistic Regression", "89% accuracy", "0.948 ROC-AUC"))
    model = load_model()

    with st.container(border=True):
        title = st.text_input("Review title", key="title", placeholder="e.g. Perfect fit")
        review = st.text_area("Review text", key="review", height=140,
                              placeholder="Write or paste the review here...")
        clicked = st.button("Analyse ✨", type="primary")
    if clicked:
        st.session_state["analysed"] = True

    if not st.session_state.get("analysed"):
        steps([("✍️", "1 · Write", "Type or paste any customer review."),
               ("🔍", "2 · Analyse", "The model reads the words, including negations like “not”."),
               ("🚦", "3 · Act", "Unhappy customers are flagged for the quality team.")])
        return
    if not review.strip():
        if clicked:
            st.warning("Please enter a review")
        return

    full_text = f"{title} {review}"
    cleaned = clean_text(full_text)
    if not cleaned:
        st.warning("No useful words found. Please write a longer review.")
        return

    prob_rec = 1 - prob_not_recommend(model, [cleaned])[0]
    flagged = (1 - prob_rec) > st.session_state["threshold"]
    result_card(prob_rec, flagged)

    st.subheader("Review statistics")
    c1, c2, c3 = st.columns(3)
    c1.metric("Words", len(full_text.split()))
    c2.metric("Exclamation marks", full_text.count("!"))
    c3.metric("ALL-CAPS words", count_caps(full_text))

    left, right = st.columns(2)
    with left:
        st.subheader("Why this prediction?")
        scores = explain(model, cleaned)
        if scores.empty:
            st.info("None of the words are known to the model.")
        else:
            st.bar_chart(scores, horizontal=True, stack=True,
                         color=[GOOD, BAD], height=300)
    with right:
        st.subheader("Adjective + noun phrases")
        phrases = get_phrases(full_text)
        chips(phrases) if phrases else st.write("No phrases found")
