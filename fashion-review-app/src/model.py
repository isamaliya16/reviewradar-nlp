"""Load the saved pipeline and make predictions."""
import joblib
import pandas as pd
import streamlit as st

from src.config import MODEL_FILE


@st.cache_resource
def load_model():
    return joblib.load(MODEL_FILE)


def prob_not_recommend(model, cleaned_texts):
    """Probability of class 0 (= not recommended) for a list of cleaned texts."""
    return model.predict_proba(list(cleaned_texts))[:, 0]


def explain(model, cleaned_text, top=6):
    """Words that pushed the prediction, as a small DataFrame for a bar chart."""
    vec, clf = model.named_steps["vec"], model.named_steps["clf"]
    row = vec.transform([cleaned_text])
    names = vec.get_feature_names_out()
    scores = pd.Series({names[i]: clf.coef_[0][i] * row[0, i] for i in row.nonzero()[1]})
    if scores.empty:
        return scores.to_frame("score")
    scores = scores.sort_values()
    picked = pd.concat([scores.head(top), scores.tail(top)])
    picked = picked[~picked.index.duplicated()]
    return pd.DataFrame({
        "Pushes to recommend": picked.clip(lower=0),
        "Pushes to NOT recommend": (-picked).clip(lower=0),
    })
