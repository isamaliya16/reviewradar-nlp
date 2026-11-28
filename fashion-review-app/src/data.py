"""Dataset loading for the Insights page."""
import pandas as pd
import streamlit as st

from src.config import DATA_FILE


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_FILE)
    df = df.dropna(subset=["Review Text", "Department Name"]).copy()
    df["Verdict"] = df["Recommended IND"].map({1: "Recommended", 0: "Not recommended"})
    return df
