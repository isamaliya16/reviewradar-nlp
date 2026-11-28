"""Page 3: explore the training dataset."""
import streamlit as st

from src.config import BAD, GOOD, NEUTRAL
from src.data import load_data
from src.ui import hero


def render():
    hero("Data Insights", "What 22,000+ real customer reviews tell us.", "📊",
         pills=("22,628 reviews", "6 departments", "Ratings 1–5"))
    df = load_data()

    departments = sorted(df["Department Name"].unique())
    chosen = st.multiselect("Departments", departments, default=departments)
    view = df[df["Department Name"].isin(chosen)]
    if view.empty:
        st.warning("Select at least one department.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reviews", f"{len(view):,}")
    c2.metric("Recommended", f"{view['Recommended IND'].mean():.1%}")
    c3.metric("Average rating", f"{view['Rating'].mean():.2f} ⭐")
    c4.metric("Average age", f"{view['Age'].mean():.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Not-recommended rate by department")
        rate = (1 - view.groupby("Department Name")["Recommended IND"].mean()) * 100
        st.bar_chart(rate.sort_values(ascending=False).round(1), color=BAD)
    with right:
        st.subheader("Ratings and recommendation")
        counts = view.groupby(["Rating", "Verdict"]).size().unstack(fill_value=0)
        st.bar_chart(counts, color=[BAD, GOOD], stack=True)

    st.subheader("Most reviewed clothing types")
    st.bar_chart(view["Class Name"].value_counts().head(10), color=NEUTRAL, horizontal=True)

    with st.expander("Browse the reviews"):
        shown = view[["Department Name", "Class Name", "Rating", "Title", "Review Text", "Verdict"]]
        st.dataframe(shown.head(500), width="stretch", hide_index=True)
