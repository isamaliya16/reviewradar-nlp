"""Small HTML/CSS helpers so pages stay short."""
from html import escape

import streamlit as st

from src.config import CSS_FILE


def load_css():
    st.markdown(f"<style>{CSS_FILE.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def hero(title, subtitle, emoji="🛍️", pills=()):
    pill_html = "".join(f'<span class="pill">{escape(p)}</span>' for p in pills)
    st.markdown(
        '<div class="hero"><span class="orb o1"></span><span class="orb o2"></span>'
        f'<span class="orb o3"></span><span class="float">{emoji}</span>'
        f'<h1>{title}</h1><p>{subtitle}</p><div class="pills">{pill_html}</div></div>',
        unsafe_allow_html=True,
    )


def steps(items):
    """Feature cards: items = [(emoji, title, text), ...]."""
    html = "".join(f'<div class="step"><span>{e}</span><b>{t}</b><br>{d}</div>' for e, t, d in items)
    st.markdown(f'<div class="steps">{html}</div>', unsafe_allow_html=True)


def result_card(prob_rec, flagged):
    kind = "bad" if flagged else "good"
    title = "Customer would NOT recommend ⚠️" if flagged else "Customer would recommend ✅"
    note = "Send to quality team" if flagged else "Looks like a happy customer"
    st.markdown(
        f'<div class="result {kind}"><div class="result-title">{title}</div>'
        f'<div class="result-note">{note}</div>'
        f'<div class="bar"><div class="fill" style="width:{prob_rec * 100:.1f}%"></div></div>'
        f'<div class="result-prob">{prob_rec:.1%} chance of recommending</div></div>',
        unsafe_allow_html=True,
    )


def chips(items):
    html = "".join(f'<span class="chip" style="animation-delay:{i * 0.07}s">{escape(x)}</span>'
                   for i, x in enumerate(items))
    st.markdown(f'<div class="chips">{html}</div>', unsafe_allow_html=True)
