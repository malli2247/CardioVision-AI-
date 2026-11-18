"""Accessible, responsive dark healthcare CSS theme for CardioVision AI."""

from __future__ import annotations

import streamlit as st

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: linear-gradient(160deg, #070b1f 0%, #0f172a 55%, #0b132b 100%);
    color: #f1f5f9;
}

/* Keep Streamlit header visible so mobile/collapsed sidebar toggle works */
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

section[data-testid="stSidebar"] {
    background: #0a1026;
    border-right: 1px solid rgba(148, 163, 184, 0.16);
}

.hero-card {
    background: linear-gradient(135deg, rgba(30, 41, 59, 0.85), rgba(15, 23, 42, 0.92));
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 18px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 12px 32px rgba(2, 6, 23, 0.45);
}

.hero-title {
    font-size: clamp(1.8rem, 3.2vw, 2.75rem);
    font-weight: 800;
    margin: 0;
    background: linear-gradient(90deg, #f43f5e, #fb923c, #38bdf8);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

.hero-subtitle {
    color: #cbd5e1;
    font-size: clamp(0.95rem, 1.4vw, 1.1rem);
    margin-top: 0.4rem;
    margin-bottom: 0;
}

.glass-panel {
    background: rgba(15, 23, 42, 0.72);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 16px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1rem;
}

.disclaimer-banner {
    background: rgba(245, 158, 11, 0.12);
    border-left: 4px solid #f59e0b;
    border-radius: 10px;
    padding: 0.85rem 1.1rem;
    color: #fef3c7;
    font-size: 0.9rem;
    margin: 0.75rem 0 1.25rem 0;
}

.risk-badge-high {
    background: rgba(244, 63, 94, 0.16);
    border: 1px solid rgba(244, 63, 94, 0.55);
    border-radius: 14px;
    padding: 1.1rem 1.35rem;
    color: #ffe4e6;
}

.risk-badge-moderate {
    background: rgba(245, 158, 11, 0.16);
    border: 1px solid rgba(245, 158, 11, 0.55);
    border-radius: 14px;
    padding: 1.1rem 1.35rem;
    color: #fef3c7;
}

.risk-badge-low {
    background: rgba(16, 185, 129, 0.16);
    border: 1px solid rgba(16, 185, 129, 0.55);
    border-radius: 14px;
    padding: 1.1rem 1.35rem;
    color: #d1fae5;
}

[data-testid="stMetric"] {
    background: rgba(30, 41, 59, 0.62);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 14px;
    padding: 0.9rem 1.1rem;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
    font-weight: 600 !important;
}

[data-testid="stMetricValue"] {
    color: #f8fafc !important;
}

.stButton > button[kind="primary"],
.stFormSubmitButton > button {
    border-radius: 12px;
    font-weight: 700;
    padding: 0.65rem 1.25rem;
    background: linear-gradient(90deg, #e11d48, #f97316);
    border: none;
    color: #ffffff;
    box-shadow: 0 8px 24px rgba(225, 29, 72, 0.35);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

.stButton > button[kind="primary"]:hover,
.stFormSubmitButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 12px 28px rgba(225, 29, 72, 0.45);
}

@media (max-width: 768px) {
    .hero-card { padding: 1.1rem 1.2rem; }
    .glass-panel { padding: 1rem; }
}
</style>
"""


def inject_theme() -> None:
    """Apply the CardioVision AI dark healthcare CSS theme."""
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
