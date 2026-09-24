"""Visual styling for the Streamlit UI.

A single restrained palette is defined once here and reused by both the
CSS (``inject_css``) and the matplotlib charts (``src/charts.py``). The
design goal is a plain, professional internal-tool look: flat white cards,
thin borders, no gradients, no glow effects.
"""

from __future__ import annotations

import streamlit as st

# Flat UI palette. These hex values are repeated inside _CSS below; keep the
# two definitions in sync.
PRIMARY = "#1F4E78"
SECONDARY = "#2F75B5"
SUCCESS = "#2E7D32"
WARNING = "#ED6C02"
DANGER = "#C62828"
BACKGROUND = "#F5F7FA"
CARD = "#FFFFFF"
TEXT = "#1F2937"
TEXT_SECONDARY = "#6B7280"
BORDER = "#D9DEE7"

_CSS = """
<style>
/* ---------- Base ---------- */
html, body, [class*="css"] {
    font-family: "Inter", "Segoe UI", "Arial", system-ui, sans-serif;
}
.stApp {
    background-color: #F5F7FA;
    color: #1F2937;
}
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1200px;
}
h1, h2, h3 {
    color: #1F2937;
    font-weight: 600;
}
header[data-testid="stHeader"] {
    background: transparent;
}
footer {
    visibility: hidden;
}

/* ---------- Sidebar ---------- */
section[data-testid="stSidebar"] {
    background-color: #FFFFFF;
    border-right: 1px solid #D9DEE7;
}
section[data-testid="stSidebar"] .block-container {
    padding-top: 1.5rem;
}
.sidebar-brand {
    padding: 0.25rem 0 0.75rem 0;
    border-bottom: 1px solid #D9DEE7;
    margin-bottom: 0.75rem;
}
.sidebar-brand .sb-title {
    font-size: 17px;
    font-weight: 600;
    color: #1F4E78;
    line-height: 1.3;
}
.sidebar-brand .sb-sub {
    font-size: 12.5px;
    color: #6B7280;
    margin-top: 2px;
}
.sidebar-status {
    border-top: 1px solid #D9DEE7;
    margin-top: 1rem;
    padding-top: 0.75rem;
    font-size: 13px;
    color: #6B7280;
}
.ss-row {
    display: flex;
    align-items: center;
    gap: 7px;
    margin: 4px 0;
    font-size: 13px;
    color: #1F2937;
}
.dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
    flex-shrink: 0;
}
.dot-ok { background-color: #2E7D32; }
.dot-bad { background-color: #C62828; }
.dot-warn { background-color: #ED6C02; }

/* ---------- Page header ---------- */
.page-header {
    margin-bottom: 1.25rem;
}
.page-header .ph-title {
    font-size: 26px;
    font-weight: 650;
    color: #1F2937;
    line-height: 1.2;
}
.page-header .ph-subtitle {
    font-size: 14.5px;
    color: #6B7280;
    margin-top: 3px;
}

/* ---------- Section titles ---------- */
.section-title {
    font-size: 18px;
    font-weight: 600;
    color: #1F2937;
    margin: 1.4rem 0 0.6rem 0;
    padding-bottom: 0.3rem;
    border-bottom: 1px solid #D9DEE7;
}

/* ---------- Metric cards ---------- */
.metric-card {
    background-color: #FFFFFF;
    border: 1px solid #D9DEE7;
    border-radius: 6px;
    padding: 14px 16px 12px 16px;
    height: 100%;
}
.metric-card .mc-title {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #6B7280;
}
.metric-card .mc-value {
    font-size: 26px;
    font-weight: 600;
    color: #1F2937;
    line-height: 1.25;
    margin-top: 4px;
}
.metric-card .mc-desc {
    font-size: 12.5px;
    color: #6B7280;
    margin-top: 2px;
}

/* ---------- Prediction result ---------- */
.result-panel {
    background-color: #FFFFFF;
    border: 1px solid #D9DEE7;
    border-left: 4px solid #6B7280;
    border-radius: 6px;
    padding: 14px 16px;
    margin-bottom: 0.75rem;
}
.result-panel.rp-legit { border-left-color: #2E7D32; }
.result-panel.rp-fraud { border-left-color: #C62828; }
.result-panel .rp-label {
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    color: #6B7280;
}
.result-panel .rp-status {
    font-size: 22px;
    font-weight: 650;
    margin-top: 2px;
}
.result-panel.rp-legit .rp-status { color: #2E7D32; }
.result-panel.rp-fraud .rp-status { color: #C62828; }
.result-panel.rp-idle .rp-status {
    color: #6B7280;
    font-size: 15px;
    font-weight: 500;
}

.result-details {
    background-color: #FFFFFF;
    border: 1px solid #D9DEE7;
    border-radius: 6px;
    padding: 6px 16px;
    margin-bottom: 0.75rem;
}
.result-details .rd-row {
    display: flex;
    justify-content: space-between;
    padding: 8px 0;
    font-size: 14px;
    border-bottom: 1px solid #EEF1F5;
}
.result-details .rd-row:last-child { border-bottom: none; }
.result-details .rd-key { color: #6B7280; }
.result-details .rd-val { color: #1F2937; font-weight: 600; }
.rd-low { color: #2E7D32 !important; }
.rd-medium { color: #ED6C02 !important; }
.rd-high { color: #C62828 !important; }

/* Score bar: flat track, flat fill, no gradients. */
.prob-bar {
    background-color: #E8ECF2;
    border: 1px solid #D9DEE7;
    border-radius: 4px;
    height: 10px;
    width: 100%;
    overflow: hidden;
}
.prob-fill {
    background-color: #2F75B5;
    height: 100%;
}
.prob-fill.prob-fraud { background-color: #C62828; }
.prob-caption {
    font-size: 12.5px;
    color: #6B7280;
    margin-top: 4px;
}

/* ---------- Buttons ---------- */
.stButton > button, .stDownloadButton > button {
    border-radius: 6px;
    font-weight: 500;
}
.stButton > button[kind="primary"] {
    background-color: #1F4E78;
    border-color: #1F4E78;
}
.stButton > button[kind="primary"]:hover {
    background-color: #2F75B5;
    border-color: #2F75B5;
}

/* ---------- Footer ---------- */
.app-footer {
    border-top: 1px solid #D9DEE7;
    margin-top: 2.5rem;
    padding-top: 0.75rem;
    font-size: 12.5px;
    color: #6B7280;
}

/* ---------- Embedded blocks ---------- */
div[data-testid="stExpander"] {
    background-color: #FFFFFF;
    border: 1px solid #D9DEE7;
    border-radius: 6px;
}
</style>
"""

def inject_css() -> None:
    """Inject the application stylesheet into the current page."""
    st.markdown(_CSS, unsafe_allow_html=True)
