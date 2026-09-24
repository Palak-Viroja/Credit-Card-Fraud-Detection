"""Reusable UI components shared by the Streamlit pages.

These helpers keep the page code short and the layout consistent (same
header, same card style, same status panel everywhere). All markup is flat
HTML styled by ``src/styles.py`` — no images, no animation libraries.
"""

from __future__ import annotations

from html import escape
from typing import Any, Dict, List, Optional

import streamlit as st

RISK_CLASSES = {"Low": "rd-low", "Medium": "rd-medium", "High": "rd-high"}


def render_header(title: str, subtitle: Optional[str] = None) -> None:
    """Page title block used at the top of every page."""
    subtitle_html = (
        f'<div class="ph-subtitle">{escape(str(subtitle))}</div>'
        if subtitle else ""
    )
    st.markdown(
        f'<div class="page-header"><div class="ph-title">{escape(str(title))}'
        f"</div>{subtitle_html}</div>",
        unsafe_allow_html=True,
    )


def render_section_title(text: str) -> None:
    """Section heading with a light separator line."""
    st.markdown(
        f'<div class="section-title">{escape(str(text))}</div>',
        unsafe_allow_html=True,
    )


def metric_cards(cards: List[Dict[str, Any]]) -> None:
    """Render a row of equal-width metric cards.

    Each card is a dict with ``title``, ``value`` and an optional
    ``description``. Values are passed in already formatted by the caller so
    that nothing is invented here.
    """
    columns = st.columns(len(cards))
    for column, card in zip(columns, cards):
        with column:
            _metric_card(card.get("title", ""), card.get("value", "—"),
                         card.get("description", ""))


def _metric_card(title: str, value: str, description: str) -> None:
    # Values may originate from artifacts, so escape before embedding in HTML.
    st.markdown(
        f'<div class="metric-card"><div class="mc-title">{escape(str(title))}'
        f'</div><div class="mc-value">{escape(str(value))}</div>'
        f'<div class="mc-desc">{escape(str(description))}</div></div>',
        unsafe_allow_html=True,
    )


def risk_level(probability: float, threshold: float) -> str:
    """Map the model score to a simple band relative to the threshold."""
    if probability >= threshold:
        return "High"
    if probability >= threshold / 2.0:
        return "Medium"
    return "Low"


def render_prediction_result(result: Dict[str, Any]) -> None:
    """Status panel + score details for a single scored transaction.

    ``result`` is the dict returned by ``src.predict.predict_transaction``:
    the score shown is the real model output, never a derived guess.
    """
    probability = float(result["fraud_probability"])
    is_fraud = int(result["prediction"]) == 1
    threshold = float(result["threshold"])
    level = risk_level(probability, threshold)

    panel_class = "rp-fraud" if is_fraud else "rp-legit"
    status_text = "POTENTIAL FRAUD" if is_fraud else "LEGITIMATE TRANSACTION"
    fill_class = "prob-fraud" if is_fraud else ""

    st.markdown(
        f'<div class="result-panel {panel_class}">'
        f'<div class="rp-label">Transaction Status</div>'
        f'<div class="rp-status">{status_text}</div></div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="result-details">'
        f'<div class="rd-row"><span class="rd-key">Model Score</span>'
        f'<span class="rd-val">{probability:.4f}</span></div>'
        f'<div class="rd-row"><span class="rd-key">Risk Level</span>'
        f'<span class="rd-val {RISK_CLASSES[level]}">{level}</span></div>'
        f'<div class="rd-row"><span class="rd-key">Decision Threshold</span>'
        f'<span class="rd-val">{threshold:.2f}</span></div>'
        f'<div class="rd-row"><span class="rd-key">Model</span>'
        f'<span class="rd-val">{escape(str(result.get("model", "—")))}</span>'
        f'</div>'
        f"</div>",
        unsafe_allow_html=True,
    )
    st.markdown(
        f'<div class="prob-bar"><div class="prob-fill {fill_class}" '
        f'style="width:{min(max(probability, 0.0), 1.0) * 100:.1f}%">'
        f"</div></div>"
        f'<div class="prob-caption">Fraud probability {probability:.2%} '
        f"(threshold {threshold:.2f})</div>",
        unsafe_allow_html=True,
    )


def render_idle_result(
    message: str = "Enter transaction details and click Predict.",
) -> None:
    """Placeholder shown in the result column before any prediction is made."""
    st.markdown(
        f'<div class="result-panel rp-idle">'
        f'<div class="rp-label">Prediction Result</div>'
        f'<div class="rp-status">{escape(str(message))}</div></div>',
        unsafe_allow_html=True,
    )


def render_status_row(ok: bool, label: str, value: str) -> None:
    """One coloured status line for the sidebar."""
    dot_class = "dot-ok" if ok else "dot-bad"
    st.markdown(
        f'<div class="ss-row"><span class="dot {dot_class}"></span>'
        f'<span>{escape(str(label))}: '
        f'<b>{escape(str(value))}</b></span></div>',
        unsafe_allow_html=True,
    )


def render_footer() -> None:
    """Plain project footer shown at the bottom of every page."""
    st.markdown(
        '<div class="app-footer">Credit Card Fraud Detection '
        "&middot; Machine Learning Project</div>",
        unsafe_allow_html=True,
    )


def metric_note(text: str) -> None:
    """Small subdued note under a metrics block."""
    st.markdown(
        f'<div class="prob-caption">{escape(str(text))}</div>',
        unsafe_allow_html=True,
    )
