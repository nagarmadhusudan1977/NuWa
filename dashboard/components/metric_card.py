"""Reusable metric card components rendered as HTML via st.markdown."""

from __future__ import annotations

import streamlit as st


def render_metric_card(
    label: str,
    value: str,
    delta: str | None = None,
    delta_positive: bool | None = None,
    icon: str = "",
    unit: str = "",
    color: str = "#58a6ff",
) -> None:
    """Render a glassmorphism metric card.

    Args:
        label: Card label (e.g., "Top-1 Accuracy").
        value: Primary value string (already formatted).
        delta: Optional delta string (e.g., "-2.1 pp").
        delta_positive: True=green, False=red, None=neutral.
        icon: Optional emoji icon.
        unit: Optional unit suffix appended to value.
        color: Accent color for the top border.
    """
    if delta is not None:
        if delta_positive is True:
            delta_class = "positive"
            delta_arrow = "↑"
        elif delta_positive is False:
            delta_class = "negative"
            delta_arrow = "↓"
        else:
            delta_class = "neutral"
            delta_arrow = "→"
        delta_html = f'<div class="metric-delta {delta_class}">{delta_arrow} {delta}</div>'
    else:
        delta_html = ""

    icon_html = f'<span class="metric-icon">{icon}</span>' if icon else ""
    unit_html = f'<span style="font-size:1rem;color:#8b949e;margin-left:4px;">{unit}</span>' if unit else ""

    html = f"""
    <div class="nuwa-metric-card" style="border-top: 2px solid {color}20; border-top-color: {color}40;">
      {icon_html}
      <div class="metric-label">{label}</div>
      <div class="metric-value">{value}{unit_html}</div>
      {delta_html}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_mini_card(label: str, value: str, color: str = "#58a6ff") -> None:
    """Render a compact inline metric pill."""
    html = f"""
    <div style="display:inline-flex;align-items:center;gap:0.5rem;
                padding:0.4rem 0.9rem;border-radius:999px;
                background:rgba(28,33,40,0.8);border:1px solid #30363d;
                margin:0.2rem;">
      <span style="color:{color};font-size:0.78rem;font-weight:600;text-transform:uppercase;
                   letter-spacing:0.06em;">{label}</span>
      <span style="color:#e6edf3;font-weight:700;font-size:0.9rem;">{value}</span>
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)
