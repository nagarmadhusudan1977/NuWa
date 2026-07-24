"""Experiment / run picker sidebar widget."""

from __future__ import annotations

from typing import Any

import streamlit as st


def render_run_selector(
    runs: list[dict[str, Any]],
    *,
    key: str = "run_selector",
    label: str = "Experiment",
) -> dict[str, Any] | None:
    """Render a run selector in the sidebar.

    Args:
        runs: List of run info dicts with keys: run_id, experiment, timestamp,
              top1, compression, status.
        key: Streamlit widget key.
        label: Sidebar section label.

    Returns:
        The selected run dict, or None if no runs.
    """
    if not runs:
        st.sidebar.warning("No experiment runs found.")
        return None

    st.sidebar.markdown(f"**{label}**")

    # Build display strings
    options = []
    for r in runs:
        ts = r.get("timestamp", "")[:15].replace("T", " ").replace("Z", "")
        top1_str = f"{r['top1']*100:.1f}%" if r.get("top1") else "—"
        options.append(f"{r['experiment']}  ·  {ts}  ·  {top1_str}")

    idx = st.sidebar.selectbox(
        "",
        range(len(options)),
        format_func=lambda i: options[i],
        key=key,
        label_visibility="collapsed",
    )

    selected = runs[idx]

    # Show mini badge
    status = selected.get("status", "complete")
    color_map = {
        "complete": "#3fb950", "failed": "#f85149",
        "running": "#58a6ff", "pending": "#6e7681",
    }
    color = color_map.get(status, "#6e7681")
    st.sidebar.markdown(
        f'<span style="color:{color};font-size:0.8rem;">● {status.upper()}</span>',
        unsafe_allow_html=True,
    )

    return selected


def render_multi_run_selector(
    runs: list[dict[str, Any]],
    *,
    key: str = "multi_run_selector",
    label: str = "Select Experiments",
    max_selections: int | None = None,
) -> list[dict[str, Any]]:
    """Render a multi-run selector for comparison pages."""
    if not runs:
        st.warning("No experiment runs found.")
        return []

    options = []
    for r in runs:
        ts = r.get("timestamp", "")[:15].replace("T", " ").replace("Z", "")
        top1_str = f"{r['top1']*100:.1f}%" if r.get("top1") else "—"
        options.append(f"{r['experiment']} · {ts} · {top1_str}")

    selected_indices = st.multiselect(
        label,
        range(len(options)),
        format_func=lambda i: options[i],
        key=key,
        max_selections=max_selections,
        default=[0] if runs else [],
    )

    return [runs[i] for i in selected_indices]
