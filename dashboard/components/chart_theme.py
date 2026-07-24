"""Plotly dark theme and layout helpers for the NuWa dashboard."""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio

from dashboard.utils.colors import (
    PLOTLY_BG, PLOTLY_PAPER_BG, PLOTLY_GRID_COLOR,
    PLOTLY_FONT_COLOR, PLOTLY_TITLE_COLOR,
)


# ── Default layout dict reused everywhere ────────────────────────────
DARK_LAYOUT = dict(
    paper_bgcolor=PLOTLY_PAPER_BG,
    plot_bgcolor=PLOTLY_BG,
    font=dict(family="Inter, Segoe UI, sans-serif", color=PLOTLY_FONT_COLOR, size=12),
    title_font=dict(color=PLOTLY_TITLE_COLOR, size=15, family="Inter, Segoe UI, sans-serif"),
    xaxis=dict(
        gridcolor=PLOTLY_GRID_COLOR,
        linecolor="#30363d",
        tickcolor="#6e7681",
        zerolinecolor="#21262d",
    ),
    yaxis=dict(
        gridcolor=PLOTLY_GRID_COLOR,
        linecolor="#30363d",
        tickcolor="#6e7681",
        zerolinecolor="#21262d",
    ),
    legend=dict(
        bgcolor="rgba(22,27,34,0.9)",
        bordercolor="#30363d",
        borderwidth=1,
        font=dict(color="#8b949e", size=11),
    ),
    margin=dict(l=48, r=24, t=48, b=40),
    hoverlabel=dict(
        bgcolor="#161b22",
        bordercolor="#30363d",
        font=dict(color="#e6edf3", size=12),
    ),
)


def apply_dark_theme(fig: go.Figure, *, title: str = "", height: int = 380) -> go.Figure:
    """Apply the NuWa dark theme to any Plotly figure.

    Args:
        fig: The Plotly figure to theme.
        title: Optional title to set.
        height: Figure height in pixels.

    Returns:
        The same figure with layout applied (mutates in place, also returns for chaining).
    """
    updates = dict(DARK_LAYOUT)
    if title:
        updates["title"] = dict(text=title, font=dict(color=PLOTLY_TITLE_COLOR, size=15))
    updates["height"] = height
    fig.update_layout(**updates)
    return fig


def make_line_fig(
    x: list,
    y: list,
    name: str = "",
    color: str = "#58a6ff",
    title: str = "",
    x_label: str = "",
    y_label: str = "",
    height: int = 350,
    fill: bool = False,
) -> go.Figure:
    """Convenience: create a single-line dark-themed Plotly figure."""
    trace = go.Scatter(
        x=x,
        y=y,
        name=name,
        line=dict(color=color, width=2.5),
        fill="tozeroy" if fill else None,
        fillcolor=color.rstrip(")") + ", 0.08)" if fill and color.startswith("rgb") else f"{color}15" if fill else None,
        mode="lines",
        hovertemplate=f"{y_label}: %{{y:.4f}}<extra>{name}</extra>",
    )
    fig = go.Figure(trace)
    apply_dark_theme(fig, title=title, height=height)
    if x_label:
        fig.update_xaxes(title_text=x_label, title_font=dict(color="#8b949e", size=12))
    if y_label:
        fig.update_yaxes(title_text=y_label, title_font=dict(color="#8b949e", size=12))
    return fig


def make_bar_fig(
    x: list,
    y: list,
    name: str = "",
    color: str = "#58a6ff",
    title: str = "",
    x_label: str = "",
    y_label: str = "",
    height: int = 350,
    orientation: str = "v",
) -> go.Figure:
    """Convenience: create a single-group bar chart with dark theme."""
    if orientation == "h":
        trace = go.Bar(
            x=y, y=x,
            name=name,
            marker_color=color,
            orientation="h",
        )
    else:
        trace = go.Bar(
            x=x, y=y,
            name=name,
            marker_color=color,
        )
    fig = go.Figure(trace)
    apply_dark_theme(fig, title=title, height=height)
    if x_label:
        fig.update_xaxes(title_text=x_label, title_font=dict(color="#8b949e", size=12))
    if y_label:
        fig.update_yaxes(title_text=y_label, title_font=dict(color="#8b949e", size=12))
    return fig
