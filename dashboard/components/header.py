"""Page header component with gradient title and breadcrumb."""

from __future__ import annotations

import streamlit as st


def render_header(
    title: str,
    subtitle: str = "",
    icon: str = "",
    *,
    badge: str = "",
    badge_color: str = "#58a6ff",
) -> None:
    """Render a branded page header.

    Args:
        title: Page title text.
        subtitle: Optional descriptive subtitle.
        icon: Optional emoji icon prepended to title.
        badge: Optional badge text (e.g., run name).
        badge_color: Badge accent color.
    """
    icon_html = f"{icon} " if icon else ""
    badge_html = (
        f'<span style="display:inline-block;padding:0.2rem 0.7rem;'
        f'border-radius:999px;font-size:0.72rem;font-weight:600;'
        f'text-transform:uppercase;letter-spacing:0.06em;'
        f'background:{badge_color}18;color:{badge_color};'
        f'border:1px solid {badge_color}40;margin-left:0.75rem;'
        f'vertical-align:middle;">{badge}</span>'
        if badge else ""
    )

    subtitle_html = (
        f'<p style="color:#8b949e;font-size:0.9rem;margin:0.35rem 0 0;">{subtitle}</p>'
        if subtitle else ""
    )

    html = f"""
    <div class="nuwa-page-header animate-in">
      <h1 class="page-title">{icon_html}{title}{badge_html}</h1>
      {subtitle_html}
    </div>
    """
    st.markdown(html, unsafe_allow_html=True)


def render_section_header(title: str, color: str = "#58a6ff") -> None:
    """Render a small section header within a page."""
    st.markdown(
        f'<h3 style="color:{color};font-size:1rem;font-weight:600;'
        f'text-transform:uppercase;letter-spacing:0.06em;margin:1.5rem 0 0.75rem;">'
        f'{title}</h3>',
        unsafe_allow_html=True,
    )
