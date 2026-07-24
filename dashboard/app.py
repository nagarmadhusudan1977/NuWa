"""NuWa Research Platform — Streamlit application entry point.

Run with:
    streamlit run dashboard/app.py

This file sets up the global page config, injects CSS, and renders the
sidebar navigation. Individual pages live in dashboard/pages/.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable (for nuwa.* modules)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

# ── Page configuration (must be first Streamlit call) ──────────────────
st.set_page_config(
    page_title="Class Specific ViT Pruning",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": "**Class Specific ViT Pruning** — Research Platform Dashboard",
    },
)

# ── Inject global CSS ──────────────────────────────────────────────────
_CSS_PATH = Path(__file__).parent / "assets" / "style.css"
if _CSS_PATH.exists():
    with _CSS_PATH.open("r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ── Also inject Google Fonts ────────────────────────────────────────────
st.markdown(
    """<link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">""",
    unsafe_allow_html=True,
)

# ── Sidebar branding ────────────────────────────────────────────────────
with st.sidebar:
    st.markdown(
        """
        <div class="nuwa-sidebar-logo">
          <div class="logo-text">🧠</div>
          <div class="logo-sub">ViT Pruning Research Platform</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ── Home page content (shown when no page is selected) ─────────────────
st.markdown(
    """
    <div class="nuwa-hero animate-in">
      <h1>Class Specific ViT Pruning</h1>
      <p>Production-quality research platform for class-specific ViT pruning.<br>
         Navigate using the sidebar to explore experiments, run analyses, and generate reports.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Quick nav cards
nav_items = [
    ("🏠", "Home", "pages/Home.py"),
    ("📁", "Dataset Explorer", "pages/Dataset_Explorer.py"),
    ("🔬", "Experiment Builder", "pages/Experiment_Builder.py"),
    ("📡", "Live Monitor", "pages/Live_Monitor.py"),
    ("🚀", "Research Workflow", "pages/Research_Workflow.py"),
]

cols = st.columns(len(nav_items))
for col, (icon, label, target) in zip(cols, nav_items):
    with col:
        st.page_link(target, label=label, icon=icon)

st.markdown("<br>", unsafe_allow_html=True)

# Show quick system status
try:
    from dashboard.backend.system_info import get_system_info
    info = get_system_info()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        gpu_name = info.get("gpus", [{}])[0].get("name", "No GPU") if info.get("gpus") else "CPU Mode"
        st.metric("GPU", gpu_name)
    with c2:
        cuda = info.get("cuda_version") or "N/A"
        st.metric("CUDA", cuda)
    with c3:
        ram = info.get("ram_total_gb", 0)
        st.metric("RAM", f"{ram:.1f} GB")
    with c4:
        torch_v = info.get("pytorch_version", "—")
        st.metric("PyTorch", torch_v)
except Exception:
    pass
