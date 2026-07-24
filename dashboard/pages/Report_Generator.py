"""
15_📝_Report_Generator.py  —  NuWa Report Generator
Generate and download Markdown or self-contained HTML experiment reports.
"""

from __future__ import annotations

import sys
from datetime import datetime, timezone
from pathlib import Path

# ── sys.path: ensure project root is importable ──────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

from dashboard.backend.experiment_store import discover_runs, load_run
from dashboard.backend.report_builder import generate_html_report, generate_markdown_report

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Report Generator",
    page_icon="📝",
    layout="wide",
)

# ── CSS injection ─────────────────────────────────────────────────────────────
_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS_PATH.exists():
    st.markdown(f"<style>{_CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

# ── Run selector ──────────────────────────────────────────────────────────────
runs = discover_runs()
if not runs:
    st.info("No experiment runs found. Run the pipeline first.")
    st.stop()

run_options = {r.display_name: r for r in runs}
selected_name = st.sidebar.selectbox("Experiment", list(run_options.keys()))
run_info = run_options[selected_name]
run_data = load_run(run_info.run_id)

if run_data is None:
    st.error("Failed to load run data.")
    st.stop()

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="nuwa-page-header">
      <p class="page-title">📝 Report Generator</p>
      <p class="page-subtitle">Compile and download a full experiment report in Markdown or self-contained HTML</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ═════════════════════════════════════════════════════════════════════════════
# 1. SECTION SELECTION
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("### 📋 Sections to Include")

col1, col2 = st.columns(2)
with col1:
    inc_config = st.checkbox("Configuration summary", value=True)
    inc_metrics = st.checkbox("Model evaluation metrics", value=True)
    inc_timeline = st.checkbox("Pipeline timeline", value=True)
with col2:
    inc_skp = st.checkbox("SKP analysis", value=True)
    inc_layers = st.checkbox("OFP layer statistics", value=True)
    inc_paper = st.checkbox("Paper comparison note", value=True)

# ── Format selection ──────────────────────────────────────────────────────────
st.markdown("### 📦 Output Format")
report_format = st.radio(
    "Format",
    options=["Markdown (.md)", "HTML (self-contained)"],
    horizontal=True,
    label_visibility="collapsed",
)
use_html = report_format.startswith("HTML")

# ── Build kwargs for report functions ────────────────────────────────────────
report_kwargs: dict = dict(
    include_config=inc_config,
    include_metrics=inc_metrics,
    include_timeline=inc_timeline,
    include_skp=inc_skp,
    include_layers=inc_layers,
    include_paper=inc_paper,
)

# ═════════════════════════════════════════════════════════════════════════════
# 2. GENERATE REPORT CONTENT (cached per run + options)
# ═════════════════════════════════════════════════════════════════════════════
@st.cache_data(show_spinner=False, ttl=120)
def _build_md(run_id: str, **kw: bool) -> str:
    rd = load_run(run_id)
    if rd is None:
        return "# Error\n\nRun data not found."
    return generate_markdown_report(rd, **kw)


@st.cache_data(show_spinner=False, ttl=120)
def _build_html(run_id: str, **kw: bool) -> str:
    rd = load_run(run_id)
    if rd is None:
        return "<h1>Error</h1><p>Run data not found.</p>"
    return generate_html_report(rd, **kw)


with st.spinner("Generating report…"):
    md_content = _build_md(run_info.run_id, **report_kwargs)
    html_content = _build_html(run_info.run_id, **report_kwargs) if use_html else None

# ═════════════════════════════════════════════════════════════════════════════
# 3. REPORT PREVIEW
# ═════════════════════════════════════════════════════════════════════════════
line_count = md_content.count("\n") + 1
word_count = len(md_content.split())

with st.expander("📄 Report Preview", expanded=True):
    col_meta1, col_meta2, col_meta3 = st.columns(3)
    col_meta1.metric("Lines", f"{line_count:,}")
    col_meta2.metric("Words", f"{word_count:,}")
    col_meta3.metric("Characters", f"{len(md_content):,}")

    if use_html and html_content:
        st.markdown("*HTML preview rendered below (Markdown source shown):*")

    st.markdown(md_content)

# ═════════════════════════════════════════════════════════════════════════════
# 4. DOWNLOAD SECTION
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("### ⬇️ Download")

generated_at = datetime.now(tz=timezone.utc).strftime("%Y%m%dT%H%M%SZ")
safe_exp = run_info.experiment.replace("/", "_").replace(" ", "_")
ts_short = run_info.timestamp[:15]

md_filename = f"{safe_exp}_{ts_short}_report.md"
html_filename = f"{safe_exp}_{ts_short}_report.html"

dl_col1, dl_col2 = st.columns(2)

with dl_col1:
    st.download_button(
        label="⬇️ Download Markdown (.md)",
        data=md_content.encode("utf-8"),
        file_name=md_filename,
        mime="text/markdown",
        use_container_width=True,
    )

with dl_col2:
    # Always generate html for download even if preview was markdown
    if html_content is None:
        html_content = _build_html(run_info.run_id, **report_kwargs)
    st.download_button(
        label="⬇️ Download HTML (self-contained)",
        data=html_content.encode("utf-8"),
        file_name=html_filename,
        mime="text/html",
        use_container_width=True,
    )

# ═════════════════════════════════════════════════════════════════════════════
# 5. REPORT METADATA
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("### 🔖 Report Metadata")

sections_included = []
if inc_config:
    sections_included.append("Configuration")
if inc_metrics:
    sections_included.append("Evaluation Metrics")
if inc_timeline:
    sections_included.append("Pipeline Timeline")
if inc_skp:
    sections_included.append("SKP Analysis")
if inc_layers:
    sections_included.append("Layer Statistics")
if inc_paper:
    sections_included.append("Paper Comparison Note")

meta_cols = st.columns(3)
meta_cols[0].metric("Generated At (UTC)", generated_at)
meta_cols[1].metric("Run ID", run_info.run_id.split("/")[-1])
meta_cols[2].metric("Sections Included", str(len(sections_included)))

st.caption(f"**Sections:** {' · '.join(sections_included) if sections_included else 'None selected'}")
st.caption(f"**Full Run ID:** `{run_info.run_id}`")
