"""NuWa Research Platform — Home Page.

Displays:
  - Hero banner
  - System hardware panel (GPU / CPU / RAM / CUDA)
  - Experiment overview metric cards
  - Recent experiments table
  - Quick launch navigation buttons
  - Dataset statistics (if imagenet fixture present)
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── Ensure project root is on sys.path ─────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

# ── Page config (MUST be first Streamlit call) ──────────────────────────
st.set_page_config(
    page_title="Home",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject CSS ──────────────────────────────────────────────────────────
_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS_PATH.exists():
    with _CSS_PATH.open("r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ── Google Fonts ────────────────────────────────────────────────────────
st.markdown(
    """<link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">""",
    unsafe_allow_html=True,
)

# ── Backend / component imports ─────────────────────────────────────────
from dashboard.backend.system_info import get_system_info
from dashboard.backend.experiment_store import discover_runs, get_best_run, get_summary_stats
from dashboard.backend.dataset_scanner import scan_dataset
from dashboard.components.metric_card import render_metric_card
from dashboard.components.header import render_header
from dashboard.backend.paths import load_settings


# ═══════════════════════════════════════════════════════════════════════
# HERO SECTION
# ═══════════════════════════════════════════════════════════════════════
st.markdown(
    """
    <div class="nuwa-hero animate-in">
      <h1>Class-Specific ViT Pruning Dashboard</h1>
      <p>Telemetry, evaluation, and optimization workspace for structured ViT backbones.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ═══════════════════════════════════════════════════════════════════════
# SYSTEM INFO PANEL
# ═══════════════════════════════════════════════════════════════════════
render_header("System Overview", subtitle="Live hardware & runtime information")

try:
    sinfo = get_system_info()
except Exception as exc:
    sinfo = {}
    st.warning(f"Could not retrieve system information: {exc}")

col_gpu, col_cpu, col_ram, col_cuda = st.columns(4)

with col_gpu:
    gpus = sinfo.get("gpus", [])
    if gpus:
        g = gpus[0]
        gpu_name = g.get("name", "Unknown")
        gpu_vram = g.get("total_memory_gb", 0)
        gpu_cc   = g.get("compute_capability", "—")
        st.markdown(
            f"""
            <div class="nuwa-metric-card" style="border-top-color:#58a6ff40;">
              <div class="metric-label">GPU</div>
              <div class="metric-value" style="font-size:1.1rem;">{gpu_name}</div>
              <div style="margin-top:0.6rem;font-size:0.8rem;color:#8b949e;">
                <span style="color:#3fb950;">●</span> VRAM&nbsp;&nbsp;{gpu_vram:.1f} GB<br>
                <span style="color:#58a6ff;">●</span> Compute&nbsp;{gpu_cc}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            """
            <div class="nuwa-metric-card" style="border-top-color:#f8514940;">
              <div class="metric-label">GPU</div>
              <div class="metric-value" style="font-size:1.1rem;">CPU Mode</div>
              <div style="margin-top:0.6rem;font-size:0.8rem;color:#f85149;">CUDA unavailable</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

with col_cpu:
    processor = sinfo.get("processor", "Unknown")
    logical   = sinfo.get("cpu_count_logical", "—")
    physical  = sinfo.get("cpu_count_physical", "—")
    cpu_pct   = sinfo.get("cpu_percent", 0)
    st.markdown(
        f"""
        <div class="nuwa-metric-card" style="border-top-color:#bc8cff40;">
          <div class="metric-label">CPU</div>
          <div class="metric-value" style="font-size:1.0rem;word-break:break-all;">{processor[:28]}…</div>
          <div style="margin-top:0.6rem;font-size:0.8rem;color:#8b949e;">
            Logical cores: <strong style="color:#e6edf3;">{logical}</strong><br>
            Physical cores: <strong style="color:#e6edf3;">{physical}</strong><br>
            Usage: <strong style="color:{'#f85149' if cpu_pct > 80 else '#3fb950'};">{cpu_pct:.1f}%</strong>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_ram:
    ram_total = sinfo.get("ram_total_gb", 0)
    ram_avail = sinfo.get("ram_available_gb", 0)
    ram_pct   = sinfo.get("ram_used_percent", 0)
    ram_used  = round(ram_total - ram_avail, 2)
    ram_color = "#f85149" if ram_pct > 85 else "#d29922" if ram_pct > 65 else "#3fb950"
    st.markdown(
        f"""
        <div class="nuwa-metric-card" style="border-top-color:#3fb95040;">
          <div class="metric-label">System RAM</div>
          <div class="metric-value">{ram_total:.1f}<span style="font-size:1rem;color:#8b949e;"> GB</span></div>
          <div style="margin-top:0.6rem;font-size:0.8rem;color:#8b949e;">
            Used: <strong style="color:{ram_color};">{ram_used:.1f} GB ({ram_pct:.0f}%)</strong><br>
            Free: <strong style="color:#e6edf3;">{ram_avail:.1f} GB</strong>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with col_cuda:
    cuda_ver  = sinfo.get("cuda_version") or "N/A"
    cudnn_ver = sinfo.get("cudnn_version") or "N/A"
    torch_ver = sinfo.get("pytorch_version", "—")
    py_ver    = sinfo.get("python_version", "—")
    st.markdown(
        f"""
        <div class="nuwa-metric-card" style="border-top-color:#d2992240;">
          <div class="metric-label">CUDA / PyTorch</div>
          <div class="metric-value" style="font-size:1.1rem;">CUDA {cuda_ver}</div>
          <div style="margin-top:0.6rem;font-size:0.8rem;color:#8b949e;">
            cuDNN: <strong style="color:#e6edf3;">{cudnn_ver}</strong><br>
            PyTorch: <strong style="color:#e6edf3;">{torch_ver}</strong><br>
            Python: <strong style="color:#e6edf3;">{py_ver}</strong>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# EXPERIMENT OVERVIEW CARDS
# ═══════════════════════════════════════════════════════════════════════
render_header("Performance Summary", subtitle="Aggregated metrics across all discovered runs")

all_runs = discover_runs()
stats    = get_summary_stats(all_runs)
best_run = get_best_run(all_runs)

ov_c1, ov_c2, ov_c3, ov_c4 = st.columns(4)

with ov_c1:
    render_metric_card(
        label="Total Experiments",
        value=str(stats.get("total_runs", 0)),
        icon="",
        color="#58a6ff",
    )

with ov_c2:
    if best_run and best_run.top1 is not None:
        best_val = f"{best_run.top1 * 100:.2f}"
        best_delta = None
    else:
        best_val = "—"
        best_delta = None
    render_metric_card(
        label="Best Top-1 Accuracy (v_e)",
        value=best_val,
        unit="%",
        icon="",
        color="#3fb950",
        delta=f"run: {best_run.experiment[:18]}…" if best_run else None,
        delta_positive=None,
    )

with ov_c3:
    avg_comp = stats.get("avg_compression")
    comp_val = f"{avg_comp:.2f}×" if avg_comp else "—"
    render_metric_card(
        label="Avg Compression Ratio",
        value=comp_val,
        icon="",
        color="#bc8cff",
    )

with ov_c4:
    if all_runs:
        latest = all_runs[0]
        ts_display = latest.timestamp[:15].replace("T", " ").replace("Z", "")
        exp_name_short = (latest.experiment[:20] + "…") if len(latest.experiment) > 20 else latest.experiment
    else:
        exp_name_short = "No runs yet"
        ts_display = "—"
    render_metric_card(
        label="Latest Experiment",
        value=exp_name_short,
        delta=ts_display,
        delta_positive=None,
        icon="",
        color="#d29922",
    )

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# RECENT EXPERIMENTS TABLE
# ═══════════════════════════════════════════════════════════════════════
render_header("Recent Experiments", subtitle="Last 5 completed runs")

if not all_runs:
    st.info("No experiment runs found. Use the Experiment Builder to launch your first run.")
else:
    import pandas as pd

    recent = all_runs[:5]
    table_rows = []
    for r in recent:
        top1_str  = f"{r.top1 * 100:.2f}%" if r.top1 is not None else "—"
        comp_str  = f"{r.compression:.2f}×" if r.compression is not None else "—"
        ts_str    = r.timestamp[:15].replace("T", " ").replace("Z", "")
        table_rows.append({
            "Experiment":  r.experiment,
            "Timestamp":   ts_str,
            "Model":       r.model_name or "—",
            "Sub-task":    r.sub_task   or "—",
            "Top-1 (v_e)": top1_str,
            "Compression": comp_str,
            "Status":      r.status.capitalize(),
        })

    df = pd.DataFrame(table_rows)
    st.dataframe(
        df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Experiment":  st.column_config.TextColumn("Experiment", width="large"),
            "Timestamp":   st.column_config.TextColumn("Timestamp"),
            "Model":       st.column_config.TextColumn("Model"),
            "Sub-task":    st.column_config.TextColumn("Sub-task"),
            "Top-1 (v_e)": st.column_config.TextColumn("Top-1 (v_e)"),
            "Compression": st.column_config.TextColumn("Compression"),
            "Status":      st.column_config.TextColumn("Status"),
        },
    )

# ═══════════════════════════════════════════════════════════════════════
# RUN MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════
with st.expander("⚙️ Run Management Studio (Archive, Tag, Favourite, Rename, Delete, Notes)"):
    from dashboard.backend.experiment_store import discover_runs, save_run_metadata, delete_run, rename_run
    
    all_runs_with_archived = discover_runs(include_archived=True)
    if not all_runs_with_archived:
        st.info("No runs available for management.")
    else:
        run_map = {r.display_name: r for r in all_runs_with_archived}
        selected_run_name = st.selectbox("Select Experiment Run to Manage", list(run_map.keys()), key="mgmt_run_sel")
        r_info = run_map[selected_run_name]
        
        r_id = r_info.run_id
        
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            fav = st.checkbox("Mark as Favourite (★)", value=r_info.favourite, key=f"fav_{r_id}")
            arch = st.checkbox("Archive Run", value=r_info.archived, key=f"arch_{r_id}")
            
            tags_input = st.text_input("Tags (comma separated)", value=", ".join(r_info.tags), key=f"tags_{r_id}")
            tags = [t.strip() for t in tags_input.split(",") if t.strip()]
            
            new_name = st.text_input("Rename Experiment Name", value=r_info.experiment, key=f"rename_{r_id}")
            
            if st.button("Save Run Metadata & Rename", key=f"save_btn_{r_id}", type="primary"):
                save_run_metadata(r_id, tags=tags, favourite=fav, notes=r_info.notes, archived=arch)
                if new_name != r_info.experiment:
                    new_r_id = rename_run(r_id, new_name)
                    if new_r_id:
                        st.success(f"Run renamed to {new_name}")
                        st.rerun()
                    else:
                        st.error("Failed to rename run folder.")
                else:
                    st.success("Metadata updated successfully.")
                    st.rerun()
                    
        with col_m2:
            notes = st.text_area("Experiment Notes & Markdown Log", value=r_info.notes, height=180, key=f"notes_{r_id}")
            if notes != r_info.notes:
                if st.button("Save Notes Only", key=f"save_notes_{r_id}"):
                    save_run_metadata(r_id, tags=r_info.tags, favourite=r_info.favourite, notes=notes, archived=r_info.archived)
                    st.success("Notes saved.")
                    st.rerun()
                    
        st.markdown("<hr style='border-top:1px solid rgba(248,81,73,0.2);'>", unsafe_allow_html=True)
        del_col1, del_col2 = st.columns([3, 1])
        with del_col1:
            st.markdown("<span style='color:#f85149;'>⚠️ Danger Zone: Deleting an experiment run is permanent and removes all metrics and weights from the filesystem.</span>", unsafe_allow_html=True)
        with del_col2:
            if st.button("Delete Run Permanently", key=f"del_btn_{r_id}", type="secondary"):
                if delete_run(r_id):
                    st.success("Run deleted.")
                    st.rerun()
                else:
                    st.error("Failed to delete run.")

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# QUICK NAVIGATION
# ═══════════════════════════════════════════════════════════════════════
render_header("Quick Navigation", subtitle="Direct access to workspace utilities")

ql_c1, ql_c2, ql_c3, ql_c4 = st.columns(4)

with ql_c1:
    st.page_link("pages/Experiment_Builder.py", label="Configure & Run Experiment", icon="🔬")

with ql_c2:
    st.page_link("pages/Inference_Studio.py", label="Interactive Inference Verification", icon="🖼️")

with ql_c3:
    st.page_link("pages/Experiment_Comparison.py", label="Compare Experiment Runs", icon="⚖️")

with ql_c4:
    st.page_link("pages/Dataset_Explorer.py", label="Browse Dataset Attributes", icon="📁")

st.markdown("<br>", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# DATASET STATISTICS
# ═══════════════════════════════════════════════════════════════════════
render_header("Dataset Profile", subtitle="Auto-discovered ImageNet dataset attributes")

_found_root: Path | None = None

# 1. Try session state
_session_root = st.session_state.get("ds_root")
if _session_root and Path(_session_root).exists():
    _found_root = Path(_session_root)

# 2. Try global settings.json
if _found_root is None:
    _settings = load_settings()
    _settings_root = _settings.get("dataset_root")
    if _settings_root and Path(_settings_root).exists():
        _found_root = Path(_settings_root)

# 3. Try auto-discovery candidates
if _found_root is None:
    _fixture_root = _PROJECT_ROOT / "data" / "fixtures" / "imagenet"
    _dataset_candidates = [
        _fixture_root / "imagenet-mini",
        _fixture_root,
        _PROJECT_ROOT / "data" / "imagenet",
        _PROJECT_ROOT / "data" / "imagenet-mini",
    ]
    for _cand in _dataset_candidates:
        if _cand.exists():
            _found_root = _cand
            break

if _found_root is None:
    st.info(
        "No ImageNet dataset found at `data/fixtures/imagenet` or common paths. "
        "Configure your dataset root in the **Dataset Explorer** page."
    )
else:
    with st.spinner("Scanning dataset ..."):
        try:
            ds_info = scan_dataset(str(_found_root))
        except Exception as _exc:
            ds_info = {"error": str(_exc), "classes": []}

    if "error" in ds_info:
        st.warning(f"Dataset scan error: {ds_info['error']}")
    else:
        ds_c1, ds_c2, ds_c3 = st.columns(3)
        with ds_c1:
            render_metric_card(
                label="Total Classes",
                value=str(ds_info.get("num_classes", 0)),
                icon="",
                color="#58a6ff",
            )
        with ds_c2:
            render_metric_card(
                label="Total Train Images",
                value=f"{ds_info.get('total_train', 0):,}",
                icon="",
                color="#3fb950",
            )
        with ds_c3:
            render_metric_card(
                label="Total Val Images",
                value=f"{ds_info.get('total_val', 0):,}",
                icon="",
                color="#bc8cff",
            )

        st.caption(f"Dataset root: `{ds_info.get('root', str(_found_root))}`")

# ═══════════════════════════════════════════════════════════════════════
# RECENT REPORTS & INFERENCE IMAGES
# ═══════════════════════════════════════════════════════════════════════
st.markdown("<br>", unsafe_allow_html=True)
rep_col, img_col = st.columns(2)

with rep_col:
    render_header("Generated Reports", subtitle="Recently exported research summaries")
    from dashboard.backend.paths import reports_root
    import time
    rep_dir = reports_root()
    if rep_dir.exists():
        report_files = sorted(
            [p for p in rep_dir.iterdir() if p.is_file()],
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )[:5]
        if report_files:
            for rf in report_files:
                st.markdown(
                    f"""<div style="background:var(--bg-card);border:1px solid var(--border-default);
                                 border-radius:6px;padding:0.6rem 1rem;margin-bottom:0.5rem;">
                          <div style="font-weight:600;color:var(--text-primary);">{rf.name}</div>
                          <div style="font-size:0.75rem;color:var(--text-secondary);">
                            Size: {rf.stat().st_size / 1024:.1f} KB &middot; Modified: {time.strftime('%Y-%m-%d %H:%M', time.localtime(rf.stat().st_mtime))}
                          </div>
                        </div>""",
                    unsafe_allow_html=True
                )
        else:
            st.info("No reports generated yet. Use the **Report Generator** page to build one.")
    else:
        st.info("No reports directory found.")

with img_col:
    render_header("Inference History", subtitle="Recently verified inference queries")
    from dashboard.backend.paths import dashboard_meta_root
    inf_dir = dashboard_meta_root() / "inference"
    if inf_dir.exists():
        img_files = sorted(
            [p for p in inf_dir.iterdir() if p.is_file() and p.suffix.lower() == ".png"],
            key=lambda p: p.stat().st_mtime,
            reverse=True
        )[:4]
        if img_files:
            cols = st.columns(4)
            for i, img_path in enumerate(img_files):
                with cols[i]:
                    st.image(str(img_path), use_container_width=True)
                    st.caption(time.strftime('%H:%M:%S', time.localtime(img_path.stat().st_mtime)))
        else:
            st.info("No inference queries uploaded yet. Try uploading an image in **Inference Studio**.")
    else:
        st.info("No inference history found.")

