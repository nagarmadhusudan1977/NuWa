"""NuWa Research Platform — Live Monitor Page.

Visualizes real-time progress of a running experiment subprocess,
including resource consumption, stage timeline progress, and log terminal streams.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

# ── Ensure project root is on sys.path ─────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
import psutil
import torch

# ── Page config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Live Monitor",
    page_icon="📡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject CSS ──────────────────────────────────────────────────────────
_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS_PATH.exists():
    with _CSS_PATH.open("r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ── Imports ─────────────────────────────────────────────────────────────
from dashboard.backend.process_manager import (
    launch_experiment,
    is_running,
    get_status,
    get_elapsed_seconds,
    get_log_lines,
    kill_process,
    get_current_stage,
    get_stage_progress,
)
from dashboard.backend.paths import configs_root
from dashboard.components.metric_card import render_metric_card
from dashboard.components.header import render_header
from dashboard.utils.formatting import fmt_duration

# ── Title ───────────────────────────────────────────────────────────────
render_header("Live Pipeline Monitor", subtitle="Real-time execution stats, progress, and logs", icon="📡")

# Auto-refresh check
if "auto_refresh" not in st.session_state:
    st.session_state.auto_refresh = True

# ── Controls & Launch Bar ───────────────────────────────────────────────
c_launch, c_stop, c_ref = st.columns([3, 1, 1])

with c_launch:
    # Discover available configs
    conf_dir = configs_root() / "experiments"
    configs = []
    if conf_dir.exists():
        configs = [p.name for p in conf_dir.glob("*.yaml")]
    
    if is_running():
        st.success("An experiment is currently active.")
    else:
        if configs:
            # Pre-select pending config from Experiment Builder if available
            default_idx = 0
            if "selected_experiment_config" in st.session_state:
                current_sel = st.session_state["selected_experiment_config"]
                if current_sel in configs:
                    default_idx = configs.index(current_sel)
            else:
                pending_path_str = st.session_state.get("pending_config_path")
                if pending_path_str:
                    pending_name = Path(pending_path_str).name
                    if pending_name in configs:
                        default_idx = configs.index(pending_name)
                        # Clear it so it doesn't lock the selection on subsequent reloads
                        st.session_state.pop("pending_config_path", None)

            selected_cfg = st.selectbox(
                "Select Experiment Config to Run",
                configs,
                index=default_idx,
                key="selected_experiment_config"
            )
            if st.button("Launch Experiment", use_container_width=True, type="primary"):
                cfg_path = conf_dir / selected_cfg
                if launch_experiment(cfg_path):
                    st.success(f"Successfully launched experiment with {selected_cfg}!")
                    st.rerun()
        else:
            st.warning("No experiment configuration YAMLs found in `configs/experiments/`. Please create one in the Experiment Builder page first.")

with c_stop:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if st.button("Stop Run", type="secondary", use_container_width=True, disabled=not is_running()):
        kill_process()
        st.warning("Experiment execution aborted by user.")
        st.rerun()

with c_ref:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    st.session_state.auto_refresh = st.checkbox("Auto Refresh (2s)", value=st.session_state.auto_refresh)
    if st.button("Manual Refresh", use_container_width=True):
        st.rerun()

st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)

# ── Metrics Row ─────────────────────────────────────────────────────────
status = get_status()
log_lines = get_log_lines(tail=150)
current_stage = get_current_stage(log_lines) if (is_running() or status == "failed") else "Idle"
elapsed = get_elapsed_seconds()

status_colors = {
    "idle": "#6e7681",
    "running": "#58a6ff",
    "complete": "#3fb950",
    "failed": "#f85149",
}
status_color = status_colors.get(status, "#6e7681")

m1, m2, m3 = st.columns(3)
with m1:
    render_metric_card("Process Status", status.upper(), icon="⚙️", color=status_color)
with m2:
    render_metric_card("Current Stage", current_stage.upper(), icon="🔄", color="#bc8cff")
with m3:
    elapsed_str = fmt_duration(elapsed) if elapsed else "—"
    render_metric_card("Elapsed Time", elapsed_str, icon="⏱️", color="#d29922")

# ── Pipeline Progress Bars ──────────────────────────────────────────────
st.markdown("### Pipeline Execution Stages")

stages_list = [
    ("dataset", "Dataset Loading / Setup"),
    ("skp", "Sparse Kernel Pruning (SKP)"),
    ("head_focus", "Head Focus suppression"),
    ("ofp", "Orthogonal Feature Pruning (OFP)"),
    ("eval", "Complexity & Accuracy Evaluation"),
]

# Simple heuristic to determine stage order and states
stage_order = ["dataset", "skp", "head_focus", "ofp", "eval"]

current_stage_idx = stage_order.index(current_stage) if current_stage in stage_order else -1

if status == "complete":
    active_idx = 999
elif status == "idle":
    active_idx = -2
else:
    active_idx = current_stage_idx

for idx, (stg_code, stg_name) in enumerate(stages_list):
    stg_col, prg_col = st.columns([1, 3])
    with stg_col:
        if (idx < active_idx and active_idx >= 0) or status == "complete":
            badge_html = f"<span class='stage-badge complete'>✓ {stg_name}</span>"
        elif idx == active_idx and status != "failed":
            badge_html = f"<span class='stage-badge running pulse'>▶ {stg_name}</span>"
        elif idx == active_idx and status == "failed":
            badge_html = f"<span class='stage-badge failed'>✗ {stg_name}</span>"
        else:
            badge_html = f"<span class='stage-badge pending'>{stg_name}</span>"
        st.markdown(badge_html, unsafe_allow_html=True)
    
    with prg_col:
        if (idx < active_idx and active_idx >= 0) or status == "complete":
            progress_val = 100
        elif idx == active_idx and status != "failed":
            progress_val = int(get_stage_progress(log_lines, current_stage) * 100)
        else:
            progress_val = 0
            
        st.markdown(
            f"""
            <div class="nuwa-progress-bar">
              <div class="fill" style="width: {progress_val}%;"></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)

# ── Resource Monitoring & Live Logs ─────────────────────────────────────
r_col, l_col = st.columns([1, 2])

with r_col:
    st.markdown("### Resource Monitoring")
    
    # System stats
    cpu_percent = psutil.cpu_percent()
    ram = psutil.virtual_memory()
    
    st.markdown(f"**CPU Utilization:** {cpu_percent}%")
    st.progress(cpu_percent / 100.0)
    
    st.markdown(f"**System RAM:** {ram.percent}% (Used {ram.used / (1024**3):.1f} GB / {ram.total / (1024**3):.1f} GB)")
    st.progress(ram.percent / 100.0)
    
    # Get actual GPU memory usage from nvidia-smi if available
    from dashboard.backend.system_info import get_gpu_vram_usage
    vram_usage = get_gpu_vram_usage()
    if vram_usage:
        allocated, total = vram_usage
        st.markdown(f"**GPU VRAM Allocated (System-wide):** {allocated:.2f} GB / {total:.2f} GB")
        vram_pct = min(100.0, (allocated / max(total, 1.0)) * 100.0)
        st.progress(vram_pct / 100.0)
    elif torch.cuda.is_available():
        allocated = torch.cuda.memory_allocated() / (1024**3)
        reserved = torch.cuda.memory_reserved() / (1024**3)
        st.markdown(f"**GPU VRAM Allocated:** {allocated:.2f} GB")
        st.markdown(f"**GPU VRAM Reserved:** {reserved:.2f} GB")
        # Visual guide assuming 4GB VRAM
        vram_pct = min(100.0, (allocated / 4.0) * 100.0)
        st.progress(vram_pct / 100.0)
    else:
        st.markdown("*GPU not active / CPU mode execution*")

with l_col:
    st.markdown("### Live Execution Log")
    if log_lines:
        html_lines = []
        for line in log_lines:
            # Color coding based on severity
            line_escaped = line.replace("<", "&lt;").replace(">", "&gt;")
            if " | ERROR | " in line or "FATAL" in line:
                html_lines.append(f"<div class='log-error'>{line_escaped}</div>")
            elif " | WARNING | " in line:
                html_lines.append(f"<div class='log-warning'>{line_escaped}</div>")
            elif " | INFO | " in line:
                html_lines.append(f"<div class='log-info'>{line_escaped}</div>")
            else:
                html_lines.append(f"<div class='log-debug'>{line_escaped}</div>")
        
        log_content = "".join(html_lines)
        st.markdown(
            f"""
            <div class="log-terminal">
              {log_content}
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        st.info("No logs generated yet. Launch an experiment above to stream live outputs.")

# Auto-refresh loop
if is_running() and st.session_state.auto_refresh:
    time.sleep(2)
    st.rerun()
