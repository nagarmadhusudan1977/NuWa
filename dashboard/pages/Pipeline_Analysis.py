"""Pipeline Analysis — Stage timing, memory, and accuracy breakdown.

Page 05 of the NuWa Research Platform dashboard.
Shows pipeline Gantt chart, stage memory usage, accuracy waterfall,
stage accuracy analysis table, and dataset info from a real run.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── Project root on sys.path ───────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st

st.set_page_config(
    page_title="Pipeline Analysis",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS injection ──────────────────────────────────────────────────────
_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS_PATH.exists():
    with _CSS_PATH.open("r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

import plotly.graph_objects as go
import pandas as pd

from dashboard.backend.experiment_store import discover_runs, load_run
from dashboard.components.header import render_header, render_section_header
from dashboard.components.metric_card import render_metric_card
from dashboard.components.chart_theme import apply_dark_theme
from dashboard.utils.formatting import fmt_duration, fmt_accuracy, fmt_mb, fmt_pct
from dashboard.utils.colors import STAGE_COLORS, MODEL_COLORS

# ── Run selector ───────────────────────────────────────────────────────
runs = discover_runs()
if not runs:
    st.info("No experiment runs found.")
    st.stop()

run_options = {r.display_name: r for r in runs}
selected_name = st.sidebar.selectbox("Experiment", list(run_options.keys()))
run_info = run_options[selected_name]
run_data = load_run(run_info.run_id)
if run_data is None:
    st.error("Failed to load run")
    st.stop()

# ── Header ─────────────────────────────────────────────────────────────
render_header(
    "Pipeline Analysis",
    subtitle="Stage timing, memory usage, and accuracy progression across pipeline stages.",
    icon="📊",
    badge=run_info.experiment,
    badge_color="#58a6ff",
)

m = run_data.metrics
pipeline_timeline: dict = m.get("pipeline_timeline", {})

# ── Helper: get stage timing safely ────────────────────────────────────
def _stage(name: str) -> dict:
    return pipeline_timeline.get(name, {})

def _duration(name: str) -> float | None:
    s = _stage(name)
    return s.get("duration") if s else None

def _memory(name: str) -> float | None:
    s = _stage(name)
    return s.get("memory_mb") if s else None

# Compute total pipeline duration
all_durations = [v.get("duration") for v in pipeline_timeline.values() if isinstance(v, dict) and v.get("duration") is not None]
total_duration: float | None = sum(all_durations) if all_durations else None

skp_dur = _duration("skp")
ofp_dur = _duration("ofp")
eval_dur = _duration("eval")

# ── Top Metric Cards ───────────────────────────────────────────────────
st.markdown("<br>", unsafe_allow_html=True)
c1, c2, c3, c4 = st.columns(4)
with c1:
    render_metric_card(
        label="Total Pipeline Duration",
        value=fmt_duration(total_duration),
        icon="⏱️",
        color="#58a6ff",
    )
with c2:
    render_metric_card(
        label="SKP Stage Duration",
        value=fmt_duration(skp_dur),
        icon="🔵",
        color=STAGE_COLORS.get("skp", "#58a6ff"),
    )
with c3:
    render_metric_card(
        label="OFP Stage Duration",
        value=fmt_duration(ofp_dur),
        icon="🟢",
        color=STAGE_COLORS.get("ofp", "#3fb950"),
    )
with c4:
    render_metric_card(
        label="Eval Stage Duration",
        value=fmt_duration(eval_dur),
        icon="🟡",
        color=STAGE_COLORS.get("eval", "#d29922"),
    )

st.markdown("<br>", unsafe_allow_html=True)

# ── Gantt Chart ────────────────────────────────────────────────────────
render_section_header("Pipeline Gantt Chart", color="#58a6ff")

STAGE_ORDER = ["dataset", "skp", "head_focus", "ofp", "eval"]

gantt_rows = []
for stage in STAGE_ORDER:
    info = pipeline_timeline.get(stage, {})
    if not info or not isinstance(info, dict):
        continue
    start = info.get("start_time", 0.0)
    end   = info.get("end_time", start + (info.get("duration") or 0))
    dur   = info.get("duration") or (end - start)
    if dur <= 0:
        continue
    gantt_rows.append({
        "stage":    stage,
        "start":    float(start),
        "end":      float(end),
        "duration": float(dur),
    })

if gantt_rows:
    # Anchor all starts relative to the first stage's start
    t0 = min(r["start"] for r in gantt_rows)
    fig_gantt = go.Figure()
    for row in gantt_rows:
        color = STAGE_COLORS.get(row["stage"], "#58a6ff")
        rel_start = row["start"] - t0
        fig_gantt.add_trace(go.Bar(
            name=row["stage"].upper(),
            x=[row["duration"]],
            y=[row["stage"].upper()],
            base=[rel_start],
            orientation="h",
            marker_color=color,
            marker_line_color="rgba(0,0,0,0.3)",
            marker_line_width=1,
            text=[f"{row['duration']:.1f}s"],
            textposition="inside",
            insidetextanchor="middle",
            hovertemplate=(
                f"<b>{row['stage'].upper()}</b><br>"
                f"Start: {rel_start:.1f}s<br>"
                f"Duration: {row['duration']:.2f}s<br>"
                "<extra></extra>"
            ),
        ))
    apply_dark_theme(fig_gantt, title="Pipeline Stage Timeline (Gantt)", height=350)
    fig_gantt.update_layout(
        barmode="overlay",
        xaxis_title="Time (seconds)",
        yaxis_title="Stage",
        showlegend=False,
    )
    st.plotly_chart(fig_gantt, use_container_width=True)
else:
    st.info("No pipeline timeline data available for this run.")

# ── Stage Memory Chart ─────────────────────────────────────────────────
render_section_header("Stage Memory Usage", color="#3fb950")

mem_stages = []
mem_values = []
for stage in STAGE_ORDER:
    mb = _memory(stage)
    if mb is not None:
        mem_stages.append(stage.upper())
        mem_values.append(float(mb))

if mem_stages:
    mem_colors = [STAGE_COLORS.get(s.lower(), "#58a6ff") for s in mem_stages]
    fig_mem = go.Figure(go.Bar(
        x=mem_stages,
        y=mem_values,
        marker_color=mem_colors,
        marker_line_color="rgba(0,0,0,0.3)",
        marker_line_width=1,
        text=[fmt_mb(v) for v in mem_values],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Memory: %{y:.1f} MB<extra></extra>",
    ))
    apply_dark_theme(fig_mem, title="Peak Memory Usage per Stage (MB)", height=340)
    fig_mem.update_xaxes(title_text="Pipeline Stage")
    fig_mem.update_yaxes(title_text="Memory (MB)")
    st.plotly_chart(fig_mem, use_container_width=True)
else:
    st.info("No stage memory data available for this run.")

# ── Accuracy Waterfall / Grouped Bar ──────────────────────────────────
render_section_header("Accuracy Progression Across Pipeline Stages", color="#bc8cff")

v_b = m.get("v_b_top1_accuracy")
v_a = m.get("v_a_top1_accuracy")
v_e = m.get("v_e_top1_accuracy")

acc_labels = []
acc_values = []
acc_colors = []
for label, val, color in [
    ("v_b (Base)", v_b, MODEL_COLORS["v_b"]),
    ("v_a (Anchor / SKP)", v_a, MODEL_COLORS["v_a"]),
    ("v_e (Pruned / OFP)", v_e, MODEL_COLORS["v_e"]),
]:
    if val is not None:
        pct = val * 100 if val <= 1.0 else val
        acc_labels.append(label)
        acc_values.append(pct)
        acc_colors.append(color)

if len(acc_values) >= 2:
    fig_acc = go.Figure()
    fig_acc.add_trace(go.Bar(
        x=acc_labels,
        y=acc_values,
        marker_color=acc_colors,
        marker_line_color="rgba(0,0,0,0.3)",
        marker_line_width=1,
        text=[f"{v:.2f}%" for v in acc_values],
        textposition="outside",
        hovertemplate="<b>%{x}</b><br>Top-1: %{y:.3f}%<extra></extra>",
    ))
    # Shade drop zones between bars
    if len(acc_values) == 3:
        # Add invisible waterfall effect annotations
        fig_acc.add_shape(
            type="line",
            x0=-0.5, x1=2.5,
            y0=acc_values[0], y1=acc_values[0],
            line=dict(color="#8b949e", width=1, dash="dot"),
        )
    y_min = max(0.0, min(acc_values) - 2.0)
    y_max = min(100.0, max(acc_values) + 2.0)
    fig_acc.update_yaxes(range=[y_min, y_max])
    apply_dark_theme(fig_acc, title="Top-1 Accuracy Across Pipeline Stages", height=360)
    fig_acc.update_xaxes(title_text="Model Variant")
    fig_acc.update_yaxes(title_text="Top-1 Accuracy (%)")
    st.plotly_chart(fig_acc, use_container_width=True)
elif v_b is not None or v_e is not None:
    st.info("Insufficient accuracy data to plot progression chart.")
else:
    st.info("No accuracy data available for this run.")

# ── Stage Accuracy Analysis Table ─────────────────────────────────────
render_section_header("Stage Accuracy Analysis", color="#d29922")

stage_acc = m.get("stage_accuracy_analysis", {})

if stage_acc:
    def _safe(key: str, scale: bool = False) -> str:
        v = stage_acc.get(key)
        if v is None:
            return "—"
        if scale:
            return f"{float(v) * 100:.2f}%"
        return f"{float(v):.3f} pp"

    rows_data = {
        "Metric": [
            "v_b Top-1 Accuracy",
            "v_a Top-1 Accuracy",
            "v_e Top-1 Accuracy",
            "Drop after SKP (v_b → v_a)",
            "Drop after OFP (v_a → v_e)",
            "Total Drop (v_b → v_e)",
            "GFLOPs Reduction (total %)",
        ],
        "Value": [
            fmt_accuracy(stage_acc.get("v_b_top1")),
            fmt_accuracy(stage_acc.get("v_a_top1")),
            fmt_accuracy(stage_acc.get("v_e_top1")),
            f"{stage_acc.get('drop_skp_top1_pp', '—'):.3f} pp" if stage_acc.get("drop_skp_top1_pp") is not None else "—",
            f"{stage_acc.get('drop_ofp_top1_pp', '—'):.3f} pp" if stage_acc.get("drop_ofp_top1_pp") is not None else "—",
            f"{stage_acc.get('drop_total_top1_pp', '—'):.3f} pp" if stage_acc.get("drop_total_top1_pp") is not None else "—",
            fmt_pct(stage_acc.get("gflops_reduction_total_pct")),
        ],
    }
    df_stage = pd.DataFrame(rows_data)
    st.dataframe(
        df_stage,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Metric": st.column_config.TextColumn("Metric", width="medium"),
            "Value":  st.column_config.TextColumn("Value",  width="small"),
        },
    )
else:
    # Fallback: show flat metrics
    flat_rows = []
    for key, label in [
        ("v_b_top1_accuracy",   "v_b Top-1 Accuracy"),
        ("v_a_top1_accuracy",   "v_a Top-1 Accuracy"),
        ("v_e_top1_accuracy",   "v_e Top-1 Accuracy"),
        ("v_e_compression_ratio", "Compression Ratio"),
        ("v_e_pruning_ratio",    "Pruning Ratio"),
    ]:
        v = m.get(key)
        if v is not None:
            if "accuracy" in key:
                display = fmt_accuracy(v)
            elif "ratio" in key:
                display = f"{float(v):.4f}×"
            else:
                display = str(v)
            flat_rows.append({"Metric": label, "Value": display})
    if flat_rows:
        st.dataframe(pd.DataFrame(flat_rows), use_container_width=True, hide_index=True)
    else:
        st.info("No stage accuracy analysis data available for this run.")

# ── Dataset Info ───────────────────────────────────────────────────────
render_section_header("Dataset & Calibration Info", color="#39d353")

col_d1, col_d2, col_d3 = st.columns(3)
train_samples  = m.get("dataset_train_samples")
sel_classes    = m.get("dataset_selected_classes")
calib_samples  = m.get("calibration_samples_used")

with col_d1:
    render_metric_card(
        label="Training Samples",
        value=f"{int(train_samples):,}" if train_samples is not None else "—",
        icon="🗃️",
        color="#39d353",
    )
with col_d2:
    render_metric_card(
        label="Selected Classes",
        value=str(int(sel_classes)) if sel_classes is not None else "—",
        icon="🏷️",
        color="#39d353",
    )
with col_d3:
    render_metric_card(
        label="Calibration Samples Used",
        value=str(int(calib_samples)) if calib_samples is not None else "—",
        icon="🔬",
        color="#39d353",
    )

if train_samples is None and sel_classes is None and calib_samples is None:
    st.info("No dataset statistics found in this run's metrics.")

st.markdown("<br>", unsafe_allow_html=True)
