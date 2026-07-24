"""NuWa Dashboard — Page 09: Model Evaluation
Side-by-side comparison of v_b (Base), v_a (Anchor/SKP-pruned), v_e (Pruned/OFP) models.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is importable
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Model Evaluation",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS injection ──────────────────────────────────────────────────────────
_CSS = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS.exists():
    st.markdown(f"<style>{_CSS.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

from dashboard.backend.experiment_store import discover_runs, load_run
from dashboard.components.chart_theme import apply_dark_theme
from dashboard.components.metric_card import render_metric_card
from dashboard.utils.formatting import (
    fmt_accuracy, fmt_params, fmt_gflops, fmt_latency,
    fmt_throughput, fmt_mb, fmt_compression, fmt_pct,
)

# ── Run selector ───────────────────────────────────────────────────────────
runs = discover_runs()
if not runs:
    st.info("No experiment runs found. Run an experiment first.")
    st.stop()

run_options = {r.display_name: r for r in runs}
selected_name = st.sidebar.selectbox("Experiment", list(run_options.keys()))
run_info = run_options[selected_name]
run_data = load_run(run_info.run_id)

if run_data is None:
    st.error("Failed to load run data.")
    st.stop()

m = run_data.metrics

# ── Page header ─────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="nuwa-page-header">
      <div class="page-title">📈 Model Evaluation</div>
      <div class="page-subtitle">Side-by-side comparison: Base · Anchor (SKP-pruned) · Pruned (OFP)</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Helper: safe metric get ─────────────────────────────────────────────────
def _get(key: str, fallback=None):
    return m.get(key) or (m.get(key.split("_")[0] + "_" + key.split("_")[1], {}) or {}).get("_".join(key.split("_")[2:]), fallback)

def mg(key: str):
    """Get metric value, try flat key then nested dict."""
    v = m.get(key)
    if v is not None:
        return v
    # Try nested: e.g. v_b_top1_accuracy → m['v_b']['top1_accuracy']
    parts = key.split("_", 2)
    if len(parts) == 3:
        stage = f"{parts[0]}_{parts[1]}"
        sub = parts[2]
        nested = m.get(stage)
        if isinstance(nested, dict):
            return nested.get(sub)
    return None

# ── Three-column model panels ───────────────────────────────────────────────
COLOR_B = "#58a6ff"
COLOR_A = "#bc8cff"
COLOR_E = "#3fb950"

col_b, col_a, col_e = st.columns(3)

for col, stage, label, color in [
    (col_b, "v_b", "🔵 Base Model (v_b)", COLOR_B),
    (col_a, "v_a", "🟣 Anchor Model (v_a)", COLOR_A),
    (col_e, "v_e", "🟢 Pruned Model (v_e)", COLOR_E),
]:
    with col:
        st.markdown(
            f'<div style="font-size:1.05rem;font-weight:700;color:{color};'
            f'padding:0.5rem 0 0.75rem;border-bottom:2px solid {color}40;margin-bottom:1rem;">'
            f'{label}</div>',
            unsafe_allow_html=True,
        )
        top1 = mg(f"{stage}_top1_accuracy")
        top5 = mg(f"{stage}_top5_accuracy")
        params = mg(f"{stage}_parameters")
        gflops = mg(f"{stage}_gflops")
        latency = mg(f"{stage}_latency_ms")
        throughput = mg(f"{stage}_throughput")
        model_size = mg(f"{stage}_model_size_mb")
        comp = mg(f"{stage}_compression_ratio")
        pruning = mg(f"{stage}_pruning_ratio") if stage == "v_e" else None

        render_metric_card("Top-1 Accuracy", fmt_accuracy(top1), color=color, icon="🎯")
        render_metric_card("Top-5 Accuracy", fmt_accuracy(top5), color=color, icon="📊")
        render_metric_card("Parameters", fmt_params(params), color=color, icon="🧮")
        render_metric_card("GFLOPs", fmt_gflops(gflops), color=color, icon="⚡")
        render_metric_card("Latency", fmt_latency(latency), color=color, icon="⏱️")
        render_metric_card("Throughput", fmt_throughput(throughput), color=color, icon="🚀")
        render_metric_card("Model Size", fmt_mb(model_size) if model_size else "—", color=color, icon="💾")
        render_metric_card("Compression Ratio", fmt_compression(comp), color=color, icon="🗜️")
        if pruning is not None:
            render_metric_card("Pruning Ratio", fmt_pct(pruning), color=color, icon="✂️")

st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)

# ── Radar chart ─────────────────────────────────────────────────────────────
st.subheader("🕸️ Multi-Dimensional Radar Comparison")

top1_b = mg("v_b_top1_accuracy") or 0.0
top1_a = mg("v_a_top1_accuracy") or 0.0
top1_e = mg("v_e_top1_accuracy") or 0.0
top5_b = mg("v_b_top5_accuracy") or 0.0
top5_a = mg("v_a_top5_accuracy") or 0.0
top5_e = mg("v_e_top5_accuracy") or 0.0
gflops_b = mg("v_b_gflops") or 1.0
gflops_a = mg("v_a_gflops") or 1.0
gflops_e = mg("v_e_gflops") or 1.0
lat_b = mg("v_b_latency_ms") or 1.0
lat_a = mg("v_a_latency_ms") or lat_b
lat_e = mg("v_e_latency_ms") or lat_b
comp_b = 1.0
comp_a = mg("v_a_compression_ratio") or 1.0
comp_e = mg("v_e_compression_ratio") or 1.0
params_b = mg("v_b_parameters") or 1.0
params_a = mg("v_a_parameters") or params_b
params_e = mg("v_e_parameters") or params_b

# Normalize: higher = better for all dimensions
def safe_norm(val, ref, higher_better=True):
    if ref == 0:
        return 0.0
    ratio = val / ref
    return min(ratio, 2.0) if higher_better else min(ref / max(val, 1e-9), 2.0)

categories = ["Top-1 Acc", "Top-5 Acc", "Speed (1/lat)", "Mem Efficiency", "Compression"]

def radar_vals(top1, top5, lat, params, comp):
    return [
        top1 / max(top1_b, 1e-9),
        top5 / max(top5_b, 1e-9),
        lat_b / max(lat, 1e-9),
        params_b / max(params, 1e-9),
        comp / max(comp_b, 1e-9),
    ]

vals_b = radar_vals(top1_b, top5_b, lat_b, params_b, comp_b)
vals_a = radar_vals(top1_a, top5_a, lat_a, params_a, comp_a)
vals_e = radar_vals(top1_e, top5_e, lat_e, params_e, comp_e)

fig_radar = go.Figure()
for vals, name, color in [
    (vals_b, "Base (v_b)", COLOR_B),
    (vals_a, "Anchor (v_a)", COLOR_A),
    (vals_e, "Pruned (v_e)", COLOR_E),
]:
    closed = vals + [vals[0]]
    closed_cats = categories + [categories[0]]
    fig_radar.add_trace(go.Scatterpolar(
        r=closed,
        theta=closed_cats,
        fill="toself",
        name=name,
        line=dict(color=color, width=2),
        fillcolor=color + "22",
    ))

fig_radar.update_layout(
    polar=dict(
        bgcolor="#0d1117",
        radialaxis=dict(
            visible=True, range=[0, 1.6],
            gridcolor="#21262d", linecolor="#30363d",
            tickcolor="#6e7681", tickfont=dict(color="#8b949e", size=10),
        ),
        angularaxis=dict(
            gridcolor="#21262d", linecolor="#30363d",
            tickfont=dict(color="#e6edf3", size=11),
        ),
    ),
)
apply_dark_theme(fig_radar, title="Model Capability Radar (normalized to Base)", height=450)
st.plotly_chart(fig_radar, use_container_width=True)

st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)

# ── Grouped bar charts ──────────────────────────────────────────────────────
st.subheader("📊 Grouped Metric Comparisons")

bc1, bc2, bc3 = st.columns(3)

model_labels = ["Base (v_b)", "Anchor (v_a)", "Pruned (v_e)"]
bar_colors = [COLOR_B, COLOR_A, COLOR_E]

# Accuracy bars
with bc1:
    acc_vals = [
        (top1_b * 100 if top1_b <= 1.0 else top1_b),
        (top1_a * 100 if top1_a <= 1.0 else top1_a),
        (top1_e * 100 if top1_e <= 1.0 else top1_e),
    ]
    fig_acc = go.Figure(data=[
        go.Bar(
            x=model_labels, y=acc_vals,
            marker_color=bar_colors,
            text=[f"{v:.2f}%" for v in acc_vals],
            textposition="outside",
            textfont=dict(color="#e6edf3", size=11),
        )
    ])
    apply_dark_theme(fig_acc, title="Top-1 Accuracy (%)", height=320)
    fig_acc.update_yaxes(range=[0, max(acc_vals) * 1.15])
    st.plotly_chart(fig_acc, use_container_width=True)

# GFLOPs bars
with bc2:
    gflop_vals = [
        gflops_b if gflops_b else 0.0,
        gflops_a if gflops_a else 0.0,
        gflops_e if gflops_e else 0.0,
    ]
    fig_gf = go.Figure(data=[
        go.Bar(
            x=model_labels, y=gflop_vals,
            marker_color=bar_colors,
            text=[f"{v:.2f}" if v else "N/A" for v in gflop_vals],
            textposition="outside",
            textfont=dict(color="#e6edf3", size=11),
        )
    ])
    apply_dark_theme(fig_gf, title="GFLOPs", height=320)
    if any(gflop_vals):
        fig_gf.update_yaxes(range=[0, max(v for v in gflop_vals if v) * 1.15])
    st.plotly_chart(fig_gf, use_container_width=True)

# Latency bars
with bc3:
    lat_vals = [
        lat_b if lat_b else 0.0,
        lat_a if lat_a else 0.0,
        lat_e if lat_e else 0.0,
    ]
    fig_lat = go.Figure(data=[
        go.Bar(
            x=model_labels, y=lat_vals,
            marker_color=bar_colors,
            text=[f"{v:.2f} ms" if v else "N/A" for v in lat_vals],
            textposition="outside",
            textfont=dict(color="#e6edf3", size=11),
        )
    ])
    apply_dark_theme(fig_lat, title="Latency (ms)", height=320)
    if any(lat_vals):
        fig_lat.update_yaxes(range=[0, max(v for v in lat_vals if v) * 1.15])
    st.plotly_chart(fig_lat, use_container_width=True)

st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)

# ── Stage accuracy waterfall ────────────────────────────────────────────────
st.subheader("🌊 Accuracy Degradation Waterfall (SKP → OFP)")

stage_analysis = m.get("stage_accuracy_analysis", {})
vb_top1 = stage_analysis.get("v_b_top1") or top1_b
va_top1 = stage_analysis.get("v_a_top1") or top1_a
ve_top1 = stage_analysis.get("v_e_top1") or top1_e

# Convert to percentage
def to_pct(v):
    if v is None:
        return None
    return v * 100.0 if v <= 1.0 else v

vb_pct = to_pct(vb_top1) or 0.0
va_pct = to_pct(va_top1) or 0.0
ve_pct = to_pct(ve_top1) or 0.0

drop_skp = stage_analysis.get("drop_skp_top1_pp")
drop_ofp = stage_analysis.get("drop_ofp_top1_pp")

if drop_skp is None and vb_pct and va_pct:
    drop_skp = va_pct - vb_pct
if drop_ofp is None and va_pct and ve_pct:
    drop_ofp = ve_pct - va_pct

waterfall_x = ["Base (v_b)", "After SKP", "After OFP (v_e)"]
waterfall_measures = ["absolute", "relative", "relative"]
waterfall_y = [vb_pct, drop_skp or 0.0, drop_ofp or 0.0]
waterfall_text = [
    f"{vb_pct:.2f}%",
    f"{drop_skp:+.2f} pp" if drop_skp is not None else "—",
    f"{drop_ofp:+.2f} pp" if drop_ofp is not None else "—",
]

fig_wf = go.Figure(go.Waterfall(
    orientation="v",
    measure=waterfall_measures,
    x=waterfall_x,
    y=waterfall_y,
    text=waterfall_text,
    textposition="outside",
    connector=dict(line=dict(color="#30363d", width=1, dash="dot")),
    increasing=dict(marker=dict(color=COLOR_E)),
    decreasing=dict(marker=dict(color="#f85149")),
    totals=dict(marker=dict(color=COLOR_B)),
    textfont=dict(color="#e6edf3", size=12),
))
apply_dark_theme(fig_wf, title="Top-1 Accuracy: Pruning Stage Analysis", height=380)
fig_wf.update_yaxes(title_text="Top-1 Accuracy (%)")
st.plotly_chart(fig_wf, use_container_width=True)

st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)

# ── Comparison table ─────────────────────────────────────────────────────────
st.subheader("📋 Full Metrics Comparison Table")

def _pct(v):
    if v is None:
        return None
    return round(v * 100.0 if v <= 1.0 else v, 2)

table_data = {
    "Metric": [
        "Top-1 Accuracy (%)", "Top-5 Accuracy (%)",
        "Parameters (M)", "GFLOPs",
        "Latency (ms)", "Throughput (img/s)",
        "Model Size (MB)", "Compression Ratio",
        "Pruning Ratio (%)",
    ],
    "Base (v_b)": [
        _pct(mg("v_b_top1_accuracy")),
        _pct(mg("v_b_top5_accuracy")),
        round((mg("v_b_parameters") or 0) / 1e6, 2),
        mg("v_b_gflops"),
        mg("v_b_latency_ms"),
        mg("v_b_throughput"),
        mg("v_b_model_size_mb"),
        mg("v_b_compression_ratio"),
        None,
    ],
    "Anchor (v_a)": [
        _pct(mg("v_a_top1_accuracy")),
        _pct(mg("v_a_top5_accuracy")),
        round((mg("v_a_parameters") or 0) / 1e6, 2),
        mg("v_a_gflops"),
        mg("v_a_latency_ms"),
        mg("v_a_throughput"),
        mg("v_a_model_size_mb"),
        mg("v_a_compression_ratio"),
        None,
    ],
    "Pruned (v_e)": [
        _pct(mg("v_e_top1_accuracy")),
        _pct(mg("v_e_top5_accuracy")),
        round((mg("v_e_parameters") or 0) / 1e6, 2),
        mg("v_e_gflops"),
        mg("v_e_latency_ms"),
        mg("v_e_throughput"),
        mg("v_e_model_size_mb"),
        mg("v_e_compression_ratio"),
        _pct(mg("v_e_pruning_ratio")),
    ],
}

df_compare = pd.DataFrame(table_data)

# Style: highlight best/worst per row (numeric columns only)
def highlight_best(row):
    styles = [""] * len(row)
    # Metrics where lower is better (latency, gflops, pruning)
    lower_better = {"Latency (ms)", "GFLOPs", "Pruning Ratio (%)"}
    metric = row["Metric"]
    vals = [row["Base (v_b)"], row["Anchor (v_a)"], row["Pruned (v_e)"]]
    numeric = [v for v in vals if v is not None and isinstance(v, (int, float))]
    if not numeric:
        return styles
    best_val = min(numeric) if metric in lower_better else max(numeric)
    worst_val = max(numeric) if metric in lower_better else min(numeric)
    for i, v in enumerate([row["Base (v_b)"], row["Anchor (v_a)"], row["Pruned (v_e)"]]):
        col_idx = i + 1  # offset for Metric col
        if v == best_val:
            styles[col_idx] = "color: #3fb950; font-weight: 600;"
        elif v == worst_val and best_val != worst_val:
            styles[col_idx] = "color: #f85149;"
    return styles

styled = df_compare.style.apply(highlight_best, axis=1)
st.dataframe(styled, use_container_width=True, hide_index=True)

st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)

# ── Efficiency metrics ──────────────────────────────────────────────────────
st.subheader("⚡ Efficiency Scores")

eff_cols = st.columns(3)

models_eff = [
    ("Base (v_b)", COLOR_B, top1_b, gflops_b, mg("v_b_parameters")),
    ("Anchor (v_a)", COLOR_A, top1_a, gflops_a, mg("v_a_parameters")),
    ("Pruned (v_e)", COLOR_E, top1_e, gflops_e, mg("v_e_parameters")),
]

for col, (label, color, top1, gflops, params) in zip(eff_cols, models_eff):
    with col:
        top1_pct = (top1 * 100.0 if top1 and top1 <= 1.0 else top1) or 0.0
        acc_per_gflop = top1_pct / gflops if gflops else None
        params_m = (params / 1e6) if params else None
        acc_per_param = top1_pct / params_m if params_m else None

        st.markdown(
            f'<div style="font-size:0.9rem;font-weight:600;color:{color};margin-bottom:0.5rem;">{label}</div>',
            unsafe_allow_html=True,
        )
        render_metric_card(
            "Accuracy / GFLOPs",
            f"{acc_per_gflop:.3f}" if acc_per_gflop is not None else "—",
            icon="⚡",
            color=color,
        )
        render_metric_card(
            "Accuracy / Params (M)",
            f"{acc_per_param:.3f}" if acc_per_param is not None else "—",
            icon="🧮",
            color=color,
        )

# Efficiency bar chart
eff_fig_c1, eff_fig_c2 = st.columns(2)
with eff_fig_c1:
    eff_labels = ["Base (v_b)", "Anchor (v_a)", "Pruned (v_e)"]
    acc_gflop_vals = []
    for _, _, top1, gflops, _ in models_eff:
        top1_pct = (top1 * 100.0 if top1 and top1 <= 1.0 else top1) or 0.0
        acc_gflop_vals.append(top1_pct / gflops if gflops else 0.0)
    fig_eff1 = go.Figure(go.Bar(
        x=eff_labels, y=acc_gflop_vals,
        marker_color=bar_colors,
        text=[f"{v:.3f}" for v in acc_gflop_vals],
        textposition="outside",
        textfont=dict(color="#e6edf3", size=11),
    ))
    apply_dark_theme(fig_eff1, title="Accuracy per GFLOPs (higher = more efficient)", height=300)
    st.plotly_chart(fig_eff1, use_container_width=True)

with eff_fig_c2:
    acc_param_vals = []
    for _, _, top1, _, params in models_eff:
        top1_pct = (top1 * 100.0 if top1 and top1 <= 1.0 else top1) or 0.0
        params_m = (params / 1e6) if params else None
        acc_param_vals.append(top1_pct / params_m if params_m else 0.0)
    fig_eff2 = go.Figure(go.Bar(
        x=eff_labels, y=acc_param_vals,
        marker_color=bar_colors,
        text=[f"{v:.3f}" for v in acc_param_vals],
        textposition="outside",
        textfont=dict(color="#e6edf3", size=11),
    ))
    apply_dark_theme(fig_eff2, title="Accuracy per Param (M) (higher = more efficient)", height=300)
    st.plotly_chart(fig_eff2, use_container_width=True)
