"""NuWa Research Platform — Experiment Comparison Page.

Compares metrics, architectures, and performance profiles across multiple
experiment runs side-by-side. Provides multi-run overlay charts and CSV exports.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── Ensure project root is on sys.path ─────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
import plotly.graph_objects as go
import pandas as pd

# ── Page config ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Compare Runs",
    page_icon="⚖️",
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

# ── Imports ─────────────────────────────────────────────────────────────
from dashboard.backend.experiment_store import discover_runs, load_run, build_comparison_dataframe
from dashboard.components.header import render_header
from dashboard.components.chart_theme import apply_dark_theme
from dashboard.utils.formatting import fmt_accuracy, fmt_params, fmt_gflops

# ── Title ───────────────────────────────────────────────────────────────
render_header("Experiment Comparison", subtitle="Compare side-by-side performance of multiple runs", icon="⚖️")

# ── Multi-Run Selector ──────────────────────────────────────────────────
runs = discover_runs()

if not runs:
    st.info("No experiment runs found. Please run some experiments first.")
    st.stop()

# Multi-select options
run_options = {r.display_name: r for r in runs}
default_selections = list(run_options.keys())[:min(3, len(run_options))]

selected_names = st.multiselect(
    "Select Experiment Runs to Compare",
    list(run_options.keys()),
    default=default_selections,
)

if not selected_names:
    st.warning("Please select at least one run to compare.")
    st.stop()

# Load RunData for all selected runs
loaded_runs = []
for name in selected_names:
    run_info = run_options[name]
    rd = load_run(run_info.run_id)
    if rd:
        loaded_runs.append(rd)

if not loaded_runs:
    st.error("No run data could be loaded.")
    st.stop()

# ── Comparison Table ────────────────────────────────────────────────────
st.markdown("### Side-by-Side Performance Comparison")

df_comp = build_comparison_dataframe(loaded_runs)

# Style formatting helper
def format_pct(val):
    if pd.isna(val) or val is None:
        return "—"
    pct = val * 100 if val <= 1.0 else val
    return f"{pct:.2f}%"

def format_num_m(val):
    if pd.isna(val) or val is None:
        return "—"
    return f"{val / 1e6:.2f}M"

def format_gflops_val(val):
    if pd.isna(val) or val is None:
        return "—"
    return f"{val:.2f} GFLOPs"

def format_comp_val(val):
    if pd.isna(val) or val is None:
        return "—"
    return f"{val:.2f}×"

def format_mb(val):
    if pd.isna(val) or val is None:
        return "—"
    return f"{val:.2f} MB"

def format_reduction_pct(val):
    if pd.isna(val) or val is None:
        return "—"
    return f"{val:.2f}%"

# We format the values for clean visual display
df_display = df_comp.copy()
if "v_b Top-1" in df_display.columns:
    df_display["v_b Top-1"] = df_display["v_b Top-1"].apply(format_pct)
if "v_a Top-1" in df_display.columns:
    df_display["v_a Top-1"] = df_display["v_a Top-1"].apply(format_pct)
if "v_e Top-1" in df_display.columns:
    df_display["v_e Top-1"] = df_display["v_e Top-1"].apply(format_pct)
if "v_b Params" in df_display.columns:
    df_display["v_b Params"] = df_display["v_b Params"].apply(format_num_m)
if "v_e Params" in df_display.columns:
    df_display["v_e Params"] = df_display["v_e Params"].apply(format_num_m)
if "v_b GFLOPs" in df_display.columns:
    df_display["v_b GFLOPs"] = df_display["v_b GFLOPs"].apply(format_gflops_val)
if "v_a GFLOPs" in df_display.columns:
    df_display["v_a GFLOPs"] = df_display["v_a GFLOPs"].apply(format_gflops_val)
if "v_e GFLOPs" in df_display.columns:
    df_display["v_e GFLOPs"] = df_display["v_e GFLOPs"].apply(format_gflops_val)
if "v_b Size (MB)" in df_display.columns:
    df_display["v_b Size (MB)"] = df_display["v_b Size (MB)"].apply(format_mb)
if "v_a Size (MB)" in df_display.columns:
    df_display["v_a Size (MB)"] = df_display["v_a Size (MB)"].apply(format_mb)
if "v_e Size (MB)" in df_display.columns:
    df_display["v_e Size (MB)"] = df_display["v_e Size (MB)"].apply(format_mb)
if "Compression" in df_display.columns:
    df_display["Compression"] = df_display["Compression"].apply(format_comp_val)
if "Size Reduction (%)" in df_display.columns:
    df_display["Size Reduction (%)"] = df_display["Size Reduction (%)"].apply(format_reduction_pct)

st.dataframe(df_display, use_container_width=True, hide_index=True)

# Export button
csv_data = df_comp.to_csv(index=False).encode("utf-8")
st.download_button(
    "Export Comparison Table to CSV",
    data=csv_data,
    file_name="vit_pruning_experiment_comparison.csv",
    mime="text/csv",
    use_container_width=True,
)

st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)

# ── Visual Comparison Charts ───────────────────────────────────────────
c_left, c_right = st.columns(2)

with c_left:
    # 1. Accuracy Drop across stages per run
    fig_acc = go.Figure()
    for rd in loaded_runs:
        m_run = rd.metrics
        fig_acc.add_trace(
            go.Bar(
                x=["Base (v_b)", "Anchor (v_a)", "Pruned (v_e)"],
                y=[
                    (m_run.get("v_b_top1_accuracy") or 0.0) * 100,
                    (m_run.get("v_a_top1_accuracy") or 0.0) * 100,
                    (m_run.get("v_e_top1_accuracy") or 0.0) * 100,
                ],
                name=rd.info.experiment,
            )
        )
    apply_dark_theme(fig_acc, title="Accuracy Retention comparison (%)")
    fig_acc.update_layout(barmode="group", yaxis_range=[40, 100.5])
    st.plotly_chart(fig_acc, use_container_width=True)

    # 2. GFLOPs comparison
    fig_gf = go.Figure()
    for rd in loaded_runs:
        m_run = rd.metrics
        fig_gf.add_trace(
            go.Bar(
                x=["Base (v_b)", "Anchor (v_a)", "Pruned (v_e)"],
                y=[
                    m_run.get("v_b_gflops") or 0.0,
                    m_run.get("v_a_gflops") or 0.0,
                    m_run.get("v_e_gflops") or 0.0,
                ],
                name=rd.info.experiment,
            )
        )
    apply_dark_theme(fig_gf, title="FLOPs Profile comparison (GFLOPs)")
    fig_gf.update_layout(barmode="group")
    st.plotly_chart(fig_gf, use_container_width=True)

with c_right:
    # 3. Efficiency Frontier scatter
    fig_front = go.Figure()
    for rd in loaded_runs:
        m_run = rd.metrics
        # Calculate reductionpct
        g_orig = m_run.get("v_b_gflops") or 1.0
        g_prun = m_run.get("v_e_gflops") or 1.0
        gf_reduction = (1.0 - (g_prun / g_orig)) * 100
        top1 = (m_run.get("v_e_top1_accuracy") or 0.0) * 100
        comp = m_run.get("v_e_compression_ratio") or 1.0
        
        fig_front.add_trace(
            go.Scatter(
                x=[gf_reduction],
                y=[top1],
                mode="markers+text",
                marker=dict(size=14 + comp * 3, symbol="circle"),
                text=[rd.info.experiment],
                textposition="top center",
                name=rd.info.experiment,
                hovertemplate=(
                    f"Run: {rd.info.experiment}<br>"
                    f"FLOPs Reduction: {gf_reduction:.2f}%<br>"
                    f"Pruned Top-1 Acc: {top1:.2f}%<br>"
                    f"Compression Ratio: {comp:.2f}×<extra></extra>"
                ),
            )
        )
    apply_dark_theme(fig_front, title="Efficiency Frontier: Speedup vs Accuracy")
    fig_front.update_layout(
        xaxis_title="FLOPs Reduction (%)",
        yaxis_title="Pruned Model Top-1 Accuracy (%)",
    )
    st.plotly_chart(fig_front, use_container_width=True)

    # 4. Per-layer compression ratio comparison
    fig_layers = go.Figure()
    for rd in loaded_runs:
        layer_stats = rd.layer_stats
        if layer_stats:
            df_ls = pd.DataFrame(layer_stats)
            fig_layers.add_trace(
                go.Scatter(
                    x=df_ls["block_index"],
                    y=df_ls["compression_ratio"],
                    mode="lines+markers",
                    name=rd.info.experiment,
                )
            )
    apply_dark_theme(fig_layers, title="Layer-wise Block Compression Profiles")
    fig_layers.update_layout(xaxis_title="Block Index", yaxis_title="Compression Ratio")
    st.plotly_chart(fig_layers, use_container_width=True)

    # ── Detailed Layer-wise Structural Analysis ──
    st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)
    st.markdown("## 🔍 Detailed Layer-wise Structural Analysis")

    # Filter runs that actually have layer stats
    runs_with_stats = [rd for rd in loaded_runs if rd.layer_stats]

    if not runs_with_stats:
        st.info("None of the selected runs have detailed layer statistics available.")
    else:
        # Run selector for detail
        selected_detail_name = st.selectbox(
            "Select an experiment run for detailed layer-wise neuron pruning and reconstruction analysis:",
            options=[rd.info.experiment for rd in runs_with_stats],
            key="detail_run_selector"
        )
        
        rd_detail = next(rd for rd in runs_with_stats if rd.info.experiment == selected_detail_name)
        df_ls = pd.DataFrame(rd_detail.layer_stats)
        
        # Calculate pruned neurons and pruning rate
        df_ls["pruned_mlp_neurons"] = df_ls["original_mlp_dimension"] - df_ls["pruned_mlp_dimension"]
        df_ls["mlp_pruning_rate_pct"] = (df_ls["pruned_mlp_neurons"] / df_ls["original_mlp_dimension"]) * 100
        
        # ── Columns for visualisations ──
        col_vis_left, col_vis_right = st.columns(2)
        
        with col_vis_left:
            # Pruning visualization (stacked bar: retained + pruned)
            fig_prune_stack = go.Figure()
            fig_prune_stack.add_trace(
                go.Bar(
                    x=df_ls["block_index"],
                    y=df_ls["pruned_mlp_dimension"],
                    name="Retained Neurons",
                    marker_color="#2ea44f",
                )
            )
            fig_prune_stack.add_trace(
                go.Bar(
                    x=df_ls["block_index"],
                    y=df_ls["pruned_mlp_neurons"],
                    name="Pruned Neurons",
                    marker_color="#f85149",
                )
            )
            apply_dark_theme(fig_prune_stack, title="MLP Layer-wise Neuron Retention vs. Pruning")
            fig_prune_stack.update_layout(
                barmode="stack",
                xaxis_title="Block Index",
                yaxis_title="MLP Neurons (Dimension)",
            )
            st.plotly_chart(fig_prune_stack, use_container_width=True)
            
        with col_vis_right:
            # Layer-wise reconstruction error line chart
            fig_recon = go.Figure()
            fig_recon.add_trace(
                go.Scatter(
                    x=df_ls["block_index"],
                    y=df_ls["reconstruction_error"],
                    mode="lines+markers",
                    name="Reconstruction Error",
                    line=dict(color="#d29922", width=3),
                    marker=dict(size=8),
                )
            )
            apply_dark_theme(fig_recon, title="Layer-wise OFP Reconstruction Error")
            fig_recon.update_layout(
                xaxis_title="Block Index",
                yaxis_title="Reconstruction Error (Frobenius Norm)",
            )
            st.plotly_chart(fig_recon, use_container_width=True)
            
        # Table display
        st.markdown("### MLP Pruning & Reconstruction Detailed Table")
        
        df_table = pd.DataFrame({
            "Block Index": df_ls["block_index"],
            "Original MLP Dimension": df_ls["original_mlp_dimension"],
            "Retained MLP Dimension": df_ls["pruned_mlp_dimension"],
            "Pruned MLP Neurons": df_ls["pruned_mlp_neurons"],
            "MLP Pruning Rate": df_ls["mlp_pruning_rate_pct"].apply(lambda x: f"{x:.2f}%"),
            "OFP Reconstruction Error": df_ls["reconstruction_error"].apply(lambda x: f"{x:.6f}" if not pd.isna(x) else "—"),
            "Retained Attention Rank": df_ls["pruned_attention_rank"],
            "Attention Energy Retained": df_ls["energy_retained"].apply(lambda x: f"{x * 100:.2f}%" if not pd.isna(x) else "—"),
        })
        
        st.dataframe(df_table, use_container_width=True, hide_index=True)
