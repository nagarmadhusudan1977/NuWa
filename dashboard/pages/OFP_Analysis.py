"""NuWa Research Platform — OFP Analysis Page.

Deep dive into Orthogonal Feature Pruning (OFP) stage:
- Attention rank reduction (MHA)
- MLP dimension reduction
- Energy retention per layer
- Reconstruction error and feature drift
- Visualizations of the dimension planner outputs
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
    page_title="OFP Analysis",
    page_icon="🔷",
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
from dashboard.backend.experiment_store import discover_runs, load_run
from dashboard.components.run_selector import render_run_selector
from dashboard.components.metric_card import render_metric_card
from dashboard.components.header import render_header
from dashboard.components.chart_theme import apply_dark_theme
from dashboard.utils.formatting import fmt_duration, fmt_params

# ── Sidebar Run Selector ────────────────────────────────────────────────
runs = discover_runs()
selected_run = render_run_selector(runs, key="ofp_run_select")

if not selected_run:
    st.info("No experiment runs discovered yet. Please run an experiment to analyze.")
    st.stop()

run_data = load_run(selected_run["run_id"])
if not run_data:
    st.error("Failed to load run data.")
    st.stop()

# Query model characteristics dynamically for fallbacks
model_name = run_data.config.get("model", {}).get("name", "deit_base_patch16_224")
try:
    from dashboard.backend.model_info import get_model_characteristics
    chars = get_model_characteristics(model_name)
    default_embed = chars["embedding_dimension"]
    default_mlp = chars["mlp_dimension"]
except Exception:
    default_embed = 768
    default_mlp = 3072

# ── Title ───────────────────────────────────────────────────────────────
render_header(
    "OFP Analysis",
    subtitle="Orthogonal Feature Pruning & Low-Rank MHA projection",
    icon="🔷",
    badge=selected_run["experiment"],
)

# ── Top metrics row ─────────────────────────────────────────────────────
m = run_data.metrics
timeline = m.get("pipeline_timeline", {})
ofp_timeline = timeline.get("ofp", {})
ofp_dur = ofp_timeline.get("duration", 0)
calib_samples = m.get("calibration_samples_used") or run_data.config.get("ofp", {}).get("calibration_samples", "—")

layer_stats = run_data.layer_stats
if not layer_stats:
    st.warning("No layer statistics found for this experiment run.")
    st.stop()

df_layers = pd.DataFrame(layer_stats)

avg_energy = df_layers["energy_retained"].mean() if "energy_retained" in df_layers.columns else 0.0
avg_recon = df_layers["reconstruction_error"].mean() if "reconstruction_error" in df_layers.columns else 0.0
avg_comp = df_layers["compression_ratio"].mean() if "compression_ratio" in df_layers.columns else 1.0

m1, m2, m3, m4, m5 = st.columns(5)
with m1:
    render_metric_card("Calibration Samples", str(calib_samples), icon="🧪", color="#58a6ff")
with m2:
    render_metric_card("OFP Duration", fmt_duration(ofp_dur), icon="⏱️", color="#d29922")
with m3:
    render_metric_card("Avg Energy Retained", f"{avg_energy * 100:.2f}%", icon="⚡", color="#3fb950")
with m4:
    render_metric_card("Avg MLP Recon Error", f"{avg_recon:.4f}", icon="📉", color="#bc8cff")
with m5:
    render_metric_card("Avg Comp. Ratio", f"{avg_comp:.2f}×", icon="📐", color="#f78166")

st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)

# ── Visualizations ──────────────────────────────────────────────────────
col_left, col_right = st.columns(2)

with col_left:
    # 1. Attention Rank Reduction
    if "original_attention_rank" in df_layers.columns and "pruned_attention_rank" in df_layers.columns:
        fig_attn = go.Figure(
            data=[
                go.Bar(
                    x=df_layers["block_index"],
                    y=df_layers["original_attention_rank"],
                    name="Original",
                    marker_color="#58a6ff",
                ),
                go.Bar(
                    x=df_layers["block_index"],
                    y=df_layers["pruned_attention_rank"],
                    name="Pruned (OFP)",
                    marker_color="#bc8cff",
                ),
            ]
        )
        apply_dark_theme(fig_attn, title="Attention Rank Reduction per Block")
        fig_attn.update_layout(barmode="group", xaxis_title="Block Index", yaxis_title="Rank")
        st.plotly_chart(fig_attn, use_container_width=True)

    # 2. Energy Retained per Layer
    if "energy_retained" in df_layers.columns:
        # Scale to percentage
        df_layers["energy_pct"] = df_layers["energy_retained"] * 100
        fig_energy = go.Figure(
            data=[
                go.Bar(
                    x=df_layers["block_index"],
                    y=df_layers["energy_pct"],
                    marker_color=df_layers["energy_pct"].apply(lambda v: "#3fb950" if v > 97 else "#d29922"),
                    name="Energy Retained",
                )
            ]
        )
        apply_dark_theme(fig_energy, title="MHA Energy Retained per Block")
        # Target threshold line
        fig_energy.add_hline(y=97.0, line_dash="dash", line_color="#f78166", annotation_text="Target threshold (97%)")
        fig_energy.update_layout(xaxis_title="Block Index", yaxis_title="Energy Retained (%)", yaxis_range=[90, 100.5])
        st.plotly_chart(fig_energy, use_container_width=True)

with col_right:
    # 3. MLP Dimension Reduction
    if "original_mlp_dimension" in df_layers.columns and "pruned_mlp_dimension" in df_layers.columns:
        fig_mlp = go.Figure(
            data=[
                go.Bar(
                    x=df_layers["block_index"],
                    y=df_layers["original_mlp_dimension"],
                    name="Original",
                    marker_color="#58a6ff",
                ),
                go.Bar(
                    x=df_layers["block_index"],
                    y=df_layers["pruned_mlp_dimension"],
                    name="Pruned (OFP)",
                    marker_color="#3fb950",
                ),
            ]
        )
        apply_dark_theme(fig_mlp, title="MLP Hidden Dimension Reduction per Block")
        fig_mlp.update_layout(barmode="group", xaxis_title="Block Index", yaxis_title="Neurons")
        st.plotly_chart(fig_mlp, use_container_width=True)

    # 4. Reconstruction Error vs Feature Drift
    if "reconstruction_error" in df_layers.columns:
        fig_err = go.Figure(
            data=[
                go.Scatter(
                    x=df_layers["block_index"],
                    y=df_layers["reconstruction_error"],
                    mode="lines+markers",
                    line=dict(color="#f85149", width=2),
                    marker=dict(size=8),
                    name="MLP Recon Error",
                )
            ]
        )
        apply_dark_theme(fig_err, title="MLP Layer Reconstruction Error")
        fig_err.update_layout(xaxis_title="Block Index", yaxis_title="MSE Reconstruction Error")
        st.plotly_chart(fig_err, use_container_width=True)

# ── Table ──
st.markdown("### Block-by-Block Dimension Summary")

summary_table = []
total_orig_params = 0
total_pruned_params = 0

for _, row in df_layers.iterrows():
    orig_params = row.get("original_parameters", 0)
    pruned_params = row.get("pruned_parameters", 0)
    saved_params = orig_params - pruned_params
    saved_pct = (saved_params / orig_params * 100) if orig_params else 0
    
    total_orig_params += orig_params
    total_pruned_params += pruned_params

    summary_table.append({
        "Block": int(row["block_index"]),
        "Orig MHA Rank": int(row.get("original_attention_rank", default_embed)),
        "Pruned MHA Rank": int(row.get("pruned_attention_rank", default_embed)),
        "Orig MLP Dim": int(row.get("original_mlp_dimension", default_mlp)),
        "Pruned MLP Dim": int(row.get("pruned_mlp_dimension", default_mlp)),
        "Orig Parameters": fmt_params(orig_params),
        "Pruned Parameters": fmt_params(pruned_params),
        "Saved %": f"{saved_pct:.1f}%",
        "Compression": f"{row.get('compression_ratio', 1.0):.3f}×",
    })

# Add total row
total_saved = total_orig_params - total_pruned_params
total_saved_pct = (total_saved / total_orig_params * 100) if total_orig_params else 0

st.dataframe(
    pd.DataFrame(summary_table),
    use_container_width=True,
    hide_index=True,
)

st.markdown(
    f"""
    <div style='background:rgba(88, 166, 255, 0.08); border: 1px solid rgba(88, 166, 255, 0.2); border-radius: 8px; padding: 1rem; margin-top: 1rem;'>
      <strong>Global Parameter Savings inside Transformer Blocks:</strong><br>
      • Original Block Parameters: <strong>{fmt_params(total_orig_params)}</strong><br>
      • Pruned Block Parameters: <strong>{fmt_params(total_pruned_params)}</strong><br>
      • Block Parameters Saved: <strong style='color:#3fb950;'>{fmt_params(total_saved)} ({total_saved_pct:.2f}% reduction)</strong>
    </div>
    """,
    unsafe_allow_html=True,
)

# ── Config ──
st.markdown("<br>", unsafe_allow_html=True)
st.markdown("### OFP Stage Hyperparameters")
ofp_cfg = run_data.config.get("ofp", {})
cols = st.columns(4)
with cols[0]:
    st.info(f"**MLP Target Dimension:** {ofp_cfg.get('mlp_target', 'uniform')}")
with cols[1]:
    st.info(f"**Dimension Alignment:** {ofp_cfg.get('align_to', 8)}")
with cols[2]:
    st.info(f"**Least Squares Strategy:** {ofp_cfg.get('w2_strategy', 'optimize')}")
with cols[3]:
    st.info(f"**Calibration Sampling:** {ofp_cfg.get('sampling', 'random')}")
