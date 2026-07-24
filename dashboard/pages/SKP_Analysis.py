"""SKP Analysis — Sparse Kernel Pruning beta evolution and loss tracking.

Page 06 of the NuWa Research Platform dashboard.
Shows SKP training loss curve, beta evolution per layer, neuron retention
heatmap, and final layer retention summary from a real run.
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
    page_title="SKP Analysis",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS injection ──────────────────────────────────────────────────────
_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS_PATH.exists():
    with _CSS_PATH.open("r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard.backend.experiment_store import discover_runs, load_run
from dashboard.components.header import render_header, render_section_header
from dashboard.components.metric_card import render_metric_card
from dashboard.components.chart_theme import apply_dark_theme
from dashboard.utils.formatting import fmt_pct, fmt_duration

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

m = run_data.metrics
has_skp_csv = run_data.info.has_skp_csv
skp_df: pd.DataFrame | None = run_data.skp_beta_df

# ── Header ─────────────────────────────────────────────────────────────
render_header(
    "SKP Analysis",
    subtitle="Sparse Kernel Pruning — beta evolution, neuron retention, and training dynamics.",
    icon="🧬",
    badge=run_info.experiment,
    badge_color="#58a6ff",
)

if not has_skp_csv:
    st.warning("No SKP beta evolution CSV data available for this run. Showing loss curve only.")

# ── SKP Loss Curve ─────────────────────────────────────────────────────
render_section_header("SKP Training Loss", color="#58a6ff")

loss_curve = m.get("skp_loss_curve", [])

if loss_curve and isinstance(loss_curve, list) and len(loss_curve) > 0:
    steps = list(range(len(loss_curve)))
    fig_loss = go.Figure()
    fig_loss.add_trace(go.Scatter(
        x=steps,
        y=loss_curve,
        mode="lines",
        name="SKP Loss",
        line=dict(color="#58a6ff", width=2.5),
        fill="tozeroy",
        fillcolor="rgba(88,166,255,0.08)",
        hovertemplate="Step: %{x}<br>Loss: %{y:.6f}<extra></extra>",
    ))
    apply_dark_theme(fig_loss, title="SKP Training Loss Curve", height=380)
    fig_loss.update_xaxes(title_text="Training Step")
    fig_loss.update_yaxes(title_text="Loss")
    st.plotly_chart(fig_loss, use_container_width=True)
else:
    st.info("No SKP loss curve data found in this run's metrics.")

# ── Early exit if no CSV data ──────────────────────────────────────────
if not has_skp_csv or skp_df is None or skp_df.empty:
    st.info("No SKP beta evolution CSV to display further charts.")
    st.stop()

# Validate required columns
required_cols = {"step", "layer", "mean_beta", "mean_sigmoid", "neurons_retained", "total_neurons", "pct_retained"}
missing_cols = required_cols - set(skp_df.columns)
if missing_cols:
    st.warning(f"SKP CSV is missing columns: {missing_cols}. Some charts may not render.")

# ── Beta Evolution ─────────────────────────────────────────────────────
render_section_header("Beta Evolution per Layer", color="#bc8cff")

if "step" in skp_df.columns and "layer" in skp_df.columns and "mean_beta" in skp_df.columns:
    unique_steps = sorted(skp_df["step"].unique().tolist())

    if len(unique_steps) == 0:
        st.info("No training steps found in the SKP CSV.")
    else:
        selected_step = st.select_slider(
            "Training Step",
            options=unique_steps,
            value=unique_steps[-1],
            key="skp_step_slider",
        )

        step_df = skp_df[skp_df["step"] == selected_step].sort_values("layer")
        layers = step_df["layer"].tolist()
        betas  = step_df["mean_beta"].tolist()

        # Color: positive beta = blue, negative beta = red
        bar_colors = ["#58a6ff" if b >= 0 else "#f85149" for b in betas]

        fig_beta = go.Figure(go.Bar(
            x=layers,
            y=betas,
            marker_color=bar_colors,
            marker_line_color="rgba(0,0,0,0.3)",
            marker_line_width=1,
            hovertemplate="Layer %{x}<br>Mean Beta: %{y:.4f}<extra></extra>",
        ))
        apply_dark_theme(
            fig_beta,
            title=f"Mean Beta per Layer at Step {selected_step}",
            height=360,
        )
        fig_beta.update_xaxes(title_text="Layer Index", dtick=1)
        fig_beta.update_yaxes(title_text="Mean Beta")
        # Add zero reference line
        fig_beta.add_hline(y=0.0, line_color="#6e7681", line_dash="dot", line_width=1)
        st.plotly_chart(fig_beta, use_container_width=True)

        # Show sigmoid at selected step as well
        if "mean_sigmoid" in skp_df.columns:
            sigmoids = step_df["mean_sigmoid"].tolist()
            fig_sig = go.Figure(go.Bar(
                x=layers,
                y=sigmoids,
                marker_color="#bc8cff",
                marker_line_color="rgba(0,0,0,0.3)",
                marker_line_width=1,
                hovertemplate="Layer %{x}<br>Mean Sigmoid: %{y:.4f}<extra></extra>",
            ))
            apply_dark_theme(
                fig_sig,
                title=f"Mean Sigmoid (Gate Activation) per Layer at Step {selected_step}",
                height=320,
            )
            fig_sig.update_xaxes(title_text="Layer Index", dtick=1)
            fig_sig.update_yaxes(title_text="Mean Sigmoid", range=[0, 1])
            fig_sig.add_hline(y=0.5, line_color="#6e7681", line_dash="dot", line_width=1,
                              annotation_text="0.5 threshold")
            st.plotly_chart(fig_sig, use_container_width=True)
else:
    st.info("Required columns (step, layer, mean_beta) not found in the SKP CSV.")

# ── Neuron Retention Heatmap ───────────────────────────────────────────
render_section_header("Neuron Retention Heatmap (All Steps)", color="#3fb950")

if "step" in skp_df.columns and "layer" in skp_df.columns and "pct_retained" in skp_df.columns:
    unique_steps_all = sorted(skp_df["step"].unique().tolist())
    unique_layers_all = sorted(skp_df["layer"].unique().tolist())

    if len(unique_steps_all) > 1:
        try:
            pivot = skp_df.pivot_table(
                index="step", columns="layer", values="pct_retained", aggfunc="mean"
            )
            pivot = pivot.reindex(sorted(pivot.index.tolist()))

            # Normalize to [0, 1.0] range if data is on [0, 100] scale
            if pivot.values.max() > 1.0:
                pivot = pivot / 100.0

            import plotly.express as px
            fig_heat = px.imshow(
                pivot.values,
                x=[str(c) for c in pivot.columns.tolist()],
                y=[str(r) for r in pivot.index.tolist()],
                color_continuous_scale="RdYlGn",
                zmin=0.0,
                zmax=1.0,
                aspect="auto",
                labels={"x": "Layer", "y": "Training Step", "color": "Retention %"},
            )
            apply_dark_theme(fig_heat, title="Neuron Retention (%) — All Steps × All Layers", height=400)
            fig_heat.update_coloraxes(
                colorbar=dict(
                    title="Retention",
                    tickformat=".0%",
                    tickfont=dict(color="#8b949e"),
                    title_font=dict(color="#8b949e"),
                )
            )
            st.plotly_chart(fig_heat, use_container_width=True)
        except Exception as e:
            st.warning(f"Could not build retention heatmap: {e}")
    else:
        st.info("Only one training step recorded — heatmap requires multiple steps.")
else:
    st.info("Required columns (step, layer, pct_retained) not found for heatmap.")

# ── Final Neuron Retention ─────────────────────────────────────────────
render_section_header("Final Neuron Retention per Layer", color="#d29922")

if "step" in skp_df.columns and "layer" in skp_df.columns and "neurons_retained" in skp_df.columns and "total_neurons" in skp_df.columns:
    max_step = skp_df["step"].max()
    final_df = skp_df[skp_df["step"] == max_step].sort_values("layer")

    if not final_df.empty:
        layers_f   = final_df["layer"].tolist()
        retained_f = final_df["neurons_retained"].tolist()
        total_f    = final_df["total_neurons"].tolist()
        pct_f      = final_df["pct_retained"].tolist() if "pct_retained" in final_df.columns else [
            r / t if t > 0 else 0.0 for r, t in zip(retained_f, total_f)
        ]

        fig_ret = go.Figure()
        fig_ret.add_trace(go.Bar(
            x=layers_f,
            y=total_f,
            name="Total Neurons",
            marker_color="#30363d",
            hovertemplate="Layer %{x}<br>Total: %{y}<extra>Total</extra>",
        ))
        fig_ret.add_trace(go.Bar(
            x=layers_f,
            y=retained_f,
            name="Retained Neurons",
            marker_color="#3fb950",
            text=[f"{p*100:.1f}%" if p <= 1.0 else f"{p:.1f}%" for p in pct_f],
            textposition="outside",
            hovertemplate="Layer %{x}<br>Retained: %{y}<br>Pct: %{text}<extra>Retained</extra>",
        ))
        fig_ret.update_layout(barmode="overlay")
        apply_dark_theme(fig_ret, title=f"Neuron Retention at Final Step ({max_step})", height=380)
        fig_ret.update_xaxes(title_text="Layer Index", dtick=1)
        fig_ret.update_yaxes(title_text="Neuron Count")
        st.plotly_chart(fig_ret, use_container_width=True)

        # ── Summary Statistics ─────────────────────────────────────────
        render_section_header("Retention Summary Statistics", color="#58a6ff")

        pct_arr = np.array([p if p <= 1.0 else p / 100.0 for p in pct_f], dtype=float)
        mean_ret   = float(np.mean(pct_arr))
        std_ret    = float(np.std(pct_arr))
        min_idx    = int(np.argmin(pct_arr))
        max_idx    = int(np.argmax(pct_arr))

        sc1, sc2, sc3, sc4 = st.columns(4)
        with sc1:
            render_metric_card(
                label="Mean Retention (Final Step)",
                value=f"{mean_ret * 100:.1f}%",
                icon="📊",
                color="#3fb950",
            )
        with sc2:
            render_metric_card(
                label="Most-Pruned Layer",
                value=f"Layer {layers_f[min_idx]}",
                delta=f"{pct_arr[min_idx]*100:.1f}% retained",
                delta_positive=False,
                icon="✂️",
                color="#f85149",
            )
        with sc3:
            render_metric_card(
                label="Least-Pruned Layer",
                value=f"Layer {layers_f[max_idx]}",
                delta=f"{pct_arr[max_idx]*100:.1f}% retained",
                delta_positive=True,
                icon="🛡️",
                color="#58a6ff",
            )
        with sc4:
            render_metric_card(
                label="Retention Uniformity (StdDev)",
                value=f"{std_ret * 100:.2f}%",
                icon="📐",
                color="#d29922",
            )
    else:
        st.info("No data found at the final training step.")
else:
    st.info("Required neuron count columns not found in SKP CSV.")

st.markdown("<br>", unsafe_allow_html=True)
