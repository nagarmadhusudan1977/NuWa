"""
13_🔭_Research_Analytics.py  —  NuWa Research Analytics
Deep scientific analysis: prediction flips, per-class accuracy, margin analysis,
layer importance correlations, SKP uniformity, calibration statistics.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── sys.path: ensure project root is importable ──────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy import stats as scipy_stats

from dashboard.backend.experiment_store import (
    discover_runs,
    load_prediction_results,
    load_run,
)
from dashboard.components.chart_theme import apply_dark_theme

# ── Page config (MUST be first Streamlit call) ────────────────────────────────
st.set_page_config(
    page_title="Research Analytics",
    page_icon="🔭",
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
      <p class="page-title">🔭 Research Analytics</p>
      <p class="page-subtitle">Deep scientific insights — prediction behaviour, layer correlations, SKP uniformity</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m = run_data.metrics
layer_stats = run_data.layer_stats
skp_df = run_data.skp_beta_df
cfg = run_data.config

# ═════════════════════════════════════════════════════════════════════════════
# 1. PREDICTION FLIP ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("## 🔄 Prediction Flip Analysis")

pred_results = load_prediction_results(run_info.run_id) if run_info.has_prediction_results else None

if pred_results:
    agreements = 0
    vb_only = 0
    ve_only = 0
    both_wrong = 0

    class_vb_correct: dict[int, int] = {}
    class_vb_total: dict[int, int] = {}
    class_ve_correct: dict[int, int] = {}
    class_ve_total: dict[int, int] = {}
    class_flips: dict[int, int] = {}

    for sample in pred_results:
        label = int(sample.get("label", -1))
        vb_pred = int(sample.get("v_b_top1", -2))
        ve_pred = int(sample.get("v_e_top1", -3))
        vb_correct = vb_pred == label
        ve_correct = ve_pred == label

        class_vb_total[label] = class_vb_total.get(label, 0) + 1
        class_ve_total[label] = class_ve_total.get(label, 0) + 1
        if vb_correct:
            class_vb_correct[label] = class_vb_correct.get(label, 0) + 1
        if ve_correct:
            class_ve_correct[label] = class_ve_correct.get(label, 0) + 1

        if vb_correct and ve_correct:
            agreements += 1
        elif vb_correct and not ve_correct:
            vb_only += 1
            class_flips[label] = class_flips.get(label, 0) + 1
        elif not vb_correct and ve_correct:
            ve_only += 1
        else:
            both_wrong += 1

    col1, col2 = st.columns([1, 1])

    with col1:
        labels = ["Both Correct", "Base Only Correct", "Pruned Better", "Both Wrong"]
        values = [agreements, vb_only, ve_only, both_wrong]
        colors = ["#3fb950", "#f85149", "#58a6ff", "#6e7681"]

        fig_pie = go.Figure(go.Pie(
            labels=labels,
            values=values,
            marker=dict(colors=colors),
            textinfo="label+percent",
            hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
        ))
        apply_dark_theme(fig_pie, title="Prediction Agreement  (v_b  vs  v_e)", height=380)
        st.plotly_chart(fig_pie, use_container_width=True)

    with col2:
        # Classes with highest flip rate
        flip_df_rows = []
        for cls_id, n_flips in class_flips.items():
            total = class_vb_total.get(cls_id, 1)
            flip_df_rows.append({
                "Class ID": cls_id,
                "Flips": n_flips,
                "Total Samples": total,
                "Flip Rate (%)": round(n_flips / total * 100, 1),
            })
        if flip_df_rows:
            flip_df = pd.DataFrame(flip_df_rows).sort_values("Flip Rate (%)", ascending=False).head(15)
            st.markdown("**Classes with Highest Flip Rate** (v_b correct → v_e wrong)")
            st.dataframe(flip_df, use_container_width=True, hide_index=True)
        else:
            st.info("No prediction flips detected.")

    # ── Per-class accuracy heatmap ────────────────────────────────────────
    st.markdown("## 📊 Per-Class Accuracy Analysis")

    classes_sorted = sorted(class_vb_total.keys())
    vb_accs = [
        class_vb_correct.get(c, 0) / class_vb_total.get(c, 1) * 100
        for c in classes_sorted
    ]
    ve_accs = [
        class_ve_correct.get(c, 0) / class_ve_total.get(c, 1) * 100
        for c in classes_sorted
    ]

    col3, col4 = st.columns([2, 1])
    with col3:
        fig_heat = go.Figure(go.Heatmap(
            z=[vb_accs, ve_accs],
            x=[str(c) for c in classes_sorted],
            y=["Base (v_b)", "Pruned (v_e)"],
            colorscale="RdYlGn",
            zmin=0,
            zmax=100,
            hovertemplate="Class %{x}<br>%{y}: %{z:.1f}%<extra></extra>",
            colorbar=dict(title="Top-1 Acc (%)", tickfont=dict(color="#8b949e")),
        ))
        apply_dark_theme(fig_heat, title="Per-Class Top-1 Accuracy Heatmap (Classes × Models)", height=280)
        fig_heat.update_xaxes(showticklabels=False, title_text="Class ID")
        st.plotly_chart(fig_heat, use_container_width=True)

    with col4:
        fig_hist = go.Figure()
        fig_hist.add_trace(go.Histogram(
            x=vb_accs, name="Base (v_b)", nbinsx=20,
            marker_color="#58a6ff", opacity=0.75,
        ))
        fig_hist.add_trace(go.Histogram(
            x=ve_accs, name="Pruned (v_e)", nbinsx=20,
            marker_color="#3fb950", opacity=0.75,
        ))
        fig_hist.update_layout(barmode="overlay")
        apply_dark_theme(fig_hist, title="Per-Class Accuracy Distribution", height=280)
        fig_hist.update_xaxes(title_text="Accuracy (%)")
        fig_hist.update_yaxes(title_text="Class Count")
        st.plotly_chart(fig_hist, use_container_width=True)

    # ── Margin Analysis ───────────────────────────────────────────────────
    st.markdown("## 📐 Confidence Margin Analysis")
    st.caption("Margin = top-1 probability − top-2 probability (confidence gap)")

    vb_margins = []
    ve_margins = []
    for sample in pred_results:
        vb_probs = sample.get("v_b_probs", [])
        ve_probs = sample.get("v_e_probs", [])
        if len(vb_probs) >= 2:
            sorted_vb = sorted(vb_probs, reverse=True)
            vb_margins.append(sorted_vb[0] - sorted_vb[1])
        if len(ve_probs) >= 2:
            sorted_ve = sorted(ve_probs, reverse=True)
            ve_margins.append(sorted_ve[0] - sorted_ve[1])

    if vb_margins and ve_margins:
        col5, col6 = st.columns([2, 1])
        with col5:
            fig_box = go.Figure()
            fig_box.add_trace(go.Box(
                y=vb_margins, name="Base (v_b)",
                marker_color="#58a6ff",
                boxmean="sd",
            ))
            fig_box.add_trace(go.Box(
                y=ve_margins, name="Pruned (v_e)",
                marker_color="#3fb950",
                boxmean="sd",
            ))
            apply_dark_theme(fig_box, title="Confidence Margin Distribution", height=360)
            fig_box.update_yaxes(title_text="Margin (top1 − top2 prob)")
            st.plotly_chart(fig_box, use_container_width=True)

        with col6:
            mean_vb = float(np.mean(vb_margins))
            mean_ve = float(np.mean(ve_margins))
            margin_delta = mean_ve - mean_vb
            delta_pct = margin_delta / mean_vb * 100 if mean_vb > 0 else 0.0

            sig_decrease = sum(
                1 for vb, ve in zip(vb_margins, ve_margins) if (vb - ve) > 0.1
            )

            st.metric("Mean Margin — Base", f"{mean_vb:.4f}")
            st.metric("Mean Margin — Pruned", f"{mean_ve:.4f}",
                      delta=f"{margin_delta:+.4f} ({delta_pct:+.1f}%)")
            st.metric("Samples with Margin Drop >0.10",
                      f"{sig_decrease}",
                      delta=f"{sig_decrease / len(vb_margins) * 100:.1f}% of total",
                      delta_color="inverse")
    else:
        st.info("Probability vectors not available in prediction_results — margin analysis skipped.")

else:
    # Fallback: compute what we can from flat metrics
    st.info(
        "prediction_results.json not found for this run. "
        "Showing aggregate metric comparison only."
    )
    v_b_top1 = m.get("v_b_top1_accuracy")
    v_e_top1 = m.get("v_e_top1_accuracy")
    if v_b_top1 is not None and v_e_top1 is not None:
        vb_pct = v_b_top1 * 100 if v_b_top1 <= 1.0 else v_b_top1
        ve_pct = v_e_top1 * 100 if v_e_top1 <= 1.0 else v_e_top1
        delta = ve_pct - vb_pct
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Base Top-1", f"{vb_pct:.2f}%")
        col_b.metric("Pruned Top-1", f"{ve_pct:.2f}%", delta=f"{delta:+.2f}pp")
        col_c.metric("Accuracy Retained", f"{ve_pct / vb_pct * 100:.2f}%")

# ═════════════════════════════════════════════════════════════════════════════
# 2. LAYER IMPORTANCE CORRELATION
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("## 🔗 Layer Importance Correlation")

if layer_stats:
    blocks = [ls["block_index"] for ls in layer_stats]
    comp_ratios = [ls.get("compression_ratio", 1.0) for ls in layer_stats]
    recon_errors = [ls.get("reconstruction_error", 0.0) for ls in layer_stats]
    energy_retained = [ls.get("energy_retained", 1.0) for ls in layer_stats]

    col7, col8 = st.columns(2)

    with col7:
        # Pearson correlation
        if len(comp_ratios) > 2:
            r, p = scipy_stats.pearsonr(comp_ratios, recon_errors)
        else:
            r, p = 0.0, 1.0

        fig_scatter = go.Figure()
        fig_scatter.add_trace(go.Scatter(
            x=comp_ratios,
            y=recon_errors,
            mode="markers+text",
            text=[f"B{b}" for b in blocks],
            textposition="top center",
            textfont=dict(size=9, color="#8b949e"),
            marker=dict(
                color=comp_ratios,
                colorscale="Viridis",
                size=10,
                showscale=True,
                colorbar=dict(title="Compression", tickfont=dict(color="#8b949e")),
            ),
            hovertemplate="Block %{text}<br>Compression: %{x:.3f}×<br>Recon Error: %{y:.5f}<extra></extra>",
        ))
        apply_dark_theme(
            fig_scatter,
            title=f"Does more compression cause higher reconstruction error?  (r={r:.3f}, p={p:.3f})",
            height=400,
        )
        fig_scatter.update_xaxes(title_text="Compression Ratio (×)")
        fig_scatter.update_yaxes(title_text="Reconstruction Error")
        st.plotly_chart(fig_scatter, use_container_width=True)

        if abs(r) > 0.6:
            st.success(f"Strong correlation detected (r = {r:.3f}). Compression strongly predicts reconstruction error.")
        elif abs(r) > 0.3:
            st.warning(f"Moderate correlation (r = {r:.3f}).")
        else:
            st.info(f"Weak correlation (r = {r:.3f}). Reconstruction error is largely independent of compression.")

    with col8:
        # Energy vs Reconstruction Error with trend line
        if len(energy_retained) > 2:
            slope, intercept, r_e, _, _ = scipy_stats.linregress(energy_retained, recon_errors)
            x_trend = np.linspace(min(energy_retained), max(energy_retained), 60)
            y_trend = slope * x_trend + intercept
        else:
            x_trend, y_trend = [], []
            r_e = 0.0

        fig_en = go.Figure()
        fig_en.add_trace(go.Scatter(
            x=energy_retained,
            y=recon_errors,
            mode="markers+text",
            text=[f"B{b}" for b in blocks],
            textposition="top center",
            textfont=dict(size=9, color="#8b949e"),
            marker=dict(color="#bc8cff", size=9),
            name="Layers",
            hovertemplate="Block %{text}<br>Energy Retained: %{x:.4f}<br>Recon Error: %{y:.5f}<extra></extra>",
        ))
        if len(x_trend) > 0:
            fig_en.add_trace(go.Scatter(
                x=x_trend.tolist(),
                y=y_trend.tolist(),
                mode="lines",
                line=dict(color="#f78166", dash="dash", width=1.5),
                name=f"Trend (r={r_e:.3f})",
                hoverinfo="skip",
            ))
        apply_dark_theme(fig_en, title="Energy Retained vs Reconstruction Error", height=400)
        fig_en.update_xaxes(title_text="Energy Retained")
        fig_en.update_yaxes(title_text="Reconstruction Error")
        st.plotly_chart(fig_en, use_container_width=True)
else:
    st.info("Layer statistics not available for this run — layer correlation charts skipped.")

# ═════════════════════════════════════════════════════════════════════════════
# 3. SKP UNIFORMITY ANALYSIS
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("## ⚖️ SKP Uniformity Analysis")

if skp_df is not None and not skp_df.empty:
    last_step = int(skp_df["step"].max())
    final_df = skp_df[skp_df["step"] == last_step].copy().sort_values("layer")

    pct_values = final_df["pct_retained"].values
    std_pct = float(np.std(pct_values))
    mean_pct = float(np.mean(pct_values))

    if std_pct < 3.0:
        uniformity_class = "Uniform"
        badge_color = "#3fb950"
    elif std_pct < 8.0:
        uniformity_class = "Mildly layer-aware"
        badge_color = "#d29922"
    else:
        uniformity_class = "Strongly layer-aware"
        badge_color = "#f85149"

    col9, col10, col11 = st.columns(3)
    col9.metric("Final Step", str(last_step))
    col10.metric("Mean % Retained", f"{mean_pct:.1f}%")
    col11.metric("Std Dev across Layers", f"{std_pct:.2f}%")

    st.markdown(
        f'<span class="stage-badge" style="background:rgba(88,166,255,0.15);color:{badge_color};'
        f'border:1px solid {badge_color}88;font-size:0.9rem;padding:0.3rem 1rem;">'
        f'Pruning Pattern: {uniformity_class}</span>',
        unsafe_allow_html=True,
    )

    col12, col13 = st.columns([3, 1])

    with col12:
        bar_colors = [
            "#3fb950" if v >= mean_pct else "#f85149"
            for v in final_df["pct_retained"].tolist()
        ]
        fig_unif = go.Figure(go.Bar(
            x=final_df["layer"].tolist(),
            y=final_df["pct_retained"].tolist(),
            marker_color=bar_colors,
            hovertemplate="Layer %{x}<br>%{y:.2f}% retained<extra></extra>",
        ))
        fig_unif.add_hline(
            y=mean_pct, line_dash="dash", line_color="#58a6ff",
            annotation_text=f"Mean {mean_pct:.1f}%",
            annotation_font_color="#58a6ff",
        )
        apply_dark_theme(fig_unif, title="SKP Neuron Retention at Final Step (sorted by layer)", height=360)
        fig_unif.update_xaxes(title_text="Transformer Block")
        fig_unif.update_yaxes(title_text="Neurons Retained (%)")
        st.plotly_chart(fig_unif, use_container_width=True)

    with col13:
        # Early vs late block comparison
        n_layers = len(final_df)
        half = n_layers // 2
        early = final_df.head(half)["pct_retained"].mean()
        late = final_df.tail(half)["pct_retained"].mean()
        st.markdown("**Early vs Late Blocks**")
        st.metric(f"Early blocks (0–{half-1})", f"{early:.1f}%")
        st.metric(f"Late blocks ({half}–{n_layers-1})", f"{late:.1f}%",
                  delta=f"{late - early:+.1f}pp vs early")
        st.caption(
            "Positive delta means later layers retain more neurons (common in DeiT)."
        )
else:
    st.info("SKP beta evolution CSV not available for this run.")

# ═════════════════════════════════════════════════════════════════════════════
# 4. CALIBRATION STATISTICS
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("## 🎛️ Calibration Statistics")

calib_used = m.get("calibration_samples_used")
calib_requested = cfg.get("ofp", {}).get("calibration_samples")
train_samples = m.get("dataset_train_samples")
eval_samples = m.get("dataset_evaluation_samples")
selected_classes = m.get("dataset_selected_classes")

calib_cols = st.columns(4)
calib_cols[0].metric(
    "Calibration Samples Used",
    str(calib_used) if calib_used is not None else "—",
)
calib_cols[1].metric(
    "Calibration Samples Requested",
    str(calib_requested) if calib_requested is not None else "—",
)
calib_cols[2].metric(
    "Training Samples",
    f"{train_samples:,}" if train_samples is not None else "—",
)
calib_cols[3].metric(
    "Evaluation Samples",
    f"{eval_samples:,}" if eval_samples is not None else "—",
)

if calib_used is not None and calib_requested is not None and calib_requested > 0:
    efficiency = calib_used / calib_requested * 100
    st.metric(
        "Sampling Efficiency",
        f"{efficiency:.1f}%",
        help="Ratio of samples actually used vs requested (may differ due to dataset size).",
    )

if selected_classes is not None:
    st.info(f"Sub-task uses **{selected_classes} classes** (ImageNet subset).")

if not any([calib_used, train_samples, eval_samples]):
    st.info(
        "Calibration statistics are not stored in metrics.json for this run. "
        "They are available in the experiment config: "
        f"calibration_samples = {calib_requested or '—'}."
    )
