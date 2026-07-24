"""Head Focus Analysis — Target class suppression and bias injection overview.

Page 07 of the NuWa Research Platform dashboard.
Shows Head Focus configuration, sub-task class targeting, logit
suppression visualisation, and prediction confidence comparison.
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
    page_title="Head Focus",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS injection ──────────────────────────────────────────────────────
_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS_PATH.exists():
    with _CSS_PATH.open("r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

import pandas as pd
import plotly.graph_objects as go

from dashboard.backend.experiment_store import discover_runs, load_run, load_prediction_results
from dashboard.backend.paths import runs_root
from dashboard.components.header import render_header, render_section_header
from dashboard.components.metric_card import render_metric_card
from dashboard.components.chart_theme import apply_dark_theme
from dashboard.utils.formatting import fmt_duration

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
cfg = run_data.config

# ── Header ─────────────────────────────────────────────────────────────
render_header(
    "Head Focus Analysis",
    subtitle="Logit bias injection for sub-task targeting — class suppression and focus visualisation.",
    icon="🎯",
    badge=run_info.experiment,
    badge_color="#bc8cff",
)

# ── Head Focus Config ──────────────────────────────────────────────────
render_section_header("Head Focus Configuration", color="#bc8cff")

hf_cfg: dict = cfg.get("head_focus", {}) or {}
hf_enabled     = hf_cfg.get("enabled", False)
non_target_bias = hf_cfg.get("non_target_bias", -1e9)
sub_task_name   = (
    cfg.get("dataset", {}).get("sub_task", "")
    or hf_cfg.get("sub_task", "")
    or run_info.sub_task
    or "—"
)

c1, c2, c3 = st.columns(3)
with c1:
    render_metric_card(
        label="Head Focus Enabled",
        value="✅ Yes" if hf_enabled else "❌ No",
        icon="🎯",
        color="#bc8cff" if hf_enabled else "#6e7681",
    )
with c2:
    render_metric_card(
        label="Non-Target Logit Bias",
        value=f"{float(non_target_bias):.0e}" if non_target_bias is not None else "—",
        icon="⚡",
        color="#f85149",
    )
with c3:
    render_metric_card(
        label="Sub-Task",
        value=sub_task_name if sub_task_name and sub_task_name != "—" else "Full ImageNet",
        icon="🏷️",
        color="#bc8cff",
    )

if not hf_enabled:
    st.info("Head Focus was not enabled for this run. No logit suppression was applied.")

st.markdown("<br>", unsafe_allow_html=True)

# ── Sub-task Class Information ─────────────────────────────────────────
render_section_header("Sub-Task Class Targeting", color="#bc8cff")

# Try to load the sub-task class file from various canonical locations
target_class_ids: list[int] = []
_class_file_candidates: list[Path] = []

if sub_task_name and sub_task_name not in ("—", "Full ImageNet"):
    root = runs_root()
    parts = run_info.run_id.split("/")
    run_dir = root / parts[0] / parts[1] if len(parts) == 2 else None

    # Possible paths for the class ID list
    sub_task_file = cfg.get("dataset", {}).get("sub_task_file")
    _class_file_candidates = []
    if sub_task_file:
        _class_file_candidates.append(Path(sub_task_file))
    _class_file_candidates += [
        Path(_PROJECT_ROOT) / "data" / "sub_task" / "imagenet" / f"{sub_task_name}.txt",
        Path(_PROJECT_ROOT) / "data" / "subtasks" / f"{sub_task_name}.txt",
        Path(_PROJECT_ROOT) / "data" / "subtasks" / f"{sub_task_name}_classes.txt",
        Path(_PROJECT_ROOT) / "nuwa" / "subtasks" / f"{sub_task_name}.txt",
        Path(_PROJECT_ROOT) / f"{sub_task_name}.txt",
    ]
    if run_dir:
        _class_file_candidates += [
            run_dir / "subtask_classes.txt",
            run_dir / f"{sub_task_name}.txt",
        ]

    for candidate in _class_file_candidates:
        if candidate.exists():
            try:
                lines = candidate.read_text(encoding="utf-8").strip().splitlines()
                target_class_ids = [int(l.strip()) for l in lines if l.strip().isdigit()]
                break
            except Exception:
                pass

# Fallback: check metrics for class list
if not target_class_ids:
    meta_classes = m.get("dataset_selected_classes")
    # Sometimes stored as list of ints
    if isinstance(meta_classes, list):
        target_class_ids = [int(c) for c in meta_classes]
    elif isinstance(meta_classes, int):
        # Just the count; we can't enumerate without the list
        pass

num_total_classes = 1000  # ImageNet default
num_target = len(target_class_ids) if target_class_ids else (
    int(m["dataset_selected_classes"]) if isinstance(m.get("dataset_selected_classes"), (int, float)) else None
)

col_tc1, col_tc2 = st.columns(2)
with col_tc1:
    render_metric_card(
        label="Target Classes",
        value=str(num_target) if num_target is not None else "—",
        icon="🎯",
        color="#bc8cff",
    )
with col_tc2:
    render_metric_card(
        label="Suppressed Classes",
        value=str(num_total_classes - num_target) if num_target is not None else "—",
        icon="🔇",
        color="#f85149",
    )

if target_class_ids:
    st.markdown(f"**{len(target_class_ids)} target class IDs loaded** — showing first 200:")
    display_ids = target_class_ids[:200]
    df_classes = pd.DataFrame(
        {"Class Index": display_ids, "Type": ["Target"] * len(display_ids)}
    )
    st.dataframe(
        df_classes,
        use_container_width=True,
        hide_index=True,
        height=250,
        column_config={
            "Class Index": st.column_config.NumberColumn("Class Index", format="%d"),
            "Type": st.column_config.TextColumn("Type"),
        },
    )
elif sub_task_name and sub_task_name not in ("—", "Full ImageNet"):
    st.info(
        f"Sub-task class list file not found for '{sub_task_name}'. "
        f"Checked: {[str(p) for p in _class_file_candidates[:3]]}"
    )
else:
    st.info("No sub-task configured — Head Focus targets all ImageNet classes (no suppression).")

st.markdown("<br>", unsafe_allow_html=True)

# ── Suppression Analysis Chart ─────────────────────────────────────────
render_section_header("Logit Suppression Visualisation", color="#f85149")

st.markdown(
    """
    **Head Focus** injects a large negative bias (`non_target_bias`) to the logits of all
    non-target class output neurons, effectively suppressing them before softmax.
    Target classes receive a bias of **0** (no change). This operation takes <1 ms.
    """,
    unsafe_allow_html=False,
)

# Only draw the suppression chart if we have class IDs and the count is manageable
MAX_CLASSES_FOR_CHART = 200

if target_class_ids and len(target_class_ids) <= MAX_CLASSES_FOR_CHART:
    target_set = set(target_class_ids)
    all_class_idx = list(range(num_total_classes))
    bias_vals = [0.0 if i in target_set else float(non_target_bias) for i in all_class_idx]
    colors_sup = ["#bc8cff" if i in target_set else "#f85149" for i in all_class_idx]

    # Show only target + a sample of non-target for readability
    sampled_idx = list(target_set)
    # Add non-target neighbours
    for ci in range(num_total_classes):
        if ci not in target_set and len(sampled_idx) < 300:
            sampled_idx.append(ci)
    sampled_idx.sort()

    s_x = sampled_idx
    s_y = [bias_vals[i] for i in sampled_idx]
    s_c = [colors_sup[i] for i in sampled_idx]

    fig_sup = go.Figure(go.Bar(
        x=s_x,
        y=s_y,
        marker_color=s_c,
        hovertemplate="Class %{x}<br>Bias: %{y:.1e}<extra></extra>",
    ))
    apply_dark_theme(fig_sup, title="Applied Logit Bias per Class Index", height=340)
    fig_sup.update_xaxes(title_text="Class Index")
    fig_sup.update_yaxes(title_text="Bias Value")
    fig_sup.add_hline(y=0, line_color="#6e7681", line_dash="dot", line_width=1)
    # Legend annotation
    fig_sup.add_annotation(
        x=0.98, y=0.95, xref="paper", yref="paper",
        text="🟣 Target (bias=0)  🔴 Non-target (suppressed)",
        showarrow=False,
        font=dict(color="#8b949e", size=11),
        align="right",
    )
    st.plotly_chart(fig_sup, use_container_width=True)

elif target_class_ids and len(target_class_ids) > MAX_CLASSES_FOR_CHART:
    st.info(
        f"Sub-task has {len(target_class_ids)} target classes (>{MAX_CLASSES_FOR_CHART}). "
        "Suppression bar chart is disabled for readability — showing theoretical summary instead."
    )
    # Show pie chart summary
    fig_pie = go.Figure(go.Pie(
        labels=["Target Classes (bias=0)", "Suppressed Classes"],
        values=[len(target_class_ids), num_total_classes - len(target_class_ids)],
        marker_colors=["#bc8cff", "#f85149"],
        hovertemplate="%{label}: %{value} classes (%{percent})<extra></extra>",
        hole=0.45,
    ))
    apply_dark_theme(fig_pie, title="Target vs Suppressed Class Distribution", height=340)
    st.plotly_chart(fig_pie, use_container_width=True)

elif hf_enabled and num_target is not None:
    # No class IDs but we have a count — show summary pie
    fig_pie2 = go.Figure(go.Pie(
        labels=["Target Classes (bias=0)", "Suppressed Classes"],
        values=[num_target, max(0, num_total_classes - num_target)],
        marker_colors=["#bc8cff", "#f85149"],
        hovertemplate="%{label}: %{value} classes (%{percent})<extra></extra>",
        hole=0.45,
    ))
    apply_dark_theme(fig_pie2, title="Target vs Suppressed Class Distribution", height=340)
    st.plotly_chart(fig_pie2, use_container_width=True)
else:
    st.info("No suppression chart available — Head Focus not configured or class IDs unavailable.")

st.markdown("<br>", unsafe_allow_html=True)

# ── Logit Distribution from Prediction Results ─────────────────────────
render_section_header("Top-1 Confidence Comparison (v_b vs v_e)", color="#3fb950")

if run_data.info.has_prediction_results:
    pred_results = load_prediction_results(run_info.run_id)

    if pred_results is not None and len(pred_results) > 0:
        # Extract top-1 confidence for v_b and v_e
        vb_conf, ve_conf = [], []
        for sample in pred_results:
            # Each sample may have 'v_b' and 'v_e' sub-dicts with 'top1_conf' or 'confidence'
            vb_info = sample.get("v_b", {})
            ve_info = sample.get("v_e", {})
            vb_c = vb_info.get("top1_conf") or vb_info.get("confidence") or vb_info.get("score")
            ve_c = ve_info.get("top1_conf") or ve_info.get("confidence") or ve_info.get("score")
            if vb_c is not None:
                vb_conf.append(float(vb_c))
            if ve_c is not None:
                ve_conf.append(float(ve_c))

        if vb_conf or ve_conf:
            fig_box = go.Figure()
            if vb_conf:
                fig_box.add_trace(go.Box(
                    y=vb_conf,
                    name="Base Model (v_b)",
                    marker_color="#58a6ff",
                    boxmean="sd",
                    hovertemplate="v_b Confidence: %{y:.4f}<extra></extra>",
                ))
            if ve_conf:
                fig_box.add_trace(go.Box(
                    y=ve_conf,
                    name="Pruned Model (v_e)",
                    marker_color="#3fb950",
                    boxmean="sd",
                    hovertemplate="v_e Confidence: %{y:.4f}<extra></extra>",
                ))
            apply_dark_theme(fig_box, title="Top-1 Confidence Distribution — v_b vs v_e", height=380)
            fig_box.update_yaxes(title_text="Top-1 Confidence Score")
            st.plotly_chart(fig_box, use_container_width=True)

            # Summary
            if vb_conf and ve_conf:
                import statistics
                col_b, col_e = st.columns(2)
                with col_b:
                    render_metric_card(
                        "Median Confidence (v_b)",
                        f"{statistics.median(vb_conf):.4f}",
                        icon="🔵",
                        color="#58a6ff",
                    )
                with col_e:
                    render_metric_card(
                        "Median Confidence (v_e)",
                        f"{statistics.median(ve_conf):.4f}",
                        icon="🟢",
                        color="#3fb950",
                    )
        else:
            st.info(
                "Prediction results exist but confidence values could not be extracted. "
                "Expected keys: 'v_b.top1_conf' and 'v_e.top1_conf' per sample."
            )
    else:
        st.info("Prediction results file is present but empty.")
else:
    st.info(
        "No prediction_results.json found for this run. "
        "Confidence comparison is only available when the pipeline runs full evaluation with per-sample outputs."
    )

# ── Stage Timing ───────────────────────────────────────────────────────
render_section_header("Head Focus Stage Timing", color="#bc8cff")

pipeline_timeline = m.get("pipeline_timeline", {})
hf_timing = pipeline_timeline.get("head_focus", {})
hf_dur = hf_timing.get("duration") if hf_timing else None
hf_mem = hf_timing.get("memory_mb") if hf_timing else None

if hf_dur is not None:
    # Show in microseconds if < 1ms, else ms/s
    if hf_dur < 0.001:
        dur_str = f"{hf_dur * 1_000_000:.1f} µs"
    elif hf_dur < 1.0:
        dur_str = f"{hf_dur * 1000:.2f} ms"
    else:
        dur_str = fmt_duration(hf_dur)

    col_t1, col_t2 = st.columns(2)
    with col_t1:
        render_metric_card(
            label="Head Focus Duration",
            value=dur_str,
            icon="⚡",
            color="#bc8cff",
        )
    with col_t2:
        render_metric_card(
            label="Head Focus Memory",
            value=f"{hf_mem:.1f} MB" if hf_mem is not None else "—",
            icon="🧠",
            color="#bc8cff",
        )
    st.caption(
        "Head Focus is an instantaneous bias-injection operation — "
        "no gradient computation or weight update required."
    )
else:
    st.info("No pipeline timing data found for the Head Focus stage.")

st.markdown("<br>", unsafe_allow_html=True)
