"""
14_📄_Paper_Comparison.py  —  NuWa Paper vs Implementation Comparison
Compare implementation results against published CVPR 2026 NuWa paper benchmarks.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── sys.path: ensure project root is importable ──────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import plotly.graph_objects as go
import streamlit as st

from dashboard.backend.experiment_store import discover_runs, load_run
from dashboard.backend.paper_benchmarks import (
    PAPER_GFLOPS,
    PAPER_HYPERPARAMETERS,
    PAPER_TABLE1_DEIT_BASE,
    compare_with_paper,
    get_paper_metric,
)
from dashboard.components.chart_theme import apply_dark_theme

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Paper Comparison",
    page_icon="📄",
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

m = run_data.metrics
cfg = run_data.config

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown(
    """
    <div class="nuwa-page-header">
      <p class="page-title">Paper vs Implementation Comparison</p>
      <p class="page-subtitle">Reproducing NuWa — Neuron-wise Pruning for Vision Transformers (CVPR 2026)</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ═════════════════════════════════════════════════════════════════════════════
# 1. INTRODUCTION
# ═════════════════════════════════════════════════════════════════════════════
with st.expander("ℹ️ About NuWa & this comparison", expanded=False):
    st.markdown(
        """
        **NuWa** (*Neuron-wise Pruning of Vision Transformers*) is a structured pruning framework
        submitted to CVPR 2026. It combines **SKP** (Soft K-Pruning — learned binary masks) with
        **OFP** (Optimal Feature Projection — SVD-based weight reconstruction) to jointly prune
        attention heads and MLP neurons in DeiT/ViT models.

        This page compares the **implementation results** produced by this run against the
        **published paper values** from *Table 1* of the NuWa manuscript, which reports results
        on ImageNet-1K sub-tasks (25-class and 50-class subsets).

        > **Paper source:** NuWa CVPR 2026 reproduction audit (`docs/reproduction_audit.md`)
        """
    )

# ═════════════════════════════════════════════════════════════════════════════
# 2. HYPERPARAMETER COMPARISON
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("## ⚙️ Hyperparameter Comparison")

hp_rows = []
skp_cfg = cfg.get("skp", {})
ofp_cfg = cfg.get("ofp", {})
exp_cfg = cfg.get("experiment", {})

IMPL_MAP = {
    "skp.steps":                  skp_cfg.get("steps"),
    "skp.batch_size":             skp_cfg.get("batch_size"),
    "skp.lr_mask":                skp_cfg.get("lr_mask"),
    "skp.lr_beta":                skp_cfg.get("lr_beta"),
    "skp.weight_decay":           skp_cfg.get("weight_decay"),
    "skp.beta_init":              skp_cfg.get("beta_init"),
    "ofp.calibration_samples":    ofp_cfg.get("calibration_samples"),
    "ofp.sampling":               ofp_cfg.get("sampling"),
    "ofp.mlp_target":             ofp_cfg.get("mlp_target"),
    "ofp.align_to":               ofp_cfg.get("align_to"),
    "ofp.w2_strategy":            ofp_cfg.get("w2_strategy"),
    "experiment.seed":            exp_cfg.get("seed"),
    "experiment.pruning_rate_40": exp_cfg.get("pruning_rate"),
}

for param, paper_val in PAPER_HYPERPARAMETERS.items():
    impl_val = IMPL_MAP.get(param)
    if impl_val is None:
        match_str = "⚠️ Not set"
    elif str(impl_val) == str(paper_val):
        match_str = "✅ Match"
    else:
        match_str = f"🔶 Differs"
    hp_rows.append({
        "Parameter": param,
        "Paper Value": paper_val,
        "Implementation Value": impl_val if impl_val is not None else "—",
        "Status": match_str,
    })

import pandas as pd
hp_df = pd.DataFrame(hp_rows)

# Colour-code using styler
def _colour_status(val: str) -> str:
    if "Match" in val:
        return "color: #3fb950; font-weight:600"
    if "Differs" in val:
        return "color: #d29922; font-weight:600"
    return "color: #f85149"

styled_hp = hp_df.style.applymap(_colour_status, subset=["Status"])
st.dataframe(styled_hp, use_container_width=True, hide_index=True)

# ═════════════════════════════════════════════════════════════════════════════
# 3. TABLE 1 COMPARISON  (sub-tasks with reference data: T4-25, T5-25, T6-25)
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("## 📊 Table 1 — Top-1 Accuracy Comparison")

sub_task = run_info.sub_task or cfg.get("dataset", {}).get("sub_task", "")
pruning_rate = run_info.pruning_rate or exp_cfg.get("pruning_rate", 0.40)

impl_top1_raw = m.get("v_e_top1_accuracy")
impl_top1 = (impl_top1_raw * 100) if (impl_top1_raw is not None and impl_top1_raw <= 1.0) else impl_top1_raw

table_rows = []
has_reference_tasks = []
no_reference_tasks = []

for task_id, paper_row in PAPER_TABLE1_DEIT_BASE.items():
    if any(v > 0 for v in paper_row.values()):
        has_reference_tasks.append(task_id)
    else:
        no_reference_tasks.append(task_id)

col_a, col_b = st.columns([2, 1])

with col_a:
    for task_id in has_reference_tasks:
        paper_row = PAPER_TABLE1_DEIT_BASE[task_id]
        paper_nuwa = paper_row.get("nuwa_0.40" if pruning_rate < 0.55 else "nuwa_0.60", 0.0)
        paper_deit = paper_row.get("deit_base", 0.0)
        paper_anchor = paper_row.get("anchor", 0.0)

        is_current = (sub_task == task_id) and impl_top1 is not None

        if is_current:
            cmp = compare_with_paper(task_id, pruning_rate, impl_top1)
            diff = cmp["difference"]
            pct_err = cmp["percent_error"]
            impl_str = f"{impl_top1:.2f}%"
            diff_str = f"{diff:+.2f} pp"
            if abs(diff) <= 1.0:
                status_badge = "✅ Within ±1%"
                status_color = "#3fb950"
            elif abs(diff) <= 5.0:
                status_badge = "🔶 Within ±5%"
                status_color = "#d29922"
            else:
                status_badge = "❌ >5% deviation"
                status_color = "#f85149"
        else:
            impl_str = "—"
            diff_str = "—"
            status_badge = "—"
            status_color = "#6e7681"

        table_rows.append({
            "Sub-task": task_id,
            "DeiT-Base (paper)": f"{paper_deit:.2f}%",
            "Anchor (paper)": f"{paper_anchor:.2f}%",
            f"NuWa {pruning_rate:.2f} (paper)": f"{paper_nuwa:.2f}%",
            "Implementation": impl_str,
            "Δ vs Paper": diff_str if is_current else "—",
            "Status": status_badge if is_current else ("← this run" if is_current else ""),
        })

    if table_rows:
        tbl_df = pd.DataFrame(table_rows)

        def _style_status(val: str) -> str:
            if "✅" in str(val):
                return "color:#3fb950;font-weight:600"
            if "🔶" in str(val):
                return "color:#d29922;font-weight:600"
            if "❌" in str(val):
                return "color:#f85149;font-weight:600"
            return ""

        styled_tbl = tbl_df.style.applymap(_style_status, subset=["Status"])
        st.dataframe(styled_tbl, use_container_width=True, hide_index=True)

        # Highlight current run
        if sub_task in has_reference_tasks:
            cmp = compare_with_paper(sub_task, pruning_rate, impl_top1 or 0.0)
            st.info(f"**Current run sub-task: {sub_task}** — {cmp['explanation']}")
        else:
            st.info(
                f"Current run sub-task **{sub_task!r}** has no paper reference in Table 1. "
                "Only T4-25, T5-25, T6-25 have published reference values."
            )

with col_b:
    st.markdown("**Sub-tasks without paper reference:**")
    for t in no_reference_tasks:
        st.markdown(f"- `{t}` — *no paper data*")
    st.caption(
        "T1-10, T2-10, T3-10, T7-50, T8-50, T9-50 are listed in the paper table "
        "but reference values were not included in the reproduction audit. "
        "All their paper values are recorded as 0.0."
    )

# ═════════════════════════════════════════════════════════════════════════════
# 4. GFLOPs COMPARISON
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("## ⚡ GFLOPs Comparison")

model_name = run_info.model_name or cfg.get("model", {}).get("name", "")
impl_gflops = m.get("v_b_gflops")
pruned_gflops = m.get("v_e_gflops")

paper_gflops = None
for key, val in PAPER_GFLOPS.items():
    if key in model_name or model_name in key:
        paper_gflops = val
        break

g_cols = st.columns(4)
g_cols[0].metric("Model", model_name or "—")
g_cols[1].metric("Paper GFLOPs (base)", f"{paper_gflops:.2f}" if paper_gflops else "—")
g_cols[2].metric("Impl GFLOPs (v_b)", f"{impl_gflops:.2f}" if impl_gflops else "—")
g_cols[3].metric("Impl GFLOPs (v_e)", f"{pruned_gflops:.2f}" if pruned_gflops else "—")

if paper_gflops and impl_gflops:
    gflop_deviation = impl_gflops - paper_gflops
    st.metric(
        "GFLOPs Deviation (impl − paper)",
        f"{gflop_deviation:+.3f}",
        delta=f"{gflop_deviation / paper_gflops * 100:+.2f}%",
        delta_color="off",
    )

# ═════════════════════════════════════════════════════════════════════════════
# 5. DEVIATION ANALYSIS BAR CHART
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("## 📉 Deviation Analysis")

if impl_top1 is not None and sub_task in has_reference_tasks:
    cmp_result = compare_with_paper(sub_task, pruning_rate, impl_top1)
    dev_val = cmp_result.get("difference")

    if dev_val is not None:
        bar_color = "#3fb950" if dev_val >= 0 else "#f85149"
        fig_dev = go.Figure(go.Bar(
            x=[sub_task],
            y=[dev_val],
            marker_color=[bar_color],
            text=[f"{dev_val:+.2f} pp"],
            textposition="outside",
            hovertemplate="Sub-task: %{x}<br>Deviation: %{y:+.2f} pp<extra></extra>",
        ))
        fig_dev.add_hline(
            y=0, line_dash="dot", line_color="#58a6ff",
            annotation_text="Paper reference",
            annotation_font_color="#58a6ff",
        )
        fig_dev.add_hrect(y0=-1, y1=1, fillcolor="rgba(63,185,80,0.07)",
                          line_width=0, annotation_text="±1% tolerance", annotation_font_color="#3fb950")
        apply_dark_theme(fig_dev, title="Accuracy Deviation vs Paper Reference (percentage points)", height=340)
        fig_dev.update_xaxes(title_text="Sub-task")
        fig_dev.update_yaxes(title_text="Δ Top-1 (impl − paper, pp)")
        st.plotly_chart(fig_dev, use_container_width=True)
else:
    st.info(
        f"Deviation chart requires a run with a sub-task that has paper reference data "
        f"(T4-25, T5-25, T6-25). Current sub-task: **{sub_task or 'unknown'}**."
    )

# ═════════════════════════════════════════════════════════════════════════════
# 6. EXPLANATION OF DEVIATIONS
# ═════════════════════════════════════════════════════════════════════════════
st.markdown("## 📝 Sources of Deviation")
st.markdown(
    """
    When comparing implementation results against the paper, several factors can
    systematically shift accuracy:

    | Source | Typical Effect | Mitigation |
    |--------|---------------|------------|
    | **Dataset** — ImageNet-mini vs full ImageNet-1K | ±1–5 pp | Use identical sub-task files |
    | **SKP steps** — smoke test (200) vs paper (10 000) | −2–8 pp | Increase `skp.steps` in config |
    | **Calibration samples** — 32 vs 128 | −0.5–2 pp | Set `ofp.calibration_samples=128` |
    | **Hardware FP precision** — FP16 vs FP32 | ±0.1–0.3 pp | Match `hardware.amp` setting |
    | **Random seed** — different initialization | ±0.3–1 pp | Use `experiment.seed=42` |
    | **timm version** — model weight differences | ±0.1–0.5 pp | Pin `timm==0.9.x` |

    The paper reports results on **full ImageNet-1K** with **10 000 SKP steps** and
    **128 OFP calibration samples**. Smoke-test runs with fewer steps may show
    significantly lower accuracy, which is expected behaviour.
    """
)
