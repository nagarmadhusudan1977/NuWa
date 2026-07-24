"""NuWa Research Platform — Experiment Builder Page.

Visual no-YAML-editing experiment configuration tool.

Left column:  All config parameters (model, dataset, SKP, OFP, hardware).
Right column: Live YAML preview, validation status, runtime/VRAM estimates, launch.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ── Project root on sys.path ─────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import yaml
import streamlit as st

# ── Page config ──────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Experiment Builder",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── CSS ───────────────────────────────────────────────────────────────────
_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS_PATH.exists():
    with _CSS_PATH.open("r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

st.markdown(
    """<link rel="preconnect" href="https://fonts.googleapis.com">
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">""",
    unsafe_allow_html=True,
)

# ── Imports ───────────────────────────────────────────────────────────────
from dashboard.backend.config_builder import (
    build_config_dict,
    validate_config,
    save_config,
    estimate_runtime,
    estimate_gpu_memory,
    get_available_models,
    get_available_hardware_profiles,
)
from dashboard.components.header import render_header, render_section_header
from dashboard.components.metric_card import render_metric_card
from dashboard.backend.paths import load_settings


# ═══════════════════════════════════════════════════════════════════════
# PAGE HEADER
# ═══════════════════════════════════════════════════════════════════════
render_header(
    "Experiment Builder",
    subtitle="Configure and launch ViT pruning experiments — no YAML editing required",
    icon="🔬",
)

# ═══════════════════════════════════════════════════════════════════════
# DISCOVER AVAILABLE SUB-TASK FILES
# ═══════════════════════════════════════════════════════════════════════
_subtask_dir = _PROJECT_ROOT / "data" / "sub_task" / "imagenet"
_subtask_files: list[Path] = sorted(_subtask_dir.glob("*.txt")) if _subtask_dir.exists() else []
_subtask_options = ["full-1000"] + [f.stem for f in _subtask_files if f.stem != "full-1000"]

# ═══════════════════════════════════════════════════════════════════════
# TWO-COLUMN LAYOUT
# ═══════════════════════════════════════════════════════════════════════
left_col, right_col = st.columns([1.15, 1], gap="large")

# ───────────────────────────────────────────────────────────────────────
# LEFT COLUMN — Configuration parameters
# ───────────────────────────────────────────────────────────────────────
with left_col:
    render_section_header("Core Settings")

    exp_name = st.text_input(
        "Experiment name",
        value="my_experiment",
        help="Used as the output directory name and config filename.",
    )

    model_name = st.selectbox(
        "Model architecture",
        options=get_available_models(),
        index=0,
        help="Pre-trained ViT model to prune.",
    )

    try:
        from dashboard.backend.model_info import get_model_characteristics
        chars = get_model_characteristics(model_name)
        
        st.markdown(
            f"""
            <div style="background: var(--bg-card); border: 1px solid var(--border-default); border-radius: 8px; padding: 1rem; margin-top: 0.5rem; margin-bottom: 1rem;">
                <div style="font-weight: 700; font-size: 0.95rem; color: var(--text-primary); margin-bottom: 0.5rem; display: flex; align-items: center; gap: 0.4rem;">
                    <span>🧠</span> Model Characteristics: {chars['variant']}
                </div>
                <div style="display: grid; grid-template-columns: repeat(2, 1fr); gap: 0.5rem 1rem; font-size: 0.82rem; color: var(--text-secondary);">
                    <div><strong>Family:</strong> <span style="color: var(--text-primary);">{chars['family']}</span></div>
                    <div><strong>Blocks:</strong> <span style="color: var(--text-primary);">{chars['transformer_blocks']}</span></div>
                    <div><strong>Parameters:</strong> <span style="color: var(--text-primary);">{chars['parameter_count']/1e6:.1f} M</span></div>
                    <div><strong>Est. Checkpoint Size:</strong> <span style="color: var(--text-primary);">{chars['checkpoint_size_mb']:.1f} MB</span></div>
                    <div><strong>Embed Dim:</strong> <span style="color: var(--text-primary);">{chars['embedding_dimension']}</span></div>
                    <div><strong>MLP Dim:</strong> <span style="color: var(--text-primary);">{chars['mlp_dimension']}</span></div>
                    <div><strong>Heads:</strong> <span style="color: var(--text-primary);">{chars['attention_heads']}</span></div>
                    <div><strong>Patch Size:</strong> <span style="color: var(--text-primary);">{chars['patch_size'][0]}x{chars['patch_size'][1]}</span></div>
                    <div><strong>Image Resolution:</strong> <span style="color: var(--text-primary);">{chars['image_size']}x{chars['image_size']}</span></div>
                    <div><strong>Complexity:</strong> <span style="color: var(--text-primary);">{chars['gflops']:.2f} GFLOPs</span></div>
                </div>
            </div>
            """,
            unsafe_allow_html=True
        )
    except Exception as e:
        st.caption(f"Could not load characteristics: {e}")

    # Auto-discover dataset root
    _session_root = st.session_state.get("ds_root")
    _default_ds = ""
    if _session_root and Path(_session_root).exists():
        _default_ds = str(Path(_session_root))
    else:
        _settings = load_settings()
        _settings_root = _settings.get("dataset_root")
        if _settings_root and Path(_settings_root).exists():
            _default_ds = str(Path(_settings_root))
        else:
            _ds_candidates = [
                _PROJECT_ROOT / "data" / "fixtures" / "imagenet" / "imagenet-mini",
                _PROJECT_ROOT / "data" / "fixtures" / "imagenet",
                _PROJECT_ROOT / "data" / "imagenet",
                _PROJECT_ROOT / "data" / "imagenet-mini",
            ]
            _default_ds = next((str(p) for p in _ds_candidates if p.exists()), "")

    dataset_root = st.text_input(

        "Dataset root",
        value=_default_ds,
        placeholder="/path/to/imagenet",
        help="Root directory containing train/ and val/ splits.",
    )

    sub_task = st.selectbox(
        "Sub-task",
        options=_subtask_options,
        index=0,
        help="Class subset to use. Manage sub-tasks in the Dataset Explorer page.",
    )
    # Derive sub_task_file path
    if sub_task == "full-1000":
        sub_task_file = None
    else:
        _st_path = _subtask_dir / f"{sub_task}.txt"
        sub_task_file = str(_st_path) if _st_path.exists() else None

    pruning_rate = st.slider(
        "Target pruning rate",
        min_value=0.10,
        max_value=0.90,
        value=0.40,
        step=0.05,
        format="%.2f",
        help="Fraction of neurons/heads to prune globally.",
    )

    seed = st.number_input("Random seed", value=42, step=1, min_value=0)

    # ── SKP Settings ─────────────────────────────────────────────────
    with st.expander("🎛️ SKP Settings (Sparse Knowledge Pruning)", expanded=True):
        skp_steps = st.slider(
            "SKP steps",
            min_value=100, max_value=20000, value=10000, step=100,
            help="Number of mask-learning gradient steps.",
        )
        skp_batch_size = st.radio(
            "Batch size", options=[1, 2, 4], index=0, horizontal=True,
            help="Images per forward pass during SKP.",
        )
        skp_lr_mask = st.number_input(
            "LR Mask (mask learning rate)", value=0.001,
            format="%.4f", step=0.0001, min_value=1e-6,
        )
        skp_lr_beta = st.number_input(
            "LR Beta (beta learning rate)", value=0.1,
            format="%.4f", step=0.01, min_value=1e-6,
        )
        skp_weight_decay = st.number_input(
            "Weight decay", value=0.05, format="%.4f", step=0.001, min_value=0.0,
        )
        skp_beta_init = st.number_input(
            "Beta init", value=5.0, format="%.2f", step=0.5, min_value=-20.0, max_value=20.0,
            help="Initial logit value for Bernoulli gate (higher = start more open).",
        )
        skp_eval_every = st.number_input(
            "Eval every (steps)", value=1000, step=100, min_value=1,
        )
        skp_head_focus = st.checkbox(
            "Head Focus",
            value=True,
            help="After SKP, run a focused pass to recover attention-head accuracy.",
        )

    # ── OFP Settings ─────────────────────────────────────────────────
    with st.expander("⚙️ OFP Settings (One-shot Filter Pruning)", expanded=False):
        ofp_calib = st.slider(
            "Calibration samples",
            min_value=16, max_value=512, value=128, step=16,
            help="Number of training samples for OFP calibration.",
        )
        ofp_sampling = st.radio(
            "Sampling strategy", options=["random", "max"], index=0, horizontal=True,
            help="'random': random sample; 'max': highest-loss samples.",
        )
        ofp_mlp_target = st.radio(
            "MLP target allocation", options=["uniform", "proportion"],
            index=0, horizontal=True,
            help="How to distribute pruning budget across MLP layers.",
        )
        ofp_align_to = st.radio(
            "Align dimensions to", options=[8, 16, 32], index=0, horizontal=True,
            help="Round pruned MLP width to nearest multiple.",
        )
        ofp_w2_strategy = st.radio(
            "W2 compensation strategy", options=["optimize", "prune", "compensate"],
            index=0, horizontal=True,
            help="How to handle W2 (output projection) after pruning W1.",
        )

    # ── Hardware Settings ─────────────────────────────────────────────
    with st.expander("🖥️ Hardware Settings", expanded=False):
        hw_profiles = get_available_hardware_profiles()
        hw_profile = st.selectbox(
            "Hardware profile", options=hw_profiles, index=0,
            help="Select your GPU profile for memory-aware scheduling.",
        )
        amp_mode = st.radio(
            "AMP mode",
            options=["auto", "fp16", "bf16", "off"],
            index=0, horizontal=True,
            help="Automatic Mixed Precision mode for training.",
        )

# ───────────────────────────────────────────────────────────────────────
# RIGHT COLUMN — Preview and validation
# ───────────────────────────────────────────────────────────────────────
with right_col:
    # Build config dict from current UI state
    config_dict = build_config_dict(
        experiment_name=exp_name,
        model_name=model_name,
        dataset_root=dataset_root,
        sub_task=sub_task,
        sub_task_file=sub_task_file,
        pruning_rate=pruning_rate,
        seed=int(seed),
        skp_steps=int(skp_steps),
        skp_batch_size=int(skp_batch_size),
        skp_lr_mask=float(skp_lr_mask),
        skp_lr_beta=float(skp_lr_beta),
        skp_weight_decay=float(skp_weight_decay),
        skp_beta_init=float(skp_beta_init),
        skp_eval_every=int(skp_eval_every),
        skp_head_focus=bool(skp_head_focus),
        ofp_calibration_samples=int(ofp_calib),
        ofp_sampling=ofp_sampling,
        ofp_mlp_target=ofp_mlp_target,
        ofp_align_to=int(ofp_align_to),
        ofp_w2_strategy=ofp_w2_strategy,
        hardware_profile=hw_profile,
        gpu_amp=amp_mode,
    )

    # ── Estimates ─────────────────────────────────────────────────────
    render_section_header("Estimates")
    rt = estimate_runtime(config_dict)
    gm = estimate_gpu_memory(config_dict)

    est_c1, est_c2, est_c3 = st.columns(3)
    with est_c1:
        h = int(rt["total_minutes"] // 60)
        m = int(rt["total_minutes"] % 60)
        time_str = f"{h}h {m}m" if h > 0 else f"{m}m"
        render_metric_card(
            label="Est. Runtime",
            value=time_str,
            icon="⏱️",
            color="#58a6ff",
            delta=f"SKP {rt['skp_minutes']:.0f}m · OFP {rt['ofp_minutes']:.0f}m · Eval {rt['eval_minutes']:.0f}m",
            delta_positive=None,
        )
    with est_c2:
        render_metric_card(
            label="Peak VRAM",
            value=f"{gm['peak_gb']:.2f}",
            unit=" GB",
            icon="⚡",
            color="#bc8cff",
            delta=f"SKP {gm['skp_gb']:.2f} · OFP {gm['ofp_gb']:.2f} · Eval {gm['eval_gb']:.2f}",
            delta_positive=None,
        )
    with est_c3:
        flop_reduction = round((1.0 - pruning_rate) * 40 + pruning_rate * 60)
        render_metric_card(
            label="Est. GFLOPs ↓",
            value=f"~{flop_reduction}",
            unit="%",
            icon="📉",
            color="#3fb950",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Validation Status ──────────────────────────────────────────────
    render_section_header("Validation")
    errors = validate_config(config_dict)
    if not errors:
        st.markdown(
            """<div style="display:flex;align-items:center;gap:0.6rem;
                          padding:0.75rem 1rem;border-radius:8px;
                          background:rgba(63,185,80,0.1);border:1px solid rgba(63,185,80,0.3);">
                 <span style="font-size:1.2rem;">✅</span>
                 <span style="color:#3fb950;font-weight:600;">Configuration is valid</span>
               </div>""",
            unsafe_allow_html=True,
        )
    else:
        for err in errors:
            st.markdown(
                f"""<div style="padding:0.6rem 0.9rem;border-radius:6px;
                               background:rgba(248,81,73,0.1);border:1px solid rgba(248,81,73,0.3);
                               margin-bottom:0.3rem;font-size:0.82rem;color:#f85149;">
                       ❌ {err}
                     </div>""",
                unsafe_allow_html=True,
            )

    st.markdown("<br>", unsafe_allow_html=True)

    # ── YAML Preview ──────────────────────────────────────────────────
    render_section_header("YAML Preview")
    yaml_str = yaml.safe_dump(config_dict, sort_keys=False, allow_unicode=True, default_flow_style=False)
    st.code(yaml_str, language="yaml")

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Launch Button ─────────────────────────────────────────────────
    render_section_header("Launch")

    _exp_name_clean = exp_name.strip() or "unnamed_experiment"
    _launch_disabled = bool(errors) or not _exp_name_clean or not dataset_root.strip()

    if st.button(
        "🚀 Save Config & Go to Live Monitor",
        type="primary",
        disabled=_launch_disabled,
        use_container_width=True,
        help="Saves the config to configs/experiments/ and navigates to the Live Monitor page.",
    ):
        try:
            saved_path = save_config(config_dict, _exp_name_clean)
            st.success(f"Config saved to `{saved_path.relative_to(_PROJECT_ROOT)}`")
            # Store chosen config path in session state for Live Monitor
            st.session_state["pending_config_path"] = str(saved_path)
            # Navigate to Live Monitor
            _monitor_page = Path(__file__).resolve().parent / "Live_Monitor.py"
            if _monitor_page.exists():
                st.switch_page(str(_monitor_page))
        except Exception as exc:
            st.error(f"Failed to save config: {exc}")

    if _launch_disabled and (not errors):
        st.caption("⚠️ Fill in experiment name and dataset root to enable launch.")
    elif _launch_disabled and errors:
        st.caption("⚠️ Fix validation errors above before launching.")

    # Download YAML
    st.download_button(
        label="⬇️ Download YAML",
        data=yaml_str,
        file_name=f"{_exp_name_clean}.yaml",
        mime="application/x-yaml",
        use_container_width=True,
    )
