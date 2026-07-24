"""NuWa Research Platform — Guided Research Workflow Page.

A multi-step research wizard guiding the user from model selection to final report export,
offering sub-task creation, live process monitoring, inference comparison, and visual reporting.
"""

from __future__ import annotations

import io
import os
import sys
import time
from pathlib import Path
from typing import Any

# ── Ensure project root is on sys.path ─────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import streamlit as st
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from PIL import Image

# ── Inject CSS ──────────────────────────────────────────────────────────
_CSS_PATH = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS_PATH.exists():
    with _CSS_PATH.open("r", encoding="utf-8") as _f:
        st.markdown(f"<style>{_f.read()}</style>", unsafe_allow_html=True)

# ── Import Custom Modules safely ─────────────────────────────────────────
try:
    from dashboard.backend.config_builder import (
        build_config_dict,
        validate_config,
        save_config,
        estimate_runtime,
        estimate_gpu_memory,
        get_available_models,
        get_available_hardware_profiles,
        create_subtask_file,
    )
    from dashboard.backend.dataset_scanner import scan_dataset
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
    from dashboard.backend.experiment_store import discover_runs, load_run, metric_value
    from dashboard.backend.inference_engine import (
        load_model_for_inference,
        load_model_from_checkpoint,
        find_run_checkpoints,
        preprocess_image,
        run_inference,
        get_imagenet_class_names,
        get_model_info,
    )
    from dashboard.backend.paths import project_root, runs_root, configs_root, sub_task_root
    from dashboard.backend.system_info import get_system_info
    from dashboard.backend.report_builder import (
        generate_markdown_report,
        generate_html_report,
        generate_csv_report,
        generate_json_report,
    )
    from dashboard.components.header import render_header, render_section_header
    from dashboard.components.metric_card import render_metric_card, render_mini_card
    from dashboard.utils.formatting import fmt_duration
except ImportError as e:
    st.error(f"Failed to load backend modules: {e}")
    st.stop()

# ── Initialize State Keys with wf_ prefix ───────────────────────────────
if "wf_step" not in st.session_state:
    st.session_state.wf_step = 0
if "wf_model" not in st.session_state:
    st.session_state.wf_model = "deit_base_patch16_224"
if "wf_dataset_root" not in st.session_state:
    # Pre-fill with fixture if it exists
    fixture_path = _PROJECT_ROOT / "data" / "fixtures" / "imagenet" / "imagenet-mini"
    if fixture_path.exists():
        st.session_state.wf_dataset_root = str(fixture_path)
    else:
        st.session_state.wf_dataset_root = ""
if "wf_dataset_info" not in st.session_state:
    st.session_state.wf_dataset_info = None
if "wf_selected_classes" not in st.session_state:
    st.session_state.wf_selected_classes = []
if "wf_experiment_name" not in st.session_state:
    st.session_state.wf_experiment_name = f"wf_run_{int(time.time())}"
if "wf_pruning_rate" not in st.session_state:
    st.session_state.wf_pruning_rate = 0.40
if "wf_seed" not in st.session_state:
    st.session_state.wf_seed = 42
if "wf_config_path" not in st.session_state:
    st.session_state.wf_config_path = ""
if "wf_active_run_id" not in st.session_state:
    st.session_state.wf_active_run_id = None
if "wf_inference_images" not in st.session_state:
    st.session_state.wf_inference_images = []

# Render Sidebar Navigation Indicator
steps_meta = [
    ("🏠", "Overview"),
    ("🔬", "Base Model"),
    ("📂", "Dataset Discovery"),
    ("🏷️", "Class Selection"),
    ("⚙️", "Configuration"),
    ("⚡", "Pruning Run"),
    ("📊", "Summary"),
    ("⚖️", "Comparison Decision"),
    ("👁️", "Inference Comparison"),
    ("📄", "Final Report"),
]

# Navigation Helpers
WF_FIRST_STEP = 0
WF_LAST_STEP = len(steps_meta) - 1


def go_to_step(step: int) -> None:
    st.session_state.wf_step = max(WF_FIRST_STEP, min(WF_LAST_STEP, int(step)))


def prev_step() -> None:
    go_to_step(st.session_state.wf_step - 1)


def next_step() -> None:
    go_to_step(st.session_state.wf_step + 1)


def on_next_step3() -> None:
    if st.session_state.wf_selected_classes:
        num_classes = len(st.session_state.wf_selected_classes)
        subtask_name = st.session_state.get("wf_subtask_name_input", f"custom-{num_classes}").strip()
        if not subtask_name:
            subtask_name = f"custom-{num_classes}"
        import re
        if not re.search(r"-\d+$", subtask_name):
            subtask_name = f"{subtask_name}-{num_classes}"
        else:
            subtask_name = re.sub(r"-\d+$", f"-{num_classes}", subtask_name)
        out_path = create_subtask_file(st.session_state.wf_selected_classes, subtask_name)
        st.session_state.wf_sub_task_file = subtask_name
        st.session_state.wf_subtask_saved_path = str(out_path)
    next_step()


def go_to_summary() -> None:
    go_to_step(6)


def go_to_report() -> None:
    go_to_step(9)


with st.sidebar:
    st.markdown("### 🗺️ Workflow Progress")
    for i, (icon, label) in enumerate(steps_meta):
        # Determine status styling
        if i < st.session_state.wf_step:
            badge = "✅ Done"
            bg = "rgba(63, 185, 80, 0.15)"
            color = "#3fb950"
        elif i == st.session_state.wf_step:
            badge = "👉 Active"
            bg = "rgba(88, 166, 255, 0.15)"
            color = "#58a6ff"
        else:
            badge = "⏳ Pending"
            bg = "rgba(139, 148, 158, 0.05)"
            color = "#8b949e"

        st.markdown(
            f"""
            <div style="padding: 0.5rem 0.8rem; margin-bottom: 0.35rem; border-radius: 6px; 
                        background: {bg}; border: 1px solid {color}30; display: flex; 
                        justify-content: space-between; align-items: center;">
                <span style="color: {color}; font-weight: 500; font-size: 0.85rem;">{icon} {label}</span>
                <span style="font-size: 0.72rem; color: {color}; font-weight: 600; text-transform: uppercase;">{badge}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ──────────────────────────────────────────────────────────────────────────
# Step 0 — Welcome & Overview
# ──────────────────────────────────────────────────────────────────────────
if st.session_state.wf_step == 0:
    render_header("Research Workflow", subtitle="Automated pipeline wizard for structured ViT pruning experiments", icon="🚀")
    
    st.markdown(
        """
        <div class="nuwa-hero animate-in" style="margin-top: 1rem;">
            <h2>Welcome to the ViT Pruning Wizard</h2>
            <p>This guided workspace leads you step-by-step through setting up, calibrating, pruning, running comparisons, and generating a scientific report for your experiment.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    # Show current hardware status
    st.markdown("### 🖥️ Host Environment & System Info")
    info = get_system_info()
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        gpus = info.get("gpus", [])
        gpu_name = gpus[0].get("name", "N/A") if gpus else "CPU Mode"
        render_metric_card("GPU Hardware", gpu_name, icon="🎮", color="#bc8cff")
    with c2:
        cuda = info.get("cuda_version") or "N/A"
        render_metric_card("CUDA Version", cuda, icon="📡", color="#58a6ff")
    with c3:
        ram = info.get("ram_total_gb", 0.0)
        render_metric_card("System Memory", f"{ram:.1f} GB", icon="💾", color="#3fb950")
    with c4:
        torch_v = info.get("pytorch_version", "N/A")
        render_metric_card("PyTorch", torch_v, icon="🔥", color="#ff7b72")

    st.markdown("<br>", unsafe_allow_html=True)
    st.button("Start Experiment →", type="primary", use_container_width=True, on_click=next_step)

# ──────────────────────────────────────────────────────────────────────────
# Step 1 — Select Base Model
# ──────────────────────────────────────────────────────────────────────────
elif st.session_state.wf_step == 1:
    render_header("Base Model Selection", subtitle="Select a vision transformer backbone from registry", icon="🔬")
    
    models = get_available_models()
    
    col1, col2 = st.columns([2, 1])
    with col1:
        selected_model = st.selectbox(
            "Select ViT Architecture",
            models,
            index=models.index(st.session_state.wf_model) if st.session_state.wf_model in models else 0
        )
        st.session_state.wf_model = selected_model
        
    with col2:
        st.markdown(
            f"""
            <div class="nuwa-metric-card" style="margin-top: 1rem;">
                <div class="metric-label">Model Selected</div>
                <div class="metric-value" style="font-size: 1.1rem; word-break: break-all;">{selected_model}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        
    st.markdown("### 📝 Estimated Model Metrics (Pre-Pruning)")
    try:
        from dashboard.backend.model_info import get_model_characteristics
        chars = get_model_characteristics(selected_model)
        params_str = f"{chars['parameter_count']/1e6:.1f} M"
        gflops_str = f"{chars['gflops']:.1f}"
        embed_str = str(chars['embedding_dimension'])
        heads_str = str(chars['attention_heads'])
    except Exception:
        params_str = "Unknown"
        gflops_str = "Unknown"
        embed_str = "Unknown"
        heads_str = "Unknown"
    
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        render_metric_card("Parameters", params_str, icon="📐", color="#58a6ff")
    with c2:
        render_metric_card("FLOPs (G)", gflops_str, icon="⚡", color="#3fb950")
    with c3:
        render_metric_card("Embed Dim", embed_str, icon="🚪", color="#ff7b72")
    with c4:
        render_metric_card("Attention Heads", heads_str, icon="👀", color="#bc8cff")

    st.markdown("<br><hr>", unsafe_allow_html=True)
    bc1, bc2 = st.columns(2)
    with bc1:
        st.button("← Previous", use_container_width=True, on_click=prev_step)
    with bc2:
        st.button("Next →", type="primary", use_container_width=True, on_click=next_step)

# ──────────────────────────────────────────────────────────────────────────
# Step 2 — Dataset Discovery
# ──────────────────────────────────────────────────────────────────────────
elif st.session_state.wf_step == 2:
    render_header("Dataset Discovery", subtitle="Identify dataset splits, class directories, and samples", icon="📂")
    
    dataset_root = st.text_input(
        "Dataset Root Directory",
        value=st.session_state.wf_dataset_root,
        key="wf_dataset_root_input",
    )
    if dataset_root != st.session_state.wf_dataset_root:
        st.session_state.wf_dataset_root = dataset_root
        st.session_state.wf_dataset_info = None
        st.session_state.wf_selected_classes = []
        st.session_state.pop("wf_last_scanned_root", None)
        st.session_state.pop("wf_sub_task_file", None)
        st.session_state.pop("wf_auto_subtask_key", None)

    scan_requested = st.button("Scan Dataset", type="primary", use_container_width=True)
    if scan_requested:
        if not dataset_root:
            st.error("Enter an absolute folder path before scanning.")
        else:
            with st.spinner("Scanning dataset directory..."):
                info_dict = scan_dataset(dataset_root)
                st.session_state.wf_dataset_info = info_dict

    info_dict = st.session_state.wf_dataset_info
    if info_dict:
        if "error" in info_dict:
            st.error(info_dict["error"])
        else:
            st.success(f"Successfully scanned dataset directory: {info_dict['root']}")
            # Pre-populate wf_selected_classes if empty or if dataset root changed
            if not st.session_state.wf_selected_classes or st.session_state.get("wf_last_scanned_root") != dataset_root:
                st.session_state.wf_selected_classes = [
                    c["official_id"] for c in info_dict["classes"]
                    if c["official_id"] is not None
                ]
                st.session_state.wf_last_scanned_root = dataset_root
                st.session_state.pop("wf_sub_task_file", None)
                # Initialize checkboxes to True
                for c in info_dict["classes"]:
                    cid = c["official_id"]
                    if cid is not None:
                        st.session_state[f"cls_chk_{cid}"] = True
            
            c1, c2, c3 = st.columns(3)
            with c1:
                render_metric_card("Classes Found", str(info_dict["num_classes"]), icon="🏷️", color="#58a6ff")
            with c2:
                render_metric_card("Validation Images", str(info_dict["total_val"]), icon="📊", color="#3fb950")
            with c3:
                render_metric_card("Train Images", str(info_dict["total_train"]), icon="📦", color="#bc8cff")
                
            st.markdown("### 🔍 Scan Path Breakdown")
            st.code(
                f"Train Path: {info_dict['train_dir'] or 'Not Found'}\n"
                f"Validation Path: {info_dict['val_dir'] or 'Not Found'}"
            )
    else:
        st.info("Enter an absolute folder path above, then scan the dataset.")

    st.markdown("<br><hr>", unsafe_allow_html=True)
    bc1, bc2 = st.columns(2)
    with bc1:
        st.button("← Previous", use_container_width=True, on_click=prev_step)
    with bc2:
        st.button("Next →", type="primary", use_container_width=True, on_click=next_step, disabled=(st.session_state.wf_dataset_info is None or "error" in st.session_state.wf_dataset_info))

# ──────────────────────────────────────────────────────────────────────────
# Step 3 — Class Selection
# ──────────────────────────────────────────────────────────────────────────
elif st.session_state.wf_step == 3:
    render_header("Target Class Selection", subtitle="Create a sub-task mapping with a selected set of target classes", icon="🏷️")
    
    ds_info = st.session_state.wf_dataset_info
    if not ds_info or "classes" not in ds_info:
        st.warning("Please complete Step 2 (Dataset Discovery) first.")
        st.button("← Go to Step 2", on_click=prev_step)
    else:
        all_classes = ds_info["classes"]
        
        # Search & Filters
        search = st.text_input("🔍 Search Classes (by folder or label description)", "")
        
        filtered = [
            c for c in all_classes
            if search.lower() in c["folder_name"].lower() or search.lower() in c["human_name"].lower()
        ]
        
        # Ensure session state checkboxes match the current list of selected classes
        for item in all_classes:
            cid = item["official_id"]
            if cid is not None:
                key = f"cls_chk_{cid}"
                if key not in st.session_state:
                    st.session_state[key] = cid in st.session_state.wf_selected_classes

        # Select All / None controls
        col_c1, col_c2, col_c3 = st.columns([1, 1, 2])
        with col_c1:
            if st.button("Select All (Filtered)", use_container_width=True):
                for fc in filtered:
                    cid = fc["official_id"]
                    if cid is not None:
                        st.session_state[f"cls_chk_{cid}"] = True
                st.rerun()
        with col_c2:
            if st.button("Deselect All (Filtered)", use_container_width=True):
                for fc in filtered:
                    cid = fc["official_id"]
                    if cid is not None:
                        st.session_state[f"cls_chk_{cid}"] = False
                st.rerun()
        with col_c3:
            # Dynamically compute length from checkboxes
            current_selected_count = sum(
                1 for c in all_classes
                if c["official_id"] is not None and st.session_state.get(f"cls_chk_{c['official_id']}", False)
            )
            st.markdown(
                f"<div style='text-align: right; font-weight: 600; padding: 0.5rem; color: #58a6ff;'>"
                f"{current_selected_count} / {len(all_classes)} Classes Selected"
                f"</div>",
                unsafe_allow_html=True
            )
            
        # Draw Class Selector Grid
        st.markdown("<div style='max-height: 400px; overflow-y: scroll; border: 1px solid #30363d; border-radius: 6px; padding: 1rem; background: #161b22;'>", unsafe_allow_html=True)
        
        cols = st.columns(3)
        for i, item in enumerate(filtered):
            col_idx = i % 3
            with cols[col_idx]:
                cid = item["official_id"]
                if cid is not None:
                    label_text = f"{item['human_name']} ({item['folder_name']})"
                    st.checkbox(label_text, key=f"cls_chk_{cid}")
                    
        st.markdown("</div>", unsafe_allow_html=True)
        
        # Keep wf_selected_classes in sync with checkbox states
        st.session_state.wf_selected_classes = [
            c["official_id"] for c in all_classes
            if c["official_id"] is not None and st.session_state.get(f"cls_chk_{c['official_id']}", False)
        ]
        
        # Save custom sub-task file name
        st.markdown("### 📝 Save Sub-task File")
        default_subtask_name = f"custom-{len(st.session_state.wf_selected_classes)}"
        subtask_name = st.text_input("Sub-task File Name", value=default_subtask_name, key="wf_subtask_name_input")
        saved_subtask = st.session_state.get("wf_subtask_saved_path")
        if saved_subtask:
            st.success(f"Saved sub-task file to: `{saved_subtask}`")
        
        if st.button("Save Sub-task Mapping", type="secondary"):
            if not st.session_state.wf_selected_classes:
                st.error("Cannot save empty sub-task mapping. Please select at least one class.")
            else:
                num_classes = len(st.session_state.wf_selected_classes)
                import re
                if not re.search(r"-\d+$", subtask_name):
                    subtask_name = f"{subtask_name}-{num_classes}"
                else:
                    subtask_name = re.sub(r"-\d+$", f"-{num_classes}", subtask_name)

                out_path = create_subtask_file(st.session_state.wf_selected_classes, subtask_name)
                st.session_state.wf_sub_task_file = subtask_name
                st.session_state.wf_subtask_saved_path = str(out_path)
                st.rerun()

    st.markdown("<br><hr>", unsafe_allow_html=True)
    bc1, bc2 = st.columns(2)
    with bc1:
        st.button("← Previous", use_container_width=True, on_click=prev_step)
    with bc2:
        # Check if subtask exists or if we selected at least one class
        ok = len(st.session_state.wf_selected_classes) > 0
        st.button("Next →", type="primary", use_container_width=True, on_click=on_next_step3, disabled=not ok)

# ──────────────────────────────────────────────────────────────────────────
# Step 4 — Configure Experiment
# ──────────────────────────────────────────────────────────────────────────
elif st.session_state.wf_step == 4:
    render_header("Configure Experiment", subtitle="Fine-tune hyperparameters and validate experiment config", icon="⚙️")
    
    st.session_state.wf_experiment_name = st.text_input("Experiment Name", value=st.session_state.wf_experiment_name)
    
    c_rate, c_seed = st.columns(2)
    with c_rate:
        st.session_state.wf_pruning_rate = st.slider("Target Pruning Rate", 0.10, 0.90, value=st.session_state.wf_pruning_rate, step=0.05)
    with c_seed:
        st.session_state.wf_seed = st.number_input("Random Seed", value=st.session_state.wf_seed, step=1)
        
    with st.expander("🛠️ Advanced SKP (Sparse Kronecker Pruning) Settings", expanded=False):
        skp_steps = st.number_input("SKP Optimization Steps", value=10000, step=1000)
        skp_batch_size = st.number_input("SKP Batch Size", value=1, step=1)
        skp_lr_mask = st.number_input("Mask Learning Rate", value=0.001, format="%.4f")
        skp_lr_beta = st.number_input("Beta Learning Rate", value=0.1, format="%.2f")
        skp_weight_decay = st.number_input("Weight Decay", value=0.05, format="%.3f")
        skp_beta_init = st.number_input("Initial Beta", value=5.0, format="%.2f")
        skp_eval_every = st.number_input("Evaluation Frequency", value=1000, step=500)
        skp_head_focus = st.checkbox("Focus pruning on attention heads", value=True)
        
    with st.expander("🛠️ Advanced OFP (Optimal Feature Projection) Settings", expanded=False):
        ofp_calibration_samples = st.number_input("Calibration Samples", value=128, step=16)
        ofp_sampling = st.selectbox("Sampling Strategy", ["random", "max"], index=0)
        ofp_mlp_target = st.selectbox("MLP Target Allocation", ["uniform", "proportion"], index=0)
        ofp_align_to = st.number_input("Channel Alignment (Divisible by)", value=8, step=2)
        ofp_w2_strategy = st.selectbox("W2 Strategy", ["optimize", "prune", "compensate"], index=0)
        
    with st.expander("🔌 Hardware Settings", expanded=False):
        hw_profiles = get_available_hardware_profiles()
        hardware_profile = st.selectbox("Hardware Profile", hw_profiles, index=0)
        gpu_amp = st.selectbox("AMP Mode", ["auto", "fp16", "disabled"], index=0)
        
    # Generate Config Dict
    ds_info = st.session_state.wf_dataset_info
    sub_task_arg = getattr(st.session_state, "wf_sub_task_file", None)
    
    # Auto-subset if user hasn't created a sub-task and the dataset only contains a subset (<1000 classes)
    if not sub_task_arg and ds_info and ds_info.get("num_classes", 0) < 1000:
        num_classes = ds_info["num_classes"]
        auto_name = f"auto-{num_classes}"
        class_ids = [c["official_id"] for c in ds_info["classes"] if c["official_id"] is not None]
        
        auto_key = f"{auto_name}:{st.session_state.wf_dataset_root}"
        if class_ids and st.session_state.get("wf_auto_subtask_key") != auto_key:
            create_subtask_file(class_ids, auto_name)
            st.session_state.wf_sub_task_file = auto_name
            st.session_state.wf_auto_subtask_key = auto_key
            sub_task_arg = auto_name
            st.info(f"💡 Automatically configured a sub-task (`{auto_name}`) matching the {num_classes} classes present in your dataset.")
        elif class_ids:
            sub_task_arg = auto_name

    cfg_dict = build_config_dict(
        experiment_name=st.session_state.wf_experiment_name,
        model_name=st.session_state.wf_model,
        dataset_root=st.session_state.wf_dataset_root,
        sub_task=sub_task_arg if sub_task_arg else "full-1000",
        sub_task_file=None, # Directory is resolved under data/sub_task/imagenet/ by pipeline
        pruning_rate=st.session_state.wf_pruning_rate,
        seed=st.session_state.wf_seed,
        skp_steps=skp_steps,
        skp_batch_size=skp_batch_size,
        skp_lr_mask=skp_lr_mask,
        skp_lr_beta=skp_lr_beta,
        skp_weight_decay=skp_weight_decay,
        skp_beta_init=skp_beta_init,
        skp_eval_every=skp_eval_every,
        skp_head_focus=skp_head_focus,
        ofp_calibration_samples=ofp_calibration_samples,
        ofp_sampling=ofp_sampling,
        ofp_mlp_target=ofp_mlp_target,
        ofp_align_to=ofp_align_to,
        ofp_w2_strategy=ofp_w2_strategy,
        hardware_profile=hardware_profile,
        gpu_amp=gpu_amp,
    )
    
    # Run Config Validation
    val_errors = validate_config(cfg_dict)
    
    st.markdown("### 📋 Configuration Validation & Estimates")
    col_v1, col_v2 = st.columns(2)
    with col_v1:
        if val_errors:
            st.error("Validation failed:\n" + "\n".join(val_errors))
        else:
            st.success("Configuration schema validated successfully!")
            
            # Estimates
            runtime_est = estimate_runtime(cfg_dict)
            mem_est = estimate_gpu_memory(cfg_dict)
            
            st.markdown(f"**Estimated Total Runtime:** `{runtime_est['total_minutes']} mins`")
            st.markdown(f"**Estimated Peak Memory:** `{mem_est['peak_gb']} GB`")
            
    with col_v2:
        with st.expander("🔍 YAML Preview", expanded=False):
            import yaml
            st.code(yaml.safe_dump(cfg_dict, sort_keys=False))

    # Save config on click
    if st.button("Save & Generate Config YAML", type="primary", use_container_width=True, disabled=len(val_errors) > 0):
        saved_path = save_config(cfg_dict, st.session_state.wf_experiment_name)
        st.session_state.wf_config_path = str(saved_path)
        st.success(f"Config successfully written to: `{saved_path}`")
        next_step()
        st.rerun()

    st.markdown("<br><hr>", unsafe_allow_html=True)
    bc1, bc2 = st.columns(2)
    with bc1:
        st.button("← Previous", use_container_width=True, on_click=prev_step)
    with bc2:
        st.button("Skip to Next →", use_container_width=True, on_click=next_step)

# ──────────────────────────────────────────────────────────────────────────
# Step 5 — Run NuWa Pruning
# ──────────────────────────────────────────────────────────────────────────
elif st.session_state.wf_step == 5:
    render_header("Run Class Specific ViT Pruning", subtitle="Execute the pruning and calibration pipeline", icon="⚡")
    
    config_path = st.session_state.wf_config_path
    
    if not config_path:
        st.warning("No configuration file selected. Please compile one in Step 4.")
        st.button("← Back to Step 4", on_click=prev_step)
    else:
        st.markdown(f"**Loaded Config:** `{Path(config_path).name}`")
        
        # Check current status
        running = is_running()
        status = get_status()
        
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            if st.button("🚀 Launch Pruning Job", type="primary", use_container_width=True, disabled=running):
                discover_runs.clear()
                load_run.clear()
                if launch_experiment(Path(config_path)):
                    st.session_state.wf_launched_config_path = str(config_path)
                    st.success("Pruning job started successfully!")
                    st.rerun()
        with col_btn2:
            if st.button("🛑 Terminate Job", type="secondary", use_container_width=True, disabled=not running):
                kill_process()
                st.warning("Experiment stopped by user.")
                st.rerun()
                
        # Status details
        st.markdown(f"**Pipeline Status:** `{status.upper()}`")
        
        if running:
            # Fetch log lines
            logs = get_log_lines(tail=100)
            
            # Active tracking
            current_stage = get_current_stage(logs) or "Pruning"
            stage_prog = get_stage_progress(logs, current_stage) or 0.0
            elapsed = get_elapsed_seconds()
            
            c1, c2, c3 = st.columns(3)
            with c1:
                render_metric_card("Current Stage", current_stage, icon="⚙️", color="#58a6ff")
            with c2:
                render_metric_card("Stage Progress", f"{stage_prog * 100:.1f}%", icon="📈", color="#3fb950")
            with c3:
                render_metric_card("Elapsed Time", fmt_duration(elapsed), icon="⏱️", color="#bc8cff")
                
            # Log streaming
            st.markdown("### 📋 Live Subprocess Logs")
            log_text = "\n".join(logs)
            st.code(log_text, language="text")
            
            # Simple refresh mechanism
            time.sleep(2)
            st.rerun()
            
        else:
            if status == "complete":
                discover_runs.clear()
                load_run.clear()
                st.success("Pruning experiment execution finished successfully!")
                st.button("View Experiment Summary →", type="primary", use_container_width=True, on_click=next_step)
            elif status == "failed":
                st.error("Pipeline run failed. Please examine the diagnostic logs below:")
                logs = get_log_lines(tail=100)
                st.code("\n".join(logs), language="text")
            else:
                st.info("Ready. Click 'Launch Pruning Job' to execute the background pipeline.")

        st.markdown("<br><hr>", unsafe_allow_html=True)
        bc1, bc2 = st.columns(2)
        with bc1:
            st.button("← Previous", use_container_width=True, on_click=prev_step)
        with bc2:
            st.button("Force Next →", use_container_width=True, on_click=next_step)

# ──────────────────────────────────────────────────────────────────────────
# Step 6 — Experiment Summary
# ──────────────────────────────────────────────────────────────────────────
elif st.session_state.wf_step == 6:
    render_header("Experiment Summary", subtitle="Detailed metrics summary of the completed run", icon="📊")
    
    discover_runs.clear()
    runs = discover_runs()
    
    if not runs:
        st.warning("No experiment runs discovered. Have you completed a run yet?")
    else:
        # Load latest run matching name or just latest overall
        matching = [r for r in runs if r.experiment == st.session_state.wf_experiment_name]
        selected_run_meta = matching[0] if matching else runs[0]
        
        run_id = selected_run_meta.run_id
        st.session_state.wf_active_run_id = run_id
        
        with st.spinner("Loading metrics..."):
            run_data = load_run(run_id)
            
        if not run_data:
            st.error(f"Failed to load run details for ID: {run_id}")
        else:
            m = run_data.metrics
            info_meta = run_data.info
            
            st.markdown(
                f"""
                <div class="nuwa-hero" style="padding: 1.5rem; margin-bottom: 1.5rem;">
                    <h3>Experiment: {info_meta.experiment}</h3>
                    <p style="margin:0;">Run ID: <code>{info_meta.run_id}</code> | Model: <strong>{info_meta.model_name or 'N/A'}</strong></p>
                </div>
                """,
                unsafe_allow_html=True
            )
            
            st.markdown("### 📈 Core Metrics Comparison (Base vs Anchor vs Pruned)")
            
            # Simple custom HTML table to match Weights & Biases style
            v_b_top1 = metric_value(m, "v_b", "top1_accuracy", 0.0) or 0.0
            v_a_top1 = metric_value(m, "v_a", "top1_accuracy", 0.0) or 0.0
            v_e_top1 = metric_value(m, "v_e", "top1_accuracy", 0.0) or 0.0
            
            v_b_params = metric_value(m, "v_b", "parameters", 1.0) or 1.0
            v_e_params = metric_value(m, "v_e", "parameters", 1.0) or 1.0
            
            st.markdown(
                f"""
                <table style="width: 100%; border-collapse: collapse; margin-top: 1rem;">
                    <thead>
                        <tr style="border-bottom: 2px solid #30363d; text-align: left;">
                            <th style="padding: 10px;">Model View</th>
                            <th style="padding: 10px;">Top-1 Acc</th>
                            <th style="padding: 10px;">Top-5 Acc</th>
                            <th style="padding: 10px;">Parameters</th>
                            <th style="padding: 10px;">GFLOPs</th>
                            <th style="padding: 10px;">Latency (ms)</th>
                        </tr>
                    </thead>
                    <tbody>
                        <tr style="border-bottom: 1px solid #21262d;">
                            <td style="padding: 10px; color: #58a6ff; font-weight:600;">Base Model (v_b)</td>
                            <td style="padding: 10px;">{v_b_top1*100:.2f}%</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_b', 'top5_accuracy', 0.0) or 0.0)*100:.2f}%</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_b', 'parameters', 0.0) or 0.0)/1e6:.1f} M</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_b', 'gflops', 0.0) or 0.0):.2f}</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_b', 'latency_ms', 0.0) or 0.0):.2f} ms</td>
                        </tr>
                        <tr style="border-bottom: 1px solid #21262d;">
                            <td style="padding: 10px; color: #79c0ff; font-weight:600;">Anchor Model (v_a)</td>
                            <td style="padding: 10px;">{v_a_top1*100:.2f}%</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_a', 'top5_accuracy', 0.0) or 0.0)*100:.2f}%</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_a', 'parameters', 0.0) or 0.0)/1e6:.1f} M</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_a', 'gflops', 0.0) or 0.0):.2f}</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_a', 'latency_ms', 0.0) or 0.0):.2f} ms</td>
                        </tr>
                        <tr style="border-bottom: 2px solid #30363d; background: rgba(56, 139, 253, 0.05);">
                            <td style="padding: 10px; color: #ff7b72; font-weight:600;">Pruned Model (v_e)</td>
                            <td style="padding: 10px;">{v_e_top1*100:.2f}%</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_e', 'top5_accuracy', 0.0) or 0.0)*100:.2f}%</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_e', 'parameters', 0.0) or 0.0)/1e6:.1f} M</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_e', 'gflops', 0.0) or 0.0):.2f}</td>
                            <td style="padding: 10px;">{(metric_value(m, 'v_e', 'latency_ms', 0.0) or 0.0):.2f} ms</td>
                        </tr>
                    </tbody>
                </table>
                """,
                unsafe_allow_html=True
            )
            
            st.markdown("<br>", unsafe_allow_html=True)
            c1, c2 = st.columns(2)
            with c1:
                render_metric_card("Accuracy Retention", f"{(v_e_top1 / (v_b_top1 or 1.0)) * 100:.2f}%", icon="🎯", color="#3fb950")
            with c2:
                render_metric_card("Parameters Reduction", f"{(1 - (v_e_params / v_b_params)) * 100:.1f}%", icon="✂️", color="#ff7b72")

    st.markdown("<br><hr>", unsafe_allow_html=True)
    bc1, bc2 = st.columns(2)
    with bc1:
        st.button("← Previous", use_container_width=True, on_click=prev_step)
    with bc2:
        st.button("Next →", type="primary", use_container_width=True, on_click=next_step)

# ──────────────────────────────────────────────────────────────────────────
# Step 7 — Comparison Decision
# ──────────────────────────────────────────────────────────────────────────
elif st.session_state.wf_step == 7:
    render_header("Compare Models?", subtitle="Inference Studio Comparison Setup", icon="⚖️")
    
    st.markdown(
        """
        <div class="nuwa-hero animate-in">
            <h2>Would you like to run visual predictions and compare checkpoints?</h2>
            <p>You can upload test images and run side-by-side inference on the original (v_b), anchor (v_a), and pruned (v_e) models. This calculates visual alignment and identifies any structural failure cases.</p>
        </div>
        """,
        unsafe_allow_html=True
    )
    
    choice = st.radio(
        "Select Workflow Direction",
        ["Yes, run visual inference comparison (Recommended)", "No, proceed straight to reports & export"],
        index=0
    )
    
    st.markdown("<br><hr>", unsafe_allow_html=True)
    bc1, bc2 = st.columns(2)
    with bc1:
        st.button("← Previous", use_container_width=True, on_click=prev_step)
    with bc2:
        if "Yes" in choice:
            st.button("Continue to Comparison →", type="primary", use_container_width=True, on_click=next_step)
        else:
            st.button("Generate Reports →", type="primary", use_container_width=True, on_click=go_to_report)

# ──────────────────────────────────────────────────────────────────────────
# Step 8 — Inference Studio & Comparison
# ──────────────────────────────────────────────────────────────────────────
elif st.session_state.wf_step == 8:
    render_header("Inference Studio", subtitle="Run and compare predictions side-by-side on all three model stages", icon="👁️")
    
    run_id = st.session_state.wf_active_run_id
    
    if not run_id:
        st.warning("No active experiment run loaded. Please return to Step 6.")
        st.button("← Back to Step 6", on_click=go_to_summary)
    else:
        # Load run info
        run_data = load_run(run_id)
        model_name = run_data.info.model_name or st.session_state.wf_model
        run_dir = str(runs_root() / run_id)
        
        # Load checkpoints
        ckpts = find_run_checkpoints(run_dir)
        
        with st.spinner("Loading models for live comparison..."):
            # Load models
            v_b_model = load_model_for_inference(model_name, ckpts["v_b"])
            
            # v_a / v_e checkpoints
            v_a_model = None
            if ckpts["v_a"]:
                v_a_model = load_model_from_checkpoint(model_name, ckpts["v_a"])
                
            v_e_model = None
            if ckpts["v_e"]:
                v_e_model = load_model_from_checkpoint(model_name, ckpts["v_e"])

        if v_b_model is None:
            st.error("Base checkpoint could not be loaded. Inference is unavailable for this run.")
        if ckpts["v_a"] is None:
            st.error("Anchor checkpoint is missing. Inference for v_a is unavailable for this run.")
        if ckpts["v_a"] and v_a_model is None:
            st.error("Anchor checkpoint could not be reconstructed. Re-run the experiment to produce NuWa model bundles.")
        if ckpts["v_e"] is None:
            st.error("Pruned checkpoint is missing. Inference for v_e is unavailable for this run.")
        if ckpts["v_e"] and v_e_model is None:
            st.error("Pruned checkpoint could not be reconstructed. Re-run the experiment to produce NuWa model bundles.")
                
        # Resolve target class IDs for the selected run's subtask configuration
        target_class_ids = None
        cfg_dataset = run_data.config.get("dataset", {})
        sub_task_name = cfg_dataset.get("sub_task", "full-1000")
        sub_task_file = cfg_dataset.get("sub_task_file")
        if sub_task_name != "full-1000":
            from nuwa.data.sub_task import load_sub_task
            try:
                sub_task = load_sub_task(sub_task_name, root=sub_task_file)
                target_class_ids = sub_task.class_ids
            except Exception:
                pass

        # File uploader
        uploaded_files = st.file_uploader("Upload Test Images", type=["jpg", "jpeg", "png", "webp", "bmp"], accept_multiple_files=True)
        
        if uploaded_files:
            # Run inference per image
            class_names = get_imagenet_class_names()
            
            for file in uploaded_files:
                img_bytes = file.read()
                pil_img, tensor = preprocess_image(img_bytes, model_name)
                
                if tensor is not None:
                    # Run predictions
                    res_b = run_inference(v_b_model, tensor, class_names=class_names, target_class_ids=target_class_ids) if v_b_model else {}
                    res_a = run_inference(v_a_model, tensor, class_names=class_names, target_class_ids=target_class_ids) if v_a_model else {}
                    res_e = run_inference(v_e_model, tensor, class_names=class_names, target_class_ids=target_class_ids) if v_e_model else {}
                    
                    st.markdown(f"#### 🖼️ Image: `{file.name}`")
                    
                    c1, c2, c3 = st.columns(3)
                    
                    with c1:
                        st.image(pil_img, caption="Base Model (v_b)", use_container_width=True)
                        st.markdown(f"**Predicted:** {res_b.get('predicted_class_name')}")
                        st.markdown(f"**Confidence:** {res_b.get('confidence', 0.0)*100:.1f}%")
                        
                    with c2:
                        st.image(pil_img, caption="Anchor Model (v_a)", use_container_width=True)
                        st.markdown(f"**Predicted:** {res_a.get('predicted_class_name')}")
                        st.markdown(f"**Confidence:** {res_a.get('confidence', 0.0)*100:.1f}%")
                        
                    with c3:
                        st.image(pil_img, caption="Pruned Model (v_e)", use_container_width=True)
                        st.markdown(f"**Predicted:** {res_e.get('predicted_class_name')}")
                        st.markdown(f"**Confidence:** {res_e.get('confidence', 0.0)*100:.1f}%")
                        
                    st.markdown("---")
        else:
            st.info("Upload one or more test images to compare predictions.")

    st.markdown("<br><hr>", unsafe_allow_html=True)
    bc1, bc2 = st.columns(2)
    with bc1:
        st.button("← Previous", use_container_width=True, on_click=prev_step)
    with bc2:
        st.button("Next →", type="primary", use_container_width=True, on_click=next_step)

# ──────────────────────────────────────────────────────────────────────────
# Step 9 — Final Report
# ──────────────────────────────────────────────────────────────────────────
elif st.session_state.wf_step == 9:
    render_header("Final Experiment Report", subtitle="Scientific results export and charts", icon="📄")
    
    run_id = st.session_state.wf_active_run_id
    if not run_id:
        st.warning("No active experiment run loaded.")
        st.button("← Back to Step 6", on_click=go_to_summary)
    else:
        run_data = load_run(run_id)
        
        # Plotly charts
        st.markdown("### 📊 Metrics Visualization")
        
        m = run_data.metrics
        v_b_top1 = (metric_value(m, "v_b", "top1_accuracy", 0.0) or 0.0) * 100
        v_a_top1 = (metric_value(m, "v_a", "top1_accuracy", 0.0) or 0.0) * 100
        v_e_top1 = (metric_value(m, "v_e", "top1_accuracy", 0.0) or 0.0) * 100
        
        # Accuracy chart
        fig_acc = go.Figure(data=[
            go.Bar(name='Top-1 Accuracy (%)', x=['Base (v_b)', 'Anchor (v_a)', 'Pruned (v_e)'], y=[v_b_top1, v_a_top1, v_e_top1], marker_color='#58a6ff')
        ])
        fig_acc.update_layout(title_text='Model Accuracy Comparison', template='plotly_dark')
        st.plotly_chart(fig_acc, use_container_width=True)
        
        # Param chart
        v_b_params = (metric_value(m, "v_b", "parameters", 0.0) or 0.0) / 1e6
        v_a_params = (metric_value(m, "v_a", "parameters", 0.0) or 0.0) / 1e6
        v_e_params = (metric_value(m, "v_e", "parameters", 0.0) or 0.0) / 1e6
        
        fig_params = go.Figure(data=[
            go.Bar(name='Parameters (M)', x=['Base (v_b)', 'Anchor (v_a)', 'Pruned (v_e)'], y=[v_b_params, v_a_params, v_e_params], marker_color='#ff7b72')
        ])
        fig_params.update_layout(title_text='Parameters Comparison (Lower is better)', template='plotly_dark')
        st.plotly_chart(fig_params, use_container_width=True)
        
        # Exports
        st.markdown("### 💾 Export Reports")
        
        markdown_rep = generate_markdown_report(run_data)
        html_rep = generate_html_report(run_data)
        csv_rep = generate_csv_report(run_data)
        json_rep = generate_json_report(run_data)
        
        col_ex1, col_ex2, col_ex3, col_ex4 = st.columns(4)
        
        with col_ex1:
            st.download_button("📥 Download JSON Report", data=json_rep, file_name="vit_pruning_report.json", mime="application/json")
        with col_ex2:
            st.download_button("📥 Download CSV Metrics", data=csv_rep, file_name="vit_pruning_metrics.csv", mime="text/csv")
        with col_ex3:
            st.download_button("📥 Download HTML Report", data=html_rep, file_name="vit_pruning_report.html", mime="text/html")
        with col_ex4:
            st.download_button("📥 Download Markdown", data=markdown_rep, file_name="vit_pruning_report.md", mime="text/markdown")

    st.markdown("<br><hr>", unsafe_allow_html=True)
    st.button("← Previous", use_container_width=True, on_click=prev_step)
