"""NuWa Dashboard — Page 10: Inference Studio
Single-image inference with GradCAM, top-5 predictions, and cross-model comparison.
"""

from __future__ import annotations

import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import io
import time
from collections import defaultdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Inference Studio",
    page_icon="🖼️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS injection ──────────────────────────────────────────────────────────
_CSS = Path(__file__).resolve().parent.parent / "assets" / "style.css"
if _CSS.exists():
    st.markdown(f"<style>{_CSS.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)

from dashboard.backend.experiment_store import discover_runs, load_run, load_prediction_results
from dashboard.backend.inference_engine import (
    load_model_for_inference,
    preprocess_image,
    run_inference,
    compute_gradcam,
    overlay_gradcam,
    get_imagenet_class_names,
)
from dashboard.components.chart_theme import apply_dark_theme
from dashboard.components.header import render_header

COLOR_B = "#58a6ff"
COLOR_A = "#bc8cff"
COLOR_E = "#3fb950"

# ── Page header ─────────────────────────────────────────────────────────────
render_header("Inference Studio", subtitle="Single-image inference and dynamic comparison of base, anchor, and pruned models", icon="🖼️")

# ── Run selector ───────────────────────────────────────────────────────────
runs = discover_runs()
if not runs:
    st.info("No experiment runs found. Run an experiment first.")
    st.stop()

run_options = {r.display_name: r for r in runs}

# ── Step 1: Select Experiment ───────────────────────────────────────────────
st.markdown("### 1. Select Experiment")
selected_name = st.selectbox(
    "Choose an experiment run to evaluate:",
    options=list(run_options.keys()),
    index=0,
    key="inference_selected_experiment",
)
run_info = run_options[selected_name]
run_data = load_run(run_info.run_id)

if run_data is None:
    st.error("Failed to load run data.")
    st.stop()

# ── Load class names ─────────────────────────────────────────────────────────
with st.spinner("Loading ImageNet class names…"):
    class_names = get_imagenet_class_names()

# ── Step 2: Show Pruned Classes in Human-Readable Form ──────────────────────
st.markdown("### 2. Experiment Sub-Task Classes")
cfg_dataset = run_data.config.get("dataset", {})
sub_task_name = cfg_dataset.get("sub_task", "full-1000")
sub_task_file = cfg_dataset.get("sub_task_file")

human_classes = []
target_class_ids = None

if sub_task_name == "full-1000":
    human_classes = ["All 1000 ImageNet Classes (Full task)"]
else:
    from nuwa.data.sub_task import load_sub_task
    try:
        sub_task = load_sub_task(sub_task_name, root=sub_task_file)
        target_class_ids = sub_task.class_ids
        for cid in sub_task.class_ids:
            if 0 <= cid < len(class_names):
                human_classes.append(f"{class_names[cid]} (index {cid})")
            else:
                human_classes.append(f"Class {cid}")
    except Exception as e:
        human_classes = [f"Failed to load subtask {sub_task_name}: {e}"]

st.markdown(
    f"""
    <div class="glass-card" style="padding: 1rem; margin-bottom: 1.5rem;">
        <div style="font-weight: 700; font-size: 0.95rem; color: var(--text-primary); margin-bottom: 0.5rem; display: flex; align-items: center; gap: 0.5rem;">
            <span>🎯</span> Active Classes for this Run ({sub_task_name}):
        </div>
        <div style="font-size: 0.85rem; color: var(--text-secondary); max-height: 120px; overflow-y: auto; padding-right: 0.5rem; line-height: 1.5;">
            {', '.join(human_classes)}
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

# ── Step 3: Select Image ────────────────────────────────────────────────────
st.markdown("### 3. Select Image")
uploaded_file = st.file_uploader(
    "Upload an image for live inference",
    type=["jpg", "jpeg", "png", "webp"],
    help="Upload any image to run live inference across base, anchor, and pruned models.",
    key="inference_uploaded_file"
)

# Sidebar Options (Fallback only)
st.sidebar.markdown("**Fallback Model Name**")
fallback_model_name = st.sidebar.text_input(
    "timm model name",
    value="deit_base_patch16_224",
    label_visibility="collapsed",
    help="Default model architecture if not found in run config"
)

# Pre-computed fallback display if no image uploaded
if not uploaded_file:
    st.markdown(
        """
        <div class="glass-card" style="text-align:center;padding:3rem 2rem;margin-top:1rem;">
          <div style="font-size:3rem;margin-bottom:1rem;">🖼️</div>
          <div style="font-size:1.2rem;font-weight:700;color:#e6edf3;margin-bottom:0.5rem;">
            Upload an Image to Begin Live Inference
          </div>
          <div style="color:#8b949e;max-width:420px;margin:0 auto;">
            Upload a JPEG, PNG, or WebP image to run live inference across the model variants.
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Show pre-computed results if available
    if run_info.has_prediction_results:
        st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)
        st.subheader("📊 Pre-Computed Prediction Results")

        pred_results = load_prediction_results(run_info.run_id)
        if pred_results:
            class_acc_b: dict[str, list] = defaultdict(list)
            class_acc_e: dict[str, list] = defaultdict(list)

            for sample in pred_results:
                cls = sample.get("true_class_name") or sample.get("true_label") or str(sample.get("true_class_idx", "?"))
                for variant, store in [("v_b", class_acc_b), ("v_e", class_acc_e)]:
                    pred = sample.get(f"{variant}_pred") or sample.get(variant, {})
                    if isinstance(pred, dict):
                        correct = pred.get("correct", pred.get("top1_correct", False))
                    else:
                        correct = False
                    store[cls].append(1 if correct else 0)

            if class_acc_b or class_acc_e:
                all_classes = sorted(set(list(class_acc_b.keys()) + list(class_acc_e.keys())))[:40]
                acc_b_list = [np.mean(class_acc_b[c]) * 100 if class_acc_b[c] else 0.0 for c in all_classes]
                acc_e_list = [np.mean(class_acc_e[c]) * 100 if class_acc_e[c] else 0.0 for c in all_classes]

                fig_heat = go.Figure(data=go.Heatmap(
                    z=[acc_b_list, acc_e_list],
                    x=all_classes,
                    y=["Base (v_b)", "Pruned (v_e)"],
                    colorscale="RdYlGn",
                    zmin=0, zmax=100,
                    colorbar=dict(title="Accuracy %", tickfont=dict(color="#8b949e")),
                    hovertemplate="Class: %{x}<br>Model: %{y}<br>Accuracy: %{z:.1f}%<extra></extra>",
                ))
                apply_dark_theme(fig_heat, title="Per-Class Accuracy Heatmap: Base vs Pruned", height=300)
                st.plotly_chart(fig_heat, use_container_width=True)

                # Overall per-class accuracy bar chart
                delta = [acc_e_list[i] - acc_b_list[i] for i in range(len(all_classes))]
                fig_delta = go.Figure(go.Bar(
                    x=all_classes, y=delta,
                    marker_color=[COLOR_E if d >= 0 else "#f85149" for d in delta],
                    text=[f"{d:+.1f}%" for d in delta],
                    textposition="outside",
                    textfont=dict(color="#e6edf3", size=9),
                ))
                apply_dark_theme(fig_delta, title="Accuracy Delta: Pruned − Base per Class (%)", height=350)
                st.plotly_chart(fig_delta, use_container_width=True)
            else:
                st.info("Pre-computed prediction results found but could not extract per-class accuracy.")
        else:
            st.info("Pre-computed prediction results file exists but could not be loaded.")
    st.stop()

# ── Prepare live models list to compare ──────────────────────────────────────
selected_models_to_run = []

# 1. Base (v_b) - Always selected
selected_models_to_run.append({
    "variant": "v_b",
    "label": "Base (v_b)",
    "color": COLOR_B,
    "ckpt_path": None,
})

# 2. Anchor (v_a) - If available
has_va = any((run_info.run_dir / cand).exists() for cand in ["v_a_model.pth", "v_a_checkpoint.pth", "model_v_a.pth"])
if has_va:
    ckpt_path = None
    for cand in ["v_a_model.pth", "v_a_checkpoint.pth", "model_v_a.pth"]:
        if (run_info.run_dir / cand).exists():
            ckpt_path = str(run_info.run_dir / cand)
            break
    selected_models_to_run.append({
        "variant": "v_a",
        "label": "Anchor (v_a)",
        "color": COLOR_A,
        "ckpt_path": ckpt_path,
    })

# 3. Pruned (v_e) - If available
has_ve = any((run_info.run_dir / cand).exists() for cand in ["v_e_model.pth", "v_e_checkpoint.pth", "model_v_e.pth"])
if has_ve:
    ckpt_path = None
    for cand in ["v_e_model.pth", "v_e_checkpoint.pth", "model_v_e.pth"]:
        if (run_info.run_dir / cand).exists():
            ckpt_path = str(run_info.run_dir / cand)
            break
    selected_models_to_run.append({
        "variant": "v_e",
        "label": "Pruned (v_e)",
        "color": COLOR_E,
        "ckpt_path": ckpt_path,
    })

# ── Preprocess Image ─────────────────────────────────────────────────────────
image_bytes = uploaded_file.read()
try:
    from dashboard.backend.paths import dashboard_meta_root
    inf_dir = dashboard_meta_root() / "inference"
    inf_dir.mkdir(parents=True, exist_ok=True)
    with open(inf_dir / f"{int(time.time())}_uploaded.png", "wb") as f:
        f.write(image_bytes)
except Exception:
    pass

# ── Load models and run inference ────────────────────────────────────────────
inference_results: dict[str, dict] = {}
gradcam_maps: dict[str, np.ndarray | None] = {}
overlays: dict[str, np.ndarray | None] = {}
pil_images: dict[str, object] = {}
load_errors: dict[str, str] = {}

model_name_item = run_data.config.get("model", {}).get("name", fallback_model_name)

with st.spinner("Executing models on image…"):
    for model_cfg in selected_models_to_run:
        variant = model_cfg["variant"]
        ckpt_path = model_cfg["ckpt_path"]
        label = model_cfg["label"]

        # Preprocess
        pil_img, tensor = preprocess_image(image_bytes, model_name_item)
        if pil_img is None or tensor is None:
            load_errors[variant] = "Failed to preprocess image."
            continue

        try:
            # Load
            if variant != "v_b" and ckpt_path is None:
                load_errors[variant] = "Checkpoint path is missing."
                continue
            
            model = load_model_for_inference(model_name_item, ckpt_path)
            if model is None:
                load_errors[variant] = "Failed to load model architecture."
                continue

            # Predict
            t0 = time.perf_counter()
            # The base model v_b is evaluated on the whole 1000 classes, while anchor/pruned are restricted to sub-task target classes
            model_target_class_ids = None if variant == "v_b" else target_class_ids
            result = run_inference(model, tensor, class_names=class_names, top_k=5, target_class_ids=model_target_class_ids)
            t1 = time.perf_counter()
            result["latency_ms"] = (t1 - t0) * 1000
            inference_results[variant] = result
            pil_images[variant] = pil_img

            # GradCAM
            cam = compute_gradcam(model, tensor, target_class_idx=result.get("predicted_class_idx"))
            gradcam_maps[variant] = cam
            if cam is not None:
                overlays[variant] = overlay_gradcam(pil_img, cam, alpha=0.5)
            else:
                overlays[variant] = None

        except Exception as e:
            load_errors[variant] = str(e)

# ── Display results per model ─────────────────────────────────────────────────
st.markdown("### 🔍 Live Inference Results")

n_cols = len(selected_models_to_run)
result_cols = st.columns(max(n_cols, 1))

for col, model_cfg in zip(result_cols, selected_models_to_run):
    variant = model_cfg["variant"]
    color = model_cfg["color"]
    label = model_cfg["label"]

    with col:
        st.markdown(
            f'<div style="font-size:1rem;font-weight:700;color:{color};'
            f'padding:0.4rem 0 0.6rem;border-bottom:2px solid {color}40;margin-bottom:0.75rem;">'
            f'{label}</div>',
            unsafe_allow_html=True,
        )

        if variant in load_errors:
            st.error(f"❌ Model Load Error: {load_errors[variant]}")
            continue

        result = inference_results.get(variant)
        if not result:
            st.info(f"No result found for {label}.")
            continue

        # Display image / GradCAM overlay
        overlay = overlays.get(variant)
        if overlay is not None:
            st.image(overlay, caption=f"GradCAM Heatmap — {label}", use_container_width=True)
        else:
            img_resized = pil_images[variant].resize((224, 224))
            st.image(img_resized, caption=f"Input image — {label}", use_container_width=True)

        # Prediction Summary
        pred_name = result.get("predicted_class_name", "unknown")
        confidence = result.get("confidence", 0.0)
        latency_ms = result.get("latency_ms")
        latency_str = f"{latency_ms:.2f} ms" if latency_ms is not None else "—"
        throughput_str = f"{1000.0 / latency_ms:.1f} img/s" if latency_ms else "—"
        
        # Check if prediction is outside the subtask target classes
        outside_badge = ""
        pred_idx = result.get("predicted_class_idx")
        if target_class_ids is not None and pred_idx is not None and pred_idx not in target_class_ids:
            outside_badge = '<div style="margin-top:0.35rem;"><span class="stage-badge failed" style="font-size:0.75rem;padding:0.15rem 0.4rem;display:inline-block;">Outside Target Classes</span></div>'

        st.markdown(
            f'<div class="inference-card" style="margin-top:0.5rem;">'
            f'<div class="model-label">Prediction</div>'
            f'<div class="top-pred">{pred_name}</div>'
            f'<div class="top-conf" style="color:{color};">{confidence*100:.2f}% confidence</div>'
            f'{outside_badge}'
            f'<div style="font-size:0.78rem;color:var(--text-secondary);margin-top:0.5rem;border-top:1px dashed rgba(255,255,255,0.15);padding-top:0.5rem;display:flex;justify-content:space-between;">'
            f'<span>Speed: <strong>{latency_str}</strong></span>'
            f'<span>({throughput_str})</span>'
            f'</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Top-5 list
        st.markdown("**Top-5 Predictions**")
        top_labels = result.get("top_labels", [])
        top_probs = result.get("top_probs", [])
        for rank, (lbl, prob) in enumerate(zip(top_labels, top_probs), 1):
            pct = prob * 100.0
            st.markdown(
                f"""<div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.3rem;">
                  <span style="color:#8b949e;font-size:0.75rem;width:1rem;text-align:right;">#{rank}</span>
                  <div style="flex:1;min-width:0;">
                    <div style="font-size:0.8rem;color:#e6edf3;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;">{lbl}</div>
                    <div style="background:#21262d;border-radius:999px;height:5px;margin-top:2px;">
                      <div style="width:{min(pct,100):.1f}%;height:100%;background:{color};border-radius:999px;"></div>
                    </div>
                  </div>
                  <span style="color:{color};font-size:0.78rem;font-weight:600;width:3.5rem;text-align:right;">{pct:.1f}%</span>
                </div>""",
                unsafe_allow_html=True,
            )

# ── Cross-model comparison ─────────────────────────────────────────────────
if len(inference_results) > 1:
    st.markdown("<hr class='nuwa-divider'>", unsafe_allow_html=True)
    st.subheader("🔀 Cross-Model Agreement Analysis")

    all_preds = {v: r.get("predicted_class_name", "") for v, r in inference_results.items()}
    unique_preds = set(all_preds.values())
    all_agree = len(unique_preds) == 1

    if all_agree:
        agreed_class = list(unique_preds)[0]
        st.markdown(
            f'<div class="stage-badge complete" style="font-size:0.9rem;padding:0.4rem 1rem;">'
            f'✅ All models agree: <strong>{agreed_class}</strong></div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="stage-badge failed" style="font-size:0.9rem;padding:0.4rem 1rem;margin-bottom:1rem;">'
            '⚠️ Models disagree on predictions</div>',
            unsafe_allow_html=True,
        )
        for model_cfg in selected_models_to_run:
            v = model_cfg["variant"]
            if v in all_preds:
                st.markdown(
                    f'<span style="color:{model_cfg["color"]};font-weight:600;">{model_cfg["label"]}</span>: {all_preds[v]} &nbsp;',
                    unsafe_allow_html=True,
                )

    st.markdown("<br>", unsafe_allow_html=True)

    # Confidence delta table
    conf_table = []
    for model_cfg in selected_models_to_run:
        v = model_cfg["variant"]
        if v in inference_results:
            r = inference_results[v]
            lat = r.get("latency_ms")
            pred_idx = r.get("predicted_class_idx")
            is_target = "Yes" if (target_class_ids is None or pred_idx in target_class_ids) else "No (Outside)"
            conf_table.append({
                "Model": model_cfg["label"],
                "Predicted Class": r.get("predicted_class_name", "—"),
                "Confidence (%)": round(r.get("confidence", 0.0) * 100, 2),
                "In Sub-task Classes?": is_target,
                "Prediction Speed (ms)": round(lat, 2) if lat is not None else "—",
                "Throughput (img/s)": round(1000.0 / lat, 1) if lat else "—",
            })
    df_conf = pd.DataFrame(conf_table)
    st.dataframe(df_conf, use_container_width=True, hide_index=True)

    # Confidence bar chart
    fig_conf = go.Figure()
    for model_cfg in selected_models_to_run:
        v = model_cfg["variant"]
        if v in inference_results:
            r = inference_results[v]
            fig_conf.add_trace(go.Bar(
                name=model_cfg["label"],
                x=[model_cfg["label"]],
                y=[r.get("confidence", 0.0) * 100],
                marker_color=model_cfg["color"],
                text=[f"{r.get('confidence', 0.0)*100:.2f}%"],
                textposition="outside",
            ))
    apply_dark_theme(fig_conf, title="Prediction Confidence by Model (%)", height=300)
    st.plotly_chart(fig_conf, use_container_width=True)

    # Flip Analysis (Base vs Pruned)
    if "v_b" in inference_results and "v_e" in inference_results:
        pred_b = inference_results["v_b"].get("predicted_class_name", "")
        pred_e = inference_results["v_e"].get("predicted_class_name", "")
        conf_b = inference_results["v_b"].get("confidence", 0.0)
        conf_e = inference_results["v_e"].get("confidence", 0.0)

        if pred_b != pred_e:
            explanation_extra = ""
            if target_class_ids is not None and inference_results["v_b"].get("predicted_class_idx") not in target_class_ids:
                explanation_extra = "<br><span style='color:#58a6ff;'>💡 Note: The input image is outside the active sub-task classes. The Base model correctly identified it globally, whereas the specialized Pruned model is restricted to the sub-task classes.</span>"
            st.markdown(
                f"""<div class="glass-card" style="border-left:3px solid #f85149; margin-bottom: 1rem;">
                  <div style="font-weight:700;color:#f85149;margin-bottom:0.5rem;">⚠️ Prediction Flip Detected</div>
                  <div style="color:#e6edf3;">
                    Base predicted <strong style="color:{COLOR_B};">{pred_b}</strong> ({conf_b*100:.1f}%)<br>
                    Pruned predicted <strong style="color:{COLOR_E};">{pred_e}</strong> ({conf_e*100:.1f}%)<br><br>
                    <span style="color:#8b949e;font-size:0.85rem;">
                    This indicates the model behavior flipped after pruning.{explanation_extra}
                    </span>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )
        else:
            conf_delta = conf_e - conf_b
            delta_color = COLOR_E if conf_delta >= 0 else "#f85149"
            st.markdown(
                f"""<div class="glass-card" style="border-left:3px solid {COLOR_E}; margin-bottom: 1rem;">
                  <div style="font-weight:700;color:{COLOR_E};margin-bottom:0.5rem;">✅ Prediction Consistent</div>
                  <div style="color:#e6edf3;">
                    Both Base and Pruned agree on <strong>{pred_b}</strong>.<br>
                    Confidence delta (Pruned − Base):
                    <strong style="color:{delta_color};">{conf_delta*100:+.2f}%</strong>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )
