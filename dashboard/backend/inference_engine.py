"""Single-image inference engine for the NuWa Inference Studio.

Loads timm models and runs inference with GradCAM visualization.
Uses pre-computed prediction_results.json where live model loading is unavailable.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

logger = logging.getLogger(__name__)


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def _ensure_nuwa_in_path() -> None:
    root = str(_project_root())
    if root not in sys.path:
        sys.path.insert(0, root)


@st.cache_resource(show_spinner=True)
def load_model_for_inference(model_name: str, checkpoint_path: str | None = None):
    """Load a timm model for single-image inference.

    Args:
        model_name: timm model name (e.g., 'deit_base_patch16_224').
        checkpoint_path: Optional path to local checkpoint file.

    Returns:
        Loaded PyTorch model in eval mode, or None on failure.
    """
    _ensure_nuwa_in_path()
    try:
        import timm
        import torch
        if checkpoint_path:
            ckpt_path = Path(checkpoint_path)
            if ckpt_path.exists():
                model = _load_nuwa_checkpoint(model_name, ckpt_path)
            else:
                raise FileNotFoundError(f"Checkpoint path not found: {ckpt_path}")
        else:
            model = timm.create_model(model_name, pretrained=True)
        model.eval()
        return model
    except Exception as e:
        logger.error("Failed to load model %s: %s", model_name, e)
        return None


def preprocess_image(image_bytes: bytes, model_name: str = "deit_base_patch16_224"):
    """Preprocess a raw image bytes object for inference.

    Args:
        image_bytes: Raw image bytes (from st.file_uploader).
        model_name: Model name for timm transform resolution.

    Returns:
        Tuple of (PIL.Image, torch.Tensor) where tensor is (1, C, H, W).
    """
    try:
        import timm
        import torch
        from PIL import Image
        import io

        pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        try:
            data_config = timm.data.resolve_model_data_config(model_name)
        except Exception:
            data_config = {
                "input_size": (3, 224, 224),
                "interpolation": "bicubic",
                "mean": (0.485, 0.456, 0.406),
                "std": (0.229, 0.224, 0.225),
                "crop_pct": 0.9,
            }

        transform = timm.data.create_transform(**data_config, is_training=False)
        tensor = transform(pil_img).unsqueeze(0)
        return pil_img, tensor
    except Exception as e:
        logger.error("Failed to preprocess image: %s", e)
        return None, None


def run_inference(
    model,
    tensor,
    class_names: list[str] | None = None,
    top_k: int = 5,
    target_class_ids: list[int] | tuple[int, ...] | None = None,
) -> dict[str, Any]:
    """Run inference and return top-k predictions.

    Args:
        model: PyTorch model in eval mode.
        tensor: Input tensor (1, C, H, W).
        class_names: Optional list of 1000 class names for label lookup.
        top_k: Number of top predictions to return.
        target_class_ids: Optional list/tuple of target class indices to restrict predictions to.

    Returns:
        Dict with: logits, top_indices, top_probs, top_labels, predicted_class_idx.
    """
    try:
        import torch
        import torch.nn.functional as F

        with torch.no_grad():
            logits = model(tensor)
            if target_class_ids is not None:
                mask = torch.ones_like(logits) * -1e9
                for cid in target_class_ids:
                    mask[..., cid] = 0.0
                logits = logits + mask
            probs = F.softmax(logits, dim=-1)[0]

        k = min(top_k, probs.shape[0])
        if target_class_ids is not None:
            k = min(k, len(target_class_ids))
        top_probs, top_indices = torch.topk(probs, k)

        top_probs_list = top_probs.tolist()
        top_indices_list = top_indices.tolist()

        # Resolve labels
        top_labels = []
        for idx in top_indices_list:
            if class_names and idx < len(class_names):
                top_labels.append(class_names[idx])
            else:
                top_labels.append(f"class_{idx}")

        return {
            "logits": logits[0].tolist(),
            "top_probs": top_probs_list,
            "top_indices": top_indices_list,
            "top_labels": top_labels,
            "predicted_class_idx": top_indices_list[0],
            "predicted_class_name": top_labels[0] if top_labels else "unknown",
            "confidence": top_probs_list[0],
        }
    except Exception as e:
        logger.error("Inference failed: %s", e)
        return {}


def compute_gradcam(
    model,
    tensor,
    target_class_idx: int | None = None,
) -> np.ndarray | None:
    """Compute GradCAM saliency map for the given model and input.

    Args:
        model: PyTorch model (must have .blocks[-1] for timm ViT).
        tensor: Input tensor (1, C, H, W).
        target_class_idx: Class index for gradient computation. If None, uses argmax.

    Returns:
        2D numpy array (H, W) with saliency values in [0, 1], or None on failure.
    """
    try:
        import torch
        import torch.nn.functional as F

        model.eval()
        activations = []
        gradients = []

        # Hook into the last transformer block
        target_layer = None
        if hasattr(model, "blocks") and len(model.blocks) > 0:
            target_layer = model.blocks[-1].norm1

        if target_layer is None:
            return None

        def forward_hook(module, input, output):
            activations.append(output.detach())

        def backward_hook(module, grad_in, grad_out):
            gradients.append(grad_out[0].detach())

        fh = target_layer.register_forward_hook(forward_hook)
        bh = target_layer.register_backward_hook(backward_hook)

        tensor_req = tensor.clone().requires_grad_(True)
        logits = model(tensor_req)

        if target_class_idx is None:
            target_class_idx = logits.argmax(dim=-1).item()

        score = logits[0, target_class_idx]
        model.zero_grad()
        score.backward()

        fh.remove()
        bh.remove()

        if not activations or not gradients:
            return None

        act = activations[0][0]   # (seq_len, dim)
        grad = gradients[0][0]    # (seq_len, dim)

        # Weight activations by gradient magnitudes
        weights = grad.mean(dim=-1, keepdim=True)   # (seq_len, 1)
        cam = (act * weights).sum(dim=-1)            # (seq_len,)
        cam = F.relu(cam)

        # Remove CLS token
        patch_cam = cam[1:] if cam.shape[0] > 1 else cam

        # Reshape to 2D grid (14×14 for patch16_224)
        n_patches = patch_cam.shape[0]
        grid_size = int(n_patches ** 0.5)
        if grid_size * grid_size != n_patches:
            return None

        cam_2d = patch_cam.reshape(grid_size, grid_size).cpu().numpy()

        # Normalize to [0, 1]
        cam_min, cam_max = cam_2d.min(), cam_2d.max()
        if cam_max > cam_min:
            cam_2d = (cam_2d - cam_min) / (cam_max - cam_min)
        else:
            cam_2d = np.zeros_like(cam_2d)

        return cam_2d

    except Exception as e:
        logger.warning("GradCAM computation failed: %s", e)
        return None


def overlay_gradcam(
    pil_image,
    cam: np.ndarray,
    alpha: float = 0.5,
) -> np.ndarray:
    """Overlay a GradCAM heatmap on the original PIL image.

    Args:
        pil_image: Original PIL Image.
        cam: GradCAM array (H_grid, W_grid) in [0, 1].
        alpha: Blend factor.

    Returns:
        RGB numpy array (H, W, 3) with overlay applied.
    """
    import cv2
    import numpy as np

    # Resize CAM to image size
    img_np = np.array(pil_image.resize((224, 224)))
    cam_resized = cv2.resize(cam, (224, 224))

    # Apply colormap
    heatmap = cv2.applyColorMap((cam_resized * 255).astype(np.uint8), cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    # Blend
    overlay = (alpha * heatmap_rgb + (1 - alpha) * img_np).astype(np.uint8)
    return overlay


@st.cache_resource(show_spinner=False)
def get_imagenet_class_names() -> list[str]:
    """Load ImageNet-1K class description strings via timm."""
    try:
        from timm.data.imagenet_info import ImageNetInfo
        info = ImageNetInfo(subset="imagenet-1k")
        return list(info.label_descriptions())
    except Exception:
        return [f"class_{i}" for i in range(1000)]


@st.cache_resource(show_spinner=True)
def load_model_from_checkpoint(model_name: str, state_dict_path: str):
    """Load a timm model and inject a saved state dict from a .pth file.

    Differs from load_model_for_inference in that it always creates the model
    architecture and then loads weights — no pretrained download needed.

    Args:
        model_name: timm architecture name.
        state_dict_path: Absolute path to a .pth file containing a state_dict.

    Returns:
        Model in eval mode, or None on failure.
    """
    _ensure_nuwa_in_path()
    try:
        model = _load_nuwa_checkpoint(model_name, Path(state_dict_path))
        model.eval()
        logger.info("Loaded checkpoint from %s into %s", state_dict_path, model_name)
        return model
    except Exception as e:
        logger.error("Failed to load checkpoint %s: %s", state_dict_path, e)
        return None


def _load_nuwa_checkpoint(model_name: str, checkpoint_path: Path):
    """Load a NuWa checkpoint without losing structural pruning information.

    New runs store ``nuwa_model_bundle_v1`` files containing the actual pruned
    module graph. Legacy raw state_dict checkpoints are supported only when they
    fit the unpruned timm architecture; incompatible structural checkpoints fail
    loudly so the dashboard never substitutes an incorrect model.
    """
    import timm
    import torch

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and payload.get("format") == "nuwa_model_bundle_v1":
        model = payload.get("model")
        if model is None:
            raise ValueError(f"NuWa checkpoint bundle has no model object: {checkpoint_path}")
        model.eval()
        return model

    state = payload
    if isinstance(payload, dict) and "state_dict" in payload:
        state = payload["state_dict"]

    if not isinstance(state, dict):
        raise TypeError(f"Unsupported checkpoint payload in {checkpoint_path}")

    model = timm.create_model(model_name, pretrained=False)
    try:
        model.load_state_dict(state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Legacy checkpoint is not structurally compatible with the base timm "
            "architecture. Re-run the experiment to produce NuWa model bundles."
        ) from exc
    model.eval()
    return model


def find_run_checkpoints(run_dir: str) -> dict[str, str | None]:
    """Find v_b/v_a/v_e model checkpoints in a run directory.

    Args:
        run_dir: Path to run directory (e.g. runs/my_experiment_20240101_120000).

    Returns:
        Dict with keys 'v_b', 'v_a', 'v_e' mapping to absolute paths or None.
    """
    run_path = Path(run_dir)
    result: dict[str, str | None] = {"v_b": None, "v_a": None, "v_e": None}
    for key in result:
        candidate = run_path / f"{key}_model.pth"
        if candidate.exists():
            result[key] = str(candidate)
    return result


def get_model_info(model) -> dict[str, Any]:
    """Estimate parameter count and GFLOPs for a model.

    Args:
        model: PyTorch model.

    Returns:
        Dict with num_params (int), num_params_M (float), gflops (float | None).
    """
    try:
        num_params = sum(p.numel() for p in model.parameters())
        info: dict[str, Any] = {
            "num_params": num_params,
            "num_params_M": num_params / 1e6,
            "gflops": None,
        }
        try:
            import torch
            from fvcore.nn import FlopCountAnalysis
            dummy = torch.zeros(1, 3, 224, 224)
            flops = FlopCountAnalysis(model, dummy)
            info["gflops"] = flops.total() / 1e9
        except Exception:
            pass
        return info
    except Exception as e:
        logger.warning("Could not compute model info: %s", e)
        return {"num_params": 0, "num_params_M": 0.0, "gflops": None}
