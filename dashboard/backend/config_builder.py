"""YAML configuration builder for the NuWa Experiment Builder page.

Generates valid NuWaConfig-compatible YAML from UI parameters.
Validates using the actual Pydantic schema and writes configs to disk.
"""

from __future__ import annotations

import sys
import logging
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def build_config_dict(
    *,
    experiment_name: str,
    model_name: str,
    dataset_root: str,
    sub_task: str = "full-1000",
    sub_task_file: str | None = None,
    pruning_rate: float = 0.40,
    seed: int = 42,
    # SKP
    skp_steps: int = 10000,
    skp_batch_size: int = 1,
    skp_lr_mask: float = 0.001,
    skp_lr_beta: float = 0.1,
    skp_weight_decay: float = 0.05,
    skp_beta_init: float = 5.0,
    skp_eval_every: int = 1000,
    skp_head_focus: bool = True,
    # OFP
    ofp_calibration_samples: int = 128,
    ofp_sampling: str = "random",
    ofp_mlp_target: str = "uniform",
    ofp_align_to: int = 8,
    ofp_w2_strategy: str = "optimize",
    ofp_rho: float | None = None,
    # Hardware
    hardware_profile: str = "rtx3050_4gb",
    gpu_amp: str = "auto",
    # Logging
    log_level: str = "INFO",
    # Pipeline
    stages: list[str] | None = None,
    # Output
    output_dir: str | None = None,
) -> dict[str, Any]:
    """Build a NuWaConfig-compatible dictionary from UI parameters.

    Returns:
        Dict suitable for yaml.safe_dump() and NuWaConfig.model_validate().
    """
    if stages is None:
        stages = ["skp", "head_focus", "ofp", "eval"]
    if output_dir is None:
        output_dir = f"runs/${{{experiment_name}}}"
        output_dir = f"runs/${{experiment.name}}"

    return {
        "experiment": {
            "name": experiment_name,
            "seed": seed,
            "output_dir": output_dir,
            "pruning_rate": pruning_rate,
            "retrain": False,
        },
        "model": {
            "name": model_name,
            "pretrained": True,
            "checkpoint": None,
        },
        "dataset": {
            "name": "imagenet",
            "root": dataset_root,
            "sub_task": sub_task,
            "sub_task_file": sub_task_file,
            "train_split": "train",
            "val_split": "val",
            "num_workers": None,
        },
        "skp": {
            "steps": skp_steps,
            "batch_size": skp_batch_size,
            "lr_mask": skp_lr_mask,
            "lr_beta": skp_lr_beta,
            "weight_decay": skp_weight_decay,
            "beta_init": skp_beta_init,
            "mask_init": "ones",
            "optimizer": "adamw",
            "lr_scheduler": "constant",
            "apply_to": "mlp",
            "eval_every": skp_eval_every,
            "head_focus": skp_head_focus,
            "non_target_bias": -1_000_000_000.0,
            "diag_every": 500,
        },
        "ofp": {
            "calibration_samples": ofp_calibration_samples,
            "sampling": ofp_sampling,
            "mlp_target": ofp_mlp_target,
            "align_to": ofp_align_to,
            "w2_strategy": ofp_w2_strategy,
            "rho": ofp_rho,
            "rho_strategy": "polynomial",
        },
        "logging": {
            "level": log_level,
            "log_to_file": True,
        },
        "hardware": {
            "profile": hardware_profile,
            "amp": gpu_amp,
            "gradient_checkpointing": "auto",
            "max_calibration_chunk": "auto",
        },
        "cache": {
            "backend": "disk",
            "dir": ".cache/nuwa",
            "enabled": True,
        },
        "pipeline": {
            "stages": stages,
        },
        "extensions": {
            "enabled": [],
        },
    }


def validate_config(config_dict: dict[str, Any]) -> list[str]:
    """Validate a config dict using NuWaConfig Pydantic schema.

    Returns:
        List of validation error messages. Empty list means valid.
    """
    errors: list[str] = []
    try:
        root = _project_root()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))

        import nuwa.data.calibration_sampler  # noqa: F401
        import nuwa.ofp.closed_form_solver  # noqa: F401
        import nuwa.ofp.dimension_planner  # noqa: F401
        from nuwa.core.config import NuWaConfig
        from nuwa.registry import MLP_TARGET_REGISTRY, SAMPLING_REGISTRY, W2_STRATEGY_REGISTRY

        ofp = config_dict.get("ofp", {})
        sampling = ofp.get("sampling")
        mlp_target = ofp.get("mlp_target")
        w2_strategy = ofp.get("w2_strategy")
        if sampling and not SAMPLING_REGISTRY.contains(sampling):
            errors.append(f"Unknown OFP sampling strategy: {sampling}")
        if mlp_target and not MLP_TARGET_REGISTRY.contains(mlp_target):
            errors.append(f"Unknown OFP MLP target allocation: {mlp_target}")
        if w2_strategy and not W2_STRATEGY_REGISTRY.contains(w2_strategy):
            errors.append(f"Unknown OFP W2 strategy: {w2_strategy}")

        try:
            NuWaConfig.model_validate(config_dict)
        except Exception as e:
            errors.append(str(e))

        if errors:
            return errors
        return []
    except Exception as e:
        return [str(e)]


def save_config(config_dict: dict[str, Any], name: str) -> Path:
    """Write config to configs/experiments/<name>.yaml.

    Args:
        config_dict: The config dictionary.
        name: Experiment name (used as filename).

    Returns:
        Path to the written config file.
    """
    root = _project_root()
    experiments_dir = root / "configs" / "experiments"
    experiments_dir.mkdir(parents=True, exist_ok=True)

    # Sanitize name for filesystem
    safe_name = "".join(c if (c.isalnum() or c in "_-") else "_" for c in name)
    config_path = experiments_dir / f"{safe_name}.yaml"

    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config_dict, f, sort_keys=False, allow_unicode=True)

    return config_path


def estimate_runtime(config_dict: dict[str, Any]) -> dict[str, float]:
    """Rough runtime estimates based on config parameters.

    These are empirical heuristics from observed run times, NOT precise predictions.
    They scale approximately linearly with SKP steps and calibration samples.

    Returns:
        Dict with keys: skp_minutes, ofp_minutes, eval_minutes, total_minutes.
    """
    skp_steps = config_dict.get("skp", {}).get("steps", 10000)
    calib = config_dict.get("ofp", {}).get("calibration_samples", 128)

    # Empirical: 200 steps ≈ 51s on RTX 3050 4GB → ~15s/step for full-1000
    # Scale by steps, cap at reasonable max
    skp_min = max(1.0, (skp_steps / 200) * 0.85)

    # OFP ≈ 218s for 128 samples on full-1000 → ~1.7s per sample
    ofp_min = max(1.0, (calib / 128) * 3.65)

    # Eval ≈ 500s for 3923 images → ~0.13s per image
    eval_min = max(1.0, 8.5)

    total_min = skp_min + ofp_min + eval_min

    return {
        "skp_minutes": round(skp_min, 1),
        "ofp_minutes": round(ofp_min, 1),
        "eval_minutes": round(eval_min, 1),
        "total_minutes": round(total_min, 1),
    }


def estimate_gpu_memory(config_dict: dict[str, Any]) -> dict[str, float]:
    """Rough peak GPU memory estimates in GB.

    Returns:
        Dict with keys: skp_gb, ofp_gb, eval_gb, peak_gb.
    """
    # Empirical from real run:
    # SKP:  866 MB, OFP: 1372 MB, Eval: 2826 MB
    return {
        "skp_gb": 0.87,
        "ofp_gb": 1.37,
        "eval_gb": 2.83,
        "peak_gb": 2.83,
    }


def get_available_models() -> list[str]:
    """Return list of supported ViT model names dynamically from MODEL_REGISTRY."""
    try:
        root = _project_root()
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        # Ensure registry entries are populated by importing the module
        import nuwa.models.registry_entries  # noqa: F401
        from nuwa.registry import MODEL_REGISTRY
        models = MODEL_REGISTRY.list()
        if models:
            return models
    except Exception as exc:
        logger.warning("Could not load model registry dynamically: %s", exc)
    # Fallback to known models
    return [
        "deit_base_patch16_224",
        "deit_small_patch16_224",
        "deit_tiny_patch16_224",
        "vit_base_patch16_224",
        "vit_large_patch16_224",
    ]


def get_available_hardware_profiles() -> list[str]:
    """Return available hardware profiles from configs/hardware/."""
    root = _project_root()
    profiles = []
    for d in [root / "configs" / "hardware", root / "nuwa" / "hardware" / "profiles"]:
        if d.exists():
            for p in d.glob("*.yaml"):
                if p.stem not in profiles:
                    profiles.append(p.stem)
    if not profiles:
        profiles = ["rtx3050_4gb", "rtx3080_10gb", "cpu"]
    return sorted(profiles)


def create_subtask_file(
    class_ids: list[int],
    name: str,
) -> Path:
    """Write a sub-task .txt file to data/sub_task/imagenet/<name>.txt.

    Args:
        class_ids: List of official ImageNet class IDs (0–999).
        name: Sub-task name, e.g. "custom-25".

    Returns:
        Path to the written file.
    """
    root = _project_root()
    sub_task_dir = root / "data" / "sub_task" / "imagenet"
    sub_task_dir.mkdir(parents=True, exist_ok=True)

    file_path = sub_task_dir / f"{name}.txt"
    content = ",".join(str(cid) for cid in sorted(class_ids))
    file_path.write_text(content, encoding="utf-8")
    return file_path
