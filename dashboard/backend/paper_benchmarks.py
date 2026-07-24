"""Paper reference benchmarks from NuWa CVPR 2026 reproduction audit."""

from __future__ import annotations

from typing import Any

# DeiT-Base Table 1 reference values (paper, pruning_rate=0.40)
# Source: docs/reproduction_audit.md
PAPER_TABLE1_DEIT_BASE: dict[str, dict[str, float]] = {
    "T1-10": {"deit_base": 0.0, "anchor": 0.0, "nuwa_0.40": 0.0, "nuwa_0.60": 0.0},
    "T2-10": {"deit_base": 0.0, "anchor": 0.0, "nuwa_0.40": 0.0, "nuwa_0.60": 0.0},
    "T3-10": {"deit_base": 0.0, "anchor": 0.0, "nuwa_0.40": 0.0, "nuwa_0.60": 0.0},
    "T4-25": {"deit_base": 79.92, "anchor": 94.80, "nuwa_0.40": 94.40, "nuwa_0.60": 89.84},
    "T5-25": {"deit_base": 82.56, "anchor": 97.92, "nuwa_0.40": 97.04, "nuwa_0.60": 92.00},
    "T6-25": {"deit_base": 80.67, "anchor": 96.72, "nuwa_0.40": 96.72, "nuwa_0.60": 92.48},
    "T7-50": {"deit_base": 0.0, "anchor": 0.0, "nuwa_0.40": 0.0, "nuwa_0.60": 0.0},
    "T8-50": {"deit_base": 0.0, "anchor": 0.0, "nuwa_0.40": 0.0, "nuwa_0.60": 0.0},
    "T9-50": {"deit_base": 0.0, "anchor": 0.0, "nuwa_0.40": 0.0, "nuwa_0.60": 0.0},
}

PAPER_GFLOPS: dict[str, float] = {
    "deit_base_patch16_224": 17.57,
    "deit_small_patch16_224": 4.25,
    "deit_tiny_patch16_224": 1.26,
    "vit_large_patch16_224": 61.60,
}

PAPER_HYPERPARAMETERS: dict[str, Any] = {
    "skp.steps": 10000,
    "skp.batch_size": 1,
    "skp.lr_mask": 0.001,
    "skp.lr_beta": 0.1,
    "skp.weight_decay": 0.05,
    "skp.beta_init": 5.0,
    "ofp.calibration_samples": 128,
    "ofp.sampling": "random",
    "ofp.mlp_target": "uniform",
    "ofp.align_to": 8,
    "ofp.w2_strategy": "optimize",
    "experiment.seed": 42,
    "experiment.pruning_rate_40": 0.40,
    "experiment.pruning_rate_60": 0.60,
    "anchor_pruning_rate_avg": 0.2261,
}


def get_paper_metric(
    sub_task: str,
    pruning_rate: float,
    model_variant: str = "nuwa",
) -> float | None:
    """Return paper top-1 accuracy (%) for a sub-task and pruning rate."""
    row = PAPER_TABLE1_DEIT_BASE.get(sub_task)
    if not row:
        return None
    if model_variant == "deit_base":
        return row.get("deit_base") or None
    if model_variant == "anchor":
        return row.get("anchor") or None
    key = "nuwa_0.60" if pruning_rate >= 0.55 else "nuwa_0.40"
    val = row.get(key, 0.0)
    return val if val > 0 else None


def compare_with_paper(
    sub_task: str,
    pruning_rate: float,
    impl_top1: float,
    model_variant: str = "nuwa",
) -> dict[str, Any]:
    """Compare implementation metric against paper reference."""
    paper_val = get_paper_metric(sub_task, pruning_rate, model_variant)
    if paper_val is None:
        return {
            "paper_value": None,
            "impl_value": impl_top1,
            "difference": None,
            "percent_error": None,
            "status": "no_reference",
            "explanation": f"No paper reference for sub-task {sub_task} / {model_variant}.",
        }

    impl_pct = impl_top1 * 100 if impl_top1 <= 1.0 else impl_top1
    diff = impl_pct - paper_val
    pct_err = (diff / paper_val * 100) if paper_val != 0 else 0.0
    tolerance = 1.0

    if abs(diff) <= tolerance:
        status = "within_tolerance"
        explanation = f"Within ±{tolerance}% of paper reference ({paper_val:.2f}%)."
    elif diff > 0:
        status = "above_paper"
        explanation = f"Implementation exceeds paper by {diff:.2f} percentage points."
    else:
        status = "below_paper"
        explanation = (
            f"Implementation is {abs(diff):.2f}pp below paper. "
            "Possible causes: fixture vs real ImageNet, SKP step count, calibration size."
        )

    return {
        "paper_value": paper_val,
        "impl_value": impl_pct,
        "difference": round(diff, 3),
        "percent_error": round(pct_err, 3),
        "status": status,
        "explanation": explanation,
    }
