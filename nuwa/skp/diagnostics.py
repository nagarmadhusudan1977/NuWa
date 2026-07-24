"""Diagnostics and instrumentation for the SKP mask-learning phase.

This module is INSTRUMENTATION ONLY.  It has zero effect on gradient flow,
optimiser state, or any model weights.  All functions are called from
SkpTrainer after the optimiser step is complete.

Two outputs are produced:
  1. Per-step console/log lines showing β statistics and neuron retention
     (printed every ``log_every`` steps, configurable via SKPConfig).
  2. A CSV file written to ``run_dir/skp_beta_evolution.csv`` recording
     (step, layer, mean_beta, mean_sigmoid, neurons_retained) for offline
     plotting and the Phase-2 β-evolution analysis.
"""

from __future__ import annotations

import csv
import logging
import math
from pathlib import Path
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from nuwa.skp.mask_learner import MaskLearner

logger = logging.getLogger(__name__)

_CSV_HEADER = ["step", "layer", "mean_beta", "mean_sigmoid", "neurons_retained", "total_neurons", "pct_retained"]


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _layer_stats(
    mask_learner: "MaskLearner",
) -> list[dict]:
    """Return per-layer β / retention statistics (no gradients, no side effects)."""
    stats = []
    with torch.no_grad():
        for key in sorted(mask_learner.masks.keys(), key=int):
            idx = int(key)
            M: torch.Tensor = mask_learner.masks[key].detach().float()
            beta: torch.Tensor = mask_learner.betas[key].detach().float()

            mean_beta = float(beta.mean().item())
            min_beta  = float(beta.min().item())
            max_beta  = float(beta.max().item())
            sig_beta  = float(torch.sigmoid(beta).mean().item())

            # k = floor(sigmoid(beta) * numel)  — matches binarizer forward
            numel = M.numel()
            k = max(0, min(math.floor(sig_beta * numel), numel))

            stats.append(
                {
                    "layer":              idx,
                    "mean_beta":          mean_beta,
                    "min_beta":           min_beta,
                    "max_beta":           max_beta,
                    "mean_sigmoid":       sig_beta,
                    "neurons_retained":   k,
                    "total_neurons":      numel,
                    "pct_retained":       100.0 * k / numel if numel > 0 else 0.0,
                    "mask_sparsity":      float((M < 0.5).float().mean().item()),
                }
            )
    return stats


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def log_beta_snapshot(
    step: int,
    mask_learner: "MaskLearner",
    total_steps: int,
) -> list[dict]:
    """Log a formatted β / retention snapshot to the Python logger.

    Args:
        step: Current training step (1-indexed).
        mask_learner: MaskLearner holding mask and beta parameters.
        total_steps: Total number of SKP training steps (for context).

    Returns:
        List of per-layer stat dicts (also consumed by the CSV writer).
    """
    stats = _layer_stats(mask_learner)

    separator = "-" * 60
    logger.info(
        "[SKP Diagnostics] Step %d / %d  ------------------------------",
        step,
        total_steps,
    )

    total_retained = 0
    total_neurons  = 0

    for s in stats:
        logger.info(
            "%s\n"
            "  Layer %2d\n"
            "  beta :  mean = %+.4f  |  min = %+.4f  |  max = %+.4f\n"
            "  sigmoid(beta) = %.4f\n"
            "  Retained neurons : %d / %d  (%.2f%%)\n"
            "  Mask sparsity    : %.4f",
            separator,
            s["layer"],
            s["mean_beta"],
            s["min_beta"],
            s["max_beta"],
            s["mean_sigmoid"],
            s["neurons_retained"],
            s["total_neurons"],
            s["pct_retained"],
            s["mask_sparsity"],
        )
        total_retained += s["neurons_retained"]
        total_neurons  += s["total_neurons"]

    avg_beta      = sum(s["mean_beta"]     for s in stats) / len(stats) if stats else 0.0
    avg_sigmoid   = sum(s["mean_sigmoid"]  for s in stats) / len(stats) if stats else 0.0
    avg_retained  = total_retained / len(stats)               if stats else 0.0
    avg_pct       = 100.0 * total_retained / total_neurons    if total_neurons > 0 else 0.0

    logger.info(
        "%s\n"
        "  [GLOBAL]  avg_beta = %+.4f  |  avg_sigmoid(beta) = %.4f\n"
        "            avg_retained = %.1f  |  total_retained = %d / %d  (%.2f%%)",
        separator,
        avg_beta,
        avg_sigmoid,
        avg_retained,
        total_retained,
        total_neurons,
        avg_pct,
    )

    return stats


def append_csv_rows(
    run_dir: Path,
    step: int,
    stats: list[dict],
) -> None:
    """Append one row per layer to ``run_dir/skp_beta_evolution.csv``.

    The file is created with a header on first write and then appended to,
    so the CSV always represents the full training trajectory even across
    checkpoint-resume restarts.

    Args:
        run_dir: Experiment run directory.
        step: Current training step.
        stats: Per-layer stats from :func:`log_beta_snapshot`.
    """
    csv_path = run_dir / "skp_beta_evolution.csv"
    write_header = not csv_path.exists()

    try:
        with csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=_CSV_HEADER, extrasaction="ignore")
            if write_header:
                writer.writeheader()
            for s in stats:
                writer.writerow(
                    {
                        "step":              step,
                        "layer":             s["layer"],
                        "mean_beta":         f"{s['mean_beta']:.6f}",
                        "mean_sigmoid":      f"{s['mean_sigmoid']:.6f}",
                        "neurons_retained":  s["neurons_retained"],
                        "total_neurons":     s["total_neurons"],
                        "pct_retained":      f"{s['pct_retained']:.4f}",
                    }
                )
    except Exception as exc:
        # Never crash SKP training because of a CSV write failure
        logger.warning("SKP diagnostics: failed to write CSV at step %d: %s", step, exc)


def log_neuron_retention_table(
    mask_learner: "MaskLearner",
) -> None:
    """Log the final per-layer neuron-retention table after SKP training.

    This is Phase 4 of the research audit — it reports exactly how many
    neurons each block lost vs. retained, and whether pruning is uniform,
    biased toward early/late blocks, or layer-aware.

    Args:
        mask_learner: MaskLearner after training is complete.
    """
    stats = _layer_stats(mask_learner)

    separator = "=" * 72
    header_fmt = "  {:<8} {:>10} {:>12} {:>12} {:>10}"
    row_fmt    = "  {layer:<8} {total_neurons:>10} {neurons_retained:>12} {removed:>12} {pct_retained:>9.2f}%"

    logger.info(separator)
    logger.info("  [Phase 4] SKP Final Neuron-Retention Distribution")
    logger.info(separator)
    logger.info(
        header_fmt.format("Layer", "Original", "Retained", "Removed", "Ret %")
    )
    logger.info("  " + "-" * 68)

    total_orig     = 0
    total_retained = 0

    for s in stats:
        removed = s["total_neurons"] - s["neurons_retained"]
        logger.info(
            row_fmt.format(
                layer=s["layer"],
                total_neurons=s["total_neurons"],
                neurons_retained=s["neurons_retained"],
                removed=removed,
                pct_retained=s["pct_retained"],
            )
        )
        total_orig     += s["total_neurons"]
        total_retained += s["neurons_retained"]

    total_removed   = total_orig - total_retained
    total_pct       = 100.0 * total_retained / total_orig if total_orig > 0 else 0.0
    pruning_ratio   = 100.0 - total_pct

    logger.info("  " + "-" * 68)
    logger.info(
        row_fmt.format(
            layer="TOTAL",
            total_neurons=total_orig,
            neurons_retained=total_retained,
            removed=total_removed,
            pct_retained=total_pct,
        )
    )
    logger.info(separator)
    logger.info(
        "  SKP pruning ratio (neurons removed): %.2f%%", pruning_ratio
    )

    # --- Uniformity analysis ---
    pct_values = [s["pct_retained"] for s in stats]
    if len(pct_values) > 1:
        pct_mean  = sum(pct_values) / len(pct_values)
        pct_std   = (sum((v - pct_mean) ** 2 for v in pct_values) / len(pct_values)) ** 0.5
        pct_range = max(pct_values) - min(pct_values)

        # Early (first half) vs late (second half) bias
        mid       = len(pct_values) // 2
        early_avg = sum(pct_values[:mid]) / mid if mid > 0 else 0.0
        late_avg  = sum(pct_values[mid:]) / (len(pct_values) - mid) if (len(pct_values) - mid) > 0 else 0.0

        logger.info("")
        logger.info("  [Uniformity Analysis]")
        logger.info(
            "    mean_retention = %.2f%%  |  std = %.2f%%  |  range = %.2f%%",
            pct_mean, pct_std, pct_range,
        )
        if pct_std < 2.0:
            logger.info("    Distribution: UNIFORM  (std < 2%% - pruning is layer-agnostic)")
        elif pct_std < 8.0:
            logger.info("    Distribution: MILDLY LAYER-AWARE  (2%% <= std < 8%%)")
        else:
            logger.info("    Distribution: STRONGLY LAYER-AWARE  (std >= 8%%)")

        if abs(early_avg - late_avg) < 3.0:
            logger.info(
                "    Early/Late bias: NONE  (early=%.2f%%  late=%.2f%%)",
                early_avg, late_avg,
            )
        elif early_avg > late_avg:
            logger.info(
                "    Early/Late bias: BIASED TOWARD EARLY BLOCKS  (early=%.2f%%  late=%.2f%%)",
                early_avg, late_avg,
            )
        else:
            logger.info(
                "    Early/Late bias: BIASED TOWARD LATER BLOCKS  (early=%.2f%%  late=%.2f%%)",
                early_avg, late_avg,
            )
    logger.info(separator)
