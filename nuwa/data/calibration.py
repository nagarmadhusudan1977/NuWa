"""Calibration dataset construction with registry-backed sample selection."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

from torch.utils.data import DataLoader, Subset

from nuwa.core.interfaces import SubTask
from nuwa.data.imagenet import build_dataloader, build_dataset
from nuwa.registry import SAMPLING_REGISTRY

logger = logging.getLogger(__name__)


def build_calibration_dataloader(
    *,
    sub_task: SubTask,
    root: str | Path,
    model_name: str,
    batch_size: int,
    calibration_samples: int,
    sampling: str,
    seed: int,
    split: Literal["calibration", "test"] = "calibration",
    num_workers: int | None = None,
    train_split: str = "train",
    val_split: str = "val",
) -> DataLoader:
    """Build a dataloader over up to K deterministically selected calibration indices.

    Uses ``SAMPLING_REGISTRY`` so ``ofp.sampling`` (e.g. ``random``) controls index
    selection independently of DataLoader shuffle order.

    If fewer than ``calibration_samples`` images are available (e.g. on ImageNet-mini),
    this never raises: it uses every available sample instead, logs a clear warning, and
    records both the requested and actual sample counts as attributes on the returned
    DataLoader (``nuwa_calibration_requested`` / ``nuwa_calibration_used``) so pipeline
    stages can surface the real count in run metrics.

    Args:
        sub_task: ImageNet sub-task definition.
        root: ImageNet dataset root directory.
        model_name: timm model name for transform resolution.
        batch_size: Batch size for calibration forwards.
        calibration_samples: Requested number of images K to select.
        sampling: Registry key under ``SAMPLING_REGISTRY``.
        seed: Experiment seed for deterministic index selection.
        split: Dataset split (``calibration`` uses train, ``test`` uses val).
        num_workers: DataLoader worker count (``None`` auto-resolves).
        train_split: Folder name under ``root`` holding the training split.
        val_split: Folder name under ``root`` holding the validation split.

    Returns:
        DataLoader yielding at most ``calibration_samples`` images total (fewer only when
        the dataset does not contain that many, in which case a warning is logged).

    Raises:
        ValueError: If ``calibration_samples`` is not positive.
    """
    if calibration_samples <= 0:
        raise ValueError(f"calibration_samples must be positive, got {calibration_samples}.")

    dataset = build_dataset(
        sub_task=sub_task,
        root=root,
        split=split,
        model_name=model_name,
        train_split=train_split,
        val_split=val_split,
    )

    requested = calibration_samples
    available = len(dataset)
    if requested > available:
        logger.warning(
            "Requested ofp.calibration_samples=%d exceeds the %d samples available for "
            "sub-task '%s' (split=%s). Using all %d available samples instead of failing; "
            "the actual count used is recorded in run metrics.",
            requested,
            available,
            sub_task.name,
            split,
            available,
        )
        calibration_samples = available

    sampler_cls = SAMPLING_REGISTRY.get(sampling)
    indices = sampler_cls()(dataset, calibration_samples, seed)
    subset = Subset(dataset, indices)
    loader = build_dataloader(
        dataset=subset,
        batch_size=batch_size,
        shuffle=False,
        seed=seed,
        num_workers=num_workers,
    )
    # Provenance metadata for downstream metric logging (see nuwa/pipeline/stages/ofp_stage.py).
    loader.nuwa_calibration_requested = requested
    loader.nuwa_calibration_used = calibration_samples

    logger.info(
        "Calibration set ready | sub_task=%s split=%s sampling=%s requested=%d used=%d available=%d",
        sub_task.name,
        split,
        sampling,
        requested,
        calibration_samples,
        available,
    )
    return loader
