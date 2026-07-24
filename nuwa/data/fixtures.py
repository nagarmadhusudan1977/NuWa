"""Synthetic ImageNet fixture dataset for pipeline smoke testing and CI."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from PIL import Image

from nuwa.data.sub_task import load_sub_task

logger = logging.getLogger(__name__)

_DATASET_ROOT_ENV = "NUWA_DATASET_ROOT"


def project_root() -> Path:
    """Return the repository root directory."""
    return Path(__file__).resolve().parent.parent.parent


def default_fixture_root() -> Path:
    """Return the default relative fixture dataset path under the project root."""
    return project_root() / "data" / "fixtures" / "imagenet"


def resolve_dataset_root(explicit_root: str | None) -> str | None:
    """Resolve dataset root from config, environment, or existing fixture directory.

    Resolution order:
      1. Explicit non-empty config value
      2. ``NUWA_DATASET_ROOT`` environment variable
      3. Default fixture directory when it already contains train/val splits

    Args:
        explicit_root: Value from ``dataset.root`` in configuration.

    Returns:
        Resolved absolute path string, or ``None`` when no root is available.
    """
    if explicit_root is not None and str(explicit_root).strip():
        return str(Path(explicit_root).expanduser().resolve())

    env_root = os.environ.get(_DATASET_ROOT_ENV)
    if env_root is not None and env_root.strip():
        return str(Path(env_root).expanduser().resolve())

    fixture_root = default_fixture_root()
    if _fixture_is_populated(fixture_root):
        return str(fixture_root.resolve())

    return None


def _fixture_is_populated(root: Path) -> bool:
    """Return True when the fixture root contains at least one image in train or val."""
    for split in ("train", "val"):
        split_dir = root / split
        if not split_dir.exists():
            continue
        for class_dir in split_dir.iterdir():
            if not class_dir.is_dir():
                continue
            for path in class_dir.iterdir():
                if path.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
                    return True
    return False


def bootstrap_imagenet_fixture(
    root: Path | None = None,
    sub_task_name: str = "T1-10",
    sub_task_root: Path | None = None,
    image_size: int = 224,
    images_per_class: int = 2,
) -> Path:
    """Create a minimal ImageNet-style directory tree for the given sub-task.

    Generates ``train/`` and ``val/`` splits with numeric class-ID folders and
    synthetic RGB images so the full NuWa pipeline can execute without ImageNet-1K.

    Args:
        root: Destination dataset root. Defaults to ``data/fixtures/imagenet``.
        sub_task_name: Sub-task identifier (e.g. ``T1-10``).
        sub_task_root: Optional override for sub-task definition files.
        image_size: Generated image side length in pixels.
        images_per_class: Number of synthetic images per class per split.

    Returns:
        Absolute path to the bootstrapped dataset root.
    """
    dataset_root = (root or default_fixture_root()).resolve()
    sub_task = load_sub_task(sub_task_name, root=sub_task_root)

    for split in ("train", "val"):
        for class_id in sub_task.class_ids:
            class_dir = dataset_root / split / str(class_id)
            class_dir.mkdir(parents=True, exist_ok=True)
            for image_idx in range(images_per_class):
                image_path = class_dir / f"synthetic_{image_idx:03d}.jpg"
                if image_path.exists():
                    continue
                # Deterministic color from class id and index for reproducibility.
                color = (
                    (class_id * 17 + image_idx * 31) % 256,
                    (class_id * 29 + image_idx * 13) % 256,
                    (class_id * 7 + image_idx * 23) % 256,
                )
                Image.new("RGB", (image_size, image_size), color=color).save(
                    image_path,
                    format="JPEG",
                )

    logger.info(
        "Bootstrapped synthetic ImageNet fixture at %s for sub-task %s (%d classes).",
        dataset_root,
        sub_task_name,
        sub_task.size,
    )
    return dataset_root


def ensure_dataset_available(
    explicit_root: str | None,
    sub_task_name: str,
    sub_task_root: str | None = None,
    bootstrap_if_missing: bool = True,
) -> str:
    """Resolve or bootstrap a dataset root suitable for pipeline execution.

    Args:
        explicit_root: Configured ``dataset.root`` value.
        sub_task_name: Active sub-task name for fixture generation.
        sub_task_root: Optional sub-task file directory override.
        bootstrap_if_missing: When True, create the default fixture dataset if needed.

    Returns:
        Absolute path to a usable dataset root.

    Raises:
        FileNotFoundError: When an explicit root is missing on disk, or when no root
            can be resolved and bootstrap is disabled.
    """
    if explicit_root is not None and str(explicit_root).strip():
        root_path = Path(explicit_root).expanduser().resolve()
        if root_path.exists():
            return str(root_path)
        raise FileNotFoundError(f"Configured dataset root does not exist: {root_path}")

    resolved = resolve_dataset_root(None)
    if resolved is not None:
        root_path = Path(resolved)
        if root_path.exists():
            return str(root_path.resolve())

    if bootstrap_if_missing:
        fixture_root = default_fixture_root()
        bootstrap_imagenet_fixture(
            root=fixture_root,
            sub_task_name=sub_task_name,
            sub_task_root=Path(sub_task_root) if sub_task_root else None,
        )
        return str(fixture_root.resolve())

    raise FileNotFoundError(
        "No dataset root configured. Set dataset.root in YAML, export "
        f"{_DATASET_ROOT_ENV}, or enable fixture bootstrap."
    )
