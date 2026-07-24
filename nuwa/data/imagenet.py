"""Dataset and dataloader construction for ImageNet sub-tasks."""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import timm
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import ImageFolder

from nuwa.core.interfaces import SubTask
from nuwa.data.sub_task import SubTaskIntegrityError

logger = logging.getLogger(__name__)

# Canonical WordNet synset folder-name pattern used by both ImageNet-1K and
# ImageNet-mini style layouts (e.g. "n01440764").
_SYNSET_PATTERN = re.compile(r"^n\d{8}$")


@lru_cache(maxsize=1)
def _official_synset_to_index() -> dict[str, int]:
    """Return the canonical WordNet-synset -> official ImageNet-1K index mapping.

    Backed entirely by timm's bundled, package-local synset table (``pkgutil.get_data``),
    so this never performs network access and is fully offline-reproducible. The result
    is memoized for the lifetime of the process since it is invariant and reused across
    every dataset construction (train, val, calibration) instead of being recomputed and
    re-parsed on every call.

    Returns:
        Mapping from WordNet synset ID to its official 0-999 ImageNet-1K class index, or
        an empty dict if the table could not be loaded for any reason.
    """
    try:
        from timm.data.imagenet_info import ImageNetInfo

        info = ImageNetInfo(subset="imagenet-1k")
        return {synset: idx for idx, synset in enumerate(info.label_names())}
    except Exception as exc:  # pragma: no cover - defensive; timm ships this data locally.
        logger.warning(
            "Could not load timm's official ImageNet-1K synset table (%s). Synset-named "
            "class folders will only be resolved via the alphabetical-ordering fallback "
            "when every one of the 1000 classes is present.",
            exc,
        )
        return {}


@lru_cache(maxsize=8)
def _resolve_transform(model_name: str) -> Any:
    """Resolve and memoize the timm-matched evaluation transform for a model name.

    Cached per model name so repeated dataset construction (train/val/calibration) in the
    same run never re-derives an identical transform pipeline.

    Args:
        model_name: timm backbone model name used to resolve the pretrained data config.

    Returns:
        A torchvision-compatible transform callable.
    """
    try:
        data_config = timm.data.resolve_model_data_config(model_name)
    except Exception:
        # Standard default validation transformations fallback.
        data_config = {
            "input_size": (3, 224, 224),
            "interpolation": "bicubic",
            "mean": (0.485, 0.456, 0.406),
            "std": (0.229, 0.224, 0.225),
            "crop_pct": 0.9,
        }
    return timm.data.create_transform(**data_config, is_training=False)


def _build_class_mapping(classes: list[str], sub_task_name: str, root: Path) -> dict[str, int]:
    """Map ImageFolder class-folder names to canonical official ImageNet-1K class indices.

    Three folder-naming conventions are supported, resolved independently per folder so a
    directory can even mix them:

    1. **Numeric folders** (e.g. ``"153"``) are treated as already-canonical class IDs.
    2. **WordNet synset folders** (e.g. ``"n01440764"``) are mapped via timm's official,
       package-local synset table -- no network access, fully reproducible.
    3. If the official table is unavailable *and* every folder name is a valid synset *and*
       all 1000 official ImageNet-1K classes are present, the mapping falls back to each
       folder's alphabetical position. This is only used as a last resort (with a logged
       warning) because it is mathematically identical to the canonical ordering exactly
       when the full 1000-class synset set is present (canonical index i == the i-th
       synset in ascending lexicographic order), and torchvision's ``ImageFolder`` already
       sorts classes the same way.

    Args:
        classes: Sorted class-folder names as discovered by ``ImageFolder``.
        sub_task_name: Name of the sub-task being resolved, for error messages.
        root: Directory the classes were discovered under, for error messages.

    Returns:
        Mapping from raw folder name to canonical ImageNet-1K class index.

    Raises:
        SubTaskIntegrityError: If a folder name cannot be resolved to a canonical class ID.
    """
    synset_to_idx = _official_synset_to_index()
    all_synsets = all(_SYNSET_PATTERN.match(cls) for cls in classes)
    # The alphabetical-position fallback is only sound when the official table failed to
    # load AND we can be certain every one of the 1000 canonical synsets is present.
    fallback_eligible = (not synset_to_idx) and all_synsets and len(classes) == 1000
    if fallback_eligible:
        logger.warning(
            "Official timm ImageNet-1K synset table unavailable; using the alphabetical "
            "WNID-ordering fallback for dataset at '%s'. This is mathematically equivalent "
            "to the canonical mapping because all 1000 classes are present.",
            root,
        )

    mapping: dict[str, int] = {}
    for cls in classes:
        if cls.isdigit():
            mapping[cls] = int(cls)
        elif cls in synset_to_idx:
            mapping[cls] = synset_to_idx[cls]
        elif fallback_eligible:
            mapping[cls] = classes.index(cls)
        else:
            raise SubTaskIntegrityError(
                f"Subtask '{sub_task_name}' expects original ImageNet labels, but directory "
                f"'{root}' contains folder '{cls}' which is neither a numeric ID nor a known "
                "official ImageNet synset ID."
            )
    return mapping


class SubTaskImageFolder(Dataset):
    """ImageNet Dataset filtered to contain only the class IDs of a given SubTask."""

    def __init__(self, sub_task: SubTask, root: Path, transform: Any = None) -> None:
        """Initialize the filtered sub-task ImageNet dataset.

        The full directory tree under ``root`` is discovered dynamically (class count,
        sample count, folder-naming convention) -- nothing about dataset size is assumed
        or hardcoded, so the exact same code works unmodified for ImageNet-mini and for
        the official ImageNet-1K by only changing ``root``.

        Args:
            sub_task: The SubTask specifying class IDs.
            root: Directory containing ImageNet class folders.
            transform: Transformations to apply to the images.

        Raises:
            SubTaskIntegrityError: If folder structure is invalid or class IDs are missing.
        """
        super().__init__()
        self.sub_task = sub_task
        self.root = root
        self.transform = transform

        self.base_dataset = ImageFolder(str(root))
        mapping = _build_class_mapping(self.base_dataset.classes, sub_task.name, Path(root))

        # Filter samples to only target class IDs. All matching images are retained --
        # never randomly subsampled -- so the full available signal is used downstream.
        from tqdm import tqdm
        self.samples = []
        for path, base_target in tqdm(self.base_dataset.samples, desc="[Dataset] Filtering samples"):
            cls_name = self.base_dataset.classes[base_target]
            canonical_target = mapping[cls_name]
            if canonical_target in self.sub_task.class_ids:
                self.samples.append((path, canonical_target))

        # Check if all requested sub-task class IDs are present in the dataset
        present_classes = {target for _, target in self.samples}
        missing = [cid for cid in self.sub_task.class_ids if cid not in present_classes]
        if missing:
            raise SubTaskIntegrityError(
                f"Subtask integrity error: zero images found in '{root}' for "
                f"the following class IDs: {missing}"
            )

    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        """Retrieve a sample and its label.

        Args:
            idx: Index of the sample.

        Returns:
            Tuple of transformed image tensor and original class ID target.
        """
        path, target = self.samples[idx]
        img = self.base_dataset.loader(path)
        if self.transform is not None:
            img = self.transform(img)
        return img, target


def build_dataset(
    sub_task: SubTask,
    root: str | Path,
    split: Literal["calibration", "test"],
    model_name: str = "deit_base_patch16_224",
    train_split: str = "train",
    val_split: str = "val",
) -> Dataset:
    """Construct the filtered sub-task ImageNet dataset with timm-matched transforms.

    Nothing about dataset size (image counts, class counts) is assumed here; everything
    is discovered from the filesystem at construction time via ``SubTaskImageFolder``.

    Args:
        sub_task: The SubTask instance.
        root: The ImageNet base directory.
        split: Split name ('calibration' for train, 'test' for val).
        model_name: Backbone model name to resolve data config.
        train_split: Folder name under ``root`` holding the training split.
        val_split: Folder name under ``root`` holding the validation split.

    Returns:
        Dataset: Filtered sub-task dataset.
    """
    root_path = Path(root)
    split_dir = train_split if split == "calibration" else val_split
    split_path = root_path / split_dir

    if not split_path.exists():
        # Auto-detect common alternate layouts without requiring config changes.
        alt_dir = "validation" if split_dir == val_split else train_split
        if (root_path / alt_dir).exists():
            split_path = root_path / alt_dir
        elif split_dir == val_split and (root_path / train_split).exists():
            split_path = root_path / train_split
        elif split_dir == train_split and (root_path / val_split).exists():
            split_path = root_path / val_split
        else:
            split_path = root_path

    transform = _resolve_transform(model_name)
    dataset = SubTaskImageFolder(sub_task, split_path, transform=transform)

    # Diagnostics: report exactly what was discovered/selected so dataset interpretation
    # can be verified for both ImageNet-mini and the official ImageNet-1K.
    logger.info(
        "Dataset loaded | type=imagenet root=%s split=%s(dir=%s) "
        "classes_discovered=%d raw_samples_discovered=%d sub_task=%s "
        "selected_classes=%d retained_samples=%d",
        root_path,
        split,
        split_path,
        len(dataset.base_dataset.classes),
        len(dataset.base_dataset.samples),
        sub_task.name,
        len(sub_task.class_ids),
        len(dataset.samples),
    )
    return dataset


def seed_worker(worker_id: int) -> None:
    """Seed numpy and random inside workers with the PyTorch seed allocated to the worker."""
    worker_seed = torch.initial_seed() % 2**32
    import numpy as np
    import random
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def build_dataloader(
    dataset: Dataset,
    batch_size: int | None = None,
    shuffle: bool = False,
    seed: int | None = None,
    num_workers: int | None = None,
) -> DataLoader:
    """Build a PyTorch DataLoader for the given dataset.

    Args:
        dataset: The Dataset to load.
        batch_size: Batch size. If None or 1, resolves a hardware-aware default.
        shuffle: Whether to shuffle data.
        seed: Optional RNG seed for deterministic shuffling.
        num_workers: Number of worker processes. ``None`` auto-resolves a hardware-aware
            default; an explicit integer (including ``0``) is always honored so callers can
            deliberately force single-process loading.

    Returns:
        DataLoader: Constructed dataloader.
    """
    import os
    import math

    # 1. Resolve hardware-aware num_workers. Only `None` triggers auto-detection -- an
    #    explicit 0 from configuration is respected rather than silently overridden.
    if num_workers is None:
        num_workers = min(4, os.cpu_count() or 1)

    # 2. Resolve hardware-aware batch_size
    if batch_size is None:
        if torch.cuda.is_available():
            try:
                free_mem, total_mem = torch.cuda.mem_get_info()
                free_gb = free_mem / (1024**3)
            except Exception:
                free_gb = 4.0  # Fallback
            auto_bs = max(1, int(free_gb * 16))
            auto_bs = min(auto_bs, 128)
            if len(dataset) > 0:
                auto_bs = min(auto_bs, len(dataset))
            if auto_bs > 1:
                power = 2 ** int(math.log2(auto_bs))
                auto_bs = max(1, power)
            batch_size = auto_bs
        else:
            batch_size = min(32, len(dataset)) if len(dataset) > 0 else 32

    # 3. Resolve generator and worker_init_fn for deterministic multi-worker execution
    generator = None
    worker_init_fn = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
        worker_init_fn = seed_worker

    use_pin_memory = torch.cuda.is_available()

    # 4. Worker-pool reuse and prefetching -- purely a throughput/GPU-utilization
    #    optimization; neither changes sample order nor numerical output.
    dataloader_kwargs: dict[str, Any] = dict(
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        worker_init_fn=worker_init_fn,
        persistent_workers=num_workers > 0,
    )
    if num_workers > 0:
        dataloader_kwargs["prefetch_factor"] = 4

    return DataLoader(dataset, **dataloader_kwargs)
