"""ImageNet dataset scanner for the NuWa dashboard.

Scans dataset directories to discover classes, image counts, and thumbnails.
Uses timm's bundled synset table for human-readable class names — fully offline.
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import streamlit as st

logger = logging.getLogger(__name__)

# WordNet synset folder pattern used by ImageNet
_SYNSET_PATTERN = re.compile(r"^n\d{8}$")

# Common image extensions
_IMG_EXTENSIONS = {".jpg", ".jpeg", ".png", ".JPEG", ".JPG", ".PNG"}


@lru_cache(maxsize=1)
def _get_synset_to_name() -> dict[str, str]:
    """Return mapping from synset ID to human-readable class name.

    Uses timm's bundled ImageNet info table — no network access.
    """
    try:
        from timm.data.imagenet_info import ImageNetInfo
        info = ImageNetInfo(subset="imagenet-1k")
        # label_descriptions() returns human-readable names per synset
        names = {}
        synsets = info.label_names()
        descs = info.label_descriptions()
        for synset, desc in zip(synsets, descs):
            names[synset] = desc
        return names
    except Exception as e:
        logger.warning("Could not load timm ImageNet synset names: %s", e)
        return {}


@lru_cache(maxsize=1)
def _get_synset_to_index() -> dict[str, int]:
    """Return mapping from synset ID to official ImageNet-1K class index."""
    try:
        from timm.data.imagenet_info import ImageNetInfo
        info = ImageNetInfo(subset="imagenet-1k")
        return {synset: idx for idx, synset in enumerate(info.label_names())}
    except Exception:
        return {}


@lru_cache(maxsize=1)
def _get_index_to_name() -> dict[int, str]:
    """Return mapping from class index to human-readable label (for digit-folder datasets)."""
    try:
        from timm.data.imagenet_info import ImageNetInfo
        info = ImageNetInfo(subset="imagenet-1k")
        descs = info.label_descriptions()
        return {idx: desc for idx, desc in enumerate(descs)}
    except Exception:
        return {}


def _load_labels_from_file(root: Path) -> dict[str, str]:
    """Try to load a class label mapping from labels.json, words.txt, or synset_words.txt.

    Searches the dataset root and its parent for standard label files.

    Args:
        root: Dataset root directory.

    Returns:
        Dict mapping folder name or class index string to human-readable label.
    """
    import json

    # Search locations: root itself, parent, and parent/parent
    search_dirs = [root, root.parent, root.parent.parent]

    for search_dir in search_dirs:
        # labels.json — {class_id: "label"} or {"class_name": "label"}
        for fname in ["labels.json", "imagenet_class_index.json"]:
            p = search_dir / fname
            if p.exists():
                try:
                    with p.open("r", encoding="utf-8") as f:
                        data = json.load(f)
                    # Handle {"0": ["n01440764", "tench"], ...} format
                    if isinstance(data, dict):
                        first_val = next(iter(data.values()), None)
                        if isinstance(first_val, list) and len(first_val) >= 2:
                            return {v[0]: v[1] for v in data.values()}
                        return {str(k): str(v) for k, v in data.items()}
                except Exception:
                    pass

        # words.txt — "n01440764 tench" per line
        for fname in ["words.txt", "synset_words.txt"]:
            p = search_dir / fname
            if p.exists():
                try:
                    result = {}
                    for line in p.read_text(encoding="utf-8").splitlines():
                        parts = line.strip().split("\t" if "\t" in line else " ", 1)
                        if len(parts) == 2:
                            result[parts[0].strip()] = parts[1].strip()
                    if result:
                        return result
                except Exception:
                    pass

    return {}


# Avoid circular import in type hints


def _is_image(path: Path) -> bool:
    return path.suffix in _IMG_EXTENSIONS


def scan_split(split_dir: Path) -> dict[str, dict[str, Any]]:
    """Scan one dataset split (train or val) and count images per class folder.

    Args:
        split_dir: Path to the split directory (e.g. imagenet-mini/train).

    Returns:
        Dict mapping class folder name -> {"count": int, "sample_paths": list[Path]}.
    """
    if not split_dir.exists():
        return {}

    result: dict[str, dict[str, Any]] = {}
    for cls_dir in sorted(split_dir.iterdir()):
        if not cls_dir.is_dir():
            continue
        images = [p for p in cls_dir.iterdir() if _is_image(p)]
        # Keep up to 6 thumbnails for display
        sample_paths = images[:6]
        result[cls_dir.name] = {
            "count": len(images),
            "sample_paths": sample_paths,
        }
    return result


@st.cache_data(ttl=120, show_spinner=False)
def scan_dataset(root: str, train_split: str = "train", val_split: str = "val") -> dict[str, Any]:
    """Scan an ImageNet-style dataset directory and return full class metadata.

    Args:
        root: Root directory of the dataset.
        train_split: Name of the training split folder.
        val_split: Name of the validation split folder.

    Returns:
        Dict with keys:
          - root: str
          - train_dir: str | None
          - val_dir: str | None
          - classes: list of class info dicts
          - total_train: int
          - total_val: int
          - num_classes: int
    """
    root_path = Path(root)
    if not root_path.exists():
        return {"error": f"Directory not found: {root}", "classes": []}

    synset_names = _get_synset_to_name()
    synset_index = _get_synset_to_index()
    index_to_name = _get_index_to_name()

    # Try to load labels from file (labels.json, words.txt, synset_words.txt)
    file_labels = _load_labels_from_file(root_path)

    # Discover train/val dirs
    train_dir: Path | None = None
    val_dir: Path | None = None

    for candidate in [train_split, "train", "training"]:
        p = root_path / candidate
        if p.exists():
            train_dir = p
            break

    for candidate in [val_split, "val", "validation", "valid"]:
        p = root_path / candidate
        if p.exists():
            val_dir = p
            break

    # If no split found, check if root itself has class folders
    if train_dir is None and val_dir is None:
        has_subdirs = any(d.is_dir() for d in root_path.iterdir())
        if has_subdirs:
            train_dir = root_path

    # Scan each split
    train_data = scan_split(train_dir) if train_dir else {}
    val_data = scan_split(val_dir) if val_dir else {}

    # Union of all class names
    all_classes = sorted(set(train_data) | set(val_data))

    classes = []
    for cls_name in all_classes:
        is_synset = bool(_SYNSET_PATTERN.match(cls_name))
        is_digit = cls_name.isdigit()

        # Resolve human-readable name — priority:
        # 1. File label mapping  2. timm synset  3. index-to-name  4. folder name
        if cls_name in file_labels:
            human_name = file_labels[cls_name]
        elif is_synset and cls_name in synset_names:
            human_name = synset_names[cls_name]
        elif is_digit and int(cls_name) in index_to_name:
            human_name = index_to_name[int(cls_name)]
        else:
            human_name = cls_name

        # Resolve official ImageNet ID
        if is_synset and cls_name in synset_index:
            official_id = synset_index[cls_name]
        elif is_digit:
            official_id = int(cls_name)
        else:
            official_id = None

        train_count = train_data.get(cls_name, {}).get("count", 0)
        val_count = val_data.get(cls_name, {}).get("count", 0)
        sample_paths = (
            train_data.get(cls_name, {}).get("sample_paths")
            or val_data.get(cls_name, {}).get("sample_paths")
            or []
        )

        classes.append({
            "folder_name": cls_name,
            "human_name": human_name,
            "wnid": cls_name if is_synset else "",
            "official_id": official_id,
            "train_count": train_count,
            "val_count": val_count,
            "total_count": train_count + val_count,
            "sample_paths": [str(p) for p in sample_paths],
        })

    # Sort by official ID if available, else by total count
    has_ids = any(c["official_id"] is not None for c in classes)
    if has_ids:
        classes.sort(key=lambda c: (c["official_id"] is None, c["official_id"] or 0))
    else:
        classes.sort(key=lambda c: c["total_count"], reverse=True)

    total_train = sum(c["train_count"] for c in classes)
    total_val = sum(c["val_count"] for c in classes)

    return {
        "root": str(root_path),
        "train_dir": str(train_dir) if train_dir else None,
        "val_dir": str(val_dir) if val_dir else None,
        "classes": classes,
        "num_classes": len(classes),
        "total_train": total_train,
        "total_val": total_val,
        "total_images": total_train + total_val,
    }


def discover_datasets(base_dirs: list[str]) -> list[dict[str, Any]]:
    """Scan a list of base directories for ImageNet-style dataset roots.

    Returns a list of dicts with keys: path, name, num_classes, total_images.
    """
    found = []
    for base in base_dirs:
        base_path = Path(base)
        if not base_path.exists():
            continue

        # Check if base itself is an imagenet root
        if _looks_like_imagenet_root(base_path):
            found.append({
                "path": str(base_path),
                "name": base_path.name,
            })
            continue

        # Check one level down
        for sub in base_path.iterdir():
            if sub.is_dir() and _looks_like_imagenet_root(sub):
                found.append({
                    "path": str(sub),
                    "name": sub.name,
                })

    return found


def _looks_like_imagenet_root(path: Path) -> bool:
    """Heuristic: does this directory look like an ImageNet dataset root?"""
    children = list(path.iterdir())
    dirs = [d for d in children if d.is_dir()]
    if not dirs:
        return False

    # Has train/ or val/ subdirectory
    names = {d.name.lower() for d in dirs}
    if "train" in names or "val" in names or "validation" in names:
        # Check if those contain class folders
        for d in dirs:
            if d.name.lower() in ("train", "val", "validation"):
                class_dirs = [x for x in d.iterdir() if x.is_dir()]
                if len(class_dirs) >= 5:
                    return True

    # Or has synset folders directly
    synset_dirs = [d for d in dirs if _SYNSET_PATTERN.match(d.name)]
    if len(synset_dirs) >= 5:
        return True

    return False
