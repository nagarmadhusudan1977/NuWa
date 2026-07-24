"""Registry entries for model loading capability discovery."""

from __future__ import annotations

from typing import Any

from nuwa.models.timm_adapter import TimmVitAdapter
from nuwa.registry import MODEL_REGISTRY


@MODEL_REGISTRY.register("deit_base_patch16_224")
def load_deit_base(
    pretrained: bool = True, checkpoint: str | None = None, device: str = "cpu"
) -> TimmVitAdapter:
    """Load and wrap the pretrained deit_base_patch16_224 model."""
    return TimmVitAdapter.load(
        "deit_base_patch16_224",
        pretrained=pretrained,
        checkpoint=checkpoint,
        device=device,
    )


@MODEL_REGISTRY.register("deit_small_patch16_224")
def load_deit_small(
    pretrained: bool = True, checkpoint: str | None = None, device: str = "cpu"
) -> TimmVitAdapter:
    """Load and wrap the pretrained deit_small_patch16_224 model."""
    return TimmVitAdapter.load(
        "deit_small_patch16_224",
        pretrained=pretrained,
        checkpoint=checkpoint,
        device=device,
    )


@MODEL_REGISTRY.register("deit_tiny_patch16_224")
def load_deit_tiny(
    pretrained: bool = True, checkpoint: str | None = None, device: str = "cpu"
) -> TimmVitAdapter:
    """Load and wrap the pretrained deit_tiny_patch16_224 model."""
    return TimmVitAdapter.load(
        "deit_tiny_patch16_224",
        pretrained=pretrained,
        checkpoint=checkpoint,
        device=device,
    )


@MODEL_REGISTRY.register("vit_large_patch16_224")
def load_vit_large(
    pretrained: bool = True, checkpoint: str | None = None, device: str = "cpu"
) -> TimmVitAdapter:
    """Load and wrap the pretrained vit_large_patch16_224 model."""
    return TimmVitAdapter.load(
        "vit_large_patch16_224",
        pretrained=pretrained,
        checkpoint=checkpoint,
        device=device,
    )


@MODEL_REGISTRY.register("vit_base_patch16_224")
def load_vit_base(
    pretrained: bool = True, checkpoint: str | None = None, device: str = "cpu"
) -> TimmVitAdapter:
    """Load and wrap the pretrained vit_base_patch16_224 model."""
    return TimmVitAdapter.load(
        "vit_base_patch16_224",
        pretrained=pretrained,
        checkpoint=checkpoint,
        device=device,
    )


@MODEL_REGISTRY.register("vit_tiny_patch16_224")
def load_vit_tiny(
    pretrained: bool = True, checkpoint: str | None = None, device: str = "cpu"
) -> TimmVitAdapter:
    """Load and wrap the pretrained vit_tiny_patch16_224 model."""
    return TimmVitAdapter.load(
        "vit_tiny_patch16_224",
        pretrained=pretrained,
        checkpoint=checkpoint,
        device=device,
    )


@MODEL_REGISTRY.register("vit_small_patch16_224")
def load_vit_small(
    pretrained: bool = True, checkpoint: str | None = None, device: str = "cpu"
) -> TimmVitAdapter:
    """Load and wrap the pretrained vit_small_patch16_224 model."""
    return TimmVitAdapter.load(
        "vit_small_patch16_224",
        pretrained=pretrained,
        checkpoint=checkpoint,
        device=device,
    )


@MODEL_REGISTRY.register("vit_large_patch16_384")
def load_vit_large_384(
    pretrained: bool = True, checkpoint: str | None = None, device: str = "cpu"
) -> TimmVitAdapter:
    """Load and wrap the pretrained vit_large_patch16_384 model."""
    return TimmVitAdapter.load(
        "vit_large_patch16_384",
        pretrained=pretrained,
        checkpoint=checkpoint,
        device=device,
    )

