"""Core interfaces and Protocol declarations for the NuWa architecture."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Hashable, Protocol, Sequence, runtime_checkable

import torch
import torch.nn as nn


from nuwa.core.errors import (
    AdapterCompatibilityError,
    TrainingDivergenceError,
    HardwareBudgetExceededError,
)


@dataclass(frozen=True)
class MhaView:
    """A view exposing the attention parameter tensors for a block."""

    w_q: torch.Tensor
    w_k: torch.Tensor
    w_v: torch.Tensor
    w_o: torch.Tensor
    b_q: torch.Tensor | None
    b_k: torch.Tensor | None
    b_v: torch.Tensor | None
    b_o: torch.Tensor | None
    num_heads: int
    head_dim: int


@dataclass(frozen=True)
class MlpView:
    """A view exposing the MLP parameters and activation module for a block."""

    w_1: torch.Tensor
    w_2: torch.Tensor
    b_1: torch.Tensor | None
    b_2: torch.Tensor | None
    activation: nn.Module
    hidden_dim: int


@dataclass(frozen=True)
class ClassifierView:
    """A view exposing the linear classifier head parameter tensors."""

    weight: torch.Tensor
    bias: torch.Tensor | None


@dataclass(frozen=True)
class BlockView:
    """A view exposing block-level index, MHA and MLP views."""

    index: int
    mha: MhaView
    mlp: MlpView


@runtime_checkable
class VitAdapter(Protocol):
    """Protocol for adapter wrappers around diverse vision transformer backbones."""

    @property
    def name(self) -> str:
        """Name of the model backbone."""
        ...

    def blocks(self) -> Sequence[BlockView]:
        """Sequence of block views for the model."""
        ...

    def embed_dim(self) -> int:
        """Embedding dimension size."""
        ...

    def num_patches(self) -> int:
        """Total number of tokens (patches + CLS token)."""
        ...

    def mha(self, block: Any) -> MhaView:
        """Expose the MHA view of the given block."""
        ...

    def mlp(self, block: Any) -> MlpView:
        """Expose the MLP view of the given block."""
        ...

    def head(self) -> ClassifierView:
        """Expose the classifier head view."""
        ...

    def gflops(self) -> float:
        """Compute the model's GFLOPs count based on its current dimensions."""
        ...

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Retrieve the state dictionary of the underlying model."""
        ...

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load state dictionary parameters into the underlying model."""
        ...


@runtime_checkable
class Strategy(Protocol):
    """Generic pluggable-algorithm strategy interface."""

    @property
    def key(self) -> str:
        """Unique registry key for the strategy."""
        ...

    def __call__(self, input: Any, config: Any) -> Any:
        """Execute the strategy."""
        ...


@runtime_checkable
class CacheBackend(Protocol):
    """Interface for intermediate run artifact caching backend."""

    def get(self, key: str) -> bytes | None:
        """Get the cached bytes for the key, or None if miss."""
        ...

    def put(self, key: str, value: bytes) -> None:
        """Cache the given bytes under the key."""
        ...

    def key_for(self, *parts: Hashable) -> str:
        """Compose a content-hashed cache key from parts."""
        ...


@runtime_checkable
class PipelineStage(Protocol):
    """Interface for pipeline stages."""

    @property
    def name(self) -> str:
        """Unique stage name."""
        ...

    @property
    def requires(self) -> tuple[str, ...]:
        """Names of preceding stages required by this stage."""
        ...

    @property
    def config_fingerprint_fields(self) -> tuple[str, ...]:
        """Config fields that affect this stage's cache key."""
        ...

    def run(self, ctx: Any, state: Any) -> Any:
        """Execute the stage."""
        ...


@runtime_checkable
class MetricSink(Protocol):
    """Interface for writing run metrics."""

    def record(self, run_dir: Path, metrics: dict[str, Any]) -> None:
        """Record metrics dictionary."""
        ...


@dataclass(frozen=True)
class ResolvedHardwarePlan:
    """Resolved execution plan derived from hardware profile and VRAM status."""

    amp_dtype: torch.dtype | None
    gradient_checkpointing: bool
    calibration_chunk_size: int
    device: torch.device


@dataclass(frozen=True)
class SubTask:
    """Information for an ImageNet sub-task subset."""

    name: str
    class_ids: tuple[int, ...]
    size: int
