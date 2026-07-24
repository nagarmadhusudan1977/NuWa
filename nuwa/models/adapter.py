"""Abstract base class for vision transformer adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Sequence

import torch
import torch.nn as nn

from nuwa.core.interfaces import BlockView, ClassifierView, MhaView, MlpView, VitAdapter
from nuwa.models.flops import infer_patch_shape, total_flops


class BaseVitAdapter(VitAdapter, ABC):
    """Abstract base class implementing the VitAdapter Protocol.

    Provides common boilerplate implementations (like state_dict loading and
    dynamic GFLOPs calculation) for concrete transformer backbones.
    """

    def __init__(self, model: nn.Module) -> None:
        """Initialize the base adapter.

        Args:
            model: The underlying PyTorch model (nn.Module).
        """
        self.model = model

    def blocks(self) -> Sequence[BlockView]:
        """Sequence of block views for the model.

        Returns:
            Sequence of BlockView dataclasses.
        """
        return self._blocks_impl()

    def mha(self, block: Any) -> MhaView:
        """Expose the MHA view of the given block.

        Args:
            block: A block view or block module.

        Returns:
            MhaView dataclass.
        """
        return self._mha_impl(block)

    def mlp(self, block: Any) -> MlpView:
        """Expose the MLP view of the given block.

        Args:
            block: A block view or block module.

        Returns:
            MlpView dataclass.
        """
        return self._mlp_impl(block)

    def head(self) -> ClassifierView:
        """Expose the classifier head view.

        Returns:
            ClassifierView dataclass.
        """
        return self._head_impl()

    def state_dict(self) -> dict[str, torch.Tensor]:
        """Retrieve the state dictionary of the underlying model.

        Returns:
            State dict mapping parameter names to tensors.
        """
        return self.model.state_dict()

    def load_state_dict(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load state dictionary parameters into the underlying model.

        Args:
            state_dict: State dict to load.
        """
        self.model.load_state_dict(state_dict)

    def clone(self) -> "BaseVitAdapter":
        """Return a deep copy of this adapter preserving the current architecture."""
        import copy

        cloned_model = copy.deepcopy(self.model)
        return self.__class__(cloned_model, self.name)

    def gflops(self) -> float:
        """Compute the model's GFLOPs count based on its current dimensions.

        Implements Equation 13 in the NuWa paper. Delegates to
        :mod:`nuwa.models.flops`, the single authoritative FLOPs formula also
        used by the OFP dimension planner, so the two never drift apart.

        Returns:
            Model complexity in GFLOPs.
        """
        N = self.num_patches()
        d = self.embed_dim()

        per_block_qk_vo_dims = [
            (block.mha.w_q.shape[0], block.mha.w_v.shape[0]) for block in self.blocks()
        ]
        per_block_mlp_dims = [block.mlp.w_1.shape[0] for block in self.blocks()]

        patch_shape = infer_patch_shape(self.model)
        C = self.head().weight.shape[0]

        flops = total_flops(
            num_tokens=N,
            embed_dim=d,
            num_classes=C,
            patch_shape=patch_shape,
            per_block_qk_vo_dims=per_block_qk_vo_dims,
            per_block_mlp_dims=per_block_mlp_dims,
        )
        return flops / 1e9

    @abstractmethod
    def _blocks_impl(self) -> Sequence[BlockView]:
        """Abstract method for blocks sequence implementation."""
        pass

    @abstractmethod
    def _mha_impl(self, block: Any) -> MhaView:
        """Abstract method for MHA view implementation."""
        pass

    @abstractmethod
    def _mlp_impl(self, block: Any) -> MlpView:
        """Abstract method for MLP view implementation."""
        pass

    @abstractmethod
    def _head_impl(self) -> ClassifierView:
        """Abstract method for classifier head view implementation."""
        pass
