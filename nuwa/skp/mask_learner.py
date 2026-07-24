"""Learnable mask parameters and hook injection for Self-Knowledge Purification (SKP)."""

from __future__ import annotations

from typing import Any, Sequence
import torch
import torch.nn as nn

from nuwa.core.config import SKPConfig
from nuwa.core.interfaces import AdapterCompatibilityError, VitAdapter
from nuwa.skp.binarizer import apply_topk_binarize


class _MaskedMlpHook:
    """Forward hook to scale MLP activation output by the binarized mask."""

    def __init__(self, mask_learner: MaskLearner, block_index: int) -> None:
        """Initialize the hook.

        Args:
            mask_learner: MaskLearner instance owning the parameter tensors.
            block_index: Index of the block to apply the mask to.
        """
        self.mask_learner = mask_learner
        self.block_index = block_index

    def __call__(self, module: nn.Module, input_args: Any, output: torch.Tensor) -> torch.Tensor:
        """Apply top-k binarized mask scaling to the output of the activation.

        Args:
            module: The activation module hook is attached to.
            input_args: Input tensors to the activation module.
            output: Output activation tensor.

        Returns:
            Binarized mask-scaled activation output.
        """
        # Retrieve continuous mask and beta for this block
        M = self.mask_learner.masks[str(self.block_index)]
        beta = self.mask_learner.betas[str(self.block_index)]

        # Apply top-k binarization
        M_bin = apply_topk_binarize(M, beta)

        # Output shape is typically [B, N, e_l]
        # Broadcast multiply with M_bin of shape [e_l]
        return output * M_bin


class MaskLearner(nn.Module):
    """Manages learnable mask and beta parameters for MLP blocks in ViT models."""

    def __init__(self, adapter: VitAdapter, config: SKPConfig) -> None:
        """Initialize the mask learner.

        Args:
            adapter: VitAdapter wrapping the vision transformer backbone.
            config: SKP configuration settings.
        """
        super().__init__()
        self.adapter = adapter
        self.config = config

        if config.apply_to != "mlp":
            raise NotImplementedError(
                "SKP is MLP-only per paper Sec 3.2; MHA masking is not part of the reproduction target."
            )

        self.masks = nn.ParameterDict()
        self.betas = nn.ParameterDict()

        # Track registered forward hook handles
        self._hooks: list[torch.utils.hooks.RemovableHandle] = []

        # Initialize mask parameters per block
        for block in self.adapter.blocks():
            idx = block.index
            mlp_view = block.mlp

            # Initialize M according to config.mask_init
            if self.config.mask_init == "ones":
                initial_mask = torch.ones(
                    mlp_view.hidden_dim,
                    dtype=mlp_view.w_1.dtype,
                    device=mlp_view.w_1.device,
                )
            else:
                # Should not reach here due to config Literal validation
                initial_mask = torch.ones(
                    mlp_view.hidden_dim,
                    dtype=mlp_view.w_1.dtype,
                    device=mlp_view.w_1.device,
                )

            # Initialize beta to config.beta_init
            initial_beta = torch.tensor(
                [self.config.beta_init],
                dtype=mlp_view.w_1.dtype,
                device=mlp_view.w_1.device,
            )

            self.masks[str(idx)] = nn.Parameter(initial_mask)
            self.betas[str(idx)] = nn.Parameter(initial_beta)

    def mask_parameters(self) -> list[nn.Parameter]:
        """Expose all mask parameters.

        Returns:
            List of mask Parameter tensors.
        """
        return list(self.masks.values())

    def beta_parameters(self) -> list[nn.Parameter]:
        """Expose all beta parameters.

        Returns:
            List of beta Parameter tensors.
        """
        return list(self.betas.values())

    def install_hooks(self) -> list[torch.utils.hooks.RemovableHandle]:
        """Install forward hooks to scale MLP activation values.

        Raises:
            AdapterCompatibilityError: If block is missing expected activation module.

        Returns:
            List of handles to the registered hooks.
        """
        if self._hooks:
            # Hooks are already installed, return them
            return self._hooks

        for block in self.adapter.blocks():
            idx = block.index
            mlp_view = block.mlp

            if not hasattr(mlp_view, "activation") or mlp_view.activation is None:
                raise AdapterCompatibilityError(
                    f"Block {idx} lacks the expected activation module."
                )

            hook = _MaskedMlpHook(self, idx)
            handle = mlp_view.activation.register_forward_hook(hook)
            self._hooks.append(handle)

        return self._hooks

    def binarized_masks(self) -> dict[int, torch.Tensor]:
        """Retrieve a snapshot of the current binarized masks per layer.

        Returns:
            Dict mapping block index to its binary mask tensor.
        """
        result = {}
        with torch.no_grad():
            for key in self.masks.keys():
                idx = int(key)
                M = self.masks[key]
                beta = self.betas[key]
                M_bin = apply_topk_binarize(M, beta)
                result[idx] = M_bin.detach().clone()
        return result

    def remove_hooks(self) -> None:
        """Remove all installed forward hooks."""
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()

    def __repr__(self) -> str:
        """Return representation of the MaskLearner."""
        return (
            f"MaskLearner(blocks={len(self.masks)}, "
            f"mask_init='{self.config.mask_init}', "
            f"beta_init={self.config.beta_init})"
        )
