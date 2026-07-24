"""Extension implementing post-OFP LoRA recovery fine-tuning stage."""

from __future__ import annotations

import logging
import math
from typing import Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from nuwa.core.interfaces import PipelineStage, VitAdapter
from nuwa.registry import EXTENSION_REGISTRY, PIPELINE_STAGE_REGISTRY

logger = logging.getLogger(__name__)


class ExtensionConfigError(ValueError):
    """Exception raised when extension configuration constraints are violated."""

    pass


class LoRALinear(nn.Module):
    """LoRA wrapper for linear layers, freezing base weight and learning low-rank adapters."""

    def __init__(self, original_linear: nn.Linear, rank: int, alpha: float = 16.0) -> None:
        """Initialize the LoRA linear layer.

        Args:
            original_linear: The original Linear layer to wrap.
            rank: Low-rank dimension size.
            alpha: Scaling hyperparameter.
        """
        super().__init__()
        self.original = original_linear
        # Freeze base parameters
        self.original.weight.requires_grad = False
        if self.original.bias is not None:
            self.original.bias.requires_grad = False

        in_features = original_linear.in_features
        out_features = original_linear.out_features

        self.lora_A = nn.Parameter(torch.zeros(rank, in_features))
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self.scaling = alpha / rank

        # Initialize weights (A with Kaiming uniform, B with zeros)
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass combining original projection and low-rank output.

        Args:
            x: Input activation tensor.

        Returns:
            Output projection tensor.
        """
        out = self.original(x)
        # Low-rank path: scaling * (x @ A^T @ B^T)
        lora_out = torch.matmul(x, self.lora_A.t())
        lora_out = torch.matmul(lora_out, self.lora_B.t())
        return out + lora_out * self.scaling


def inject_lora_recursive(module: nn.Module, rank: int, target_names: list[str]) -> list[nn.Parameter]:
    """Recursively replace nn.Linear submodules with LoRALinear wrappers.

    Args:
        module: Parent module to modify.
        rank: LoRA rank parameter.
        target_names: Module names to target for replacement.

    Returns:
        List of newly created learnable LoRA parameters.
    """
    lora_params = []
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear) and name in target_names:
            lora_linear = LoRALinear(child, rank)
            setattr(module, name, lora_linear)
            lora_params.extend([lora_linear.lora_A, lora_linear.lora_B])
        else:
            lora_params.extend(inject_lora_recursive(child, rank, target_names))
    return lora_params


def merge_and_restore_lora(module: nn.Module) -> None:
    """Recursively merge LoRA adapter weights back and restore original nn.Linear structure.

    Args:
        module: Parent module to restore.
    """
    for name, child in list(module.named_children()):
        if isinstance(child, LoRALinear):
            orig = child.original
            d_out, d_in = orig.weight.shape

            # Compute delta weight: scaling * (B @ A)
            device = orig.weight.device
            dtype = orig.weight.dtype
            delta_W = child.scaling * torch.matmul(
                child.lora_B.to(device=device, dtype=dtype),
                child.lora_A.to(device=device, dtype=dtype)
            )

            new_linear = nn.Linear(d_in, d_out, bias=(orig.bias is not None))
            new_linear.weight.data.copy_(orig.weight.data + delta_W)
            if orig.bias is not None:
                new_linear.bias.data.copy_(orig.bias.data)

            new_linear = new_linear.to(device=device, dtype=dtype)
            setattr(module, name, new_linear)
        else:
            merge_and_restore_lora(child)


@EXTENSION_REGISTRY.register("post_ofp_lora_finetune")
@PIPELINE_STAGE_REGISTRY.register("post_ofp_lora_finetune")
class LoraFinetuneStage:
    """Pipeline stage executing low-rank adapter recovery fine-tuning on V_E."""

    @property
    def name(self) -> str:
        """Stage name.

        Returns:
            String key 'post_ofp_lora_finetune'.
        """
        return "post_ofp_lora_finetune"

    @property
    def requires(self) -> tuple[str, ...]:
        """Preceding stage requirements.

        Returns:
            Tuple containing 'ofp'.
        """
        return ("ofp",)

    @property
    def config_fingerprint_fields(self) -> tuple[str, ...]:
        """Config fields that affect this stage's cache fingerprint.

        Returns:
            Tuple of config paths.
        """
        return ("model", "extensions")

    def run(self, ctx: Any, state: Any) -> Any:
        """Run post-OFP LoRA recovery fine-tuning.

        Args:
            ctx: ExperimentContext.
            state: PipelineState.

        Returns:
            Updated PipelineState.

        Raises:
            ExtensionConfigError: If experiment.retrain is False.
        """
        # 1. Validate retrain configuration constraint
        retrain = getattr(ctx.config.experiment, "retrain", False)
        if not retrain:
            raise ExtensionConfigError(
                "Contradiction detected: LoraFinetuneStage is enabled, but "
                "experiment.retrain is explicitly set to False. Refusing to run."
            )

        v_e: VitAdapter = state.v_e
        if v_e is None:
            raise ValueError("LoraFinetuneStage requires a pruned model state.v_e, but it is None.")

        # 2. Resolve lora config knobs
        lora_config = getattr(ctx.config.extensions, "lora", None)
        if isinstance(lora_config, dict):
            rank = lora_config.get("rank", 8)
            lr = lora_config.get("lr", 1e-4)
            steps = lora_config.get("steps", 10)
        elif lora_config is not None:
            rank = getattr(lora_config, "rank", 8)
            lr = getattr(lora_config, "lr", 1e-4)
            steps = getattr(lora_config, "steps", 10)
        else:
            rank = 8
            lr = 1e-4
            steps = 10

        # 3. Locate dataloader
        dataloader = None
        if hasattr(state, "dataloader") and state.dataloader is not None:
            dataloader = state.dataloader
        elif hasattr(ctx, "dataloader") and ctx.dataloader is not None:
            dataloader = ctx.dataloader

        if dataloader is None:
            raise ValueError(
                "LoraFinetuneStage requires a training DataLoader in context or state."
            )

        model = v_e.model
        device = next(model.parameters()).device

        # 4. Inject LoRA adapters and freeze base weights
        for p in model.parameters():
            p.requires_grad = False

        target_layers = ["q_proj", "k_proj", "v_proj", "proj", "qkv", "fc1", "fc2"]
        lora_params = inject_lora_recursive(model, rank=rank, target_names=target_layers)

        if not lora_params:
            logger.warning("No linear projection layers found to inject LoRA adapters.")
            return state

        # 5. Optimize low-rank parameters
        optimizer = torch.optim.AdamW(lora_params, lr=lr)
        losses = []

        step = 0
        model.train()
        while step < steps:
            for x, y in dataloader:
                if step >= steps:
                    break
                x = x.to(device)
                y = y.to(device)

                optimizer.zero_grad()
                outputs = model(x)
                loss = nn.functional.cross_entropy(outputs, y)
                loss.backward()
                optimizer.step()

                losses.append(loss.item())
                step += 1

        # 6. Merge weights and restore original model signature
        merge_and_restore_lora(model)
        v_e.model = model
        state.v_e = v_e

        # 7. Write metrics sub-dict
        if not hasattr(state, "metrics") or state.metrics is None:
            state.metrics = {}
        state.metrics["lora_finetune"] = {
            "losses": losses,
            "final_loss": losses[-1] if losses else 0.0,
        }

        return state
