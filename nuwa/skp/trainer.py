"""Optimization loop for Self-Knowledge Purification (SKP) mask learning."""

from __future__ import annotations

from dataclasses import dataclass
import io
import logging
import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from nuwa.core.config import SKPConfig
from nuwa.core.interfaces import (
    CacheBackend,
    HardwareBudgetExceededError,
    ResolvedHardwarePlan,
    TrainingDivergenceError,
    VitAdapter,
)
from nuwa.skp.diagnostics import append_csv_rows, log_beta_snapshot, log_neuron_retention_table
from nuwa.skp.mask_learner import MaskLearner

logger = logging.getLogger(__name__)


@dataclass
class AnchorModelResult:
    """Result artifact of the SKP training phase."""

    state_dict: dict[str, torch.Tensor]
    binarized_masks: dict[int, torch.Tensor]
    training_loss_curve: list[float]


class SkpTrainer:
    """Manages the 10k-step SKP mask optimization process."""

    def __init__(
        self,
        adapter: VitAdapter,
        mask_learner: MaskLearner,
        dataloader: Any,
        config: SKPConfig,
        hardware_plan: ResolvedHardwarePlan,
        cache: CacheBackend | None = None,
        run_dir: Path | str | None = None,
        cache_context: dict[str, Any] | None = None,
    ) -> None:
        """Initialize the trainer.

        Args:
            adapter: VitAdapter wrapping the vision transformer backbone.
            mask_learner: MaskLearner managing continuous mask parameters.
            dataloader: DataLoader supplying calibration images.
            config: SKP configuration hyperparameters.
            hardware_plan: Resolved execution settings (AMP, checkpointing, etc.).
            cache: Cache backend to skip recomputation.
            run_dir: Run output directory for checkpoints.
            cache_context: Extra key material (seed, sub_task, checkpoint) for cache identity.
        """
        self.adapter = adapter
        self.mask_learner = mask_learner
        self.dataloader = dataloader
        self.config = config
        self.hardware_plan = hardware_plan
        self.cache = cache
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.cache_context = cache_context or {}

    def run(self) -> AnchorModelResult:
        """Execute the SKP mask purification optimization loop.

        Raises:
            TrainingDivergenceError: If training loss becomes NaN/Inf.
            HardwareBudgetExceededError: If a CUDA Out of Memory is encountered.
            RuntimeError: If data loading fails.

        Returns:
            The AnchorModelResult.
        """
        # Formulate cache key based on configuration settings and model name
        cache_key = ""
        if self.cache is not None:
            try:
                config_dict = {
                    "steps": self.config.steps,
                    "batch_size": self.config.batch_size,
                    "lr_mask": self.config.lr_mask,
                    "lr_beta": self.config.lr_beta,
                    "weight_decay": self.config.weight_decay,
                    "beta_init": self.config.beta_init,
                    "mask_init": self.config.mask_init,
                    "optimizer": self.config.optimizer,
                    "lr_scheduler": self.config.lr_scheduler,
                    "apply_to": self.config.apply_to,
                    **self.cache_context,
                }
                cache_key = self.cache.key_for(self.adapter.name, "skp", config_dict)
                serialized = self.cache.get(cache_key)
                if serialized is not None:
                    logger.info("Found cached SKP anchor model result. Skipping training.")
                    buffer = io.BytesIO(serialized)
                    data = torch.load(buffer, map_location=self.hardware_plan.device)
                    return AnchorModelResult(
                        state_dict=data["state_dict"],
                        binarized_masks=data["binarized_masks"],
                        training_loss_curve=data["training_loss_curve"],
                    )
            except Exception as e:
                logger.warning("Cache retrieval failed, proceeding with training: %s", e)

        # Freeze all backbone parameters; views from split QKV tensors are non-leaf.
        model_module = getattr(self.adapter, "model", self.adapter)
        if isinstance(model_module, nn.Module):
            for param in model_module.parameters():
                param.requires_grad = False
        else:
            raise TypeError("adapter must wrap an nn.Module for SKP training.")

        # Set up parameters to optimize: masks and betas only
        # IMPORTANT: Per NuWa paper Sec 4.1, "no additional regularization is applied."
        # Weight decay must NOT be applied to beta — it causes beta to collapse from
        # beta_init=5.0 toward 0.0 as soon as the task loss vanishes (typically by step
        # 100-200 on a small calibration set), resulting in sigmoid(beta)→0.5 and
        # ~50% neuron pruning instead of the paper's expected ~22% anchor pruning rate.
        # Beta gets weight_decay=0.0 explicitly; masks keep the config weight_decay.
        opt_params = [
            {"params": self.mask_learner.mask_parameters(), "lr": self.config.lr_mask,
             "weight_decay": self.config.weight_decay},
            {"params": self.mask_learner.beta_parameters(), "lr": self.config.lr_beta,
             "weight_decay": 0.0},
        ]

        # Enable grad on mask & beta parameters
        for p in self.mask_learner.mask_parameters():
            p.requires_grad = True
        for p in self.mask_learner.beta_parameters():
            p.requires_grad = True

        optimizer = torch.optim.AdamW(
            opt_params,
            weight_decay=self.config.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8,
        )

        loss_fn = nn.CrossEntropyLoss()

        # Handle gradient scaling under FP16
        use_scaler = (
            self.hardware_plan.amp_dtype == torch.float16
            and self.hardware_plan.device.type == "cuda"
        )
        scaler = torch.cuda.amp.GradScaler() if use_scaler else None

        # Resolve gradient checkpointing
        if self.hardware_plan.gradient_checkpointing:
            if hasattr(self.adapter, "set_grad_checkpointing"):
                try:
                    self.adapter.set_grad_checkpointing(True)
                except Exception as e:
                    logger.debug("Failed enabling gradient checkpointing on adapter: %s", e)
            elif hasattr(self.adapter, "model") and hasattr(
                self.adapter.model, "set_grad_checkpointing"
            ):
                try:
                    self.adapter.model.set_grad_checkpointing(True)
                except Exception as e:
                    logger.debug("Failed enabling gradient checkpointing on model: %s", e)

        # Install purification hooks
        self.mask_learner.install_hooks()

        # Checkpoint resume logic
        start_step = 0
        loss_curve: list[float] = []

        if self.run_dir is not None:
            checkpoint_dir = self.run_dir / "skp_checkpoints"
            if checkpoint_dir.exists():
                checkpoints = list(checkpoint_dir.glob("step_*.pt"))
                if checkpoints:
                    try:
                        latest_checkpoint = max(
                            checkpoints, key=lambda p: int(p.stem.split("_")[1])
                        )
                        checkpoint_data = torch.load(
                            latest_checkpoint, map_location=self.hardware_plan.device
                        )
                        start_step = checkpoint_data["step"]
                        loss_curve = checkpoint_data.get("loss_curve", [])

                        for k, v in checkpoint_data["masks"].items():
                            self.mask_learner.masks[k].data.copy_(v.to(self.hardware_plan.device))
                        for k, v in checkpoint_data["betas"].items():
                            self.mask_learner.betas[k].data.copy_(v.to(self.hardware_plan.device))

                        optimizer.load_state_dict(checkpoint_data["optimizer"])
                        logger.info("Resumed SKP training from checkpoint: %s", latest_checkpoint)
                    except Exception as e:
                        logger.warning("Failed resuming from checkpoint, restarting: %s", e)

        # Training loop
        step = start_step
        dataloader_iter = iter(self.dataloader)

        logger.info("Starting SKP mask learning: steps=%d, device=%s", self.config.steps, self.hardware_plan.device)

        # --- Phase 1 / Phase 2: Diagnostic snapshot at step 0 (initial β state) ---
        diag_every = getattr(self.config, "diag_every", 500)
        if diag_every > 0:
            _stats = log_beta_snapshot(0, self.mask_learner, self.config.steps)
            if self.run_dir is not None:
                append_csv_rows(self.run_dir, 0, _stats)

        from tqdm import tqdm
        pbar = tqdm(range(start_step, self.config.steps), desc="[SKP] Mask purification")
        for step_idx in pbar:
            step = step_idx
            pbar.set_postfix(loss=f"{loss_val:.4f}" if 'loss_val' in locals() else "N/A")
            try:
                batch = next(dataloader_iter)
            except StopIteration:
                dataloader_iter = iter(self.dataloader)
                try:
                    batch = next(dataloader_iter)
                except StopIteration:
                    raise RuntimeError("Dataloader contains no samples.")

            images, labels = batch
            images = images.to(self.hardware_plan.device)
            labels = labels.to(self.hardware_plan.device)

            optimizer.zero_grad()

            try:
                # Forward pass under autocast if enabled
                if self.hardware_plan.amp_dtype is not None:
                    with torch.cuda.amp.autocast(dtype=self.hardware_plan.amp_dtype):
                        if hasattr(self.adapter, "model") and isinstance(
                            self.adapter.model, nn.Module
                        ):
                            outputs = self.adapter.model(images)
                        elif isinstance(self.adapter, nn.Module):
                            outputs = self.adapter(images)
                        elif hasattr(self.adapter, "__call__"):
                            outputs = self.adapter(images)
                        else:
                            raise TypeError("adapter must be callable or wrap an nn.Module.")

                        if isinstance(outputs, tuple):
                            outputs = outputs[0]

                        loss = loss_fn(outputs, labels)
                else:
                    if hasattr(self.adapter, "model") and isinstance(
                        self.adapter.model, nn.Module
                    ):
                        outputs = self.adapter.model(images)
                    elif isinstance(self.adapter, nn.Module):
                        outputs = self.adapter(images)
                    elif hasattr(self.adapter, "__call__"):
                        outputs = self.adapter(images)
                    else:
                        raise TypeError("adapter must be callable or wrap an nn.Module.")

                    if isinstance(outputs, tuple):
                        outputs = outputs[0]

                    loss = loss_fn(outputs, labels)

                loss_val = loss.item()

                if math.isnan(loss_val) or math.isinf(loss_val):
                    last_10_losses = loss_curve[-10:] if len(loss_curve) >= 10 else loss_curve
                    raise TrainingDivergenceError(
                        f"Loss diverged to {loss_val} at step {step + 1}. "
                        f"Recent losses: {last_10_losses}"
                    )

                # Backward and optimizer step
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            except RuntimeError as e:
                if "out of memory" in str(e).lower():
                    msg = (
                        f"CUDA Out of Memory during SKP step {step + 1}. "
                        f"Hardware settings: device={self.hardware_plan.device}, "
                        f"amp_dtype={self.hardware_plan.amp_dtype}, "
                        f"gradient_checkpointing={self.hardware_plan.gradient_checkpointing}. "
                        "Try reducing max_calibration_chunk or forcing gradient checkpointing."
                    )
                    raise HardwareBudgetExceededError(msg) from e
                else:
                    raise e

            loss_curve.append(loss_val)
            step += 1

            # Print loss periodically
            if step % max(1, self.config.steps // 10) == 0 or step == 1:
                logger.info("Step %d/%d: loss=%.4f", step, self.config.steps, loss_val)

            # --- Phase 1 / Phase 2: Periodic β / retention diagnostic ---
            if diag_every > 0 and step % diag_every == 0:
                _stats = log_beta_snapshot(step, self.mask_learner, self.config.steps)
                if self.run_dir is not None:
                    append_csv_rows(self.run_dir, step, _stats)

            # Periodically save checkpoints
            if self.run_dir is not None and step % self.config.eval_every == 0:
                try:
                    checkpoint_dir = self.run_dir / "skp_checkpoints"
                    checkpoint_dir.mkdir(parents=True, exist_ok=True)
                    checkpoint_path = checkpoint_dir / f"step_{step}.pt"
                    torch.save(
                        {
                            "step": step,
                            "masks": {
                                k: v.detach().cpu() for k, v in self.mask_learner.masks.items()
                            },
                            "betas": {
                                k: v.detach().cpu() for k, v in self.mask_learner.betas.items()
                            },
                            "optimizer": optimizer.state_dict(),
                            "loss_curve": loss_curve,
                        },
                        checkpoint_path,
                    )
                except Exception as e:
                    logger.warning("Failed saving checkpoint at step %d: %s", step, e)

        # --- Phase 1 / Phase 2: Final β snapshot and Phase-4 retention table ---
        if diag_every > 0:
            _stats = log_beta_snapshot(step, self.mask_learner, self.config.steps)
            if self.run_dir is not None:
                append_csv_rows(self.run_dir, step, _stats)
            log_neuron_retention_table(self.mask_learner)

        # Cleanup hooks after training completes
        self.mask_learner.remove_hooks()

        # Capture final binarized masks and model parameters
        final_state_dict = self.adapter.state_dict()
        binarized_masks = self.mask_learner.binarized_masks()

        result = AnchorModelResult(
            state_dict=final_state_dict,
            binarized_masks=binarized_masks,
            training_loss_curve=loss_curve,
        )

        # Write to cache
        if self.cache is not None and cache_key:
            try:
                buffer = io.BytesIO()
                torch.save(
                    {
                        "state_dict": final_state_dict,
                        "binarized_masks": binarized_masks,
                        "training_loss_curve": loss_curve,
                    },
                    buffer,
                )
                self.cache.put(cache_key, buffer.getvalue())
                logger.info("Cached SKP anchor model result successfully.")
            except Exception as e:
                logger.warning("Failed writing result to cache: %s", e)

        return result
