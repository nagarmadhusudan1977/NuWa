"""Pipeline stage for Self-Knowledge Purification (SKP) mask learning."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn as nn

from nuwa.core.interfaces import VitAdapter
from nuwa.data.imagenet import build_dataloader, build_dataset
from nuwa.data.sub_task import load_sub_task
from nuwa.hardware.profile import HardwareProfile
from nuwa.pipeline.stage import BaseStage, PipelineState
from nuwa.registry import MODEL_REGISTRY, PIPELINE_STAGE_REGISTRY
from nuwa.skp.mask_learner import MaskLearner
from nuwa.skp.trainer import SkpTrainer

logger = logging.getLogger(__name__)


@PIPELINE_STAGE_REGISTRY.register("skp")
class SkpStage(BaseStage):
    """Pipeline stage executing continuous mask optimization (SKP) and structural MLP pruning."""

    @property
    def name(self) -> str:
        """Stage name."""
        return "skp"

    @property
    def requires(self) -> tuple[str, ...]:
        """Dependencies."""
        return ()

    @property
    def config_fingerprint_fields(self) -> tuple[str, ...]:
        """Config fields that affect this stage's cache key."""
        return ("skp", "model")

    def _run_impl(self, ctx: Any, state: PipelineState) -> PipelineState:
        """Run the SKP stage logic.

        Args:
            ctx: ExperimentContext representation.
            state: PipelineState container.

        Returns:
            PipelineState: Updated pipeline state.
        """
        # 1. Resolve or construct dataloader
        sub_task = load_sub_task(ctx.config.dataset.sub_task, root=ctx.config.dataset.sub_task_file)

        dataloader = None
        if hasattr(state, "dataloader") and state.dataloader is not None:
            dataloader = state.dataloader
        elif hasattr(ctx, "dataloader") and ctx.dataloader is not None:
            dataloader = ctx.dataloader

        if dataloader is None:
            logger.info("Dataloader not found in state or context. Building from dataset configuration...")
            dataset = build_dataset(
                sub_task=sub_task,
                root=ctx.config.dataset.root,
                split="calibration",
                model_name=ctx.config.model.name,
                train_split=ctx.config.dataset.train_split,
                val_split=ctx.config.dataset.val_split,
            )
            state.metrics["dataset_train_samples"] = len(dataset)
            dataloader = build_dataloader(
                dataset=dataset,
                batch_size=ctx.config.skp.batch_size,
                shuffle=True,
                seed=ctx.config.experiment.seed,
                num_workers=ctx.config.dataset.num_workers,
            )

        state.metrics["dataset_root"] = str(ctx.config.dataset.root)
        state.metrics["dataset_sub_task"] = sub_task.name
        state.metrics["dataset_selected_classes"] = len(sub_task.class_ids)

        # 2. Resolve hardware device plan
        hardware_plan = HardwareProfile.resolve(ctx.config.hardware)

        # 3. Construct MaskLearner and SkpTrainer
        logger.info("Initializing MaskLearner and SkpTrainer...")
        mask_learner = MaskLearner(state.v_b, ctx.config.skp)
        trainer = SkpTrainer(
            adapter=state.v_b,
            mask_learner=mask_learner,
            dataloader=dataloader,
            config=ctx.config.skp,
            hardware_plan=hardware_plan,
            cache=self.cache,
            run_dir=ctx.run_dir,
            cache_context={
                "seed": ctx.config.experiment.seed,
                "sub_task": ctx.config.dataset.sub_task,
                "checkpoint": ctx.config.model.checkpoint,
            },
        )

        # 4. Invoke optimization loop
        logger.info("Starting SKP optimization...")
        result = trainer.run()

        # 5. Generate a new v_a model adapter
        logger.info("Creating anchor model adapter v_a...")
        load_fn = MODEL_REGISTRY.get(ctx.config.model.name)
        v_a = load_fn(
            pretrained=ctx.config.model.pretrained,
            checkpoint=ctx.config.model.checkpoint,
            device=str(hardware_plan.device),
        )

        # 6. Load the trained checkpoint state dictionary
        logger.info("Loading parameters into v_a...")
        v_a.load_state_dict(result.state_dict)

        # 7. Physically apply the binarized masks using structural MLP pruning
        logger.info("Applying binarized masks for structural MLP pruning...")
        binarized_masks = result.binarized_masks
        
        for idx, block in enumerate(v_a.blocks()):
            if idx in binarized_masks:
                mask = binarized_masks[idx]
                keep_indices = torch.where(mask > 0.5)[0]
                
                # Fetch underlying PyTorch block modules
                underlying_block = v_a.model.blocks[idx]
                fc1 = underlying_block.mlp.fc1
                fc2 = underlying_block.mlp.fc2
                
                d = v_a.embed_dim()
                new_hidden_dim = len(keep_indices)

                # Row-select W_1 (fc1)
                new_fc1 = nn.Linear(d, new_hidden_dim, bias=(fc1.bias is not None))
                new_fc1.weight.data.copy_(fc1.weight.data[keep_indices, :])
                if fc1.bias is not None:
                    new_fc1.bias.data.copy_(fc1.bias.data[keep_indices])
                new_fc1 = new_fc1.to(fc1.weight.device)

                # Column-select W_2 (fc2)
                new_fc2 = nn.Linear(new_hidden_dim, d, bias=(fc2.bias is not None))
                new_fc2.weight.data.copy_(fc2.weight.data[:, keep_indices])
                if fc2.bias is not None:
                    new_fc2.bias.data.copy_(fc2.bias.data)
                new_fc2 = new_fc2.to(fc2.weight.device)

                # Swap module references
                underlying_block.mlp.fc1 = new_fc1
                underlying_block.mlp.fc2 = new_fc2

        # 8. Record metrics and assign to state
        state.v_a = v_a
        state.metrics["skp_loss_curve"] = result.training_loss_curve
        logger.info("Completed SKP stage execution.")
        return state
