"""Pipeline stage for non-target class suppression (head focus)."""

from __future__ import annotations

import logging
from typing import Any

from nuwa.data.sub_task import load_sub_task
from nuwa.pipeline.stage import BaseStage, PipelineState
from nuwa.registry import PIPELINE_STAGE_REGISTRY
from nuwa.skp.head_focus import apply_head_focus

logger = logging.getLogger(__name__)


@PIPELINE_STAGE_REGISTRY.register("head_focus")
class HeadFocusStage(BaseStage):
    """Pipeline stage modifying the classifier head to focus on sub-task class targets."""

    @property
    def name(self) -> str:
        """Stage name."""
        return "head_focus"

    @property
    def requires(self) -> tuple[str, ...]:
        """Dependencies."""
        return ("skp",)

    @property
    def config_fingerprint_fields(self) -> tuple[str, ...]:
        """Config fields that affect this stage's cache key."""
        return ("skp.head_focus", "skp.non_target_bias", "dataset.sub_task")

    def _run_impl(self, ctx: Any, state: PipelineState) -> PipelineState:
        """Run the head focus stage logic.

        Args:
            ctx: ExperimentContext representation.
            state: PipelineState container.

        Returns:
            PipelineState: Updated pipeline state.
        """
        if state.v_a is None:
            raise ValueError("HeadFocusStage requires state.v_a to be populated.")

        # 1. Resolve sub-task details
        sub_task = load_sub_task(ctx.config.dataset.sub_task, root=ctx.config.dataset.sub_task_file)

        # 2. Check head focus config knob
        head_focus_enabled = getattr(ctx.config.skp, "head_focus", True)
        if head_focus_enabled:
            logger.info("Applying head focus non-target suppression to v_a classifier head...")
            non_target_bias = getattr(ctx.config.skp, "non_target_bias", -1e9)
            apply_head_focus(state.v_a, sub_task, non_target_bias=non_target_bias)
        else:
            logger.info("Head focus is disabled in configuration. Skipping classifier head modification.")

        return state
