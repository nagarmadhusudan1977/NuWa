"""Pipeline orchestration API exposure."""

from __future__ import annotations

from nuwa.pipeline.runner import JsonMetricSink, PipelineRunner
from nuwa.pipeline.stage import BaseStage, PipelineState

# Explicitly import stages subpackage to populate PIPELINE_STAGE_REGISTRY via decorators
import nuwa.pipeline.stages

__all__ = [
    "PipelineState",
    "BaseStage",
    "PipelineRunner",
    "JsonMetricSink",
]
