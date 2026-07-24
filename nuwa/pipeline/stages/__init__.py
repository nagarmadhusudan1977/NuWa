"""Pipeline concrete stages initialization."""

from __future__ import annotations

from nuwa.pipeline.stages.eval_stage import EvalStage
from nuwa.pipeline.stages.head_focus_stage import HeadFocusStage
from nuwa.pipeline.stages.ofp_stage import OfpStage
from nuwa.pipeline.stages.skp_stage import SkpStage

__all__ = [
    "SkpStage",
    "HeadFocusStage",
    "OfpStage",
    "EvalStage",
]
