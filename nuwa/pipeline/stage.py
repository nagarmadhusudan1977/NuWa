"""Pipeline state dataclass and BaseStage abstract class definition."""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel

from nuwa.core.errors import StageDependencyError
from nuwa.core.interfaces import PipelineStage, VitAdapter

logger = logging.getLogger(__name__)


@dataclass
class PipelineState:
    """Mutable execution state threaded sequentially through pipeline stages."""

    v_b: VitAdapter
    v_a: VitAdapter | None = None
    v_a_pruned_mha: VitAdapter | None = None
    dimension_plan: list[int] | None = None
    v_e: VitAdapter | None = None
    metrics: dict[str, Any] = field(default_factory=dict)
    completed_stages: set[str] = field(default_factory=set)


def _get_config_value(config: Any, path: str) -> Any:
    """Traverse a config object hierarchy using a dot-separated path."""
    parts = path.split(".")
    current = config
    for part in parts:
        if hasattr(current, part):
            current = getattr(current, part)
        elif isinstance(current, dict) and part in current:
            current = current[part]
        else:
            return None
    return current


def _serialize_config_value(val: Any) -> Any:
    """Recursively convert Pydantic models and nested structures for caching serialization."""
    if isinstance(val, BaseModel):
        return val.model_dump(mode="json")
    elif isinstance(val, dict):
        return {k: _serialize_config_value(v) for k, v in val.items()}
    elif isinstance(val, (list, tuple, set)):
        return [_serialize_config_value(v) for v in val]
    return val


class BaseStage(PipelineStage, ABC):
    """Abstract base class for pipeline stages handling logging, timing, and dependency checks."""

    cache: Any = None

    @property
    @abstractmethod
    def name(self) -> str:
        """Unique string name of the stage."""
        pass

    @property
    @abstractmethod
    def requires(self) -> tuple[str, ...]:
        """Preceding stages required to have completed before this stage runs."""
        pass

    @property
    @abstractmethod
    def config_fingerprint_fields(self) -> tuple[str, ...]:
        """Config fields that affect this stage's cache key."""
        pass

    def run(self, ctx: Any, state: PipelineState) -> PipelineState:
        """Verify dependencies, construct cache keys, execute stage logic, and track metrics.

        Args:
            ctx: ExperimentContext representing configuration and logging environment.
            state: PipelineState container passed between stages.

        Returns:
            PipelineState: The updated pipeline state post-execution.

        Raises:
            StageDependencyError: If required preceding stages are missing from completed list.
            Exception: Propagates any exception raised during stage execution.
        """
        # Validate dependencies
        for req in self.requires:
            if req not in state.completed_stages:
                raise StageDependencyError(
                    f"Stage dependency error: stage '{self.name}' requires '{req}' "
                    f"to have completed first. Completed stages: {sorted(list(state.completed_stages))}"
                )

        import psutil
        import torch

        cpu_mem_start = psutil.Process().memory_info().rss / (1024 * 1024)
        gpu_mem_start = 0.0
        gpu_device_str = "CPU"
        if torch.cuda.is_available():
            gpu_mem_start = torch.cuda.memory_allocated() / (1024 * 1024)
            gpu_device_str = f"GPU:{torch.cuda.current_device()} ({torch.cuda.get_device_name()})"

        logger.info(
            "Stage started: %s | Device: %s | Memory (CPU: %.1f MB, GPU: %.1f MB)",
            self.name,
            gpu_device_str,
            cpu_mem_start,
            gpu_mem_start,
        )

        start_time = time.perf_counter()
        import datetime
        start_time_iso = datetime.datetime.utcnow().isoformat() + "Z"

        if torch.cuda.is_available():
            try:
                torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

        try:
            state = self._run_impl(ctx, state)
        except Exception as e:
            logger.error("Exception raised in stage '%s': %s", self.name, e)
            raise e
        finally:
            elapsed = time.perf_counter() - start_time
            end_time_iso = datetime.datetime.utcnow().isoformat() + "Z"

            cpu_mem_end = psutil.Process().memory_info().rss / (1024 * 1024)
            gpu_mem_end = 0.0
            if torch.cuda.is_available():
                gpu_mem_end = torch.cuda.memory_allocated() / (1024 * 1024)

            # Resolve processed samples based on stage configuration
            processed_samples = None
            if self.name == "skp":
                processed_samples = ctx.config.skp.steps * ctx.config.skp.batch_size
            elif self.name == "ofp":
                processed_samples = state.metrics.get("calibration_samples_used", ctx.config.ofp.calibration_samples)
            elif self.name == "eval":
                ve_metrics = state.metrics.get("v_e", {})
                processed_samples = ve_metrics.get("num_samples", None)

            throughput_str = ""
            if processed_samples is not None and elapsed > 0:
                throughput = processed_samples / elapsed
                throughput_str = f" | Processed: {processed_samples} samples | Throughput: {throughput:.2f} images/sec"

            logger.info(
                "Stage completed: %s | Duration: %.2fs | Memory (CPU: %.1f MB, GPU: %.1f MB)%s",
                self.name,
                elapsed,
                cpu_mem_end,
                gpu_mem_end,
                throughput_str,
            )

            vram_mb = 0.0
            if torch.cuda.is_available():
                try:
                    vram_mb = torch.cuda.max_memory_allocated() / (1024 * 1024)
                except Exception:
                    pass

            if "pipeline_timeline" not in state.metrics:
                state.metrics["pipeline_timeline"] = {}
            state.metrics["pipeline_timeline"][self.name] = {
                "start_time": start_time_iso,
                "end_time": end_time_iso,
                "duration": elapsed,
                "memory_mb": vram_mb,
            }

        # Mark completed
        state.completed_stages.add(self.name)
        return state

    @abstractmethod
    def _run_impl(self, ctx: Any, state: PipelineState) -> PipelineState:
        """Concrete stage execution logic implemented by subclasses."""
        pass

    def get_cache_key(self, ctx: Any, state: PipelineState) -> str:
        """Construct a unique content-addressed cache key from config fingerprint.

        Args:
            ctx: ExperimentContext representing configuration.
            state: PipelineState containing model details.

        Returns:
            str: Content-hashed cache key, or empty string if cache is unavailable.
        """
        if self.cache is None:
            return ""

        fingerprint = {}
        for field_path in self.config_fingerprint_fields:
            val = _get_config_value(ctx.config, field_path)
            fingerprint[field_path] = _serialize_config_value(val)

        checkpoint_hash = ctx.config.model.checkpoint or "pretrained"
        return self.cache.key_for(state.v_b.name, checkpoint_hash, self.name, fingerprint)
