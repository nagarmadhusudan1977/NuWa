"""Pipeline execution runner and metric sink implementations."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from nuwa.core.errors import PipelineConfigError
from nuwa.core.interfaces import CacheBackend, MetricSink, PipelineStage
from nuwa.hardware.profile import HardwareProfile
from nuwa.pipeline.stage import PipelineState
from nuwa.registry import MODEL_REGISTRY, PIPELINE_STAGE_REGISTRY

logger = logging.getLogger(__name__)


class JsonMetricSink(MetricSink):
    """Concrete MetricSink that logs metrics and writes them to metrics.json."""

    def record(self, run_dir: Path, metrics: dict[str, Any]) -> None:
        """Write metrics to run_dir/metrics.json and log each metric to console.

        Args:
            run_dir: Directory of the current experiment run.
            metrics: Dictionary of recorded metrics.
        """
        metrics_file = run_dir / "metrics.json"
        try:
            with metrics_file.open("w", encoding="utf-8") as handle:
                json.dump(metrics, handle, indent=2)
        except Exception as e:
            logger.error("Failed to write metrics file to %s: %s", metrics_file, e)
            raise e

        # Emit log lines for each metric
        for k, v in metrics.items():
            logger.info("metric %s=%s", k, v)


class PipelineRunner:
    """Orchestrates sequential, dependency-respecting pipeline stage execution."""

    def __init__(
        self,
        ctx: Any,
        cache: CacheBackend,
        metric_sink: MetricSink,
    ) -> None:
        """Initialize the pipeline runner.

        Args:
            ctx: ExperimentContext representation.
            cache: CacheBackend instance.
            metric_sink: MetricSink instance.
        """
        self.ctx = ctx
        self.cache = cache
        self.metric_sink = metric_sink

        # Resolve stages from config keys using registry
        self.stages: list[PipelineStage] = []
        for key in ctx.config.pipeline.stages:
            stage_class = PIPELINE_STAGE_REGISTRY.get(key)
            # Instantiate stage
            stage = stage_class()
            self.stages.append(stage)

        # Topologically sort resolved stages
        self.sorted_stages = self._topological_sort(self.stages)

    def _topological_sort(self, stages: list[PipelineStage]) -> list[PipelineStage]:
        """Perform topological sorting on stages using DFS and detect circular dependencies.

        Args:
            stages: List of instantiated pipeline stages.

        Returns:
            list[PipelineStage]: Sorted execution list of stages.

        Raises:
            PipelineConfigError: If a dependency cycle is detected.
        """
        stage_map = {s.name: s for s in stages}
        visited: dict[str, int] = {name: 0 for name in stage_map}  # 0=unvisited, 1=visiting, 2=visited
        sorted_stages: list[PipelineStage] = []
        dfs_path: list[str] = []

        def dfs(name: str) -> None:
            if name not in stage_map:
                # Dependency is not in the execution list; skip sorting it.
                return
            if visited[name] == 1:
                # Cycle detected
                cycle_start = dfs_path.index(name)
                cycle_path = dfs_path[cycle_start:] + [name]
                cycle_str = " -> ".join(cycle_path)
                raise PipelineConfigError(
                    f"Cycle detected in pipeline stage dependencies: {cycle_str}"
                )
            if visited[name] == 2:
                return

            visited[name] = 1
            dfs_path.append(name)

            for req in stage_map[name].requires:
                dfs(req)

            dfs_path.pop()
            visited[name] = 2
            sorted_stages.append(stage_map[name])

        for name in stage_map:
            if visited[name] == 0:
                dfs(name)

        return sorted_stages

    def run(self) -> PipelineState:
        """Resolve hardware, load model, construct state, and run stages sequentially.

        Returns:
            PipelineState: The final pipeline state containing metrics and model views.
        """
        self.ctx.config.validate_for_run()

        # 1. Resolve hardware device plan
        hardware_plan = HardwareProfile.resolve(self.ctx.config.hardware)

        # 2. Instantiate and wrap base model
        model_config = self.ctx.config.model
        load_fn = MODEL_REGISTRY.get(model_config.name)
        logger.info(
            "Loading base model adapter: %s (pretrained=%s, checkpoint=%s, device=%s)",
            model_config.name,
            model_config.pretrained,
            model_config.checkpoint,
            hardware_plan.device,
        )
        v_b = load_fn(
            pretrained=model_config.pretrained,
            checkpoint=model_config.checkpoint,
            device=str(hardware_plan.device),
        )

        # 3. Create initial state
        state = PipelineState(v_b=v_b)

        # 4. Sequentially execute stages
        for stage in self.sorted_stages:
            # Inject cache reference
            stage.cache = self.cache
            state = stage.run(self.ctx, state)

        # 5. Record final metrics via metric sink
        logger.info("Recording experiment metrics...")
        self.metric_sink.record(self.ctx.run_dir, state.metrics)

        # 6. Save model bundles to run directory for dashboard inference.
        # Structurally pruned VA/VE models cannot be reconstructed from a raw
        # state_dict alone because the Linear dimensions and attention modules
        # differ from the original timm architecture.
        try:
            import torch

            def _save_model(adapter, filename: str, stage: str) -> None:
                if adapter is None:
                    return
                underlying = getattr(adapter, "model", None)
                if underlying is None:
                    return
                out_path = self.ctx.run_dir / filename
                torch.save(
                    {
                        "format": "nuwa_model_bundle_v1",
                        "model_name": model_config.name,
                        "stage": stage,
                        "model": underlying,
                        "state_dict": underlying.state_dict(),
                    },
                    out_path,
                )
                logger.info("Saved model checkpoint: %s", out_path)

            _save_model(state.v_b, "v_b_model.pth", "v_b")
            _save_model(state.v_a, "v_a_model.pth", "v_a")
            _save_model(state.v_e, "v_e_model.pth", "v_e")
        except Exception as exc:
            logger.warning("Could not save model checkpoints to run dir: %s", exc)

        return state
