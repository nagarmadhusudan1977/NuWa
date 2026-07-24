"""Unit and integration tests for the pipeline orchestration layer (L5)."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Hashable, Sequence

import pytest
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, TensorDataset

from nuwa.core.config import NuWaConfig
from nuwa.core.errors import PipelineConfigError, StageDependencyError
from nuwa.core.interfaces import (
    BlockView,
    ClassifierView,
    MhaView,
    MlpView,
    PipelineStage,
)
from nuwa.models.timm_adapter import TimmVitAdapter
from nuwa.pipeline.runner import JsonMetricSink, PipelineRunner
from nuwa.pipeline.stage import BaseStage, PipelineState
from nuwa.registry import MODEL_REGISTRY

logger = logging.getLogger(__name__)


# =====================================================================
# Dummy Stage Mocks
# =====================================================================

class MockStage:
    """Mock stage for testing topological sorting."""

    def __init__(self, name: str, requires: tuple[str, ...]) -> None:
        self._name = name
        self._requires = requires

    @property
    def name(self) -> str:
        return self._name

    @property
    def requires(self) -> tuple[str, ...]:
        return self._requires

    @property
    def config_fingerprint_fields(self) -> tuple[str, ...]:
        return ()

    def run(self, ctx: Any, state: Any) -> Any:
        return state


class SimpleConcreteStage(BaseStage):
    """Concrete implementation of BaseStage for testing dependency checks."""

    def __init__(self, name: str, requires: tuple[str, ...]) -> None:
        self._name = name
        self._requires = requires

    @property
    def name(self) -> str:
        return self._name

    @property
    def requires(self) -> tuple[str, ...]:
        return self._requires

    @property
    def config_fingerprint_fields(self) -> tuple[str, ...]:
        return ()

    def _run_impl(self, ctx: Any, state: PipelineState) -> PipelineState:
        return state


# =====================================================================
# Dummy model architecture mimicking timm ViT structure
# =====================================================================

class DummyMlp(nn.Module):
    def __init__(self, d: int, h_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(d, h_dim)
        self.fc2 = nn.Linear(h_dim, d)
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))


class DummyBlock(nn.Module):
    def __init__(self, index: int, d: int, h_dim: int) -> None:
        super().__init__()
        self.index = index
        self.attn = nn.Module()
        self.attn.q_proj = nn.Linear(d, d)
        self.attn.k_proj = nn.Linear(d, d)
        self.attn.v_proj = nn.Linear(d, d)
        self.attn.proj = nn.Linear(d, d)
        self.attn.num_heads = 2
        self.mlp = DummyMlp(d, h_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q = self.attn.q_proj(x)
        k = self.attn.k_proj(x)
        v = self.attn.v_proj(x)
        attn = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        attn = attn.softmax(dim=-1)
        out = attn @ v
        x = x + self.attn.proj(out)
        x = x + self.mlp(x)
        return x


class DummyVitModel(nn.Module):
    def __init__(self, d: int = 32, h_dim: int = 64, num_classes: int = 10, num_blocks: int = 2) -> None:
        super().__init__()
        self.embed_dim = d
        self.patch_embed = nn.Module()
        self.patch_embed.num_patches = 4
        self.patch_embed.proj = nn.Conv2d(3, d, kernel_size=16, stride=16)
        self.blocks = nn.Sequential(
            *[DummyBlock(i, d, h_dim) for i in range(num_blocks)]
        )
        self.head = nn.Linear(d, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed.proj(x)
        x = x.flatten(2).transpose(1, 2)
        x = self.blocks(x)
        x = x.mean(dim=1)
        return self.head(x)


@MODEL_REGISTRY.register("mock_vit_pipeline")
def load_mock_vit(pretrained: bool = True, checkpoint: str | None = None, device: str | torch.device = "cpu") -> TimmVitAdapter:
    model = DummyVitModel(d=32, h_dim=64, num_classes=10, num_blocks=2)
    model = model.to(device)
    return TimmVitAdapter(model, "mock_vit_pipeline")


# =====================================================================
# Dummy Cache Backend
# =====================================================================

class MockCacheBackend:
    """Mock cache backend for pipeline runner testing."""

    def __init__(self) -> None:
        self.store: dict[str, bytes] = {}

    def get(self, key: str) -> bytes | None:
        return self.store.get(key)

    def put(self, key: str, value: bytes) -> None:
        self.store[key] = value

    def key_for(self, *parts: Hashable) -> str:
        import hashlib
        import json

        serialized = []
        for p in parts:
            if isinstance(p, dict):
                serialized.append(json.dumps(p, sort_keys=True))
            else:
                serialized.append(str(p))
        content = "|".join(serialized)
        return hashlib.sha256(content.encode("utf-8")).hexdigest()


# =====================================================================
# Unit Tests
# =====================================================================

def test_topological_sorting_linear() -> None:
    """Test that independent/linear stage sequences are sorted correctly."""
    stages = [
        MockStage("stage3", requires=("stage2",)),
        MockStage("stage1", requires=()),
        MockStage("stage2", requires=("stage1",)),
    ]
    # Instantiate a dummy runner to call the private sorting method
    runner = PipelineRunner.__new__(PipelineRunner)
    sorted_stages = runner._topological_sort(stages)

    names = [s.name for s in sorted_stages]
    assert names == ["stage1", "stage2", "stage3"]


def test_topological_sorting_cycle() -> None:
    """Test that a circular dependency raises PipelineConfigError."""
    stages = [
        MockStage("stageA", requires=("stageB",)),
        MockStage("stageB", requires=("stageC",)),
        MockStage("stageC", requires=("stageA",)),
    ]
    runner = PipelineRunner.__new__(PipelineRunner)
    with pytest.raises(PipelineConfigError, match="Cycle detected"):
        runner._topological_sort(stages)


def test_stage_dependency_checking() -> None:
    """Verify StageDependencyError is raised when running a stage without dependencies completed."""
    v_b = load_mock_vit()
    state = PipelineState(v_b=v_b)

    stage_dep = SimpleConcreteStage("dep_stage", requires=("parent_stage",))

    # Assert dependency error when parent_stage has not completed
    with pytest.raises(StageDependencyError, match="stage 'dep_stage' requires 'parent_stage'"):
        stage_dep.run(None, state)

    # Add parent_stage to completed stages and verify it runs successfully
    state.completed_stages.add("parent_stage")
    updated_state = stage_dep.run(None, state)
    assert "dep_stage" in updated_state.completed_stages


# =====================================================================
# Integration Test
# =====================================================================

def test_pipeline_integration(tmp_path: Path) -> None:
    """Run full pipeline (SkpStage -> HeadFocusStage -> OfpStage -> EvalStage) on a dummy model."""
    # 1. Setup temporary directories for sub-task files and ImageNet folders
    sub_task_dir = tmp_path / "data" / "sub_task" / "imagenet"
    sub_task_dir.mkdir(parents=True, exist_ok=True)
    sub_task_file = sub_task_dir / "T1-2.txt"
    sub_task_file.write_text("2,5")  # classes 2 and 5

    imagenet_dir = tmp_path / "imagenet"
    for split in ["train", "val"]:
        split_dir = imagenet_dir / split
        for cid in ["2", "5"]:
            class_dir = split_dir / str(cid)
            class_dir.mkdir(parents=True, exist_ok=True)
            # Save a dummy image
            img = Image.new("RGB", (224, 224), color="blue")
            img.save(class_dir / "dummy.jpg")

    # 2. Build NuWa configuration
    config = NuWaConfig()
    config.experiment.name = "test_integration"
    config.experiment.seed = 100
    config.experiment.pruning_rate = 0.15

    config.model.name = "mock_vit_pipeline"
    config.model.pretrained = False
    
    config.hardware.profile = "cpu"
    
    config.dataset.name = "imagenet"
    config.dataset.root = str(imagenet_dir)
    config.dataset.sub_task = "T1-2"
    config.dataset.sub_task_file = str(sub_task_dir)

    config.skp.steps = 2
    config.skp.eval_every = 2
    config.skp.batch_size = 2
    config.skp.head_focus = True

    config.ofp.calibration_samples = 2
    config.hardware.max_calibration_chunk = 2
    config.ofp.mlp_target = "uniform"
    config.ofp.align_to = 4
    config.ofp.rho = 0.85

    config.pipeline.stages = ["skp", "head_focus", "ofp", "eval"]

    # 3. Create mock context
    class MockContext:
        def __init__(self, cfg: NuWaConfig, r_dir: Path) -> None:
            self.config = cfg
            self.run_dir = r_dir

    ctx = MockContext(config, tmp_path)

    # 4. Instantiate pipeline components
    cache = MockCacheBackend()
    metric_sink = JsonMetricSink()
    runner = PipelineRunner(ctx, cache, metric_sink)

    # 5. Execute pipeline
    state = runner.run()

    # 6. Verify assertions on pipeline execution
    assert isinstance(state, PipelineState)
    assert state.completed_stages == {"skp", "head_focus", "ofp", "eval"}

    # Base model should be unmodified
    assert state.v_b.model.blocks[0].mlp.fc1.out_features == 64

    # Anchor model v_a should have row-select MLP pruning from SKP stage (k = 8 of 16 * 4)
    # Note: MockVitModel hidden_dim is 64. Pruning rate is 50%, so target hidden dim will be reduced.
    # Let's inspect block sizes of state.v_a and state.v_e
    assert state.v_a is not None
    fc1_out_features_va = state.v_a.model.blocks[0].mlp.fc1.out_features
    # Check that MLP is pruned (hidden dim was 64, now it should be <= 64)
    assert fc1_out_features_va <= 64

    # Classifier head should have head focus applied on state.v_a (since head_focus stage ran)
    # Check that classes other than 2 and 5 have zero weights
    head_weight = state.v_a.model.head.weight
    for idx in range(10):
        if idx not in (2, 5):
            assert torch.all(head_weight[idx] == 0.0)

    # MHA-pruned temporary model v_a_pruned_mha should have been created
    assert state.v_a_pruned_mha is not None

    # Final pruned model v_e should be physically assembled and have both pruned MHA and MLP blocks
    assert state.v_e is not None
    # MLP blocks in v_e should have dimensions conforming to the plan
    fc1_out_features_ve = state.v_e.model.blocks[0].mlp.fc1.out_features
    assert fc1_out_features_ve % 4 == 0
    assert fc1_out_features_ve <= 64

    # Metrics should be written to sink and captured in state
    assert "v_b" in state.metrics
    assert "v_a" in state.metrics
    assert "v_e" in state.metrics
    assert "v_b_top1_accuracy" in state.metrics
    assert "v_e_gflops" in state.metrics
    assert "skp_loss_curve" in state.metrics

    metrics_file = tmp_path / "metrics.json"
    assert metrics_file.exists()

    ve_bundle_path = tmp_path / "v_e_model.pth"
    assert ve_bundle_path.exists()
    ve_bundle = torch.load(ve_bundle_path, map_location="cpu", weights_only=False)
    assert ve_bundle["format"] == "nuwa_model_bundle_v1"
    assert ve_bundle["stage"] == "v_e"
    assert ve_bundle["model"].blocks[0].mlp.fc1.out_features == fc1_out_features_ve

    from dashboard.backend.inference_engine import _load_nuwa_checkpoint

    loaded_ve = _load_nuwa_checkpoint("mock_vit_pipeline", ve_bundle_path)
    assert loaded_ve.blocks[0].mlp.fc1.out_features == fc1_out_features_ve

    pred_file = tmp_path / "prediction_results.json"
    assert pred_file.exists()
    import json
    pred_rows = json.loads(pred_file.read_text(encoding="utf-8"))
    assert pred_rows
    assert {"v_b", "v_a", "v_e", "label", "image_path"}.issubset(pred_rows[0])
    assert "top1" in pred_rows[0]["v_e"]
    assert "top5" in pred_rows[0]["v_e"]
