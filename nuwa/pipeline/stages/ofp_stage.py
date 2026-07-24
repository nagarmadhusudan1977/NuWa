"""Pipeline stage for Optimization-based Fast Pruning (OFP)."""

from __future__ import annotations

import logging
from typing import Any

import torch

from nuwa.data.calibration import build_calibration_dataloader
from nuwa.data.sub_task import load_sub_task
from nuwa.hardware.profile import HardwareProfile
from nuwa.ofp import dimension_planner as _dimension_planner  # noqa: F401 — register MLP planners
from nuwa.ofp.activation_collector import ActivationCollector
from nuwa.ofp.closed_form_solver import build_w2_solver
from nuwa.ofp.feature_extractor import FeatureExtractor
from nuwa.ofp.pruning_executor import MlpPruneResult, PruningExecutor
from nuwa.ofp.svd_engine import SVDEngine
from nuwa.pipeline.stage import BaseStage, PipelineState
from nuwa.registry import MLP_TARGET_REGISTRY, PIPELINE_STAGE_REGISTRY

logger = logging.getLogger(__name__)


class StageConfigWrapper:
    """Namespace wrapper to align OFPConfig with dimension planner and collectors expected inputs."""

    def __init__(
        self,
        ofp_config: Any,
        pruning_rate: float,
        max_calibration_chunk: int,
        budget_gflops: float | None = None,
    ) -> None:
        self.align_to = ofp_config.align_to
        self.pruning_rate = pruning_rate
        self.mlp_target = ofp_config.mlp_target
        self.max_calibration_chunk = max_calibration_chunk
        self.calibration_samples = ofp_config.calibration_samples
        self.budget_gflops = budget_gflops
        for key, value in ofp_config.model_dump().items():
            setattr(self, key, value)


@PIPELINE_STAGE_REGISTRY.register("ofp")
class OfpStage(BaseStage):
    """Pipeline stage executing attention SVD compression and least-squares MLP optimization."""

    @property
    def name(self) -> str:
        """Stage name."""
        return "ofp"

    @property
    def requires(self) -> tuple[str, ...]:
        """Dependencies."""
        return ("head_focus",)

    @property
    def config_fingerprint_fields(self) -> tuple[str, ...]:
        """Config fields that affect this stage's cache key."""
        return ("ofp", "model")

    def _run_impl(self, ctx: Any, state: PipelineState) -> PipelineState:
        """Run the OFP stage logic.

        Args:
            ctx: ExperimentContext representation.
            state: PipelineState container.

        Returns:
            PipelineState: Updated pipeline state.
        """
        if state.v_a is None:
            raise ValueError("OfpStage requires state.v_a to be populated.")

        # 1. Resolve dataloader for calibration
        dataloader = None
        if hasattr(state, "dataloader") and state.dataloader is not None:
            dataloader = state.dataloader
        elif hasattr(ctx, "dataloader") and ctx.dataloader is not None:
            dataloader = ctx.dataloader

        if dataloader is None:
            logger.info(
                "Dataloader not found in state or context. Building calibration subset via sampling registry..."
            )
            sub_task = load_sub_task(ctx.config.dataset.sub_task, root=ctx.config.dataset.sub_task_file)
            dataloader = build_calibration_dataloader(
                sub_task=sub_task,
                root=ctx.config.dataset.root,
                model_name=ctx.config.model.name,
                batch_size=ctx.config.skp.batch_size,
                calibration_samples=ctx.config.ofp.calibration_samples,
                sampling=ctx.config.ofp.sampling,
                seed=ctx.config.experiment.seed,
                num_workers=ctx.config.dataset.num_workers,
                train_split=ctx.config.dataset.train_split,
                val_split=ctx.config.dataset.val_split,
            )

        # Record calibration provenance in run metrics (requested vs. actually used),
        # regardless of whether the dataloader was built here or supplied externally.
        requested = getattr(dataloader, "nuwa_calibration_requested", ctx.config.ofp.calibration_samples)
        used = getattr(dataloader, "nuwa_calibration_used", None)
        if used is None:
            try:
                used = len(dataloader.dataset)
            except Exception:
                used = None
        state.metrics["calibration_samples_requested"] = requested
        state.metrics["calibration_samples_used"] = used
        logger.info("Calibration samples | requested=%s used=%s", requested, used)

        # 2. SVD compression on Multi-Head Attention blocks
        logger.info("Starting Multi-Head Attention SVD compression...")
        svd_engine = SVDEngine(ctx.config.ofp)
        mha_results = {}
        from tqdm import tqdm
        blocks = list(state.v_a.blocks())
        pbar = tqdm(blocks, desc="[OFP] MHA SVD compression")
        for block in pbar:
            pbar.set_description(f"[OFP] Processing block {block.index + 1}/{len(blocks)}")
            mha_res = svd_engine.prune_block(block.mha, ctx.config.ofp.rho)
            mha_results[block.index] = mha_res

        # 3. Create temporary model copy with pruned attention blocks
        logger.info("Assembling temporary MHA-pruned model copy for feature extraction...")
        v_a_pruned_mha = state.v_a.clone()

        executor = PruningExecutor(ctx.config.ofp)
        v_a_pruned_mha = executor.execute(v_a_pruned_mha, mha_results=mha_results, mlp_plan={})
        state.v_a_pruned_mha = v_a_pruned_mha

        # 4. Invoke MLP dimension planner to allocate block sizes
        logger.info("Planning MLP dimension allocation...")
        planner_class = MLP_TARGET_REGISTRY.get(ctx.config.ofp.mlp_target)
        planner = planner_class()

        hardware_plan = HardwareProfile.resolve(ctx.config.hardware)
        stage_config = StageConfigWrapper(
            ctx.config.ofp,
            ctx.config.experiment.pruning_rate,
            hardware_plan.calibration_chunk_size,
            budget_gflops=state.v_b.gflops(),
        )
        dimension_plan = planner(state.v_a, stage_config, mha_results=mha_results)
        state.dimension_plan = dimension_plan

        # 5. Extract mean absolute activations and feature matrices
        logger.info("Extracting activations and feature covariance statistics...")
        collector = ActivationCollector(v_a_pruned_mha, stage_config)
        scores = collector.collect(dataloader)

        extractor = FeatureExtractor(v_a_pruned_mha, stage_config)
        features = extractor.extract(dataloader)

        # 6. Run ClosedFormSolver on CPU for each MLP block
        logger.info("Solving closed-form least-squares equations for MLP reconstruction...")
        solver = build_w2_solver(ctx.config.ofp)
        mlp_plan = {}
        blocks = list(v_a_pruned_mha.blocks())
        pbar = tqdm(blocks, desc="[OFP] MLP least-squares solving")
        for block in pbar:
            block_idx = block.index
            pbar.set_description(f"[OFP] Solving block {block_idx + 1}/{len(blocks)}")
            target_k = dimension_plan[block_idx]

            scores_block = scores[block_idx]
            target_k = min(target_k, scores_block.numel())
            if target_k <= 0:
                raise ValueError(
                    f"Block {block_idx}: planned MLP width {dimension_plan[block_idx]} "
                    f"is invalid for {scores_block.numel()} available neurons."
                )

            _, topk_indices = torch.topk(scores_block, k=target_k)
            retained_indices = torch.sort(topk_indices).values

            # Solve for W2'
            w2 = block.mlp.w_2
            w2_prime = solver.solve(features[block_idx], w2, retained_indices)

            mlp_plan[block_idx] = MlpPruneResult(
                retained_indices=retained_indices,
                w2_prime=w2_prime,
            )

        # 7. Physically assemble final pruned model
        logger.info("Assembling final pruned model v_e...")
        v_e = state.v_a.clone()

        state.v_e = executor.execute(v_e, mha_results=mha_results, mlp_plan=mlp_plan)

        # Collect layer details for the dashboard
        layer_details = {}
        for block_idx in mha_results:
            mha_res = mha_results[block_idx]
            prune_res = mlp_plan[block_idx]
            
            w2 = v_a_pruned_mha.blocks()[block_idx].mlp.w_2
            # Perform matrix math entirely on CPU to avoid CUDA-CPU device mismatch
            w2_cpu = w2.detach().cpu()
            h_cpu = features[block_idx]
            retained_cpu = prune_res.retained_indices.cpu()
            w2_prime_cpu = prune_res.w2_prime.detach().cpu()
            
            H_r = h_cpu[:, retained_cpu]
            Y = torch.matmul(h_cpu, w2_cpu.t())
            Y_prime = torch.matmul(H_r, w2_prime_cpu.t())
            denom = torch.norm(Y, p="fro")
            recon_err = float((torch.norm(Y - Y_prime, p="fro") / denom).item()) if denom > 0 else 0.0
            
            layer_details[str(block_idx)] = {
                "attention_retained_energy": float(mha_res.retained_energy),
                "mlp_reconstruction_error": recon_err,
            }
        state.metrics["layer_details"] = layer_details

        logger.info("Completed OFP stage execution.")
        return state
