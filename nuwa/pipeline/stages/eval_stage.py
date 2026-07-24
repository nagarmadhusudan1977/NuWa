"""Pipeline stage for evaluation and accuracy metrics collection."""

from __future__ import annotations

import logging
from typing import Any

from nuwa.data.imagenet import build_dataloader, build_dataset
from nuwa.data.sub_task import load_sub_task
from nuwa.eval.evaluator import Evaluator
from nuwa.pipeline.stage import BaseStage, PipelineState
from nuwa.registry import PIPELINE_STAGE_REGISTRY

logger = logging.getLogger(__name__)


@PIPELINE_STAGE_REGISTRY.register("eval")
class EvalStage(BaseStage):
    """Pipeline stage executing accuracy and computational complexity evaluations on all model variations."""

    @property
    def name(self) -> str:
        """Stage name."""
        return "eval"

    @property
    def requires(self) -> tuple[str, ...]:
        """Dependencies."""
        return ("ofp",)

    @property
    def config_fingerprint_fields(self) -> tuple[str, ...]:
        """Config fields that affect this stage's cache key."""
        return ("dataset", "model")

    def _run_impl(self, ctx: Any, state: PipelineState) -> PipelineState:
        """Run the evaluation stage logic.

        Args:
            ctx: ExperimentContext representation.
            state: PipelineState container.

        Returns:
            PipelineState: Updated pipeline state.
        """
        # 1. Build test/evaluation dataset and dataloader.
        # ALL validation images belonging to the selected sub-task classes are evaluated --
        # never an arbitrary subset -- and this protocol is identical for ImageNet-mini and
        # the official ImageNet-1K since dataset size is never assumed anywhere here.
        logger.info("Building evaluation dataset and dataloader...")
        sub_task = load_sub_task(ctx.config.dataset.sub_task, root=ctx.config.dataset.sub_task_file)
        test_dataset = build_dataset(
            sub_task=sub_task,
            root=ctx.config.dataset.root,
            split="test",
            model_name=ctx.config.model.name,
            train_split=ctx.config.dataset.train_split,
            val_split=ctx.config.dataset.val_split,
        )
        eval_batch_size = ctx.config.skp.batch_size
        if eval_batch_size == 1:
            eval_batch_size = None  # enable hardware-aware auto-tuning
        test_dataloader = build_dataloader(
            dataset=test_dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=ctx.config.dataset.num_workers,
        )

        logger.info(
            "Evaluating on ALL %d available validation images for sub_task=%s (%d classes).",
            len(test_dataset),
            sub_task.name,
            len(sub_task.class_ids),
        )
        state.metrics["dataset_root"] = str(ctx.config.dataset.root)
        state.metrics["dataset_sub_task"] = sub_task.name
        state.metrics["dataset_selected_classes"] = len(sub_task.class_ids)
        state.metrics["dataset_evaluation_samples"] = len(test_dataset)

        # Helper to record all metrics under correct keys
        def record_metrics(prefix: str, res: Any, base_params: int) -> None:
            if base_params > 0:
                pr = 1.0 - (res.num_params / base_params)
                cr = base_params / res.num_params if res.num_params > 0 else 0.0
            else:
                pr = 0.0
                cr = 1.0

            state.metrics[prefix] = {
                "top1_accuracy": res.top1_accuracy,
                "top5_accuracy": res.top5_accuracy,
                "parameters": res.num_params,
                "model_size_mb": res.model_size_mb,
                "gflops": res.gflops,
                "latency_ms": res.latency_ms,
                "throughput": res.throughput,
                "peak_gpu_memory": res.peak_gpu_mem,
                "compression_ratio": cr,
                "pruning_ratio": pr,
                "num_samples": res.num_samples,
                "Top-1 Accuracy": res.top1_accuracy,
                "Top-5 Accuracy": res.top5_accuracy,
                "Parameters": res.num_params,
                "Model Size (MB)": res.model_size_mb,
                "GFLOPs": res.gflops,
                "Latency (ms)": res.latency_ms,
                "Throughput (images/sec)": res.throughput,
                "Peak GPU memory": res.peak_gpu_mem,
                "Compression ratio": cr,
                "Pruning ratio": pr,
            }

            state.metrics[f"{prefix}_top1_accuracy"] = res.top1_accuracy
            state.metrics[f"{prefix}_gflops"] = res.gflops
            state.metrics[f"{prefix}_top5_accuracy"] = res.top5_accuracy
            state.metrics[f"{prefix}_parameters"] = res.num_params
            state.metrics[f"{prefix}_model_size_mb"] = res.model_size_mb
            state.metrics[f"{prefix}_latency_ms"] = res.latency_ms
            state.metrics[f"{prefix}_throughput"] = res.throughput
            state.metrics[f"{prefix}_peak_gpu_memory"] = res.peak_gpu_mem
            state.metrics[f"{prefix}_compression_ratio"] = cr
            state.metrics[f"{prefix}_pruning_ratio"] = pr

        # 2. Evaluate base model v_b
        logger.info("Evaluating base model v_b...")
        # Evaluate base model without sub-task masking to report its true unmasked
        # accuracy as the baseline (matching paper Table 1, where DeiT-Base is
        # evaluated on all 1000 classes, yielding ~80%).
        evaluator_b = Evaluator(state.v_b, None)
        res_b = evaluator_b.evaluate(test_dataloader)
        base_params = res_b.num_params
        record_metrics("v_b", res_b, base_params)

        # 3. Evaluate anchor model v_a
        if state.v_a is not None:
            logger.info("Evaluating anchor model v_a...")
            evaluator_a = Evaluator(state.v_a, ctx.config.dataset)
            res_a = evaluator_a.evaluate(test_dataloader)
            record_metrics("v_a", res_a, base_params)

        # 4. Evaluate final pruned model v_e
        if state.v_e is not None:
            logger.info("Evaluating final pruned model v_e...")
            evaluator_e = Evaluator(state.v_e, ctx.config.dataset)
            res_e = evaluator_e.evaluate(test_dataloader)
            record_metrics("v_e", res_e, base_params)

        # ------------------------------------------------------------------
        # Phase 5 — Stage-wise accuracy loss analysis
        # Every number here is derived from already-computed EvalResult
        # objects; no extra forward passes are done.
        # ------------------------------------------------------------------
        sep = "=" * 72
        logger.info(sep)
        logger.info("  [Phase 5] Stage-wise Accuracy & Compression Analysis")
        logger.info(sep)

        def _fmt(v: float | None, fmt: str = ".2f") -> str:
            return ("-" if v is None else f"{v:{fmt}}")

        top1_b  = res_b.top1_accuracy  * 100.0
        top5_b  = res_b.top5_accuracy  * 100.0
        gflops_b = res_b.gflops
        params_b_val = res_b.num_params

        # SKP stage: v_b → v_a
        if state.v_a is not None:
            top1_a   = res_a.top1_accuracy  * 100.0
            top5_a   = res_a.top5_accuracy  * 100.0
            gflops_a = res_a.gflops
            drop_skp_top1 = top1_b - top1_a
            drop_skp_top5 = top5_b - top5_a
            gflops_red_skp = 100.0 * (gflops_b - gflops_a) / gflops_b if gflops_b > 0 else 0.0
            param_red_skp  = 100.0 * (params_b_val - res_a.num_params) / params_b_val if params_b_val > 0 else 0.0
        else:
            top1_a = top5_a = gflops_a = None
            drop_skp_top1 = drop_skp_top5 = gflops_red_skp = param_red_skp = None

        # OFP stage: v_a → v_e
        if state.v_a is not None and state.v_e is not None:
            top1_e   = res_e.top1_accuracy  * 100.0
            top5_e   = res_e.top5_accuracy  * 100.0
            gflops_e = res_e.gflops
            drop_ofp_top1 = top1_a - top1_e
            drop_ofp_top5 = top5_a - top5_e
            gflops_red_ofp = 100.0 * (gflops_a - gflops_e) / gflops_a if gflops_a and gflops_a > 0 else 0.0
            param_red_ofp  = 100.0 * (res_a.num_params - res_e.num_params) / res_a.num_params if res_a.num_params > 0 else 0.0
        else:
            top1_e = top5_e = gflops_e = None
            drop_ofp_top1 = drop_ofp_top5 = gflops_red_ofp = param_red_ofp = None

        # Full pipeline: v_b → v_e
        if state.v_e is not None:
            drop_total_top1 = top1_b - top1_e
            drop_total_top5 = top5_b - top5_e
            gflops_red_total = 100.0 * (gflops_b - gflops_e) / gflops_b if gflops_b > 0 else 0.0
            param_red_total  = 100.0 * (params_b_val - res_e.num_params) / params_b_val if params_b_val > 0 else 0.0
        else:
            drop_total_top1 = drop_total_top5 = gflops_red_total = param_red_total = None

        col = "  {:<22} {:>10} {:>10} {:>12} {:>12}"
        logger.info(col.format("Model", "Top-1 (%)", "Top-5 (%)", "GFLOPs", "Params"))
        logger.info("  " + "-" * 68)
        logger.info(col.format("v_b  (base)",       f"{top1_b:.2f}", f"{top5_b:.2f}", f"{gflops_b:.3f}", str(params_b_val)))
        if top1_a is not None:
            logger.info(col.format("v_a  (SKP anchor)", f"{top1_a:.2f}", f"{top5_a:.2f}", f"{gflops_a:.3f}", str(res_a.num_params)))
        if top1_e is not None:
            logger.info(col.format("v_e  (OFP pruned)", f"{top1_e:.2f}", f"{top5_e:.2f}", f"{gflops_e:.3f}", str(res_e.num_params)))
        logger.info("  " + "-" * 68)

        logger.info("")
        logger.info("  [Accuracy Drop per Stage]")
        if drop_skp_top1 is not None:
            sign = "+" if drop_skp_top1 < 0 else "-"
            logger.info(
                "    SKP  (v_b -> v_a):  Top-1 %s%.2f pp  |  Top-5 %s%.2f pp  |  GFLOPs -%.1f%%  |  Params -%.1f%%",
                sign, abs(drop_skp_top1), ("+" if drop_skp_top5 < 0 else "-"), abs(drop_skp_top5),
                gflops_red_skp, param_red_skp,
            )
        if drop_ofp_top1 is not None:
            sign = "+" if drop_ofp_top1 < 0 else "-"
            logger.info(
                "    OFP  (v_a -> v_e):  Top-1 %s%.2f pp  |  Top-5 %s%.2f pp  |  GFLOPs -%.1f%%  |  Params -%.1f%%",
                sign, abs(drop_ofp_top1), ("+" if drop_ofp_top5 < 0 else "-"), abs(drop_ofp_top5),
                gflops_red_ofp, param_red_ofp,
            )
        if drop_total_top1 is not None:
            sign = "+" if drop_total_top1 < 0 else "-"
            logger.info(
                "    FULL (v_b -> v_e):  Top-1 %s%.2f pp  |  Top-5 %s%.2f pp  |  GFLOPs -%.1f%%  |  Params -%.1f%%",
                sign, abs(drop_total_top1), ("+" if drop_total_top5 < 0 else "-"), abs(drop_total_top5),
                gflops_red_total, param_red_total,
            )

        if drop_skp_top1 is not None and drop_ofp_top1 is not None and drop_total_top1 is not None and drop_total_top1 != 0:
            skp_share = 100.0 * drop_skp_top1 / drop_total_top1
            ofp_share = 100.0 * drop_ofp_top1 / drop_total_top1
            logger.info("")
            logger.info("  [Dominant Stage Analysis]  (shares of total Top-1 drop)")
            logger.info("    SKP share: %+.1f%%  |  OFP share: %+.1f%%", skp_share, ofp_share)
            if abs(skp_share) > abs(ofp_share):
                logger.info("    >> SKP is the dominant source of accuracy loss.")
            elif abs(ofp_share) > abs(skp_share):
                logger.info("    >> OFP is the dominant source of accuracy loss.")
            else:
                logger.info("    >> SKP and OFP contribute equally.")

        # Store stage-wise deltas into metrics for metrics.json
        state.metrics["stage_accuracy_analysis"] = {
            "v_b_top1": top1_b,
            "v_a_top1": top1_a,
            "v_e_top1": top1_e,
            "drop_skp_top1_pp": drop_skp_top1,
            "drop_ofp_top1_pp": drop_ofp_top1,
            "drop_total_top1_pp": drop_total_top1,
            "gflops_reduction_skp_pct": gflops_red_skp,
            "gflops_reduction_ofp_pct": gflops_red_ofp,
            "gflops_reduction_total_pct": gflops_red_total,
            "param_reduction_skp_pct": param_red_skp,
            "param_reduction_ofp_pct": param_red_ofp,
            "param_reduction_total_pct": param_red_total,
        }
        logger.info(sep)


        # 5. Export dashboard visualization files
        logger.info("Capturing prediction results for the dashboard...")
        import json
        import torch
        
        def capture_predictions(adapter, dataloader, sub_task):
            model = adapter.model
            model.eval()
            device = next(model.parameters()).device
            
            results = []
            with torch.no_grad():
                for x, y in dataloader:
                    x = x.to(device)
                    outputs = model(x)
                    if sub_task is not None:
                        # Mask non-target class logits
                        mask = torch.ones_like(outputs) * -1e9
                        for cid in sub_task.class_ids:
                            if cid < outputs.shape[-1]:
                                mask[..., cid] = 0.0
                        outputs = outputs + mask
                    probs = torch.softmax(outputs, dim=-1)
                    k = min(5, probs.size(-1))
                    if sub_task is not None:
                        k = min(k, len(sub_task.class_ids))
                    topk_probs, topk_indices = probs.topk(k, dim=-1)
                    
                    for i in range(x.size(0)):
                        img_top5 = []
                        for rank in range(k):
                            img_top5.append({
                                "class_index": int(topk_indices[i, rank].item()),
                                "confidence": float(topk_probs[i, rank].item())
                            })
                        results.append({
                            "prediction": int(topk_indices[i, 0].item()),
                            "top1": int(topk_indices[i, 0].item()),
                            "confidence": float(topk_probs[i, 0].item()),
                            "top1_conf": float(topk_probs[i, 0].item()),
                            "top5": img_top5,
                            "probs": [float(p.item()) for p in topk_probs[i]],
                        })
            return results

        results_b = capture_predictions(state.v_b, test_dataloader, None)
        results_a = capture_predictions(state.v_a, test_dataloader, sub_task) if state.v_a is not None else []
        results_e = capture_predictions(state.v_e, test_dataloader, sub_task) if state.v_e is not None else []

        samples = test_dataset.samples
        prediction_results = []
        for idx, (path, target) in enumerate(samples):
            label = int(target)
            row = {
                "schema_version": 1,
                "sample_index": idx,
                "image_path": str(path),
                "label": label,
                "ground_truth": label,
                "true_class_idx": label,
                "true_label": str(label),
                "true_class_name": str(label),
            }
            for view, legacy, results in [
                ("v_b", "base", results_b),
                ("v_a", "anchor", results_a),
                ("v_e", "final", results_e),
            ]:
                if results:
                    pred = results[idx]
                    view_payload = {
                        "prediction": pred["prediction"],
                        "top1": pred["top1"],
                        "confidence": pred["confidence"],
                        "top1_conf": pred["top1_conf"],
                        "top5": pred["top5"],
                        "probs": pred["probs"],
                        "correct": pred["prediction"] == label,
                        "top1_correct": pred["prediction"] == label,
                    }
                else:
                    view_payload = {
                        "prediction": None,
                        "top1": None,
                        "confidence": None,
                        "top1_conf": None,
                        "top5": [],
                        "probs": [],
                        "correct": False,
                        "top1_correct": False,
                    }
                row[view] = view_payload
                row[f"{view}_top1"] = view_payload["top1"]
                row[f"{view}_confidence"] = view_payload["confidence"]
                row[f"{view}_probs"] = view_payload["probs"]
                row[f"{legacy}_prediction"] = view_payload["prediction"]
                row[f"{legacy}_confidence"] = view_payload["confidence"]
                row[f"{legacy}_top5"] = view_payload["top5"]
            prediction_results.append({
                **row
            })

        pred_file = ctx.run_dir / "prediction_results.json"
        try:
            with open(pred_file, "w", encoding="utf-8") as f:
                json.dump(prediction_results, f, indent=2)
            logger.info("Saved prediction results to %s", pred_file)
        except Exception as e:
            logger.error("Failed saving prediction results: %s", e)

        logger.info("Capturing layer statistics for the dashboard...")
        layer_stats = []
        layer_details = state.metrics.get("layer_details", {})
        
        for idx in range(len(state.v_b.blocks())):
            block_b = state.v_b.blocks()[idx]
            block_a = state.v_a.blocks()[idx] if state.v_a is not None else None
            block_e = state.v_e.blocks()[idx] if state.v_e is not None else None
            
            def count_params(block_view):
                if block_view is None:
                    return 0
                total = 0
                for w in [block_view.mha.w_q, block_view.mha.w_k, block_view.mha.w_v, block_view.mha.w_o]:
                    if w is not None:
                        total += w.numel()
                for b in [block_view.mha.b_q, block_view.mha.b_k, block_view.mha.b_v, block_view.mha.b_o]:
                    if b is not None:
                        total += b.numel()
                for w in [block_view.mlp.w_1, block_view.mlp.w_2]:
                    if w is not None:
                        total += w.numel()
                for b in [block_view.mlp.b_1, block_view.mlp.b_2]:
                    if b is not None:
                        total += b.numel()
                return total
            
            params_b = count_params(block_b)
            params_e = count_params(block_e)
            
            orig_att_rank = block_b.mha.w_q.shape[0] if block_b.mha.w_q is not None else 0
            pruned_att_rank = block_e.mha.w_q.shape[0] if block_e is not None and block_e.mha.w_q is not None else orig_att_rank
            
            orig_mlp_dim = block_b.mlp.w_1.shape[0] if block_b.mlp.w_1 is not None else 0
            pruned_mlp_dim = block_e.mlp.w_1.shape[0] if block_e is not None and block_e.mlp.w_1 is not None else orig_mlp_dim
            
            comp_ratio = params_b / params_e if params_e > 0 else 1.0
            
            details = layer_details.get(str(idx), {})
            energy_retained = details.get("attention_retained_energy", 1.0)
            recon_error = details.get("mlp_reconstruction_error", 0.0)
            
            layer_stats.append({
                "block_index": idx,
                "original_attention_rank": orig_att_rank,
                "pruned_attention_rank": pruned_att_rank,
                "original_mlp_dimension": orig_mlp_dim,
                "pruned_mlp_dimension": pruned_mlp_dim,
                "original_parameters": params_b,
                "pruned_parameters": params_e,
                "compression_ratio": comp_ratio,
                "energy_retained": energy_retained,
                "reconstruction_error": recon_error,
                "attention_heads": block_b.mha.num_heads,
            })
            
        layer_stats_file = ctx.run_dir / "layer_statistics.json"
        try:
            with open(layer_stats_file, "w", encoding="utf-8") as f:
                json.dump(layer_stats, f, indent=2)
            logger.info("Saved layer statistics to %s", layer_stats_file)
        except Exception as e:
            logger.error("Failed saving layer statistics: %s", e)

        timeline = state.metrics.get("pipeline_timeline", {})
        try:
            with open(ctx.run_dir / "runtime_statistics.json", "w", encoding="utf-8") as f:
                json.dump(timeline, f, indent=2)
            with open(ctx.run_dir / "memory_statistics.json", "w", encoding="utf-8") as f:
                json.dump(timeline, f, indent=2)
            logger.info("Saved runtime and memory statistics.")
        except Exception as e:
            logger.error("Failed saving runtime/memory statistics: %s", e)

        logger.info("Completed evaluation stage execution.")
        return state
