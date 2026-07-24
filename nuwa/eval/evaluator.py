"""Class-specific accuracy evaluation (Phase 2).

Responsibility: compute top-1 accuracy on sub-task test split D_S.
Separate from algorithm modules and visualization.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import time

import torch
from torch.utils.data import DataLoader

from nuwa.core.interfaces import VitAdapter


@dataclass(frozen=True)
class EvalResult:
    """Dataclass holding evaluation accuracy and complexity metrics."""

    top1_accuracy: float
    gflops: float
    num_samples: int
    top5_accuracy: float = 0.0
    num_params: int = 0
    model_size_mb: float = 0.0
    latency_ms: float = 0.0
    throughput: float = 0.0
    peak_gpu_mem: float = 0.0
    compression_ratio: float = 1.0
    pruning_ratio: float = 0.0


class Evaluator:
    """Evaluates Vision Transformer models on validation splits."""

    def __init__(self, adapter: VitAdapter, config: Any = None) -> None:
        """Initialize the evaluator.

        Args:
            adapter: Model adapter wrapping the Backbone.
            config: Optional configuration dictionary or DatasetConfig.
        """
        self.adapter = adapter
        self.config = config

    def evaluate(self, dataloader: DataLoader) -> EvalResult:
        """Evaluate top-1/top-5 accuracy, latency, throughput and memory on the validation loader.

        Accuracy calculation compares predictions directly against original
        ImageNet label indices (no index remapping).

        Args:
            dataloader: DataLoader supplying validation images and original labels.

        Returns:
            EvalResult: Computed metrics.
        """
        model = self.adapter.model
        model.eval()

        device = next(model.parameters()).device

        correct = 0
        correct_5 = 0
        total = 0
        total_inference_time = 0.0

        # Reset peak memory stats if on CUDA
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            # Run warmup forward pass
            try:
                for x, y in dataloader:
                    x = x.to(device)
                    _ = model(x)
                    break
            except Exception:
                pass

        # Resolve target class IDs for masking if a sub-task is configured
        sub_task = None
        if self.config is not None:
            sub_task_name = getattr(self.config, "sub_task", "full-1000")
            sub_task_file = getattr(self.config, "sub_task_file", None)
            if sub_task_name != "full-1000":
                from nuwa.data.sub_task import load_sub_task
                try:
                    sub_task = load_sub_task(sub_task_name, root=sub_task_file)
                except Exception:
                    pass

        from tqdm import tqdm
        pbar = tqdm(dataloader, desc="[Validation]")
        with torch.no_grad():
            for x, y in pbar:
                x = x.to(device)
                y = y.to(device)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0 = time.perf_counter()

                # Forward pass
                outputs = model(x)
                if sub_task is not None:
                    # Mask non-target class logits
                    mask = torch.ones_like(outputs) * -1e9
                    for cid in sub_task.class_ids:
                        if cid < outputs.shape[-1]:
                            mask[..., cid] = 0.0
                    outputs = outputs + mask

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t1 = time.perf_counter()
                total_inference_time += (t1 - t0)

                # Top-1 accuracy
                preds = outputs.argmax(dim=-1)
                correct += (preds == y).sum().item()

                # Top-5 accuracy
                k = min(5, outputs.size(-1))
                if sub_task is not None:
                    k = min(k, len(sub_task.class_ids))
                _, top5 = outputs.topk(k, dim=-1)
                correct_5 += top5.eq(y.view(-1, 1).expand_as(top5)).any(dim=-1).sum().item()

                total += y.size(0)
                pbar.set_description(f"[Validation] {total} / {len(dataloader.dataset)} images")

        if total == 0:
            raise ValueError("Evaluation dataset is empty.")

        top1_accuracy = correct / total
        top5_accuracy = correct_5 / total
        gflops = self.adapter.gflops()

        # Compute parameter count and model size in MB
        num_params = sum(p.numel() for p in model.parameters())
        model_size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / (1024 * 1024)
        model_size_mb += sum(b.numel() * b.element_size() for b in model.buffers()) / (1024 * 1024)

        # Average latency per image in ms
        latency_ms = (total_inference_time * 1000) / total
        # Throughput in images/sec
        throughput = total / total_inference_time if total_inference_time > 0 else 0.0

        # Peak GPU memory in MB
        if device.type == "cuda":
            peak_gpu_mem = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
        else:
            peak_gpu_mem = 0.0

        return EvalResult(
            top1_accuracy=top1_accuracy,
            top5_accuracy=top5_accuracy,
            gflops=gflops,
            num_params=num_params,
            model_size_mb=model_size_mb,
            latency_ms=latency_ms,
            throughput=throughput,
            peak_gpu_mem=peak_gpu_mem,
            num_samples=total,
        )
