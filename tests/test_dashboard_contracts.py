"""Regression tests for dashboard artifact contracts."""

from __future__ import annotations

from dashboard.backend.experiment_store import (
    metric_value,
    normalize_metrics,
    normalize_prediction_results,
)


def test_normalize_metrics_provides_nested_and_flat_aliases() -> None:
    metrics = normalize_metrics(
        {
            "v_b_top1_accuracy": 0.8,
            "v_b_parameters": 100,
            "v_e": {"top1_accuracy": 0.75, "parameters": 50, "compression_ratio": 2.0},
        }
    )

    assert metrics["v_b"]["top1_accuracy"] == 0.8
    assert metrics["v_b_top1"] == 0.8
    assert metrics["v_b_params"] == 100
    assert metrics["v_e_top1_accuracy"] == 0.75
    assert metrics["compression_ratio"] == 2.0
    assert metric_value(metrics, "v_e", "parameters") == 50


def test_normalize_prediction_results_supports_legacy_and_canonical_keys() -> None:
    rows = normalize_prediction_results(
        [
            {
                "image_path": "sample.jpg",
                "ground_truth": 7,
                "base_prediction": 7,
                "base_confidence": 0.9,
                "base_top5": [{"class_index": 7, "confidence": 0.9}],
                "final_prediction": 9,
                "final_confidence": 0.6,
                "final_top5": [{"class_index": 9, "confidence": 0.6}],
            }
        ]
    )

    sample = rows[0]
    assert sample["label"] == 7
    assert sample["v_b"]["top1"] == 7
    assert sample["v_b"]["correct"] is True
    assert sample["v_e"]["top1"] == 9
    assert sample["v_e"]["correct"] is False
    assert sample["v_b_top1"] == 7
    assert sample["v_e_probs"] == [0.6]


def test_build_comparison_dataframe_size_reduction() -> None:
    from dashboard.backend.experiment_store import RunInfo, RunData, build_comparison_dataframe, normalize_metrics
    from pathlib import Path
    
    info = RunInfo(
        run_id="exp1/ts1",
        experiment="exp1",
        timestamp="20260709T192915Z",
        run_dir=Path("."),
        model_name="deit_base_patch16_224",
        sub_task="T1-10",
        pruning_rate=0.40,
    )
    
    metrics = {
        "v_b": {
            "top1_accuracy": 0.85,
            "parameters": 80000000,
            "model_size_mb": 300.0,
            "gflops": 17.5,
        },
        "v_e": {
            "top1_accuracy": 0.83,
            "parameters": 48000000,
            "model_size_mb": 180.0,
            "gflops": 10.5,
            "compression_ratio": 1.67,
        }
    }
    metrics = normalize_metrics(metrics)
    
    rd = RunData(info=info, metrics=metrics)
    df = build_comparison_dataframe([rd])
    
    assert "v_b Size (MB)" in df.columns
    assert "v_e Size (MB)" in df.columns
    assert "Size Reduction (%)" in df.columns
    
    assert df.loc[0, "v_b Size (MB)"] == 300.0
    assert df.loc[0, "v_e Size (MB)"] == 180.0
    assert df.loc[0, "Size Reduction (%)"] == 40.0


def test_build_comparison_dataframe_param_fallback() -> None:
    from dashboard.backend.experiment_store import RunInfo, RunData, build_comparison_dataframe, normalize_metrics
    from pathlib import Path
    
    info = RunInfo(
        run_id="exp1/ts1",
        experiment="exp1",
        timestamp="20260709T192915Z",
        run_dir=Path("."),
        model_name="deit_base_patch16_224",
        sub_task="T1-10",
        pruning_rate=0.40,
    )
    
    metrics = {
        "v_b": {
            "top1_accuracy": 0.85,
            "parameters": 80000000,
            "gflops": 17.5,
        },
        "v_e": {
            "top1_accuracy": 0.83,
            "parameters": 48000000,
            "gflops": 10.5,
            "compression_ratio": 1.67,
        }
    }
    metrics = normalize_metrics(metrics)
    
    rd = RunData(info=info, metrics=metrics)
    df = build_comparison_dataframe([rd])
    
    assert df.loc[0, "v_b Size (MB)"] is None
    assert df.loc[0, "v_e Size (MB)"] is None
    assert df.loc[0, "Size Reduction (%)"] == 40.0

