"""Experiment run discovery, loading, and caching for the NuWa dashboard.

All data is read directly from the runs/ directory written by the NuWa pipeline.
No values are hardcoded — every metric comes from real experiment artifacts.
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
import yaml

from dashboard.backend.paths import runs_root, run_metadata_path

logger = logging.getLogger(__name__)


MODEL_VIEWS = ("v_b", "v_a", "v_e")


def normalize_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    """Return metrics with canonical nested views and legacy flat aliases.

    Canonical schema:
      metrics["v_b"|"v_a"|"v_e"][metric_name]

    The flat aliases are retained for existing dashboard pages and historical
    runs, but all values are derived from the same nested source when possible.
    """
    m = dict(metrics or {})
    alias_map = {
        "top1_accuracy": ("top1",),
        "top5_accuracy": ("top5",),
        "parameters": ("params", "num_params"),
        "gflops": (),
        "latency_ms": (),
        "throughput": (),
        "peak_gpu_memory": (),
        "compression_ratio": (),
        "pruning_ratio": (),
        "model_size_mb": (),
        "num_samples": (),
    }

    for view in MODEL_VIEWS:
        nested = dict(m.get(view) or {})
        for canonical, aliases in alias_map.items():
            flat_key = f"{view}_{canonical}"
            if canonical not in nested and flat_key in m:
                nested[canonical] = m[flat_key]
            for alias in aliases:
                alias_key = f"{view}_{alias}"
                if canonical not in nested and alias_key in m:
                    nested[canonical] = m[alias_key]
        if nested:
            m[view] = nested
            for canonical, aliases in alias_map.items():
                if canonical in nested:
                    m[f"{view}_{canonical}"] = nested[canonical]
                    for alias in aliases:
                        m[f"{view}_{alias}"] = nested[canonical]
    if "compression_ratio" not in m and "v_e" in m:
        m["compression_ratio"] = m["v_e"].get("compression_ratio")
    return m


def metric_value(metrics: dict[str, Any], view: str, name: str, default: Any = None) -> Any:
    """Read a metric from the canonical nested schema with flat-key fallback."""
    nested = metrics.get(view, {}) if isinstance(metrics, dict) else {}
    if isinstance(nested, dict) and name in nested:
        return nested[name]
    return metrics.get(f"{view}_{name}", default) if isinstance(metrics, dict) else default


def normalize_prediction_sample(sample: dict[str, Any], index: int = 0) -> dict[str, Any]:
    """Normalize one prediction row to the dashboard's canonical schema."""
    label = sample.get("label", sample.get("ground_truth", sample.get("true_class_idx")))
    result: dict[str, Any] = {
        "schema_version": 1,
        "sample_index": int(sample.get("sample_index", index)),
        "image_path": sample.get("image_path", ""),
        "label": int(label) if label is not None else -1,
        "ground_truth": int(label) if label is not None else -1,
        "true_class_idx": int(label) if label is not None else -1,
        "true_label": sample.get("true_label") or sample.get("true_class_name") or str(label),
        "true_class_name": sample.get("true_class_name") or sample.get("true_label") or str(label),
    }

    legacy_prefix = {
        "v_b": "base",
        "v_a": "anchor",
        "v_e": "final",
    }

    for view, legacy in legacy_prefix.items():
        view_data = sample.get(view)
        if not isinstance(view_data, dict):
            view_data = {}
        pred = view_data.get(
            "prediction",
            view_data.get("top1", sample.get(f"{view}_top1", sample.get(f"{legacy}_prediction"))),
        )
        confidence = view_data.get(
            "confidence",
            view_data.get("top1_conf", sample.get(f"{view}_confidence", sample.get(f"{legacy}_confidence"))),
        )
        top5 = view_data.get("top5", sample.get(f"{legacy}_top5", [])) or []
        probs = view_data.get("probs", sample.get(f"{view}_probs"))
        if probs is None:
            probs = [item.get("confidence") for item in top5 if isinstance(item, dict)]
        correct = bool(pred == result["label"]) if pred is not None and result["label"] >= 0 else False
        canonical_view = {
            "prediction": int(pred) if pred is not None else None,
            "top1": int(pred) if pred is not None else None,
            "confidence": float(confidence) if confidence is not None else None,
            "top1_conf": float(confidence) if confidence is not None else None,
            "top5": top5,
            "probs": probs,
            "correct": correct,
            "top1_correct": correct,
        }
        result[view] = canonical_view
        result[f"{view}_top1"] = canonical_view["top1"]
        result[f"{view}_confidence"] = canonical_view["confidence"]
        result[f"{view}_probs"] = canonical_view["probs"]
        result[f"{legacy}_prediction"] = canonical_view["prediction"]
        result[f"{legacy}_confidence"] = canonical_view["confidence"]
        result[f"{legacy}_top5"] = canonical_view["top5"]

    return result


def normalize_prediction_results(rows: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """Normalize prediction artifact rows while preserving available information."""
    return [normalize_prediction_sample(row, i) for i, row in enumerate(rows or [])]


# ── Data classes ────────────────────────────────────────────────────────

@dataclass
class RunInfo:
    """Lightweight summary of a single experiment run."""
    run_id: str            # e.g. "deit_base_imagenet_full/20260707T125655Z"
    experiment: str        # e.g. "deit_base_imagenet_full"
    timestamp: str         # e.g. "20260707T125655Z"
    run_dir: Path
    top1: float | None = None          # v_e top1 accuracy (primary metric)
    top1_base: float | None = None     # v_b top1 accuracy
    compression: float | None = None   # compression ratio
    pruning_rate: float | None = None
    model_name: str = ""
    dataset: str = ""
    sub_task: str = ""
    status: str = "complete"
    has_skp_csv: bool = False
    has_layer_stats: bool = False
    has_prediction_results: bool = False
    
    # Metadata support
    tags: list[str] = field(default_factory=list)
    favourite: bool = False
    notes: str = ""
    archived: bool = False

    @property
    def display_name(self) -> str:
        ts = self.timestamp[:15].replace("T", " ").replace("Z", "")
        top1_s = f" · {self.top1*100:.1f}%" if self.top1 is not None else ""
        fav_s = " ★" if self.favourite else ""
        return f"{self.experiment}  ·  {ts}{top1_s}{fav_s}"


@dataclass
class RunData:
    """Full data payload for a single experiment run."""
    info: RunInfo
    config: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    layer_stats: list[dict[str, Any]] = field(default_factory=list)
    skp_beta_df: pd.DataFrame | None = None
    log_path: Path | None = None
    prediction_results: list[dict[str, Any]] | None = None
    provenance: dict[str, Any] = field(default_factory=dict)
    memory_stats: dict[str, Any] = field(default_factory=dict)
    runtime_stats: dict[str, Any] = field(default_factory=dict)


# ── Discovery ────────────────────────────────────────────────────────────

@st.cache_data(ttl=10, show_spinner=False)
def discover_runs(include_archived: bool = False) -> list[RunInfo]:
    """Scan the runs/ directory and return all discovered experiment runs.

    Returns:
        List of RunInfo objects sorted newest-first.
    """
    root = runs_root()
    if not root.exists():
        return []

    runs: list[RunInfo] = []

    for exp_dir in sorted(root.iterdir()):
        if not exp_dir.is_dir() or exp_dir.name.startswith("."):
            continue
        experiment_name = exp_dir.name

        for ts_dir in sorted(exp_dir.iterdir(), reverse=True):
            if not ts_dir.is_dir():
                continue
            timestamp = ts_dir.name

            run_id = f"{experiment_name}/{timestamp}"
            info = _build_run_info(run_id, experiment_name, timestamp, ts_dir)
            
            if info.archived and not include_archived:
                continue
                
            runs.append(info)

    # Sort newest first
    runs.sort(key=lambda r: r.timestamp, reverse=True)
    return runs


def _build_run_info(
    run_id: str, experiment: str, timestamp: str, run_dir: Path
) -> RunInfo:
    """Build a lightweight RunInfo by reading only the small metric keys."""
    info = RunInfo(
        run_id=run_id,
        experiment=experiment,
        timestamp=timestamp,
        run_dir=run_dir,
        has_skp_csv=(run_dir / "skp_beta_evolution.csv").exists(),
        has_layer_stats=(run_dir / "layer_statistics.json").exists(),
        has_prediction_results=(run_dir / "prediction_results.json").exists(),
    )

    # Load minimal metrics
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        try:
            with metrics_path.open("r", encoding="utf-8") as f:
                m = normalize_metrics(json.load(f))
            info.top1 = metric_value(m, "v_e", "top1_accuracy")
            info.top1_base = metric_value(m, "v_b", "top1_accuracy")
            info.compression = metric_value(m, "v_e", "compression_ratio")
        except Exception:
            pass

    # Load minimal config
    config_path = run_dir / "config.yaml"
    if config_path.exists():
        try:
            with config_path.open("r", encoding="utf-8") as f:
                cfg = yaml.safe_load(f) or {}
            info.model_name = cfg.get("model", {}).get("name", "")
            info.dataset = cfg.get("dataset", {}).get("name", "")
            info.sub_task = cfg.get("dataset", {}).get("sub_task", "")
            info.pruning_rate = cfg.get("experiment", {}).get("pruning_rate")
        except Exception:
            pass

    # Load metadata
    meta_path = run_metadata_path(run_id)
    if meta_path.exists():
        try:
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            info.tags = meta.get("tags", [])
            info.favourite = meta.get("favourite", False)
            info.notes = meta.get("notes", "")
            info.archived = meta.get("archived", False)
        except Exception:
            pass

    return info


# ── Metadata Write Operations ─────────────────────────────────────────────

def save_run_metadata(
    run_id: str,
    *,
    tags: list[str],
    favourite: bool,
    notes: str,
    archived: bool,
) -> None:
    """Save metadata details for a run."""
    meta_path = run_metadata_path(run_id)
    meta_path.parent.mkdir(parents=True, exist_ok=True)
    
    payload = {
        "tags": tags,
        "favourite": favourite,
        "notes": notes,
        "archived": archived,
    }
    
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        
    st.cache_data.clear()


def delete_run(run_id: str) -> bool:
    """Delete a run from disk completely."""
    root = runs_root()
    parts = run_id.split("/")
    if len(parts) != 2:
        return False
    experiment, timestamp = parts
    run_dir = root / experiment / timestamp
    
    if run_dir.exists():
        try:
            shutil.rmtree(run_dir)
            # Also clean up parent experiment directory if empty
            parent = run_dir.parent
            if parent.exists() and not list(parent.iterdir()):
                parent.rmdir()
            # Clean up metadata file
            meta_path = run_metadata_path(run_id)
            if meta_path.exists():
                meta_path.unlink()
            st.cache_data.clear()
            return True
        except Exception as e:
            logger.error("Failed to delete run %s: %s", run_id, e)
            return False
    return False


def rename_run(run_id: str, new_experiment_name: str) -> str | None:
    """Rename a run's experiment directory.

    Returns:
        The new run_id on success, or None on failure.
    """
    root = runs_root()
    parts = run_id.split("/")
    if len(parts) != 2:
        return None
    experiment, timestamp = parts
    old_dir = root / experiment / timestamp
    new_dir = root / new_experiment_name / timestamp
    
    if old_dir.exists():
        try:
            new_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(old_dir), str(new_dir))
            
            # Clean up parent experiment directory if empty
            parent = old_dir.parent
            if parent.exists() and not list(parent.iterdir()):
                parent.rmdir()
                
            new_run_id = f"{new_experiment_name}/{timestamp}"
            
            # Move metadata file
            old_meta = run_metadata_path(run_id)
            new_meta = run_metadata_path(new_run_id)
            if old_meta.exists():
                new_meta.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(old_meta), str(new_meta))
                
            st.cache_data.clear()
            return new_run_id
        except Exception as e:
            logger.error("Failed to rename run %s: %s", run_id, e)
            return None
    return None


# ── Full data loading ─────────────────────────────────────────────────────

@st.cache_data(ttl=60, show_spinner=False)
def load_run(run_id: str) -> RunData | None:
    """Load the complete data payload for a run."""
    root = runs_root()
    parts = run_id.split("/")
    if len(parts) != 2:
        return None

    experiment, timestamp = parts
    run_dir = root / experiment / timestamp
    if not run_dir.exists():
        return None

    # First build the RunInfo
    info = _build_run_info(run_id, experiment, timestamp, run_dir)

    data = RunData(info=info)

    # Config
    config_path = run_dir / "config.yaml"
    if config_path.exists():
        try:
            with config_path.open("r", encoding="utf-8") as f:
                data.config = yaml.safe_load(f) or {}
        except Exception as e:
            logger.warning("Failed to load config for %s: %s", run_id, e)

    # Metrics
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        try:
            with metrics_path.open("r", encoding="utf-8") as f:
                data.metrics = normalize_metrics(json.load(f))
        except Exception as e:
            logger.warning("Failed to load metrics for %s: %s", run_id, e)

    # Layer statistics
    layer_stats_path = run_dir / "layer_statistics.json"
    if layer_stats_path.exists():
        try:
            with layer_stats_path.open("r", encoding="utf-8") as f:
                data.layer_stats = json.load(f)
        except Exception as e:
            logger.warning("Failed to load layer_statistics for %s: %s", run_id, e)

    # SKP beta evolution CSV
    skp_csv_path = run_dir / "skp_beta_evolution.csv"
    if skp_csv_path.exists():
        try:
            data.skp_beta_df = pd.read_csv(skp_csv_path)
        except Exception as e:
            logger.warning("Failed to load SKP CSV for %s: %s", run_id, e)

    # Provenance
    prov_path = run_dir / "provenance.json"
    if prov_path.exists():
        try:
            with prov_path.open("r", encoding="utf-8") as f:
                data.provenance = json.load(f)
        except Exception:
            pass

    # Memory + runtime stats
    for fname, attr in [
        ("memory_statistics.json", "memory_stats"),
        ("runtime_statistics.json", "runtime_stats"),
    ]:
        fpath = run_dir / fname
        if fpath.exists():
            try:
                with fpath.open("r", encoding="utf-8") as f:
                    setattr(data, attr, json.load(f))
            except Exception:
                pass

    # Log path
    log_path = run_dir / "experiment.log"
    if log_path.exists():
        data.log_path = log_path

    return data


@st.cache_data(ttl=60, show_spinner=False)
def load_prediction_results(run_id: str) -> list[dict[str, Any]] | None:
    """Load prediction_results.json for a run (cached separately due to large size)."""
    root = runs_root()
    parts = run_id.split("/")
    if len(parts) != 2:
        return None
    experiment, timestamp = parts
    pred_path = root / experiment / timestamp / "prediction_results.json"
    if not pred_path.exists():
        return None
    try:
        with pred_path.open("r", encoding="utf-8") as f:
            return normalize_prediction_results(json.load(f))
    except Exception as e:
        logger.warning("Failed to load prediction_results for %s: %s", run_id, e)
        return None


# ── Aggregation helpers ────────────────────────────────────────────────────

def get_best_run(runs: list[RunInfo]) -> RunInfo | None:
    """Return the run with the highest v_e top-1 accuracy."""
    valid = [r for r in runs if r.top1 is not None]
    if not valid:
        return None
    return max(valid, key=lambda r: r.top1)  # type: ignore[return-value]


def get_summary_stats(runs: list[RunInfo]) -> dict[str, Any]:
    """Compute aggregate statistics across all runs."""
    if not runs:
        return {}

    top1_values = [r.top1 for r in runs if r.top1 is not None]
    base_top1_values = [r.top1_base for r in runs if r.top1_base is not None]
    compression_values = [r.compression for r in runs if r.compression is not None]

    return {
        "total_runs": len(runs),
        "avg_top1": sum(top1_values) / len(top1_values) if top1_values else None,
        "avg_base_top1": sum(base_top1_values) / len(base_top1_values) if base_top1_values else None,
        "avg_compression": sum(compression_values) / len(compression_values) if compression_values else None,
        "max_top1": max(top1_values) if top1_values else None,
        "min_top1": min(top1_values) if top1_values else None,
    }


def build_comparison_dataframe(run_data_list: list[RunData]) -> pd.DataFrame:
    """Build a pandas DataFrame for multi-run comparison."""
    rows = []
    for rd in run_data_list:
        m = rd.metrics
        
        # Calculate size reduction
        v_b_size = metric_value(m, "v_b", "model_size_mb")
        v_e_size = metric_value(m, "v_e", "model_size_mb")
        if v_b_size and v_e_size:
            size_reduction = (1.0 - (v_e_size / v_b_size)) * 100
        else:
            v_b_params = metric_value(m, "v_b", "parameters")
            v_e_params = metric_value(m, "v_e", "parameters")
            if v_b_params and v_e_params:
                size_reduction = (1.0 - (v_e_params / v_b_params)) * 100
            else:
                size_reduction = None

        row = {
            "Run": rd.info.experiment,
            "Timestamp": rd.info.timestamp[:15].replace("T", " "),
            "Model": rd.info.model_name,
            "Sub-task": rd.info.sub_task,
            "Pruning Rate": rd.info.pruning_rate,
            # Base
            "v_b Top-1": metric_value(m, "v_b", "top1_accuracy"),
            "v_b GFLOPs": metric_value(m, "v_b", "gflops"),
            "v_b Params": metric_value(m, "v_b", "parameters"),
            "v_b Size (MB)": v_b_size,
            # Anchor
            "v_a Top-1": metric_value(m, "v_a", "top1_accuracy"),
            "v_a GFLOPs": metric_value(m, "v_a", "gflops"),
            "v_a Size (MB)": metric_value(m, "v_a", "model_size_mb"),
            # Pruned
            "v_e Top-1": metric_value(m, "v_e", "top1_accuracy"),
            "v_e GFLOPs": metric_value(m, "v_e", "gflops"),
            "v_e Params": metric_value(m, "v_e", "parameters"),
            "v_e Size (MB)": v_e_size,
            "Compression": metric_value(m, "v_e", "compression_ratio"),
            "Size Reduction (%)": size_reduction,
            "Latency (ms)": metric_value(m, "v_e", "latency_ms"),
            "Throughput": metric_value(m, "v_e", "throughput"),
        }
        rows.append(row)
    return pd.DataFrame(rows)
