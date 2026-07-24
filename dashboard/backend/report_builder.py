"""Report generator for the NuWa dashboard.

Generates Markdown, HTML, and PDF reports from experiment data.
"""

from __future__ import annotations

import base64
import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from dashboard.backend.experiment_store import metric_value

logger = logging.getLogger(__name__)


def _fmt_acc(v: float | None) -> str:
    if v is None:
        return "—"
    if v <= 1.0:
        v *= 100
    return f"{v:.2f}%"


def _fmt_params(n: int | float | None) -> str:
    if n is None:
        return "—"
    n = float(n)
    if n >= 1e6:
        return f"{n/1e6:.1f}M"
    return str(int(n))


def _fmt_gflops(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v:.2f}"


def _fmt_val(v: Any, fmt: str = ".2f", suffix: str = "") -> str:
    if v is None or v == "—" or v == "":
        return "—"
    try:
        val = float(v)
        # Avoid double negative signs
        val_str = f"{val:{fmt}}"
        if val_str.startswith("-") and suffix.startswith("-"):
            suffix = suffix.lstrip("-")
        return f"{val_str}{suffix}"
    except (ValueError, TypeError):
        return str(v)


def generate_markdown_report(
    run_data: Any,  # RunData
    *,
    sections: list[str] | None = None,
    include_config: bool = True,
    include_metrics: bool = True,
    include_layers: bool = True,
    include_skp: bool = True,
    include_paper: bool = True,
    include_timeline: bool = True,
) -> str:
    """Generate a Markdown research report for a completed experiment run.

    Args:
        run_data: RunData object from experiment_store.
        sections: Optional list of section names to include.
        ... (individual section flags)

    Returns:
        Markdown string.
    """
    m = run_data.metrics
    cfg = run_data.config
    info = run_data.info

    lines = []

    # Title
    lines += [
        f"# Class Specific ViT Pruning Experiment Report: {info.experiment}",
        "",
        f"**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}  ",
        f"**Run ID:** `{info.run_id}`  ",
        f"**Timestamp:** `{info.timestamp}`  ",
        "",
        "---",
        "",
    ]

    # Configuration
    if include_config and cfg:
        lines += [
            "## Configuration",
            "",
            f"| Parameter | Value |",
            f"|-----------|-------|",
            f"| Model | `{cfg.get('model', {}).get('name', '—')}` |",
            f"| Dataset Sub-task | `{cfg.get('dataset', {}).get('sub_task', '—')}` |",
            f"| Pruning Rate | `{cfg.get('experiment', {}).get('pruning_rate', '—')}` |",
            f"| SKP Steps | `{cfg.get('skp', {}).get('steps', '—')}` |",
            f"| SKP LR Mask | `{cfg.get('skp', {}).get('lr_mask', '—')}` |",
            f"| SKP LR Beta | `{cfg.get('skp', {}).get('lr_beta', '—')}` |",
            f"| OFP Calibration Samples | `{cfg.get('ofp', {}).get('calibration_samples', '—')}` |",
            f"| OFP rho | `{cfg.get('ofp', {}).get('rho', '—')}` |",
            f"| Seed | `{cfg.get('experiment', {}).get('seed', '—')}` |",
            f"| Hardware Profile | `{cfg.get('hardware', {}).get('profile', '—')}` |",
            "",
        ]

    # Model Evaluation Results
    if include_metrics:
        v_b = m.get("v_b", {})
        v_a = m.get("v_a", {})
        v_e = m.get("v_e", {})

        lines += [
            "## Model Evaluation Results",
            "",
            "| Metric | Base (v_b) | Anchor (v_a) | Pruned (v_e) |",
            "|--------|-----------|-------------|-------------|",
            f"| Top-1 Accuracy | {_fmt_acc(v_b.get('top1_accuracy'))} | {_fmt_acc(v_a.get('top1_accuracy'))} | {_fmt_acc(v_e.get('top1_accuracy'))} |",
            f"| Top-5 Accuracy | {_fmt_acc(v_b.get('top5_accuracy'))} | {_fmt_acc(v_a.get('top5_accuracy'))} | {_fmt_acc(v_e.get('top5_accuracy'))} |",
            f"| Parameters | {_fmt_params(v_b.get('parameters'))} | {_fmt_params(v_a.get('parameters'))} | {_fmt_params(v_e.get('parameters'))} |",
            f"| GFLOPs | {_fmt_gflops(v_b.get('gflops'))} | {_fmt_gflops(v_a.get('gflops'))} | {_fmt_gflops(v_e.get('gflops'))} |",
            f"| Latency (ms) | {_fmt_val(v_b.get('latency_ms'), '.2f')} | {_fmt_val(v_a.get('latency_ms'), '.2f')} | {_fmt_val(v_e.get('latency_ms'), '.2f')} |",
            f"| Compression Ratio | {_fmt_val(v_b.get('compression_ratio', 1.0), '.3f', '×')} | {_fmt_val(v_a.get('compression_ratio'), '.3f', '×')} | {_fmt_val(v_e.get('compression_ratio'), '.3f', '×')} |",
            "",
        ]

        # Stage accuracy analysis
        saa = m.get("stage_accuracy_analysis", {})
        if saa:
            lines += [
                "### Stage Accuracy Analysis",
                "",
                f"| Stage | Top-1 Drop | GFLOPs Reduction | Param Reduction |",
                f"|-------|-----------|-----------------|----------------|",
                f"| SKP (v_b → v_a) | {_fmt_val(saa.get('drop_skp_top1_pp'), '.2f', ' pp')} | {_fmt_val(saa.get('gflops_reduction_skp_pct'), '.1f', '%')} | {_fmt_val(saa.get('param_reduction_skp_pct'), '.1f', '%')} |",
                f"| OFP (v_a → v_e) | {_fmt_val(saa.get('drop_ofp_top1_pp'), '.2f', ' pp')} | {_fmt_val(saa.get('gflops_reduction_ofp_pct'), '.1f', '%')} | {_fmt_val(saa.get('param_reduction_ofp_pct'), '.1f', '%')} |",
                f"| Total | {_fmt_val(saa.get('drop_total_top1_pp'), '.2f', ' pp')} | {_fmt_val(saa.get('gflops_reduction_total_pct'), '.1f', '%')} | {_fmt_val(saa.get('param_reduction_total_pct'), '.1f', '%')} |",
                "",
            ]

    # Pipeline Timeline
    if include_timeline:
        timeline = m.get("pipeline_timeline", {})
        if timeline:
            lines += [
                "## Pipeline Timeline",
                "",
                "| Stage | Duration | Peak Memory |",
                "|-------|---------|------------|",
            ]
            for stage, t in timeline.items():
                dur = t.get("duration", 0)
                mem = t.get("memory_mb", 0)
                lines.append(f"| {stage} | {dur:.1f}s | {mem:.0f} MB |")
            lines.append("")

    # SKP Analysis
    if include_skp and run_data.skp_beta_df is not None:
        df = run_data.skp_beta_df
        if len(df) > 0:
            last_step = df["step"].max()
            last_data = df[df["step"] == last_step]
            lines += [
                "## SKP Analysis",
                "",
                f"**Final Step:** {int(last_step)}  ",
                f"**Layers:** {len(last_data)}",
                "",
                "| Layer | Mean β | Neurons Retained | % Retained |",
                "|-------|--------|-----------------|-----------|",
            ]
            for _, row in last_data.iterrows():
                lines.append(
                    f"| {int(row['layer'])} | {row['mean_beta']:.4f} | "
                    f"{int(row['neurons_retained'])} / {int(row['total_neurons'])} | "
                    f"{row['pct_retained']:.2f}% |"
                )
            lines.append("")

    # Layer Statistics
    if include_layers and run_data.layer_stats:
        lines += [
            "## Per-Layer OFP Statistics",
            "",
            "| Block | Attn Rank (orig→pruned) | MLP Dim (orig→pruned) | Energy Retained | Recon Error | Compression |",
            "|-------|------------------------|----------------------|----------------|------------|------------|",
        ]
        for ls in run_data.layer_stats:
            lines.append(
                f"| {ls['block_index']} | "
                f"{ls.get('original_attention_rank', '—')} → {ls.get('pruned_attention_rank', '—')} | "
                f"{ls.get('original_mlp_dimension', '—')} → {ls.get('pruned_mlp_dimension', '—')} | "
                f"{ls.get('energy_retained', 0)*100:.2f}% | "
                f"{ls.get('reconstruction_error', 0):.4f} | "
                f"{ls.get('compression_ratio', 1.0):.3f}× |"
            )
        lines.append("")

    # Footer
    lines += [
        "---",
        "",
        "*Generated by Class Specific ViT Pruning Platform*",
    ]

    return "\n".join(lines)


def generate_html_report(run_data: Any, **kwargs) -> str:
    """Wrap the Markdown report in a styled self-contained HTML page."""
    md_content = generate_markdown_report(run_data, **kwargs)

    # Convert markdown table/headers to basic HTML (simple regex approach)
    import re
    html_body = md_content

    # Headers
    for level in range(4, 0, -1):
        pattern = r"^" + "#" * level + r" (.+)$"
        repl = rf"<h{level}>\1</h{level}>"
        html_body = re.sub(pattern, repl, html_body, flags=re.MULTILINE)

    # Bold
    html_body = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html_body)

    # Code inline
    html_body = re.sub(r"`([^`]+)`", r"<code>\1</code>", html_body)

    # Paragraphs
    html_body = html_body.replace("\n\n", "</p><p>")

    # Horizontal rules
    html_body = html_body.replace("---", "<hr>")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Class Specific ViT Pruning Experiment Report — {run_data.info.experiment}</title>
<style>
  body {{ font-family: 'Segoe UI', sans-serif; background: #0d1117; color: #c9d1d9; max-width: 900px; margin: 0 auto; padding: 2rem; line-height: 1.7; }}
  h1 {{ color: #58a6ff; border-bottom: 2px solid #21262d; padding-bottom: 0.5rem; }}
  h2 {{ color: #79c0ff; margin-top: 2rem; }}
  h3 {{ color: #8b949e; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1rem 0; }}
  th {{ background: #161b22; padding: 0.6rem 1rem; text-align: left; color: #8b949e; font-size: 0.85rem; text-transform: uppercase; letter-spacing: 0.05em; border-bottom: 1px solid #30363d; }}
  td {{ padding: 0.55rem 1rem; border-bottom: 1px solid #21262d; }}
  tr:hover td {{ background: rgba(88,166,255,0.04); }}
  code {{ background: #161b22; padding: 0.15rem 0.4rem; border-radius: 4px; font-family: monospace; font-size: 0.9em; color: #79c0ff; }}
  hr {{ border: none; border-top: 1px solid #21262d; margin: 2rem 0; }}
  strong {{ color: #e6edf3; }}
</style>
</head>
<body>
{html_body}
</body>
</html>"""
    return html


def generate_csv_report(run_data: Any) -> str:
    """Generate a CSV metrics report from a completed run.

    Args:
        run_data: RunData object from experiment_store.

    Returns:
        CSV string with one row per model view (v_b, v_a, v_e).
    """
    import io
    import csv

    m = run_data.metrics
    info = run_data.info

    output = io.StringIO()
    writer = csv.writer(output)

    # Header
    writer.writerow([
        "run_id", "experiment", "timestamp", "model", "pruning_ratio",
        "model_view", "top1_acc", "top5_acc", "num_params", "gflops",
        "latency_ms", "compression_ratio",
    ])

    def _row(view: str, top1, top5, params, gflops, lat, comp):
        writer.writerow([
            info.run_id, info.experiment, info.timestamp,
            info.model if hasattr(info, "model") else "",
            info.pruning_ratio if hasattr(info, "pruning_ratio") else "",
            view,
            f"{top1 * 100:.4f}" if top1 is not None and top1 <= 1.0 else (f"{top1:.4f}" if top1 is not None else ""),
            f"{top5 * 100:.4f}" if top5 is not None and top5 <= 1.0 else (f"{top5:.4f}" if top5 is not None else ""),
            params or "",
            f"{gflops:.4f}" if gflops is not None else "",
            f"{lat:.2f}" if lat is not None else "",
            f"{comp:.4f}" if comp is not None else "",
        ])

    _row("v_b",
         metric_value(m, "v_b", "top1_accuracy"), metric_value(m, "v_b", "top5_accuracy"),
         metric_value(m, "v_b", "parameters"), metric_value(m, "v_b", "gflops"),
         metric_value(m, "v_b", "latency_ms"), metric_value(m, "v_b", "compression_ratio"))
    _row("v_a",
         metric_value(m, "v_a", "top1_accuracy"), metric_value(m, "v_a", "top5_accuracy"),
         metric_value(m, "v_a", "parameters"), metric_value(m, "v_a", "gflops"),
         metric_value(m, "v_a", "latency_ms"), metric_value(m, "v_a", "compression_ratio"))
    _row("v_e",
         metric_value(m, "v_e", "top1_accuracy"), metric_value(m, "v_e", "top5_accuracy"),
         metric_value(m, "v_e", "parameters"), metric_value(m, "v_e", "gflops"),
         metric_value(m, "v_e", "latency_ms"), metric_value(m, "v_e", "compression_ratio"))

    return output.getvalue()


def generate_json_report(run_data: Any) -> str:
    """Generate a structured JSON report from a completed run.

    Args:
        run_data: RunData object from experiment_store.

    Returns:
        JSON string with full experiment metadata and metrics.
    """
    m = run_data.metrics
    info = run_data.info
    cfg = run_data.config

    report = {
        "generated_at": datetime.utcnow().isoformat() + "Z",
        "run_id": info.run_id,
        "experiment": info.experiment,
        "timestamp": info.timestamp,
        "model": info.model_name,
        "pruning_ratio": info.pruning_rate,
        "device": None,
        "runtime_seconds": None,
        "metrics": {
            "v_b": {
                "top1": metric_value(m, "v_b", "top1_accuracy"),
                "top5": metric_value(m, "v_b", "top5_accuracy"),
                "num_params": metric_value(m, "v_b", "parameters"),
                "gflops": metric_value(m, "v_b", "gflops"),
                "latency_ms": metric_value(m, "v_b", "latency_ms"),
            },
            "v_a": {
                "top1": metric_value(m, "v_a", "top1_accuracy"),
                "top5": metric_value(m, "v_a", "top5_accuracy"),
                "num_params": metric_value(m, "v_a", "parameters"),
                "gflops": metric_value(m, "v_a", "gflops"),
                "latency_ms": metric_value(m, "v_a", "latency_ms"),
            },
            "v_e": {
                "top1": metric_value(m, "v_e", "top1_accuracy"),
                "top5": metric_value(m, "v_e", "top5_accuracy"),
                "num_params": metric_value(m, "v_e", "parameters"),
                "gflops": metric_value(m, "v_e", "gflops"),
                "latency_ms": metric_value(m, "v_e", "latency_ms"),
                "compression_ratio": metric_value(m, "v_e", "compression_ratio"),
                "attention_rank": m.get("attention_rank"),
                "mlp_dim": m.get("mlp_dim"),
            },
        },
    }

    return json.dumps(report, indent=2, default=str)
