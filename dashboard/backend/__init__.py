"""NuWa dashboard backend package."""
from .paths import project_root, runs_root, configs_root, dashboard_meta_root
from .system_info import get_system_info
from .log_parser import parse_log_lines, parse_timeline_from_log
from .paper_benchmarks import compare_with_paper, PAPER_TABLE1_DEIT_BASE, PAPER_GFLOPS

__all__ = [
    "project_root", "runs_root", "configs_root", "dashboard_meta_root",
    "get_system_info",
    "parse_log_lines", "parse_timeline_from_log",
    "compare_with_paper", "PAPER_TABLE1_DEIT_BASE", "PAPER_GFLOPS",
]
