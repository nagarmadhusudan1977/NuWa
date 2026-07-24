"""Background process manager for launching and monitoring NuWa experiments.

Uses subprocess.Popen for non-blocking execution.
Stores process state in Streamlit session_state to survive reruns.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import streamlit as st

logger = logging.getLogger(__name__)

MAX_LOG_LINES = 1000

# Global process tracking state (thread-safe, session-agnostic)
_ACTIVE_PROCESS: subprocess.Popen | None = None
_PROCESS_LOGS: deque[str] = deque(maxlen=MAX_LOG_LINES)
_PROCESS_STATUS: str = "idle"  # "idle" | "running" | "complete" | "failed"
_PROCESS_CONFIG: str = ""
_PROCESS_START_TIME: float | None = None
_LOCK = threading.Lock()


def _clear_experiment_caches() -> None:
    """Refresh run discovery after subprocess lifecycle changes."""
    try:
        from dashboard.backend.experiment_store import discover_runs, load_run

        discover_runs.clear()
        load_run.clear()
    except Exception:
        # Cache invalidation must not hide the actual process state.
        pass


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent.parent


def launch_experiment(config_path: str | Path) -> bool:
    """Launch a NuWa experiment as a background subprocess.

    The subprocess runs `python scripts/run_experiment.py --config <path>`.

    Args:
        config_path: Path to the experiment YAML config file.

    Returns:
        True if launched successfully, False if already running.
    """
    if is_running():
        return False

    config_path = Path(config_path)
    root = _project_root()
    script = root / "scripts" / "run_experiment.py"

    if not script.exists():
        st.error(f"Experiment script not found: {script}")
        return False

    cmd = [sys.executable, str(script), "--config", str(config_path)]

    try:
        proc = subprocess.Popen(
            cmd,
            cwd=str(root),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )

        # Initialize global state under lock
        global _ACTIVE_PROCESS, _PROCESS_STATUS, _PROCESS_CONFIG, _PROCESS_START_TIME
        with _LOCK:
            _ACTIVE_PROCESS = proc
            _PROCESS_LOGS.clear()
            _PROCESS_STATUS = "running"
            _PROCESS_CONFIG = str(config_path)
            _PROCESS_START_TIME = time.time()
        _clear_experiment_caches()

        # Start background thread to read logs
        _start_log_reader(proc)

        logger.info("Launched experiment process PID=%d config=%s", proc.pid, config_path)
        return True

    except Exception as e:
        logger.error("Failed to launch experiment: %s", e)
        st.error(f"Failed to launch: {e}")
        return False


def _start_log_reader(proc: subprocess.Popen) -> None:
    """Start a daemon thread that reads stdout into log buffer."""
    def _reader():
        global _ACTIVE_PROCESS, _PROCESS_STATUS, _PROCESS_CONFIG
        for line in iter(proc.stdout.readline, ""):
            with _LOCK:
                _PROCESS_LOGS.append(line.rstrip())
        # Mark complete when process exits
        proc.wait()
        with _LOCK:
            if proc.returncode == 0:
                _PROCESS_STATUS = "complete"
            else:
                _PROCESS_STATUS = "failed"
            _ACTIVE_PROCESS = None
            _PROCESS_CONFIG = ""
        _clear_experiment_caches()

    t = threading.Thread(target=_reader, daemon=True)
    t.start()


def is_running() -> bool:
    """Return True if a NuWa experiment subprocess is currently active."""
    with _LOCK:
        if _ACTIVE_PROCESS is None:
            return False
        if _ACTIVE_PROCESS.poll() is not None:
            return False
        return True


def get_status() -> str:
    """Return current process status: 'idle' | 'running' | 'complete' | 'failed'."""
    with _LOCK:
        if _ACTIVE_PROCESS is not None and _ACTIVE_PROCESS.poll() is None:
            return "running"
        return _PROCESS_STATUS


def get_elapsed_seconds() -> float | None:
    """Return seconds elapsed since the experiment started."""
    with _LOCK:
        if _PROCESS_START_TIME is None:
            return None
        return time.time() - _PROCESS_START_TIME


def get_log_lines(tail: int = 200) -> list[str]:
    """Return recent log lines from the running process.

    Args:
        tail: Maximum number of recent lines to return.

    Returns:
        List of log line strings.
    """
    with _LOCK:
        lines = list(_PROCESS_LOGS)
    return lines[-tail:] if len(lines) > tail else lines


def kill_process() -> None:
    """Terminate the running experiment subprocess."""
    global _ACTIVE_PROCESS, _PROCESS_STATUS, _PROCESS_CONFIG
    with _LOCK:
        proc = _ACTIVE_PROCESS
    if proc is not None and proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
    with _LOCK:
        _PROCESS_STATUS = "idle"
        _ACTIVE_PROCESS = None
        _PROCESS_CONFIG = ""
    _clear_experiment_caches()
    logger.info("Experiment process terminated.")


def get_current_stage(log_lines: list[str]) -> str:
    """Parse log lines to determine the current pipeline stage.

    Args:
        log_lines: Recent log lines from the process.

    Returns:
        Current stage name: 'dataset' | 'skp' | 'head_focus' | 'ofp' | 'eval' | 'complete'.
    """
    stage_keywords = [
        ("eval", ["Stage started: eval", "Starting pipeline stage: eval", "[Validation]"]),
        ("ofp", ["Stage started: ofp", "Starting pipeline stage: ofp", "[OFP]", "OFP stage"]),
        ("head_focus", ["Stage started: head_focus", "head_focus"]),
        ("skp", ["Stage started: skp", "Starting pipeline stage: skp", "[SKP]", "mask_learner"]),
        ("dataset", ["Dataset loaded", "Filtering samples"]),
    ]

    # Search from end of log
    for line in reversed(log_lines[-100:]):
        for stage, keywords in stage_keywords:
            if any(kw.lower() in line.lower() for kw in keywords):
                return stage

    return "initializing"


def get_stage_progress(log_lines: list[str], current_stage: str) -> float:
    """Estimate progress within the current stage (0.0 to 1.0).

    Args:
        log_lines: Recent log lines.
        current_stage: Current stage name.

    Returns:
        Progress fraction 0.0–1.0.
    """
    if current_stage == "skp":
        # Look for "Step X / Y" pattern
        import re
        pattern = re.compile(r"Step\s+(\d+)\s*/\s*(\d+)")
        for line in reversed(log_lines[-50:]):
            m = pattern.search(line)
            if m:
                current, total = int(m.group(1)), int(m.group(2))
                return min(1.0, current / max(total, 1))
    return 0.5  # Default: halfway through unknown stage
