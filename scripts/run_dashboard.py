#!/usr/bin/env python3
"""Launch the NuWa Research Platform (Streamlit dashboard).

Usage:
    python scripts/run_dashboard.py [--port PORT] [--browser]
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_APP = PROJECT_ROOT / "dashboard" / "app.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Launch the NuWa Research Platform (Streamlit).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8501,
        help="Streamlit server port (default: 8501).",
    )
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="Do not automatically open the browser.",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="Host to bind to (default: localhost).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if not DASHBOARD_APP.exists():
        print(f"ERROR: Dashboard app not found at {DASHBOARD_APP}", file=sys.stderr)
        return 1

    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(DASHBOARD_APP),
        "--server.port", str(args.port),
        "--server.address", args.host,
        "--server.headless", "true" if args.no_browser else "false",
        "--theme.base", "dark",
        "--theme.primaryColor", "#58a6ff",
        "--theme.backgroundColor", "#0d1117",
        "--theme.secondaryBackgroundColor", "#161b22",
        "--theme.textColor", "#e6edf3",
        "--theme.font", "sans serif",
    ]

    print("[NuWa Research Platform]")
    print(f"   URL: http://{args.host}:{args.port}")
    print(f"   App: {DASHBOARD_APP}")
    print("   Press Ctrl+C to stop.\n")

    try:
        proc = subprocess.run(cmd, cwd=str(PROJECT_ROOT))
        return proc.returncode
    except KeyboardInterrupt:
        print("\n[Dashboard stopped.]")
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
