"""Backward-compatibility shim redirecting to scripts/reporting/print_report.py."""
import runpy
from pathlib import Path

target = Path(__file__).resolve().parent / "reporting/print_report.py"
runpy.run_path(str(target), run_name="__main__")
