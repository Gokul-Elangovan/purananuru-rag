"""Backward-compatibility shim redirecting to scripts/data_pipeline/dataset_processing/analyze_dataset.py."""
import runpy
from pathlib import Path

target = Path(__file__).resolve().parent / "data_pipeline/dataset_processing/analyze_dataset.py"
runpy.run_path(str(target), run_name="__main__")
