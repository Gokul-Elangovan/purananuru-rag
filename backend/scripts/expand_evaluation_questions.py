"""Backward-compatibility shim redirecting to scripts/evaluation/dataset_builders/expand_evaluation_questions.py."""
import runpy
from pathlib import Path

target = Path(__file__).resolve().parent / "evaluation/dataset_builders/expand_evaluation_questions.py"
runpy.run_path(str(target), run_name="__main__")
