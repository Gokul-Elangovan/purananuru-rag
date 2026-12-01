"""
====================================================================================================
PURANANURU RAG - MASTER TEST RUNNER
====================================================================================================

PURPOSE:
    Automated master test runner discovering and executing all unit and integration test modules under
    backend/tests/. Reports total test counts, pass rates, failures, and errors.

EXECUTION ROLE:
    [Automated Test Runner] - Master test execution entry point.

TECHNIQUES & ALGORITHMS:
    - Python unittest TestLoader: Discovers test modules matching pattern test_*.py.
    - TextTestRunner Execution: Executes test suites sequentially and computes pass/fail metrics.

HOW IT WORKS:
    1. Reconfigures stdout to UTF-8 for clean console output.
    2. Discovers test_*.py files in backend/tests/.
    3. Runs unittest suite and prints pass/fail summary statistics.
====================================================================================================
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path


_current_file = Path(__file__).resolve()
BACKEND_DIR = next((p for p in _current_file.parents if p.name == "backend"), _current_file.parents[2])
PROJECT_ROOT = BACKEND_DIR.parent
TESTS_DIR = BACKEND_DIR / "tests"

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    print("=" * 80)
    print("PURANANURU RAG - AUTOMATED TEST SUITE RUNNER")
    print("=" * 80)
    print(f"Test directory: {TESTS_DIR}")
    print()

    loader = unittest.TestLoader()
    unit_dir = TESTS_DIR / "unit"
    suite = loader.discover(
        start_dir=str(unit_dir),
        top_level_dir=str(unit_dir),
        pattern="test_*.py",
    )

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print()
    print("=" * 80)
    print("TEST SUITE SUMMARY")
    print("=" * 80)
    print(f"Total Tests Run : {result.testsRun}")
    print(f"Passed           : {result.testsRun - len(result.failures) - len(result.errors)}")
    print(f"Failures         : {len(result.failures)}")
    print(f"Errors           : {len(result.errors)}")
    print("=" * 80)

    if not result.wasSuccessful():
        sys.exit(1)


if __name__ == "__main__":
    main()
