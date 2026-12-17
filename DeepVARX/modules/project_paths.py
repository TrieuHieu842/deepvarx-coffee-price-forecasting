"""Locations shared by the application and project scripts."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS_DIR = PROJECT_ROOT / "experiments" / "benchmarks"
BENCHMARKS_PQ_DIR = PROJECT_ROOT / "experiments" / "th123_pq_benchmark" / "runs"
TUNING_DIR = PROJECT_ROOT / "experiments" / "tuning"
REPORT_FIGURES_DIR = PROJECT_ROOT / "docs" / "figures"
REPORT_TABLES_DIR = PROJECT_ROOT / "docs" / "tables"
