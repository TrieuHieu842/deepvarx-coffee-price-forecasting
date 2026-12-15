"""Tune and benchmark the four deep-learning scenarios on the same split."""

import argparse
import json
import subprocess
import sys

import pandas as pd

from modules.dl_config import DL_MODELS
from modules.project_paths import BENCHMARKS_DIR, PROJECT_ROOT, TUNING_DIR


def run(module, *args):
    subprocess.run([sys.executable, "-X", "utf8", "-u", "-m", module, *map(str, args)],
                   cwd=PROJECT_ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1,
                        help="CPU processes for the shared grid search.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    worker_args = ("--workers", args.workers)
    shared_dir = TUNING_DIR / "shared_tuned"
    summary_path = shared_dir / "tuning_summary.json"
    if not summary_path.is_file():
        run("scripts.run_tuning", "--scenario", "shared_tuned", "--resume", *worker_args)
    details = json.loads(summary_path.read_text(encoding="utf-8"))["details"]
    if len(details["grid"]["hidden"]) == 3 and "hidden" in details["winner_on_grid_edge"]:
        run("scripts.run_tuning", "--scenario", "shared_tuned", "--resume", "--extend-hidden", *worker_args)

    individual_dir = TUNING_DIR / "per_model"
    if not (individual_dir / "tuning_summary.json").is_file():
        run("scripts.run_tuning", "--scenario", "per_model", "--trials", "12",
            "--top-k", "3", "--no-prune", "--resume")

    frames = []
    reference_contract = None
    reference_orders = None
    for scenario in ("shared_tuned", "default", "shared", "per_model"):
        directory = BENCHMARKS_DIR / scenario
        result = directory / "benchmark.csv"
        if not (directory / "run_manifest.json").is_file():
            if directory.exists():
                raise RuntimeError(f"An unfinished benchmark already exists at {directory}.")
            run("scripts.run_benchmark_v3", "--scenario", scenario, "--output", directory)
        manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
        contract = json.loads((directory / "data_contract.json").read_text(encoding="utf-8"))
        comparison_keys = ("sha256", "cutoff", "target_cols", "flag_cols", "mask", "folds")
        split = {key: contract[key] for key in comparison_keys}
        orders = manifest["selected_orders"]
        if manifest["dl_scenario"] != scenario:
            raise ValueError(f"Benchmark manifest does not match scenario {scenario}.")
        if reference_contract is None:
            reference_contract, reference_orders = split, orders
        elif split != reference_contract or orders != reference_orders:
            raise ValueError("Scenario benchmarks have different data splits or linear orders.")
        scores = pd.read_csv(result)
        scores.insert(0, "scenario", scenario)
        frames.append(scores)

    scores = pd.concat(frames, ignore_index=True)
    if scores["n_obs"].nunique() != 1:
        raise ValueError("Scenario benchmarks have different observed sample counts.")
    deep = scores.loc[scores["model"].isin(DL_MODELS)].copy()
    deep["rmse_rank_within_model"] = deep.groupby("model")["RMSE"].rank(method="min")
    deep["rmse_rank_within_scenario"] = deep.groupby("scenario")["RMSE"].rank(method="min")
    scores.to_csv(BENCHMARKS_DIR / "benchmark_all.csv", index=False)
    deep.to_csv(BENCHMARKS_DIR / "ranking.csv", index=False)


if __name__ == "__main__":
    main()
