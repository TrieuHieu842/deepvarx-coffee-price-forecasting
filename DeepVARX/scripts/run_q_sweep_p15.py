"""Screen q=3..25 for DeepVARX at p=15, then confirm with the TH2 ensemble."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import pandas as pd

from modules.common_metrics import dm_test_from_losses
from modules.dl_config import get_dl_config
from scripts.run_dl_lag_comparison import build_rocv_fold_slices
from scripts.run_q_min_comparison import evaluate, run_cv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("experiments/deepvarx_q3_to_25_p15"))
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    cfg = {**get_dl_config("DeepVARX", "shared_tuned"), "l_max": 25}
    if cfg.get("fixed_epochs") is not True or cfg["epochs"] != 11:
        raise ValueError("Expected TH2 locked at 11 epochs.")
    data = pd.read_csv(cfg["dataset_path"]).sort_values("date").reset_index(drop=True)
    train = data[data.date <= cfg["train_end"]].reset_index(drop=True)
    folds = build_rocv_fold_slices(len(train), 5, 200)
    p = 15
    q_values = list(range(3, 26))
    seeds = list(cfg["seeds"])

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        detail, screen = run_cv(pool, train, folds, cfg, [(p, q) for q in q_values], seeds[:1], "Screen")
        detail.to_csv(args.out / "screen_folds.csv", index=False)
        screen.to_csv(args.out / "screen_summary.csv", index=False)
        finalists = [1, 2, *screen.q.head(4).astype(int).tolist()]
        detail, ensemble = run_cv(pool, train, folds, cfg, [(p, q) for q in finalists], seeds, "Ensemble")
        detail.to_csv(args.out / "ensemble_folds.csv", index=False)
        ensemble.to_csv(args.out / "ensemble_rocv.csv", index=False)
        winner = int(ensemble.loc[ensemble.q >= 3, "q"].iloc[0])
        manifest = {
            "scenario": "TH2 shared_tuned", "p": p, "q_grid": q_values, "l_max": cfg["l_max"],
            "cutoff": cfg["train_end"], "epochs": cfg["epochs"], "screen_seed": seeds[0],
            "ensemble_seeds": seeds, "finalists": finalists, "selected_q": winner,
            "dataset_sha256": hashlib.sha256(Path(cfg["dataset_path"]).read_bytes()).hexdigest(),
            "test_role": "Historical diagnostic after locking q from ensemble RO-CV.",
        }
        (args.out / "selection.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Selected q={winner} from q>=3. Evaluating historical Test.", flush=True)
        test = list(pool.map(evaluate, [(data, cfg["train_end"], cfg, p, q, seeds) for q in finalists]))

    assert len({row["sample_sha256"] for row in test}) == 1
    losses = {row["q"]: row.pop("daily_mse") for row in test}
    pd.DataFrame(test).sort_values("q").to_csv(args.out / "historical_test.csv", index=False)
    dm = [dm_test_from_losses(losses[q], losses[winner], str((p, q)), str((p, winner)), "MSE")
          for q in (1, 2)]
    pd.DataFrame(dm).to_csv(args.out / "historical_dm.csv", index=False)
    print(ensemble.to_string(index=False), flush=True)
    print(pd.DataFrame(test).drop(columns="sample_sha256").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
