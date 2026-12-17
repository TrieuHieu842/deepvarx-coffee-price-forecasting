"""Compare q >= 2 against q = 1 using TH2 DeepVARX and chronological folds."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modules.common_metrics import compute_point_metrics_full, daily_point_losses, dm_test_from_losses
from modules.dl_config import get_dl_config
from scripts.run_dl_lag_comparison import build_rocv_fold_slices, build_tensors_for_cfg, fit_seed


P_LIST = (3, 4, 10, 15, 20)
Q_LIST = (1, 2, 3, 5, 10, 20)


def evaluate(job):
    data, cutoff, cfg, p, q, seeds = job
    torch.set_num_threads(1)
    run_cfg = {
        **cfg,
        "train_end": cutoff,
        "seq_len": max(p, q),
        "fixed_epochs": True,
        "constant_lr": True,
        "early_stop_patience": None,
        "save_best_checkpoint": False,
    }
    tensors = build_tensors_for_cfg(data, run_cfg, p_endog=p, q_exog=q)
    split = tensors["test"]
    actual, anchor, mask = (split[k] for k in ("target_level", "anchor_level", "obs_mask"))
    preds = [fit_seed(tensors, run_cfg, seed)["eval_pred"] for seed in seeds]
    pred = np.mean(preds, axis=0)
    scores = compute_point_metrics_full(actual, pred, anchor, mask)
    digest = hashlib.sha256()
    for field in (pd.to_datetime(split["target_dates"]).to_numpy("datetime64[ns]"), actual, anchor, mask):
        digest.update(np.ascontiguousarray(field).tobytes())
    return {
        "p": p, "q": q, "rmse": scores["obs_RMSE"], "mae": scores["obs_MAE"],
        "n_obs": scores["n_obs"], "sample_sha256": digest.hexdigest(),
        "daily_mse": daily_point_losses(actual, pred, mask, "mse"),
    }


def run_cv(pool, train, folds, cfg, pairs, seeds, label):
    jobs = [(train.iloc[:b], train.date.iloc[a - 1], cfg, p, q, seeds)
            for p, q in pairs for a, b in folds]
    rows = []
    for index, result in enumerate(pool.map(evaluate, jobs), 1):
        result.pop("daily_mse")
        rows.append({**result, "fold": (index - 1) % len(folds) + 1})
        if index % len(folds) == 0:
            print(f"{label}: {index // len(folds)}/{len(pairs)}", flush=True)
    detail = pd.DataFrame(rows)
    assert detail.groupby("fold").sample_sha256.nunique().eq(1).all()
    summary = detail.groupby(["p", "q"], as_index=False).agg(
        rocv_rmse=("rmse", "mean"), rocv_mae=("mae", "mean")
    ).sort_values(["rocv_rmse", "p", "q"], ignore_index=True)
    return detail, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("experiments/q_min_comparison"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)

    cfg = get_dl_config("DeepVARX", "shared_tuned")
    cfg["l_max"] = max(*P_LIST, *Q_LIST)
    if not cfg.get("fixed_epochs"):
        raise ValueError("Expected locked TH2 training configuration.")
    data = pd.read_csv(cfg["dataset_path"]).sort_values("date").reset_index(drop=True)
    train = data[data.date <= cfg["train_end"]]
    folds = build_rocv_fold_slices(len(train), 5, 200)
    pairs = [(p, q) for p in P_LIST for q in Q_LIST]
    seeds = list(cfg["seeds"])

    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        screen_detail, screen = run_cv(pool, train, folds, cfg, pairs, [seeds[0]], "Screen")
        screen_detail.to_csv(args.out / "screen_folds.csv", index=False)
        screen.to_csv(args.out / "screen_summary.csv", index=False)
        qualified = pd.concat([screen[screen.q == 1].head(2), screen[screen.q >= 2].head(3)])
        final_pairs = sorted(set(qualified[["p", "q"]].itertuples(index=False, name=None)) | {(4, 1), (4, 2)})
        detail, final = run_cv(pool, train, folds, cfg, final_pairs, seeds, "Ensemble")
        detail.to_csv(args.out / "ensemble_folds.csv", index=False)
        final.to_csv(args.out / "ensemble_rocv.csv", index=False)

        base = tuple(int(v) for v in final.loc[final.q == 1, ["p", "q"]].iloc[0])
        constrained = tuple(int(v) for v in final.loc[final.q >= 2, ["p", "q"]].iloc[0])
        meta = {
            "scenario": "TH2 shared_tuned", "p_grid": P_LIST, "q_grid": Q_LIST,
            "l_max": cfg["l_max"], "epochs": cfg["epochs"], "cutoff": cfg["train_end"],
            "screen_seed": seeds[0], "ensemble_seeds": seeds, "finalists": final_pairs,
            "selected_q1": base, "selected_q_ge_2": constrained,
            "dataset_sha256": hashlib.sha256(Path(cfg["dataset_path"]).read_bytes()).hexdigest(),
            "test_role": "Historical comparison after locking the two ROCV winners.",
        }
        (args.out / "selection.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        baseline_same_p = (constrained[0], 1)
        test_pairs = sorted({base, constrained, baseline_same_p, (4, 1), (4, 2)})
        test = list(pool.map(evaluate, [(data, cfg["train_end"], cfg, p, q, seeds) for p, q in test_pairs]))

    assert len({row["sample_sha256"] for row in test}) == 1
    losses = {(row["p"], row["q"]): row.pop("daily_mse") for row in test}
    pd.DataFrame(test).to_csv(args.out / "historical_test.csv", index=False)
    contrasts = [(base, constrained), (baseline_same_p, constrained), ((4, 1), (4, 2))]
    dm = [dm_test_from_losses(losses[a], losses[b], str(a), str(b), "MSE")
          for a, b in dict.fromkeys(contrasts)]
    pd.DataFrame(dm).to_csv(args.out / "historical_dm.csv", index=False)
    print(final.to_string(index=False), flush=True)
    print(pd.DataFrame(test).drop(columns="sample_sha256").to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
