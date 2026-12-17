# -*- coding: utf-8 -*-
"""Post-hoc (p, q) sensitivity grid with step=5 (trading weeks: 1, 5, 10, 15, 20, 25) on DeepVARX."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common_metrics import compute_point_metrics_full, evaluate_mixture_probabilistic
from modules.dl_config import get_dl_config
from modules.models.deepvar_model import fit_eval_faithful_seed
from scripts.run_dl_lag_comparison import build_tensors_for_cfg

DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "step5_pq_grid"
P_LIST = [1, 5, 10, 15, 20, 25]
Q_LIST = [1, 5, 10, 15, 20, 25]


def _worker_test_eval(args_tuple: Tuple[pd.DataFrame, Dict[str, Any], int, int]) -> Dict[str, Any]:
    data, base_cfg, p_val, q_val = args_tuple
    torch.set_num_threads(1)
    run_cfg = {
        **base_cfg,
        "seq_len": max(int(p_val), int(q_val)),
        "epochs": int(base_cfg["epochs"]),
        "constant_lr": True,
        "fixed_epochs": True,
        "early_stop_patience": None,
        "save_best_checkpoint": False,
    }
    ts = build_tensors_for_cfg(data, run_cfg, p_endog=int(p_val), q_exog=int(q_val))
    actual, anchor, mask = ts["test"]["target_level"], ts["test"]["anchor_level"], ts["test"]["obs_mask"]
    preds, covs = [], []
    for seed in run_cfg["seeds"]:
        r = fit_eval_faithful_seed(ts, run_cfg, int(seed), ckpt_path=None, use_imp_noise=False)
        preds.append(r["eval_pred"])
        covs.append(r["eval_cov"])
    ens_pred = np.mean(preds, axis=0)
    pm = compute_point_metrics_full(actual, ens_pred, anchor, mask)
    pb = evaluate_mixture_probabilistic(actual, np.stack(preds), np.stack(covs), mask)
    return {
        "p": int(p_val),
        "q": int(q_val),
        "test_RMSE": float(pm["obs_RMSE"]),
        "test_MAE": float(pm["obs_MAE"]),
        "test_EnergyScore_4D": float(pb["energy_score"]),
        "test_JointNLL_4D": float(pb["joint_nll_full_days"]),
        "test_Coverage90_pct": float(pb["coverage_90_pct"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Post-hoc 6x6 (p, q) grid with step=5 on DeepVARX (5-seed Test ensemble)")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    l_max = max(max(P_LIST), max(Q_LIST))
    base_cfg = {
        **get_dl_config("DeepVARX", "default"),
        "l_max": int(l_max),
        "epochs": int(args.epochs),
    }
    data = pd.read_csv(base_cfg["dataset_path"]).sort_values("date").reset_index(drop=True)
    pairs = [(p, q) for p in P_LIST for q in Q_LIST]

    print(f"=== Running {len(pairs)} (p, q) pairs (step=5: {P_LIST}) on DeepVARX (epochs={args.epochs}, 5-seed Test) ===", flush=True)
    rows: List[Dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_worker_test_eval, (data, base_cfg, p, q)) for p, q in pairs]
        for i, fut in enumerate(as_completed(futs), 1):
            rows.append(fut.result())
            if i % 6 == 0 or i == len(futs):
                print(f"  [Step5-Grid] completed {i}/{len(futs)} pairs", flush=True)

    df = pd.DataFrame(rows).sort_values(["p", "q"]).reset_index(drop=True)
    df.to_csv(out_dir / "step5_36pairs_test.csv", index=False)

    piv_rmse = df.pivot(index="p", columns="q", values="test_RMSE")
    piv_rmse.to_csv(out_dir / "step5_matrix_test_rmse.csv")

    piv_mae = df.pivot(index="p", columns="q", values="test_MAE")
    piv_mae.to_csv(out_dir / "step5_matrix_test_mae.csv")

    meta = {
        "model": "DeepVARX",
        "p_list": P_LIST,
        "q_list": Q_LIST,
        "l_max": l_max,
        "epochs": int(args.epochs),
        "seeds": base_cfg["seeds"],
        "best_pair": df.sort_values("test_RMSE").iloc[0][["p", "q", "test_RMSE", "test_MAE"]].to_dict(),
    }
    (out_dir / "step5_summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\n=== Test RMSE Matrix (rows=p, cols=q) ===")
    print(piv_rmse.round(2).to_string())


if __name__ == "__main__":
    main()
