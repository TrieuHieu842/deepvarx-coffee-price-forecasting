# -*- coding: utf-8 -*-
"""Chon do tre toi uu (p, q in 1..10) theo AIC, BIC va ROCV cho VAR va VARX."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.models.var_model import VAR_CONFIG
from modules.models.varx_model import VARX_CONFIG
from scripts.run_lag_selection_comparison import (
    build_rocv_folds,
    fit_var_on_fit_only,
    run_var_grid,
    run_varx_grid,
)

DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "lag_selection_comparison"


def fmt_vn(val: float, decimals: int = 2) -> str:
    return f"{val:,.{decimals}f}".replace(",", "X").replace(".", ",").replace("X", ".")


def design_cond_var(df_train: pd.DataFrame, p: int) -> float:
    _, sp = fit_var_on_fit_only(df_train, p, {**VAR_CONFIG, "l_max": max(20, p + 5)})
    y_lag = sp["Y_fit_lags_df"].to_numpy(dtype=np.float64)
    t_len = len(y_lag)
    x = np.hstack([y_lag[p - k : t_len - k] for k in range(1, p + 1)])
    return float(np.linalg.cond(np.column_stack([np.ones(len(x)), x])))


def tag_winners(df: pd.DataFrame) -> pd.Series:
    aic_best = df["AIC"].min()
    bic_best = df["BIC"].min()
    rocv_best = df["ROCV_RMSE"].min()
    tags: List[str] = []
    for r in df.itertuples():
        picks = []
        if np.isclose(r.AIC, aic_best):
            picks.append("AIC")
        if np.isclose(r.BIC, bic_best):
            picks.append("BIC")
        if np.isclose(r.ROCV_RMSE, rocv_best):
            picks.append("ROCV")
        tags.append(", ".join(picks))
    return pd.Series(tags, index=df.index)


def main() -> None:
    parser = argparse.ArgumentParser(description="Chon do tre p, q tu 1 toi 10 theo AIC, BIC, ROCV")
    parser.add_argument("--max-lag", type=int, default=10, help="Bac tre toi da cho ca p va q (mac dinh: 10)")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    max_lag = int(args.max_lag)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    df_full = pd.read_csv(VAR_CONFIG["dataset_path"])
    df_full["date"] = pd.to_datetime(df_full["date"])
    df_train = df_full[df_full["date"] <= pd.Timestamp(VAR_CONFIG["train_end"])].sort_values("date").reset_index(drop=True)

    # Can chinh cung moc bat dau cho toan bo p, q in 1..max_lag
    align_offset = max(int(VAR_CONFIG["l_max"]), max_lag + 5)
    var_cfg = {**VAR_CONFIG, "l_max": align_offset}
    varx_cfg = {**VARX_CONFIG, "l_max": align_offset}
    train_end_str = VAR_CONFIG["train_end"]

    folds = build_rocv_folds(
        df_sub=df_train,
        date_col=VAR_CONFIG["date_col"],
        l_max=align_offset,
        n_folds=int(VAR_CONFIG["rocv_n_folds"]),
        val_days=int(VAR_CONFIG["rocv_val_days"]),
    )

    # So quan sat thuc it nhat (Dak Nong) o luot 1 ROCV
    df_fold1 = df_train[df_train["date"] <= pd.Timestamp(folds[0]["fit_end"])].copy()
    _, sp_f1 = fit_var_on_fit_only(df_fold1, 1, var_cfg)
    fold1_min_obs = int(min(sp_f1["fit_weight"][1:].sum(axis=0)))

    lags = list(range(1, max_lag + 1))
    v_df, _ = run_var_grid(df_train, train_end_str, folds, lags, var_cfg)
    v_df["obs_per_param_fold1"] = fold1_min_obs / v_df["d_per_eq"]
    v_df["cond_number"] = [design_cond_var(df_train, int(p)) for p in v_df["p"]]
    v_df["selected_by"] = tag_winners(v_df)

    vx_df, _ = run_varx_grid(df_train, train_end_str, folds, lags, lags, varx_cfg)
    vx_df["obs_per_param_fold1"] = fold1_min_obs / vx_df["d_per_eq"]
    vx_df["selected_by"] = tag_winners(vx_df)

    var_cols = ["p", "d_per_eq", "total_params_incl_var", "loglik_total", "AIC", "BIC", "ROCV_RMSE", "obs_per_param_fold1", "cond_number", "is_stable", "selected_by"]
    varx_cols = ["p", "q", "d_per_eq", "total_params_incl_var", "loglik_total", "AIC", "BIC", "ROCV_RMSE", "obs_per_param_fold1", "is_stable", "selected_by"]

    v_df[var_cols].to_csv(out_dir / "bang_var_1_10.csv", index=False, encoding="utf-8-sig")
    vx_df[varx_cols].to_csv(out_dir / "bang_varx_1_10.csv", index=False, encoding="utf-8-sig")

    summary: Dict[str, Any] = {
        "max_lag": max_lag,
        "fold1_min_obs_dak_nong": fold1_min_obs,
        "VAR": {
            "AIC_best_p": int(v_df.sort_values(["AIC", "p"]).iloc[0]["p"]),
            "BIC_best_p": int(v_df.sort_values(["BIC", "p"]).iloc[0]["p"]),
            "ROCV_best_p": int(v_df.sort_values(["ROCV_RMSE", "p"]).iloc[0]["p"]),
        },
        "VARX": {
            "AIC_best_pq": [int(vx_df.sort_values(["AIC", "p", "q"]).iloc[0]["p"]), int(vx_df.sort_values(["AIC", "p", "q"]).iloc[0]["q"])],
            "BIC_best_pq": [int(vx_df.sort_values(["BIC", "p", "q"]).iloc[0]["p"]), int(vx_df.sort_values(["BIC", "p", "q"]).iloc[0]["q"])],
            "ROCV_best_pq": [int(vx_df.sort_values(["ROCV_RMSE", "p", "q"]).iloc[0]["p"]), int(vx_df.sort_values(["ROCV_RMSE", "p", "q"]).iloc[0]["q"])],
        },
    }
    (out_dir / "tom_tat_chon_do_tre.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("=== VAR (p = 1..10) ===")
    print(v_df[["p", "d_per_eq", "AIC", "BIC", "ROCV_RMSE", "obs_per_param_fold1", "cond_number", "selected_by"]].to_string(index=False))
    print("\n=== VARX (p = 1..10, q = 1..10) - Top 10 theo ROCV_RMSE ===")
    print(vx_df.sort_values("ROCV_RMSE").head(10)[["p", "q", "d_per_eq", "AIC", "BIC", "ROCV_RMSE", "obs_per_param_fold1", "selected_by"]].to_string(index=False))
    print("\n=== Ket qua toi uu tren luoi 1..10 ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
