from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common_metrics import compute_point_metrics_full
from modules.data_quality import build_quality_aware_returns, first_causal_target, read_v3_exogenous
from modules.models.var_model import VAR_CONFIG, VARModel, build_var_ols_split
from modules.models.varx_model import VARX_CONFIG, VARXModel, build_varx_ols_split

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "experiments" / "lag_selection_comparison"
VAL_BLOCK_DAYS = 200


def compute_equationwise_ic(
    model_obj: Any,
    Y_lag_or_Y: np.ndarray,
    Y_target: np.ndarray,
    sample_weight: np.ndarray,
    max_lag: int,
    X: np.ndarray | None = None,
    p: int = 1,
    q: int = 0,
) -> Dict[str, Any]:
    """Compute equation-wise Gaussian log-likelihood, AIC, and BIC for Masked OLS.

    Each of the K=4 provincial equations is fitted independently on its observed
    return rows (sample_weight[:, k] > 0). Under the assumption of independent
    Gaussian errors across equations:
      - d_k = (1 if fit_intercept else 0) + K * p + M * q
      - m_k = d_k + 1  (regression coefficients + 1 variance parameter sigma_k^2)
      - logL_k = -0.5 * n_k * (ln(2*pi) + ln(RSS_k / n_k) + 1)
      - AIC_k = -2 * logL_k + 2 * m_k
      - BIC_k = -2 * logL_k + m_k * ln(n_k)
      - Total AIC = sum_k AIC_k, Total BIC = sum_k BIC_k.
    """
    T, K = Y_target.shape
    M = 0 if (X is None or q == 0) else X.shape[1]

    parts = [Y_lag_or_Y[max_lag - k : T - k] for k in range(1, p + 1)]
    if X is not None and M > 0 and q > 0:
        parts.extend([X[max_lag - k : T - k] for k in range(1, q + 1)])
    Z = np.hstack(parts)
    y = Y_target[max_lag:]
    sw = sample_weight[max_lag:]

    preds = model_obj._predict(Z)
    d_k = (1 if model_obj.fit_intercept else 0) + K * p + M * q
    m_k = d_k + 1  # include sigma_k^2

    n_k_list: List[int] = []
    rss_list: List[float] = []
    loglik_list: List[float] = []
    aic_list: List[float] = []
    bic_list: List[float] = []
    mask_signatures: List[bytes] = []

    for k in range(K):
        pos = sw[:, k] > 0.0
        n_k = int(pos.sum())
        if n_k <= m_k:
            raise ValueError(f"Insufficient observations n_k={n_k} <= m_k={m_k} for eq {k}.")
        resid_k = y[pos, k] - preds[pos, k]
        rss_k = float(np.sum(resid_k ** 2))
        sigma2_k = max(rss_k / n_k, 1e-300)
        loglik_k = -0.5 * n_k * (math.log(2.0 * math.pi) + math.log(sigma2_k) + 1.0)
        aic_k = -2.0 * loglik_k + 2.0 * m_k
        bic_k = -2.0 * loglik_k + m_k * math.log(n_k)

        n_k_list.append(n_k)
        rss_list.append(rss_k)
        loglik_list.append(loglik_k)
        aic_list.append(aic_k)
        bic_list.append(bic_k)
        mask_signatures.append(pos.tobytes())

    return {
        "n_target_rows": int(len(y)),
        "n_obs_per_eq": n_k_list,
        "n_obs_total": int(sum(n_k_list)),
        "d_per_eq": int(d_k),
        "m_per_eq": int(m_k),
        "total_params_incl_var": int(K * m_k),
        "total_reg_params": int(K * d_k),
        "loglik_total": float(sum(loglik_list)),
        "aic_total": float(sum(aic_list)),
        "bic_total": float(sum(bic_list)),
        "mask_signatures": mask_signatures,
    }


def build_rocv_folds(
    df_sub: pd.DataFrame,
    date_col: str,
    l_max: int,
    n_folds: int,
    val_days: int,
) -> List[Dict[str, Any]]:
    """Construct expanding-window ROCV folds strictly inside df_sub."""
    dates = pd.to_datetime(df_sub[date_col]).to_numpy()
    target_idx_ref = np.arange(int(l_max) + 1, len(df_sub), dtype=int)
    tr_dates = np.sort(np.unique(dates[target_idx_ref]))
    n_tr = len(tr_dates)

    folds: List[Dict[str, Any]] = []
    for f in range(1, n_folds + 1):
        tr_end_pos = n_tr - (n_folds - f + 1) * val_days
        va_end_pos = tr_end_pos + val_days - 1
        if tr_end_pos < 200:
            continue
        folds.append(
            {
                "fold": f,
                "fit_start": str(pd.Timestamp(tr_dates[0]).date()),
                "fit_end": str(pd.Timestamp(tr_dates[tr_end_pos - 1]).date()),
                "val_start": str(pd.Timestamp(tr_dates[tr_end_pos]).date()),
                "val_end": str(pd.Timestamp(tr_dates[va_end_pos]).date()),
                "n_train_target_days": int(tr_end_pos),
                "n_val_days": int(va_end_pos - tr_end_pos + 1),
            }
        )
    return folds


def fit_var_on_fit_only(
    df_sub: pd.DataFrame,
    p: int,
    cfg: Dict[str, Any],
) -> Tuple[VARModel, Dict[str, Any]]:
    """Fit VAR(p) on all target rows of df_sub using the exact Masked OLS pipeline."""
    m = df_sub.copy()
    m[cfg["date_col"]] = pd.to_datetime(m[cfg["date_col"]])
    m = m.sort_values(cfg["date_col"]).reset_index(drop=True)
    y_lvl = m[list(cfg["endog_cols"])].to_numpy(dtype=np.float64)
    imp_raw = m[list(cfg["imputed_flag_cols"])].to_numpy()
    dates = m[cfg["date_col"]].to_numpy()
    target_idx = np.arange(max(int(cfg["l_max"]) + 1, first_causal_target(imp_raw, p)), len(m), dtype=int)
    start_row = int(target_idx[0]) - int(p)
    fit_raw_end = int(target_idx[-1])
    quality = build_quality_aware_returns(y_lvl, imp_raw, fit_end=fit_raw_end, compute_noise_var=False)
    fit_slice = slice(start_row, fit_raw_end + 1)
    y_fit_df = pd.DataFrame(
        quality["target_return"][fit_slice].astype(np.float64),
        columns=list(cfg["endog_cols"]),
        index=pd.DatetimeIndex(dates[fit_slice]),
    )
    y_fit_lags_df = pd.DataFrame(
        quality["input_return"][fit_slice].astype(np.float64),
        columns=list(cfg["endog_cols"]),
        index=pd.DatetimeIndex(dates[fit_slice]),
    )
    fit_weight = quality["return_observed"][fit_slice].astype(np.float64)
    mdl = VARModel(p=int(p), trend=str(cfg["trend"])).fit(
        y_fit_df, Y_lag_train=y_fit_lags_df, sample_weight=fit_weight
    )
    return mdl, {"Y_fit_df": y_fit_df, "Y_fit_lags_df": y_fit_lags_df, "fit_weight": fit_weight}


def fit_varx_on_fit_only(
    df_sub: pd.DataFrame,
    p: int,
    q: int,
    cfg: Dict[str, Any],
) -> Tuple[VARXModel, Dict[str, Any]]:
    """Fit VARX(p,q) on all target rows of df_sub using the exact Masked OLS pipeline."""
    m = df_sub.copy()
    m[cfg["date_col"]] = pd.to_datetime(m[cfg["date_col"]])
    m = m.sort_values(cfg["date_col"]).reset_index(drop=True)
    y_lvl = m[list(cfg["endog_cols"])].to_numpy(dtype=np.float64)
    x_raw = read_v3_exogenous(m, list(cfg["exog_cols"]))
    imp_raw = m[list(cfg["imputed_flag_cols"])].to_numpy()
    dates = m[cfg["date_col"]].to_numpy()
    max_lag = max(int(p), int(q))
    target_idx = np.arange(max(int(cfg["l_max"]) + 1, first_causal_target(imp_raw, max_lag)), len(m), dtype=int)
    start_row = int(target_idx[0]) - max_lag
    fit_raw_end = int(target_idx[-1])
    quality = build_quality_aware_returns(y_lvl, imp_raw, fit_end=fit_raw_end, compute_noise_var=False)
    fit_slice = slice(start_row, fit_raw_end + 1)
    y_fit_df = pd.DataFrame(
        quality["target_return"][fit_slice].astype(np.float64),
        columns=list(cfg["endog_cols"]),
        index=pd.DatetimeIndex(dates[fit_slice]),
    )
    y_fit_lags_df = pd.DataFrame(
        quality["input_return"][fit_slice].astype(np.float64),
        columns=list(cfg["endog_cols"]),
        index=pd.DatetimeIndex(dates[fit_slice]),
    )
    x_fit_df = pd.DataFrame(
        x_raw[fit_slice],
        columns=list(cfg["exog_cols"]),
        index=pd.DatetimeIndex(dates[fit_slice]),
    )
    fit_weight = quality["return_observed"][fit_slice].astype(np.float64)
    mdl = VARXModel(
        p=int(p),
        q=int(q),
        penalty=str(cfg["penalty"]),
        alpha=float(cfg["alpha"]),
        trend=str(cfg["trend"]),
        exog_lag_mode=str(cfg["exog_lag_mode"]),
    ).fit(
        y_fit_df, x_fit_df, Y_lag_train=y_fit_lags_df, sample_weight=fit_weight
    )
    return mdl, {"Y_fit_df": y_fit_df, "Y_fit_lags_df": y_fit_lags_df, "X_fit_df": x_fit_df, "fit_weight": fit_weight}


def fit_var_on_sub(
    df_full: pd.DataFrame,
    fit_end_date: str,
    eval_end_date: str,
    p: int,
    cfg: Dict[str, Any],
) -> Tuple[VARModel, Dict[str, Any]]:
    sp = build_var_ols_split(
        df_src=df_full,
        date_col=cfg["date_col"],
        endog_cols=list(cfg["endog_cols"]),
        imp_cols=list(cfg["imputed_flag_cols"]),
        train_end=fit_end_date,
        l_max=int(cfg["l_max"]),
        p=int(p),
        eval_start_date=fit_end_date,
        eval_end_date=eval_end_date,
    )
    mdl = VARModel(p=int(p), trend=str(cfg["trend"])).fit(
        sp["Y_fit_df"],
        Y_lag_train=sp["Y_fit_lags_df"],
        sample_weight=sp["fit_weight"],
    )
    return mdl, sp


def fit_varx_on_sub(
    df_full: pd.DataFrame,
    fit_end_date: str,
    eval_end_date: str,
    p: int,
    q: int,
    cfg: Dict[str, Any],
) -> Tuple[VARXModel, Dict[str, Any]]:
    sp = build_varx_ols_split(
        df_src=df_full,
        date_col=cfg["date_col"],
        endog_cols=list(cfg["endog_cols"]),
        exog_cols=list(cfg["exog_cols"]),
        imp_cols=list(cfg["imputed_flag_cols"]),
        train_end=fit_end_date,
        l_max=int(cfg["l_max"]),
        p=int(p),
        q=int(q),
        eval_start_date=fit_end_date,
        eval_end_date=eval_end_date,
    )
    mdl = VARXModel(
        p=int(p),
        q=int(q),
        penalty=str(cfg["penalty"]),
        alpha=float(cfg["alpha"]),
        trend=str(cfg["trend"]),
        exog_lag_mode=str(cfg["exog_lag_mode"]),
    ).fit(
        sp["Y_fit_df"],
        sp["X_fit_df"],
        Y_lag_train=sp["Y_fit_lags_df"],
        sample_weight=sp["fit_weight"],
    )
    return mdl, sp


def run_var_grid(
    df_full: pd.DataFrame,
    fit_end_date: str,
    rocv_folds: List[Dict[str, Any]],
    p_candidates: Sequence[int],
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []
    ref_sigs: List[bytes] | None = None

    for p in p_candidates:
        status = "ok"
        err_msg = ""
        try:
            # Fit on selection/train period for AIC/BIC
            mdl, sp = fit_var_on_fit_only(df_full, int(p), cfg)
            ic = compute_equationwise_ic(
                model_obj=mdl,
                Y_lag_or_Y=sp["Y_fit_lags_df"].to_numpy(dtype=np.float64),
                Y_target=sp["Y_fit_df"].to_numpy(dtype=np.float64),
                sample_weight=sp["fit_weight"],
                max_lag=int(p),
                X=None,
                p=int(p),
                q=0,
            )
            if ref_sigs is None:
                ref_sigs = ic["mask_signatures"]
            else:
                assert ic["mask_signatures"] == ref_sigs, f"Fit mask mismatch at VAR p={p}"

            # ROCV across folds
            fold_rmses, fold_maes = [], []
            for f in rocv_folds:
                f_mdl, f_sp = fit_var_on_sub(df_full, f["fit_end"], f["val_end"], int(p), cfg)
                pred_ret = f_mdl.forecast_rolling(f_sp["Y_eval_df"], f_sp["Y_fit_lags_df"]).to_numpy(dtype=np.float64)
                pred_p = f_sp["eval_anchor"] * (1.0 + pred_ret)
                pm = compute_point_metrics_full(f_sp["eval_level"], pred_p, f_sp["eval_anchor"], f_sp["eval_obs_mask"])
                fold_rmses.append(pm["obs_RMSE"])
                fold_maes.append(pm["obs_MAE"])
                fold_rows.append(
                    {
                        "model": "VAR",
                        "p": int(p),
                        "q": 0,
                        "fold": f["fold"],
                        "fit_start": f["fit_start"],
                        "fit_end": f["fit_end"],
                        "val_start": f["val_start"],
                        "val_end": f["val_end"],
                        "n_train_target_days": f["n_train_target_days"],
                        "n_val_days": f["n_val_days"],
                        "n_val_obs_cells": pm["n_obs"],
                        "val_rmse": pm["obs_RMSE"],
                        "val_mae": pm["obs_MAE"],
                    }
                )

            rows.append(
                {
                    "p": int(p),
                    "status": status,
                    "error": err_msg,
                    "n_target_rows": ic["n_target_rows"],
                    "n_obs_total": ic["n_obs_total"],
                    "n_obs_eq1": ic["n_obs_per_eq"][0],
                    "n_obs_eq2": ic["n_obs_per_eq"][1],
                    "n_obs_eq3": ic["n_obs_per_eq"][2],
                    "n_obs_eq4": ic["n_obs_per_eq"][3],
                    "d_per_eq": ic["d_per_eq"],
                    "m_per_eq": ic["m_per_eq"],
                    "total_reg_params": ic["total_reg_params"],
                    "total_params_incl_var": ic["total_params_incl_var"],
                    "loglik_total": ic["loglik_total"],
                    "AIC": ic["aic_total"],
                    "BIC": ic["bic_total"],
                    "ROCV_RMSE": float(np.mean(fold_rmses)),
                    "ROCV_MAE": float(np.mean(fold_maes)),
                    "is_stable": mdl.is_stable,
                }
            )
        except Exception as exc:
            rows.append({"p": int(p), "status": "error", "error": str(exc)})

    return pd.DataFrame(rows), pd.DataFrame(fold_rows)


def run_varx_grid(
    df_full: pd.DataFrame,
    fit_end_date: str,
    rocv_folds: List[Dict[str, Any]],
    p_candidates: Sequence[int],
    q_candidates: Sequence[int],
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    rows: List[Dict[str, Any]] = []
    fold_rows: List[Dict[str, Any]] = []
    ref_sigs: List[bytes] | None = None

    for p in p_candidates:
        for q in q_candidates:
            status = "ok"
            err_msg = ""
            try:
                mdl, sp = fit_varx_on_fit_only(df_full, int(p), int(q), cfg)
                ic = compute_equationwise_ic(
                    model_obj=mdl,
                    Y_lag_or_Y=sp["Y_fit_lags_df"].to_numpy(dtype=np.float64),
                    Y_target=sp["Y_fit_df"].to_numpy(dtype=np.float64),
                    sample_weight=sp["fit_weight"],
                    max_lag=max(int(p), int(q)),
                    X=sp["X_fit_df"].to_numpy(dtype=np.float64),
                    p=int(p),
                    q=int(q),
                )
                if ref_sigs is None:
                    ref_sigs = ic["mask_signatures"]
                else:
                    assert ic["mask_signatures"] == ref_sigs, f"Fit mask mismatch at VARX({p},{q})"

                fold_rmses, fold_maes = [], []
                for f in rocv_folds:
                    f_mdl, f_sp = fit_varx_on_sub(df_full, f["fit_end"], f["val_end"], int(p), int(q), cfg)
                    pred_ret = f_mdl.forecast_rolling(
                        f_sp["Y_eval_df"], f_sp["X_eval_df"], f_sp["Y_fit_lags_df"], f_sp["X_fit_df"]
                    ).to_numpy(dtype=np.float64)
                    pred_p = f_sp["eval_anchor"] * (1.0 + pred_ret)
                    pm = compute_point_metrics_full(f_sp["eval_level"], pred_p, f_sp["eval_anchor"], f_sp["eval_obs_mask"])
                    fold_rmses.append(pm["obs_RMSE"])
                    fold_maes.append(pm["obs_MAE"])
                    fold_rows.append(
                        {
                            "model": "VARX",
                            "p": int(p),
                            "q": int(q),
                            "fold": f["fold"],
                            "fit_start": f["fit_start"],
                            "fit_end": f["fit_end"],
                            "val_start": f["val_start"],
                            "val_end": f["val_end"],
                            "n_train_target_days": f["n_train_target_days"],
                            "n_val_days": f["n_val_days"],
                            "n_val_obs_cells": pm["n_obs"],
                            "val_rmse": pm["obs_RMSE"],
                            "val_mae": pm["obs_MAE"],
                        }
                    )

                rows.append(
                    {
                        "p": int(p),
                        "q": int(q),
                        "status": status,
                        "error": err_msg,
                        "n_target_rows": ic["n_target_rows"],
                        "n_obs_total": ic["n_obs_total"],
                        "n_obs_eq1": ic["n_obs_per_eq"][0],
                        "n_obs_eq2": ic["n_obs_per_eq"][1],
                        "n_obs_eq3": ic["n_obs_per_eq"][2],
                        "n_obs_eq4": ic["n_obs_per_eq"][3],
                        "d_per_eq": ic["d_per_eq"],
                        "m_per_eq": ic["m_per_eq"],
                        "total_reg_params": ic["total_reg_params"],
                        "total_params_incl_var": ic["total_params_incl_var"],
                        "loglik_total": ic["loglik_total"],
                        "AIC": ic["aic_total"],
                        "BIC": ic["bic_total"],
                        "ROCV_RMSE": float(np.mean(fold_rmses)),
                        "ROCV_MAE": float(np.mean(fold_maes)),
                        "is_stable": mdl.is_stable,
                    }
                )
            except Exception as exc:
                rows.append({"p": int(p), "q": int(q), "status": "error", "error": str(exc)})

    return pd.DataFrame(rows), pd.DataFrame(fold_rows)


def pick_best_var(df_cand: pd.DataFrame, metric_col: str) -> int:
    ok = df_cand[df_cand["status"] == "ok"].sort_values([metric_col, "p"]).reset_index(drop=True)
    return int(ok.iloc[0]["p"])


def pick_best_varx(df_cand: pd.DataFrame, metric_col: str) -> Tuple[int, int]:
    ok = df_cand[df_cand["status"] == "ok"].sort_values([metric_col, "p", "q"]).reset_index(drop=True)
    return int(ok.iloc[0]["p"]), int(ok.iloc[0]["q"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare AIC, BIC, and ROCV for VAR and VARX")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUTPUT_DIR))
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load dataset & verify official Train/Test boundary
    df_full = pd.read_csv(VAR_CONFIG["dataset_path"])
    df_full[VAR_CONFIG["date_col"]] = pd.to_datetime(df_full[VAR_CONFIG["date_col"]])
    df_full = df_full.sort_values(VAR_CONFIG["date_col"]).reset_index(drop=True)
    assert df_full["date"].is_unique and df_full["date"].notna().all()

    train_end_ts = pd.Timestamp(VAR_CONFIG["train_end"])
    df_train = df_full[df_full["date"] <= train_end_ts].copy().reset_index(drop=True)
    df_test = df_full[df_full["date"] > train_end_ts].copy().reset_index(drop=True)

    assert len(df_train) > VAL_BLOCK_DAYS + int(VAR_CONFIG["l_max"]) + 200
    assert df_train["date"].max() < df_test["date"].min()

    # Reserve last 200 timestamps of Train as common validation block
    df_selection = df_train.iloc[:-VAL_BLOCK_DAYS].copy().reset_index(drop=True)
    df_val = df_train.iloc[-VAL_BLOCK_DAYS:].copy().reset_index(drop=True)

    selection_end_str = str(df_selection["date"].iloc[-1].date())
    val_start_str = str(df_val["date"].iloc[0].date())
    val_end_str = str(df_val["date"].iloc[-1].date())
    train_end_str = str(train_end_ts.date())
    test_start_str = str(df_test["date"].iloc[0].date())
    test_end_str = str(df_test["date"].iloc[-1].date())

    assert selection_end_str < val_start_str <= val_end_str == train_end_str < test_start_str

    print(f"Official Train: {df_train['date'].iloc[0].date()} .. {train_end_str} ({len(df_train)} rows)")
    print(f"  Selection   : {df_selection['date'].iloc[0].date()} .. {selection_end_str} ({len(df_selection)} rows)")
    print(f"  Validation  : {val_start_str} .. {val_end_str} ({len(df_val)} rows)")
    print(f"Official Test : {test_start_str} .. {test_end_str} ({len(df_test)} rows) [UNTOUCHED]")

    # 2. Pre-validation lag selection (strictly on df_selection)
    pre_folds = build_rocv_folds(
        df_sub=df_selection,
        date_col=VAR_CONFIG["date_col"],
        l_max=int(VAR_CONFIG["l_max"]),
        n_folds=int(VAR_CONFIG["rocv_n_folds"]),
        val_days=int(VAR_CONFIG["rocv_val_days"]),
    )
    print(f"Pre-validation ROCV folds: {len(pre_folds)} folds x {VAR_CONFIG['rocv_val_days']} days")

    var_cands_pre, var_folds_pre = run_var_grid(
        df_full=df_selection,
        fit_end_date=selection_end_str,
        rocv_folds=pre_folds,
        p_candidates=VAR_CONFIG["p_candidates"],
        cfg=VAR_CONFIG,
    )
    varx_cands_pre, varx_folds_pre = run_varx_grid(
        df_full=df_selection,
        fit_end_date=selection_end_str,
        rocv_folds=pre_folds,
        p_candidates=VARX_CONFIG["p_candidates"],
        q_candidates=VARX_CONFIG["q_candidates"],
        cfg=VARX_CONFIG,
    )

    var_cands_pre.to_csv(out_dir / "var_candidates_pre_val.csv", index=False)
    varx_cands_pre.to_csv(out_dir / "varx_candidates_pre_val.csv", index=False)
    pd.concat([var_folds_pre, varx_folds_pre], ignore_index=True).to_csv(
        out_dir / "rocv_folds_pre_val.csv", index=False
    )

    # 3. Evaluate each method's proposed order on the common 200-day validation block
    methods = ["AIC", "BIC", "ROCV"]
    metric_col_map = {"AIC": "AIC", "BIC": "BIC", "ROCV": "ROCV_RMSE"}

    # Cache predictions by (model, order) so identical orders reuse the exact same forecast
    val_cache: Dict[Tuple[str, Tuple[int, ...]], Dict[str, Any]] = {}
    val_pred_frames: List[pd.DataFrame] = []
    provs = list(VAR_CONFIG["province_labels"])

    method_proposals: Dict[str, Dict[str, Any]] = {}
    for m_name in methods:
        col = metric_col_map[m_name]
        p_var = pick_best_var(var_cands_pre, col)
        p_varx, q_varx = pick_best_varx(varx_cands_pre, col)

        # VAR validation evaluation
        var_key = ("VAR", (p_var,))
        if var_key not in val_cache:
            mdl_v, sp_v = fit_var_on_sub(df_train, selection_end_str, val_end_str, p_var, VAR_CONFIG)
            assert len(sp_v["eval_dates"]) == VAL_BLOCK_DAYS
            pred_ret_v = mdl_v.forecast_rolling(sp_v["Y_eval_df"], sp_v["Y_fit_lags_df"]).to_numpy(dtype=np.float64)
            pred_p_v = sp_v["eval_anchor"] * (1.0 + pred_ret_v)
            pm_v = compute_point_metrics_full(sp_v["eval_level"], pred_p_v, sp_v["eval_anchor"], sp_v["eval_obs_mask"])
            val_cache[var_key] = {"metrics": pm_v, "split": sp_v, "pred_price": pred_p_v}

        # VARX validation evaluation
        varx_key = ("VARX", (p_varx, q_varx))
        if varx_key not in val_cache:
            mdl_x, sp_x = fit_varx_on_sub(df_train, selection_end_str, val_end_str, p_varx, q_varx, VARX_CONFIG)
            assert len(sp_x["eval_dates"]) == VAL_BLOCK_DAYS
            pred_ret_x = mdl_x.forecast_rolling(
                sp_x["Y_eval_df"], sp_x["X_eval_df"], sp_x["Y_fit_lags_df"], sp_x["X_fit_df"]
            ).to_numpy(dtype=np.float64)
            pred_p_x = sp_x["eval_anchor"] * (1.0 + pred_ret_x)
            pm_x = compute_point_metrics_full(sp_x["eval_level"], pred_p_x, sp_x["eval_anchor"], sp_x["eval_obs_mask"])
            val_cache[varx_key] = {"metrics": pm_x, "split": sp_x, "pred_price": pred_p_x}

        method_proposals[m_name] = {
            "var_p": p_var,
            "varx_p": p_varx,
            "varx_q": q_varx,
            "var_metrics": val_cache[var_key]["metrics"],
            "varx_metrics": val_cache[varx_key]["metrics"],
        }

        # Save per-timestamp, per-province predictions for this method
        for model_label, cache_key, order_str in [
            ("VAR", var_key, f"({p_var})"),
            ("VARX", varx_key, f"({p_varx},{q_varx})"),
        ]:
            sp_c = val_cache[cache_key]["split"]
            pred_c = val_cache[cache_key]["pred_price"]
            for k, pv in enumerate(provs):
                val_pred_frames.append(
                    pd.DataFrame(
                        {
                            "method": m_name,
                            "model": model_label,
                            "order": order_str,
                            "date": pd.to_datetime(sp_c["eval_dates"]).strftime("%Y-%m-%d"),
                            "province": pv,
                            "y_true": sp_c["eval_level"][:, k],
                            "y_pred": pred_c[:, k],
                            "y_prev": sp_c["eval_anchor"][:, k],
                            "is_observed": sp_c["eval_obs_mask"][:, k].astype(bool),
                        }
                    )
                )

    val_preds_df = pd.concat(val_pred_frames, ignore_index=True)
    val_preds_df.to_csv(out_dir / "validation_predictions.csv", index=False)

    # 4. Build main comparison table & apply common-method selection rule
    best_var_rmse = min(method_proposals[m]["var_metrics"]["obs_RMSE"] for m in methods)
    best_varx_rmse = min(method_proposals[m]["varx_metrics"]["obs_RMSE"] for m in methods)

    comp_rows: List[Dict[str, Any]] = []
    for m_name in methods:
        pr = method_proposals[m_name]
        v_rmse = pr["var_metrics"]["obs_RMSE"]
        x_rmse = pr["varx_metrics"]["obs_RMSE"]
        rel_v = (v_rmse - best_var_rmse) / best_var_rmse * 100.0
        rel_x = (x_rmse - best_varx_rmse) / best_varx_rmse * 100.0
        mean_rel = 0.5 * (rel_v + rel_x)
        comp_rows.append(
            {
                "method": m_name,
                "var_p": pr["var_p"],
                "var_val_rmse": v_rmse,
                "var_val_mae": pr["var_metrics"]["obs_MAE"],
                "var_n_obs": pr["var_metrics"]["n_obs"],
                "varx_pq": f"({pr['varx_p']},{pr['varx_q']})",
                "varx_p": pr["varx_p"],
                "varx_q": pr["varx_q"],
                "varx_val_rmse": x_rmse,
                "varx_val_mae": pr["varx_metrics"]["obs_MAE"],
                "varx_n_obs": pr["varx_metrics"]["n_obs"],
                "var_rel_diff_pct": rel_v,
                "varx_rel_diff_pct": rel_x,
                "mean_rel_rmse_diff_pct": mean_rel,
            }
        )

    comp_df = pd.DataFrame(comp_rows)

    # Determine winner with tie-breaking prioritizing ROCV
    min_mean_rel = float(comp_df["mean_rel_rmse_diff_pct"].min())
    tied_methods = comp_df[np.isclose(comp_df["mean_rel_rmse_diff_pct"], min_mean_rel, rtol=0.0, atol=1e-12)][
        "method"
    ].tolist()
    if len(tied_methods) == 1:
        chosen_method = tied_methods[0]
        tie_break_applied = False
    else:
        tie_break_applied = True
        chosen_method = "ROCV" if "ROCV" in tied_methods else tied_methods[0]

    comp_df["is_tied_best"] = comp_df["method"].isin(tied_methods)
    comp_df["is_chosen"] = comp_df["method"] == chosen_method
    comp_df.to_csv(out_dir / "comparison_summary.csv", index=False)

    # 5. Re-apply chosen common method on FULL Train (<= 2022-09-06)
    full_folds = build_rocv_folds(
        df_sub=df_train,
        date_col=VAR_CONFIG["date_col"],
        l_max=int(VAR_CONFIG["l_max"]),
        n_folds=int(VAR_CONFIG["rocv_n_folds"]),
        val_days=int(VAR_CONFIG["rocv_val_days"]),
    )
    var_cands_full, var_folds_full = run_var_grid(
        df_full=df_train,
        fit_end_date=train_end_str,
        rocv_folds=full_folds,
        p_candidates=VAR_CONFIG["p_candidates"],
        cfg=VAR_CONFIG,
    )
    varx_cands_full, varx_folds_full = run_varx_grid(
        df_full=df_train,
        fit_end_date=train_end_str,
        rocv_folds=full_folds,
        p_candidates=VARX_CONFIG["p_candidates"],
        q_candidates=VARX_CONFIG["q_candidates"],
        cfg=VARX_CONFIG,
    )

    var_cands_full.to_csv(out_dir / "var_candidates_full_train.csv", index=False)
    varx_cands_full.to_csv(out_dir / "varx_candidates_full_train.csv", index=False)
    pd.concat([var_folds_full, varx_folds_full], ignore_index=True).to_csv(
        out_dir / "rocv_folds_full_train.csv", index=False
    )

    chosen_col = metric_col_map[chosen_method]
    final_var_p = pick_best_var(var_cands_full, chosen_col)
    final_varx_p, final_varx_q = pick_best_varx(varx_cands_full, chosen_col)

    # 6. Verification checks
    # 6a. All 3 methods evaluated on exact same observations
    ref_df = None
    check_cols = ["date", "province", "y_true", "y_prev", "is_observed"]
    for m_name in methods:
        for mdl_name in ["VAR", "VARX"]:
            sub = (
                val_preds_df[(val_preds_df["method"] == m_name) & (val_preds_df["model"] == mdl_name)]
                .sort_values(["date", "province"])
                .reset_index(drop=True)[check_cols]
            )
            if ref_df is None:
                ref_df = sub
            else:
                pd.testing.assert_frame_equal(ref_df, sub, check_exact=False)

    # 6b. Recompute RMSE and MAE from saved validation_predictions.csv
    for row in comp_df.itertuples():
        for mdl_name, rmse_col, mae_col, n_col in [
            ("VAR", "var_val_rmse", "var_val_mae", "var_n_obs"),
            ("VARX", "varx_val_rmse", "varx_val_mae", "varx_n_obs"),
        ]:
            sub = val_preds_df[(val_preds_df["method"] == row.method) & (val_preds_df["model"] == mdl_name)]
            obs = sub[sub["is_observed"].astype(bool)]
            re_rmse = float(np.sqrt(np.mean((obs["y_true"] - obs["y_pred"]) ** 2)))
            re_mae = float(np.mean(np.abs(obs["y_true"] - obs["y_pred"])))
            assert len(obs) == getattr(row, n_col)
            assert math.isclose(re_rmse, getattr(row, rmse_col), rel_tol=0.0, abs_tol=1e-9)
            assert math.isclose(re_mae, getattr(row, mae_col), rel_tol=0.0, abs_tol=1e-9)

    locked = {
        "chosen_common_method": chosen_method,
        "tied_methods_on_validation": tied_methods,
        "tie_break_applied": tie_break_applied,
        "tie_break_rule": "If multiple methods tie on mean relative RMSE difference (or select identical configurations), prioritize ROCV because its criterion directly measures out-of-sample 1-step-ahead price RMSE.",
        "validation_orders": {
            m: {
                "VAR_p": method_proposals[m]["var_p"],
                "VARX_p": method_proposals[m]["varx_p"],
                "VARX_q": method_proposals[m]["varx_q"],
            }
            for m in methods
        },
        "final_full_train_orders": {
            "VAR_p": final_var_p,
            "VARX_p": final_varx_p,
            "VARX_q": final_varx_q,
        },
        "data_splits": {
            "dataset_path": str(VAR_CONFIG["dataset_path"]),
            "official_train_start": str(df_train["date"].iloc[0].date()),
            "official_train_end": train_end_str,
            "official_train_rows": int(len(df_train)),
            "selection_start": str(df_selection["date"].iloc[0].date()),
            "selection_end": selection_end_str,
            "selection_rows": int(len(df_selection)),
            "validation_start": val_start_str,
            "validation_end": val_end_str,
            "validation_rows": int(len(df_val)),
            "official_test_start": test_start_str,
            "official_test_end": test_end_str,
            "official_test_rows": int(len(df_test)),
            "l_max": int(VAR_CONFIG["l_max"]),
        },
        "ic_formula_assumptions": {
            "likelihood": "Sum of K=4 independent Gaussian equation log-likelihoods under Masked OLS",
            "d_per_eq": "intercept (1) + K*p (+ M*q for VARX)",
            "m_per_eq": "d_per_eq + 1 (including equation error variance sigma_k^2)",
            "n_k": "Number of observed return rows (both t and t-1 non-imputed) for equation k, held identical across all candidates",
        },
        "rocv_folds_pre_val": pre_folds,
        "rocv_folds_full_train": full_folds,
    }
    (out_dir / "locked_lag_selection.json").write_text(
        json.dumps(locked, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    print("\n=== Comparison Summary (Common 200-day Validation Block) ===")
    print(
        comp_df[
            [
                "method",
                "var_p",
                "var_val_rmse",
                "varx_pq",
                "varx_val_rmse",
                "mean_rel_rmse_diff_pct",
                "is_chosen",
            ]
        ].to_string(index=False)
    )
    print(f"\nChosen common method: {chosen_method} (tie_break_applied={tie_break_applied})")
    print(f"Final full-Train orders -> VAR(p={final_var_p}), VARX(p={final_varx_p}, q={final_varx_q})")
    print(f"All outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
