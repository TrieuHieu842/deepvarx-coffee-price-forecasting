# -*- coding: utf-8 -*-
"""Standalone VAR (Causal Masked OLS on Simple Return) model, data split, RO-CV, and CLI."""
from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common_metrics import compute_point_metrics_full, compute_province_metrics, compute_yearly_breakdown
from modules.data_quality import build_quality_aware_returns, first_causal_target

VAR_CONFIG: Dict[str, Any] = {
    "model_name": "VAR",
    "config_id": "VAR_CausalMasked",
    "dataset_path": str(PROJECT_ROOT / "data" / "data_daily_clean_v3.csv"),
    "output_dir": str(PROJECT_ROOT / "outputs" / "VAR"),
    "date_col": "date",
    "train_end": "2022-09-06",
    "val_frac": 0.15,
    "l_max": 20,
    "endog_cols": [
        "price_dak_lak",
        "price_lam_dồng",
        "price_gia_lai",
        "price_dak_nong",
    ],
    "imputed_flag_cols": [
        "is_imputed_dak_lak",
        "is_imputed_lam_dồng",
        "is_imputed_gia_lai",
        "is_imputed_dak_nong",
    ],
    "province_labels": [
        "Đắk Lắk",
        "Lâm Đồng",
        "Gia Lai",
        "Đắk Nông",
    ],
    "representation": "simple_return",
    "auto_select_order": True,
    "p_candidates": [1, 2, 3, 4, 5],
    "rocv_n_folds": 5,
    "rocv_val_days": 200,
    "p": 1,
    "trend": "c",
}


class VARModel:
    """Linear VAR(p): r_t = c + sum_{i=1..p} A_i r_{t-i} + eps_t."""

    def __init__(self, p: int = 1, trend: str = "c") -> None:
        self.p = int(p)
        if self.p < 1:
            raise ValueError(f"p must be >= 1, got {self.p}.")
        self.trend = str(trend).lower()
        self.fit_intercept = self.trend not in ("nc", "n", "none")
        self.reg: Optional[LinearRegression] = None
        self.regs: Optional[List[LinearRegression]] = None
        self.is_fitted = False
        self.K = 0
        self.endog_names: List[str] = []
        self.coef_matrix: Optional[np.ndarray] = None
        self.intercept_: Optional[np.ndarray] = None
        self.feature_names: List[str] = []

    def _build_lags(self, Y_lag: np.ndarray, Y_tgt: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        T = len(Y_lag)
        X = np.hstack([Y_lag[self.p - k : T - k] for k in range(1, self.p + 1)])
        target = Y_tgt[self.p :]
        return X, target

    def fit(
        self,
        train_df: Union[pd.DataFrame, pd.Series, np.ndarray],
        Y_lag_train: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "VARModel":
        if isinstance(train_df, pd.Series):
            df = train_df.to_frame()
            self.endog_names = list(df.columns)
            Y = df.values.astype(np.float64)
        elif isinstance(train_df, pd.DataFrame):
            self.endog_names = list(train_df.columns)
            Y = train_df.values.astype(np.float64)
        else:
            Y = np.asarray(train_df, dtype=np.float64)
            if Y.ndim == 1:
                Y = Y.reshape(-1, 1)
            self.endog_names = [f"Y{i+1}" for i in range(Y.shape[1])]

        self.K = Y.shape[1]
        if Y_lag_train is None:
            Y_lag = Y
        elif isinstance(Y_lag_train, pd.DataFrame):
            Y_lag = Y_lag_train.values.astype(np.float64)
        else:
            Y_lag = np.asarray(Y_lag_train, dtype=np.float64)
            if Y_lag.ndim == 1:
                Y_lag = Y_lag.reshape(-1, 1)
        if len(Y_lag) != len(Y):
            raise ValueError("Y_lag_train must have the same number of rows as train_df.")

        X_tr, y_tr = self._build_lags(Y_lag, Y)

        sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        if sw is not None:
            if sw.shape == (len(Y), self.K):
                sw = sw[self.p :]
            if sw.shape != y_tr.shape:
                raise ValueError(f"sample_weight must have shape {y_tr.shape} or {(len(Y), self.K)}")
            if np.any(~np.isfinite(sw)) or np.any(sw < 0.0):
                raise ValueError("sample_weight must be finite and non-negative.")

        if sw is not None:
            self.regs = []
            for k in range(self.K):
                w_k = sw[:, k]
                pos = w_k > 0.0
                if not np.any(pos):
                    raise ValueError(f"No positive-weight observations for equation {k}.")
                reg_k = LinearRegression(fit_intercept=self.fit_intercept)
                reg_k.fit(X_tr[pos], y_tr[pos, k], sample_weight=w_k[pos])
                self.regs.append(reg_k)
            self.reg = None
            coef = np.stack([reg.coef_ for reg in self.regs], axis=0)
            self.coef_matrix = coef.T
            self.intercept_ = (
                np.array([float(reg.intercept_) for reg in self.regs], dtype=np.float64)
                if self.fit_intercept
                else np.zeros(self.K, dtype=np.float64)
            )
        else:
            self.regs = None
            self.reg = LinearRegression(fit_intercept=self.fit_intercept)
            self.reg.fit(X_tr, y_tr)
            coef = self.reg.coef_
            self.coef_matrix = coef.T if coef.ndim == 2 else coef.reshape(-1, 1)
            self.intercept_ = (
                np.atleast_1d(self.reg.intercept_)
                if self.fit_intercept
                else np.zeros(self.K, dtype=np.float64)
            )

        self.is_fitted = True
        self.feature_names = ["const"] if self.fit_intercept else []
        for lag in range(1, self.p + 1):
            for col in self.endog_names:
                self.feature_names.append(f"{col}_lag{lag}")
        return self

    def _predict(self, Z: np.ndarray) -> np.ndarray:
        if self.regs is not None:
            return np.column_stack([reg.predict(Z).reshape(-1) for reg in self.regs])
        preds = self.reg.predict(Z)
        return preds.reshape(-1, 1) if preds.ndim == 1 else preds

    def forecast(self, history_df: Union[pd.DataFrame, np.ndarray], steps: int = 1) -> pd.DataFrame:
        """Recursive multi-step forecast from most recent history."""
        if not self.is_fitted:
            raise ValueError("VARModel has not been fitted yet.")
        hist = history_df.values.astype(np.float64) if isinstance(history_df, pd.DataFrame) else np.asarray(history_df, dtype=np.float64)
        if hist.ndim == 1:
            hist = hist.reshape(-1, 1)
        if len(hist) < self.p:
            raise ValueError(f"History length ({len(hist)}) < p ({self.p}).")

        curr = list(hist[-self.p :])
        preds = []
        for _ in range(steps):
            x_step = np.hstack([curr[-k] for k in range(1, self.p + 1)]).reshape(1, -1)
            pred = self._predict(x_step)[0]
            preds.append(pred)
            curr.append(pred)
        return pd.DataFrame(preds, columns=self.endog_names)

    def forecast_rolling(
        self,
        test_df: Union[pd.DataFrame, np.ndarray],
        history_df: Union[pd.DataFrame, np.ndarray],
    ) -> pd.DataFrame:
        """Vectorized 1-step-ahead rolling forecast on Test range."""
        if not self.is_fitted:
            raise ValueError("VARModel has not been fitted yet.")
        test_idx = test_df.index if isinstance(test_df, pd.DataFrame) else pd.RangeIndex(len(test_df))
        te_arr = test_df.values.astype(np.float64) if isinstance(test_df, pd.DataFrame) else np.asarray(test_df, dtype=np.float64)
        hist_arr = history_df.values.astype(np.float64) if isinstance(history_df, pd.DataFrame) else np.asarray(history_df, dtype=np.float64)
        n_hist, n_test = len(hist_arr), len(te_arr)
        if n_hist < self.p:
            raise ValueError(f"History length ({n_hist}) < p ({self.p}).")

        y_all = np.vstack([hist_arr, te_arr])
        cols = [y_all[n_hist - k : n_hist + n_test - k, :] for k in range(1, self.p + 1)]
        Z_test = np.hstack(cols)
        preds = self._predict(Z_test)
        return pd.DataFrame(preds, columns=self.endog_names, index=test_idx)

    @property
    def n_params(self) -> int:
        if not self.is_fitted:
            return 0
        if self.regs is not None:
            return int(sum(reg.coef_.size + (1 if self.fit_intercept else 0) for reg in self.regs))
        return int(self.reg.coef_.size + (self.reg.intercept_.size if self.fit_intercept else 0))

    @property
    def is_stable(self) -> bool:
        """Check whether all eigenvalues of the companion matrix satisfy |lambda| < 1."""
        if not self.is_fitted:
            return False
        K, p = self.K, self.p
        if self.regs is not None:
            A = np.stack([reg.coef_ for reg in self.regs], axis=0)
        else:
            coef = self.reg.coef_
            A = coef if coef.ndim == 2 else coef.reshape(1, -1)
        companion = np.zeros((K * p, K * p), dtype=np.float64)
        companion[:K, :] = A
        if p > 1:
            companion[K:, : K * (p - 1)] = np.eye(K * (p - 1))
        eigvals = np.linalg.eigvals(companion)
        return bool(np.all(np.abs(eigvals) < 1.0))


def build_var_ols_split(
    df_src: pd.DataFrame,
    date_col: str,
    endog_cols: List[str],
    imp_cols: List[str],
    train_end: Any,
    l_max: int = 20,
    p: int = 1,
    eval_start_date: Any = None,
    eval_end_date: Any = "2099-12-31",
) -> Dict[str, Any]:
    """Build causal OLS Train (<= train_end) and Eval ((eval_start, eval_end]) splits on Simple Return."""
    m = df_src.copy()
    m[date_col] = pd.to_datetime(m[date_col])
    m = m.sort_values(date_col).reset_index(drop=True)
    T = len(m)

    y_lvl = m[endog_cols].to_numpy(dtype=np.float64)
    for ic in imp_cols:
        if ic not in m.columns:
            raise ValueError(f"Missing imputation flag: {ic}")
    imp_raw = m[imp_cols].to_numpy()

    if not np.all(np.isfinite(y_lvl)) or np.any(y_lvl <= 0.0):
        raise ValueError("All price levels must be finite and strictly positive.")

    dates = m[date_col].to_numpy()
    target_idx = np.arange(max(int(l_max) + 1, first_causal_target(imp_raw, p)), T, dtype=int)
    target_dates = dates[target_idx]

    fit_cut = np.datetime64(pd.Timestamp(train_end))
    ev_start_cut = np.datetime64(pd.Timestamp(train_end if eval_start_date is None else eval_start_date))
    ev_end_cut = np.datetime64(pd.Timestamp(eval_end_date))

    is_train = target_dates <= fit_cut
    is_eval = (target_dates > ev_start_cut) & (target_dates <= ev_end_cut)
    n_train = int(is_train.sum())
    n_eval = int(is_eval.sum())
    if n_train == 0 or n_eval == 0:
        raise ValueError("Empty Train or Eval split for VAR.")

    start_row = int(target_idx[0]) - int(p)
    if start_row < 1:
        raise ValueError(f"Insufficient pre-target rows for p={p}.")

    fit_raw_end = int(target_idx[n_train - 1])
    eval_indices = target_idx[is_eval]
    eval_raw_end = int(eval_indices[-1])

    quality = build_quality_aware_returns(y_lvl, imp_raw, fit_end=fit_raw_end, compute_noise_var=False)

    fit_slice = slice(start_row, fit_raw_end + 1)
    eval_slice = slice(fit_raw_end + 1, eval_raw_end + 1)

    r_causal = quality["input_return"].astype(np.float64)
    r_target = quality["target_return"].astype(np.float64)
    valid_ret = quality["return_observed"].astype(bool)

    y_fit_df = pd.DataFrame(r_target[fit_slice], columns=endog_cols, index=pd.DatetimeIndex(dates[fit_slice]))
    y_fit_lags_df = pd.DataFrame(r_causal[fit_slice], columns=endog_cols, index=pd.DatetimeIndex(dates[fit_slice]))
    y_eval_df = pd.DataFrame(r_causal[eval_slice], columns=endog_cols, index=pd.DatetimeIndex(dates[eval_slice]))
    fit_weight = valid_ret[fit_slice].astype(np.float64)

    return {
        "p": int(p),
        "n_train": n_train,
        "n_test": n_eval,
        "Y_fit_df": y_fit_df,
        "Y_fit_lags_df": y_fit_lags_df,
        "Y_eval_df": y_eval_df,
        "fit_weight": fit_weight,
        "eval_level": y_lvl[eval_indices],
        "eval_anchor": quality["causal_level"][eval_indices - 1],
        "eval_obs_mask": valid_ret[eval_indices],
        "eval_dates": pd.to_datetime(dates[eval_indices]),
    }


def select_var_order_rocv(
    df_src: pd.DataFrame,
    cfg: Dict[str, Any],
) -> tuple[int, pd.DataFrame]:
    """Select lag order p on Train (<= train_end) via chronological Expanding RO-CV + Val split."""
    m = df_src.copy()
    m[cfg["date_col"]] = pd.to_datetime(m[cfg["date_col"]])
    m = m.sort_values(cfg["date_col"]).reset_index(drop=True)
    dates = m[cfg["date_col"]].to_numpy()
    target_idx_ref = np.arange(int(cfg["l_max"]) + 1, len(m), dtype=int)
    target_dates_ref = dates[target_idx_ref]
    train_cut = np.datetime64(pd.Timestamp(cfg["train_end"]))
    tr_dates = np.sort(np.unique(target_dates_ref[target_dates_ref <= train_cut]))

    n_folds = int(cfg.get("rocv_n_folds", 5))
    val_days = int(cfg.get("rocv_val_days", 200))
    n_tr = len(tr_dates)

    cutoffs: List[tuple[str, pd.Timestamp, pd.Timestamp]] = []
    for f in range(1, n_folds + 1):
        tr_end_pos = n_tr - (n_folds - f + 1) * val_days
        va_end_pos = tr_end_pos + val_days - 1
        if tr_end_pos < 200:
            continue
        cutoffs.append(
            (f"fold{f}", pd.Timestamp(tr_dates[tr_end_pos - 1]), pd.Timestamp(tr_dates[va_end_pos]))
        )
    val_cut_dt = pd.Timestamp(tr_dates[int(n_tr * (1.0 - float(cfg.get("val_frac", 0.15))))])
    cutoffs.append(("val15", val_cut_dt, pd.Timestamp(cfg["train_end"])))

    rows: List[Dict[str, Any]] = []
    for p_cand in [int(x) for x in cfg.get("p_candidates", [1, 2, 3, 4, 5])]:
        fold_rmses, fold_maes = [], []
        val15_rmse = float("nan")
        for tag, fit_dt, eval_dt in cutoffs:
            sp = build_var_ols_split(
                df_src=m,
                date_col=cfg["date_col"],
                endog_cols=list(cfg["endog_cols"]),
                imp_cols=list(cfg["imputed_flag_cols"]),
                train_end=fit_dt,
                l_max=int(cfg["l_max"]),
                p=p_cand,
                eval_start_date=fit_dt,
                eval_end_date=eval_dt,
            )
            mdl = VARModel(p=p_cand, trend=str(cfg["trend"])).fit(
                sp["Y_fit_df"], Y_lag_train=sp["Y_fit_lags_df"], sample_weight=sp["fit_weight"]
            )
            pred_ret = mdl.forecast_rolling(sp["Y_eval_df"], sp["Y_fit_lags_df"]).to_numpy(dtype=np.float64)
            pred_p = sp["eval_anchor"] * (1.0 + pred_ret)
            pm = compute_point_metrics_full(sp["eval_level"], pred_p, sp["eval_anchor"], sp["eval_obs_mask"])
            if tag == "val15":
                val15_rmse = pm["obs_RMSE"]
            else:
                fold_rmses.append(pm["obs_RMSE"])
                fold_maes.append(pm["obs_MAE"])

        rows.append(
            {
                "p": p_cand,
                "rocv_rmse_mean": float(np.mean(fold_rmses)) if fold_rmses else val15_rmse,
                "rocv_mae_mean": float(np.mean(fold_maes)) if fold_maes else float("nan"),
                "val15_rmse": val15_rmse,
            }
        )

    order_df = pd.DataFrame(rows).sort_values(["rocv_rmse_mean", "val15_rmse", "p"]).reset_index(drop=True)
    return int(order_df.iloc[0]["p"]), order_df


def run_var_pipeline(
    config_override: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> Dict[str, Any]:
    """Select order (if auto) on Train RO-CV, fit causal masked VAR OLS on Train, evaluate on Test."""
    cfg = copy.deepcopy(VAR_CONFIG)
    if config_override:
        cfg.update(config_override)

    t0 = time.perf_counter()
    df_src = pd.read_csv(cfg["dataset_path"])

    order_df = None
    if bool(cfg.get("auto_select_order", True)) and not (config_override and "p" in config_override):
        best_p, order_df = select_var_order_rocv(df_src, cfg)
        cfg["p"] = best_p

    split = build_var_ols_split(
        df_src=df_src,
        date_col=cfg["date_col"],
        endog_cols=list(cfg["endog_cols"]),
        imp_cols=list(cfg["imputed_flag_cols"]),
        train_end=cfg["train_end"],
        l_max=int(cfg["l_max"]),
        p=int(cfg["p"]),
    )

    mdl = VARModel(p=int(cfg["p"]), trend=str(cfg["trend"])).fit(
        split["Y_fit_df"],
        Y_lag_train=split["Y_fit_lags_df"],
        sample_weight=split["fit_weight"],
    )
    pred_ret = mdl.forecast_rolling(split["Y_eval_df"], split["Y_fit_lags_df"]).to_numpy(dtype=np.float64)

    te_anc = split["eval_anchor"]
    te_lvl = split["eval_level"]
    te_obs = split["eval_obs_mask"]
    te_dates = split["eval_dates"]
    pred_price = te_anc * (1.0 + pred_ret)

    pm = compute_point_metrics_full(te_lvl, pred_price, te_anc, te_obs)
    provs = list(cfg["province_labels"])
    by_df = compute_province_metrics(te_lvl, pred_price, te_anc, te_obs, provs)
    yearly_df = compute_yearly_breakdown(te_dates, te_lvl, pred_price, te_anc, te_obs)

    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    naive = compute_point_metrics_full(te_lvl, te_anc, te_anc, te_obs)
    pd.DataFrame(
        [
            {"model": name, "n_obs": metrics["n_obs"],
             "RMSE": metrics["obs_RMSE"], "MAE": metrics["obs_MAE"]}
            for name, metrics in [("Naive", naive), (f"VAR({cfg['p']})", pm)]
        ]
    ).to_csv(out_dir / "baseline_comparison.csv", index=False)

    frames = []
    for k, pv in enumerate(provs):
        frames.append(
            pd.DataFrame(
                {
                    "date": te_dates,
                    "province": pv,
                    "y_true": te_lvl[:, k],
                    "y_pred": pred_price[:, k],
                    "y_prev": te_anc[:, k],
                    "is_observed": te_obs[:, k].astype(bool),
                }
            )
        )
    pd.concat(frames, ignore_index=True).to_csv(out_dir / "predictions_VAR.csv", index=False)
    by_df.to_csv(out_dir / "by_province_VAR.csv", index=False)
    yearly_df.to_csv(out_dir / "yearly_VAR.csv", index=False)
    if order_df is not None:
        order_df.to_csv(out_dir / "order_selection_VAR.csv", index=False)

    elapsed = float(time.perf_counter() - t0)
    summary = {
        "model": "VAR",
        "config_id": f"P{cfg['p']}_CausalMasked",
        "representation": "simple_return",
        "p": int(cfg["p"]),
        "n_params": mdl.n_params,
        "is_stable": mdl.is_stable,
        "n_train": split["n_train"],
        "n_test": split["n_test"],
        "n_eval_obs_cells": pm["n_obs"],
        "metrics": {
            "RMSE": pm["obs_RMSE"],
            "MAE": pm["obs_MAE"],
            "MAPE (%)": pm["obs_MAPE"],
            "sMAPE (%)": float(by_df["sMAPE (%)"].mean()),
            "R²": float(by_df["R²"].mean()),
            "R2_ret": pm["R2_ret"],
            "Skill_RMSE (%)": pm["Skill_RMSE_pct"],
            "Đúng hướng (%)": pm["obs_DA"],
            "all_RMSE": pm["all_RMSE"],
        },
        "seconds": elapsed,
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_dir / "metrics_VAR.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if progress_cb:
        progress_cb(
            f"[VAR] P={cfg['p']} (params={mdl.n_params}, stable={mdl.is_stable}, "
            f"obs_cells={pm['n_obs']}) -> RMSE={pm['obs_RMSE']:,.2f}, MAE={pm['obs_MAE']:,.2f}, "
            f"R2_ret={pm['R2_ret']:.4f}, Skill={pm['Skill_RMSE_pct']:.2f}%, DA={pm['obs_DA']:.2f}%"
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone VAR (OLS on Simple Return) Runner")
    parser.add_argument("--data", type=str, default=None, help="Path to data_daily_clean_v3.csv")
    parser.add_argument("--p", type=int, default=None, help="Endogenous lag order p (default: RO-CV)")
    args = parser.parse_args()

    override = {}
    if args.data is not None:
        override["dataset_path"] = args.data
    if args.p is not None:
        override["p"] = args.p

    res = run_var_pipeline(config_override=override)
    m = res["metrics"]
    print("\n=== VAR Summary ===")
    print(
        f"RMSE: {m['RMSE']:,.2f} | MAE: {m['MAE']:,.2f} | MAPE: {m['MAPE (%)']:.4f}% | "
        f"R2: {m['R²']:.6f} | DA: {m['Đúng hướng (%)']:.2f}%"
    )


if __name__ == "__main__":
    main()
