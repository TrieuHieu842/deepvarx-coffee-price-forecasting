# -*- coding: utf-8 -*-
"""Standalone VARX (Causal Masked OLS on Simple Return with 6 Exogenous Features) model and CLI."""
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
from sklearn.linear_model import Lasso, LinearRegression, MultiTaskLasso, Ridge

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common_metrics import compute_point_metrics_full, compute_province_metrics, compute_yearly_breakdown
from modules.data_quality import build_quality_aware_returns, first_causal_target, read_v3_exogenous

VARX_CONFIG: Dict[str, Any] = {
    "model_name": "VARX",
    "config_id": "VARX_CausalMasked",
    "dataset_path": str(PROJECT_ROOT / "data" / "data_daily_clean_v3.csv"),
    "output_dir": str(PROJECT_ROOT / "outputs" / "VARX"),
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
    "exog_cols": [
        "ret_london",
        "ret_arabica",
        "ret_brent",
        "ret_dxy",
        "ret_usd_vnd",
        "sin_day_of_year",
    ],
    "province_labels": [
        "Đắk Lắk",
        "Lâm Đồng",
        "Gia Lai",
        "Đắk Nông",
    ],
    "representation": "simple_return",
    "auto_select_order": True,
    "p_candidates": [1, 2, 3, 4],
    "q_candidates": [1, 2, 3, 4],
    "rocv_n_folds": 5,
    "rocv_val_days": 200,
    "p": 3,
    "q": 2,
    "penalty": "none",
    "alpha": 0.1,
    "trend": "c",
    "exog_lag_mode": "past_only",
}


class VARXModel:
    """Linear VARX(p, q): r_t = c + sum_{i=1..p} A_i r_{t-i} + sum_{j=1..q} B_j x_{t-j} + eps_t."""

    def __init__(
        self,
        p: int = 3,
        q: int = 2,
        penalty: str = "none",
        alpha: float = 0.1,
        trend: str = "c",
        exog_lag_mode: str = "past_only",
    ) -> None:
        self.p = int(p)
        self.q = int(q)
        if self.p < 1:
            raise ValueError(f"p must be >= 1, got {self.p}.")
        if self.q < 0:
            raise ValueError(f"q must be >= 0, got {self.q}.")
        self.penalty = str(penalty).lower()
        self.alpha = float(alpha)
        self.trend = str(trend).lower()
        self.exog_lag_mode = str(exog_lag_mode).lower()
        if self.exog_lag_mode != "past_only":
            raise ValueError("Only exog_lag_mode='past_only' (lags 1..q) is supported.")

        self.fit_intercept = self.trend not in ("nc", "n", "none")
        self.K = 0
        self.endog_columns: List[str] = []
        self.exog_columns: List[str] = []
        self.feature_names: List[str] = []
        self.is_fitted = False
        self.coef_matrix: Optional[np.ndarray] = None
        self.endog_std_: Optional[np.ndarray] = None
        self.exog_std_: Optional[np.ndarray] = None
        self.max_lag = self.p
        self.reg = None
        self.regs: Optional[List[Any]] = None
        self.r2_: Dict[str, float] = {}
        self.mse_: Dict[str, float] = {}

    def _build_features(self, Y: np.ndarray, X: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, int]:
        T = len(Y)
        has_x = X is not None and X.shape[1] > 0 and self.q > 0
        max_lag = max(self.p, self.q) if has_x else self.p
        parts = [Y[max_lag - k : T - k] for k in range(1, self.p + 1)]
        if has_x:
            parts.extend([X[max_lag - k : T - k] for k in range(1, self.q + 1)])
        Z = np.hstack(parts)
        target = Y[max_lag:]
        return Z, target, max_lag

    def fit(
        self,
        Y_train: Union[pd.DataFrame, np.ndarray],
        X_train: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        Y_lag_train: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        sample_weight: Optional[np.ndarray] = None,
    ) -> "VARXModel":
        if isinstance(Y_train, pd.DataFrame):
            self.endog_columns = list(Y_train.columns)
            Y = Y_train.values.astype(np.float64)
        else:
            Y = np.asarray(Y_train, dtype=np.float64)
            self.endog_columns = [f"Y{i+1}" for i in range(Y.shape[1])]

        self.K = Y.shape[1]
        self.endog_std_ = np.where(np.std(Y, axis=0) < 1e-12, 1.0, np.std(Y, axis=0))

        if X_train is not None:
            if isinstance(X_train, pd.DataFrame):
                self.exog_columns = list(X_train.columns)
                X = X_train.values.astype(np.float64)
            else:
                X = np.asarray(X_train, dtype=np.float64)
                self.exog_columns = [f"X{i+1}" for i in range(X.shape[1])]
            if len(X) != len(Y):
                raise ValueError(f"Mismatched lengths between Y_train ({len(Y)}) and X_train ({len(X)}).")
            self.exog_std_ = np.where(np.std(X, axis=0) < 1e-12, 1.0, np.std(X, axis=0))
        else:
            self.exog_columns = []
            self.exog_std_ = None
            X = None

        if Y_lag_train is None:
            Y_lag = Y
        elif isinstance(Y_lag_train, pd.DataFrame):
            Y_lag = Y_lag_train.values.astype(np.float64)
        else:
            Y_lag = np.asarray(Y_lag_train, dtype=np.float64)
        if len(Y_lag) != len(Y):
            raise ValueError("Y_lag_train must have the same number of rows as Y_train")
        Z_tr, y_tr, self.max_lag = self._build_features(Y_lag, X)
        y_tr = Y[self.max_lag :]

        feat_names = ["const"] if self.fit_intercept else []
        for lag in range(1, self.p + 1):
            for col in self.endog_columns:
                feat_names.append(f"{col}_lag{lag}")
        if X is not None and X.shape[1] > 0 and self.q > 0:
            for lag in range(1, self.q + 1):
                for col in self.exog_columns:
                    feat_names.append(f"{col}_lag{lag}")
        self.feature_names = feat_names

        sw = None if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
        if sw is not None:
            if sw.shape == (len(Y), self.K):
                sw = sw[self.max_lag :]
            if sw.shape != y_tr.shape:
                raise ValueError(f"sample_weight must have shape {y_tr.shape} or {(len(Y), self.K)}")
            if np.any(~np.isfinite(sw)) or np.any(sw < 0.0):
                raise ValueError("sample_weight must be finite and non-negative")

        if sw is not None and self.penalty in ("ridge", "l2", "lasso", "l1"):
            raise ValueError(
                "Quality-aware sample weights currently require penalty='none'; "
                "province-specific weights are not supported by shared Ridge/Lasso estimators."
            )

        self.regs = None
        if sw is not None and self.penalty not in ("ridge", "l2", "lasso", "l1"):
            # Province-specific masked/reliability weights require equation-wise WLS.
            self.regs = []
            for k in range(self.K):
                w_k = sw[:, k]
                pos = w_k > 0.0
                if not np.any(pos):
                    raise ValueError(f"No positive-weight observations for equation {k}")
                reg_k = LinearRegression(fit_intercept=self.fit_intercept)
                reg_k.fit(Z_tr[pos], y_tr[pos, k], sample_weight=w_k[pos])
                self.regs.append(reg_k)
            self.reg = None
            coef = np.stack([reg.coef_ for reg in self.regs], axis=0)
            self.coef_matrix = coef.T
        elif self.penalty in ("ridge", "l2"):
            reg_alpha = self.alpha if self.alpha > 0 else 0.1
            self.reg = Ridge(alpha=reg_alpha, fit_intercept=self.fit_intercept)
            self.reg.fit(Z_tr, y_tr, sample_weight=sw[:, 0] if sw is not None else None)
        elif self.penalty in ("lasso", "l1"):
            reg_alpha = self.alpha if self.alpha > 0 else 0.001
            if y_tr.shape[1] == 1:
                self.reg = Lasso(alpha=reg_alpha, fit_intercept=self.fit_intercept, max_iter=10000)
                self.reg.fit(Z_tr, y_tr.ravel())
            else:
                self.reg = MultiTaskLasso(alpha=reg_alpha, fit_intercept=self.fit_intercept, max_iter=10000)
                self.reg.fit(Z_tr, y_tr)
        else:
            self.reg = LinearRegression(fit_intercept=self.fit_intercept)
            self.reg.fit(Z_tr, y_tr)

        if self.regs is None:
            coef = self.reg.coef_
            self.coef_matrix = coef.reshape(-1, 1) if coef.ndim == 1 else coef.T

        preds_tr = self._predict(Z_tr)
        res = y_tr - preds_tr
        ss_res = np.sum(res ** 2, axis=0)
        ss_tot = np.where(np.sum((y_tr - np.mean(y_tr, axis=0)) ** 2, axis=0) == 0, 1e-8,
                          np.sum((y_tr - np.mean(y_tr, axis=0)) ** 2, axis=0))
        r2_vals = 1.0 - (ss_res / ss_tot)
        mse_vals = np.mean(res ** 2, axis=0)
        for i, col in enumerate(self.endog_columns):
            self.r2_[col] = float(r2_vals[i])
            self.mse_[col] = float(mse_vals[i])

        self.is_fitted = True
        return self

    def _predict(self, Z: np.ndarray) -> np.ndarray:
        if self.regs is not None:
            return np.column_stack([reg.predict(Z).reshape(-1) for reg in self.regs])
        preds = self.reg.predict(Z)
        return preds.reshape(-1, 1) if preds.ndim == 1 else preds

    def forecast_rolling(
        self,
        test_endog: Union[pd.DataFrame, np.ndarray],
        test_exog: Optional[Union[pd.DataFrame, np.ndarray]],
        history_endog: Union[pd.DataFrame, np.ndarray],
        history_exog: Optional[Union[pd.DataFrame, np.ndarray]],
    ) -> pd.DataFrame:
        """Vectorized 1-step-ahead rolling forecast on Test range."""
        if not self.is_fitted:
            raise ValueError("VARXModel has not been fitted yet.")

        test_idx = test_endog.index if isinstance(test_endog, pd.DataFrame) else pd.RangeIndex(len(test_endog))
        te_y = test_endog.values.astype(np.float64) if isinstance(test_endog, pd.DataFrame) else np.asarray(test_endog, dtype=np.float64)
        hist_y = history_endog.values.astype(np.float64) if isinstance(history_endog, pd.DataFrame) else np.asarray(history_endog, dtype=np.float64)
        n_hist, n_test = len(hist_y), len(te_y)

        y_all = np.vstack([hist_y, te_y])
        parts = [y_all[n_hist - k : n_hist + n_test - k, :] for k in range(1, self.p + 1)]

        if len(self.exog_columns) > 0 and self.q > 0:
            te_x = test_exog.values.astype(np.float64) if isinstance(test_exog, pd.DataFrame) else np.asarray(test_exog, dtype=np.float64)
            hist_x = history_exog.values.astype(np.float64) if isinstance(history_exog, pd.DataFrame) else np.asarray(history_exog, dtype=np.float64)
            x_all = np.vstack([hist_x, te_x])
            parts.extend([x_all[n_hist - k : n_hist + n_test - k, :] for k in range(1, self.q + 1)])

        Z_test = np.hstack(parts)
        preds = self._predict(Z_test)
        return pd.DataFrame(preds, columns=self.endog_columns, index=test_idx)

    @property
    def n_params(self) -> int:
        if not self.is_fitted:
            return 0
        if self.regs is not None:
            return int(sum(reg.coef_.size + (1 if self.fit_intercept else 0) for reg in self.regs))
        return int(self.reg.coef_.size + (self.reg.intercept_.size if self.fit_intercept else 0))

    @property
    def is_stable(self) -> bool:
        """Check whether all eigenvalues of the endogenous AR companion matrix have |lambda| < 1."""
        if not self.is_fitted:
            return False
        K, p = self.K, self.p
        if self.regs is not None:
            coef_2d = np.stack([reg.coef_ for reg in self.regs], axis=0)
        else:
            coef = self.reg.coef_
            coef_2d = coef if coef.ndim == 2 else coef.reshape(1, -1)
        A = coef_2d[:, : K * p]
        companion = np.zeros((K * p, K * p), dtype=np.float64)
        companion[:K, :] = A
        if p > 1:
            companion[K:, : K * (p - 1)] = np.eye(K * (p - 1))
        eigvals = np.linalg.eigvals(companion)
        return bool(np.all(np.abs(eigvals) < 1.0))


def build_varx_ols_split(
    df_src: pd.DataFrame,
    date_col: str,
    endog_cols: List[str],
    exog_cols: List[str],
    imp_cols: List[str],
    train_end: Any,
    l_max: int = 20,
    p: int = 3,
    q: int = 2,
    eval_start_date: Any = None,
    eval_end_date: Any = "2099-12-31",
) -> Dict[str, Any]:
    """Build causal OLS Train (<= train_end) and Eval ((eval_start, eval_end]) splits on Simple Return."""
    m = df_src.copy()
    m[date_col] = pd.to_datetime(m[date_col])
    m = m.sort_values(date_col).reset_index(drop=True)
    T = len(m)

    y_lvl = m[endog_cols].to_numpy(dtype=np.float64)
    x_raw = read_v3_exogenous(m, exog_cols)
    for ic in imp_cols:
        if ic not in m.columns:
            raise ValueError(f"Missing imputation flag: {ic}")
    imp_raw = m[imp_cols].to_numpy()

    if not np.all(np.isfinite(y_lvl)) or np.any(y_lvl <= 0.0):
        raise ValueError("All price levels must be finite and strictly positive.")

    dates = m[date_col].to_numpy()
    target_idx = np.arange(max(int(l_max) + 1, first_causal_target(imp_raw, max(p, q))), T, dtype=int)
    target_dates = dates[target_idx]

    fit_cut = np.datetime64(pd.Timestamp(train_end))
    ev_start_cut = np.datetime64(pd.Timestamp(train_end if eval_start_date is None else eval_start_date))
    ev_end_cut = np.datetime64(pd.Timestamp(eval_end_date))

    is_train = target_dates <= fit_cut
    is_eval = (target_dates > ev_start_cut) & (target_dates <= ev_end_cut)
    n_train = int(is_train.sum())
    n_eval = int(is_eval.sum())
    if n_train == 0 or n_eval == 0:
        raise ValueError("Empty Train or Eval split for VARX.")

    max_lag = max(int(p), int(q))
    start_row = int(target_idx[0]) - max_lag
    if start_row < 1:
        raise ValueError(f"Insufficient pre-target rows for max_lag={max_lag}.")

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
    x_fit_df = pd.DataFrame(x_raw[fit_slice], columns=list(exog_cols), index=pd.DatetimeIndex(dates[fit_slice]))
    x_eval_df = pd.DataFrame(x_raw[eval_slice], columns=list(exog_cols), index=pd.DatetimeIndex(dates[eval_slice]))
    fit_weight = valid_ret[fit_slice].astype(np.float64)

    return {
        "p": int(p),
        "q": int(q),
        "n_train": n_train,
        "n_test": n_eval,
        "Y_fit_df": y_fit_df,
        "Y_fit_lags_df": y_fit_lags_df,
        "Y_eval_df": y_eval_df,
        "X_fit_df": x_fit_df,
        "X_eval_df": x_eval_df,
        "fit_weight": fit_weight,
        "eval_level": y_lvl[eval_indices],
        "eval_anchor": quality["causal_level"][eval_indices - 1],
        "eval_obs_mask": valid_ret[eval_indices],
        "eval_dates": pd.to_datetime(dates[eval_indices]),
    }


def select_varx_order_rocv(
    df_src: pd.DataFrame,
    cfg: Dict[str, Any],
) -> tuple[int, int, pd.DataFrame]:
    """Select (p, q) with q >= 2 on Train (<= train_end) via chronological Expanding RO-CV + Val split."""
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

    p_cands = [int(x) for x in cfg.get("p_candidates", [1, 2, 3, 4])]
    q_cands = [int(x) for x in cfg.get("q_candidates", [1, 2, 3, 4]) if int(x) >= 1]
    if not q_cands:
        q_cands = [1]

    rows: List[Dict[str, Any]] = []
    for p_cand in p_cands:
        for q_cand in q_cands:
            fold_rmses, fold_maes = [], []
            val15_rmse = float("nan")
            for tag, fit_dt, eval_dt in cutoffs:
                sp = build_varx_ols_split(
                    df_src=m,
                    date_col=cfg["date_col"],
                    endog_cols=list(cfg["endog_cols"]),
                    exog_cols=list(cfg["exog_cols"]),
                    imp_cols=list(cfg["imputed_flag_cols"]),
                    train_end=fit_dt,
                    l_max=int(cfg["l_max"]),
                    p=p_cand,
                    q=q_cand,
                    eval_start_date=fit_dt,
                    eval_end_date=eval_dt,
                )
                mdl = VARXModel(
                    p=p_cand,
                    q=q_cand,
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
                pred_ret = mdl.forecast_rolling(
                    sp["Y_eval_df"], sp["X_eval_df"], sp["Y_fit_lags_df"], sp["X_fit_df"]
                ).to_numpy(dtype=np.float64)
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
                    "q": q_cand,
                    "rocv_rmse_mean": float(np.mean(fold_rmses)) if fold_rmses else val15_rmse,
                    "rocv_mae_mean": float(np.mean(fold_maes)) if fold_maes else float("nan"),
                    "val15_rmse": val15_rmse,
                }
            )

    order_df = pd.DataFrame(rows).sort_values(["rocv_rmse_mean", "val15_rmse", "p", "q"]).reset_index(drop=True)
    return int(order_df.iloc[0]["p"]), int(order_df.iloc[0]["q"]), order_df


def run_varx_pipeline(
    config_override: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> Dict[str, Any]:
    """Select (p, q) with q >= 2 on Train RO-CV, fit causal masked VARX OLS, evaluate on Test."""
    cfg = copy.deepcopy(VARX_CONFIG)
    if config_override:
        cfg.update(config_override)

    t0 = time.perf_counter()
    df_src = pd.read_csv(cfg["dataset_path"])

    order_df = None
    explicit_order = config_override is not None and ("p" in config_override or "q" in config_override)
    if bool(cfg.get("auto_select_order", True)) and not explicit_order:
        best_p, best_q, order_df = select_varx_order_rocv(df_src, cfg)
        cfg["p"] = best_p
        cfg["q"] = best_q

    split = build_varx_ols_split(
        df_src=df_src,
        date_col=cfg["date_col"],
        endog_cols=list(cfg["endog_cols"]),
        exog_cols=list(cfg["exog_cols"]),
        imp_cols=list(cfg["imputed_flag_cols"]),
        train_end=cfg["train_end"],
        l_max=int(cfg["l_max"]),
        p=int(cfg["p"]),
        q=int(cfg["q"]),
    )

    mdl = VARXModel(
        p=int(cfg["p"]),
        q=int(cfg["q"]),
        penalty=str(cfg["penalty"]),
        alpha=float(cfg["alpha"]),
        trend=str(cfg["trend"]),
        exog_lag_mode=str(cfg["exog_lag_mode"]),
    ).fit(
        split["Y_fit_df"],
        split["X_fit_df"],
        Y_lag_train=split["Y_fit_lags_df"],
        sample_weight=split["fit_weight"],
    )

    pred_ret = mdl.forecast_rolling(
        split["Y_eval_df"],
        split["X_eval_df"],
        split["Y_fit_lags_df"],
        split["X_fit_df"],
    ).to_numpy(dtype=np.float64)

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
    pd.concat(frames, ignore_index=True).to_csv(out_dir / "predictions_VARX.csv", index=False)
    by_df.to_csv(out_dir / "by_province_VARX.csv", index=False)
    yearly_df.to_csv(out_dir / "yearly_VARX.csv", index=False)
    if order_df is not None:
        order_df.to_csv(out_dir / "order_selection_VARX.csv", index=False)

    elapsed = float(time.perf_counter() - t0)
    summary = {
        "model": "VARX",
        "config_id": f"P{cfg['p']}_Q{cfg['q']}_CausalMasked",
        "representation": "simple_return",
        "p": int(cfg["p"]),
        "q": int(cfg["q"]),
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
    with open(out_dir / "metrics_VARX.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    if progress_cb:
        progress_cb(
            f"[VARX] P={cfg['p']}, Q={cfg['q']} (params={mdl.n_params}, stable={mdl.is_stable}, "
            f"obs_cells={pm['n_obs']}) -> RMSE={pm['obs_RMSE']:,.2f}, MAE={pm['obs_MAE']:,.2f}, "
            f"R2_ret={pm['R2_ret']:.4f}, Skill={pm['Skill_RMSE_pct']:.2f}%, DA={pm['obs_DA']:.2f}%"
        )

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone VARX (OLS on Simple Return) Runner")
    parser.add_argument("--data", type=str, default=None, help="Path to data_daily_clean_v3.csv")
    parser.add_argument("--p", type=int, default=None, help="Endogenous lag order p (default: RO-CV)")
    parser.add_argument("--q", type=int, default=None, help="Exogenous lag order q (default: RO-CV)")
    args = parser.parse_args()

    override = {}
    if args.data is not None:
        override["dataset_path"] = args.data
    if args.p is not None:
        override["p"] = args.p
    if args.q is not None:
        override["q"] = args.q

    res = run_varx_pipeline(config_override=override)
    m = res["metrics"]
    print("\n=== VARX Summary ===")
    print(
        f"RMSE: {m['RMSE']:,.2f} | MAE: {m['MAE']:,.2f} | MAPE: {m['MAPE (%)']:.4f}% | "
        f"R2: {m['R²']:.6f} | DA: {m['Đúng hướng (%)']:.2f}%"
    )


if __name__ == "__main__":
    main()
