"""Production Simple Return runner for all 6 locked RO-CV models using modules/models/*_model.py."""
from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch

from modules.common_metrics import (
    Z_90,
    compute_point_metrics_full,
    compute_province_metrics,
    compute_yearly_breakdown,
    evaluate_mixture_probabilistic,
)
from modules.data_utils import metrics
from modules.models.deepvar_model import (
    DEEPVAR_CONFIG,
    build_faithful_tensors,
    fit_eval_faithful_seed,
)
from modules.models.deepvarx_model import DEEPVARX_CONFIG
from modules.models.lstm_model import (
    LSTM_CONFIG,
    build_lstm_train_test_tensors,
    fit_eval_lstm_seed,
)
from modules.models.var_model import VAR_CONFIG, VARModel, build_var_ols_split, select_var_order_rocv
from modules.models.varx_model import VARX_CONFIG, VARXModel, build_varx_ols_split, select_varx_order_rocv

DEFAULT_SEEDS = [42, 102, 202, 302, 402]
CANONICAL_DATA_PATH = Path("data/data_daily_clean_v3.csv")
CANONICAL_ENDOG = list(VAR_CONFIG["endog_cols"])
CANONICAL_EXOG = list(VARX_CONFIG["exog_cols"])
CANONICAL_TRAIN_END = "2022-09-06"


def _resolve_imp_col(ec: str) -> str:
    """Resolve auxiliary imputation flag column name without colliding with target column."""
    return ec.replace("price_", "is_imputed_", 1) if ec.startswith("price_") else f"is_imputed_{ec}"


def _apply_lag_masks(
    tensors: Dict[str, Any],
    n_endog: int,
    p_endog: Optional[int],
    q_exog: Optional[int],
) -> Dict[str, Any]:
    """Zero out endogenous/exogenous lags older than (p_endog, q_exog) inside aligned tensor windows."""
    seq_len = int(tensors["seq_len"])
    for lag_val, start_ch, end_ch in ((p_endog, 0, n_endog), (q_exog, n_endog, None)):
        if lag_val is None or int(lag_val) <= 0:
            continue
        k_lag = int(lag_val)
        if k_lag < seq_len:
            cut = seq_len - k_lag
            for split_key in ("subtrain", "val", "test"):
                if split_key in tensors and tensors[split_key]["X"].shape[0] > 0:
                    tensors[split_key]["X"][:, :cut, start_ch:end_ch] = 0.0
    return tensors


def is_canonical_selection(name: str, endog_cols: List[str], exog_cols: List[str], train_end: Any) -> bool:
    """Return True iff the selected (Y, X, train_end) matches the locked 5-Fold RO-CV benchmark."""
    train_end_str = str(pd.Timestamp(train_end).date())
    if list(endog_cols) != CANONICAL_ENDOG or train_end_str != CANONICAL_TRAIN_END:
        return False
    if name in ("VARX", "DeepVARX", "DeepVARX_ImpNoise"):
        return list(exog_cols) == CANONICAL_EXOG
    return True


def _build_raw_df_from_state(
    raw_df: Optional[pd.DataFrame],
    y_levels: Optional[pd.DataFrame],
    pk: Optional[Dict[str, pd.DataFrame]],
    meta: Optional[Dict[str, Any]],
    date_col: str,
    endog_cols: List[str],
    exog_cols: List[str],
) -> pd.DataFrame:
    """Resolve raw unscaled wide DataFrame with is_imputed_* and roll flags."""
    req_cols = [date_col] + list(endog_cols) + list(exog_cols)
    imp_needed = [_resolve_imp_col(ec) for ec in endog_cols]
    flag_candidates = imp_needed + ["london_roll_unrecovered"]

    if raw_df is not None and all(c in raw_df.columns for c in req_cols):
        df = raw_df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        missing_flags = [fc for fc in flag_candidates if fc not in df.columns]
        if missing_flags and CANONICAL_DATA_PATH.exists():
            try:
                v3_head = pd.read_csv(CANONICAL_DATA_PATH, nrows=1).columns.tolist()
                fetch_cols = [fc for fc in missing_flags if fc in v3_head]
                if fetch_cols:
                    v3_flags = pd.read_csv(CANONICAL_DATA_PATH, usecols=[date_col] + fetch_cols)
                    v3_flags[date_col] = pd.to_datetime(v3_flags[date_col])
                    df = df.merge(v3_flags, on=date_col, how="left")
                    for fc in fetch_cols:
                        df[fc] = df[fc].fillna(0).astype(int)
            except Exception:
                pass
    elif CANONICAL_DATA_PATH.exists():
        df_v3 = pd.read_csv(CANONICAL_DATA_PATH)
        if all(c in df_v3.columns for c in req_cols):
            df = df_v3
        elif y_levels is not None and pk is not None and "A" in pk:
            yl = y_levels.copy()
            yl[date_col] = pd.to_datetime(yl[date_col])
            df = yl.sort_values(date_col).reset_index(drop=True)
            for xc in exog_cols:
                if xc not in df.columns:
                    df[xc] = 0.0
        else:
            raise ValueError("Cannot locate complete price levels and exogenous columns for Simple Return runner.")
    elif y_levels is not None and pk is not None and "A" in pk:
        yl = y_levels.copy()
        yl[date_col] = pd.to_datetime(yl[date_col])
        df = yl.sort_values(date_col).reset_index(drop=True)
        for xc in exog_cols:
            if xc not in df.columns:
                df[xc] = 0.0
    else:
        raise ValueError("Cannot locate complete price levels and exogenous columns for Simple Return runner.")

    for ec in endog_cols:
        imp_col = _resolve_imp_col(ec)
        if imp_col not in df.columns:
            df[imp_col] = 0
    return df


def _companion_max_eig(ar_coef_2d: np.ndarray, K: int, p: int) -> float:
    companion = np.zeros((K * p, K * p), dtype=np.float64)
    companion[:K, :] = ar_coef_2d
    if p > 1:
        companion[K:, : K * (p - 1)] = np.eye(K * (p - 1))
    return float(np.max(np.abs(np.linalg.eigvals(companion))))


def _build_ols_diagnostics(
    name: str,
    mdl: Any,
    Z_tr: np.ndarray,
    y_tr: np.ndarray,
    sw_tr: np.ndarray,
    provs: List[str],
    te_lvl: np.ndarray,
    ens_pred: np.ndarray,
    te_anc: np.ndarray,
    te_obs: np.ndarray,
    p_lag: int,
    q_lag: int = 0,
    exog_cols: Optional[List[str]] = None,
) -> Dict[str, Any]:
    K = mdl.K
    if mdl.regs is not None:
        coef_2d = np.stack([reg.coef_ for reg in mdl.regs], axis=0)
    else:
        coef = mdl.reg.coef_
        coef_2d = coef if coef.ndim == 2 else coef.reshape(1, -1)
    max_eig = _companion_max_eig(coef_2d[:, : K * p_lag], K, p_lag)

    preds_tr = mdl._predict(Z_tr)
    by_prov_df = compute_province_metrics(te_lvl, ens_pred, te_anc, te_obs, provs)
    eq_rows: List[Dict[str, Any]] = []
    for k, pv in enumerate(provs):
        mk_tr = sw_tr[:, k] > 0.0
        yt_k = y_tr[mk_tr, k]
        yp_k = preds_tr[mk_tr, k]
        res_k = yt_k - yp_k
        ss_res = float(np.sum(res_k ** 2))
        ss_tot = max(float(np.sum((yt_k - np.mean(yt_k)) ** 2)), 1e-12)
        r2_in = 1.0 - ss_res / ss_tot
        resid_std_ret = float(np.std(res_k, ddof=1)) if len(res_k) > 1 else 0.0
        prov_row = by_prov_df.iloc[k]
        eq_rows.append({
            "province": pv,
            "n_obs_train": int(mk_tr.sum()),
            "r2_insample": float(r2_in),
            "resid_std_ret": resid_std_ret,
            "test_rmse": float(prov_row["RMSE"]),
            "test_mae": float(prov_row["MAE"]),
            "test_da": float(prov_row["Đúng hướng (%)"]),
        })

    top_exog: List[Dict[str, Any]] = []
    if name == "VARX" and exog_cols and q_lag > 0 and mdl.coef_matrix is not None:
        offset_feat = (1 if mdl.fit_intercept else 0) + K * p_lag
        exog_feat_names = mdl.feature_names[offset_feat:]
        exog_coef_block = mdl.coef_matrix[K * p_lag :, :]
        n_ex = len(exog_cols)
        ex_std = mdl.exog_std_ if mdl.exog_std_ is not None else np.ones(n_ex, dtype=np.float64)
        for idx_f, fname in enumerate(exog_feat_names):
            row_c = exog_coef_block[idx_f, :]
            std_scale = float(ex_std[idx_f % n_ex])
            top_exog.append({
                "feature": fname,
                "mean_coef": float(np.mean(row_c)),
                "mean_abs_coef": float(np.mean(np.abs(row_c))),
                "mean_abs_std_coef": float(np.mean(np.abs(row_c)) * std_scale),
            })
        top_exog.sort(key=lambda r: r["mean_abs_std_coef"], reverse=True)

    return {
        "p": int(p_lag),
        "q": int(q_lag),
        "n_params": int(mdl.n_params),
        "is_stable": bool(max_eig < 1.0),
        "max_companion_eig": max_eig,
        "equations": eq_rows,
        "top_exog_coefs": top_exog,
    }


def run_official_model_simple_return(
    name: str,
    hp: Dict[str, Any],
    endog_cols: List[str],
    exog_cols: List[str],
    endog_labels: Dict[str, str],
    date_col: str = "date",
    train_end: Any = "2022-09-06",
    l_max: int = 20,
    raw_df: Optional[pd.DataFrame] = None,
    y_levels: Optional[pd.DataFrame] = None,
    pk: Optional[Dict[str, pd.DataFrame]] = None,
    meta: Optional[Dict[str, Any]] = None,
    seeds: Optional[List[int]] = None,
    progress_cb: Optional[Callable[[str], None]] = None,
    step_cb: Optional[Callable[[float, str], None]] = None,
    auto_adapt: bool = True,
) -> Dict[str, Any]:
    """Run one of the 6 Simple Return models (locked canonical RO-CV or dynamic adaptive Y/X)."""
    t0 = time.perf_counter()
    torch.set_num_threads(1)

    df_src = _build_raw_df_from_state(raw_df, y_levels, pk, meta, date_col, endog_cols, exog_cols)
    df_src[date_col] = pd.to_datetime(df_src[date_col])
    df_src = df_src.sort_values(date_col).reset_index(drop=True)

    provs = [endog_labels.get(c, c) for c in endog_cols]
    imp_cols = [_resolve_imp_col(c) for c in endog_cols]
    train_end_str = str(pd.Timestamp(train_end).date())

    def _emit(msg: str) -> None:
        if progress_cb is not None:
            progress_cb(msg)

    def _step(frac: float, msg: str) -> None:
        if step_cb is not None:
            step_cb(float(min(max(frac, 0.0), 1.0)), msg)

    include_exog = name in ("VARX", "DeepVARX", "DeepVARX_ImpNoise")
    is_prob = name in ("DeepVAR", "DeepVARX", "DeepVARX_ImpNoise")
    use_imp_noise = bool(hp.get("use_imp_noise", name == "DeepVARX_ImpNoise"))
    use_exog_for_check = (
        (list(exog_cols) if exog_cols else list(VARX_CONFIG["exog_cols"])) if include_exog else []
    )
    is_canon = is_canonical_selection(name, endog_cols, use_exog_for_check, train_end_str)
    adaptive_mode = bool(auto_adapt and not is_canon)

    seed_preds: List[np.ndarray] = []
    seed_covs: List[np.ndarray] = []
    seed_records: List[Dict[str, Any]] = []
    ckpt_paths: List[str] = []
    actual_in_size: Optional[int] = None
    actual_n_params: Optional[int] = None
    extra_model: Any = None
    rep_history: Optional[pd.DataFrame] = None
    ols_diagnostics: Dict[str, Any] = {}
    order_selection_df: Optional[pd.DataFrame] = None
    epochs_run = int(hp.get("epochs", 10))
    best_epochs_list: List[int] = []

    if name == "VAR":
        trend = str(hp.get("trend", VAR_CONFIG["trend"]))
        if adaptive_mode:
            _step(0.15, "[1/4] Đang chọn bậc trễ p bằng 5-Fold RO-CV trên tập Train...")
            var_rocv_cfg = {
                "date_col": date_col,
                "endog_cols": list(endog_cols),
                "imputed_flag_cols": imp_cols,
                "train_end": train_end_str,
                "l_max": int(l_max),
                "trend": trend,
                "p_candidates": list(VAR_CONFIG.get("p_candidates", [1, 2, 3, 4, 5])),
                "rocv_n_folds": 5,
                "rocv_val_days": 200,
                "val_frac": float(hp.get("val_frac", 0.15)),
            }
            p_lag, order_selection_df = select_var_order_rocv(df_src, var_rocv_cfg)
            best_row = order_selection_df.iloc[0]
            _emit(f"[RO-CV Adaptive] Đã chọn p={p_lag} (RO-CV Val RMSE={float(best_row['rocv_rmse_mean']):,.2f})")
            config_id = f"P{p_lag}_AdaptiveROCV"
        else:
            p_lag = int(hp.get("p", 2))
            config_id = hp.get("config_id") or f"P{p_lag}_CausalMasked"

        _step(0.25, "[1/4] Chuẩn bị chuỗi Simple Return nhân quả & mặt nạ obs_mask...")
        sp = build_var_ols_split(
            df_src=df_src,
            date_col=date_col,
            endog_cols=list(endog_cols),
            imp_cols=imp_cols,
            train_end=train_end_str,
            l_max=int(l_max),
            p=p_lag,
        )
        _emit(
            f"[1/4] Dữ liệu nhân quả: train={sp['n_train']} ngày, test={sp['n_test']} ngày, "
            f"K={len(endog_cols)} tỉnh, obs_cells={int(sp['eval_obs_mask'].sum())}"
        )

        _step(0.55, f"[2/4] Ước lượng Masked OLS cho VAR(p={p_lag})...")
        mdl = VARModel(p=p_lag, trend=trend).fit(
            sp["Y_fit_df"], Y_lag_train=sp["Y_fit_lags_df"], sample_weight=sp["fit_weight"]
        )
        _emit(f"[2/4] Masked OLS: VAR(p={p_lag}), {mdl.n_params} tham số ({mdl.n_params // mdl.K}/phương trình)")

        _step(0.75, "[3/4] Kiểm tra điều kiện ổn định hệ (Companion Matrix)...")
        _step(0.95, "[4/4] Dự báo Rolling 1-Step Out-of-Sample & tổng hợp...")
        pred_ret = mdl.forecast_rolling(sp["Y_eval_df"], sp["Y_fit_lags_df"]).to_numpy(dtype=np.float64)
        te_dates = sp["eval_dates"]
        te_lvl = sp["eval_level"]
        te_anc = sp["eval_anchor"]
        te_obs = sp["eval_obs_mask"]
        ens_pred = te_anc * (1.0 + pred_ret)
        seed_preds = [ens_pred]
        actual_n_params = int(mdl.n_params)
        extra_model = mdl

        Z_tr, y_tr = mdl._build_lags(sp["Y_fit_lags_df"].to_numpy(float), sp["Y_fit_df"].to_numpy(float))
        sw_tr = sp["fit_weight"][p_lag:]
        ols_diagnostics = _build_ols_diagnostics(
            "VAR", mdl, Z_tr, y_tr, sw_tr, provs, te_lvl, ens_pred, te_anc, te_obs, p_lag=p_lag
        )
        _emit(
            f"[3/4] Ổn định hệ: max|λ|={ols_diagnostics['max_companion_eig']:.4f} "
            f"({'STABLE' if ols_diagnostics['is_stable'] else 'UNSTABLE'})"
        )
        for eq in ols_diagnostics["equations"]:
            _emit(
                f"  · {eq['province']}: n_tr={eq['n_obs_train']}, R2_in={eq['r2_insample']:.4f} | "
                f"RMSE={eq['test_rmse']:,.2f}, DA={eq['test_da']:.1f}%"
            )
        seed_records.append({"seed": 0, **compute_point_metrics_full(te_lvl, ens_pred, te_anc, te_obs)})

    elif name == "VARX":
        penalty = str(hp.get("penalty", VARX_CONFIG["penalty"]))
        alpha = float(hp.get("alpha", VARX_CONFIG["alpha"]))
        trend = str(hp.get("trend", VARX_CONFIG["trend"]))
        exog_lag_mode = str(hp.get("exog_lag_mode", VARX_CONFIG["exog_lag_mode"]))
        use_exog = list(exog_cols) if exog_cols else list(VARX_CONFIG["exog_cols"])

        if adaptive_mode:
            _step(0.15, "[1/4] Đang chọn bậc (p, q) bằng 5-Fold RO-CV trên tập Train...")
            varx_rocv_cfg = {
                "date_col": date_col,
                "endog_cols": list(endog_cols),
                "exog_cols": use_exog,
                "imputed_flag_cols": imp_cols,
                "train_end": train_end_str,
                "l_max": int(l_max),
                "penalty": penalty,
                "alpha": alpha,
                "trend": trend,
                "exog_lag_mode": exog_lag_mode,
                "p_candidates": list(VARX_CONFIG.get("p_candidates", [1, 2, 3, 4])),
                "q_candidates": list(VARX_CONFIG.get("q_candidates", [1, 2, 3, 4])),
                "rocv_n_folds": 5,
                "rocv_val_days": 200,
                "val_frac": float(hp.get("val_frac", 0.15)),
            }
            p_lag, q_lag, order_selection_df = select_varx_order_rocv(df_src, varx_rocv_cfg)
            best_row = order_selection_df.iloc[0]
            _emit(f"[RO-CV Adaptive] Đã chọn (p={p_lag}, q={q_lag}) (RO-CV Val RMSE={float(best_row['rocv_rmse_mean']):,.2f})")
            config_id = f"P{p_lag}_Q{q_lag}_AdaptiveROCV"
        else:
            p_lag = int(hp.get("p", 4))
            q_lag = int(hp.get("q", 2))
            config_id = hp.get("config_id") or f"P{p_lag}_Q{q_lag}_CausalMasked"

        _step(0.25, "[1/4] Chuẩn bị chuỗi Simple Return nhân quả & biến ngoại sinh...")
        sp = build_varx_ols_split(
            df_src=df_src,
            date_col=date_col,
            endog_cols=list(endog_cols),
            exog_cols=use_exog,
            imp_cols=imp_cols,
            train_end=train_end_str,
            l_max=int(l_max),
            p=p_lag,
            q=q_lag,
        )
        _emit(
            f"[1/4] Dữ liệu nhân quả: train={sp['n_train']} ngày, test={sp['n_test']} ngày, "
            f"K={len(endog_cols)}Y + {len(use_exog)}X, obs_cells={int(sp['eval_obs_mask'].sum())}"
        )

        _step(0.55, f"[2/4] Ước lượng Masked OLS cho VARX(p={p_lag}, q={q_lag})...")
        mdl = VARXModel(
            p=p_lag, q=q_lag, penalty=penalty, alpha=alpha, trend=trend, exog_lag_mode=exog_lag_mode
        ).fit(sp["Y_fit_df"], sp["X_fit_df"], Y_lag_train=sp["Y_fit_lags_df"], sample_weight=sp["fit_weight"])
        _emit(
            f"[2/4] Masked OLS: VARX(p={p_lag}, q={q_lag}), {mdl.n_params} tham số "
            f"({mdl.n_params // mdl.K}/phương trình)"
        )

        _step(0.75, "[3/4] Kiểm tra điều kiện ổn định hệ & trọng số ngoại sinh...")
        _step(0.95, "[4/4] Dự báo Rolling 1-Step Out-of-Sample & tổng hợp...")
        pred_ret = mdl.forecast_rolling(
            sp["Y_eval_df"], sp["X_eval_df"], sp["Y_fit_lags_df"], sp["X_fit_df"]
        ).to_numpy(dtype=np.float64)
        te_dates = sp["eval_dates"]
        te_lvl = sp["eval_level"]
        te_anc = sp["eval_anchor"]
        te_obs = sp["eval_obs_mask"]
        ens_pred = te_anc * (1.0 + pred_ret)
        seed_preds = [ens_pred]
        actual_n_params = int(mdl.n_params)
        extra_model = mdl

        Z_tr, y_tr, max_lag = mdl._build_features(sp["Y_fit_lags_df"].to_numpy(float), sp["X_fit_df"].to_numpy(float))
        sw_tr = sp["fit_weight"][max_lag:]
        ols_diagnostics = _build_ols_diagnostics(
            "VARX", mdl, Z_tr, y_tr, sw_tr, provs, te_lvl, ens_pred, te_anc, te_obs,
            p_lag=p_lag, q_lag=q_lag, exog_cols=use_exog,
        )
        _emit(
            f"[3/4] Ổn định AR: max|λ|={ols_diagnostics['max_companion_eig']:.4f} "
            f"({'STABLE' if ols_diagnostics['is_stable'] else 'UNSTABLE'})"
        )
        for eq in ols_diagnostics["equations"]:
            _emit(
                f"  · {eq['province']}: n_tr={eq['n_obs_train']}, R2_in={eq['r2_insample']:.4f} | "
                f"RMSE={eq['test_rmse']:,.2f}, DA={eq['test_da']:.1f}%"
            )
        seed_records.append({"seed": 0, **compute_point_metrics_full(te_lvl, ens_pred, te_anc, te_obs)})

    elif name == "LSTM":
        cfg = copy.deepcopy(LSTM_CONFIG)
        cfg.update(hp)
        p_lag = int(hp["p"]) if hp.get("p") is not None else None
        if p_lag is not None:
            cfg["seq_len"] = p_lag
        if adaptive_mode:
            epochs_run = int(hp.get("dynamic_max_epochs", 60))
            full_fit_flag = False
            fixed_epochs_flag = False
            constant_lr_flag = False
            val_frac_val = float(hp.get("val_frac", 0.15))
            es_pat = int(hp.get("dynamic_patience", 12))
            config_id = f"L{cfg['seq_len']}_H{cfg['hidden']}_AdaptiveES"
        else:
            epochs_run = int(hp.get("epochs", 10))
            full_fit_flag = True
            fixed_epochs_flag = True
            constant_lr_flag = True
            val_frac_val = 0.15
            es_pat = cfg.get("early_stop_patience", 15)
            config_id = cfg.get("config_id") or f"L{cfg['seq_len']}_H{cfg['hidden']}_CausalMasked"

        cfg.update({
            "date_col": date_col,
            "endog_cols": list(endog_cols),
            "imputed_flag_cols": imp_cols,
            "province_labels": provs,
            "train_end": train_end_str,
            "l_max": int(l_max),
            "epochs": epochs_run,
            "constant_lr": constant_lr_flag,
            "fixed_epochs": fixed_epochs_flag,
            "early_stop_patience": es_pat,
        })
        seed_list = [int(s) for s in (seeds or cfg.get("seeds") or DEFAULT_SEEDS)]
        ts = build_lstm_train_test_tensors(
            df_src=df_src,
            date_col=date_col,
            endog_cols=list(endog_cols),
            imp_cols=imp_cols,
            train_end=train_end_str,
            l_max=int(l_max),
            window=int(cfg["seq_len"]),
            val_frac=val_frac_val,
            full_fit=full_fit_flag,
        )
        te_dates = pd.to_datetime(ts["eval_dates"])
        te_lvl = ts["eval_level"]
        te_anc = ts["eval_anchor"]
        te_obs = ts["eval_obs_mask"]
        actual_in_size = int(ts["input_dim"])
        mode_tag = (
            f"[Adaptive Val Early-Stopping · max_ep={epochs_run}, pat={es_pat}]"
            if adaptive_mode
            else f"[RO-CV Locked · Fixed Epochs={epochs_run}]"
        )
        _emit(
            f"{mode_tag} LSTM (L={cfg['seq_len']}, H={cfg['hidden']}, K={len(endog_cols)}, "
            f"train={ts['n_train']}, val={ts['n_val']}, test={ts['n_test']}, obs_cells={int(te_obs.sum())}, seeds={seed_list})"
        )

        ckpt_dir = Path("data/results/checkpoints") / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        seed_histories: List[pd.DataFrame] = []
        for idx_s, sd in enumerate(seed_list, 1):
            cp = ckpt_dir / f"seed_{sd}.pt"

            def _ep_cb(ep: int, tot_ep: int, tr_mse: float, _idx: int = idx_s, _sd: int = sd) -> None:
                frac = ((_idx - 1) + ep / max(1, tot_ep)) / max(1, len(seed_list))
                _step(frac, f"Seed {_idx}/{len(seed_list)} ({_sd}) · Epoch {ep}/{tot_ep} · train_mse={tr_mse:.4f}")
                if ep == 1 or ep % 5 == 0 or ep == tot_ep:
                    _emit(f"    [Seed {_sd}] Ep {ep}/{tot_ep}: train_masked_mse={tr_mse:.4f}")

            r_s = fit_eval_lstm_seed(ts, cfg, sd, ckpt_path=cp, epoch_cb=_ep_cb)
            ckpt_paths.append(cp.as_posix())
            actual_n_params = int(r_s["n_params"])
            best_epochs_list.append(int(r_s["best_epoch"]))
            seed_preds.append(r_s["eval_pred"])
            hist_df = r_s.get("history_df")
            if hist_df is not None and not hist_df.empty:
                hcols = [c for c in ["epoch", "train_masked_mse", "val_obs_RMSE"] if c in hist_df.columns]
                seed_histories.append(hist_df[hcols])
            pm_s = compute_point_metrics_full(te_lvl, r_s["eval_pred"], te_anc, te_obs)
            seed_records.append({"seed": sd, **pm_s})
            if idx_s == 1:
                extra_model = r_s["net"]
            _emit(
                f"  Seed {idx_s}/{len(seed_list)} ({sd}, best_ep={r_s['best_epoch']}, params={actual_n_params}): "
                f"RMSE={pm_s['obs_RMSE']:,.2f}, MAE={pm_s['obs_MAE']:,.2f}, DA={pm_s['obs_DA']:.2f}%"
            )
        if seed_histories:
            rep_history = pd.concat(seed_histories, ignore_index=True).groupby("epoch", as_index=False).mean()
        ens_pred = np.mean(np.stack(seed_preds, axis=0), axis=0)

    elif name in ("DeepVAR", "DeepVARX", "DeepVARX_ImpNoise"):
        base_cfg = DEEPVAR_CONFIG if name == "DeepVAR" else DEEPVARX_CONFIG
        cfg = copy.deepcopy(base_cfg)
        cfg.update(hp)
        use_exog = (list(exog_cols) if exog_cols else list(DEEPVARX_CONFIG["exog_cols"])) if include_exog else []
        p_lag = int(hp["p"]) if hp.get("p") is not None else None
        q_lag = int(hp["q"]) if (include_exog and hp.get("q") is not None and int(hp["q"]) > 0) else None
        if p_lag is not None:
            cfg["seq_len"] = p_lag if q_lag is None else max(p_lag, q_lag)
        rank_eff = 0 if len(endog_cols) <= 1 else min(int(cfg.get("rank", 2)), len(endog_cols))

        if adaptive_mode:
            epochs_run = int(hp.get("dynamic_max_epochs", 60))
            full_fit_flag = False
            fixed_epochs_flag = False
            constant_lr_flag = False
            val_frac_val = float(hp.get("val_frac", 0.15))
            es_pat = int(hp.get("dynamic_patience", 12))
            config_id = f"L{cfg['seq_len']}_H{cfg['hidden']}_R{rank_eff}_AdaptiveES"
        else:
            epochs_run = int(hp.get("epochs", 10))
            full_fit_flag = True
            fixed_epochs_flag = True
            constant_lr_flag = True
            val_frac_val = 0.15
            es_pat = cfg.get("early_stop_patience", 18)
            config_id = cfg.get("config_id") or f"GaussianVecLSTM_Faithful_L{cfg['seq_len']}_H{cfg['hidden']}"

        cfg.update({
            "model_name": name,
            "date_col": date_col,
            "endog_cols": list(endog_cols),
            "imputed_flag_cols": imp_cols,
            "exog_cols": use_exog,
            "province_labels": provs,
            "train_end": train_end_str,
            "l_max": int(l_max),
            "rank": rank_eff,
            "epochs": epochs_run,
            "constant_lr": constant_lr_flag,
            "fixed_epochs": fixed_epochs_flag,
            "early_stop_patience": es_pat,
            "use_imp_noise": use_imp_noise,
        })
        seed_list = [int(s) for s in (seeds or cfg.get("seeds") or DEFAULT_SEEDS)]
        ts = build_faithful_tensors(
            df_src=df_src,
            date_col=date_col,
            endog_cols=list(endog_cols),
            imp_cols=imp_cols,
            train_end=train_end_str,
            exog_cols=use_exog,
            l_max=int(l_max),
            seq_len=int(cfg["seq_len"]),
            val_frac=val_frac_val,
            full_fit=full_fit_flag,
        )
        if p_lag is not None or q_lag is not None:
            ts = _apply_lag_masks(ts, n_endog=len(endog_cols), p_endog=p_lag, q_exog=q_lag)
        te_dates = pd.to_datetime(ts["test"]["target_dates"])
        te_lvl = ts["test"]["target_level"]
        te_anc = ts["test"]["anchor_level"]
        te_obs = ts["test"]["obs_mask"]
        actual_in_size = int(ts["input_size"])
        mode_tag = (
            f"[Adaptive Val Early-Stopping · max_ep={epochs_run}, pat={es_pat}]"
            if adaptive_mode
            else f"[RO-CV Locked · Fixed Epochs={epochs_run}]"
        )
        _emit(
            f"{mode_tag} {name} (L={cfg['seq_len']}, H={cfg['hidden']}, K={len(endog_cols)}, X={len(use_exog)}, "
            f"rank={rank_eff}, imp_noise={use_imp_noise}, train={ts['subtrain']['n_samples']}, "
            f"val={ts['val']['n_samples']}, test={ts['test']['n_samples']}, obs_cells={int(te_obs.sum())}, seeds={seed_list})"
        )

        ckpt_dir = Path("data/results/checkpoints") / name
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        seed_histories = []
        for idx_s, sd in enumerate(seed_list, 1):
            cp = ckpt_dir / f"seed_{sd}.pt"

            def _ep_cb(ep: int, tot_ep: int, tr_mse: float, tr_nll: float, _idx: int = idx_s, _sd: int = sd) -> None:
                frac = ((_idx - 1) + ep / max(1, tot_ep)) / max(1, len(seed_list))
                _step(
                    frac,
                    f"Seed {_idx}/{len(seed_list)} ({_sd}) · Epoch {ep}/{tot_ep} · "
                    f"train_mse={tr_mse:.4f} · train_nll={tr_nll:.4f}",
                )
                if ep == 1 or ep % 5 == 0 or ep == tot_ep:
                    _emit(f"    [Seed {_sd}] Ep {ep}/{tot_ep}: train_mse={tr_mse:.4f}, train_nll={tr_nll:.4f}")

            r_s = fit_eval_faithful_seed(
                ts, cfg, sd, ckpt_path=cp, use_imp_noise=use_imp_noise, progress_cb=None, epoch_cb=_ep_cb
            )
            ckpt_paths.append(cp.as_posix())
            actual_n_params = int(r_s["n_params"])
            best_epochs_list.append(int(r_s["best_epoch"]))
            seed_preds.append(r_s["eval_pred"])
            seed_covs.append(r_s["eval_cov"])
            hist_df = r_s.get("history_df")
            if hist_df is not None and not hist_df.empty:
                hcols = [c for c in ["epoch", "train_mse", "train_nll", "val_obs_RMSE"] if c in hist_df.columns]
                seed_histories.append(hist_df[hcols])
            pm_s = compute_point_metrics_full(te_lvl, r_s["eval_pred"], te_anc, te_obs)
            seed_records.append({"seed": sd, **pm_s})
            if idx_s == 1:
                extra_model = r_s["net"]
            _emit(
                f"  Seed {idx_s}/{len(seed_list)} ({sd}, best_ep={r_s['best_epoch']}, params={actual_n_params}): "
                f"RMSE={pm_s['obs_RMSE']:,.2f}, MAE={pm_s['obs_MAE']:,.2f}, DA={pm_s['obs_DA']:.2f}%"
            )
        if seed_histories:
            rep_history = pd.concat(seed_histories, ignore_index=True).groupby("epoch", as_index=False).mean()
        ens_pred = np.mean(np.stack(seed_preds, axis=0), axis=0)
    else:
        raise ValueError(f"Unsupported model name: {name}")

    ens_pm = compute_point_metrics_full(te_lvl, ens_pred, te_anc, te_obs)
    by_df = compute_province_metrics(te_lvl, ens_pred, te_anc, te_obs, provs)
    yearly_df = compute_yearly_breakdown(
        te_dates, te_lvl, ens_pred, te_anc, te_obs,
        means_list=seed_preds if is_prob else None,
        covs_list=seed_covs if is_prob else None,
        tau=1.0,
    )

    avg_metrics = {
        "RMSE": float(ens_pm["obs_RMSE"]),
        "MAE": float(ens_pm["obs_MAE"]),
        "MAPE (%)": float(ens_pm["obs_MAPE"]),
        "sMAPE (%)": float(by_df["sMAPE (%)"].mean()),
        "R²": float(by_df["R²"].mean()),
        "R2_ret": float(ens_pm["R2_ret"]),
        "Skill_RMSE (%)": float(ens_pm["Skill_RMSE_pct"]),
        "Đúng hướng (%)": float(ens_pm["obs_DA"]),
        "all_RMSE": float(ens_pm["all_RMSE"]),
    }

    def _agg(rows: List[Dict[str, Any]], key: str) -> tuple[float, float]:
        vals = [float(r[key]) for r in rows]
        mean_v = float(np.mean(vals))
        std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        return mean_v, std_v

    rmse_m, rmse_s = _agg(seed_records, "obs_RMSE")
    mae_m, mae_s = _agg(seed_records, "obs_MAE")
    mape_m, mape_s = _agg(seed_records, "obs_MAPE")
    da_m, da_s = _agg(seed_records, "obs_DA")
    r2ret_m, r2ret_s = _agg(seed_records, "R2_ret")
    skill_m, _ = _agg(seed_records, "Skill_RMSE_pct")

    seed_summary: Dict[str, Any] = {
        "n_seeds": len(seed_records),
        "mode": "canonical" if is_canon else "adaptive",
        "RMSE_mean": rmse_m,
        "RMSE_std": rmse_s,
        "MAE_mean": mae_m,
        "MAE_std": mae_s,
        "MAPE_mean": mape_m,
        "MAPE_std": mape_s,
        "DA_mean": da_m,
        "DA_std": da_s,
        "R2_ret_mean": r2ret_m,
        "R2_ret_std": r2ret_s,
        "Skill_RMSE_mean": skill_m,
        "n_eval_obs_cells": int(te_obs.sum()),
    }
    if actual_n_params is not None:
        seed_summary["n_params"] = actual_n_params
    if best_epochs_list:
        seed_summary["seeds"] = [int(r["seed"]) for r in seed_records]
        seed_summary["epochs"] = epochs_run
        seed_summary["best_epochs"] = best_epochs_list
        seed_summary["input_size"] = actual_in_size
        seed_summary["checkpoints"] = ckpt_paths

    ensemble_metrics: Dict[str, Any] = {}
    if len(seed_preds) > 1:
        ensemble_metrics = {
            "n_seeds": len(seed_preds),
            "epochs": epochs_run,
            "RMSE": float(ens_pm["obs_RMSE"]),
            "MAE": float(ens_pm["obs_MAE"]),
            "MAPE (%)": float(ens_pm["obs_MAPE"]),
            "R2_ret": float(ens_pm["R2_ret"]),
            "Skill_RMSE (%)": float(ens_pm["Skill_RMSE_pct"]),
            "Đúng hướng (%)": float(ens_pm["obs_DA"]),
        }

    ens_std = None
    prob_summary: Dict[str, Any] = {}
    pred_dist_payload: Optional[Dict[str, Any]] = None
    if is_prob and seed_covs:
        ens_var_diag = np.mean(
            [np.diagonal(c, axis1=1, axis2=2) + (m - ens_pred) ** 2 for m, c in zip(seed_preds, seed_covs)],
            axis=0,
        )
        ens_std = np.sqrt(np.maximum(ens_var_diag, 1e-12))
        full = te_obs.all(axis=1)
        prob_all = evaluate_mixture_probabilistic(te_lvl, seed_preds, seed_covs, te_obs, tau=1.0, n_samples=200)
        if np.any(full):
            prob4 = evaluate_mixture_probabilistic(
                te_lvl[full], [p[full] for p in seed_preds], [c[full] for c in seed_covs],
                te_obs[full], tau=1.0, n_samples=200,
            )
        else:
            prob4 = prob_all
        prob_summary = {
            "tau": 1.0,
            "target_dim": int(len(endog_cols)),
            "Joint_NLL_4D": float(prob4["joint_nll_full_days"]),
            "Energy_Score_4D": float(prob4["energy_score"]),
            "Coverage_90_pct": float(prob_all["coverage_90_pct"]),
            "Marginal_NLL": float(prob_all["marginal_nll"]),
            "Energy_Score_all_days": float(prob_all["energy_score"]),
            "Width_90_vnd": float(prob_all["width_90_vnd"]),
            "Winkler_90_vnd": float(prob_all["winkler_90_vnd"]),
            "n_full_obs_days": int(prob4["n_full_obs_days"]),
            "n_obs_days": int(prob_all["n_obs_days"]),
            "n_obs_cells": int(prob_all["n_obs_cells"]),
        }
        pred_dist_payload = {
            "dates": np.asarray(te_dates, dtype="datetime64[D]"),
            "seeds": np.asarray([int(r["seed"]) for r in seed_records], dtype=np.int64),
            "means": np.asarray(seed_preds),
            "covariances": np.asarray(seed_covs),
        }

    frames = []
    for k, pv in enumerate(provs):
        df_k = pd.DataFrame({
            "date": te_dates,
            "province": pv,
            "y_true": te_lvl[:, k],
            "y_pred": ens_pred[:, k],
            "y_prev": te_anc[:, k],
            "is_observed": te_obs[:, k].astype(bool),
        })
        if ens_std is not None:
            df_k["y_std"] = ens_std[:, k]
            df_k["pi90_lo"] = ens_pred[:, k] - Z_90 * ens_std[:, k]
            df_k["pi90_hi"] = ens_pred[:, k] + Z_90 * ens_std[:, k]
        frames.append(df_k)
    pred_df = pd.concat(frames, ignore_index=True)

    naive_m = compute_point_metrics_full(te_lvl, te_anc, te_anc, te_obs)
    naive_out = {
        "RMSE": float(naive_m["obs_RMSE"]),
        "MAE": float(naive_m["obs_MAE"]),
        "MAPE (%)": float(naive_m["obs_MAPE"]),
        "sMAPE (%)": float(metrics(te_lvl[te_obs], te_anc[te_obs])["sMAPE (%)"]),
        "R²": float(metrics(te_lvl[te_obs], te_anc[te_obs])["R²"]),
        "R2_ret": float(naive_m["R2_ret"]),
    }

    yearly_records = yearly_df.to_dict(orient="records")
    for row in yearly_records:
        if "year" in row:
            row["year"] = int(row["year"])

    return {
        "scope": "wide",
        "mode": "canonical" if is_canon else "adaptive",
        "feats": list(endog_cols[1:] + (exog_cols if include_exog else [])),
        "hp": hp,
        "config_id": str(config_id),
        "representation": "simple_return",
        "model": extra_model,
        "pred": pred_df,
        "by_prov": by_df,
        "metrics": avg_metrics,
        "naive_metrics": naive_out,
        "seed_summary": seed_summary,
        "ensemble_metrics": ensemble_metrics,
        "yearly_metrics": yearly_records,
        "prob_metrics": prob_summary,
        "ols_diagnostics": ols_diagnostics,
        "order_selection_df": order_selection_df,
        "predictive_distribution": pred_dist_payload,
        "history": rep_history,
        "seconds": float(time.perf_counter() - t0),
    }
