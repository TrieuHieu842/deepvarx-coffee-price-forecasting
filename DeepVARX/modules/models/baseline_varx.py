"""Baseline tuyến tính: VAR (không X), VARX (có X), VARX-L (VARX + phạt Lasso/Ridge).
Cài đặt kết nối trực tiếp với utils.var_model (VARModel) và utils.varx_model (VARXModel).
Dự báo 1 bước (rolling one-step-ahead) trên đoạn TEST, rồi quy đổi về mức giá gốc."""
from __future__ import annotations

import numpy as np
import pandas as pd

from modules.data_utils import compute_d_map, reconstruct_level, selective_difference
from utils.var_model import VARModel
from utils.varx_model import VARXModel


def _design(endog: np.ndarray, exog: np.ndarray | None, p: int, q: int, m: int,
            direct_exog: np.ndarray | None = None):
    T = endog.shape[0]
    cols = [endog[m - k:T - k] for k in range(1, p + 1)]
    if exog is not None and q > 0:
        cols += [exog[m - k:T - k] for k in range(1, q + 1)]
    if direct_exog is not None and direct_exog.shape[1] > 0:
        cols.append(direct_exog[m:])
    return np.hstack(cols), endog[m:]


def select_order(endog: np.ndarray, exog: np.ndarray | None, rows_end: int, max_p: int, max_q: int,
                 criterion: str = "AIC", direct_exog: np.ndarray | None = None) -> tuple[pd.DataFrame, tuple[int, int]]:
    """Lưới (p,q) chọn theo AIC/BIC trên mẫu chung (hỗ trợ ECT_{t-1} cố định 1 trễ)."""
    m = max(max_p, max_q if exog is not None else 0)
    ne = endog.shape[1]
    nx = 0 if exog is None else exog.shape[1]
    nd = 0 if direct_exog is None else direct_exog.shape[1]
    rows = []
    d_tr = direct_exog[:rows_end] if direct_exog is not None else None
    for p in range(1, max_p + 1):
        for q in (range(1, max_q + 1) if exog is not None else [0]):
            X, Y = _design(endog[:rows_end], exog[:rows_end] if exog is not None else None, p, q, m, d_tr)
            Z = np.column_stack([np.ones(len(X)), X])
            beta, *_ = np.linalg.lstsq(Z, Y, rcond=None)
            res = Y - Z @ beta
            N = len(Y)
            sigma = np.atleast_2d(np.cov(res.T, bias=True))
            k = ne * (1 + ne * p + nx * q + nd)
            pen = 2 * k if criterion == "AIC" else k * np.log(N)
            rows.append({"p": p, "q": q, criterion: N * np.log(np.linalg.det(sigma) + 1e-300) + pen})
    grid = pd.DataFrame(rows).sort_values(criterion).reset_index(drop=True)
    best = (int(grid.loc[0, "p"]), int(grid.loc[0, "q"]))
    return grid, best


def _fit_and_forecast_linear(endog: np.ndarray, exog: np.ndarray | None, endog_names: list[str],
                             exog_names: list[str], rows_end: int, p: int, q: int,
                             lasso_alpha: float | None,
                             direct_exog: np.ndarray | None = None,
                             direct_names: list[str] | None = None):
    """Huấn luyện VARModel hoặc VARXModel (có hỗ trợ ECT_{t-1} 1 trễ) trên [:rows_end] và dự báo rolling 1 bước."""
    has_x = exog is not None and exog.shape[1] > 0 and q > 0
    has_d = direct_exog is not None and direct_exog.shape[1] > 0
    if not has_x and not has_d:
        mdl = VARModel(lags=p, trend="c")
        tr_df = pd.DataFrame(endog[:rows_end], columns=endog_names)
        te_df = pd.DataFrame(endog[rows_end:], columns=endog_names)
        mdl.fit(tr_df)
        pred_mat = mdl.forecast_rolling(te_df, tr_df).to_numpy(float)
        return pred_mat, mdl

    penalty = "lasso" if (lasso_alpha is not None and lasso_alpha > 0) else "none"
    alpha = float(lasso_alpha) if lasso_alpha is not None else 0.0
    mdl = VARXModel(p=p, q=(max(1, q) if has_x else 0), penalty=penalty, alpha=alpha, trend="c", exog_lag_mode="past_only")
    tr_y = pd.DataFrame(endog[:rows_end], columns=endog_names)
    te_y = pd.DataFrame(endog[rows_end:], columns=endog_names)
    tr_x = pd.DataFrame(exog[:rows_end], columns=exog_names) if has_x else None
    te_x = pd.DataFrame(exog[rows_end:], columns=exog_names) if has_x else None
    tr_d = direct_exog[:rows_end] if has_d else None
    te_d = direct_exog[rows_end:] if has_d else None
    mdl.fit(tr_y, tr_x, D_train=tr_d, direct_names=direct_names)
    pred_mat = mdl.forecast_rolling(te_y, te_x, tr_y, tr_x, test_D=te_d).to_numpy(float)
    return pred_mat, mdl


def run_varx(df_levels: pd.DataFrame, target: str, exog_cols: list[str], d: int, train_n: int, p: int, q: int,
             lasso_alpha: float | None = None, d_map: dict[str, int] | None = None) -> dict:
    """Chạy VAR/VARX/VARX-L trên dữ liệu đã dừng hoá theo d_i từng biến, trả về dự báo TEST ở mức giá gốc."""
    cols = [target] + list(exog_cols)
    eff_map = d_map or compute_d_map(df_levels.iloc[:train_n], cols, max_d=d)
    data_d, off = selective_difference(df_levels[cols], eff_map, default_d=d)
    endog = data_d[[target]].to_numpy(float)
    exog = data_d[exog_cols].to_numpy(float) if exog_cols else None
    rows_end = train_n - off

    lvl = df_levels[target].to_numpy(float)
    gi = np.arange(rows_end, len(endog)) + off

    if exog is None or exog.shape[1] == 0:
        pred_mat, mdl = _fit_and_forecast_linear(endog, None, [target], [], rows_end, p, q, lasso_alpha)
        imp = None
        n_params = p + 1
    else:
        pred_mat, mdl = _fit_and_forecast_linear(endog, exog, [target], list(exog_cols), rows_end, p, q, lasso_alpha)
        imp = mdl.exog_importance()
        n_params = len(mdl.feature_names) if mdl.feature_names else (p + q * len(exog_cols) + 1)

    y_pred = reconstruct_level(lvl, gi, eff_map.get(target, d), pred_mat[:, 0])
    return {
        "index": df_levels.index[gi],
        "y_true": lvl[gi],
        "y_pred": y_pred,
        "n_params": int(n_params),
        "model": mdl,
        "exog_importance": imp,
    }


def run_local_pkg(g: pd.DataFrame, date_col: str, target: str, feats: list[str], d: int, p: int, q: int,
                  lasso_alpha: float | None = None, ect_rank: int = 0, k_ar_diff: int = 2,
                  levels_input: bool = False, endog_cols: list[str] | None = None,
                  shrinkage: float = 1.0, d_map: dict[str, int] | None = None, **kwargs):
    """Chạy VAR/VARX/VARX-L (hoặc VECM/VECM-X khi ect_rank > 0) cho MỘT tỉnh."""
    if endog_cols is None and "endog_cols" in kwargs:
        endog_cols = kwargs["endog_cols"]
    from modules.stat_tests import johansen_beta

    g = g.sort_values(date_col).reset_index(drop=True)
    endog_names = [c for c in endog_cols if c in g.columns] if endog_cols else [target]
    if not endog_names:
        endog_names = [target]
    exog_names = [c for c in feats if c in g.columns and c not in endog_names]
    cols = endog_names + exog_names
    is_tr = g["split"].to_numpy() == "train"
    if levels_input:
        eff_map = d_map or compute_d_map(g.loc[is_tr], cols, max_d=d)
        dd_df, off = selective_difference(g[cols], eff_map, default_d=d)
        dd = dd_df.to_numpy(float)
    else:
        eff_map = d_map or {c: (d if c in endog_names else 0) for c in cols}
        dd, off = g[cols].to_numpy(float), 0

    split = g["split"].to_numpy()[off:]
    n, rows_end = len(dd), int((split == "train").sum())
    endog = dd[:, :len(endog_names)]
    exog = dd[:, len(endog_names):] if exog_names else None

    ect_lag1, ect_names = None, None
    if ect_rank > 0 and len(endog_names) >= 2:
        # Chuẩn Johansen: CHỈ ước lượng đồng liên kết trên các chuỗi nội sinh Y (I(1)) và lấy 1 trễ t-1
        y_lev = g[endog_names].to_numpy(float)
        beta = johansen_beta(y_lev[:rows_end + off], ect_rank, k_ar_diff)
        ect_all = y_lev @ beta
        ect_lag1 = ect_all[off - 1 : -1] if off > 0 else ect_all
        ect_names = [f"ECT_{r+1}" for r in range(ect_lag1.shape[1])]

    lvl = g["y_level"].to_numpy(float)
    pred_mat, mdl = _fit_and_forecast_linear(endog, exog, endog_names, exog_names, rows_end, p, q, lasso_alpha,
                                             direct_exog=ect_lag1, direct_names=ect_names)
    gi = np.arange(rows_end, n) + off
    y_d = eff_map.get(target, d)
    y_pred = reconstruct_level(lvl, gi, y_d, pred_mat[:, 0])

    y_prev_arr = lvl[gi - 1]
    if shrinkage is not None and 0.0 < float(shrinkage) < 1.0:
        y_pred = y_prev_arr + float(shrinkage) * (y_pred - y_prev_arr)

    out = pd.DataFrame({
        "date": g[date_col].to_numpy()[gi],
        "y_true": lvl[gi],
        "y_pred": y_pred,
        "y_prev": y_prev_arr,
    })
    return out, mdl


def run_wide_pkg(pkg_df: pd.DataFrame, y_levels_df: pd.DataFrame, date_col: str, endog_cols: list[str],
                 feats: list[str], d: int, p: int, q: int, lasso_alpha: float | None = None,
                 ect_rank: int = 0, k_ar_diff: int = 2, levels_input: bool = False,
                 shrinkage: float = 1.0, endog_labels: dict[str, str] | None = None,
                 d_map: dict[str, int] | None = None):
    """Chạy VAR/VARX (hoặc VECM/VECM-X khi ect_rank > 0) đồng thời cho toàn bộ hệ nội sinh ở chế độ Wide."""
    from modules.stat_tests import johansen_beta

    pkg_df = pkg_df.sort_values(date_col).reset_index(drop=True)
    y_lvl_sorted = y_levels_df.sort_values(date_col).reset_index(drop=True)
    endog_names = [c for c in endog_cols if c in pkg_df.columns]
    exog_names = [c for c in feats if c in pkg_df.columns and c not in endog_names]
    cols = endog_names + exog_names
    is_tr = pkg_df["split"].to_numpy() == "train"

    if levels_input:
        eff_map = d_map or compute_d_map(pkg_df.loc[is_tr], cols, max_d=d)
        dd_df, off = selective_difference(pkg_df[cols], eff_map, default_d=d)
        dd = dd_df.to_numpy(float)
        split = pkg_df["split"].to_numpy()[off:]
        eff_dates = pkg_df[date_col].to_numpy()[off:]
    else:
        eff_map = d_map or {c: (d if c in endog_names else 0) for c in cols}
        dd, off = pkg_df[cols].to_numpy(float), 0
        split = pkg_df["split"].to_numpy()
        eff_dates = pkg_df[date_col].to_numpy()

    rows_end = int((split == "train").sum())
    endog = dd[:, :len(endog_names)]
    exog = dd[:, len(endog_names):] if exog_names else None

    date_to_idx = {pd.Timestamp(dt): idx for idx, dt in enumerate(y_lvl_sorted[date_col])}
    eff_gi = np.array([date_to_idx[pd.Timestamp(dt)] for dt in eff_dates], dtype=int)
    lvl_mat = y_lvl_sorted[endog_names].to_numpy(float)

    ect_lag1, ect_names = None, None
    if ect_rank > 0 and len(endog_names) >= 2:
        # Johansen chuẩn: CHỈ dùng 4 chuỗi giá nội sinh Y (I(1)) trên TRAIN; lấy đúng ECT_{t-1} = β^T Y_{t-1}
        tr_end_gi = int(eff_gi[rows_end - 1]) + 1
        beta = johansen_beta(lvl_mat[:tr_end_gi], ect_rank, k_ar_diff)
        prev_idx = np.maximum(eff_gi - 1, 0)
        ect_lag1 = lvl_mat[prev_idx] @ beta
        ect_names = [f"ECT_{r+1}" for r in range(ect_lag1.shape[1])]

    pred_mat, mdl = _fit_and_forecast_linear(endog, exog, endog_names, exog_names, rows_end, p, q, lasso_alpha,
                                             direct_exog=ect_lag1, direct_names=ect_names)

    test_dates = eff_dates[rows_end:]
    gi = eff_gi[rows_end:]
    lbls = endog_labels or {}

    frames = []
    for k, ecol in enumerate(endog_names):
        lvl_k = lvl_mat[:, k]
        y_pred_k = reconstruct_level(lvl_k, gi, eff_map.get(ecol, d), pred_mat[:, k])
        y_prev_k = lvl_k[gi - 1]
        if shrinkage is not None and 0.0 < float(shrinkage) < 1.0:
            y_pred_k = y_prev_k + float(shrinkage) * (y_pred_k - y_prev_k)
        frames.append(pd.DataFrame({
            "date": test_dates,
            "province": lbls.get(ecol, ecol),
            "y_true": lvl_k[gi],
            "y_pred": y_pred_k,
            "y_prev": y_prev_k,
        }))
    return pd.concat(frames, ignore_index=True), mdl
