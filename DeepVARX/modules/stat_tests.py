"""Các kiểm định thống kê cho hệ thống DeepVARX:
- Kiểm định tính dừng tích hợp: ADF, KPSS
- Phân tích tương quan: Pearson, Spearman
- Kiểm định nhân quả Granger chuẩn (OLS F-test)
- Kiểm định tự tương quan phần dư: Ljung–Box
- Kiểm định so sánh độ chính xác dự báo: Diebold–Mariano cơ bản theo từng tỉnh
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy import stats


# ----------------------------------------------------------------------------- Tương quan Pearson & Spearman
def corr_pearson_spearman(x: np.ndarray, y: np.ndarray, lag: int = 1) -> dict:
    """Tính hệ số tương quan Pearson và Spearman giữa X_{t-lag} và Y_t (lag >= 0)."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    if lag > 0:
        a, b = x[:-lag], y[lag:]
    else:
        a, b = x, y
    mask = ~(np.isnan(a) | np.isnan(b))
    a, b = a[mask], b[mask]
    if len(a) < 10 or np.std(a) == 0 or np.std(b) == 0:
        return {"pearson_r": np.nan, "pearson_p": np.nan, "spearman_r": np.nan, "spearman_p": np.nan}
    pr, pp = stats.pearsonr(a, b)
    sr, sp = stats.spearmanr(a, b)
    return {
        "pearson_r": float(pr),
        "pearson_p": float(pp),
        "spearman_r": float(sr),
        "spearman_p": float(sp),
    }


# ----------------------------------------------------------------------------- Granger Causality chuẩn (OLS F-test)
def _lag_mat(a: np.ndarray, p: int) -> np.ndarray:
    n = len(a)
    return np.column_stack([a[p - k:n - k] for k in range(1, p + 1)])


def granger_causality(y: np.ndarray, x: np.ndarray, max_lag: int = 10) -> pd.DataFrame:
    """Kiểm định nhân quả Granger chuẩn (OLS F-test). H0: các trễ của X không cải thiện dự báo Y."""
    y, x = np.asarray(y, float), np.asarray(x, float)
    rows = []
    for p in range(1, max_lag + 1):
        Y = y[p:]
        yl = _lag_mat(y, p)
        xl = _lag_mat(x, p)
        Xr = np.column_stack([np.ones(len(Y)), yl])
        Xf = np.column_stack([Xr, xl])
        br, *_ = np.linalg.lstsq(Xr, Y, rcond=None)
        bf, *_ = np.linalg.lstsq(Xf, Y, rcond=None)
        rss_r = float(np.sum((Y - Xr @ br) ** 2))
        rss_f = float(np.sum((Y - Xf @ bf) ** 2))
        df1 = p
        df2 = max(1, len(Y) - Xf.shape[1])
        denom = rss_f / df2
        F = ((rss_r - rss_f) / df1) / denom if denom > 0 else 0.0
        pv = float(stats.f.sf(max(0.0, F), df1, df2))
        rows.append((p, float(F), pv))
    return pd.DataFrame(rows, columns=["lag", "F", "p_value"])


def summarize_granger_ols(tab: pd.DataFrame, alpha: float = 0.05) -> dict:
    i = tab["p_value"].idxmin()
    return {
        "best_lag": int(tab.loc[i, "lag"]),
        "F": float(tab.loc[i, "F"]),
        "p_value": float(tab.loc[i, "p_value"]),
        "pass": bool(tab.loc[i, "p_value"] < alpha),
    }


# ----------------------------------------------------------------------------- ADF / KPSS (statsmodels)
def adf_kpss(s, alpha: float = 0.05) -> dict:
    from statsmodels.tsa.stattools import adfuller, kpss

    s = pd.Series(s).dropna().astype(float)
    if len(s) < 30 or np.isclose(float(s.std()), 0.0, atol=1e-6) or s.nunique() <= 1:
        return {"adf_p": np.nan, "kpss_p": np.nan, "stationary": False, "verdict": "Hằng số/không đủ mẫu"}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adf_p = float(adfuller(s, autolag="AIC")[1])
    except Exception:
        adf_p = np.nan
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            kpss_p = float(kpss(s, regression="c", nlags="auto")[1])
    except Exception:
        kpss_p = np.nan
    adf_ok = (adf_p == adf_p) and (adf_p < alpha)
    kpss_ok = (kpss_p == kpss_p) and (kpss_p >= alpha)
    if adf_p != adf_p and kpss_p != kpss_p:
        verdict = "Lỗi kiểm định / hằng số"
    elif adf_ok and kpss_ok:
        verdict = "Dừng"
    elif not adf_ok and not kpss_ok:
        verdict = "Không dừng"
    else:
        verdict = "Mâu thuẫn (ADF/KPSS)"
    return {"adf_p": adf_p, "kpss_p": kpss_p, "stationary": bool(adf_ok and kpss_ok), "verdict": verdict}


def integration_order(s, max_d: int = 2, alpha: float = 0.05) -> int:
    s = pd.Series(s).dropna().astype(float)
    fallback = None
    x = s.copy()
    for d in range(max_d + 1):
        if d > 0:
            x = x.diff().dropna()
        if len(x) < 30 or np.isclose(float(x.std()), 0.0, atol=1e-6) or x.nunique() <= 1:
            return d if fallback is None else fallback
        r = adf_kpss(x, alpha)
        if r["stationary"]:
            return d
        if fallback is None and r["adf_p"] == r["adf_p"] and r["adf_p"] < alpha:
            fallback = d
    return fallback if fallback is not None else max_d


# ----------------------------------------------------------------------------- Ljung-Box trên phần dư
def ljung_box(x: np.ndarray, lags: list[int]) -> pd.DataFrame:
    x = np.asarray(x, float)
    x = x - x.mean()
    n = len(x)
    denom = float(np.sum(x ** 2))
    if denom <= 0:
        return pd.DataFrame([(h, 0.0, 1.0) for h in lags], columns=["Lag", "Q (Ljung-Box)", "p-value"])
    rho = np.array([np.sum(x[k:] * x[:-k]) / denom for k in range(1, max(lags) + 1)])
    rows = []
    for h in lags:
        q = n * (n + 2) * np.sum(rho[:h] ** 2 / (n - np.arange(1, h + 1)))
        rows.append((h, float(q), float(stats.chi2.sf(q, h))))
    return pd.DataFrame(rows, columns=["Lag", "Q (Ljung-Box)", "p-value"])


# ----------------------------------------------------------------------------- Diebold–Mariano cơ bản (h = 1)
def diebold_mariano_basic(
    y_true: np.ndarray,
    y_pred_a: np.ndarray,
    y_pred_b: np.ndarray,
    loss_func: str = "mse",
) -> dict:
    """Kiểm định Diebold–Mariano cơ bản cho dự báo 1 bước (h = 1), không hiệu chỉnh HLN/HAC.
    Quy ước: d_t = L(e_B, t) - L(e_A, t) => dm_stat > 0 nghĩa là mô hình A có sai số thấp hơn mô hình B.
    """
    yt = np.asarray(y_true, float)
    ya = np.asarray(y_pred_a, float)
    yb = np.asarray(y_pred_b, float)
    mask = ~(np.isnan(yt) | np.isnan(ya) | np.isnan(yb))
    yt, ya, yb = yt[mask], ya[mask], yb[mask]
    T = len(yt)
    if T < 10:
        return {"n": T, "mean_loss_a": np.nan, "mean_loss_b": np.nan, "mean_diff": np.nan, "dm_stat": np.nan, "p_value": np.nan}

    ea, eb = yt - ya, yt - yb
    if loss_func == "mae":
        la, lb = np.abs(ea), np.abs(eb)
    else:
        la, lb = ea ** 2, eb ** 2

    d = lb - la
    mean_a = float(np.mean(la))
    mean_b = float(np.mean(lb))
    dbar = float(np.mean(d))
    var_d = float(np.var(d, ddof=1)) if T > 1 else 0.0
    if var_d <= 1e-18:
        return {"n": T, "mean_loss_a": mean_a, "mean_loss_b": mean_b, "mean_diff": dbar, "dm_stat": 0.0, "p_value": 1.0}

    dm_stat = float(dbar / np.sqrt(var_d / T))
    p_val = float(2.0 * stats.norm.sf(abs(dm_stat)))
    return {
        "n": T,
        "mean_loss_a": mean_a,
        "mean_loss_b": mean_b,
        "mean_diff": dbar,
        "dm_stat": dm_stat,
        "p_value": p_val,
    }
