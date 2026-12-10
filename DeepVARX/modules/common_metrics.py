# -*- coding: utf-8 -*-
"""Unified point, probabilistic, yearly breakdown, and calibration metrics across all 5 models."""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, special, stats

Z_90 = 1.6448536269514722  # Phi^{-1}(0.95) for two-sided 90% prediction interval
ALPHA_90 = 0.10


def _rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    y_a, yh_a = np.asarray(y, dtype=np.float64), np.asarray(yhat, dtype=np.float64)
    return float(np.sqrt(np.mean((y_a - yh_a) ** 2)))


def _mae(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y, dtype=np.float64) - np.asarray(yhat, dtype=np.float64))))


def _mape(y: np.ndarray, yhat: np.ndarray) -> float:
    y_a, yh_a = np.asarray(y, dtype=np.float64), np.asarray(yhat, dtype=np.float64)
    return float(np.mean(np.abs((y_a - yh_a) / np.where(y_a == 0, np.nan, y_a))) * 100.0)


def _smape(y: np.ndarray, yhat: np.ndarray) -> float:
    y_a, yh_a = np.asarray(y, dtype=np.float64), np.asarray(yhat, dtype=np.float64)
    denom = (np.abs(y_a) + np.abs(yh_a)) / 2.0
    mask = denom > 1e-8
    if not np.any(mask):
        return 0.0
    return float(np.mean(np.abs(y_a[mask] - yh_a[mask]) / denom[mask]) * 100.0)


def _r2_score(y: np.ndarray, yhat: np.ndarray) -> float:
    y_a, yh_a = np.asarray(y, dtype=np.float64), np.asarray(yhat, dtype=np.float64)
    ss_res = float(np.sum((y_a - yh_a) ** 2))
    ss_tot = float(np.sum((y_a - np.mean(y_a)) ** 2))
    if ss_tot < 1e-18:
        return 0.0
    return float(1.0 - ss_res / ss_tot)


def _return_r2_and_skill(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    anchor: np.ndarray,
) -> Dict[str, float]:
    """Compute return-space R^2 and RMSE/MSE Skill Score vs Naive (r_hat=0)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ya = np.asarray(anchor, dtype=np.float64)

    r_true = (yt - ya) / np.maximum(np.abs(ya), 1e-12)
    r_pred = (yp - ya) / np.maximum(np.abs(ya), 1e-12)
    r2_ret = _r2_score(r_true, r_pred)

    mse_model = float(np.mean((yt - yp) ** 2))
    mse_naive = float(np.mean((yt - ya) ** 2))
    rmse_model = math.sqrt(mse_model)
    rmse_naive = math.sqrt(mse_naive)

    skill_rmse = (1.0 - rmse_model / max(rmse_naive, 1e-12)) * 100.0
    skill_mse = (1.0 - mse_model / max(mse_naive, 1e-12)) * 100.0
    return {
        "R2_ret": float(r2_ret),
        "Skill_RMSE_pct": float(skill_rmse),
        "Skill_MSE_pct": float(skill_mse),
        "naive_RMSE": float(rmse_naive),
    }


def compute_province_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    anchor: np.ndarray,
    obs_mask: np.ndarray,
    province_labels: List[str],
) -> pd.DataFrame:
    """Compute observed-cell metrics per province."""
    rows = []
    for k, prov in enumerate(province_labels):
        mk = obs_mask[:, k]
        yt, yp, ya = y_true[mk, k], y_pred[mk, k], anchor[mk, k]
        dy_true = yt - ya
        dy_pred = yp - ya
        active = np.abs(dy_true) > 1e-9
        da = (
            float(np.mean(np.sign(dy_true[active]) == np.sign(dy_pred[active])) * 100.0)
            if active.any()
            else float("nan")
        )
        rs = _return_r2_and_skill(yt, yp, ya)
        rows.append(
            {
                "province": prov,
                "RMSE": _rmse(yt, yp),
                "MAE": _mae(yt, yp),
                "MAPE (%)": _mape(yt, yp),
                "sMAPE (%)": _smape(yt, yp),
                "R²": _r2_score(yt, yp),
                "R2_ret": rs["R2_ret"],
                "Skill_RMSE (%)": rs["Skill_RMSE_pct"],
                "Đúng hướng (%)": round(da, 1) if math.isfinite(da) else float("nan"),
                "n_obs": int(mk.sum()),
            }
        )
    return pd.DataFrame(rows)


def compute_point_metrics_full(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    anchor: np.ndarray,
    obs_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute observed-cell RMSE, MAE, MAPE (%), DA (%), R2_ret, Skill Score vs Naive (%), plus all_RMSE."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    ya = np.asarray(anchor, dtype=np.float64)
    m = np.asarray(obs_mask, dtype=bool)

    y_o = yt[m]
    p_o = yp[m]
    a_o = ya[m]
    err_obs = y_o - p_o
    err_all = (yt - yp).ravel()

    rmse_obs = float(np.sqrt(np.mean(err_obs ** 2)))
    mae_obs = float(np.mean(np.abs(err_obs)))
    mape_obs = float(np.mean(np.abs(err_obs) / np.maximum(np.abs(y_o), 1e-12)) * 100.0)
    rmse_all = float(np.sqrt(np.mean(err_all ** 2)))

    dy_true = y_o - a_o
    dy_pred = p_o - a_o
    active = np.abs(dy_true) > 1e-9
    da_obs = (
        float(np.mean(np.sign(dy_true[active]) == np.sign(dy_pred[active])) * 100.0)
        if active.any()
        else float("nan")
    )
    rs = _return_r2_and_skill(y_o, p_o, a_o)

    return {
        "n_obs": int(m.sum()),
        "n_all": int(err_all.size),
        "obs_RMSE": rmse_obs,
        "all_RMSE": rmse_all,
        "obs_MAE": mae_obs,
        "obs_MAPE": mape_obs,
        "obs_DA": da_obs,
        "R2_ret": rs["R2_ret"],
        "Skill_RMSE_pct": rs["Skill_RMSE_pct"],
        "Skill_MSE_pct": rs["Skill_MSE_pct"],
        "naive_RMSE": rs["naive_RMSE"],
    }


def daily_point_losses(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    obs_mask: np.ndarray,
    kind: str = "mse",
) -> np.ndarray:
    """Daily mean observed-cell loss L_t (only over days with >=1 observed province)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    m = np.asarray(obs_mask, dtype=bool)
    losses = []
    for t in range(len(yt)):
        if not np.any(m[t]):
            continue
        err = yt[t, m[t]] - yp[t, m[t]]
        if kind == "mse":
            losses.append(float(np.mean(err ** 2)))
        elif kind == "mae":
            losses.append(float(np.mean(np.abs(err))))
        else:
            raise ValueError(f"Unsupported kind='{kind}'")
    return np.asarray(losses, dtype=np.float64)


def daily_mixture_joint_nll(
    y_true: np.ndarray,
    means_list: Sequence[np.ndarray],
    covs_list: Sequence[np.ndarray],
    obs_mask: np.ndarray,
    tau: float = 1.0,
) -> np.ndarray:
    """Exact 4D Gaussian / Mixture Joint NLL per full-observed day."""
    yt = np.asarray(y_true, dtype=np.float64)
    m = np.asarray(obs_mask, dtype=bool)
    full_days = np.flatnonzero(np.all(m, axis=1))
    M = len(means_list)
    D = yt.shape[1]
    tau2 = float(tau) ** 2

    log_probs = np.empty((len(full_days), M), dtype=np.float64)
    for m_idx in range(M):
        mu_m = np.asarray(means_list[m_idx], dtype=np.float64)
        cov_m = np.asarray(covs_list[m_idx], dtype=np.float64) * tau2
        for i, t in enumerate(full_days):
            diff = yt[t] - mu_m[t]
            sign, logdet = np.linalg.slogdet(cov_m[t])
            if sign <= 0 or not np.isfinite(logdet):
                raise ValueError(f"Non-SPD covariance at component={m_idx}, day={t}")
            quad = float(diff.T @ np.linalg.solve(cov_m[t], diff))
            log_probs[i, m_idx] = -0.5 * (D * math.log(2.0 * math.pi) + logdet + quad)

    if M == 1:
        return -log_probs[:, 0]
    return -(special.logsumexp(log_probs, axis=1) - math.log(M))


def daily_mixture_energy_score(
    y_true: np.ndarray,
    means_list: Sequence[np.ndarray],
    covs_list: Sequence[np.ndarray],
    obs_mask: np.ndarray,
    tau: float = 1.0,
    n_samples: int = 200,
    es_seed: int = 12345,
) -> np.ndarray:
    """Unbiased Monte Carlo Energy Score per observed day (supports M=1 or M-component mixture)."""
    yt = np.asarray(y_true, dtype=np.float64)
    m = np.asarray(obs_mask, dtype=bool)
    M = len(means_list)
    tau2 = float(tau) ** 2
    rng = np.random.default_rng(int(es_seed))

    n_per = max(1, int(n_samples) // M)
    S_tot = n_per * M

    es_vals: List[float] = []
    for t in range(len(yt)):
        idx_obs = np.flatnonzero(m[t])
        if len(idx_obs) == 0:
            continue
        y_sub = yt[t, idx_obs]
        samps_parts = []
        for m_idx in range(M):
            mu_sub = np.asarray(means_list[m_idx][t, idx_obs], dtype=np.float64)
            cov_sub = np.asarray(covs_list[m_idx][t][np.ix_(idx_obs, idx_obs)], dtype=np.float64) * tau2
            L = np.linalg.cholesky(cov_sub)
            Z = rng.standard_normal((n_per, len(idx_obs)))
            samps_parts.append(mu_sub[None, :] + Z @ L.T)
        x_samps = np.vstack(samps_parts)

        term1 = float(np.mean(np.linalg.norm(x_samps - y_sub[None, :], axis=1)))
        pw_diff = x_samps[:, None, :] - x_samps[None, :, :]
        pw_norms = np.linalg.norm(pw_diff, axis=2)
        term2 = float(np.sum(pw_norms) / (S_tot * (S_tot - 1)))
        es_vals.append(term1 - 0.5 * term2)

    return np.asarray(es_vals, dtype=np.float64)


def _mixture_quantiles_90(
    means_obs: np.ndarray,
    stds_obs: np.ndarray,
    n_iters: int = 45,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized bisection for exact 5% and 95% quantiles of equal-weight Gaussian mixture."""
    M, _ = means_obs.shape
    if M == 1:
        return means_obs[0] - Z_90 * stds_obs[0], means_obs[0] + Z_90 * stds_obs[0]

    def _solve_q(q_target: float) -> np.ndarray:
        lo = np.min(means_obs - 8.0 * stds_obs, axis=0)
        hi = np.max(means_obs + 8.0 * stds_obs, axis=0)
        for _ in range(n_iters):
            mid = 0.5 * (lo + hi)
            cdf = np.mean(stats.norm.cdf((mid[None, :] - means_obs) / stds_obs), axis=0)
            go_right = cdf < q_target
            lo = np.where(go_right, mid, lo)
            hi = np.where(go_right, hi, mid)
        return 0.5 * (lo + hi)

    return _solve_q(0.05), _solve_q(0.95)


def compute_gaussian_interval_metrics(
    y_true: np.ndarray,
    y_mean: np.ndarray,
    std_price: np.ndarray,
    obs_mask: np.ndarray,
) -> Dict[str, float]:
    """Compute observed-cell 90% prediction interval Coverage (%), Mean Width, and Winkler Score."""
    yt = np.asarray(y_true, dtype=np.float64)
    ym = np.asarray(y_mean, dtype=np.float64)
    sd = np.asarray(std_price, dtype=np.float64)
    m = np.asarray(obs_mask, dtype=bool)

    y_o = yt[m]
    mu_o = ym[m]
    sd_o = np.maximum(sd[m], 1e-12)

    lower = mu_o - Z_90 * sd_o
    upper = mu_o + Z_90 * sd_o
    width = upper - lower

    inside = (y_o >= lower) & (y_o <= upper)
    below = np.maximum(lower - y_o, 0.0)
    above = np.maximum(y_o - upper, 0.0)
    winkler = width + (2.0 / ALPHA_90) * (below + above)

    return {
        "n_obs": int(m.sum()),
        "coverage_90_pct": float(np.mean(inside) * 100.0),
        "width_90_vnd": float(np.mean(width)),
        "winkler_90_vnd": float(np.mean(winkler)),
    }


def evaluate_mixture_probabilistic(
    y_true: np.ndarray,
    means_list: Sequence[np.ndarray],
    covs_list: Sequence[np.ndarray],
    obs_mask: np.ndarray,
    tau: float = 1.0,
    n_samples: int = 200,
    es_seed: int = 12345,
) -> Dict[str, Any]:
    """Evaluate exact probabilistic metrics for single Gaussian (M=1) or Mixture (M>1)."""
    yt = np.asarray(y_true, dtype=np.float64)
    m = np.asarray(obs_mask, dtype=bool)
    M = len(means_list)
    tau_f = float(tau)

    y_o = yt[m]
    means_obs = np.stack([np.asarray(mu, dtype=np.float64)[m] for mu in means_list], axis=0)
    stds_obs = np.stack(
        [
            np.sqrt(np.maximum(np.diagonal(np.asarray(cov, dtype=np.float64), axis1=1, axis2=2), 1e-12))[m] * tau_f
            for cov in covs_list
        ],
        axis=0,
    )

    log_p_1d = -0.5 * (
        np.log(2.0 * math.pi * (stds_obs ** 2)) + ((y_o[None, :] - means_obs) ** 2) / (stds_obs ** 2)
    )
    if M == 1:
        marginal_nll = float(np.mean(-log_p_1d[0]))
    else:
        marginal_nll = float(np.mean(-(special.logsumexp(log_p_1d, axis=0) - math.log(M))))

    daily_jnll = daily_mixture_joint_nll(yt, means_list, covs_list, m, tau=tau_f)
    daily_es = daily_mixture_energy_score(
        yt, means_list, covs_list, m, tau=tau_f, n_samples=n_samples, es_seed=es_seed
    )

    lower, upper = _mixture_quantiles_90(means_obs, stds_obs)
    if not np.all(lower < upper):
        raise ValueError("Invalid prediction interval bounds: lower >= upper detected.")
    width = upper - lower
    inside = (y_o >= lower) & (y_o <= upper)
    below = np.maximum(lower - y_o, 0.0)
    above = np.maximum(y_o - upper, 0.0)
    winkler = width + (2.0 / ALPHA_90) * (below + above)

    return {
        "n_obs_cells": int(m.sum()),
        "n_obs_days": int(len(daily_es)),
        "n_full_obs_days": int(len(daily_jnll)),
        "tau": tau_f,
        "marginal_nll": marginal_nll,
        "joint_nll_full_days": float(np.mean(daily_jnll)) if len(daily_jnll) > 0 else float("nan"),
        "energy_score": float(np.mean(daily_es)) if len(daily_es) > 0 else float("nan"),
        "coverage_90_pct": float(np.mean(inside) * 100.0),
        "width_90_vnd": float(np.mean(width)),
        "winkler_90_vnd": float(np.mean(winkler)),
        "daily_joint_nll": daily_jnll,
        "daily_energy_score": daily_es,
    }


def compute_probabilistic_metrics_full(
    y_true: np.ndarray,
    y_mean: np.ndarray,
    std_price: np.ndarray,
    cov_price: np.ndarray,
    obs_mask: np.ndarray,
    max_neg_price_prob: float,
    n_samples: int = 200,
    es_seed: int = 12345,
) -> Dict[str, Any]:
    """Single-Gaussian wrapper preserving existing signature for standalone DeepVAR/DeepVARX."""
    pr = evaluate_mixture_probabilistic(
        y_true=y_true,
        means_list=[y_mean],
        covs_list=[cov_price],
        obs_mask=obs_mask,
        tau=1.0,
        n_samples=n_samples,
        es_seed=es_seed,
    )
    pr["max_neg_price_prob"] = float(max_neg_price_prob)
    return pr


def fit_variance_scale_tau(
    val_y_true: np.ndarray,
    val_means_list: Sequence[np.ndarray],
    val_covs_list: Sequence[np.ndarray],
    val_obs_mask: np.ndarray,
    bounds: tuple[float, float] = (0.3, 4.0),
) -> float:
    """Fit scalar covariance multiplier tau > 0 strictly on Validation to minimize Joint NLL."""
    def _obj(t_val: float) -> float:
        return float(
            np.mean(
                daily_mixture_joint_nll(
                    val_y_true, val_means_list, val_covs_list, val_obs_mask, tau=float(t_val)
                )
            )
        )

    res = optimize.minimize_scalar(_obj, bounds=bounds, method="bounded")
    return float(res.x)


def compute_yearly_breakdown(
    dates: pd.DatetimeIndex | np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    anchor: np.ndarray,
    obs_mask: np.ndarray,
    means_list: Sequence[np.ndarray] | None = None,
    covs_list: Sequence[np.ndarray] | None = None,
    tau: float = 1.0,
    n_samples: int = 150,
    es_seed: int = 12345,
) -> pd.DataFrame:
    """Compute point (and optional probabilistic) Test metrics broken down by calendar year."""
    dt = pd.to_datetime(dates)
    years = sorted(dt.year.unique().tolist())
    rows: List[Dict[str, Any]] = []
    for yr in years:
        ym = np.asarray(dt.year == yr, dtype=bool)
        if not np.any(obs_mask[ym]):
            continue
        pm = compute_point_metrics_full(y_true[ym], y_pred[ym], anchor[ym], obs_mask[ym])
        row: Dict[str, Any] = {
            "year": int(yr),
            "n_days": int(ym.sum()),
            "n_obs": int(pm["n_obs"]),
            "naive_RMSE": pm["naive_RMSE"],
            "obs_RMSE": pm["obs_RMSE"],
            "obs_MAE": pm["obs_MAE"],
            "obs_MAPE": pm["obs_MAPE"],
            "R2_ret": pm["R2_ret"],
            "Skill_RMSE_pct": pm["Skill_RMSE_pct"],
            "obs_DA": pm["obs_DA"],
        }
        if means_list is not None and covs_list is not None:
            m_yr = [np.asarray(arr)[ym] for arr in means_list]
            c_yr = [np.asarray(arr)[ym] for arr in covs_list]
            pr = evaluate_mixture_probabilistic(
                y_true[ym], m_yr, c_yr, obs_mask[ym], tau=tau, n_samples=n_samples, es_seed=es_seed
            )
            row.update(
                {
                    "Marginal_NLL": pr["marginal_nll"],
                    "Joint_NLL": pr["joint_nll_full_days"],
                    "Energy_Score": pr["energy_score"],
                    "Cov_90_pct": pr["coverage_90_pct"],
                    "Width_90_vnd": pr["width_90_vnd"],
                    "Winkler_90_vnd": pr["winkler_90_vnd"],
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _select_hac_lag(T: int, horizon: int = 1, hac_lag: int | None = None) -> int:
    if T <= 2:
        return 0
    if hac_lag is not None:
        q = max(0, int(hac_lag))
        if horizon > 1 and q < horizon - 1:
            q = horizon - 1
        return min(q, max(1, T // 3))
    q_rule = int(math.floor(4.0 * ((T / 100.0) ** (2.0 / 9.0))))
    q = max(horizon - 1, max(0, q_rule)) if horizon > 1 else max(0, q_rule)
    return min(q, max(1, T // 3))


def _estimate_hac_variance(
    d: np.ndarray, horizon: int = 1, hac_lag: int | None = None
) -> tuple[float, float, int]:
    d_arr = np.asarray(d, dtype=np.float64)
    d_arr = d_arr[~np.isnan(d_arr)]
    T = len(d_arr)
    if T == 0:
        return float("nan"), float("nan"), 0
    dev = d_arr - float(np.mean(d_arr))
    gamma_0 = float(np.dot(dev, dev) / T)
    if gamma_0 <= 1e-18:
        return 0.0, 0.0, 0
    q = _select_hac_lag(T, horizon=horizon, hac_lag=hac_lag)
    lrv = gamma_0
    for j in range(1, q + 1):
        gamma_j = float(np.dot(dev[j:], dev[:-j]) / T)
        w = 1.0 - (j / (q + 1.0))
        lrv += 2.0 * w * gamma_j
    lrv = max(lrv, 0.0)
    se = float(math.sqrt(lrv / T)) if lrv > 0.0 else float(math.sqrt(gamma_0 / T))
    return lrv, se, q


def dm_test_from_losses(
    loss_a: np.ndarray,
    loss_b: np.ndarray,
    model_a: str,
    model_b: str,
    loss_name: str,
    horizon: int = 1,
) -> Dict[str, Any]:
    """Run HAC + HLN Diebold-Mariano test on aligned daily loss series d_t = loss_a - loss_b."""
    la = np.asarray(loss_a, dtype=np.float64)
    lb = np.asarray(loss_b, dtype=np.float64)
    if len(la) != len(lb):
        raise ValueError(f"Aligned loss length mismatch: {len(la)} vs {len(lb)}")
    mask = np.isfinite(la) & np.isfinite(lb)
    la, lb = la[mask], lb[mask]
    T = len(la)
    d = la - lb
    mean_a = float(np.mean(la))
    mean_b = float(np.mean(lb))
    d_bar = float(np.mean(d))

    if np.max(np.abs(d)) <= 1e-12:
        return {
            "model_a": model_a,
            "model_b": model_b,
            "loss": loss_name,
            "n_days": T,
            "mean_loss_a": mean_a,
            "mean_loss_b": mean_b,
            "mean_diff_a_minus_b": 0.0,
            "hac_lag": 0,
            "dm_stat": 0.0,
            "hln_stat": 0.0,
            "p_two_sided": 1.0,
            "p_a_better": 0.5,
            "better": "Equal",
        }

    _, se, q = _estimate_hac_variance(d, horizon=horizon)
    dm_stat = d_bar / max(se, 1e-12)
    hln_mult = math.sqrt(max((T + 1.0 - 2.0 * horizon + horizon * (horizon - 1.0) / T) / T, 1e-6))
    hln_stat = dm_stat * hln_mult
    df = max(1, T - 1)
    p_two = float(2.0 * stats.t.sf(abs(hln_stat), df=df))
    p_a_better = float(stats.t.cdf(hln_stat, df=df))

    return {
        "model_a": model_a,
        "model_b": model_b,
        "loss": loss_name,
        "n_days": T,
        "mean_loss_a": mean_a,
        "mean_loss_b": mean_b,
        "mean_diff_a_minus_b": d_bar,
        "hac_lag": int(q),
        "dm_stat": float(dm_stat),
        "hln_stat": float(hln_stat),
        "p_two_sided": p_two,
        "p_a_better": p_a_better,
        "better": model_a if d_bar < 0 else model_b,
    }
