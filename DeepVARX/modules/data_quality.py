# -*- coding: utf-8 -*-
"""Causal inputs and calibrated uncertainty for interpolated price series.

The source CSV is treated as immutable.  Observed prices are used to build
causal return inputs; interpolated returns remain available as noisy training
targets, with their observation noise calibrated by artificial block masking
inside the training period.
"""
from __future__ import annotations

from typing import Any, Dict, Sequence, Tuple

import numpy as np
import pandas as pd


def _run_lengths(mask: np.ndarray) -> np.ndarray:
    """Length of the containing True run at each row, column-wise."""
    t_count, k_count = mask.shape
    out = np.zeros((t_count, k_count), dtype=np.int32)
    for k in range(k_count):
        i = 0
        while i < t_count:
            if not mask[i, k]:
                i += 1
                continue
            j = i + 1
            while j < t_count and mask[j, k]:
                j += 1
            out[i:j, k] = j - i
            i = j
    return out


def _simulated_linear_return_error_variance(
    levels: np.ndarray,
    observed: np.ndarray,
    fit_end: int,
    max_gap: int,
) -> np.ndarray:
    """Estimate return-label error by gap length using masked observed blocks.

    Only observed values at rows <= fit_end are used.  For each province and
    gap length, fully observed blocks are hidden and reconstructed linearly;
    squared return errors provide a data-derived noise variance. Sparse
    buckets fall back to the province-wide simulated error variance.
    """
    y = np.asarray(levels, dtype=np.float64)[: fit_end + 1]
    obs = np.asarray(observed, dtype=bool)[: fit_end + 1]
    k_count = y.shape[1]
    max_gap = max(1, int(max_gap))
    result = np.full((max_gap + 1, k_count), 1e-8, dtype=np.float64)

    for k in range(k_count):
        all_errors = []
        by_gap = [[] for _ in range(max_gap + 1)]
        i = 0
        while i < len(y):
            if not obs[i, k]:
                i += 1
                continue
            j = i + 1
            while j < len(y) and obs[j, k]:
                j += 1
            # [i, j) is a contiguous fully observed segment.
            for gap in range(1, min(max_gap, j - i - 2) + 1):
                for left in range(i, j - gap - 1):
                    right = left + gap + 1
                    truth = y[left : right + 1, k]
                    if np.any(~np.isfinite(truth)) or np.any(truth <= 0.0):
                        continue
                    pseudo = np.linspace(truth[0], truth[-1], gap + 2)
                    true_ret = truth[1:] / truth[:-1] - 1.0
                    pseudo_ret = pseudo[1:] / pseudo[:-1] - 1.0
                    err2 = (pseudo_ret - true_ret) ** 2
                    by_gap[gap].extend(err2.tolist())
                    all_errors.extend(err2.tolist())
            i = j

        fallback = float(np.mean(all_errors)) if all_errors else 1e-6
        fallback = max(fallback, 1e-8)
        for gap in range(1, max_gap + 1):
            vals = by_gap[gap]
            # Require enough pseudo-gaps for a stable bucket estimate.
            result[gap, k] = max(float(np.mean(vals)), 1e-8) if len(vals) >= 20 else fallback
    return result


def read_v3_exogenous(frame, columns: Sequence[str]) -> np.ndarray:
    """Read v3 features, preserving the neutral return at unresolved London rolls."""
    names = list(columns)
    values = frame[names].to_numpy(dtype=np.float64, copy=True)
    if not np.isfinite(values).all():
        raise ValueError("Exogenous matrix contains non-finite values")
    if "ret_london" in names and "london_roll_unrecovered" in frame.columns:
        flags = frame["london_roll_unrecovered"].to_numpy()
        if not np.isin(flags, [0, 1]).all():
            raise ValueError("London roll flags must contain only 0 and 1")
        flagged = flags == 1
        london = names.index("ret_london")
        if np.any(np.abs(values[flagged, london]) > 1e-12):
            raise ValueError("Unresolved London rolls must have neutral v3 returns")
        values[flagged, london] = 0.0
    return values


def first_causal_target(imputed_flags: np.ndarray, history_length: int) -> int:
    """First target with enough finite causal returns for all provinces."""
    observed = np.asarray(imputed_flags) == 0
    if not observed.any(axis=0).all():
        raise ValueError("Each province needs at least one observed price")
    return int(observed.argmax(axis=0).max()) + int(history_length) + 1


def build_quality_aware_returns(
    levels: np.ndarray,
    imputed_flags: np.ndarray,
    fit_end: int,
    min_scale: float = 1e-4,
    max_gap: int = 30,
    compute_noise_var: bool = True,
) -> Dict[str, np.ndarray]:
    """Create pseudo-labels, causal inputs, quality features, and target noise.

    ``target_return`` is calculated from the current cleaned series and may
    include interpolation. ``input_return`` is calculated from causal
    forward-filled levels, so a forecast window never reads future values to
    reconstruct its history. ``return_observed`` is true only when both price
    endpoints were observed. ``target_noise_var`` is zero for those true
    returns and estimated by block-masking for interpolation-affected ones.
    """
    y = np.asarray(levels, dtype=np.float64)
    flags = np.asarray(imputed_flags)
    if y.ndim != 2 or flags.shape != y.shape:
        raise ValueError("levels and imputed_flags must have the same (time, dimension) shape")
    if not np.all(np.isfinite(y)) or np.any(y <= 0.0):
        raise ValueError("All price levels must be finite and strictly positive")

    if not np.isin(flags, [0, 1]).all():
        raise ValueError("Imputation flags must contain only 0 and 1")
    observed_level = flags == 0
    target_return = np.zeros_like(y)
    target_return[1:] = y[1:] / y[:-1] - 1.0
    return_observed = np.zeros_like(observed_level, dtype=bool)
    return_observed[1:] = observed_level[1:] & observed_level[:-1]

    # Track whether each level / return label only depends on observations <= fit_end.
    t_count, k_count = y.shape
    level_within_fit = np.zeros_like(observed_level, dtype=bool)
    for k in range(k_count):
        i = 0
        while i < t_count:
            if observed_level[i, k]:
                level_within_fit[i, k] = i <= fit_end
                i += 1
                continue
            j = i + 1
            while j < t_count and not observed_level[j, k]:
                j += 1
            # Missing segment [i, j) is interpolated using left_obs = i - 1 and right_obs = j.
            has_left = i > 0 and observed_level[i - 1, k]
            has_right = j < t_count and observed_level[j, k]
            seg_valid = has_left and has_right and ((i - 1) <= fit_end) and (j <= fit_end)
            level_within_fit[i:j, k] = seg_valid
            i = j

    label_within_fit = np.zeros_like(observed_level, dtype=bool)
    if t_count > 1:
        label_within_fit[1:] = level_within_fit[1:] & level_within_fit[:-1]
        label_within_fit[fit_end + 1 :] = False

    # Causal price view: only the last observed value is carried forward.
    causal_level = np.full_like(y, np.nan)
    for k in range(y.shape[1]):
        known = np.flatnonzero(observed_level[:, k])
        if len(known) == 0:
            raise ValueError(f"No observed price exists for target dimension {k}")
        last = np.nan
        for t in range(y.shape[0]):
            if observed_level[t, k]:
                last = float(y[t, k])
            causal_level[t, k] = last

    input_return = np.zeros_like(y)
    input_return[1:] = causal_level[1:] / causal_level[:-1] - 1.0

    gap_lengths = _run_lengths(~observed_level)
    return_age = np.zeros_like(y, dtype=np.float32)
    for k in range(y.shape[1]):
        age = 0
        for t in range(y.shape[0]):
            if return_observed[t, k]:
                age = 0
            else:
                age += 1
            return_age[t, k] = min(age, max_gap)

    eligible_gap_mask = (~observed_level) & level_within_fit
    max_gap_in_train = (
        int(np.max(gap_lengths[eligible_gap_mask]))
        if np.any(eligible_gap_mask)
        else 1
    )
    max_seen_gap = int(min(max_gap, max(1, max_gap_in_train)))
    target_noise_var = np.zeros_like(y, dtype=np.float64)
    if compute_noise_var:
        error_var_by_gap = _simulated_linear_return_error_variance(
            y, observed_level, fit_end=fit_end, max_gap=max_seen_gap
        )
        for t in range(1, len(y)):
            for k in range(y.shape[1]):
                if return_observed[t, k] or not label_within_fit[t, k]:
                    continue
                gap = max(int(gap_lengths[t, k]), int(gap_lengths[t - 1, k]), 1)
                bucket = min(gap, max_seen_gap)
                target_noise_var[t, k] = error_var_by_gap[bucket, k]
    else:
        error_var_by_gap = np.zeros((max_seen_gap + 1, y.shape[1]), dtype=np.float64)

    # Known quality of the most recent return used as an autoregressive input.
    lag_observed = np.zeros_like(y, dtype=np.float32)
    lag_age = np.zeros_like(y, dtype=np.float32)
    if len(y) > 1:
        lag_observed[1:] = return_observed[:-1].astype(np.float32)
        lag_age[1:] = np.log1p(return_age[:-1]) / np.log1p(max_gap)

    # Scales are fit on real return observations only, separately by province.
    fit_mask = return_observed.copy()
    fit_mask[fit_end + 1 :] = False
    abs_sum = (np.abs(target_return) * fit_mask).sum(axis=0)
    count = fit_mask.sum(axis=0)
    default_scale = np.maximum(abs_sum / np.maximum(count, 1), float(min_scale)).astype(np.float32)

    return {
        "target_return": target_return.astype(np.float32),
        "causal_level": causal_level,
        "input_return": input_return.astype(np.float32),
        "return_observed": return_observed.astype(np.float32),
        "label_within_fit": label_within_fit.astype(np.float32),
        "return_age": return_age.astype(np.float32),
        "lag_observed": lag_observed,
        "lag_age": lag_age,
        "target_noise_var": target_noise_var.astype(np.float32),
        "default_scale": default_scale,
        "imputation_error_var_by_gap": error_var_by_gap.astype(np.float32),
    }


def fit_masked_zscore(
    values: np.ndarray,
    mask: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Fit column-wise mean and std strictly on True entries of mask."""
    arr = np.asarray(values, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    k_count = arr.shape[1]
    mean = np.zeros(k_count, dtype=np.float64)
    std = np.ones(k_count, dtype=np.float64)
    for k in range(k_count):
        vals = arr[m[:, k], k]
        if len(vals) > 1:
            mean[k] = float(np.mean(vals))
            s = float(np.std(vals, ddof=0))
            std[k] = s if s >= 1e-12 else 1.0
        elif len(vals) == 1:
            mean[k] = float(vals[0])
            std[k] = 1.0
    return mean, std


def prepare_causal_splits(
    df_src: pd.DataFrame,
    date_col: str,
    endog_cols: Sequence[str],
    imp_cols: Sequence[str],
    train_end: Any,
    l_max: int = 20,
    val_frac: float = 0.15,
    fit_on_full_train: bool = False,
) -> Dict[str, Any]:
    """Prepare sorted series, causal returns, and chronological Sub-train / Val / Test boundaries."""
    m = df_src.copy()
    m[date_col] = pd.to_datetime(m[date_col])
    m = m.sort_values(date_col).reset_index(drop=True)
    T = len(m)

    y_lvl = m[list(endog_cols)].to_numpy(dtype=np.float64)
    for ic in imp_cols:
        if ic not in m.columns:
            raise ValueError(f"Missing imputation flag: {ic}")
    imp_raw = m[list(imp_cols)].to_numpy()

    dates = m[date_col].to_numpy()
    first_target = first_causal_target(imp_raw, l_max)
    target_idx = np.arange(first_target, T, dtype=int)
    target_dates = dates[target_idx]
    train_cut = np.datetime64(pd.Timestamp(train_end))

    is_train = target_dates <= train_cut
    is_test = target_dates > train_cut
    tr_dates_unique = np.sort(np.unique(target_dates[is_train]))
    if len(tr_dates_unique) == 0 or int(is_test.sum()) == 0:
        raise ValueError("Empty Train or Test split.")

    val_cut_date = pd.Timestamp(tr_dates_unique[int(len(tr_dates_unique) * (1.0 - float(val_frac)))])
    subtrain_cut = np.datetime64(val_cut_date)

    is_sub = target_dates <= subtrain_cut
    is_val = (target_dates > subtrain_cut) & (target_dates <= train_cut)
    sub_raw_end = int(np.flatnonzero(dates <= subtrain_cut)[-1])
    train_raw_end = int(np.flatnonzero(dates <= train_cut)[-1])
    fit_raw_end = train_raw_end if fit_on_full_train else sub_raw_end

    quality = build_quality_aware_returns(y_lvl, imp_raw, fit_end=fit_raw_end)

    return {
        "df": m,
        "dates": dates,
        "y_lvl": y_lvl,
        "imp_raw": imp_raw,
        "target_idx": target_idx,
        "target_dates": target_dates,
        "is_train": is_train,
        "is_sub": is_sub,
        "is_val": is_val,
        "is_test": is_test,
        "sub_raw_end": sub_raw_end,
        "train_raw_end": train_raw_end,
        "fit_raw_end": fit_raw_end,
        "subtrain_end": str(val_cut_date.date()),
        "quality": quality,
    }
