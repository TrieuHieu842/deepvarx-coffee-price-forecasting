# -*- coding: utf-8 -*-
"""Compare Linear-to-DL lag transfer (VAR(2), VARX(4,1)) vs independent LSTM-selected (p, q) in 1..30."""
from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common_metrics import (
    compute_point_metrics_full,
    daily_point_losses,
    dm_test_from_losses,
    evaluate_mixture_probabilistic,
)
from modules.dl_config import DL_MODELS, get_dl_config
from modules.models.deepvar_model import build_faithful_tensors, fit_eval_faithful_seed
from modules.models.lstm_model import (
    LSTMForecaster,
    build_lstm_train_test_tensors,
    fit_eval_lstm_seed,
    set_reproducible_seed,
)

DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "dl_lag_transfer_vs_lstm"
EPOCH_CANDIDATES = [1, 3, 5, 10, 20]
TUNING_SEED = 42


def apply_exog_lag_mask(tensors: Dict[str, Any], q_exog: Optional[int]) -> Dict[str, Any]:
    """Mask exogenous lags older than q_exog to 0.0 (Method 1: 1-LSTM with masked exog window)."""
    if q_exog is None:
        return tensors
    seq_len = int(tensors["seq_len"])
    q = int(q_exog)
    if q >= seq_len:
        return tensors
    if q < 1:
        raise ValueError(f"q_exog must be >= 1, got {q}")
    cut = seq_len - q
    for split_key in ("subtrain", "val", "test"):
        if split_key in tensors and tensors[split_key]["X"].shape[0] > 0:
            tensors[split_key]["X"][:, :cut, 4:] = 0.0
    return tensors


def apply_endog_lag_mask(tensors: Dict[str, Any], p_endog: int) -> Dict[str, Any]:
    """Mask endogenous lags older than p_endog to 0.0 when q_exog > p_endog."""
    seq_len = int(tensors["seq_len"])
    p = int(p_endog)
    if p >= seq_len:
        return tensors
    if p < 1:
        raise ValueError(f"p_endog must be >= 1, got {p}")
    cut = seq_len - p
    for split_key in ("subtrain", "val", "test"):
        if split_key in tensors and tensors[split_key]["X"].shape[0] > 0:
            tensors[split_key]["X"][:, :cut, :4] = 0.0
    return tensors


def build_tensors_for_cfg(
    data: pd.DataFrame,
    cfg: Dict[str, Any],
    p_endog: Optional[int] = None,
    q_exog: Optional[int] = None,
) -> Dict[str, Any]:
    kwargs = dict(
        df_src=data,
        date_col=cfg["date_col"],
        endog_cols=cfg["endog_cols"],
        imp_cols=cfg["imputed_flag_cols"],
        train_end=cfg["train_end"],
        l_max=int(cfg["l_max"]),
        full_fit=True,
    )
    if cfg["model_name"] == "LSTM" and not cfg.get("exog_cols"):
        return build_lstm_train_test_tensors(**kwargs, window=int(cfg["seq_len"]))
    ts = build_faithful_tensors(**kwargs, seq_len=int(cfg["seq_len"]), exog_cols=cfg.get("exog_cols", []))
    if p_endog is not None:
        ts = apply_endog_lag_mask(ts, p_endog=p_endog)
    if q_exog is not None:
        ts = apply_exog_lag_mask(ts, q_exog=q_exog)
    return ts


def fit_lstmx_point_seed(tensors: Dict[str, Any], cfg: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """Train point-forecast LSTM-X (Masked MSE on Simple Return) for (p, q) selection."""
    set_reproducible_seed(int(seed), True)
    epochs = int(cfg["epochs"])
    batch_size = int(cfg.get("batch", 32))
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    grad_clip = float(cfg.get("grad_clip", 1.0))

    model = LSTMForecaster(
        n_in=int(tensors["input_size"]),
        hidden=int(cfg["hidden"]),
        layers=int(cfg["layers"]),
        dropout=float(cfg["dropout"]),
        n_out=int(tensors["target_dim"]),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    tr = tensors["subtrain"]
    x_tr = torch.from_numpy(tr["X"])
    y_tr = torch.from_numpy(tr["y_scaled"])
    m_tr = torch.from_numpy(tr["obs_mask"].astype(np.float32))
    n_tr = int(tr["n_samples"])

    val = tensors["val"]
    x_va = torch.from_numpy(val["X"])
    va_lvl = val["target_level"]
    va_anc = val["anchor_level"]
    va_msk = val["obs_mask"]
    ret_mean = tensors["ret_mean"].reshape(1, -1)
    ret_std = tensors["ret_std"].reshape(1, -1)

    gen = torch.Generator().manual_seed(int(seed))
    rows = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            if m_tr[idx].sum() <= 0.0:
                continue
            optimizer.zero_grad(set_to_none=True)
            pred = model(x_tr[idx])
            loss = (((pred - y_tr[idx]) ** 2) * m_tr[idx]).sum() / m_tr[idx].sum().clamp_min(1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        if ep in EPOCH_CANDIDATES:
            model.eval()
            with torch.no_grad():
                pred_sc = model(x_va).cpu().numpy().astype(np.float64)
            pred_ret = pred_sc * ret_std + ret_mean
            pred_p = va_anc * (1.0 + pred_ret)
            pm = compute_point_metrics_full(va_lvl, pred_p, va_anc, va_msk)
            rows.append({"epoch": ep, "val_obs_RMSE": float(pm["obs_RMSE"])})

    return {"history_df": pd.DataFrame(rows)}


def fit_seed(tensors: Dict[str, Any], cfg: Dict[str, Any], seed: int) -> Dict[str, Any]:
    if cfg["model_name"] == "LSTM":
        return fit_eval_lstm_seed(tensors, cfg, seed, ckpt_path=None)
    return fit_eval_faithful_seed(
        tensors,
        cfg,
        seed,
        ckpt_path=None,
        use_imp_noise=bool(cfg.get("use_imp_noise", False)),
    )


def build_rocv_fold_slices(n_train_rows: int, n_folds: int = 5, block: int = 200) -> List[Tuple[int, int]]:
    return [(n_train_rows - j * block, n_train_rows - (j - 1) * block) for j in range(n_folds, 0, -1)]


def _worker_eval_lstm_candidate(args_tuple: Tuple[pd.DataFrame, List[Tuple[int, int]], Dict[str, Any], int, Optional[int], bool]) -> List[Dict[str, Any]]:
    train_df, folds, base_cfg, p_val, q_val, use_exog = args_tuple
    torch.set_num_threads(1)
    seq_len = max(int(p_val), int(q_val)) if q_val is not None else int(p_val)
    records: List[Dict[str, Any]] = []
    for fold_idx, (a, b) in enumerate(folds, 1):
        fold_cfg = {
            **base_cfg,
            "seq_len": int(seq_len),
            "train_end": train_df["date"].iloc[a - 1],
            "constant_lr": True,
            "early_stop_patience": None,
            "epochs": max(EPOCH_CANDIDATES),
            "save_checkpoint": False,
            "save_best_checkpoint": False,
        }
        ts = build_tensors_for_cfg(
            train_df.iloc[:b],
            fold_cfg,
            p_endog=int(p_val) if q_val is not None else None,
            q_exog=int(q_val) if q_val is not None else None,
        )
        if not use_exog:
            for val_k, ev_k in [
                ("X_val", "X_test"),
                ("val_level", "eval_level"),
                ("val_anchor", "eval_anchor"),
                ("val_obs_mask", "eval_obs_mask"),
            ]:
                ts[val_k] = ts[ev_k]
            hist = fit_eval_lstm_seed(ts, fold_cfg, TUNING_SEED, ckpt_path=None)["history_df"]
        else:
            ts["val"] = ts["test"]
            hist = fit_lstmx_point_seed(ts, fold_cfg, TUNING_SEED)["history_df"]

        for row in hist.loc[hist["epoch"].isin(EPOCH_CANDIDATES)].itertuples():
            records.append(
                {
                    "fold": fold_idx,
                    "p": int(p_val),
                    "q": int(q_val) if q_val is not None else 0,
                    "epoch": int(row.epoch),
                    "val_obs_RMSE": float(row.val_obs_RMSE),
                }
            )
    return records


def run_parallel_lstm_grid(
    train_df: pd.DataFrame,
    folds: List[Tuple[int, int]],
    base_cfg: Dict[str, Any],
    pq_list: List[Tuple[int, Optional[int]]],
    use_exog: bool,
    workers: int,
    label: str,
) -> pd.DataFrame:
    tasks = [(train_df, folds, base_cfg, p, q, use_exog) for p, q in pq_list]
    all_records: List[Dict[str, Any]] = []
    if workers <= 1:
        for t in tasks:
            all_records.extend(_worker_eval_lstm_candidate(t))
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_worker_eval_lstm_candidate, t) for t in tasks]
            for i, fut in enumerate(as_completed(futs), 1):
                all_records.extend(fut.result())
                if i % 5 == 0 or i == len(futs):
                    print(f"  [{label}] completed {i}/{len(futs)} candidates", flush=True)

    df_raw = pd.DataFrame(all_records)
    summary = (
        df_raw.groupby(["p", "q", "epoch"], as_index=False)["val_obs_RMSE"]
        .mean()
        .rename(columns={"val_obs_RMSE": "rocv_rmse_mean"})
    )
    best_per_pq = (
        summary.sort_values(["p", "q", "rocv_rmse_mean", "epoch"])
        .groupby(["p", "q"], as_index=False)
        .first()
        .sort_values(["rocv_rmse_mean", "p", "q"])
        .reset_index(drop=True)
    )
    return best_per_pq


def eval_rocv_epochs_dl(
    train_df: pd.DataFrame,
    folds: List[Tuple[int, int]],
    base_cfg: Dict[str, Any],
    p_val: int,
    q_val: Optional[int] = None,
) -> Tuple[int, float]:
    name = base_cfg["model_name"]
    seq_len = max(int(p_val), int(q_val)) if q_val is not None else int(p_val)
    records: List[Dict[str, Any]] = []
    for fold_idx, (a, b) in enumerate(folds, 1):
        fold_cfg = {
            **base_cfg,
            "seq_len": int(seq_len),
            "train_end": train_df["date"].iloc[a - 1],
            "constant_lr": True,
            "early_stop_patience": None,
            "epochs": max(EPOCH_CANDIDATES),
            "save_checkpoint": False,
            "save_best_checkpoint": False,
        }
        ts = build_tensors_for_cfg(
            train_df.iloc[:b],
            fold_cfg,
            p_endog=int(p_val) if q_val is not None else None,
            q_exog=int(q_val) if q_val is not None else None,
        )
        if name == "LSTM":
            for val_k, ev_k in [
                ("X_val", "X_test"),
                ("val_level", "eval_level"),
                ("val_anchor", "eval_anchor"),
                ("val_obs_mask", "eval_obs_mask"),
            ]:
                ts[val_k] = ts[ev_k]
        else:
            ts["val"] = ts["test"]
        hist = fit_seed(ts, fold_cfg, TUNING_SEED)["history_df"]
        for row in hist.loc[hist["epoch"].isin(EPOCH_CANDIDATES)].itertuples():
            records.append({"fold": fold_idx, "epoch": int(row.epoch), "val_obs_RMSE": float(row.val_obs_RMSE)})
    ep_means = pd.DataFrame(records).groupby("epoch")["val_obs_RMSE"].mean()
    best_ep = int(ep_means.idxmin())
    return best_ep, float(ep_means.loc[best_ep])


def main() -> None:
    parser = argparse.ArgumentParser(description="DL lag transfer vs independent LSTM (p,q) in 1..30")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--max-lag", type=int, default=30)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    max_lag = int(args.max_lag)
    align_l_max = max(20, max_lag + 5)

    base_lstm = {**get_dl_config("LSTM", "default"), "l_max": align_l_max}
    base_lstmx = {
        **base_lstm,
        "exog_cols": get_dl_config("DeepVARX", "default")["exog_cols"],
        "include_exog": True,
    }

    data = pd.read_csv(base_lstm["dataset_path"]).sort_values("date").reset_index(drop=True)
    train_df = data[data["date"] <= base_lstm["train_end"]].copy().reset_index(drop=True)
    folds = build_rocv_fold_slices(len(train_df), n_folds=5, block=200)

    # ------------------------------------------------------------------
    # Stage 1A: Endogenous-only LSTM search p = 1..max_lag
    # ------------------------------------------------------------------
    print(f"=== Stage 1A: LSTM endogenous-only RO-CV (p = 1..{max_lag}) ===", flush=True)
    endog_tbl = run_parallel_lstm_grid(
        train_df, folds, base_lstm, [(p, None) for p in range(1, max_lag + 1)], use_exog=False, workers=args.workers, label="LSTM-Endog"
    )
    endog_tbl.to_csv(out_dir / f"lstm_endog_p1_to_{max_lag}.csv", index=False)
    best_p_endog = int(endog_tbl.iloc[0]["p"])
    best_ep_endog = int(endog_tbl.iloc[0]["epoch"])
    print(f">>> Stage 1A winner: p_endog* = {best_p_endog} (epoch={best_ep_endog}, ROCV_RMSE={endog_tbl.iloc[0]['rocv_rmse_mean']:.2f})\n", flush=True)

    # ------------------------------------------------------------------
    # Stage 1B: Independent (p_x*, q_x*) search up to max_lag via LSTM-X
    #   Step 1: Fix p = best_p_endog, sweep q = 1..max_lag -> q_x*
    #   Step 2: Fix q = q_x*, sweep p = 1..max_lag -> p_x*
    # ------------------------------------------------------------------
    print(f"=== Stage 1B-1: LSTM-X RO-CV sweep q = 1..{max_lag} (at p={best_p_endog}) ===", flush=True)
    q_tbl = run_parallel_lstm_grid(
        train_df, folds, base_lstmx, [(best_p_endog, q) for q in range(1, max_lag + 1)], use_exog=True, workers=args.workers, label="LSTMX-Q"
    )
    q_tbl.to_csv(out_dir / f"lstmx_q1_to_{max_lag}.csv", index=False)
    best_qx = int(q_tbl.iloc[0]["q"])
    print(f">>> Stage 1B-1 winner: q_x* = {best_qx} (ROCV_RMSE={q_tbl.iloc[0]['rocv_rmse_mean']:.2f})\n", flush=True)

    print(f"=== Stage 1B-2: LSTM-X RO-CV sweep p = 1..{max_lag} (at q={best_qx}) ===", flush=True)
    p_tbl = run_parallel_lstm_grid(
        train_df, folds, base_lstmx, [(p, best_qx) for p in range(1, max_lag + 1)], use_exog=True, workers=args.workers, label="LSTMX-P"
    )
    p_tbl.to_csv(out_dir / f"lstmx_p1_to_{max_lag}.csv", index=False)
    best_px = int(p_tbl.iloc[0]["p"])
    print(f">>> Stage 1B-2 winner: (p_x*, q_x*) = ({best_px}, {best_qx}) (ROCV_RMSE={p_tbl.iloc[0]['rocv_rmse_mean']:.2f})\n", flush=True)

    # ------------------------------------------------------------------
    # Stage 2: Compare Dir1 (VAR/VARX transfer) vs Dir2 (LSTM-selected) on Test (5 seeds)
    # ------------------------------------------------------------------
    directions: Dict[str, Dict[str, Tuple[int, Optional[int]]]] = {
        "Dir1_LinearTransfer": {
            "LSTM": (2, None),
            "DeepVAR": (2, None),
            "DeepVARX": (4, 1),
            "DeepVARX_ImpNoise": (4, 1),
        },
        "Dir2_LSTM_Selected": {
            "LSTM": (best_p_endog, None),
            "DeepVAR": (best_p_endog, None),
            "DeepVARX": (best_px, best_qx),
            "DeepVARX_ImpNoise": (best_px, best_qx),
        },
    }

    epoch_rows: List[Dict[str, Any]] = []
    seed_rows: List[Dict[str, Any]] = []
    summary_rows: List[Dict[str, Any]] = []
    eval_cache: Dict[Tuple[str, int, Optional[int]], Dict[str, Any]] = {}
    ref_dates = ref_actual = ref_anchor = ref_mask = None

    for dir_name, model_orders in directions.items():
        for model_name in DL_MODELS:
            p_val, q_val = model_orders[model_name]
            cache_key = (model_name, p_val, q_val)

            if cache_key not in eval_cache:
                base_cfg = {**get_dl_config(model_name, "default"), "l_max": align_l_max}
                if model_name == "LSTM" and p_val == best_p_endog:
                    best_ep = best_ep_endog
                    best_rocv = float(endog_tbl.iloc[0]["rocv_rmse_mean"])
                else:
                    best_ep, best_rocv = eval_rocv_epochs_dl(train_df, folds, base_cfg, p_val=p_val, q_val=q_val)

                seq_len = max(int(p_val), int(q_val)) if q_val is not None else int(p_val)
                run_cfg = {
                    **base_cfg,
                    "seq_len": int(seq_len),
                    "epochs": int(best_ep),
                    "constant_lr": True,
                    "fixed_epochs": True,
                    "early_stop_patience": None,
                    "save_checkpoint": False,
                    "save_best_checkpoint": False,
                }
                ts = build_tensors_for_cfg(
                    data,
                    run_cfg,
                    p_endog=int(p_val) if q_val is not None else None,
                    q_exog=int(q_val) if q_val is not None else None,
                )
                if model_name == "LSTM":
                    dates, actual, anchor, mask = ts["eval_dates"], ts["eval_level"], ts["eval_anchor"], ts["eval_obs_mask"]
                else:
                    dates, actual, anchor, mask = (
                        ts["test"]["target_dates"],
                        ts["test"]["target_level"],
                        ts["test"]["anchor_level"],
                        ts["test"]["obs_mask"],
                    )

                if ref_dates is None:
                    ref_dates, ref_actual, ref_anchor, ref_mask = dates, actual, anchor, mask
                else:
                    assert np.array_equal(pd.to_datetime(ref_dates).to_numpy(), pd.to_datetime(dates).to_numpy())
                    assert np.allclose(ref_actual, actual)
                    assert np.allclose(ref_anchor, anchor)
                    assert np.array_equal(ref_mask, mask)

                preds, covs, per_seed = [], [], []
                for seed in run_cfg["seeds"]:
                    r = fit_seed(ts, run_cfg, seed)
                    pred = r["eval_pred"]
                    preds.append(pred)
                    if model_name != "LSTM":
                        covs.append(r["eval_cov"])
                    pm_s = compute_point_metrics_full(actual, pred, anchor, mask)
                    per_seed.append({"seed": int(seed), "RMSE": float(pm_s["obs_RMSE"]), "MAE": float(pm_s["obs_MAE"])})
                    print(f"  [{dir_name}] {model_name} (p={p_val}, q={q_val}, ep={best_ep}) seed={seed} -> Test RMSE={pm_s['obs_RMSE']:.2f}", flush=True)

                ens_pred = np.mean(preds, axis=0)
                pm_ens = compute_point_metrics_full(actual, ens_pred, anchor, mask)
                prob_m = evaluate_mixture_probabilistic(actual, np.stack(preds), np.stack(covs), mask) if model_name != "LSTM" else {}

                eval_cache[cache_key] = {
                    "best_ep": best_ep,
                    "rocv_rmse": best_rocv,
                    "ens_pred": ens_pred,
                    "pm_ens": pm_ens,
                    "prob_m": prob_m,
                    "per_seed": per_seed,
                }

            res = eval_cache[cache_key]
            epoch_rows.append(
                {
                    "direction": dir_name,
                    "model": model_name,
                    "p": p_val,
                    "q": q_val if q_val is not None else "-",
                    "selected_epochs": res["best_ep"],
                    "train_rocv_rmse": res["rocv_rmse"],
                }
            )
            for ps in res["per_seed"]:
                seed_rows.append({"direction": dir_name, "model": model_name, "p": p_val, "q": q_val if q_val is not None else "-", "epochs": res["best_ep"], **ps})
            seed_rmses = [ps["RMSE"] for ps in res["per_seed"]]
            pm_e, pb_e = res["pm_ens"], res["prob_m"]
            summary_rows.append(
                {
                    "direction": dir_name,
                    "model": model_name,
                    "p": p_val,
                    "q": q_val if q_val is not None else "-",
                    "epochs": res["best_ep"],
                    "train_rocv_rmse": res["rocv_rmse"],
                    "n_obs": pm_e["n_obs"],
                    "test_ens_RMSE": pm_e["obs_RMSE"],
                    "test_ens_MAE": pm_e["obs_MAE"],
                    "test_seed_RMSE_mean": float(np.mean(seed_rmses)),
                    "test_seed_RMSE_std": float(np.std(seed_rmses, ddof=1)),
                    "R2_ret": pm_e["R2_ret"],
                    "Skill_RMSE_pct": pm_e["Skill_RMSE_pct"],
                    "DA_pct": pm_e["obs_DA"],
                    "EnergyScore": pb_e.get("energy_score", np.nan),
                    "MarginalNLL": pb_e.get("marginal_nll", np.nan),
                    "JointNLL": pb_e.get("joint_nll_full_days", np.nan),
                }
            )

    pd.DataFrame(epoch_rows).to_csv(out_dir / "epoch_selection.csv", index=False)
    pd.DataFrame(seed_rows).to_csv(out_dir / "comparison_by_seed.csv", index=False)
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(out_dir / "comparison_test_summary.csv", index=False)

    dm_rows: List[Dict[str, Any]] = []
    for model_name in DL_MODELS:
        p1, q1 = directions["Dir1_LinearTransfer"][model_name]
        p2, q2 = directions["Dir2_LSTM_Selected"][model_name]
        pred1 = eval_cache[(model_name, p1, q1)]["ens_pred"]
        pred2 = eval_cache[(model_name, p2, q2)]["ens_pred"]
        l1 = daily_point_losses(ref_actual, pred1, ref_mask, "mse")
        l2 = daily_point_losses(ref_actual, pred2, ref_mask, "mse")
        dm = dm_test_from_losses(l1, l2, model_a=f"{model_name}_Dir1", model_b=f"{model_name}_Dir2", loss_name="MSE", horizon=1)
        dm_rows.append(
            {
                "model": model_name,
                "dir1_order": f"({p1},{q1})" if q1 else f"({p1})",
                "dir2_order": f"({p2},{q2})" if q2 else f"({p2})",
                "rmse_dir1": eval_cache[(model_name, p1, q1)]["pm_ens"]["obs_RMSE"],
                "rmse_dir2": eval_cache[(model_name, p2, q2)]["pm_ens"]["obs_RMSE"],
                "dm_stat": dm["dm_stat"],
                "p_value": dm["p_two_sided"],
                "better": dm["better"],
            }
        )
    dm_df = pd.DataFrame(dm_rows)
    dm_df.to_csv(out_dir / "dm_tests_dir1_vs_dir2.csv", index=False)

    locked = {
        "max_lag": max_lag,
        "align_l_max": align_l_max,
        "lstm_endog_selected_p": best_p_endog,
        "lstmx_selected_pq": [best_px, best_qx],
        "directions": directions,
        "seeds": base_lstm["seeds"],
    }
    (out_dir / "locked_dl_experiment.json").write_text(json.dumps(locked, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== Test Comparison Summary (Dir1 vs Dir2) ===")
    print(summary_df[["direction", "model", "p", "q", "epochs", "train_rocv_rmse", "test_ens_RMSE", "test_ens_MAE", "EnergyScore", "MarginalNLL"]].to_string(index=False))
    print("\n=== Diebold-Mariano Tests (Dir1 vs Dir2) ===")
    print(dm_df.to_string(index=False))


if __name__ == "__main__":
    main()
