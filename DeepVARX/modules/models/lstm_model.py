# -*- coding: utf-8 -*-
"""Standalone LSTM (Causal Masked MSE on Simple Return) model, tensor builder, trainer, and CLI."""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch import nn

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common_metrics import compute_point_metrics_full, compute_province_metrics, compute_yearly_breakdown
from modules.data_quality import fit_masked_zscore, prepare_causal_splits

LSTM_CONFIG: Dict[str, Any] = {
    "model_name": "LSTM",
    "config_id": "L20_H16_CausalMasked",
    "dataset_path": str(PROJECT_ROOT / "data" / "data_daily_clean_v3.csv"),
    "checkpoint_dir": str(PROJECT_ROOT / "checkpoints" / "LSTM"),
    "output_dir": str(PROJECT_ROOT / "outputs" / "LSTM"),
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
    "include_exog": False,
    "seq_len": 20,
    "hidden": 16,
    "layers": 1,
    "dropout": 0.0,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "grad_clip": 1.0,
    "batch": 32,
    "epochs": 100,
    "lr_patience": 7,
    "early_stop_patience": 15,
    "save_checkpoint": True,
    "seeds": [42, 102, 202, 302, 402],
}


def set_reproducible_seed(seed: int, deterministic: bool = True) -> None:
    """Seed Python, NumPy, and PyTorch before model initialization."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class LSTMForecaster(nn.Module):
    """Standard 1-layer (or multi-layer) LSTM mapping (B, L, n_in) -> next-step return (B, n_out)."""

    def __init__(
        self,
        n_in: int = 4,
        hidden: int = 16,
        layers: int = 1,
        dropout: float = 0.0,
        n_out: int = 4,
    ) -> None:
        super().__init__()
        self.n_in = int(n_in)
        self.hidden = int(hidden)
        self.layers = int(layers)
        self.dropout = float(dropout)
        self.n_out = int(n_out)

        self.lstm = nn.LSTM(
            input_size=self.n_in,
            hidden_size=self.hidden,
            num_layers=self.layers,
            batch_first=True,
            dropout=self.dropout if self.layers > 1 else 0.0,
        )
        self.head = nn.Linear(self.hidden, self.n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm(x)
        return self.head(h[:, -1])


def build_lstm_train_test_tensors(
    df_src: pd.DataFrame,
    date_col: str,
    endog_cols: List[str],
    imp_cols: List[str],
    train_end: Any,
    l_max: int = 20,
    window: int = 20,
    val_frac: float = 0.15,
    full_fit: bool = False,
) -> Dict[str, Any]:
    """Build strictly causal Sub-train / Val / Test tensors for standard 1-layer LSTM."""
    sp = prepare_causal_splits(
        df_src=df_src,
        date_col=date_col,
        endog_cols=endog_cols,
        imp_cols=imp_cols,
        train_end=train_end,
        l_max=l_max,
        val_frac=val_frac,
        fit_on_full_train=full_fit,
    )

    quality = sp["quality"]
    y_lvl = sp["y_lvl"]
    dates = sp["dates"]
    target_idx = sp["target_idx"]
    is_sub = sp["is_train"] if full_fit else sp["is_sub"]
    is_val = sp["is_val"]
    is_test = sp["is_test"]
    sub_raw_end = sp["fit_raw_end"]

    r_causal = quality["input_return"].astype(np.float64)
    r_target = quality["target_return"].astype(np.float64)
    valid_ret = quality["return_observed"].astype(bool)

    if int(window) > int(l_max):
        raise ValueError(f"window ({window}) cannot exceed l_max ({l_max}) without truncating splits.")

    ret_mean, ret_std = fit_masked_zscore(
        r_target[1 : sub_raw_end + 1], valid_ret[1 : sub_raw_end + 1]
    )
    r_causal_scaled = (r_causal - ret_mean) / ret_std
    r_target_scaled = (r_target - ret_mean) / ret_std

    feat_dim = y_lvl.shape[1]

    def _slice_windows(mask: np.ndarray) -> np.ndarray:
        idxs = target_idx[mask]
        out = np.empty((len(idxs), int(window), feat_dim), dtype=np.float32)
        for i, t in enumerate(idxs):
            out[i] = r_causal_scaled[t - int(window) : t].astype(np.float32)
        return out

    sub_idx = target_idx[is_sub]
    val_idx = target_idx[is_val]
    te_idx = target_idx[is_test]

    return {
        "window": int(window),
        "input_dim": int(feat_dim),
        "n_train": int(is_sub.sum()),
        "n_val": int(is_val.sum()),
        "n_test": int(is_test.sum()),
        "sub_raw_end": sub_raw_end,
        "subtrain_end": sp["subtrain_end"],
        "X_train": _slice_windows(is_sub),
        "y_train_scaled": r_target_scaled[sub_idx].astype(np.float32),
        "train_obs_mask": valid_ret[sub_idx],
        "X_val": _slice_windows(is_val),
        "val_level": y_lvl[val_idx],
        "val_anchor": quality["causal_level"][val_idx - 1],
        "val_obs_mask": valid_ret[val_idx],
        "val_dates": pd.to_datetime(dates[val_idx]),
        "X_test": _slice_windows(is_test),
        "eval_level": y_lvl[te_idx],
        "eval_anchor": quality["causal_level"][te_idx - 1],
        "eval_obs_mask": valid_ret[te_idx],
        "eval_dates": pd.to_datetime(dates[te_idx]),
        "target_scaler": {"mean": ret_mean, "std": ret_std},
    }


def _build_model_from_cfg(tensors: Dict[str, Any], cfg: Dict[str, Any]) -> LSTMForecaster:
    return LSTMForecaster(
        n_in=int(tensors["input_dim"]),
        hidden=int(cfg["hidden"]),
        layers=int(cfg["layers"]),
        dropout=float(cfg["dropout"]),
        n_out=len(cfg["endog_cols"]),
    )


@torch.no_grad()
def _predict_prices(net: LSTMForecaster, x_np: np.ndarray, anchor_np: np.ndarray, scaler: Dict[str, np.ndarray]) -> np.ndarray:
    net.eval()
    x_t = torch.from_numpy(x_np).float()
    t_mean = scaler["mean"].reshape(1, -1)
    t_std = scaler["std"].reshape(1, -1)
    ret_hat = net(x_t).cpu().numpy().astype(np.float64) * t_std + t_mean
    return anchor_np * (1.0 + ret_hat)


def fit_eval_lstm_seed(
    tensors: Dict[str, Any],
    cfg: Dict[str, Any],
    seed: int,
    ckpt_path: Optional[Path] = None,
    epoch_cb: Optional[Callable[[int, int, float], None]] = None,
) -> Dict[str, Any]:
    """Train standard 1-layer LSTMForecaster with Masked MSE and Val obs_RMSE early stopping."""
    set_reproducible_seed(int(seed), True)

    epochs = int(cfg["epochs"])
    batch_size = int(cfg["batch"])
    lr = float(cfg["lr"])
    weight_decay = float(cfg["weight_decay"])
    grad_clip = float(cfg.get("grad_clip", 1.0))
    lr_patience = int(cfg.get("lr_patience", 7))
    es_patience = cfg.get("early_stop_patience", 15)
    es_patience = int(es_patience) if es_patience is not None else None

    net = _build_model_from_cfg(tensors, cfg)
    n_params = int(sum(p.numel() for p in net.parameters() if p.requires_grad))

    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=lr_patience, min_lr=5e-5
    )

    x_tr_t = torch.from_numpy(tensors["X_train"]).float()
    y_tr_t = torch.from_numpy(tensors["y_train_scaled"]).float()
    m_tr_t = torch.from_numpy(tensors["train_obs_mask"].astype(np.float32))
    n_tr = len(x_tr_t)
    gen = torch.Generator().manual_seed(int(seed))

    val_lvl = tensors["val_level"]
    val_anc = tensors["val_anchor"]
    val_obs = tensors["val_obs_mask"]
    scaler = tensors["target_scaler"]

    fixed_epochs = bool(cfg.get("fixed_epochs", False))
    best_val_rmse = float("inf")
    best_epoch = 0
    epochs_no_imp = 0
    best_state = copy.deepcopy(net.state_dict())
    history_rows: List[Dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(n_tr, generator=gen)
        ep_losses = []
        for i in range(0, n_tr, batch_size):
            b = perm[i : i + batch_size]
            mb = m_tr_t[b]
            denom = mb.sum()
            if denom <= 0.0:
                continue
            opt.zero_grad(set_to_none=True)
            pred = net(x_tr_t[b])
            loss = (((pred - y_tr_t[b]) ** 2) * mb).sum() / denom
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), grad_clip)
            opt.step()
            ep_losses.append(float(loss.item()))

        if fixed_epochs:
            tr_mse = float(np.mean(ep_losses)) if ep_losses else float("nan")
            best_epoch = ep
            best_state = copy.deepcopy(net.state_dict())
            history_rows.append(
                {
                    "epoch": ep,
                    "train_masked_mse": tr_mse,
                    "lr": float(opt.param_groups[0]["lr"]),
                }
            )
            if epoch_cb is not None:
                epoch_cb(ep, epochs, tr_mse)
            continue

        val_pred_ep = _predict_prices(net, tensors["X_val"], val_anc, scaler)
        val_pm = compute_point_metrics_full(val_lvl, val_pred_ep, val_anc, val_obs)
        cur_val_rmse = float(val_pm["obs_RMSE"])
        if not cfg.get("constant_lr", False):
            scheduler.step(cur_val_rmse)

        if cur_val_rmse < best_val_rmse:
            best_val_rmse = cur_val_rmse
            best_epoch = ep
            epochs_no_imp = 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            epochs_no_imp += 1

        tr_mse = float(np.mean(ep_losses)) if ep_losses else float("nan")
        history_rows.append(
            {
                "epoch": ep,
                "train_masked_mse": tr_mse,
                "val_obs_RMSE": cur_val_rmse,
                "lr": float(opt.param_groups[0]["lr"]),
            }
        )
        if epoch_cb is not None:
            epoch_cb(ep, epochs, tr_mse)
        if es_patience is not None and epochs_no_imp >= es_patience:
            break

    net.load_state_dict(best_state)
    hist_df = pd.DataFrame(history_rows)
    hist_df["is_best_epoch"] = hist_df["epoch"] == best_epoch

    if cfg.get("save_checkpoint", True) and ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "seed": int(seed),
                "input_dim": int(tensors["input_dim"]),
                "window": int(tensors["window"]),
                "hidden": int(cfg["hidden"]),
                "layers": int(cfg["layers"]),
                "n_params": n_params,
                "best_epoch": best_epoch,
                "best_val_rmse": best_val_rmse,
                "state_dict": best_state,
            },
            ckpt_path,
        )

    val_pred = None if fixed_epochs else _predict_prices(net, tensors["X_val"], val_anc, scaler)
    eval_pred = _predict_prices(net, tensors["X_test"], tensors["eval_anchor"], scaler)
    return {
        "net": net,
        "n_params": n_params,
        "best_epoch": int(best_epoch),
        "best_val_rmse": float(best_val_rmse),
        "val_pred": val_pred,
        "eval_pred": eval_pred,
        "history_df": hist_df,
    }


def _agg(rows: List[Dict[str, Any]], key: str) -> tuple[float, float]:
    vals = [float(r[key]) for r in rows]
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mean_v, std_v


def _load_tensors(cfg: Dict[str, Any]) -> Dict[str, Any]:
    df_src = pd.read_csv(cfg["dataset_path"])
    return build_lstm_train_test_tensors(
        df_src=df_src,
        date_col=cfg["date_col"],
        endog_cols=list(cfg["endog_cols"]),
        imp_cols=list(cfg["imputed_flag_cols"]),
        train_end=cfg["train_end"],
        l_max=int(cfg["l_max"]),
        window=int(cfg["seq_len"]),
        val_frac=float(cfg.get("val_frac", 0.15)),
    )


def _summarize_and_save(
    cfg: Dict[str, Any],
    tensors: Dict[str, Any],
    seed_list: List[int],
    per_seed_rows: List[Dict[str, Any]],
    seed_records: List[Dict[str, Any]],
    seed_preds: List[np.ndarray],
    best_epochs: List[int],
    ckpt_paths: List[str],
    rep_history: Optional[pd.DataFrame],
    n_params: int,
    elapsed_sec: float,
) -> Dict[str, Any]:
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    provs = list(cfg["province_labels"])
    te_lvl = tensors["eval_level"]
    te_anc = tensors["eval_anchor"]
    te_obs = tensors["eval_obs_mask"]
    te_dates = tensors["eval_dates"]

    rep_pred = seed_preds[0]
    ens_pred = np.mean(np.stack(seed_preds, axis=0), axis=0)

    for tag, pred_mat in [("LSTM", rep_pred), ("LSTM_ensemble", ens_pred)]:
        frames = []
        for k, pv in enumerate(provs):
            frames.append(
                pd.DataFrame(
                    {
                        "date": te_dates,
                        "province": pv,
                        "y_true": te_lvl[:, k],
                        "y_pred": pred_mat[:, k],
                        "y_prev": te_anc[:, k],
                        "is_observed": te_obs[:, k].astype(bool),
                    }
                )
            )
        pd.concat(frames, ignore_index=True).to_csv(out_dir / f"predictions_{tag}.csv", index=False)

    by_df = compute_province_metrics(te_lvl, ens_pred, te_anc, te_obs, provs)
    by_df.to_csv(out_dir / "by_province_LSTM.csv", index=False)
    yearly_df = compute_yearly_breakdown(te_dates, te_lvl, ens_pred, te_anc, te_obs)
    yearly_df.to_csv(out_dir / "yearly_LSTM_ensemble.csv", index=False)

    pd.DataFrame(per_seed_rows).to_csv(out_dir / "per_seed_LSTM.csv", index=False)
    if rep_history is not None:
        rep_history.to_csv(out_dir / "history_LSTM_seed42.csv", index=False)

    rmse_m, rmse_s = _agg(seed_records, "obs_RMSE")
    mae_m, mae_s = _agg(seed_records, "obs_MAE")
    mape_m, mape_s = _agg(seed_records, "obs_MAPE")
    da_m, da_s = _agg(seed_records, "obs_DA")
    r2_ret_m, r2_ret_s = _agg(seed_records, "R2_ret")
    skill_m, skill_s = _agg(seed_records, "Skill_RMSE_pct")
    all_rmse_m, _ = _agg(seed_records, "all_RMSE")

    ens_pm = compute_point_metrics_full(te_lvl, ens_pred, te_anc, te_obs)

    summary = {
        "model": "LSTM",
        "config_id": cfg["config_id"],
        "representation": "simple_return",
        "include_exog": False,
        "seq_len": int(cfg["seq_len"]),
        "hidden": int(cfg["hidden"]),
        "layers": int(cfg["layers"]),
        "n_params": n_params,
        "n_eval_obs_cells": ens_pm["n_obs"],
        "metrics": {
            "RMSE": rmse_m,
            "MAE": mae_m,
            "MAPE (%)": mape_m,
            "sMAPE (%)": float(by_df["sMAPE (%)"].mean()),
            "R²": float(by_df["R²"].mean()),
            "R2_ret": r2_ret_m,
            "Skill_RMSE (%)": skill_m,
            "Đúng hướng (%)": da_m,
            "all_RMSE": all_rmse_m,
        },
        "seed_summary": {
            "n_seeds": len(seed_list),
            "seeds": seed_list,
            "best_epochs": best_epochs,
            "best_epoch_mean": float(np.mean(best_epochs)),
            "RMSE_mean": rmse_m,
            "RMSE_std": rmse_s,
            "MAE_mean": mae_m,
            "MAE_std": mae_s,
            "MAPE_mean": mape_m,
            "MAPE_std": mape_s,
            "R2_ret_mean": r2_ret_m,
            "R2_ret_std": r2_ret_s,
            "Skill_RMSE_mean": skill_m,
            "Skill_RMSE_std": skill_s,
            "DA_mean": da_m,
            "DA_std": da_s,
            "all_RMSE_mean": all_rmse_m,
            "checkpoints": ckpt_paths,
        },
        "ensemble_metrics": {
            "n_seeds": len(seed_list),
            "RMSE": ens_pm["obs_RMSE"],
            "MAE": ens_pm["obs_MAE"],
            "MAPE (%)": ens_pm["obs_MAPE"],
            "R2_ret": ens_pm["R2_ret"],
            "Skill_RMSE (%)": ens_pm["Skill_RMSE_pct"],
            "Đúng hướng (%)": ens_pm["obs_DA"],
            "all_RMSE": ens_pm["all_RMSE"],
        },
        "seconds": float(elapsed_sec),
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_dir / "metrics_LSTM.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    return summary


def run_lstm_pipeline(
    config_override: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> Dict[str, Any]:
    """Train and evaluate standalone LSTM across all configured seeds."""
    cfg = copy.deepcopy(LSTM_CONFIG)
    if config_override:
        cfg.update(config_override)

    t0 = time.perf_counter()
    tensors = _load_tensors(cfg)
    te_lvl, te_anc, te_obs = tensors["eval_level"], tensors["eval_anchor"], tensors["eval_obs_mask"]
    seed_list = [int(s) for s in cfg["seeds"]]
    ckpt_dir = Path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(
            f"[LSTM] L={cfg['seq_len']}, H={cfg['hidden']}, layers={cfg['layers']}, "
            f"subtrain={tensors['n_train']}, val={tensors['n_val']}, test={tensors['n_test']}, "
            f"obs_cells={int(te_obs.sum())}, seeds={seed_list}"
        )

    per_seed_rows, seed_records, seed_preds, best_epochs, ckpt_paths = [], [], [], [], []
    rep_history = None
    n_params = 0

    for idx_s, sd in enumerate(seed_list, 1):
        ckpt_p = ckpt_dir / f"LSTM_seed{sd}.pt"
        r_s = fit_eval_lstm_seed(tensors=tensors, cfg=cfg, seed=sd, ckpt_path=ckpt_p)
        n_params = int(r_s["n_params"])
        best_epochs.append(int(r_s["best_epoch"]))
        ckpt_paths.append(str(ckpt_p))
        seed_preds.append(r_s["eval_pred"])

        pm = compute_point_metrics_full(te_lvl, r_s["eval_pred"], te_anc, te_obs)
        seed_records.append({"seed": sd, **pm})
        per_seed_rows.append(
            {
                "seed": sd,
                "best_epoch": int(r_s["best_epoch"]),
                "val_RMSE": float(r_s["best_val_rmse"]),
                "test_RMSE": pm["obs_RMSE"],
                "test_MAE": pm["obs_MAE"],
                "test_MAPE": pm["obs_MAPE"],
                "test_R2_ret": pm["R2_ret"],
                "test_Skill_RMSE_pct": pm["Skill_RMSE_pct"],
                "test_DA": pm["obs_DA"],
                "test_all_RMSE": pm["all_RMSE"],
            }
        )
        if idx_s == 1:
            rep_history = r_s["history_df"]
        if progress_cb:
            progress_cb(
                f"  Seed {idx_s}/{len(seed_list)} ({sd}, best_ep={r_s['best_epoch']}): "
                f"val_RMSE={r_s['best_val_rmse']:,.2f} | test_RMSE={pm['obs_RMSE']:,.2f}, "
                f"R2_ret={pm['R2_ret']:.4f}, Skill={pm['Skill_RMSE_pct']:.2f}%, DA={pm['obs_DA']:.2f}%"
            )

    return _summarize_and_save(
        cfg=cfg,
        tensors=tensors,
        seed_list=seed_list,
        per_seed_rows=per_seed_rows,
        seed_records=seed_records,
        seed_preds=seed_preds,
        best_epochs=best_epochs,
        ckpt_paths=ckpt_paths,
        rep_history=rep_history,
        n_params=n_params,
        elapsed_sec=time.perf_counter() - t0,
    )


def evaluate_checkpoints(
    config_override: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> Dict[str, Any]:
    """Load saved LSTM checkpoints from checkpoint_dir and evaluate on Test without retraining."""
    cfg = copy.deepcopy(LSTM_CONFIG)
    if config_override:
        cfg.update(config_override)

    t0 = time.perf_counter()
    tensors = _load_tensors(cfg)
    te_lvl, te_anc, te_obs = tensors["eval_level"], tensors["eval_anchor"], tensors["eval_obs_mask"]
    seed_list = [int(s) for s in cfg["seeds"]]
    ckpt_dir = Path(cfg["checkpoint_dir"])

    per_seed_rows, seed_records, seed_preds, best_epochs, ckpt_paths = [], [], [], [], []
    n_params = 0

    for idx_s, sd in enumerate(seed_list, 1):
        ckpt_p = ckpt_dir / f"LSTM_seed{sd}.pt"
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        net = _build_model_from_cfg(tensors, cfg)
        net.load_state_dict(ckpt["state_dict"])
        n_params = int(sum(p.numel() for p in net.parameters() if p.requires_grad))
        best_ep = int(ckpt.get("best_epoch", 0))
        best_epochs.append(best_ep)
        ckpt_paths.append(str(ckpt_p))

        pred_s = _predict_prices(net, tensors["X_test"], te_anc, tensors["target_scaler"])
        seed_preds.append(pred_s)
        pm = compute_point_metrics_full(te_lvl, pred_s, te_anc, te_obs)
        seed_records.append({"seed": sd, **pm})
        per_seed_rows.append(
            {
                "seed": sd,
                "best_epoch": best_ep,
                "val_RMSE": float(ckpt.get("best_val_rmse", float("nan"))),
                "test_RMSE": pm["obs_RMSE"],
                "test_MAE": pm["obs_MAE"],
                "test_MAPE": pm["obs_MAPE"],
                "test_R2_ret": pm["R2_ret"],
                "test_Skill_RMSE_pct": pm["Skill_RMSE_pct"],
                "test_DA": pm["obs_DA"],
                "test_all_RMSE": pm["all_RMSE"],
            }
        )
        if progress_cb:
            progress_cb(
                f"  [Eval] Seed {idx_s}/{len(seed_list)} ({sd}): "
                f"obs_RMSE={pm['obs_RMSE']:,.2f}, R2_ret={pm['R2_ret']:.4f}, DA={pm['obs_DA']:.2f}%"
            )

    return _summarize_and_save(
        cfg=cfg,
        tensors=tensors,
        seed_list=seed_list,
        per_seed_rows=per_seed_rows,
        seed_records=seed_records,
        seed_preds=seed_preds,
        best_epochs=best_epochs,
        ckpt_paths=ckpt_paths,
        rep_history=None,
        n_params=n_params,
        elapsed_sec=time.perf_counter() - t0,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone LSTM (Simple Return) Trainer & Evaluator")
    parser.add_argument("--data", type=str, default=None, help="Path to data_daily_clean_v3.csv")
    parser.add_argument("--epochs", type=int, default=None, help="Training epochs (default: 100)")
    parser.add_argument("--seq-len", type=int, default=None, help="Lookback sequence length (default: 20)")
    parser.add_argument("--hidden", type=int, default=None, help="LSTM hidden size (default: 16)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Random seeds (default: 42 102 202 302 402)")
    parser.add_argument("--eval-only", action="store_true", help="Evaluate existing checkpoints without retraining")
    args = parser.parse_args()

    override = {}
    if args.data is not None:
        override["dataset_path"] = args.data
    if args.epochs is not None:
        override["epochs"] = args.epochs
    if args.seq_len is not None:
        override["seq_len"] = args.seq_len
    if args.hidden is not None:
        override["hidden"] = args.hidden
    if args.seeds is not None:
        override["seeds"] = args.seeds

    if args.eval_only:
        res = evaluate_checkpoints(config_override=override)
    else:
        res = run_lstm_pipeline(config_override=override)

    m = res["metrics"]
    print("\n=== LSTM Summary (5 seeds) ===")
    print(
        f"RMSE: {m['RMSE']:,.2f} | MAE: {m['MAE']:,.2f} | MAPE: {m['MAPE (%)']:.4f}% | "
        f"R2: {m['R²']:.6f} | DA: {m['Đúng hướng (%)']:.2f}%"
    )


if __name__ == "__main__":
    main()
