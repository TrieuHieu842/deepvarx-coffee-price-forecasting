# -*- coding: utf-8 -*-
"""Standalone DeepVAR (GaussianVecLSTM + Faithful, endogenous-only) and shared faithful core."""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import stats
from torch import nn
from torch.distributions import Independent, LowRankMultivariateNormal, Normal

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common_metrics import (
    Z_90,
    compute_point_metrics_full,
    compute_province_metrics,
    compute_yearly_breakdown,
    evaluate_mixture_probabilistic,
    fit_variance_scale_tau,
)
from modules.data_quality import fit_masked_zscore, prepare_causal_splits, read_v3_exogenous

DEEPVAR_CONFIG: Dict[str, Any] = {
    "model_name": "DeepVAR",
    "config_id": "GaussianVecLSTM_Faithful_L20_H32",
    "dataset_path": str(PROJECT_ROOT / "data" / "data_daily_clean_v3.csv"),
    "checkpoint_dir": str(PROJECT_ROOT / "checkpoints" / "DeepVAR"),
    "output_dir": str(PROJECT_ROOT / "outputs" / "DeepVAR"),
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
    "exog_cols": [],
    "province_labels": [
        "Đắk Lắk",
        "Lâm Đồng",
        "Gia Lai",
        "Đắk Nông",
    ],
    "representation": "simple_return",
    "include_exog": False,
    "seq_len": 20,
    "layers": 1,
    "hidden": 32,
    "rank": 2,
    "dropout": 0.1,
    "sigma_init": 1.0,
    "sigma_minimum": 1e-3,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "clip_gradient": 1.0,
    "batch": 32,
    "epochs": 100,
    "lr_patience": 7,
    "early_stop_patience": 18,
    "save_best_checkpoint": True,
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


class GaussianVecLSTM(nn.Module):
    """Faithful Gaussian Vector LSTM with Low-Rank + Diagonal Covariance.

    Mean branch (LSTM + mu_head) is trained strictly with Masked MSE.
    Covariance branch (D_head, W_head) receives detached hidden state and detached mu,
    so heteroscedastic NLL gradients never distort mean predictions.
    """

    def __init__(
        self,
        input_size: int,
        target_dim: int = 4,
        hidden: int = 32,
        layers: int = 1,
        rank: int = 2,
        dropout: float = 0.1,
        sigma_init: float = 1.0,
        sigma_minimum: float = 1e-3,
    ) -> None:
        super().__init__()
        self.input_size = int(input_size)
        self.target_dim = int(target_dim)
        self.hidden = int(hidden)
        self.layers = int(layers)
        self.rank = int(rank)
        self.dropout_rate = float(dropout)
        self.sigma_init = float(sigma_init)
        self.sigma_minimum = float(sigma_minimum)
        self.d_bias = math.log(math.expm1(self.sigma_init ** 2)) if self.sigma_init > 0.0 else 0.0

        self.lstm = nn.LSTM(
            input_size=self.input_size,
            hidden_size=self.hidden,
            num_layers=self.layers,
            batch_first=True,
            dropout=self.dropout_rate if self.layers > 1 else 0.0,
        )
        self.drop = nn.Dropout(self.dropout_rate) if self.dropout_rate > 0.0 else nn.Identity()

        self.mu_head = nn.Linear(self.hidden, self.target_dim)
        self.D_head = nn.Linear(self.hidden, self.target_dim)
        self.W_head = nn.Linear(self.hidden, self.target_dim * self.rank) if self.rank > 0 else None

        for mod in (self.mu_head, self.D_head, self.W_head):
            if mod is not None:
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)

    def forward(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        h_seq, _ = self.lstm(x)
        h_last = self.drop(h_seq[:, -1, :])

        mu = self.mu_head(h_last)

        # Faithful gradient separation: covariance heads see only detached features.
        h_cov = h_last.detach()
        D_diag = F.softplus(self.D_head(h_cov) + self.d_bias) + (self.sigma_minimum ** 2)
        if self.W_head is None or self.rank <= 0:
            W_mat = None
        else:
            W_mat = self.W_head(h_cov).reshape(x.shape[0], self.target_dim, self.rank)
        return mu, D_diag, W_mat


def _masked_lowrank_nll(
    mu_det: torch.Tensor,
    D_eff: torch.Tensor,
    W_mat: Optional[torch.Tensor],
    y_scaled: torch.Tensor,
    mask_bool: torch.Tensor,
) -> torch.Tensor:
    """Compute marginalized Low-Rank + Diagonal Gaussian NLL over valid dimensions per day."""
    K = y_scaled.shape[1]
    bit_weights = (2 ** torch.arange(K, device=mask_bool.device, dtype=torch.long)).unsqueeze(0)
    codes = (mask_bool.long() * bit_weights).sum(dim=1)

    nll_sum = y_scaled.new_zeros(())
    nll_cells = 0
    for code in torch.unique(codes):
        c_int = int(code.item())
        if c_int == 0:
            continue
        row_idx = (codes == code).nonzero(as_tuple=True)[0]
        obs_dims = [k for k in range(K) if (c_int >> k) & 1]
        mu_sub = mu_det[row_idx][:, obs_dims]
        y_sub = y_scaled[row_idx][:, obs_dims]
        D_sub = D_eff[row_idx][:, obs_dims]
        if W_mat is None:
            dist = Independent(Normal(mu_sub, torch.sqrt(D_sub)), 1)
        else:
            W_sub = W_mat[row_idx][:, obs_dims, :]
            dist = LowRankMultivariateNormal(loc=mu_sub, cov_factor=W_sub, cov_diag=D_sub)
        nll_sum = nll_sum + (-dist.log_prob(y_sub)).sum()
        nll_cells += len(row_idx) * len(obs_dims)

    return nll_sum / max(nll_cells / float(K), 1.0)


def faithful_loss(
    mu: torch.Tensor,
    D_diag: torch.Tensor,
    W_mat: Optional[torch.Tensor],
    y_scaled: torch.Tensor,
    obs_mask: torch.Tensor,
    use_imp_noise: bool = False,
    noise_var_scaled: Optional[torch.Tensor] = None,
    mse_weight: Optional[torch.Tensor] = None,
    use_imp_mse: Optional[bool] = None,
    imp_mask: Optional[torch.Tensor] = None,
    nll_weight: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Faithful MSE (mean) + detached Marginal/Joint Low-Rank NLL (covariance)."""
    eff_imp_mse = bool(use_imp_noise) if use_imp_mse is None else bool(use_imp_mse)

    if eff_imp_mse:
        if mse_weight is None:
            raise ValueError("Weighted MSE mode requires mse_weight.")
        w_sum = mse_weight.sum().clamp_min(1e-8)
        mse_loss = (((mu - y_scaled) ** 2) * mse_weight).sum() / w_sum
    else:
        m_f = obs_mask.float()
        denom = m_f.sum().clamp_min(1.0)
        mse_loss = (((mu - y_scaled) ** 2) * m_f).sum() / denom

    mu_det = mu.detach()
    if use_imp_noise:
        if noise_var_scaled is None:
            raise ValueError("ImpNoise mode requires noise_var_scaled.")
        D_eff = D_diag + noise_var_scaled
        if imp_mask is not None:
            nll_mask = imp_mask > 0.5
        elif mse_weight is not None:
            nll_mask = mse_weight > 0.0
        else:
            nll_mask = torch.ones_like(obs_mask, dtype=torch.bool)
    else:
        D_eff = D_diag
        nll_mask = obs_mask > 0.5

    nll_loss = _masked_lowrank_nll(mu_det, D_eff, W_mat, y_scaled, nll_mask)
    return mse_loss + float(nll_weight) * nll_loss, mse_loss.detach(), nll_loss.detach()


def build_faithful_tensors(
    df_src: pd.DataFrame,
    date_col: str,
    endog_cols: Sequence[str],
    imp_cols: Sequence[str],
    train_end: Any,
    exog_cols: Optional[Sequence[str]] = None,
    l_max: int = 20,
    seq_len: int = 20,
    val_frac: float = 0.15,
    full_fit: bool = False,
) -> Dict[str, Any]:
    """Build causal Sub-train / Val / Test tensors for DeepVAR (exog=[]) or DeepVARX (exog=[6])."""
    ex_cols = list(exog_cols) if exog_cols else []
    if int(seq_len) > int(l_max):
        raise ValueError(f"seq_len ({seq_len}) cannot exceed l_max ({l_max}) without truncating splits.")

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

    m = sp["df"]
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

    ret_mean, ret_std = fit_masked_zscore(
        r_target[1 : sub_raw_end + 1], valid_ret[1 : sub_raw_end + 1]
    )
    r_causal_scaled = ((r_causal - ret_mean) / ret_std).astype(np.float32)
    r_target_scaled = ((r_target - ret_mean) / ret_std).astype(np.float32)

    noise_var = quality["target_noise_var"].astype(np.float64)
    noise_var_scaled = (noise_var / (ret_std.reshape(1, -1) ** 2)).astype(np.float32)

    # Inverse-variance weights for ImpNoise ablation (1.0 on observed returns, 0.0 if interpolation crosses fit_end)
    valid_within_fit = quality["label_within_fit"].astype(bool)
    base_var = ret_std.reshape(1, -1) ** 2
    mse_weight = (1.0 / (1.0 + noise_var / np.maximum(base_var, 1e-12))).astype(np.float32)
    mse_weight = np.where(valid_within_fit, mse_weight, 0.0).astype(np.float32)

    if ex_cols:
        x_raw = read_v3_exogenous(m, ex_cols)
        x_sub = x_raw[: sub_raw_end + 1]
        ex_mean = x_sub.mean(axis=0)
        ex_std = np.where(x_sub.std(axis=0, ddof=0) < 1e-12, 1.0, x_sub.std(axis=0, ddof=0))
        x_scaled = ((x_raw - ex_mean) / ex_std).astype(np.float32)
        seq_features = np.concatenate([r_causal_scaled, x_scaled], axis=1)
    else:
        ex_mean = np.zeros(0, dtype=np.float64)
        ex_std = np.ones(0, dtype=np.float64)
        seq_features = r_causal_scaled

    in_dim = seq_features.shape[1]

    def _pack(mask: np.ndarray) -> Dict[str, Any]:
        idxs = target_idx[mask]
        x_win = np.empty((len(idxs), int(seq_len), in_dim), dtype=np.float32)
        for i, t in enumerate(idxs):
            x_win[i] = seq_features[t - int(seq_len) : t]
        return {
            "X": x_win,
            "y_scaled": r_target_scaled[idxs],
            "obs_mask": valid_ret[idxs],
            "imp_mask": valid_within_fit[idxs],
            "noise_var_scaled": noise_var_scaled[idxs],
            "mse_weight": mse_weight[idxs],
            "anchor_level": quality["causal_level"][idxs - 1],
            "target_level": y_lvl[idxs],
            "target_dates": dates[idxs],
            "n_samples": int(len(idxs)),
        }

    return {
        "include_exog": bool(ex_cols),
        "exog_cols": ex_cols,
        "seq_len": int(seq_len),
        "input_size": int(in_dim),
        "target_dim": int(y_lvl.shape[1]),
        "ret_mean": ret_mean,
        "ret_std": ret_std,
        "exog_mean": ex_mean,
        "exog_std": ex_std,
        "sub_raw_end": sub_raw_end,
        "subtrain_end": sp["subtrain_end"],
        "subtrain": _pack(is_sub),
        "val": _pack(is_val),
        "test": _pack(is_test),
    }


@torch.no_grad()
def evaluate_faithful_split(
    model: GaussianVecLSTM,
    split_dict: Dict[str, Any],
    ret_mean: np.ndarray,
    ret_std: np.ndarray,
    batch_size: int = 256,
) -> Dict[str, Any]:
    """Evaluate exact 1-step analytical Gaussian predictions (VND/kg) and Joint NLL."""
    model.eval()
    x_t = torch.from_numpy(split_dict["X"])
    N = x_t.shape[0]
    mus, Ds, Ws = [], [], []
    for i in range(0, N, batch_size):
        mu_b, D_b, W_b = model(x_t[i : i + batch_size])
        mus.append(mu_b.cpu().numpy())
        Ds.append(D_b.cpu().numpy())
        if W_b is not None:
            Ws.append(W_b.cpu().numpy())

    mu_sc = np.concatenate(mus, axis=0).astype(np.float64)
    D_sc = np.concatenate(Ds, axis=0).astype(np.float64)
    W_sc = np.concatenate(Ws, axis=0).astype(np.float64) if Ws else None

    rm = ret_mean.reshape(1, -1)
    rs = ret_std.reshape(1, -1)
    mu_r = mu_sc * rs + rm
    D_r = D_sc * (rs ** 2)
    K = mu_r.shape[1]

    sigma_r = np.einsum("ni,ij->nij", D_r, np.eye(K, dtype=np.float64))
    if W_sc is not None:
        W_r = W_sc * ret_std.reshape(1, K, 1)
        sigma_r = sigma_r + np.einsum("nir,njr->nij", W_r, W_r)

    anc = np.asarray(split_dict["anchor_level"], dtype=np.float64)
    y_true = np.asarray(split_dict["target_level"], dtype=np.float64)
    obs_m = np.asarray(split_dict["obs_mask"], dtype=bool)

    y_pred = anc * (1.0 + mu_r)
    cov_price = sigma_r * (anc[:, :, None] * anc[:, None, :])
    std_price = np.sqrt(np.maximum(np.diagonal(cov_price, axis1=1, axis2=2), 1e-12))

    if not (np.all(np.isfinite(y_pred)) and np.all(np.isfinite(cov_price))):
        raise ValueError("Non-finite predictions or covariances detected.")
    min_eig = float(np.min(np.linalg.eigvalsh(cov_price)))
    if min_eig <= 0.0:
        raise ValueError(f"Non-SPD covariance detected: min_eig={min_eig}")

    pm = compute_point_metrics_full(y_true, y_pred, anc, obs_m)
    std_r = np.sqrt(np.maximum(np.diagonal(sigma_r, axis1=1, axis2=2), 1e-12))
    max_neg_prob = float(np.max(stats.norm.cdf(-(1.0 + mu_r) / std_r)))

    full_days = np.all(obs_m, axis=1)
    r_true = (y_true - anc) / anc
    jnlls = []
    for t in np.flatnonzero(full_days):
        diff = r_true[t] - mu_r[t]
        sign, logdet = np.linalg.slogdet(sigma_r[t])
        if sign > 0 and np.isfinite(logdet):
            quad = float(diff.T @ np.linalg.solve(sigma_r[t], diff))
            jnlls.append(0.5 * (K * math.log(2.0 * math.pi) + logdet + quad))
    joint_nll_ret = float(np.mean(jnlls)) if jnlls else float("nan")

    return {
        "pred": y_pred,
        "std": std_price,
        "cov": cov_price,
        "obs_rmse": pm["obs_RMSE"],
        "joint_nll_return": joint_nll_ret,
        "max_neg_price_prob": max_neg_prob,
        "min_eig": min_eig,
    }


def fit_eval_faithful_seed(
    tensors: Dict[str, Any],
    cfg: Dict[str, Any],
    seed: int,
    ckpt_path: Optional[Path] = None,
    use_imp_noise: bool = False,
    progress_cb: Optional[Callable[[str], None]] = None,
    epoch_cb: Optional[Callable[[int, int, float, float], None]] = None,
    use_imp_mse: Optional[bool] = None,
) -> Dict[str, Any]:
    """Train GaussianVecLSTM + Faithful with Val obs_RMSE selection & early stopping."""
    set_reproducible_seed(int(seed), True)
    eff_imp_mse = bool(use_imp_noise) if use_imp_mse is None else bool(use_imp_mse)
    nll_weight = float(cfg.get("nll_weight", 1.0))

    epochs = int(cfg.get("epochs", 100))
    batch_size = int(cfg.get("batch", 32))
    lr = float(cfg.get("lr", 1e-3))
    weight_decay = float(cfg.get("weight_decay", 1e-4))
    clip_grad = float(cfg.get("clip_gradient", 1.0))
    lr_patience = int(cfg.get("lr_patience", 7))
    es_patience = cfg.get("early_stop_patience", 18)
    es_patience = int(es_patience) if es_patience is not None else None
    save_best = bool(cfg.get("save_best_checkpoint", True))

    model = GaussianVecLSTM(
        input_size=int(tensors["input_size"]),
        target_dim=int(tensors["target_dim"]),
        hidden=int(cfg["hidden"]),
        layers=int(cfg["layers"]),
        rank=int(cfg["rank"]),
        dropout=float(cfg["dropout"]),
        sigma_init=float(cfg.get("sigma_init", 1.0)),
        sigma_minimum=float(cfg.get("sigma_minimum", 1e-3)),
    )
    n_params = int(sum(p.numel() for p in model.parameters() if p.requires_grad))

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=lr_patience, min_lr=5e-5
    )

    tr = tensors["subtrain"]
    x_tr = torch.from_numpy(tr["X"])
    y_tr = torch.from_numpy(tr["y_scaled"])
    m_tr = torch.from_numpy(tr["obs_mask"].astype(np.float32))
    imp_m_tr = torch.from_numpy(tr.get("imp_mask", tr["obs_mask"]).astype(np.float32))
    nv_tr = torch.from_numpy(tr["noise_var_scaled"])
    mw_tr = torch.from_numpy(tr["mse_weight"])
    n_tr = int(tr["n_samples"])

    gen = torch.Generator().manual_seed(int(seed))
    ret_mean = tensors["ret_mean"]
    ret_std = tensors["ret_std"]

    fixed_epochs = bool(cfg.get("fixed_epochs", False))
    best_val_rmse = float("inf")
    best_epoch = 0
    epochs_no_imp = 0
    best_state = copy.deepcopy(model.state_dict())
    history_rows: List[Dict[str, Any]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        mses, nlls = [], []
        for s in range(0, n_tr, batch_size):
            idx = perm[s : s + batch_size]
            if (not eff_imp_mse) and (not use_imp_noise) and (m_tr[idx].sum() <= 0.0):
                continue
            if (eff_imp_mse or use_imp_noise) and (imp_m_tr[idx].sum() <= 0.0):
                continue
            optimizer.zero_grad(set_to_none=True)
            mu_b, D_b, W_b = model(x_tr[idx])
            loss, mse_v, nll_v = faithful_loss(
                mu_b, D_b, W_b, y_tr[idx], m_tr[idx],
                use_imp_noise=use_imp_noise,
                noise_var_scaled=nv_tr[idx],
                mse_weight=mw_tr[idx],
                use_imp_mse=eff_imp_mse,
                imp_mask=imp_m_tr[idx],
                nll_weight=nll_weight,
            )
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at seed={seed}, epoch={epoch}: {loss.item()}")
            loss.backward()
            mean_params = list(model.lstm.parameters()) + list(model.mu_head.parameters())
            cov_params = list(model.D_head.parameters()) + (
                list(model.W_head.parameters()) if model.W_head is not None else []
            )
            torch.nn.utils.clip_grad_norm_(mean_params, clip_grad)
            torch.nn.utils.clip_grad_norm_(cov_params, clip_grad)
            optimizer.step()
            mses.append(float(mse_v.item()))
            nlls.append(float(nll_v.item()))

        if fixed_epochs:
            tr_mse = float(np.mean(mses)) if mses else float("nan")
            tr_nll = float(np.mean(nlls)) if nlls else float("nan")
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            history_rows.append(
                {
                    "epoch": epoch,
                    "train_mse": tr_mse,
                    "train_nll": tr_nll,
                    "lr": float(optimizer.param_groups[0]["lr"]),
                }
            )
            if epoch_cb is not None:
                epoch_cb(epoch, epochs, tr_mse, tr_nll)
            continue

        val_eval = evaluate_faithful_split(model, tensors["val"], ret_mean, ret_std, batch_size=256)
        cur_val_rmse = float(val_eval["obs_rmse"])
        cur_val_nll = float(val_eval["joint_nll_return"])
        if not cfg.get("constant_lr", False):
            scheduler.step(cur_val_rmse)
        cur_lr = float(optimizer.param_groups[0]["lr"])

        if cur_val_rmse < best_val_rmse:
            best_val_rmse = cur_val_rmse
            best_epoch = epoch
            epochs_no_imp = 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            epochs_no_imp += 1

        tr_mse = float(np.mean(mses)) if mses else float("nan")
        tr_nll = float(np.mean(nlls)) if nlls else float("nan")
        history_rows.append(
            {
                "epoch": epoch,
                "train_mse": tr_mse,
                "train_nll": tr_nll,
                "val_obs_RMSE": cur_val_rmse,
                "val_joint_nll_ret": cur_val_nll,
                "lr": cur_lr,
            }
        )
        if progress_cb is not None and (epoch == 1 or epoch % 25 == 0 or epoch == epochs):
            progress_cb(
                f"    [Seed {seed}] Ep {epoch}/{epochs}: tr_mse={tr_mse:.4f}, tr_nll={tr_nll:.4f}, "
                f"val_RMSE={cur_val_rmse:,.2f}, val_retNLL={cur_val_nll:.4f} (best_ep={best_epoch})"
            )
        if epoch_cb is not None:
            epoch_cb(epoch, epochs, tr_mse, tr_nll)
        if es_patience is not None and epochs_no_imp >= es_patience:
            break

    hist_df = pd.DataFrame(history_rows)
    hist_df["is_best_epoch"] = hist_df["epoch"] == best_epoch

    if save_best and ckpt_path is not None:
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "seed": int(seed),
                "arch": "GaussianVecLSTM_Faithful",
                "include_exog": bool(tensors["include_exog"]),
                "exog_cols": list(tensors["exog_cols"]),
                "seq_len": int(tensors["seq_len"]),
                "input_size": int(tensors["input_size"]),
                "target_dim": int(tensors["target_dim"]),
                "hidden": int(cfg["hidden"]),
                "layers": int(cfg["layers"]),
                "rank": int(cfg["rank"]),
                "dropout": float(cfg["dropout"]),
                "use_imp_noise": bool(use_imp_noise),
                "n_params": n_params,
                "best_epoch": best_epoch,
                "best_val_rmse": best_val_rmse,
                "state_dict": best_state,
            },
            ckpt_path,
        )

    model.load_state_dict(best_state)
    val_best = (
        dict.fromkeys(("pred", "std", "cov", "max_neg_price_prob"))
        if fixed_epochs else evaluate_faithful_split(model, tensors["val"], ret_mean, ret_std, batch_size=256)
    )
    te_best = evaluate_faithful_split(model, tensors["test"], ret_mean, ret_std, batch_size=256)

    return {
        "best_epoch": int(best_epoch),
        "best_val_rmse": float(best_val_rmse),
        "val_pred": val_best["pred"],
        "val_std": val_best["std"],
        "val_cov": val_best["cov"],
        "val_max_neg_price_prob": val_best["max_neg_price_prob"],
        "eval_pred": te_best["pred"],
        "eval_std": te_best["std"],
        "eval_cov": te_best["cov"],
        "eval_max_neg_price_prob": te_best["max_neg_price_prob"],
        "history_df": hist_df,
        "net": model,
        "n_params": n_params,
        "input_size": model.input_size,
    }


def _agg(rows: List[Dict[str, Any]], key: str) -> Tuple[float, float]:
    vals = [float(r[key]) for r in rows]
    mean_v = float(np.mean(vals))
    std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return mean_v, std_v


def summarize_and_save_faithful(
    cfg: Dict[str, Any],
    tensors: Dict[str, Any],
    seed_list: List[int],
    seed_results: List[Dict[str, Any]],
    ckpt_paths: List[str],
    elapsed_sec: float,
) -> Dict[str, Any]:
    """Summarize single-seed Mean +/- Std AND 5-seed Ensemble (Raw & Val-calibrated)."""
    model_name = str(cfg["model_name"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    provs = list(cfg["province_labels"])
    val_lvl = tensors["val"]["target_level"]
    val_obs = tensors["val"]["obs_mask"]
    val_anc = tensors["val"]["anchor_level"]

    te_lvl = tensors["test"]["target_level"]
    te_anc = tensors["test"]["anchor_level"]
    te_obs = tensors["test"]["obs_mask"]
    te_dates = pd.to_datetime(tensors["test"]["target_dates"])

    val_means = [r["val_pred"] for r in seed_results]
    val_covs = [r["val_cov"] for r in seed_results]
    te_means = [r["eval_pred"] for r in seed_results]
    te_stds = [r["eval_std"] for r in seed_results]
    te_covs = [r["eval_cov"] for r in seed_results]
    best_epochs = [int(r["best_epoch"]) for r in seed_results]
    n_params = int(seed_results[0]["n_params"])
    in_size = int(seed_results[0]["input_size"])

    tau_mix = fit_variance_scale_tau(val_lvl, val_means, val_covs, val_obs)
    single_taus: List[float] = []
    per_seed_rows: List[Dict[str, Any]] = []
    val_seed_records, val_prob_records = [], []
    te_seed_records, te_prob_raw_records, te_prob_cal_records = [], [], []

    for sd, r_s in zip(seed_list, seed_results):
        tau_s = fit_variance_scale_tau(val_lvl, [r_s["val_pred"]], [r_s["val_cov"]], val_obs)
        single_taus.append(tau_s)

        v_pm = compute_point_metrics_full(val_lvl, r_s["val_pred"], val_anc, val_obs)
        v_pr = evaluate_mixture_probabilistic(val_lvl, [r_s["val_pred"]], [r_s["val_cov"]], val_obs, tau=tau_s, n_samples=150)

        t_pm = compute_point_metrics_full(te_lvl, r_s["eval_pred"], te_anc, te_obs)
        t_pr_raw = evaluate_mixture_probabilistic(te_lvl, [r_s["eval_pred"]], [r_s["eval_cov"]], te_obs, tau=1.0, n_samples=200)
        t_pr_cal = evaluate_mixture_probabilistic(te_lvl, [r_s["eval_pred"]], [r_s["eval_cov"]], te_obs, tau=tau_s, n_samples=200)
        t_pr_raw["max_neg_price_prob"] = float(r_s["eval_max_neg_price_prob"])
        t_pr_cal["max_neg_price_prob"] = float(r_s["eval_max_neg_price_prob"])

        val_seed_records.append({"seed": sd, **v_pm})
        val_prob_records.append({"seed": sd, **v_pr})
        te_seed_records.append({"seed": sd, **t_pm})
        te_prob_raw_records.append({"seed": sd, **t_pr_raw})
        te_prob_cal_records.append({"seed": sd, **t_pr_cal})

        per_seed_rows.append(
            {
                "seed": sd,
                "best_epoch": int(r_s["best_epoch"]),
                "tau_val": tau_s,
                "val_RMSE": v_pm["obs_RMSE"],
                "val_JointNLL_cal": v_pr["joint_nll_full_days"],
                "test_RMSE": t_pm["obs_RMSE"],
                "test_MAE": t_pm["obs_MAE"],
                "test_MAPE": t_pm["obs_MAPE"],
                "test_R2_ret": t_pm["R2_ret"],
                "test_Skill_RMSE_pct": t_pm["Skill_RMSE_pct"],
                "test_DA": t_pm["obs_DA"],
                "test_MarginalNLL_raw": t_pr_raw["marginal_nll"],
                "test_JointNLL_raw": t_pr_raw["joint_nll_full_days"],
                "test_Cov90_raw": t_pr_raw["coverage_90_pct"],
                "test_MarginalNLL_cal": t_pr_cal["marginal_nll"],
                "test_JointNLL_cal": t_pr_cal["joint_nll_full_days"],
                "test_EnergyScore_cal": t_pr_cal["energy_score"],
                "test_Coverage90_cal": t_pr_cal["coverage_90_pct"],
                "test_Width90_cal": t_pr_cal["width_90_vnd"],
                "test_Winkler90_cal": t_pr_cal["winkler_90_vnd"],
            }
        )

    ens_mean = np.mean(np.stack(te_means, axis=0), axis=0)
    ens_pm = compute_point_metrics_full(te_lvl, ens_mean, te_anc, te_obs)
    ens_pr_raw = evaluate_mixture_probabilistic(te_lvl, te_means, te_covs, te_obs, tau=1.0, n_samples=200)
    ens_pr_cal = evaluate_mixture_probabilistic(te_lvl, te_means, te_covs, te_obs, tau=tau_mix, n_samples=200)

    rep_pred, rep_std = te_means[0], te_stds[0]
    frames_rep = []
    for k, pv in enumerate(provs):
        frames_rep.append(
            pd.DataFrame(
                {
                    "date": te_dates,
                    "province": pv,
                    "y_true": te_lvl[:, k],
                    "y_pred": rep_pred[:, k],
                    "y_prev": te_anc[:, k],
                    "is_observed": te_obs[:, k].astype(bool),
                    "y_std": rep_std[:, k],
                    "pi90_lo": rep_pred[:, k] - Z_90 * rep_std[:, k],
                    "pi90_hi": rep_pred[:, k] + Z_90 * rep_std[:, k],
                }
            )
        )
    pd.concat(frames_rep, ignore_index=True).to_csv(out_dir / f"predictions_{model_name}.csv", index=False)

    ens_var_diag = np.mean(
        [np.diagonal(c, axis1=1, axis2=2) * (tau_mix ** 2) + (m - ens_mean) ** 2 for m, c in zip(te_means, te_covs)],
        axis=0,
    )
    ens_std = np.sqrt(np.maximum(ens_var_diag, 1e-12))
    frames_ens = []
    for k, pv in enumerate(provs):
        frames_ens.append(
            pd.DataFrame(
                {
                    "date": te_dates,
                    "province": pv,
                    "y_true": te_lvl[:, k],
                    "y_pred": ens_mean[:, k],
                    "y_prev": te_anc[:, k],
                    "is_observed": te_obs[:, k].astype(bool),
                    "y_std_cal": ens_std[:, k],
                    "pi90_lo_cal": ens_mean[:, k] - Z_90 * ens_std[:, k],
                    "pi90_hi_cal": ens_mean[:, k] + Z_90 * ens_std[:, k],
                }
            )
        )
    pd.concat(frames_ens, ignore_index=True).to_csv(out_dir / f"predictions_{model_name}_ensemble.csv", index=False)

    by_df = compute_province_metrics(te_lvl, ens_mean, te_anc, te_obs, provs)
    by_df.to_csv(out_dir / f"by_province_{model_name}.csv", index=False)
    yearly_df = compute_yearly_breakdown(
        te_dates, te_lvl, ens_mean, te_anc, te_obs,
        means_list=te_means, covs_list=te_covs, tau=tau_mix,
    )
    yearly_df.to_csv(out_dir / f"yearly_{model_name}_ensemble.csv", index=False)
    pd.DataFrame(per_seed_rows).to_csv(out_dir / f"per_seed_{model_name}.csv", index=False)
    if seed_results[0].get("history_df") is not None:
        seed_results[0]["history_df"].to_csv(out_dir / f"history_{model_name}_seed42.csv", index=False)

    rmse_m, rmse_s = _agg(te_seed_records, "obs_RMSE")
    mae_m, mae_s = _agg(te_seed_records, "obs_MAE")
    mape_m, mape_s = _agg(te_seed_records, "obs_MAPE")
    da_m, da_s = _agg(te_seed_records, "obs_DA")
    r2_ret_m, r2_ret_s = _agg(te_seed_records, "R2_ret")
    skill_m, skill_s = _agg(te_seed_records, "Skill_RMSE_pct")
    all_rmse_m, _ = _agg(te_seed_records, "all_RMSE")

    v_rmse_m, v_rmse_s = _agg(val_seed_records, "obs_RMSE")
    v_jnll_m, v_jnll_s = _agg(val_prob_records, "joint_nll_full_days")
    v_cov_m, v_cov_s = _agg(val_prob_records, "coverage_90_pct")

    def _pack_prob(recs: List[Dict[str, Any]]) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for pk_name, out_name in [
            ("marginal_nll", "Marginal_NLL"),
            ("joint_nll_full_days", "Joint_NLL"),
            ("energy_score", "Energy_Score"),
            ("coverage_90_pct", "Coverage_90"),
            ("width_90_vnd", "Width_90"),
            ("winkler_90_vnd", "Winkler_90"),
        ]:
            mv, sv = _agg(recs, pk_name)
            out[f"{out_name}_mean"] = mv
            out[f"{out_name}_std"] = sv
        out["Max_Neg_Price_Prob"] = float(max(r["max_neg_price_prob"] for r in recs))
        return out

    summary = {
        "model": model_name,
        "config_id": cfg["config_id"],
        "arch": "GaussianVecLSTM_Faithful",
        "representation": "simple_return",
        "include_exog": bool(cfg.get("include_exog", False)),
        "exog_cols": list(cfg.get("exog_cols", [])),
        "seq_len": int(cfg["seq_len"]),
        "hidden": int(cfg["hidden"]),
        "layers": int(cfg["layers"]),
        "rank": int(cfg["rank"]),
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
            "tau_single_mean": float(np.mean(single_taus)),
            "tau_single_std": float(np.std(single_taus, ddof=1)) if len(single_taus) > 1 else 0.0,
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
            "best_epochs": best_epochs,
            "best_epoch_mean": float(np.mean(best_epochs)),
            "best_epoch_std": float(np.std(best_epochs, ddof=1)) if len(best_epochs) > 1 else 0.0,
            "input_size": in_size,
            "n_params": n_params,
            "checkpoints": ckpt_paths,
            "val_RMSE_mean": v_rmse_m,
            "val_RMSE_std": v_rmse_s,
            "val_Joint_NLL_mean": v_jnll_m,
            "val_Joint_NLL_std": v_jnll_s,
            "val_Coverage_90_mean": v_cov_m,
            "val_Coverage_90_std": v_cov_s,
        },
        "prob_metrics_raw": _pack_prob(te_prob_raw_records),
        "prob_metrics": _pack_prob(te_prob_cal_records),
        "ensemble_metrics": {
            "n_seeds": len(seed_list),
            "tau_mix": float(tau_mix),
            "RMSE": ens_pm["obs_RMSE"],
            "MAE": ens_pm["obs_MAE"],
            "MAPE (%)": ens_pm["obs_MAPE"],
            "R2_ret": ens_pm["R2_ret"],
            "Skill_RMSE (%)": ens_pm["Skill_RMSE_pct"],
            "Đúng hướng (%)": ens_pm["obs_DA"],
            "all_RMSE": ens_pm["all_RMSE"],
            "raw": {
                "Marginal_NLL": ens_pr_raw["marginal_nll"],
                "Joint_NLL": ens_pr_raw["joint_nll_full_days"],
                "Energy_Score": ens_pr_raw["energy_score"],
                "Coverage_90": ens_pr_raw["coverage_90_pct"],
                "Width_90": ens_pr_raw["width_90_vnd"],
                "Winkler_90": ens_pr_raw["winkler_90_vnd"],
            },
            "calibrated": {
                "Marginal_NLL": ens_pr_cal["marginal_nll"],
                "Joint_NLL": ens_pr_cal["joint_nll_full_days"],
                "Energy_Score": ens_pr_cal["energy_score"],
                "Coverage_90": ens_pr_cal["coverage_90_pct"],
                "Width_90": ens_pr_cal["width_90_vnd"],
                "Winkler_90": ens_pr_cal["winkler_90_vnd"],
            },
        },
        "seconds": float(elapsed_sec),
        "evaluated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(out_dir / f"metrics_{model_name}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def run_faithful_pipeline(
    cfg: Dict[str, Any],
    use_imp_noise: bool = False,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> Dict[str, Any]:
    """Train & evaluate GaussianVecLSTM + Faithful across all configured seeds."""
    t0 = time.perf_counter()
    df_src = pd.read_csv(cfg["dataset_path"])
    tensors = build_faithful_tensors(
        df_src=df_src,
        date_col=cfg["date_col"],
        endog_cols=list(cfg["endog_cols"]),
        imp_cols=list(cfg["imputed_flag_cols"]),
        train_end=cfg["train_end"],
        exog_cols=list(cfg.get("exog_cols", [])),
        l_max=int(cfg["l_max"]),
        seq_len=int(cfg["seq_len"]),
        val_frac=float(cfg.get("val_frac", 0.15)),
    )

    model_name = str(cfg["model_name"])
    seed_list = [int(s) for s in cfg["seeds"]]
    ckpt_dir = Path(cfg["checkpoint_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if progress_cb:
        progress_cb(
            f"[{model_name}] Config={cfg['config_id']} | seq_len={cfg['seq_len']}, hidden={cfg['hidden']}, "
            f"exog={len(cfg.get('exog_cols', []))}, imp_noise={use_imp_noise} | "
            f"subtrain={tensors['subtrain']['n_samples']}, val={tensors['val']['n_samples']}, "
            f"test={tensors['test']['n_samples']}, obs_cells={int(tensors['test']['obs_mask'].sum())}"
        )

    seed_results, ckpt_paths = [], []
    for idx_s, sd in enumerate(seed_list, 1):
        ckpt_p = ckpt_dir / f"{model_name}_seed{sd}.pt"
        r_s = fit_eval_faithful_seed(
            tensors=tensors,
            cfg=cfg,
            seed=sd,
            ckpt_path=ckpt_p,
            use_imp_noise=use_imp_noise,
            progress_cb=progress_cb,
        )
        seed_results.append(r_s)
        ckpt_paths.append(str(ckpt_p))

        te_pm = compute_point_metrics_full(
            tensors["test"]["target_level"], r_s["eval_pred"], tensors["test"]["anchor_level"], tensors["test"]["obs_mask"]
        )
        if progress_cb:
            progress_cb(
                f"  Seed {idx_s}/{len(seed_list)} ({sd}, best_ep={r_s['best_epoch']}, params={r_s['n_params']}): "
                f"val_RMSE={r_s['best_val_rmse']:,.2f} | test_RMSE={te_pm['obs_RMSE']:,.2f}, "
                f"R2_ret={te_pm['R2_ret']:.4f}, Skill={te_pm['Skill_RMSE_pct']:.2f}%, DA={te_pm['obs_DA']:.2f}%"
            )

    summary = summarize_and_save_faithful(
        cfg=cfg,
        tensors=tensors,
        seed_list=seed_list,
        seed_results=seed_results,
        ckpt_paths=ckpt_paths,
        elapsed_sec=time.perf_counter() - t0,
    )
    if progress_cb:
        em = summary["ensemble_metrics"]
        progress_cb(
            f"  [{model_name} 5-Seed Ensemble] RMSE={em['RMSE']:,.2f}, R2_ret={em['R2_ret']:.4f}, "
            f"Skill={em['Skill_RMSE (%)']:.2f}%, DA={em['Đúng hướng (%)']:.2f}%, "
            f"JointNLL(cal)={em['calibrated']['Joint_NLL']:.4f}, "
            f"Cov90(cal)={em['calibrated']['Coverage_90']:.2f}% (tau={em['tau_mix']:.3f})"
        )
    return summary


def evaluate_faithful_checkpoints(
    cfg: Dict[str, Any],
    progress_cb: Optional[Callable[[str], None]] = print,
) -> Dict[str, Any]:
    """Load saved GaussianVecLSTM checkpoints and evaluate on Val/Test without retraining."""
    t0 = time.perf_counter()
    df_src = pd.read_csv(cfg["dataset_path"])
    tensors = build_faithful_tensors(
        df_src=df_src,
        date_col=cfg["date_col"],
        endog_cols=list(cfg["endog_cols"]),
        imp_cols=list(cfg["imputed_flag_cols"]),
        train_end=cfg["train_end"],
        exog_cols=list(cfg.get("exog_cols", [])),
        l_max=int(cfg["l_max"]),
        seq_len=int(cfg["seq_len"]),
        val_frac=float(cfg.get("val_frac", 0.15)),
    )

    model_name = str(cfg["model_name"])
    seed_list = [int(s) for s in cfg["seeds"]]
    ckpt_dir = Path(cfg["checkpoint_dir"])
    ret_mean, ret_std = tensors["ret_mean"], tensors["ret_std"]

    seed_results, ckpt_paths = [], []
    for sd in seed_list:
        ckpt_p = ckpt_dir / f"{model_name}_seed{sd}.pt"
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")
        ckpt = torch.load(ckpt_p, map_location="cpu", weights_only=False)
        model = GaussianVecLSTM(
            input_size=int(tensors["input_size"]),
            target_dim=int(tensors["target_dim"]),
            hidden=int(cfg["hidden"]),
            layers=int(cfg["layers"]),
            rank=int(cfg["rank"]),
            dropout=float(cfg["dropout"]),
            sigma_init=float(cfg.get("sigma_init", 1.0)),
            sigma_minimum=float(cfg.get("sigma_minimum", 1e-3)),
        )
        model.load_state_dict(ckpt["state_dict"])
        val_res = evaluate_faithful_split(model, tensors["val"], ret_mean, ret_std, batch_size=256)
        te_res = evaluate_faithful_split(model, tensors["test"], ret_mean, ret_std, batch_size=256)
        seed_results.append(
            {
                "best_epoch": int(ckpt.get("best_epoch", 0)),
                "best_val_rmse": float(ckpt.get("best_val_rmse", val_res["obs_rmse"])),
                "val_pred": val_res["pred"],
                "val_std": val_res["std"],
                "val_cov": val_res["cov"],
                "val_max_neg_price_prob": val_res["max_neg_price_prob"],
                "eval_pred": te_res["pred"],
                "eval_std": te_res["std"],
                "eval_cov": te_res["cov"],
                "eval_max_neg_price_prob": te_res["max_neg_price_prob"],
                "history_df": None,
                "n_params": int(sum(p.numel() for p in model.parameters() if p.requires_grad)),
                "input_size": int(model.input_size),
            }
        )
        ckpt_paths.append(str(ckpt_p))

    return summarize_and_save_faithful(
        cfg=cfg,
        tensors=tensors,
        seed_list=seed_list,
        seed_results=seed_results,
        ckpt_paths=ckpt_paths,
        elapsed_sec=time.perf_counter() - t0,
    )


def run_deepvar_pipeline(
    config_override: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEEPVAR_CONFIG)
    if config_override:
        cfg.update(config_override)
    return run_faithful_pipeline(cfg=cfg, use_imp_noise=False, progress_cb=progress_cb)


def evaluate_checkpoints(
    config_override: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEEPVAR_CONFIG)
    if config_override:
        cfg.update(config_override)
    return evaluate_faithful_checkpoints(cfg=cfg, progress_cb=progress_cb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone DeepVAR (GaussianVecLSTM + Faithful) Runner")
    parser.add_argument("--data", type=str, default=None, help="Path to data_daily_clean_v3.csv")
    parser.add_argument("--epochs", type=int, default=None, help="Max training epochs (default: 100)")
    parser.add_argument("--seq-len", type=int, default=None, help="Lookback window L (default: 20)")
    parser.add_argument("--hidden", type=int, default=None, help="LSTM hidden size H (default: 32)")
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
        res = run_deepvar_pipeline(config_override=override)

    m = res["metrics"]
    p = res["prob_metrics"]
    em = res["ensemble_metrics"]
    print("\n=== DeepVAR Summary ===")
    print(
        f"Single-Seed Mean: RMSE={m['RMSE']:,.2f} | MAE={m['MAE']:,.2f} | "
        f"R2_ret={m['R2_ret']:.4f} | Skill={m['Skill_RMSE (%)']:.2f}% | DA={m['Đúng hướng (%)']:.2f}% | "
        f"JointNLL(cal)={p['Joint_NLL_mean']:.4f} | Cov90(cal)={p['Coverage_90_mean']:.2f}%"
    )
    print(
        f"5-Seed Ensemble : RMSE={em['RMSE']:,.2f} | MAE={em['MAE']:,.2f} | "
        f"R2_ret={em['R2_ret']:.4f} | Skill={em['Skill_RMSE (%)']:.2f}% | DA={em['Đúng hướng (%)']:.2f}% | "
        f"JointNLL(cal)={em['calibrated']['Joint_NLL']:.4f} | Cov90(cal)={em['calibrated']['Coverage_90']:.2f}% (tau={em['tau_mix']:.3f})"
    )


if __name__ == "__main__":
    main()
