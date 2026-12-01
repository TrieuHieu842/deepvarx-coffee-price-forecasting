"""
DeepVAR (Salinas et al., NeurIPS 2019; Rangapuram et al., ICML 2021) - module độc lập.

Kiến trúc chuẩn công bố (Global RNN/LSTM + Multivariate Gaussian Output + NLL):
    - Bộ mã hóa hồi quy toàn cục (nn.LSTM) dùng chung tham số Φ cho tất cả K chuỗi nội sinh.
    - Khử xu hướng chuỗi giá I(1) bằng sai phân bậc nhất ΔY_t = Y_t - Y_{t-1}
      (Salinas et al., 2019, Footnote 3) và chuẩn hóa StandardScaler chỉ khớp trên Sub-train.
    - Đầu ra phân phối chuẩn đa biến tại bước t:
        Theta_t = Psi(y_{t-1:t-p}, h_{t-1}; Phi) = (mu_t, Sigma_t)
        + cov_type="low_rank" (Salinas et al., 2019, Sec. 3.2): Sigma_t = diag(d_t) + V_t V_t^T
        + cov_type="diagonal" (Rangapuram et al., 2021, Eq. 4): Sigma_t = diag(sigma_t^2)
    - Huấn luyện theo ước lượng hợp lý cực đại (Gaussian Negative Log-Likelihood):
        L_NLL = - (1/N) * sum_t log p(Delta Y_t | mu_t, Sigma_t)
    - Suy xuất dự báo điểm 1 bước (h=1): lấy vector kỳ vọng mu_t, hoàn nguyên thang đo và
      cộng vào giá ngày liền trước Y_{t-1}.

Quy ước dữ liệu (khớp pipeline chung):
    Y: np.ndarray (T, K)  giá gốc biến nội sinh, thứ tự cột = thứ tự tỉnh.
    X: None (DeepVAR là mô hình thuần nội sinh).
    n_train, n_val: số THỜI ĐIỂM của Sub-train / Validation. Phần còn lại là Test.
"""
from __future__ import annotations

import copy
import math
import random
import warnings
from dataclasses import dataclass
from typing import Dict, List, Literal, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import LowRankMultivariateNormal, Normal

__all__ = [
    "DeepVARConfig",
    "DeepVAR",
    "StandardScaler",
    "make_lagged",
    "rmse",
    "mae",
    "mape",
    "smape",
    "evaluate_by_province",
    "format_table",
]

_MIN_STD = 1e-8


# ----------------------------------------------------------------------------
# 0. Kiểm tra đầu vào
# ----------------------------------------------------------------------------
def _check_int(name: str, v, lo: int) -> int:
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
        raise ValueError(f"{name} phải là số nguyên, nhận {v!r} ({type(v).__name__}).")
    if v < lo:
        raise ValueError(f"{name} phải >= {lo}, nhận {v}.")
    return int(v)


def _as_2d_float(name: str, a, allow_none: bool = False) -> Optional[np.ndarray]:
    """Kiểm tra mảng (T, D), trả về bản sao float64. Không sửa dữ liệu gốc."""
    if a is None:
        if allow_none:
            return None
        raise ValueError(f"{name} không được là None.")
    if not isinstance(a, np.ndarray):
        raise ValueError(f"{name} phải là numpy.ndarray, nhận {type(a).__name__}.")
    if a.ndim != 2:
        raise ValueError(f"{name} phải có 2 chiều (T, D), nhận shape {a.shape}.")
    if a.size == 0:
        raise ValueError(f"{name} rỗng (shape {a.shape}).")
    try:
        out = a.astype(np.float64)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} phải là dữ liệu số: {e}") from None
    bad_nan, bad_inf = np.isnan(out), np.isinf(out)
    if bad_nan.any():
        r, c = np.argwhere(bad_nan)[0]
        raise ValueError(
            f"{name} có {int(bad_nan.sum())} giá trị NaN (đầu tiên tại dòng {r}, cột {c}). "
            "Hãy xử lý missing trong pipeline tiền xử lý chung, không phải trong module mô hình."
        )
    if bad_inf.any():
        r, c = np.argwhere(bad_inf)[0]
        raise ValueError(
            f"{name} có {int(bad_inf.sum())} giá trị Inf (đầu tiên tại dòng {r}, cột {c})."
        )
    return out


# ----------------------------------------------------------------------------
# 1. Chuẩn hóa (chỉ fit trên Sub-train; predict KHÔNG fit lại)
# ----------------------------------------------------------------------------
class StandardScaler:
    """z = (a - mu) / sd. Cột có sd ~ 0 (hằng số) dùng sd=1 để tránh chia cho 0."""

    def __init__(self, min_std: float = _MIN_STD):
        self.min_std = min_std
        self.mu = None
        self.sd = None

    def fit(self, a: np.ndarray) -> "StandardScaler":
        a = np.asarray(a, dtype=np.float64)
        if a.ndim != 2 or a.shape[0] < 1:
            raise ValueError(f"StandardScaler.fit cần mảng (n>=1, D), nhận {a.shape}.")
        self.mu = a.mean(0, keepdims=True)
        sd = a.std(0, keepdims=True)
        self.constant_cols = sd <= self.min_std * np.maximum(1.0, np.abs(self.mu))
        self.sd = np.where(self.constant_cols, 1.0, sd)
        return self

    def _check(self):
        if self.mu is None:
            raise RuntimeError("StandardScaler chưa được fit.")

    def transform(self, a: np.ndarray) -> np.ndarray:
        self._check()
        return (a - self.mu) / self.sd

    def inverse(self, a: np.ndarray) -> np.ndarray:
        self._check()
        return a * self.sd + self.mu


# ----------------------------------------------------------------------------
# 2. Cửa sổ chuỗi trượt trên dữ liệu đã sai phân
# ----------------------------------------------------------------------------
def make_lagged(
    Y: np.ndarray,
    X: Optional[np.ndarray],
    p: int,
    s: int = 1,
    h: int = 1,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tạo (Seq, Target, idx) cho chuỗi (T_d, K). Giữ tên hàm để tương thích API cũ.

    Với mỗi vị trí d >= p:
        Seq[n]    = Y[d - p : d]       shape (p, K) theo thứ tự thời gian t-p .. t-1
        Target[n] = Y[d + h - 1]       shape (K,)
        idx[n]    = d + h - 1
    """
    Y = _as_2d_float("Y", Y)
    _ = _as_2d_float("X", X, allow_none=True)
    p = _check_int("p", p, 1)
    h = _check_int("h", h, 1)
    T = Y.shape[0]
    ts = np.arange(p, T - h + 1)
    if len(ts) < 1:
        raise ValueError(f"Không đủ quan sát tạo cửa sổ: T={T}, p={p}, h={h} (cần T >= {p + h}).")
    seq = np.stack([Y[t - p : t] for t in ts], axis=0).astype(np.float32)
    target = Y[ts + h - 1].astype(np.float32)
    return seq, target, ts + h - 1


# ----------------------------------------------------------------------------
# 3. Kiến trúc Global LSTM + Multivariate Gaussian Head (Salinas / Rangapuram)
# ----------------------------------------------------------------------------
class _DeepVARNet(nn.Module):
    """Mạng hồi quy toàn cục LSTM kết hợp đầu ra phân phối chuẩn đa biến (mu_t, Sigma_t)."""

    def __init__(
        self,
        num_vars: int,
        hidden_size: int = 32,
        num_layers: int = 1,
        dropout: float = 0.0,
        cov_type: Literal["low_rank", "diagonal"] = "low_rank",
        rank: int = 2,
        min_std: float = 1e-3,
    ) -> None:
        super().__init__()
        self.num_vars = num_vars
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.cov_type = cov_type
        self.rank = min(rank, num_vars)
        self.min_std = min_std

        lstm_drop = dropout if num_layers > 1 else 0.0
        self.lstm = nn.LSTM(
            input_size=num_vars,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=lstm_drop,
        )
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        # Tham số kỳ vọng mu_t: khởi tạo 0 để epoch đầu xuất phát từ Random Walk (Delta = 0)
        self.loc_head = nn.Linear(hidden_size, num_vars)
        nn.init.zeros_(self.loc_head.weight)
        nn.init.zeros_(self.loc_head.bias)

        # Thành phần phương sai / độ lệch chuẩn đường chéo (> 0)
        self.diag_head = nn.Linear(hidden_size, num_vars)

        if self.cov_type == "low_rank":
            self.factor_head = nn.Linear(hidden_size, num_vars * self.rank)

    def forward_params(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        out, _ = self.lstm(x)
        h_last = self.dropout(out[:, -1, :])  # (B, H)

        loc = self.loc_head(h_last)
        raw_diag = self.diag_head(h_last)

        if self.cov_type == "low_rank":
            cov_diag = F.softplus(raw_diag) + (self.min_std ** 2)
            cov_factor = self.factor_head(h_last).view(-1, self.num_vars, self.rank)
            return loc, cov_diag, cov_factor

        scale = F.softplus(raw_diag) + self.min_std
        return loc, scale, None

    def distribution(self, x: torch.Tensor):
        loc, diag_param, cov_factor = self.forward_params(x)
        if self.cov_type == "low_rank":
            return LowRankMultivariateNormal(
                loc=loc,
                cov_factor=cov_factor,
                cov_diag=diag_param,
            )
        return Normal(loc=loc, scale=diag_param)

    def nll_loss(self, x: torch.Tensor, y_target: torch.Tensor) -> torch.Tensor:
        dist = self.distribution(x)
        log_prob = dist.log_prob(y_target)
        if self.cov_type == "diagonal":
            log_prob = log_prob.sum(dim=-1)
        return -log_prob.mean()


# ----------------------------------------------------------------------------
# 4. Cấu hình, seed, thiết bị
# ----------------------------------------------------------------------------
@dataclass
class DeepVARConfig:
    p: int = 5
    s: int = 5
    h: int = 1
    hidden: Union[int, Tuple[int, ...]] = 32
    num_layers: int = 1
    dropout: float = 0.0
    cov_type: Literal["low_rank", "diagonal"] = "low_rank"
    rank: int = 2
    target_mode: Literal["diff", "log_return"] = "diff"
    lr: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 32
    max_epochs: int = 30
    patience: int = 10
    min_delta: float = 1e-6
    grad_clip: float = 1.0
    seed: int = 42
    deterministic: bool = True

    def __post_init__(self):
        _check_int("p", self.p, 1)
        _check_int("s", self.s, 1)
        _check_int("h", self.h, 1)
        if self.h != 1:
            raise ValueError(f"Phiên bản DeepVAR hiện tại chỉ hỗ trợ h=1 (nhận h={self.h}).")
        if isinstance(self.hidden, (tuple, list)):
            if len(self.hidden) < 1:
                raise ValueError("hidden cần ít nhất 1 phần tử.")
            self.hidden_size = _check_int("hidden[0]", self.hidden[0], 1)
            self.hidden = (self.hidden_size,)
        else:
            self.hidden_size = _check_int("hidden", self.hidden, 1)
            self.hidden = (self.hidden_size,)
        self.num_layers = _check_int("num_layers", self.num_layers, 1)
        self.rank = _check_int("rank", self.rank, 1)
        if self.cov_type not in ("low_rank", "diagonal"):
            raise ValueError(f"cov_type phải là 'low_rank' hoặc 'diagonal', nhận {self.cov_type!r}.")
        if self.target_mode not in ("diff", "log_return"):
            raise ValueError(f"target_mode phải là 'diff' hoặc 'log_return', nhận {self.target_mode!r}.")
        if not (0.0 <= self.dropout < 1.0):
            raise ValueError(f"dropout phải thuộc [0, 1), nhận {self.dropout}.")
        if not self.lr > 0:
            raise ValueError(f"lr phải > 0, nhận {self.lr}.")
        if self.weight_decay < 0:
            raise ValueError(f"weight_decay phải >= 0, nhận {self.weight_decay}.")
        _check_int("batch_size", self.batch_size, 1)
        _check_int("max_epochs", self.max_epochs, 1)
        _check_int("patience", self.patience, 1)
        _check_int("seed", self.seed, 0)


def _set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def _resolve_device(device) -> torch.device:
    if device is None or device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        dev = torch.device(device)
    except (RuntimeError, TypeError) as e:
        raise ValueError(f"device không hợp lệ: {device!r} ({e})") from None
    if dev.type == "cuda" and not torch.cuda.is_available():
        warnings.warn("Yêu cầu CUDA nhưng không có GPU, chuyển sang CPU.", RuntimeWarning)
        return torch.device("cpu")
    return dev


# ----------------------------------------------------------------------------
# 5. DeepVAR (Salinas et al., 2019; Rangapuram et al., 2021)
# ----------------------------------------------------------------------------
class DeepVAR:
    """Mô hình DeepVAR thuần nội sinh (Global LSTM + Gaussian Multivariate Output + NLL)."""

    def __init__(self, cfg: Optional[DeepVARConfig] = None, device="cpu"):
        self.cfg = cfg if cfg is not None else DeepVARConfig()
        self.device = _resolve_device(device)
        self.net: Optional[_DeepVARNet] = None
        self.sy: Optional[StandardScaler] = None

    def _to_stationary(self, Y: np.ndarray) -> np.ndarray:
        if self.cfg.target_mode == "log_return":
            return np.diff(np.log(np.maximum(Y, 1e-8)), axis=0)
        return np.diff(Y, axis=0)

    def _reconstruct_levels(self, prev_levels: np.ndarray, mu_scaled: np.ndarray) -> np.ndarray:
        delta = self.sy.inverse(mu_scaled)
        if self.cfg.target_mode == "log_return":
            return prev_levels * np.exp(delta)
        return prev_levels + delta

    # ---------------- huấn luyện ----------------
    def fit(
        self,
        Y: np.ndarray,
        X: Optional[np.ndarray],
        n_train: int,
        n_val: int,
        verbose: int = 1,
        progress_cb=None,
    ) -> "DeepVAR":
        """Huấn luyện DeepVAR bằng Gaussian NLL. Early stopping theo val_nll.
        progress_cb(ep, max_epochs, train_nll, val_nll): callback cập nhật tiến độ."""
        c = self.cfg
        if X is not None:
            raise ValueError("DeepVAR là mô hình thuần nội sinh (Salinas et al., 2019), không nhận X.")
        Y = _as_2d_float("Y", Y)
        T, K = Y.shape
        n_train = _check_int("n_train", n_train, 1)
        n_val = _check_int("n_val", n_val, 1)
        if n_train + n_val > T:
            raise ValueError(f"n_train + n_val = {n_train + n_val} vượt quá T = {T}.")
        if n_train <= c.p + 2:
            raise ValueError(f"n_train={n_train} quá nhỏ so với p={c.p}.")

        _set_seed(c.seed, c.deterministic)
        self.use_x = False
        self.K, self.M = K, 0
        self.n_train, self.n_val = n_train, n_val

        # Chuyển sang sai phân bậc 1 (chiều dài T - 1): dòng d tương ứng bước Y[d+1] - Y[d]
        deltas = self._to_stationary(Y)

        # Scaler CHỈ khớp trên Sub-train (các bước biến động hoàn toàn nằm trong Y[:n_train])
        self.sy = StandardScaler().fit(deltas[: n_train - 1])
        deltas_s = self.sy.transform(deltas)

        # Tạo cửa sổ trượt trên deltas_s: idx_d là chỉ số trong deltas; ngày mục tiêu trên Y là t = idx_d + 1
        Seq, Tgt, idx_d = make_lagged(deltas_s, None, c.p, s=1, h=1)
        t_level = idx_d + 1

        tr = t_level < n_train
        va = (t_level >= n_train) & (t_level < n_train + n_val)
        n_tr, n_va = int(tr.sum()), int(va.sum())
        if n_tr < 2:
            raise ValueError(f"Chỉ có {n_tr} mẫu Sub-train sau tạo cửa sổ (cần >= 2).")
        if n_va < 1:
            raise ValueError("Tập Validation rỗng sau tạo cửa sổ.")

        self.net = _DeepVARNet(
            num_vars=K,
            hidden_size=c.hidden_size,
            num_layers=c.num_layers,
            dropout=c.dropout,
            cov_type=c.cov_type,
            rank=c.rank,
        ).to(self.device)

        self.n_params = int(sum(p.numel() for p in self.net.parameters()))
        self.params_per_equation = self.n_params  # tham số chia sẻ toàn cục
        self.n_train_samples, self.n_val_samples = n_tr, n_va

        if verbose >= 1:
            try:
                print(
                    f"[{self.model_name}] K={K} hidden={c.hidden_size} layers={c.num_layers} "
                    f"cov={c.cov_type}(r={min(c.rank, K)}) | tham số={self.n_params} | "
                    f"mẫu Train={n_tr}, Val={n_va} | device={self.device}"
                )
            except UnicodeEncodeError:
                print(
                    f"[{self.model_name}] K={K} hidden={c.hidden_size} layers={c.num_layers} "
                    f"cov={c.cov_type} | params={self.n_params} | train={n_tr}, val={n_va}"
                )

        to = lambda a: torch.from_numpy(a).to(self.device)
        Str, Ttr, Sva, Tva = to(Seq[tr]), to(Tgt[tr]), to(Seq[va]), to(Tgt[va])
        prev_val_levels = Y[t_level[va] - 1]
        true_val_levels = Y[t_level[va]]

        opt = torch.optim.AdamW(self.net.parameters(), lr=c.lr, weight_decay=c.weight_decay)
        gen = torch.Generator()
        gen.manual_seed(c.seed)

        best_nll, best_state, best_epoch, bad = math.inf, None, 0, 0
        best_val_rmse = math.inf
        self.history_detail: Dict[str, List[float]] = {
            "train_batch_loss": [],
            "train_nll": [],
            "val_nll": [],
            "val_rmse": [],
            # Alias giữ tương thích với các tiện ích vẽ loss cũ
            "train_mse": [],
            "val_mse": [],
        }

        for ep in range(1, c.max_epochs + 1):
            self.net.train()
            perm = torch.randperm(n_tr, generator=gen).to(self.device)
            running = 0.0
            for i in range(0, n_tr, c.batch_size):
                b = perm[i : i + c.batch_size]
                opt.zero_grad(set_to_none=True)
                loss = self.net.nll_loss(Str[b], Ttr[b])
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f"Gaussian NLL không hữu hạn ({loss.item()}) tại epoch {ep}."
                    )
                loss.backward()
                if c.grad_clip:
                    nn.utils.clip_grad_norm_(self.net.parameters(), c.grad_clip)
                opt.step()
                running += loss.item() * len(b)

            self.net.eval()
            with torch.no_grad():
                tr_nll = float(self.net.nll_loss(Str, Ttr).item())
                va_nll = float(self.net.nll_loss(Sva, Tva).item())
                mu_va_s, _, _ = self.net.forward_params(Sva)
                pred_va = self._reconstruct_levels(prev_val_levels, mu_va_s.cpu().numpy().astype(np.float64))
                va_rmse = float(np.sqrt(np.mean((pred_va - true_val_levels) ** 2)))

            if not (math.isfinite(tr_nll) and math.isfinite(va_nll)):
                raise RuntimeError(f"NLL không hữu hạn tại epoch {ep} (train={tr_nll}, val={va_nll}).")

            self.history_detail["train_batch_loss"].append(running / n_tr)
            self.history_detail["train_nll"].append(tr_nll)
            self.history_detail["val_nll"].append(va_nll)
            self.history_detail["val_rmse"].append(va_rmse)
            self.history_detail["train_mse"].append(tr_nll)
            self.history_detail["val_mse"].append(va_nll)

            if progress_cb is not None:
                progress_cb(ep, c.max_epochs, tr_nll, va_nll)
            if verbose >= 2 and ep % 10 == 0:
                print(f"  epoch {ep:4d} | train_nll={tr_nll:.5f} | val_nll={va_nll:.5f} | val_rmse={va_rmse:.2f}")

            if va_nll < best_nll - c.min_delta:
                best_nll, best_epoch, bad = va_nll, ep, 0
                best_val_rmse = va_rmse
                best_state = copy.deepcopy(self.net.state_dict())
            else:
                bad += 1
                if bad >= c.patience:
                    break

        if best_state is None:
            raise RuntimeError("Không có trạng thái tốt nhất để nạp (val_nll không cải thiện hợp lệ).")

        self.net.load_state_dict(best_state)
        self.net.eval()
        self.best_val_nll = float(best_nll)
        self.best_val_rmse = float(best_val_rmse)
        self.best_val_mse = float(best_nll)  # giữ tên thuộc tính tương thích ngược
        self.best_epoch = int(best_epoch)
        self.epochs_run = len(self.history_detail["val_nll"])
        self.history = list(self.history_detail["val_nll"])
        if verbose >= 1:
            print(
                f"[{self.model_name}] best_epoch={self.best_epoch}/{self.epochs_run} | "
                f"best_val_nll={self.best_val_nll:.5f} | val_rmse@best={self.best_val_rmse:.2f}"
            )
        return self

    # ---------------- dự báo rolling one-step-ahead ----------------
    @torch.no_grad()
    def predict(
        self,
        Y: np.ndarray,
        X: Optional[np.ndarray],
        start: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Trả về (y_hat (N, K) thang giá gốc VNĐ/kg, idx (N,)).
        Dùng vector kỳ vọng mu_t của phân phối chuẩn đa biến N(mu_t, Sigma_t)."""
        mean_hat, _, idx = self.predict_distribution(Y, X, start)
        return mean_hat, idx

    @torch.no_grad()
    def predict_distribution(
        self,
        Y: np.ndarray,
        X: Optional[np.ndarray],
        start: int,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trả về (y_mean (N, K), y_std (N, K), idx (N,)) trên thang gốc của Y."""
        if self.net is None or self.sy is None:
            raise RuntimeError("Mô hình chưa được fit.")
        if X is not None:
            raise ValueError("Mô hình là DeepVAR (thuần nội sinh): predict không được truyền X.")
        c = self.cfg
        Y = _as_2d_float("Y", Y)
        if Y.shape[1] != self.K:
            raise ValueError(f"Y có {Y.shape[1]} cột, lúc fit là {self.K}.")

        deltas = self._to_stationary(Y)
        deltas_s = self.sy.transform(deltas)
        Seq, _, idx_d = make_lagged(deltas_s, None, c.p, s=1, h=1)
        t_level = idx_d + 1

        start = _check_int("start", start, 0)
        if not (t_level[0] <= start <= t_level[-1]):
            raise ValueError(
                f"start={start} không hợp lệ; phạm vi dự báo được là "
                f"[{int(t_level[0])}, {int(t_level[-1])}]."
            )

        m = t_level >= start
        self.net.eval()
        S_t = torch.from_numpy(Seq[m]).to(self.device)
        loc_s, diag_param, cov_factor = self.net.forward_params(S_t)
        loc_np = loc_s.cpu().numpy().astype(np.float64)

        if c.cov_type == "low_rank":
            # Var(y_k) = d_k + sum_r V_{k,r}^2 trên không gian chuẩn hóa
            var_s = diag_param + (cov_factor ** 2).sum(dim=-1)
            std_s = torch.sqrt(torch.clamp(var_s, min=1e-12)).cpu().numpy().astype(np.float64)
        else:
            std_s = diag_param.cpu().numpy().astype(np.float64)

        prev_levels = Y[t_level[m] - 1]
        mean_hat = self._reconstruct_levels(prev_levels, loc_np)
        std_delta = std_s * self.sy.sd
        if c.target_mode == "log_return":
            std_hat = mean_hat * std_delta
        else:
            std_hat = std_delta

        assert mean_hat.shape == (int(m.sum()), self.K)
        return mean_hat, std_hat, t_level[m]

    # ---------------- tiện ích ----------------
    @property
    def model_name(self) -> str:
        return "DeepVAR"

    def summary(self) -> Dict[str, object]:
        if self.net is None:
            raise RuntimeError("Mô hình chưa được fit.")
        return {
            "model": self.model_name,
            "K": self.K,
            "M": self.M,
            "hidden": self.cfg.hidden_size,
            "num_layers": self.cfg.num_layers,
            "cov_type": self.cfg.cov_type,
            "rank": self.cfg.rank,
            "target_mode": self.cfg.target_mode,
            "p": self.cfg.p,
            "h": self.cfg.h,
            "dropout": self.cfg.dropout,
            "weight_decay": self.cfg.weight_decay,
            "seed": self.cfg.seed,
            "n_params": self.n_params,
            "n_train_samples": self.n_train_samples,
            "n_val_samples": self.n_val_samples,
            "best_epoch": self.best_epoch,
            "epochs_run": self.epochs_run,
            "best_val_nll": self.best_val_nll,
            "best_val_rmse": self.best_val_rmse,
        }


# ----------------------------------------------------------------------------
# 6. Chỉ số đánh giá
# ----------------------------------------------------------------------------
def _paired(y, yh) -> Tuple[np.ndarray, np.ndarray]:
    y, yh = np.asarray(y, dtype=np.float64), np.asarray(yh, dtype=np.float64)
    if y.shape != yh.shape:
        raise ValueError(f"y và y_hat khác shape: {y.shape} vs {yh.shape}.")
    if y.size == 0:
        raise ValueError("Không có quan sát để đánh giá.")
    if not (np.isfinite(y).all() and np.isfinite(yh).all()):
        raise ValueError("y hoặc y_hat chứa NaN/Inf.")
    return y, yh


def rmse(y, yh) -> float:
    y, yh = _paired(y, yh)
    return float(np.sqrt(np.mean((y - yh) ** 2)))


def mae(y, yh) -> float:
    y, yh = _paired(y, yh)
    return float(np.mean(np.abs(y - yh)))


def mape(y, yh, eps: float = 1e-8) -> float:
    """MAPE (%) loại các điểm có |y| <= eps; NaN nếu không còn điểm nào."""
    y, yh = _paired(y, yh)
    m = np.abs(y) > eps
    if not m.any():
        return float("nan")
    return float(100.0 * np.mean(np.abs(y[m] - yh[m]) / np.abs(y[m])))


def smape(y, yh, eps: float = 1e-8) -> float:
    """sMAPE (%) = mean(2|y-yh| / (|y|+|yh|)); điểm có mẫu số <= eps tính là 0 sai số."""
    y, yh = _paired(y, yh)
    den = np.abs(y) + np.abs(yh)
    term = np.where(den > eps, 2.0 * np.abs(y - yh) / np.where(den > eps, den, 1.0), 0.0)
    return float(100.0 * np.mean(term))


_METRICS = (("RMSE", rmse), ("MAE", mae), ("MAPE", mape), ("sMAPE", smape))


def evaluate_by_province(
    Y_true: np.ndarray,
    Y_pred: np.ndarray,
    provinces: Optional[Sequence[str]] = None,
    eps: float = 1e-8,
) -> Dict:
    """Chỉ số theo từng tỉnh (giữ thứ tự cột) + trung bình CÁC CHỈ SỐ THEO TỈNH."""
    Y_true, Y_pred = _paired(Y_true, Y_pred)
    if Y_true.ndim != 2:
        raise ValueError("Y_true/Y_pred phải có shape (N, K).")
    K = Y_true.shape[1]
    names = list(provinces) if provinces is not None else [f"P{k}" for k in range(K)]
    if len(names) != K:
        raise ValueError(f"provinces có {len(names)} phần tử nhưng K={K}.")
    rows = []
    for k, nm in enumerate(names):
        r = {"Province": nm}
        for label, fn in _METRICS:
            r[label] = fn(Y_true[:, k], Y_pred[:, k], eps) if label in ("MAPE", "sMAPE") else fn(Y_true[:, k], Y_pred[:, k])
        rows.append(r)
    mean = {"Province": "Mean"}
    for label, _ in _METRICS:
        vals = np.array([r[label] for r in rows], dtype=np.float64)
        mean[label] = float(np.mean(vals[np.isfinite(vals)])) if np.isfinite(vals).any() else float("nan")
    return {"per_province": rows, "mean": mean}


def format_table(result: Dict, digits: int = 4) -> str:
    head = "| Province | RMSE | MAE | MAPE | sMAPE |\n|---|---:|---:|---:|---:|"
    lines = [head]
    for r in result["per_province"] + [result["mean"]]:
        lines.append(
            f"| {r['Province']} | "
            + " | ".join(f"{r[m]:.{digits}f}" for m in ("RMSE", "MAE", "MAPE", "sMAPE"))
            + " |"
        )
    return "\n".join(lines)
