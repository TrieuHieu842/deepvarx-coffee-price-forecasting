"""Thí nghiệm Tầng 2 (Controlled Comparison) + Cập nhật bảng kiểm toán ngân sách Tầng 1.

Mục tiêu Tầng 2 (Controlled Ablation, Zero Test Leakage):
- Khóa cứng toàn bộ điều kiện huấn luyện giống nhau cho mọi mô hình học sâu:
  seq_len = 5, loss = MSE, dir_weight = 0.0, hidden = 32, layers = 1, lr = 1e-3,
  batch = 32, epochs = 30, patience = 10, optimizer = Adam, cùng Train/Val/Test & horizon h=1.
- Chạy qua 5 random seeds giống nhau: [42, 123, 456, 789, 2024].
- 4 cấu hình đối chứng:
  1. DeepVAR (MLP, chỉ Y)             -> Altmeyer et al. (2021) baseline
  2. DeepVARX-NoExog (LSTM+Attn, chỉ Y)-> Cùng kiến trúc DeepVARX, bỏ X (đo thuần đóng góp của X)
  3. LSTM (Y + X)                      -> LSTMForecaster + Residual (đo khác biệt với DeepVARX cùng Y+X, MSE)
  4. DeepVARX (Y + X)                  -> Mô hình đầy đủ dưới điều kiện đối chứng MSE
- Tính mean ± std (ddof=1) trên Test và DM/HLN Test riêng cho từng seed (KHÔNG lấy trung bình p-value).
- Cập nhật best_hyperparams.json với thống kê trial & thời gian tuning Tầng 1 chính xác từ grid_search_validated.csv.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
STAT_EVAL = ROOT / "statistical_evaluation"
if str(STAT_EVAL) not in sys.path:
    sys.path.insert(0, str(STAT_EVAL))

import modules.dispatcher as dispatcher
from modules.data_utils import metrics
from modules.models.deepvar import DeepVAR, DeepVARConfig
from modules.models.deepvarx import DeepVARX, prepare_wide_windows, train_model
from modules.models.lstm_attention import LSTMForecaster
from src.dm_test import diebold_mariano_test


SEEDS = [42, 123, 456, 789, 2024]
CTRL_HP = {
    "seq_len": 5,
    "hidden": 32,
    "layers": 1,
    "lr": 1e-3,
    "batch": 32,
    "epochs": 30,
    "patience": 10,
    "loss_type": "mse",
    "dir_weight": 0.0,
    "use_residual": True,
}

MODEL_ROLES = {
    "DeepVAR": "Global LSTM + Low-Rank Gaussian NLL (Salinas et al., 2019; Rangapuram et al., 2021), chỉ nội sinh Y",
    "DeepVARX-NoExog": "Kiến trúc DeepVARX tắt ngoại sinh (chỉ Y) — đối chứng đóng góp của X",
    "LSTM": "LSTM chuẩn + Residual (Y + 6 X) — đối chứng kiến trúc cùng đầu vào & MSE",
    "DeepVARX": "LSTM + Variable Gate + Temporal Attention + Residual (Y + 6 X)",
}


def update_tier1_audit() -> list[dict]:
    """Đọc grid_search_validated.csv hiện có để thống kê chính xác số trial và thời gian tuning Tầng 1."""
    gs_path = ROOT / "grid_search_export" / "grid_search_validated.csv"
    hp_path = ROOT / "data" / "processed" / "best_hyperparams.json"
    gs = pd.read_csv(gs_path)

    audit = []
    specs = [
        ("DeepVAR", gs[gs["model"] == "DeepVAR"], "hidden∈{32,64,128} × lr∈{3e-4,1e-3} × batch∈{16,32,64} × cov∈{low_rank,diagonal} (Gaussian NLL)"),
        (
            "DeepVARX",
            gs[gs["model"] == "DeepVARX"],
            "hidden∈{32,64,128} × lr∈{3e-4,1e-3} × batch∈{16,32,64} × loss∈{Huber,MSE} × dir∈{0,0.05}",
        ),
        (
            "LSTM (không Attention)",
            gs[(gs["model"] == "LSTM") & (gs["use_attention"] == False)],
            "hidden∈{32,64,128} × lr∈{3e-4,1e-3} × batch∈{16,32,64} × loss∈{Huber,MSE} × dir∈{0,0.05}",
        ),
        (
            "LSTM (có Attention)",
            gs[(gs["model"] == "LSTM") & (gs["use_attention"] == True)],
            "Cùng không gian LSTM không Attention, bật Temporal Attention",
        ),
    ]
    for label, sub, space in specs:
        audit.append(
            {
                "model_group": label,
                "n_trials": int(len(sub)),
                "total_tuning_sec": round(float(sub["seconds"].sum()), 2),
                "mean_trial_sec": round(float(sub["seconds"].mean()), 2),
                "best_val_rmse": round(float(sub["val_rmse"].min()), 2),
                "search_space": space,
            }
        )

    with open(hp_path, "r", encoding="utf-8") as fp:
        bundle = json.load(fp)
    bundle["tier1_audit"] = audit
    with open(hp_path, "w", encoding="utf-8") as fp:
        json.dump(bundle, fp, ensure_ascii=False, indent=2)
    return audit


def run_single_controlled(model_key: str, pk: dict, meta: dict, seed: int) -> tuple[dict, pd.DataFrame]:
    date_col = meta["date_col"]
    endog_list = meta["endog_cols"]
    endog_labels = meta["endog_labels"]
    train_end = meta["train_end"]
    exog_cols = [c for c in meta["exog_cols"] if c not in endog_list]

    t0 = time.perf_counter()
    if model_key == "DeepVAR":
        piv_y = meta["y_levels"].sort_values(date_col).set_index(date_col)[endog_list]
        Y_arr = piv_y.values.astype(np.float64)
        is_train = pd.to_datetime(piv_y.index) <= pd.Timestamp(train_end)
        n_train_total = int(is_train.sum())
        n_val = max(1, int(n_train_total * 0.15))
        n_train = n_train_total - n_val

        cfg = DeepVARConfig(
            p=CTRL_HP["seq_len"],
            hidden=CTRL_HP["hidden"],
            num_layers=CTRL_HP["layers"],
            dropout=0.0,
            cov_type="low_rank",
            rank=2,
            target_mode="diff",
            lr=CTRL_HP["lr"],
            batch_size=CTRL_HP["batch"],
            max_epochs=CTRL_HP["epochs"],
            patience=CTRL_HP["patience"],
            seed=seed,
        )
        mdl = DeepVAR(cfg, device="cpu")
        mdl.fit(Y_arr, None, n_train, n_val, verbose=0)
        y_hat, idx = mdl.predict(Y_arr, None, start=n_train_total)
        test_dates = pd.to_datetime(piv_y.index[idx])
        best_ep = int(mdl.best_epoch)

        prov_preds = []
        for col_i, ecol in enumerate(endog_list):
            prov_preds.append(
                pd.DataFrame(
                    {
                        "date": test_dates,
                        "province": endog_labels.get(ecol, ecol),
                        "y_true": Y_arr[idx, col_i],
                        "y_pred": y_hat[:, col_i],
                        "y_prev": Y_arr[idx - 1, col_i],
                    }
                )
            )
        pred = pd.concat(prov_preds, ignore_index=True)
    else:
        use_exog = [] if model_key == "DeepVARX-NoExog" else exog_cols
        data = prepare_wide_windows(pk["C"], meta["y_levels"], date_col, endog_list, use_exog, CTRL_HP["seq_len"], train_end)
        Cls = LSTMForecaster if model_key == "LSTM" else DeepVARX
        mdl = Cls(
            len(data["cols"]),
            CTRL_HP["hidden"],
            CTRL_HP["layers"],
            0.0,
            0,
            0,
            residual=CTRL_HP["use_residual"],
            n_out=len(endog_list),
        )
        tr = train_model(
            mdl,
            data,
            epochs=CTRL_HP["epochs"],
            lr=CTRL_HP["lr"],
            batch_size=CTRL_HP["batch"],
            patience=CTRL_HP["patience"],
            seed=seed,
            track_attention=False,
            restore_best=True,
            dir_weight=CTRL_HP["dir_weight"],
            loss_type=CTRL_HP["loss_type"],
            huber_beta=1.0,
        )
        best_ep = int(tr["best_epoch"])
        pred_mat = np.asarray(tr["pred_scaled"], dtype=float)
        if pred_mat.ndim == 1:
            pred_mat = pred_mat[:, None]
        prov_preds = []
        for col_i, ecol in enumerate(endog_list):
            mu_k, sd_k = meta["scalers"][ecol]
            prov_preds.append(
                pd.DataFrame(
                    {
                        "date": pd.to_datetime(data["dates_te"]),
                        "province": endog_labels.get(ecol, ecol),
                        "y_true": data["true_te"][:, col_i],
                        "y_pred": pred_mat[:, col_i] * sd_k + mu_k,
                        "y_prev": data["prev_te"][:, col_i],
                    }
                )
            )
        pred = pd.concat(prov_preds, ignore_index=True)

    sec = time.perf_counter() - t0
    by = pd.DataFrame([{"province": e, **metrics(g["y_true"], g["y_pred"], g.get("y_prev"))} for e, g in pred.groupby("province")])
    row = {
        "model": model_key,
        "seed": seed,
        "RMSE": float(by["RMSE"].mean()),
        "MAE": float(by["MAE"].mean()),
        "MAPE": float(by["MAPE (%)"].mean()),
        "sMAPE": float(by["sMAPE (%)"].mean()),
        "R2": float(by["R²"].mean()),
        "DA": float(by["Đúng hướng (%)"].mean()),
        "best_epoch": best_ep,
        "seconds": round(sec, 2),
    }
    return row, pred


def main():
    audit = update_tier1_audit()
    print("=== TẦNG 1: KIỂM TOÁN TRIAL & THỜI GIAN TUNING ===")
    print(pd.DataFrame(audit).to_string(index=False))

    pk, meta = dispatcher.load_saved_packages()
    assert pk is not None and meta is not None, "Chưa có gói dữ liệu trong data/processed/."

    models_t2 = ["DeepVAR", "DeepVARX-NoExog", "LSTM", "DeepVARX"]
    run_rows = []
    preds_store: dict[tuple[str, int], pd.DataFrame] = {}

    print("\n=== TẦNG 2: CONTROLLED COMPARISON (seq_len=5, MSE, dir=0.0, 5 seeds) ===")
    for seed in SEEDS:
        for mk in models_t2:
            row, pred = run_single_controlled(mk, pk, meta, seed)
            run_rows.append(row)
            preds_store[(mk, seed)] = pred
            print(
                f"  seed={seed:4d} | {mk:15s}: RMSE={row['RMSE']:7.2f}, MAE={row['MAE']:6.2f}, "
                f"MAPE={row['MAPE']:.3f}%, DA={row['DA']:.2f}%, ep={row['best_epoch']:2d} ({row['seconds']:.2f}s)",
                flush=True,
            )

    runs_df = pd.DataFrame(run_rows)
    runs_csv = ROOT / "grid_search_export" / "tier2_controlled_runs.csv"
    runs_df.to_csv(runs_csv, index=False, encoding="utf-8-sig")

    # Tổng hợp mean ± std (ddof=1)
    summary_rows = []
    for mk in models_t2:
        sub = runs_df[runs_df["model"] == mk]
        rec = {"Mô hình": mk, "Vai trò đối chứng": MODEL_ROLES[mk], "n_seeds": int(len(sub))}
        for col in ["RMSE", "MAE", "MAPE", "sMAPE", "R2", "DA"]:
            m = float(sub[col].mean())
            sd = float(sub[col].std(ddof=1))
            rec[f"{col}_mean"] = m
            rec[f"{col}_std"] = sd
        rec["seconds_mean"] = round(float(sub["seconds"].mean()), 2)
        summary_rows.append(rec)

    sum_df = pd.DataFrame(summary_rows)
    sum_csv = ROOT / "grid_search_export" / "tier2_controlled_summary.csv"
    sum_df.to_csv(sum_csv, index=False, encoding="utf-8-sig")

    # Kiểm định DM từng seed riêng lẻ (tuyệt đối không tính trung bình p-value)
    provs = sorted(preds_store[("DeepVARX", SEEDS[0])]["province"].unique())
    dm_pairs = [
        ("DeepVARX-NoExog", "DeepVARX", "Đóng góp biến ngoại sinh X (cùng kiến trúc DeepVARX)"),
        ("LSTM", "DeepVARX", "Khác biệt hiệu suất giữa LSTM và DeepVARX (cùng Y+X, MSE)"),
        ("DeepVAR", "DeepVARX", "Đối chứng nền DeepVAR (Salinas/Rangapuram, chỉ Y) vs DeepVARX (Y+X)"),
    ]
    dm_rows = []
    for seed in SEEDS:
        p_dvx = preds_store[("DeepVARX", seed)]
        for ma, mb, purpose in dm_pairs:
            p_other = preds_store[(ma, seed)]
            for prov in provs:
                g_o = p_other[p_other["province"] == prov].sort_values("date")
                g_d = p_dvx[p_dvx["province"] == prov].sort_values("date")
                al = pd.merge(g_o[["date", "y_true", "y_pred"]], g_d[["date", "y_pred"]], on="date", suffixes=("_a", "_b")).dropna()
                for loss_fn in ("mse", "mae"):
                    res_dm = diebold_mariano_test(
                        al["y_true"].to_numpy(float),
                        al["y_pred_a"].to_numpy(float),
                        al["y_pred_b"].to_numpy(float),
                        model_a_name=ma,
                        model_b_name=mb,
                        loss_func=loss_fn,
                        horizon=1,
                    )
                    # Quy ước dương: HLN > 0 => mb (DeepVARX) có tổn thất thấp hơn ma
                    hln_dvx = float(res_dm.hln_stat)
                    p_val = float(res_dm.hln_p_value_two_sided)
                    dm_rows.append(
                        {
                            "seed": seed,
                            "pair": f"{ma} vs {mb}",
                            "purpose": purpose,
                            "province": prov,
                            "loss": loss_fn,
                            "hln_stat": round(hln_dvx, 4),
                            "p_value": round(p_val, 6),
                            "better": res_dm.better_model_by_loss,
                            "sig_05": bool(p_val < 0.05),
                        }
                    )

    dm_df = pd.DataFrame(dm_rows)
    dm_csv = ROOT / "grid_search_export" / "tier2_controlled_dm_per_seed.csv"
    dm_df.to_csv(dm_csv, index=False, encoding="utf-8-sig")

    tier2_json = {
        "protocol": {
            "description": "Controlled Comparison: giữ cố định toàn bộ hyperparameter và điều kiện huấn luyện giữa các mô hình.",
            "seq_len": CTRL_HP["seq_len"],
            "seq_len_note": "Cố định seq_len = 5 (5 ngày giao dịch; tham chiếu từ khảo sát Validation của LSTM ở Tầng 1 và sử dụng như biến kiểm soát chung).",
            "loss_type": "mse",
            "dir_weight": 0.0,
            "hidden": CTRL_HP["hidden"],
            "layers": CTRL_HP["layers"],
            "lr": CTRL_HP["lr"],
            "batch": CTRL_HP["batch"],
            "epochs": CTRL_HP["epochs"],
            "patience": CTRL_HP["patience"],
            "optimizer": "Adam",
            "seeds": SEEDS,
            "interpretation_note": (
                "Thí nghiệm đối chứng giúp giảm nhiễu do khác biệt hàm loss và siêu tham số; "
                "cặp DeepVARX-NoExog vs DeepVARX đo trực tiếp giá trị bổ sung của biến ngoại sinh X, "
                "cặp LSTM vs DeepVARX phản ánh khác biệt hiệu suất tổng thể trong điều kiện kiểm soát."
            ),
        },
        "summary": summary_rows,
    }
    t2_json_path = ROOT / "data" / "processed" / "tier2_controlled.json"
    with open(t2_json_path, "w", encoding="utf-8") as fp:
        json.dump(tier2_json, fp, ensure_ascii=False, indent=2)

    print("\n=== TÓM TẮT TẦNG 2 (MEAN ± STD QUA 5 SEEDS) ===")
    for r in summary_rows:
        print(
            f"  {r['Mô hình']:15s}: RMSE={r['RMSE_mean']:7.2f}±{r['RMSE_std']:5.2f} | "
            f"MAE={r['MAE_mean']:6.2f}±{r['MAE_std']:4.2f} | MAPE={r['MAPE_mean']:.3f}±{r['MAPE_std']:.3f}% | "
            f"DA={r['DA_mean']:.2f}±{r['DA_std']:.2f}%"
        )

    print("\n=== KIỂM ĐỊNH DM TỪNG SEED (TỔNG HỢP TÍNH NHẤT QUÁN DẤU & Ý NGHĨA) ===")
    for ma, mb, _ in dm_pairs:
        for loss_fn in ("mse", "mae"):
            sub_d = dm_df[(dm_df["pair"] == f"{ma} vs {mb}") & (dm_df["loss"] == loss_fn)]
            wins = int((sub_d["better"] == mb).sum())
            sigs = int(((sub_d["better"] == mb) & (sub_d["sig_05"])).sum())
            print(f"  {ma:15s} vs {mb:8s} ({loss_fn.upper()}): {mb} tốt hơn ở {wins}/{len(sub_d)} (seed×tỉnh), có ý nghĩa p<0.05 ở {sigs}/{len(sub_d)}")


if __name__ == "__main__":
    main()
