"""Quy trình tối ưu siêu tham số chuẩn khoa học (Zero Test Leakage) đồng bộ 100% với Trang 1–5.

1. Chạy tiền xử lý & kiểm định Trang 1–4 trên data/data_daily_clean_v2.csv (chỉ dùng TRAIN 70%).
2. Xuất gói dữ liệu chuẩn A/B/C và pkg_meta.json vào data/processed/.
3. Nhóm tuyến tính (VAR, VARX): chọn (p, q) theo BIC (Schwarz, 1978) trên TRAIN, dùng OLS chuẩn (shrinkage = 1.0).
4. Nhóm học sâu (Hướng 1):
   - Bước 4a: Dùng LSTM quét seq_len in {5, 10, 15, 20} trên Train/Validation để chốt seq_len* chung.
   - Bước 4b: Cố định seq_len*, chạy Grid Search đối xứng cho DeepVAR, LSTM, DeepVARX trên Train/Validation (chọn theo val_rmse nhỏ nhất).
5. Lưu grid_search_export/grid_search_validated.csv và data/processed/best_hyperparams.json.
"""
from __future__ import annotations

import itertools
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

from modules.data_utils import compute_d_map, difference, metrics, selective_difference
from modules.dispatcher import build_packages
from modules.feature_selection import (
    detect_level_return_duplicates,
    suggest_multicollinearity_drops,
    xgb_importance,
)
from modules.models.baseline_varx import select_order
from modules.models.deepvar import DeepVAR, DeepVARConfig
from modules.models.deepvarx import DeepVARX, prepare_wide_windows, train_model
from modules.models.lstm_attention import LSTMAttentionForecaster, LSTMForecaster
from modules.panel_data import (
    detect_columns,
    is_endog_derived_col,
    is_meta_or_flag_col,
    is_prelagged_or_ecm_col,
    normalize_wide,
    province_display_labels,
    train_end_from_ratio,
    wide_diff_train_z,
    wide_gap_report,
    wide_interpolate,
    wide_zero_diff,
)
from modules.stat_tests import ccf_prewhitened, granger_hc1, johansen_beta, johansen_rank, summarize_ccf, summarize_granger


def prepare_validated_packages():
    raw = pd.read_csv(ROOT / "data" / "data_daily_clean_v3.csv")
    det = detect_columns(raw)
    date_col = det["date"]
    endogs = [det["target"]] + [c for c in det["endog"] if c != det["target"]]
    labels = province_display_labels(endogs)
    master, _ = normalize_wide(raw, date_col, dayfirst=False, dup_policy="mean")
    train_end = train_end_from_ratio(master, date_col, 0.70)

    nums_all = [c for c in master.columns if c != date_col and pd.api.types.is_numeric_dtype(master[c])]
    exog_all = [
        c for c in nums_all
        if c not in endogs
        and not is_endog_derived_col(c, endogs)
        and not is_meta_or_flag_col(c)
        and not is_prelagged_or_ecm_col(c)
    ]

    rep = wide_gap_report(master, date_col, endogs + exog_all, train_end)
    drop_gap = set(
        rep.loc[
            (~rep["Biến"].isin(set(endogs))) & ((rep["Max gap (dòng)"] > 30) | (rep["% khuyết (toàn bộ)"] > 40)),
            "Biến",
        ].tolist()
    )
    after_gap = [c for c in endogs + exog_all if c not in drop_gap]
    interp = wide_interpolate(master, date_col, after_gap, train_end, "linear")

    x_after = [c for c in after_gap if c not in endogs]
    zd = wide_zero_diff(interp, date_col, x_after, train_end)
    cand = [c for c in x_after if zd[c] < 0.95]

    tr_lvl = interp[interp[date_col] <= train_end].sort_values(date_col)[cand]
    dup_lr = detect_level_return_duplicates(tr_lvl, cand, 0.95)
    cand_nodup = [c for c in cand if c not in set(dup_lr["Biến"])]
    dtr_z = wide_diff_train_z(interp, date_col, [endogs[0]] + cand_nodup, train_end)
    drops_m = suggest_multicollinearity_drops(dtr_z, endogs[0], cand_nodup, 0.95, 20.0, "pearson")["Biến"].tolist()
    final_x = [c for c in cand_nodup if c not in drops_m]

    clean = interp[[date_col] + endogs + final_x].copy()
    wide_df = clean.set_index(date_col).sort_index()
    d = 1
    tr_df = wide_df[wide_df.index <= train_end]
    d_map_sel = compute_d_map(tr_df, endogs + final_x, max_d=d)
    dtr, _ = selective_difference(tr_df, d_map_sel, default_d=d)

    avail_x = [c for c in final_x if not is_prelagged_or_ecm_col(c)]
    n_prov = len(endogs)
    min_maj = max(1, (n_prov + 1) // 2)

    frames = []
    for y in endogs:
        sub = tr_df[[y] + avail_x].rename(columns={y: "T"})
        sub_map = {**d_map_sel, "T": d_map_sel.get(y, d)}
        frames.append(selective_difference(sub, sub_map, default_d=d)[0])
    imp_df, xgb_info = xgb_importance(frames, "T", avail_x, n_lags=5)
    imp_df["share"] = imp_df["Importance (gain)"] / imp_df["Importance (gain)"].sum() * 100.0
    unif_pct = 100.0 / len(avail_x)
    share_map = dict(zip(imp_df["Biến"], imp_df["share"]))

    selected_x = []
    for c in avail_x:
        gc = sum(summarize_granger(granger_hc1(dtr[y].to_numpy(), dtr[c].to_numpy(), 10), 0.05)["p_raw"] < 0.05 for y in endogs)
        cc = sum(summarize_ccf(ccf_prewhitened(dtr[c].to_numpy(), dtr[y].to_numpy(), 20, 0.05, 10)[0])["pass"] for y in endogs)
        xgb_ok = (xgb_info["r2_val"] >= 0.10) and (share_map.get(c, 0.0) >= unif_pct)
        if (gc >= min_maj) or (cc >= min_maj) or xgb_ok:
            selected_x.append(c)

    r_endog = int(johansen_rank(tr_df[endogs].to_numpy(), 0, 2)["rank_trace"])
    base_model = "VECM" if r_endog > 0 else "VAR"
    pk, meta = build_packages(
        clean, date_col, None, endogs[0], selected_x, selected_x, d, train_end,
        base_model, write=True, endog_cols=endogs, mode="wide", endog_labels=labels
    )
    return pk, meta, r_endog, xgb_info["r2_val"]


def build_val_bundle(pk: dict, meta: dict, seq_len: int) -> dict:
    date_col = meta["date_col"]
    endog_list = meta["endog_cols"]
    exog_actual = [c for c in meta["exog_cols"] if c not in endog_list]
    data = prepare_wide_windows(pk["C"], meta["y_levels"], date_col, endog_list, exog_actual, seq_len, meta["train_end"])

    data_val = dict(data)
    data_val["Xte"] = data["Xva"]
    data_val["yte"] = data["yva"]

    y_lvl = meta["y_levels"].sort_values(date_col).reset_index(drop=True)
    lvl_mat = y_lvl[endog_list].to_numpy(float)
    idx = np.arange(seq_len, len(lvl_mat))
    dates = pd.to_datetime(y_lvl[date_col]).to_numpy()[idx]
    is_tr = dates <= np.datetime64(meta["train_end"])
    tr_dates = np.sort(np.unique(dates[is_tr]))
    cut = tr_dates[int(len(tr_dates) * 0.85)]
    m_va = is_tr & (dates > cut)
    return {
        "data_val": data_val,
        "true_va": lvl_mat[idx][m_va],
        "prev_va": lvl_mat[idx - 1][m_va],
        "n_in": len(data["cols"]),
        "n_out": len(endog_list),
    }


def eval_neural_val(model_name: str, vb: dict, meta: dict, hp: dict, seed: int = 42) -> dict:
    endog_list = meta["endog_cols"]
    layers = int(hp["layers"])
    if model_name == "DeepVARX":
        Cls = DeepVARX
    elif model_name == "LSTM" and hp.get("use_attention", False):
        Cls = LSTMAttentionForecaster
    else:
        Cls = LSTMForecaster

    model = Cls(
        vb["n_in"], int(hp["hidden"]), layers, 0.1 if layers > 1 else 0.0,
        0, 0, residual=bool(hp["use_residual"]), n_out=vb["n_out"],
    )
    t0 = time.perf_counter()
    tr = train_model(
        model, vb["data_val"], epochs=int(hp["epochs"]), lr=float(hp["lr"]), batch_size=int(hp["batch"]),
        patience=int(hp["patience"]), seed=seed, track_attention=False, restore_best=True,
        dir_weight=float(hp["dir_weight"]), loss_type=hp["loss_type"], huber_beta=float(hp["huber_beta"]),
    )
    sec = time.perf_counter() - t0

    pred_va_s = np.asarray(tr["pred_scaled"], dtype=float)
    if pred_va_s.ndim == 1:
        pred_va_s = pred_va_s[:, None]

    rmses, maes, das = [], [], []
    for k, ecol in enumerate(endog_list):
        mu_k, sd_k = meta["scalers"][ecol]
        yhat_k = pred_va_s[:, k] * sd_k + mu_k
        mk = metrics(vb["true_va"][:, k], yhat_k, vb["prev_va"][:, k])
        rmses.append(mk["RMSE"])
        maes.append(mk["MAE"])
        das.append(mk.get("Đúng hướng (%)", np.nan))

    return {
        "val_rmse": float(np.mean(rmses)),
        "val_mae": float(np.mean(maes)),
        "val_da": float(np.mean(das)),
        "best_epoch": int(tr["best_epoch"]),
        "seconds": round(sec, 2),
    }


def eval_deepvar_val(meta: dict, hp: dict, seq_len: int, seed: int = 42) -> dict:
    date_col = meta["date_col"]
    endog_list = meta["endog_cols"]
    piv_y = meta["y_levels"].sort_values(date_col).set_index(date_col)[endog_list]
    Y_arr = piv_y.values.astype(np.float64)
    is_train = pd.to_datetime(piv_y.index) <= pd.Timestamp(meta["train_end"])
    n_train_total = int(is_train.sum())
    n_val = max(1, int(n_train_total * 0.15))
    n_train = n_train_total - n_val

    cfg = DeepVARConfig(
        p=seq_len,
        hidden=int(hp["hidden"]),
        num_layers=1,
        dropout=0.0,
        cov_type=str(hp.get("cov_type", "low_rank")),
        rank=int(hp.get("rank", 2)),
        target_mode="diff",
        lr=float(hp["lr"]),
        batch_size=int(hp["batch"]),
        max_epochs=int(hp["epochs"]),
        patience=int(hp["patience"]),
        seed=seed,
    )
    t0 = time.perf_counter()
    mdl = DeepVAR(cfg, device="cpu")
    mdl.fit(Y_arr, None, n_train, n_val, verbose=0)
    sec = time.perf_counter() - t0
    yhat, idx = mdl.predict(Y_arr, None, start=n_train)
    m_va = idx < n_train_total
    rmses, maes, das = [], [], []
    for k in range(len(endog_list)):
        mk = metrics(Y_arr[idx[m_va], k], yhat[m_va, k], Y_arr[idx[m_va] - 1, k])
        rmses.append(mk["RMSE"])
        maes.append(mk["MAE"])
        das.append(mk.get("Đúng hướng (%)", np.nan))
    return {
        "val_rmse": float(np.mean(rmses)),
        "val_mae": float(np.mean(maes)),
        "val_da": float(np.mean(das)),
        "val_nll": float(mdl.best_val_nll),
        "best_epoch": int(mdl.best_epoch),
        "seconds": round(sec, 2),
    }


def main():
    print("1. Đóng gói dữ liệu chuẩn từ Trang 1–4...", flush=True)
    pk, meta, r_endog, r2_xgb = prepare_validated_packages()
    print(f"   Y ({len(meta['endog_cols'])}): {meta['endog_cols']}", flush=True)
    print(f"   X ({len(meta['exog_cols'])}): {meta['exog_cols']}", flush=True)
    print(f"   base_model={meta['base_model']}, Johansen r={r_endog}, XGB R2_val={r2_xgb:.4f}", flush=True)

    print("\n2. Chọn (p, q) cho VAR & VARX theo BIC (Schwarz, 1978)...", flush=True)
    pkg_a = pk["A"].sort_values(meta["date_col"])
    d = meta["d"]
    levels_in = meta["A_mode"] == "levels"
    cols_lin = meta["endog_cols"] + meta["exog_cols"]
    d_map = meta.get("d_map")
    if levels_in:
        dd_df, off = selective_difference(pkg_a[cols_lin], d_map, default_d=d)
        dd = dd_df.to_numpy(float)
    else:
        dd, off = pkg_a[cols_lin].to_numpy(float), 0
    rows_end = int((pkg_a["split"].to_numpy()[off:] == "train").sum())
    ne = len(meta["endog_cols"])

    ect_lag1 = None
    ect_r = int(r_endog) if meta["A_mode"] == "levels" else 0
    if ect_r > 0 and ne >= 2:
        y_lvl_s = meta["y_levels"].sort_values(meta["date_col"])
        lvl_m = y_lvl_s[meta["endog_cols"]].to_numpy(float)
        d2i = {pd.Timestamp(dt): idx for idx, dt in enumerate(y_lvl_s[meta["date_col"]])}
        eff_gi = np.array([d2i[pd.Timestamp(dt)] for dt in pkg_a[meta["date_col"]].to_numpy()[off:]], dtype=int)
        beta_j = johansen_beta(lvl_m[:int(eff_gi[rows_end - 1]) + 1], ect_r, 2)
        ect_lag1 = lvl_m[np.maximum(eff_gi - 1, 0)] @ beta_j

    g_var, (p_var, q_var) = select_order(dd[:, :ne], None, rows_end, 10, 0, "BIC", direct_exog=ect_lag1)
    g_varx, (p_varx, q_varx) = select_order(dd[:, :ne], dd[:, ne:], rows_end, 10, 5, "BIC", direct_exog=ect_lag1)
    print(f"   VAR  BIC best: p={p_var}, q={q_var}, ect={ect_r}, BIC={g_var.iloc[0]['BIC']:.2f}", flush=True)
    print(f"   VARX BIC best: p={p_varx}, q={q_varx}, ect={ect_r}, BIC={g_varx.iloc[0]['BIC']:.2f}", flush=True)

    print("\n3. Tìm seq_len* tối ưu trên Validation bằng LSTM (Hướng 1)...", flush=True)
    seq_rows = []
    for sl in [5, 10, 15, 20]:
        vb = build_val_bundle(pk, meta, sl)
        res_sl = eval_neural_val(
            "LSTM", vb, meta,
            {"hidden": 64, "layers": 1, "lr": 1e-3, "batch": 32, "epochs": 30, "patience": 10,
             "loss_type": "huber", "huber_beta": 1.0, "dir_weight": 0.05, "use_residual": True, "use_attention": False},
            seed=42,
        )
        seq_rows.append({"seq_len": sl, **res_sl})
        print(f"   LSTM seq_len={sl:2d} -> val_rmse={res_sl['val_rmse']:.2f}, val_mae={res_sl['val_mae']:.2f}, ep={res_sl['best_epoch']}", flush=True)
    seq_df = pd.DataFrame(seq_rows).sort_values(["val_rmse", "val_mae"]).reset_index(drop=True)
    seq_star = int(seq_df.iloc[0]["seq_len"])
    print(f"   => Chốt seq_len* = {seq_star} chung cho các mô hình học sâu.", flush=True)

    out_csv = ROOT / "grid_search_export" / "grid_search_validated.csv"
    vb_star = build_val_bundle(pk, meta, seq_star)
    gs_rows = []

    print(f"\n4a. Grid Search DeepVAR (Salinas/Rangapuram: 36 cấu hình, seq_len*={seq_star})...", flush=True)
    for hidden, lr, batch, cov_type in itertools.product([32, 64, 128], [3e-4, 1e-3], [16, 32, 64], ["low_rank", "diagonal"]):
        hp = {"hidden": hidden, "lr": lr, "batch": batch, "cov_type": cov_type, "rank": 2, "epochs": 30, "patience": 10, "seq_len": seq_star}
        res = eval_deepvar_val(meta, hp, seq_len=seq_star, seed=42)
        gs_rows.append({
            "model": "DeepVAR", "seq_len": seq_star, "hidden": hidden, "layers": 1, "lr": lr, "batch": batch,
            "cov_type": cov_type, "rank": 2,
            "loss_type": "gaussian_nll", "huber_beta": np.nan, "dir_weight": 0.0, "use_residual": False, "use_attention": False,
            **res,
        })
    pd.DataFrame(gs_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("   Xong DeepVAR.", flush=True)

    print(f"4b. Grid Search LSTM (144 cấu hình: 72 không Attention + 72 có Attention, seq_len*={seq_star})...", flush=True)
    for i_l, (hidden, lr, batch, loss_spec, dw, att) in enumerate(itertools.product(
        [32, 64, 128], [3e-4, 1e-3], [16, 32, 64], [("huber", 1.0), ("mse", 1.0)], [0.0, 0.05], [False, True]
    ), 1):
        ltype, hbeta = loss_spec
        hp = {
            "hidden": hidden, "layers": 1, "lr": lr, "batch": batch, "epochs": 30, "patience": 10,
            "loss_type": ltype, "huber_beta": hbeta, "dir_weight": dw, "use_residual": True, "use_attention": att,
        }
        res = eval_neural_val("LSTM", vb_star, meta, hp, seed=42)
        gs_rows.append({
            "model": "LSTM", "seq_len": seq_star, "hidden": hidden, "layers": 1, "lr": lr, "batch": batch,
            "loss_type": ltype, "huber_beta": hbeta, "dir_weight": dw, "use_residual": True, "use_attention": att,
            **res,
        })
        if i_l % 24 == 0:
            print(f"   LSTM {i_l}/144...", flush=True)
    pd.DataFrame(gs_rows).to_csv(out_csv, index=False, encoding="utf-8-sig")
    print("   Xong LSTM.", flush=True)

    print(f"4c. Grid Search DeepVARX (72 cấu hình, seq_len*={seq_star})...", flush=True)
    for i_d, (hidden, lr, batch, loss_spec, dw) in enumerate(itertools.product(
        [32, 64, 128], [3e-4, 1e-3], [16, 32, 64], [("huber", 1.0), ("mse", 1.0)], [0.0, 0.05]
    ), 1):
        ltype, hbeta = loss_spec
        hp = {
            "hidden": hidden, "layers": 1, "lr": lr, "batch": batch, "epochs": 30, "patience": 10,
            "loss_type": ltype, "huber_beta": hbeta, "dir_weight": dw, "use_residual": True, "use_attention": False,
        }
        res = eval_neural_val("DeepVARX", vb_star, meta, hp, seed=42)
        gs_rows.append({
            "model": "DeepVARX", "seq_len": seq_star, "hidden": hidden, "layers": 1, "lr": lr, "batch": batch,
            "loss_type": ltype, "huber_beta": hbeta, "dir_weight": dw, "use_residual": True, "use_attention": False,
            **res,
        })
        if i_d % 12 == 0:
            print(f"   DeepVARX {i_d}/72...", flush=True)

    gs_df = pd.DataFrame(gs_rows)
    gs_df.to_csv(out_csv, index=False, encoding="utf-8-sig")

    best_cfg = {
        "selection_protocol": {
            "linear_criterion": "BIC (Schwarz, 1978) on TRAIN; standard OLS (shrinkage = 1.0)",
            "seq_len_protocol": f"LSTM validation sweep over [5, 10, 15, 20] -> seq_len* = {seq_star}",
            "deep_criterion": "Minimum val_rmse (tie-break val_mae) on Validation split (15% tail of TRAIN)",
            "exog_cols": meta["exog_cols"],
            "endog_cols": meta["endog_cols"],
        },
        "seq_len_search": seq_rows,
        "models": {
            "VAR": {
                "p": int(p_var), "q": 0, "shrinkage": 1.0, "alpha": None, "ect": ect_r, "per_prov": False,
                "criterion": f"BIC = {g_var.iloc[0]['BIC']:.1f}",
            },
            "VARX": {
                "p": int(p_varx), "q": int(q_varx), "shrinkage": 1.0, "alpha": None,
                "ect": ect_r, "per_prov": False,
                "criterion": f"BIC = {g_varx.iloc[0]['BIC']:.1f}",
            },
        },
    }

    for m_name in ["DeepVAR", "LSTM", "DeepVARX"]:
        sub = gs_df[gs_df["model"] == m_name].sort_values(["val_rmse", "val_mae"]).reset_index(drop=True)
        b = sub.iloc[0]
        best_cfg["models"][m_name] = {
            "seq_len": int(b["seq_len"]),
            "hidden": int(b["hidden"]),
            "layers": int(b["layers"]),
            "lr": float(b["lr"]),
            "batch": int(b["batch"]),
            "epochs": 30,
            "early": True,
            "patience": 10,
            "emb": 0,
            "loss_type": str(b["loss_type"]),
            "huber_beta": 1.0 if pd.isna(b["huber_beta"]) else float(b["huber_beta"]),
            "dir_weight": float(b["dir_weight"]),
            "use_residual": bool(b["use_residual"]),
            "use_attention": bool(b["use_attention"]),
            "val_rmse": float(b["val_rmse"]),
            "val_mae": float(b["val_mae"]),
            "best_epoch": int(b["best_epoch"]),
        }
        if m_name == "DeepVAR":
            best_cfg["models"][m_name]["cov_type"] = str(b.get("cov_type", "low_rank")) if pd.notna(b.get("cov_type")) else "low_rank"
            best_cfg["models"][m_name]["rank"] = 2 if pd.isna(b.get("rank")) else int(b["rank"])
        print(f"   TOP 1 {m_name:8s}: seq={int(b['seq_len'])}, h={int(b['hidden'])}, lr={b['lr']}, bs={int(b['batch'])}, loss={b['loss_type']}, dw={b['dir_weight']}, att={bool(b['use_attention'])} -> val_rmse={b['val_rmse']:.2f}", flush=True)

    best_json = ROOT / "data" / "processed" / "best_hyperparams.json"
    with open(best_json, "w", encoding="utf-8") as fp:
        json.dump(best_cfg, fp, ensure_ascii=False, indent=2)
    print(f"\nĐã lưu: {out_csv} và {best_json}", flush=True)


if __name__ == "__main__":
    main()
