# -*- coding: utf-8 -*-
"""Export verified Word report tables & statistics from experiments/th123_pq_benchmark/runs."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.common_metrics import compute_point_metrics_full, dm_test_from_losses
from modules.model_specs import ORDER
from modules.project_paths import BENCHMARKS_PQ_DIR
from modules.stat_tests import ljung_box

PROVINCES = ["Đắk Lắk", "Lâm Đồng", "Gia Lai", "Đắk Nông"]
PRIMARY_PAIRS = [
    ("DeepVARX", "VARX"),
    ("DeepVARX", "DeepVAR"),
    ("DeepVARX_ImpNoise", "DeepVARX"),
]


def _holm_adjust(p_vals: List[float]) -> List[float]:
    s = pd.Series(p_vals, dtype=float)
    ordered = s.sort_values()
    adj = ordered.mul(np.arange(len(ordered), 0, -1)).cummax().clip(upper=1.0)
    return adj.reindex(s.index).tolist()


def _load_preds(bundle: Path) -> Dict[str, pd.DataFrame]:
    out = {}
    for m in ORDER:
        fn = f"predictions_{m}.csv" if m in ("VAR", "VARX") else "predictions.csv"
        df = pd.read_csv(bundle / m / fn, parse_dates=["date"]).sort_values(["date", "province"], ignore_index=True)
        out[m] = df
    return out


def _daily_losses(fc: Dict[str, pd.DataFrame], loss: str) -> pd.DataFrame:
    ref = fc["VARX"]
    valid = ref["is_observed"].astype(bool)
    cells = ref.loc[valid, ["date"]].copy()
    naive_diff = ref.loc[valid, "y_true"] - ref.loc[valid, "y_prev"]
    cells["Naive"] = naive_diff.pow(2) if loss == "MSE" else naive_diff.abs()
    for m, f in fc.items():
        diff = f.loc[valid, "y_true"] - f.loc[valid, "y_pred"]
        cells[m] = diff.pow(2) if loss == "MSE" else diff.abs()
    return cells.groupby("date").mean()


def _residual_acf(e: np.ndarray, nlags: int = 10) -> Tuple[float, float, float]:
    e_c = e - np.mean(e)
    denom = float(np.dot(e_c, e_c))
    if denom <= 1e-18:
        return 0.0, 0.0, 0.0
    acfs = [float(np.dot(e_c[:-k], e_c[k:]) / denom) for k in range(1, nlags + 1)]
    return acfs[0], acfs[1], max(abs(x) for x in acfs)


def _train_naive_mae() -> Dict[str, float]:
    raw = pd.read_csv(PROJECT_ROOT / "data" / "data_daily_clean_v3.csv").sort_values("date").reset_index(drop=True)
    provs = ["price_dak_lak", "price_lam_dồng", "price_gia_lai", "price_dak_nong"]
    flags = ["is_imputed_dak_lak", "is_imputed_lam_dồng", "is_imputed_gia_lai", "is_imputed_dak_nong"]
    out = {}
    for col, flg, lbl in zip(provs, flags, PROVINCES):
        p_obs = raw[col].where(raw[flg] == 0).ffill()
        tr_mask = (raw["date"] <= "2022-09-06") & (raw[flg] == 0) & (raw[flg].shift(1) == 0)
        out[lbl] = float(np.abs(raw.loc[tr_mask, col] - p_obs.shift(1).loc[tr_mask]).mean())
    return out


def _fmt(v: float, dec: int = 2) -> str:
    if pd.isna(v):
        return "–"
    return f"{v:,.{dec}f}"


def main() -> None:
    out_md = PROJECT_ROOT / "experiments" / "th123_pq_benchmark" / "word_report_tables.md"
    th2_d1 = BENCHMARKS_PQ_DIR / "shared_tuned_Dir1_Linear"
    th2_d2 = BENCHMARKS_PQ_DIR / "shared_tuned_Dir2_Nonlinear"

    manifest = json.loads((th2_d1 / "run_manifest.json").read_text(encoding="utf-8"))
    run_id = manifest["run_id"]

    lines: List[str] = [
        f"# Số liệu chuẩn hóa theo `(p, q)` cho báo cáo Word & Streamlit",
        f"- Mã lượt chạy (`run_id`): `{run_id}`",
        f"- Trường hợp chính: `TH2 (shared_tuned)` · Hướng 1 (`Dir1_Linear`: `VAR(2)`, `VARX(4,1)`, `LSTM p=2`, `DeepVAR p=2`, `DeepVARX (4,1)`, `DeepVARX-ImpNoise (4,1)`)",
        f"- Hướng đối chứng: `Dir2_Nonlinear` (`VAR(5)`, `VARX(3,1)`, `LSTM p=5`, `DeepVAR p=5`, `DeepVARX (3,1)`, `DeepVARX-ImpNoise (3,1)`)",
        "",
    ]

    # 1. Summary numbers for Tom tat / Abstract / Ket luan
    b_d1 = pd.read_csv(th2_d1 / "benchmark.csv").set_index("model")
    b_d2 = pd.read_csv(th2_d2 / "benchmark.csv").set_index("model")
    yc_d1 = pd.read_csv(th2_d1 / "yearly_comparison.csv")
    fc_d1 = _load_preds(th2_d1)
    ref_obs = fc_d1["VARX"].loc[fc_d1["VARX"]["is_observed"]]
    naive_pm = compute_point_metrics_full(
        ref_obs["y_true"].to_numpy(), ref_obs["y_prev"].to_numpy(), ref_obs["y_prev"].to_numpy(), np.ones(len(ref_obs), dtype=bool)
    )
    naive_rmse = naive_pm["obs_RMSE"]
    varx_rmse = float(b_d1.loc["VARX", "RMSE"])
    dvx_rmse = float(b_d1.loc["DeepVARX", "RMSE"])
    imp_rmse = float(b_d1.loc["DeepVARX_ImpNoise", "RMSE"])
    skill_dvx_vs_varx = (1.0 - dvx_rmse / varx_rmse) * 100.0
    skill_imp_vs_varx = (1.0 - imp_rmse / varx_rmse) * 100.0

    # Marginal NLL (weighted average across years from yearly_comparison.csv)
    marg_nll = {}
    for m in ("DeepVAR", "DeepVARX", "DeepVARX_ImpNoise"):
        my = yc_d1.loc[yc_d1["model"] == m].dropna(subset=["Marginal_NLL"])
        marg_nll[m] = float(np.average(my["Marginal_NLL"], weights=my["n_obs"]))

    lines += [
        "## 1. Số liệu tóm tắt (Tóm tắt / Abstract / Mục 5.7 / Kết luận — TH2 Dir1_Linear)",
        f"- **Naive:** RMSE = `{naive_rmse:,.2f}`, MAE = `{naive_pm['obs_MAE']:,.2f}`, MAPE = `{naive_pm['obs_MAPE']:.3f}%`",
        f"- **VARX (4,1):** RMSE = `{varx_rmse:,.2f}`, MAE = `{b_d1.loc['VARX','MAE']:,.2f}`, Skill vs Naive = `{b_d1.loc['VARX','Skill_RMSE_pct']:.2f}%`, R2_ret = `{b_d1.loc['VARX','R2_ret']:.4f}`, DA = `{b_d1.loc['VARX','DA_pct']:.2f}%`",
        f"- **DeepVAR (p=2):** RMSE = `{b_d1.loc['DeepVAR','RMSE']:,.2f}`, Energy Score (4D) = `{b_d1.loc['DeepVAR','Energy_Score_4D']:,.2f}`, Joint NLL (4D) = `{b_d1.loc['DeepVAR','Joint_NLL_4D']:.2f}`, Marginal NLL = `{marg_nll['DeepVAR']:.2f}`, Coverage 90% = `{b_d1.loc['DeepVAR','Coverage_90_pct']:.2f}%`",
        f"- **DeepVARX (4,1):** RMSE = `{dvx_rmse:,.2f}`, MAE = `{b_d1.loc['DeepVARX','MAE']:,.2f}`, Skill vs Naive = `{b_d1.loc['DeepVARX','Skill_RMSE_pct']:.2f}%`, Skill vs VARX = `{skill_dvx_vs_varx:.2f}%`, R2_ret = `{b_d1.loc['DeepVARX','R2_ret']:.4f}`, DA = `{b_d1.loc['DeepVARX','DA_pct']:.2f}%`, Energy Score (4D) = `{b_d1.loc['DeepVARX','Energy_Score_4D']:,.2f}`, Joint NLL (4D) = `{b_d1.loc['DeepVARX','Joint_NLL_4D']:.2f}`, Marginal NLL = `{marg_nll['DeepVARX']:.2f}`, Coverage 90% = `{b_d1.loc['DeepVARX','Coverage_90_pct']:.2f}%`",
        f"- **DeepVARX-ImpNoise (4,1):** RMSE = `{imp_rmse:,.2f}`, MAE = `{b_d1.loc['DeepVARX_ImpNoise','MAE']:,.2f}`, Skill vs Naive = `{b_d1.loc['DeepVARX_ImpNoise','Skill_RMSE_pct']:.2f}%`, Skill vs VARX = `{skill_imp_vs_varx:.2f}%`, Energy Score (4D) = `{b_d1.loc['DeepVARX_ImpNoise','Energy_Score_4D']:,.2f}`, Joint NLL (4D) = `{b_d1.loc['DeepVARX_ImpNoise','Joint_NLL_4D']:.2f}`, Marginal NLL = `{marg_nll['DeepVARX_ImpNoise']:.2f}`, Coverage 90% = `{b_d1.loc['DeepVARX_ImpNoise','Coverage_90_pct']:.2f}%`",
        "",
    ]

    # 2. Table 5.1 & 5.2
    lines += [
        "## 2. Bảng 5.1 — Dự báo điểm trong TH2 (Dir1_Linear & Dir2_Nonlinear)",
        "| Mô hình | Hướng | (p, q) | RMSE | MAE | R2_ret | Skill RMSE (%) | DA (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        f"| Naive | Chung | - | {naive_rmse:,.2f} | {naive_pm['obs_MAE']:,.2f} | 0.000 | 0.00 | - |",
    ]
    for dir_lbl, bdf, pq_map in [
        ("Dir1_Linear", b_d1, {"VAR": "p=2", "LSTM": "p=2", "DeepVAR": "p=2", "VARX": "(4, 1)", "DeepVARX": "(4, 1)"}),
        ("Dir2_Nonlinear", b_d2, {"VAR": "p=5", "LSTM": "p=5", "DeepVAR": "p=5", "VARX": "(3, 1)", "DeepVARX": "(3, 1)"}),
    ]:
        for m in ("VAR", "LSTM", "DeepVAR", "VARX", "DeepVARX"):
            r = bdf.loc[m]
            lines.append(
                f"| {m} | {dir_lbl} | {pq_map[m]} | {r['RMSE']:,.2f} | {r['MAE']:,.2f} | {r['R2_ret']:.3f} | {r['Skill_RMSE_pct']:.2f} | {r['DA_pct']:.2f} |"
            )
    lines.append("")

    # Table 5.2
    yc_d2 = pd.read_csv(th2_d2 / "yearly_comparison.csv")
    lines += [
        "## 3. Bảng 5.2 — Dự báo xác suất đa biến trong TH2 (Energy Score 4D & Joint NLL 4D trên 691 mốc đủ 4 tỉnh)",
        "| Hướng | Mô hình | (p, q) | Energy Score 4D | Marginal NLL | Joint NLL 4D | Độ phủ 90% (%) |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    for dir_lbl, bdf, ydf, pq_map in [
        ("Dir1_Linear", b_d1, yc_d1, {"DeepVAR": "p=2", "DeepVARX": "(4, 1)"}),
        ("Dir2_Nonlinear", b_d2, yc_d2, {"DeepVAR": "p=5", "DeepVARX": "(3, 1)"}),
    ]:
        for m in ("DeepVAR", "DeepVARX"):
            r = bdf.loc[m]
            my = ydf.loc[ydf["model"] == m].dropna(subset=["Marginal_NLL"])
            mnll = float(np.average(my["Marginal_NLL"], weights=my["n_obs"]))
            lines.append(
                f"| {dir_lbl} | {m} | {pq_map[m]} | {r['Energy_Score_4D']:,.2f} | {mnll:.2f} | {r['Joint_NLL_4D']:.2f} | {r['Coverage_90_pct']:.2f} |"
            )
    lines.append("")

    # 4. Tables 5.3, 5.4, 5.6 (TH1, TH2, TH3)
    lines += [
        "## 4. Bảng 5.3, 5.4 & 5.6 — Tổng hợp TH1, TH2, TH3",
        "| Trường hợp | Hướng | Mô hình | RMSE | MAE | R2_ret | Skill RMSE (%) | Energy Score 4D | Joint NLL 4D | Độ phủ 90% (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for th_lbl, sc_key in [("TH1", "shared"), ("TH2", "shared_tuned"), ("TH3", "per_model")]:
        for dir_lbl in ("Dir1_Linear", "Dir2_Nonlinear"):
            bdf = pd.read_csv(BENCHMARKS_PQ_DIR / f"{sc_key}_{dir_lbl}" / "benchmark.csv").set_index("model")
            for m in ORDER:
                r = bdf.loc[m]
                lines.append(
                    f"| {th_lbl} | {dir_lbl} | {m} | {r['RMSE']:,.2f} | {r['MAE']:,.2f} | {r['R2_ret']:.3f} | {r['Skill_RMSE_pct']:.2f} | {_fmt(r['Energy_Score_4D'])} | {_fmt(r['Joint_NLL_4D'])} | {_fmt(r['Coverage_90_pct'])} |"
                )
    lines.append("")

    # 5. Table 5.5 & Section 5.5.2 (DM tests & sensitivity)
    lines += [
        "## 5. Bảng 5.5 — Kiểm định Diebold-Mariano (960 mốc, MSE, Newey-West lag=6, HLN, Holm 3 cặp)",
        "| Hướng | Cặp so sánh | DM-HLN | p gốc | p_Holm | Kết luận |",
        "|---|---|---:|---:|---:|---|",
    ]
    for dir_lbl, bdir in [("Dir1_Linear", th2_d1), ("Dir2_Nonlinear", th2_d2)]:
        dm = pd.read_csv(bdir / "dm_tests.csv")
        sub = dm.loc[dm["loss"] == "MSE"].set_index(["model_a", "model_b"]).loc[PRIMARY_PAIRS].reset_index()
        sub["p_holm"] = _holm_adjust(sub["p_two_sided"].tolist())
        for _, r in sub.iterrows():
            lines.append(
                f"| {dir_lbl} | {r['model_a']} vs {r['model_b']} | {r['hln_stat']:+.3f} | {r['p_two_sided']:.6g} | {r['p_holm']:.6g} | {r['better']} |"
            )
    lines.append("")

    # Sensitivity in TH2 Dir1_Linear
    dm_mae = pd.read_csv(th2_d1 / "dm_tests.csv").loc[lambda d: d["loss"] == "MAE"].set_index(["model_a", "model_b"]).loc[PRIMARY_PAIRS].reset_index()
    dm_mae["p_holm"] = _holm_adjust(dm_mae["p_two_sided"].tolist())

    losses_mse = _daily_losses(fc_d1, "MSE")
    losses_mae = _daily_losses(fc_d1, "MAE")
    valid_by_date = fc_d1["VARX"].groupby("date")["is_observed"].sum()
    full_dates = valid_by_date.index[valid_by_date == 4]

    full_mse = pd.DataFrame([dm_test_from_losses(losses_mse.loc[full_dates, a].to_numpy(), losses_mse.loc[full_dates, b].to_numpy(), a, b, "MSE") for a, b in PRIMARY_PAIRS])
    full_mse["p_holm"] = _holm_adjust(full_mse["p_two_sided"].tolist())
    full_mae = pd.DataFrame([dm_test_from_losses(losses_mae.loc[full_dates, a].to_numpy(), losses_mae.loc[full_dates, b].to_numpy(), a, b, "MAE") for a, b in PRIMARY_PAIRS])
    full_mae["p_holm"] = _holm_adjust(full_mae["p_two_sided"].tolist())

    # Per-seed DM: DeepVARX seeds vs VARX
    seeds_df = pd.read_csv(th2_d1 / "DeepVARX" / "predictions_by_seed.csv", parse_dates=["date"])
    varx_ref = fc_d1["VARX"]
    seed_dm_rows = []
    for sd, grp in seeds_df.groupby("seed"):
        grp_s = grp.sort_values(["date", "province"], ignore_index=True)
        dl = _daily_losses({"VARX": varx_ref, "DeepVARX": grp_s}, "MSE")
        res = dm_test_from_losses(dl["DeepVARX"].to_numpy(), dl["VARX"].to_numpy(), "DeepVARX", "VARX", "MSE")
        seed_dm_rows.append({"seed": int(sd), **res})
    seed_dm_df = pd.DataFrame(seed_dm_rows)
    seed_dm_df["p_holm"] = _holm_adjust(seed_dm_df["p_two_sided"].tolist())

    # MASE & 2024-2025 share
    tr_mae = _train_naive_mae()
    mase_vals = {}
    for m in ("Naive", "VARX", "DeepVARX"):
        err = np.abs(ref_obs["y_true"] - (ref_obs["y_prev"] if m == "Naive" else fc_d1[m].loc[fc_d1[m]["is_observed"], "y_pred"]))
        mase_vals[m] = float((err / ref_obs["province"].map(tr_mae)).mean())

    diff_sq = losses_mse["VARX"] - losses_mse["DeepVARX"]
    share_24_25 = float(diff_sq.loc[(diff_sq.index.year >= 2024) & (diff_sq.index.year <= 2025)].sum() / diff_sq.sum() * 100.0)

    # Naive yearly error share
    sq_naive = (ref_obs["y_true"] - ref_obs["y_prev"]).pow(2)
    yr_obs = pd.to_datetime(ref_obs["date"]).dt.year
    naive_share_24 = float(sq_naive[yr_obs == 2024].sum() / sq_naive.sum() * 100.0)
    naive_share_24_25 = float(sq_naive[yr_obs.isin([2024, 2025])].sum() / sq_naive.sum() * 100.0)

    lines += [
        "## 6. Mục 5.5.2 — Độ nhạy DM, theo seed, MASE & tỷ trọng giai đoạn 2024–2025 (TH2 Dir1_Linear)",
        f"- **960 mốc MAE (p_Holm):** " + "; ".join(f"{r['model_a']} vs {r['model_b']}: DM={r['hln_stat']:+.3f}, p_raw={r['p_two_sided']:.6g}, p_Holm={r['p_holm']:.6g}" for _, r in dm_mae.iterrows()),
        f"- **{len(full_dates)} mốc đủ 4 tỉnh MSE (p_Holm):** " + "; ".join(f"{r['model_a']} vs {r['model_b']}: DM={r['hln_stat']:+.3f}, p_raw={r['p_two_sided']:.6g}, p_Holm={r['p_holm']:.6g}" for _, r in full_mse.iterrows()),
        f"- **{len(full_dates)} mốc đủ 4 tỉnh MAE (p_Holm):** " + "; ".join(f"{r['model_a']} vs {r['model_b']}: DM={r['hln_stat']:+.3f}, p_raw={r['p_two_sided']:.6g}, p_Holm={r['p_holm']:.6g}" for _, r in full_mae.iterrows()),
        f"- **DM từng seed DeepVARX vs VARX (MSE, 960 mốc):** " + "; ".join(f"seed {int(r['seed'])}: DM={r['hln_stat']:+.3f}, p_raw={r['p_two_sided']:.6g}, p_Holm={r['p_holm']:.6g}" for _, r in seed_dm_df.iterrows()),
        f"- **MASE (chuẩn hóa MAE Naive trên Train):** Naive = `{mase_vals['Naive']:.3f}`, VARX = `{mase_vals['VARX']:.3f}`, DeepVARX = `{mase_vals['DeepVARX']:.3f}`",
        f"- **Đóng góp 2024–2025 vào tổng chênh lệch MSE (VARX − DeepVARX):** `{share_24_25:.2f}%`",
        f"- **Tỷ trọng tổng sai số bình phương của Naive:** năm 2024 = `{naive_share_24:.2f}%`, 2024–2025 = `{naive_share_24_25:.2f}%`",
        "",
    ]

    # 7. Table 5.7 (Yearly)
    lines += [
        "## 7. Bảng 5.7 — Mức giảm RMSE so với Naive theo năm (TH2 Dir1_Linear)",
        "| Năm | Cặp hợp lệ | VARX (%) | DeepVARX (%) | VARX RMSE | DeepVARX RMSE |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    piv_yr_rmse = yc_d1.pivot(index="year", columns="model", values="obs_RMSE")
    piv_yr_skill = yc_d1.pivot(index="year", columns="model", values="Skill_RMSE_pct")
    piv_yr_n = yc_d1.pivot(index="year", columns="model", values="n_obs")
    for yr in sorted(piv_yr_rmse.index):
        lines.append(
            f"| {int(yr)} | {int(piv_yr_n.loc[yr,'VARX'])} | {piv_yr_skill.loc[yr,'VARX']:.2f} | {piv_yr_skill.loc[yr,'DeepVARX']:.2f} | {piv_yr_rmse.loc[yr,'VARX']:,.2f} | {piv_yr_rmse.loc[yr,'DeepVARX']:,.2f} |"
        )
    lines.append("")

    # 8. Table 5.8 & Coverage 2024
    lines += [
        "## 8. Bảng 5.8 — So sánh RMSE theo tỉnh (TH2 Dir1_Linear)",
        "| Tỉnh | Số mốc hợp lệ | VARX (VNĐ/kg) | DeepVARX (VNĐ/kg) | Chênh lệch (VNĐ/kg) |",
        "|---|---:|---:|---:|---:|",
    ]
    for pv in PROVINCES:
        gx = fc_d1["VARX"].loc[(fc_d1["VARX"]["province"] == pv) & fc_d1["VARX"]["is_observed"]]
        gd = fc_d1["DeepVARX"].loc[(fc_d1["DeepVARX"]["province"] == pv) & fc_d1["DeepVARX"]["is_observed"]]
        rx = float(np.sqrt(np.mean((gx["y_true"] - gx["y_pred"]) ** 2)))
        rd = float(np.sqrt(np.mean((gd["y_true"] - gd["y_pred"]) ** 2)))
        lines.append(f"| {pv} | {len(gx)} | {rx:,.2f} | {rd:,.2f} | {rx - rd:,.2f} |")
    lines.append("")

    # Coverage in 2024 & Dak Lak
    from modules.benchmark_reports import add_price_intervals
    add_price_intervals(fc_d1["DeepVARX"], th2_d1 / "DeepVARX" / "predictive_distribution.npz", PROVINCES)
    dvx_obs = fc_d1["DeepVARX"].loc[fc_d1["DeepVARX"]["is_observed"]].copy()
    dvx_obs["covered"] = (dvx_obs["y_true"] >= dvx_obs["pi90_lo"]) & (dvx_obs["y_true"] <= dvx_obs["pi90_hi"])
    dvx_obs["year"] = dvx_obs["date"].dt.year
    cov_2024_all = dvx_obs.loc[dvx_obs["year"] == 2024, "covered"]
    cov_dl_all = dvx_obs.loc[dvx_obs["province"] == "Đắk Lắk", "covered"]
    cov_dl_2024 = dvx_obs.loc[(dvx_obs["province"] == "Đắk Lắk") & (dvx_obs["year"] == 2024), "covered"]
    lines += [
        "### Độ bao phủ biên 90% chi tiết (DeepVARX TH2 Dir1_Linear)",
        f"- Toàn bộ Test (3.556 cặp): `{dvx_obs['covered'].mean()*100:.2f}%` ({int(dvx_obs['covered'].sum())}/{len(dvx_obs)})",
        f"- Năm 2024 (cả 4 tỉnh): `{cov_2024_all.mean()*100:.2f}%` ({int(cov_2024_all.sum())}/{len(cov_2024_all)})",
        f"- Đắk Lắk (toàn Test): `{cov_dl_all.mean()*100:.2f}%` ({int(cov_dl_all.sum())}/{len(cov_dl_all)})",
        f"- Đắk Lắk (năm 2024): `{cov_dl_2024.mean()*100:.2f}%` ({int(cov_dl_2024.sum())}/{len(cov_dl_2024)})",
        "",
    ]

    # 9. Table 5.9 (Ljung-Box lag 10 + Residual ACF)
    lines += [
        "## 9. Bảng 5.9 — Kiểm định Ljung-Box đến độ trễ 10 và hệ số tự tương quan phần dư ACF (TH2 Dir1_Linear)",
        "| Tỉnh | Số mốc | Mô hình | ACF(1) | ACF(2) | max \\|ACF(1..10)\\| | Q(10) | p-value |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]
    for pv in PROVINCES:
        for m in ("VAR", "VARX", "DeepVARX"):
            g = fc_d1[m].loc[(fc_d1[m]["province"] == pv) & fc_d1[m]["is_observed"]].sort_values("date")
            e = (g["y_true"] - g["y_pred"]).to_numpy()
            lb = ljung_box(e, [10])
            acf1, acf2, max_acf = _residual_acf(e, 10)
            q10 = float(lb["Q (Ljung-Box)"].iloc[0])
            pval = float(lb["p-value"].iloc[0])
            lines.append(
                f"| {pv} | {len(g)} | {m} | {acf1:+.4f} | {acf2:+.4f} | {max_acf:.4f} | {q10:.2f} | {pval:.4e} |"
            )
    lines.append("")

    # 9b. DM tests vs Naive
    lines += [
        "## 9b. Kiểm định Diebold-Mariano so với Naive (TH2 Dir1_Linear)",
        "| Mẫu | Hàm mất mát | Mô hình | DM-HLN | p gốc | p_Holm (6 mô hình) | Kết luận |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for sample_lbl, idx_slice in [("960 mốc", losses_mse.index), ("691 mốc đủ 4 tỉnh", full_dates)]:
        for loss_lbl, ldf in [("MSE", losses_mse), ("MAE", losses_mae)]:
            sub_rows = [
                dm_test_from_losses(ldf.loc[idx_slice, m].to_numpy(), ldf.loc[idx_slice, "Naive"].to_numpy(), m, "Naive", loss_lbl)
                for m in ORDER
            ]
            sub_df = pd.DataFrame(sub_rows)
            sub_df["p_holm"] = _holm_adjust(sub_df["p_two_sided"].tolist())
            for _, r in sub_df.iterrows():
                lines.append(
                    f"| {sample_lbl} | {loss_lbl} | {r['model_a']} vs Naive | {r['hln_stat']:+.3f} | {r['p_two_sided']:.4e} | {r['p_holm']:.4e} | {r['better']} |"
                )
    lines.append("")

    # 9c. London vs Dak Lak lag correlation diagnostics (Train vs Test regimes)
    raw_df = pd.read_csv(PROJECT_ROOT / "data" / "data_daily_clean_v3.csv").sort_values("date").reset_index(drop=True)
    r_dl = raw_df["price_dak_lak"] / raw_df["price_dak_lak"].shift(1) - 1.0
    obs_dl = (raw_df["is_imputed_dak_lak"] == 0) & (raw_df["is_imputed_dak_lak"].shift(1) == 0)
    lines += [
        "## 9c. Chẩn đoán chuyển pha tương quan London – Đắk Lắk (kiểm chứng rò rỉ & chênh Train/Test)",
        "| Giai đoạn | Số mốc quan sát | corr(r_t, london_t) | corr(r_t, london_{t-1}) | corr(r_t, london_{t-2}) | Độ lệch chuẩn r_t |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    regimes = [
        ("Train (<= 2022-09-06)", (raw_df["date"] <= "2022-09-06") & obs_dl),
        ("RO-CV (2018-11-07..2022-09-06)", (raw_df["date"] >= "2018-11-07") & (raw_df["date"] <= "2022-09-06") & obs_dl),
        ("Test (> 2022-09-06)", (raw_df["date"] > "2022-09-06") & obs_dl),
        ("Test 2022-2023", (raw_df["date"] > "2022-09-06") & (raw_df["date"] <= "2023-12-31") & obs_dl),
        ("Test 2024", (raw_df["date"] >= "2024-01-01") & (raw_df["date"] <= "2024-12-31") & obs_dl),
        ("Test 2025-2026", (raw_df["date"] >= "2025-01-01") & obs_dl),
    ]
    for r_lbl, m_reg in regimes:
        rt = r_dl[m_reg]
        c0 = rt.corr(raw_df["ret_london"][m_reg])
        c1 = rt.corr(raw_df["ret_london"].shift(1)[m_reg])
        c2 = rt.corr(raw_df["ret_london"].shift(2)[m_reg])
        lines.append(f"| {r_lbl} | {int(m_reg.sum())} | {c0:+.4f} | {c1:+.4f} | {c2:+.4f} | {rt.std():.5f} |")
    lines.append("")

    # 10. Appendix A.1 & A.2
    lines += [
        "## 10. Phụ lục A — Bảng A.1: RMSE theo tỉnh qua TH1–TH3 (Dir1_Linear)",
        "| Trường hợp | Mô hình | Đắk Lắk | Lâm Đồng | Gia Lai | Đắk Nông |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for th_lbl, sc_key in [("TH1", "shared"), ("TH2", "shared_tuned"), ("TH3", "per_model")]:
        fcs = _load_preds(BENCHMARKS_PQ_DIR / f"{sc_key}_Dir1_Linear")
        if th_lbl == "TH1":
            # Naive
            vals = []
            for pv in PROVINCES:
                g = fcs["VAR"].loc[(fcs["VAR"]["province"] == pv) & fcs["VAR"]["is_observed"]]
                vals.append(f"{np.sqrt(np.mean((g['y_true'] - g['y_prev'])**2)):,.2f}")
            lines.append(f"| TH1-TH3 | Naive | {' | '.join(vals)} |")
            for m in ("VAR", "VARX"):
                vals = []
                for pv in PROVINCES:
                    g = fcs[m].loc[(fcs[m]["province"] == pv) & fcs[m]["is_observed"]]
                    vals.append(f"{np.sqrt(np.mean((g['y_true'] - g['y_pred'])**2)):,.2f}")
                lines.append(f"| TH1-TH3 | {m} | {' | '.join(vals)} |")
        for m in ("LSTM", "DeepVAR", "DeepVARX", "DeepVARX_ImpNoise"):
            vals = []
            for pv in PROVINCES:
                g = fcs[m].loc[(fcs[m]["province"] == pv) & fcs[m]["is_observed"]]
                vals.append(f"{np.sqrt(np.mean((g['y_true'] - g['y_pred'])**2)):,.2f}")
            lines.append(f"| {th_lbl} | {m} | {' | '.join(vals)} |")
    lines.append("")

    # Table A.2
    m_seed = pd.read_csv(th2_d1 / "DeepVARX" / "metrics_by_seed.csv")
    lines += [
        "## 11. Phụ lục A — Bảng A.2: DeepVARX qua 5 seed (TH2 Dir1_Linear)",
        "| Seed | RMSE (VNĐ/kg) | MAE (VNĐ/kg) |",
        "|---:|---:|---:|",
    ]
    for _, r in m_seed.iterrows():
        lines.append(f"| {int(r['seed'])} | {r['RMSE']:,.2f} | {r['MAE']:,.2f} |")
    lines.append(
        f"| Trung bình ± độ lệch chuẩn mẫu | {m_seed['RMSE'].mean():,.2f} ± {m_seed['RMSE'].std(ddof=1):,.2f} | {m_seed['MAE'].mean():,.2f} ± {m_seed['MAE'].std(ddof=1):,.2f} |"
    )
    lines.append("")

    # 12. Appendix B.1
    lines += [
        "## 12. Phụ lục B — Bảng B.1: MAPE, R2_ret và DA (TH2 Dir1_Linear)",
        "| Mô hình | MAPE (%) | R2_ret | DA khi giá đổi (%) | DA ba lớp (%) |",
        "|---|---:|---:|---:|---:|",
    ]
    for m in ("Naive", "VAR", "VARX", "LSTM", "DeepVAR", "DeepVARX"):
        if m == "Naive":
            yp = ref_obs["y_prev"].to_numpy()
        else:
            yp = fc_d1[m].loc[fc_d1[m]["is_observed"], "y_pred"].to_numpy()
        yt = ref_obs["y_true"].to_numpy()
        ya = ref_obs["y_prev"].to_numpy()
        pm = compute_point_metrics_full(yt, yp, ya, np.ones(len(yt), dtype=bool))
        dy_t = yt - ya
        dy_p = yp - ya
        s_t = np.where(np.abs(dy_t) <= 1e-9, 0, np.sign(dy_t))
        s_p = np.where(np.abs(dy_p) <= 1e-9, 0, np.sign(dy_p))
        da3 = float(np.mean(s_t == s_p) * 100.0)
        da_chg = 0.0 if m == "Naive" else pm["obs_DA"]
        lines.append(f"| {m} | {pm['obs_MAPE']:.3f} | {pm['R2_ret']:.4f} | {da_chg:.2f} | {da3:.2f} |")
    lines.append("")

    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Exported verified Word tables to {out_md}")


if __name__ == "__main__":
    main()
