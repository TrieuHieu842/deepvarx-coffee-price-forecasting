"""
QUẢN LÝ LƯU TRỮ VÀ KHÔI PHỤC KẾT QUẢ HUẤN LUYỆN MÔ HÌNH (MODEL RESULT MANAGER)
Lưu và nạp kết quả dự báo, metrics, lịch sử, chẩn đoán OLS và kiểm định DM trong data/results/
phục vụ Trang 5, Trang 6 và Trang 7.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from modules.common_metrics import (
    daily_point_losses,
    dm_test_from_losses,
    evaluate_mixture_probabilistic,
)
from modules.model_specs import ORDER

logger = logging.getLogger("ResultManager")

RESULTS_DIR = Path("data/results")
PROVS_DEFAULT = ["Đắk Lắk", "Lâm Đồng", "Gia Lai", "Đắk Nông"]


def ensure_results_dir() -> Path:
    """Đảm bảo thư mục data/results tồn tại."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    return RESULTS_DIR


def _save_predictive_distribution(name: str, payload: dict | None) -> None:
    if not payload:
        return
    dist_dir = RESULTS_DIR / name
    dist_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dist_dir / "predictive_distribution.npz",
        dates=payload["dates"],
        seeds=payload["seeds"],
        means=payload["means"],
        covariances=payload["covariances"],
    )


def _load_pivoted_predictions(name: str) -> dict | None:
    p_path = RESULTS_DIR / f"predictions_{name}.csv"
    if not p_path.exists():
        return None
    df = pd.read_csv(p_path, dtype={"date": str})
    if not {"date", "province", "y_true", "y_pred", "is_observed"}.issubset(df.columns):
        return None
    provs = [pv for pv in PROVS_DEFAULT if pv in df["province"].unique()] or sorted(df["province"].unique())
    piv_true = df.pivot(index="date", columns="province", values="y_true")[provs]
    piv_mask = df.pivot(index="date", columns="province", values="is_observed")[provs]
    piv_pred = df.pivot(index="date", columns="province", values="y_pred")[provs]
    return {
        "dates": list(piv_true.index),
        "provs": provs,
        "true": piv_true,
        "mask": piv_mask,
        "pred": piv_pred,
    }


def _refresh_dm_tests_if_ready(updated_model: str | None = None) -> None:
    """Cập nhật data/results/dm_tests.csv an toàn theo giao (date, province) giữa từng cặp mô hình."""
    loaded_preds: dict[str, dict] = {}
    for name in ORDER:
        p = _load_pivoted_predictions(name)
        if p is not None:
            loaded_preds[name] = p

    if len(loaded_preds) < 2:
        return

    dm_path = RESULTS_DIR / "dm_tests.csv"
    skip_prob = updated_model in ("VAR", "VARX", "LSTM") and dm_path.exists()
    existing_prob_rows: list[dict] = []
    prob_store: dict[str, dict] = {}

    if skip_prob:
        try:
            old_df = pd.read_csv(dm_path)
            prob_only = old_df[old_df["loss"].isin(["Joint_NLL", "Energy_Score"])]
            for r in prob_only.to_dict(orient="records"):
                if r.get("model_a") in loaded_preds and r.get("model_b") in loaded_preds:
                    existing_prob_rows.append(r)
        except Exception:
            skip_prob = False

    if not skip_prob:
        for name in ("DeepVAR", "DeepVARX", "DeepVARX_ImpNoise"):
            if name not in loaded_preds:
                continue
            npz_path = RESULTS_DIR / name / "predictive_distribution.npz"
            if not npz_path.exists():
                continue
            z = np.load(npz_path)
            p_info = loaded_preds[name]
            actual = p_info["true"].to_numpy(dtype=np.float64)
            mask = p_info["mask"].to_numpy(dtype=bool)
            if z["means"].shape[1:] != actual.shape:
                continue
            means = [z["means"][i] for i in range(len(z["means"]))]
            covs = [z["covariances"][i] for i in range(len(z["covariances"]))]
            prob_store[name] = evaluate_mixture_probabilistic(actual, means, covs, mask, tau=1.0, n_samples=200)

    dm_rows: list[dict] = []
    for focus in ("DeepVARX_ImpNoise", "DeepVARX"):
        if focus not in loaded_preds:
            continue
        fa = loaded_preds[focus]
        for opp in ("VARX", "DeepVAR", "LSTM", "VAR", "DeepVARX"):
            if focus == opp or opp not in loaded_preds:
                continue
            fb = loaded_preds[opp]
            common_dates = sorted(set(fa["dates"]) & set(fb["dates"]))
            common_provs = [pv for pv in fa["provs"] if pv in fb["provs"]]
            if len(common_dates) < 10 or not common_provs:
                continue

            act_a = fa["true"].loc[common_dates, common_provs].to_numpy(dtype=np.float64)
            msk_a = fa["mask"].loc[common_dates, common_provs].to_numpy(dtype=bool)
            msk_b = fb["mask"].loc[common_dates, common_provs].to_numpy(dtype=bool)
            msk = msk_a & msk_b
            pred_a = fa["pred"].loc[common_dates, common_provs].to_numpy(dtype=np.float64)
            pred_b = fb["pred"].loc[common_dates, common_provs].to_numpy(dtype=np.float64)
            if not np.any(msk):
                continue

            for lk in ("mse", "mae"):
                dm_rows.append(
                    dm_test_from_losses(
                        daily_point_losses(act_a, pred_a, msk, lk),
                        daily_point_losses(act_a, pred_b, msk, lk),
                        focus,
                        opp,
                        lk.upper(),
                    )
                )
            if (
                not skip_prob
                and focus in prob_store
                and opp in prob_store
                and fa["provs"] == fb["provs"]
                and fa["dates"] == fb["dates"]
            ):
                if len(prob_store[focus]["daily_joint_nll"]) == len(prob_store[opp]["daily_joint_nll"]):
                    dm_rows.append(
                        dm_test_from_losses(
                            prob_store[focus]["daily_joint_nll"],
                            prob_store[opp]["daily_joint_nll"],
                            focus,
                            opp,
                            "Joint_NLL",
                        )
                    )
                if len(prob_store[focus]["daily_energy_score"]) == len(prob_store[opp]["daily_energy_score"]):
                    dm_rows.append(
                        dm_test_from_losses(
                            prob_store[focus]["daily_energy_score"],
                            prob_store[opp]["daily_energy_score"],
                            focus,
                            opp,
                            "Energy_Score",
                        )
                    )

    if skip_prob and existing_prob_rows:
        dm_rows.extend(existing_prob_rows)

    if dm_rows:
        pd.DataFrame(dm_rows).to_csv(dm_path, index=False, encoding="utf-8")


def save_model_run(
    name: str,
    out: dict,
    alloc_info: dict | None = None,
    meta: dict | None = None,
    refresh_dm: bool = True,
) -> dict[str, str]:
    """Lưu toàn bộ kết quả của một mô hình vào data/results/."""
    ensure_results_dir()
    saved_files: dict[str, str] = {}

    pred = out.get("pred")
    by_prov = out.get("by_prov")
    avg_metrics = out.get("metrics")
    scope = alloc_info.get("scope", "wide") if alloc_info else out.get("scope", "wide")
    seconds = out.get("seconds", 0.0)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    if isinstance(pred, pd.DataFrame) and not pred.empty:
        pred_df = pred.copy()
        if "y_true" in pred_df.columns and "y_pred" in pred_df.columns:
            pred_df["error"] = pred_df["y_true"] - pred_df["y_pred"]
            pred_df["abs_error"] = pred_df["error"].abs()
            pred_df["sq_error"] = pred_df["error"] ** 2
        pred_path = RESULTS_DIR / f"predictions_{name}.csv"
        pred_df.to_csv(pred_path, index=False, encoding="utf-8")
        saved_files["predictions"] = str(pred_path)

    if isinstance(by_prov, pd.DataFrame) and not by_prov.empty:
        by_prov_path = RESULTS_DIR / f"by_province_{name}.csv"
        by_prov.to_csv(by_prov_path, index=False, encoding="utf-8")
        saved_files["by_province"] = str(by_prov_path)

    meta_info = {
        "model": name,
        "scope": scope,
        "mode": out.get("mode", "canonical"),
        "config_id": out.get("config_id", ""),
        "representation": out.get("representation", "simple_return"),
        "metrics": avg_metrics or {},
        "naive_metrics": out.get("naive_metrics") or {},
        "seed_summary": out.get("seed_summary") or {},
        "ensemble_metrics": out.get("ensemble_metrics") or {},
        "yearly_metrics": out.get("yearly_metrics") or [],
        "prob_metrics": out.get("prob_metrics") or {},
        "ols_diagnostics": out.get("ols_diagnostics") or {},
        "seconds": float(seconds),
        "trained_at": now_str,
    }
    meta_json_path = RESULTS_DIR / f"metrics_{name}.json"
    with open(meta_json_path, "w", encoding="utf-8") as f:
        json.dump(meta_info, f, ensure_ascii=False, indent=2)
    saved_files["metrics_json"] = str(meta_json_path)

    history = out.get("history")
    if isinstance(history, pd.DataFrame) and not history.empty:
        hist_path = RESULTS_DIR / f"history_{name}.csv"
        history.to_csv(hist_path, index=False, encoding="utf-8")
        saved_files["history"] = str(hist_path)

    order_sel_df = out.get("order_selection_df")
    if isinstance(order_sel_df, pd.DataFrame) and not order_sel_df.empty:
        ord_path = RESULTS_DIR / f"order_selection_{name}.csv"
        order_sel_df.to_csv(ord_path, index=False, encoding="utf-8")
        saved_files["order_selection"] = str(ord_path)

    yearly_metrics = out.get("yearly_metrics")
    if yearly_metrics:
        yr_new = pd.DataFrame(yearly_metrics)
        yr_new["model"] = name
        yr_path = RESULTS_DIR / "yearly_comparison.csv"
        if yr_path.exists():
            try:
                yr_old = pd.read_csv(yr_path)
                yr_old = yr_old[yr_old["model"] != name]
                yr_df = pd.concat([yr_old, yr_new], ignore_index=True)
            except Exception:
                yr_df = yr_new
        else:
            yr_df = yr_new
        yr_order_map = {m: i for i, m in enumerate(["Naive"] + list(ORDER))}
        yr_df["_mord"] = yr_df["model"].map(lambda x: yr_order_map.get(x, 99))
        yr_df = yr_df.sort_values(["_mord", "year"]).drop(columns=["_mord"]).reset_index(drop=True)
        yr_df.to_csv(yr_path, index=False, encoding="utf-8")
        saved_files["yearly_comparison"] = str(yr_path)

    _save_predictive_distribution(name, out.get("predictive_distribution"))

    summary_path = RESULTS_DIR / "models_summary.csv"
    if summary_path.exists():
        try:
            sum_df = pd.read_csv(summary_path)
        except Exception:
            sum_df = pd.DataFrame()
    else:
        sum_df = pd.DataFrame()

    new_row = {
        "Mô hình": name,
        "Phạm vi": scope,
        "RMSE": avg_metrics.get("RMSE", np.nan) if avg_metrics else np.nan,
        "MAE": avg_metrics.get("MAE", np.nan) if avg_metrics else np.nan,
        "MAPE (%)": avg_metrics.get("MAPE (%)", np.nan) if avg_metrics else np.nan,
        "sMAPE (%)": avg_metrics.get("sMAPE (%)", np.nan) if avg_metrics else np.nan,
        "R²": avg_metrics.get("R²", np.nan) if avg_metrics else np.nan,
        "Đúng hướng (%)": avg_metrics.get("Đúng hướng (%)", np.nan) if avg_metrics else np.nan,
        "Thời gian (s)": round(float(seconds), 2),
        "Ngày huấn luyện": now_str,
    }

    if not sum_df.empty and "Mô hình" in sum_df.columns:
        sum_df = sum_df[sum_df["Mô hình"] != name]
        sum_df = pd.concat([sum_df, pd.DataFrame([new_row])], ignore_index=True)
    else:
        sum_df = pd.DataFrame([new_row])

    order_map = {m: i for i, m in enumerate(ORDER)}
    sum_df["_sort"] = sum_df["Mô hình"].map(lambda x: order_map.get(x, 99))
    sum_df = sum_df.sort_values("_sort").drop(columns=["_sort"]).reset_index(drop=True)
    sum_df.to_csv(summary_path, index=False, encoding="utf-8")
    saved_files["models_summary"] = str(summary_path)

    all_pred_path = RESULTS_DIR / "all_predictions.csv"
    if isinstance(pred, pd.DataFrame) and not pred.empty:
        p_sub = pred.copy()
        p_sub["model"] = name
        if all_pred_path.exists():
            try:
                all_df = pd.read_csv(all_pred_path)
                all_df = all_df[all_df["model"] != name]
                all_df = pd.concat([all_df, p_sub], ignore_index=True)
            except Exception:
                all_df = p_sub
        else:
            all_df = p_sub
        all_df.to_csv(all_pred_path, index=False, encoding="utf-8")
        saved_files["all_predictions"] = str(all_pred_path)

    if refresh_dm:
        _refresh_dm_tests_if_ready(updated_model=name)

    logger.info("Đã lưu kết quả mô hình %s vào %s", name, RESULTS_DIR)
    return saved_files


def load_all_saved_results() -> dict[str, dict]:
    """Tải toàn bộ kết quả mô hình đã lưu trong data/results/."""
    ensure_results_dir()
    results: dict[str, dict] = {}

    for name in ORDER:
        pred_path = RESULTS_DIR / f"predictions_{name}.csv"
        prov_path = RESULTS_DIR / f"by_province_{name}.csv"
        json_path = RESULTS_DIR / f"metrics_{name}.json"

        if pred_path.exists() and prov_path.exists():
            try:
                pred = pd.read_csv(pred_path)
                pred["date"] = pd.to_datetime(pred["date"])
                by_prov = pd.read_csv(prov_path)

                meta_dict: dict = {}
                if json_path.exists():
                    with open(json_path, "r", encoding="utf-8") as f:
                        meta_dict = json.load(f)

                history = None
                hist_path = RESULTS_DIR / f"history_{name}.csv"
                if hist_path.exists():
                    try:
                        history = pd.read_csv(hist_path)
                    except Exception:
                        history = None

                results[name] = {
                    "pred": pred,
                    "by_prov": by_prov,
                    "metrics": meta_dict.get("metrics") or {
                        k: float(by_prov[k].mean())
                        for k in ["RMSE", "MAE", "MAPE (%)", "sMAPE (%)", "R²", "Đúng hướng (%)"]
                        if k in by_prov.columns
                    },
                    "naive_metrics": meta_dict.get("naive_metrics") or {},
                    "seed_summary": meta_dict.get("seed_summary") or {},
                    "ensemble_metrics": meta_dict.get("ensemble_metrics") or {},
                    "yearly_metrics": meta_dict.get("yearly_metrics") or [],
                    "prob_metrics": meta_dict.get("prob_metrics") or {},
                    "ols_diagnostics": meta_dict.get("ols_diagnostics") or {},
                    "config_id": meta_dict.get("config_id", ""),
                    "mode": meta_dict.get("mode", "canonical"),
                    "representation": meta_dict.get("representation", "simple_return"),
                    "scope": meta_dict.get("scope", "wide"),
                    "seconds": meta_dict.get("seconds", 0.0),
                    "log": f"[saved-disk] Đã nạp kết quả lưu trên đĩa ({meta_dict.get('trained_at', 'trước đó')}).",
                    "history": history,
                }
            except Exception as e:
                logger.warning("Lỗi nạp mô hình %s từ data/results/: %s", name, e)

    return results


def init_results_storage_if_empty() -> None:
    """Đảm bảo thư mục data/results tồn tại."""
    ensure_results_dir()
