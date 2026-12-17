# -*- coding: utf-8 -*-
"""Run TH1 (shared), TH2 (shared_tuned), and TH3 (per_model) using locked (p, q) lag orders.

Exports both summary CSVs in `out_dir` and complete per-bundle benchmark directories
under `out_dir / "runs" / f"{sc_name}_{dir_name}"` compatible with Streamlit Pages 5-7.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import shutil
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
    compute_yearly_breakdown,
    daily_point_losses,
    dm_test_from_losses,
    evaluate_mixture_probabilistic,
)
from modules.dl_config import DL_MODELS, get_dl_config
from modules.model_specs import ORDER
from modules.models.deepvar_model import fit_eval_faithful_seed
from modules.models.lstm_model import fit_eval_lstm_seed
from modules.models.var_model import VAR_CONFIG, run_var_pipeline
from modules.models.varx_model import VARX_CONFIG, run_varx_pipeline
from scripts.run_dl_lag_comparison import build_tensors_for_cfg

DEFAULT_OUT_DIR = PROJECT_ROOT / "experiments" / "th123_pq_benchmark"
SCENARIOS = [
    ("TH1_shared", "shared"),
    ("TH2_shared_tuned", "shared_tuned"),
    ("TH3_per_model", "per_model"),
]
DIRECTIONS = {
    "Dir1_Linear": {
        "VAR": (2, None),
        "VARX": (4, 1),
        "LSTM": (2, None),
        "DeepVAR": (2, None),
        "DeepVARX": (4, 1),
        "DeepVARX_ImpNoise": (4, 1),
    },
    "Dir2_Nonlinear": {
        "VAR": (5, None),
        "VARX": (3, 1),
        "LSTM": (5, None),
        "DeepVAR": (5, None),
        "DeepVARX": (3, 1),
        "DeepVARX_ImpNoise": (3, 1),
    },
}


def _save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _pivot_pred_csv(
    csv_path: Path, prov_order: List[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    df = pd.read_csv(csv_path)
    piv_true = df.pivot(index="date", columns="province", values="y_true")[prov_order]
    piv_pred = df.pivot(index="date", columns="province", values="y_pred")[prov_order]
    piv_prev = df.pivot(index="date", columns="province", values="y_prev")[prov_order]
    piv_mask = df.pivot(index="date", columns="province", values="is_observed")[prov_order]
    dates_arr = pd.to_datetime(piv_true.index).to_numpy()
    return (
        dates_arr,
        piv_true.to_numpy(dtype=np.float64),
        piv_pred.to_numpy(dtype=np.float64),
        piv_prev.to_numpy(dtype=np.float64),
        piv_mask.to_numpy(dtype=bool),
    )


def _frame_from_matrices(
    dates: np.ndarray,
    actual: np.ndarray,
    anchor: np.ndarray,
    mask: np.ndarray,
    pred_mat: np.ndarray,
    province_labels: List[str],
) -> pd.DataFrame:
    date_strs = pd.to_datetime(dates).strftime("%Y-%m-%d")
    frame = pd.concat(
        [
            pd.DataFrame(
                {
                    "date": date_strs,
                    "province": pv,
                    "y_true": actual[:, k],
                    "y_prev": anchor[:, k],
                    "is_observed": mask[:, k],
                    "y_pred": pred_mat[:, k],
                }
            )
            for k, pv in enumerate(province_labels)
        ],
        ignore_index=True,
    )
    return frame.sort_values(["date", "province"], ignore_index=True)


def _eval_dl_task(
    args_tuple: Tuple[pd.DataFrame, str, str, str, str, int, Optional[int], str]
) -> Dict[str, Any]:
    data, th_label, sc_name, dir_name, model_name, p_val, q_val, bundle_dir_str = args_tuple
    torch.set_num_threads(1)

    bundle_dir = Path(bundle_dir_str)
    model_dir = bundle_dir / model_name
    model_dir.mkdir(parents=True, exist_ok=True)

    base_cfg = get_dl_config(model_name, sc_name)
    seq_len = int(p_val) if q_val is None else max(int(p_val), int(q_val))
    run_cfg = {
        **base_cfg,
        "l_max": 20,
        "p": int(p_val),
        "q": 0 if q_val is None else int(q_val),
        "seq_len": seq_len,
        "lag_direction": dir_name,
        "dl_scenario": sc_name,
        "constant_lr": True,
        "fixed_epochs": True,
        "early_stop_patience": None,
        "save_best_checkpoint": False,
        "output_dir": str(model_dir),
    }
    ts = build_tensors_for_cfg(data, run_cfg, p_endog=p_val, q_exog=q_val)

    if model_name == "LSTM":
        dates = ts["eval_dates"]
        actual = ts["eval_level"]
        anchor = ts["eval_anchor"]
        mask = ts["eval_obs_mask"]
    else:
        dates = ts["test"]["target_dates"]
        actual = ts["test"]["target_level"]
        anchor = ts["test"]["anchor_level"]
        mask = ts["test"]["obs_mask"]

    preds, covs, seed_rows, seed_frames = [], [], [], []
    prov_labels = list(run_cfg["province_labels"])
    for seed in run_cfg["seeds"]:
        if model_name == "LSTM":
            r = fit_eval_lstm_seed(ts, run_cfg, int(seed), ckpt_path=None)
        else:
            r = fit_eval_faithful_seed(
                ts,
                run_cfg,
                int(seed),
                ckpt_path=None,
                use_imp_noise=bool(run_cfg.get("use_imp_noise", False)),
            )
            covs.append(r["eval_cov"])
        pred = r["eval_pred"]
        preds.append(pred)
        m_seed = compute_point_metrics_full(actual, pred, anchor, mask)
        seed_rows.append(
            {
                "seed": int(seed),
                "epochs": int(run_cfg["epochs"]),
                "RMSE": float(m_seed["obs_RMSE"]),
                "MAE": float(m_seed["obs_MAE"]),
            }
        )
        seed_frames.append(
            _frame_from_matrices(dates, actual, anchor, mask, pred, prov_labels).assign(seed=int(seed))
        )

    pd.DataFrame(seed_rows).to_csv(model_dir / "metrics_by_seed.csv", index=False)
    pd.concat(seed_frames, ignore_index=True).to_csv(model_dir / "predictions_by_seed.csv", index=False)

    ens_pred = np.mean(preds, axis=0)
    _frame_from_matrices(dates, actual, anchor, mask, ens_pred, prov_labels).to_csv(
        model_dir / "predictions.csv", index=False
    )

    pm = compute_point_metrics_full(actual, ens_pred, anchor, mask)
    d_mse = daily_point_losses(actual, ens_pred, mask, "mse")

    joint_nll_4d = np.nan
    energy_score_4d = np.nan
    marginal_nll = np.nan
    coverage_90 = np.nan
    if covs:
        np.savez_compressed(
            model_dir / "predictive_distribution.npz",
            dates=np.asarray(dates, dtype="datetime64[D]"),
            seeds=np.asarray(run_cfg["seeds"], dtype=np.int64),
            means=np.asarray(preds, dtype=np.float64),
            covariances=np.asarray(covs, dtype=np.float64),
        )
        full = mask.all(axis=1)
        prob_all = evaluate_mixture_probabilistic(actual, preds, covs, mask, tau=1.0, n_samples=200)
        prob_4d = evaluate_mixture_probabilistic(
            actual[full],
            [p[full] for p in preds],
            [c[full] for c in covs],
            mask[full],
            tau=1.0,
            n_samples=200,
        )
        joint_nll_4d = float(prob_4d["joint_nll_full_days"])
        energy_score_4d = float(prob_4d["energy_score"])
        marginal_nll = float(prob_all["marginal_nll"])
        coverage_90 = float(prob_all["coverage_90_pct"])

    bench_row = {
        "model": model_name,
        "n_obs": int(pm["n_obs"]),
        "RMSE": float(pm["obs_RMSE"]),
        "MAE": float(pm["obs_MAE"]),
        "R2_ret": float(pm["R2_ret"]),
        "Skill_RMSE_pct": float(pm["Skill_RMSE_pct"]),
        "DA_pct": float(pm["obs_DA"]),
        "Joint_NLL_4D": joint_nll_4d,
        "Energy_Score_4D": energy_score_4d,
        "Coverage_90_pct": coverage_90,
    }
    _save_json(model_dir / "metrics.json", bench_row)

    summary_row: Dict[str, Any] = {
        "scenario": th_label,
        "scenario_key": sc_name,
        "direction": dir_name,
        "model": model_name,
        "p": int(p_val),
        "q": "-" if q_val is None else int(q_val),
        "hidden": int(run_cfg["hidden"]),
        "layers": int(run_cfg["layers"]),
        "epochs": int(run_cfg["epochs"]),
        "n_obs": int(pm["n_obs"]),
        "RMSE": float(pm["obs_RMSE"]),
        "MAE": float(pm["obs_MAE"]),
        "R2_ret": float(pm["R2_ret"]),
        "Skill_RMSE_pct": float(pm["Skill_RMSE_pct"]),
        "DA_pct": float(pm["obs_DA"]),
        "EnergyScore_4D": energy_score_4d,
        "MarginalNLL": marginal_nll,
        "JointNLL_4D": joint_nll_4d,
        "Coverage90_pct": coverage_90,
    }
    return {
        "summary_row": summary_row,
        "bench_row": bench_row,
        "run_cfg": run_cfg,
        "daily_mse": d_mse,
    }


def _eval_linear_models(out_dir: Path) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    artifacts: Dict[Tuple[str, str], Dict[str, Any]] = {}
    prov_order = list(VAR_CONFIG["province_labels"])

    for dir_name, dir_map in DIRECTIONS.items():
        p_var, _ = dir_map["VAR"]
        tmp_var = out_dir / f"tmp_var_p{p_var}"
        cfg_var = {
            **VAR_CONFIG,
            "l_max": 20,
            "auto_select_order": False,
            "p": int(p_var),
            "output_dir": str(tmp_var),
        }
        run_var_pipeline(cfg_var, progress_cb=None)
        dates, actual, pred, anchor, mask = _pivot_pred_csv(tmp_var / "predictions_VAR.csv", prov_order)

        if dir_name == "Dir1_Linear":
            pm_naive = compute_point_metrics_full(actual, anchor, anchor, mask)
            rows.append(
                {
                    "scenario": "Linear_Baseline",
                    "scenario_key": "baseline",
                    "direction": "Both",
                    "model": "Naive",
                    "p": "-",
                    "q": "-",
                    "hidden": "-",
                    "layers": "-",
                    "epochs": "-",
                    "n_obs": int(pm_naive["n_obs"]),
                    "RMSE": float(pm_naive["obs_RMSE"]),
                    "MAE": float(pm_naive["obs_MAE"]),
                    "R2_ret": 0.0,
                    "Skill_RMSE_pct": 0.0,
                    "DA_pct": np.nan,
                    "EnergyScore_4D": np.nan,
                    "MarginalNLL": np.nan,
                    "JointNLL_4D": np.nan,
                    "Coverage90_pct": np.nan,
                }
            )

        pm_var = compute_point_metrics_full(actual, pred, anchor, mask)
        var_bench = {
            "model": "VAR",
            "n_obs": int(pm_var["n_obs"]),
            "RMSE": float(pm_var["obs_RMSE"]),
            "MAE": float(pm_var["obs_MAE"]),
            "R2_ret": float(pm_var["R2_ret"]),
            "Skill_RMSE_pct": float(pm_var["Skill_RMSE_pct"]),
            "DA_pct": float(pm_var["obs_DA"]),
            "Joint_NLL_4D": np.nan,
            "Energy_Score_4D": np.nan,
            "Coverage_90_pct": np.nan,
        }
        artifacts[(dir_name, "VAR")] = {
            "src_dir": tmp_var,
            "cfg": cfg_var,
            "bench_row": var_bench,
            "dates": dates,
            "actual": actual,
            "anchor": anchor,
            "mask": mask,
            "pred": pred,
            "daily_mse": daily_point_losses(actual, pred, mask, "mse"),
        }
        rows.append(
            {
                "scenario": "Linear_Baseline",
                "scenario_key": "baseline",
                "direction": dir_name,
                "model": "VAR",
                "p": int(p_var),
                "q": "-",
                "hidden": "-",
                "layers": "-",
                "epochs": "-",
                "n_obs": int(pm_var["n_obs"]),
                "RMSE": float(pm_var["obs_RMSE"]),
                "MAE": float(pm_var["obs_MAE"]),
                "R2_ret": float(pm_var["R2_ret"]),
                "Skill_RMSE_pct": float(pm_var["Skill_RMSE_pct"]),
                "DA_pct": float(pm_var["obs_DA"]),
                "EnergyScore_4D": np.nan,
                "MarginalNLL": np.nan,
                "JointNLL_4D": np.nan,
                "Coverage90_pct": np.nan,
            }
        )

        p_varx, q_varx = dir_map["VARX"]
        assert q_varx is not None
        tmp_varx = out_dir / f"tmp_varx_{p_varx}_{q_varx}"
        cfg_varx = {
            **VARX_CONFIG,
            "l_max": 20,
            "auto_select_order": False,
            "p": int(p_varx),
            "q": int(q_varx),
            "output_dir": str(tmp_varx),
        }
        run_varx_pipeline(cfg_varx, progress_cb=None)
        dates_x, actual_x, pred_x, anchor_x, mask_x = _pivot_pred_csv(tmp_varx / "predictions_VARX.csv", prov_order)
        pm_varx = compute_point_metrics_full(actual_x, pred_x, anchor_x, mask_x)
        varx_bench = {
            "model": "VARX",
            "n_obs": int(pm_varx["n_obs"]),
            "RMSE": float(pm_varx["obs_RMSE"]),
            "MAE": float(pm_varx["obs_MAE"]),
            "R2_ret": float(pm_varx["R2_ret"]),
            "Skill_RMSE_pct": float(pm_varx["Skill_RMSE_pct"]),
            "DA_pct": float(pm_varx["obs_DA"]),
            "Joint_NLL_4D": np.nan,
            "Energy_Score_4D": np.nan,
            "Coverage_90_pct": np.nan,
        }
        artifacts[(dir_name, "VARX")] = {
            "src_dir": tmp_varx,
            "cfg": cfg_varx,
            "bench_row": varx_bench,
            "dates": dates_x,
            "actual": actual_x,
            "anchor": anchor_x,
            "mask": mask_x,
            "pred": pred_x,
            "daily_mse": daily_point_losses(actual_x, pred_x, mask_x, "mse"),
        }
        rows.append(
            {
                "scenario": "Linear_Baseline",
                "scenario_key": "baseline",
                "direction": dir_name,
                "model": "VARX",
                "p": int(p_varx),
                "q": int(q_varx),
                "hidden": "-",
                "layers": "-",
                "epochs": "-",
                "n_obs": int(pm_varx["n_obs"]),
                "RMSE": float(pm_varx["obs_RMSE"]),
                "MAE": float(pm_varx["obs_MAE"]),
                "R2_ret": float(pm_varx["R2_ret"]),
                "Skill_RMSE_pct": float(pm_varx["Skill_RMSE_pct"]),
                "DA_pct": float(pm_varx["obs_DA"]),
                "EnergyScore_4D": np.nan,
                "MarginalNLL": np.nan,
                "JointNLL_4D": np.nan,
                "Coverage90_pct": np.nan,
            }
        )

    return pd.DataFrame(rows), artifacts


def _build_data_contract(
    source: Path, data: pd.DataFrame, dir_name: str
) -> Dict[str, Any]:
    cutoff = VAR_CONFIG["train_end"]
    train = data[data.date <= cutoff].reset_index(drop=True)
    n_folds, block = VAR_CONFIG["rocv_n_folds"], VAR_CONFIG["rocv_val_days"]
    folds = [(len(train) - j * block, len(train) - (j - 1) * block) for j in range(n_folds, 0, -1)]
    return {
        "dataset": str(source.resolve()),
        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "dates": [str(data.date.iloc[0]), str(data.date.iloc[-1])],
        "rows": int(len(data)),
        "cutoff": cutoff,
        "target_cols": VAR_CONFIG["endog_cols"],
        "flag_cols": VAR_CONFIG["imputed_flag_cols"],
        "exog_cols": VARX_CONFIG["exog_cols"],
        "lag_direction": dir_name,
        "lag_orders": {
            m: {"p": int(pq[0]), "q": 0 if pq[1] is None else int(pq[1])}
            for m, pq in DIRECTIONS[dir_name].items()
        },
        "target": "P[t] / P[t-1] - 1 on successive dataset rows",
        "inputs": "last observed domestic price carried forward; returns and price anchor from causal series",
        "mask": "both price endpoints observed; same mask in fit and score, including RO-CV",
        "exogenous_timing": "past rows only; intraday publication times unverified; unresolved London returns neutral",
        "historical_test": "Previously inspected. Results are descriptive.",
        "folds": [
            {
                "fit_end": str(train.date.iloc[a - 1]),
                "validation_start": str(train.date.iloc[a]),
                "validation_end": str(train.date.iloc[b - 1]),
            }
            for a, b in folds
        ],
        "neural_selection_seed": 42,
        "epoch_candidates": [1, 3, 5, 10, 20],
        "neural_distribution": "Raw equal-weight seed mixture, without variance calibration",
    }


def _finalize_bundle(
    bundle_dir: Path,
    sc_name: str,
    dir_name: str,
    run_id: str,
    created_at_utc: str,
    source: Path,
    data: pd.DataFrame,
    lin_artifacts: Dict[Tuple[str, str], Dict[str, Any]],
    dl_results: Dict[str, Dict[str, Any]],
) -> None:
    prov_order = list(VAR_CONFIG["province_labels"])
    chosen: Dict[str, Any] = {}
    bench_by_model: Dict[str, Dict[str, Any]] = {}
    pred_matrices: Dict[str, np.ndarray] = {}
    prob_store: Dict[str, Dict[str, Any]] = {}
    yearly_inputs: List[Tuple[str, np.ndarray, Optional[List[np.ndarray]], Optional[List[np.ndarray]]]] = []

    ref_dates = lin_artifacts[(dir_name, "VAR")]["dates"]
    ref_actual = lin_artifacts[(dir_name, "VAR")]["actual"]
    ref_anchor = lin_artifacts[(dir_name, "VAR")]["anchor"]
    ref_mask = lin_artifacts[(dir_name, "VAR")]["mask"]

    for lin_name in ("VAR", "VARX"):
        art = lin_artifacts[(dir_name, lin_name)]
        dst_dir = bundle_dir / lin_name
        if dst_dir.exists():
            shutil.rmtree(dst_dir)
        shutil.copytree(art["src_dir"], dst_dir)
        cfg_copy = {
            **art["cfg"],
            "output_dir": str(dst_dir),
            "lag_direction": dir_name,
            "dl_scenario": sc_name,
        }
        chosen[lin_name] = cfg_copy
        bench_by_model[lin_name] = art["bench_row"]
        pred_matrices[lin_name] = art["pred"]
        yearly_inputs.append((lin_name, art["pred"], None, None))

    for model_name in DL_MODELS:
        res = dl_results[model_name]
        chosen[model_name] = res["run_cfg"]
        bench_by_model[model_name] = res["bench_row"]

        model_dir = bundle_dir / model_name
        dates_m, actual_m, pred_m, anchor_m, mask_m = _pivot_pred_csv(model_dir / "predictions.csv", prov_order)
        assert np.array_equal(pd.to_datetime(dates_m), pd.to_datetime(ref_dates))
        assert np.allclose(actual_m, ref_actual)
        assert np.allclose(anchor_m, ref_anchor)
        assert np.array_equal(mask_m, ref_mask)
        pred_matrices[model_name] = pred_m

        npz_path = model_dir / "predictive_distribution.npz"
        if npz_path.exists():
            with np.load(npz_path) as dist:
                means_list = [dist["means"][i] for i in range(dist["means"].shape[0])]
                covs_list = [dist["covariances"][i] for i in range(dist["covariances"].shape[0])]
            prob_store[model_name] = evaluate_mixture_probabilistic(
                ref_actual, means_list, covs_list, ref_mask, tau=1.0, n_samples=200
            )
            yearly_inputs.append((model_name, pred_m, means_list, covs_list))
        else:
            yearly_inputs.append((model_name, pred_m, None, None))

    _save_json(bundle_dir / "locked_configs.json", chosen)
    _save_json(bundle_dir / "data_contract.json", _build_data_contract(source, data, dir_name))

    bench_df = pd.DataFrame([bench_by_model[m] for m in ORDER])
    bench_df.to_csv(bundle_dir / "benchmark.csv", index=False)

    # Full DM test matrix matching run_benchmark_v3.py
    dm_rows = []
    for focus in ("DeepVARX_ImpNoise", "DeepVARX"):
        for opp in ("VARX", "DeepVAR", "LSTM", "VAR", "DeepVARX"):
            if focus == opp:
                continue
            for lk in ("mse", "mae"):
                dm_rows.append(
                    dm_test_from_losses(
                        daily_point_losses(ref_actual, pred_matrices[focus], ref_mask, lk),
                        daily_point_losses(ref_actual, pred_matrices[opp], ref_mask, lk),
                        focus,
                        opp,
                        lk.upper(),
                    )
                )
            if opp in prob_store:
                dm_rows.append(
                    dm_test_from_losses(
                        prob_store[focus]["daily_joint_nll"],
                        prob_store[opp]["daily_joint_nll"],
                        focus,
                        opp,
                        "Joint_NLL",
                    )
                )
                dm_rows.append(
                    dm_test_from_losses(
                        prob_store[focus]["daily_energy_score"],
                        prob_store[opp]["daily_energy_score"],
                        focus,
                        opp,
                        "Energy_Score",
                    )
                )
    pd.DataFrame(dm_rows).to_csv(bundle_dir / "dm_tests.csv", index=False)

    # Yearly breakdown (Naive + all 6 models)
    yr_frames = [
        compute_yearly_breakdown(ref_dates, ref_actual, ref_anchor, ref_anchor, ref_mask).assign(model="Naive")
    ]
    for m_name, pred_arr, m_list, c_list in yearly_inputs:
        ydf = compute_yearly_breakdown(
            ref_dates,
            ref_actual,
            pred_arr,
            ref_anchor,
            ref_mask,
            means_list=m_list,
            covs_list=c_list,
            tau=1.0,
        )
        ydf.insert(0, "model", m_name)
        yr_frames.append(ydf)
    pd.concat(yr_frames, ignore_index=True).to_csv(bundle_dir / "yearly_comparison.csv", index=False)

    p_var, _ = DIRECTIONS[dir_name]["VAR"]
    p_varx, q_varx = DIRECTIONS[dir_name]["VARX"]
    _save_json(
        bundle_dir / "run_manifest.json",
        {
            "run_id": run_id,
            "created_at_utc": created_at_utc,
            "output_dir": str(bundle_dir.resolve()),
            "dl_scenario": sc_name,
            "lag_direction": dir_name,
            "dataset": str(source.resolve()),
            "dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            "selected_orders": {
                "VAR": {"p": int(p_var)},
                "VARX": {"p": int(p_varx), "q": int(q_varx or 0)},
                "DL": {
                    m: {
                        "p": int(DIRECTIONS[dir_name][m][0]),
                        "q": 0 if DIRECTIONS[dir_name][m][1] is None else int(DIRECTIONS[dir_name][m][1]),
                        "seq_len": int(chosen[m]["seq_len"]),
                    }
                    for m in DL_MODELS
                },
            },
            "selected_epochs": {m: int(chosen[m]["epochs"]) for m in DL_MODELS},
            "locked_configs": chosen,
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TH1, TH2, TH3 benchmarks with locked (p, q) lag orders")
    parser.add_argument("--out-dir", type=str, default=str(DEFAULT_OUT_DIR))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs_dir = out_dir / "runs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)

    sample_cfg = get_dl_config("DeepVARX", "shared_tuned")
    source = Path(sample_cfg["dataset_path"])
    data = pd.read_csv(source).sort_values("date").reset_index(drop=True)

    print("=== 1. Evaluating Naive, VAR, VARX for Dir1 & Dir2 ===", flush=True)
    lin_df, lin_artifacts = _eval_linear_models(out_dir)
    lin_df.to_csv(out_dir / "th123_linear_pq_summary.csv", index=False)

    tasks = []
    bundle_dirs: Dict[Tuple[str, str], Path] = {}
    for th_label, sc_name in SCENARIOS:
        for dir_name, m_map in DIRECTIONS.items():
            bdir = runs_dir / f"{sc_name}_{dir_name}"
            bdir.mkdir(parents=True, exist_ok=True)
            bundle_dirs[(sc_name, dir_name)] = bdir
            for model_name in DL_MODELS:
                p_val, q_val = m_map[model_name]
                tasks.append((data, th_label, sc_name, dir_name, model_name, p_val, q_val, str(bdir)))

    print(f"=== 2. Evaluating {len(tasks)} DL configs (3 scenarios x 2 directions x 4 models x 5 seeds) ===", flush=True)
    dl_rows: List[Dict[str, Any]] = []
    dl_losses: Dict[Tuple[str, str, str], np.ndarray] = {}
    bundle_dl_results: Dict[Tuple[str, str], Dict[str, Dict[str, Any]]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(_eval_dl_task, t) for t in tasks]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            srow = r["summary_row"]
            dl_losses[(srow["scenario"], srow["direction"], srow["model"])] = r["daily_mse"]
            dl_rows.append(srow)
            bundle_dl_results.setdefault((srow["scenario_key"], srow["direction"]), {})[srow["model"]] = r
            if i % 4 == 0 or i == len(futs):
                print(f"  [TH123-PQ] completed {i}/{len(futs)}", flush=True)

    dl_df = pd.DataFrame(dl_rows).sort_values(["scenario", "direction", "model"]).reset_index(drop=True)
    dl_df.to_csv(out_dir / "th123_dl_pq_summary.csv", index=False)

    combined = pd.concat([lin_df, dl_df], ignore_index=True)
    combined.to_csv(out_dir / "th123_combined_summary.csv", index=False)

    now_utc = datetime.now(timezone.utc)
    run_id = f"run_{now_utc.strftime('%Y%m%d_%H%M%SZ')}_pq"
    created_at_utc = now_utc.isoformat()

    print("=== 3. Exporting complete per-bundle benchmark directories ===", flush=True)
    for _, sc_name in SCENARIOS:
        for dir_name in DIRECTIONS:
            bdir = bundle_dirs[(sc_name, dir_name)]
            _finalize_bundle(
                bundle_dir=bdir,
                sc_name=sc_name,
                dir_name=dir_name,
                run_id=run_id,
                created_at_utc=created_at_utc,
                source=source,
                data=data,
                lin_artifacts=lin_artifacts,
                dl_results=bundle_dl_results[(sc_name, dir_name)],
            )
            print(f"  [Bundle] {bdir.name} ready", flush=True)

    # Summary DM tests across scenarios & directions (including DeepVAR vs DeepVARX)
    dm_rows: List[Dict[str, Any]] = []
    for th_label, _ in SCENARIOS:
        for dir_name in DIRECTIONS:
            dvx_l = dl_losses[(th_label, dir_name, "DeepVARX")]
            vx_l = lin_artifacts[(dir_name, "VARX")]["daily_mse"]
            res1 = dm_test_from_losses(vx_l, dvx_l, "VARX", "DeepVARX", "MSE")
            dm_rows.append({"scenario": th_label, "direction": dir_name, **res1})

            dv_l = dl_losses[(th_label, dir_name, "DeepVAR")]
            res_dv = dm_test_from_losses(dv_l, dvx_l, "DeepVAR", "DeepVARX", "MSE")
            dm_rows.append({"scenario": th_label, "direction": dir_name, **res_dv})

            imp_l = dl_losses[(th_label, dir_name, "DeepVARX_ImpNoise")]
            res2 = dm_test_from_losses(dvx_l, imp_l, "DeepVARX", "DeepVARX_ImpNoise", "MSE")
            dm_rows.append({"scenario": th_label, "direction": dir_name, **res2})
        for model_name in DL_MODELS:
            l1 = dl_losses[(th_label, "Dir1_Linear", model_name)]
            l2 = dl_losses[(th_label, "Dir2_Nonlinear", model_name)]
            res3 = dm_test_from_losses(l1, l2, f"{model_name}_Dir1", f"{model_name}_Dir2", "MSE")
            dm_rows.append({"scenario": th_label, "direction": "Dir1_vs_Dir2", **res3})

    dm_df = pd.DataFrame(dm_rows)
    dm_df.to_csv(out_dir / "th123_dm_tests.csv", index=False)

    print(f"\n=== TH123 Combined Summary ({run_id}) ===")
    print(combined[["scenario", "direction", "model", "p", "q", "RMSE", "MAE", "EnergyScore_4D", "JointNLL_4D"]].to_string(index=False))


if __name__ == "__main__":
    main()
