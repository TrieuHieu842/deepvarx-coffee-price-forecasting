"""Run the five-model + DeepVARX_ImpNoise retrospective v3 benchmark."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import shutil
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch

from modules.common_metrics import (
    compute_point_metrics_full,
    compute_yearly_breakdown,
    daily_point_losses,
    dm_test_from_losses,
    evaluate_mixture_probabilistic,
)
from modules.dl_config import ACTIVE as DEFAULT_DL_SCENARIO, get_all_dl_configs
from modules.models.deepvar_model import build_faithful_tensors, fit_eval_faithful_seed
from modules.models.lstm_model import build_lstm_train_test_tensors, fit_eval_lstm_seed
from modules.models.var_model import VAR_CONFIG, run_var_pipeline, select_var_order_rocv
from modules.models.varx_model import VARX_CONFIG, run_varx_pipeline, select_varx_order_rocv
from modules.project_paths import BENCHMARKS_DIR


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def tensors_for(data, cfg):
    kwargs = dict(df_src=data, date_col=cfg["date_col"], endog_cols=cfg["endog_cols"],
                  imp_cols=cfg["imputed_flag_cols"], train_end=cfg["train_end"],
                  l_max=cfg["l_max"], full_fit=True)
    if cfg["model_name"] == "LSTM":
        return build_lstm_train_test_tensors(**kwargs, window=cfg["seq_len"])
    return build_faithful_tensors(**kwargs, seq_len=cfg["seq_len"],
                                  exog_cols=cfg.get("exog_cols", []))


def test_arrays(tensors, model):
    if model == "LSTM":
        return tuple(tensors[k] for k in ("eval_dates", "eval_level", "eval_anchor", "eval_obs_mask"))
    return tuple(tensors["test"][k] for k in ("target_dates", "target_level", "anchor_level", "obs_mask"))


def fit(tensors, cfg, seed, checkpoint=None):
    if cfg["model_name"] == "LSTM":
        return fit_eval_lstm_seed(tensors, cfg, seed, ckpt_path=checkpoint)
    return fit_eval_faithful_seed(
        tensors, cfg, seed, ckpt_path=checkpoint,
        use_imp_noise=bool(cfg.get("use_imp_noise", False)),
    )


def main(out: Path, overwrite: bool = False, scenario: Optional[str] = None):
    sc = scenario or DEFAULT_DL_SCENARIO
    neural = get_all_dl_configs(sc)
    if sc in {"shared_tuned", "per_model"} and any(
        not cfg.get("fixed_epochs") for cfg in neural
    ):
        raise ValueError(f"Run tuning for {sc} with all deep models before benchmarking.")
    if out.exists():
        if not overwrite:
            raise FileExistsError(f"Output directory exists: {out}. Pass --overwrite to replace.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)

    source = Path(VAR_CONFIG["dataset_path"])
    data = pd.read_csv(source).sort_values("date").reset_index(drop=True)
    assert data.date.is_unique and data.date.notna().all()
    cutoff = VAR_CONFIG["train_end"]
    train = data[data.date <= cutoff].copy()
    epochs = [1, 3, 5, 10, 20]
    tuning_seed = 42
    n_folds, block = VAR_CONFIG["rocv_n_folds"], VAR_CONFIG["rocv_val_days"]
    folds = [(len(train) - j * block, len(train) - (j - 1) * block)
             for j in range(n_folds, 0, -1)]

    for cfg in [VARX_CONFIG, *neural]:
        for key in ("train_end", "date_col", "endog_cols", "imputed_flag_cols", "l_max", "province_labels"):
            assert cfg[key] == VAR_CONFIG[key], (cfg["model_name"], key)
        assert Path(cfg["dataset_path"]).resolve() == source.resolve()

    save_json(out / "data_contract.json", {
        "dataset": str(source), "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "dates": [data.date.iloc[0], data.date.iloc[-1]], "rows": len(data),
        "cutoff": cutoff, "target_cols": VAR_CONFIG["endog_cols"],
        "flag_cols": VAR_CONFIG["imputed_flag_cols"], "exog_cols": VARX_CONFIG["exog_cols"],
        "target": "P[t] / P[t-1] - 1 on successive dataset rows",
        "inputs": "last observed domestic price carried forward; returns and price anchor from causal series",
        "mask": "both price endpoints observed; same mask in fit and score, including RO-CV",
        "exogenous_timing": "past rows only; intraday publication times unverified; unresolved London returns neutral",
        "historical_test": "Previously inspected. Results are descriptive.",
        "folds": [{"fit_end": train.date.iloc[a-1], "validation_start": train.date.iloc[a],
                   "validation_end": train.date.iloc[b-1]} for a, b in folds],
        "neural_selection_seed": tuning_seed, "epoch_candidates": epochs,
        "neural_distribution": "Raw equal-weight seed mixture, without variance calibration",
    })

    p, orders = select_var_order_rocv(train, VAR_CONFIG)
    p_x, q_x, orders_x = select_varx_order_rocv(train, VARX_CONFIG)
    orders.to_csv(out / "order_selection_VAR.csv", index=False)
    orders_x.to_csv(out / "order_selection_VARX.csv", index=False)
    chosen = {"VAR": {**VAR_CONFIG, "p": p}, "VARX": {**VARX_CONFIG, "p": p_x, "q": q_x}}

    # Fold data end at the validation block. The loader's test fields therefore
    # contain only that fold's validation dates, never the historical Test.
    for base in neural:
        name = base["model_name"]
        if base.get("fixed_epochs") and base.get("epochs") is not None:
            chosen[name] = {**base, "epochs": int(base["epochs"]), "constant_lr": True, "fixed_epochs": True}
            continue
        records = []
        for fold, (a, b) in enumerate(folds, 1):
            fold_cfg = {**base, "train_end": train.date.iloc[a-1], "constant_lr": True,
                        "early_stop_patience": None, "epochs": max(epochs)}
            ts = tensors_for(train.iloc[:b], fold_cfg)
            if name == "LSTM":
                for val, ev in [("X_val", "X_test"), ("val_level", "eval_level"),
                                ("val_anchor", "eval_anchor"), ("val_obs_mask", "eval_obs_mask")]:
                    ts[val] = ts[ev]
            else:
                ts["val"] = ts["test"]
            history = fit(ts, fold_cfg, tuning_seed)["history_df"]
            for row in history.loc[history.epoch.isin(epochs)].itertuples():
                records.append({"fold": fold, "epoch": row.epoch, "validation_rmse": row.val_obs_RMSE})
            print(f"{name}: validation fold {fold}/{n_folds}", flush=True)
        scores = pd.DataFrame(records)
        scores.to_csv(out / f"epoch_selection_{name}.csv", index=False)
        best = scores.groupby("epoch").validation_rmse.mean().idxmin()
        chosen[name] = {**base, "epochs": int(best), "constant_lr": True, "fixed_epochs": True}

    for name, cfg in chosen.items():
        cfg["output_dir"] = str(out / name)
        if name in ("VAR", "VARX"):
            cfg["auto_select_order"] = False
        else:
            cfg["checkpoint_dir"] = str(out / name / "checkpoints")
    save_json(out / "locked_configs.json", chosen)

    rows = []
    reference = None
    columns = ["date", "province", "y_true", "y_prev", "is_observed"]
    pred_matrices = {}
    prob_store = {}
    yearly_inputs = []
    ref_dates = ref_actual = ref_anchor = ref_mask = None

    def record(name, frame, pred_mat, dates_arr, actual_arr, anchor_arr, mask_arr):
        nonlocal reference, ref_dates, ref_actual, ref_anchor, ref_mask
        frame = frame.sort_values(["date", "province"]).reset_index(drop=True)
        if reference is None:
            reference = frame[columns]
            ref_dates, ref_actual, ref_anchor, ref_mask = dates_arr, actual_arr, anchor_arr, mask_arr
        else:
            pd.testing.assert_frame_equal(reference, frame[columns], check_exact=False)
        pm = compute_point_metrics_full(actual_arr, pred_mat, anchor_arr, mask_arr)
        pred_matrices[name] = pred_mat
        rows.append(dict(
            model=name,
            n_obs=pm["n_obs"],
            RMSE=pm["obs_RMSE"],
            MAE=pm["obs_MAE"],
            R2_ret=pm["R2_ret"],
            Skill_RMSE_pct=pm["Skill_RMSE_pct"],
            DA_pct=pm["obs_DA"],
        ))
        return frame

    for name, run in [("VAR", run_var_pipeline), ("VARX", run_varx_pipeline)]:
        cfg = chosen[name]
        run(cfg)
        frame = pd.read_csv(Path(cfg["output_dir"]) / f"predictions_{name}.csv", dtype={"date": str})
        piv_true = frame.pivot(index="date", columns="province", values="y_true")[cfg["province_labels"]]
        piv_prev = frame.pivot(index="date", columns="province", values="y_prev")[cfg["province_labels"]]
        piv_mask = frame.pivot(index="date", columns="province", values="is_observed")[cfg["province_labels"]]
        piv_pred = frame.pivot(index="date", columns="province", values="y_pred")[cfg["province_labels"]]
        dates_arr = pd.to_datetime(piv_true.index).to_numpy()
        actual_arr = piv_true.to_numpy(dtype=np.float64)
        anchor_arr = piv_prev.to_numpy(dtype=np.float64)
        mask_arr = piv_mask.to_numpy(dtype=bool)
        pred_arr = piv_pred.to_numpy(dtype=np.float64)
        record(name, frame, pred_arr, dates_arr, actual_arr, anchor_arr, mask_arr)
        yearly_inputs.append((name, pred_arr, None, None))

    from modules.models.deepvar_model import evaluate_faithful_split
    from modules.models.lstm_model import _build_model_from_cfg, _predict_prices

    ckpt_checks = {}
    for base in neural:
        name = base["model_name"]
        cfg = chosen[name]
        folder = Path(cfg["output_dir"])
        folder.mkdir()
        ts = tensors_for(data, cfg)
        dates, actual, anchor, mask = test_arrays(ts, name)
        preds, covs, seeds = [], [], []
        frames = []
        max_reload_diff = 0.0
        for seed in cfg["seeds"]:
            ckpt_p = Path(cfg["checkpoint_dir"]) / f"seed_{seed}.pt"
            r = fit(ts, cfg, seed, ckpt_p)
            pred = r["eval_pred"]
            preds.append(pred)
            if name != "LSTM":
                covs.append(r["eval_cov"])
            # Verify checkpoint reload produces identical Test predictions
            state_dict = torch.load(ckpt_p, map_location="cpu", weights_only=False)["state_dict"]
            if name == "LSTM":
                net_re = _build_model_from_cfg(ts, cfg)
                net_re.load_state_dict(state_dict)
                pred_re = _predict_prices(net_re, ts["X_test"], ts["eval_anchor"], ts["target_scaler"])
            else:
                from modules.models.deepvar_model import GaussianVecLSTM
                net_re = GaussianVecLSTM(
                    input_size=int(ts["input_size"]),
                    target_dim=int(ts["target_dim"]),
                    hidden=int(cfg["hidden"]),
                    layers=int(cfg["layers"]),
                    rank=int(cfg["rank"]),
                    dropout=float(cfg["dropout"]),
                    sigma_init=float(cfg.get("sigma_init", 1.0)),
                    sigma_minimum=float(cfg.get("sigma_minimum", 1e-3)),
                )
                net_re.load_state_dict(state_dict)
                pred_re = evaluate_faithful_split(net_re, ts["test"], ts["ret_mean"], ts["ret_std"])["pred"]
            max_reload_diff = max(max_reload_diff, float(np.max(np.abs(pred - pred_re))))
            m = compute_point_metrics_full(actual, pred, anchor, mask)
            seeds.append({"seed": seed, "epochs": cfg["epochs"], "RMSE": m["obs_RMSE"], "MAE": m["obs_MAE"]})
            print(f"{name}: finished seed {seed}", flush=True)
        ckpt_checks[name] = max_reload_diff
        assert max_reload_diff < 1e-5, f"Checkpoint reload mismatch for {name}: {max_reload_diff}"

        def frame_for(pred_mat):
            return pd.concat([pd.DataFrame(dict(
                date=pd.to_datetime(dates).strftime("%Y-%m-%d"), province=pv,
                y_true=actual[:, k], y_prev=anchor[:, k], is_observed=mask[:, k], y_pred=pred_mat[:, k]))
                for k, pv in enumerate(cfg["province_labels"])], ignore_index=True)

        for seed, pred in zip(cfg["seeds"], preds):
            frames.append(frame_for(pred).assign(seed=seed))
        pd.concat(frames, ignore_index=True).to_csv(folder / "predictions_by_seed.csv", index=False)
        pd.DataFrame(seeds).to_csv(folder / "metrics_by_seed.csv", index=False)
        ens_pred = np.mean(preds, axis=0)
        frame = record(name, frame_for(ens_pred), ens_pred, dates, actual, anchor, mask)
        frame.to_csv(folder / "predictions.csv", index=False)
        if covs:
            full = mask.all(axis=1)
            prob = evaluate_mixture_probabilistic(actual, preds, covs, mask, tau=1.0, n_samples=200)
            prob4 = evaluate_mixture_probabilistic(actual[full], [p[full] for p in preds],
                    [c[full] for c in covs], mask[full], tau=1.0, n_samples=200)
            rows[-1].update(Joint_NLL_4D=prob4["joint_nll_full_days"],
                            Energy_Score_4D=prob4["energy_score"], Coverage_90_pct=prob["coverage_90_pct"])
            prob_store[name] = prob
            np.savez_compressed(folder / "predictive_distribution.npz",
                                dates=np.asarray(dates, dtype="datetime64[D]"), seeds=cfg["seeds"],
                                means=np.asarray(preds), covariances=np.asarray(covs))
        yearly_inputs.append((name, ens_pred, preds if covs else None, covs if covs else None))
        save_json(folder / "metrics.json", rows[-1])

    assert len(rows) == 6
    bench_df = pd.DataFrame(rows)
    bench_df.to_csv(out / "benchmark.csv", index=False)

    # Diebold-Mariano (HAC + HLN) tests on aligned observed Test days
    dm_rows = []
    for focus in ("DeepVARX_ImpNoise", "DeepVARX"):
        for opp in ("VARX", "DeepVAR", "LSTM", "VAR", "DeepVARX"):
            if focus == opp:
                continue
            for lk in ("mse", "mae"):
                dm_rows.append(dm_test_from_losses(
                    daily_point_losses(ref_actual, pred_matrices[focus], ref_mask, lk),
                    daily_point_losses(ref_actual, pred_matrices[opp], ref_mask, lk),
                    focus, opp, lk.upper(),
                ))
            if opp in prob_store:
                dm_rows.append(dm_test_from_losses(
                    prob_store[focus]["daily_joint_nll"],
                    prob_store[opp]["daily_joint_nll"],
                    focus, opp, "Joint_NLL",
                ))
                dm_rows.append(dm_test_from_losses(
                    prob_store[focus]["daily_energy_score"],
                    prob_store[opp]["daily_energy_score"],
                    focus, opp, "Energy_Score",
                ))
    pd.DataFrame(dm_rows).to_csv(out / "dm_tests.csv", index=False)

    # Yearly breakdown (Naive + all 6 models)
    yr_frames = [compute_yearly_breakdown(ref_dates, ref_actual, ref_anchor, ref_anchor, ref_mask).assign(model="Naive")]
    for name, pred_arr, m_list, c_list in yearly_inputs:
        ydf = compute_yearly_breakdown(ref_dates, ref_actual, pred_arr, ref_anchor, ref_mask,
                                       means_list=m_list, covs_list=c_list, tau=1.0)
        ydf.insert(0, "model", name)
        yr_frames.append(ydf)
    pd.concat(yr_frames, ignore_index=True).to_csv(out / "yearly_comparison.csv", index=False)

    run_id = f"run_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%SZ')}"
    save_json(out / "run_manifest.json", {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(out.resolve()),
        "dl_scenario": sc,
        "dataset": str(source.resolve()),
        "dataset_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "selected_orders": {"VAR": {"p": int(p)}, "VARX": {"p": int(p_x), "q": int(q_x)}},
        "selected_epochs": {
            m_name: int(chosen[m_name]["epochs"])
            for m_name in ("LSTM", "DeepVAR", "DeepVARX", "DeepVARX_ImpNoise")
        },
        "checkpoint_reload_max_abs_diff": ckpt_checks,
        "locked_configs": chosen,
    })

    print(f"\n=== BENCHMARK SUMMARY ({run_id}) ===")
    print(bench_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BENCHMARKS_DIR / "benchmark_v3_final")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--scenario", type=str, default=None,
                        help="DL scenario name from modules/dl_config.py")
    args = parser.parse_args()
    main(args.output, overwrite=args.overwrite, scenario=args.scenario)
