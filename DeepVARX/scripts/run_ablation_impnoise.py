"""Reproduce the 3-row DeepVARX ImpNoise ablation table."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from modules.common_metrics import (
    compute_point_metrics_full,
    evaluate_mixture_probabilistic,
)
from modules.models.deepvar_model import build_faithful_tensors, fit_eval_faithful_seed
from modules.models.deepvarx_model import DEEPVARX_CONFIG
from modules.project_paths import BENCHMARKS_DIR


DEFAULT_LOCKED_CONFIGS = BENCHMARKS_DIR / "archive" / "benchmark_v3_run2" / "locked_configs.json"
DEFAULT_OUTPUT = BENCHMARKS_DIR / "ablation_impnoise_3configs.csv"

ABLATION_SPECS = [
    ("DeepVARX cơ sở", False, False),
    ("DeepVARX + trọng số nhãn", True, False),
    ("DeepVARX_ImpNoise", True, True),
]


def load_base_config(locked_configs_path: Path | None) -> dict:
    """Load locked DeepVARX config from a benchmark run or fall back to default."""
    cfg = dict(DEEPVARX_CONFIG)
    if locked_configs_path is not None and locked_configs_path.exists():
        locked = json.loads(locked_configs_path.read_text(encoding="utf-8"))
        if "DeepVARX" in locked:
            cfg = dict(locked["DeepVARX"])
    cfg.setdefault("epochs", 10)
    cfg["constant_lr"] = True
    cfg["fixed_epochs"] = True
    return cfg


def main(
    output_path: Path,
    locked_configs_path: Path | None = DEFAULT_LOCKED_CONFIGS,
) -> None:
    torch.set_num_threads(1)
    cfg = load_base_config(locked_configs_path)

    data = pd.read_csv(cfg["dataset_path"]).sort_values(cfg["date_col"]).reset_index(drop=True)
    tensors = build_faithful_tensors(
        df_src=data,
        date_col=cfg["date_col"],
        endog_cols=cfg["endog_cols"],
        imp_cols=cfg["imputed_flag_cols"],
        train_end=cfg["train_end"],
        l_max=cfg["l_max"],
        full_fit=True,
        seq_len=cfg["seq_len"],
        exog_cols=cfg.get("exog_cols", []),
    )
    actual = tensors["test"]["target_level"]
    anchor = tensors["test"]["anchor_level"]
    mask = tensors["test"]["obs_mask"]
    full = mask.all(axis=1)

    rows = []
    for label, use_imp_mse, use_imp_noise_nll in ABLATION_SPECS:
        preds, covs = [], []
        for seed in cfg["seeds"]:
            res = fit_eval_faithful_seed(
                tensors,
                cfg,
                seed,
                use_imp_noise=use_imp_noise_nll,
                use_imp_mse=use_imp_mse,
            )
            preds.append(res["eval_pred"])
            covs.append(res["eval_cov"])

        ens_pred = np.mean(preds, axis=0)
        pm = compute_point_metrics_full(actual, ens_pred, anchor, mask)
        prob = evaluate_mixture_probabilistic(actual, preds, covs, mask, tau=1.0, n_samples=200)
        prob4 = evaluate_mixture_probabilistic(
            actual[full],
            [p[full] for p in preds],
            [c[full] for c in covs],
            mask[full],
            tau=1.0,
            n_samples=200,
        )
        rows.append(
            {
                "Cấu hình": label,
                "use_imp_mse": use_imp_mse,
                "use_imp_noise_nll": use_imp_noise_nll,
                "epochs": int(cfg["epochs"]),
                "RMSE": pm["obs_RMSE"],
                "MAE": pm["obs_MAE"],
                "R2_ret": pm["R2_ret"],
                "Skill_RMSE_pct": pm["Skill_RMSE_pct"],
                "DA_pct": pm["obs_DA"],
                "Joint_NLL_4D": prob4["joint_nll_full_days"],
                "Energy_Score_4D": prob4["energy_score"],
                "Coverage_90_pct": prob["coverage_90_pct"],
                "Marginal_NLL": prob["marginal_nll"],
                "Width_90_vnd": prob["width_90_vnd"],
                "Winkler_90_vnd": prob["winkler_90_vnd"],
            }
        )
        print(f"Finished ablation row: {label}", flush=True)

    out_df = pd.DataFrame(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    print(f"\nSaved ablation table to {output_path}")
    print(out_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )
    parser.add_argument(
        "--locked-configs",
        type=Path,
        default=DEFAULT_LOCKED_CONFIGS,
    )
    args = parser.parse_args()
    main(args.output, args.locked_configs)
