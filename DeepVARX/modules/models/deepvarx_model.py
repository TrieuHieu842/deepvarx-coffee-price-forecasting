# -*- coding: utf-8 -*-
"""Standalone DeepVARX (GaussianVecLSTM + Faithful + 6 Exogenous, with optional ImpNoise) and CLI."""
from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import sys
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from modules.dl_config import get_dl_config
from modules.models.deepvar_model import evaluate_faithful_checkpoints, run_faithful_pipeline

DEEPVARX_CONFIG: Dict[str, Any] = get_dl_config("DeepVARX")


def run_deepvarx_pipeline(
    config_override: Optional[Dict[str, Any]] = None,
    use_imp_noise: bool = False,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEEPVARX_CONFIG)
    if config_override:
        cfg.update(config_override)
    return run_faithful_pipeline(cfg=cfg, use_imp_noise=use_imp_noise, progress_cb=progress_cb)


def evaluate_checkpoints(
    config_override: Optional[Dict[str, Any]] = None,
    progress_cb: Optional[Callable[[str], None]] = print,
) -> Dict[str, Any]:
    cfg = copy.deepcopy(DEEPVARX_CONFIG)
    if config_override:
        cfg.update(config_override)
    return evaluate_faithful_checkpoints(cfg=cfg, progress_cb=progress_cb)


def main() -> None:
    parser = argparse.ArgumentParser(description="Standalone DeepVARX (GaussianVecLSTM + Faithful) Runner")
    parser.add_argument("--data", type=str, default=None, help="Path to data_daily_clean_v3.csv")
    parser.add_argument("--epochs", type=int, default=None, help="Max training epochs (default: 100)")
    parser.add_argument("--seq-len", type=int, default=None, help="Lookback window L (default: 20)")
    parser.add_argument("--hidden", type=int, default=None, help="LSTM hidden size H (default: 32)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Random seeds (default: 42 102 202 302 402)")
    parser.add_argument("--imp-noise", action="store_true", help="Retain interpolated targets with sigma_imp^2")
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
        res = run_deepvarx_pipeline(config_override=override, use_imp_noise=bool(args.imp_noise))

    m = res["metrics"]
    p = res["prob_metrics"]
    em = res["ensemble_metrics"]
    print("\n=== DeepVARX Summary ===")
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
