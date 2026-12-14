# -*- coding: utf-8 -*-
"""Central hyperparameter configuration for deep learning models."""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Doi 1 dong nay de chon kich ban mac dinh:
# "default" | "shared" | "shared_tuned" | "per_model"
ACTIVE = "default"

DL_MODELS: List[str] = ["LSTM", "DeepVAR", "DeepVARX", "DeepVARX_ImpNoise"]

EXOG_COLS: List[str] = [
    "ret_london",
    "ret_arabica",
    "ret_brent",
    "ret_dxy",
    "ret_usd_vnd",
    "sin_day_of_year",
]

COMMON: Dict[str, Any] = {
    "dataset_path": str(PROJECT_ROOT / "data" / "data_daily_clean_v3.csv"),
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
    "province_labels": [
        "Đắk Lắk",
        "Lâm Đồng",
        "Gia Lai",
        "Đắk Nông",
    ],
    "representation": "simple_return",
    "seeds": [42, 102, 202, 302, 402],
}

# Luoi Grid Search cho kich ban shared_tuned (1 bo sieu tham so chung cho 4 mo hinh).
# Cac tham so khac (seq_len, batch, layers, weight_decay, rank, clip) giu nhu cau hinh default.
SHARED_GRID: Dict[str, List[Any]] = {
    "hidden": [32, 64, 128],
    "dropout": [0.1, 0.3],
    "lr": [1e-3, 5e-4],
}
GRID_MAX_EPOCHS = 100
GRID_PATIENCE = 10

# Khong gian tim kiem Random Search cho kich ban per_model
SEARCH_SPACE: Dict[str, List[Any]] = {
    "seq_len": [5, 10, 15, 20],
    "hidden": [16, 32, 64],
    "layers": [1, 2],
    "dropout": [0.0, 0.1, 0.2],
    "lr": [3e-4, 1e-3, 3e-3],
    "weight_decay": [0.0, 1e-4, 1e-3],
    "batch": [16, 32, 64],
    "rank": [1, 2, 4],
    "epochs": [1, 3, 5, 10, 20, 30],
}

_MODEL_DEFAULTS: Dict[str, Dict[str, Any]] = {
    "LSTM": {
        "model_name": "LSTM",
        "config_id": "L20_H16_CausalMasked",
        "checkpoint_dir": str(PROJECT_ROOT / "checkpoints" / "LSTM"),
        "output_dir": str(PROJECT_ROOT / "outputs" / "LSTM"),
        "include_exog": False,
        "use_imp_noise": False,
        "seq_len": 20,
        "hidden": 16,
        "layers": 1,
        "dropout": 0.0,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "grad_clip": 1.0,
        "batch": 32,
        "epochs": 100,
        "lr_patience": 7,
        "early_stop_patience": 15,
        "save_checkpoint": True,
    },
    "DeepVAR": {
        "model_name": "DeepVAR",
        "config_id": "GaussianVecLSTM_Faithful_L20_H32",
        "checkpoint_dir": str(PROJECT_ROOT / "checkpoints" / "DeepVAR"),
        "output_dir": str(PROJECT_ROOT / "outputs" / "DeepVAR"),
        "exog_cols": [],
        "include_exog": False,
        "use_imp_noise": False,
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
    },
    "DeepVARX": {
        "model_name": "DeepVARX",
        "config_id": "GaussianVecLSTM_Faithful_L20_H32",
        "checkpoint_dir": str(PROJECT_ROOT / "checkpoints" / "DeepVARX"),
        "output_dir": str(PROJECT_ROOT / "outputs" / "DeepVARX"),
        "exog_cols": EXOG_COLS,
        "include_exog": True,
        "use_imp_noise": False,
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
    },
    "DeepVARX_ImpNoise": {
        "model_name": "DeepVARX_ImpNoise",
        "config_id": "GaussianVecLSTM_Faithful_ImpNoise_L20_H32",
        "checkpoint_dir": str(PROJECT_ROOT / "checkpoints" / "DeepVARX_ImpNoise"),
        "output_dir": str(PROJECT_ROOT / "outputs" / "DeepVARX_ImpNoise"),
        "exog_cols": EXOG_COLS,
        "include_exog": True,
        "use_imp_noise": True,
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
    },
}

# Cac kich ban cau hinh (co the ghi de truc tiep hoac nap tu tuning_runs/<ten>/locked_configs.json)
SCENARIOS: Dict[str, Dict[str, Any]] = {
    "default": {},
    "shared": {
        "seq_len": 20,
        "hidden": 16,
        "layers": 1,
        "dropout": 0.1,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "batch": 32,
        "rank": 2,
        "epochs": 11,
        "constant_lr": True,
        "fixed_epochs": True,
    },
    "shared_tuned": {},
    "per_model": {},
}

_LOCKED_HP_KEYS = (
    "config_id",
    "seq_len",
    "hidden",
    "layers",
    "dropout",
    "lr",
    "weight_decay",
    "batch",
    "rank",
    "epochs",
    "constant_lr",
    "fixed_epochs",
)


def _apply_override(cfg: Dict[str, Any], override: Dict[str, Any], is_lstm: bool) -> None:
    for k, v in override.items():
        if is_lstm and k == "rank":
            continue
        cfg[k] = copy.deepcopy(v)


def get_dl_config(model_name: str, scenario: Optional[str] = None) -> Dict[str, Any]:
    """Return a fresh hyperparameter dict for `model_name` under `scenario`."""
    if model_name not in _MODEL_DEFAULTS:
        raise ValueError(f"Unknown model {model_name!r}. Expected one of {DL_MODELS}.")

    sc = ACTIVE if scenario is None else scenario
    if sc not in SCENARIOS:
        raise ValueError(f"Unknown scenario {sc!r}. Expected one of {list(SCENARIOS)}.")

    cfg = copy.deepcopy(COMMON)
    cfg.update(copy.deepcopy(_MODEL_DEFAULTS[model_name]))
    is_lstm = model_name == "LSTM"

    sc_cfg = SCENARIOS[sc]
    if model_name in sc_cfg and isinstance(sc_cfg[model_name], dict):
        _apply_override(cfg, sc_cfg[model_name], is_lstm=is_lstm)
    elif sc_cfg:
        flat = {k: v for k, v in sc_cfg.items() if k not in DL_MODELS}
        _apply_override(cfg, flat, is_lstm=is_lstm)

    if sc == "shared":
        cfg["config_id"] = f"{model_name}_SharedCompact_L20_H16_E11"

    if sc in {"shared_tuned", "per_model"}:
        locked_path = PROJECT_ROOT / "tuning_runs" / sc / "locked_configs.json"
        if locked_path.exists():
            locked_all = json.loads(locked_path.read_text(encoding="utf-8"))
            if model_name in locked_all:
                hp_only = {k: locked_all[model_name][k] for k in _LOCKED_HP_KEYS if k in locked_all[model_name]}
                _apply_override(cfg, hp_only, is_lstm=is_lstm)

    return cfg


def get_all_dl_configs(scenario: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return configs for all deep learning models under `scenario`."""
    return [get_dl_config(m, scenario=scenario) for m in DL_MODELS]
