"""Load completed scenario results for the report and DM pages."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from modules.common_metrics import _mixture_quantiles_90
from modules.model_specs import ORDER

SCENARIOS = {
    "shared_tuned": "KB2 · Cấu hình chung được tinh chỉnh",
    "shared": "KB1 · Cấu hình chung gọn nhẹ",
    "per_model": "KB3 · Cấu hình riêng theo mô hình",
}
BASE_DIR = Path(__file__).resolve().parents[1] / "scenario_benchmarks"
REFERENCE_COLS = ["date", "province", "y_true", "y_prev", "is_observed"]


def select_report_run(page: str) -> tuple[str, Path, dict]:
    """Share the report selection across pages without reusing a widget key."""
    state_key = "report_scenario"
    widget_key = f"{state_key}_{page}"
    st.session_state[widget_key] = st.session_state.get(state_key, "shared_tuned")

    def update_selection():
        st.session_state[state_key] = st.session_state[widget_key]

    scenario = st.selectbox(
        "Kịch bản thực nghiệm", list(SCENARIOS), format_func=SCENARIOS.__getitem__,
        key=widget_key, on_change=update_selection,
    )
    directory = BASE_DIR / scenario
    try:
        manifest = json.loads((directory / "run_manifest.json").read_text(encoding="utf-8"))
        if manifest["dl_scenario"] != scenario or not manifest["run_id"]:
            raise ValueError("Invalid run manifest.")
    except (OSError, ValueError, KeyError):
        st.error("Kịch bản này chưa có hồ sơ benchmark hợp lệ.")
        st.stop()
    return scenario, directory, manifest


def load_forecasts(directory: Path) -> dict[str, pd.DataFrame]:
    forecasts = {}
    reference = None
    for model in ORDER:
        name = f"predictions_{model}.csv" if model in ("VAR", "VARX") else "predictions.csv"
        frame = pd.read_csv(directory / model / name, parse_dates=["date"])
        frame = frame.sort_values(["date", "province"], ignore_index=True)
        cells = frame[REFERENCE_COLS]
        if (frame.duplicated(["date", "province"]).any() or cells.isna().any().any()
                or not frame["is_observed"].isin([True, False]).all()
                or not np.isfinite(frame[["y_pred", "y_true", "y_prev"]]).all().all()):
            raise ValueError(f"Invalid forecasts for {model}.")
        frame["is_observed"] = frame["is_observed"].astype(bool)
        if reference is None:
            reference = frame[REFERENCE_COLS]
        elif not frame[REFERENCE_COLS].equals(reference):
            raise ValueError(f"Evaluation sample differs for {model}.")
        forecasts[model] = frame
    return forecasts


def add_price_intervals(frame: pd.DataFrame, path: Path, provinces: list[str]) -> None:
    """Recover marginal intervals from the stored equal-weight mixture."""
    with np.load(path) as distribution:
        dates = pd.to_datetime(distribution["dates"])
        means = distribution["means"]
        diagonals = np.diagonal(distribution["covariances"], axis1=-2, axis2=-1)
    keys = pd.MultiIndex.from_product([dates, provinces], names=["date", "province"])
    frame_keys = pd.MultiIndex.from_frame(frame[["date", "province"]])
    positions = keys.get_indexer(frame_keys)
    if len(keys) != len(frame) or (positions < 0).any():
        raise ValueError("Forecast dates and distribution dates differ.")
    lower, upper = _mixture_quantiles_90(
        means.reshape(len(means), -1), np.sqrt(np.maximum(diagonals, 1e-12)).reshape(len(means), -1),
    )
    frame["pi90_lo"], frame["pi90_hi"] = lower[positions], upper[positions]
