"""Helper giao diện Streamlit dùng chung cho mọi trang."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).resolve().parents[1] / "assets" / "style.css"

_EV = ["evidence_lin", "evidence_endog", "evidence_nl", "base_set", "ext_set", "ext_sources",
       "packages", "pkg_meta", "export_paths", "results", "base_model"]
DOWNSTREAM = {
    "raw": ["df_clean_panel", "df_clean", "x_cols", "train_n", "train_end", "proxy_province", "removal_log", "d",
            "endog_cols", "chosen_endog", "exog_cols", "chosen_x_features"] + _EV,
    "df_clean": ["d"] + _EV,
    "base_set": ["ext_set", "ext_sources", "packages", "pkg_meta", "export_paths", "results"],
}


def reset_downstream(step: str) -> None:
    for k in DOWNSTREAM.get(step, []):
        st.session_state.pop(k, None)


def setup_page(title: str, icon: str = "") -> None:
    try:
        st.set_page_config(page_title=f"DeepVARX · {title}", page_icon=icon if icon else None, layout="wide")
    except Exception:
        pass
    if CSS_PATH.exists():
        st.markdown(f"<style>{CSS_PATH.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


def require(keys: list[str], hint: str) -> None:
    missing = [k for k in keys if st.session_state.get(k) is None]
    if missing:
        st.warning(hint)
        st.stop()


def step_box(text: str) -> None:
    st.markdown(f"<div class='dv-step'>{text}</div>", unsafe_allow_html=True)


def fmt_p(x: float) -> str:
    if x != x:
        return "–"
    return "<0.0001" if x < 1e-4 else f"{x:.4f}"
