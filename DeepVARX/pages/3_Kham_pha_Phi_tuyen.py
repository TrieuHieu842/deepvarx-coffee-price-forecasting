import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.data_utils import compute_d_map, selective_difference
from modules.feature_selection import xgb_importance
from modules.ui import require, setup_page, step_box

setup_page("3 · Đặc trưng phi tuyến")
st.title("Trang 3 · Đánh giá mức độ đóng góp đặc trưng bằng XGBoost (Luồng 2)")
st.caption(
    "Sử dụng XGBoost Feature Importance trên tập Train/Validation nội bộ (80% đầu TRAIN để học, 20% cuối TRAIN để kiểm chứng, "
    "không sử dụng tập Test) nhằm đánh giá mức độ đóng góp phi tuyến của các biến ngoại sinh."
)
require(["df_clean", "d", "evidence_lin", "panel_meta"],
        "Cần hoàn tất **Trang 1** và **Trang 2** trước.")

df = st.session_state["df_clean"]
panel = st.session_state["df_clean_panel"]
pm = st.session_state["panel_meta"]
is_wide = pm.get("mode") == "wide"
endog_cols = pm.get("endog_cols") or [st.session_state["target"]]
target = st.session_state["target"]
xcols = list(st.session_state["x_cols"])
train_end = st.session_state["train_end"]
d = st.session_state["d"]
d_eff = max(d, 1)
gr_ok = st.session_state["evidence_lin"].set_index("Biến")["Granger đạt"] if len(xcols) else pd.Series(dtype=bool)


@st.cache_data(show_spinner="Đang huấn luyện XGBoost trên toàn bộ các tỉnh…")
def run_xgb_all(panel_, date_col_, entity_col_, target_, xcols_, d_, train_end_, n_lags_, proxy_df_,
                is_wide_: bool, endog_cols_: list, d_map_: dict | None = None):
    if is_wide_:
        tr_base = proxy_df_.loc[proxy_df_.index <= train_end_]
        eff_map = d_map_ or compute_d_map(tr_base, list(dict.fromkeys(list(endog_cols_) + list(xcols_))), max_d=int(d_))
        frames = []
        for ecol in endog_cols_:
            sub = tr_base[[ecol] + xcols_].copy()
            if ecol != target_:
                sub = sub.rename(columns={ecol: target_})
                sub_map = {**eff_map, target_: eff_map.get(ecol, int(d_))}
            else:
                sub_map = eff_map
            frames.append(selective_difference(sub, sub_map, int(d_))[0])
    else:
        frames = []
        for _, g in panel_.groupby(entity_col_, observed=True, sort=False):
            g = g.set_index(date_col_).sort_index()[[target_] + xcols_]
            g_tr = g[g.index <= train_end_]
            eff_map = d_map_ or compute_d_map(g_tr, [target_] + list(xcols_), max_d=int(d_))
            frames.append(selective_difference(g_tr, eff_map, int(d_))[0])
    return xgb_importance(frames, target_, xcols_, n_lags_)


with st.expander("Cơ sở phương pháp: XGBoost Feature Importance", expanded=False):
    st.caption(
        "XGBoost Feature Importance (Gain) (Chen & Guestrin, 2016) bổ trợ cho phân tích tuyến tính (Pearson, Spearman, Granger) "
        "nhằm nhận diện các biến có đóng góp phi tuyến hoặc tương tác trễ đa biến trên thị trường cà phê."
    )
n_lags = st.number_input("Số lag đưa vào XGBoost", 1, 30, 5)
r2_gate = 0.10

if not xcols:
    xgb_ok = True
    evx = pd.DataFrame(columns=["Biến", "Importance (gain)", "Gain share (%)", "Hạng XGB", "Lag XGB", "R2_val", "XGB đạt"])
    st.info("Không có biến ngoại sinh X.")
else:
    try:
        imp_a, info_a = run_xgb_all(
            panel, pm["date_col"], pm["entity_col"], target, xcols, d_eff, train_end,
            int(n_lags), df, is_wide, endog_cols, st.session_state.get("d_map")
        )
        xgb_ok = True
    except ImportError:
        xgb_ok = False
        st.error("Chưa cài `xgboost` — chạy `pip install xgboost` để tính tầm quan trọng biến.")

    if xgb_ok:
        r2_val = float(info_a["r2_val"])
        top_k_xgb = min(4, len(xcols))
        k1, k2 = st.columns(2)
        k1.metric(f"R² kiểm chứng nội bộ Train/Val (gộp {len(endog_cols)} tỉnh)", f"{r2_val:.4f}")
        k2.metric("Tiêu chí chọn Luồng 2 (XGBoost Gain)", f"Top {top_k_xgb} (Hạng ≤ {top_k_xgb})")

        if r2_val < r2_gate:
            st.warning(f"R² kiểm chứng ({r2_val:.3f}) < {r2_gate:.2f}: mô hình cây chưa giải thích tốt biến động ΔY nên thứ hạng Gain không dùng để chọn biến.")

        total_x_gain = float(imp_a["Importance (gain)"].sum())
        evx = imp_a.rename(columns={"Hạng": "Hạng XGB", "Lag mạnh nhất": "Lag XGB"}).copy()
        evx["Gain share (%)"] = (evx["Importance (gain)"] / total_x_gain * 100.0) if total_x_gain > 0 else 0.0
        evx["R2_val"] = r2_val
        evx["XGB đạt"] = (r2_val >= r2_gate) & (evx["Hạng XGB"] <= top_k_xgb)
        evx["Granger đạt"] = evx["Biến"].map(gr_ok).map(lambda v: "Đạt" if v else "–")

        disp_xgb = evx[["Biến", "Gain share (%)", "Importance (gain)", "Hạng XGB", "Lag XGB", "Granger đạt", "XGB đạt"]].copy()
        disp_xgb["XGB đạt"] = np.where(disp_xgb["XGB đạt"], "Đạt", "–")
        st.dataframe(
            disp_xgb.style.format({"Gain share (%)": "{:.2f}%", "Importance (gain)": "{:.4f}"}),
            width="stretch",
            hide_index=True,
        )

        cut_val = float(evx.loc[evx["Hạng XGB"] == top_k_xgb, "Gain share (%)"].iloc[0]) if len(evx) >= top_k_xgb else 0.0
        fig = go.Figure()
        fig.add_trace(go.Bar(
            y=evx["Biến"],
            x=evx["Gain share (%)"],
            orientation="h",
            marker_color=np.where(evx["XGB đạt"], "#1f77b4", "#95a5a6"),
            name="Gain share (%)",
        ))
        fig.add_vline(x=cut_val, line_dash="dash", line_color="#2C3E50",
                      annotation_text=f"Ngưỡng Top {top_k_xgb} ({cut_val:.2f}%)", annotation_position="bottom right")
        fig.update_layout(
            height=max(340, 34 * len(evx)),
            margin=dict(t=52, b=20),
            yaxis=dict(autorange="reversed"),
            xaxis_title="Tỷ trọng Gain trên tập biến X (%)",
            title="Xếp hạng mức độ đóng góp các biến ngoại sinh (XGBoost Gain share)",
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")

# =============================================================================== LƯU BẰNG CHỨNG
st.divider()
if xgb_ok:
    st.session_state["evidence_nl"] = evx
    st.info(f"Đã lưu bảng xếp hạng XGBoost Feature Importance cho {len(evx)} biến.")
    st.page_link("pages/4_Tong_hop_va_Chuan_bi_du_lieu.py", label="Chuyển sang Trang 4 · Tổng hợp & Chuẩn bị dữ liệu")
else:
    st.warning("Chưa lưu được bằng chứng vì thiếu xgboost.")
