import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.data_utils import compute_d_map, difference, selective_difference
from modules.feature_selection import xgb_importance
from modules.stat_tests import ar_residuals, bds_residuals, ljung_box, variance_ratio
from modules.ui import fmt_p, require, setup_page, step_box

setup_page("3 · Kiểm định phi tuyến")
st.title("Trang 3 · Khám phá phi tuyến (Luồng 2)")
st.caption("Kiểm định phụ thuộc phi tuyến trên phần dư chuỗi mục tiêu (BDS), bước ngẫu nhiên (Ljung-Box / VR) và đánh giá đóng góp phi tuyến đa biến bằng XGBoost Gain.")
require(["df_clean", "d", "evidence_lin", "panel_meta"],
        "Cần hoàn tất **Trang 1** và **Trang 2** trước.")

df = st.session_state["df_clean"]
panel = st.session_state["df_clean_panel"]
pm = st.session_state["panel_meta"]
is_wide = pm.get("mode") == "wide"
endog_cols = pm.get("endog_cols") or [st.session_state["target"]]
endog_labels = pm.get("endog_labels") or {c: c for c in endog_cols}
target = st.session_state["target"]
xcols = list(st.session_state["x_cols"])
train_n = st.session_state["train_n"]
train_end = st.session_state["train_end"]
d = st.session_state["d"]
d_eff = max(d, 1)
gr_ok = st.session_state["evidence_lin"].set_index("Biến")["Granger đạt"] if len(xcols) else pd.Series(dtype=bool)

tab1, tab2 = st.tabs(["Động lực phi tuyến (BDS & Bước ngẫu nhiên)", "Tầm quan trọng XGBoost (đa tỉnh)"])


@st.cache_data(show_spinner="Đang chạy BDS & bước ngẫu nhiên cho các tỉnh…")
def run_nl_endog_tests(wide_df: pd.DataFrame, panel_df: pd.DataFrame, date_col_: str, entity_col_: str | None,
                       target_: str, endog_cols_: list, labels_: dict, d_eff_: int, train_end_,
                       ar_max_: int, max_dim_: int, is_wide_: bool) -> tuple[pd.DataFrame, dict, dict]:
    te = pd.Timestamp(train_end_)
    prov_series = {}
    if is_wide_:
        tr_lv = wide_df[wide_df.index <= te]
        for ecol in endog_cols_:
            prov_series[labels_.get(ecol, ecol)] = tr_lv[ecol].dropna()
    else:
        for e, g in panel_df.groupby(entity_col_, observed=True, sort=False):
            gi = g.set_index(date_col_).sort_index()
            prov_series[str(e)] = gi.loc[gi.index <= te, target_].dropna()

    summary_rows, lb_tabs, vr_tabs = [], {}, {}
    for pname, price in prov_series.items():
        d_s = difference(price.to_frame("y"), d_eff_)["y"].to_numpy()
        resid, p_ar = ar_residuals(d_s, ar_max_)
        try:
            bt = bds_residuals(resid, max_dim_)
            bds_stat_max = float(bt["Thống kê BDS"].abs().max())
            bds_p_min = float(bt["p-value"].min())
        except ImportError:
            bds_stat_max, bds_p_min = np.nan, np.nan

        if (price > 0).all():
            ret = np.log(price).diff().dropna().to_numpy()
        else:
            ret = price.diff().dropna().to_numpy()
        lb, vr = ljung_box(ret, [5, 10, 20]), variance_ratio(ret, [2, 5, 10, 20])
        lb_tabs[pname], vr_tabs[pname] = lb, vr
        lb_p = float(lb["p-value"].min()) if not lb.empty else np.nan
        vr_p = float(vr["p-value"].min()) if not vr.empty else np.nan
        summary_rows.append({
            "Tỉnh mục tiêu": pname,
            "AR(p)": p_ar,
            "BDS |stat| max": bds_stat_max,
            "BDS p nhỏ nhất": bds_p_min,
            "Ljung-Box p min": lb_p,
            "Variance Ratio p min": vr_p,
        })
    return pd.DataFrame(summary_rows), lb_tabs, vr_tabs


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


# =============================================================================== TAB 1
with tab1:
    step_box("Kiểm định <b>BDS</b> (Brock et al., 1996) trên phần dư AR của từng tỉnh mục tiêu và kiểm định bước ngẫu nhiên <b>Ljung-Box / Variance Ratio</b> (Lo & MacKinlay, 1988).")
    c1, c2, c3 = st.columns(3)
    ar_max = c1.number_input("Bậc AR tối đa", 1, 30, 10)
    max_dim = c2.number_input("Chiều nhúng BDS tối đa", 3, 8, 5)
    a_bds = c3.select_slider("Mức ý nghĩa α", [0.01, 0.05, 0.10], value=0.05)

    nl_sum, lb_tabs, vr_tabs = run_nl_endog_tests(
        df, panel, pm["date_col"], pm["entity_col"], target, endog_cols, endog_labels,
        d_eff, train_end, int(ar_max), int(max_dim), is_wide
    )
    nl_view = nl_sum.copy()
    nl_view["Kết luận BDS"] = np.where(nl_view["BDS p nhỏ nhất"] < a_bds, "Bác bỏ i.i.d. (Phi tuyến)", "Không bác bỏ")
    nl_view["Bước ngẫu nhiên"] = np.where(
        (nl_view["Ljung-Box p min"] < a_bds) | (nl_view["Variance Ratio p min"] < a_bds),
        "Bác bỏ bước ngẫu nhiên",
        "Không bác bỏ",
    )
    for col in ["BDS p nhỏ nhất", "Ljung-Box p min", "Variance Ratio p min"]:
        nl_view[col] = nl_view[col].map(fmt_p)
    st.dataframe(nl_view.style.format({"BDS |stat| max": "{:.3f}"}), width="stretch", hide_index=True)

    with st.expander("Chi tiết Ljung-Box & Variance Ratio theo từng tỉnh", expanded=False):
        p_pick = st.selectbox("Chọn tỉnh", list(lb_tabs.keys()), key="nl_prov_pick")
        a, b = st.columns(2)
        a.markdown("**Ljung-Box**")
        a.dataframe(lb_tabs[p_pick].style.format({"Q (Ljung-Box)": "{:.2f}", "p-value": "{:.4f}"}), width="stretch", hide_index=True)
        b.markdown("**Variance Ratio**")
        b.dataframe(vr_tabs[p_pick].style.format({"VR(q)": "{:.3f}", "z*": "{:.2f}", "p-value": "{:.4f}"}), width="stretch", hide_index=True)

# =============================================================================== TAB 2
with tab2:
    step_box("<b>XGBoost Gain</b> (Chen & Guestrin, 2016) đánh giá đóng góp phi tuyến và tương tác của các trễ X trên toàn bộ các tỉnh (80% đầu TRAIN để học, 20% cuối TRAIN đo R² kiểm chứng).")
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
            unif_share = 100.0 / len(xcols)
            k1, k2 = st.columns(2)
            k1.metric(f"R² kiểm chứng (gộp {len(endog_cols)} tỉnh nội sinh)", f"{r2_val:.4f}")
            k2.metric("Ngưỡng tỷ trọng Gain trung bình (1/|X|)", f"{unif_share:.2f}%")

            if r2_val < r2_gate:
                st.warning(f"R² kiểm chứng ({r2_val:.3f}) < {r2_gate:.2f}: mô hình cây chưa giải thích tốt biến động ΔY nên thứ hạng Gain không dùng để chọn biến.")

            total_x_gain = float(imp_a["Importance (gain)"].sum())
            evx = imp_a.rename(columns={"Hạng": "Hạng XGB", "Lag mạnh nhất": "Lag XGB"}).copy()
            evx["Gain share (%)"] = (evx["Importance (gain)"] / total_x_gain * 100.0) if total_x_gain > 0 else 0.0
            evx["R2_val"] = r2_val
            evx["XGB đạt"] = (r2_val >= r2_gate) & (evx["Gain share (%)"] >= unif_share)
            evx["Granger đạt"] = evx["Biến"].map(gr_ok).map(lambda v: "Đạt" if v else "–")

            disp_xgb = evx[["Biến", "Gain share (%)", "Importance (gain)", "Hạng XGB", "Lag XGB", "Granger đạt", "XGB đạt"]].copy()
            disp_xgb["XGB đạt"] = np.where(disp_xgb["XGB đạt"], "Đạt", "–")
            st.dataframe(
                disp_xgb.style.format({"Gain share (%)": "{:.2f}%", "Importance (gain)": "{:.4f}"}),
                width="stretch",
                hide_index=True,
            )

            fig = go.Figure()
            fig.add_trace(go.Bar(
                y=evx["Biến"],
                x=evx["Gain share (%)"],
                orientation="h",
                marker_color=np.where(evx["XGB đạt"], "#1f77b4", "#95a5a6"),
                name="Gain share (%)",
            ))
            fig.add_vline(x=unif_share, line_dash="dash", line_color="#2C3E50",
                          annotation_text=f"1/|X| = {unif_share:.1f}%", annotation_position="bottom right")
            fig.update_layout(
                height=max(340, 34 * len(evx)),
                margin=dict(t=52, b=20),
                yaxis=dict(autorange="reversed"),
                xaxis_title="Tỷ trọng Gain trên tập biến X (%)",
                title="Đóng góp phi tuyến của các biến ngoại sinh (XGBoost Gain share)",
                showlegend=False,
            )
            st.plotly_chart(fig, width="stretch")

# =============================================================================== LƯU BẰNG CHỨNG
st.divider()
if xgb_ok:
    st.session_state["evidence_nl"] = evx
    st.info(f"Đã lưu bằng chứng phi tuyến (BDS & XGBoost) cho {len(evx)} biến.")
    st.page_link("pages/4_Tong_hop_va_Chuan_bi_du_lieu.py", label="Chuyển sang Trang 4 · Tổng hợp & Chuẩn bị dữ liệu")
else:
    st.warning("Chưa lưu được bằng chứng vì thiếu xgboost.")
