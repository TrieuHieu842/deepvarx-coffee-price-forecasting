import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.data_utils import compute_d_map, difference, selective_difference
from modules.stat_tests import (
    adf_kpss,
    corr_pearson_spearman,
    granger_causality,
    integration_order,
    summarize_granger_ols,
)
from modules.ui import fmt_p, require, reset_downstream, setup_page, step_box

setup_page("2 · Kiểm định tuyến tính")
st.title("Trang 2 · Kiểm định tuyến tính & Tương quan (Luồng 1)")
require(["df_clean", "df_clean_panel", "x_cols", "train_n", "target", "panel_meta"],
        "Chưa có dữ liệu sạch. Hãy hoàn tất **Trang 1** trước.")

df = st.session_state["df_clean"]
panel_clean = st.session_state["df_clean_panel"]
pm = st.session_state["panel_meta"]
is_wide = pm.get("mode") == "wide"
target = st.session_state["target"]
endog_cols = pm.get("endog_cols") or [target]
endog_labels = pm.get("endog_labels") or {c: c for c in endog_cols}
xcols = list(st.session_state["x_cols"])
train_n = st.session_state["train_n"]
train_end = st.session_state["train_end"]

if is_wide:
    st.caption(
        f"Kiểm định đồng thời trên toàn bộ **{len(endog_cols)}** biến mục tiêu nội sinh Y "
        f"({', '.join(endog_labels.get(c, c) for c in endog_cols)}) trên tập TRAIN."
    )
else:
    st.caption("Kiểm định trên tập TRAIN cho chuỗi mục tiêu và toàn bộ các tỉnh trong panel.")

with st.expander("Tham số kiểm định", expanded=False):
    p1, p2, p3 = st.columns(3)
    alpha = p1.select_slider("Mức ý nghĩa α", [0.01, 0.05, 0.10], value=0.05)
    corr_lag = p2.number_input("Độ trễ tương quan X_{t-k} → Y_t", 0, 10, 1)
    max_lag_gc = p3.number_input("Lag tối đa — Granger", 1, 20, 5)


@st.cache_data(show_spinner="Đang chạy ADF/KPSS…")
def run_stationarity(train_df: pd.DataFrame, alpha_: float) -> pd.DataFrame:
    rows = []
    for c in train_df.columns:
        s = train_df[c]
        r0, r1 = adf_kpss(s, alpha_), adf_kpss(s.diff().dropna(), alpha_)
        rows.append({
            "Biến": c,
            "ADF p (d=0)": r0["adf_p"], "KPSS p (d=0)": r0["kpss_p"], "Kết luận d=0": r0["verdict"],
            "ADF p (d=1)": r1["adf_p"], "KPSS p (d=1)": r1["kpss_p"], "Kết luận d=1": r1["verdict"],
            "d đề xuất": integration_order(s, 2, alpha_),
        })
    return pd.DataFrame(rows)


def _province_frames(wide_dtr: pd.DataFrame, panel_df: pd.DataFrame, date_col_: str, entity_col_: str | None,
                     target_: str, endog_cols_: list, labels_: dict, xcols_: list, d_: int, train_end_, is_wide_: bool):
    te = pd.Timestamp(train_end_)
    prov_frames = {}
    if is_wide_:
        for ecol in endog_cols_:
            prov_frames[labels_.get(ecol, ecol)] = wide_dtr[[ecol] + xcols_].rename(columns={ecol: "__y__"})
    else:
        for e, g in panel_df.groupby(entity_col_, observed=True, sort=False):
            gi = g.set_index(date_col_).sort_index()
            fd = difference(gi[[target_] + xcols_], d_)
            fd = fd[pd.to_datetime(fd.index) <= te]
            prov_frames[str(e)] = fd.rename(columns={target_: "__y__"})
    return prov_frames


@st.cache_data(show_spinner="Đang kiểm định tương tác giữa các biến nội sinh Y…")
def run_endog_cross_granger(dtr_df: pd.DataFrame, endog_cols_: list, labels_: dict,
                            max_lag_: int, alpha_: float) -> tuple[pd.DataFrame, int]:
    """Ma trận p-value Granger (OLS) giữa từng cặp tỉnh nội sinh (cột -> hàng)."""
    names = [labels_.get(c, c) for c in endog_cols_]
    mat = pd.DataFrame(index=names, columns=names, data="–")
    sig_count = 0
    for i, yi in enumerate(endog_cols_):
        for j, yj in enumerate(endog_cols_):
            if i == j:
                continue
            sg = summarize_granger_ols(granger_causality(dtr_df[yi].to_numpy(), dtr_df[yj].to_numpy(), max_lag_), alpha_)
            p_v = sg["p_value"]
            if p_v < alpha_:
                sig_count += 1
            star = " **" if p_v < 0.01 else (" *" if p_v < alpha_ else "")
            mat.iloc[i, j] = f"{fmt_p(p_v)}{star}"
    return mat, sig_count


@st.cache_data(show_spinner="Đang tính tương quan Pearson & Spearman…")
def run_corr_all_provinces(wide_dtr: pd.DataFrame, panel_df: pd.DataFrame, date_col_: str, entity_col_: str | None,
                           target_: str, endog_cols_: list, labels_: dict, xcols_: list, d_: int, train_end_,
                           lag_: int, is_wide_: bool):
    prov_frames = _province_frames(wide_dtr, panel_df, date_col_, entity_col_, target_, endog_cols_, labels_, xcols_, d_, train_end_, is_wide_)
    provs = list(prov_frames.keys())
    pear_mat = pd.DataFrame(index=xcols_, columns=provs, dtype=float)
    spear_mat = pd.DataFrame(index=xcols_, columns=provs, dtype=float)
    summary_rows = []

    for c in xcols_:
        pr_list, sr_list = [], []
        for pname, pf in prov_frames.items():
            res = corr_pearson_spearman(pf[c].to_numpy(), pf["__y__"].to_numpy(), lag=lag_)
            pear_mat.loc[c, pname] = res["pearson_r"]
            spear_mat.loc[c, pname] = res["spearman_r"]
            pr_list.append(res["pearson_r"])
            sr_list.append(res["spearman_r"])
        summary_rows.append({
            "Biến": c,
            "Pearson TB": float(np.nanmean(pr_list)) if pr_list else np.nan,
            "Spearman TB": float(np.nanmean(sr_list)) if sr_list else np.nan,
            "|Pearson| max": float(np.nanmax(np.abs(pr_list))) if pr_list else np.nan,
            "|Spearman| max": float(np.nanmax(np.abs(sr_list))) if sr_list else np.nan,
        })
    return pd.DataFrame(summary_rows), pear_mat, spear_mat, provs


@st.cache_data(show_spinner="Đang chạy kiểm định Granger trên toàn bộ các tỉnh…")
def run_granger_all_provinces(wide_dtr: pd.DataFrame, panel_df: pd.DataFrame, date_col_: str, entity_col_: str | None,
                              target_: str, endog_cols_: list, labels_: dict, xcols_: list, d_: int, train_end_,
                              max_lag_: int, alpha_: float, is_wide_: bool):
    prov_frames = _province_frames(wide_dtr, panel_df, date_col_, entity_col_, target_, endog_cols_, labels_, xcols_, d_, train_end_, is_wide_)
    summary_rows = []
    pass_matrix = {}
    lag_details = {}
    n_p = max(1, len(prov_frames))

    for c in xcols_:
        p_vals, f_vals, lags = [], [], []
        fb_any = False
        pass_cnt = 0
        row_p = {}
        for pname, pf in prov_frames.items():
            y_arr, x_arr = pf["__y__"].to_numpy(), pf[c].to_numpy()
            fw = granger_causality(y_arr, x_arr, max_lag_)
            bw = granger_causality(x_arr, y_arr, max_lag_)
            sf = summarize_granger_ols(fw, alpha_)
            sb = summarize_granger_ols(bw, alpha_)
            lag_details[(c, pname)] = (fw, bw)
            p_vals.append(sf["p_value"])
            f_vals.append(sf["F"])
            lags.append(sf["best_lag"])
            if sb["pass"]:
                fb_any = True
            ok = bool(sf["pass"])
            row_p[pname] = ok
            if ok:
                pass_cnt += 1
        pass_matrix[c] = row_p
        summary_rows.append({
            "Biến": c,
            "Lag đại diện": int(np.nanmedian(lags)) if lags else np.nan,
            "F lớn nhất": float(np.nanmax(f_vals)) if f_vals else np.nan,
            "p-value nhỏ nhất": float(np.nanmin(p_vals)) if p_vals else np.nan,
            "p-value trung vị": float(np.nanmedian(p_vals)) if p_vals else np.nan,
            "Số tỉnh Granger đạt": f"{pass_cnt}/{n_p}",
            "Phản hồi Y→X": "Có" if fb_any else "–",
            "_gr_cnt": pass_cnt,
            "_gr_total": n_p,
            "_fb": fb_any,
        })
    return pd.DataFrame(summary_rows), pd.DataFrame(pass_matrix).T, lag_details, list(prov_frames.keys())


tab1, tab2, tab3 = st.tabs([
    "Bậc tích hợp & Tính dừng",
    "Tương quan Pearson & Spearman",
    "Nhân quả Granger đa tỉnh",
])

# =============================================================================== TAB 1
with tab1:
    with st.expander("Cơ sở phương pháp: Kiểm định tính dừng ADF & KPSS", expanded=False):
        st.caption("Kiểm định ADF (H₀: có nghiệm đơn vị) và KPSS (H₀: chuỗi dừng) trên tập TRAIN cho toàn bộ biến mục tiêu Y và ngoại sinh X.")
    lv = df.iloc[:train_n]
    stn = run_stationarity(lv, alpha)
    show = stn.copy()
    for col in ["ADF p (d=0)", "KPSS p (d=0)", "ADF p (d=1)", "KPSS p (d=1)"]:
        show[col] = show[col].map(fmt_p)
    planned_endog_set = set(endog_cols)
    show.insert(1, "Vai trò", [("Y (Mục tiêu)" if b in planned_endog_set else "X (Ngoại sinh)") for b in show["Biến"]])
    st.dataframe(show, width="stretch", hide_index=True)

    valid_d = stn["d đề xuất"].dropna()
    rec = int(valid_d.max()) if len(valid_d) else 1
    rec = max(0, min(2, rec))
    c1, c2 = st.columns([1, 3])
    d_pick = c1.number_input("Bậc sai phân d (chung)", 0, 2, rec)
    c2.info(f"Đề xuất từ kiểm định: **d = {rec}**. Các kiểm định tương quan, Granger và mô hình VAR/VARX sử dụng chuỗi ở bậc sai phân chọn lọc.")
    if d_pick == 0:
        st.warning("d = 0: các kiểm định trên mức giá gốc dễ cho hồi quy giả nếu chuỗi có nghiệm đơn vị.")
    if st.button("Chốt bậc d", type="primary"):
        reset_downstream("df_clean")
        st.session_state["d"] = int(d_pick)
        st.session_state["d_map"] = compute_d_map(lv, df.columns, max_d=int(d_pick), alpha=alpha)
        st.info(f"Đã chốt d = {int(d_pick)} (áp dụng d_i riêng từng biến trên TRAIN để tránh sai phân thừa chuỗi đã dừng I(0)).")
    if st.session_state.get("d") is not None:
        st.caption(f"d đang chốt: **{st.session_state['d']}**")

d = st.session_state.get("d")
if d is None:
    for t in (tab2, tab3):
        with t:
            st.info("Hãy **chốt bậc d** ở Tab 1 trước.")
    st.stop()

d_map = st.session_state.get("d_map") or compute_d_map(df.iloc[:train_n], df.columns, max_d=int(d), alpha=alpha)
st.session_state["d_map"] = d_map
dfd, d_off = selective_difference(df, d_map, int(d))
dtr = dfd.iloc[:train_n - d_off]

# =============================================================================== TAB 2
with tab2:
    if is_wide and len(endog_cols) >= 2:
        st.markdown("**(a) Kiểm định tương tác chéo giữa các tỉnh mục tiêu Y (Granger)**")
        st.caption("Giá trị trong ô (hàng ← cột) là p-value kiểm định tỉnh ở cột dẫn trước tỉnh ở hàng (* p < α, ** p < 0.01).")
        eg_mat, eg_sig = run_endog_cross_granger(dtr, endog_cols, endog_labels, int(max_lag_gc), alpha)
        st.dataframe(eg_mat, width="stretch")
        st.session_state["endog_granger_sig_pairs"] = int(eg_sig)
    else:
        st.session_state["endog_granger_sig_pairs"] = 0

    st.markdown(f"**(b) Phân tích tương quan Pearson và Spearman giữa X_{{t-{int(corr_lag)}}} và Y_t**")
    with st.expander("Giải thích chỉ số Pearson & Spearman", expanded=False):
        st.caption("Pearson đo tương quan tuyến tính; Spearman đo tương quan đơn điệu phi tham số và ít nhạy với ngoại lai.")
    if not xcols:
        corr_tab = pd.DataFrame()
        st.info("Không có biến ngoại sinh X.")
    else:
        corr_tab, pear_mat, spear_mat, _ = run_corr_all_provinces(
            dtr, panel_clean, pm["date_col"], pm["entity_col"], target, endog_cols, endog_labels,
            xcols, int(d), train_end, int(corr_lag), is_wide
        )
        st.dataframe(
            corr_tab.style.format({
                "Pearson TB": "{:+.3f}",
                "Spearman TB": "{:+.3f}",
                "|Pearson| max": "{:.3f}",
                "|Spearman| max": "{:.3f}",
            }),
            width="stretch",
            hide_index=True,
        )

        c_hm1, c_hm2 = st.columns(2)
        with c_hm1:
            fig_p = go.Figure(go.Heatmap(
                z=pear_mat.values, x=pear_mat.columns, y=pear_mat.index,
                zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
                text=np.round(pear_mat.values, 3), texttemplate="%{text}",
            ))
            fig_p.update_layout(height=420, margin=dict(t=42, b=20), title=f"Pearson (X_{{t-{int(corr_lag)}}} vs Y_t)")
            st.plotly_chart(fig_p, width="stretch")
        with c_hm2:
            fig_s = go.Figure(go.Heatmap(
                z=spear_mat.values, x=spear_mat.columns, y=spear_mat.index,
                zmin=-1, zmax=1, colorscale="RdBu", reversescale=True,
                text=np.round(spear_mat.values, 3), texttemplate="%{text}",
            ))
            fig_s.update_layout(height=420, margin=dict(t=42, b=20), title=f"Spearman (X_{{t-{int(corr_lag)}}} vs Y_t)")
            st.plotly_chart(fig_s, width="stretch")

# =============================================================================== TAB 3
with tab3:
    with st.expander("Cơ sở phương pháp: Nhân quả Granger", expanded=False):
        st.caption("Granger Causality (Granger, 1969) kiểm tra khả năng thông tin quá khứ của biến ngoại sinh X cải thiện dự báo chuỗi giá nội sinh Y trên các tỉnh.")
    if not xcols:
        gr_tab, gr_mat, gr_details, prov_names_gr = pd.DataFrame(), pd.DataFrame(), {}, []
        st.info("Không có biến ngoại sinh X.")
    else:
        gr_tab, gr_mat, gr_details, prov_names_gr = run_granger_all_provinces(
            dtr, panel_clean, pm["date_col"], pm["entity_col"], target, endog_cols, endog_labels,
            xcols, int(d), train_end, int(max_lag_gc), alpha, is_wide
        )
        gv = gr_tab.drop(columns=["_gr_cnt", "_gr_total", "_fb"]).copy()
        for col in ["p-value nhỏ nhất", "p-value trung vị"]:
            gv[col] = gv[col].map(fmt_p)
        st.dataframe(gv.style.format({"F lớn nhất": "{:.2f}"}), width="stretch", hide_index=True)

        st.markdown("**Chi tiết đạt Granger theo từng tỉnh**")
        cons_view = gr_mat.replace({True: "Đạt", False: "–"}).copy()
        cons_view.insert(0, "Tổng số tỉnh đạt", gr_tab.set_index("Biến")["Số tỉnh Granger đạt"])
        st.dataframe(cons_view, width="stretch")

        with st.expander("Chi tiết p-value theo từng lag và tỉnh"):
            g1, g2 = st.columns(2)
            gp = g1.selectbox("Biến X", xcols, key="gc_pick")
            gp_prov = g2.selectbox("Tỉnh mục tiêu Y", prov_names_gr, key="gc_prov_pick")
            if (gp, gp_prov) in gr_details:
                fw, bw = gr_details[(gp, gp_prov)]
                a, b = st.columns(2)
                a.markdown(f"**{gp} → {gp_prov}**")
                a.dataframe(fw, width="stretch", hide_index=True)
                b.markdown(f"**{gp_prov} → {gp}**")
                b.dataframe(bw, width="stretch", hide_index=True)

    base_model = "VAR"
    st.session_state["base_model"] = base_model
    st.info(
        "Mô hình tuyến tính đối chứng sử dụng **VAR / VARX** trên dữ liệu sai phân chọn lọc "
        f"(d = {d} cho các chuỗi I(1), giữ nguyên các chuỗi đã dừng I(0))."
    )

# =============================================================================== LƯU BẰNG CHỨNG
st.divider()
st.session_state["evidence_endog"] = stn[stn["Biến"].isin(endog_cols)].copy()
n_provs_total = int(gr_tab["_gr_total"].iloc[0]) if (len(xcols) and not gr_tab.empty) else len(endog_cols)
min_maj = max(1, (n_provs_total + 1) // 2)

ev = pd.DataFrame({
    "Biến": xcols,
    "Pearson TB": corr_tab["Pearson TB"].to_numpy() if not corr_tab.empty else np.nan,
    "Spearman TB": corr_tab["Spearman TB"].to_numpy() if not corr_tab.empty else np.nan,
    "p Granger (min)": gr_tab["p-value nhỏ nhất"].to_numpy() if not gr_tab.empty else np.nan,
    "p Granger (med)": gr_tab["p-value trung vị"].to_numpy() if not gr_tab.empty else np.nan,
    "Granger tỉnh đạt": gr_tab["_gr_cnt"].to_numpy() if not gr_tab.empty else 0,
    "Tổng số tỉnh": gr_tab["_gr_total"].to_numpy() if not gr_tab.empty else n_provs_total,
    "Granger đạt": (gr_tab["_gr_cnt"] >= min_maj).to_numpy() if not gr_tab.empty else False,
    "Phản hồi 2 chiều": gr_tab["_fb"].to_numpy() if not gr_tab.empty else False,
})
st.session_state["evidence_lin"] = ev
st.info(f"Đã lưu bằng chứng tuyến tính trên {n_provs_total} tỉnh cho {len(xcols)} biến (d = {d}, mô hình tuyến tính nền: {st.session_state['base_model']}).")
st.page_link("pages/3_Kham_pha_Phi_tuyen.py", label="Chuyển sang Trang 3 · Đánh giá đặc trưng bằng XGBoost")
