import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.data_utils import compute_d_map, difference, selective_difference
from modules.stat_tests import (adf_kpss, ccf_prewhitened, granger_hc1, integration_order, johansen_rank,
                                summarize_ccf, summarize_granger)
from modules.ui import fmt_p, require, reset_downstream, setup_page, step_box

setup_page("2 · Kiểm định tuyến tính")
st.title("Trang 2 · Kiểm định tuyến tính (Luồng 1)")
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
    p1, p2, p3, p4, p5 = st.columns(5)
    alpha = p1.select_slider("Mức ý nghĩa α", [0.01, 0.05, 0.10], value=0.05)
    max_lag_ccf = p2.number_input("Lag tối đa — CCF", 3, 60, 20)
    max_lag_gc = p3.number_input("Lag tối đa — Granger", 1, 30, 10)
    ar_max = p4.number_input("Bậc AR tiền trắng hoá", 1, 30, 10)
    k_diff = p5.number_input("Lag ngắn hạn Johansen", 1, 10, 2)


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


@st.cache_data(show_spinner="Đang kiểm định tương tác giữa các biến nội sinh Y…")
def run_endog_cross_granger(dtr_df: pd.DataFrame, endog_cols_: list, labels_: dict,
                            max_lag_: int, alpha_: float) -> tuple[pd.DataFrame, int]:
    """Ma trận p-value Granger-HC1 giữa từng cặp tỉnh nội sinh (cột -> hàng)."""
    names = [labels_.get(c, c) for c in endog_cols_]
    mat = pd.DataFrame(index=names, columns=names, data="–")
    sig_count = 0
    for i, yi in enumerate(endog_cols_):
        for j, yj in enumerate(endog_cols_):
            if i == j:
                continue
            sg = summarize_granger(granger_hc1(dtr_df[yi].to_numpy(), dtr_df[yj].to_numpy(), max_lag_), alpha_)
            p_v = sg["p_raw"]
            if p_v < alpha_:
                sig_count += 1
            star = " **" if p_v < 0.01 else (" *" if p_v < alpha_ else "")
            mat.iloc[i, j] = f"{fmt_p(p_v)}{star}"
    return mat, sig_count


@st.cache_data(show_spinner="Đang tính CCF tiền trắng hoá trên toàn bộ các tỉnh…")
def run_ccf_all_provinces(wide_dtr: pd.DataFrame, panel_df: pd.DataFrame, date_col_: str, entity_col_: str | None,
                          target_: str, endog_cols_: list, labels_: dict, xcols_: list, d_: int, train_end_,
                          max_lag_: int, alpha_: float, ar_max_: int, is_wide_: bool):
    """Tính CCF tiền trắng hoá (Box & Jenkins, 1976) giữa từng biến X và TẤT CẢ các tỉnh nội sinh."""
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

    summary_rows = []
    pass_matrix = {}
    tabs = {}
    n_p = max(1, len(prov_frames))
    for c in xcols_:
        pass_cnt = 0
        best_abs_ccf, best_lag_overall = -1.0, np.nan
        best_ar_p, best_thr = 0, np.nan
        row_p = {}
        for pname, pf in prov_frames.items():
            tab, p_ar = ccf_prewhitened(pf[c].to_numpy(), pf["__y__"].to_numpy(), max_lag_, alpha_, ar_max_)
            s = summarize_ccf(tab)
            tabs[(c, pname)] = tab
            ok = bool(s["pass"])
            row_p[pname] = ok
            if ok:
                pass_cnt += 1
            if pd.notna(s["ccf"]) and abs(s["ccf"]) > best_abs_ccf:
                best_abs_ccf = abs(s["ccf"])
                best_lag_overall = s["best_lag"]
                best_ar_p = p_ar
                best_thr = s["threshold"]
        pass_matrix[c] = row_p
        summary_rows.append({
            "Biến": c,
            "AR(p) lọc": best_ar_p,
            "Lag dẫn trước tốt nhất": best_lag_overall,
            "|CCF| lớn nhất": best_abs_ccf if best_abs_ccf >= 0 else np.nan,
            "Ngưỡng Bonferroni": best_thr,
            "Số tỉnh CCF đạt": f"{pass_cnt}/{n_p}",
            "_ccf_cnt": pass_cnt,
            "_ccf_total": n_p,
        })
    return pd.DataFrame(summary_rows), pd.DataFrame(pass_matrix).T, tabs, list(prov_frames.keys())


@st.cache_data(show_spinner="Đang chạy Granger-HC1 trên toàn bộ các tỉnh…")
def run_granger_all_provinces(wide_dtr: pd.DataFrame, panel_df: pd.DataFrame, date_col_: str, entity_col_: str | None,
                              target_: str, endog_cols_: list, labels_: dict, xcols_: list, d_: int, train_end_,
                              max_lag_: int, alpha_: float, use_raw_: bool, is_wide_: bool):
    """Chạy Granger-HC1 (White, 1980) cho từng X lên TẤT CẢ các tỉnh nội sinh."""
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

    summary_rows = []
    pass_matrix = {}
    lag_details = {}
    n_p = max(1, len(prov_frames))

    for c in xcols_:
        p_raws, p_bonfs, f_vals, lags = [], [], [], []
        fb_any = False
        pass_cnt = 0
        row_p = {}
        for pname, pf in prov_frames.items():
            y_arr, x_arr = pf["__y__"].to_numpy(), pf[c].to_numpy()
            fw, bw = granger_hc1(y_arr, x_arr, max_lag_), granger_hc1(x_arr, y_arr, max_lag_)
            sf, sb = summarize_granger(fw, alpha_), summarize_granger(bw, alpha_)
            lag_details[(c, pname)] = (fw, bw)
            p_raws.append(sf["p_raw"])
            p_bonfs.append(sf["p_bonf"])
            f_vals.append(sf["F"])
            lags.append(sf["best_lag"])
            if sb["pass"]:
                fb_any = True
            ok = bool(sf["p_raw"] < alpha_) if use_raw_ else bool(sf["pass"])
            row_p[pname] = ok
            if ok:
                pass_cnt += 1
        pass_matrix[c] = row_p
        summary_rows.append({
            "Biến": c,
            "Lag đại diện": int(np.nanmedian(lags)) if lags else np.nan,
            "F lớn nhất": float(np.nanmax(f_vals)) if f_vals else np.nan,
            "p thô nhỏ nhất": float(np.nanmin(p_raws)) if p_raws else np.nan,
            "p thô trung vị": float(np.nanmedian(p_raws)) if p_raws else np.nan,
            "p Bonf. nhỏ nhất": float(np.nanmin(p_bonfs)) if p_bonfs else np.nan,
            "Số tỉnh Granger đạt": f"{pass_cnt}/{n_p}",
            "Phản hồi Y→X": "Có" if fb_any else "–",
            "_gr_cnt": pass_cnt,
            "_gr_total": n_p,
            "_fb": fb_any,
        })
    return pd.DataFrame(summary_rows), pd.DataFrame(pass_matrix).T, lag_details, list(prov_frames.keys())


tab1, tab2, tab3 = st.tabs(["Bậc tích hợp & Tính dừng", "Tương tác nội sinh & CCF đa tỉnh", "Granger đa tỉnh & Johansen"])

# =============================================================================== TAB 1
with tab1:
    step_box("Kiểm định <b>ADF</b> (H₀: có nghiệm đơn vị) và <b>KPSS</b> (H₀: chuỗi dừng) trên tập TRAIN cho toàn bộ biến mục tiêu Y và ngoại sinh X.")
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
    c2.info(f"Đề xuất từ kiểm định: **d = {rec}**. Các kiểm định tuyến tính và mô hình VAR/VARX sử dụng chuỗi ở bậc sai phân này.")
    if d_pick == 0:
        st.warning("d = 0: các kiểm định CCF/Granger trên mức giá gốc dễ cho hồi quy giả nếu chuỗi có nghiệm đơn vị.")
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
        st.markdown("**(a) Kiểm định tương tác chéo giữa các tỉnh mục tiêu Y (Granger-HC1)**")
        st.caption("Giá trị trong ô (hàng ← cột) là p-value kiểm định tỉnh ở cột dẫn trước tỉnh ở hàng (* p < α, ** p < 0.01).")
        eg_mat, eg_sig = run_endog_cross_granger(dtr, endog_cols, endog_labels, int(max_lag_gc), alpha)
        st.dataframe(eg_mat, width="stretch")
        st.session_state["endog_granger_sig_pairs"] = int(eg_sig)
    else:
        st.session_state["endog_granger_sig_pairs"] = 0

    st.markdown("**(b) Tương quan chéo CCF tiền trắng hoá (Box & Jenkins, 1976) trên tất cả các tỉnh**")
    step_box(f"Lọc qua bộ lọc AR của X rồi tính CCF trên các chuỗi đã dừng hoá theo d_i từng biến (sai phân d = {d} cho biến I(1), giữ nguyên I(0)) trên tập TRAIN. Lag k &gt; 0: X<sub>t-k</sub> dẫn trước Y<sub>t</sub>.")
    if not xcols:
        ccf_tab, ccf_mat, ccf_tabs, prov_names_ccf = pd.DataFrame(), pd.DataFrame(), {}, []
        st.info("Không có biến ngoại sinh X.")
    else:
        ccf_tab, ccf_mat, ccf_tabs, prov_names_ccf = run_ccf_all_provinces(
            dtr, panel_clean, pm["date_col"], pm["entity_col"], target, endog_cols, endog_labels,
            xcols, int(d), train_end, int(max_lag_ccf), alpha, int(ar_max), is_wide
        )
        view_ccf = ccf_tab.drop(columns=["_ccf_cnt", "_ccf_total"]).copy()
        st.dataframe(view_ccf.style.format({"|CCF| lớn nhất": "{:.3f}", "Ngưỡng Bonferroni": "{:.3f}"}),
                     width="stretch", hide_index=True)

        p_col1, p_col2 = st.columns(2)
        pick_x = p_col1.selectbox("Biến X", xcols, key="ccf_x_pick")
        pick_p = p_col2.selectbox("Tỉnh mục tiêu Y", prov_names_ccf, key="ccf_p_pick")
        if (pick_x, pick_p) in ccf_tabs:
            tb = ccf_tabs[(pick_x, pick_p)]
            fig = go.Figure()
            fig.add_trace(go.Bar(x=tb["lag"], y=tb["ccf"], marker_color=np.where(tb["significant"], "#C0392B", "#95A5A6"), name="CCF"))
            thr = float(tb["threshold"].iloc[0]) if len(tb) and pd.notna(tb["threshold"].iloc[0]) else 0.0
            for s in (thr, -thr):
                if s != 0:
                    fig.add_hline(y=s, line_dash="dash", line_color="#2C3E50")
            fig.update_layout(height=320, margin=dict(t=30, b=10), xaxis_title="Lag k (k > 0: X dẫn trước Y)",
                              yaxis_title="CCF (pre-whitened)", title=f"CCF: {pick_x} → {pick_p}", showlegend=False)
            st.plotly_chart(fig, width="stretch")

# =============================================================================== TAB 3
with tab3:
    step_box("<b>Granger-HC1</b> (Granger, 1969; White, 1980) đo quan hệ dẫn trước tuyến tính trên toàn bộ các tỉnh; <b>Johansen</b> kiểm tra hạng đồng liên kết hệ nội sinh Y.")
    gr_criterion = st.radio("Tiêu chí kết luận Granger đạt ở từng tỉnh", ["p thô < α", "p Bonferroni < α"], horizontal=True, index=0)
    use_raw_gr = gr_criterion.startswith("p thô")

    if not xcols:
        gr_tab, gr_mat, gr_details, prov_names_gr = pd.DataFrame(), pd.DataFrame(), {}, []
        st.info("Không có biến ngoại sinh X.")
    else:
        gr_tab, gr_mat, gr_details, prov_names_gr = run_granger_all_provinces(
            dtr, panel_clean, pm["date_col"], pm["entity_col"], target, endog_cols, endog_labels,
            xcols, int(d), train_end, int(max_lag_gc), alpha, use_raw_gr, is_wide
        )
        gv = gr_tab.drop(columns=["_gr_cnt", "_gr_total", "_fb"]).copy()
        for col in ["p thô nhỏ nhất", "p thô trung vị", "p Bonf. nhỏ nhất"]:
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

    st.subheader("Đồng liên kết Johansen trên hệ biến nội sinh Y (VAR / VECM)")
    vecm_hint, base_model, rank_sys = False, "VAR", 0
    if d != 1:
        st.info("Kiểm định Johansen áp dụng khi các chuỗi nội sinh là I(1) (d = 1). Với d ≠ 1, mô hình cơ sở là **VAR**.")
        st.session_state["johansen_endog_rank"] = None
    elif len(endog_cols) < 2:
        st.info("Cần ít nhất 2 biến nội sinh để kiểm định đồng liên kết hệ Y. Mô hình cơ sở là **VAR**.")
        st.session_state["johansen_endog_rank"] = None
    else:
        try:
            r_endog = johansen_rank(df.iloc[:train_n][endog_cols].to_numpy(), 0, int(k_diff))
            rank_sys = int(r_endog["rank_trace"])
            st.session_state["johansen_endog_rank"] = rank_sys
            vecm_hint = rank_sys > 0
            base_model = "VECM" if vecm_hint else "VAR"
            j1, j2 = st.columns(2)
            j1.metric("Hạng đồng liên kết (r)", f"{rank_sys} / {len(endog_cols) - 1}")
            j2.metric("Mô hình tuyến tính phù hợp", f"{base_model} / {base_model}-X" if vecm_hint else "VAR / VARX")
            st.caption(
                f"Thống kê Trace (H₀: r = 0) = {r_endog['trace'][0]:.2f} (ngưỡng 95%: {r_endog['trace_crit95'][0]:.2f}) · "
                f"xác nhận tồn tại {rank_sys} quan hệ cân bằng dài hạn giữa {len(endog_cols)} tỉnh."
                if vecm_hint else
                f"Thống kê Trace (H₀: r = 0) = {r_endog['trace'][0]:.2f} < ngưỡng 95% ({r_endog['trace_crit95'][0]:.2f}) · không có đồng liên kết."
            )
        except Exception as e:
            st.warning(f"Không thể thực hiện kiểm định Johansen ({e}) — sử dụng mô hình cơ sở là VAR.")
            base_model, rank_sys, vecm_hint = "VAR", 0, False
            st.session_state["johansen_endog_rank"] = None
    st.info(
        f"Mô hình cơ sở đề xuất: **{base_model}**"
        + (f" (có đồng liên kết dài hạn giữa các tỉnh Y, hạng r = {rank_sys})." if base_model == "VECM" else " trên sai phân (r = 0).")
    )
    st.session_state["base_model"], st.session_state["johansen_rank"] = base_model, rank_sys

# =============================================================================== LƯU BẰNG CHỨNG
st.divider()
st.session_state["evidence_endog"] = stn[stn["Biến"].isin(endog_cols)].copy()
n_provs_total = int(gr_tab["_gr_total"].iloc[0]) if (len(xcols) and not gr_tab.empty) else len(endog_cols)
min_maj = max(1, (n_provs_total + 1) // 2)

ev = pd.DataFrame({
    "Biến": xcols,
    "Trễ CCF": ccf_tab["Lag dẫn trước tốt nhất"].to_numpy() if not ccf_tab.empty else np.nan,
    "CCF tỉnh đạt": ccf_tab["_ccf_cnt"].to_numpy() if not ccf_tab.empty else 0,
    "CCF tổng tỉnh": ccf_tab["_ccf_total"].to_numpy() if not ccf_tab.empty else n_provs_total,
    "CCF đạt": (ccf_tab["_ccf_cnt"] >= min_maj).to_numpy() if not ccf_tab.empty else False,
    "p Granger (thô min)": gr_tab["p thô nhỏ nhất"].to_numpy() if not gr_tab.empty else np.nan,
    "p Granger (thô med)": gr_tab["p thô trung vị"].to_numpy() if not gr_tab.empty else np.nan,
    "p Granger (Bonferroni)": gr_tab["p Bonf. nhỏ nhất"].to_numpy() if not gr_tab.empty else np.nan,
    "Granger tỉnh đạt": gr_tab["_gr_cnt"].to_numpy() if not gr_tab.empty else 0,
    "Tổng số tỉnh": gr_tab["_gr_total"].to_numpy() if not gr_tab.empty else n_provs_total,
    "Granger đạt": (gr_tab["_gr_cnt"] >= min_maj).to_numpy() if not gr_tab.empty else False,
    "Phản hồi 2 chiều": gr_tab["_fb"].to_numpy() if not gr_tab.empty else False,
})
st.session_state["evidence_lin"] = ev
st.session_state["vecm_hint"] = bool(vecm_hint)
st.info(f"Đã lưu bằng chứng tuyến tính trên {n_provs_total} tỉnh cho {len(xcols)} biến (d = {d}, mô hình cơ sở: {st.session_state['base_model']}).")
st.page_link("pages/3_Kham_pha_Phi_tuyen.py", label="Chuyển sang Trang 3 · Kiểm định phi tuyến")
