import importlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import modules.data_utils
importlib.reload(modules.data_utils)

from modules.data_utils import metrics
from modules.model_specs import ORDER
from modules.stat_tests import ljung_box
from modules.ui import require, setup_page

setup_page("6 · Báo cáo thực nghiệm", icon="")
st.title("Trang 6 · Báo cáo thực nghiệm")
st.caption("Sai số tính trên mức giá gốc (VNĐ/kg), dự báo 1 bước trên tập kiểm thử (TEST) chung cho tất cả các tỉnh.")
if "results" not in st.session_state or not st.session_state["results"]:
    from modules.result_manager import load_all_saved_results
    res_loaded = load_all_saved_results()
    if res_loaded:
        st.session_state["results"] = res_loaded

if "target" not in st.session_state:
    st.session_state["target"] = "Giá cà phê mục tiêu"

require(["results"], "Chưa có mô hình nào được huấn luyện. Hãy huấn luyện ở **Trang 5**.")
res = st.session_state["results"]
if not res:
    st.warning("Chưa có mô hình nào được huấn luyện. Hãy huấn luyện ở **Trang 5**.")
    st.stop()

target = st.session_state["target"]
names = [m for m in ORDER if m in res]
missing = [m for m in ORDER if m not in res]
if missing:
    st.info("Chưa huấn luyện: " + ", ".join(missing) + ".")
provs = sorted(res[names[0]]["pred"]["province"].unique())
P = {m: res[m]["pred"].assign(e=lambda x: x["y_true"] - x["y_pred"]) for m in names}

for m in names:
    if "sMAPE (%)" not in res[m]["metrics"] or "R²" not in res[m]["metrics"]:
        by_m = pd.DataFrame([{"province": e, **metrics(g["y_true"], g["y_pred"], g.get("y_prev"))}
                             for e, g in res[m]["pred"].groupby("province")])
        res[m]["by_prov"] = by_m
        m_cols = [c for c in ["RMSE", "MAE", "MAPE (%)", "sMAPE (%)", "R²", "Đúng hướng (%)"] if c in by_m.columns]
        res[m]["metrics"] = {k: float(by_m[k].mean()) for k in m_cols}


def avg_metrics(m):
    return res[m]["metrics"]


BEST_HIGHLIGHT_COLOR = "#eaf4ee"


tab1, tab2, tab3 = st.tabs(["Hiệu suất dự báo", "Đường dự báo", "Phân tích phần dư"])

# =============================================================================== TAB 1
with tab1:
    naive_by = pd.DataFrame([{"province": e, **metrics(g["y_true"], g["y_prev"])} for e, g in P[names[0]].groupby("province")])
    rows = [{"Mô hình": m, "Phạm vi": res[m]["scope"], **avg_metrics(m)} for m in names]
    naive_row = {"Mô hình": "Naive (tham chiếu)", "Phạm vi": "-"}
    for k in ("RMSE", "MAE", "MAPE (%)", "sMAPE (%)", "R²"):
        if k in naive_by.columns:
            naive_row[k] = float(naive_by[k].mean())
    rows.append(naive_row)
    tbl = pd.DataFrame(rows)

    group_map_p6 = {
        "DeepVARX": "Học sâu có biến ngoại sinh",
        "DeepVAR": "Học sâu (chỉ Y)",
        "LSTM": "Học sâu có biến ngoại sinh",
        "VARX": "Kinh tế lượng có biến ngoại sinh",
        "VAR": "Kinh tế lượng (chỉ Y)",
        "Naive (tham chiếu)": "Tham chiếu cơ sở",
    }
    tbl["Nhóm mô hình"] = tbl["Mô hình"].map(lambda m: group_map_p6.get(m, "Khác"))

    if "VAR" in res:
        base = res["VAR"]["metrics"]["RMSE"]
        tbl["Mức cải thiện so với VAR (%)"] = (base - tbl["RMSE"]) / base * 100
    else:
        tbl["Mức cải thiện so với VAR (%)"] = np.nan

    tbl = tbl.sort_values("RMSE", ascending=True).reset_index(drop=True)
    tbl.insert(0, "Xếp hạng", [f"Hạng {i+1}" if r["Mô hình"] != "Naive (tham chiếu)" else "Cơ sở" for i, r in tbl.iterrows()])

    st.markdown(f"**Bảng Tổng hợp Hiệu suất Dự báo (Trung bình {len(provs)} tỉnh)**")

    fmt_dict = {
        "RMSE": "{:,.1f}", "MAE": "{:,.1f}", "MAPE (%)": "{:.2f}%",
        "sMAPE (%)": "{:.2f}%", "R²": "{:.4f}", "Đúng hướng (%)": "{:.1f}%",
        "Mức cải thiện so với VAR (%)": "{:+.1f}%"
    }
    non_naive = tbl[tbl["Mô hình"] != "Naive (tham chiếu)"]
    best_model = non_naive.iloc[0]["Mô hình"] if not non_naive.empty else None
    styled = tbl.style.apply(
        lambda r: [f"background-color: {BEST_HIGHLIGHT_COLOR}; font-weight: 600" if r["Mô hình"] == best_model else "" for _ in r],
        axis=1,
    ).format(fmt_dict, na_rep="–")

    st.dataframe(styled, width="stretch", hide_index=True)

    c_bar1, c_bar2 = st.columns(2)
    with c_bar1:
        fig1 = go.Figure()
        fig1.add_trace(go.Bar(x=names, y=[avg_metrics(m)["RMSE"] for m in names], name="RMSE", marker_color="#1f77b4"))
        fig1.add_trace(go.Bar(x=names, y=[avg_metrics(m)["MAE"] for m in names], name="MAE", marker_color="#ff7f0e"))
        fig1.update_layout(
            barmode="group",
            height=370,
            margin=dict(t=72, b=30),
            yaxis_title="VNĐ/kg",
            title=dict(text="Sai số trung bình (RMSE & MAE)", x=0, xanchor="left", y=0.96, yanchor="top"),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        st.plotly_chart(fig1, width="stretch")

    with c_bar2:
        da_vals = [avg_metrics(m).get("Đúng hướng (%)", np.nan) for m in names]
        fig2 = go.Figure()
        fig2.add_trace(go.Bar(x=names, y=da_vals, name="Đúng hướng (%)", marker_color="#2ca02c"))
        fig2.add_hline(y=50, line_dash="dash", line_color="gray", annotation_text="50%")
        fig2.update_layout(
            height=370,
            margin=dict(t=72, b=30),
            yaxis_title="Tỷ lệ (%)",
            title=dict(text="Tỷ lệ dự báo đúng hướng (Directional Accuracy)", x=0, xanchor="left", y=0.96, yanchor="top"),
            yaxis=dict(range=[0, 100]),
            showlegend=False,
        )
        st.plotly_chart(fig2, width="stretch")

    with st.expander("Chi tiết theo từng tỉnh"):
        piv = pd.concat({m: res[m]["by_prov"].set_index("province")["RMSE"] for m in names}, axis=1)
        piv["Naive"] = naive_by.set_index("province")["RMSE"]
        st.markdown("**RMSE (VNĐ/kg)**")
        st.dataframe(piv.style.format("{:,.1f}").highlight_min(axis=1, subset=names, color=BEST_HIGHLIGHT_COLOR), width="stretch")
        pm_ = pd.concat({m: res[m]["by_prov"].set_index("province")["MAPE (%)"] for m in names}, axis=1)
        st.markdown("**MAPE (%)**")
        st.dataframe(pm_.style.format("{:.2f}").highlight_min(axis=1, color=BEST_HIGHLIGHT_COLOR), width="stretch")

    t2_path = Path("data/processed/tier2_controlled.json")
    t2_runs_path = Path("grid_search_export/tier2_controlled_runs.csv")
    if t2_path.exists():
        with open(t2_path, "r", encoding="utf-8") as fp:
            t2_data = json.load(fp)
        t2_sum = t2_data.get("summary", [])
        if t2_sum:
            with st.expander("Tầng 2 · Đối chứng Kiểm soát đa Seed (seq_len=5, MSE, dir_weight=0.0, 5 seeds)", expanded=False):
                st.caption(
                    "Khóa cứng cùng điều kiện huấn luyện (seq_len = 5 làm biến kiểm soát chung, MSE, dir_weight = 0.0, hidden = 32, lr = 1e-3, batch = 32, Adam) "
                    "qua 5 seeds (42, 123, 456, 789, 2024) để giảm nhiễu hyperparameter khi đánh giá khác biệt hiệu suất (báo cáo mean ± std, ddof = 1)."
                )
                fmt_rows = []
                for r in t2_sum:
                    fmt_rows.append({
                        "Mô hình": r["Mô hình"],
                        "Vai trò đối chứng": r["Vai trò đối chứng"],
                        "RMSE (mean ± std)": f"{r['RMSE_mean']:,.1f} ± {r['RMSE_std']:,.1f}",
                        "MAE (mean ± std)": f"{r['MAE_mean']:,.1f} ± {r['MAE_std']:,.1f}",
                        "MAPE (%)": f"{r['MAPE_mean']:.3f} ± {r['MAPE_std']:.3f}",
                        "Đúng hướng (%)": f"{r['DA_mean']:.2f} ± {r['DA_std']:.2f}",
                    })
                t2_tbl = pd.DataFrame(fmt_rows)
                st.dataframe(
                    t2_tbl.style.apply(
                        lambda r: [f"background-color: {BEST_HIGHLIGHT_COLOR}; font-weight: 600" if r["Mô hình"] == "DeepVARX" else "" for _ in r],
                        axis=1,
                    ),
                    width="stretch",
                    hide_index=True,
                )
                if t2_runs_path.exists():
                    st.caption("Chi tiết từng seed (20 lượt chạy độc lập):")
                    t2_runs = pd.read_csv(t2_runs_path)
                    st.dataframe(
                        t2_runs[["seed", "model", "RMSE", "MAE", "MAPE", "DA", "best_epoch", "seconds"]].style.format(
                            {"RMSE": "{:,.1f}", "MAE": "{:,.1f}", "MAPE": "{:.3f}%", "DA": "{:.2f}%", "seconds": "{:.2f}"}
                        ),
                        width="stretch",
                        hide_index=True,
                    )

# =============================================================================== TAB 2
with tab2:
    scope = st.selectbox("Phạm vi", ["Trung bình các tỉnh"] + provs)
    cols = st.columns(len(names) + 1)
    show_actual = cols[0].checkbox("Thực tế", value=True, key="show_actual")
    show = {m: c.checkbox(m, value=m in ("VARX", "DeepVARX"), key=f"show_{m}") for c, m in zip(cols[1:], names)}

    def series(m, col):
        f = P[m] if scope.startswith("Trung") else P[m][P[m]["province"] == scope]
        return f.groupby("date")[col].mean()

    fig = go.Figure()
    if show_actual:
        a = series(names[0], "y_true")
        fig.add_trace(go.Scatter(x=a.index, y=a, name="Thực tế", line=dict(color="black", width=2)))
    for m in names:
        if show[m]:
            s_ = series(m, "y_pred")
            fig.add_trace(go.Scatter(x=s_.index, y=s_, name=m, line=dict(width=1.4)))
    y_lbl_p6 = "Giá cà phê (VNĐ/kg)" if scope.startswith("Trung") else f"Giá cà phê {scope} (VNĐ/kg)"
    fig.update_layout(height=440, margin=dict(t=30, b=10), yaxis_title=y_lbl_p6, legend=dict(orientation="h"),
                      hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

# =============================================================================== TAB 3
with tab3:
    sc3 = st.selectbox("Phạm vi phần dư", provs, key="sc3")
    pick = st.multiselect("So sánh phần dư của", names, default=[m for m in ("VARX", "DeepVARX") if m in names])

    def resid_df(m):
        return P[m][P[m]["province"] == sc3].sort_values("date")

    def _tab3_layout(fig_obj, title_text, x_title, y_title, **extra):
        fig_obj.update_layout(
            height=380,
            margin=dict(t=78, b=48),
            title=dict(text=title_text, x=0, xanchor="left", y=0.96, yanchor="top"),
            xaxis_title=x_title,
            yaxis_title=y_title,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
            **extra,
        )

    c_r1, c_r2 = st.columns(2, gap="medium")
    with c_r1:
        fig_ts = go.Figure()
        for m in pick:
            df_r = resid_df(m)
            fig_ts.add_trace(go.Scatter(x=df_r["date"], y=df_r["e"], name=m, line=dict(width=1.2)))
        fig_ts.add_hline(y=0, line_dash="dash", line_color="gray")
        _tab3_layout(
            fig_ts,
            f"Diễn biến sai số dự báo theo thời gian ({sc3})",
            "Ngày",
            "Phần dư e_t = y_t - ŷ_t (VNĐ/kg)",
            hovermode="x unified",
        )
        st.plotly_chart(fig_ts, width="stretch")

    with c_r2:
        fig_hist = go.Figure()
        for m in pick:
            df_r = resid_df(m)
            fig_hist.add_trace(go.Histogram(x=df_r["e"], name=m, opacity=0.55, nbinsx=50))
        fig_hist.add_vline(x=0, line_dash="dash", line_color="gray")
        _tab3_layout(
            fig_hist,
            f"Phân phối sai số dự báo ({sc3})",
            "Phần dư (VNĐ/kg)",
            "Số phiên",
            barmode="overlay",
        )
        st.plotly_chart(fig_hist, width="stretch")

    st.markdown(f"**Bảng tóm tắt chẩn đoán phần dư — {sc3}**")
    drows = []
    for m in names:
        e = resid_df(m)["e"].to_numpy()
        lb = ljung_box(e, [10])
        drows.append({
            "Mô hình": m,
            "Bias (TB, VNĐ/kg)": float(e.mean()),
            "Độ lệch chuẩn (VNĐ/kg)": float(e.std()),
            "Q Ljung–Box(10)": float(lb["Q (Ljung-Box)"].iloc[0]),
            "p Ljung–Box(10)": float(lb["p-value"].iloc[0]),
        })
    st.dataframe(
        pd.DataFrame(drows).style.format({
            "Bias (TB, VNĐ/kg)": "{:+,.2f}",
            "Độ lệch chuẩn (VNĐ/kg)": "{:,.2f}",
            "Q Ljung–Box(10)": "{:.2f}",
            "p Ljung–Box(10)": "{:.4f}",
        }),
        width="stretch",
        hide_index=True,
    )

    with st.expander("Bảng tóm tắt Bias và Ljung–Box(10) trên cả 4 tỉnh", expanded=False):
        sum_rows = []
        for m in names:
            for pv in provs:
                e = P[m][P[m]["province"] == pv].sort_values("date")["e"].to_numpy()
                lb = ljung_box(e, [10])
                sum_rows.append({
                    "Mô hình": m,
                    "Tỉnh": pv,
                    "Bias (VNĐ/kg)": float(e.mean()),
                    "Độ lệch chuẩn": float(e.std()),
                    "Q Ljung–Box(10)": float(lb["Q (Ljung-Box)"].iloc[0]),
                    "p Ljung–Box(10)": float(lb["p-value"].iloc[0]),
                })
        st.dataframe(
            pd.DataFrame(sum_rows).style.format({
                "Bias (VNĐ/kg)": "{:+,.2f}",
                "Độ lệch chuẩn": "{:,.2f}",
                "Q Ljung–Box(10)": "{:.2f}",
                "p Ljung–Box(10)": "{:.4f}",
            }),
            width="stretch",
            hide_index=True,
        )

st.divider()
st.page_link("pages/7_Kiem_dinh_Thong_ke_DM.py", label="Chuyển sang Trang 7 · Kiểm định Thống kê So sánh Mô hình (Diebold–Mariano)")
