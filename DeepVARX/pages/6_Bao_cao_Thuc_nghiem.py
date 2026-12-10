import importlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import modules.data_utils
import modules.model_specs
import modules.result_manager

importlib.reload(modules.data_utils)
importlib.reload(modules.model_specs)
importlib.reload(modules.result_manager)

from modules.data_utils import metrics
from modules.model_specs import ORDER
from modules.stat_tests import ljung_box
from modules.ui import require, setup_page

setup_page("6 · Báo cáo thực nghiệm", icon="")
st.title("Trang 6 · Báo cáo thực nghiệm")
st.caption("Đánh giá trên mức giá gốc (VNĐ/kg), dự báo 1 bước trên tập Historical Test trên cùng mask lợi suất thực (cả t và t−1 đều quan sát thật), biểu diễn đồng nhất Simple Return nhân quả.")
if "results" not in st.session_state or not st.session_state["results"]:
    res_loaded = modules.result_manager.load_all_saved_results()
    if res_loaded:
        st.session_state["results"] = res_loaded

if "target" not in st.session_state:
    st.session_state["target"] = "Giá cà phê mục tiêu"

require(["results"], "Chưa có mô hình nào được huấn luyện. Hãy huấn luyện ở **Trang 5**.")
res = st.session_state["results"]
if not res:
    st.warning("Chưa có mô hình nào được huấn luyện. Hãy huấn luyện ở **Trang 5**.")
    st.stop()

names = [m for m in ORDER if m in res]
missing = [m for m in ORDER if m not in res]
if missing:
    st.info("Chưa huấn luyện: " + ", ".join(missing) + ".")


def _obs_df(df: pd.DataFrame) -> pd.DataFrame:
    if "is_observed" in df.columns:
        sub = df[df["is_observed"].astype(bool)]
        if not sub.empty:
            return sub
    return df


provs = sorted(res[names[0]]["pred"]["province"].unique())
P = {m: _obs_df(res[m]["pred"]).assign(e=lambda x: x["y_true"] - x["y_pred"]) for m in names}

for m in names:
    if "sMAPE (%)" not in res[m]["metrics"] or "R²" not in res[m]["metrics"]:
        obs_sub = _obs_df(res[m]["pred"])
        by_m = pd.DataFrame([
            {"province": e, **metrics(g["y_true"], g["y_pred"], g.get("y_prev"))}
            for e, g in obs_sub.groupby("province")
        ])
        res[m]["by_prov"] = by_m
        m_cols = [c for c in ["RMSE", "MAE", "MAPE (%)", "sMAPE (%)", "R²", "Đúng hướng (%)"] if c in by_m.columns]
        res[m]["metrics"] = {k: float(by_m[k].mean()) for k in m_cols}


def avg_metrics(m):
    return res[m]["metrics"]


BEST_HIGHLIGHT_COLOR = "#eaf4ee"

tab1, tab2, tab3 = st.tabs(["Hiệu suất dự báo", "Đường dự báo", "Phân tích phần dư"])

# =============================================================================== TAB 1
with tab1:
    obs_first = P[names[0]]
    naive_m_all = metrics(obs_first["y_true"], obs_first["y_prev"])
    rows = []
    for m in names:
        mm = avg_metrics(m)
        ss = res[m].get("seed_summary") or {}
        single_disp = f"{ss['RMSE_mean']:,.2f} ± {ss['RMSE_std']:,.2f}" if ss.get("n_seeds", 1) > 1 else f"{mm['RMSE']:,.2f}"
        rows.append({
            "Mô hình": m,
            "Cấu hình": res[m].get("config_id") or "–",
            "Biểu diễn": "Simple Return",
            "RMSE": mm["RMSE"],
            "MAE": mm["MAE"],
            "RMSE (Single-Seed Mean ± Std)": single_disp,
            "MAPE (%)": mm.get("MAPE (%)", np.nan),
            "R²_ret": mm.get("R2_ret", np.nan),
            "Skill_RMSE (%)": mm.get("Skill_RMSE (%)", np.nan),
            "Đúng hướng (%)": mm.get("Đúng hướng (%)", np.nan),
        })

    rows.append({
        "Mô hình": "Naive (tham chiếu)",
        "Cấu hình": "Persistence",
        "Biểu diễn": "Persistence",
        "RMSE": naive_m_all["RMSE"],
        "MAE": naive_m_all["MAE"],
        "RMSE (Single-Seed Mean ± Std)": f"{naive_m_all['RMSE']:,.2f}",
        "MAPE (%)": naive_m_all["MAPE (%)"],
        "R²_ret": 0.0,
        "Skill_RMSE (%)": 0.0,
        "Đúng hướng (%)": np.nan,
    })
    tbl = pd.DataFrame(rows)

    group_map_p6 = {
        "DeepVARX_ImpNoise": "Học sâu xác suất (Y + X · ImpNoise)",
        "DeepVARX": "Học sâu xác suất (Y + X)",
        "DeepVAR": "Học sâu xác suất (chỉ Y)",
        "LSTM": "Học sâu điểm (chỉ Y)",
        "VARX": "Kinh tế lượng (Y + X)",
        "VAR": "Kinh tế lượng (chỉ Y)",
        "Naive (tham chiếu)": "Tham chiếu cơ sở",
    }
    tbl["Nhóm mô hình"] = tbl["Mô hình"].map(lambda m: group_map_p6.get(m, "Khác"))

    if "VAR" in res:
        base_rmse = res["VAR"]["metrics"]["RMSE"]
        tbl["Cải thiện so với VAR (%)"] = (base_rmse - tbl["RMSE"]) / base_rmse * 100
    else:
        tbl["Cải thiện so với VAR (%)"] = np.nan

    tbl = tbl.sort_values("RMSE", ascending=True).reset_index(drop=True)
    tbl.insert(0, "Xếp hạng", [f"Hạng {i+1}" if r["Mô hình"] != "Naive (tham chiếu)" else "Cơ sở" for i, r in tbl.iterrows()])

    st.markdown(f"**Bảng 1 · Tổng hợp Dự báo Điểm chính thức trên Simple Return ({len(obs_first):,} ô lợi suất thật · {len(provs)} tỉnh)**")
    show_cols = [
        "Xếp hạng", "Mô hình", "Nhóm mô hình", "Cấu hình",
        "RMSE", "MAE", "RMSE (Single-Seed Mean ± Std)",
        "MAPE (%)", "R²_ret", "Skill_RMSE (%)", "Đúng hướng (%)", "Cải thiện so với VAR (%)",
    ]
    non_naive = tbl[tbl["Mô hình"] != "Naive (tham chiếu)"]
    best_model = non_naive.iloc[0]["Mô hình"] if not non_naive.empty else None
    styled = tbl[show_cols].style.apply(
        lambda r: [f"background-color: {BEST_HIGHLIGHT_COLOR}; font-weight: 600" if r["Mô hình"] == best_model else "" for _ in r],
        axis=1,
    ).format({
        "RMSE": "{:,.2f}",
        "MAE": "{:,.2f}",
        "MAPE (%)": "{:.3f}%",
        "R²_ret": "{:+.4f}",
        "Skill_RMSE (%)": "{:+.2f}%",
        "Đúng hướng (%)": "{:.2f}%",
        "Cải thiện so với VAR (%)": "{:+.2f}%",
    }, na_rep="–")
    st.dataframe(styled, width="stretch", hide_index=True)

    # Bảng 2: Dự báo xác suất (DeepVAR, DeepVARX, DeepVARX_ImpNoise)
    prob_rows = []
    for m in ("DeepVAR", "DeepVARX", "DeepVARX_ImpNoise"):
        if m in res and res[m].get("prob_metrics"):
            pm = res[m]["prob_metrics"]
            prob_rows.append({
                "Mô hình": m,
                "Cấu hình": res[m].get("config_id") or "–",
                "Joint NLL": pm.get("Joint_NLL_4D", np.nan),
                "Energy Score": pm.get("Energy_Score_4D", np.nan),
                "Coverage 90%": pm.get("Coverage_90_pct", np.nan),
                "Marginal NLL": pm.get("Marginal_NLL", np.nan),
                "Width 90% (VNĐ/kg)": pm.get("Width_90_vnd", np.nan),
                "Winkler 90% (VNĐ/kg)": pm.get("Winkler_90_vnd", np.nan),
            })
    if prob_rows:
        st.markdown("**Bảng 2 · Đánh giá Dự báo Xác suất Đa biến (`GaussianVecLSTM · Faithful`, Raw 5-Seed Mixture)**")
        st.dataframe(
            pd.DataFrame(prob_rows).style.format({
                "Joint NLL": "{:.4f}",
                "Energy Score": "{:,.2f}",
                "Coverage 90%": "{:.2f}%",
                "Marginal NLL": "{:.4f}",
                "Width 90% (VNĐ/kg)": "{:,.2f}",
                "Winkler 90% (VNĐ/kg)": "{:,.2f}",
            }, na_rep="–"),
            width="stretch",
            hide_index=True,
        )

    # Phân tích lỗi theo năm (2022–2026)
    with st.expander("Phân tích sai số theo từng năm (2022–2026 · Structural Break)", expanded=False):
        yr_path = Path("data/results/yearly_comparison.csv")
        if yr_path.exists():
            yr_df = pd.read_csv(yr_path)
            piv_yr = yr_df.pivot(index="model", columns="year", values="obs_RMSE")
            piv_r2 = yr_df.pivot(index="model", columns="year", values="R2_ret")
            st.markdown("**RMSE (VNĐ/kg) theo từng năm**")
            st.dataframe(piv_yr.style.format("{:,.1f}"), width="stretch")
            st.markdown("**R² trên lợi suất ($R^2_{\\text{ret}}$) theo từng năm**")
            st.dataframe(piv_r2.style.format("{:+.4f}"), width="stretch")
        else:
            yr_rows = []
            for m in names:
                df_m = P[m].copy()
                df_m["year"] = pd.to_datetime(df_m["date"]).dt.year
                for yr, g in df_m.groupby("year"):
                    rmse_y = float(np.sqrt(np.mean((g["y_true"] - g["y_pred"]) ** 2)))
                    r_t = ((g["y_true"] - g["y_prev"]) / g["y_prev"]).to_numpy()
                    r_p = ((g["y_pred"] - g["y_prev"]) / g["y_prev"]).to_numpy()
                    ss_tot = float(np.sum((r_t - np.mean(r_t)) ** 2))
                    r2_r = 1.0 - float(np.sum((r_t - r_p) ** 2)) / ss_tot if ss_tot > 1e-18 else 0.0
                    yr_rows.append({"Mô hình": m, "Năm": int(yr), "RMSE (VNĐ/kg)": rmse_y, "R²_ret": r2_r})
            if yr_rows:
                yr_df = pd.DataFrame(yr_rows)
                st.markdown("**RMSE (VNĐ/kg) theo từng năm**")
                st.dataframe(yr_df.pivot(index="Mô hình", columns="Năm", values="RMSE (VNĐ/kg)").style.format("{:,.1f}"), width="stretch")
                st.markdown("**R² trên lợi suất ($R^2_{\\text{ret}}$) theo từng năm**")
                st.dataframe(yr_df.pivot(index="Mô hình", columns="Năm", values="R²_ret").style.format("{:+.4f}"), width="stretch")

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

    with st.expander("Chi tiết theo từng tỉnh (ô quan sát thực)"):
        piv = pd.concat({m: res[m]["by_prov"].set_index("province")["RMSE"] for m in names}, axis=1)
        naive_by = pd.DataFrame([{"province": e, **metrics(g["y_true"], g["y_prev"])} for e, g in P[names[0]].groupby("province")])
        piv["Naive"] = naive_by.set_index("province")["RMSE"]
        st.markdown("**RMSE (VNĐ/kg)**")
        st.dataframe(piv.style.format("{:,.1f}").highlight_min(axis=1, subset=names, color=BEST_HIGHLIGHT_COLOR), width="stretch")
        pm_ = pd.concat({m: res[m]["by_prov"].set_index("province")["MAPE (%)"] for m in names}, axis=1)
        st.markdown("**MAPE (%)**")
        st.dataframe(pm_.style.format("{:.3f}").highlight_min(axis=1, color=BEST_HIGHLIGHT_COLOR), width="stretch")

# =============================================================================== TAB 2
with tab2:
    scope = st.selectbox("Phạm vi", ["Trung bình các tỉnh"] + provs)
    cols = st.columns(len(names) + 1)
    show_actual = cols[0].checkbox("Thực tế", value=True, key="show_actual")
    show = {
        m: c.checkbox(m, value=m in ("VARX", "DeepVARX", "DeepVARX_ImpNoise"), key=f"show_{m}")
        for c, m in zip(cols[1:], names)
    }
    show_pi90 = st.checkbox("Hiển thị khoảng dự báo 90% (DeepVAR / DeepVARX / DeepVARX_ImpNoise)", value=False, key="show_pi90")

    def series(m, col):
        raw_df_m = res[m]["pred"]
        f = raw_df_m if scope.startswith("Trung") else raw_df_m[raw_df_m["province"] == scope]
        return f.groupby("date")[col].mean()

    pi_colors = {
        "DeepVAR": "rgba(255,127,14,0.12)",
        "DeepVARX": "rgba(31,119,180,0.14)",
        "DeepVARX_ImpNoise": "rgba(44,160,44,0.14)",
    }

    fig = go.Figure()
    if show_actual:
        a = series(names[0], "y_true")
        fig.add_trace(go.Scatter(x=a.index, y=a, name="Thực tế", line=dict(color="black", width=2)))
    for m in names:
        if show[m]:
            s_ = series(m, "y_pred")
            fig.add_trace(go.Scatter(x=s_.index, y=s_, name=m, line=dict(width=1.4)))
            if show_pi90 and m in pi_colors and {"pi90_lo", "pi90_hi"}.issubset(res[m]["pred"].columns):
                lo = series(m, "pi90_lo")
                hi = series(m, "pi90_hi")
                fig.add_trace(go.Scatter(x=hi.index, y=hi, line=dict(width=0), showlegend=False, hoverinfo="skip"))
                fig.add_trace(go.Scatter(x=lo.index, y=lo, fill="tonexty", fillcolor=pi_colors[m],
                                         line=dict(width=0), name=f"{m} PI 90%"))

    y_lbl_p6 = "Giá cà phê (VNĐ/kg)" if scope.startswith("Trung") else f"Giá cà phê {scope} (VNĐ/kg)"
    fig.update_layout(height=440, margin=dict(t=30, b=10), yaxis_title=y_lbl_p6, legend=dict(orientation="h"),
                      hovermode="x unified")
    st.plotly_chart(fig, width="stretch")

# =============================================================================== TAB 3
with tab3:
    sc3 = st.selectbox("Phạm vi phần dư", provs, key="sc3")
    pick = st.multiselect(
        "So sánh phần dư của",
        names,
        default=[m for m in ("VARX", "DeepVARX", "DeepVARX_ImpNoise") if m in names],
    )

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

    st.markdown(f"**Bảng tóm tắt chẩn đoán phần dư — {sc3} (ô quan sát thực)**")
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

    with st.expander(f"Bảng tóm tắt Bias và Ljung–Box(10) trên cả {len(provs)} tỉnh", expanded=False):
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
