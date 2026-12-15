import json

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from modules.benchmark_reports import add_price_intervals, load_forecasts, select_report_run
from modules.common_metrics import compute_point_metrics_full
from modules.data_utils import metrics
from modules.model_specs import ORDER
from modules.stat_tests import ljung_box
from modules.ui import setup_page

setup_page("6 · Báo cáo thực nghiệm", icon="")
st.title("Trang 6 · Báo cáo thực nghiệm")
_, directory, _ = select_report_run("forecast")
try:
    forecasts = load_forecasts(directory)
    scores = pd.read_csv(directory / "benchmark.csv").set_index("model")
    configs = json.loads((directory / "locked_configs.json").read_text(encoding="utf-8"))
    yearly_scores = pd.read_csv(directory / "yearly_comparison.csv")
except (OSError, ValueError, KeyError) as exc:
    st.error(f"Không đọc được bộ kết quả benchmark: {exc}")
    st.stop()

names = ORDER
provs = sorted(forecasts[names[0]]["province"].unique())
P = {m: frame.loc[frame["is_observed"]].assign(e=lambda x: x["y_true"] - x["y_pred"])
     for m, frame in forecasts.items()}
st.caption(f"Dự báo một bước trên thang giá · {len(P[names[0]]):,} cặp quan sát hợp lệ.")
res = {}
for m in names:
    frame = forecasts[m]
    row = scores.loc[m]
    point = compute_point_metrics_full(frame["y_true"], frame["y_pred"], frame["y_prev"], frame["is_observed"])
    by_province = pd.DataFrame([
        {"province": province, **metrics(group["y_true"], group["y_pred"])}
        for province, group in P[m].groupby("province")
    ])
    entry = {
        "pred": frame,
        "by_prov": by_province,
        "metrics": {
            "RMSE": row["RMSE"], "MAE": row["MAE"], "MAPE (%)": point["obs_MAPE"],
            "R2_ret": row["R2_ret"], "Skill_RMSE (%)": row["Skill_RMSE_pct"],
            "Đúng hướng (%)": row["DA_pct"],
        },
    }
    seed_path = directory / m / "metrics_by_seed.csv"
    if seed_path.exists():
        seed_rmse = pd.read_csv(seed_path)["RMSE"]
        entry["seed_summary"] = {
            "n_seeds": len(seed_rmse), "RMSE_mean": seed_rmse.mean(), "RMSE_std": seed_rmse.std(),
        }
    if pd.notna(row["Joint_NLL_4D"]):
        entry["prob_metrics"] = row[["Joint_NLL_4D", "Energy_Score_4D", "Coverage_90_pct"]].to_dict()
        model_years = yearly_scores.loc[yearly_scores["model"] == m]
        for metric in ("Marginal_NLL", "Width_90_vnd", "Winkler_90_vnd"):
            valid = model_years.dropna(subset=[metric])
            if not valid.empty:
                entry["prob_metrics"][metric] = np.average(valid[metric], weights=valid["n_obs"])
    res[m] = entry


def avg_metrics(m):
    return res[m]["metrics"]


BEST_HIGHLIGHT_COLOR = "#eaf4ee"
MODEL_COLORS = {
    "VAR": "#64748B",
    "VARX": "#F59E0B",
    "LSTM": "#8B5CF6",
    "DeepVAR": "#EC4899",
    "DeepVARX": "#2563EB",
    "DeepVARX_ImpNoise": "#10B981",
}

core_models = [m for m in names if m != "DeepVARX_ImpNoise"]
best_pt_model = min(core_models, key=lambda m: avg_metrics(m)["RMSE"])
best_pt = avg_metrics(best_pt_model)
prob_models = [m for m in ("DeepVAR", "DeepVARX") if m in res and res[m].get("prob_metrics")]
best_es_model = min(prob_models, key=lambda m: res[m]["prob_metrics"]["Energy_Score_4D"]) if prob_models else None

k1, k2, k3, k4 = st.columns(4)
k1.metric(f"Mô hình tốt nhất ({best_pt_model})", f"{best_pt['RMSE']:,.2f} VNĐ/kg")
k2.metric("Giảm RMSE so với Naive", f"{best_pt['Skill_RMSE (%)']:+.2f}%")
if best_es_model:
    k3.metric(f"Energy Score tốt nhất ({best_es_model})", f"{res[best_es_model]['prob_metrics']['Energy_Score_4D']:,.2f}")
else:
    k3.metric("Energy Score tốt nhất", "–")
if "DeepVARX" in res and res["DeepVARX"].get("prob_metrics"):
    k4.metric("Độ bao phủ 90% (DeepVARX)", f"{res['DeepVARX']['prob_metrics']['Coverage_90_pct']:.2f}%")
else:
    k4.metric("Độ bao phủ 90%", "–")

tab1, tab_prob, tab2, tab3 = st.tabs(["Dự báo điểm", "Dự báo xác suất & Đối chứng", "Đường dự báo", "Phân tích phần dư"])

# =============================================================================== TAB 1
with tab1:
    obs_first = P[names[0]]
    naive_m_all = compute_point_metrics_full(
        obs_first["y_true"], obs_first["y_prev"], obs_first["y_prev"], obs_first["is_observed"],
    )
    rows = []
    for m in names:
        if m == "DeepVARX_ImpNoise":
            continue
        mm = avg_metrics(m)
        ss = res[m].get("seed_summary") or {}
        single_disp = f"{ss['RMSE_mean']:,.2f} ± {ss['RMSE_std']:,.2f}" if ss.get("n_seeds", 1) > 1 else f"{mm['RMSE']:,.2f}"
        rows.append({
            "Mô hình": m,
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
        "RMSE": naive_m_all["obs_RMSE"],
        "MAE": naive_m_all["obs_MAE"],
        "RMSE (Single-Seed Mean ± Std)": "–",
        "MAPE (%)": naive_m_all["obs_MAPE"],
        "R²_ret": naive_m_all["R2_ret"],
        "Skill_RMSE (%)": 0.0,
        "Đúng hướng (%)": naive_m_all["obs_DA"],
    })
    tbl = pd.DataFrame(rows)

    group_map_p6 = {
        "DeepVARX": "Học sâu xác suất có biến ngoại sinh",
        "DeepVAR": "Học sâu xác suất",
        "LSTM": "Học sâu dự báo điểm",
        "VARX": "Kinh tế lượng có biến ngoại sinh",
        "VAR": "Kinh tế lượng",
        "Naive (tham chiếu)": "Tham chiếu cơ sở",
    }
    tbl["Nhóm mô hình"] = tbl["Mô hình"].map(lambda m: group_map_p6.get(m, "Khác"))

    if "VAR" in res:
        base_rmse = res["VAR"]["metrics"]["RMSE"]
        tbl["Cải thiện so với VAR (%)"] = (base_rmse - tbl["RMSE"]) / base_rmse * 100
    else:
        tbl["Cải thiện so với VAR (%)"] = np.nan

    non_naive = tbl["Mô hình"] != "Naive (tham chiếu)"
    ranks = tbl.loc[non_naive, "RMSE"].rank(method="min").astype("Int64")
    tbl.insert(0, "Xếp hạng", ranks.reindex(tbl.index).astype("string").fillna("—"))
    tbl["_reference"] = ~non_naive
    tbl = tbl.sort_values(["_reference", "RMSE"], ignore_index=True)

    st.markdown("**Bảng 1 · So sánh sai số dự báo điểm của các mô hình**")
    st.caption("Với DeepVAR và DeepVARX, các chỉ số trong bảng được tính từ kỳ vọng của phân phối dự báo.")
    show_cols = [
        "Xếp hạng", "Mô hình", "Nhóm mô hình",
        "RMSE", "MAE", "RMSE (Single-Seed Mean ± Std)",
        "MAPE (%)", "R²_ret", "Skill_RMSE (%)", "Đúng hướng (%)", "Cải thiện so với VAR (%)",
    ]
    styled = tbl[show_cols].style.apply(
        lambda r: [f"background-color: {BEST_HIGHLIGHT_COLOR}; font-weight: 600" if r["Xếp hạng"] == "1" else "" for _ in r],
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

    with st.expander("Thiết lập huấn luyện"):
        settings = pd.DataFrame([
            {
                "Mô hình": model.replace("_ImpNoise", "–ImpNoise"),
                "Bậc trễ nội sinh p": configs[model].get("p"),
                "Bậc trễ ngoại sinh q": 0 if model == "VAR" else configs[model].get("q"),
                "Cửa sổ đầu vào": configs[model].get("seq_len"),
                "Số tầng LSTM": configs[model].get("layers"),
                "Số đơn vị ẩn": configs[model].get("hidden"),
                "Dropout": configs[model].get("dropout"),
                "Tốc độ học": configs[model].get("lr"),
                "Kích thước lô": configs[model].get("batch"),
                "Số epoch": configs[model].get("epochs"),
                "Hạng hiệp phương sai": configs[model].get("rank"),
            }
            for model in names
        ])
        for col in ("Bậc trễ nội sinh p", "Bậc trễ ngoại sinh q"):
            settings[col] = settings[col].astype("Int64")
        st.dataframe(settings, width="stretch", hide_index=True)

    with st.expander("Phân tích sai số theo năm"):
        piv_yr = yearly_scores.pivot(index="model", columns="year", values="obs_RMSE")
        piv_r2 = yearly_scores.pivot(index="model", columns="year", values="R2_ret")
        st.markdown("**RMSE (VNĐ/kg) theo từng năm**")
        st.dataframe(piv_yr.style.format("{:,.1f}"), width="stretch")
        st.markdown("**R² trên lợi suất theo từng năm**")
        st.dataframe(piv_r2.style.format("{:+.4f}"), width="stretch")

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

# =============================================================================== TAB XÁC SUẤT & ĐỐI CHỨNG
with tab_prob:
    prob_rows = []
    for m in ("DeepVAR", "DeepVARX"):
        if m in res and res[m].get("prob_metrics"):
            pm = res[m]["prob_metrics"]
            prob_rows.append({
                "Mô hình": m,
                "Joint NLL": pm.get("Joint_NLL_4D", np.nan),
                "Energy Score": pm.get("Energy_Score_4D", np.nan),
                "Coverage 90%": pm.get("Coverage_90_pct", np.nan),
                "Marginal NLL": pm.get("Marginal_NLL", np.nan),
                "Width 90% (VNĐ/kg)": pm.get("Width_90_vnd", np.nan),
                "Winkler 90% (VNĐ/kg)": pm.get("Winkler_90_vnd", np.nan),
            })
    if prob_rows:
        with st.container(border=True):
            st.markdown("**Đánh giá dự báo xác suất đa biến**")
            full_dates = forecasts["DeepVARX"].groupby("date")["is_observed"].all().sum()
            st.caption(
                f"Joint NLL và Energy Score dùng {full_dates:,} mốc đủ bốn tỉnh · "
                f"Độ bao phủ biên dùng {len(obs_first):,} cặp hợp lệ."
            )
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

    if {"DeepVARX", "DeepVARX_ImpNoise"} <= res.keys():
        with st.container(border=True):
            st.markdown("**Đối chứng xử lý nhãn nội suy**")
            comparison = pd.DataFrame([
                {
                    "Mô hình": label,
                    "RMSE": avg_metrics(model)["RMSE"],
                    "MAE": avg_metrics(model)["MAE"],
                    "Energy Score": (res[model].get("prob_metrics") or {}).get("Energy_Score_4D", np.nan),
                    "Coverage 90%": (res[model].get("prob_metrics") or {}).get("Coverage_90_pct", np.nan),
                }
                for model, label in (
                    ("DeepVARX", "DeepVARX"),
                    ("DeepVARX_ImpNoise", "DeepVARX–ImpNoise"),
                )
            ])
            st.dataframe(
                comparison.style.format({
                    "RMSE": "{:,.2f}", "MAE": "{:,.2f}", "Energy Score": "{:,.2f}", "Coverage 90%": "{:.2f}%",
                }, na_rep="–"),
                width="stretch",
                hide_index=True,
            )

# =============================================================================== TAB 2
with tab2:
    scope = st.selectbox("Phạm vi", ["Trung bình các tỉnh"] + provs)
    cols = st.columns(len(names) + 1)
    show_actual = cols[0].checkbox("Thực tế", value=True, key="show_actual")
    show = {
        m: c.checkbox(m, value=m in ("VARX", "DeepVARX", "DeepVARX_ImpNoise"), key=f"show_{m}")
        for c, m in zip(cols[1:], names)
    }
    show_pi90 = st.checkbox("Hiển thị khoảng dự báo biên 90% theo tỉnh", value=False,
                           key="show_pi90", disabled=scope == "Trung bình các tỉnh")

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
            fig.add_trace(go.Scatter(x=s_.index, y=s_, name=m, line=dict(color=MODEL_COLORS.get(m), width=1.4)))
            if show_pi90 and scope != "Trung bình các tỉnh" and m in pi_colors:
                add_price_intervals(res[m]["pred"], directory / m / "predictive_distribution.npz",
                                    configs[m]["province_labels"])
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
            fig_ts.add_trace(go.Scatter(x=df_r["date"], y=df_r["e"], name=m, line=dict(color=MODEL_COLORS.get(m), width=1.2)))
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
            fig_hist.add_trace(go.Histogram(x=df_r["e"], name=m, marker_color=MODEL_COLORS.get(m), opacity=0.55, nbinsx=50))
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
