import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from modules.model_specs import ORDER
from modules.result_manager import load_all_saved_results
from modules.stat_tests import diebold_mariano_basic
from modules.ui import require, setup_page

setup_page("7 · Kiểm định Thống kê DM", icon="")
st.title("Trang 7 · Kiểm định Thống kê So sánh Mô hình (Diebold–Mariano)")

RESULTS_DIR = Path("data/results")

GROUP_MAP = {
    "VAR": "Chỉ dùng nội sinh (Y)",
    "LSTM": "Chỉ dùng nội sinh (Y)",
    "DeepVAR": "Chỉ dùng nội sinh (Y)",
    "VARX": "Nội sinh (Y) + Ngoại sinh (X)",
    "DeepVARX": "Nội sinh (Y) + Ngoại sinh (X)",
    "DeepVARX_ImpNoise": "Nội sinh (Y) + Ngoại sinh (X)",
    "Naive (Random Walk)": "Tham chiếu cơ sở",
}


def _results_signature() -> tuple:
    sig = []
    for m in ORDER:
        p = RESULTS_DIR / f"predictions_{m}.csv"
        sig.append((m, p.stat().st_mtime if p.exists() else 0))
    return tuple(sig)


def _load_trained_forecasts() -> pd.DataFrame:
    """Nạp dự báo của các mô hình đã huấn luyện từ data/results/ hoặc session_state."""
    frames = []
    res_state = st.session_state.get("results") or {}
    if not res_state:
        res_state = load_all_saved_results()
        if res_state:
            st.session_state["results"] = res_state

    for m in ORDER:
        pred_path = RESULTS_DIR / f"predictions_{m}.csv"
        df_m = None
        if pred_path.exists():
            df_m = pd.read_csv(pred_path)
        elif m in res_state and isinstance(res_state[m].get("pred"), pd.DataFrame) and not res_state[m]["pred"].empty:
            df_m = res_state[m]["pred"].copy()

        if df_m is not None and {"date", "province", "y_true", "y_pred"}.issubset(df_m.columns):
            df_m = df_m.copy()
            if "is_observed" in df_m.columns:
                df_m = df_m[df_m["is_observed"].astype(bool)]
            df_m["date"] = pd.to_datetime(df_m["date"])
            df_m["model"] = m
            cols_keep = ["date", "province", "model", "y_true", "y_pred"]
            if "y_prev" in df_m.columns:
                cols_keep.append("y_prev")
            frames.append(df_m[cols_keep])

    if not frames:
        return pd.DataFrame()

    all_df = pd.concat(frames, ignore_index=True)

    if "y_prev" in all_df.columns:
        naive_base = (
            all_df.dropna(subset=["y_true", "y_prev"])
            .drop_duplicates(subset=["date", "province"])
            [["date", "province", "y_true", "y_prev"]]
            .copy()
        )
        if not naive_base.empty:
            naive_base["model"] = "Naive (Random Walk)"
            naive_base["y_pred"] = naive_base["y_prev"]
            all_df = pd.concat(
                [all_df[["date", "province", "model", "y_true", "y_pred"]],
                 naive_base[["date", "province", "model", "y_true", "y_pred"]]],
                ignore_index=True,
            )
    return all_df.sort_values(["province", "date", "model"]).reset_index(drop=True)


@st.cache_data(show_spinner="Đang tính kiểm định Diebold–Mariano theo từng tỉnh…")
def compute_dm_tables(fc_df: pd.DataFrame, _sig: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tính bảng sai số theo tỉnh và kiểm định Diebold–Mariano cơ bản cho từng cặp mô hình theo từng tỉnh."""
    if fc_df.empty:
        return pd.DataFrame(), pd.DataFrame()

    err_df = fc_df.copy()
    err_df["err"] = err_df["y_true"] - err_df["y_pred"]
    err_df["sq_err"] = err_df["err"] ** 2
    err_df["abs_err"] = err_df["err"].abs()
    prov_metrics = err_df.groupby(["province", "model"], as_index=False).agg(
        n_obs=("err", "count"),
        mse=("sq_err", "mean"),
        mae=("abs_err", "mean"),
    )
    prov_metrics["rmse"] = np.sqrt(prov_metrics["mse"])

    provinces = sorted(fc_df["province"].unique())
    models_present = [m for m in ORDER + ["Naive (Random Walk)"] if m in fc_df["model"].unique()]

    rows = []
    for prov in provinces:
        sub_p = fc_df[fc_df["province"] == prov]
        piv_pred = sub_p.pivot_table(index="date", columns="model", values="y_pred", aggfunc="first")
        piv_true = sub_p.groupby("date")["y_true"].first()

        for loss_fn in ("mse", "mae"):
            for ma, mb in itertools.combinations(models_present, 2):
                if ma not in piv_pred.columns or mb not in piv_pred.columns:
                    continue
                aligned = pd.concat(
                    [piv_true.rename("y"), piv_pred[ma].rename("a"), piv_pred[mb].rename("b")],
                    axis=1,
                ).dropna()
                if len(aligned) < 10:
                    continue

                res = diebold_mariano_basic(
                    aligned["y"].to_numpy(),
                    aligned["a"].to_numpy(),
                    aligned["b"].to_numpy(),
                    loss_func=loss_fn,
                )
                better = "Equal"
                if res["mean_diff"] > 1e-12:
                    better = ma
                elif res["mean_diff"] < -1e-12:
                    better = mb

                rows.append({
                    "province": prov,
                    "loss_function": loss_fn,
                    "model_a": ma,
                    "model_b": mb,
                    "n_observations": int(res["n"]),
                    "mean_loss_a": float(res["mean_loss_a"]),
                    "mean_loss_b": float(res["mean_loss_b"]),
                    "mean_loss_diff": float(res["mean_diff"]),
                    "dm_stat": float(res["dm_stat"]),
                    "p_value": float(res["p_value"]),
                    "is_significant": bool(pd.notna(res["p_value"]) and res["p_value"] < 0.05),
                    "better_by_loss": better,
                })

    return prov_metrics, pd.DataFrame(rows)


fc_all = _load_trained_forecasts()
if fc_all.empty:
    require(["results"], "Chưa có kết quả mô hình đã huấn luyện. Hãy huấn luyện các mô hình ở **Trang 5** trước.")
    st.stop()

sig = _results_signature()
prov_metrics_df, dm_df = compute_dm_tables(fc_all, sig)

if dm_df.empty:
    st.warning("Cần ít nhất 2 mô hình đã huấn luyện (từ Trang 5) để thực hiện kiểm định Diebold–Mariano.")
    st.stop()

models_avail = [m for m in ORDER + ["Naive (Random Walk)"] if m in fc_all["model"].unique()]
trained_only = [m for m in ORDER if m in fc_all["model"].unique()]
missing_models = [m for m in ORDER if m not in fc_all["model"].unique()]
if missing_models:
    st.info("Chưa có kết quả huấn luyện cho: " + ", ".join(missing_models) + ".")

avail_provinces = sorted(fc_all["province"].unique().tolist())
dates_all = pd.to_datetime(fc_all["date"])
n_obs_dyn = int(dates_all.nunique())
date_range_str = f"{dates_all.min():%d/%m/%Y} – {dates_all.max():%d/%m/%Y}"
n_pairs_per_group = len(models_avail) * (len(models_avail) - 1) // 2

st.caption(
    f"Kiểm định Diebold–Mariano theo từng tỉnh trên tập kiểm thử ({n_obs_dyn:,} ngày: {date_range_str})."
)

with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Mô hình đối chiếu", f"{len(trained_only)} mô hình + Naive")
    c2.metric("Số cặp mỗi tỉnh", f"{n_pairs_per_group} cặp")
    c3.metric("Số ngày kiểm thử", f"{n_obs_dyn:,} ngày")
    c4.metric("Khu vực", f"{len(avail_provinces)} tỉnh")


def fmt_p_val(p):
    if pd.isna(p) or p != p:
        return "–"
    if p < 0.0001:
        return "< 0.0001"
    return f"{p:.4f}"


def get_prov_model_err(prov: str, model_name: str) -> tuple[float, float]:
    sub = prov_metrics_df[(prov_metrics_df["province"] == prov) & (prov_metrics_df["model"] == model_name)]
    if not sub.empty:
        return float(sub["rmse"].iloc[0]), float(sub["mae"].iloc[0])
    return np.nan, np.nan


def get_pair_row(prov: str, loss_fn: str, ma: str, mb: str) -> dict | None:
    sub = dm_df[
        (dm_df["province"] == prov) &
        (dm_df["loss_function"] == loss_fn) &
        (((dm_df["model_a"] == ma) & (dm_df["model_b"] == mb)) |
         ((dm_df["model_a"] == mb) & (dm_df["model_b"] == ma)))
    ]
    if sub.empty:
        return None
    r = sub.iloc[0].to_dict()
    if r["model_a"] != ma:
        r["dm_stat"] = -r["dm_stat"]
        r["mean_loss_diff"] = -r["mean_loss_diff"]
        r["mean_loss_a"], r["mean_loss_b"] = r["mean_loss_b"], r["mean_loss_a"]
        r["model_a"], r["model_b"] = ma, mb
    return r


tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Tổng quan & Xếp hạng",
    "2. So sánh trực tiếp 2 mô hình",
    "3. Ma trận so sánh các cặp",
    "4. Kiểm định DM Chính thức (HAC + HLN)",
    "5. Xuất dữ liệu báo cáo",
])

# =============================================================================== TAB 1
with tab1:
    st.subheader("1. Tổng quan và Xếp hạng theo tỉnh")
    st.caption("Sai số và kiểm định Diebold–Mariano (DM) tính riêng cho từng tỉnh, đối chiếu với Naive (Random Walk). Thống kê DM > 0 cho thấy sai số thấp hơn Naive.")

    t1_c1, t1_c2 = st.columns(2)
    prov_choice = t1_c1.selectbox("Khu vực đánh giá", avail_provinces, key="tab1_prov")
    loss_choice = t1_c2.selectbox("Hàm mất mát", ["mse", "mae"],
                                  format_func=lambda x: "Sai số bình phương (MSE)" if x == "mse" else "Sai số tuyệt đối (MAE)",
                                  key="tab1_loss")

    naive_rmse, naive_mae = get_prov_model_err(prov_choice, "Naive (Random Walk)")
    base_val = naive_rmse if loss_choice == "mse" else naive_mae

    t1_rows = [{
        "Mô hình": "Naive (Random Walk)",
        "Nhóm đầu vào": GROUP_MAP["Naive (Random Walk)"],
        "RMSE (VNĐ/kg)": naive_rmse,
        "MAE (VNĐ/kg)": naive_mae,
        "Chênh lệch so với Naive": 0.0,
        "Mức giảm sai số (%)": 0.0,
        "Thống kê DM": "–",
        "p-value (DM)": "–",
        "Kết luận kiểm định (α = 0.05)": "Mô hình cơ sở",
    }]

    for m_name in trained_only:
        m_rmse, m_mae = get_prov_model_err(prov_choice, m_name)
        cur_val = m_rmse if loss_choice == "mse" else m_mae
        diff_val = base_val - cur_val if pd.notna(base_val) and pd.notna(cur_val) else np.nan
        pct_gain = (diff_val / base_val) * 100 if pd.notna(diff_val) and base_val else np.nan

        pr = get_pair_row(prov_choice, loss_choice, m_name, "Naive (Random Walk)")
        if pr is not None:
            dm_str = f"{pr['dm_stat']:+.3f}"
            p_str = fmt_p_val(pr["p_value"])
            if pr["is_significant"]:
                sig_lvl = "p < 0.01" if pr["p_value"] < 0.01 else "p < 0.05"
                verdict = f"Sai số thấp hơn có ý nghĩa ({sig_lvl})" if pr["dm_stat"] > 0 else f"Sai số cao hơn ({sig_lvl})"
            else:
                verdict = "Chưa đủ bằng chứng khác biệt (p ≥ 0.05)"
        else:
            dm_str = p_str = "–"
            verdict = "–"

        t1_rows.append({
            "Mô hình": m_name,
            "Nhóm đầu vào": GROUP_MAP.get(m_name, "Khác"),
            "RMSE (VNĐ/kg)": m_rmse,
            "MAE (VNĐ/kg)": m_mae,
            "Chênh lệch so với Naive": diff_val,
            "Mức giảm sai số (%)": pct_gain,
            "Thống kê DM": dm_str,
            "p-value (DM)": p_str,
            "Kết luận kiểm định (α = 0.05)": verdict,
        })

    t1_df = pd.DataFrame(t1_rows)
    t1_df = t1_df.sort_values("Mức giảm sai số (%)", ascending=False).reset_index(drop=True)
    t1_df.insert(0, "Hạng", [f"Hạng {i+1}" if r["Mô hình"] != "Naive (Random Walk)" else "Cơ sở" for i, r in t1_df.iterrows()])

    def _hl_target_models_t1(row):
        if row["Mô hình"] == "DeepVARX_ImpNoise":
            return ["background-color: #eaf4ee; font-weight: 600"] * len(row)
        if row["Mô hình"] == "DeepVARX":
            return ["background-color: #eaf2fb; font-weight: 600"] * len(row)
        return [""] * len(row)

    st.dataframe(
        t1_df.style.apply(_hl_target_models_t1, axis=1).format({
            "RMSE (VNĐ/kg)": "{:,.1f}",
            "MAE (VNĐ/kg)": "{:,.1f}",
            "Chênh lệch so với Naive": "{:+,.1f}",
            "Mức giảm sai số (%)": "{:+.1f}%",
        }, na_rep="–"),
        width="stretch",
        hide_index=True,
    )

    for target_m in ("DeepVARX_ImpNoise", "DeepVARX"):
        dvx_row = t1_df[t1_df["Mô hình"] == target_m]
        if not dvx_row.empty:
            r0 = dvx_row.iloc[0]
            m_lbl = "RMSE" if loss_choice == "mse" else "MAE"
            m_col = "RMSE (VNĐ/kg)" if loss_choice == "mse" else "MAE (VNĐ/kg)"
            st.caption(
                f"{target_m} ({prov_choice}): **{r0['Hạng']}** · {m_lbl} = {r0[m_col]:,.1f} VNĐ/kg "
                f"({r0['Mức giảm sai số (%)']:+.1f}% so với Naive) · {r0['Kết luận kiểm định (α = 0.05)']}."
            )

    plot_df = t1_df[t1_df["Mô hình"] != "Naive (Random Walk)"].sort_values("Mức giảm sai số (%)", ascending=True).copy()
    plot_df["Nhóm hiển thị"] = np.where(
        plot_df["Mô hình"] == "DeepVARX_ImpNoise",
        "DeepVARX_ImpNoise",
        np.where(plot_df["Mô hình"] == "DeepVARX", "DeepVARX", plot_df["Nhóm đầu vào"]),
    )
    bar_colors = {
        "DeepVARX_ImpNoise": "#15803d",
        "DeepVARX": "#1d4ed8",
        "Nội sinh (Y) + Ngoại sinh (X)": "#60a5fa",
        "Chỉ dùng nội sinh (Y)": "#94a3b8",
    }
    fig_bar = px.bar(
        plot_df,
        x="Mức giảm sai số (%)",
        y="Mô hình",
        color="Nhóm hiển thị",
        orientation="h",
        color_discrete_map=bar_colors,
        labels={"Mức giảm sai số (%)": "Mức giảm sai số so với Naive (%)", "Mô hình": "Mô hình", "Nhóm hiển thị": "Phân nhóm"},
        height=360,
    )
    fig_bar.add_vline(x=0.0, line_dash="dash", line_color="black")
    fig_bar.update_layout(
        margin=dict(t=60, b=25, l=10, r=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    st.plotly_chart(fig_bar, width="stretch")

# =============================================================================== TAB 2
with tab2:
    st.subheader("2. So sánh Trực tiếp Giữa 2 Mô hình")

    c_m1, c_m2, c_prov, c_loss = st.columns([3, 3, 2, 2])
    def_m1 = models_avail.index("DeepVARX_ImpNoise") if "DeepVARX_ImpNoise" in models_avail else (models_avail.index("DeepVARX") if "DeepVARX" in models_avail else 0)
    m1_pick = c_m1.selectbox("Mô hình 1", models_avail, index=def_m1)
    remain_names = [m for m in models_avail if m != m1_pick]
    def_m2 = remain_names.index("VARX") if "VARX" in remain_names else (remain_names.index("DeepVARX") if "DeepVARX" in remain_names else 0)
    m2_pick = c_m2.selectbox("Mô hình 2 (Đối chứng)", remain_names, index=def_m2)
    prov_pick = c_prov.selectbox("Khu vực", avail_provinces, key="tab2_prov")
    loss_pick = c_loss.selectbox("Hàm mất mát", ["mse", "mae"],
                                 format_func=lambda x: "Bình phương (MSE)" if x == "mse" else "Tuyệt đối (MAE)",
                                 key="tab2_loss")

    pr = get_pair_row(prov_pick, loss_pick, m1_pick, m2_pick)
    rmse1, mae1 = get_prov_model_err(prov_pick, m1_pick)
    rmse2, mae2 = get_prov_model_err(prov_pick, m2_pick)

    with st.container(border=True):
        col1, col_center, col2 = st.columns([3, 4, 3])

        with col1:
            st.markdown(f"**{m1_pick}**")
            st.caption(f"{GROUP_MAP.get(m1_pick, 'Khác')} · {prov_pick}")
            st.metric("RMSE", f"{rmse1:,.1f} VNĐ/kg" if pd.notna(rmse1) else "–")
            st.metric("MAE", f"{mae1:,.1f} VNĐ/kg" if pd.notna(mae1) else "–")

        with col2:
            st.markdown(f"**{m2_pick}**")
            st.caption(f"{GROUP_MAP.get(m2_pick, 'Khác')} · {prov_pick}")
            st.metric("RMSE", f"{rmse2:,.1f} VNĐ/kg" if pd.notna(rmse2) else "–")
            st.metric("MAE", f"{mae2:,.1f} VNĐ/kg" if pd.notna(mae2) else "–")

        with col_center:
            st.markdown("**Kiểm định Diebold–Mariano (DM)**")
            if pr is not None:
                dm_stat = pr["dm_stat"]
                p_val = pr["p_value"]
                n_obs_pair = int(pr["n_observations"])

                val1 = rmse1 if loss_pick == "mse" else mae1
                val2 = rmse2 if loss_pick == "mse" else mae2
                loss_label = "RMSE" if loss_pick == "mse" else "MAE"
                diff_show = val2 - val1

                if pd.isna(diff_show) or abs(diff_show) < 1e-4:
                    lead_txt = f"Sai số {loss_label} của hai mô hình tương đương nhau."
                elif diff_show > 0:
                    pct = (diff_show / val2) * 100
                    lead_txt = f"**{m1_pick}** thấp hơn **{m2_pick}** {abs(diff_show):,.1f} VNĐ/kg ({pct:.1f}% {loss_label})."
                else:
                    pct = (-diff_show / val1) * 100
                    lead_txt = f"**{m2_pick}** thấp hơn **{m1_pick}** {abs(diff_show):,.1f} VNĐ/kg ({pct:.1f}% {loss_label})."

                s_col1, s_col2 = st.columns(2)
                s_col1.metric("Thống kê DM", f"{dm_stat:+.3f}", help=f"T = {n_obs_pair} ngày; DM > 0 nghĩa là {m1_pick} có sai số thấp hơn.")
                s_col2.metric("p-value (2 phía)", fmt_p_val(p_val))

                if p_val < 0.05:
                    st.info(f"{lead_txt}\n\nBác bỏ H₀ ở mức α = 0.05 (p = {fmt_p_val(p_val)} < 0.05).")
                else:
                    st.info(f"{lead_txt}\n\nChưa đủ bằng chứng bác bỏ H₀ ở mức α = 0.05 (p = {fmt_p_val(p_val)} ≥ 0.05).")
            else:
                st.info("Chưa có dữ liệu kiểm định cho cặp mô hình này.")

    sub_fa = fc_all[(fc_all["model"] == m1_pick) & (fc_all["province"] == prov_pick)].sort_values("date")
    sub_fb = fc_all[(fc_all["model"] == m2_pick) & (fc_all["province"] == prov_pick)].sort_values("date")
    if not sub_fa.empty and not sub_fb.empty:
        fig_lines = go.Figure()
        fig_lines.add_trace(go.Scatter(x=sub_fa["date"], y=sub_fa["y_true"], name="Giá thực tế", line=dict(color="black", width=2)))
        fig_lines.add_trace(go.Scatter(x=sub_fa["date"], y=sub_fa["y_pred"], name=m1_pick, line=dict(color="#1f77b4", width=1.5)))
        fig_lines.add_trace(go.Scatter(x=sub_fb["date"], y=sub_fb["y_pred"], name=m2_pick, line=dict(color="#ff7f0e", width=1.5, dash="dash")))
        fig_lines.update_layout(
            title=f"Đường dự báo: {m1_pick} vs {m2_pick} ({prov_pick})",
            yaxis_title="VNĐ/kg",
            height=380,
            margin=dict(t=48, b=25),
            hovermode="x unified",
        )
        st.plotly_chart(fig_lines, width="stretch")

# =============================================================================== TAB 3
with tab3:
    st.subheader("3. Ma trận So sánh các Cặp Mô hình theo Tỉnh")
    st.caption("Tam giác dưới: thống kê DM (hàng trừ cột; dương = hàng tốt hơn cột) · Tam giác trên: p-value DM (* p < 0.10, ** p < 0.05, *** p < 0.01).")

    m3_col1, m3_col2 = st.columns(2)
    t3_prov = m3_col1.selectbox("Khu vực", avail_provinces, key="tab3_prov")
    t3_loss = m3_col2.selectbox("Hàm mất mát", ["mse", "mae"], key="tab3_loss")

    mat_models = list(models_avail)
    mat_stat = pd.DataFrame(index=mat_models, columns=mat_models, data="")
    mat_p_num = pd.DataFrame(index=mat_models, columns=mat_models, data=np.nan)

    for i, ma in enumerate(mat_models):
        for j, mb in enumerate(mat_models):
            if i == j:
                mat_stat.loc[ma, mb] = "–"
                mat_p_num.loc[ma, mb] = 1.0
            else:
                pair = get_pair_row(t3_prov, t3_loss, ma, mb)
                if pair is not None:
                    use_p = pair["p_value"]
                    if i > j:
                        mat_stat.loc[ma, mb] = f"{pair['dm_stat']:+.2f}"
                        mat_p_num.loc[ma, mb] = use_p
                    else:
                        star = " ***" if use_p < 0.01 else (" **" if use_p < 0.05 else (" *" if use_p < 0.1 else ""))
                        mat_stat.loc[ma, mb] = fmt_p_val(use_p) + star
                        mat_p_num.loc[ma, mb] = use_p

    def _hl_mat_deepvarx(df_mat):
        styles = pd.DataFrame("", index=df_mat.index, columns=df_mat.columns)
        for key_m, bg in (("DeepVARX", "#eaf2fb"), ("DeepVARX_ImpNoise", "#eaf4ee")):
            if key_m in styles.index:
                styles.loc[key_m, :] = f"background-color: {bg}; font-weight: 600"
            if key_m in styles.columns:
                styles.loc[:, key_m] = f"background-color: {bg}; font-weight: 600"
        return styles

    st.dataframe(mat_stat.style.apply(_hl_mat_deepvarx, axis=None), width="stretch")

    fig_heatmap = px.imshow(
        mat_p_num.values,
        x=mat_models,
        y=mat_models,
        color_continuous_scale="Blues_r",
        labels=dict(x="Mô hình B", y="Mô hình A", color="p-value"),
        title=f"Bản đồ nhiệt p-value Diebold–Mariano ({t3_prov})",
    )
    fig_heatmap.update_layout(height=420, margin=dict(t=48, b=60))
    st.plotly_chart(fig_heatmap, width="stretch")

# =============================================================================== TAB 4
with tab4:
    st.subheader("4. Kiểm định Diebold–Mariano Chính thức (Newey–West HAC + HLN)")
    dm_hac_path = RESULTS_DIR / "dm_tests.csv"
    if dm_hac_path.exists():
        st.caption(
            "Kiểm định Diebold–Mariano (Newey–West HAC + HLN) trên chuỗi mất mát trung bình theo ngày "
            "của `DeepVARX` và `DeepVARX_ImpNoise` đối chiếu với các mô hình còn lại (`hln_stat < 0` nghĩa là Mô hình A có mất mát thấp hơn Mô hình B)."
        )
        v3_df = pd.read_csv(dm_hac_path)
        loss_opts = [x for x in ("MSE", "MAE", "Joint_NLL", "Energy_Score") if x in v3_df["loss"].unique()]
        loss_pick_v3 = st.selectbox("Hàm mất mát", loss_opts, key="v3_dm_loss")
        sub_v3 = v3_df[v3_df["loss"] == loss_pick_v3].copy()
        sub_v3["p_fmt"] = sub_v3["p_two_sided"].apply(fmt_p_val)
        sub_v3["sig_5pct"] = sub_v3["p_two_sided"] < 0.05
        st.dataframe(
            sub_v3[[
                "model_a", "model_b", "n_days", "hac_lag",
                "mean_loss_a", "mean_loss_b", "mean_diff_a_minus_b", "hln_stat", "p_fmt", "sig_5pct", "better",
            ]].rename(columns={
                "model_a": "Mô hình A",
                "model_b": "Mô hình B",
                "n_days": "Số ngày",
                "hac_lag": "HAC lag",
                "mean_loss_a": "Loss TB (A)",
                "mean_loss_b": "Loss TB (B)",
                "mean_diff_a_minus_b": "Chênh lệch d̄ (A - B)",
                "hln_stat": "HLN-DM stat",
                "p_fmt": "p-value (2 phía)",
                "sig_5pct": "Ý nghĩa (p < 0.05)",
                "better": "Mô hình tốt hơn",
            }).style.format({
                "Loss TB (A)": "{:,.2f}",
                "Loss TB (B)": "{:,.2f}",
                "Chênh lệch d̄ (A - B)": "{:+,.2f}",
                "HLN-DM stat": "{:+.3f}",
            }),
            width="stretch",
            hide_index=True,
        )
    else:
        st.info("Chưa có tệp `data/results/dm_tests.csv`.")

# =============================================================================== TAB 5
with tab5:
    st.subheader("5. Tải xuống Dữ liệu Kết quả")
    d1, d2 = st.columns(2)
    d1.download_button(
        f"Tải bảng kết quả kiểm định DM ({len(dm_df):,} dòng)",
        data=dm_df.to_csv(index=False).encode("utf-8-sig"),
        file_name="dm_evaluation_results.csv",
        mime="text/csv",
        width="stretch",
    )
    d2.download_button(
        f"Tải dữ liệu dự báo hợp nhất ({len(fc_all):,} dòng)",
        data=fc_all.to_csv(index=False).encode("utf-8-sig"),
        file_name="all_trained_forecasts.csv",
        mime="text/csv",
        width="stretch",
    )
