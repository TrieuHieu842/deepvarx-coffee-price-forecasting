import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import modules.dispatcher
import modules.result_manager

from modules.benchmark_reports import MAIN_LAG_DIRECTION, MAIN_LAG_LABEL, SCENARIOS
from modules.model_specs import ORDER, PROFILES, allocation
from modules.project_paths import BENCHMARKS_PQ_DIR
from modules.simple_return_runner import (
    DEFAULT_SEEDS,
    is_canonical_selection,
    run_official_model_simple_return,
)
from modules.ui import require, setup_page

setup_page("5 · Đặc tả mô hình & Huấn luyện")
st.title("Trang 5 · Đặc tả mô hình & Huấn luyện")

BEST_HP_PATH = Path("data/processed/best_hyperparams.json")
RESULTS_DIR = Path("data/results")


def _try_auto_load_processed():
    if any(k not in st.session_state or st.session_state[k] is None for k in ["packages", "pkg_meta", "base_set", "ext_set"]):
        pk_saved, meta_saved = modules.dispatcher.load_saved_packages()
        if pk_saved is not None and meta_saved is not None:
            st.session_state["packages"] = pk_saved
            st.session_state["pkg_meta"] = meta_saved
            st.session_state["base_set"] = meta_saved.get("base", [])
            st.session_state["ext_set"] = meta_saved.get("ext", [])
            st.session_state["target"] = meta_saved.get("target", "price_dak_lak")
            st.session_state["endog_cols"] = meta_saved.get("endog_cols", [])
            st.session_state["train_end"] = meta_saved.get("train_end")
            st.session_state["d"] = meta_saved.get("d", 1)
            st.session_state["base_model"] = meta_saved.get("base_model", "VAR")
            st.session_state["export_paths"] = meta_saved.get("paths", {})


def _try_auto_load_results():
    if not st.session_state.get("results"):
        loaded = modules.result_manager.load_all_saved_results()
        if loaded:
            st.session_state["results"] = loaded


def _load_validated_hps() -> dict:
    if BEST_HP_PATH.exists():
        try:
            with open(BEST_HP_PATH, "r", encoding="utf-8") as fp:
                return json.load(fp)
        except Exception:
            return {}
    return {}


_try_auto_load_processed()
_try_auto_load_results()

require(["packages", "pkg_meta", "base_set", "ext_set"],
        "Cần hoàn tất Trang 1–4 trước khi huấn luyện.")

pk, meta = st.session_state["packages"], st.session_state["pkg_meta"]
target, date_col = meta["target"], meta["date_col"]
train_end = meta["train_end"]
base_set, ext_set = meta["base"], meta["ext"]
endog_list = meta.get("endog_cols") or [target]
endog_labels = meta.get("endog_labels") or {c: c for c in endog_list}

try:
    import torch  # noqa: F401
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

best_bundle = _load_validated_hps()
best_models = best_bundle.get("models", {})
seeds_official = best_bundle.get("seeds", DEFAULT_SEEDS)
l_max_official = int(best_bundle.get("l_max", 20))

name = st.selectbox("Chọn mô hình", ORDER)
prof, alloc = PROFILES[name], allocation(name, base_set, ext_set, endog_cols=endog_list, mode="wide")
is_linear = prof["family"] == "linear"
exog_selected = [c for c in (ext_set or base_set) if c not in endog_list]
exog_effective = exog_selected if name in ("VARX", "DeepVARX", "DeepVARX_ImpNoise") else []
is_canon = is_canonical_selection(name, endog_list, exog_effective, train_end)
rank_eff = 0 if len(endog_list) <= 1 else min(int(best_models.get(name, {}).get("rank", 2)), len(endog_list))

# =============================================================================== KHỐI 1
with st.expander("Thông tin kiến trúc", expanded=False):
    st.markdown(f"### {prof['title']}")
    for eq in prof["latex"]:
        st.latex(eq)
    a, b = st.columns(2)
    with a:
        st.markdown("**Công dụng**")
        st.write(prof["use"])
        st.markdown("**Ưu điểm**")
        st.markdown("\n".join(f"- {x}" for x in prof["pros"]))
    with b:
        st.markdown("**Nhược điểm**")
        st.markdown("\n".join(f"- {x}" for x in prof["cons"]))
        st.markdown("**Dữ liệu đầu vào (Simple Return)**")
        st.write(alloc["label"])
        feats_info = [f"{endog_labels.get(f, f)} (Y)" for f in endog_list]
        exog_info = [f + " (X)" for f in alloc["feats"] if f not in endog_list]
        st.caption(f"Đa tỉnh đồng thời ({len(endog_list)} tỉnh) · Biến: " + ", ".join(feats_info + exog_info))
    st.caption(f"Cơ chế ước lượng: {prof['impl']}")

# =============================================================================== KHỐI 2 (Siêu tham số khóa RO-CV hoặc Chế độ Linh hoạt)
st.subheader("Cấu hình")
hp_locked = best_models.get(name, {})
scenario_blocked = False
scenario = st.session_state.get("locked_dl_scenario") or "shared_tuned"
direction = MAIN_LAG_DIRECTION
run_id_display = None

if is_linear:
    benchmark_dir = BENCHMARKS_PQ_DIR / f"{scenario}_{direction}"
    try:
        manifest = json.loads((benchmark_dir / "run_manifest.json").read_text(encoding="utf-8"))
        configs = json.loads((benchmark_dir / "locked_configs.json").read_text(encoding="utf-8"))
        hp_locked = configs[name]
        run_id_display = manifest.get("run_id")
    except (OSError, ValueError, KeyError) as exc:
        st.warning(f"Chưa nạp được cấu hình tuyến tính từ hồ sơ benchmark ({exc}); dùng cấu hình mặc định.")
else:
    locked = st.session_state.get("locked_dl_scenario")
    scenario = locked
    confirm = False
    if locked is None and name == "LSTM":
        scenario = st.selectbox(
            "Trường hợp siêu tham số", list(SCENARIOS), index=0,
            format_func=SCENARIOS.__getitem__, key="dl_scenario_choice",
        )
        confirm = st.button("Xác nhận và khóa trường hợp", disabled=not is_canon)
    elif locked is None:
        st.info("Chọn và xác nhận trường hợp ở LSTM trước khi huấn luyện mô hình này.")
    else:
        st.selectbox(
            "Trường hợp siêu tham số", list(SCENARIOS),
            index=list(SCENARIOS).index(locked),
            format_func=SCENARIOS.__getitem__,
            key="dl_scenario_locked_display", disabled=True,
        )

    if scenario is not None:
        benchmark_dir = BENCHMARKS_PQ_DIR / f"{scenario}_{direction}"
        try:
            manifest = json.loads((benchmark_dir / "run_manifest.json").read_text(encoding="utf-8"))
            configs = json.loads((benchmark_dir / "locked_configs.json").read_text(encoding="utf-8"))
            scores = pd.read_csv(benchmark_dir / "benchmark.csv")
            deep_models = ("LSTM", "DeepVAR", "DeepVARX", "DeepVARX_ImpNoise")
            if (
                manifest["dl_scenario"] != scenario
                or manifest.get("lag_direction") != direction
                or not all(model in scores["model"].values and configs[model]["fixed_epochs"] for model in deep_models)
            ):
                raise ValueError("Thiếu kết quả hoặc cấu hình đã khóa.")
            hp_locked = configs[name]
            rank_eff = min(int(hp_locked.get("rank", 2)), len(endog_list))
            run_id_display = manifest.get("run_id")
            if confirm:
                st.session_state["locked_dl_scenario"] = scenario
                st.rerun()
        except (OSError, ValueError, KeyError) as exc:
            st.error(f"Không đọc được trường hợp đã chạy: {exc}")
            scenario = None

    if not is_canon:
        st.info("Dùng bộ dữ liệu, biến và mốc Train chuẩn để huấn luyện theo trường hợp đã khóa.")
    scenario_blocked = locked is None or scenario is None or not is_canon

hp = dict(hp_locked)
if is_linear:
    exog_actual = [f for f in alloc["feats"] if f not in endog_list]
    has_x = bool(exog_actual)
    p_fixed = int(hp_locked.get("p", 2 if name == "VAR" else 4))
    q_fixed = int(hp_locked.get("q", 0 if not has_x else 1)) if has_x else 0
    trend_fixed = str(hp_locked.get("trend", "c"))

    if is_canon:
        q1, q2, q3 = st.columns(3)
        hp["p"] = int(q1.number_input("Bậc trễ p (của Y)", 1, 20, value=p_fixed, disabled=True, key=f"locked_p_{name}_{direction}"))
        hp["q"] = int(q2.number_input("Bậc trễ q (của X)", 0, 10, value=q_fixed, disabled=True, key=f"locked_q_{name}_{direction}"))
        q3.text_input("Trend / Chế độ trễ X", value=f"trend='{trend_fixed}' · past_only" if has_x else f"trend='{trend_fixed}'", disabled=True, key=f"locked_tr_{name}_{direction}")
    else:
        q1, q2, q3 = st.columns(3)
        q1.text_input("Bậc trễ p (của Y)", value="Tự động chọn (5-Fold RO-CV)", disabled=True, key=f"dyn_p_{name}")
        q2.text_input("Bậc trễ q (của X)", value="Tự động chọn (q ≥ 1)" if has_x else "0 (Không dùng X)", disabled=True, key=f"dyn_q_{name}")
        q3.text_input("Trend / Chế độ trễ X", value=f"trend='{trend_fixed}' · past_only" if has_x else f"trend='{trend_fixed}'", disabled=True, key=f"dyn_tr_{name}")
else:
    hp_widget_scope = f"{name}_{scenario}_{direction}"
    p_fixed = int(hp_locked.get("p", hp_locked.get("seq_len", 2)))
    q_fixed = int(hp_locked.get("q", 0))
    seq_fixed = int(hp_locked.get("seq_len", max(p_fixed, q_fixed) if q_fixed > 0 else p_fixed))
    hidden_fixed = int(hp_locked.get("hidden", 16 if name == "LSTM" else 32))
    lr_fixed = float(hp_locked.get("lr", 1e-3))
    batch_fixed = int(hp_locked.get("batch", 32))
    epochs_display = int(hp_locked.get("epochs", 10)) if is_canon else int(hp_locked.get("dynamic_max_epochs", 60))
    rank_fixed = rank_eff
    dropout_fixed = float(hp_locked.get("dropout", 0.0 if name == "LSTM" else 0.1))
    use_imp = bool(hp_locked.get("use_imp_noise", name == "DeepVARX_ImpNoise"))
    hp["p"] = p_fixed
    hp["q"] = q_fixed
    hp["rank"] = rank_fixed

    p_col, q_col, sl_col = st.columns(3)
    p_col.number_input("Bậc trễ nội sinh p (Y)", 1, 30, value=p_fixed, disabled=True, key=f"locked_dl_p_{hp_widget_scope}")
    q_col.number_input("Bậc trễ ngoại sinh q (X)", 0, 30, value=q_fixed, disabled=True, key=f"locked_dl_q_{hp_widget_scope}")
    hp["seq_len"] = int(sl_col.number_input("Cửa sổ tensor max(p, q)", 1, 60, value=seq_fixed, disabled=True, key=f"locked_sl_{hp_widget_scope}"))

    c2, c3, c4 = st.columns(3)
    hp["hidden"] = int(c2.number_input("Hidden Size (H)", 8, 256, value=hidden_fixed, disabled=True, key=f"locked_hs_{hp_widget_scope}"))
    lr_label = "Learning Rate (AdamW · Constant)" if is_canon else "Learning Rate (AdamW · Plateau)"
    hp["lr"] = float(c3.text_input(lr_label, value=f"{lr_fixed:g}", disabled=True, key=f"locked_lr_{hp_widget_scope}"))
    hp["batch"] = int(c4.number_input("Batch Size", 8, 256, value=batch_fixed, disabled=True, key=f"locked_bs_{hp_widget_scope}"))

    e1, e2, e3, e4 = st.columns(4)
    hp["layers"] = int(e1.number_input("Số tầng LSTM", 1, 4, value=int(hp_locked.get("layers", 1)), disabled=True, key=f"locked_ly_{hp_widget_scope}"))
    ep_label = "Epochs cố định (RO-CV)" if is_canon else "Max Epochs (Early-Stopping)"
    ep_val = int(e2.number_input(ep_label, 1, 200, value=epochs_display, disabled=True, key=f"locked_ep_{hp_widget_scope}_{is_canon}"))
    if is_canon:
        hp["epochs"] = ep_val
    else:
        hp["dynamic_max_epochs"] = ep_val
    if name == "LSTM":
        e3.text_input("Hàm mất mát", value="Masked MSE", disabled=True, key=f"locked_loss_{hp_widget_scope}")
        e4.text_input("Kiến trúc", value=f"Standard LSTM · Dropout={dropout_fixed:g}", disabled=True, key=f"locked_ext_{hp_widget_scope}")
    elif use_imp:
        e3.text_input("Hàm mất mát", value="Faithful ImpNoise (InvVar MSE + (D + σ²_imp) NLL)", disabled=True, key=f"locked_obj_{hp_widget_scope}")
        e4.number_input("Low-Rank Covariance (r)", 0, 8, value=rank_fixed, disabled=True, key=f"locked_rk_{hp_widget_scope}_{rank_fixed}")
    else:
        e3.text_input("Hàm mất mát", value="Faithful (Masked MSE + Low-Rank NLL)", disabled=True, key=f"locked_obj_{hp_widget_scope}")
        e4.number_input("Low-Rank Covariance (r)", 0, 8, value=rank_fixed, disabled=True, key=f"locked_rk_{hp_widget_scope}_{rank_fixed}")

with st.expander("Bằng chứng lựa chọn bậc trễ (Chỉ trên Train)", expanded=False):
    if is_linear:
        ord_path = RESULTS_DIR / f"order_selection_{name}.csv"
        if ord_path.exists():
            ord_df = pd.read_csv(ord_path)
            st.dataframe(
                ord_df.style.format({
                    "rocv_rmse_mean": "{:,.2f}",
                    "rocv_mae_mean": "{:,.2f}",
                    "val15_rmse": "{:,.2f}",
                }, na_rep="–").highlight_min(subset=["rocv_rmse_mean"], color="#eaf4ee"),
                width="stretch",
                hide_index=True,
            )
        else:
            st.info(f"Chưa có tệp `order_selection_{name}.csv` trong `data/results/`.")
    else:
        ep_path = RESULTS_DIR / f"epoch_selection_{name}.csv"
        if ep_path.exists():
            ep_df = pd.read_csv(ep_path)
            ep_sum = ep_df.groupby("epoch", as_index=False)["validation_rmse"].agg(mean="mean", std="std")
            ep_sum.columns = ["Epoch", "RO-CV Val RMSE TB", "RO-CV Val RMSE Std"]
            c_ep1, c_ep2 = st.columns([1.2, 1.3])
            with c_ep1:
                st.dataframe(
                    ep_sum.style.format({
                        "RO-CV Val RMSE TB": "{:,.2f}",
                        "RO-CV Val RMSE Std": "{:,.2f}",
                    }, na_rep="–").highlight_min(subset=["RO-CV Val RMSE TB"], color="#eaf4ee"),
                    width="stretch",
                    hide_index=True,
                )
            with c_ep2:
                fig_ep_rc = go.Figure()
                fig_ep_rc.add_trace(go.Scatter(
                    x=ep_sum["Epoch"], y=ep_sum["RO-CV Val RMSE TB"],
                    mode="lines+markers", name="RO-CV Val RMSE TB", line=dict(color="#1d4ed8", width=2),
                ))
                best_row = ep_sum.loc[ep_sum["RO-CV Val RMSE TB"].idxmin()]
                fig_ep_rc.add_trace(go.Scatter(
                    x=[best_row["Epoch"]], y=[best_row["RO-CV Val RMSE TB"]],
                    mode="markers", marker=dict(color="#15803d", size=11), name=f"Khóa epoch={int(best_row['Epoch'])}",
                ))
                fig_ep_rc.update_layout(
                    height=240, margin=dict(t=32, b=28, l=10, r=10),
                    title=dict(text="RO-CV Validation RMSE theo Epoch", x=0, xanchor="left"),
                    xaxis_title="Epoch", yaxis_title="RMSE",
                )
                st.plotly_chart(fig_ep_rc, width="stretch")
        else:
            st.info(f"Chưa có tệp `epoch_selection_{name}.csv` trong `data/results/`.")

    if not TORCH_OK:
        st.error("Chưa cài PyTorch — chạy `pip install torch` để huấn luyện mô hình học sâu.")

def _build_session_raw_df(date_col: str) -> pd.DataFrame | None:
    clean_panel = st.session_state.get("df_clean_panel")
    if clean_panel is None or not isinstance(clean_panel, pd.DataFrame) or clean_panel.empty:
        return None
    df_out = clean_panel.copy()
    master = st.session_state.get("df_master")
    if isinstance(master, pd.DataFrame) and not master.empty and date_col in master.columns:
        flag_cols = [c for c in master.columns if (c.startswith("is_imputed") or c == "london_roll_unrecovered") and c not in df_out.columns]
        if flag_cols:
            m_flags = master[[date_col] + flag_cols].copy()
            m_flags[date_col] = pd.to_datetime(m_flags[date_col])
            df_out[date_col] = pd.to_datetime(df_out[date_col])
            df_out = df_out.merge(m_flags, on=date_col, how="left")
            for fc in flag_cols:
                df_out[fc] = df_out[fc].fillna(0).astype(int)
    return df_out


# =============================================================================== KHỐI 3
with st.container(border=True):
    st.subheader("Cửa sổ huấn luyện")
    blocked = scenario_blocked or (name in ("VARX", "DeepVARX", "DeepVARX_ImpNoise") and not exog_selected) or (not is_linear and not TORCH_OK)
    if name in ("VARX", "DeepVARX", "DeepVARX_ImpNoise") and not exog_selected:
        st.warning(f"Chưa có biến ngoại sinh nào được chọn ở Trang 4 cho {name}.")

    run = st.button(f"Khởi chạy Huấn luyện {name}", type="primary", disabled=blocked)
    bar = st.progress(0.0)
    status_line = st.empty()
    with st.expander("Nhật ký huấn luyện (Log)", expanded=False):
        term = st.empty()
    store = st.session_state.get("results") or {}
    prev = store.get(name)

if run:
    lines = []

    def log(msg: str):
        lines.append(msg)
        term.code("\n".join(lines[-25:]), language="text")

    def on_step(frac: float, msg: str):
        bar.progress(float(min(max(frac, 0.0), 1.0)))
        status_line.caption(f"Tiến độ: **{int(round(frac * 100))}%** — {msg}")

    cfg_tag = hp.get("config_id", "") if is_canon else f"Adaptive_{len(endog_list)}Y_{len(exog_effective)}X"
    log(f"$ train --model {name} --repr simple_return --mode {'canonical' if is_canon else 'adaptive'} --config {cfg_tag}")
    on_step(0.05, "Đang khởi tạo dữ liệu và cấu hình...")
    session_raw_df = _build_session_raw_df(date_col)
    out = run_official_model_simple_return(
        name=name,
        hp=hp,
        endog_cols=endog_list,
        exog_cols=exog_selected,
        endog_labels=endog_labels,
        date_col=date_col,
        train_end=train_end,
        l_max=l_max_official,
        raw_df=session_raw_df,
        y_levels=meta.get("y_levels"),
        pk=pk,
        meta=meta,
        seeds=seeds_official,
        progress_cb=log,
        step_cb=on_step,
    )
    on_step(1.0, f"Hoàn tất huấn luyện {name} trong {out['seconds']:.2f}s.")

    ss = out.get("seed_summary") or {}
    m = out["metrics"]
    n_obs_cells = int(ss.get("n_eval_obs_cells", 3556))
    if ss.get("n_seeds", 1) > 1:
        log(
            f"[done] Ensemble {ss['n_seeds']} seeds ({n_obs_cells:,} ô): RMSE={m['RMSE']:,.2f} · "
            f"MAE={m['MAE']:,.2f} · R2_ret={m['R2_ret']:+.4f} · Skill={m['Skill_RMSE (%)']:+.2f}% · "
            f"DA={m['Đúng hướng (%)']:.2f}% | Single-seed RMSE={ss['RMSE_mean']:,.2f} ± {ss['RMSE_std']:,.2f} · {out['seconds']:.1f}s"
        )
    else:
        log(
            f"[done] Masked OLS ({n_obs_cells:,} ô): RMSE={m['RMSE']:,.2f} · MAE={m['MAE']:,.2f} · "
            f"R2_ret={m['R2_ret']:+.4f} · Skill={m['Skill_RMSE (%)']:+.2f}% · DA={m['Đúng hướng (%)']:.2f}% · {out['seconds']:.2f}s"
        )

    pm_prob = out.get("prob_metrics") or {}
    if pm_prob:
        dim_k = int(pm_prob.get("target_dim", len(endog_list)))
        log(
            f"[probabilistic] Joint NLL ({dim_k}D)={pm_prob['Joint_NLL_4D']:.4f} · "
            f"Energy Score ({dim_k}D)={pm_prob['Energy_Score_4D']:,.2f} · Cov90={pm_prob['Coverage_90_pct']:.2f}%"
        )

    out["log"] = "\n".join(lines)
    store[name] = out
    st.session_state["results"] = store

    modules.result_manager.save_model_run(name, out, alloc_info=alloc, meta=meta)
    st.toast(f"Đã lưu kết quả của mô hình {name}.")
elif prev is not None:
    bar.progress(1.0)
    status_line.caption(f"Trạng thái: Đã có kết quả lưu sẵn của **{name}**.")
    term.code(prev["log"], language="text")
    m = prev["metrics"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("RMSE (VNĐ/kg)", f"{m['RMSE']:,.2f}")
    m2.metric("MAE (VNĐ/kg)", f"{m['MAE']:,.2f}")
    m3.metric("R² (lợi suất)", f"{m['R2_ret']:+.4f}")
    m4.metric("Đúng hướng (%)", f"{m.get('Đúng hướng (%)', np.nan):.2f}%")

# =============================================================================== CHẨN ĐOÁN TRỰC QUAN SAU HUẤN LUYỆN
cur_res = store.get(name)
if cur_res is not None:
    if is_linear:
        diag = cur_res.get("ols_diagnostics") or {}
        if diag:
            with st.expander(f"Chẩn đoán Ước lượng OLS & Biểu đồ chọn bậc RO-CV ({name})", expanded=True):
                d1, d2, d3, d4 = st.columns(4)
                d1.metric("Bậc trễ khóa", f"p={diag.get('p')}" + (f", q={diag.get('q')}" if name == "VARX" else ""))
                d2.metric("Tổng tham số", f"{diag.get('n_params', 0):,}")
                max_eig = diag.get("max_companion_eig", np.nan)
                d3.metric("Max |λ| (Companion)", f"{max_eig:.4f}" if pd.notna(max_eig) else "–")
                d4.metric("Điều kiện ổn định", "STABLE (< 1.0)" if diag.get("is_stable") else "UNSTABLE")

                eq_df = pd.DataFrame(diag.get("equations") or [])
                if not eq_df.empty:
                    st.markdown(f"**Chẩn đoán {len(eq_df)} phương trình Masked OLS theo từng tỉnh**")
                    st.dataframe(
                        eq_df.rename(columns={
                            "province": "Tỉnh",
                            "n_obs_train": "Số mẫu Train",
                            "r2_insample": "R² in-sample",
                            "resid_std_ret": "Resid Std (ret)",
                            "test_rmse": "Test RMSE",
                            "test_mae": "Test MAE",
                            "test_da": "Test DA (%)",
                        }).style.format({
                            "R² in-sample": "{:.4f}",
                            "Resid Std (ret)": "{:.5f}",
                            "Test RMSE": "{:,.2f}",
                            "Test MAE": "{:,.2f}",
                            "Test DA (%)": "{:.2f}%",
                        }),
                        width="stretch",
                        hide_index=True,
                    )

                ord_path = RESULTS_DIR / f"order_selection_{name}.csv"
                top_ex = diag.get("top_exog_coefs") or []
                if ord_path.exists() and top_ex:
                    c_ols1, c_ols2 = st.columns(2)
                else:
                    c_ols1, c_ols2 = st.container(), None

                if ord_path.exists():
                    ord_df = pd.read_csv(ord_path)
                    with c_ols1:
                        fig_ord = go.Figure()
                        if name == "VAR":
                            fig_ord.add_trace(go.Scatter(
                                x=ord_df["p"], y=ord_df["rocv_rmse_mean"],
                                mode="lines+markers", name="RO-CV Val RMSE", line=dict(color="#1d4ed8", width=2),
                            ))
                            best_o = ord_df.loc[ord_df["rocv_rmse_mean"].idxmin()]
                            fig_ord.add_trace(go.Scatter(
                                x=[best_o["p"]], y=[best_o["rocv_rmse_mean"]],
                                mode="markers", marker=dict(color="#15803d", size=11), name=f"Khóa p={int(best_o['p'])}",
                            ))
                            fig_ord.update_xaxes(dtick=1, title="Bậc trễ p")
                        else:
                            for q_val, grp in ord_df.sort_values("p").groupby("q"):
                                fig_ord.add_trace(go.Scatter(
                                    x=grp["p"], y=grp["rocv_rmse_mean"],
                                    mode="lines+markers", name=f"q={int(q_val)}",
                                ))
                            best_o = ord_df.loc[ord_df["rocv_rmse_mean"].idxmin()]
                            fig_ord.add_trace(go.Scatter(
                                x=[best_o["p"]], y=[best_o["rocv_rmse_mean"]],
                                mode="markers", marker=dict(color="#15803d", size=12, symbol="star"),
                                name=f"Khóa (p={int(best_o['p'])}, q={int(best_o['q'])})",
                            ))
                            fig_ord.update_xaxes(dtick=1, title="Bậc trễ p")
                        fig_ord.update_layout(
                            height=320, margin=dict(t=72, b=30, l=10, r=10),
                            title=dict(text=f"Đường chọn bậc RO-CV ({name})", x=0, xanchor="left", y=0.96, yanchor="top"),
                            yaxis_title="RO-CV Val RMSE",
                            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                        )
                        st.plotly_chart(fig_ord, width="stretch")

                if top_ex and c_ols2 is not None:
                    ex_df = pd.DataFrame(top_ex[:10]).sort_values("mean_abs_std_coef", ascending=True)
                    with c_ols2:
                        fig_ex = go.Figure(go.Bar(
                            x=ex_df["mean_abs_std_coef"],
                            y=ex_df["feature"],
                            orientation="h",
                            marker_color="#0f766e",
                        ))
                        fig_ex.update_layout(
                            height=300, margin=dict(t=42, b=30, l=10, r=10),
                            title=dict(text="Top 10 hạng tử ngoại sinh chuẩn hóa (|β·σₓ| TB)", x=0, xanchor="left"),
                            xaxis_title="Độ lớn tác động chuẩn hóa TB",
                        )
                        st.plotly_chart(fig_ex, width="stretch")
    else:
        cur_hist = cur_res.get("history")
        if isinstance(cur_hist, pd.DataFrame) and not cur_hist.empty and len(cur_hist.columns) > 1:
            n_seeds_cur = int((cur_res.get("seed_summary") or {}).get("n_seeds", 5))
            with st.expander(f"Đường cong hội tụ theo Epoch ({len(cur_hist)} epochs · Trung bình {n_seeds_cur} seeds)", expanded=True):
                mse_col = "train_masked_mse" if "train_masked_mse" in cur_hist.columns else ("train_mse" if "train_mse" in cur_hist.columns else None)
                has_nll = "train_nll" in cur_hist.columns
                has_val = "val_obs_RMSE" in cur_hist.columns
                dtick_val = 1 if len(cur_hist) <= 15 else None

                plots_spec = []
                if mse_col:
                    plots_spec.append((mse_col, "Hội tụ Train MSE theo Epoch", "Masked MSE (scaled)", "#1d4ed8", False))
                if has_nll:
                    plots_spec.append(("train_nll", "Hội tụ Train Low-Rank NLL theo Epoch", "NLL (scaled)", "#b45309", False))
                if has_val:
                    plots_spec.append(("val_obs_RMSE", "Validation RMSE theo Epoch (Early-Stopping)", "Val RMSE (VNĐ/kg)", "#15803d", True))

                if plots_spec:
                    cols_p = st.columns(len(plots_spec))
                    for col_ui, (col_name, title_txt, ylab, color_hex, mark_min) in zip(cols_p, plots_spec):
                        with col_ui:
                            sub_h = cur_hist[["epoch", col_name]].dropna()
                            fig_h = go.Figure(go.Scatter(
                                x=sub_h["epoch"], y=sub_h[col_name],
                                mode="lines+markers", name=col_name, line=dict(color=color_hex, width=2),
                            ))
                            if mark_min and not sub_h.empty:
                                best_r = sub_h.loc[sub_h[col_name].idxmin()]
                                fig_h.add_trace(go.Scatter(
                                    x=[best_r["epoch"]], y=[best_r[col_name]],
                                    mode="markers", marker=dict(color="#dc2626", size=10, symbol="star"),
                                    name=f"Min @ ep={int(best_r['epoch'])}",
                                ))
                            fig_h.update_layout(
                                height=270, margin=dict(t=36, b=28, l=10, r=10),
                                title=dict(text=title_txt, x=0, xanchor="left"),
                                xaxis_title="Epoch", yaxis_title=ylab,
                                showlegend=mark_min,
                            )
                            if dtick_val is not None:
                                fig_h.update_xaxes(dtick=dtick_val)
                            st.plotly_chart(fig_h, width="stretch")
                st.dataframe(cur_hist.style.format({"epoch": "{:.0f}"}, na_rep="–"), width="stretch", hide_index=True)

# =============================================================================== TRẠNG THÁI
st.divider()
trained = st.session_state.get("results") or {}
rows = []
for mod in ORDER:
    r_m = trained.get(mod)
    if r_m:
        ss_m = r_m.get("seed_summary") or {}
        mm = r_m["metrics"]
        single_str = f"{ss_m['RMSE_mean']:,.2f} ± {ss_m['RMSE_std']:,.2f}" if ss_m.get("n_seeds", 1) > 1 else f"{mm['RMSE']:,.2f}"
        rows.append({
            "Mô hình": mod,
            "Biểu diễn": "Simple Return",
            "Cấu hình": r_m.get("config_id") or best_models.get(mod, {}).get("config_id", "–"),
            "Trạng thái": "Đã huấn luyện",
            "RMSE (Ensemble / OLS)": f"{mm['RMSE']:,.2f}",
            "RMSE (Single-Seed Mean ± Std)": single_str,
            "MAE (VNĐ/kg)": f"{mm['MAE']:,.2f}",
            "MAPE (%)": mm.get("MAPE (%)", np.nan),
            "Đúng hướng (%)": mm.get("Đúng hướng (%)", np.nan),
        })
    else:
        rows.append({
            "Mô hình": mod,
            "Biểu diễn": "Simple Return",
            "Cấu hình": best_models.get(mod, {}).get("config_id", "–"),
            "Trạng thái": "Chưa huấn luyện",
            "RMSE (Ensemble / OLS)": "–",
            "RMSE (Single-Seed Mean ± Std)": "–",
            "MAE (VNĐ/kg)": "–",
            "MAPE (%)": np.nan,
            "Đúng hướng (%)": np.nan,
        })

st.dataframe(
    pd.DataFrame(rows).style.format({"MAPE (%)": "{:.3f}%", "Đúng hướng (%)": "{:.2f}%"}, na_rep="–"),
    width="stretch",
    hide_index=True,
)
if trained:
    st.page_link("pages/6_Bao_cao_Thuc_nghiem.py", label="Chuyển sang Trang 6 · Báo cáo thực nghiệm")
