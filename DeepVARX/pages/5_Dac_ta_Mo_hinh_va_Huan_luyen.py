import importlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import modules.data_utils
import modules.model_specs
import modules.models.baseline_varx
import modules.models.deepvar
import modules.models.deepvarx
import modules.models.lstm_attention
importlib.reload(modules.data_utils)
importlib.reload(modules.model_specs)
importlib.reload(modules.models.baseline_varx)
importlib.reload(modules.models.deepvar)
importlib.reload(modules.models.deepvarx)
importlib.reload(modules.models.lstm_attention)

from modules.data_utils import compute_d_map, difference, metrics, selective_difference
from modules.model_specs import ORDER, PROFILES, allocation
from modules.models.baseline_varx import run_local_pkg, run_wide_pkg, select_order
from modules.models.deepvar import DeepVAR, DeepVARConfig
from modules.stat_tests import johansen_beta
from modules.ui import require, setup_page
import modules.dispatcher

setup_page("5 · Đặc tả mô hình & Huấn luyện")
st.title("Trang 5 · Đặc tả mô hình & Huấn luyện")

BEST_HP_PATH = Path("data/processed/best_hyperparams.json")
GS_CSV_PATH = Path("grid_search_export/grid_search_validated.csv")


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
        from modules.result_manager import load_all_saved_results
        loaded = load_all_saved_results()
        if loaded:
            st.session_state["results"] = loaded


def _load_validated_hps() -> dict | None:
    if BEST_HP_PATH.exists():
        try:
            with open(BEST_HP_PATH, "r", encoding="utf-8") as fp:
                return json.load(fp)
        except Exception:
            return None
    return None


_try_auto_load_processed()
_try_auto_load_results()

require(["packages", "pkg_meta", "base_set", "ext_set"],
        "Cần hoàn tất Trang 1–4 trước khi huấn luyện.")

pk, meta = st.session_state["packages"], st.session_state["pkg_meta"]
is_wide = meta.get("mode") == "wide"
target, date_col, entity_col = meta["target"], meta["date_col"], meta["entity_col"]
ents, d, train_end = meta["entities"], meta["d"], meta["train_end"]
base_set, ext_set = meta["base"], meta["ext"]
endog_list = meta.get("endog_cols") or [target]
endog_labels = meta.get("endog_labels") or {c: c for c in endog_list}
jr = max(int(st.session_state.get("johansen_rank") or 1), 1)

try:
    import torch  # noqa: F401
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

best_bundle = _load_validated_hps() or {}
best_models = best_bundle.get("models", {})

name = st.selectbox("Chọn mô hình", ORDER, format_func=lambda m: PROFILES[m]["title"])
prof, alloc = PROFILES[name], allocation(name, base_set, ext_set, endog_cols=endog_list, mode=meta.get("mode", "panel"))
is_linear = prof["family"] == "linear"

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
        st.markdown("**Dữ liệu đầu vào**")
        st.write(alloc["label"])
        feats_info = [f"{endog_labels.get(f, f)} (Y)" for f in endog_list]
        exog_info = [f + " (X)" for f in alloc["feats"] if f not in endog_list]
        scope_desc = (
            f"Đa tỉnh đồng thời ({len(endog_list)} tỉnh nội sinh)"
            if alloc["scope"] == "wide" else
            ("Huấn luyện riêng từng tỉnh" if alloc["scope"] == "local" else "Huấn luyện toàn cục trên toàn panel")
        )
        st.caption(scope_desc + " · Biến: " + ", ".join(feats_info + exog_info))
    st.caption(f"Cơ chế ước lượng: {prof['impl']}")

# =============================================================================== KHỐI 2 (Siêu tham số đã chốt cứng)
st.subheader("Cấu hình siêu tham số")
hp_locked = best_models.get(name, {})
hp = {}
levels_in = alloc["pkg"] == "A" and meta["A_mode"] == "levels"

if is_linear:
    exog_actual = [f for f in alloc["feats"] if f not in endog_list]
    has_x = bool(exog_actual)
    pkg_df = pk[alloc["pkg"]]
    groups = None if is_wide else dict(tuple(pkg_df.groupby(entity_col, observed=True)))

    def order_for(g, crit_, mp, mq, ect_r_=0):
        cols = endog_list + exog_actual
        g = g.sort_values(date_col)
        is_tr = g["split"].to_numpy() == "train"
        if levels_in:
            eff_map = meta.get("d_map") or compute_d_map(g.loc[is_tr], cols, max_d=d)
            dd_df, off = selective_difference(g[cols], eff_map, default_d=d)
            dd = dd_df.to_numpy(float)
        else:
            dd, off = g[cols].to_numpy(float), 0
        rows_end = int((g["split"].to_numpy()[off:] == "train").sum())
        ect_d = None
        if ect_r_ > 0 and len(endog_list) >= 2 and is_wide:
            y_lvl_s = meta["y_levels"].sort_values(date_col)
            lvl_m = y_lvl_s[endog_list].to_numpy(float)
            d2i = {pd.Timestamp(dt): idx for idx, dt in enumerate(y_lvl_s[date_col])}
            eff_gi = np.array([d2i[pd.Timestamp(dt)] for dt in g[date_col].to_numpy()[off:]], dtype=int)
            beta_j = johansen_beta(lvl_m[:int(eff_gi[rows_end - 1]) + 1], ect_r_, 2)
            ect_d = lvl_m[np.maximum(eff_gi - 1, 0)] @ beta_j
        return select_order(dd[:, :len(endog_list)], dd[:, len(endog_list):] if has_x else None,
                            rows_end, int(mp), int(mq), crit_, direct_exog=ect_d)

    p_fixed = int(hp_locked.get("p", 3))
    q_fixed = int(hp_locked.get("q", 3 if has_x else 0)) if has_x else 0
    shrink_fixed = float(hp_locked.get("shrinkage", 1.0))

    st.caption("Bậc trễ (p, q) cố định theo tiêu chí BIC (Schwarz, 1978) trên tập TRAIN. Ước lượng OLS chuẩn (shrinkage γ = 1.0, chỉ sai phân biến I(1), giữ nguyên biến I(0)).")
    q1, q2, q3 = st.columns(3)
    hp["p"] = int(q1.number_input("Bậc trễ p (của Y)", 1, 10, value=p_fixed, disabled=True, key=f"locked_p_{name}"))
    hp["q"] = int(q2.number_input("Bậc trễ q (của X)", 0, 10, value=q_fixed, disabled=True, key=f"locked_q_{name}"))
    q3.number_input("Hệ số co cụm (Shrinkage γ)", 0.1, 1.0, value=shrink_fixed, disabled=True, key=f"locked_sh_{name}")
    hp["shrinkage"] = shrink_fixed
    hp["alpha"] = None
    hp["per_prov"] = False
    hp["ect"] = 0
    if meta["A_mode"] == "levels":
        ect_fixed = int(hp_locked.get("ect", jr))
        st.checkbox(f"Hiệu chỉnh sai số VECM (ECT_{{t-1}}, hạng r = {ect_fixed} chỉ từ {len(endog_list)} biến Y)", value=ect_fixed > 0, disabled=True, key=f"locked_ect_{name}")
        hp["ect"] = ect_fixed

    with st.expander("Bảng đối chiếu bậc trễ theo BIC trên TRAIN", expanded=False):
        if is_wide:
            grid_bic, _ = order_for(pkg_df, "BIC", 6, 4 if has_x else 0, ect_r_=hp["ect"])
            st.dataframe(grid_bic.head(6).style.format({"BIC": "{:,.1f}"}), width="stretch", hide_index=True)
        else:
            proxy = st.session_state.get("proxy_province") or ents[0]
            grid_bic, _ = order_for(groups[proxy if proxy in groups else ents[0]], "BIC", 6, 4 if has_x else 0, ect_r_=hp["ect"])
            st.dataframe(grid_bic.head(6).style.format({"BIC": "{:,.1f}"}), width="stretch", hide_index=True)
else:
    seq_fixed = int(hp_locked.get("seq_len", 5))
    hidden_fixed = int(hp_locked.get("hidden", 32))
    lr_fixed = float(hp_locked.get("lr", 1e-3))
    batch_fixed = int(hp_locked.get("batch", 32))
    epochs_fixed = int(hp_locked.get("epochs", 30))
    patience_fixed = int(hp_locked.get("patience", 10))
    early_fixed = bool(hp_locked.get("early", True))

    st.caption(
        f"Siêu tham số cố định từ quy trình tối ưu Train/Validation: `seq_len* = {seq_fixed}` "
        "(chốt từ Validation của LSTM) và Grid Search chọn theo `val_rmse` nhỏ nhất (Zero Test Leakage)."
    )

    c1, c2, c3, c4 = st.columns(4)
    hp["seq_len"] = int(c1.number_input("Độ dài chuỗi (seq_len*)", 1, 60, value=seq_fixed, disabled=True, key=f"locked_sl_{name}"))
    hp["hidden"] = int(c2.number_input("Hidden Size", 8, 256, value=hidden_fixed, disabled=True, key=f"locked_hs_{name}"))
    hp["lr"] = float(c3.text_input("Learning Rate", value=f"{lr_fixed:g}", disabled=True, key=f"locked_lr_{name}"))
    hp["batch"] = int(c4.number_input("Batch Size", 8, 256, value=batch_fixed, disabled=True, key=f"locked_bs_{name}"))

    if name == "DeepVAR":
        cov_fixed = str(hp_locked.get("cov_type", "low_rank"))
        rank_fixed = int(hp_locked.get("rank", 2))
        e1, e2, e3, e4 = st.columns(4)
        hp["layers"] = int(e1.number_input("Số lớp LSTM", 1, 4, value=int(hp_locked.get("layers", 1)), disabled=True, key=f"locked_ly_{name}"))
        hp["epochs"] = int(e2.number_input("Max Epochs", 5, 500, value=epochs_fixed, disabled=True, key=f"locked_ep_{name}"))
        hp["early"] = bool(e3.checkbox("Early Stopping", value=early_fixed, disabled=True, key=f"locked_es_{name}"))
        hp["patience"] = int(e4.number_input("Patience", 2, 100, value=patience_fixed, disabled=True, key=f"locked_pa_{name}"))

        d1, d2, d3 = st.columns(3)
        d1.text_input("Hàm mất mát", value="Gaussian NLL", disabled=True, key=f"locked_loss_{name}")
        d2.text_input("Hiệp phương sai Σ_t", value="Low-Rank + Diag" if cov_fixed == "low_rank" else "Diagonal", disabled=True, key=f"locked_cov_{name}")
        d3.number_input("Rank nhân tố (V_t)", 1, 8, value=rank_fixed, disabled=True, key=f"locked_rk_{name}")

        hp["emb"] = 0
        hp["loss_type"] = "gaussian_nll"
        hp["cov_type"] = cov_fixed
        hp["rank"] = rank_fixed
        hp["huber_beta"] = 1.0
        hp["dir_weight"] = 0.0
        hp["use_residual"] = False
        hp["use_attention"] = False
    else:
        layers_fixed = int(hp_locked.get("layers", 1))
        ltype_fixed = str(hp_locked.get("loss_type", "huber"))
        hbeta_fixed = float(hp_locked.get("huber_beta", 1.0))
        dw_fixed = float(hp_locked.get("dir_weight", 0.0))
        res_fixed = bool(hp_locked.get("use_residual", True))
        att_fixed = bool(hp_locked.get("use_attention", False))

        e1, e2, e3, e4 = st.columns(4)
        hp["layers"] = int(e1.number_input("Số lớp LSTM", 1, 4, value=layers_fixed, disabled=True, key=f"locked_ly_{name}"))
        hp["epochs"] = int(e2.number_input("Max Epochs", 5, 500, value=epochs_fixed, disabled=True, key=f"locked_ep_{name}"))
        hp["early"] = bool(e3.checkbox("Early Stopping", value=early_fixed, disabled=True, key=f"locked_es_{name}"))
        hp["patience"] = int(e4.number_input("Patience", 2, 100, value=patience_fixed, disabled=True, key=f"locked_pa_{name}"))
        hp["emb"] = 0 if is_wide else 4

        d1, d2, d3 = st.columns(3)
        loss_lbl = "Huber (beta=1.0)" if ltype_fixed == "huber" else "MSE"
        d1.text_input("Hàm mất mát", value=loss_lbl, disabled=True, key=f"locked_loss_{name}")
        hp["loss_type"] = ltype_fixed
        hp["huber_beta"] = hbeta_fixed
        hp["dir_weight"] = float(d2.number_input("Direction Penalty λ", 0.0, 0.5, value=dw_fixed, disabled=True, key=f"locked_dw_{name}"))
        hp["use_residual"] = bool(d3.checkbox("Residual Learning", value=res_fixed, disabled=True, key=f"locked_res_{name}"))
        hp["use_attention"] = bool(st.checkbox("Temporal Attention", value=att_fixed, disabled=True, key=f"locked_att_{name}")) if name == "LSTM" else False

    with st.expander("Bằng chứng tối ưu siêu tham số trên Validation (Grid Search)", expanded=False):
        seq_hist = best_bundle.get("seq_len_search")
        if seq_hist:
            st.markdown("**Bước 1 — Quét độ dài chuỗi `seq_len*` trên Validation bằng LSTM**")
            sdf = pd.DataFrame(seq_hist)[["seq_len", "val_rmse", "val_mae", "best_epoch"]]
            st.dataframe(sdf.style.format({"val_rmse": "{:,.2f}", "val_mae": "{:,.2f}"}).highlight_min(subset=["val_rmse"], color="#eaf4ee"),
                         width="stretch", hide_index=True)
        if GS_CSV_PATH.exists():
            gs_all = pd.read_csv(GS_CSV_PATH)
            sub_gs = gs_all[gs_all["model"] == name].sort_values(["val_rmse", "val_mae"]).head(5)
            if not sub_gs.empty:
                st.markdown(f"**Bước 2 — Top 5 cấu hình tối ưu trên Validation cho {name}**")
                if name == "DeepVAR":
                    cols_gs = ["seq_len", "hidden", "lr", "batch", "cov_type", "loss_type", "best_epoch", "val_rmse", "val_mae"]
                else:
                    cols_gs = ["seq_len", "hidden", "lr", "batch", "loss_type", "dir_weight", "use_attention", "best_epoch", "val_rmse", "val_mae"]
                cols_gs = [c for c in cols_gs if c in sub_gs.columns]
                st.dataframe(
                    sub_gs[cols_gs].style.format({"val_rmse": "{:,.2f}", "val_mae": "{:,.2f}"}).highlight_min(subset=["val_rmse"], color="#eaf4ee"),
                    width="stretch",
                    hide_index=True,
                )
        tier1_audit = best_bundle.get("tier1_audit")
        if tier1_audit:
            st.markdown("**Bước 3 — Kiểm toán không gian tìm kiếm & ngân sách tuning (Tầng 1)**")
            adf_t1 = pd.DataFrame(tier1_audit).rename(columns={
                "model_group": "Nhóm mô hình",
                "n_trials": "Số trial",
                "total_tuning_sec": "Tổng thời gian (s)",
                "mean_trial_sec": "TB / trial (s)",
                "best_val_rmse": "Val RMSE tốt nhất",
                "search_space": "Không gian tìm kiếm (Grid Search)",
            })
            st.dataframe(
                adf_t1.style.format({
                    "Số trial": "{:,d}",
                    "Tổng thời gian (s)": "{:,.1f}",
                    "TB / trial (s)": "{:.2f}",
                    "Val RMSE tốt nhất": "{:,.2f}",
                }),
                width="stretch",
                hide_index=True,
            )

    if not TORCH_OK:
        st.error("Chưa cài PyTorch — chạy `pip install torch` để huấn luyện mô hình học sâu.")

# =============================================================================== KHỐI 3
st.subheader("Cửa sổ huấn luyện")
blocked = (name == "VARX" and not base_set) or (not is_linear and not TORCH_OK)
if name == "VARX" and not base_set:
    st.warning("Chưa có biến ngoại sinh nào được chọn ở Trang 4 (hãy chọn biến ở Trang 4 hoặc dùng mô hình VAR).")
run = st.button(f"Khởi chạy Huấn luyện [{name}]", type="primary", disabled=blocked)
bar = st.progress(0.0)
term = st.empty()
store = st.session_state.get("results") or {}
prev = store.get(name)

if run:
    lines = []

    def log(msg: str):
        lines.append(msg)
        term.code("\n".join(lines[-25:]), language="text")

    t0 = time.perf_counter()
    log(f"$ train --model {name} --scope {alloc['scope']} --data \"{alloc['label']}\"")
    out = {"scope": alloc["scope"], "feats": alloc["feats"], "hp": hp, "history": None, "attn": None}
    if is_linear:
        if is_wide:
            log(f"[model] {name} (Đa tỉnh đồng thời · {len(endog_list)} biến nội sinh)")
            pred, mdl = run_wide_pkg(
                pkg_df, meta["y_levels"], date_col, endog_list, alloc["feats"],
                d, hp["p"], hp["q"], hp["alpha"], hp["ect"], 2, levels_in,
                shrinkage=hp.get("shrinkage", 1.0), endog_labels=endog_labels, d_map=meta.get("d_map"),
            )
            for i, (e, g_p) in enumerate(pred.groupby("province", sort=False), 1):
                m = metrics(g_p["y_true"], g_p["y_pred"], g_p.get("y_prev"))
                dir_txt = f" · Đúng hướng={m['Đúng hướng (%)']:.1f}%" if "Đúng hướng (%)" in m else ""
                log(f"[{i}/{len(endog_list)}] {e}: p={hp['p']} q={hp['q']} · RMSE={m['RMSE']:,.1f} · MAPE={m['MAPE (%)']:.2f}%{dir_txt}")
            bar.progress(1.0)
            out["model"] = mdl
        else:
            log(f"[model] {name} (Huấn luyện riêng {len(ents)} tỉnh)")
            preds, models = [], {}
            for i, e in enumerate(ents, 1):
                g = groups[e]
                p_, q_ = (hp["p"], hp["q"])
                res, mdl = run_local_pkg(g, date_col, target, alloc["feats"], d, p_, q_, hp["alpha"], hp["ect"], 2,
                                         levels_in, endog_cols=endog_list, shrinkage=hp.get("shrinkage", 1.0), d_map=meta.get("d_map"))
                res.insert(1, "province", e)
                preds.append(res)
                models[e] = mdl
                m = metrics(res["y_true"], res["y_pred"], res.get("y_prev"))
                dir_txt = f" · Đúng hướng={m['Đúng hướng (%)']:.1f}%" if "Đúng hướng (%)" in m else ""
                log(f"[{i}/{len(ents)}] {e}: p={p_} q={q_} · RMSE={m['RMSE']:,.1f} · MAPE={m['MAPE (%)']:.2f}%{dir_txt}")
                bar.progress(i / len(ents))
            pred = pd.concat(preds, ignore_index=True)
            out["model"] = models
    elif name == "DeepVAR":
        if is_wide:
            piv_y = meta["y_levels"].sort_values(date_col).set_index(date_col)[
                [c for c in endog_list if c in meta["y_levels"].columns]
            ]
            col_names_out = [endog_labels.get(c, c) for c in piv_y.columns]
        else:
            piv_y = pk["C"].pivot(index=date_col, columns=entity_col, values="y_level").sort_index()
            piv_y = piv_y[[e for e in ents if e in piv_y.columns]]
            col_names_out = list(piv_y.columns)

        Y_arr = piv_y.values.astype(np.float64)
        T, K = Y_arr.shape

        is_train = pd.to_datetime(piv_y.index) <= pd.Timestamp(train_end)
        n_train_total = int(is_train.sum())
        n_val = max(1, int(n_train_total * 0.15))
        n_train = n_train_total - n_val

        cov_type = str(hp.get("cov_type", "low_rank"))
        rank_val = int(hp.get("rank", 2))
        log(f"[model] DeepVAR (Salinas et al., 2019; Rangapuram et al., 2021) · {K} tỉnh · Global LSTM(hidden={hp['hidden']}, layers={hp['layers']}) · "
            f"cov={cov_type}(r={rank_val}) · p={hp['seq_len']} · train/val/test={n_train}/{n_val}/{T - n_train_total}")

        cfg = DeepVARConfig(
            p=hp["seq_len"],
            hidden=hp["hidden"],
            num_layers=hp["layers"],
            dropout=0.0,
            cov_type=cov_type,
            rank=rank_val,
            target_mode="diff",
            lr=hp["lr"],
            batch_size=hp["batch"],
            max_epochs=hp["epochs"],
            patience=hp["patience"] if hp["early"] else hp["epochs"] + 1,
            seed=42,
        )
        model = DeepVAR(cfg, device="cpu")

        def cb(ep, total, trl, val):
            bar.progress(min(1.0, ep / total))
            log(f"Epoch {ep:03d}/{total:03d} - train_nll: {trl:.5f} - val_nll: {val:.5f}")

        model.fit(Y_arr, None, n_train, n_val, verbose=0, progress_cb=cb)
        if hp["early"]:
            log(f"[early-stopping] epoch tốt nhất = {model.best_epoch}")

        y_hat, idx = model.predict(Y_arr, None, start=n_train_total)
        test_dates = piv_y.index[idx]

        prov_preds = []
        for col_i, prov_name in enumerate(col_names_out):
            prov_preds.append(pd.DataFrame({
                "date": test_dates,
                "province": prov_name,
                "y_true": piv_y.iloc[idx, col_i].values,
                "y_pred": y_hat[:, col_i],
                "y_prev": piv_y.iloc[idx - 1, col_i].values
            }))
        pred = pd.concat(prov_preds, ignore_index=True)
        out.update(model=model, history=pd.DataFrame(model.history_detail))
    else:
        from modules.models.deepvarx import DeepVARX, prepare_panel_windows, prepare_wide_windows, train_model
        from modules.models.lstm_attention import LSTMForecaster, LSTMAttentionForecaster

        if is_wide:
            exog_actual = [f for f in alloc["feats"] if f not in endog_list]
            data = prepare_wide_windows(pk["C"], meta["y_levels"], date_col, endog_list, exog_actual,
                                        hp["seq_len"], train_end)
            n_out = len(endog_list)
            n_prov_emb, emb_dim = 0, 0
        else:
            data = prepare_panel_windows(pk["C"], date_col, entity_col, target, alloc["feats"], hp["seq_len"],
                                         train_end, meta["scalers"])
            n_out = 1
            n_prov_emb, emb_dim = len(ents), hp["emb"]

        n_in = len(data["cols"])
        if name == "DeepVARX":
            Cls = DeepVARX
        elif name == "LSTM" and hp.get("use_attention"):
            Cls = LSTMAttentionForecaster
        else:
            Cls = LSTMForecaster

        use_res = hp.get("use_residual", True)
        model = Cls(n_in, hp["hidden"], hp["layers"], 0.1 if hp["layers"] > 1 else 0.0, n_prov_emb, emb_dim, residual=use_res, n_out=n_out)
        log(f"[model] {name} (Residual Learning: {'Bật' if use_res else 'Tắt'}) · {n_in} biến vào · {n_out} biến ra · hidden={hp['hidden']} · "
            f"windows train/val/test={len(data['Xtr']):,}/{len(data['Xva']):,}/{len(data['Xte']):,}")

        def cb(ep, total, trl, val):
            bar.progress(min(1.0, ep / total))
            log(f"Epoch {ep:03d}/{total:03d} - loss: {trl:.5f} - val_loss: {val:.5f}")

        track_attn = name == "DeepVARX" or (name == "LSTM" and hp.get("use_attention", False))
        tr = train_model(model, data, hp["epochs"], hp["lr"], hp["batch"],
                         hp["patience"] if hp["early"] else hp["epochs"] + 1, 42, track_attn, cb,
                         restore_best=hp["early"], dir_weight=hp.get("dir_weight", 0.05),
                         loss_type=hp.get("loss_type", "huber"), huber_beta=hp.get("huber_beta", 1.0))
        if hp["early"]:
            log(f"[early-stopping] epoch tốt nhất = {tr['best_epoch']}")

        if is_wide:
            pred_mat = np.asarray(tr["pred_scaled"], dtype=float)
            if pred_mat.ndim == 1:
                pred_mat = pred_mat[:, None]
            prov_preds = []
            for col_i, ecol in enumerate(endog_list):
                mu_k, sd_k = meta["scalers"][ecol]
                prov_preds.append(pd.DataFrame({
                    "date": data["dates_te"],
                    "province": endog_labels.get(ecol, ecol),
                    "y_true": data["true_te"][:, col_i],
                    "y_pred": pred_mat[:, col_i] * sd_k + mu_k,
                    "y_prev": data["prev_te"][:, col_i],
                }))
            pred = pd.concat(prov_preds, ignore_index=True)
            prov_attn = np.full(len(data["dates_te"]), "Toàn hệ thống (Đa tỉnh)", dtype=object)
        else:
            pred = pd.DataFrame({"date": data["dates_te"], "province": data["prov_te"], "y_true": data["true_te"],
                                 "y_pred": tr["pred_scaled"] * data["sd_te"] + data["mu_te"], "y_prev": data["prev_te"]})
            prov_attn = data["prov_te"]

        out.update(model=model, history=tr["history"])
        if "attn_test" in tr or "attn_time" in tr:
            out["attn"] = {"cols": data["cols"], "endog_cols": list(endog_list), "test": tr.get("attn_test"),
                           "dates": data["dates_te"], "prov": prov_attn, "epoch": tr.get("attn_epoch"),
                           "lag": tr.get("attn_lag"), "time": tr.get("attn_time"), "best_epoch": tr.get("best_epoch")}

    by = pd.DataFrame([{"province": e, **metrics(g["y_true"], g["y_pred"], g.get("y_prev"))} for e, g in pred.groupby("province")])
    metric_cols = [c for c in ["RMSE", "MAE", "MAPE (%)", "sMAPE (%)", "R²", "Đúng hướng (%)"] if c in by.columns]
    avg = {k: float(by[k].mean()) for k in metric_cols}
    out.update(pred=pred, by_prov=by, metrics=avg, seconds=time.perf_counter() - t0)

    naive_m = metrics(pred["y_true"], pred["y_prev"])
    naive_rmse = naive_m["RMSE"]
    naive_mae = naive_m["MAE"]
    out["naive_metrics"] = naive_m

    dir_summary = f" · Đúng hướng={avg['Đúng hướng (%)']:.1f}%" if "Đúng hướng (%)" in avg else ""
    s_mape_txt = f" · sMAPE={avg['sMAPE (%)']:.2f}%" if "sMAPE (%)" in avg else ""
    r2_txt = f" · R²={avg['R²']:.4f}" if "R²" in avg else ""
    log(f"[done] TB {len(by)} tỉnh: RMSE={avg['RMSE']:,.1f} · MAE={avg['MAE']:,.1f} · MAPE={avg['MAPE (%)']:.2f}%{s_mape_txt}{r2_txt}{dir_summary} (VNĐ/kg) · "
        f"{out['seconds']:.1f}s")
    naive_smape_txt = f" · sMAPE={naive_m['sMAPE (%)']:.2f}%" if "sMAPE (%)" in naive_m else ""
    naive_r2_txt = f" · R²={naive_m['R²']:.4f}" if "R²" in naive_m else ""
    log(f"[benchmark] Naive: RMSE={naive_rmse:,.1f} · MAE={naive_mae:,.1f}{naive_smape_txt}{naive_r2_txt}")

    out["log"] = "\n".join(lines)
    store[name] = out
    st.session_state["results"] = store

    from modules.result_manager import save_model_run
    save_model_run(name, out, alloc_info=alloc, meta=meta)
    st.info(f"Đã hoàn thành huấn luyện {name} ({alloc['scope']}) và lưu kết quả vào data/results/.")
    st.toast(f"Đã lưu kết quả của mô hình {name}.")
elif prev is not None:
    bar.progress(1.0)
    term.code(prev["log"], language="text")
    m = prev["metrics"]
    dir_p = f" · Đúng hướng {m['Đúng hướng (%)']:.1f}%" if "Đúng hướng (%)" in m else ""
    st.caption(f"Kết quả đã lưu (trung bình {len(prev['by_prov'])} tỉnh): RMSE {m['RMSE']:,.1f} · MAE {m['MAE']:,.1f} · MAPE {m['MAPE (%)']:.2f}% · sMAPE {m.get('sMAPE (%)', np.nan):.2f}% · R² {m.get('R²', np.nan):.4f}{dir_p}")

# =============================================================================== TRẠNG THÁI
st.divider()
trained = st.session_state.get("results") or {}
rows = [{"Mô hình": m, "Phạm vi": allocation(m, base_set, ext_set, endog_cols=endog_list, mode=meta.get("mode", "panel"))["scope"],
         "Trạng thái": "Đã huấn luyện" if m in trained else "Chưa huấn luyện",
         "RMSE TB (VNĐ/kg)": trained[m]["metrics"]["RMSE"] if m in trained else np.nan,
         "MAE TB (VNĐ/kg)": trained[m]["metrics"]["MAE"] if m in trained else np.nan,
         "MAPE (%)": trained[m]["metrics"].get("MAPE (%)", np.nan) if m in trained else np.nan,
         "sMAPE (%)": trained[m]["metrics"].get("sMAPE (%)", np.nan) if m in trained else np.nan,
         "R²": trained[m]["metrics"].get("R²", np.nan) if m in trained else np.nan,
         "Đúng hướng (%)": trained[m]["metrics"].get("Đúng hướng (%)", np.nan) if m in trained else np.nan} for m in ORDER]
st.dataframe(pd.DataFrame(rows).style.format({"RMSE TB (VNĐ/kg)": "{:,.1f}", "MAE TB (VNĐ/kg)": "{:,.1f}", "MAPE (%)": "{:.2f}%", "sMAPE (%)": "{:.2f}%", "R²": "{:.4f}", "Đúng hướng (%)": "{:.1f}%"}, na_rep="–"), width="stretch", hide_index=True)
if trained:
    st.page_link("pages/6_Bao_cao_Thuc_nghiem.py", label="Chuyển sang Trang 6 · Báo cáo thực nghiệm")
