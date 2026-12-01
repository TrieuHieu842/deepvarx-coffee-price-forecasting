import importlib

import numpy as np
import pandas as pd
import streamlit as st

import modules.dispatcher
importlib.reload(modules.dispatcher)

from modules.data_utils import compute_d_map, difference, selective_difference
from modules.feature_selection import vif_table
from modules.panel_data import is_endog_derived_col, is_prelagged_or_ecm_col, panel_diff_train, train_end_from_ratio
from modules.stat_tests import adf_kpss, integration_order, johansen_rank
from modules.ui import fmt_p, require, reset_downstream, setup_page

setup_page("4 · Tổng hợp & Chuẩn bị dữ liệu")
st.title("Trang 4 · Tổng hợp & Chuẩn bị dữ liệu")
require(["df_clean_panel", "d", "evidence_lin", "evidence_nl", "panel_meta"],
        "Cần hoàn tất **Trang 1**, **Trang 2** và **Trang 3** trước khi tổng hợp & chuẩn bị dữ liệu.")

panel = st.session_state["df_clean_panel"]
proxy_df = st.session_state["df_clean"]
pm = st.session_state["panel_meta"]
is_wide = pm.get("mode") == "wide"
endog_labels = pm.get("endog_labels") or {}
date_col, entity_col, target = pm["date_col"], pm["entity_col"], st.session_state["target"]
xcols = list(st.session_state["x_cols"])
train_end = st.session_state["train_end"]
train_n = st.session_state["train_n"]
d = st.session_state["d"]
d_eff = max(d, 1)
ev_lin = st.session_state["evidence_lin"].set_index("Biến")
ev_nl = st.session_state["evidence_nl"].set_index("Biến")
if not set(xcols) <= set(ev_lin.index) or not set(xcols) <= set(ev_nl.index) or "Gain share (%)" not in ev_nl.columns:
    st.warning("Bằng chứng ở Trang 2/3 chưa đầy đủ hoặc không khớp danh sách biến hiện tại. Hãy mở lại Trang 2 và Trang 3.")
    st.stop()

st.caption("Tổng hợp bằng chứng kiểm định đa tỉnh từ Trang 1–3, tự động chọn các biến vượt qua tiêu chuẩn kiểm định và đóng gói dữ liệu A/B/C.")


@st.cache_data(show_spinner="Đang tổng hợp tính dừng…")
def stationarity_info(train_df: pd.DataFrame, d_: int) -> pd.DataFrame:
    rows = []
    for c in train_df.columns:
        try:
            di = min(int(d_), integration_order(train_df[c], 2, 0.05))
            r0 = adf_kpss(train_df[c], 0.05)
            ok = bool(r0["stationary"]) if di == 0 else adf_kpss(difference(train_df[[c]], di)[c], 0.05)["stationary"]
            verdict_0 = r0["verdict"]
        except ImportError:
            di, ok, verdict_0 = np.nan, None, "–"
        rows.append({"Biến": c, "d_i": di, "ok": ok, "verdict_0": verdict_0})
    return pd.DataFrame(rows).set_index("Biến") if rows else pd.DataFrame(columns=["d_i", "ok", "verdict_0"])


@st.cache_data(show_spinner="Đang tính VIF…")
def vif_info(panel_, proxy_df_, date_col_, entity_col_, cols_, train_end_, d_, is_wide_: bool) -> pd.Series:
    if not cols_:
        return pd.Series(dtype=float)
    if is_wide_:
        tr_raw = proxy_df_.loc[proxy_df_.index <= train_end_, cols_]
        d_map_vif = compute_d_map(tr_raw, cols_, max_d=int(d_))
        x, _ = selective_difference(tr_raw, d_map_vif, int(d_))
    else:
        x = panel_diff_train(panel_, date_col_, entity_col_, cols_, train_end_, d_)
    return vif_table(x).set_index("Biến")["VIF"] if x.shape[1] > 1 else pd.Series(1.0, index=cols_)


R = pd.DataFrame(index=xcols)
n_prov = int(ev_lin["Tổng số tỉnh"].iloc[0]) if len(ev_lin) else 1
if xcols:
    stn = stationarity_info(proxy_df.iloc[:train_n][xcols], int(d))
    vif = vif_info(panel, proxy_df, date_col, entity_col, xcols, train_end, d_eff, is_wide)
    if stn["ok"].isna().any():
        st.warning("Thiếu `statsmodels`: chưa kiểm tra được tính dừng theo biến.")

    R["d_i"] = stn["d_i"]
    R["stat_ok"] = stn["ok"].map(lambda v: True if v is None or v != v else bool(v))
    R["vif"] = vif
    R["gr_cnt"] = ev_lin.loc[xcols, "Granger tỉnh đạt"].astype(int)
    R["gr_p_min"] = ev_lin.loc[xcols, "p Granger (thô min)"]
    R["gr_p_med"] = ev_lin.loc[xcols, "p Granger (thô med)"]
    R["ccf_cnt"] = ev_lin.loc[xcols, "CCF tỉnh đạt"].astype(int)
    R["ccf_lag"] = ev_lin.loc[xcols, "Trễ CCF"]
    R["xgb_share"] = ev_nl.loc[xcols, "Gain share (%)"].astype(float)
    R["xgb_rank"] = ev_nl.loc[xcols, "Hạng XGB"].astype(int)
    R["xgb_r2"] = ev_nl.loc[xcols, "R2_val"].astype(float)

# =============================================================================== PHẦN 1: Biến Nội sinh (Y)
st.divider()
st.subheader("1. Biến nội sinh mục tiêu (Y)")

all_panel_cols = list(panel.columns)
if is_wide:
    planned_endog = [c for c in (pm.get("endog_cols") or [target]) if c in all_panel_cols]
    if not planned_endog:
        planned_endog = [target] if target in all_panel_cols else []
    available_endog = planned_endog
    endog_options = list(dict.fromkeys(
        available_endog + [
            c for c in all_panel_cols
            if any(k in c.lower() for k in ["price", "gia", "vnd"])
            and c != date_col and not c.startswith("ret_") and not c.endswith(("_lag1", "_lag2"))
        ]
    ))
    reset_help = "Khôi phục mặc định toàn bộ các cột giá tỉnh đã nhận diện từ Trang 1"
else:
    planned_endog = [c for c in ["price_vnd_kg", "coffee_price_vn"] if c in all_panel_cols]
    if not planned_endog:
        planned_endog = [target] if target in all_panel_cols else [c for c in all_panel_cols if "price" in c.lower()][:1]
    available_endog = planned_endog
    endog_options = list(dict.fromkeys(
        available_endog + [
            c for c in all_panel_cols
            if any(k in c.lower() for k in ["price", "gia", "vnd"])
            and c not in (date_col, entity_col) and not c.endswith("_lag1") and not c.endswith("_lag2")
        ]
    ))
    reset_help = "Khôi phục biến mục tiêu mặc định"

if "chosen_endog" not in st.session_state or not st.session_state["chosen_endog"]:
    st.session_state["chosen_endog"] = available_endog

chosen_endog = st.multiselect(
    "Danh sách biến mục tiêu nội sinh (Y):",
    options=endog_options,
    default=[c for c in st.session_state["chosen_endog"] if c in endog_options],
)
st.session_state["chosen_endog"] = chosen_endog

if st.button("Khôi phục tập biến mục tiêu mặc định", help=reset_help):
    st.session_state["chosen_endog"] = available_endog
    st.rerun()

if not chosen_endog:
    st.error("Phải chọn ít nhất 1 biến nội sinh làm mục tiêu dự báo.")
else:
    valid_y_cols = [c for c in chosen_endog if c in proxy_df.columns]
    if valid_y_cols:
        y_stn = stationarity_info(proxy_df.iloc[:train_n][valid_y_cols], int(d))
        y_rows = []
        stop_col = f"Tính dừng tại d={d}"
        for c in valid_y_cols:
            lbl = endog_labels.get(c, c) if is_wide else c
            di = y_stn.loc[c, "d_i"] if c in y_stn.index else np.nan
            ok = y_stn.loc[c, "ok"] if c in y_stn.index else None
            v0 = y_stn.loc[c, "verdict_0"] if c in y_stn.index else "–"
            y_rows.append({
                "Tỉnh mục tiêu": lbl,
                "Cột dữ liệu": c,
                "Trạng thái gốc (d=0)": v0,
                "Bậc tích hợp dᵢ": int(di) if di == di else "–",
                stop_col: ("Đạt" if ok else "Chưa dừng") if ok is not None else "–",
            })
        y_df = pd.DataFrame(y_rows)
        y_styled = y_df.style.map(
            lambda v: "background-color: #eaf4ee" if v == "Đạt" else ("background-color: #fef5e7" if v == "Chưa dừng" else ""),
            subset=[stop_col],
        )
        st.dataframe(y_styled, width="stretch", hide_index=True)

        notes_y = []
        if is_wide and len(valid_y_cols) >= 2 and d == 1:
            r_j = st.session_state.get("johansen_endog_rank")
            if r_j is None:
                try:
                    r_j = int(johansen_rank(proxy_df.iloc[:train_n][valid_y_cols].to_numpy(), 0, 2)["rank_trace"])
                except Exception:
                    r_j = None
            if r_j is not None:
                notes_y.append(f"Đồng liên kết Johansen nội bộ: hạng r = **{r_j}**")
        eg_pairs = st.session_state.get("endog_granger_sig_pairs")
        if eg_pairs is not None and len(valid_y_cols) >= 2:
            total_eg = len(valid_y_cols) * (len(valid_y_cols) - 1)
            notes_y.append(f"Tương tác Granger chéo giữa các tỉnh: **{eg_pairs}/{total_eg}** cặp có ý nghĩa")
        if notes_y:
            st.caption(" · ".join(notes_y))

# =============================================================================== PHẦN 2: Tiêu chí & Chọn Biến Ngoại sinh (X)
st.divider()
st.subheader("2. Biến ngoại sinh (X) — Chọn lọc theo bằng chứng kiểm định")

with st.expander("Cơ sở khoa học và nguồn trích dẫn tiêu chí chọn biến", expanded=False):
    st.markdown(
        """
        Một biến ngoại sinh $X$ (đã qua lọc khuyết thiếu, tần suất giả $\\Delta=0 \\ge 95\\%$, trùng biến mức–lợi suất và đa cộng tuyến $\\text{VIF}$ theo [O'Brien, 2007](https://doi.org/10.1007/s11135-006-9018-6)) được chọn khi thỏa mãn ít nhất một trong hai luồng:
        1. **Luồng 1 — Bằng chứng Tuyến tính:** Đạt kiểm định nhân quả **Granger-HC1** ([Granger, 1969](https://doi.org/10.2307/1912791); sai số chuẩn bền phương sai thay đổi [White, 1980](https://doi.org/10.2307/1912934)) hoặc tương quan chéo **CCF tiền trắng hoá** (*Box & Jenkins, 1976*) trên đa số tỉnh mục tiêu ($\\ge \\lceil K/2 \\rceil$ tỉnh ở $\\alpha = 0.05$) nhằm tránh nhiễu cục bộ tại một tỉnh đơn lẻ.
        2. **Luồng 2 — Bằng chứng Phi tuyến:** Khi kiểm định **BDS** ([Brock et al., 1996](https://ideas.repec.org/a/taf/emetrv/v15y1996i3p197-235.html)) bác bỏ tính i.i.d. trong phần dư tuyến tính ($p < 0.05$) và mô hình **XGBoost** ([Chen & Guestrin, 2016](https://arxiv.org/abs/1603.02754)) đạt sức giải thích ngoài mẫu $R^2_{\\text{val}} \\ge 0.10$, biến có tỷ trọng **Gain share** $\\ge 1/|X|$ (theo chuẩn ngưỡng `mean` của [scikit-learn SelectFromModel](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.SelectFromModel.html)) được giữ lại.
        3. **Cơ sở miền & nguyên tắc chung:** Phù hợp lý thuyết truyền dẫn giá cà phê ([Mai, Shakur & Cassells, 2018](https://ideas.repec.org/p/ags/aaes18/277624.html)) và tác động phi tuyến của khí hậu lên cà phê ([Bunn et al., 2015](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0140490)). Tất cả mô hình có biến ngoại sinh (`VARX`, `LSTM`, `DeepVARX`) dùng chung tập $X$ đã chốt để đối chiếu công bằng.
        """
    )

exclude_from_x = set(chosen_endog) | set(pm.get("derived_endog") or []) | {
    "coffee_price_vnd_kg_raw", "coffee_price_vnd_kg", "coffee_price_vn", "lat", "lon",
    "province_id", "is_benchmark", "is_imputed", "province_slug",
    "ret_price", "ret_price_lag1", "ret_price_lag2", "price_vnd_kg_lag1"
}
avail_x = [
    c for c in xcols
    if c not in exclude_from_x
    and not is_endog_derived_col(c, chosen_endog)
    and not is_prelagged_or_ecm_col(c)
]

# Thiết lập ngưỡng định lượng minh bạch
c_crit1, c_crit2 = st.columns(2)
min_prov_req = c_crit1.slider(
    "Ngưỡng nhất quán tuyến tính (số tỉnh tối thiểu đạt Granger hoặc CCF)",
    1, max(1, n_prov), max(1, (n_prov + 1) // 2),
)
xgb_rule = c_crit2.selectbox(
    "Ngưỡng đóng góp phi tuyến (XGBoost Gain, khi R²_val ≥ 0.10)",
    ["Vượt trung bình đồng đều (Gain share ≥ 1/|X|)", "Nhóm nửa trên (Top 50% theo Gain)", "Không lọc thêm theo XGBoost"],
    index=0,
)

unif_pct = 100.0 / max(1, len(avail_x))
r2_xgb_now = float(R["xgb_r2"].iloc[0]) if not R.empty else 0.0
top_half_k = max(1, (len(avail_x) + 1) // 2)

lin_pass = {}
nl_pass = {}
both_pass = {}
for c in avail_x:
    if c not in R.index:
        lin_pass[c] = nl_pass[c] = both_pass[c] = False
        continue
    row = R.loc[c]
    ok_lin = (int(row["gr_cnt"]) >= min_prov_req) or (int(row["ccf_cnt"]) >= min_prov_req)
    if r2_xgb_now < 0.10 or xgb_rule.startswith("Không"):
        ok_nl = False
    elif xgb_rule.startswith("Vượt"):
        ok_nl = float(row["xgb_share"]) >= unif_pct
    else:
        ok_nl = int(row["xgb_rank"]) <= top_half_k
    lin_pass[c] = bool(ok_lin)
    nl_pass[c] = bool(ok_nl)
    both_pass[c] = bool(ok_lin or ok_nl)

auto_selected_vars = [c for c in avail_x if both_pass[c]]
lin_only_vars = [c for c in avail_x if lin_pass[c]]

# Tự động đồng bộ danh sách biến theo ngưỡng khi mới vào hoặc khi bấm nút
crit_sig = (min_prov_req, xgb_rule, tuple(avail_x))
if st.session_state.get("_last_crit_sig") != crit_sig:
    st.session_state["_last_crit_sig"] = crit_sig
    st.session_state["chosen_x_features"] = auto_selected_vars

bx1, bx2, bx3, bx4 = st.columns(4)
if bx1.button("Chọn theo kiểm định (Tuyến tính ∪ Phi tuyến)", use_container_width=True):
    st.session_state["chosen_x_features"] = auto_selected_vars
    st.rerun()

if bx2.button("Chỉ chọn đạt Tuyến tính (Luồng 1)", use_container_width=True):
    st.session_state["chosen_x_features"] = lin_only_vars
    st.rerun()

if bx3.button("Chọn tất cả biến khả dụng", use_container_width=True):
    st.session_state["chosen_x_features"] = list(avail_x)
    st.rerun()

if bx4.button("Bỏ chọn tất cả", use_container_width=True):
    st.session_state["chosen_x_features"] = []
    st.rerun()

chosen_x = st.multiselect(
    "Danh sách biến ngoại sinh X đưa vào huấn luyện:",
    options=avail_x,
    default=[c for c in st.session_state.get("chosen_x_features", auto_selected_vars) if c in avail_x],
)
st.session_state["chosen_x_features"] = chosen_x


def _row_status(c: str) -> str:
    if c in chosen_x:
        return "Được chọn"
    if c not in R.index:
        return "–"
    r = R.loc[c]
    near_lin = (int(r["gr_cnt"]) >= 1) or (int(r["ccf_cnt"]) >= 1) or (pd.notna(r["gr_p_min"]) and 0.05 <= float(r["gr_p_min"]) < 0.10)
    near_nl = (r2_xgb_now >= 0.10) and (float(r["xgb_share"]) >= 0.80 * unif_pct)
    if near_lin or near_nl:
        return "Gần đạt"
    return "–"


def _pass_channel(c: str) -> str:
    l_ok, n_ok = lin_pass.get(c, False), nl_pass.get(c, False)
    if l_ok and n_ok:
        return "Tuyến tính + Phi tuyến"
    if l_ok:
        return "Tuyến tính"
    if n_ok:
        return "Phi tuyến (XGBoost)"
    return "–"


def _highlight_status_row(row):
    st_val = row["Trạng thái"]
    if st_val == "Được chọn":
        return ["background-color: #eaf4ee"] * len(row)
    if st_val == "Gần đạt":
        return ["background-color: #fef5e7"] * len(row)
    return [""] * len(row)


with st.expander("Bảng đối chiếu bằng chứng kiểm định biến ngoại sinh (Trang 2–3)", expanded=False):
    if avail_x:
        rows_m = []
        for c in avail_x:
            r = R.loc[c]
            rows_m.append({
                "Trạng thái": _row_status(c),
                "Biến (X)": c,
                "Luồng đạt": _pass_channel(c),
                "Tính dừng": "–" if r["d_i"] != r["d_i"] else f"d={int(r['d_i'])} (" + ("Đạt" if r["stat_ok"] else "Chưa dừng") + ")",
                "VIF": f"{r['vif']:.1f}" + (" (Cao)" if r["vif"] >= 10 else ""),
                "Granger (tỉnh)": f"{int(r['gr_cnt'])}/{n_prov} (p_min={fmt_p(r['gr_p_min'])})",
                "CCF (tỉnh)": f"{int(r['ccf_cnt'])}/{n_prov}" + (f" (lag {int(r['ccf_lag'])})" if pd.notna(r["ccf_lag"]) else ""),
                "XGBoost Gain": f"{r['xgb_share']:.2f}% (#{int(r['xgb_rank'])})",
            })
        M = pd.DataFrame(rows_m)
        order_rank = {"Được chọn": 0, "Gần đạt": 1, "–": 2}
        M["_ord"] = M["Trạng thái"].map(order_rank)
        M = M.sort_values(["_ord", "Biến (X)"]).drop(columns=["_ord"]).reset_index(drop=True)
        st.caption(f"Xanh nhạt: biến được chọn · Vàng nhạt: biến gần đạt ngưỡng (ngưỡng đồng đều XGBoost 1/|X| = {unif_pct:.2f}%).")
        st.dataframe(M.style.apply(_highlight_status_row, axis=1), width="stretch", hide_index=True)
    else:
        st.info("Không có biến ngoại sinh X khả dụng.")

if chosen_x:
    st.caption(f"Đã chọn **{len(chosen_x)}** biến ngoại sinh theo kiểm định: {', '.join(chosen_x)}")
else:
    st.warning("Chưa có biến ngoại sinh nào được chọn — các mô hình sẽ chạy chỉ với chuỗi nội sinh Y.")

# =============================================================================== PHẦN 3: Xác nhận & Chuẩn bị dữ liệu
st.divider()
base_model = st.session_state.get("base_model", "VAR")
new_end = train_end
r_show = st.session_state.get("johansen_rank")
bm_desc = f"{base_model} (r = {int(r_show)})" if (base_model == "VECM" and r_show) else base_model
st.caption(f"Cấu hình mặc định áp dụng: **70% TRAIN** (59.5% Train + 10.5% Validation, đến {new_end:%d/%m/%Y}) / **30% TEST** · Mô hình tuyến tính nền: **{bm_desc}**.")
clicked = st.button("Xác nhận bộ biến & Tạo dữ liệu huấn luyện", type="primary", use_container_width=True,
                    disabled=not chosen_endog)

if clicked:
    selected_x = list(chosen_x)
    selected_y = list(chosen_endog)
    primary_target = selected_y[0]

    with st.spinner("Đang chuẩn bị dữ liệu huấn luyện…"):
        pk, meta = modules.dispatcher.build_packages(
            panel, date_col, entity_col, primary_target, selected_x, selected_x,
            int(d), new_end, base_model, endog_cols=selected_y,
            mode=pm.get("mode", "panel"), endog_labels=endog_labels,
        )
    reset_downstream("base_set")
    st.session_state.update(
        train_end=new_end, target=primary_target, endog_cols=selected_y, exog_cols=selected_x,
        base_set=selected_x, ext_set=selected_x,
        ext_sources={v: _pass_channel(v) for v in selected_x},
        base_model=base_model, packages=pk, pkg_meta=meta, export_paths=meta["paths"]
    )
    n_e = len(selected_y) if is_wide else panel[entity_col].nunique()
    st.info(f"Đã tạo dữ liệu huấn luyện cho {n_e} tỉnh ({len(selected_y)} biến Y, {len(selected_x)} biến X). TRAIN đến {new_end:%d/%m/%Y}.")

# =============================================================================== PHẦN 4: Xem trước dữ liệu đã lưu
pk, meta = st.session_state.get("packages"), st.session_state.get("pkg_meta")
if pk is not None:
    st.divider()
    st.subheader("3. Dữ liệu đã chuẩn bị")
    st.markdown(f"**Biến nội sinh (Y):** {', '.join(meta.get('endog_cols', [target]))}")
    ex_show = meta.get("exog_cols", meta.get("base", []))
    st.markdown(f"**Biến ngoại sinh (X):** {', '.join(ex_show) if ex_show else '(Không dùng biến ngoại sinh)'}")
    st.caption(f"Bảng dữ liệu chuẩn hóa: {len(pk['C']):,} dòng × {pk['C'].shape[1]} cột")
    st.dataframe(pk["C"].head(8), width="stretch")
    st.page_link("pages/5_Dac_ta_Mo_hinh_va_Huan_luyen.py", label="Chuyển sang Trang 5 · Đặc tả mô hình & Huấn luyện")
