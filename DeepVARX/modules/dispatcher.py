"""Bộ định tuyến dữ liệu (Data Dispatcher): cắt dữ liệu sạch thành 3 gói vật lý A, B, C (hỗ trợ cả Panel và Bảng rộng đa tỉnh)."""
from __future__ import annotations

import json
import numpy as np
import pandas as pd

from modules.data_utils import DATA_PROC, compute_d_map

PKG_FILES = {"A": "train_test_A_base.csv", "B": "train_test_B_expanded_diff.csv", "C": "train_test_C_expanded_scaled.csv"}


def _diff(df: pd.DataFrame, ent: pd.Series | None, cols: list[str], d: int,
          d_map: dict[str, int] | None = None) -> tuple[pd.DataFrame, int]:
    x = df[cols].copy()
    max_d = 0
    for c in cols:
        dc = int(d_map.get(c, d)) if d_map is not None else int(d)
        max_d = max(max_d, dc)
        for _ in range(dc):
            x[c] = x[c].groupby(ent, observed=True).diff() if ent is not None else x[c].diff()
    return x, max_d


def build_packages(panel: pd.DataFrame, date_col: str, entity_col: str | None, target: str, base: list[str],
                   ext: list[str], d: int, train_end, base_model: str = "VAR", write: bool = True,
                   endog_cols: list[str] | None = None, mode: str | None = None,
                   endog_labels: dict[str, str] | None = None, **kwargs) -> tuple[dict, dict]:
    """Gói A: Tập Cơ Sở sai phân chọn lọc (chỉ sai phân biến I(1), giữ nguyên I(0)). Dùng cho VAR, VARX.
    Gói B: Tập Mở Rộng sai phân chọn lọc (lưu trữ đối chứng).
    Gói C: Tập Mở Rộng mức gốc (d=0), Standard Scaler (theo từng tỉnh ở Panel, hoặc trên TRAIN ở Wide). Dùng cho LSTM, DeepVAR, DeepVARX.
    Mọi gói có cột `split` (train/test theo mốc ngày chung) và `y_level` (giá gốc VNĐ/kg)."""
    if endog_cols is None and "endog_cols" in kwargs:
        endog_cols = kwargs["endog_cols"]
    all_endog = [c for c in endog_cols if c in panel.columns] if endog_cols else [target]
    if not all_endog:
        all_endog = [target]
    primary_target = all_endog[0]

    is_wide = (mode == "wide") or (entity_col is None) or (entity_col not in panel.columns)

    if is_wide:
        m = panel.sort_values(date_col).reset_index(drop=True)
        m["split"] = np.where(m[date_col] <= pd.Timestamp(train_end), "train", "test")
        m["y_level"] = m[primary_target]
        keep = [date_col, "split", "y_level"]
        ent = None
        y_levels = m[[date_col] + all_endog].copy()
    else:
        m = panel.sort_values([entity_col, date_col]).reset_index(drop=True)
        m["split"] = np.where(m[date_col] <= pd.Timestamp(train_end), "train", "test")
        m["y_level"] = m[primary_target]
        cats = list(m[entity_col].cat.categories)
        keep = [date_col, entity_col, "split", "y_level"]
        ent = m[entity_col]
        y_levels = None

    cols_all = all_endog + [c for c in ext if c not in all_endog]
    tr = m["split"] == "train"
    d_map = compute_d_map(m.loc[tr], cols_all, max_d=int(d))

    def diff_pkg(cols):
        all_c = all_endog + [c for c in cols if c not in all_endog]
        x, _ = _diff(m, ent, all_c, d, d_map=d_map)
        return pd.concat([m[keep], x], axis=1).dropna(subset=all_c).reset_index(drop=True)

    def level_pkg(cols):
        all_c = all_endog + [c for c in cols if c not in all_endog]
        return pd.concat([m[keep], m[all_c]], axis=1).reset_index(drop=True)

    if is_wide:
        tr_idx = np.flatnonzero(tr.to_numpy())
        n_val = max(1, int(len(tr_idx) * 0.15)) if len(tr_idx) > 10 else 0
        sub_tr_idx = tr_idx[:len(tr_idx) - n_val] if n_val > 0 else tr_idx
        mu = m.iloc[sub_tr_idx][cols_all].mean()
        sd = m.iloc[sub_tr_idx][cols_all].std().replace(0, 1.0).fillna(1.0)
        C = pd.concat([m[keep], (m[cols_all] - mu) / sd], axis=1)
        scalers = {c: (float(mu[c]), float(sd[c])) for c in all_endog}
        lbls = endog_labels or {c: c for c in all_endog}
        entities = [lbls.get(c, c) for c in all_endog]
    else:
        sub_tr_mask = np.zeros(len(m), dtype=bool)
        for e in cats:
            idx_e = np.flatnonzero((ent == e).to_numpy() & tr.to_numpy())
            n_val_e = max(1, int(len(idx_e) * 0.15)) if len(idx_e) > 10 else 0
            sub_tr_mask[idx_e[:len(idx_e) - n_val_e] if n_val_e > 0 else idx_e] = True
        gb = m[cols_all].where(np.broadcast_to(sub_tr_mask[:, None], (len(m), len(cols_all)))).groupby(ent, observed=True)
        mu, sd = gb.transform("mean"), gb.transform("std").replace(0, 1.0).fillna(1.0)
        C = pd.concat([m[keep], (m[cols_all] - mu) / sd], axis=1)
        C["province_id"] = pd.Categorical(ent, categories=cats).codes
        scalers = {str(e): (float(mu.loc[ent == e, primary_target].iloc[0]),
                            float(sd.loc[ent == e, primary_target].iloc[0])) for e in cats}
        lbls = {}
        entities = [str(c) for c in cats]

    pk = {"A": level_pkg(base) if base_model == "VECM" else diff_pkg(base), "B": diff_pkg(ext), "C": C.reset_index(drop=True)}
    meta = {
        "mode": "wide" if is_wide else "panel",
        "scalers": scalers,
        "entities": entities,
        "d": int(d),
        "d_map": d_map,
        "base_model": base_model,
        "A_mode": "levels" if base_model == "VECM" else "diff",
        "train_end": pd.Timestamp(train_end),
        "target": primary_target,
        "endog_cols": list(all_endog),
        "endog_labels": dict(lbls),
        "exog_cols": list(ext),
        "base": list(base),
        "ext": list(ext),
        "date_col": date_col,
        "entity_col": None if is_wide else entity_col,
        "y_levels": y_levels,
        "paths": {},
    }
    if write:
        DATA_PROC.mkdir(parents=True, exist_ok=True)
        for k, f in PKG_FILES.items():
            pk[k].to_csv(DATA_PROC / f, index=False)
            meta["paths"][k] = str(DATA_PROC / f)
        try:
            if y_levels is not None:
                y_levels.to_csv(DATA_PROC / "y_levels.csv", index=False)
                meta["paths"]["y_levels"] = str(DATA_PROC / "y_levels.csv")
            meta_json = {k: v for k, v in meta.items() if k != "y_levels"}
            meta_json["train_end"] = str(meta["train_end"])
            with open(DATA_PROC / "pkg_meta.json", "w", encoding="utf-8") as fp:
                json.dump(meta_json, fp, ensure_ascii=False, indent=2)
        except Exception:
            pass
    return pk, meta


def load_saved_packages() -> tuple[dict, dict] | tuple[None, None]:
    """Tự động tải lại 3 gói dữ liệu A, B, C và meta từ thư mục data/processed nếu đã tồn tại."""
    meta_path = DATA_PROC / "pkg_meta.json"
    if not meta_path.exists():
        return None, None
    for k, f in PKG_FILES.items():
        if not (DATA_PROC / f).exists():
            return None, None
    try:
        with open(meta_path, "r", encoding="utf-8") as fp:
            meta = json.load(fp)
        meta["train_end"] = pd.Timestamp(meta["train_end"])
        pk = {k: pd.read_csv(DATA_PROC / f) for k, f in PKG_FILES.items()}
        if "y_levels" not in meta or meta["y_levels"] is None:
            dcol = meta.get("date_col", "date")
            ecols = meta.get("endog_cols") or [meta.get("target", "price_dak_lak")]
            ylvl_path = DATA_PROC / "y_levels.csv"
            if ylvl_path.exists():
                meta["y_levels"] = pd.read_csv(ylvl_path)
            elif meta.get("A_mode") == "levels" and all(c in pk["A"].columns for c in [dcol] + ecols):
                meta["y_levels"] = pk["A"][[dcol] + ecols].copy()
            elif all(c in pk["C"].columns for c in [dcol] + ecols) and "scalers" in meta:
                yl = pk["C"][[dcol]].copy()
                for c in ecols:
                    mu_c, sd_c = meta["scalers"][c]
                    yl[c] = pk["C"][c] * sd_c + mu_c
                meta["y_levels"] = yl
        return pk, meta
    except Exception:
        return None, None
