"""Random Search hyperparameter tuning over 5-fold RO-CV driven by modules/dl_config.py."""
from __future__ import annotations

import argparse
import itertools
import json
import math
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from modules.common_metrics import compute_point_metrics_full
from modules.dl_config import (
    COMMON, DL_MODELS, GRID_MAX_EPOCHS, GRID_PATIENCE, SCENARIOS, SEARCH_SPACE, SHARED_GRID, get_dl_config,
)
from modules.models.deepvar_model import build_faithful_tensors, fit_eval_faithful_seed
from modules.models.lstm_model import build_lstm_train_test_tensors, fit_eval_lstm_seed
from modules.project_paths import TUNING_DIR

CANONICAL_IDX = {name: i for i, name in enumerate(DL_MODELS)}


def save_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def tensor_kind_for(model_name: str) -> str:
    if model_name == "LSTM":
        return "lstm"
    if model_name == "DeepVAR":
        return "deepvar"
    return "deepvarx"


def sample_unique_configs(n_trials: int, include_rank: bool, sampler_seed: int) -> List[Dict[str, Any]]:
    keys = ["seq_len", "hidden", "layers", "dropout", "lr", "weight_decay", "batch"]
    if include_rank:
        keys.append("rank")
    max_unique = 1
    for k in keys:
        max_unique *= len(SEARCH_SPACE[k])
    if n_trials > max_unique:
        raise ValueError(f"Requested {n_trials} unique trials, but search space has only {max_unique}.")

    rng = np.random.default_rng(sampler_seed)
    seen = set()
    configs: List[Dict[str, Any]] = []
    while len(configs) < n_trials:
        hp = {k: SEARCH_SPACE[k][int(rng.integers(len(SEARCH_SPACE[k])))] for k in keys}
        if not include_rank:
            hp["rank"] = 0
        sig = tuple(hp[k] for k in keys)
        if sig in seen:
            continue
        seen.add(sig)
        configs.append(hp)
    return configs


def hp_from_row(row: pd.Series) -> Dict[str, Any]:
    return {
        "seq_len": int(row["seq_len"]),
        "hidden": int(row["hidden"]),
        "layers": int(row["layers"]),
        "dropout": float(row["dropout"]),
        "lr": float(row["lr"]),
        "weight_decay": float(row["weight_decay"]),
        "batch": int(row["batch"]),
        "rank": int(row["rank"]),
    }


def apply_hp(base_cfg: Dict[str, Any], hp: Dict[str, Any], epochs_max: int) -> Dict[str, Any]:
    cfg = {
        **base_cfg,
        "seq_len": int(hp["seq_len"]),
        "hidden": int(hp["hidden"]),
        "layers": int(hp["layers"]),
        "dropout": float(hp["dropout"]),
        "lr": float(hp["lr"]),
        "weight_decay": float(hp["weight_decay"]),
        "batch": int(hp["batch"]),
        "epochs": int(epochs_max),
        "constant_lr": True,
        "fixed_epochs": False,
        "early_stop_patience": None,
        "save_checkpoint": False,
        "save_best_checkpoint": False,
    }
    if base_cfg["model_name"] != "LSTM":
        cfg["rank"] = int(hp["rank"])
    return cfg


def build_locked_entry(model_name: str, hp: Dict[str, Any], epoch: int, scenario: str) -> Dict[str, Any]:
    base_cfg = get_dl_config(model_name, scenario="default")
    cfg = apply_hp(base_cfg, hp, epochs_max=epoch)
    cfg["fixed_epochs"] = True
    cfg["save_checkpoint"] = True
    cfg["save_best_checkpoint"] = True
    rank_tag = f"_R{int(hp['rank'])}" if model_name != "LSTM" else ""
    cfg["config_id"] = (
        f"{model_name}_{scenario}_L{int(hp['seq_len'])}_H{int(hp['hidden'])}"
        f"_Ly{int(hp['layers'])}_D{hp['dropout']}{rank_tag}_E{int(epoch)}"
    )
    return cfg


class RocvEvaluator:
    """In-memory tensor cache and 5-fold RO-CV evaluator."""

    def __init__(self, train_df: pd.DataFrame, folds: List[Tuple[int, int]], epoch_candidates: List[int]) -> None:
        self.train_df = train_df
        self.folds = folds
        self.epoch_candidates = sorted(int(e) for e in epoch_candidates)
        self.max_epoch = max(self.epoch_candidates)
        self._tensor_cache: Dict[Tuple[str, int, int], Dict[str, Any]] = {}
        self.naive_rmse: Dict[int, float] = {}
        for fold_idx in range(1, len(self.folds) + 1):
            ts = self.get_tensors("DeepVAR", fold_idx, seq_len=COMMON["l_max"])
            te = ts["test"]
            pm = compute_point_metrics_full(
                te["target_level"], te["anchor_level"], te["anchor_level"], te["obs_mask"]
            )
            self.naive_rmse[fold_idx] = float(pm["obs_RMSE"])

    def get_tensors(self, model_name: str, fold_idx: int, seq_len: int) -> Dict[str, Any]:
        kind = tensor_kind_for(model_name)
        key = (kind, int(fold_idx), int(seq_len))
        if key in self._tensor_cache:
            return self._tensor_cache[key]

        a, b = self.folds[fold_idx - 1]
        base = get_dl_config(model_name, scenario="default")
        kwargs = dict(
            df_src=self.train_df.iloc[:b],
            date_col=base["date_col"],
            endog_cols=base["endog_cols"],
            imp_cols=base["imputed_flag_cols"],
            train_end=self.train_df["date"].iloc[a - 1],
            l_max=base["l_max"],
            full_fit=True,
        )
        if model_name == "LSTM":
            ts = build_lstm_train_test_tensors(**kwargs, window=int(seq_len))
            for val_k, ev_k in (
                ("X_val", "X_test"),
                ("val_level", "eval_level"),
                ("val_anchor", "eval_anchor"),
                ("val_obs_mask", "eval_obs_mask"),
            ):
                ts[val_k] = ts[ev_k]
        else:
            ts = build_faithful_tensors(
                **kwargs, seq_len=int(seq_len), exog_cols=base.get("exog_cols", [])
            )
            ts["val"] = ts["test"]

        self._tensor_cache[key] = ts
        return ts

    def eval_fold_seed(
        self, model_name: str, hp: Dict[str, Any], fold_idx: int, seed: int
    ) -> Tuple[str, Optional[Dict[int, float]], int]:
        base = get_dl_config(model_name, scenario="default")
        fold_cfg = apply_hp(base, hp, self.max_epoch)
        a, _ = self.folds[fold_idx - 1]
        fold_cfg["train_end"] = self.train_df["date"].iloc[a - 1]
        ts = self.get_tensors(model_name, fold_idx, int(hp["seq_len"]))
        try:
            if model_name == "LSTM":
                res = fit_eval_lstm_seed(ts, fold_cfg, int(seed), ckpt_path=None)
            else:
                res = fit_eval_faithful_seed(
                    ts, fold_cfg, int(seed), ckpt_path=None,
                    use_imp_noise=bool(fold_cfg.get("use_imp_noise", False)),
                )
        except (RuntimeError, ValueError):
            return "failed", None, 0

        hist = res["history_df"]
        ep_map: Dict[int, float] = {}
        for row in hist.loc[hist["epoch"].isin(self.epoch_candidates)].itertuples():
            val_rmse = float(row.val_obs_RMSE)
            if not math.isfinite(val_rmse):
                return "failed", None, int(res["n_params"])
            ep_map[int(row.epoch)] = val_rmse
        if len(ep_map) != len(self.epoch_candidates):
            return "failed", None, int(res["n_params"])
        return "ok", ep_map, int(res["n_params"])


def select_by_1se(candidates: List[Dict[str, Any]], metric_key: str, se_key: str, size_key: str) -> Dict[str, Any]:
    best = min(candidates, key=lambda c: (c[metric_key], c[size_key], c["epoch"]))
    threshold = best[metric_key] + best[se_key]
    eligible = [c for c in candidates if c[metric_key] <= threshold]
    return min(eligible, key=lambda c: (c[size_key], c["epoch"], c[metric_key]))


def append_csv_row(path: Path, row: Dict[str, Any]) -> None:
    pd.DataFrame([row]).to_csv(path, mode="a", header=not path.exists(), index=False)


def _fold_se(values: Sequence[float]) -> float:
    arr = np.asarray(values, dtype=np.float64)
    return float(np.std(arr, ddof=1) / math.sqrt(len(arr))) if len(arr) > 1 else 0.0


def _grid_hp(model_name: str, grid_point: Dict[str, Any]) -> Dict[str, Any]:
    """Default hyperparameters of the model, overridden only by the grid keys."""
    base = get_dl_config(model_name, scenario="default")
    hp = {k: base.get(k, 0) for k in ("seq_len", "hidden", "layers", "dropout", "lr", "weight_decay", "batch", "rank")}
    hp["layers"] = 1
    hp.update(grid_point)
    return hp


def _eval_fold_es(
    evaluator: RocvEvaluator, model_name: str, hp: Dict[str, Any], fold_idx: int, seed: int
) -> Tuple[str, float, int, int]:
    """Train with early stopping on the fold's validation block. Returns (status, best_rmse, best_epoch, n_params)."""
    base = get_dl_config(model_name, scenario="default")
    cfg = apply_hp(base, hp, GRID_MAX_EPOCHS)
    cfg["early_stop_patience"] = GRID_PATIENCE
    a, _ = evaluator.folds[fold_idx - 1]
    cfg["train_end"] = evaluator.train_df["date"].iloc[a - 1]
    ts = evaluator.get_tensors(model_name, fold_idx, int(hp["seq_len"]))
    try:
        if model_name == "LSTM":
            res = fit_eval_lstm_seed(ts, cfg, int(seed), ckpt_path=None)
        else:
            res = fit_eval_faithful_seed(ts, cfg, int(seed), ckpt_path=None,
                                         use_imp_noise=bool(cfg.get("use_imp_noise", False)))
    except (RuntimeError, ValueError):
        return "failed", float("inf"), 0, 0
    rmse = float(res["best_val_rmse"])
    if not math.isfinite(rmse):
        return "failed", float("inf"), 0, int(res["n_params"])
    return "ok", rmse, int(res["best_epoch"]), int(res["n_params"])


def _init_grid_worker(train_df, folds, epoch_candidates, max_epochs):
    global _worker_evaluator, GRID_MAX_EPOCHS
    torch.set_num_threads(1)
    GRID_MAX_EPOCHS = max_epochs
    _worker_evaluator = RocvEvaluator(train_df, folds, epoch_candidates)


def _run_grid_job(job):
    model, hp, fold, seed = job
    return _eval_fold_es(_worker_evaluator, model, hp, fold, seed)


def _score_grid_point(
    evaluator: RocvEvaluator, models: List[str], grid_point: Dict[str, Any], seeds: List[int],
    cache: Dict[Tuple[int, str, int, int], Tuple[float, int, int]], gid: int,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Optional[Dict[str, Any]]:
    """Score J = mean over models of (CV RMSE / Naive RMSE), per fold, averaged over seeds."""
    n_folds = len(evaluator.folds)
    if pool is not None:
        missing = [(gid, model, fold, seed) for seed in seeds
                   for fold in range(1, n_folds + 1) for model in models
                   if (gid, model, fold, seed) not in cache]
        jobs = [(model, _grid_hp(model, grid_point), fold, seed)
                for _, model, fold, seed in missing]
        for key, result in zip(missing, pool.map(_run_grid_job, jobs)):
            status, score, epoch, count = result
            if status != "ok":
                return None
            cache[key] = (score, epoch, count)
    rel = np.zeros((len(seeds), n_folds, len(models)))
    rmse = np.zeros_like(rel)
    epochs: Dict[str, List[int]] = {m: [] for m in models}
    params: Dict[str, int] = {}
    for si, seed in enumerate(seeds):
        for fi in range(n_folds):
            for mi, m in enumerate(models):
                key = (gid, m, fi + 1, seed)
                if key not in cache:
                    st, r, ep, n_p = _eval_fold_es(evaluator, m, _grid_hp(m, grid_point), fi + 1, seed)
                    if st != "ok":
                        return None
                    cache[key] = (r, ep, n_p)
                r, ep, n_p = cache[key]
                rmse[si, fi, mi] = r
                rel[si, fi, mi] = r / evaluator.naive_rmse[fi + 1]
                epochs[m].append(ep)
                params[m] = n_p
    fold_j = rel.mean(axis=(0, 2))
    return {
        "J_mean": float(fold_j.mean()),
        "J_se": _fold_se(fold_j),
        "total_n_params": int(sum(params.values())),
        "rmse_by_model": {m: float(rmse[:, :, mi].mean()) for mi, m in enumerate(models)},
        "epoch_by_model": {m: int(np.median(epochs[m])) for m in models},
        "shared_epoch": int(np.median([epoch for values in epochs.values() for epoch in values])),
    }


def run_shared_grid(
    evaluator: RocvEvaluator,
    models: List[str],
    top_k: int,
    stage_a_seed: int,
    confirm_seeds: List[int],
    out_dir: Path,
    resume: bool = False,
    hidden_grid: Optional[List[int]] = None,
    pool: Optional[ProcessPoolExecutor] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    search_grid = dict(SHARED_GRID)
    if hidden_grid is not None:
        search_grid["hidden"] = hidden_grid
    keys = list(search_grid)
    grid = [dict(zip(keys, vals)) for vals in itertools.product(*(search_grid[k] for k in keys))]
    print(f"=== Running shared_tuned (Grid Search, {len(grid)} combos x {len(models)} models x "
          f"{len(evaluator.folds)} folds, max {GRID_MAX_EPOCHS} ep, patience {GRID_PATIENCE}) ===", flush=True)
    cache: Dict[Tuple[int, str, int, int], Tuple[float, int, int]] = {}

    # Stage A: 1 seed, full grid
    stage_a_path = out_dir / "grid_stage_a.csv"
    rows = pd.read_csv(stage_a_path).to_dict("records") if resume and stage_a_path.exists() else []
    for gid, row in enumerate(rows):
        if gid >= len(grid) or row["grid_id"] != gid or any(row[k] != grid[gid][k] for k in keys):
            raise ValueError("Saved Stage A rows do not match the configured grid.")
        if not all(f"rmse_{m}" in row for m in models):
            raise ValueError("Saved Stage A rows do not match the selected models.")
    for gid in range(len(rows), len(grid)):
        gp = grid[gid]
        t0 = time.perf_counter()
        sc = _score_grid_point(evaluator, models, gp, [stage_a_seed], cache, gid, pool)
        elapsed = round(time.perf_counter() - t0, 2)
        row = {"grid_id": gid, **gp, "status": "ok" if sc else "failed", "elapsed_sec": elapsed}
        if sc:
            row.update({"J_mean": sc["J_mean"], "J_se": sc["J_se"], "total_n_params": sc["total_n_params"],
                        **{f"rmse_{m}": v for m, v in sc["rmse_by_model"].items()},
                        **{f"best_epoch_{m}": v for m, v in sc["epoch_by_model"].items()}})
            print(f"  [grid {gid+1}/{len(grid)}] {gp} J={sc['J_mean']:.4f} ({elapsed}s)", flush=True)
        else:
            row["J_mean"] = float("inf")
            print(f"  [grid {gid+1}/{len(grid)}] {gp} FAILED", flush=True)
        rows.append(row)
        pending = stage_a_path.with_suffix(".tmp")
        pd.DataFrame(rows).to_csv(pending, index=False)
        pending.replace(stage_a_path)

    stage_a = pd.DataFrame(rows)
    top = stage_a.loc[stage_a["status"] == "ok"].sort_values("J_mean").head(int(top_k))
    if top.empty:
        raise RuntimeError("All grid combinations failed.")

    # Stage B: confirm top-k with several seeds, select by 1-SE rule
    print(f"  Stage B: confirming top {len(top)} combos with seeds {confirm_seeds}", flush=True)
    cands = []
    for _, r in top.iterrows():
        gid = int(r["grid_id"])
        gp = grid[gid]
        sc = _score_grid_point(evaluator, models, gp, confirm_seeds, cache, gid, pool)
        if sc:
            cands.append({"grid_id": gid, "gp": gp, **sc})
    if not cands:
        raise RuntimeError("All Stage B combinations failed.")

    best = min(cands, key=lambda c: c["J_mean"])
    threshold = best["J_mean"] + best["J_se"]
    eligible = [c for c in cands if c["J_mean"] <= threshold]
    winner = min(eligible, key=lambda c: (c["total_n_params"], c["J_mean"]))

    pd.DataFrame([{
        "grid_id": c["grid_id"], **c["gp"], "J_mean": c["J_mean"], "J_se": c["J_se"],
        "total_n_params": c["total_n_params"], "within_1se": c["J_mean"] <= threshold,
        **{f"rmse_{m}": v for m, v in c["rmse_by_model"].items()},
        **{f"epoch_{m}": v for m, v in c["epoch_by_model"].items()},
        "shared_epoch": c["shared_epoch"],
        "selected": c is winner,
    } for c in cands]).to_csv(out_dir / "grid_stage_b.csv", index=False)

    locked = {
        m: build_locked_entry(m, _grid_hp(m, winner["gp"]), winner["shared_epoch"], "shared_tuned")
        for m in models
    }
    edge = [k for k in keys if winner["gp"][k] in (min(search_grid[k]), max(search_grid[k]))
            and len(search_grid[k]) > 2]
    info = {
        "grid": search_grid,
        "winner": winner["gp"],
        "winner_J_mean": winner["J_mean"],
        "winner_J_se": winner["J_se"],
        "retrain_epochs": winner["shared_epoch"],
        "median_best_epoch_by_model": winner["epoch_by_model"],
        "n_within_1se": len(eligible),
        "insensitive_to_hp": len(eligible) > 1,
        "winner_on_grid_edge": edge,
    }
    if edge:
        print(f"  WARNING: winner lies on grid edge for {edge}; consider extending SHARED_GRID.", flush=True)
    if len(eligible) > 1:
        print(f"  NOTE: {len(eligible)} confirmed combinations are within 1 SE.", flush=True)
    return locked, info


def run_per_model(
    evaluator: RocvEvaluator,
    models: List[str],
    n_trials: int,
    top_k: int,
    stage_a_seed: int,
    confirm_seeds: List[int],
    sampler_seed: int,
    prune: bool,
    resume: bool,
    out_dir: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    print(f"=== Running per_model (Random Search, N={n_trials}/model) ===", flush=True)
    n_folds = len(evaluator.folds)
    locked: Dict[str, Any] = {}
    info: Dict[str, Any] = {}

    for model_name in models:
        print(f"--- Tuning {model_name} ---", flush=True)
        trials_csv = out_dir / f"trials_{model_name}.csv"
        stage_b_csv = out_dir / f"stage_b_{model_name}.csv"
        m_seed = int(sampler_seed) + CANONICAL_IDX[model_name] * 1000
        sampled = sample_unique_configs(n_trials, include_rank=(model_name != "LSTM"), sampler_seed=m_seed)

        done_ids = set()
        completed_2fold: List[float] = []
        if resume and trials_csv.exists():
            prev = pd.read_csv(trials_csv)
            done_ids = set(int(x) for x in prev["trial_id"].tolist())
            ok_full = prev.loc[(prev["status"] == "ok") & (~prev["pruned"]) & prev["two_fold_rmse"].notna()]
            completed_2fold = [float(x) for x in ok_full["two_fold_rmse"].tolist()]
            print(f"  Resuming {model_name}: {len(done_ids)}/{n_trials} trials already recorded.", flush=True)

        stage_a_cache: Dict[Tuple[int, int], Tuple[Dict[int, float], int]] = {}

        for tid, hp in enumerate(sampled):
            if tid in done_ids:
                continue
            t0 = time.perf_counter()
            fold_scores: Dict[int, Dict[int, float]] = {}
            n_params = 0
            pruned = False
            status = "ok"
            two_fold_rmse = float("nan")
            folds_done = 0

            for f in range(1, n_folds + 1):
                st, ep_map, n_p = evaluator.eval_fold_seed(model_name, hp, f, stage_a_seed)
                if st != "ok" or ep_map is None:
                    status = "failed"
                    break
                fold_scores[f] = ep_map
                n_params = n_p
                stage_a_cache[(tid, f)] = (ep_map, n_p)
                folds_done = f

                if prune and f == 2 and n_folds >= 3:
                    rmse_2_by_ep = {
                        ep: float(np.mean([fold_scores[1][ep], fold_scores[2][ep]]))
                        for ep in evaluator.epoch_candidates
                    }
                    two_fold_rmse = min(rmse_2_by_ep.values())
                    if len(completed_2fold) >= 6 and two_fold_rmse > float(np.median(completed_2fold)):
                        pruned = True
                        best_ep_2 = min(rmse_2_by_ep, key=lambda e: (rmse_2_by_ep[e], e))
                        append_csv_row(trials_csv, {
                            "trial_id": tid, "model": model_name, **hp, "n_params": n_params,
                            "best_epoch": best_ep_2, "two_fold_rmse": two_fold_rmse,
                            "rocv_rmse_mean": two_fold_rmse, "folds_completed": folds_done,
                            "pruned": True, "status": "ok",
                            "elapsed_sec": round(time.perf_counter() - t0, 2),
                        })
                        print(f"  [{model_name} {tid+1}/{n_trials}] pruned at fold 2 (2f_RMSE={two_fold_rmse:.2f})", flush=True)
                        break

            if pruned:
                continue
            if status != "ok":
                append_csv_row(trials_csv, {
                    "trial_id": tid, "model": model_name, **hp, "n_params": n_params,
                    "best_epoch": 0, "two_fold_rmse": two_fold_rmse,
                    "rocv_rmse_mean": float("inf"), "folds_completed": folds_done,
                    "pruned": False, "status": "failed",
                    "elapsed_sec": round(time.perf_counter() - t0, 2),
                })
                continue

            rmse_by_ep = {
                ep: float(np.mean([fold_scores[ff][ep] for ff in range(1, n_folds + 1)]))
                for ep in evaluator.epoch_candidates
            }
            best_ep = min(rmse_by_ep, key=lambda e: (rmse_by_ep[e], e))
            best_rmse = rmse_by_ep[best_ep]
            if math.isfinite(two_fold_rmse):
                completed_2fold.append(two_fold_rmse)
            elapsed = round(time.perf_counter() - t0, 2)
            append_csv_row(trials_csv, {
                "trial_id": tid, "model": model_name, **hp, "n_params": n_params,
                "best_epoch": best_ep, "two_fold_rmse": two_fold_rmse,
                "rocv_rmse_mean": best_rmse, "folds_completed": n_folds,
                "pruned": False, "status": "ok", "elapsed_sec": elapsed,
            })
            print(f"  [{model_name} {tid+1}/{n_trials}] RMSE={best_rmse:.2f} (ep={best_ep}, {elapsed}s)", flush=True)

        all_trials = pd.read_csv(trials_csv)
        unpruned = all_trials.loc[(all_trials["status"] == "ok") & (~all_trials["pruned"])].sort_values("rocv_rmse_mean")
        if unpruned.empty:
            raise RuntimeError(f"No valid unpruned trials completed for {model_name}.")
        top_df = unpruned.head(int(top_k))

        print(f"  {model_name} Stage B: confirming top {len(top_df)} configs with seeds {confirm_seeds}", flush=True)
        confirm_rows: List[Dict[str, Any]] = []
        se_candidates: List[Dict[str, Any]] = []

        for _, trow in top_df.iterrows():
            tid = int(trow["trial_id"])
            hp = hp_from_row(trow)
            fold_seed_maps: Dict[int, List[Dict[int, float]]] = {f: [] for f in range(1, n_folds + 1)}
            n_params = 0
            failed = False
            for f in range(1, n_folds + 1):
                for seed in confirm_seeds:
                    if seed == stage_a_seed and (tid, f) in stage_a_cache:
                        ep_map, n_p = stage_a_cache[(tid, f)]
                        st = "ok"
                    else:
                        st, ep_map, n_p = evaluator.eval_fold_seed(model_name, hp, f, seed)
                    if st != "ok" or ep_map is None:
                        failed = True
                        break
                    n_params = n_p
                    fold_seed_maps[f].append(ep_map)
                if failed:
                    break
            if failed:
                continue

            for ep in evaluator.epoch_candidates:
                fold_means = [float(np.mean([s[ep] for s in fold_seed_maps[f]])) for f in range(1, n_folds + 1)]
                mean_rmse = float(np.mean(fold_means))
                se_rmse = _fold_se(fold_means)
                confirm_rows.append({
                    "trial_id": tid, "model": model_name, **hp, "epoch": ep,
                    "n_params": n_params, "rocv_rmse_mean": mean_rmse, "rocv_rmse_se": se_rmse,
                    "selected": False,
                })
                se_candidates.append({
                    "trial_id": tid, "hp": hp, "epoch": ep, "n_params": n_params,
                    "mean_rmse": mean_rmse, "se_rmse": se_rmse, "row_idx": len(confirm_rows) - 1,
                })

        if not se_candidates:
            raise RuntimeError(f"All Stage B candidates failed for {model_name}.")

        winner = select_by_1se(se_candidates, "mean_rmse", "se_rmse", "n_params")
        confirm_rows[winner["row_idx"]]["selected"] = True
        pd.DataFrame(confirm_rows).to_csv(stage_b_csv, index=False)

        locked[model_name] = build_locked_entry(model_name, winner["hp"], int(winner["epoch"]), "per_model")
        info[model_name] = {
            "hp": winner["hp"], "chosen_epoch": int(winner["epoch"]),
            "n_params": int(winner["n_params"]), "rocv_rmse_mean": float(winner["mean_rmse"]),
            "n_trials_total": int(len(all_trials)), "n_pruned": int(all_trials["pruned"].sum()),
        }

    return locked, info


def parse_csv_list(raw: str) -> List[str]:
    return [x.strip() for x in raw.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True, choices=["shared", "shared_tuned", "per_model"])
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--top-k", type=int, default=None,
                        help="Stage B top-k (default 3 for shared_tuned, 5 for per_model)")
    parser.add_argument("--models", type=str, default=",".join(DL_MODELS))
    parser.add_argument("--epochs", type=str, default=",".join(str(e) for e in SEARCH_SPACE["epochs"]))
    parser.add_argument("--stage-a-seed", type=int, default=42)
    parser.add_argument("--confirm-seeds", type=str, default="42,102,202")
    parser.add_argument("--sampler-seed", type=int, default=2026)
    parser.add_argument("--no-prune", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, default=1,
                        help="CPU processes for independent shared-grid fits.")
    parser.add_argument("--extend-hidden", action="store_true",
                        help="Append one hidden size beyond the selected grid boundary and resume.")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")

    torch.set_num_threads(1)

    models = parse_csv_list(args.models)
    for m in models:
        if m not in CANONICAL_IDX:
            raise ValueError(f"Unknown model {m!r}. Supported: {DL_MODELS}")
    epoch_candidates = [int(x) for x in parse_csv_list(args.epochs)]
    confirm_seeds = [int(x) for x in parse_csv_list(args.confirm_seeds)]

    out_dir = args.output if args.output is not None else TUNING_DIR / args.scenario
    if out_dir.exists():
        if args.overwrite:
            shutil.rmtree(out_dir)
        elif not args.resume:
            raise FileExistsError(f"Output directory exists: {out_dir}. Pass --overwrite or --resume.")
    out_dir.mkdir(parents=True, exist_ok=True)

    data = pd.read_csv(COMMON["dataset_path"]).sort_values("date").reset_index(drop=True)
    train = data[data[COMMON["date_col"]] <= COMMON["train_end"]].copy()
    n_folds, block = 5, 200
    folds = [(len(train) - j * block, len(train) - (j - 1) * block) for j in range(n_folds, 0, -1)]

    t_start = time.perf_counter()
    evaluator = RocvEvaluator(train, folds, epoch_candidates)

    if args.scenario == "shared":
        shared_hp = SCENARIOS["shared"]
        locked = {m: build_locked_entry(m, shared_hp, shared_hp["epochs"], "shared") for m in models}
        details = {"shared_hp": shared_hp, "epoch_selection": "fixed"}
    elif args.scenario == "shared_tuned":
        hidden_grid = None
        if args.extend_hidden:
            previous = json.loads((out_dir / "tuning_summary.json").read_text(encoding="utf-8"))
            previous_details = previous["details"]
            if "hidden" not in previous_details["winner_on_grid_edge"]:
                raise ValueError("The selected hidden size is not on a grid boundary.")
            hidden_grid = list(previous_details["grid"]["hidden"])
            selected_hidden = previous_details["winner"]["hidden"]
            hidden_grid.append(selected_hidden * 2 if selected_hidden == max(hidden_grid)
                               else max(1, selected_hidden // 2))
        pool_context = ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_grid_worker,
            initargs=(train, folds, epoch_candidates, GRID_MAX_EPOCHS),
        ) if args.workers > 1 else nullcontext()
        with pool_context as pool:
            locked, details = run_shared_grid(
                evaluator, models, args.top_k or 3, args.stage_a_seed, confirm_seeds,
                out_dir, args.resume, hidden_grid, pool,
            )
    else:
        locked, details = run_per_model(
            evaluator, models, args.trials, args.top_k or 5, args.stage_a_seed,
            confirm_seeds, args.sampler_seed, not args.no_prune, args.resume, out_dir,
        )

    wall_sec = round(time.perf_counter() - t_start, 2)
    save_json(out_dir / "locked_configs.json", locked)
    save_json(out_dir / "tuning_summary.json", {
        "scenario": args.scenario,
        "models": models,
        "trials": int(args.trials),
        "top_k": args.top_k,
        "epoch_candidates": epoch_candidates,
        "stage_a_seed": int(args.stage_a_seed),
        "confirm_seeds": confirm_seeds,
        "sampler_seed": int(args.sampler_seed),
        "prune": not args.no_prune,
        "wall_clock_sec": wall_sec,
        "naive_fold_rmses": evaluator.naive_rmse,
        "details": details,
        "locked_configs": locked,
    })
    print(f"Finished {args.scenario} in {wall_sec}s -> {out_dir / 'locked_configs.json'}", flush=True)


if __name__ == "__main__":
    main()
