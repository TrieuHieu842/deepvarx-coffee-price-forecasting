"""Screen input lags with point LSTM and dual-branch LSTM-X on Train."""

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
from torch import nn

from modules.common_metrics import compute_point_metrics_full
from modules.dl_config import get_dl_config
from modules.models.deepvar_model import build_faithful_tensors, set_reproducible_seed
from scripts.run_dl_lag_comparison import build_rocv_fold_slices


class PointLSTM(nn.Module):
    def __init__(self, hidden, dropout, exog):
        super().__init__()
        self.y = nn.LSTM(4, hidden, batch_first=True)
        self.x = nn.LSTM(6, hidden, batch_first=True) if exog else None
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden * (2 if exog else 1), 4))

    def forward(self, y, x):
        h = self.y(y)[0][:, -1]
        if self.x is not None:
            h = torch.cat((h, self.x(x)[0][:, -1]), dim=1)
        return self.head(h)


def score(job):
    data, cutoff, cfg, p, q, fold, seeds = job
    torch.set_num_threads(1)
    ts = build_faithful_tensors(
        data, cfg["date_col"], cfg["endog_cols"], cfg["imputed_flag_cols"], cutoff,
        exog_cols=cfg["exog_cols"] if q else [], l_max=20, seq_len=max(p, q), full_fit=True,
    )
    tr, ev = ts["subtrain"], ts["test"]
    x = torch.from_numpy(tr["X"])
    z = torch.from_numpy(ev["X"])
    y = torch.from_numpy(tr["y_scaled"])
    m = torch.from_numpy(tr["obs_mask"])
    preds = []
    for seed in seeds:
        set_reproducible_seed(seed, True)
        net = PointLSTM(cfg["hidden"], cfg["dropout"], q > 0)
        opt = torch.optim.AdamW(net.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        gen = torch.Generator().manual_seed(seed)
        for _ in range(cfg["epochs"]):
            net.train()
            for idx in torch.randperm(len(x), generator=gen).split(cfg["batch"]):
                opt.zero_grad()
                pred = net(x[idx, -p:, :4], x[idx, -q:, 4:])
                loss = ((pred - y[idx]).square() * m[idx]).sum() / m[idx].sum().clamp(min=1)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1)
                opt.step()
        net.eval()
        with torch.no_grad():
            pred = net(z[:, -p:, :4], z[:, -q:, 4:]).numpy()
        preds.append(ev["anchor_level"] * (1 + pred * ts["ret_std"] + ts["ret_mean"]))
    rmse = compute_point_metrics_full(ev["target_level"], np.mean(preds, axis=0),
                                      ev["anchor_level"], ev["obs_mask"])["obs_RMSE"]
    return {"p": p, "q": q, "fold": fold, "rmse": rmse}


def main():
    out = Path("experiments/lstm_lag_discovery")
    out.mkdir(parents=True, exist_ok=False)
    cfg = get_dl_config("DeepVARX", "shared_tuned")
    data = pd.read_csv(cfg["dataset_path"]).sort_values("date")
    train = data[data.date <= cfg["train_end"]].reset_index(drop=True)
    folds = build_rocv_fold_slices(len(train), 5, 200)
    seeds = cfg["seeds"]
    pairs = [(p, q) for p in (3, 5, 10, 15) for q in (0, 1, 2, 7, 20)]
    with ProcessPoolExecutor(max_workers=10) as pool:
        for label, these_seeds in (("screen", seeds[:1]), ("ensemble", seeds)):
            jobs = [(train.iloc[:b], train.date.iloc[a - 1], cfg, p, q, i, these_seeds)
                    for p, q in pairs for i, (a, b) in enumerate(folds, 1)]
            rows = []
            for i, row in enumerate(pool.map(score, jobs), 1):
                rows.append(row)
                if i % 5 == 0:
                    print(f"{label}: {i // 5}/{len(pairs)}", flush=True)
            detail = pd.DataFrame(rows)
            detail.to_csv(out / f"{label}_folds.csv", index=False)
            ranked = detail.groupby(["p", "q"], as_index=False).rmse.mean().sort_values("rmse")
            ranked.to_csv(out / f"{label}_summary.csv", index=False)
            if label == "screen":
                short = pd.concat([ranked.query("q == 0").head(2), ranked.query("q > 0").head(3),
                                   ranked.query("q == 20").head(1)])
                pairs = list(short[["p", "q"]].drop_duplicates().itertuples(index=False, name=None))
    meta = {"cutoff": cfg["train_end"], "epochs": cfg["epochs"], "seeds": seeds,
            "criterion": "Mean fold RMSE of ensemble price forecasts", "test_used": False}
    (out / "protocol.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(ranked.to_string(index=False))


if __name__ == "__main__":
    main()
