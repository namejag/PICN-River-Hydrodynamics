from __future__ import annotations

import os
import time

import numpy as np
import pandas as pd
import torch

from config import Config
from data_utils import build_dataset

BEST = dict(
    x_input_mode="none",
    norm_mode="minmax",
    hard_area=True,
    w_area=1.0,
    lambda_phys=0.003,
    lambda_mom=0.003,
    lambda_closure=0.01,
    lambda_bc=0.10,
    lambda_ic=0.10,
    context_mode="local",
    epochs=120,
    patience=30,
    batch_size=256,
    lr=1.0e-3,
    collocation_points=1024,
    test_section="S11",
    val_sections=("S9", "S10"),
)

DEFAULT_SEEDS = (42, 7, 13, 21, 31)


def make_config(out_dir: str | None = None, **over) -> Config:
    kw = dict(BEST)
    kw.update(over)
    out_dir = out_dir or Config.out_dir
    os.makedirs(out_dir, exist_ok=True)
    return Config(out_dir=out_dir, **kw)


def dev():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build(cfg: Config):
    return build_dataset(cfg)


def metric_row(res: dict) -> dict:
    row = {"n": res["n"]}
    for k in ("A", "Q", "z"):
        for m in ("RMSE", "MAE", "NSE", "SMAPE"):
            row[f"{k}_{m}"] = float(res[k][m])
    return row


def eval_on_section(model, ds, geom_feat, section: str) -> dict:
    from train import evaluate_df
    df = ds.frame[ds.frame["断面"] == section].sort_values("t_h").reset_index(drop=True)
    return evaluate_df(model, ds, df, geom_feat.to(dev()), dev())


def predict_table(model, ds, geom_feat, section: str) -> pd.DataFrame:
    from train import predict
    df = ds.frame[ds.frame["断面"] == section].sort_values("t_h").reset_index(drop=True)
    geom = getattr(model, "_geom", None)
    pred = predict(model, ds, df, geom_feat.to(dev()), device=dev(), geom=geom)
    truth = df[["流量面积", "流量m3/s", "水面高程m"]].to_numpy(dtype=np.float64)
    return pd.DataFrame({
        "断面": section,
        "时间h": df["t_h"].to_numpy(),
        "A_ref": truth[:, 0], "A_pred": pred[:, 0],
        "Q_ref": truth[:, 1], "Q_pred": pred[:, 1],
        "z_ref": truth[:, 2], "z_pred": pred[:, 2],
    })


def all_section_metrics(model, ds, geom_feat, sections=None) -> pd.DataFrame:
    secs = list(sections) if sections is not None else list(ds.sections)
    rows = []
    for s in secs:
        if s not in ds.sections:
            continue
        try:
            res = eval_on_section(model, ds, geom_feat, s)
        except Exception as exc:              # noqa: BLE001
            print(f"[warn] 断面 {s} 评估失败: {exc}", flush=True)
            continue
        role = ("测试" if s == ds.test_section else
                "验证" if s in ds.val_sections else "训练")
        rows.append({"断面": s, "角色": role, **metric_row(res)})
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, group_cols, metrics) -> pd.DataFrame:
    g = df.groupby(list(group_cols))[list(metrics)].agg(["mean", "std"])
    g.columns = [f"{a}_{b}" for a, b in g.columns]
    return g.reset_index()


def pm(mean, std, nd: int = 3, unit: str = "") -> str:
    if mean is None or (isinstance(mean, float) and not np.isfinite(mean)):
        return "n/a"
    s = "" if std is None or not np.isfinite(std) else f" ± {std:.{nd}f}"
    return f"{mean:.{nd}f}{s}{unit}"


def save_csv(df: pd.DataFrame, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"[out] {path}", flush=True)
    return path


def save_text(lines, path: str) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"[out] {path}", flush=True)
    return path


def stamp() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")
