from __future__ import annotations

import os
import sys
import time
import argparse

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment_utils import (BEST, DEFAULT_SEEDS, build, dev,
                              eval_on_section, make_config,
                              metric_row, predict_table, save_csv, save_text, stamp)
from train import train_one, metrics

OUT_DIR = None

# (变体标签, 中文说明, 配置覆盖) —— 唯一差别就是 use_ic_loss
VARIANTS = [
    ("PICN-Full", "完整 PICN，初始条件损失开启 (lambda_ic=0.10)", {"use_ic_loss": True}),
    ("PICN-NoIC", "去掉初始条件损失 (lambda_ic=0)", {"use_ic_loss": False}),
]

EVAL_SECTIONS = ("S9", "S10", "S11")
VARS = ("A", "Q", "z")
UNITS = {"A": "m2", "Q": "m3/s", "z": "m"}


def initial_phase_row(pred_df: pd.DataFrame, init_hours: float) -> dict:
    """取预测时间序列中 时间h <= init_hours 的前缀，按与全文一致的 metrics 算指标。"""
    sub = pred_df[pred_df["时间h"] <= init_hours]
    row = {"n_init": int(len(sub))}
    for v in VARS:
        ref = sub[f"{v}_ref"].to_numpy(dtype=np.float64)
        prd = sub[f"{v}_pred"].to_numpy(dtype=np.float64)
        if len(ref) == 0:
            for m in ("RMSE", "MAE", "NSE", "SMAPE"):
                row[f"{v}_{m}"] = np.nan
            continue
        m = metrics(ref, prd)
        for k in ("RMSE", "MAE", "NSE", "SMAPE"):
            row[f"{v}_{k}"] = float(m[k])
    return row


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description="初始条件损失消融：PICN-Full vs PICN-NoIC")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--epochs", type=int, default=BEST["epochs"])
    ap.add_argument("--init-hours", type=float, default=24.0,
                    help="洪水初始阶段的时间窗口（小时，从 t=0 起），默认 24 h")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    epochs = args.epochs
    init_hours = float(args.init_hours)

    root = args.out_dir or os.path.dirname(os.path.abspath(__file__))
    OUT_DIR = os.path.abspath(os.path.join(root, "outputs", "ic_ablation"))
    os.makedirs(OUT_DIR, exist_ok=True)

    print("=" * 90)
    print(f"[IC 消融] 开始  {stamp()}")
    print(f"[IC 消融] 变体  PICN-Full (use_ic_loss=True)  vs  PICN-NoIC (use_ic_loss=False)")
    print(f"[IC 消融] 其余配置完全相同：x_input_mode={BEST['x_input_mode']}  "
          f"norm_mode={BEST['norm_mode']}  hard_area={BEST['hard_area']}  "
          f"w_area={BEST['w_area']}  lambda_phys={BEST['lambda_phys']}")
    print(f"[IC 消融] 划分  训练=除{{S9,S10,S11}}  验证=S9,S10  测试=S11  评估断面={EVAL_SECTIONS}")
    print(f"[IC 消融] 种子  {seeds}  epochs={epochs}  初始阶段窗口=前 {init_hours:g} h")
    print("=" * 90, flush=True)

    base_cfg = make_config(OUT_DIR, epochs=epochs, patience=min(30, epochs),
                           seeds=tuple(seeds))
    ds = build(base_cfg)
    dev_ = dev()

    rows = []
    for tag, desc, over in VARIANTS:
        t_all = time.time()
        cfg = make_config(OUT_DIR, epochs=epochs, patience=min(30, epochs),
                          seeds=tuple(seeds))
        for k, v in over.items():
            setattr(cfg, k, v)          # 唯一改动：use_ic_loss
        print(f"\n[IC 消融] >>> {tag}: {desc}  (use_ic_loss={cfg.use_ic_loss}, "
              f"lambda_ic={cfg.lambda_ic})", flush=True)

        for sd in seeds:
            t0 = time.time()
            model, gf, info, _ = train_one(cfg, ds, seed=sd, tag=f"IC_{tag}_{sd}")
            gf = gf.to(dev_)

            for sec in EVAL_SECTIONS:
                # ---- (a) 全时段 ----
                res = eval_on_section(model, ds, gf, sec)
                rows.append({
                    "variant": tag, "seed": sd, "section": sec, "phase": "full",
                    "best_epoch": info["best_epoch"], "seconds": info["seconds"],
                    "n": res["n"], **metric_row(res),
                })

                # ---- (b) 洪水初始阶段 ----
                pt = predict_table(model, ds, gf, sec)
                rows.append({
                    "variant": tag, "seed": sd, "section": sec, "phase": "initial",
                    "best_epoch": info["best_epoch"], "seconds": info["seconds"],
                    **initial_phase_row(pt, init_hours),
                })

            last = next(r for r in reversed(rows) if r["variant"] == tag and r["seed"] == sd)
            print(f"[IC 消融] {tag} seed {sd:>3}  S11 全时段 A_NSE={last['A_NSE']:+.4f}  "
                  f"A_RMSE={last['A_RMSE']:.3f} m2  ({time.time()-t0:.0f}s)", flush=True)

        print(f"[IC 消融] <<< {tag} 完成，用时 {time.time()-t_all:.0f}s", flush=True)

    # ---------------- 落盘 ----------------
    per_seed = pd.DataFrame(rows)
    save_csv(per_seed, os.path.join(OUT_DIR, "ic_ablation_per_seed.csv"))

    metric_cols = [f"{v}_{m}" for v in VARS for m in ("RMSE", "MAE", "NSE", "SMAPE")]
    grouped = (per_seed.groupby(["phase", "section", "variant"])[metric_cols]
               .agg(["mean", "std"]).reset_index())
    grouped.columns = ["_".join([str(x) for x in c if x != ""]).strip("_")
                       for c in grouped.columns]
    save_csv(grouped, os.path.join(OUT_DIR, "ic_ablation_summary.csv"))

    def pick(phase, section, variant):
        return grouped[(grouped["phase"] == phase) &
                       (grouped["section"] == section) &
                       (grouped["variant"] == variant)]

    # ---------------- Markdown 结果表 ----------------
    lines = [
        "# 初始条件损失消融：PICN-Full vs PICN-NoIC", "",
        f"配置：`use_ic_loss` 是两变体唯一差别；其余与主实验一致 "
        f"(`lambda_ic`=0.10 仅在 Full 生效)。种子 {seeds}，"
        f"初始阶段定义为前 {init_hours:g} h。", "",
        "指标基于 **HEC-RAS 参考解**计算；初始条件损失仅用 10 个训练断面的 HEC-RAS 初始状态，",
        "S9/S10/S11 的初始状态均未进入该损失。数值为 5 种子 mean ± std。", "",
    ]

    for phase, pname in (("full", "全时段"), ("initial", f"洪水初始阶段（前 {init_hours:g} h）")):
        lines += [f"## {pname}", "",
                  "| 断面 | 变体 | " + " | ".join(
                      f"{v} RMSE ({UNITS[v]}) | {v} NSE" for v in VARS) + " |",
                  "|---|---|" + "---|---|" * len(VARS)]
        for sec in EVAL_SECTIONS:
            for vtag in ("PICN-Full", "PICN-NoIC"):
                g = pick(phase, sec, vtag)
                cells = []
                for v in VARS:
                    cells.append("{:.3f} ± {:.3f}".format(
                        g[f"{v}_RMSE_mean"].iloc[0], g[f"{v}_RMSE_std"].iloc[0])
                        if not g.empty and np.isfinite(g[f"{v}_RMSE_mean"].iloc[0])
                        else "n/a")
                    cells.append("{:+.4f} ± {:.4f}".format(
                        g[f"{v}_NSE_mean"].iloc[0], g[f"{v}_NSE_std"].iloc[0])
                        if not g.empty and np.isfinite(g[f"{v}_NSE_mean"].iloc[0]) else "n/a")
                lines.append(f"| {sec} | {vtag} | " + " | ".join(cells) + " |")
            lines.append("")

    save_text(lines, os.path.join(OUT_DIR, "Table_ic_ablation.md"))

    print("\n" + "=" * 90)
    print("【IC 消融完成】S11 全时段 A_NSE：")
    for vtag in ("PICN-Full", "PICN-NoIC"):
        g = pick("full", "S11", vtag)
        if not g.empty:
            print(f"  {vtag}: {g['A_NSE_mean'].iloc[0]:+.4f} ± {g['A_NSE_std'].iloc[0]:.4f}  "
                  f"(A_RMSE {g['A_RMSE_mean'].iloc[0]:.3f} m2)")
    print(f"  输出目录: {OUT_DIR}")
    print("=" * 90)


if __name__ == "__main__":
    main()
