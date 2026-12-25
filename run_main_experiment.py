from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment_utils import (BEST, DEFAULT_SEEDS, all_section_metrics,
                              build, dev, eval_on_section, make_config,
                              metric_row, pm, predict_table, save_csv, save_text, stamp)
from train import train_one

OUT_DIR = None


def main():
    global OUT_DIR
    import argparse
    ap = argparse.ArgumentParser(description="PICN 主实验：测试断面 S11 的最终结果")
    ap.add_argument("--out-dir", default="", help="输出目录（默认 outputs/main）")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--epochs", type=int, default=BEST["epochs"])
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    epochs = args.epochs

    root = args.out_dir or os.path.dirname(os.path.abspath(__file__))
    OUT_DIR = os.path.abspath(os.path.join(root, "outputs", "main"))
    os.makedirs(OUT_DIR, exist_ok=True)

    cfg = make_config(OUT_DIR, epochs=epochs, patience=min(30, epochs), seeds=tuple(seeds))
    print("=" * 88)
    print(f"[主实验] 开始  {stamp()}")
    print(f"[主实验] 配置  x_input_mode={cfg.x_input_mode}  norm_mode={cfg.norm_mode}  "
          f"hard_area={cfg.hard_area}  w_area={cfg.w_area}  lambda_phys={cfg.lambda_phys}")
    print(f"[主实验] 划分  训练=全部除{{S9,S10,S11}}  验证=S9,S10  测试=S11")
    print(f"[主实验] 种子  {seeds}  epochs={epochs}")
    print("=" * 88, flush=True)

    ds = build(cfg)
    dev_ = dev()

    per_seed_rows = []      # 每个种子一行：测试断面汇总
    persec_rows = []        # 逐种子 × 逐断面
    pred_frames = []        # 测试断面时间序列（画折线图）
    loss_hist = []

    for sd in seeds:
        t0 = time.time()
        model, gf, info, hist = train_one(cfg, ds, seed=sd, tag=f"PICN_main_{sd}",
                                          lambda_phys=cfg.lambda_phys)
        gf = gf.to(dev_)

        # ---- 测试断面 S11 ----
        res = eval_on_section(model, ds, gf, cfg.test_section)
        row = {"seed": sd, "best_epoch": info["best_epoch"], "best_val": info["best_val"],
               "seconds": info["seconds"], "deriv_rel_rms": info.get("derivative_check", {}).get("rel_rms"),
               **metric_row(res)}
        per_seed_rows.append(row)
        print(f"[主实验] seed {sd:>3}  测试 A_NSE={row['A_NSE']:+.4f}  "
              f"A_RMSE={row['A_RMSE']:.3f} m²  Q_NSE={row['Q_NSE']:+.4f}  "
              f"z_NSE={row['z_NSE']:+.4f}  ({time.time()-t0:.0f}s)", flush=True)

        # ---- 测试断面预测序列（画折线图）----
        pt = predict_table(model, ds, gf, cfg.test_section)
        pt.insert(0, "seed", sd)
        pred_frames.append(pt)

        # ---- 全部 13 个断面（分组统计）----
        sec_df = all_section_metrics(model, ds, gf)
        sec_df.insert(0, "seed", sd)
        persec_rows.append(sec_df)

        h = hist.copy()
        h.insert(0, "seed", sd)
        loss_hist.append(h)

    # ---------------- 落盘 ----------------
    per_seed = pd.DataFrame(per_seed_rows)
    persec = pd.concat(persec_rows, ignore_index=True)
    preds = pd.concat(pred_frames, ignore_index=True)
    hist = pd.concat(loss_hist, ignore_index=True)

    save_csv(per_seed, os.path.join(OUT_DIR, "main_per_seed.csv"))
    save_csv(persec, os.path.join(OUT_DIR, "main_per_section.csv"))
    save_csv(preds, os.path.join(OUT_DIR, "main_predictions_test.csv"))
    save_csv(hist, os.path.join(OUT_DIR, "main_training_history.csv"))

    # ---- 汇总表 ----
    lines = ["# 主结果 —— PICN 在目标断面 S11（5 种子 mean ± std）", "",
             f"配置：`x_input_mode={cfg.x_input_mode}` / `norm_mode={cfg.norm_mode}` / "
             f"`hard_area=True` / `w_area={cfg.w_area}` / `lambda_phys={cfg.lambda_phys}` / "
             f"`epochs={epochs}` / 种子 {seeds}",
             "",
             "指标基于 **HEC-RAS 参考值**计算（非实测）。", "",
             "## 测试断面 S11", "",
             "| 变量 | RMSE | 单位 | MAE | 单位 | SMAPE | NSE |",
             "|---|---|---|---|---|---|---|"]
    units = {"A": "m²", "Q": "m³/s", "z": "m"}
    names = {"A": "过水面积 A", "Q": "流量 Q", "z": "水面高程 z"}
    for var in ("A", "Q", "z"):
        lines.append(
            f"| {names[var]} | {pm(per_seed[f'{var}_RMSE'].mean(), per_seed[f'{var}_RMSE'].std(), 3, ' ' + units[var])} "
            f"| {units[var]} | {pm(per_seed[f'{var}_MAE'].mean(), per_seed[f'{var}_MAE'].std(), 3, ' ' + units[var])} "
            f"| {units[var]} | {pm(per_seed[f'{var}_SMAPE'].mean(), per_seed[f'{var}_SMAPE'].std(), 4)} "
            f"| {pm(per_seed[f'{var}_NSE'].mean(), per_seed[f'{var}_NSE'].std(), 4)} |")

    lines += ["", "## 逐断面结果", "",
              "| 角色 | 断面 | A RMSE (m²) | A NSE | Q NSE | z NSE |", "|---|---|---|---|---|---|"]
    for role in ("训练", "验证", "测试"):
        sub = persec[persec["角色"] == role]
        for s in sorted(sub["断面"].unique(), key=lambda x: int(str(x)[1:])):
            g = sub[sub["断面"] == s]
            lines.append(
                f"| {role} | {s} | {pm(g['A_RMSE'].mean(), g['A_RMSE'].std(), 3)} "
                f"| {pm(g['A_NSE'].mean(), g['A_NSE'].std(), 4)} "
                f"| {pm(g['Q_NSE'].mean(), g['Q_NSE'].std(), 4)} "
                f"| {pm(g['z_NSE'].mean(), g['z_NSE'].std(), 4)} |")

    lines += ["", "## 每个种子", "",
              "| seed | best epoch | val score | A RMSE (m²) | A NSE | Q NSE | z NSE |",
              "|---|---|---|---|---|---|---|"]
    for _, r in per_seed.iterrows():
        lines.append(f"| {int(r['seed'])} | {int(r['best_epoch'])} | {r['best_val']:.4f} "
                     f"| {r['A_RMSE']:.3f} | {r['A_NSE']:+.4f} | {r['Q_NSE']:+.4f} | {r['z_NSE']:+.4f} |")
    lines.append("")
    save_text(lines, os.path.join(OUT_DIR, "Table_main_results.md"))

    print("\n" + "=" * 88)
    print("【主实验完成】测试断面 S11 ——")
    print(f"  A  : RMSE {pm(per_seed['A_RMSE'].mean(), per_seed['A_RMSE'].std(), 3, ' m²')}"
          f"   MAE {pm(per_seed['A_MAE'].mean(), per_seed['A_MAE'].std(), 3, ' m²')}"
          f"   NSE {pm(per_seed['A_NSE'].mean(), per_seed['A_NSE'].std(), 4)}")
    print(f"  Q  : RMSE {pm(per_seed['Q_RMSE'].mean(), per_seed['Q_RMSE'].std(), 3, ' m³/s')}"
          f"   NSE {pm(per_seed['Q_NSE'].mean(), per_seed['Q_NSE'].std(), 4)}")
    print(f"  z  : RMSE {pm(per_seed['z_RMSE'].mean(), per_seed['z_RMSE'].std(), 3, ' m')}"
          f"   NSE {pm(per_seed['z_NSE'].mean(), per_seed['z_NSE'].std(), 4)}")
    print(f"  输出目录: {OUT_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    main()
