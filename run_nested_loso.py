from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from data_utils import SECTIONS, pick_val_sections
from experiment_utils import (BEST, DEFAULT_SEEDS, build, dev, eval_on_section,
                              make_config, metric_row, pm, save_csv, save_text, stamp)
from train import train_one

DEFAULT_LAMBDAS = [0.0, 0.003, 0.01, 0.05]


def choose_val_sections(ds, sec: str):
    """为外层留出断面 sec 挑 2 个折内验证断面；排除 S1/S13/sec/S11。

    S11 即使不是本折外层测试断面，也不允许进入任何折的模型选择，
    以保持与主实验完全一致的"主测试断面零参与选参"口径。
    """
    forbidden = ("S1", "S13", sec, ds.test_section)
    near = [s for s in SECTIONS if s in ds.sections
            and abs(int(s[1:]) - int(sec[1:])) == 1 and s not in forbidden]
    pool = list(near)
    if len(pool) < 2:
        for d in (2, 3):
            pool += [s for s in SECTIONS if s in ds.sections
                     and abs(int(s[1:]) - int(sec[1:])) == d
                     and s not in forbidden and s not in pool]
            if len(pool) >= 2:
                break
    if not pool:
        pool = [s for s in ds.sections if s not in forbidden]
    tr_guess = [s for s in ds.sections if s not in pool and s != sec]
    return pick_val_sections(ds.frame, ds.scalers, tr_guess, pool, n=2,
                             forbidden=forbidden)


def reference_ranges(ds, sec: str) -> dict:
    """留出断面 HEC-RAS 参考序列的极差（NRMSE 分母）。"""
    df = ds.frame[ds.frame["断面"] == sec]
    return {
        "A_range": float(df["流量面积"].max() - df["流量面积"].min()),
        "Q_range": float(df["流量m3/s"].max() - df["流量m3/s"].min()),
        "z_range": float(df["水面高程m"].max() - df["水面高程m"].min()),
    }


def main():
    ap = argparse.ArgumentParser(description="嵌套 LOSO：每折独立重选 λ_phys")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--seeds", default="42", help="逗号分隔；默认单种子 42")
    ap.add_argument("--lambdas", default=",".join(map(str, DEFAULT_LAMBDAS)),
                    help="内层连续性权重候选，逗号分隔")
    ap.add_argument("--epochs", type=int, default=BEST["epochs"])
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    lambdas = [float(x) for x in args.lambdas.split(",") if x.strip()]
    epochs = args.epochs
    sections = [s for s in SECTIONS if s not in ("S1", "S13")]

    root = args.out_dir or os.path.dirname(os.path.abspath(__file__))
    OUT_DIR = os.path.abspath(os.path.join(root, "outputs", "nested_loso"))
    os.makedirs(OUT_DIR, exist_ok=True)

    cfg = make_config(OUT_DIR, epochs=epochs, patience=min(30, epochs))
    ds = build(cfg)
    dev_ = dev()
    ranges = {s: reference_ranges(ds, s) for s in sections}

    print("=" * 90, flush=True)
    print(f"[Nested LOSO] 开始  {stamp()}", flush=True)
    print(f"[Nested LOSO] 外层 {len(sections)} 折 {sections}", flush=True)
    print(f"[Nested LOSO] 内层 λ_phys 网格 {lambdas}，按验证断面平均 A_NSE 选优", flush=True)
    print(f"[Nested LOSO] 种子 {seeds}；epochs={epochs}；外层留出断面完全隔离", flush=True)
    print("=" * 90, flush=True)

    fold_rows, inner_rows = [], []
    t_start = time.time()

    for sec in sections:
        val = choose_val_sections(ds, sec)
        tr = [s for s in ds.sections if s not in val and s != sec]
        if len(tr) < 6:
            print(f"[Nested LOSO] 跳过 {sec}（训练断面不足）", flush=True)
            continue
        rg = ranges[sec]

        for sd in seeds:
            # ---------------- 内层：逐 λ 训练，仅用折内验证断面选优 ----------------
            best = None
            for lam in lambdas:
                c = make_config(OUT_DIR, epochs=epochs, patience=min(30, epochs))
                model, gf, info, _ = train_one(
                    c, ds, seed=sd, train_sections=tr, val_sections=val,
                    test_section=sec, lambda_phys=lam, tag=f"NESTED_{sec}_lam{lam}", save=False)
                gf = gf.to(dev_)
                val_metrics = [eval_on_section(model, ds, gf, v) for v in val]
                v_a_nse = float(np.mean([m["A"]["NSE"] for m in val_metrics]))
                v_a_rmse = float(np.mean([m["A"]["RMSE"] for m in val_metrics]))
                v_z_nse = float(np.mean([m["z"]["NSE"] for m in val_metrics]))
                v_q_nse = float(np.mean([m["Q"]["NSE"] for m in val_metrics]))
                inner_rows.append({
                    "held": sec, "seed": sd, "lambda_phys": lam,
                    "val_sections": ",".join(val),
                    "val_A_NSE": v_a_nse, "val_A_RMSE": v_a_rmse,
                    "val_z_NSE": v_z_nse, "val_Q_NSE": v_q_nse,
                    "best_epoch": info["best_epoch"],
                })
                print(f"  [inner] {sec} seed={sd} λ={lam:.4g} -> "
                      f"val_A_NSE={v_a_nse:+.4f} val_A_RMSE={v_a_rmse:.3f} "
                      f"val_z_NSE={v_z_nse:+.4f} ep={info['best_epoch']}", flush=True)
                # 选参主口径：验证 A_NSE 最大（与 config.py / 敏感性分析一致）
                if best is None or v_a_nse > best["val_A_NSE"]:
                    best = {"lambda_phys": lam, "val_A_NSE": v_a_nse,
                            "val_A_RMSE": v_a_rmse, "val_z_NSE": v_z_nse,
                            "val_Q_NSE": v_q_nse,
                            "best_epoch": info["best_epoch"],
                            "model": model, "gf": gf}

            # ---------------- 外层测试：直接评估内层选中的模型 ----------------
            res = eval_on_section(best["model"], ds, best["gf"], sec)
            row = {
                "held": sec, "val_sections": ",".join(val),
                "n_train_sections": len(tr), "seed": sd,
                "lambda_phys_selected": best["lambda_phys"],
                "val_A_NSE": best["val_A_NSE"], "val_A_RMSE": best["val_A_RMSE"],
                "val_z_NSE": best["val_z_NSE"], "val_Q_NSE": best["val_Q_NSE"],
                "inner_best_epoch": best["best_epoch"],
                **rg, **metric_row(res),
            }
            for k in ("A", "Q", "z"):
                row[f"{k}_NRMSE"] = float(res[k]["RMSE"] / max(rg[f"{k}_range"], 1e-6) * 100.0)
            fold_rows.append(row)
            print(f"  [OUTER] {sec} seed={sd} λ*={best['lambda_phys']:.4g} -> "
                  f"A_NSE={res['A']['NSE']:+.4f} A_RMSE={res['A']['RMSE']:.3f} "
                  f"A_NRMSE={row['A_NRMSE']:.2f}% Q_NSE={res['Q']['NSE']:+.4f} "
                  f"z_NSE={res['z']['NSE']:+.4f}", flush=True)

    df = pd.DataFrame(fold_rows)
    inner_df = pd.DataFrame(inner_rows)
    save_csv(df, os.path.join(OUT_DIR, "nested_loso_per_fold.csv"))
    save_csv(inner_df, os.path.join(OUT_DIR, "nested_loso_inner_grid.csv"))

    # ---------------- 结果汇总表 ----------------
    lines = ["# 嵌套留一断面交叉验证（Nested LOSO）", "",
             "每折在内层仅用该折验证断面重选连续性残差权重 λ_phys，"
             "外层留出断面的观测不参与训练、早停、选参或搭配点采样。",
             "NRMSE = RMSE / (该留出断面 HEC-RAS 参考序列极差) × 100%。", "",
             "## 逐折结果（按断面聚合；多种子时取种子均值）", "",
             "| 留出断面 | 验证断面 | 选中 λ_phys | A RMSE (m²) | A NSE | A NRMSE (%) | "
             "Q NSE | Q NRMSE (%) | z NSE | z NRMSE (%) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    by_sec = df.groupby("held", sort=False)
    cols = ["A_RMSE", "A_NSE", "A_NRMSE", "Q_NSE", "Q_NRMSE", "z_NSE", "z_NRMSE"]
    sec_mean = by_sec[cols].mean()
    for sec, r in sec_mean.iterrows():
        sub = by_sec.get_group(sec)
        lines.append(
            "| %s | %s | %.4g | %.3f | %+.4f | %.2f | %+.4f | %.2f | %+.4f | %.2f |"
            % (sec, sub["val_sections"].iloc[0], sub["lambda_phys_selected"].mean(),
               r["A_RMSE"], r["A_NSE"], r["A_NRMSE"],
               r["Q_NSE"], r["Q_NRMSE"], r["z_NSE"], r["z_NRMSE"]))
    lines += ["", "## 11 折空间泛化统计（主结果）", "",
              "| 口径 | A NSE | A NRMSE (%) | z NSE | z NRMSE (%) | Q NSE | Q NRMSE (%) |",
              "|---|---|---|---|---|---|---|"]
    for label, fn in (("均值", np.mean), ("中位数", np.median)):
        lines.append("| %s | %+.4f | %.2f | %+.4f | %.2f | %+.4f | %.2f |"
                     % (label,
                        fn(sec_mean["A_NSE"]), fn(sec_mean["A_NRMSE"]),
                        fn(sec_mean["z_NSE"]), fn(sec_mean["z_NRMSE"]),
                        fn(sec_mean["Q_NSE"]), fn(sec_mean["Q_NRMSE"])))
    lines += ["", "> 种子数：%s；折数：%d；总耗时 %.1f min。"
              % (",".join(map(str, seeds)), len(sec_mean), (time.time() - t_start) / 60.0), ""]
    save_text(lines, os.path.join(OUT_DIR, "Table_nested_loso.md"))

    print("\n" + "=" * 90, flush=True)
    print(f"[Nested LOSO] 完成，耗时 {(time.time() - t_start) / 60.0:.1f} min", flush=True)
    print("  A NSE 均值 %+.4f / 中位数 %+.4f；A NRMSE 均值 %.2f%%"
          % (sec_mean["A_NSE"].mean(), sec_mean["A_NSE"].median(),
             sec_mean["A_NRMSE"].mean()), flush=True)
    print(f"  输出目录: {OUT_DIR}", flush=True)
    print("=" * 90, flush=True)


if __name__ == "__main__":
    main()
