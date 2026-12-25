from __future__ import annotations

import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment_utils import (BEST, DEFAULT_SEEDS, build, dev, eval_on_section,
                              make_config, metric_row, pm, save_csv, save_text, stamp)
from train import train_one
from data_utils import SECTIONS, pick_val_sections

OUT_DIR = None

# 连续河段留出：两组
GAP_GROUPS = [["S10", "S11", "S12"], ["S5", "S6", "S7"]]


def choose_val_sections(ds, sec, pool_hint):
    """为某个留出断面挑验证断面：候选取上下游邻居，不足 2 个则向外扩圈。

    【重要】候选里必须排除**全局测试断面 S11**：
    LOSO 折的验证集若含 S11，S11 的观测就参与了早停选权重，
    等于把主测试断面用进了折内模型选择，协议不干净。
    """
    near = [s for s in SECTIONS if s in ds.sections
            and abs(int(s[1:]) - int(sec[1:])) == 1]
    near = [s for s in near if s not in ("S1", "S13", sec, ds.test_section)]
    pool = list(near)
    if len(pool) < 2:
        for d in (2, 3):
            pool += [s for s in SECTIONS if s in ds.sections
                     and abs(int(s[1:]) - int(sec[1:])) == d
                     and s not in ("S1", "S13", sec, ds.test_section) and s not in pool]
            if len(pool) >= 2:
                break
    if not pool:
        pool = [s for s in pool_hint if s != ds.test_section]
    tr_guess = [s for s in ds.sections if s not in pool and s != sec]
    val = pick_val_sections(ds.frame, ds.scalers, tr_guess, pool, n=2,
                            forbidden=("S1", "S13", sec, ds.test_section))
    return val


def main():
    global OUT_DIR
    import argparse
    ap = argparse.ArgumentParser(description="空间泛化：LOSO + 连续河段留出")
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--seeds", default="42", help="LOSO 默认 1 个种子即可（11 折已足够）")
    ap.add_argument("--epochs", type=int, default=BEST["epochs"])
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    epochs = args.epochs

    root = args.out_dir or os.path.dirname(os.path.abspath(__file__))
    OUT_DIR = os.path.abspath(os.path.join(root, "outputs", "generalization"))
    os.makedirs(OUT_DIR, exist_ok=True)

    cfg = make_config(OUT_DIR, epochs=epochs, patience=min(30, epochs))
    ds = build(cfg)
    dev_ = dev()

    print("=" * 88)
    print(f"[空间泛化] 开始  {stamp()}")
    print(f"[空间泛化] LOSO 11 折 + 连续河段留出 {len(GAP_GROUPS)} 组   epochs={epochs}")
    print("=" * 88, flush=True)

    rows = []

    # ---------------- A. LOSO ----------------
    for sec in SECTIONS:
        if sec in ("S1", "S13"):
            continue        # S1/S13 是边界条件来源，不能当留出目标
        val = choose_val_sections(ds, sec, [])
        tr = [s for s in ds.sections if s not in val and s != sec]
        if len(tr) < 6:
            print(f"[空间泛化] 跳过 {sec}（训练断面不足）", flush=True)
            continue
        for sd in seeds:
            c = make_config(OUT_DIR, epochs=epochs, patience=min(30, epochs))
            model, gf, info, _ = train_one(c, ds, seed=sd, train_sections=tr,
                                           val_sections=val, test_section=sec,
                                           lambda_phys=c.lambda_phys, tag=f"LOSO_{sec}")
            gf = gf.to(dev_)
            res = eval_on_section(model, ds, gf, sec)
            rows.append({"experiment": "LOSO", "held": sec, "val_sections": ",".join(val),
                         "n_train_sections": len(tr), "seed": sd,
                         "best_epoch": info["best_epoch"], **metric_row(res)})
            print(f"  [LOSO] {sec}  val={','.join(val)}  A_NSE={res['A']['NSE']:+.4f}  "
                  f"Q_NSE={res['Q']['NSE']:+.4f}  z_NSE={res['z']['NSE']:+.4f}", flush=True)

    # ---------------- B. 连续河段留出 ----------------
    for gap in GAP_GROUPS:
        tr = [s for s in ds.sections if s not in gap]
        near = [s for s in tr if abs(int(s[1:]) - int(gap[1][1:])) <= 2]
        pool = near if near else [s for s in tr if s not in ("S1", "S13")]
        tr_guess = [s for s in tr if s not in pool]
        val = pick_val_sections(ds.frame, ds.scalers, tr_guess, pool, n=2,
                                forbidden=("S1", "S13", gap[1]))
        # 关键：验证段必须从训练集移除，否则早停用的就是训练集本身
        tr = [s for s in tr if s not in val]
        if len(tr) < 6:
            print(f"[空间泛化] 跳过 gap {gap}（训练断面不足）", flush=True)
            continue
        for sd in seeds:
            c = make_config(OUT_DIR, epochs=epochs, patience=min(30, epochs))
            model, gf, info, _ = train_one(c, ds, seed=sd, train_sections=tr,
                                           val_sections=val, test_section=gap[1],
                                           lambda_phys=c.lambda_phys, tag="gap")
            gf = gf.to(dev_)
            for sec in gap:
                res = eval_on_section(model, ds, gf, sec)
                rows.append({"experiment": "gap", "held": "-".join(gap), "section": sec,
                             "val_sections": ",".join(val), "n_train_sections": len(tr),
                             "seed": sd, "best_epoch": info["best_epoch"], **metric_row(res)})
                print(f"  [gap ] {sec} (留出 {'-'.join(gap)})  A_NSE={res['A']['NSE']:+.4f}  "
                      f"Q_NSE={res['Q']['NSE']:+.4f}", flush=True)

    df = pd.DataFrame(rows)
    save_csv(df, os.path.join(OUT_DIR, "generalization_per_fold.csv"))

    loso = df[df["experiment"] == "LOSO"].copy()
    loso = loso.sort_values("held", key=lambda s: s.str[1:].astype(int))

    # ---------------- 结果汇总表 ----------------
    lines = ["# 空间泛化 —— 留一断面交叉验证（LOSO）与连续河段留出", "",
             "每折训练只用其余断面，被留出的断面的观测**完全不参与训练**；"
             "每折的验证断面按支撑集保真度自动挑选，且**已从训练集中移除**。", "",
             "## LOSO 逐折结果", "",
             "| 留出断面 | 验证断面 | 训练断面数 | A RMSE (m²) | A NSE | z NSE | Q NSE |",
             "|---|---|---|---|---|---|---|"]
    for _, r in loso.iterrows():
        lines.append(f"| {r['held']} | {r['val_sections']} | {int(r['n_train_sections'])} "
                     f"| {r['A_RMSE']:.3f} | {r['A_NSE']:+.4f} | {r['z_NSE']:+.4f} | {r['Q_NSE']:+.4f} |")

    lines += ["", "## 统计", "", "| 口径 | A NSE | z NSE | Q NSE |", "|---|---|---|---|"]
    for label, g in (("11 折均值", loso),
                     ("11 折中位数", loso),
                     ("剔除 S5 折后均值", loso[loso["held"] != "S5"])):
        fn = np.median if "中位数" in label else np.mean
        lines.append(f"| {label} | {fn(g['A_NSE'].to_numpy()):+.4f} "
                     f"| {fn(g['z_NSE'].to_numpy()):+.4f} | {fn(g['Q_NSE'].to_numpy()):+.4f} |")
    lines.append(f"| A NSE > 0.5 的折数 | {int((loso['A_NSE'] > 0.5).sum())}/{len(loso)} "
                 f"| — | — |")
    lines.append(f"| Q NSE > 0.96 的折数 | {int((loso['Q_NSE'] > 0.96).sum())}/{len(loso)} "
                 f"| — | — |")

    gap = df[df["experiment"] == "gap"]
    if len(gap):
        lines += ["", "## 连续河段留出", "",
                  "| 留出河段 | 断面 | 验证断面 | A RMSE (m²) | A NSE | z NSE | Q NSE |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in gap.iterrows():
            lines.append(f"| {r['held']} | {r['section']} | {r['val_sections']} "
                         f"| {r['A_RMSE']:.3f} | {r['A_NSE']:+.4f} | {r['z_NSE']:+.4f} "
                         f"| {r['Q_NSE']:+.4f} |")
    save_text(lines, os.path.join(OUT_DIR, "Table_spatial_generalization.md"))

    print("\n" + "=" * 88)
    print("【空间泛化完成】")
    if len(loso):
        print(f"  LOSO A_NSE  均值 {loso['A_NSE'].mean():+.4f}   "
              f"中位数 {loso['A_NSE'].median():+.4f}   "
              f"Q_NSE 均值 {loso['Q_NSE'].mean():+.4f}")
    print(f"  输出目录: {OUT_DIR}")
    print("=" * 88)


if __name__ == "__main__":
    main()
