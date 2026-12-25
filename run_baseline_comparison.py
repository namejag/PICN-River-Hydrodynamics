import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from experiment_utils import (BEST, DEFAULT_SEEDS, build, dev,
                              eval_on_section, make_config, metric_row,
                              pm, predict_table, save_csv, save_text, stamp)
from train import _geometry_context, train_one

RUN_MODELS = ["picn", "pinn", "lstm", "cnn"]

try:
    from model import GBRBaseline  # type: ignore
    HAS_GBR = True
except ImportError:
    GBRBaseline = None             # type: ignore
    HAS_GBR = False

OUT_DIR = None

MODEL_ROSTER = [
    ("picn", "PICN (本文方法)", "torch",
     "几何 CNN 编码 + 沿程插值 + SIREN + 物理残差 + 几何硬约束", "有", "有", "有"),
    ("pinn", "PINN (经典坐标 + 几何硬约束)", "torch",
     "标准 PINN：(x,t) 裸坐标 + SIREN + 物理残差 + A_geom(Z) 硬约束；原始几何摘要，无 Conv1d 编码", "有*", "有", "有*"),
    ("lstm", "LSTM (纯数据 + 因果窗)", "torch",
     "33h 因果边界过程线 LSTM + 原始几何摘要；无物理残差、无硬约束", "有*", "无", "无"),
    ("cnn", "CNN (纯数据 + 几何摘要)", "torch",
     "边界过程线时间窗上的 1D-CNN + 几何摘要，无物理残差", "有", "无", "无"),
]

if HAS_GBR:
    MODEL_ROSTER.append(
        ("gbr", "梯度提升树 (经典机器学习)", "gbr",
         "sklearn HistGradientBoostingRegressor，特征与纯数据基线一致", "有", "无", "无")
    )

MODEL_KEYS = [m[0] for m in MODEL_ROSTER]
MODEL_MAP = {m[0]: m for m in MODEL_ROSTER}


def _geom_context(ds, cfg, dev_):
    extra = (list(ds.val_sections) + [cfg.test_section]
             if getattr(cfg, "include_target_geometry", True) else [])
    geom = _geometry_context(ds, list(ds.train_sections), cfg, extra_sections=extra).to(dev_)
    return geom, geom.section_features().to(dev_)


def _val_score(model, ds, geom_feat, dev_):
    sc = ds.scalers
    per_sec = []
    for s in ds.val_sections:
        res = eval_on_section(model, ds, geom_feat, s)
        per_sec.append(float(np.mean([
            res["A"]["RMSE"] / max(sc.get("A_mad", sc["A_max"] - sc["A_min"]), 1e-6),
            res["Q"]["RMSE"] / max(sc.get("Q_mad", sc["Q_max"] - sc["Q_min"]), 1e-6),
            res["z"]["RMSE"] / max(sc.get("z_mad", sc["z_max"] - sc["z_min"]), 1e-6),
        ])))
    return float(max(per_sec)) if per_sec else float("inf")


def fit_gbr(ds, cfg, seed, geom_feat, dev_):
    if GBRBaseline is None:
        print("[warn] 当前环境没有 GBRBaseline，跳过 gbr 拟合")
        return None, None, None

    t0 = time.time()
    model = GBRBaseline(cfg)
    model.set_boundary(ds, dev_)

    train_df, _, _ = ds.split()
    X_list, Y_list = [], []
    for i in range(0, len(train_df), 1024):
        chunk = train_df.iloc[i:i + 1024]
        xt = torch.tensor(chunk[["x", "t"]].to_numpy(dtype=np.float32), device=dev_)
        ctx = model.encode(geom_feat, xt[:, 0])
        X_list.append(model.features(xt, ctx))
        Y_list.append(chunk[["A", "Q", "z"]].to_numpy(dtype=np.float32))
    X = np.concatenate(X_list, axis=0)
    Y = np.concatenate(Y_list, axis=0)

    try:
        model.fit(X, Y, seed=seed)
    except Exception as exc:                       # noqa: BLE001
        print(f"[warn] 梯度提升树拟合失败（{exc}），该种子跳过", flush=True)
        return None, None, None
    elapsed = time.time() - t0
    n_iter = int(getattr(model.models[0], "n_iter_", 0)) if model.models else 0
    info = {"tag": f"gbr_{seed}", "seed": seed, "model": "gbr",
            "best_epoch": n_iter, "best_val": float("nan"),
            "seconds": elapsed, "n_train_rows": int(len(train_df))}
    print(f"[对比实验]   gbr  seed {seed:>3}  训练样本 {len(train_df)} 行  "
          f"迭代 {n_iter}  ({elapsed:.1f}s)", flush=True)
    return model, geom_feat, info


def _parse_model_selection(models_arg: str):
    raw = (models_arg or "").strip().lower()
    if raw in ("all", "*"):
        wanted = MODEL_KEYS[:]
    else:
        wanted = [m.strip().lower() for m in raw.split(",") if m.strip()]

    unknown = [m for m in wanted if m not in MODEL_MAP]
    wanted_ok = [m for m in wanted if m in MODEL_MAP]
    roster = [MODEL_MAP[m] for m in wanted_ok]
    return roster, unknown


def _print_model_list():
    print("可用模型（顶部 RUN_MODELS 或 --models 使用）：")
    for key, title, kind, note, geo, phy, hard in MODEL_ROSTER:
        print(f"  {key:<5} {title:<28} 几何={geo} 物理={phy} 硬约束={hard}")
    print("\n示例：")
    print("  --models cnn                  只跑 CNN")
    print("  --models picn                 只跑 PICN")
    print("  --models lstm                 只跑 LSTM")
    print("  --models picn,pinn            跑 PICN + PINN")
    print("  --models all                  跑全部可用模型")


def _merge_existing_csv(path: str, new_df: pd.DataFrame,
                        drop_models: list[str]) -> pd.DataFrame:
    if os.path.exists(path):
        try:
            old = pd.read_csv(path, encoding="utf-8-sig")
        except UnicodeDecodeError:
            old = pd.read_csv(path, encoding="gbk")
        old.columns = [str(c).strip().lstrip("\ufeff") for c in old.columns]
    else:
        old = pd.DataFrame()

    if not old.empty and "model" in old.columns:
        old = old[~old["model"].astype(str).str.strip().str.lower().isin(
            [m.lower() for m in drop_models])].copy()

    if old.empty:
        return new_df.reset_index(drop=True)

    return pd.concat([old, new_df], ignore_index=True, sort=False)


def main():
    global OUT_DIR

    ap = argparse.ArgumentParser(
        description="PICN 与基线模型的对比（PICN / PINN / LSTM / CNN，GBR 可选）"
    )
    ap.add_argument("--out-dir", default="")
    ap.add_argument("--seeds", default=",".join(map(str, DEFAULT_SEEDS)))
    ap.add_argument("--epochs", type=int, default=BEST["epochs"])
    ap.add_argument("--bc-window-half", type=int, default=None)
    ap.add_argument("--baseline-same-encoder", action="store_true")
    ap.add_argument("--no-baseline-raw-geometry", action="store_true")
    ap.add_argument("--pinn-lambda-phys", type=float, default=None)
    ap.add_argument("--pinn-lambda-mom", type=float, default=None)
    ap.add_argument("--pinn-lambda-closure", type=float, default=None)
    ap.add_argument("--pinn-x-mode", choices=["raw", "none", "fourier"], default=None)
    ap.add_argument("--pinn-w0", type=float, default=None)
    ap.add_argument("--pinn-hard-area", dest="pinn_hard_area", action="store_true", default=True)
    ap.add_argument("--no-pinn-hard-area", dest="pinn_hard_area", action="store_false")
    ap.add_argument("--cnn-pool-mode", default="flatten",
                    choices=["stats", "last", "flatten"])
    ap.add_argument("--cnn-use-x", dest="cnn_use_x", action="store_true", default=False)
    ap.add_argument("--models", default="")
    ap.add_argument("--list-models", action="store_true")
    args = ap.parse_args()

    if args.list_models:
        _print_model_list()
        return

    if args.models.strip():
        roster, unknown = _parse_model_selection(args.models)
        selection_source = f"命令行 --models={args.models}"
    else:
        wanted = [str(m).strip().lower() for m in RUN_MODELS]
        unknown = [m for m in wanted if m not in MODEL_MAP]
        roster = [MODEL_MAP[m] for m in wanted if m in MODEL_MAP]
        selection_source = f"顶部 RUN_MODELS={RUN_MODELS}"

    if unknown:
        print(f"[错误] 未知模型: {unknown}")
        print(f"[提示] 可用模型: {MODEL_KEYS}")
        return
    if not roster:
        print("[错误] 没有选中任何模型")
        print(f"[提示] 请在文件顶部 RUN_MODELS 中填可选值: {MODEL_KEYS}")
        return

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    epochs = args.epochs

    root = args.out_dir or os.path.dirname(os.path.abspath(__file__))
    OUT_DIR = os.path.abspath(os.path.join(root, "outputs", "baselines"))
    os.makedirs(OUT_DIR, exist_ok=True)

    per_seed_path = os.path.join(OUT_DIR, "baseline_per_seed.csv")
    pred_path = os.path.join(OUT_DIR, "baseline_predictions_test.csv")
    table_path = os.path.join(OUT_DIR, "Table_baseline_comparison.md")

    cfg = make_config(
        OUT_DIR,
        epochs=epochs,
        patience=min(30, epochs),
        seeds=tuple(seeds),
        **({"bc_window_half": args.bc_window_half}
           if args.bc_window_half is not None else {}),
        baseline_cnn_encoder=bool(args.baseline_same_encoder),
        baseline_raw_geometry=not args.no_baseline_raw_geometry,
        cnn_pool_mode=args.cnn_pool_mode,
        cnn_use_x=args.cnn_use_x,
    )
    ds = build(cfg)
    dev_ = dev()

    print("=" * 88)
    print(f"[对比实验] 开始  {stamp()}")
    print(f"[对比实验] 模型选择来源  {selection_source}")
    print(f"[对比实验] 本次模型      {[m[0] for m in roster]}")
    print(f"[对比实验] 全部可选      {MODEL_KEYS}")
    print(f"[对比实验] 种子          {seeds}  epochs={epochs}")
    print("[对比实验] 协议          同数据 · 同划分 · 同轮数 · 同种子；测试断面只评估一次")
    print(f"[对比实验] CNN 配置      pool_mode={args.cnn_pool_mode}, "
          f"use_x={args.cnn_use_x}")
    print(f"[对比实验] 输出目录      {OUT_DIR}")
    print("=" * 88, flush=True)

    rows = []
    pred_frames = []

    for model_name, title, kind, note, geo, phy, hard in roster:
        c = make_config(
            OUT_DIR,
            epochs=epochs,
            patience=min(30, epochs),
            seeds=tuple(seeds),
            **({"bc_window_half": args.bc_window_half}
               if args.bc_window_half is not None else {}),
            baseline_cnn_encoder=bool(args.baseline_same_encoder),
            baseline_raw_geometry=not args.no_baseline_raw_geometry,
            cnn_pool_mode=args.cnn_pool_mode,
            cnn_use_x=args.cnn_use_x,
        )
        c.model = model_name

        if model_name == "pinn":
            if args.pinn_lambda_phys is not None:
                c.lambda_phys = args.pinn_lambda_phys
            if args.pinn_lambda_mom is not None:
                c.lambda_mom = args.pinn_lambda_mom
            if args.pinn_lambda_closure is not None:
                c.lambda_closure = args.pinn_lambda_closure
            if args.pinn_x_mode is not None:
                c.pinn_x_mode = args.pinn_x_mode
            if args.pinn_w0 is not None:
                c.pinn_w0 = args.pinn_w0

        if model_name != "picn":
            c.hard_area = False
        if model_name == "pinn" and args.pinn_hard_area:
            c.hard_area = True

        for sd in seeds:
            t0 = time.time()
            if kind == "torch":
                model, gf, info, _ = train_one(
                    c, ds, seed=sd, tag=f"{model_name}_{sd}",
                    lambda_phys=c.lambda_phys
                )
                gf = gf.to(dev_)
                best_val = info["best_val"]
                n_iter = info["best_epoch"]
            else:
                _, gf0 = _geom_context(ds, c, dev_)
                model, gf, info = fit_gbr(ds, c, sd, gf0, dev_)
                if model is None:
                    continue
                best_val = _val_score(model, ds, gf, dev_)
                n_iter = info["best_epoch"]

            res = eval_on_section(model, ds, gf, c.test_section)
            row = {
                "model": model_name,
                "model_cn": title,
                "seed": sd,
                "geometry": geo,
                "physics": phy,
                "hard_area": hard,
                "best_epoch": n_iter,
                "best_val": best_val,
                "seconds": info["seconds"],
                **metric_row(res),
            }
            rows.append(row)
            print(
                f"[对比实验] {model_name:>5} seed {sd:>3}  "
                f"A_NSE={row['A_NSE']:+.4f}  "
                f"A_RMSE={row['A_RMSE']:.2f} m²  "
                f"Q_NSE={row['Q_NSE']:+.4f}  "
                f"z_NSE={row['z_NSE']:+.4f}  "
                f"({time.time() - t0:.0f}s)",
                flush=True,
            )

            pt = predict_table(model, ds, gf, c.test_section)
            pt.insert(0, "seed", sd)
            pt.insert(0, "model", model_name)
            pred_frames.append(pt)

    ran_models = [m[0] for m in roster]

    df_new = pd.DataFrame(rows)
    df_all = _merge_existing_csv(per_seed_path, df_new, ran_models)
    save_csv(df_all, per_seed_path)

    pred_new = pd.concat(pred_frames, ignore_index=True) if pred_frames else pd.DataFrame()
    if not pred_new.empty:
        pred_all = _merge_existing_csv(pred_path, pred_new, ran_models)
        save_csv(pred_all, pred_path)
    else:
        print("[警告] 本次没有产生任何预测记录，baseline_predictions_test.csv 未更新")
        pred_all = pd.DataFrame()

    print(f"\n[对比实验] 已合并写回:")
    print(f"  per-seed : {per_seed_path}  (总 {len(df_all)} 行)")
    print(f"  preds    : {pred_path}  "
          f"(总 {len(pred_all) if not pred_all.empty else 0} 行)")

    lines = [
        "# 模型对比 —— 目标断面 S11（多种子 mean ± std）",
        "",
        "所有模型使用**完全相同**的数据、划分（S9/S10 验证 / S11 测试）、训练轮数与随机种子。",
        "",
        ("说明：PINN / LSTM 使用与 CNN 基线相同的 7 通道原始断面几何摘要（沿程线性插值，"
         "非学习式编码），保证四个模型信息集一致；"
         + ("PINN 亦采用几何硬约束 A_geom(Z)，与 PICN 的差异仅在于 Conv1d 学习式几何编码。"
            if args.pinn_hard_area else
            "PICN 独有的是 Conv1d 学习式几何编码、物理残差与几何硬约束 A_geom(Z)。")
         + "LSTM 使用 33h 因果边界过程线时间窗（不含未来）。"
         if not args.no_baseline_raw_geometry else
         "说明：本次以 --no-baseline-raw-geometry 运行，PINN / LSTM 不含断面几何。"),
        "",
        "| 模型 | 几何上下文 | 物理残差 | A 硬约束 | A RMSE (m²) | A MAE (m²) | "
        "A NSE | Q RMSE (m³/s) | Q NSE | z RMSE (m) | z NSE |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]

    for model_name, title, kind, note, geo, phy, hard in MODEL_ROSTER:
        g = df_all[df_all["model"].astype(str).str.lower() == model_name]
        if len(g) == 0:
            continue
        geo_show = geo.replace("*", "") if args.no_baseline_raw_geometry else geo
        hard_show = ("有*" if args.pinn_hard_area else hard) if model_name == "pinn" else hard
        lines.append(
            f"| {title} | {geo_show} | {phy} | {hard_show} "
            f"| {pm(g['A_RMSE'].mean(), g['A_RMSE'].std(), 3)} "
            f"| {pm(g['A_MAE'].mean(), g['A_MAE'].std(), 3)} "
            f"| {pm(g['A_NSE'].mean(), g['A_NSE'].std(), 4)} "
            f"| {pm(g['Q_RMSE'].mean(), g['Q_RMSE'].std(), 3)} "
            f"| {pm(g['Q_NSE'].mean(), g['Q_NSE'].std(), 4)} "
            f"| {pm(g['z_RMSE'].mean(), g['z_RMSE'].std(), 3)} "
            f"| {pm(g['z_NSE'].mean(), g['z_NSE'].std(), 4)} |"
        )

    lines += [
        "",
        "## 每个种子",
        "",
        "| 模型 | seed | A RMSE (m²) | A NSE | Q NSE | z NSE |",
        "|---|---|---|---|---|---|",
    ]
    for model_name, *_ in MODEL_ROSTER:
        g = df_all[df_all["model"].astype(str).str.lower() == model_name]
        for _, r in g.iterrows():
            lines.append(
                f"| {model_name} | {int(r['seed'])} | {r['A_RMSE']:.3f} "
                f"| {r['A_NSE']:+.4f} | {r['Q_NSE']:+.4f} | {r['z_NSE']:+.4f} |"
            )

    lines += ["", "## 成本", "", "| 模型 | 单次训练耗时 (s) |", "|---|---|"]
    for model_name, title, *_ in MODEL_ROSTER:
        g = df_all[df_all["model"].astype(str).str.lower() == model_name]
        if len(g) == 0:
            continue
        lines.append(f"| {title} | {g['seconds'].mean():.1f} |")

    lines += ["", "## 每个基线在回答什么问题", ""]
    for model_name, title, kind, note, geo, phy, hard in MODEL_ROSTER:
        if model_name == "picn":
            continue
        lines.append(f"- **{title}** —— {note}")
    lines.append("")
    save_text(lines, table_path)

    print("\n" + "=" * 88)
    print("【对比实验完成】测试断面 S11（“← 本次” 为本次运行更新的模型）——")
    ran_set = set(ran_models)
    for model_name, title, *_ in MODEL_ROSTER:
        g = df_all[df_all["model"].astype(str).str.lower() == model_name]
        if len(g) == 0:
            continue
        mark = "  ← 本次" if model_name in ran_set else ""
        print(
            f"  {title:<28} "
            f"A_NSE={pm(g['A_NSE'].mean(), g['A_NSE'].std(), 4)}  "
            f"A_RMSE={pm(g['A_RMSE'].mean(), g['A_RMSE'].std(), 2, ' m²')}  "
            f"Q_NSE={pm(g['Q_NSE'].mean(), g['Q_NSE'].std(), 4)}  "
            f"z_NSE={pm(g['z_NSE'].mean(), g['z_NSE'].std(), 4)}{mark}"
        )
    print(f"  输出目录: {OUT_DIR}")
    print(f"  汇总表  : {table_path}")
    print("=" * 88)


if __name__ == "__main__":
    main()
