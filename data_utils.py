from __future__ import annotations

import os
import warnings
from dataclasses import dataclass
from typing import Sequence, Dict

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

SECTIONS = [f"S{i}" for i in range(1, 14)]
FLOW_COLS = ["流量m3/s", "最低高程m", "水面高程m", "坡度线高程m",
             "能量坡度", "流速m2/s", "流量面积", "顶宽", "froude数"]
TARGET_COLS = ["流量面积", "流量m3/s", "水面高程m"]


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    import random
    random.seed(seed)


def _continuous_time(hours: np.ndarray) -> np.ndarray:
    hours = np.asarray(hours, dtype=float)
    day = np.concatenate(([0], np.cumsum((hours[1:] < hours[:-1]).astype(int))))
    return day * 24.0 + hours


def _norm(v, lo, hi):
    return (v - lo) / max(hi - lo, 1e-12)


class Geometry:
    """断面几何：线性插值到任意 x；softplus 构造可微 A(z), P(z), R(z)。"""

    def __init__(self, sections, x_km, x, zb, width, n, Ac, Af, bank,
                 elev_grid, frac_grid, stats, tau=0.05, device="cpu"):
        self.sections = list(sections)
        self.x_km = np.asarray(x_km, dtype=np.float64)
        self.x = np.asarray(x, dtype=np.float64)
        self.zb = np.asarray(zb, dtype=np.float64)
        self.width = np.asarray(width, dtype=np.float64)
        self.n = np.asarray(n, dtype=np.float64)
        self.Ac = np.asarray(Ac, dtype=np.float64)
        self.Af = np.asarray(Af, dtype=np.float64)
        self.bank = np.asarray(bank, dtype=np.float64)
        self.elev_grid = np.asarray(elev_grid, dtype=np.float64)   # [L, M]
        self.frac_grid = np.asarray(frac_grid, dtype=np.float64)   # [M]
        self.stats = stats
        self.tau = float(tau)
        self.device = device
        order = np.argsort(self.x)
        self.x = self.x[order]
        for name in ("x_km", "zb", "width", "n", "Ac", "Af", "bank"):
            setattr(self, name, getattr(self, name)[order])
        self.elev_grid = self.elev_grid[order]
        self.sections = [self.sections[i] for i in order]
        self._to_tensor()

    def _to_tensor(self):
        f = torch.float32
        self.tx = torch.tensor(self.x, dtype=f, device=self.device)
        self.tzb = torch.tensor(self.zb, dtype=f, device=self.device)
        self.twidth = torch.tensor(self.width, dtype=f, device=self.device)
        self.tn = torch.tensor(self.n, dtype=f, device=self.device)
        self.tAc = torch.tensor(self.Ac, dtype=f, device=self.device)
        self.tAf = torch.tensor(self.Af, dtype=f, device=self.device)
        self.tbank = torch.tensor(self.bank, dtype=f, device=self.device)
        self.telev = torch.tensor(self.elev_grid, dtype=f, device=self.device)
        self.tfrac = torch.tensor(self.frac_grid, dtype=f, device=self.device)

    def to(self, device):
        self.device = device
        self._to_tensor()
        return self

    def subset(self, keep: Sequence[str]) -> "Geometry":
        keep = [s for s in keep if s in self.sections]
        if len(keep) < 2:
            raise ValueError("几何子集至少需要 2 个断面")
        idx = [self.sections.index(s) for s in keep]
        return Geometry(
            keep, self.x_km[idx], self.x[idx], self.zb[idx], self.width[idx],
            self.n[idx], self.Ac[idx], self.Af[idx], self.bank[idx],
            self.elev_grid[idx], self.frac_grid, self.stats, self.tau, self.device,
        )

    def n_sections(self) -> int:
        return len(self.sections)

    def section_features(self) -> torch.Tensor:
        """CNN 输入 [1, L, 7]，只含几何，不含任何观测/参考解。"""
        cols = [
            self.tx,
            torch.tensor(_norm(self.zb, **self.stats["zb"]), dtype=torch.float32, device=self.device),
            torch.tensor(_norm(self.width, **self.stats["width"]), dtype=torch.float32, device=self.device),
            torch.tensor(_norm(self.n, **self.stats["n"]), dtype=torch.float32, device=self.device),
            torch.tensor(_norm(self.Ac, **self.stats["Ac"]), dtype=torch.float32, device=self.device),
            torch.tensor(_norm(self.Af, **self.stats["Af"]), dtype=torch.float32, device=self.device),
            torch.tensor(_norm(self.bank, **self.stats["bank"]), dtype=torch.float32, device=self.device),
        ]
        return torch.stack(cols, dim=-1).unsqueeze(0)

    @staticmethod
    def _interp1(x: torch.Tensor, knots: torch.Tensor, values: torch.Tensor) -> torch.Tensor:
        xc = x.clamp(knots.min(), knots.max())
        idx = torch.searchsorted(knots, xc).clamp(1, len(knots) - 1)
        x0, x1 = knots[idx - 1], knots[idx]
        w = ((xc - x0) / (x1 - x0 + 1e-12)).clamp(0.0, 1.0)
        if values.dim() == 1:
            return values[idx - 1] * (1 - w) + values[idx] * w
        return values[idx - 1] * (1 - w).unsqueeze(-1) + values[idx] * w.unsqueeze(-1)

    def interp(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "x": x,
            "zb": self._interp1(x, self.tx, self.tzb),
            "width": self._interp1(x, self.tx, self.twidth),
            "n": self._interp1(x, self.tx, self.tn),
            "Ac": self._interp1(x, self.tx, self.tAc),
            "Af": self._interp1(x, self.tx, self.tAf),
            "bank": self._interp1(x, self.tx, self.tbank),
            "elev": self._interp1(x, self.tx, self.telev),
        }

    def stage_geometry(self, x: torch.Tensor, z: torch.Tensor, tau=None) -> Dict[str, torch.Tensor]:
        """A(z), P(z), R(z), B(z) 全部对 z 可微。"""
        tau = self.tau if tau is None else tau
        g = self.interp(x)
        elev = g["elev"]
        width = g["width"].unsqueeze(-1)
        ds = torch.diff(self.tfrac.unsqueeze(0) * width, dim=-1)
        dzc = torch.diff(elev, dim=-1)
        seg_len = torch.sqrt(ds ** 2 + dzc ** 2 + 1e-12)

        depth = torch.nn.functional.softplus((z.unsqueeze(-1) - elev) / tau) * tau
        h_mid = 0.5 * (depth[:, :-1] + depth[:, 1:])
        area = (h_mid * ds).sum(dim=-1)

        z_mid = 0.5 * (elev[:, :-1] + elev[:, 1:])
        wet = torch.sigmoid((z.unsqueeze(-1) - z_mid) / tau)
        peri = (seg_len * wet).sum(dim=-1)
        # top width 必须按“段中点”计数：elev 有 M 个节点，ds/z_mid/wet 只有 M-1 段；
        # 与上面 peri 的 wet 口径保持一致，否则 48 vs 47 形状不匹配。
        top = (torch.sigmoid((z.unsqueeze(-1) - z_mid) / tau) * ds).sum(dim=-1)

        R = area / (peri + 1e-6)
        return {"A": area, "P": peri, "R": R.clamp_min(0.02), "B": top.clamp_min(0.5)}


def _support_stats(frame: pd.DataFrame, scalers: Dict[str, float],
                   train_sections: Sequence[str]) -> Dict[str, tuple]:
    """训练集归一化值的经验支撑集 [p0.5, p99.5]（对离群点稳健）。"""
    out = {}
    tr = frame[frame["断面"].isin(list(train_sections))]
    for key, col in zip(["A", "Q", "z"], TARGET_COLS):
        v = tr[col].to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        lo = scalers[f"{key}_min"]
        span = max(scalers[f"{key}_max"] - lo, 1e-12)
        nrm = (v - lo) / span
        out[key] = (float(np.percentile(nrm, 0.5)), float(np.percentile(nrm, 99.5)), span)
    return out


def pick_val_sections(frame: pd.DataFrame, scalers: Dict[str, float],
                      train_sections: Sequence[str], candidates: Sequence[str],
                      n: int = 2, forbidden: Sequence[str] = ("S1", "S13")) -> list:
    """挑 n 个"忠实代表测试任务"的验证断面（模型无关判据）。

    判据：候选断面的各变量归一化值落在**训练集经验支撑集**内的比例。
    支撑集外比例越高，说明该断面考的是外推而非泛化，
    用它做早停/选 lambda 会得到失真的验证信号。

    forbidden: 边界条件来源断面（S1/S13 的观测直接进 bc 损失），
    放进验证集等于泄漏，必须排除。
    """
    support = _support_stats(frame, scalers, train_sections)
    forb = set(forbidden)
    scored = []
    for s in candidates:
        if s in forb:
            continue
        sub = frame[frame["断面"] == s]
        if len(sub) == 0:
            continue
        out_frac, extra_dist = [], []
        for key, col in zip(["A", "Q", "z"], TARGET_COLS):
            v = sub[col].to_numpy(dtype=np.float64)
            v = v[np.isfinite(v)]
            if len(v) == 0:
                continue
            lo = scalers[f"{key}_min"]
            span = support[key][2]
            nrm = (v - lo) / span
            p_lo, p_hi = support[key][0], support[key][1]
            outside = (nrm < p_lo) | (nrm > p_hi)
            out_frac.append(float(np.mean(outside)))
            phys = np.where(nrm < p_lo, (p_lo - nrm) * span, 0.0) + \
                   np.where(nrm > p_hi, (nrm - p_hi) * span, 0.0)
            extra_dist.append(float(np.mean(phys)))
        scored.append((float(np.mean(out_frac)), float(np.mean(extra_dist)), s))
    if not scored:
        raise ValueError(f"没有可用的验证断面（候选 {list(candidates)}，禁用 {list(forb)}）")
    scored.sort(key=lambda t: (round(t[0], 6), round(t[1], 6), t[2]))
    return [s for _, _, s in scored[:n]]


@dataclass
class RiverDataset:
    frame: pd.DataFrame
    geom: Geometry
    scalers: Dict[str, float]
    sections: Sequence[str]
    train_sections: Sequence[str]
    val_sections: Sequence[str]
    test_section: str
    t_grid: np.ndarray
    bc_s1: np.ndarray
    bc_s13: np.ndarray
    ic_train: np.ndarray

    def split(self, train_sections=None, val_sections=None, test_section=None):
        tr = list(train_sections if train_sections is not None else self.train_sections)
        va = list(val_sections if val_sections is not None else self.val_sections)
        te = test_section if test_section is not None else self.test_section
        f = self.frame
        return (
            f[f["断面"].isin(tr)].copy(),
            f[f["断面"].isin(va)].copy(),
            f[f["断面"] == te].copy(),
        )

    def denorm(self, arr: np.ndarray, kind: str) -> np.ndarray:
        lo, hi = self.scalers[f"{kind}_min"], self.scalers[f"{kind}_max"]
        return arr * (hi - lo) + lo

    def bc_at(self, t: torch.Tensor) -> torch.Tensor:
        """已知边界过程线 -> [B,4] = Q_S1,z_S1,Q_S13,z_S13（归一化）。

        注意：调用方传入的 t 是归一化时间 [0,1]，t_grid 存的是小时(0-323)，
        必须换算到同一刻度，否则只会插到最初 1 小时，边界过程线几乎恒定。
        """
        t_min, t_max = self.scalers["t_min"], self.scalers["t_max"]
        tg = torch.tensor((self.t_grid - t_min) / max(t_max - t_min, 1e-12),
                          dtype=torch.float32, device=t.device)

        def interp(arr, tt):
            src = torch.tensor(arr, dtype=torch.float32, device=t.device)
            idx = torch.searchsorted(tg, tt.clamp(tg.min(), tg.max())).clamp(1, len(tg) - 1)
            w = ((tt - tg[idx - 1]) / (tg[idx] - tg[idx - 1] + 1e-12)).clamp(0, 1)
            return src[idx - 1] * (1 - w) + src[idx] * w

        return torch.stack([
            interp(self.bc_s1[:, 0], t), interp(self.bc_s1[:, 1], t),
            interp(self.bc_s13[:, 0], t), interp(self.bc_s13[:, 1], t),
        ], dim=-1)

    # ------------------------------------------------------------------
    # 【新增】边界过程线的时间窗 —— 给纯数据基线（CNN / MLP / 梯度提升）用
    # ------------------------------------------------------------------
    def bc_series_tensor(self, device=None) -> torch.Tensor:
        """边界过程线拼成 [T, 4] = (Q_S1, z_S1, Q_S13, z_S13)，**逐通道归一化**。

        t_grid 是 1 小时步长，两个边界断面共用同一套时间轴。

        【为什么必须归一化】z 的绝对值约 130 m 而整个事件的变化量只有约 6 m，
        Q 的变化量则是约 71 m³/s。若直接喂原始值，卷积会被 z 通道的常数项
        淹没（ReLU 后全部为正、梯度消失），等于只有 Q 一个通道在起作用。
        """
        cached = getattr(self, "_bc_series_t", None)
        if cached is not None and (device is None or cached.device == torch.device(device)):
            return cached
        n = min(len(self.bc_s1), len(self.bc_s13))
        arr = np.concatenate([self.bc_s1[:n], self.bc_s13[:n]], axis=1)   # [T,4] 原始值
        lo = arr.min(axis=0, keepdims=True)
        hi = arr.max(axis=0, keepdims=True)
        arr = (arr - lo) / np.maximum(hi - lo, 1e-9)                      # 逐通道 min-max
        t = torch.tensor(arr, dtype=torch.float32, device=device)
        self._bc_series_t = t
        return t

    def bc_window(self, t: torch.Tensor, half: int = 32) -> torch.Tensor:
        """边界过程线的**因果**时间窗 -> [B, W, 4]，W = 2*half+1。

        取 t-half ... t（含当前时刻），**不含未来**—— 与实时演算场景一致。

        t 传进来是**归一化**时间 [0,1]，直接线性映射到序列索引即可。
        """
        s = self.bc_series_tensor(t.device)
        T = s.shape[0]
        pos = t.clamp(0.0, 1.0) * (T - 1)
        offs = torch.arange(0, 2 * int(half) + 1, device=t.device, dtype=pos.dtype)
        # 因果窗：[t-half, t]，不含未来
        p = (pos.reshape(-1, 1) - int(half) + offs.reshape(1, -1)).clamp(0.0, float(T - 1))   # [B,W]
        i0 = p.floor().long().clamp(0, T - 1)
        i1 = (i0 + 1).clamp(0, T - 1)
        w = (p - i0.to(p.dtype)).clamp(0.0, 1.0).unsqueeze(-1)                  # [B,W,1]
        return s[i0] * (1.0 - w) + s[i1] * w                                   # [B,W,4]

    def ic_at(self, x: torch.Tensor, sections=None) -> torch.Tensor:
        """t=0 初始场插值；sections 可指定本次训练断面，避免留一CV时用到留出断面。"""
        secs = list(sections) if sections else list(self.train_sections)
        secs = [s for s in secs if s in self.geom.sections]
        if len(secs) < 2:
            secs = [s for s in self.train_sections if s in self.geom.sections]
        xs = torch.tensor([self.geom.x[self.geom.sections.index(s)] for s in secs],
                          dtype=torch.float32, device=x.device)
        rows = self.frame[(self.frame["t_h"] == self.frame["t_h"].min()) &
                          (self.frame["断面"].isin(secs))]
        vals = torch.tensor(rows[["A", "Q", "z"]].to_numpy(dtype=np.float32),
                            dtype=torch.float32, device=x.device)
        return Geometry._interp1(x, xs, vals)


def build_dataset(cfg) -> RiverDataset:
    data_dir = cfg.data_dir
    flow_file = os.path.join(data_dir, cfg.flow_file)
    sec_file = os.path.join(data_dir, cfg.section_file)

    sec = pd.read_excel(sec_file, sheet_name="断面数据")
    sec.columns = [str(c).strip() for c in sec.columns]
    sec = sec.set_index("断面编号")
    sections = [s for s in SECTIONS if s in sec.index]
    x_km = np.array([float(sec.loc[s, "到坝址距离 (km)"]) for s in sections])
    zb = np.array([float(sec.loc[s, "河底最低点高程（m）"]) for s in sections])
    width = np.array([float(sec.loc[s, "断面宽度（m）"]) for s in sections])
    n = np.array([float(sec.loc[s, "主河道曼宁系数"]) for s in sections])
    Ac = np.array([float(sec.loc[s, "河道面积Ac（m2）"]) for s in sections])
    Af = np.array([float(sec.loc[s, "累计的储存面积Af（m2）"]) for s in sections])
    depth = np.array([float(sec.loc[s, "河道深度(m)"]) for s in sections])
    bank = zb + depth
    order = np.argsort(x_km)
    sections = [sections[i] for i in order]
    x_km, zb, width, n, Ac, Af, bank = (a[order] for a in (x_km, zb, width, n, Ac, Af, bank))

    # 断面地形重采样 M=48
    M = 48
    frac_grid = np.linspace(0.0, 1.0, M)
    elev_grid = np.zeros((len(sections), M))
    for i, s in enumerate(sections):
        xs = pd.read_excel(sec_file, sheet_name=s)
        xs.columns = [str(c).strip() for c in xs.columns]
        sdist = xs["起点距"].to_numpy(dtype=float)
        elev = xs["高程"].to_numpy(dtype=float)
        keep = ~(np.isnan(sdist) | np.isnan(elev))
        sdist, elev = sdist[keep], elev[keep]
        if len(sdist) < 2:
            elev_grid[i, :] = zb[i]
        else:
            sf = (sdist - sdist.min()) / max(sdist.max() - sdist.min(), 1e-9)
            elev_grid[i, :] = np.interp(frac_grid, sf, elev)

    frames = []
    for s in sections:
        df = pd.read_excel(flow_file, sheet_name=s)
        df.columns = [str(c).strip() for c in df.columns]
        cols = [c for c in FLOW_COLS if c in df.columns]
        df = df[["时间h"] + cols].copy()
        df["t_h"] = _continuous_time(df["时间h"].to_numpy())
        df = df.groupby("t_h", as_index=False).mean(numeric_only=True)
        df.insert(0, "断面", s)
        df["x_km"] = float(sec.loc[s, "到坝址距离 (km)"])
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)

    test_s = cfg.test_section
    val_s = [s for s in cfg.val_sections if s in sections and s != test_s]
    # 边界条件来源断面（S1/S13）的观测直接进 bc 损失，
    # 把它们放进验证集 = 验证信号自带泄漏，必须拦下。
    bad_val = [s for s in val_s if s in ("S1", "S13")]
    if bad_val:
        raise ValueError(
            f"验证断面 {bad_val} 是边界条件来源（S1/S13 的观测进入 bc_at），"
            f"用它们做验证集会造成泄漏。请改用 S2–S12 中的断面。")
    excl = [s for s in (getattr(cfg, "exclude_sections", ()) or ()) if s in sections]
    if test_s in excl:
        raise ValueError(f"exclude_sections 不能包含测试断面 {test_s}")
    train_s = ([s for s in cfg.train_sections if s in sections] if cfg.train_sections
               else [s for s in sections if s not in val_s and s != test_s])
    train_s = [s for s in train_s if s not in excl]
    if len(train_s) < 3:
        raise ValueError(f"排除后训练断面只剩 {train_s}，太少了")

    x_lo, x_hi = float(raw["x_km"].min()), float(raw["x_km"].max())
    t_lo, t_hi = float(raw["t_h"].min()), float(raw["t_h"].max())
    raw["x"] = (raw["x_km"] - x_lo) / (x_hi - x_lo)
    raw["t"] = (raw["t_h"] - t_lo) / (t_hi - t_lo)

    train_rows = raw[raw["断面"].isin(train_s)]
    scalers = {"x_min": x_lo, "x_max": x_hi, "t_min": t_lo, "t_max": t_hi}
    # 归一化方式（norm_mode）
    #   minmax    : 中心=min、尺度=max-min。S12 是唯一的量级离群断面
    #               （过水面积 71–123 m2，其余断面 ≤66 m2），它一进训练集就把
    #               A 的量程从 ~47 撑到 ~105，其余断面的归一化 A 被压缩到 0.32 的
    #               窄区间里，物理闭合项除以 A_scale 后也被削弱。
    #   robust    : 中心=中位数、尺度=(p90-p10)/2，90% 的训练目标落在 [-1,1]，
    #               天然抗离群断面（S12 只占约 10% 样本，不影响分位数）。
    #   robust_iqr: 中心=中位数、尺度=IQR/1.349（正态等效标准差）。
    # 下游所有 denorm 公式统一用 (A_max-A_min, A_min)，
    # 所以这里一律存成 (center, center+scale) 的形式，保证语义一致。
    norm_mode = str(getattr(cfg, "norm_mode", "minmax"))
    for key, col in zip(["A", "Q", "z"], TARGET_COLS):
        v = train_rows[col].to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size == 0:
            center, scale = 0.0, 1.0
        elif norm_mode == "minmax":
            center = float(v.min())
            scale = float(v.max() - v.min())
        elif norm_mode == "robust":
            center = float(np.median(v))
            scale = float(np.percentile(v, 90) - np.percentile(v, 10)) / 2.0
        elif norm_mode == "robust_iqr":
            center = float(np.median(v))
            scale = float(np.percentile(v, 75) - np.percentile(v, 25)) / 1.349
        else:
            raise ValueError(f"未知 norm_mode: {norm_mode}")
        if not np.isfinite(scale) or scale < 1e-9:
            center = float(v.min())
            scale = max(float(v.max() - v.min()), 1e-6)
        scalers[f"{key}_center"] = center
        scalers[f"{key}_scale"] = scale
        scalers[f"{key}_min"] = center
        scalers[f"{key}_max"] = center + scale
    # 参考量（中位数）：物理残差用它做固定尺度归一化，比"按 batch 自身 RMS"更合理
    scalers["A_ref"] = float(train_rows["流量面积"].median())
    scalers["Q_ref"] = float(train_rows["流量m3/s"].median())
    for key, col in zip(["A", "Q", "z"], TARGET_COLS):
        raw[key] = (raw[col] - scalers[f"{key}_center"]) / max(scalers[f"{key}_scale"], 1e-12)

    # 模型选择的稳健尺度：用训练集的中位数绝对偏差（MAD），
    # 而不是 (max-min)。理由：S12 是唯一的量级离群断面，若用它撑大量程，
    # val_score 里 A 的分量会被压缩到几乎不起作用，早停退化成"选一轮"。
    for key, col in zip(["A", "Q", "z"], TARGET_COLS):
        v = train_rows[col].to_numpy(dtype=np.float64)
        v = v[np.isfinite(v)]
        if v.size == 0:
            scalers[f"{key}_mad"] = 1.0
            continue
        med = float(np.median(v))
        mad = float(np.median(np.abs(v - med)))
        # MAD 为 0（离散取值）时退回 IQR/1.349，再退回量程
        if mad < 1e-9:
            q = np.percentile(v, [25, 75])
            mad = float(q[1] - q[0]) / 1.349
        if mad < 1e-9:
            mad = max(float(v.max() - v.min()) / 4.0, 1e-6)
        scalers[f"{key}_mad"] = mad

    # 清洗：剔除 A/Q/z 含 NaN/Inf 的行（原始 Excel 有个别空行，例如 S4 的 t=323 h）。
    # 不清理的话，每个 epoch 都会有一批 data_loss=NaN 被跳过，训练看起来"一直在报错"。
    bad = ~np.isfinite(raw[["A", "Q", "z"]].to_numpy(dtype=np.float64)).all(axis=1)
    if bool(bad.any()):
        dropped = [f"{r['断面']}@{float(r['t_h']):.0f}h"
                   for _, r in raw.loc[bad, ["断面", "t_h"]].iterrows()]
        print(f"[data] 剔除 {int(bad.sum())} 行非有限观测: {dropped}", flush=True)
        raw = raw.loc[~bad].reset_index(drop=True)

    raw["A_c"] = raw["断面"].map(sec["河道面积Ac（m2）"])
    raw["A_f"] = raw["断面"].map(sec["累计的储存面积Af（m2）"])

    def bounds(arr):
        arr = np.asarray(arr, dtype=float)
        return {"lo": float(np.nanmin(arr)), "hi": float(np.nanmax(arr))}

    stats = {
        "zb": bounds(zb), "width": bounds(width), "n": bounds(n),
        "Ac": bounds(Ac), "Af": bounds(Af), "bank": bounds(bank),
    }

    geom = Geometry(sections, x_km, (x_km - x_lo) / (x_hi - x_lo),
                    zb, width, n, Ac, Af, bank, elev_grid, frac_grid, stats,
                    tau=cfg.tau_geom, device="cpu")

    t_grid = np.sort(raw["t_h"].unique())

    def bc_series(s):
        d = raw[raw["断面"] == s].sort_values("t_h")
        return d[["Q", "z"]].to_numpy(dtype=np.float32)

    ic_rows = raw[(raw["t_h"] == t_lo) & (raw["断面"].isin(train_s))]
    ic_train = ic_rows[["A", "Q", "z"]].to_numpy(dtype=np.float32)

    ds = RiverDataset(
        frame=raw, geom=geom, scalers=scalers, sections=sections,
        train_sections=train_s, val_sections=val_s, test_section=test_s,
        t_grid=t_grid, bc_s1=bc_series("S1"), bc_s13=bc_series("S13"), ic_train=ic_train,
    )

    os.makedirs(cfg.out_dir, exist_ok=True)
    raw.to_excel(os.path.join(cfg.out_dir, "processed_training_data_rev.xlsx"), index=False)
    return ds
