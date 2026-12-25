from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn


class Sine(nn.Module):
    def __init__(self, w0: float = 30.0):
        super().__init__()
        self.w0 = float(w0)

    def forward(self, x):
        return torch.sin(self.w0 * x)


def interp_along_sections(h: torch.Tensor, knots: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """沿断面序列对逐断面特征做线性插值。

    h:     [1, L, C]  每个断面的特征
    knots: [L]       每个断面的归一化 x（必须递增）
    x:     [B]       查询点的归一化 x
    返回:  [B, C]    查询点处的局部上下文

    注意形状：h0/h1 是 [1, B, C]，插值权重 w 是 [B]，
    必须先变成 [1, B, 1] 才能与特征张量在最后一维上广播。
    """
    L = knots.shape[0]
    if L == 1:
        return h[:, 0, :].expand(x.shape[0], -1)
    xc = x.clamp(knots.min(), knots.max())
    idx = torch.searchsorted(knots, xc).clamp(1, L - 1)
    x0, x1 = knots[idx - 1], knots[idx]
    w = ((xc - x0) / (x1 - x0 + 1e-12)).clamp(0.0, 1.0)
    h0 = h[:, idx - 1, :]                      # [1, B, C]
    h1 = h[:, idx, :]                          # [1, B, C]
    ww = w.reshape(1, -1, 1)                   # [1, B, 1]
    out = h0 * (1.0 - ww) + h1 * ww            # [1, B, C]
    return out.squeeze(0)                      # [B, C]


def spatial_encoding(x: torch.Tensor, mode: str = "raw", n_fourier: int = 2) -> torch.Tensor:
    """把归一化沿程坐标 x 编码成送入解码器的空间特征。

    raw     : [x]                          —— 1 维，旧行为（消融基线）
    none    : []                           —— 0 维，完全不看位置（推荐）
    fourier : [sin(2πkx), cos(2πkx)] k=1..K —— 2K 维，低频位置先验

    "none" 的意义：切断 decoder 对 x 的直接依赖后，模型只能靠 ctx(x)（几何上下文）
    感知"我在河的哪一段"，从而把"几何 → 水力"的映射真正学出来，
    而不是把 10 个训练断面的 x 位置当成查表键背下来。
    注意：即使不用 x，物理残差里的 ∂/∂x 依然成立，因为 ctx(x) 本身就是 x 的
    可微函数（沿程线性插值，d ctx/dx = (h_{l+1}-h_l)/(x_{l+1}-x_l)）。
    """
    if mode == "none":
        return x.new_zeros((x.shape[0], 0))
    if mode == "raw":
        return x.reshape(-1, 1)
    if mode == "fourier":
        ks = torch.arange(1, n_fourier + 1, device=x.device, dtype=x.dtype)
        ang = 2.0 * math.pi * x.reshape(-1, 1) * ks.reshape(1, -1)
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
    raise ValueError(f"未知 x_input_mode: {mode}")


def spatial_dim(mode: str, n_fourier: int = 2) -> int:
    return {"raw": 1, "none": 0, "fourier": 2 * n_fourier}[mode]


class ConvEncoder(nn.Module):
    """1D 卷积编码器：[B, L, F] -> [B, L, C]。

    保留逐断面输出（不做全局池化），由调用方按查询点插值得到局部上下文。
    """

    def __init__(self, in_channels: int = 7, channels=(32, 64, 64),
                 kernel_size: int = 3, context_dim: int = 128):
        super().__init__()
        layers = []
        prev = in_channels
        for c in channels:
            layers.append(nn.Conv1d(prev, c, kernel_size=kernel_size, padding=kernel_size // 2))
            layers.append(nn.SiLU())
            prev = c
        self.conv = nn.Sequential(*layers)
        self.proj = nn.Linear(prev, context_dim)          # 逐断面投影 -> [B, L, C]
        self.global_proj = nn.Linear(context_dim * 2, context_dim)  # 旧全局池化路径（消融用）
        self.act = nn.SiLU()
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        # feat: [B, L, F] -> Conv1d 需要 [B, F, L]
        h = self.conv(feat.transpose(1, 2))          # [B, C, L]
        return self.act(self.proj(h.transpose(1, 2)))  # [B, L, context_dim]

    def global_context(self, h: torch.Tensor) -> torch.Tensor:
        """旧实现：全局平均 + 最大池化 -> [B, C]（丢失位置信息，仅用于消融对比）。"""
        avg = h.mean(dim=1)                        # [B, C]
        mx = h.amax(dim=1)                         # [B, C]
        return self.act(self.global_proj(torch.cat([avg, mx], dim=-1)))


class CoordinateDecoder(nn.Module):
    """SIREN 坐标解码器：[spatial(x), t, context, BC] -> [A,Q,z]（归一化）。

    spatial(x) 由 x_input_mode 决定：
      raw     -> [x]，旧行为
      none    -> []，空间信息只能来自 context（几何），推荐
      fourier -> [sin/cos(2πkx)]，低频位置先验
    """

    def __init__(self, context_dim: int = 128, bc_dim: int = 4, out_dim: int = 3,
                 hidden_dim: int = 256, n_layers: int = 3, w0: float = 30.0,
                 x_mode: str = "raw", x_fourier: int = 2):
        super().__init__()
        self.x_mode = x_mode
        self.x_fourier = x_fourier
        in_dim = spatial_dim(x_mode, x_fourier) + 1 + context_dim + bc_dim
        layers = [nn.Linear(in_dim, hidden_dim), Sine(w0)]
        for _ in range(n_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), Sine(1.0)]
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(hidden_dim, out_dim)
        self._init(w0)

    def _init(self, w0):
        first = self.body[0]
        nn.init.uniform_(first.weight, -1.0 / first.in_features, 1.0 / first.in_features)
        nn.init.zeros_(first.bias)
        for m in self.body:
            if isinstance(m, nn.Linear) and m is not first:
                lim = math.sqrt(6.0 / m.in_features)
                nn.init.uniform_(m.weight, -lim, lim)
                nn.init.zeros_(m.bias)
        nn.init.xavier_normal_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, xt: torch.Tensor, ctx: torch.Tensor, bc: torch.Tensor) -> torch.Tensor:
        x = xt[:, :1]
        t = xt[:, 1:2]
        sp = spatial_encoding(x, self.x_mode, self.x_fourier)
        z = torch.cat([sp, t, ctx, bc], dim=-1)
        return self.head(self.body(z))


class PICN(nn.Module):
    """PICN 主模型。

    decoder 只输出 (Q, z)，过水面积 A 由 stage_geometry(z) 按断面地形硬约束算出。
    过水面积是 (断面几何, 水位) 的确定性函数，把这一恒等式写进网络结构，
    可避免自由回归头在训练断面过拟合、在未见断面外推失效。
    """

    def __init__(self, cfg, in_channels: int = 7):
        super().__init__()
        self.use_cnn = cfg.use_cnn
        self.context_dim = cfg.context_dim
        self.context_mode = str(getattr(cfg, "context_mode", "local"))
        self.x_input_mode = str(getattr(cfg, "x_input_mode", "none"))
        self.x_fourier = int(getattr(cfg, "x_fourier", 2))
        # hard_area=True：decoder 只出 (Q, z)，A 由几何硬算
        self.hard_area = bool(getattr(cfg, "hard_area", True))
        out_dim = 2 if self.hard_area else 3
        if self.use_cnn:
            self.encoder = ConvEncoder(in_channels, cfg.cnn_channels, cfg.cnn_kernel, cfg.context_dim)
        else:
            # 无 CNN 消融：可学习全局上下文（不依赖断面序列）
            self.context = nn.Parameter(torch.zeros(1, cfg.context_dim))
        self.decoder = CoordinateDecoder(
            context_dim=cfg.context_dim, bc_dim=4, out_dim=out_dim,
            hidden_dim=cfg.hidden_dim, n_layers=cfg.n_layers, w0=cfg.siren_w0,
            x_mode=self.x_input_mode, x_fourier=self.x_fourier,
        )

    def encode(self, geom_feat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """返回查询点 x 处的上下文 [B, context_dim]。

        x: [B] 归一化沿程坐标（与 geom_feat 第 0 列的断面坐标同一刻度）。
        local  : 沿断面序列对逐断面特征线性插值 -> 局部上下文（默认）
        global : 旧实现，全局平均+最大池化 -> 丢失位置信息（保留用于消融）
        """
        B = x.shape[0]
        if not self.use_cnn:
            return self.context.expand(B, -1)
        h = self.encoder(geom_feat)                     # [1, L, C]
        if self.context_mode == "global":
            return self.encoder.global_context(h).expand(B, -1)
        knots = geom_feat[0, :, 0]                     # [L] 每个断面的归一化 x
        return interp_along_sections(h, knots, x)      # [B, C]

    def forward(self, xt: torch.Tensor, bc: torch.Tensor, ctx: torch.Tensor) -> torch.Tensor:
        """返回归一化的 (A, Q, z)。

        hard_area=True 时：A 由 stage_geometry 计算（见 phys.hard_area_from_z），
        本函数返回的 A 列填 0，由调用方在物理/评估环节替换。
        """
        out = self.decoder(xt, ctx, bc)
        if self.hard_area:
            return torch.cat([torch.zeros_like(out[:, :1]), out], dim=-1)
        return out


class StandardPINN(nn.Module):
    """标准 PINN 基线：无 CNN 几何编码器，仍保持经典 (x, t) 裸坐标 + SIREN + 物理残差。

    公平性说明：默认把 7 通道**原始断面几何摘要**（沿程线性插值，非学习式编码）
    与 CNN / LSTM 纯数据基线对齐。默认 cfg.hard_area=True 时 PINN 同样采用
    几何硬约束 A_geom(Z)，此时 PINN 与 PICN 的差异仅在于学习式 Conv1d 几何编码
    （及裸 x,t 输入）；自由 A 头 / 无几何消融可设 cfg.hard_area=False 与
    cfg.baseline_raw_geometry = False。
    """

    def __init__(self, cfg):
        super().__init__()
        hidden = cfg.hidden_dim * 2
        self.use_geom = bool(getattr(cfg, "baseline_raw_geometry", True))
        # 可选：切断裸 x 查表过拟合（model.py 头部 v3 诊断已证实 SIREN 高频 + 裸 x
        # 会把 10 个离散断面坐标当查表键 memorize，导致未观测断面 A 系统性偏移）。
        # 默认仍为经典 PINN 的 "raw"，通过 --pinn-x-mode none 切换。
        x_mode = str(getattr(cfg, "pinn_x_mode", "raw"))
        w0 = float(getattr(cfg, "pinn_w0", None) or cfg.siren_w0)
        # 可选：A 也走几何硬约束（A=A_geom(z)），与 PICN 共享几何先验，
        # 但 PINN 仍保留经典裸 (x,t) 坐标 + 原始几何、无 Conv1d 学习式编码。
        self.hard_area = bool(getattr(cfg, "hard_area", False))
        out_dim = 2 if self.hard_area else 3
        self.dummy = nn.Parameter(torch.zeros(1))
        self.decoder = CoordinateDecoder(
            context_dim=7 if self.use_geom else 0, bc_dim=4, out_dim=out_dim,
            hidden_dim=hidden, n_layers=cfg.n_layers, w0=w0,
            x_mode=x_mode,
        )

    def encode(self, geom_feat, x):
        if self.use_geom:
            knots = geom_feat[0, :, 0]
            return interp_along_sections(geom_feat, knots, x)   # [B, 7]
        return torch.zeros(x.shape[0], 0, device=geom_feat.device)

    def forward(self, xt, bc, ctx):
        out = self.decoder(xt, ctx, bc)
        if self.hard_area:
            return torch.cat([torch.zeros_like(out[:, :1]), out], dim=-1)
        return out


class LSTMBaseline(nn.Module):
    """纯数据 LSTM 基线：真正的因果时间窗 LSTM（非单时刻 MLP）。

    输入与 CNN 基线信息集一致：过去 half 小时至当前时刻的边界过程线 [B,W,4]
    + 沿程原始几何摘要 [B,7] + 归一化坐标 x；不含未来信息，无物理残差、无硬约束。
    """

    def __init__(self, cfg=None, half=None, use_geom=None, hidden_size=128,
                 num_layers=2, out_dim=3):
        super().__init__()
        self.half = int(getattr(cfg, "bc_window_half", BC_WINDOW_HALF)
                        if half is None else half)
        self.use_geom = bool(getattr(cfg, "baseline_raw_geometry", True)
                             if use_geom is None else use_geom)
        self.ctx_dim = 7 if self.use_geom else 0
        self.lstm = nn.LSTM(4 + 1 + self.ctx_dim, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, out_dim)
        self._bc_series = None
        self._t_min = 0.0
        self._t_max = 1.0

    def set_boundary(self, ds, device):
        self._bc_series = ds.bc_series_tensor(device)
        self._t_min = 0.0
        self._t_max = 1.0

    def encode(self, geom_feat, x):
        if self.use_geom:
            knots = geom_feat[0, :, 0]
            return interp_along_sections(geom_feat, knots, x)   # [B, 7]
        return torch.zeros(x.shape[0], 0, device=geom_feat.device)

    def _window(self, t):
        """边界过程线因果窗 [t-half, t]，与 PureDataBaseline 同口径。"""
        s = self._bc_series
        if s is None:
            raise RuntimeError("LSTMBaseline 需要先调用 set_boundary(ds, device)")
        T = s.shape[0]
        pos = (t - self._t_min) / max(self._t_max - self._t_min, 1e-12) * (T - 1)
        offs = torch.arange(0, 2 * self.half + 1, device=t.device, dtype=pos.dtype)
        p = (pos.reshape(-1, 1) - self.half + offs.reshape(1, -1)).clamp(0.0, float(T - 1))
        i0 = p.floor().long().clamp(0, T - 1)
        i1 = (i0 + 1).clamp(0, T - 1)
        w = (p - i0.to(p.dtype)).clamp(0.0, 1.0).unsqueeze(-1)
        return s[i0] * (1.0 - w) + s[i1] * w                   # [B, W, 4]

    def forward(self, xt, bc, ctx):
        w = self._window(xt[:, 1])                              # [B, W, 4]
        W = w.shape[1]
        x_seq = xt[:, :1].unsqueeze(1).expand(-1, W, -1)        # [B, W, 1]
        ctx_seq = ctx.unsqueeze(1).expand(-1, W, -1)            # [B, W, 7 or 0]
        inp = torch.cat([w, x_seq, ctx_seq], dim=-1)            # [B, W, 12]
        out, _ = self.lstm(inp)
        return self.head(out[:, -1, :])


# ============================================================================
# 纯数据基线：LSTM / CNN / MLP / 梯度提升树
# ----------------------------------------------------------------------------
# 公平对比协议：
#   1. 所有基线共享相同的输入信息集：
#        · 归一化沿程坐标 x、归一化时间 t
#        · 断面几何摘要（7 个通道：x、槽底高程、河宽、糙率、过水面积、
#          蓄水面积、岸高）—— 由已知断面地形沿程线性插值到查询点
#        · 边界过程线 (Q_S1, z_S1, Q_S13, z_S13) 的因果时间窗（t-half ... t）
#   2. 纯数据基线不使用物理残差（连续性 / 动量 / 闭合方程）与几何硬约束；
#      仅保留边界条件与初始条件两项数据约束。
# ============================================================================

# 纯数据模型清单：这些模型不参与物理残差（train.py 的 use_physics 白名单）
PURE_DATA_MODELS = ("lstm", "cnn")

# 边界过程线因果窗的半宽（小时）。half=16 → 33 个时刻 ≈ 1.4 天回溯。
BC_WINDOW_HALF = 16


class PureDataBaseline(nn.Module):
    """纯数据基线公共骨架：几何上下文 + 边界因果窗 -> (A, Q, z)。

    A 是**自由回归头**（与 PICN 的几何硬约束相对），全部输出都归一化。

    几何怎么进模型（两种，可切换）：
      · baseline_cnn_encoder = True（默认）
        用**和 PICN 完全一样**的几何编码路径：ConvEncoder 逐断面编码 +
        沿河道按查询点线性插值 -> ctx(x)。这样 CNN / MLP 基线与 PICN 的
        **信息通路完全一致**，性能差异只能归因于"物理残差 + 几何硬约束 +
        解码器结构"，而不是"基线没拿到同样的几何信息"。
      · baseline_cnn_encoder = False
        直接用 7 个原始几何通道沿程线性插值（不学编码器）。
        朴素对照设置：目标断面几何落在训练分布之外时，直接用原始几何调制输出
        可能导致外推偏差，保留该选项用于与学习式编码对比。
    """

    def __init__(self, cfg, half: int = None, use_cnn_encoder=None):
        super().__init__()
        half_v = int(getattr(cfg, "bc_window_half", BC_WINDOW_HALF)
                     if half is None else half)
        self.half = half_v
        self.win = 2 * self.half + 1          # 时间窗长度
        self.n_bc = 4                         # Q_S1, z_S1, Q_S13, z_S13
        self.hard_area = False                # 自由面积头
        flag = (bool(getattr(cfg, "baseline_cnn_encoder", True))
                if use_cnn_encoder is None else bool(use_cnn_encoder))
        self.use_cnn_encoder = flag
        if flag:
            self.encoder = ConvEncoder(7, cfg.cnn_channels, cfg.cnn_kernel, cfg.context_dim)
            self.ctx_dim = int(cfg.context_dim)
        else:
            self.ctx_dim = 7
        self._bc_series = None                 # [T, 4]
        self._t_min = 0.0
        self._t_max = 1.0

    # ---- 边界数据注入（由 train_one 在建好模型后调用）----
    def set_boundary(self, ds, device):
        self._bc_series = ds.bc_series_tensor(device)
        # xt[:, 1] 是归一化时间 [0,1]（见 data_utils.build_dataset），
        # 因此边界过程线的索引也统一使用归一化尺度。
        self._t_min = 0.0
        self._t_max = 1.0

    # ---- 几何上下文 ----
    def encode(self, geom_feat, x):
        knots = geom_feat[0, :, 0]
        if self.use_cnn_encoder:
            h = self.encoder(geom_feat)                    # [1, L, C]
            return interp_along_sections(h, knots, x)      # [B, C]
        return interp_along_sections(geom_feat, knots, x)  # [B, 7] 原始几何摘要

    # ---- 边界因果窗 -> [B, W, 4] ----
    def _window(self, t):
        """边界过程的**因果**时间窗 -> [B, W, 4]，W = 2*half+1。

        窗口是 [t-half, t]（**不含未来**），与 LSTM 基线的 bc_at(t)、
        PICN 的 bc_at(t) 同口径，保证因果性。
        """
        s = self._bc_series
        T = s.shape[0]
        pos = (t - self._t_min) / max(self._t_max - self._t_min, 1e-12) * (T - 1)
        offs = torch.arange(0, 2 * self.half + 1, device=t.device, dtype=pos.dtype)
        p = (pos.reshape(-1, 1) - self.half + offs.reshape(1, -1)).clamp(0.0, float(T - 1))
        i0 = p.floor().long().clamp(0, T - 1)
        i1 = (i0 + 1).clamp(0, T - 1)
        w = (p - i0.to(p.dtype)).clamp(0.0, 1.0).unsqueeze(-1)
        return s[i0] * (1.0 - w) + s[i1] * w          # [B, W, 4]

    def _flat_window(self, t):
        return self._window(t).reshape(t.shape[0], -1)     # [B, W*4]

    def _geom_ctx(self, geom_feat, x):
        return self.encode(geom_feat, x)


class _CausalConv1d(nn.Module):
    """因果 1D 卷积：输出位置 i 只依赖输入 [i-k+1, i]（左侧 padding，不看未来）。

    与普通对称 padding 的 Conv1d 的区别：普通卷积在窗口右端会看到 padding 的 0，
    等于把"窗外"当成信号；因果卷积保证任何时刻的输出只由该时刻之前的输入决定。
    """

    def __init__(self, cin: int, cout: int, k: int):
        super().__init__()
        self.k = k
        # PyTorch 1.13 的 Conv1d 不接受非对称 padding tuple，因此左侧补零手动做。
        self.conv = nn.Conv1d(cin, cout, k)

    def forward(self, x):
        x = torch.nn.functional.pad(x, (self.k - 1, 0))
        return self.conv(x)


class _CausalDilatedConv1d(nn.Module):
    """膨胀因果卷积（TCN 标准块）：输出位置 i 只依赖输入 [i-(k-1)*d, i]。

    多层不同膨胀率可以让感受野指数增长，从而在**保持因果性**的前提下
    覆盖整条洪水过程线 —— 这正是 LSTM 能做到、而"固定窗口前馈网络"做不到的事。
    """

    def __init__(self, cin: int, cout: int, k: int = 3, d: int = 1):
        super().__init__()
        self.k, self.d = k, d
        self.conv = nn.Conv1d(cin, cout, k, dilation=d)

    def forward(self, x):
        pad = (self.k - 1) * self.d
        x = torch.nn.functional.pad(x, (pad, 0))
        return self.conv(x)


class _DilatedConv1d(nn.Module):
    """膨胀**非因果**卷积：输出位置 i 依赖以 i 为中心的一段输入。

    只在"边界过程线整条已知"的整段过程线预测任务下使用（此时"看到整条
    边界过程线"是任务本身允许的，不是信息泄漏）。
    """

    def __init__(self, cin: int, cout: int, k: int = 3, d: int = 1):
        super().__init__()
        self.conv = nn.Conv1d(cin, cout, k, dilation=d,
                              padding=((k - 1) // 2) * d)

    def forward(self, x):
        return self.conv(x)


class CNNBaseline(PureDataBaseline):
    """时空 CNN 纯数据基线：对边界过程线做卷积编码，与几何上下文拼接后回归 (A, Q, z)。

    结构对应水文文献里常见的"时空 CNN"形态：
        卷积编码边界过程线 -> 池化/取时刻特征 -> 拼接 (x?, t, 几何上下文) -> MLP。

    【"完整序列"模式（cnn_mode="fullseq"）】
    固定时间窗 + 全局池化难以区分窄洪峰的不同阶段，因此提供两种编码方式
    （cfg.cnn_mode）：
      · "window"  —— 固定因果窗 + 池化；
      · "fullseq" —— 对**整条**边界过程线做膨胀卷积（TCN），再按查询时刻取特征。
                     感受野可覆盖整个洪峰，且不做窗口截断。
                     · 因果版：输出时刻只依赖该时刻之前的边界过程线；
                     · 非因果版：可用整条边界过程线（"边界过程线整条已知"是
                       本任务的前提条件）。

    另外提供三种窗口内汇总方式（cfg.cnn_pool_mode，仅 window 模式用）：
      · "stats"   —— 全局平均 + 最大池化（原实现）；
      · "last"    —— 取窗口最后一刻的卷积特征（保留"涨水/退水"判别）；
      · "flatten" —— 展平整条卷积特征序列（信息最全）。
    """

    def __init__(self, cfg, half: int = None):
        super().__init__(cfg, half)
        self.mode = str(getattr(cfg, "cnn_mode", "window"))       # window | fullseq
        self.pool_mode = str(getattr(cfg, "cnn_pool_mode", "stats"))
        self.use_x = bool(getattr(cfg, "cnn_use_x", True))
        self.use_geom = bool(getattr(cfg, "cnn_use_geom", True))
        causal = bool(getattr(cfg, "cnn_fullseq_causal", False))
        n_ch = 64

        if self.mode == "fullseq":
            # 膨胀卷积栈：感受野 1+2*(1+2+4+8+16)=63 -> 1+2*(1+2+4+8+16+32+64)=255 步
            Block = _CausalDilatedConv1d if causal else _DilatedConv1d
            self.conv_full = nn.Sequential(
                Block(4, 32, 3, 1), nn.ReLU(),
                Block(32, 32, 3, 2), nn.ReLU(),
                Block(32, 64, 3, 4), nn.ReLU(),
                Block(64, 64, 3, 8), nn.ReLU(),
                Block(64, 64, 3, 16), nn.ReLU(),
                Block(64, 64, 3, 32), nn.ReLU(),
                Block(64, 64, 3, 64), nn.ReLU(),
            )
            self.pool_dim = n_ch
        else:
            self.conv = nn.Sequential(
                _CausalConv1d(4, 32, 5), nn.ReLU(),
                _CausalConv1d(32, 64, 5), nn.ReLU(),
                _CausalConv1d(64, 64, 3), nn.ReLU(),
            )
            if self.pool_mode == "flatten":
                self.pool_dim = n_ch * self.win
            elif self.pool_mode == "last":
                self.pool_dim = n_ch + 2 * n_ch      # 最后一刻特征 + 均值 + 最大值
            else:                                    # "stats"
                self.pool_dim = 2 * n_ch

        self.n_coord = 2 if self.use_x else 1        # (x, t) 或只给 t
        n_geom = self.ctx_dim if self.use_geom else 0
        self.head = nn.Sequential(
            nn.Linear(self.pool_dim + self.n_coord + n_geom, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 3),
        )

    # ---------------- window 模式 ----------------
    def _pool(self, h):
        """h: [B, 64, W] -> [B, pool_dim]"""
        if self.pool_mode == "flatten":
            return h.reshape(h.shape[0], -1)
        if self.pool_mode == "last":
            # 最后一刻 = 窗口内最近时刻（含全部因果感受野），保留时序判别信息
            return torch.cat([h[:, :, -1], h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)

    # ---------------- fullseq 模式 ----------------
    def _seq_features(self, t):
        """整条边界过程线 -> 膨胀卷积特征 -> 按查询时刻取值 -> [B, 64]"""
        s = self._bc_series.t().unsqueeze(0)          # [1, 4, T]
        h = self.conv_full(s)[0]                       # [64, T]
        T = h.shape[-1]
        pos = (t - self._t_min) / max(self._t_max - self._t_min, 1e-12) * (T - 1)
        i0 = pos.floor().long().clamp(0, T - 1)
        i1 = (i0 + 1).clamp(0, T - 1)
        w = (pos - i0.to(pos.dtype)).clamp(0.0, 1.0)
        f0 = h[:, i0].t()                              # [B, 64]
        f1 = h[:, i1].t()
        return f0 * (1.0 - w).unsqueeze(-1) + f1 * w.unsqueeze(-1)

    def forward(self, xt, bc, ctx):
        if self.mode == "fullseq":
            h = self._seq_features(xt[:, 1])           # [B, 64]
        else:
            w = self._window(xt[:, 1]).permute(0, 2, 1)   # [B, 4, W]
            h = self._pool(self.conv(w))                    # [B, pool_dim]
        coord = xt[:, :2] if self.use_x else xt[:, 1:2]
        parts = [coord] + ([ctx] if self.use_geom else []) + [h]
        return self.head(torch.cat(parts, dim=-1))


def build_model(cfg):
    if cfg.model == "picn":
        return PICN(cfg)
    if cfg.model == "pinn":
        return StandardPINN(cfg)
    if cfg.model == "lstm":
        return LSTMBaseline(cfg)
    if cfg.model == "cnn":
        return CNNBaseline(cfg)
    raise ValueError(f"未知模型: {cfg.model}")
