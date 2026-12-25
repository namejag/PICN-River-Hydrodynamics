from __future__ import annotations

from typing import Dict, Sequence
import torch


class PhysicsLoss:
    def __init__(self, ds, cfg, geom, device, train_sections: Sequence[str]):
        self.ds = ds
        self.cfg = cfg
        self.device = device
        self.geom = geom
        self.train_sections = list(train_sections)
        s = ds.scalers
        self.x_scale = (s["x_max"] - s["x_min"]) * 1000.0
        self.t_scale = (s["t_max"] - s["t_min"]) * 3600.0
        self.A_scale = max(s["A_max"] - s["A_min"], 1e-6)
        self.g = 9.81
        # 实测能量坡度最大约 0.0074；低水位时 Manning 式会因 R->0.02 爆到 1e3，
        # 这里给一个宽松上限，避免物理项梯度炸掉导致 NaN。
        self.sf_cap = float(getattr(cfg, "sf_cap", 0.05))
        self.min_area = float(getattr(cfg, "min_area", 1.0))
        self.phys_norm = str(getattr(cfg, "phys_residual_norm", "scale"))
        self.sf_scale = float(getattr(cfg, "sf_scale", 0.001))
        self.min_radius = float(getattr(cfg, "min_radius", 0.10))
        self.residual_clip = float(getattr(cfg, "residual_clip", 10.0))
        # 固定特征尺度：物理残差按它归一化，损失才可以真正压到 0。
        # 旧的"按 batch 自身 RMS 归一化"会让残差损失恒等于 ~1，对残差大小是盲的。
        # 尺度取各量的"量程"，并与残差同量纲（连续性 m^2/s，动量 m^3/s^2）。
        Q_scale = max(s["Q_max"] - s["Q_min"], 1e-6)
        z_scale = max(s["z_max"] - s["z_min"], 1e-6)
        self.cont_scale = self.A_scale / self.t_scale + Q_scale / self.x_scale
        self.mom_scale = (Q_scale / self.t_scale
                          + Q_scale ** 2 / (self.A_scale * self.x_scale)
                          + self.g * self.A_scale * (z_scale / self.x_scale + self.sf_scale))

    def denorm(self, out: torch.Tensor) -> Dict[str, torch.Tensor]:
        s = self.ds.scalers
        return {
            "A": out[:, 0] * self.A_scale + s["A_min"],
            "Q": out[:, 1] * (s["Q_max"] - s["Q_min"]) + s["Q_min"],
            "z": out[:, 2] * (s["z_max"] - s["z_min"]) + s["z_min"],
        }

    def hard_area_from_z(self, x: torch.Tensor, z: torch.Tensor,
                         geom=None) -> torch.Tensor:
        """几何硬约束：由 (断面地形, 水位 z) 唯一确定过水面积 A。

        过水面积是断面地形与水位的确定性函数，直接由几何计算比独立回归更稳定。

        参数
        ----
        x : [B] 归一化沿程坐标
        z : [B] 水位（物理单位 m）
        geom : 几何对象；默认用训练时那一套（含目标断面地形）
        """
        g = geom if geom is not None else self.geom
        sg = g.stage_geometry(x, z, tau=self.cfg.tau_geom)
        return sg["A"]

    def denorm_with_area(self, out: torch.Tensor, x: torch.Tensor,
                         geom=None) -> Dict[str, torch.Tensor]:
        """反归一化；hard_area 模式下把 A 换成几何硬算的值。"""
        d = self.denorm(out)
        if bool(getattr(self.cfg, "hard_area", False)):
            d["A"] = self.hard_area_from_z(x, d["z"], geom=geom)
        return d

    def sample(self, generator=None) -> Dict[str, torch.Tensor]:
        cfg, dev = self.cfg, self.device

        def rand(n):
            if generator is None:
                return torch.rand(n, device=dev)
            return torch.rand(n, device=dev, generator=generator)

        xt_in = torch.stack([rand(cfg.collocation_points), rand(cfg.collocation_points)], dim=-1)
        nb = cfg.n_boundary_points
        t_b = torch.cat([rand(nb), rand(nb)])
        x_b = torch.cat([torch.zeros(nb, device=dev), torch.ones(nb, device=dev)])
        xt_b = torch.stack([x_b, t_b], dim=-1)
        ni = cfg.n_initial_points
        xt_i = torch.stack([rand(ni), torch.zeros(ni, device=dev)], dim=-1)
        return {"interior": xt_in, "boundary": xt_b, "initial": xt_i}

    @staticmethod
    def _rms(t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(torch.mean(t.detach() ** 2) + 1e-8)

    def compute(self, model, geom_feat, points, weights) -> Dict[str, torch.Tensor]:
        # 【重要】纯数据基线（LSTM）没有物理方程，也不支持二阶导：
        #   nn.LSTM 在 CUDA 上走 cuDNN，而 cuDNN RNN 不支持 double backward
        #   （NotImplementedError: the derivative for '_cudnn_rnn_backward' is not implemented），
        #   而物理残差里 d/dx(dQ/dx) 这类项必须用 create_graph=True。
        # 因此基线模型**完全跳过**物理残差，只保留边界/初值这两项数据约束 ——
        # 这也正是"公平基线"的定义：基线不该拥有它没有的物理先验。
        if not bool(weights.get("use_physics", True)):
            return self._compute_data_only(model, geom_feat, points, weights)

        ds = self.ds
        xt = points["interior"].clone().detach().requires_grad_(True)
        ctx = model.encode(geom_feat, xt[:, 0])
        out = model(xt, ds.bc_at(xt[:, 1]), ctx)
        hard_area = bool(getattr(self.cfg, "hard_area", False))
        phys = self.denorm_with_area(out, xt[:, 0]) if hard_area else self.denorm(out)

        def grad(y: torch.Tensor) -> torch.Tensor:
            return torch.autograd.grad(y.sum(), xt, create_graph=True, retain_graph=True)[0]

        dA, dQ, dz = grad(phys["A"]), grad(phys["Q"]), grad(phys["z"])
        dA_dt = dA[:, 1] / self.t_scale
        dQ_dx = dQ[:, 0] / self.x_scale
        dQ_dt = dQ[:, 1] / self.t_scale
        dz_dx = dz[:, 0] / self.x_scale

        A_phys = phys["A"].clamp_min(self.min_area)
        vel = phys["Q"] ** 2 / A_phys
        dvel_dx = grad(vel)[:, 0] / self.x_scale

        gx = self.geom.interp(xt[:, 0])
        sg = self.geom.stage_geometry(xt[:, 0], phys["z"], tau=self.cfg.tau_geom)
        R = sg["R"].clamp_min(self.min_radius)
        Sf = gx["n"] ** 2 * phys["Q"] ** 2 / (A_phys ** 2 * R ** (4.0 / 3.0))
        Sf = Sf.clamp_max(self.sf_cap)

        # 坐标约定：x 沿上游增加（x=0 在下游 S1，x=L 在上游 S13），
        # 而 Q>0 表示向下游流量，即流向与 +x 相反。令 s=L-x（沿流向），则 d/ds = -d/dx：
        #   连续性：  dA/dt + dQ/ds = 0  ->  dA/dt - dQ/dx = 0
        #   动量：    dQ/dt + d(Q^2/A)/ds + g*A*(dZ/ds + Sf) = 0
        #          -> -dQ/dt + d(Q^2/A)/dx + g*A*(dZ/dx - Sf) = 0
        # 对应论文 Eq.(2a)-(2b)：x 沿上游增加，Q 沿下游为正，故时间导数项取负号。
        cont = dA_dt - dQ_dx
        mom = -dQ_dt + dvel_dx + self.g * A_phys * (dz_dx - Sf)
        if self.phys_norm == "rms":
            cont_n = cont / self._rms(cont)
            mom_n = mom / self._rms(mom)
        else:
            cont_n = cont / self.cont_scale
            mom_n = mom / self.mom_scale
        # 个别搭配点（浅水/断面突变）残差会离群，截断后不会主导整个 batch
        cont_n = cont_n.clamp(-self.residual_clip, self.residual_clip)
        mom_n = mom_n.clamp(-self.residual_clip, self.residual_clip)
        if hard_area:
            # 硬约束下 A 恒等于 A_geom(z)，几何闭合项自动为 0，保留它没有意义。
            # 把它的权重让给连续性项（几何一致性已由结构保证）。
            closure = torch.zeros((), device=phys["A"].device)
        else:
            closure = (phys["A"] - sg["A"]) / self.A_scale
            closure = closure.clamp(-self.residual_clip, self.residual_clip)

        # 边界：bc_at 顺序 [Q_S1, z_S1, Q_S13, z_S13]
        xb = points["boundary"]
        ob = model(xb, ds.bc_at(xb[:, 1]), model.encode(geom_feat, xb[:, 0]))
        tgt_b = ds.bc_at(xb[:, 1])
        left = xb[:, 0] < 0.5
        tgt_q = torch.where(left, tgt_b[:, 0], tgt_b[:, 2])
        tgt_z = torch.where(left, tgt_b[:, 1], tgt_b[:, 3])
        bc_loss = torch.mean((ob[:, 1:3] - torch.stack([tgt_q, tgt_z], dim=-1)) ** 2)

        # 初始条件：只用本次训练断面 t=0
        xi = points["initial"]
        oi = model(xi, ds.bc_at(xi[:, 1]), model.encode(geom_feat, xi[:, 0]))
        if hard_area:
            # A 由几何硬算，不参与初始条件回归（否则在 A 列为 0 上做无意义的惩罚）
            ic_loss = torch.mean((oi[:, 1:3] - ds.ic_at(xi[:, 0], self.train_sections)[:, 1:3]) ** 2)
        else:
            ic_loss = torch.mean((oi - ds.ic_at(xi[:, 0], self.train_sections)) ** 2)

        w_mom = float(weights.get("mom", 0.0))
        w_phys = float(weights.get("phys", 0.0))
        w_closure = float(weights.get("closure", 0.0))
        if hard_area:
            # 硬约束下 closure 恒为 0，把它那份权重并入连续性项
            # （几何一致性已由网络结构保证，不再需要软惩罚）
            w_phys = w_phys + w_closure
            w_closure = 0.0
        total = (
            w_phys * (cont_n ** 2).mean()
            + w_mom * (mom_n ** 2).mean()
            + w_closure * (closure ** 2).mean()
            + weights["bc"] * bc_loss
            + weights["ic"] * ic_loss
        )
        return {
            "total": total,
            "continuity": (cont_n ** 2).mean(),
            "momentum": (mom_n ** 2).mean(),
            "closure": (closure ** 2).mean(),
            "bc": bc_loss,
            "ic": ic_loss,
        }

    def _compute_data_only(self, model, geom_feat, points, weights) -> Dict[str, torch.Tensor]:
        """纯数据基线路径：只算边界条件与初始条件，不碰任何空间导数。

        用于 LSTM 这类没有物理先验、且在 CUDA 上不支持二阶导的基线。
        返回结构与 compute() 完全一致，调用方无需分支。
        """
        ds = self.ds
        hard_area = bool(getattr(self.cfg, "hard_area", False))
        # 从模型参数获取设备，兼容不同的输出头实现。
        dev = next(model.parameters()).device
        zero = torch.zeros((), device=dev)

        # 边界：bc_at 顺序 [Q_S1, z_S1, Q_S13, z_S13]
        xb = points["boundary"]
        ob = model(xb, ds.bc_at(xb[:, 1]), model.encode(geom_feat, xb[:, 0]))
        tgt_b = ds.bc_at(xb[:, 1])
        left = xb[:, 0] < 0.5
        tgt_q = torch.where(left, tgt_b[:, 0], tgt_b[:, 2])
        tgt_z = torch.where(left, tgt_b[:, 1], tgt_b[:, 3])
        bc_loss = torch.mean((ob[:, 1:3] - torch.stack([tgt_q, tgt_z], dim=-1)) ** 2)

        # 初始条件
        xi = points["initial"]
        oi = model(xi, ds.bc_at(xi[:, 1]), model.encode(geom_feat, xi[:, 0]))
        if hard_area:
            ic_loss = torch.mean((oi[:, 1:3] - ds.ic_at(xi[:, 0], self.train_sections)[:, 1:3]) ** 2)
        else:
            ic_loss = torch.mean((oi - ds.ic_at(xi[:, 0], self.train_sections)) ** 2)

        total = weights["bc"] * bc_loss + weights["ic"] * ic_loss
        return {
            "total": total,
            "continuity": zero,
            "momentum": zero,
            "closure": zero,
            "bc": bc_loss,
            "ic": ic_loss,
        }


def derivative_check(model, ds, cfg, geom_feat, n=200, h=1e-4, device="cpu"):
    """AD 导数 vs 中心有限差分。

    相对误差定义为 rel_rms = RMS(AD - FD) / RMS(FD)，以有限差分本身的 RMS 为尺度，
    对零点不敏感且与量纲无关；同时报告绝对误差（m³/s per m）。

    实现要点：
    1) 步长 h 使用归一化 x 的无量纲单位（默认 1e-4），需显著大于 float32 机器精度。
    2) FD 必须在 x±h 处重新计算 ctx：local 模式下 ctx(x) 随 x 变化，复用基准点
       ctx 会使 AD 与 FD 作用在不同的函数上。
    3) 分母使用 clamp 后的实际位移，避免域边界步长截断放大误差。
    """
    x = torch.rand(n, device=device) * 0.96 + 0.02
    t = torch.rand(n, device=device)
    base = torch.stack([x, t], dim=-1).requires_grad_(True)
    # 关键：必须用 base[:, 0]（而不是原始的 x）去算 ctx。
    # x 本身不带梯度，而 base 才是 autograd.grad 的目标叶子；
    # 若用 x 算 ctx，则 ctx 的计算图与 base 断开，
    # x_input_mode="none" 时 AD 完全拿不到 ∂ctx/∂x，检验结果必然失真。
    ctx = model.encode(geom_feat, base[:, 0])
    s = ds.scalers
    q_scale = s["Q_max"] - s["Q_min"]
    x_scale = (s["x_max"] - s["x_min"]) * 1000.0

    out = model(base, ds.bc_at(base[:, 1]), ctx)
    Q = out[:, 1] * q_scale + s["Q_min"]
    dQ = torch.autograd.grad(Q.sum(), base, create_graph=False)[0][:, 0] / x_scale

    xp = base.clone().detach()
    xm = base.clone().detach()
    xp[:, 0] = (x + h).clamp(0.0, 1.0)
    xm[:, 0] = (x - h).clamp(0.0, 1.0)
    denom = (xp[:, 0] - xm[:, 0]).clamp_min(1e-12)
    with torch.no_grad():
        ctx_p = model.encode(geom_feat, xp[:, 0])
        ctx_m = model.encode(geom_feat, xm[:, 0])
        qp = model(xp, ds.bc_at(xp[:, 1]), ctx_p)[:, 1] * q_scale + s["Q_min"]
        qm = model(xm, ds.bc_at(xm[:, 1]), ctx_m)[:, 1] * q_scale + s["Q_min"]
    # (qp-qm)/denom 是 dQ/d(归一化x)，再除 x_scale 换成 dQ/d(米)
    fd = (qp - qm) / denom / x_scale

    diff = (dQ - fd).abs()
    fd_rms = float(torch.sqrt(torch.mean(fd.detach() ** 2)))
    diff_rms = float(torch.sqrt(torch.mean(diff.detach() ** 2)))
    return {
        "mean_abs_diff": float(diff.mean()),
        "median_abs_diff": float(diff.median()),
        "max_abs_diff": float(diff.max()),
        "fd_rms": fd_rms,
        "diff_rms": diff_rms,
        # 有量纲、可解释的相对精度（%）
        "rel_rms": float(diff_rms / (fd_rms + 1e-12)),
        "step_norm": h,
        "note": "abs diff 单位为 (m3/s)/m；rel_rms = RMS(AD-FD)/RMS(FD)；"
                "h 为归一化 x 的无量纲步长",
    }
