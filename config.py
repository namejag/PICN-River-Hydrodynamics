from dataclasses import dataclass
from typing import Tuple
import argparse
import os


@dataclass
class Config:
    data_dir: str = "data"
    out_dir: str = "outputs"
    flow_file: str = "水位流量关系.xlsx"
    section_file: str = "断面数据.xlsx"
    event_suffix: str = ""

    test_section: str = "S11"
    val_sections: Tuple[str, ...] = ("S9", "S10")
    train_sections: Tuple[str, ...] = ()
    exclude_sections: Tuple[str, ...] = ()
    include_target_geometry: bool = True

    x_input_mode: str = "none"
    x_fourier: int = 2
    norm_mode: str = "minmax"
    hard_area: bool = True

    seed: int = 42
    seeds: Tuple[int, ...] = (42, 7, 13, 21, 31)
    epochs: int = 120
    batch_size: int = 256
    lr: float = 1.0e-3
    weight_decay: float = 1.0e-5
    patience: int = 30
    warmup_frac: float = 0.30
    log_every: int = 10
    val_smooth_window: int = 1
    sf_cap: float = 0.05

    lambda_phys: float = 0.003
    lambda_mom: float = 0.003
    lambda_closure: float = 0.01
    w_area: float = 1.0
    lambda_bc: float = 0.10
    lambda_ic: float = 0.10
    use_ic_loss: bool = True
    tau_geom: float = 0.05
    phys_residual_norm: str = "scale"
    sf_scale: float = 0.001
    min_area: float = 1.0
    min_radius: float = 0.10
    residual_clip: float = 10.0

    collocation_points: int = 1024
    n_boundary_points: int = 128
    n_initial_points: int = 128

    use_cnn: bool = True
    cnn_channels: Tuple[int, ...] = (32, 64, 64)
    cnn_kernel: int = 3
    context_dim: int = 128
    hidden_dim: int = 256
    n_layers: int = 3
    siren_w0: float = 30.0
    model: str = "picn"
    bc_window_half: int = 16
    baseline_cnn_encoder: bool = False
    baseline_raw_geometry: bool = True
    cnn_pool_mode: str = "flatten"
    cnn_mode: str = "window"
    cnn_fullseq_causal: bool = False
    cnn_use_geom: bool = True
    cnn_use_x: bool = False
    context_mode: str = "local"

    n_sections: int = 0
    priority: str = "P0"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PICN: physics-informed convolutional network for river hydrodynamics")
    p.add_argument("--data-dir", default=Config.data_dir)
    p.add_argument("--out-dir", default=Config.out_dir)
    p.add_argument("--flow-file", default=Config.flow_file)
    p.add_argument("--section-file", default=Config.section_file)
    p.add_argument("--event-suffix", default="")
    p.add_argument("--test-section", default=Config.test_section)
    p.add_argument("--val-sections", default=",".join(Config.val_sections))
    p.add_argument("--train-sections", default="")
    p.add_argument("--exclude-sections", default="")
    p.add_argument("--seed", type=int, default=Config.seed)
    p.add_argument("--seeds", default=",".join(map(str, Config.seeds)))
    p.add_argument("--epochs", type=int, default=Config.epochs)
    p.add_argument("--batch-size", type=int, default=Config.batch_size)
    p.add_argument("--lr", type=float, default=Config.lr)
    p.add_argument("--patience", type=int, default=Config.patience)
    p.add_argument("--warmup-frac", type=float, default=Config.warmup_frac)
    p.add_argument("--log-every", type=int, default=Config.log_every)
    p.add_argument("--val-smooth-window", type=int, default=Config.val_smooth_window)
    p.add_argument("--sf-cap", type=float, default=Config.sf_cap)
    p.add_argument("--lambda-phys", type=float, default=Config.lambda_phys)
    p.add_argument("--lambda-mom", type=float, default=Config.lambda_mom)
    p.add_argument("--lambda-closure", type=float, default=Config.lambda_closure)
    p.add_argument("--w-area", type=float, default=Config.w_area)
    p.add_argument("--phys-residual-norm", choices=["scale", "rms"], default=Config.phys_residual_norm)
    p.add_argument("--sf-scale", type=float, default=Config.sf_scale)
    p.add_argument("--lambda-bc", type=float, default=Config.lambda_bc)
    p.add_argument("--lambda-ic", type=float, default=Config.lambda_ic)
    p.add_argument("--no-ic-loss", action="store_true")
    p.add_argument("--collocation-points", type=int, default=Config.collocation_points)
    p.add_argument("--no-cnn", action="store_true")
    p.add_argument("--hidden-dim", type=int, default=Config.hidden_dim)
    p.add_argument("--cnn-kernel", type=int, default=Config.cnn_kernel)
    p.add_argument("--model", choices=["picn", "pinn", "lstm", "cnn"], default=Config.model)
    p.add_argument("--context-mode", choices=["local", "global"], default=Config.context_mode)
    p.add_argument("--x-input-mode", choices=["none", "fourier", "raw"], default=Config.x_input_mode)
    p.add_argument("--x-fourier", type=int, default=Config.x_fourier)
    p.add_argument("--norm-mode", choices=["minmax", "robust", "robust_iqr"], default=Config.norm_mode)
    p.add_argument("--no-baseline-raw-geometry", action="store_true")
    p.add_argument("--free-area-head", action="store_true")
    p.add_argument("--exclude-target-geometry", action="store_true")
    p.add_argument("--n-sections", type=int, default=0)
    p.add_argument("--priority", choices=["P0", "P1", "P2", "all"], default=Config.priority)
    return p


def config_from_args(args=None) -> Config:
    a = build_parser().parse_args(args)
    cfg = Config(
        data_dir=a.data_dir, out_dir=a.out_dir,
        flow_file=a.flow_file, section_file=a.section_file, event_suffix=a.event_suffix,
        test_section=a.test_section,
        val_sections=tuple(s.strip() for s in a.val_sections.split(",") if s.strip()),
        train_sections=tuple(s.strip() for s in a.train_sections.split(",") if s.strip()),
        exclude_sections=tuple(s.strip() for s in a.exclude_sections.split(",") if s.strip()),
        seed=a.seed, seeds=tuple(int(s) for s in a.seeds.split(",") if s.strip()),
        epochs=a.epochs,
        batch_size=a.batch_size, lr=a.lr, patience=a.patience,
        warmup_frac=a.warmup_frac, log_every=a.log_every, sf_cap=a.sf_cap,
        val_smooth_window=a.val_smooth_window,
        lambda_phys=a.lambda_phys, lambda_mom=a.lambda_mom,
        lambda_closure=a.lambda_closure,
        w_area=a.w_area,
        phys_residual_norm=a.phys_residual_norm, sf_scale=a.sf_scale,
        lambda_bc=a.lambda_bc, lambda_ic=a.lambda_ic,
        use_ic_loss=not a.no_ic_loss,
        collocation_points=a.collocation_points,
        use_cnn=not a.no_cnn, hidden_dim=a.hidden_dim, cnn_kernel=a.cnn_kernel,
        model=a.model, n_sections=a.n_sections, priority=a.priority,
        context_mode=a.context_mode,
        x_input_mode=a.x_input_mode, x_fourier=a.x_fourier,
        norm_mode=a.norm_mode,
        hard_area=not a.free_area_head,
        baseline_raw_geometry=not a.no_baseline_raw_geometry,
        include_target_geometry=not a.exclude_target_geometry,
    )
    os.makedirs(cfg.out_dir, exist_ok=True)
    return cfg
