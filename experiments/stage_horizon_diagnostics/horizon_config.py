# 用途：本实验专用参数与缓存身份，支持固定执行下记录两层建议。
"""Execution-only options shared by training metadata and evaluation CLIs."""
from dataclasses import asdict, dataclass
import argparse
import math


@dataclass(frozen=True)
class HorizonConfig:
    mode: str = "fixed"
    attention_step: int = 3  # One-based denoiser invocation, not diffusion timestep.
    hold_threshold: float = 0.3
    entropy_quantile: float = 0.9
    variant: str = "official"
    diagnostics: bool = False

    def __post_init__(self):
        if self.mode not in ("fixed", "autohorizon"):
            raise ValueError("horizon mode must be fixed or autohorizon")
        if isinstance(self.attention_step, bool) or not isinstance(self.attention_step, int) or not 1 <= self.attention_step <= 10:
            raise ValueError("attention_step must be an integer in 1..10")
        if not math.isfinite(self.hold_threshold) or self.hold_threshold < 0:
            raise ValueError("hold_threshold must be finite and nonnegative")
        if not math.isfinite(self.entropy_quantile) or not 0 < self.entropy_quantile <= 1:
            raise ValueError("entropy_quantile must be in (0, 1]")
        if self.variant not in ("official", "paper"):
            raise ValueError("variant must be official or paper")
        if not isinstance(self.diagnostics, bool):
            raise ValueError("diagnostics must be a boolean")
        if self.diagnostics and self.mode != "fixed":
            raise ValueError("--horizon_diagnostics requires --horizon_mode fixed")

    def to_dict(self):
        return asdict(self)

    def cache_identity(self):
        if self.mode == "fixed" and not self.diagnostics:
            return None  # Preserve existing fixed-horizon v2 cache identities.
        values = self.to_dict()
        if not self.diagnostics:
            values.pop("diagnostics")  # Preserve existing AutoHorizon identities too.
        return dict(values, adapter_version=("swin-stage01-diagnostics-v1" if self.diagnostics
                                             else "swin-encoder16-v1"),
                    source_commit="c7504f1756109103f2cfcc2e23f1b1a23841c885")


def resolve_horizon_config(checkpoint=None, overrides=None):
    values = dict((checkpoint or {}).get("execution_horizon_config", {}))
    values.update({k: v for k, v in (overrides or {}).items() if v is not None})
    return HorizonConfig(**values)


def add_horizon_arguments(parser):
    parser.add_argument("--horizon_mode", choices=("fixed", "autohorizon"), default=None,
                        help="执行长度方式；省略继承checkpoint，旧权重默认fixed。训练时仅保存推理设置")
    parser.add_argument("--horizon_diagnostics", action=argparse.BooleanOptionalAction, default=None,
                        help="fixed下只记录encoder stage0/1建议长度，仍按action_horizon执行")
    add_autohorizon_arguments(parser)


def add_autohorizon_arguments(parser):
    """Register algorithm options; entry points may declare --horizon_mode locally."""
    parser.add_argument("--autohorizon_step", type=int, default=None,
                        help="提取第几次去噪前向的注意力，1..10，默认3")
    parser.add_argument("--autohorizon_threshold", type=float, default=None,
                        help="soft-pointer平台阈值，默认0.3")
    parser.add_argument("--autohorizon_entropy_q", type=float, default=None,
                        help="低熵行分位点，默认0.9")
    parser.add_argument("--autohorizon_variant", choices=("official", "paper"), default=None,
                        help="official复现公开代码判定；paper采用论文反向前缀覆盖公式")


def horizon_overrides(args):
    return dict(mode=args.horizon_mode, attention_step=args.autohorizon_step,
                hold_threshold=args.autohorizon_threshold,
                entropy_quantile=args.autohorizon_entropy_q, variant=args.autohorizon_variant,
                diagnostics=args.horizon_diagnostics)


def resolve_vision_encoder(checkpoint, requested=None):
    """Detect old B/16 and B/32 checkpoints without relying on file names."""
    patches = set()
    for name, value in checkpoint.get("model_state_dict", {}).items():
        if "vision_encoder" in name and name.endswith("conv1.weight") and value.ndim == 4:
            if value.shape[-1] != value.shape[-2]:
                raise ValueError("Non-square visual patch embedding")
            patches.add(int(value.shape[-1]))
    if len(patches) > 1 or (patches and not patches <= {16, 32}):
        raise ValueError(f"Unsupported visual patch sizes: {patches}")
    inferred = f"ViT-B-{next(iter(patches))}" if patches else None
    recorded = checkpoint.get("policy_config", {}).get("vision_encoder")
    names = {name for name in (requested, recorded, inferred) if name is not None}
    if len(names) > 1:
        raise ValueError(f"Vision encoder does not match checkpoint: {sorted(names)}")
    selected = next(iter(names)) if names else "ViT-B-32"
    if selected not in ("ViT-B-16", "ViT-B-32"):
        raise ValueError(f"Unsupported vision encoder: {selected}")
    return selected
