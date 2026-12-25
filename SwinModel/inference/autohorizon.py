"""Training-free AutoHorizon with an explicit single-scale Swin adapter.

Algorithm: Wang et al., VLA Knows Its Limits (ECCV 2026), arXiv:2602.21445.
Reference: hatchetProject/AutoHorizon, commit c7504f1756109103f2cfcc2e23f1b1a23841c885,
src/openpi/models_pytorch/pi0_pytorch.py::bidir_soft_pointer.
Adapted from the Apache-2.0 implementation; see docs/third_party/AutoHorizon-LICENSE.txt.
Changes: validation, CPU diagnostics, explicit paper variant, and Swin window adapter.
The official and paper backward-coverage conventions differ; both are explicit.
Window reconstruction is specific to this repository, not the paper's full-attention model.
"""
from contextlib import contextmanager
import math
import torch

from .horizon_config import HorizonConfig


def _prefix(matrix, config):
    n = matrix.shape[0]
    weights = matrix / (matrix.sum(-1, keepdim=True) + 1e-12)
    pointer = (weights * torch.arange(n, device=weights.device, dtype=weights.dtype)).sum(-1)
    pointer = pointer.cummax(0).values
    entropy = -(weights.clamp_min(1e-12) * weights.clamp_min(1e-12).log()).sum(-1) / math.log(n)
    reliable = entropy <= torch.quantile(entropy.float(), min(config.entropy_quantile, 0.999))
    increments = torch.diff(pointer, prepend=pointer.new_zeros(1))
    holds = torch.where((increments < config.hold_threshold) & reliable)[0]
    stop = int(holds[0]) if holds.numel() else n - 1
    return pointer, stop, entropy


@torch.no_grad()
def bidirectional_horizon(attention, config=None):
    """One square map -> integer horizon and JSON-compatible diagnostics."""
    config = config or HorizonConfig(mode="autohorizon")
    matrix = attention.detach().to(device="cpu", dtype=torch.float32)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or not matrix.shape[0]:
        raise ValueError("attention must be a nonempty square matrix")
    if not torch.isfinite(matrix).all() or (matrix < 0).any() or (matrix.sum(-1) <= 1e-12).any():
        raise ValueError("attention contains invalid values or an empty row")
    n = matrix.shape[0]
    if n == 1:
        return 1, dict(n_forward=1, n_backward=1, full_coverage=True)
    matrix = matrix / (matrix.sum(-1, keepdim=True) + 1e-12)
    forward, stop_f, entropy = _prefix(matrix, config)
    reverse, stop_b, _ = _prefix(matrix.flip((0, 1)), config)
    nf = max(1, min(n, int(torch.floor(forward[stop_f])) + 1))
    backward = (n - 1 - reverse).flip(0)
    meets = bool(((backward - forward) <= 1.0).any())
    if config.variant == "official":
        # Intentionally preserve the released code's original-coordinate convention.
        nb = max(1, min(n, int(torch.floor(backward[n - 1 - stop_b])) + 1))
        full = nf + nb >= n and meets
    else:
        nb = max(1, min(n, int(torch.floor(reverse[stop_b])) + 1))
        full = nf + nb >= n
    return n if full else nf, dict(n_forward=nf, n_backward=nb, full_coverage=full,
                                  stop_forward=stop_f, stop_reverse=stop_b,
                                  mean_entropy=float(entropy.mean()), variant=config.variant)


def restore_window_attention(attention, length, shift_size):
    """[B*nW, heads, W, W] -> [B, length, length], undo roll and padding.

    No forward masks or activations are changed. Zero entries retain the window
    support; interpreting these as a predictive limit remains an experimental assumption.
    """
    window = attention.shape[-1]
    padded = ((length + window - 1) // window) * window
    windows = padded // window
    if attention.ndim != 4 or attention.shape[-2] != window or attention.shape[0] % windows:
        raise ValueError("Unexpected window attention shape")
    batch = attention.shape[0] // windows
    local = attention.detach().float().mean(1).reshape(batch, windows, window, window)
    global_map = local.new_zeros(batch, padded, padded)
    order = torch.arange(padded, device=local.device).roll(-shift_size).reshape(windows, window)
    for w in range(windows):
        ids = order[w]
        global_map[:, ids[:, None], ids[None, :]] = local[:, w]
    return global_map[:, :length, :length]


class AutoHorizonSelector:
    def __init__(self, config):
        self.config = config
        self._maps = []

    def begin_chunk(self):
        self._maps.clear()

    @contextmanager
    def capture(self, denoiser, sampling_step, length):
        """Install read-only hooks for just one denoiser call; always remove them."""
        handles = []
        if sampling_step != self.config.attention_step:
            yield
            return
        blocks = denoiser.enc_layers[0].blocks
        if not blocks:
            raise ValueError("AutoHorizon requires Swin encoder stage 0")
        try:
            for block in blocks:
                def collect(module, inputs, shift=block.shift_size):
                    self._maps.append(restore_window_attention(inputs[0], length, shift))
                handles.append(block.attn.attn_drop.register_forward_pre_hook(collect))
            yield
        finally:
            for handle in handles:
                handle.remove()

    def select(self, start_index):
        try:
            if not self._maps:
                raise ValueError("No attention captured at the configured sampling step")
            attention = torch.stack(self._maps).mean(0)
            if attention.shape[0] != 1:
                raise ValueError("GPTAgent AutoHorizon expects one environment per step call")
            # Index 0 belongs to the earlier observation in the current obs2 policy.
            return bidirectional_horizon(attention[0, start_index:, start_index:], self.config)
        finally:
            self._maps.clear()
