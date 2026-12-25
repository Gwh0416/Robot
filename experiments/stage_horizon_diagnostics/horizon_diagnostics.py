# 用途：只读采集encoder stage0/1注意力并计算建议长度，不控制实际执行。
"""Observe stage0/1 advice during fixed execution; never select executed actions."""
from contextlib import contextmanager
from dataclasses import replace

import torch

from SwinModel.inference.autohorizon import bidirectional_horizon, restore_window_attention


class StageHorizonDiagnostics:
    def __init__(self, config):
        self.config = config
        self.begin_chunk()

    def begin_chunk(self):
        self._maps = {0: [], 1: []}
        self._errors = {}

    @contextmanager
    def capture(self, denoiser, sampling_step, length):
        if sampling_step != self.config.attention_step:
            yield
            return
        if length != 16 or len(denoiser.enc_layers) < 2:
            raise ValueError("Stage diagnostics require Swin pred_horizon=16 and two encoder stages")
        handles = []
        try:
            for stage in (0, 1):
                for block in denoiser.enc_layers[stage].blocks:
                    def collect(module, inputs, stage=stage, shift=block.shift_size):
                        try:
                            self._maps[stage].append(restore_window_attention(inputs[0], length // (2 ** stage), shift))
                        except ValueError as exc:
                            self._errors[stage] = str(exc)
                    handles.append(block.attn.attn_drop.register_forward_pre_hook(collect))
            yield
        finally:
            for handle in handles:
                handle.remove()

    @torch.no_grad()
    def suggest(self, start_index):
        if start_index != 1:
            raise ValueError("Stage diagnostics currently require obs_horizon=2")
        result = {}
        try:
            for stage in (0, 1):
                scale = 2 ** stage
                # Pointer progress is measured in token units: 0.3 actions = 0.15 coarse tokens.
                config = replace(self.config, hold_threshold=self.config.hold_threshold / scale)
                entry = dict(actions_per_token=scale, threshold_token_units=config.hold_threshold,
                             token_count=15 if stage == 0 else 8)
                try:
                    if stage in self._errors:
                        raise ValueError(self._errors[stage])
                    if not self._maps[stage]:
                        raise ValueError("No attention captured for this encoder stage")
                    matrix = torch.stack(self._maps[stage]).mean(0)
                    if matrix.shape[0] != 1:
                        raise ValueError("Stage diagnostics require one environment per step call")
                    matrix = matrix[0]
                    if stage == 0:
                        matrix = matrix[start_index:, start_index:]
                    tokens, details = bidirectional_horizon(matrix, config)
                    # Coarse token k covers original action indices 2k and 2k+1.
                    # A prefix of K coarse tokens covers 2K-1 executable actions after skipping index 0.
                    steps = tokens if stage == 0 else max(1, min(15, scale * tokens - start_index))
                    entry.update(details, valid=True, token_horizon=tokens, suggested_horizon=steps)
                except ValueError as exc:
                    entry.update(valid=False, reason=str(exc))
                result[f"stage{stage}"] = entry
            return result
        finally:
            self.begin_chunk()
