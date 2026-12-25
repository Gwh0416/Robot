"""Observation-only guidance for the three four-step intervals executed by SwinRobo."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


SCHEMA = "object_relative_motion_v1"


class MotionCondition(NamedTuple):
    observation: torch.Tensor
    offset: torch.Tensor
    prediction: torch.Tensor


class MotionHead(nn.Module):
    """Predict normalized object and TCP-relative displacements in the same frame."""

    def __init__(self, condition_dim, embed_dim):
        super().__init__()
        self.context = nn.Sequential(nn.LayerNorm(condition_dim), nn.Linear(condition_dim, 256), nn.SiLU())
        self.object_features = nn.Sequential(nn.Linear(256, 3 * 128), nn.SiLU())
        self.relative_features = nn.Sequential(nn.Linear(256, 3 * 128), nn.SiLU())
        self.object_xyz = nn.Linear(128, 3)
        self.relative_xyz = nn.Linear(128, 3)
        self.inject = nn.Linear(2 * 128, embed_dim, bias=False)
        nn.init.zeros_(self.inject.weight)

    def forward(self, observation):
        context = self.context(observation)
        obj = self.object_features(context).reshape(-1, 3, 128)
        rel = self.relative_features(context).reshape(-1, 3, 128)
        prediction = torch.cat((self.object_xyz(obj), self.relative_xyz(rel)), dim=-1)
        # Keep both supervised features distinct even when their displacements sum to zero.
        offsets = self.inject(torch.cat((obj, rel), dim=-1))
        # Position 0 is historical. Positions 13..15 are predicted but never issued.
        offsets = F.pad(offsets.repeat_interleave(4, dim=1), (0, 0, 1, 3))
        return MotionCondition(observation, offsets, prediction)


class MotionDenoiser(nn.Module):
    """Take ownership of the Swin stem so its original forward handles the projected tokens."""

    def __init__(self, net):
        super().__init__()
        if isinstance(net, MotionDenoiser):
            raise ValueError("Motion guidance has already been attached")
        self.swin = net
        self.in_proj = net.in_proj
        condition_dim = net.cond_dim - net.diffusion_step_encoder[-1].out_features
        self.motion = MotionHead(condition_dim, self.in_proj.out_features).to(self.in_proj.weight)
        self.swin.in_proj = nn.Identity()
        self.train(net.training)

    def prepare_condition(self, global_cond):
        """Call once per fresh fused observation, then reuse the result for all DDPM steps."""
        return self.motion(global_cond)

    def forward(self, sample, timestep, global_cond, return_motion=False):
        cond = global_cond if isinstance(global_cond, MotionCondition) else self.prepare_condition(global_cond)
        if sample.shape[1:] != (16, 7) or sample.shape[0] != cond.observation.shape[0]:
            raise ValueError("Expected one [16, 7] action chunk per observation")
        projected = self.in_proj(sample) + cond.offset
        noise = self.swin(projected, timestep, cond.observation)
        return (noise, cond.prediction) if return_motion else noise


def attach_motion(net):
    """Replace the original denoiser with the returned module before creating the optimizer."""
    return MotionDenoiser(net)


def split_motion_state(state):
    """Split policy.nets.state_dict() for GPTAgent's strict base load and motion.load_state_dict."""
    base, motion = {}, {}
    for name, value in state.items():
        if name.startswith("noise_pred_net.motion."):
            motion[name.removeprefix("noise_pred_net.motion.")] = value
        elif name.startswith("noise_pred_net.swin."):
            base["noise_pred_net." + name.removeprefix("noise_pred_net.swin.")] = value
        else:
            base[name] = value
    if not motion:
        raise ValueError("Expected a checkpoint with object-relative motion guidance")
    return base, motion
