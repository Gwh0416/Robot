"""Conditional flow matching with a Gaussian source and a linear path."""

from types import SimpleNamespace

import torch


OBJECTIVE = "gaussian_linear_flow_matching_v1"
EULER_STEPS = 10


def flow_target(_policy, actions, generator):
    noise = torch.randn(actions.shape, device=actions.device, dtype=actions.dtype, generator=generator)
    time = torch.rand(len(actions), device=actions.device, dtype=torch.float32, generator=generator)
    velocity = actions - noise
    sample = noise + time[:, None, None] * velocity
    return sample, time, velocity


class EulerScheduler:
    """Run the existing action-chunk loop with forward Euler flow integration."""

    def __init__(self, device):
        self.device = device

    def set_timesteps(self, num_steps):
        self.step_size = 1.0 / num_steps
        self.timesteps = torch.arange(num_steps, device=self.device, dtype=torch.float32) * self.step_size

    def step(self, model_output, timestep, sample, generator=None):
        return SimpleNamespace(prev_sample=sample + self.step_size * model_output)
