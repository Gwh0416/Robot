"""Predict push phase and shift the Gaussian starting point toward demonstration actions."""

import numpy as np
import torch
from torch import nn


OBJECTIVE = "phase_prior_flow_matching_v1"
TASKS = ("", "push_into_drawer", *(f"push_{color}_block_{direction}"
                                  for color in ("red", "blue", "pink") for direction in ("left", "right")))
TASK_INDEX = {task: i for i, task in enumerate(TASKS) if task}
HORIZON = 16
ACTION_DIM = 7


def robot_features(robot_obs):
    robot = np.asarray(robot_obs, dtype=np.float32)
    return robot[..., [0, 1, 2, 6]] * np.asarray([2, 2, 2, 12.5], dtype=np.float32)


class PhasePrior(nn.Module):
    schema = OBJECTIVE

    def __init__(self, templates=None):
        super().__init__()
        if templates is None:
            templates = torch.zeros(len(TASKS), 2, HORIZON, ACTION_DIM)
        self.register_buffer("templates", templates)
        self.phase_head = nn.Sequential(nn.LayerNorm(1536 + 4), nn.Linear(1536 + 4, 128),
                                        nn.SiLU(), nn.Linear(128, 1))

    def phase_logits(self, condition, state):
        return self.phase_head(torch.cat((condition, state), dim=-1)).squeeze(-1)

    def initial_sample(self, noise, task_index, logits):
        means = self.templates[task_index]
        push_probability = logits.float().sigmoid()[:, None, None]
        mean = torch.lerp(means[:, 0], means[:, 1], push_probability)
        return noise + mean.to(noise.dtype)
