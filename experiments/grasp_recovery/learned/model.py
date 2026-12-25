"""A small task-conditioned RGB-D action-chunk and intervention model."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .features import ACTION_STEPS, STATE_SIZE, TASKS


class CorrectionNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision = nn.Sequential(
            nn.Conv2d(8, 24, 5, 2, 2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, 2, 1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(),
        )
        self.state = nn.Sequential(nn.Linear(STATE_SIZE + len(TASKS), 96), nn.SiLU())
        self.fusion = nn.Sequential(nn.Linear(64 * 16 + 96, 256), nn.LayerNorm(256), nn.SiLU(),
                                    nn.Linear(256, 128), nn.SiLU())
        self.command = nn.Linear(128, ACTION_STEPS * 7)
        self.gate = nn.Linear(128, 1)

    def forward(self, images, state, task):
        vision = self.vision(images.float() / 255.)
        condition = self.state(torch.cat((state, F.one_hot(task, len(TASKS)).float()), dim=-1))
        encoded = self.fusion(torch.cat((vision, condition), dim=-1))
        return self.command(encoded).reshape(-1, ACTION_STEPS, 7), self.gate(encoded).squeeze(-1)


def commands_from_output(value):
    commands = np.asarray(value, dtype=np.float32).copy()
    commands[..., :6] = np.clip(commands[..., :6], -.75, .75)
    commands[..., 6] = np.where(commands[..., 6] >= 0., 1., -1.)
    return commands
