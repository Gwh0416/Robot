"""Compact continuous-depth and robot-state conditioning for SwinRobo."""

import cv2
import numpy as np
import torch
from torch import nn


SIZE = 64
SCHEMA = "depth_state_v1"


def encode_observation(static_depth, wrist_depth, robot_obs):
    channels = []
    for depth, center, scale in ((static_depth, 4.5, 2.0), (wrist_depth, .6, .6)):
        depth = np.asarray(depth, dtype=np.float32)
        valid = (np.isfinite(depth) & (depth > 0)).astype(np.float32)
        values = np.where(valid > 0, np.clip((depth - center) / scale, -3., 3.), 0.)
        size = (SIZE, SIZE)
        mask = cv2.resize(valid, size, interpolation=cv2.INTER_AREA)
        image = cv2.resize(values, size, interpolation=cv2.INTER_AREA)
        channels.extend((image / np.maximum(mask, .01), mask))
    robot = np.asarray(robot_obs, dtype=np.float32)
    if robot.shape != (15,) or not np.isfinite(robot).all():
        raise ValueError("Expected the 15-element CALVIN robot state")
    angles = np.r_[robot[3:6], robot[7:14]]
    state = np.r_[2. * robot[:3], np.sin(angles), np.cos(angles), 12.5 * robot[6], robot[-1]]
    return np.stack(channels).astype(np.float32), state.astype(np.float32)


class DepthStateCondition(nn.Module):
    def __init__(self):
        super().__init__()
        self.depth = nn.Sequential(
            nn.Conv2d(4, 24, 5, 2, 2), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 48, 3, 2, 1), nn.GroupNorm(8, 48), nn.SiLU(),
            nn.Conv2d(48, 64, 3, 2, 1), nn.GroupNorm(8, 64), nn.SiLU(),
            nn.AdaptiveAvgPool2d((4, 4)), nn.Flatten(), nn.Linear(1024, 192), nn.SiLU(),
        )
        self.state = nn.Sequential(nn.Linear(25, 64), nn.SiLU())
        self.task_condition = nn.Sequential(nn.LayerNorm(1536), nn.Linear(1536, 128), nn.SiLU())
        self.output = nn.Sequential(nn.Linear(384, 256), nn.SiLU(), nn.Linear(256, 1536))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self, condition, depth, state):
        context = torch.cat((self.depth(depth), self.state(state), self.task_condition(condition)), dim=-1)
        return condition + self.output(context)
