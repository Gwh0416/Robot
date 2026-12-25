"""One observation-triggered retreat and retry for grasp-and-place tasks."""

from collections import deque

import numpy as np


def task_family(task):
    if task == "stack_block":
        return "stack"
    family = task.partition("_")[0]
    return family if family in ("lift", "place") else None


class Recovery:
    """Use policy observations only. A retry never reloads the environment."""

    def __init__(self, position_scale):
        self.position_scale = position_scale
        self.history = deque(maxlen=9)
        self.empty_steps = 0
        self.actions = deque()
        self.event = None

    def update(self, obs, step):
        robot = obs["robot_obs"]
        width = float(robot[6])
        closed = robot[-1] < 0
        self.empty_steps = self.empty_steps + 1 if closed and width <= .012 else 0
        if step % 6 == 0:
            depth = np.asarray(obs["depth_obs"]["depth_static"])
            depth = depth[::max(1, depth.shape[0] // 16), ::max(1, depth.shape[1] // 16)]
            self.history.append((robot[:3].copy(), width, depth.copy()))
        if self.event is not None or step < 60 or step % 12 != 0:
            return

        if self.empty_steps >= 18:
            reason = "empty_grasp"
        elif self.stationary_scene():
            reason = "stalled"
        elif step >= 180:
            reason = "late_retry"
        else:
            return

        hold = closed and .022 <= width <= .074
        self.event = dict(step=step, reason=reason, width_m=width, holding=bool(hold))
        self.actions.extend(self.retreat(robot[:3], hold))

    def stationary_scene(self):
        window = list(self.history)[-6:]
        positions = np.asarray([pose for pose, _, _ in window])
        deltas = np.linalg.norm(np.diff(positions, axis=0), axis=1)
        path = float(deltas.sum())
        span = float(np.linalg.norm(np.ptp(positions, axis=0)))
        net = float(np.linalg.norm(positions[-1] - positions[0]))
        widths = [width for _, width, _ in window]
        if np.ptp(widths) > .010 or not (span < .025 or (path > .055 and net < .25 * path)):
            return False
        before, after = window[0][2], window[-1][2]
        valid = np.isfinite(before) & np.isfinite(after) & (before > 0) & (after > 0)
        return bool(valid.any() and np.mean(np.abs(before[valid] - after[valid]) > .025) < .10)

    def retreat(self, current, hold):
        # Move back toward the recently observed approach path and lift a little.
        # Maintain a grasp when the measured opening suggests a block is held.
        lateral = np.zeros(2)
        for pose, _, _ in reversed(self.history):
            offset = pose[:2] - current[:2]
            distance = np.linalg.norm(offset)
            if distance >= .035:
                lateral = offset * min(1, .045 / distance)
                break
        rise = .045 if hold else .075
        commands = np.zeros((12, 7), dtype=np.float32)
        commands[:, 6] = -1 if hold else 1
        commands[:8, :3] = np.clip(np.r_[lateral, rise] / (8 * self.position_scale), -.65, .65)
        return commands
