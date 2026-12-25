"""Observable inputs shared by data collection, fitting, and rollout."""

import cv2
import numpy as np


TASKS = tuple(f"lift_{color}_block_{surface}" for color in ("red", "blue", "pink")
              for surface in ("table", "slider", "drawer")) + ("stack_block", "place_in_slider", "place_in_drawer")
TASK_INDEX = {task: index for index, task in enumerate(TASKS)}
CAMERAS = ("static", "gripper")
IMAGE_SIZE = 56
ACTION_STEPS = 4
STATE_SIZE = 25


def features(obs):
    channels = []
    for camera in CAMERAS:
        rgb = obs["rgb_obs"][f"rgb_{camera}"]
        depth = np.asarray(obs["depth_obs"][f"depth_{camera}"], dtype=np.float32)
        size = (IMAGE_SIZE, IMAGE_SIZE)
        channels.extend(cv2.resize(rgb, size, interpolation=cv2.INTER_AREA).transpose(2, 0, 1))
        clean = np.nan_to_num(depth, nan=0., posinf=0., neginf=0.)
        scaled = cv2.resize(np.clip(clean, 0., 2.5), size, interpolation=cv2.INTER_AREA)
        channels.append((scaled * (255 / 2.5)).astype(np.uint8))
    robot = np.asarray(obs["robot_obs"], dtype=np.float32)
    angles = np.r_[robot[3:6], robot[7:14]]
    state = np.r_[2. * robot[:3], np.sin(angles), np.cos(angles), 12.5 * robot[6], robot[-1]]
    return np.asarray(channels, dtype=np.uint8), state.astype(np.float32)


def frame_features(frame):
    return features(dict(
        robot_obs=frame["robot_obs"],
        rgb_obs={f"rgb_{camera}": frame[f"rgb_{camera}"] for camera in CAMERAS},
        depth_obs={f"depth_{camera}": frame[f"depth_{camera}"] for camera in CAMERAS},
    ))
