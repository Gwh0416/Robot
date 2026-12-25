"""Screen native fixed-12 trajectories using only the observed robot history."""
from collections import deque
from pathlib import Path
import random

import numpy as np

from experiments.denoising_horizon.node_io import fingerprint, sha256_file
from experiments.multimodal_horizon.training_data import reset_recorded


def motion_signature(states, actions):
    states = np.asarray(states, dtype=float)
    actions = np.asarray(actions, dtype=float)
    if states.shape != (len(actions) + 1, 15) or actions.shape != (len(actions), 7):
        raise ValueError("Expected CALVIN Euler robot observations and contiguous 7D commands")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("Nonfinite robot history")
    position = states[:, :3]
    angles = np.unwrap(states[:, 3:6], axis=0)
    widths = states[:, 6]
    stable_gripper = np.ptp(widths) <= 0.005 and not np.any(np.diff(actions[:, 6] > 0))
    size = float(np.linalg.norm(np.ptp(position, axis=0)))
    path = float(np.linalg.norm(np.diff(position, axis=0), axis=1).sum())
    displacement = float(np.linalg.norm(position[-1] - position[0]))
    angular_span = float(np.linalg.norm(np.ptp(angles, axis=0)))
    angular_displacement = float(np.linalg.norm(angles[-1] - angles[0]))
    still = size <= 0.020 and angular_span <= 0.15 and stable_gripper
    oscillating = (displacement <= 0.015 and path >= 0.045 and displacement <= 0.25 * path
                   and angular_displacement <= 0.15 and stable_gripper)
    return dict(label="low_motion" if still else "return_motion" if oscillating else "ordinary",
                translation_span_m=size, translation_path_m=path, translation_endpoint_m=displacement,
                rotation_span_rad=angular_span, rotation_endpoint_rad=angular_displacement,
                gripper_width_span_m=float(np.ptp(widths)), stable_gripper=bool(stable_gripper))


def inspect_source(model, env, oracle, cfg, row):
    directory = Path(cfg["collection_dir"])
    frame_path = directory / f"episode_{row['frame']:07d}.npz"
    if sha256_file(frame_path) != row["frame_sha256"]:
        raise RuntimeError(f"Source frame changed: {frame_path}")
    model.reset(seed=row["policy_seed"])
    reset_recorded(env, row, row["environment_seed"], directory)
    obs, initial = env.get_obs(), env.get_info()
    info = initial
    states = deque([obs["robot_obs"].copy()], maxlen=cfg["window"] + 1)
    commands = deque(maxlen=cfg["window"])
    checked = []
    for phase in range(row["phases"][-1] + 1):
        if phase in row["phases"]:
            if model.action_output_num != 0:
                raise RuntimeError("Screening phase is not a fixed-12 replan boundary")
            signature = motion_signature(states, commands)
            checked.append(dict(phase=phase, **signature))
            bucket = "ordinary" if signature["label"] == "ordinary" else "stalled"
            if bucket == row["group"]:
                rng = env.np_random
                local = rng.bit_generator.state if hasattr(rng, "bit_generator") else rng.get_state()
                anchor = dict(obs=fingerprint(obs), info=fingerprint(info), start_info=fingerprint(initial),
                              rng=fingerprint((random.getstate(), np.random.get_state(), local)))
                return dict(status="matched", phase=phase, anchor=anchor, checked=checked)
        if phase == row["phases"][-1]:
            break
        action = model.step(obs, row["task"])
        commands.append(action.copy())
        obs, _, _, info = env.step(action)
        states.append(obs["robot_obs"].copy())
        if oracle.get_task_info_for_set(initial, info, {row["task"]}):
            return dict(status="success_before_match", steps=phase + 1, checked=checked)
    return dict(status="no_match", steps=row["phases"][-1], checked=checked)


def screen_sources(cfg, rows, wants_source, save_result):
    if not rows:
        return
    from calvin_env.envs.play_table_env import get_env
    from threadpoolctl import threadpool_limits
    from evaluation_runtime import CAMERA_OBS_SPACE
    from experiments.multimodal_horizon.rollouts import runtime

    with threadpool_limits(limits=1), runtime(cfg, collecting=False, with_env=False) as (model, _, oracle):
        env = get_env(Path(cfg["collection_dir"]), obs_space=CAMERA_OBS_SPACE, show_gui=False)
        try:
            for row in rows:
                if wants_source(row):
                    save_result(row, inspect_source(model, env, oracle, cfg, row))
        finally:
            env.close()
            env.ownsPhysicsClient = False
