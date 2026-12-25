# 用途：从 CALVIN training 的语言片段恢复示范起点，整条原始 play recording 只分给一侧。
from pathlib import Path
import random

import numpy as np

from experiments.horizon_dataset.selection import key, make_plan


def development_sources(directory, smoke):
    directory = Path(directory)
    annotations = np.load(directory / "lang_annotations/auto_lang_ann.npy", allow_pickle=True).item()
    recording_ranges = np.load(directory / "ep_start_end_ids.npy")
    recording_ids = sorted((int(a) for a, _ in recording_ranges), key=lambda r: key(("recording", 41611, r)))
    held = set(recording_ids[::5])
    sources, starts = [], set()
    for (start, end), task in zip(annotations["info"]["indx"], annotations["language"]["task"], strict=True):
        start, end = int(start), int(end)
        if start in starts:
            continue
        recording, = [int(a) for a, b in recording_ranges if a <= start <= end <= b]
        sources.append((dict(frame=start, recording=recording), [str(task)]))
        starts.add(start)
    plan, exclusions = make_plan(sources, {"nodes": []}, 41611)
    for row in plan:
        initial, _ = sources[row["sequence_index"]]
        row.update(initial, split="validation" if initial["recording"] in held else "train")
    if smoke:
        # Eight distinct starts/recordings keep grouped fitting and a held-out check in the short wiring test.
        chosen = []
        for split, count in (("train", 6), ("validation", 2)):
            used = set()
            for row in plan:
                if row["split"] == split and row["recording"] not in used:
                    chosen.append(row)
                    used.add(row["recording"])
                    if len(used) == count:
                        break
        plan = chosen
    return sources, plan, exclusions


def reset_recorded(env, initial_state, seed, directory):
    # Same fresh Bullet world/camera/RNG contract as the evaluator; restore an actual training frame.
    with np.load(directory / f"episode_{initial_state['frame']:07d}.npz") as frame:
        robot, scene = frame["robot_obs"], frame["scene_obs"]
    random.seed(seed)
    np.random.seed(seed)
    env.seed(seed)
    env.scene.np_random = env.np_random
    env.robot.gripper_action = int(robot[-1])
    env.load()
    env.p.setRealTimeSimulation(0, physicsClientId=env.cid)
    env.p.setTimeStep(1.0 / (env.action_repeat * env.control_freq), physicsClientId=env.cid)
    env.p.setPhysicsEngineParameter(deterministicOverlappingPairs=1, physicsClientId=env.cid)
    for camera in env.cameras:
        if hasattr(camera, "robot_uid"):
            camera.robot_uid = env.robot.robot_uid
    env.robot.gripper_action = int(robot[-1])
    return env.reset(robot_obs=robot, scene_obs=scene)
