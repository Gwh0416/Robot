"""Simulation-only retargeting of grasp and release poses in CALVIN demonstrations."""

from pathlib import Path

import numpy as np


def angle_delta(a, b):
    return (np.asarray(a) - b + np.pi) % (2 * np.pi) - np.pi


def read_demo(directory, row, names):
    poses, scenes = [], []
    for index in range(row["frame"], row["end"] + 1):
        with np.load(Path(directory) / f"episode_{index:07d}.npz") as data:
            poses.append(data["robot_obs"])
            scenes.append(data["scene_obs"])
    robot, scene = np.asarray(poses), np.asarray(scenes)
    blocks = scene[:, -6 * len(names):].reshape(len(scene), len(names), 6)
    closed = (robot[:, -1] < 0) & (robot[:, 6] >= .016) & (robot[:, 6] < .076)
    distances = np.linalg.norm(robot[:, None, :3] - blocks[:, :, :3], axis=2)
    held = closed[:, None] & (distances < .052)
    task = row["task"]
    target = None
    if task.startswith("lift_"):
        moving = names.index(f"block_{task.split('_')[1]}")
        grasp_choices = np.flatnonzero(held[:, moving])
        if not len(grasp_choices):
            return None
        frame = int(grasp_choices[0])
        release = None
    else:
        opened = np.flatnonzero((robot[:-1, -1] < 0) & (robot[1:, -1] > 0)) + 1
        release = None
        for drop in reversed(opened):
            pre = int(drop) - 1
            if not held[pre].any():
                continue
            moving = int(np.argmin(np.where(held[pre], distances[pre], np.inf)))
            end = blocks[min(len(blocks) - 1, drop + 8), :, :3]
            if task == "stack_block":
                offsets = end[moving] - end
                below = (offsets[:, 2] > .022) & (offsets[:, 2] < .085)
                xy = np.linalg.norm(offsets[:, :2], axis=1)
                if not np.any(below & (xy < .04)):
                    continue
                base = int(np.argmin(np.where(below, xy, np.inf)))
                target = names[base]
                release = offsets[base].copy()
            else:
                release = end[moving].copy()
            frame = int(np.flatnonzero(held[:pre + 1, moving])[0])
            # Match the fixture state around release, rather than the robot pose.
            fixture = scene[pre, :2].copy()
            break
        if release is None:
            return None
    grasp_offset = robot[frame, :3] - blocks[frame, moving, :3]
    grasp_offset[:2] = np.clip(grasp_offset[:2], -.012, .012)
    grasp_offset[2] = np.clip(grasp_offset[2], -.006, .025)
    return dict(moving=names[moving], target=target, release=release, grasp_offset=grasp_offset,
                orientation=robot[frame, 3:6].copy(), block_yaw=float(blocks[frame, moving, 5]),
                fixture=fixture if release is not None else None)


def held_objects(info):
    uid = info["robot_info"]["uid"]
    return {name for name, obj in info["scene_info"]["movable_objects"].items()
            if any(c[2] == uid for c in obj["contacts"])
            and all(c[2] == uid for c in obj["contacts"])}


class Retarget:
    def __init__(self, env, oracle, task, initial, obs, info, budget, log):
        self.env, self.oracle, self.task = env, oracle, task
        self.initial, self.obs, self.info = initial, obs, info
        self.budget, self.log = budget, log
        self.steps = 0
        self.success = False
        self.pos_scale = env.robot.max_rel_pos * env.robot.magic_scaling_factor_pos
        self.rot_scale = env.robot.max_rel_orn * env.robot.magic_scaling_factor_orn

    def step(self, action):
        if not self.success and self.steps < self.budget:
            if self.log is not None:
                self.log(self.obs, action)
            self.obs, _, _, self.info = self.env.step(action.copy())
            self.steps += 1
            self.success = bool(self.oracle.get_task_info_for_set(self.initial, self.info, {self.task}))

    def move(self, position, orientation, grip, maximum=36):
        for offset in range(maximum):
            if self.success or self.steps >= self.budget:
                return
            pose = self.obs["robot_obs"]
            if offset >= 3 and np.linalg.norm(position - pose[:3]) < .009 and np.max(
                    np.abs(angle_delta(orientation, pose[3:6]))) < .12:
                return
            # CALVIN integrates bounded relative commands into its target pose.
            translation = (position - self.env.robot.target_pos) / self.pos_scale
            rotation = angle_delta(orientation, self.env.robot.target_orn) / self.rot_scale
            action = np.r_[np.clip(translation, -.62, .62), np.clip(rotation, -.65, .65), grip]
            self.step(action.astype(np.float32))

    def grip(self, grip, steps=9):
        action = np.zeros(7, dtype=np.float32)
        action[6] = grip
        for _ in range(steps):
            self.step(action)

    def block(self, name):
        return self.info["scene_info"]["movable_objects"][name]

    def execute(self, reference):
        moving = reference["moving"]
        pose = self.obs["robot_obs"].copy()
        held = held_objects(self.info)
        if held and moving not in held:
            return "different_object_held"
        if moving not in held:
            block = self.block(moving)
            position = np.asarray(block["current_pos"])
            orientation = reference["orientation"].copy()
            yaw = self.env.p.getEulerFromQuaternion(block["current_orn"])[2]
            delta = angle_delta(yaw, reference["block_yaw"])
            # Opposing fingers permit the equivalent rotation by pi.
            orientation[2] += (delta + np.pi / 2) % np.pi - np.pi / 2
            grasp = position + reference["grasp_offset"]
            hover_z = max(grasp[2] + .076, .51)
            self.move(np.r_[pose[:2], max(hover_z, pose[2])], pose[3:6], 1)
            self.move(np.r_[grasp[:2], hover_z], orientation, 1)
            self.move(grasp, orientation, 1, maximum=24)
            self.grip(-1)
            pose = self.obs["robot_obs"].copy()
            target = np.r_[pose[:2], max(pose[2] + .095, hover_z)]
            self.move(target, orientation, -1, maximum=28)
            if not self.success and moving not in held_objects(self.info):
                return "missed_grasp"
        if self.success:
            return "success"
        pose = self.obs["robot_obs"].copy()
        if self.task.startswith("lift_"):
            self.move(np.r_[pose[:2], min(.68, pose[2] + .12)], pose[3:6], -1, maximum=36)
        else:
            goal = reference["release"].copy()
            if reference["target"] is not None:
                goal += np.asarray(self.block(reference["target"])["current_pos"])
            else:
                fixture = self.env.scene.get_obs()[:2] - reference["fixture"]
                axis = 0 if self.task == "place_in_slider" else 1
                goal[axis] -= fixture[axis]
            goal += pose[:3] - np.asarray(self.block(moving)["current_pos"])
            goal[2] += .004
            hover = max(.53, goal[2] + .06)
            self.move(np.r_[pose[:2], max(hover, pose[2])], pose[3:6], -1)
            self.move(np.r_[goal[:2], hover], pose[3:6], -1, maximum=44)
            self.move(goal, pose[3:6], -1, maximum=31)
            self.grip(1, steps=14)
            self.move(goal + np.array([0, 0, .052]), pose[3:6], 1, maximum=18)
        return "success" if self.success else "goal_not_reached"
