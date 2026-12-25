"""Build phase pseudo-labels and action priors from the training demonstrations."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset
from tqdm import tqdm

from experiments.denoising_horizon.node_io import fingerprint, save_torch, sha256_file
from .prior import ACTION_DIM, HORIZON, OBJECTIVE, TASKS, TASK_INDEX, PhasePrior, robot_features


def push_phase(task, robot, objects, current):
    if task == "push_into_drawer":
        # The drawer instruction has no color. In demonstrations, label the object that moved most.
        color = np.linalg.norm(objects[-1] - objects[0], axis=-1).argmax()
    else:
        color = ("red", "blue", "pink").index(task.split("_")[1])
    target = objects[:, color]
    displacement = target[current] - target[np.maximum(current - 4, 0)]
    if task == "push_into_drawer":
        advance = np.linalg.norm(displacement[:, :2], axis=-1)
    else:
        advance = (1 if task.endswith("_right") else -1) * displacement[:, 0]
    distance = np.linalg.norm(robot[current, :3] - target[current], axis=-1)
    return ((advance >= 0.002) & (distance <= 0.075)).astype(np.int64)


def read_state(_frame_index, frame):
    return frame["robot_obs"], frame["scene_obs"][6:24].reshape(3, 6)[:, :3]


def analyze_clip(dataset, job):
    task_id, windows = job
    task = dataset.anns["language"]["task"][task_id]
    start, end = map(int, dataset.anns["info"]["indx"][task_id])
    states = (dataset.read_frame_with_retry(i, read_state) for i in range(start, end + 1))
    robot, objects = map(np.asarray, zip(*states))
    indices, first, current = np.asarray(windows).T
    first, current = first - start, current - start
    phases = push_phase(task, robot, objects, current)
    actions = np.asarray([dataset.dataset_wo_image[i]["rel_actions"][:ACTION_DIM]
                          for i in range(start, end + 1)], dtype=np.float32)
    chunks = actions[first[:, None] + np.arange(HORIZON)]
    return TASK_INDEX[task], indices, phases, robot_features(robot[current]), chunks


def build_labels(dataset):
    task_index = np.zeros(len(dataset), dtype=np.int64)
    phases = np.zeros(len(dataset), dtype=np.float32)
    states = np.zeros((len(dataset), 4), dtype=np.float32)
    counts = np.zeros((len(TASKS), 2), dtype=np.int64)
    sums = np.zeros((len(TASKS), 2, HORIZON, ACTION_DIM), dtype=np.float64)
    clips = defaultdict(list)
    for index, sample in enumerate(dataset.samples_lookup):
        task_id = sample["task_id"]
        if dataset.anns["language"]["task"][task_id] in TASK_INDEX:
            clips[task_id].append((index, sample["pred_start_idx"], sample["obs_end_idx"]))

    # Submit one job per demonstration clip. Connection to the simulator is not needed.
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = pool.map(partial(analyze_clip, dataset), clips.items())
        for task, ids, labels, robot, chunks in tqdm(results, total=len(clips), desc="Push phase labels", unit="clip"):
            task_index[ids], phases[ids], states[ids] = task, labels, robot
            for phase in (0, 1):
                mask = labels == phase
                counts[task, phase] += int(mask.sum())
                sums[task, phase] += chunks[mask].sum(axis=0, dtype=np.float64)

    if np.any(counts[1:] == 0):
        empty = [f"{TASKS[t]} phase {p}" for t, p in zip(*np.where(counts == 0)) if t]
        raise ValueError(f"Missing push phase examples: {', '.join(empty)}")
    templates = (sums / counts.clip(min=1)[..., None, None]).astype(np.float32)
    if not np.isfinite(templates).all() or not np.isfinite(states).all():
        raise ValueError("Non-finite training states or action priors")
    return {name: torch.from_numpy(value) for name, value in dict(
        task_index=task_index, phases=phases, states=states, templates=templates, counts=counts).items()}


class ContactDataset(Dataset):
    def __init__(self, dataset, labels):
        self.dataset = dataset
        self.task_index = labels["task_index"]
        self.phases = labels["phases"]
        self.states = labels["states"]

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        index, _ = item
        observations, text, actions = self.dataset[item]
        observations.update(push_task=self.task_index[index], push_phase=self.phases[index],
                            push_state=self.states[index])
        return observations, text, actions


def prepare_variant(dataset, arm_dir):
    path = arm_dir / "push_phase_labels.pt"
    layout = np.asarray([(row["task_id"], row["pred_start_idx"], row["obs_end_idx"])
                         for row in dataset.samples_lookup], dtype=np.int64)
    annotation = Path(dataset.file_prefix) / "lang_annotations/auto_lang_ann.npy"
    identity = fingerprint((OBJECTIVE, str(annotation.resolve()), sha256_file(annotation), layout))
    if path.is_file():
        labels = torch.load(path, map_location="cpu", weights_only=True)
        if labels["identity"] != identity:
            raise ValueError(f"Push phase labels do not match the training data: {path}")
    else:
        labels = build_labels(dataset)
        save_torch(path, dict(labels, identity=identity))
    for name, (approach, push) in zip(TASKS[1:], labels["counts"][1:].tolist()):
        print(f"[push phase] {name} approach={approach} push={push}", flush=True)
    return ContactDataset(dataset, labels), PhasePrior(labels["templates"])
