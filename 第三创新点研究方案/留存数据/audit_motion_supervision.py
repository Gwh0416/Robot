"""Audit object and end-effector motion labels in the original D_D demonstrations.

Run from the project root. Reads data only. No GPU, policy checkpoint or simulator.
The gripper-state and proximity thresholds below are diagnostic heuristics.
"""
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CONFIG = json.loads(Path("config_path.json").read_text(encoding="utf-8-sig"))
ROOT = Path(CONFIG["CALVIN_dataset_path"]) / "task_D_D" / "training"
TASKS = ("lift", "stack", "place")
COLOR_INDEX = {"red": 0, "blue": 1, "pink": 2}


def read_frame(index):
    with np.load(ROOT / f"episode_{index:07d}.npz") as frame:
        ob = frame["robot_obs"]
        blocks = frame["scene_obs"][6:].reshape(3, 6)[:, :3]
        return np.r_[ob[:3], ob[6], ob[-1], blocks.reshape(-1)]


def identify(episode):
    tcp = episode[:, :3]
    width, command = episode[:, 3], episode[:, 4]
    objects = episode[:, 5:].reshape(-1, 3, 3)
    distance = np.linalg.norm(objects - tcp[:, None], axis=2)
    near = distance < .04
    closing = (command < 0) & (width >= .025) & (width <= .055)
    votes = (near & closing[:, None]).sum(0)
    first, second = np.sort(votes)[-2:][::-1]
    if first < 3 or first - second < 2:
        return None
    k = int(votes.argmax())
    return k, tcp, objects[:, k], closing & near[:, k]


def describe(values):
    x = np.asarray(values)
    return dict(n=len(values), median_mm=np.median(x, axis=0).round(3).tolist(),
                object_dominant=round(float((x[:, 1] > x[:, 2]).mean()), 5))


def main():
    a = np.load(ROOT / "lang_annotations/auto_lang_ann.npy", allow_pickle=True).item()
    segments = [(int(i), int(j), t) for (i, j), t in zip(a["info"]["indx"], a["language"]["task"])
                if t.split("_")[0] in TASKS]
    ids = sorted({n for i, j, _ in segments for n in range(i, j + 1)})
    print(f"Reading low-dimensional states from {len(ids)} distinct training frames", flush=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        state = dict(zip(ids, pool.map(read_frame, ids)))
    counts = defaultdict(Counter)
    assignments = defaultdict(Counter)
    records = defaultdict(list)
    for i, j, task in segments:
        group = task.split("_")[0]
        stats = counts[group]
        stats["segments"] += 1
        stats["windows"] += j - i - 14
        episode = np.array([state[u] for u in range(i, j + 1)])
        selected = identify(episode)
        if selected is None:
            continue
        k, tcp, obj, held = selected
        stats["identified"] += 1
        stats["identified_windows"] += j - i - 14
        if group == "lift":
            color = task.split("_")[1]
            assignments[color][k] += 1
            if k != COLOR_INDEX[color]:
                stats["color_conflict"] += 1
                continue
        stats["retained"] += 1
        stats["retained_windows"] += j - i - 14
        # For a window starting at s, observation time is s+1.
        # Each of the three intervals uses the same object throughout.
        start = np.arange(1, len(episode) - 14)[:, None] + np.array([0, 4, 8])
        assert len(start) == j - i - 14
        end = start + 4
        d_tcp = tcp[end] - tcp[start]
        d_obj = obj[end] - obj[start]
        motions = 1000 * np.linalg.norm(np.stack([d_tcp, d_obj, d_tcp - d_obj], axis=-2), axis=-1)
        h = held[start] & held[end]
        f = ~held[start] & ~held[end]
        for name, mask in [("held", h), ("other", f), ("changed", ~(h | f))]:
            records[name].extend(motions[mask])
    print("Coverage", {k: dict(v) for k, v in counts.items()})
    print("Color to object index check", {k: dict(v) for k, v in assignments.items()})
    print("Interval medians [TCP, object, relative] in mm")
    for key, values in records.items():
        print(key, describe(values))


if __name__ == "__main__":
    main()
