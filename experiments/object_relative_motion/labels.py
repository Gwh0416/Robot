"""Training-only motion targets from the measured CALVIN D_D demonstration states."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from time import sleep
from zipfile import BadZipFile

import numpy as np
from tqdm import tqdm


SCHEMA = "dd_measured_motion_v1"
GROUPS = ("lift", "stack", "place")
COLOR_INDEX = {"red": 0, "blue": 1, "pink": 2}
CRC_RETRIES = 10
_log_lock = Lock()


@dataclass
class MotionLabels:
    """Dense targets for retained demonstrations, indexed by the original annotation ID."""

    starts: np.ndarray
    offsets: np.ndarray
    object_ids: np.ndarray
    targets: np.ndarray
    scale: np.ndarray
    stats: dict
    fingerprint: str

    def lookup(self, task_id, pred_start_idx):
        # Different annotations can share frames. A frame number alone is not a unique key.
        if self.object_ids[task_id] < 0:
            return np.zeros((3, 6), dtype=np.float32), False
        index = self.offsets[task_id] + int(pred_start_idx) - self.starts[task_id]
        if not self.offsets[task_id] <= index < self.offsets[task_id + 1]:
            raise IndexError(f"Bad training window {task_id=} {pred_start_idx=}")
        return self.targets[index], True


def _read_state(path, crc_log):
    for attempt in range(1, CRC_RETRIES + 2):
        try:
            with np.load(path, allow_pickle=False) as frame:
                robot = frame["robot_obs"]
                blocks = frame["scene_obs"][6:24].reshape(3, 6)[:, :3]
                row = np.r_[robot[:3], robot[6], robot[-1], blocks.ravel()]
                if not np.isfinite(row).all():
                    raise ValueError(f"Non-finite CALVIN state in {path}")
                return row
        except BadZipFile as exc:
            if not str(exc).startswith("Bad CRC-32 for file "):
                raise
            with _log_lock, crc_log.open("a+", encoding="utf-8") as log:
                log.seek(0)
                count = sum(1 for line in log if line.strip()) + 1
                event = dict(count=count, timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
                             stage="motion_labels", epoch=0, npz_path=str(path), error=str(exc), attempt=attempt)
                log.write(json.dumps(event, ensure_ascii=False) + "\n")
            if attempt > CRC_RETRIES:
                exc.add_note(f"CALVIN NPZ path: {path} (failed on all {attempt} reads)")
                raise
            sleep(3)


def _identify(states, task):
    # Pick one block per complete demonstration, including during release and retreat.
    tcp = states[:, :3]
    width, command = states[:, 3], states[:, 4]
    blocks = states[:, 5:].reshape(-1, 3, 3)
    held = (command < 0) & (width >= .025) & (width <= .055)
    near = np.linalg.norm(blocks - tcp[:, None], axis=2) < .040
    votes = (near & held[:, None]).sum(0)
    first, second = np.sort(votes)[-2:][::-1]
    if first < 3 or first - second < 2:
        return -1
    k = int(votes.argmax())
    if task.startswith("lift_") and COLOR_INDEX[task.split("_")[1]] != k:
        return -1
    return k


def _build(segments, n_annotations, ids, root, crc_log):
    # Bounded submissions avoid creating a Future per frame for the full dataset.
    frames = {}
    with ThreadPoolExecutor(max_workers=4) as pool, tqdm(
        total=len(ids), desc="Motion labels", unit="frame"
    ) as bar:
        for i in range(0, len(ids), 1024):
            batch = ids[i:i + 1024]
            paths = (root / f"episode_{n:07d}.npz" for n in batch)
            states = pool.map(lambda path: _read_state(path, crc_log), paths)
            for n, state in zip(batch, states):
                frames[n] = state
                bar.update()

    object_ids = np.full(n_annotations, -1, dtype=np.int8)
    targets = []
    for task_id, start, end, task in segments:
        states = np.asarray([frames[n] for n in range(start, end + 1)])
        k = _identify(states, task)
        if k < 0:
            continue
        object_ids[task_id] = k
        tcp = states[:, :3]
        obj = states[:, 5:].reshape(-1, 3, 3)[:, k]
        # The 16-frame window starts at s, with observations s and s+1.
        # Actions at s+1..s+12 correspond to state boundaries s+1,5,9,13.
        boundaries = np.arange(len(states) - 15)[:, None] + np.array([1, 5, 9, 13])
        delta_obj = np.diff(obj[boundaries], axis=1)
        delta_relative = np.diff((tcp - obj)[boundaries], axis=1)
        targets.append(np.concatenate((delta_obj, delta_relative), axis=-1))
    if not targets:
        raise ValueError(f"No reliable motion supervision found under {root}")
    return object_ids, np.concatenate(targets).astype(np.float32)


def _save(path, **arrays):
    stream = NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False)
    tmp = Path(stream.name)
    try:
        with stream:
            np.savez(stream, **arrays)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_or_build_labels(root, cache_path, *, smoke=False):
    """Read only task_D_D/training. Return [object XYZ, relative XYZ] in metres."""
    root, path = Path(root).resolve(), Path(cache_path).resolve()
    annotation = root / "lang_annotations" / "auto_lang_ann.npy"
    anns = np.load(annotation, allow_pickle=True).item()
    ranges = np.asarray(anns["info"]["indx"], dtype=np.int64)
    tasks = anns["language"]["task"]
    segments = []
    selected = Counter()
    for i, ((a, b), task) in enumerate(zip(ranges.tolist(), tasks, strict=True)):
        group = task.split("_")[0]
        if group not in GROUPS or b - a < 15 or (smoke and selected[group] >= 4):
            continue
        selected[group] += 1
        segments.append((i, a, b, task))
    ids = sorted({n for _, a, b, _ in segments for n in range(a, b + 1)})
    identity = sha256(f"{SCHEMA}|{root}|smoke={smoke}".encode())
    identity.update(annotation.read_bytes())
    # Checking the input file metadata avoids decompressing the NPZs on cache hits.
    for n in ids:
        st = (root / f"episode_{n:07d}.npz").stat()
        identity.update(f"{n}:{st.st_size}:{st.st_mtime_ns}\n".encode())
    source = identity.hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    targets = None
    if path.is_file():
        try:
            with np.load(path, allow_pickle=False) as cache:
                if cache["source"].item() == source:
                    object_ids, targets = cache["object_ids"], cache["targets"]
        except (ValueError, KeyError, EOFError, BadZipFile) as exc:
            print(f"Rebuilding unreadable motion cache {path} ({exc})", flush=True)
    built = targets is None
    if built:
        object_ids, targets = _build(segments, len(tasks), ids, root, path.parent / "crc_errors.jsonl")

    counts = np.where(object_ids >= 0, ranges[:, 1] - ranges[:, 0] - 14, 0)
    offsets = np.r_[0, counts.cumsum()]
    if (targets.shape != (offsets[-1], 3, 6) or targets.dtype != np.float32
            or not len(targets) or not np.isfinite(targets).all()):
        raise ValueError(f"Invalid motion labels in {path}")
    if built:
        _save(path, source=source, object_ids=object_ids, targets=targets)
    # RMS over valid windows and time intervals only, with a 1 mm floor per axis.
    scale = np.sqrt(np.square(targets, dtype=np.float64).mean(axis=(0, 1))).clip(min=.001).astype(np.float32)
    identity.update(object_ids.tobytes())
    identity.update(targets.tobytes())
    stats = dict(segments=len(segments), retained_segments=int((object_ids >= 0).sum()),
                 retained_windows=len(targets), frames=len(ids), scale_m=scale.tolist())
    return MotionLabels(ranges[:, 0], offsets, object_ids, targets, scale, stats, identity.hexdigest())
