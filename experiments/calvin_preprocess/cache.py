"""Shared disk format for deterministic observations. Augmentation stays in the dataset."""

import hashlib
import json
import os
from pathlib import Path, PureWindowsPath
import zlib

import cv2
import numpy as np
from PIL import Image, __version__ as PIL_VERSION

from experiments.denoising_horizon.node_io import sha256_file
from experiments.depth_state_scratch import condition


PREDICTION = 16
OBSERVATIONS = 2
SMOKE_WINDOWS = 128
SHARD_SIZE = 1024
VISUALS = ("rgb_static", "rgb_gripper", "depth_static", "depth_gripper")
RECORD = np.dtype([
    ("frame", "<i4"),
    ("rgb_static", "u1", (200, 200, 3)), ("rgb_gripper", "u1", (84, 84, 3)),
    ("depth_static", "u1", (200, 200)), ("depth_gripper", "u1", (84, 84)),
    ("metric_depth", "<f4", (4, condition.SIZE, condition.SIZE)),
    ("proprioception", "<f4", (25,)), ("crc", "<u4"),
])


def cache_path(training, smoke=False):
    training = Path(training).resolve()
    return training.parents[1] / "preprocessed" / training.parent.name / ("smoke" if smoke else "training")


def observation_ids(spans, smoke=False):
    """Union of the two observed frames of every complete 16-action window."""
    used = np.zeros(int(spans[:, 1].max()) + 1, dtype=bool)
    windows = 0
    for start, end in spans:
        count = int(end - start) + 2 - PREDICTION
        if count <= 0:
            continue
        if smoke:
            count = min(count, SMOKE_WINDOWS - windows)
        used[start:start + count + OBSERVATIONS - 1] = True
        windows += count
        if smoke and windows == SMOKE_WINDOWS:
            break
    if not windows:
        raise ValueError("No full CALVIN windows in the training annotations")
    return np.flatnonzero(used).astype("<i4"), windows


def cache_plan(training, smoke=False, annotations=None):
    training = Path(training).resolve()
    annotation_file = training / "lang_annotations/auto_lang_ann.npy"
    if annotations is None:
        annotations = np.load(annotation_file, allow_pickle=True).item()
    ids, windows = observation_ids(np.asarray(annotations["info"]["indx"]), smoke)
    spec = dict(version=1, training=str(training), smoke=smoke, windows=windows, frames=len(ids),
                shard_size=SHARD_SIZE, record_bytes=RECORD.itemsize,
                layout=hashlib.sha256(str(RECORD.descr).encode()).hexdigest(),
                frame_ids=hashlib.sha256(ids.tobytes()).hexdigest(),
                annotations=sha256_file(annotation_file), encoder=sha256_file(condition.__file__),
                numpy=np.__version__, opencv=cv2.__version__, pillow=PIL_VERSION)
    return ids, spec


def _read_mismatches(saved, current):
    """Allow moving finished shards. Writers still require the exact build spec."""
    changed = {key for key in saved.keys() & current.keys() if saved[key] != current[key]}
    # These describe the machine that encoded the bytes. Reading the fixed
    # layout does not re-run image conversion, resizing or state encoding.
    changed.difference_update(("numpy", "opencv", "pillow"))
    if "training" in changed and isinstance(saved["training"], str):
        # Accept either slash style, but keep the task and split identity.
        if PureWindowsPath(saved["training"]).parts[-2:] == PureWindowsPath(current["training"]).parts[-2:]:
            changed.remove("training")
    if "encoder" in changed:
        # Version 1 stores the raw condition.py digest. Git may convert LF to
        # CRLF on checkout, so accept both hashes of the same source.
        source = Path(condition.__file__).read_bytes().replace(b"\r\n", b"\n")
        if saved["encoder"] in (hashlib.sha256(source).hexdigest(),
                                hashlib.sha256(source.replace(b"\n", b"\r\n")).hexdigest()):
            changed.remove("encoder")
    return sorted(changed | (saved.keys() ^ current.keys()))


def shard_path(folder, number):
    return folder / f"frames-{number:05d}.bin"


def frame_crc(row):
    return zlib.crc32(memoryview(row).cast("B")[:-4])


def pack_frame(index, archive):
    row = np.empty(1, dtype=RECORD)[0]
    row["frame"] = index
    images = {key: archive[key] for key in VISUALS}
    for key, image in images.items():
        if image.shape != row[key].shape:
            raise ValueError(f"Unexpected {key} shape {image.shape} at frame {index}")
        if key.startswith("depth"):
            # Match the paper's PIL conversion exactly, before the random noise.
            # All three RGB channels are equal. Keep one and expand it on load.
            row[key] = np.asarray(Image.fromarray(image).convert("RGB"))[:, :, 0]
        else:
            if image.dtype != np.uint8:
                raise ValueError(f"Expected uint8 {key} at frame {index}")
            row[key] = image
    row["metric_depth"], row["proprioception"] = condition.encode_observation(
        images["depth_static"], images["depth_gripper"], archive["robot_obs"])
    row["crc"] = frame_crc(row)
    return row


class FrameCache:
    """Open only the current shard in each worker, never pickle an open memmap."""

    def __init__(self, training, smoke=False, annotations=None):
        self.training = Path(training).resolve()
        self.folder = cache_path(training, smoke)
        manifest = self.folder / "manifest.json"
        if not manifest.is_file():
            raise FileNotFoundError(f"Preprocessed data missing: {manifest}. Run experiments/calvin_preprocess/prepare.ps1 first.")
        data = json.loads(manifest.read_text(encoding="utf-8"))
        if data.get("complete") is not True:
            raise ValueError(f"Unfinished observation cache: {manifest}. Copy a completed cache or finish preprocessing.")
        ids, spec = cache_plan(training, smoke, annotations)
        mismatches = _read_mismatches(data["spec"], spec)
        if mismatches:
            raise ValueError(f"Found incompatible observation cache: {self.folder}. "
                             f"Mismatched fields: {', '.join(mismatches)}. Check the dataset and cache versions.")
        for start in range(0, len(ids), SHARD_SIZE):
            path = shard_path(self.folder, start // SHARD_SIZE)
            expected = min(len(ids) - start, SHARD_SIZE) * RECORD.itemsize
            if not data["shards"].get(path.name) or not path.is_file() or path.stat().st_size != expected:
                raise ValueError(f"Missing or truncated cache shard: {path}. Rerun preprocessing.")
        self.offsets = np.full(int(ids[-1]) + 1, -1, dtype=np.int32)
        self.offsets[ids] = np.arange(len(ids), dtype=np.int32)
        self._mapping = self._key = None

    def __getstate__(self):
        return dict(vars(self), _mapping=None, _key=None)

    def read(self, index, need_condition):
        index = int(index)
        if not 0 <= index < len(self.offsets) or self.offsets[index] < 0:
            raise IndexError(f"Frame {index} missing from {self.folder}")
        number, offset = divmod(int(self.offsets[index]), SHARD_SIZE)
        key = (os.getpid(), number)
        if self._key != key:
            self._mapping = np.memmap(shard_path(self.folder, number), mode="r", dtype=RECORD)
            self._key = key
        row = self._mapping[offset]
        if row["frame"] != index or frame_crc(row) != row["crc"]:
            raise ValueError(f"Bad frame {index} in {shard_path(self.folder, number)}. Run prepare.ps1 -Verify.")
        # Returned views keep the mapping alive if the two frames span a boundary.
        images = {k: row[k] for k in VISUALS}
        extra = (row["metric_depth"].copy(), row["proprioception"].copy()) if need_condition else None
        return images, extra
