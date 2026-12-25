"""Shared CALVIN training windows, deterministic batches and CRC-safe NPZ reads."""

from datetime import datetime
from io import BytesIO
import json
from multiprocessing import Lock
from pathlib import Path
import random
import sys
from time import sleep
from zipfile import BadZipFile

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from SwinModel.datasets.calvin.data_random import CalvinDataset
from .frame_gate import FrameReadGate
from .windows_io import read_uncached


SEED = 416
VISUAL_KEYS = ("rgb_static", "rgb_gripper", "depth_static", "depth_gripper")
# A zero delay means an immediate cache bypass. None marks the final attempt.
CRC_BACKOFF_SECONDS = (3, 3, 3, 10, 30) + (60,) * 5
CRC_RETRY_DELAYS = ((0,) if sys.platform == "win32" else ()) + CRC_BACKOFF_SECONDS + (None,)


class TrainingDataset(CalvinDataset):
    """Keep the paper's image processing, with an optional current-frame state encoder."""

    def __init__(self, image_processor, stage, condition_encoder, seed, *, crc_log, dataset_name="D_D"):
        super().__init__(dataset_name, image_processor, obs_horizon=2, pred_horizon=16, training_mode=stage)
        # Existing motion and outcome experiments pass False for the optional encoder.
        self.condition_encoder = condition_encoder or None
        self.seed = seed
        self.current_frame = None
        self.current_index = None
        self.stage = stage
        self.epoch = 1
        self.crc_log = Path(crc_log)
        self.crc_log_lock = Lock()
        self.frame_gate = FrameReadGate(1 + max(int(end) for _, end in self.anns["info"]["indx"]))
        cv2.setNumThreads(1)

    def _load_image_frame(self, frame_idx):
        return self.read_frame_with_retry(frame_idx, self._read_image_frame)

    def _read_image_frame(self, frame_idx, frame):
        images = {name: frame[name] for name in VISUAL_KEYS}
        if self.condition_encoder is not None and frame_idx == self.current_index:
            self.current_frame = self.condition_encoder(
                images["depth_static"], images["depth_gripper"], frame["robot_obs"]
            )
        return images

    def __getitem__(self, item):
        index, epoch = item
        self.epoch = epoch + 1
        seed = (self.seed + 1000003 * epoch + index) % (2 ** 32)
        random.seed(seed)
        np.random.seed(seed)
        torch.random.default_generator.manual_seed(seed)
        self.current_index = self.samples_lookup[index]["obs_end_idx"]
        self.current_frame = None
        obs, _, text, _, actions = super().__getitem__(index)
        if self.condition_encoder is not None:
            obs["metric_depth"], obs["proprioception"] = self.current_frame
        return {field: value for field, value in obs.items() if field != "robot_obs"}, text, actions["rel_actions"]

    def read_frame_with_retry(self, frame_idx, read):
        """Call read(index, archive) inside the retry loop, including lazy NPZ member reads."""
        with self.frame_gate.reading(frame_idx) as pause_others:
            return self._read_with_backoff(frame_idx, read, pause_others)

    def _read_with_backoff(self, frame_idx, read, pause_others):
        path = Path(self.file_prefix) / f"episode_{frame_idx:07d}.npz"
        uncached = False
        for attempt, delay in enumerate(CRC_RETRY_DELAYS, 1):
            source = path
            mode = "uncached" if uncached else "normal"
            if uncached:
                try:
                    source = BytesIO(read_uncached(path))
                except OSError as error:
                    # Some filesystems reject unbuffered I/O. Preserve the normal
                    # backoff policy without counting an OS error as a CRC failure.
                    if delay is None:
                        error.add_note(f"CALVIN NPZ path: {path.absolute()}")
                        raise
                    print(f"[CRC] {path.name}: uncached read failed ({error}), "
                          f"retrying normal reads in {delay}s", file=sys.stderr, flush=True)
                    uncached = False
                    sleep(delay)
                    continue
            try:
                with np.load(source, allow_pickle=False) as frame:
                    result = read(frame_idx, frame)
            except BadZipFile as error:
                message = str(error)
                if not message.startswith("Bad CRC-32 for file "):
                    raise
                if attempt == 1:
                    pause_others()
                    uncached = delay == 0
                self._log_crc_error(path.absolute(), message, attempt, delay, mode)
                if delay is None:
                    error.add_note(f"CALVIN NPZ path: {path.absolute()} (failed on all {attempt} reads)")
                    raise
                next_mode = "uncached" if uncached else "normal"
                when = f"in {delay}s" if delay else "immediately"
                print(f"[CRC] {path.name}: {message}, {next_mode} retry {when} "
                      "(other NPZ reads paused)", file=sys.stderr, flush=True)
                if delay:
                    sleep(delay)
            else:
                if attempt > 1:
                    print(f"[CRC] {path.name} recovered via {mode} read on attempt {attempt}",
                          file=sys.stderr, flush=True)
                return result

    def _log_crc_error(self, path, message, attempt, delay, mode):
        try:
            # Serialize counting and appending across DataLoader workers.
            with self.crc_log_lock, self.crc_log.open("a+", encoding="utf-8") as log:
                log.seek(0)
                count = sum(1 for line in log if line.strip()) + 1
                record = dict(count=count, timestamp=datetime.now().astimezone().isoformat(timespec="seconds"),
                              stage=self.stage, epoch=self.epoch, npz_path=str(path), error=message, attempt=attempt,
                              read_mode=mode, retry_delay_seconds=delay or 0, retries_exhausted=delay is None)
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
        except (OSError, UnicodeError) as log_error:
            print(f"Could not write CRC log {self.crc_log}: {log_error}", file=sys.stderr, flush=True)


class EpochBatches(Sampler):
    def __init__(self, indices, size, seed):
        self.indices, self.size = indices, size
        self.seed = seed
        self.epoch = 0

    def __len__(self):
        return (len(self.indices) + self.size - 1) // self.size

    def __iter__(self):
        order = torch.randperm(len(self.indices), generator=torch.Generator().manual_seed(self.seed + self.epoch)).tolist()
        for start in range(0, len(order), self.size):
            yield [(self.indices[j], self.epoch) for j in order[start:start + self.size]]


def batches(dataset, indices, args):
    sampler = EpochBatches(indices, args.batch_size, SEED)
    loader = DataLoader(dataset, batch_sampler=sampler, num_workers=args.num_workers, pin_memory=True,
                        persistent_workers=args.num_workers > 0,
                        prefetch_factor=2 if args.num_workers > 0 else None,
                        generator=torch.Generator().manual_seed(SEED))
    return sampler, loader
