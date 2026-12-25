"""Mid-epoch checkpoints for sequential CALVIN Fabric training."""

import argparse
import io
import random
import re

import numpy as np
import torch
from torch.utils.data import Dataset, default_collate, get_worker_info


def save_interval(value):
    value = str(value).strip()
    if not re.fullmatch(r"(?:[0-9]+|(?:[1-9][0-9]?|100)%)", value):
        raise argparse.ArgumentTypeError("Use a batch count, 1% to 100%, or 0 for epoch end only")
    return value


def supports_batch_checkpoints(dataset, vision_encoder):
    return dataset == "ABC_D" or (dataset == "D_D" and vision_encoder == "ViT-B-16")


def save_batches(dataset, stage, total, every=None):
    """Return within-epoch saves. The training loop always saves at epoch end."""
    if every is None and dataset != "ABC_D":
        return ()
    # The PowerShell launcher supplies both settings. Keep direct Python calls compatible.
    interval = save_interval(every) if every is not None else {"first": "50%", "second": "25%"}[stage]
    if interval.endswith("%"):
        # Round each milestone separately so the interval never drifts.
        step = int(interval[:-1])
        boundaries = {(total * n + 99) // 100 for n in range(step, 100, step)}
        return tuple(sorted(b for b in boundaries if 0 < b < total))
    step = int(interval)
    return tuple(range(step, total, step)) if step else ()


def _worker_rng():
    # Keep this payload on the CPU through pinning and Fabric's device transfer.
    name, keys, pos, gauss, cached = np.random.get_state()
    buffer = io.BytesIO()
    torch.save((random.getstate(), (name, keys.tolist(), pos, gauss, cached),
                torch.get_rng_state()), buffer)
    return buffer.getvalue()


def _restore_worker_rng(payload):
    python, numpy, cpu = torch.load(io.BytesIO(payload), map_location="cpu", weights_only=True)
    random.setstate(python)
    name, keys, *rest = numpy
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), *rest))
    torch.set_rng_state(cpu)


class CheckpointWindows(Dataset):
    """Track the augmentation streams *at consumed batches*, independent of prefetch."""

    def __init__(self, dataset, size, workers, marks, skip=0, states=None):
        self.dataset = dataset
        self.size = size
        self.workers = workers
        self.skip = skip
        self.states = dict(states or {})
        if set(self.states) != set(range(min(skip, workers))):
            raise ValueError("Missing or inconsistent worker RNG states in training checkpoint")
        # Ordered DataLoader sends batches to workers round-robin. Skip entire
        # cycles and pad the last partial cycle without reading any old frames.
        self.start = skip - skip % max(workers, 1)
        self.capture = {i for mark in marks for i in range(max(1, mark - workers + 1), mark + 1)}
        self.restored = False

    def __len__(self):
        return len(self.dataset) - self.start * self.size

    def __getitem__(self, index):
        index += self.start * self.size
        self.batch = index // self.size + 1
        if self.batch <= self.skip:
            return None
        if not self.restored and self.workers:
            worker = get_worker_info().id
            if worker in self.states:
                _restore_worker_rng(self.states[worker])
            self.restored = True
        return self.dataset[index]

    def collate(self, samples):
        if self.batch <= self.skip:
            return None
        batch = default_collate(samples)
        if self.batch in self.capture:
            return batch, (get_worker_info().id, _worker_rng())
        return batch, None

    def batches(self, loader):
        for item in loader:
            if item is None:
                continue
            batch, snapshot = item
            if snapshot is not None:
                worker, state = snapshot
                self.states[worker] = state
            yield batch


def check_progress(saved, dataset, total, epochs, split_hash, initial):
    # A valid checkpoint can predate a change of save interval.
    encoder = saved.get("policy_config", {}).get("vision_encoder")
    completed = len(saved["loss_history"])
    skip = saved["next_batch"]
    if (saved["epoch"] != completed or not 0 <= completed <= epochs
            or saved["update"] != completed * total + skip
            or saved["split_sha256"] != split_hash or saved["shared_initial_sha256"] != initial
            or (not skip and not completed)
            or (skip and (not supports_batch_checkpoints(dataset, encoder)
                          or not 0 < skip < total or completed == epochs
                          or len(saved.get("batch_losses", ())) != skip
                          or "epoch_cpu_rng" not in saved or "worker_states" not in saved))):
        raise ValueError("Checkpoint does not match the epoch, batch position or training split")
