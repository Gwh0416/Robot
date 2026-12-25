"""Build resumable CPU-only observation shards next to the CALVIN data."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from multiprocessing import Lock
import os
from pathlib import Path
import shutil

import cv2
from tqdm import tqdm

from experiments.datasets.calvin import TrainingDataset
from experiments.datasets.frame_gate import FrameReadGate
from experiments.denoising_horizon.node_io import RunLock, save_json, sha256_file
from .cache import RECORD, SHARD_SIZE, cache_path, cache_plan, pack_frame, shard_path


class Source(TrainingDataset):
    """Reuse the existing coordinated CRC recovery without constructing CLIP."""

    def __init__(self, training, folder, frame_count):
        self.file_prefix = training
        self.stage, self.epoch = "preprocess", 0
        self.crc_log = folder / "crc_errors.jsonl"
        self.crc_log_lock = Lock()
        self.frame_gate = FrameReadGate(frame_count)


def init_worker(source):
    global reader
    cv2.setNumThreads(1)
    reader = source


def write_shard(path, ids):
    temporary = path.with_suffix(".partial")
    digest = hashlib.sha256()
    with temporary.open("wb", buffering=2**20) as stream:
        for index in ids:
            row = reader.read_frame_with_retry(int(index), pack_frame)
            block = row.tobytes()
            stream.write(block)
            digest.update(block)
        stream.flush()
        os.fsync(stream.fileno())
    if temporary.stat().st_size != len(ids) * RECORD.itemsize:
        raise IOError(f"Incomplete cache write: {temporary}")
    os.replace(temporary, path)
    return path.name, len(ids), digest.hexdigest()


def prepare(training, workers, *, smoke=False, verify=False, dry_run=False):
    training = Path(training).resolve()
    folder = cache_path(training, smoke)
    ids, spec = cache_plan(training, smoke)
    print(f"[source] {training}\n[output] {folder}", flush=True)
    print(f"[plan] {spec['windows']:,} windows, {len(ids):,} unique frames, "
          f"{len(ids) * RECORD.itemsize / 2**30:.2f} GiB, {workers} workers", flush=True)
    if dry_run:
        return
    with RunLock(folder):
        manifest = folder / "manifest.json"
        if manifest.exists():
            state = json.loads(manifest.read_text(encoding="utf-8"))
            if state["spec"] != spec:
                raise ValueError(f"Incompatible cache in {folder}. Move it aside before rebuilding.")
        else:
            state = dict(spec=spec, complete=False, shards={})
            save_json(manifest, state)

        jobs = []
        starts = range(0, len(ids), SHARD_SIZE)
        for start in tqdm(starts, desc="Checking shards", disable=not verify, unit="shard"):
            path = shard_path(folder, start // SHARD_SIZE)
            chunk = ids[start:start + SHARD_SIZE]
            saved = state["shards"].get(path.name)
            if (saved and path.is_file() and path.stat().st_size == len(chunk) * RECORD.itemsize
                    and (not verify or sha256_file(path) == saved)):
                continue
            jobs.append((path, chunk))
            state["shards"].pop(path.name, None)
        if jobs:
            state["complete"] = False
            save_json(manifest, state)
            count = sum(len(chunk) for _, chunk in jobs)
            needed = count * RECORD.itemsize
            free = shutil.disk_usage(folder).free
            if free < needed:
                raise OSError(f"Need {needed/2**30:.2f} GiB, only {free/2**30:.2f} GiB free on {folder.anchor}")
            source = Source(training, folder, int(ids[-1]) + 1)
            # Never pass image tensors through multiprocessing queues.
            with tqdm(total=len(ids), initial=len(ids)-count, desc="Preprocessing", unit="frame") as bar:
                def commit(result):
                    name, size, checksum = result
                    state["shards"][name] = checksum
                    save_json(manifest, state)
                    bar.update(size)

                if workers == 1:
                    init_worker(source)
                    for job in jobs:
                        commit(write_shard(*job))
                else:
                    pool = ProcessPoolExecutor(max_workers=min(workers, len(jobs)),
                                               initializer=init_worker, initargs=(source,))
                    try:
                        futures = [pool.submit(write_shard, *job) for job in jobs]
                        for future in as_completed(futures):
                            commit(future.result())
                    finally:
                        pool.shutdown(wait=True, cancel_futures=True)
        state["complete"] = True
        save_json(manifest, state)
        print(f"[ready] {folder} ({len(starts)} shards)", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=("ABC_D", "D_D"), default="ABC_D")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--verify", action="store_true", help="Rehash existing shards and repair corrupt ones")
    parser.add_argument("--dry-run", action="store_true", help="Show required space without writing files")
    parser.add_argument("--smoke", action="store_true", help="Build a separate tiny cache for code checks")
    args = parser.parse_args()
    if not 1 <= args.workers <= 32:
        parser.error("Expected 1 to 32 workers")
    config = Path(__file__).resolve().parents[2] / "config_path.json"
    root = Path(json.loads(config.read_text(encoding="utf-8"))["CALVIN_dataset_path"])
    prepare(root / f"task_{args.dataset}" / "training", args.workers,
            smoke=args.smoke, verify=args.verify, dry_run=args.dry_run)


if __name__ == "__main__":
    main()
