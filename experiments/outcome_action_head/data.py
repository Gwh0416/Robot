"""Load recorded CALVIN action branches and derive within-state training weights."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from experiments.action_chunk_verifier.run import check_result
from experiments.denoising_horizon.node_io import sha256_file
from experiments.horizon_dataset.selection import key
from .collect import coverage as collection_coverage
from .collect import coverage_record, source_id, training_sources


class OutcomeDataset(Dataset):
    def __init__(self, groups, manifest, fingerprint, summary):
        self.groups = groups
        self.manifest = manifest
        self.fingerprint = fingerprint
        self.summary = summary

    def __len__(self):
        return len(self.groups)

    def __getitem__(self, index):
        return self.groups[index]


def validate_manifest(manifest, expected_checkpoint_sha256):
    identity = manifest["identity"]
    if key({name: value for name, value in manifest.items() if name != "identity"}) != identity:
        raise ValueError("Collection manifest identity does not match its contents")
    if expected_checkpoint_sha256 is not None and manifest["checkpoint_sha256"] != expected_checkpoint_sha256:
        raise ValueError("The rollout collection was generated from a different base checkpoint")

    cfg = manifest["config"]
    dataset = Path(cfg["collection_dir"])
    if not dataset.is_absolute() or (dataset.parent.name, dataset.name) != ("task_D_D", "training"):
        raise ValueError("Outcome training requires the task_D_D/training collection")
    repeats = cfg["paired_repeats"]
    if cfg["horizon"] != 12 or cfg["candidates"] < 2 or repeats < 2:
        raise ValueError("Expected paired candidate rollouts with fixed execution of 12 actions")

    recordings_path = dataset / "ep_start_end_ids.npy"
    annotations_path = dataset / "lang_annotations" / "auto_lang_ann.npy"
    if (sha256_file(recordings_path) != manifest["recordings_sha256"]
            or sha256_file(annotations_path) != manifest["annotations_sha256"]):
        raise ValueError("CALVIN source recordings or annotations changed since collection")
    recordings = {int(start): int(end) for start, end in np.load(recordings_path, allow_pickle=False)}
    ordered = sorted(recordings, key=lambda start: key((cfg["seed"], "recording", start)))
    all_sources = cfg.get("all_sources", False)
    if not cfg["smoke"] and not all_sources:
        raise ValueError("Formal training requires the full start/task collection. Run collect.ps1 first.")
    held = set() if all_sources else set(ordered[::5])
    if manifest["held_recordings"] != sorted(held):
        raise ValueError("The collection manifest changed the recording split")
    seen_sources = set()
    for row in manifest["sources"]:
        frame = row["frame"]
        recording = row["recording"]
        split = "held" if recording in held else "train"
        source = (frame, row["task"]) if all_sources else frame
        if (row["split"] != split or row["source_id"] != source_id(row, all_sources) or source in seen_sources
                or recording not in recordings or not recording <= frame <= recordings[recording]
                or row["phase"] not in manifest["phases"] or not 0 <= row["phase"] < cfg["ep_len"]
                or len(row["future_seeds"]) != repeats or len(set(row["future_seeds"])) != repeats):
            raise ValueError(f"Invalid source recording, split, or continuation seeds: {row['source_id']}")
        seen_sources.add(source)
    if not seen_sources:
        raise ValueError("The collection manifest contains no sources")
    if all_sources:
        choices, _ = training_sources(dataset, annotations_path, recordings_path, cfg["seed"], all_sources=True)
        if cfg["smoke"] or manifest["phases"] != [0] or seen_sources != choices["train"].keys():
            raise ValueError("Full collection must cover every distinct annotated start/task at phase zero")
    pilots = [row for row in manifest["sources"] if row["pilot"]]
    if len(pilots) != 1 or pilots[0]["split"] != "train" or pilots[0]["phase"] != 0:
        raise ValueError("Expected one replay pilot at a training-side task start")


def candidate_weights(success, mode):
    """The total weight of a state is its success-rate range in both arms."""
    if mode not in {"weighted", "uniform"}:
        raise ValueError(f"Unknown outcome weighting mode: {mode}")
    wins = success.sum(axis=0)
    gap = float(np.ptp(wins)) / len(success)
    if not gap:
        return np.zeros(len(wins), dtype=np.float32)
    if mode == "uniform":
        return np.full(len(wins), gap / len(wins), dtype=np.float32)
    # Compare win counts before division so a candidate exactly at the mean gets zero.
    positive = np.maximum(wins * len(wins) - wins.sum(), 0)
    return (positive * (gap / positive.sum())).astype(np.float32)


def candidate_group(value, mode):
    success = np.asarray([[trial["success"] for trial in pair] for pair in value["trials"]], dtype=bool)
    weights = candidate_weights(success, mode)

    steps = np.asarray([[trial["executed_candidate_steps"] for trial in pair] for pair in value["trials"]])
    coverage = np.zeros((len(weights), 16), dtype=np.float32)
    # Index zero aligns with the preceding observation. Only indices 1 through 12 can be executed.
    coverage[:, 1:13] = (steps[..., None] >= np.arange(1, 13)).mean(axis=0)
    actions = np.asarray(value["plans"], dtype=np.float32)
    condition = np.asarray(value["condition"], dtype=np.float32)
    if not np.isfinite(actions).all() or not np.isfinite(condition).all():
        raise ValueError(f"The action plan or condition exceeds float32 range: {value['row']['source_id']}")
    group = dict(condition=torch.from_numpy(condition), actions=torch.from_numpy(actions),
                 coverage=torch.from_numpy(coverage), weights=torch.from_numpy(weights))
    return group, bool(weights.any())


def load_data(run_dir, *, mode, expected_checkpoint_sha256=None):
    if mode not in {"weighted", "uniform"}:
        raise ValueError(f"Unknown outcome weighting mode: {mode}")
    collection = Path(run_dir) / "collection"
    manifest = json.loads((collection / "manifest.json").read_bytes())
    validate_manifest(manifest, expected_checkpoint_sha256)
    report = json.loads((collection / "report.json").read_bytes())
    rows = manifest["sources"]
    if report["identity"] != manifest["identity"] or report["complete"] is not True:
        raise ValueError("Finish the paired collection before training")
    directory = collection / "sources"
    present = {path.stem for path in directory.glob("*.json")}
    expected = {row["source_id"] for row in rows}
    if present != expected:
        raise ValueError(f"Saved source IDs differ from the manifest: {len(expected - present)} missing, "
                         f"{len(present - expected)} unexpected")

    fingerprint = hashlib.sha256(manifest["identity"].encode("ascii"))
    completed = {}
    groups, ties, tasks = [], [], Counter()
    verified_pilots = 0
    for row in rows:
        payload = (directory / f"{row['source_id']}.json").read_bytes()
        fingerprint.update(hashlib.sha256(payload).digest())
        value = json.loads(payload)
        check_result(value, row, manifest)
        completed[row["source_id"]] = coverage_record(row, value)
        if value["status"] == "ended_before_anchor":
            continue
        pairs = value["trials"]
        if len({pair[0]["future_rng_sha256"] for pair in pairs}) != len(pairs):
            raise ValueError(f"Repeated continuation random stream: {row['source_id']}")
        verified_pilots += row["pilot"] and value["validation"].get("reversed_order") is True
        if row["split"] == "train":
            group, informative = candidate_group(value, mode)
            if informative:
                groups.append(group)
                tasks[row["task"]] += 1
            elif manifest["config"]["smoke"]:
                ties.append(group)

    summaries = collection_coverage(manifest, completed)
    if summaries != report["coverage"] or verified_pilots != 1:
        raise ValueError("Saved collection coverage or replay pilot verification differs from the protocol")
    if not groups and ties:
        # A smoke run can exercise the joint batch with zero feedback and demo gradients only.
        groups = ties
    if not groups:
        raise ValueError("No training-side state has different empirical success rates across candidates")

    counts = {}
    for split, stats in summaries.items():
        counts[split] = dict(
            planned=stats["planned"], ended_before_anchor=stats["ended_before_anchor"],
            complete=stats["reached"], informative=stats["varying_success"],
            all_fail=stats["all_fail"], all_success=stats["all_success"],
            other_ties=stats["reached"] - stats["varying_success"] - stats["all_fail"] - stats["all_success"],
        )
    if sum(tasks.values()) != counts["train"]["informative"]:
        raise ValueError("Selected feedback groups differ from the verified paired success counts")
    summary = dict(**counts, training_groups=sum(tasks.values()), training_tasks=dict(sorted(tasks.items())),
                   ties_only=not tasks, mode=mode)
    return OutcomeDataset(groups, manifest, fingerprint.hexdigest(), summary)
