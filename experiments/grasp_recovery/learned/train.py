"""Train the independent grasp/stack/place correction module."""

import argparse
from collections import Counter
from pathlib import Path
import random

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

from experiments.action_chunk_verifier.run import read
from experiments.denoising_horizon.node_io import RunLock, save_json, save_torch, sha256_file
from experiments.horizon_dataset.selection import key
from .collect import DATA, RUNS
from .features import ACTION_STEPS, IMAGE_SIZE, TASKS
from .model import CorrectionNet
from .native_checks import NATIVE


MODEL = RUNS / "learned_model"
FIELDS = ("images", "state", "task", "gate", "actions", "mask")


def read_native_labels(native, data_identity, smoke):
    path = native / "report.json"
    if smoke and not path.is_file():
        return {}
    report = read(path)
    manifest = read(native / "manifest.json")
    if (manifest["identity"] != report["identity"] or manifest["data_identity"] != data_identity
            or (report["status"] != "complete" and not smoke)):
        raise ValueError("Native checks must finish on this training dataset")
    labels = {}
    for job in manifest["jobs"]:
        name = job["id"]
        file = native / "sources" / f"{name}.json"
        if file.is_file():
            value = read(file)
            if value["identity"] != manifest["identity"] or value["id"] != name:
                raise ValueError(f"Native check identity mismatch: {file}")
            labels[name] = (int(not value["success"]), job["dataset_sha256"])
    if len(labels) != report["done"] or (report["status"] == "complete" and len(labels) != len(manifest["jobs"])):
        raise ValueError("Missing native checks")
    return labels


def read_training(data, native, smoke):
    manifest = read(data / "manifest.json")
    report = read(data / "report.json")
    if (report["status"] != "complete" or manifest["identity"] != report["identity"]
            or manifest["tasks"] != list(TASKS) or report["sources"] != len(manifest["rows"])):
        raise ValueError("Recovery data collection has not completed")
    labels = read_native_labels(native, manifest["identity"], smoke)
    records = {"train": [], "held": []}
    hashes = {}
    recordings = {name: set() for name in records}
    for row in manifest["rows"]:
        file = data / "sources" / f"{row['id']}.json"
        record = read(file)
        if record["row"] != row or record["identity"] != manifest["identity"]:
            raise ValueError(f"Wrong collection metadata: {file}")
        if not record["samples"]:
            continue
        path = data / "samples" / f"{row['id']}.npz"
        sha = sha256_file(path)
        if sha != record["dataset_sha256"]:
            raise ValueError(f"Dataset artifact changed: {path}")
        checked = labels.get(row["id"])
        if checked is not None and checked[1] != sha:
            raise ValueError(f"Native label and training sample disagree: {path}")
        intervention = None if checked is None else checked[0]
        hashes[row["id"]] = [sha, intervention]
        records[row["split"]].append((path, intervention))
        recordings[row["split"]].add(row["recording"])
    if recordings["train"] & recordings["held"]:
        raise ValueError("A recording crosses the training and held-out split")
    return records, manifest, key(hashes)


def tensor_set(paths):
    entries = [[] for _ in FIELDS]
    for path, intervention in paths:
        with np.load(path, allow_pickle=False) as data:
            for column, field in zip(entries, FIELDS, strict=True):
                values = data[field]
                if field == "gate" and intervention is not None:
                    if len(values) < 2 or values[1] != -1:
                        raise ValueError(f"No unlabeled correction start in {path}")
                    values[1] = intervention
                column.append(values)
    return TensorDataset(*(torch.from_numpy(np.concatenate(column)) for column in entries))


def losses(output, labels, actions, mask):
    prediction, logits = output
    mask = mask.float()
    motion = F.smooth_l1_loss(prediction[..., :6], actions[..., :6], reduction="none").mean(dim=-1)
    grip = F.binary_cross_entropy_with_logits(prediction[..., 6], (actions[..., 6] > 0).float(), reduction="none")
    control = ((motion + .20 * grip) * mask).sum() / mask.sum().clamp_min(1)
    labels_included = (labels >= 0).float()
    classification = F.binary_cross_entropy_with_logits(logits, labels.clamp_min(0).float(), reduction="none")
    gate = (classification * labels_included).sum() / labels_included.sum().clamp_min(1)
    return control, gate


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    control, gate, samples = 0., 0., 0
    probs, labels = [], []
    for images, state, task, target, actions, mask in loader:
        result = model(images.to(device), state.to(device), task.to(device))
        a, g = losses(result, target.to(device), actions.to(device), mask.to(device))
        count = len(target)
        control += float(a) * count
        gate += float(g) * count
        samples += count
        probs.extend(result[1].sigmoid().cpu().tolist())
        labels.extend(target.tolist())
    probs, labels = np.asarray(probs), np.asarray(labels)
    negatives = probs[labels == 0]
    positives = probs[labels == 1]
    threshold = max(.5, float(np.quantile(negatives, .985, method="higher")))
    return dict(control_loss=control / samples, gate_loss=gate / samples,
                threshold=threshold, positive_hits=int((positives > threshold).sum()),
                positive_count=len(positives), negative_hits=int((negatives > threshold).sum()),
                negative_count=len(negatives))


def fit(args):
    paths, manifest, samples_id = read_training(args.data_dir.resolve(), args.native_dir.resolve(), args.smoke)
    if min(map(len, paths.values())) < 1:
        raise ValueError("Collect both training and held-out source recordings")
    train_set, held_set = (tensor_set(paths[name]) for name in ("train", "held"))
    labels = train_set.tensors[3]
    positive, negative = labels == 1, labels == 0
    npos, nneg = int(positive.sum()), int(negative.sum())
    if min(npos, nneg) < 1 or not held_set.tensors[3].eq(0).any() or not train_set.tensors[5].any():
        raise ValueError("Collection needs native failed controls with a successful correction, normal controls, and action labels")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cpu":
        torch.set_num_threads(min(6, torch.get_num_threads()))
    weights = torch.ones(len(train_set), dtype=torch.double)
    weights[positive] = min(64., max(1., .18 * len(train_set) / npos))
    weights[negative] = min(8., max(1., .30 * len(train_set) / nneg))
    sampler_rng = torch.Generator()
    sampler = WeightedRandomSampler(weights, len(train_set), replacement=True, generator=sampler_rng)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, sampler=sampler, pin_memory=device.type == "cuda")
    held_loader = DataLoader(held_set, batch_size=args.batch_size, pin_memory=device.type == "cuda")
    model = CorrectionNet().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    output = args.output_dir.resolve()
    identity = key(dict(data=manifest["identity"], arrays=samples_id, batch=args.batch_size, lr=args.lr,
                        seed=args.seed, code=[sha256_file(p) for p in
                        (Path(__file__), Path(__file__).with_name("model.py"))], smoke=args.smoke))
    with RunLock(output):
        best, first, history = float("inf"), 1, []
        path = output / "last.pt"
        if path.is_file():
            saved = torch.load(path, map_location=device, weights_only=False)
            if saved["identity"] != identity:
                raise ValueError("Model directory contains another data or training configuration; use a new --output_dir")
            model.load_state_dict(saved["weights"])
            optimizer.load_state_dict(saved["optimizer"])
            best, first, history = saved["best"], saved["epoch"] + 1, saved["history"]
        print(f"[train] {len(train_set)} train, {len(held_set)} held, native gates {npos}/{nneg} "
              f"(intervene/keep), device={device}, epoch={first}..{args.epochs}", flush=True)
        for epoch in range(first, args.epochs + 1):
            model.train()
            sampler_rng.manual_seed(args.seed + epoch)
            for images, state, task, target, actions, mask in train_loader:
                result = model(images.to(device, non_blocking=True), state.to(device, non_blocking=True),
                               task.to(device, non_blocking=True))
                a, g = losses(result, target.to(device), actions.to(device), mask.to(device))
                optimizer.zero_grad(set_to_none=True)
                (a + .32 * g).backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                optimizer.step()
            held = evaluate(model, held_loader, device)
            selection_loss = held["control_loss"] + .15 * held["gate_loss"]
            history.append(dict(epoch=epoch, **held))
            common = dict(identity=identity, data_identity=manifest["identity"], tasks=list(TASKS),
                          horizon=ACTION_STEPS, image_size=IMAGE_SIZE, base_checkpoint_sha256=manifest["checkpoint_sha256"],
                          weights={k: v.detach().cpu() for k, v in model.state_dict().items()},
                          validation=held, threshold=held["threshold"], epoch=epoch, smoke=args.smoke)
            if selection_loss < best:
                best = selection_loss
                save_torch(output / "best.pt", common)
            save_torch(path, dict(common, optimizer=optimizer.state_dict(), best=best, history=history))
            print(f"[epoch] {epoch:02d} held action={held['control_loss']:.4f} gate={held['gate_loss']:.4f} "
                  f"gate positives={held['positive_hits']}/{held['positive_count']} "
                  f"negatives={held['negative_hits']}/{held['negative_count']}", flush=True)
        if not history or not (output / "best.pt").is_file():
            raise RuntimeError("No model checkpoint was saved")
        save_json(output / "report.json", dict(identity=identity, data_identity=manifest["identity"],
                  epochs=len(history), train_samples=len(train_set), held_samples=len(held_set),
                  train_gate=dict(Counter(labels.tolist())), smoke=args.smoke, history=history))
        print(f"[model] {output / 'best.pt'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, default=DATA)
    parser.add_argument("--native_dir", type=Path, default=NATIVE)
    parser.add_argument("--output_dir", type=Path, default=MODEL)
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=427)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size) < 1 or args.lr <= 0:
        parser.error("Epochs, batch size and learning rate must be positive")
    fit(args)


if __name__ == "__main__":
    main()
