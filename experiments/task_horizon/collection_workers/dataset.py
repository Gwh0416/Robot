"""Keep the original branch identities and file format across worker counts."""
from collections import Counter
from pathlib import Path

import torch

from experiments.denoising_horizon.node_io import fingerprint, save_json, save_torch, sha256_file
from experiments.horizon_dataset.run_dataset import read
from experiments.task_horizon.collection import branch_identity, branch_path, checked_branch, run_branch
from experiments.task_horizon.policy import HORIZONS


class Dataset:
    def __init__(self, output, experiment):
        self.output, self.experiment = Path(output), experiment
        self.cfg, self.plan = experiment["config"], experiment["candidate_plan"]
        self.expected = len(self.plan) * self.cfg["repeats"] * 3
        self.values, self.features = {}, {}
        self.complete_starts = set()
        for row in self.plan:
            frame = Path(self.cfg["collection_dir"]) / f"episode_{row['frame']:07d}.npz"
            if sha256_file(frame) != row["frame_sha256"]:
                raise ValueError(f"Source frame changed: {frame}")
            path = self.feature_path(row)
            if path.exists():
                feature = torch.load(path, map_location="cpu", weights_only=False)
                if (feature["identity"] != experiment["identity"] or feature["frame_sha256"] != row["frame_sha256"]
                        or feature["feature_sha256"] != fingerprint(feature["vector"])):
                    raise ValueError("Changed task-start feature file")
                self.features[row["start_id"]] = feature
            for repeat in range(self.cfg["repeats"]):
                for horizon in HORIZONS:
                    path = branch_path(self.output, row, repeat, horizon)
                    if path.exists():
                        value = checked_branch(path, experiment, row, repeat, horizon, row["frame_sha256"])
                        self.check_feature(row, value)
                        self.values[row["start_id"], repeat, horizon] = value
                self.check_pair(row, repeat)
            if self.start_complete(row):
                self.complete_starts.add(row["start_id"])

    def feature_path(self, row):
        return self.output / "starts" / f"{row['start_id']}.pt"

    def check_feature(self, row, value):
        feature = self.features.get(row["start_id"])
        if feature is None or any(value[k] != feature[k] for k in ("feature_sha256", "initial_obs_sha256")):
            raise ValueError("Branch features/initial observation differ from the committed start")

    def check_pair(self, row, repeat):
        paired = [self.values[row["start_id"], repeat, h] for h in HORIZONS
                  if (row["start_id"], repeat, h) in self.values]
        for field in ("initial_obs_sha256", "feature_sha256", "first_plan_sha256", "prefix_steps", "prefix_sha256"):
            if len({value[field] for value in paired}) > 1:
                raise ValueError(f"Candidates are not paired: {row['start_id']} repeat={repeat} {field}")

    def start_complete(self, row):
        return all((row["start_id"], r, h) in self.values for r in range(self.cfg["repeats"]) for h in HORIZONS)

    def pending(self):
        return [(row, r, h) for row in self.plan for r in range(self.cfg["repeats"]) for h in HORIZONS
                if (row["start_id"], r, h) not in self.values]

    def add(self, row, repeat, horizon, value, vector):
        if (row["start_id"], repeat, horizon) in self.values:
            raise ValueError("Refusing to overwrite a completed training branch")
        value = dict(value, identity=branch_identity(self.experiment, row, repeat, horizon, row["frame_sha256"]))
        if fingerprint(vector) != value["feature_sha256"]:
            raise ValueError("Returned vector differs from branch features")
        if row["start_id"] not in self.features:
            feature = dict(identity=self.experiment["identity"], frame_sha256=row["frame_sha256"], vector=vector,
                           feature_sha256=fingerprint(vector), initial_obs_sha256=value["initial_obs_sha256"])
            save_torch(self.feature_path(row), feature)
            self.features[row["start_id"]] = feature
        self.check_feature(row, value)
        path = branch_path(self.output, row, repeat, horizon)
        save_json(path, value)
        checked_branch(path, self.experiment, row, repeat, horizon, row["frame_sha256"])
        self.values[row["start_id"], repeat, horizon] = value
        self.check_pair(row, repeat)
        if self.start_complete(row):
            self.complete_starts.add(row["start_id"])
            self.save_summary()

    def save_summary(self):
        starts = []
        for row in self.plan:
            if row["start_id"] not in self.complete_starts:
                continue
            totals = {}
            for h in HORIZONS:
                values = [self.values[row["start_id"], r, h] for r in range(self.cfg["repeats"])]
                totals[str(h)] = dict(successes=sum(v["success"] for v in values),
                                     steps=sum(v["steps"] for v in values), predictions=sum(v["predictions"] for v in values))
            starts.append(dict(row, task=row["first_task"], feature_file_sha256=sha256_file(self.feature_path(row)),
                               by_horizon=totals))
        summary = dict(identity=self.experiment["identity"], complete=len(self.values) == self.expected,
                       expected_branches=self.expected, completed_branches=len(self.values), starts=starts)
        save_json(self.output / "summary.json", summary)
        return summary

    def validate_pilots(self, model, env, oracle, condition):
        path = self.output / "validation.json"
        report = read(path) if path.exists() else dict(identity=self.experiment["identity"], starts=[])
        if report["identity"] != self.experiment["identity"]:
            raise ValueError("Pilot identity differs")
        for row in self.plan[:self.cfg["pilot_starts"]]:
            if row["start_id"] in report["starts"]:
                continue
            for h in HORIZONS:
                if (row["start_id"], 0, h) not in self.values:
                    value, vector = run_branch(model, env, oracle, condition, self.cfg, row, 0, h)
                    self.add(row, 0, h, value, vector)
            for h in (15, 9, 12):
                value, _ = run_branch(model, env, oracle, condition, self.cfg, row, 0, h)
                reference = self.values[row["start_id"], 0, h]
                if any(value[k] != reference[k] for k in value if not k.endswith("seconds")):
                    raise RuntimeError("Original serial pilot failed exact reversed-order replay")
            report["starts"].append(row["start_id"])
            save_json(path, report)

    def finalize(self):
        summary = self.save_summary()
        if not summary["complete"] or len(summary["starts"]) != len(self.plan):
            raise ValueError("Collection is incomplete")
        path = self.output / "validation.json"
        report = read(path)
        expected = {r["start_id"] for r in self.plan[:self.cfg["pilot_starts"]]}
        if report["identity"] != self.experiment["identity"] or not expected.issubset(report["starts"]):
            raise ValueError("Missing original serial pilot checks")
        report["passed"] = True
        save_json(path, report)
        save_json(self.output / "coverage.json", dict(starts=len(self.plan),
            tasks=dict(Counter(r["first_task"] for r in self.plan)),
            splits={s: dict(starts=sum(r["split"] == s for r in self.plan),
                            recordings=len({r["recording"] for r in self.plan if r["split"] == s}))
                    for s in ("train", "validation")}))
        return summary


def collect(output, experiment, progress, num_workers):
    from threadpoolctl import threadpool_limits
    from experiments.task_horizon.runtime import runtime
    from .engine import execute

    store = Dataset(output, experiment)
    cfg = experiment["config"]
    validation_path = output / "validation.json"
    validated = set(read(validation_path).get("starts", [])) if validation_path.exists() else set()
    needs_pilots = any(r["start_id"] not in validated for r in store.plan[:cfg["pilot_starts"]])
    print(f"[resume] {len(store.values)}/{store.expected} branches; collection workers={num_workers}", flush=True)
    store.save_summary()
    progress("collection", done=len(store.values), total=store.expected, num_workers=num_workers)
    if store.pending() or needs_pilots:
        with runtime(cfg, training=True, with_env=needs_pilots) as (model, env, oracle, condition), threadpool_limits(limits=1):
            store.validate_pilots(model, env, oracle, condition)
            def completed(row, repeat, h, value, vector):
                store.add(row, repeat, h, value, vector)
                progress("collection", done=len(store.values), total=store.expected, num_workers=num_workers)
                print(f"[parallel {len(store.values)}/{store.expected}] {row['start_id']} r={repeat} h={h} "
                      f"success={value['success']} steps={value['steps']}", flush=True)
            execute(model, condition, cfg, store.pending(), num_workers, completed)
    return store.finalize()
