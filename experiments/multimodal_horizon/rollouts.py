# 用途：从训练示范起点采集/换序重放；固定与学习策略在完整基准缓存上配对闭环评测。
from collections import Counter
from contextlib import contextmanager
from functools import partial
from pathlib import Path
import gc
import logging

import hydra
import joblib
from omegaconf import OmegaConf
from threadpoolctl import threadpool_limits
import torch

from evaluation_runtime import CAMERA_OBS_SPACE, configure_determinism, evaluate_sequence, make_env
from experiments.denoising_horizon.node_agent import NodeAgent
from experiments.denoising_horizon.node_io import save_json, sha256_file
from experiments.horizon_dataset.collector import DatasetCollector
from experiments.horizon_dataset.reporting import export_sources, summarize_dataset
from experiments.horizon_dataset.run_dataset import ROOT, read, repeat_manifest
from experiments.horizon_dataset.selection import key
from experiments.horizon_repeats.engine import RepeatExperiment
from SwinModel.inference.transformer_agent import GPTAgent
from .selector import choices, feature_vector, HORIZONS
from .training_data import reset_recorded


@contextmanager
def runtime(cfg, collecting, with_env=True):
    configure_determinism(cfg["seed"])
    if not torch.cuda.is_available():
        raise RuntimeError("Activate the Robot CUDA environment")
    logging.getLogger("fvcore.nn.jit_analysis").setLevel(logging.ERROR)
    checkpoint = torch.load(cfg["ckpt_path"], map_location="cpu", weights_only=False, mmap=True)
    minimal = {k: checkpoint[k] for k in ("model_state_dict", "fusion_mode", "policy_config",
                                          "execution_horizon_config") if k in checkpoint}
    if collecting:
        model = NodeAgent(minimal, speed_factor=cfg["speed_factor"])
    else:
        model = GPTAgent(minimal, speed_factor=cfg["speed_factor"], action_horizon=12, horizon_options={"mode": "fixed"})
    model.checkpoint = None
    del minimal, checkpoint
    gc.collect()
    conf = ROOT / "calvin_models/conf"
    model.precompute_text_features(list(OmegaConf.load(conf / "annotations/new_playtable_validation.yaml").keys()))
    oracle = hydra.utils.instantiate(OmegaConf.load(conf / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
    if not with_env:
        env = None
    elif collecting:
        from calvin_env.envs.play_table_env import get_env
        env = get_env(Path(cfg["collection_dir"]), obs_space=CAMERA_OBS_SPACE, show_gui=False)
    else:
        env = make_env(cfg["dataset_path"], show_gui=False)
    try:
        yield model, env, oracle
    finally:
        if env is not None:
            env.close()
            env.ownsPhysicsClient = False


def collect(output, experiment, sequences, progress):
    cfg = experiment["config"]
    source_dir = output / "source"
    path = source_dir / "manifest.json"
    identity = key((experiment["identity"], "collection"))
    if path.is_file():
        source = read(path)
        if source["identity"] != identity:
            raise ValueError("Collection identity mismatch")
    else:
        source = dict(identity=identity, config=cfg, nodes=[], completed_sequences=[],
                      candidate_plan=experiment["candidate_plan"], exclusions=experiment["exclusions"])
        save_json(path, source)
    for row in source["nodes"]:
        if sha256_file(source_dir / "nodes" / row["node_id"] / "node.pt") != row["node_sha256"]:
            raise ValueError(f"Saved node changed: {row['node_id']}")
    with runtime(cfg, collecting=True) as (model, env, oracle):
        resetter = partial(reset_recorded, directory=Path(cfg["collection_dir"]))
        collector = DatasetCollector(model, env, oracle, sequences, source_dir, source, resetter=resetter,
                                     progress=lambda current: progress("collection", nodes=len(current["nodes"])))
        collector.collect(cfg["pilot_nodes"])
        collector.validate(cfg["pilot_nodes"])
        collector.collect(cfg["num_nodes"])
        export_sources(output, source)
        metadata = repeat_manifest(experiment, source, source_dir)
        path = output / "repeats/manifest.json"
        if path.is_file():
            saved = read(path)
            if any(metadata[k] != saved[k] for k in ("identity", "config", "nodes")):
                raise ValueError("Branch manifest does not match source")
            metadata = saved
        else:
            save_json(path, metadata)
        branches = RepeatExperiment(model, env, oracle, source_dir, source, output / "repeats", metadata, resetter=resetter)
        branches.validate(cfg["pilot_nodes"])
        branches.run_repeats(lambda done, total: progress("branches", done=done, total=total))
        result = summarize_dataset(output, source, metadata)
        if not result["complete"] or result["completed_branches"] != cfg["num_nodes"] * cfg["repeats"] * 3:
            raise RuntimeError("Incomplete paired branches")


class ChunkPolicy:
    """Per-sequence decisions and counts; model state is isolated by the parallel worker slots."""
    def __init__(self, model, selector, condition, mode):
        self.model, self.selector, self.condition, self.mode = model, selector, condition, mode
        self.histogram = Counter()

    def step(self, obs, task):
        start = self.model.action_output_num == 0
        action = self.model.step(obs, task)
        if start:
            if self.mode == "state_action" and self.selector["margin"] is not None:
                x = feature_vector(self.condition[0], self.model.action[1:16])
                idx = choices(self.selector["model"].predict(x[None]), self.selector["margin"])[0]
                # The shared first action already advanced the cursor to 1.
                self.model.active_horizon = int(HORIZONS[idx])
            self.histogram[str(self.model.active_horizon)] += 1
        return action


def closed_loop(output, experiment, sequences, progress, num_workers=1):
    cfg = experiment["config"]
    selector = joblib.load(output / "selector.joblib")
    model_sha = sha256_file(output / "selector.joblib")
    indices = experiment["closed_indices"]
    if not cfg["smoke"] and (len(sequences) != 1000 or indices != list(range(1000))):
        raise ValueError("Formal evaluation requires every original benchmark index 0..999")
    if num_workers < 1:
        raise ValueError("num_workers must be positive")
    jobs = [(index, mode) for index in indices for mode in ("fixed12", "state_action")]
    results, pending = {}, []
    for index, mode in jobs:
        path = output / "closed" / f"{index:04d}_{mode}.json"
        if path.exists():
            row = read(path)
            if (row["identity"] != key((experiment["identity"], model_sha, index, mode))
                    or row["index"] != index or row["mode"] != mode):
                raise ValueError(f"Closed-loop cache mismatch: {path}")
            results[index, mode] = row
        else:
            pending.append((index, mode))
    print(f"[resume] {len(results)}/{len(jobs)} completed; {len(pending)} pending; workers={num_workers}", flush=True)

    def completed(index, mode, score, histogram, times):
        row = dict(identity=key((experiment["identity"], model_sha, index, mode)), index=index,
                   scene=key(sequences[index][0]), mode=mode, completed=score,
                   predictions=sum(histogram.values()), horizons=dict(histogram), times=times,
                   num_workers=num_workers)
        save_json(output / "closed" / f"{index:04d}_{mode}.json", row)
        results[index, mode] = row
        progress("closed_loop", done=len(results), total=len(jobs), num_workers=num_workers)
        print(f"[closed {len(results)}/{len(jobs)}] {index} {mode} completed={score}", flush=True)

    if pending:
        with runtime(cfg, collecting=False, with_env=num_workers == 1) as (model, env, oracle), threadpool_limits(limits=1):
            execute_pending(model, env, oracle, cfg, selector, sequences, pending, num_workers, completed)
    cases = [results[job] for job in jobs]
    report = dict(scope="smoke_only" if cfg["smoke"] else "full_1000",
                  experiment_identity=experiment["identity"], selector_sha256=model_sha,
                  sequences_sha256=cfg["sequences_sha256"], training_source=cfg["collection_dir"])
    for mode in ("fixed12", "state_action"):
        rows = [r for r in cases if r["mode"] == mode]
        if [r["index"] for r in rows] != indices:
            raise ValueError(f"Incomplete evaluation for {mode}")
        histogram = Counter()
        for row in rows:
            histogram.update(row["horizons"])
        report[mode] = dict(sequences=len(rows), scenes=len({r["scene"] for r in rows}),
                            avg_len=sum(r["completed"] for r in rows) / len(rows),
                            sr5=sum(r["completed"] == 5 for r in rows) / len(rows),
                            predictions=sum(histogram.values()), chosen=dict(histogram),
                            env_steps=sum(r["times"]["steps"] for r in rows))
    report["paired"] = dict(better=sum(b["completed"] > a["completed"] for a,b in zip(cases[::2], cases[1::2])),
                            worse=sum(b["completed"] < a["completed"] for a,b in zip(cases[::2], cases[1::2])))
    save_json(output / "closed_loop.json", report)
    return report


def execute_pending(model, env, oracle, cfg, selector, sequences, pending, num_workers, completed):
    condition = []
    def capture(module, args, out):
        condition[:] = [out.detach()]
    handle = model.actor["modality_fusioner"].register_forward_hook(capture)
    try:
        if num_workers > 1:
            from .parallel import evaluate_parallel
            evaluate_parallel(model, cfg, selector, condition, sequences, pending, num_workers, completed)
        else:
            for index, mode in pending:
                policy = ChunkPolicy(model, selector, condition, mode)
                initial, tasks = sequences[index]
                times = dict(model=0.0, env=0.0, steps=0)
                model.reset(seed=index)
                score, _ = evaluate_sequence(env, policy.step, oracle, initial, tasks, {}, index, times,
                                             cfg["closed_ep_len"], reset_fn=model.reset, protocol=cfg["protocol"])
                completed(index, mode, score, policy.histogram, times)
    finally:
        handle.remove()
