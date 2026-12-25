from collections import Counter
import hashlib
from pathlib import Path
import time

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from experiments.denoising_horizon.node_io import fingerprint, save_json, save_torch, sha256_file
from experiments.horizon_dataset.run_dataset import read
from experiments.horizon_dataset.selection import key
from experiments.multimodal_horizon.training_data import reset_recorded
from .features import feature_vector
from .policy import HORIZONS
from .runtime import runtime


def seeds(cfg, row, repeat):
    environment = int(key((cfg["seed"], "environment", row["frame"]))[:8], 16)
    policy = int(key((cfg["seed"], "whole_task", row["frame"], repeat))[:8], 16)
    return environment, policy


def branch_identity(experiment, row, repeat, horizon, frame_sha):
    return key((experiment["identity"], row["start_id"], repeat, horizon, frame_sha))


def branch_path(output, row, repeat, horizon):
    return output / "branches" / row["start_id"] / f"r{repeat:02d}_h{horizon}.json"


def checked_branch(path, experiment, row, repeat, horizon, frame_sha):
    result = read(path)
    cfg = experiment["config"]
    if (result["identity"] != branch_identity(experiment, row, repeat, horizon, frame_sha)
            or (result["start_id"], result["repeat"], result["horizon"], result["task"])
            != (row["start_id"], repeat, horizon, row["first_task"])
            or (result["environment_seed"], result["policy_seed"]) != seeds(cfg, row, repeat)
            or not isinstance(result["success"], bool)
            or not 0 < result["steps"] <= cfg["ep_len"]
            or (not result["success"] and result["steps"] != cfg["ep_len"])
            or result["predictions"] != (result["steps"] + horizon - 1) // horizon
            or result["chunk_horizons"] != {str(horizon): result["predictions"]}
            or result["prefix_steps"] != min(9, result["steps"])):
        raise ValueError(f"Invalid whole-task branch: {path}")
    return result


def run_branch(model, env, oracle, condition, cfg, row, repeat, horizon):
    env_seed, policy_seed = seeds(cfg, row, repeat)
    reset_recorded(env, {"frame": row["frame"]}, env_seed, Path(cfg["collection_dir"]))
    model.action_horizon = horizon
    model.reset(seed=policy_seed)
    obs, start_info = env.get_obs(), env.get_info()
    initial_sha = fingerprint(obs)
    condition.clear()
    prefix, full_trace, histogram = [], hashlib.sha256(), Counter()
    model_time = env_time = 0.0
    for step in range(cfg["ep_len"]):
        replanned = model.action_output_num == 0
        t0 = time.perf_counter()
        action = model.step(obs, row["first_task"])
        model_time += time.perf_counter() - t0
        if step == 0:
            if len(condition) != 1:
                raise RuntimeError("Missing initial multimodal features")
            vector = feature_vector(condition[0], obs["robot_obs"], row["first_task"], cfg["vocabulary"])
            plan_sha = fingerprint(model.action)
        if model.action_horizon != horizon or model.active_horizon != horizon:
            raise RuntimeError("Training branch changed its horizon inside the task")
        if replanned:
            histogram[str(model.active_horizon)] += 1
        t0 = time.perf_counter()
        obs, _, _, info = env.step(action)
        env_time += time.perf_counter() - t0
        full_trace.update(fingerprint((action, obs["robot_obs"], info)).encode())
        if step < 9:
            prefix.append(fingerprint((action, obs, info)))
        success = bool(oracle.get_task_info_for_set(start_info, info, {row["first_task"]}))
        if success:
            break
    return dict(start_id=row["start_id"], task=row["first_task"], repeat=repeat, horizon=horizon,
                environment_seed=env_seed, policy_seed=policy_seed, success=success,
                steps=step + 1, predictions=sum(histogram.values()), chunk_horizons=dict(histogram),
                initial_obs_sha256=initial_sha, feature_sha256=fingerprint(vector), first_plan_sha256=plan_sha,
                prefix_steps=len(prefix), prefix_sha256=fingerprint(prefix), trace_sha256=full_trace.hexdigest(),
                model_seconds=model_time, env_seconds=env_time), vector


def collect(output, experiment, progress):
    cfg, plan = experiment["config"], experiment["candidate_plan"]
    expected = len(plan) * cfg["repeats"] * 3
    summary = dict(identity=experiment["identity"], complete=False, expected_branches=expected,
                   completed_branches=0, starts=[])
    validation_path = output / "validation.json"
    validation = read(validation_path) if validation_path.exists() else dict(identity=experiment["identity"], starts=[])
    if validation["identity"] != experiment["identity"]:
        raise ValueError("Validation identity changed")
    with runtime(cfg, training=True) as (model, env, oracle, condition), threadpool_limits(limits=1):
        for index, row in enumerate(plan):
            frame_sha = sha256_file(Path(cfg["collection_dir"]) / f"episode_{row['frame']:07d}.npz")
            if frame_sha != row["frame_sha256"]:
                raise ValueError("Training frame changed after the experiment was prepared")
            feature_path = output / "starts" / f"{row['start_id']}.pt"
            saved_feature = torch.load(feature_path, map_location="cpu", weights_only=False) if feature_path.exists() else None
            if saved_feature is not None and (saved_feature["identity"] != experiment["identity"]
                                              or saved_feature["frame_sha256"] != frame_sha):
                raise ValueError("Changed task-start source")
            totals = {str(h): dict(successes=0, steps=0, predictions=0) for h in HORIZONS}
            for repeat in range(cfg["repeats"]):
                paired = []
                for horizon in HORIZONS:
                    path = branch_path(output, row, repeat, horizon)
                    if not path.exists():
                        value, vector = run_branch(model, env, oracle, condition, cfg, row, repeat, horizon)
                        value["identity"] = branch_identity(experiment, row, repeat, horizon, frame_sha)
                        if saved_feature is None:
                            saved_feature = dict(identity=experiment["identity"], frame_sha256=frame_sha,
                                vector=vector, feature_sha256=fingerprint(vector), initial_obs_sha256=value["initial_obs_sha256"])
                            save_torch(feature_path, saved_feature)
                        if (value["feature_sha256"] != saved_feature["feature_sha256"]
                                or value["initial_obs_sha256"] != saved_feature["initial_obs_sha256"]):
                            raise RuntimeError("Task-start observations/features differ between paired branches or repeats")
                        save_json(path, value)
                    value = checked_branch(path, experiment, row, repeat, horizon, frame_sha)
                    if saved_feature is None or value["feature_sha256"] != fingerprint(saved_feature["vector"]):
                        raise ValueError("Branch feature does not match its start")
                    paired.append(value)
                    for field in ("steps", "predictions"):
                        totals[str(horizon)][field] += value[field]
                    totals[str(horizon)]["successes"] += int(value["success"])
                    summary["completed_branches"] += 1
                    progress("collection", done=summary["completed_branches"], total=expected)
                    print(f"[task branch {summary['completed_branches']}/{expected}] {row['start_id']} "
                          f"r={repeat} h={horizon} success={value['success']} steps={value['steps']}", flush=True)
                for field in ("initial_obs_sha256", "feature_sha256", "first_plan_sha256", "prefix_steps", "prefix_sha256"):
                    if len({v[field] for v in paired}) != 1:
                        raise RuntimeError(f"Candidates are not paired at their start: {field}")
                if repeat == 0 and index < cfg["pilot_starts"] and row["start_id"] not in validation["starts"]:
                    for horizon in (15, 9, 12):
                        replay, _ = run_branch(model, env, oracle, condition, cfg, row, repeat, horizon)
                        reference = paired[HORIZONS.index(horizon)]
                        if any(replay[k] != reference[k] for k in replay if not k.endswith("seconds")):
                            raise RuntimeError("Whole-task replay changed after horizon order was reversed")
                    validation["starts"].append(row["start_id"])
                    save_json(validation_path, validation)
            summary["starts"].append(dict(row, task=row["first_task"], frame_sha256=frame_sha,
                feature_file_sha256=sha256_file(feature_path), by_horizon=totals))
            save_json(output / "summary.json", summary)
    if len(validation["starts"]) != cfg["pilot_starts"]:
        raise RuntimeError("Missing reordered replay checks")
    summary["complete"] = summary["completed_branches"] == expected
    validation["passed"] = True
    save_json(validation_path, validation)
    save_json(output / "summary.json", summary)
    save_json(output / "coverage.json", dict(starts=len(plan),
        tasks=dict(Counter(r["first_task"] for r in plan)),
        splits={s: dict(starts=sum(r["split"] == s for r in plan),
                        recordings=len({r["recording"] for r in plan if r["split"] == s}))
                for s in ("train", "validation")}))
    return summary
