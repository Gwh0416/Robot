# 用途：固定12采集节点，重放动作前缀校验，同一动作块分叉9/12/15后恢复固定12，并生成结果。
import copy
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluation_runtime import reset_environment
from .node_agent import snapshot_policy, restore_policy
from .node_io import capture_rng, restore_rng, fingerprint, save_json, save_torch, sha256_file


def new_trace():
    return dict(trace=[], replans=0, model_seconds=0.0, env_seconds=0.0)


def append_trace(trace, action, obs, info):
    trace["trace"].append(dict(action=np.asarray(action).tolist(),
                               obs_sha256=fingerprint(obs), info_sha256=fingerprint(info)))


def finish_trace(trace, success):
    return dict(success=bool(success), env_steps=len(trace["trace"]),
                replans_after_shared_chunk=trace["replans"], trace_sha256=fingerprint(trace["trace"]),
                final_obs_sha256=trace["trace"][-1]["obs_sha256"],
                trace=trace["trace"], model_seconds=trace["model_seconds"], env_seconds=trace["env_seconds"])


def assert_same_run(first, second, description):
    for key in ("success", "env_steps", "replans_after_shared_chunk", "trace_sha256", "final_obs_sha256"):
        if first[key] != second[key]:
            raise RuntimeError(f"{description}: {key} differs ({first[key]!r} vs {second[key]!r})")


class NodeExperiment:
    def __init__(self, model, env, oracle, sequences, directory, manifest, resetter=reset_environment):
        self.model, self.env, self.oracle = model, env, oracle
        self.sequences, self.directory, self.manifest = sequences, Path(directory), manifest
        self.cfg = manifest["config"]
        self.resetter = resetter

    def persist(self):
        save_json(self.directory / "manifest.json", self.manifest)

    def folder(self, row):
        return self.directory / "nodes" / row["node_id"]

    def load(self, row):
        path = self.folder(row) / "node.pt"
        if sha256_file(path) != row["node_sha256"]:
            raise RuntimeError(f"Node file changed: {path}")
        return torch.load(path, map_location="cpu", weights_only=False)

    def collect(self, limit):
        rows = self.manifest["nodes"]
        phases = self.cfg["phase_steps"]
        quotas = {step: self.cfg["num_nodes"] // len(phases) + int(i < self.cfg["num_nodes"] % len(phases))
                  for i, step in enumerate(phases)}
        counts = {step: sum(row["task_step"] == step for row in rows) for step in phases}
        lookup = {(row["sequence_index"], row["task_index"], row["task_step"]): row for row in rows}
        def missing_reference(row):
            return not (self.folder(row) / "reference.json").is_file()
        if len(rows) >= limit and not any(missing_reference(row) for row in rows):
            return
        for index, (initial, tasks) in enumerate(self.sequences[:self.cfg["max_sequences"]]):
            own = [row for row in rows if row["sequence_index"] == index]
            if len(own) >= self.cfg["nodes_per_sequence"] and not any(missing_reference(row) for row in own):
                continue
            seq_seed = (self.cfg["seed"] + index) % (2 ** 32)
            self.model.reset(seed=seq_seed)
            self.resetter(self.env, initial, seq_seed)
            events = []
            for task_index, task in enumerate(tasks):
                obs = self.env.get_obs(); events.append(dict(kind="obs"))
                self.model.reset()
                start_info = self.env.get_info(); events.append(dict(kind="info"))
                info = start_info
                pending = {}
                success = False
                for elapsed in range(self.cfg["ep_len"]):
                    replanned = self.model.action_output_num == 0
                    t0 = time.perf_counter()
                    action = self.model.step(obs, task)
                    model_seconds = time.perf_counter() - t0
                    for tracker in pending.values():
                        tracker["replans"] += int(replanned)
                        tracker["model_seconds"] += model_seconds
                    key = (index, task_index, elapsed)
                    existing = lookup.get(key)
                    eligible = (replanned and elapsed in quotas and counts[elapsed] < quotas[elapsed]
                                and len(rows) < limit and len(own) < self.cfg["nodes_per_sequence"]
                                and self.cfg["ep_len"] - elapsed >= self.cfg["min_remaining"])
                    if existing is not None and missing_reference(existing):
                        saved = self.load(existing)
                        if saved["anchor_obs_sha256"] != fingerprint(obs) or saved["plan_sha256"] != fingerprint(self.model.action):
                            raise RuntimeError("Collection resume did not reproduce the saved node")
                        pending[existing["node_id"]] = new_trace()
                    elif eligible:
                        node_id = f"node_{len(rows):04d}"
                        node = dict(node_id=node_id, sequence_index=index, sequence_seed=seq_seed,
                                    task_index=task_index, task=task, elapsed=elapsed,
                                    remaining=self.cfg["ep_len"] - elapsed, initial_state=initial,
                                    prefix_events=copy.deepcopy(events), task_start_info=copy.deepcopy(start_info),
                                    anchor_obs_sha256=fingerprint(obs), anchor_info_sha256=fingerprint(info),
                                    anchor_obs=copy.deepcopy(obs), first_action=np.asarray(action).copy(),
                                    policy=snapshot_policy(self.model), rng=capture_rng(self.env),
                                    features=copy.deepcopy(self.model.last_features),
                                    plan_sha256=fingerprint(self.model.action))
                        row = dict(node_id=node_id, sequence_index=index, task_index=task_index,
                                   task=task, task_step=elapsed, remaining=node["remaining"])
                        path = self.folder(row) / "node.pt"
                        save_torch(path, node)
                        row["node_sha256"] = sha256_file(path)
                        save_json(self.folder(row) / "features.json",
                                  dict(task=task, task_step=elapsed,
                                       timesteps=node["features"]["timesteps"],
                                       per_action=node["features"]["per_action"]))
                        rows.append(row); own.append(row); lookup[key] = row
                        counts[elapsed] += 1
                        pending[node_id] = new_trace()
                        self.persist()
                        print(f"[collect] {len(rows)}/{self.cfg['num_nodes']} {node_id} seq={index} task={task} step={elapsed}", flush=True)
                    t0 = time.perf_counter()
                    obs, _, _, info = self.env.step(action)
                    env_seconds = time.perf_counter() - t0
                    events.append(dict(kind="step", action=np.asarray(action).copy()))
                    for tracker in pending.values():
                        tracker["env_seconds"] += env_seconds
                        append_trace(tracker, action, obs, info)
                    success = bool(self.oracle.get_task_info_for_set(start_info, info, {task}))
                    if success:
                        break
                for row in own:
                    if row["node_id"] in pending:
                        save_json(self.folder(row) / "reference.json", finish_trace(pending[row["node_id"]], success))
                if len(rows) >= limit and not any(missing_reference(row) for row in rows):
                    self.persist()
                    return
                if not success or len(own) >= self.cfg["nodes_per_sequence"]:
                    break
        raise RuntimeError(f"Only collected {len(rows)}/{limit} nodes; see manifest. Increase --max_sequences using a NEW output directory.")

    def replay(self, node):
        started = time.perf_counter()
        obs = self.resetter(self.env, node["initial_state"], node["sequence_seed"])
        info = None
        for event in node["prefix_events"]:
            if event["kind"] == "obs":
                obs = self.env.get_obs()
            elif event["kind"] == "info":
                info = self.env.get_info()
            else:
                obs, _, _, info = self.env.step(np.asarray(event["action"]).copy())
        if fingerprint(obs) != node["anchor_obs_sha256"] or fingerprint(info) != node["anchor_info_sha256"]:
            raise RuntimeError(f"{node['node_id']}: environment replay failed anchor observation/info fingerprint")
        current = capture_rng(self.env)
        for field in ("python", "numpy", "env_state"):
            if fingerprint(current[field]) != fingerprint(node["rng"][field]):
                raise RuntimeError(f"{node['node_id']}: replay RNG mismatch: {field}")
        restore_policy(self.model, node["policy"])
        restore_rng(self.env, node["rng"])
        if fingerprint(self.model.action) != node["plan_sha256"] or self.model.action_output_num != 1:
            raise RuntimeError("Restored policy must contain the shared chunk, just before its first env action")
        return obs, time.perf_counter() - started

    def branch(self, row, horizon, filename=None):
        node = self.load(row)
        obs, replay_seconds = self.replay(node)
        self.model.active_horizon = horizon
        self.model.action_horizon = 12
        tracker = new_trace()
        success = False
        for elapsed in range(node["remaining"]):
            if elapsed == 0:
                action = node["first_action"].copy()
            else:
                replanned = self.model.action_output_num == 0
                t0 = time.perf_counter()
                action = self.model.step(obs, node["task"])
                tracker["model_seconds"] += time.perf_counter() - t0
                tracker["replans"] += int(replanned)
            t0 = time.perf_counter()
            obs, _, _, info = self.env.step(action)
            tracker["env_seconds"] += time.perf_counter() - t0
            append_trace(tracker, action, obs, info)
            success = bool(self.oracle.get_task_info_for_set(node["task_start_info"], info, {node["task"]}))
            if success:
                break
        result = dict(finish_trace(tracker, success), node_id=row["node_id"], horizon=horizon,
                      subsequent_horizon=12, replay_seconds=replay_seconds,
                      anchor_verified=True, node_sha256=row["node_sha256"])
        if filename:
            save_json(self.folder(row) / filename, result)
        return result

    def validate(self, pilot_nodes):
        path = self.directory / "validation.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("passed") and saved.get("identity") == self.manifest["identity"]:
                return
        report = dict(passed=False, identity=self.manifest["identity"], nodes=[])
        try:
            for row in self.manifest["nodes"][:pilot_nodes]:
                reference = json.loads((self.folder(row) / "reference.json").read_text(encoding="utf-8"))
                first = {}
                for h in (12, 9, 15):
                    first[h] = self.branch(row, h, f"validation_first_h{h}.json")
                assert_same_run(first[12], reference, "h12 versus collected fixed12 reference")
                for h in (15, 9, 12):
                    repeated = self.branch(row, h, f"validation_repeat_h{h}.json")
                    assert_same_run(first[h], repeated, f"{row['node_id']} repeated/reordered h{h}")
                for h, result in first.items():
                    save_json(self.folder(row) / f"branch_h{h}.json", result)
                report["nodes"].append(dict(node_id=row["node_id"], passed=True))
                save_json(path, report)
                print(f"[validation] {row['node_id']} reference and reordered branches PASS", flush=True)
            report["passed"] = True
            save_json(path, report)
        except Exception as exc:
            report["error"] = str(exc)
            save_json(path, report)
            raise

    def run_branches(self):
        for row in self.manifest["nodes"]:
            for h in (9, 12, 15):
                path = self.folder(row) / f"branch_h{h}.json"
                if path.is_file():
                    value = json.loads(path.read_text(encoding="utf-8"))
                    if value.get("node_sha256") != row["node_sha256"] or value.get("horizon") != h:
                        raise RuntimeError(f"Branch cache does not match node: {path}")
                    continue
                result = self.branch(row, h, path.name)
                print(f"[branch] {row['node_id']} h={h} success={result['success']} steps={result['env_steps']} replans={result['replans_after_shared_chunk']}", flush=True)


def summarize(directory, manifest):
    directory = Path(directory)
    by_horizon = {h: dict(successes=0, env_steps=0, replans=0, model_seconds=0.0, env_seconds=0.0) for h in (9, 12, 15)}
    rows = []
    for node in manifest["nodes"]:
        branches = {}
        for h in (9, 12, 15):
            path = directory / "nodes" / node["node_id"] / f"branch_h{h}.json"
            if not path.is_file():
                continue
            value = json.loads(path.read_text(encoding="utf-8"))
            branches[str(h)] = {k: value[k] for k in ("success", "env_steps", "replans_after_shared_chunk", "model_seconds", "env_seconds")}
        if len(branches) != 3:
            continue
        # Keep a Pareto set, rather than inventing a unique winner from a time/compute trade-off.
        best_success = max(b["success"] for b in branches.values())
        eligible = {h: b for h, b in branches.items() if b["success"]} if best_success else {}
        pareto = []
        for h, b in eligible.items():
            dominates = any((v["env_steps"] <= b["env_steps"] and v["replans_after_shared_chunk"] <= b["replans_after_shared_chunk"])
                            and (v["env_steps"] < b["env_steps"] or v["replans_after_shared_chunk"] < b["replans_after_shared_chunk"])
                            for other, v in eligible.items() if other != h)
            if not dominates:
                pareto.append(int(h))
        rows.append(dict(node_id=node["node_id"], task=node["task"], task_step=node["task_step"],
                         branches=branches, pareto_candidates=pareto,
                         any_success=best_success, label_informative=bool(best_success and len(pareto) < 3)))
        for h in (9, 12, 15):
            b, total = branches[str(h)], by_horizon[h]
            total["successes"] += int(b["success"])
            total["env_steps"] += b["env_steps"]
            total["replans"] += b["replans_after_shared_chunk"]
            total["model_seconds"] += b["model_seconds"]
            total["env_seconds"] += b["env_seconds"]
    result = dict(identity=manifest["identity"], completed_nodes=len(rows), target_nodes=manifest["config"]["num_nodes"],
                  complete=len(rows) == manifest["config"]["num_nodes"],
                  informative_nodes=sum(row["label_informative"] for row in rows),
                  all_branches_fail_nodes=sum(not row["any_success"] for row in rows),
                  by_horizon=by_horizon, nodes=rows,
                  label_scope="One current chunk with h=9/12/15; all later chunks fixed12. Development pilot, not benchmark scores or a trained selector.")
    save_json(directory / "summary.json", result)
    return result
