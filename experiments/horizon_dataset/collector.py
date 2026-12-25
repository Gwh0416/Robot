# 用途：独立扩展节点采集器，保留全局来源编号，每场景每阶段最多一节点，并可靠恢复中断采集。
import copy
import time

import numpy as np

from experiments.denoising_horizon.node_agent import snapshot_policy
from experiments.denoising_horizon.node_engine import NodeExperiment, new_trace, append_trace, finish_trace
from experiments.denoising_horizon.node_io import capture_rng, fingerprint, save_json, save_torch, sha256_file
from .selection import key


class DatasetCollector(NodeExperiment):
    def __init__(self, *args, progress=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.progress = progress

    def persist(self):
        super().persist()
        if self.progress:
            self.progress(self.manifest)

    def collect(self, limit):
        # Independent implementation: original 30-node collector and its source hashes stay intact.
        rows = self.manifest["nodes"]
        phases = self.cfg["phase_steps"]
        quotas = {phase: self.cfg["num_nodes"] // len(phases) + int(i < self.cfg["num_nodes"] % len(phases))
                  for i, phase in enumerate(phases)}
        counts = {phase: sum(r["task_step"] == phase for r in rows) for phase in phases}
        lookup = {(r["sequence_index"], r["task_index"], r["task_step"]): r for r in rows}
        completed = set(self.manifest.setdefault("completed_sequences", []))
        def missing_reference(row):
            return not (self.folder(row) / "reference.json").is_file()
        if len(rows) >= limit and not any(missing_reference(r) for r in rows):
            return
        for candidate in self.manifest["candidate_plan"]:
            index = candidate["sequence_index"]
            own = [r for r in rows if r["sequence_index"] == index]
            missing = any(missing_reference(r) for r in own)
            if (index in completed or len(own) >= self.cfg["nodes_per_sequence"]) and not missing:
                continue
            initial, tasks = self.sequences[index]
            if key(initial) != candidate["initial_key"] or key(self.sequences[index]) != candidate["sequence_key"]:
                raise RuntimeError("Source cache no longer matches the committed candidate plan")
            seed = (self.cfg["seed"] + index) % (2 ** 32)
            self.model.reset(seed=seed)
            self.resetter(self.env, initial, seed)
            events = []
            for task_index, task in enumerate(tasks):
                obs = self.env.get_obs(); events.append(dict(kind="obs"))
                self.model.reset()
                start_info = self.env.get_info(); events.append(dict(kind="info"))
                info, pending, success = start_info, {}, False
                for elapsed in range(self.cfg["ep_len"]):
                    replanned = self.model.action_output_num == 0
                    t0 = time.perf_counter()
                    action = self.model.step(obs, task)
                    model_seconds = time.perf_counter() - t0
                    for tracker in pending.values():
                        tracker["replans"] += int(replanned)
                        tracker["model_seconds"] += model_seconds
                    existing = lookup.get((index, task_index, elapsed))
                    eligible = (replanned and elapsed in quotas and counts[elapsed] < quotas[elapsed]
                                and len(rows) < limit and len(own) < self.cfg["nodes_per_sequence"]
                                and elapsed not in {r["task_step"] for r in own}
                                and self.cfg["ep_len"] - elapsed >= self.cfg["min_remaining"])
                    if existing is not None and missing_reference(existing):
                        saved = self.load(existing)
                        if saved["anchor_obs_sha256"] != fingerprint(obs) or saved["plan_sha256"] != fingerprint(self.model.action):
                            raise RuntimeError("Resumed collection failed exact anchor/shared-plan reproduction")
                        pending[existing["node_id"]] = new_trace()
                    elif eligible:
                        node_id = f"node_{len(rows):04d}"
                        node = dict(node_id=node_id, sequence_index=index, sequence_seed=seed,
                                    initial_key=candidate["initial_key"], sequence_key=candidate["sequence_key"], split=candidate["split"],
                                    task_index=task_index, task=task, elapsed=elapsed,
                                    remaining=self.cfg["ep_len"] - elapsed, initial_state=initial,
                                    prefix_events=copy.deepcopy(events), task_start_info=copy.deepcopy(start_info),
                                    anchor_obs_sha256=fingerprint(obs), anchor_info_sha256=fingerprint(info),
                                    anchor_obs=copy.deepcopy(obs), first_action=np.asarray(action).copy(),
                                    policy=snapshot_policy(self.model), rng=capture_rng(self.env),
                                    features=copy.deepcopy(self.model.last_features), plan_sha256=fingerprint(self.model.action))
                        row = dict(node_id=node_id, sequence_index=index, sequence_seed=seed, task_index=task_index,
                                   task=task, task_step=elapsed, remaining=node["remaining"],
                                   initial_key=candidate["initial_key"], sequence_key=candidate["sequence_key"], split=candidate["split"])
                        path = self.folder(row) / "node.pt"
                        save_torch(path, node)
                        row["node_sha256"] = sha256_file(path)
                        save_json(self.folder(row) / "features.json", dict(task=task, task_step=elapsed,
                                  timesteps=node["features"]["timesteps"], per_action=node["features"]["per_action"]))
                        rows.append(row); own.append(row)
                        lookup[(index, task_index, elapsed)] = row
                        counts[elapsed] += 1
                        pending[node_id] = new_trace()
                        self.persist()
                        print(f"[collect {len(rows)}/{self.cfg['num_nodes']}] {node_id} global_seq={index} task={task} phase={elapsed} split={candidate['split']}", flush=True)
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
                if len(rows) >= limit and not any(missing_reference(r) for r in rows):
                    self.persist()
                    return
                if not success or len(own) >= self.cfg["nodes_per_sequence"]:
                    break
            completed.add(index)
            self.manifest["completed_sequences"] = sorted(completed)
            self.persist()
        raise RuntimeError(f"Only collected {len(rows)}/{limit} nodes from eligible NEW scenes. Retained all data; see collection_status.json.")
