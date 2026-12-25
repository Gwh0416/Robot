# 用途：精确恢复原节点，仅替换A之后的策略采样生成器；校验共享动作、环境随机状态与换序重复性。
import json
from pathlib import Path

import numpy as np
import torch

from experiments.denoising_horizon.node_agent import snapshot_policy
from experiments.denoising_horizon.node_engine import NodeExperiment, assert_same_run
from experiments.denoising_horizon.node_io import capture_rng, fingerprint, save_json
from .results import HORIZONS, branch_path, checked_result, future_seed


class RepeatExperiment(NodeExperiment):
    def __init__(self, model, env, oracle, source_dir, source_manifest, output, repeat_manifest, **kwargs):
        super().__init__(model, env, oracle, [], source_dir, source_manifest, **kwargs)
        self.output = Path(output)
        self.repeat_manifest = repeat_manifest
        self._context = None

    def replay(self, node):
        obs, seconds = super().replay(node)
        if self._context is not None:
            # The saved chunk, queues and environment RNG remain exactly as restored.
            policy = snapshot_policy(self.model)
            original_rng = policy.pop("generator")
            before_policy, before_rng = fingerprint(policy), fingerprint(capture_rng(self.env))
            seed = future_seed(self.manifest["identity"], node["node_id"],
                               self.repeat_manifest["config"]["repeat_seed"], self._context)
            self.model.generator = torch.Generator(device=self.model.device).manual_seed(seed)
            after = snapshot_policy(self.model)
            initial_rng = after.pop("generator")
            if fingerprint(after) != before_policy or fingerprint(capture_rng(self.env)) != before_rng:
                raise RuntimeError("Seeding a future stream changed the policy buffers or environment/global RNG")
            if torch.equal(original_rng, initial_rng):
                raise RuntimeError("The future stream must differ from the original saved stream")
            self._proof = dict(original_generator_sha256=fingerprint(original_rng),
                               future_generator_sha256=fingerprint(initial_rng),
                               preserved_policy_sha256=before_policy, preserved_global_env_rng_sha256=before_rng,
                               only_policy_generator_changed=True)
            self._plan = node["policy"]["action"][1:16].numpy().copy()
            self._plan[:, 6] = np.where(self._plan[:, 6] > 0, 1, -1)
            self._plan[:, :6] *= self.model.speed_factor
        return obs, seconds

    def repeat_branch(self, row, horizon, repeat_index):
        self._context = repeat_index
        try:
            result = super().branch(row, horizon)
        finally:
            self._context = None
        count = min(horizon, result["env_steps"])
        np.testing.assert_array_equal(np.array([v["action"] for v in result["trace"][:count]], dtype=self._plan.dtype),
                                      self._plan[:count])
        return dict(result, identity=self.repeat_manifest["identity"], source_identity=self.manifest["identity"],
                    repeat_index=repeat_index, future_seed=future_seed(self.manifest["identity"], row["node_id"],
                                                                     self.repeat_manifest["config"]["repeat_seed"], repeat_index),
                    shared_prefix_verified=True, rng_proof=self._proof)

    def validate(self, pilot_nodes):
        path = self.output / "validation.json"
        if path.is_file():
            saved = json.loads(path.read_text(encoding="utf-8"))
            if saved.get("passed") and saved.get("identity") == self.repeat_manifest["identity"]:
                return
        report = dict(passed=False, identity=self.repeat_manifest["identity"], nodes=[],
                      scope="Original h12 matches source reference; NEW repeat0 branches match exact reordered repeats.")
        try:
            for row in self.repeat_manifest["nodes"][:pilot_nodes]:
                folder = self.output / "validation" / row["node_id"]
                original = super().branch(row, 12)
                save_json(folder / "original_h12.json", original)
                reference = json.loads((self.folder(row) / "reference.json").read_text(encoding="utf-8"))
                assert_same_run(original, reference, "Original saved stream h12 versus source reference")
                first = {}
                for h in (12, 9, 15):
                    first[h] = self.repeat_branch(row, h, 0)
                    save_json(folder / f"first_h{h}.json", first[h])
                if len({v["rng_proof"]["future_generator_sha256"] for v in first.values()}) != 1:
                    raise RuntimeError("Future RNG not paired across horizons")
                for h in (15, 9, 12):
                    repeated = self.repeat_branch(row, h, 0)
                    save_json(folder / f"reordered_h{h}.json", repeated)
                    assert_same_run(first[h], repeated, f"{row['node_id']} repeat0 reordered h{h}")
                for h, value in first.items():
                    save_json(branch_path(self.output, row["node_id"], 0, h), value)
                report["nodes"].append(dict(node_id=row["node_id"], passed=True))
                save_json(path, report)
                print(f"[validation] {row['node_id']}: original reference + NEW-stream reordered branches PASS", flush=True)
            report["passed"] = True
            save_json(path, report)
        except Exception as exc:
            report["error"] = str(exc)
            save_json(path, report)
            raise

    def run_repeats(self, progress=None):
        expected = len(self.repeat_manifest["nodes"]) * self.repeat_manifest["config"]["repeats"] * 3
        completed = 0
        for row in self.repeat_manifest["nodes"]:
            for repeat_index in range(self.repeat_manifest["config"]["repeats"]):
                for h in HORIZONS:
                    path = branch_path(self.output, row["node_id"], repeat_index, h)
                    if path.is_file():
                        checked_result(path, self.repeat_manifest, row, repeat_index, h)
                    else:
                        value = self.repeat_branch(row, h, repeat_index)
                        save_json(path, value)
                        print(f"[branch {completed+1}/{expected}] {row['node_id']} repeat={repeat_index+1} h={h} "
                              f"success={value['success']} steps={value['env_steps']} replans={value['replans_after_shared_chunk']}", flush=True)
                    completed += 1
                    if progress is not None:
                        progress(completed, expected)
