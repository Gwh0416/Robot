# 用途：验证只读采集不改变动作，以及节点恢复、同块分支、预算、重放校验和续跑。
import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

from experiments.stage_horizon_diagnostics.tests.support import tiny_agent as existing_tiny, observation
from experiments.denoising_horizon.node_agent import NodeAgent, snapshot_policy, restore_policy
from experiments.denoising_horizon.node_engine import NodeExperiment, summarize
from experiments.denoising_horizon.node_io import fingerprint, capture_rng, save_json


def tiny():
    model = existing_tiny()
    model.__class__ = NodeAgent
    model.attach_recorder()
    return model


class FakeEnv:
    def __init__(self):
        self.np_random = np.random.RandomState(1)
        self.steps = 0
        self.reads = 0

    def get_obs(self):
        self.reads += 1
        value = int(self.np_random.randint(0, 200))
        obs = observation(value)
        obs["robot_obs"] = np.array([self.steps, self.reads], dtype=np.float64)
        return obs

    def get_info(self):
        return dict(steps=self.steps)

    def step(self, action):
        self.steps += 1
        return self.get_obs(), 0, False, self.get_info()


def reset_fake(env, initial, seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    env.np_random = np.random.RandomState(seed)
    env.steps = 0
    env.reads = 0
    return env.get_obs()


class NeverSuccess:
    def get_task_info_for_set(self, start, info, tasks):
        return set()


class NodeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_capture_keeps_original_actions_rng_and_single_scheduler_call(self):
        from SwinModel.inference.transformer_agent import GPTAgent as Original
        import types
        original, recorded = existing_tiny(), tiny()
        original.step = types.MethodType(Original.step, original)
        for index in range(25):
            a, b = original.step(observation(index), "task"), recorded.step(observation(index), "task")
            np.testing.assert_array_equal(a, b)
            self.assertTrue(torch.equal(original.generator.get_state(), recorded.generator.get_state()))
            torch.testing.assert_close(original.action, recorded.action, rtol=0, atol=0)
        features = recorded.last_features
        self.assertEqual(features["timesteps"], [2, 1, 0])
        self.assertEqual(features["predicted_x0"].shape, (3, 15, 7))
        self.assertEqual(features["unclipped_x0"].shape, (3, 15, 7))
        self.assertTrue(all(len(v) == 15 for v in features["per_action"].values()))
        self.assertFalse(recorded.noise_scheduler.enabled)
        self.assertEqual(recorded.noise_scheduler.records, [])

    def test_snapshot_restores_queues_generator_and_actions_without_aliasing(self):
        model = tiny()
        model.step(observation(2), "task")
        state = snapshot_policy(model)
        first = [model.step(observation(i), "task") for i in range(20)]
        restore_policy(model, state)
        second = [model.step(observation(i), "task") for i in range(20)]
        np.testing.assert_array_equal(first, second)
        self.assertFalse(torch.equal(state["generator"], model.generator.get_state()))
        self.assertEqual(state["action_output_num"], 1)

    def test_engine_reference_ordering_budget_same_chunk_and_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            config = dict(num_nodes=1, phase_steps=[0], max_sequences=1, nodes_per_sequence=1,
                          seed=41, ep_len=36, min_remaining=15)
            manifest = dict(identity="test", config=config, nodes=[])
            model, env = tiny(), FakeEnv()
            experiment = NodeExperiment(model, env, NeverSuccess(), [(dict(), ["task"])], directory,
                                        manifest, resetter=reset_fake)
            experiment.collect(1)
            self.assertEqual(len(manifest["nodes"]), 1)
            experiment.validate(1)
            self.assertTrue(json.loads((Path(directory) / "validation.json").read_text())["passed"])
            row = manifest["nodes"][0]
            branches = {h: json.loads((experiment.folder(row) / f"branch_h{h}.json").read_text()) for h in (9, 12, 15)}
            for h, result in branches.items():
                self.assertEqual(result["env_steps"], 36)
                self.assertFalse(result["success"])
                self.assertEqual(result["subsequent_horizon"], 12)
                self.assertEqual(result["replans_after_shared_chunk"], int(np.ceil((36-h)/12)))
            for index in range(9):
                self.assertEqual(branches[9]["trace"][index]["action"], branches[12]["trace"][index]["action"])
                self.assertEqual(branches[15]["trace"][index]["action"], branches[12]["trace"][index]["action"])
            # Re-running skips all completed branches and preserves node count.
            experiment.collect(1)
            experiment.validate(1)
            experiment.run_branches()
            summary = summarize(directory, manifest)
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["all_branches_fail_nodes"], 1)
            self.assertEqual(summary["nodes"][0]["pareto_candidates"], [])
            # Observation-call schedule is part of the fingerprint.
            node = experiment.load(row)
            node["prefix_events"].insert(0, dict(kind="obs"))
            with self.assertRaisesRegex(RuntimeError, "fingerprint"):
                experiment.replay(node)

    def test_remaining_budget_and_task_origin_are_preserved(self):
        class SucceedsAt30:
            def get_task_info_for_set(self, start, info, tasks):
                assert start["steps"] == 0
                return tasks if info["steps"] >= 30 else set()
        with tempfile.TemporaryDirectory() as directory:
            cfg = dict(num_nodes=1, phase_steps=[12], max_sequences=1, nodes_per_sequence=1,
                       seed=7, ep_len=60, min_remaining=15)
            manifest = dict(identity="origin", config=cfg, nodes=[])
            exp = NodeExperiment(tiny(), FakeEnv(), SucceedsAt30(), [(dict(), ["task"])],
                                 directory, manifest, resetter=reset_fake)
            exp.collect(1)
            row = manifest["nodes"][0]
            self.assertEqual(row["task_step"], 12)
            self.assertEqual(row["remaining"], 48)
            result = exp.branch(row, 9)
            self.assertTrue(result["success"])
            self.assertEqual(result["env_steps"], 18)
            self.assertEqual(result["replans_after_shared_chunk"], 1)

    def test_partial_collection_recovers_missing_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            cfg = dict(num_nodes=1, phase_steps=[0], max_sequences=1, nodes_per_sequence=1,
                       seed=7, ep_len=24, min_remaining=15)
            manifest = dict(identity="resume", config=cfg, nodes=[])
            exp = NodeExperiment(tiny(), FakeEnv(), NeverSuccess(), [(dict(), ["task"])],
                                 directory, manifest, resetter=reset_fake)
            exp.collect(1)
            row = manifest["nodes"][0]
            reference = exp.folder(row) / "reference.json"
            expected = json.loads(reference.read_text())
            reference.unlink()
            exp.collect(1)
            self.assertEqual(len(manifest["nodes"]), 1)
            self.assertEqual(expected["trace_sha256"], json.loads(reference.read_text())["trace_sha256"])

    def test_replay_across_task_boundary_keeps_original_task_start(self):
        class PerTaskOracle:
            def get_task_info_for_set(self, start, info, tasks):
                return tasks if info["steps"] - start["steps"] >= 8 else set()
        with tempfile.TemporaryDirectory() as directory:
            cfg = dict(num_nodes=2, phase_steps=[0], max_sequences=1, nodes_per_sequence=2,
                       seed=41, ep_len=24, min_remaining=15)
            manifest = dict(identity="two_tasks", config=cfg, nodes=[])
            exp = NodeExperiment(tiny(), FakeEnv(), PerTaskOracle(), [(dict(), ["task", "task"])],
                                 directory, manifest, resetter=reset_fake)
            exp.collect(2)
            self.assertEqual([row["task_index"] for row in manifest["nodes"]], [0, 1])
            node = exp.load(manifest["nodes"][1])
            self.assertEqual(node["task_start_info"]["steps"], 8)
            self.assertEqual(sum(e["kind"] == "step" for e in node["prefix_events"]), 8)
            exp.validate(2)
            exp.run_branches()
            summary = summarize(directory, manifest)
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["by_horizon"][12]["successes"], 2)


if __name__ == "__main__":
    unittest.main()
