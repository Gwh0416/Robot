# 用途：验证旧场景排除、全局种子、来源分组、阶段覆盖、跨任务重放及中断恢复。
import json
from pathlib import Path
import tempfile
import unittest

import torch

from experiments.denoising_horizon.tests.test_nodes import tiny, FakeEnv, NeverSuccess, reset_fake
from experiments.denoising_horizon.node_io import save_json
from experiments.horizon_repeats.engine import RepeatExperiment
from experiments.horizon_dataset.collector import DatasetCollector
from experiments.horizon_dataset.selection import make_plan, key
from experiments.horizon_dataset.reporting import export_sources, summarize_dataset


class DatasetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_selection_excludes_old_initials_and_keeps_global_indices(self):
        sequences = [(dict(scene=0), ["task"]), (dict(scene=0), ["other"])]
        sequences += [(dict(scene=i), ["task" if i % 2 else "other"]) for i in range(1, 9)]
        sequences.append((dict(scene=2), ["task"]))
        old = dict(nodes=[dict(sequence_index=0)])
        plan, excluded = make_plan(sequences, old, 11)
        again, _ = make_plan(sequences, old, 11)
        self.assertEqual(plan, again)
        self.assertEqual(excluded["sequence_indices"], [0])
        self.assertEqual(len(plan), 8)
        self.assertEqual(len({r["initial_key"] for r in plan}), 8)
        self.assertFalse(any(r["sequence_index"] in (0, 1) for r in plan))
        self.assertNotEqual(plan[0]["first_task"], plan[1]["first_task"])
        for r in plan:
            self.assertEqual(key(sequences[r["sequence_index"]]), r["sequence_key"])

    def setup_collection(self, root, target=6):
        sequences = [(dict(scene=i), ["task"]) for i in range(9)]
        old = dict(nodes=[dict(sequence_index=0)])
        plan, excluded = make_plan(sequences, old, 11)
        source = dict(identity="new_sources", config=dict(num_nodes=target, phase_steps=[0, 12, 24],
                      nodes_per_sequence=3, seed=41, ep_len=48, min_remaining=15), nodes=[], completed_sequences=[],
                      candidate_plan=plan, exclusions=excluded)
        output = Path(root)
        collector = DatasetCollector(tiny(), FakeEnv(), NeverSuccess(), sequences, output / "source", source, resetter=reset_fake)
        return collector, source, output

    def test_global_seed_phase_coverage_resume_and_future_branches(self):
        with tempfile.TemporaryDirectory() as root:
            collector, source, output = self.setup_collection(root)
            collector.collect(1)  # A pilot must not prematurely mark this source exhausted.
            self.assertEqual(source["completed_sequences"], [])
            collector.collect(6)
            self.assertEqual(len(source["nodes"]), 6)
            indices = {r["sequence_index"] for r in source["nodes"]}
            self.assertEqual(len(indices), 2)
            self.assertNotIn(0, indices)
            for row in source["nodes"]:
                node = collector.load(row)
                self.assertEqual(node["sequence_seed"], 41 + row["sequence_index"])
                self.assertEqual(node["split"], row["split"])
                self.assertEqual(node["initial_key"], row["initial_key"])
            for index in indices:
                self.assertEqual({r["task_step"] for r in source["nodes"] if r["sequence_index"] == index}, {0, 12, 24})
            row = source["nodes"][1]
            reference = collector.folder(row) / "reference.json"
            expected_trace = json.loads(reference.read_text())["trace_sha256"]
            reference.unlink()
            collector.collect(6)
            self.assertEqual(json.loads(reference.read_text())["trace_sha256"], expected_trace)
            self.assertEqual(len(source["nodes"]), 6)
            collector.validate(3)
            coverage = export_sources(output, source)
            self.assertEqual(coverage["source_sequences"], 2)
            self.assertEqual(coverage["phase_counts"], {0: 2, 12: 2, 24: 2})
            repeated = dict(identity="new_repeats", source_identity=source["identity"], nodes=source["nodes"],
                            config=dict(repeats=1, repeat_seed=7))
            branches = RepeatExperiment(collector.model, collector.env, collector.oracle, output / "source", source,
                                        output / "repeats", repeated, resetter=reset_fake)
            branches.validate(1)
            branches.run_repeats()
            result = summarize_dataset(output, source, repeated)
            self.assertTrue(result["complete"])
            self.assertEqual(result["completed_branches"], 18)
            self.assertNotIn("excluding_source_sequence0", result)

    def test_one_phase_per_source_can_come_from_different_tasks(self):
        class TaskOracle:
            def get_task_info_for_set(self, start, info, tasks):
                # First task ends at8. Next task provides phases12 and24.
                return tasks if start["steps"] == 0 and info["steps"] >= 8 else set()
        with tempfile.TemporaryDirectory() as root:
            collector, source, output = self.setup_collection(root, target=3)
            first = source["candidate_plan"][0]
            index = first["sequence_index"]
            collector.sequences[index] = (collector.sequences[index][0], ["task", "task"])
            first["sequence_key"] = key(collector.sequences[index])
            collector.oracle = TaskOracle()
            collector.collect(3)
            self.assertEqual([r["task_index"] for r in source["nodes"]], [0, 1, 1])
            self.assertEqual([r["task_step"] for r in source["nodes"]], [0, 12, 24])
            self.assertEqual(collector.load(source["nodes"][1])["task_start_info"]["steps"], 8)
            collector.validate(3)

    def test_coverage_rejects_scene_leakage(self):
        with tempfile.TemporaryDirectory() as root:
            collector, source, output = self.setup_collection(root, target=3)
            collector.collect(3)
            source["nodes"][0]["initial_key"] = source["exclusions"]["initial_keys"][0]
            with self.assertRaises(AssertionError):
                export_sources(output, source)


if __name__ == "__main__":
    unittest.main()
