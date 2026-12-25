# 用途：用真实小型Swin/DDPM验证同块配对、不同未来、换序重放、续跑及成功收益统计。
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.denoising_horizon.tests.test_nodes import tiny, FakeEnv, NeverSuccess, reset_fake
from experiments.denoising_horizon.node_engine import NodeExperiment, assert_same_run
from experiments.denoising_horizon.node_io import fingerprint, save_json, sha256_file
from experiments.horizon_repeats.engine import RepeatExperiment
from experiments.horizon_repeats.results import branch_path, checked_result, future_seed, summarize


class RepeatTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def experiment(self, root):
        cfg = dict(num_nodes=2, phase_steps=[0, 12], max_sequences=1, nodes_per_sequence=2,
                   seed=41, ep_len=36, min_remaining=15)
        source = dict(identity="source_test", config=cfg, nodes=[])
        source_dir, output = Path(root) / "source", Path(root) / "repeat"
        model, env = tiny(), FakeEnv()
        original = NodeExperiment(model, env, NeverSuccess(), [(dict(), ["task"])], source_dir,
                                  source, resetter=reset_fake)
        original.collect(2)
        manifest = dict(identity="repeat_test", source_identity=source["identity"], nodes=source["nodes"],
                        config=dict(repeats=2, repeat_seed=123))
        exp = RepeatExperiment(model, env, NeverSuccess(), source_dir, source, output, manifest,
                               resetter=reset_fake)
        return exp, manifest

    def test_paired_streams_preserve_shared_chunk_and_change_only_future(self):
        with tempfile.TemporaryDirectory() as root:
            exp, manifest = self.experiment(root)
            row = manifest["nodes"][1]  # Mid-task replay, including the 12-action environment prefix.
            node = exp.load(row)
            source_hash = sha256_file(exp.folder(row) / "node.pt")
            original = exp.branch(row, 12)
            reference = json.loads((exp.folder(row) / "reference.json").read_text())
            assert_same_run(original, reference, "original reference")
            results = {h: exp.repeat_branch(row, h, 0) for h in (9, 12, 15)}
            self.assertEqual(len({r["future_seed"] for r in results.values()}), 1)
            self.assertEqual(len({r["rng_proof"]["future_generator_sha256"] for r in results.values()}), 1)
            plan = node["policy"]["action"][1:16].numpy().copy()
            plan[:, 6] = np.where(plan[:, 6] > 0, 1, -1)
            for h, result in results.items():
                self.assertTrue(result["rng_proof"]["only_policy_generator_changed"])
                self.assertNotEqual(result["rng_proof"]["future_generator_sha256"],
                                    result["rng_proof"]["original_generator_sha256"])
                np.testing.assert_array_equal(np.array([r["action"] for r in result["trace"][:h]], dtype=plan.dtype), plan[:h])
                assert_same_run(result, exp.repeat_branch(row, h, 0), f"reordered h{h}")
            another = exp.repeat_branch(row, 12, 1)
            self.assertNotEqual(results[12]["future_seed"], another["future_seed"])
            self.assertNotEqual(results[12]["rng_proof"]["future_generator_sha256"], another["rng_proof"]["future_generator_sha256"])
            self.assertEqual(results[12]["trace"][:12], another["trace"][:12])
            self.assertNotEqual(results[12]["trace"][12]["action"], another["trace"][12]["action"])
            self.assertEqual(sha256_file(exp.folder(row) / "node.pt"), source_hash)

    def test_validation_resume_partial_summary_and_corrupted_cache(self):
        with tempfile.TemporaryDirectory() as root:
            exp, manifest = self.experiment(root)
            exp.validate(1)
            validation = json.loads((exp.output / "validation.json").read_text())
            self.assertTrue(validation["passed"])
            exp.run_repeats()
            result = summarize(exp.output, manifest)
            self.assertTrue(result["complete"])
            self.assertEqual(result["completed_branches"], 12)
            self.assertEqual(result["by_horizon"]["12"]["branches"], 4)
            self.assertEqual(result["repeatability_screen"], {"9": [], "15": []})
            row = manifest["nodes"][1]
            missing = branch_path(exp.output, row["node_id"], 1, 15)
            unchanged = branch_path(exp.output, row["node_id"], 0, 12)
            expected = unchanged.read_bytes()
            missing.unlink()
            partial = summarize(exp.output, manifest)
            self.assertFalse(partial["complete"])
            self.assertEqual(partial["completed_branches"], 11)
            with patch.object(exp, "repeat_branch", wraps=exp.repeat_branch) as run:
                exp.run_repeats()
                self.assertEqual(run.call_count, 1)
            self.assertEqual(unchanged.read_bytes(), expected)
            self.assertTrue(summarize(exp.output, manifest)["complete"])
            value = json.loads(missing.read_text())
            value["future_seed"] += 1
            save_json(missing, value)
            with self.assertRaisesRegex(RuntimeError, "future_seed"):
                checked_result(missing, manifest, row, 1, 15)

    def test_summary_pairs_rescues_and_breaks_without_hiding_losses(self):
        with tempfile.TemporaryDirectory() as root:
            exp, manifest = self.experiment(root)
            exp.run_repeats()
            row = manifest["nodes"][0]
            for repeat_index, h, steps in ((0, 9, 18), (1, 12, 20)):
                path = branch_path(exp.output, row["node_id"], repeat_index, h)
                value = json.loads(path.read_text())
                value.update(success=True, env_steps=steps, trace=value["trace"][:steps],
                             replans_after_shared_chunk=(max(0, steps-h)+11)//12)
                value["trace_sha256"] = fingerprint(value["trace"])
                value["final_obs_sha256"] = value["trace"][-1]["obs_sha256"]
                save_json(path, value)
            result = summarize(exp.output, manifest)
            comparison = result["nodes"][0]["paired_vs12"]["9"]
            self.assertEqual(comparison["rescued"], 1)
            self.assertEqual(comparison["broken"], 1)
            self.assertEqual(comparison["clear_benefit_repeats"], 1)
            self.assertEqual(comparison["clear_harm_repeats"], 1)
            self.assertEqual(result["repeatability_screen"]["9"], [])
            self.assertEqual(result["by_horizon"]["9"]["successes"], 1)


if __name__ == "__main__":
    unittest.main()
