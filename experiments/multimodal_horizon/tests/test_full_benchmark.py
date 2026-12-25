# 用途：在不启动仿真的情况下验证正式评测覆盖完整索引、两种策略配对、以及拒绝子集。
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from experiments.multimodal_horizon import rollouts


class FullBenchmarkTest(unittest.TestCase):
    def test_every_chain_for_both_policies(self):
        sequences = [({"scene": i % 192}, [str(i)] * 5) for i in range(1000)]
        experiment = dict(identity="test", closed_indices=list(range(1000)),
                          config=dict(smoke=False, protocol="calvin_task_reset", closed_ep_len=360,
                                      sequences_sha256="cache", collection_dir="training"))
        visited = []
        def evaluate(env, step, oracle, initial, tasks, stats, seed, times, ep_len, **options):
            self.assertEqual((seed, ep_len, options["protocol"]), (int(tasks[0]), 360, "calvin_task_reset"))
            visited.append(seed)
            return seed % 6, stats
        model = Mock()
        model.actor = {"modality_fusioner": Mock()}
        with TemporaryDirectory() as folder, patch.object(rollouts.joblib, "load", return_value={"margin": None}), \
             patch.object(rollouts, "runtime", return_value=nullcontext((model, None, None))), \
             patch.object(rollouts, "evaluate_sequence", side_effect=evaluate), patch("builtins.print"):
            output = Path(folder)
            (output / "selector.joblib").write_bytes(b"model")
            experiment["closed_indices"] = list(range(105))
            with self.assertRaisesRegex(ValueError, "every original benchmark index"):
                rollouts.closed_loop(output, experiment, sequences, Mock())
            experiment["closed_indices"] = list(range(1000))
            report = rollouts.closed_loop(output, experiment, sequences, Mock())
            self.assertEqual(visited, [i for i in range(1000) for _ in range(2)])
            self.assertEqual(report["scope"], "full_1000")
            self.assertEqual(report["fixed12"], report["state_action"])
            self.assertEqual(report["fixed12"]["sequences"], 1000)
            self.assertEqual(report["fixed12"]["avg_len"], sum(i % 6 for i in range(1000)) / 1000)
            visited.clear()
            self.assertEqual(rollouts.closed_loop(output, experiment, sequences, Mock(), num_workers=4), report)
            self.assertEqual(visited, [])
