from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.task_horizon import evaluation
from experiments.task_horizon.features import SCHEMA
from experiments.task_horizon.policy import MODES


class FullBenchmarkTest(unittest.TestCase):
    def test_all_1000_per_mode_resume_and_reject_partial_benchmark(self):
        sequences = [({"scene": i % 192}, ["task"] * 5) for i in range(1000)]
        experiment = dict(identity="test", modes=list(MODES), closed_indices=list(range(1000)),
            config=dict(smoke=False, vocabulary=["task"], closed_ep_len=360, sequences_sha256="cache"))
        bundle = dict(identity="test", feature_schema=SCHEMA, vocabulary=["task"])
        visited = []
        def execute(model, env, oracle, condition, cfg, weights, cache, pending, workers, completed):
            for index, mode in pending:
                visited.append((index, mode))
                score = index % 6
                h = {"fixed12": 12, "task_lookup": 9, "task_multimodal": 15}[mode]
                records = [dict(task="task", horizon=h, success=j < score,
                    steps=17 if j < score else 360, predictions=((17 if j < score else 360) + h - 1) // h)
                    for j in range(min(5, score + 1))]
                policy = SimpleNamespace(finish=lambda value: records,
                    vectors=[np.zeros(2) for _ in records], histogram=Counter({str(h): sum(r["predictions"] for r in records)}))
                completed(index, mode, score, policy, dict(steps=sum(r["steps"] for r in records), model=0, env=0))
        def feature_file(path, value):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"test feature artifact")
        with TemporaryDirectory() as folder, patch.object(evaluation.joblib, "load", return_value=bundle), \
             patch.object(evaluation, "runtime", return_value=nullcontext((None, None, None, []))), \
             patch.object(evaluation, "execute_pending", side_effect=execute), \
             patch.object(evaluation, "save_torch", side_effect=feature_file), patch("builtins.print"):
            output = Path(folder)
            (output / "selector.joblib").write_bytes(b"selector")
            experiment["closed_indices"] = list(range(10))
            with self.assertRaisesRegex(ValueError, "every benchmark index"):
                evaluation.closed_loop(output, experiment, sequences, Mock())
            experiment["closed_indices"] = list(range(1000))
            report = evaluation.closed_loop(output, experiment, sequences, Mock())
            self.assertEqual(visited, [(i, m) for i in range(1000) for m in MODES])
            self.assertTrue(all(report["modes"][m]["sequences"] == 1000 for m in MODES))
            visited.clear()
            self.assertEqual(evaluation.closed_loop(output, experiment, sequences, Mock(), 1), report)
            self.assertEqual(visited, [])
            path = output / "closed/0000_fixed12.json"
            row = evaluation.read(path)
            row["tasks"][0]["horizon"] = 9
            evaluation.save_json(path, row)
            with self.assertRaisesRegex(ValueError, "constant-horizon invariant"):
                evaluation.closed_loop(output, experiment, sequences, Mock())


if __name__ == "__main__":
    unittest.main()
