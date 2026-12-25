from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments.task_horizon.inference_reuse import evaluation
from experiments.task_horizon.inference_reuse import baseline as baseline_module
from experiments.task_horizon.features import SCHEMA
from experiments.task_horizon.policy import MODES


class ReusedBaselineTest(unittest.TestCase):
    def test_baseline_rejects_config_missing_results_and_changed_code(self):
        sequences = [({"scene": i}, ["task"] * 5) for i in range(1000)]
        cfg = dict(smoke=False, sequences_sha256="cache", ckpt_sha256="weights",
            protocol="calvin_task_reset", speed_factor=1, closed_ep_len=360,
            dataset_path="validation", packages={})
        current = dict(config=cfg, closed_indices=list(range(1000)))
        old = dict(identity="old", config=dict(cfg), closed_indices=list(range(1000)), code_sha256={})
        missing = False
        def read(path):
            if path.name == "experiment.json":
                return old
            if path.name == "closed_loop.json":
                return dict(scope="full_1000", experiment_identity="old", selector_sha256="sha",
                    fixed12=dict(sequences=1000, avg_len=5, sr5=1, predictions=5000, env_steps=5000))
            index = int(path.name[:4])
            if missing and index == 999:
                raise FileNotFoundError(path)
            return dict(identity=evaluation.key(("old", "sha", index, "fixed12")),
                index=index, mode="fixed12", scene=evaluation.key(sequences[index][0]),
                completed=5, predictions=5, horizons={"12": 5}, times=dict(steps=5))
        with patch.object(baseline_module, "read", side_effect=read), \
                patch.object(baseline_module, "sha256_file", return_value="sha"):
            rows, _ = baseline_module.load_baseline(Path("baseline"), current, sequences)
            self.assertEqual(len(rows), 1000)
            old["config"]["protocol"] = "different"
            with self.assertRaisesRegex(ValueError, "configuration mismatch"):
                baseline_module.load_baseline(Path("baseline"), current, sequences)
            old["config"]["protocol"] = cfg["protocol"]
            missing = True
            with self.assertRaises(FileNotFoundError):
                baseline_module.load_baseline(Path("baseline"), current, sequences)
            missing = False
            old["code_sha256"] = {"unknown.py": "changed"}
            with self.assertRaisesRegex(ValueError, "code changed"):
                baseline_module.load_baseline(Path("baseline"), current, sequences)

    def test_all_1000_per_mode_resume_and_reject_partial_benchmark(self):
        sequences = [({"scene": i % 192}, ["task"] * 5) for i in range(1000)]
        experiment = dict(identity="test", modes=list(MODES), closed_indices=list(range(1000)),
            config=dict(smoke=False, vocabulary=["task"], closed_ep_len=360, sequences_sha256="cache"))
        bundle = dict(identity="test", feature_schema=SCHEMA, vocabulary=["task"])
        baseline_rows = {(i, "fixed12"): dict(completed=i % 6, predictions=30,
            horizons={"12": 30}, times=dict(steps=360)) for i in range(1000)}
        baseline = (baseline_rows, dict(source="verified fixture", sequences=1000))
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
                evaluation.closed_loop(output, experiment, sequences, Mock(), 4, baseline)
            experiment["closed_indices"] = list(range(1000))
            report = evaluation.closed_loop(output, experiment, sequences, Mock(), 4, baseline)
            self.assertEqual(visited, [(i, m) for i in range(1000) for m in evaluation.RUN_MODES])
            self.assertTrue(all(report["modes"][m]["sequences"] == 1000 for m in MODES))
            visited.clear()
            self.assertEqual(evaluation.closed_loop(output, experiment, sequences, Mock(), 1, baseline), report)
            self.assertEqual(visited, [])
            self.assertFalse((output / "closed/0000_fixed12.json").exists())
            self.assertEqual(report["inference_total"], 2000)
            self.assertEqual(report["reused_fixed12"], 1000)
            self.assertEqual(report["modes"]["task_multimodal"]["paired_vs12"]["equal"], 1000)
            path = output / "closed/0000_task_multimodal.json"
            row = evaluation.read(path)
            row["tasks"][0]["horizon"] = 7
            evaluation.save_json(path, row)
            with self.assertRaisesRegex(ValueError, "constant-horizon invariant"):
                evaluation.closed_loop(output, experiment, sequences, Mock(), 4, baseline)


if __name__ == "__main__":
    unittest.main()
