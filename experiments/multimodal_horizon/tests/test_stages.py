# 用途：验证训练会退出、推理独立加载已训练模型，且不会误用 smoke 结果。
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.multimodal_horizon import run


class StageTest(unittest.TestCase):
    def test_train_then_infer(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            output = root / "runs" / "nodes450_r3_example"
            cfg = dict(collection_dir="training", num_nodes=450, repeats=3, smoke=False,
                       sklearn=run.importlib.metadata.version("scikit-learn"))
            experiment = dict(identity="example", config=cfg, closed_indices=list(range(1000)),
                              closed_scenes=[], candidate_plan=[])
            def fit(directory):
                (directory / "selector.joblib").write_bytes(b"trained")
                run.save_json(directory / "selector_report.json", {"models": {"state_action": {"held": {}}}})
            with patch.object(run, "HERE", root), patch("builtins.print"), \
                 patch("experiments.multimodal_horizon.rollouts.collect") as collect, \
                 patch("experiments.multimodal_horizon.selector.train", side_effect=fit) as train, \
                 patch("experiments.multimodal_horizon.rollouts.closed_loop", return_value={}) as infer:
                # A recent smoke model must never be used for a formal benchmark.
                smoke = root / "runs" / "smoke_example"
                run.save_json(smoke / "experiment.json", {"config": {"smoke": True}})
                fit(smoke)
                with self.assertRaises(SystemExit):
                    run.trained_run(None, False)
                with patch("sys.argv", ["run", "--stage", "train"]), \
                     patch.object(run, "prepare", return_value=(["sources"], ["benchmark"], experiment, output)):
                    run.main()
                collect.assert_called_once()
                train.assert_called_once_with(output)
                infer.assert_not_called()
                self.assertEqual(run.read(output / "status.json")["stage"], "trained")
                with patch("sys.argv", ["run", "--stage", "infer"]), \
                     patch.object(run, "prepare", side_effect=AssertionError("inference accessed training data")), \
                     patch.object(run, "benchmark_inputs", return_value=["benchmark"]):
                    run.main()
                collect.assert_called_once()
                train.assert_called_once()
                infer.assert_called_once()
                self.assertEqual(infer.call_args.args[:3], (output, experiment, ["benchmark"]))
