from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from experiments.task_horizon import run
from experiments.task_horizon.policy import MODES


class StageTest(unittest.TestCase):
    def test_training_exits_and_inference_does_not_recollect(self):
        with TemporaryDirectory() as folder:
            output = Path(folder)
            experiment = dict(identity="test", closed_indices=list(range(1000)), modes=list(MODES),
                candidate_plan=[dict(split="train")],
                config=dict(num_starts=900, repeats=3, collection_dir="training"))
            def train(directory, experiment):
                run.save_json(directory / "selector_report.json", dict(models={}))
                (directory / "selector.joblib").write_bytes(b"trained")
            with patch("experiments.task_horizon.collection.collect") as collect, \
                 patch("experiments.task_horizon.selector.train", side_effect=train) as fit, \
                 patch("experiments.task_horizon.evaluation.closed_loop", return_value={}) as infer, \
                 patch("builtins.print"):
                with patch("sys.argv", ["run", "--stage", "train"]), \
                     patch.object(run, "prepare", return_value=(experiment, output, ["benchmark"])):
                    run.main()
                collect.assert_called_once()
                fit.assert_called_once_with(output, experiment)
                infer.assert_not_called()
                self.assertEqual(run.read(output / "status.json")["stage"], "trained")
                with patch("sys.argv", ["run", "--stage", "infer"]), \
                     patch.object(run, "prepare", side_effect=AssertionError("inference touched training inputs")), \
                     patch.object(run, "trained_run", return_value=(output, experiment)), \
                     patch.object(run, "benchmark_inputs", return_value=["benchmark"]):
                    run.main()
                collect.assert_called_once()
                fit.assert_called_once()
                infer.assert_called_once_with(output, experiment, ["benchmark"], unittest.mock.ANY, 4)
                self.assertEqual(run.read(output / "status.json")["stage"], "complete")

    def test_formal_inference_cannot_pick_smoke_model(self):
        with TemporaryDirectory() as folder, patch.object(run, "HERE", Path(folder)):
            output = Path(folder) / "runs/smoke_example"
            run.save_json(output / "selector_report.json", {})
            run.save_json(output / "experiment.json", dict(config=dict(smoke=True)))
            (output / "selector.joblib").write_bytes(b"smoke")
            with self.assertRaises(SystemExit):
                run.trained_run(None, False)
            with self.assertRaisesRegex(ValueError, "formal training run"):
                run.trained_run(output, False)


if __name__ == "__main__":
    unittest.main()
