import copy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from experiments.denoising_horizon.node_io import fingerprint, save_json, save_torch, sha256_file
from experiments.task_horizon.collection import branch_identity, branch_path, seeds
from experiments.task_horizon.collection_workers.dataset import Dataset


class CollectionResumeTest(unittest.TestCase):
    def test_partial_serial_run_resumes_out_of_order_without_overwriting(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "training"
            source.mkdir()
            frame = source / "episode_0000001.npz"
            frame.write_bytes(b"immutable test frame")
            row = dict(start_id="start_00000", frame=1, frame_sha256=sha256_file(frame),
                       first_task="task", recording=10, split="train")
            cfg = dict(seed=416, collection_dir=str(source), repeats=2, ep_len=40, pilot_starts=1)
            experiment = dict(identity="original", config=cfg, candidate_plan=[row])
            vector = np.arange(5, dtype=np.float32)
            def branch(repeat, horizon):
                a, b = seeds(cfg, row, repeat)
                return dict(start_id=row["start_id"], task="task", repeat=repeat, horizon=horizon,
                    environment_seed=a, policy_seed=b, success=True, steps=31,
                    predictions=(31 + horizon - 1) // horizon,
                    chunk_horizons={str(horizon): (31 + horizon - 1) // horizon},
                    feature_sha256=fingerprint(vector), initial_obs_sha256="initial",
                    first_plan_sha256=f"plan{repeat}", prefix_steps=9, prefix_sha256=f"prefix{repeat}",
                    trace_sha256=f"trace{repeat}_{horizon}", model_seconds=1, env_seconds=1,
                    identity=branch_identity(experiment, row, repeat, horizon, row["frame_sha256"]))
            output = root / "run"
            feature_path = output / "starts/start_00000.pt"
            save_torch(feature_path, dict(identity="original", frame_sha256=row["frame_sha256"], vector=vector,
                       feature_sha256=fingerprint(vector), initial_obs_sha256="initial"))
            first_path = branch_path(output, row, 0, 9)
            save_json(first_path, branch(0, 9))
            old_sha = sha256_file(first_path), sha256_file(feature_path)
            store = Dataset(output, experiment)
            self.assertEqual(len(store.pending()), 5)
            self.assertFalse(store.save_summary()["complete"])
            for _, repeat, horizon in reversed(store.pending()):
                store.add(row, repeat, horizon, branch(repeat, horizon), vector)
            save_json(output / "validation.json", dict(identity="original", starts=[row["start_id"]]))
            summary = store.finalize()
            self.assertTrue(summary["complete"])
            self.assertEqual(summary["completed_branches"], 6)
            self.assertEqual(summary["starts"][0]["by_horizon"]["9"]["predictions"], 8)
            self.assertEqual((sha256_file(first_path), sha256_file(feature_path)), old_sha)
            restored = Dataset(output, experiment)
            self.assertEqual(restored.pending(), [])
            self.assertEqual(restored.finalize(), summary)
            with self.assertRaisesRegex(ValueError, "overwrite"):
                restored.add(row, 0, 9, branch(0, 9), vector)
            damaged = branch(1, 15)
            damaged["first_plan_sha256"] = "changed"
            save_json(branch_path(output, row, 1, 15), damaged)
            with self.assertRaisesRegex(ValueError, "not paired"):
                Dataset(output, experiment)


if __name__ == "__main__":
    unittest.main()
