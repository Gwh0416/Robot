"""Cache contracts using tiny synthetic episodes and the original CALVIN transforms."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import pickle
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from open_clip.transform import PreprocessCfg, image_transform_v2
import torch
from torchvision.transforms import Compose

from experiments.calvin_preprocess import cache, prepare
from experiments.datasets.frame_gate import FrameReadGate
from experiments.depth_state_scratch import fabric_train as train
from SwinModel.datasets.calvin.data_enhence import AddPepperNoise, KeepCriticalColor, MySequenceColorJitter


class ObservationCacheTest(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.training = root / "task_ABC_D/training"
        self.folder = cache.cache_path(self.training)
        self.annotation = self.training / "lang_annotations/auto_lang_ann.npy"
        self.annotation.parent.mkdir(parents=True)
        np.save(self.annotation, {"info": {"indx": [(9, 25), (10, 25)]}})
        rng = np.random.default_rng(2026)
        for frame in (9, 10, 11):
            np.savez_compressed(self.training / f"episode_{frame:07d}.npz",
                                rgb_static=rng.integers(256, size=(200, 200, 3), dtype=np.uint8),
                                rgb_gripper=rng.integers(256, size=(84, 84, 3), dtype=np.uint8),
                                depth_static=rng.uniform(-1, 8, (200, 200)).astype(np.float32),
                                depth_gripper=rng.uniform(0, 1.5, (84, 84)).astype(np.float32),
                                robot_obs=rng.normal(size=15))
        self.enterContext(redirect_stdout(StringIO()))
        self.enterContext(redirect_stderr(StringIO()))
        # Put 10 and 11 on different shards.
        for module in (cache, prepare):
            self.enterContext(patch.object(module, "SHARD_SIZE", 2))

    def test_window_coverage_and_smoke_isolation(self):
        ids, count = cache.observation_ids(np.asarray([(9, 25), (10, 25), (1, 16), (42, 56)]))
        self.assertEqual(count, 4)
        np.testing.assert_array_equal(ids, [1, 2, 9, 10, 11])
        prepare.prepare(self.training, 1, dry_run=True)
        self.assertFalse(self.folder.exists())
        self.assertIsNone(train.training_cache(self.training, "auto", False))
        prepare.prepare(self.training, 1, smoke=True)
        self.assertIsNotNone(train.training_cache(self.training, "cache", True))
        with self.assertRaises(FileNotFoundError):
            train.training_cache(self.training, "cache", False)

    def test_copied_cache_is_read_only_and_portable(self):
        prepare.prepare(self.training, 1)
        manifest = self.folder / "manifest.json"
        state = json.loads(manifest.read_bytes())
        source = Path(cache.condition.__file__).read_bytes()
        other_eol = b"\n" if b"\r\n" in source else b"\r\n"
        with TemporaryDirectory() as tmp:
            other_checkout = Path(tmp) / "condition.py"
            other_checkout.write_bytes(source.replace(b"\r\n", b"\n").replace(b"\n", other_eol))
            self.assertNotEqual(state["spec"]["encoder"], cache.sha256_file(other_checkout))
            state["spec"].update(training=r"D:\CALVIN-data\task_ABC_D\training",
                                 encoder=cache.sha256_file(other_checkout))
            for key in ("numpy", "opencv", "pillow"):
                state["spec"][key] += "+other"
        manifest.write_bytes(json.dumps(state).encode())
        original = manifest.read_bytes()
        with patch.object(cache.condition, "encode_observation", side_effect=AssertionError("re-encoded")):
            reader = train.training_cache(self.training, "cache", False)
            images, (_, robot) = reader.read(11, True)
            with np.load(self.training / "episode_0000011.npz") as raw:
                np.testing.assert_array_equal(images["rgb_static"], raw["rgb_static"])
            self.assertEqual(robot.shape, (25,))
            del images, reader
        self.assertEqual(manifest.read_bytes(), original)
        # Do not build a mix of shards using a different environment.
        with self.assertRaisesRegex(ValueError, "Incompatible"):
            prepare.prepare(self.training, 1)

    def test_copied_cache_still_checks_identity_and_layout(self):
        prepare.prepare(self.training, 1)
        manifest = self.folder / "manifest.json"
        state = json.loads(manifest.read_bytes())
        state["spec"]["training"] = "/other/task_ABC_D/training"
        for field, value in (("training", "/other/task_D_D/training"),
                             ("training", "/other/task_ABC_D/validation"),
                             ("encoder", "changed"), ("annotations", "changed"),
                             ("frame_ids", "changed"), ("layout", "changed"),
                             ("record_bytes", 1), ("version", 2), ("smoke", True)):
            with self.subTest(field=field, value=value):
                invalid = dict(state, spec={**state["spec"], field: value})
                manifest.write_bytes(json.dumps(invalid).encode())
                with self.assertRaisesRegex(ValueError, "Mismatched fields: " + field):
                    cache.FrameCache(self.training)

    def test_resumes_and_repairs_corruption(self):
        prepare.prepare(self.training, 1)
        first = cache.shard_path(self.folder, 0)
        second = cache.shard_path(self.folder, 1)
        original = first.read_bytes()
        with patch.object(prepare, "write_shard", side_effect=AssertionError("recomputed")):
            prepare.prepare(self.training, 1, verify=True)
        with first.open("r+b") as handle:
            handle.seek(50)
            handle.write(bytes([original[50] ^ 1]))
        reader = cache.FrameCache(self.training)
        with self.assertRaisesRegex(ValueError, "Bad frame"):
            reader.read(9, False)
        del reader
        second.write_bytes(b"truncated")
        with self.assertRaisesRegex(ValueError, "truncated"):
            cache.FrameCache(self.training)
        prepare.prepare(self.training, 1, verify=True)
        self.assertEqual(first.read_bytes(), original)
        self.assertEqual(second.stat().st_size, cache.RECORD.itemsize)
        manifest = self.folder / "manifest.json"
        status = json.loads(manifest.read_text())
        status["complete"] = False
        manifest.write_text(json.dumps(status))
        with self.assertRaisesRegex(ValueError, "Unfinished"):
            cache.FrameCache(self.training)
        prepare.prepare(self.training, 1)
        np.save(self.annotation, {"info": {"indx": [(10, 25)]}})
        with self.assertRaisesRegex(ValueError, "incompatible"):
            cache.FrameCache(self.training)

    def sample_dataset(self, cls):
        ds = cls.__new__(cls)
        ds.file_prefix = self.training
        ds.samples_lookup = [dict(task_id=0, pred_start_idx=10, pred_end_idx=25,
                                  obs_start_idx=10, obs_end_idx=11)]
        ds.anns = {"language": {"task": ["push_red_block_left"]}}
        ds.task_languages_x_dict = {"push_red_block_left": torch.arange(16).reshape(4, 4)}
        ds.dataset_wo_image = {i: {"rel_actions": np.full(7, i, np.float32)} for i in range(10, 26)}
        ds.obs_horizon, ds.pred_horizon, ds.test = 2, 16, False
        ds.image_processor = image_transform_v2(PreprocessCfg(size=224), is_train=False)
        ds.myStrongCJ = MySequenceColorJitter(brightness=.4, contrast=.4, saturation=.4, hue=.4)
        ds.colorKeeper = KeepCriticalColor()
        ds.vs_enhence = Compose([AddPepperNoise(.95, p=.8)])
        ds.vg_enhence = Compose([AddPepperNoise(.95, p=.8)])
        ds.condition_encoder = train.encode_observation
        ds.frame_gate = FrameReadGate(26)
        return ds

    def test_augmented_observations_and_rng_match_across_shards(self):
        prepare.prepare(self.training, 1)
        raw = self.sample_dataset(train.DepthDataset)
        cached = self.sample_dataset(train.CachedDepthDataset)
        cached.frame_cache = train.training_cache(self.training, "cache", False)
        self.assertIsNone(train.training_cache(self.training, "npz", False))
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        self.enterContext(torch.random.fork_rng(devices=[]))

        def sample(ds, seed):
            random.seed(seed)
            np.random.seed(seed)
            torch.random.default_generator.manual_seed(seed)
            result = ds[0]
            return train.fingerprint(result), (random.random(), np.random.rand(), torch.rand(1).item())

        observed = []
        for seed in (416, 501):
            expected = sample(raw, seed)
            with patch.object(train.TrainingDataset, "read_frame_with_retry", side_effect=AssertionError("NPZ")):
                actual = sample(cached, seed)
            self.assertEqual(expected, actual)
            observed.append(actual[0])
        self.assertNotEqual(*observed)
        restored = pickle.loads(pickle.dumps(cached.frame_cache))
        self.assertIsNone(restored._mapping)
        self.assertIsNone(restored.read(10, False)[1])
        del cached, restored

    def test_worker_override_cannot_touch_saved_progress(self):
        options = {"dataset": "task_ABC_D/training", "first_num_workers": 10,
                   "second_num_workers": 3, "first_batch_size": 64, "code": {}}
        requested = dict(options, first_num_workers=8)
        self.folder.mkdir(parents=True)
        (self.folder / "training.json").touch()
        self.assertTrue(train.can_reset_workers(self.folder, options, requested))
        self.assertFalse(train.can_reset_workers(self.folder, options, dict(requested, first_batch_size=32)))
        (self.folder / "first").mkdir()
        (self.folder / "first/last.pt").touch()
        self.assertFalse(train.can_reset_workers(self.folder, options, requested))
