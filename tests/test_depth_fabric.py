"""Depth + State training contracts, independent of CALVIN files and CUDA."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from experiments.depth_state_scratch import fabric_train as train


class DepthTrainingTest(unittest.TestCase):
    def test_abc_windows_preserve_absolute_frame_ids_and_actions(self):
        dataset = train.DepthDataset.__new__(train.DepthDataset)
        dataset.pred_horizon = 16
        dataset.anns = {"info": {"indx": [(91, 107), (3, 18)]}}
        windows = [dict(task_id=task, pred_start_idx=i, pred_end_idx=i+15,
                        obs_start_idx=i, obs_end_idx=i+1) for task, i in ((0, 91), (0, 92), (1, 3))]
        dataset.samples_lookup = windows
        actions = {i: {"rel_actions": np.linspace(i, i+1, 7)}
                   for start, end in dataset.anns["info"]["indx"] for i in range(start, end+1)}
        dataset.dataset_wo_image = actions
        missing = actions.pop(107)
        with self.assertRaisesRegex(ValueError, "ABC_D"):
            dataset.compact_index()
        actions[107] = missing
        dataset.compact_index()
        self.assertEqual(len(dataset), len(windows))
        for i, window in enumerate(windows):
            for key, value in window.items():
                self.assertEqual(dataset.samples_lookup[i][key], value)
        for frame, row in actions.items():
            np.testing.assert_array_equal(dataset.dataset_wo_image[frame]["rel_actions"],
                                          row["rel_actions"].astype(np.float32))

    def test_abc_and_d_runs_are_separate(self):
        roots = {train.output_dir(None, smoke, split)
                 for smoke in (False, True) for split in ("D_D", "ABC_D")}
        self.assertEqual(len(roots), 4)
        self.assertEqual(train.output_dir(None, False, "ABC_D").name, "b32_fabric_abc_d")
        self.assertEqual(train.output_dir(None, False), train.output_dir(None, False, "D_D"))

    def test_b16_is_separate_and_old_b32_runs_still_resume(self):
        b16 = train.output_dir(None, False, "D_D", "ViT-B-16")
        self.assertEqual(b16.name, "b16_fabric")
        self.assertNotEqual(b16, train.output_dir(None, False))
        self.assertNotEqual(train.output_dir(None, True, "D_D", "ViT-B-16"),
                            train.output_dir(None, True))
        for dataset in ("task_D_D/training", "task_ABC_D/training"):
            old = dict(dataset=dataset, smoke=False, code={
                "fabric_train.py": "294d6a2173ce7fe4b2018d6c1c00da570bbdb564a4c90afc1cab3ae1251e46b4"})
            current = dict(old, code={"fabric_train.py": train.sha256_file(train.__file__)})
            b32_id = train.fabric_experiment(dict(current, vision_encoder="ViT-B-32"))
            self.assertEqual(b32_id, train.fabric_experiment(old))
            self.assertNotEqual(b32_id, train.fabric_experiment(dict(current, vision_encoder="ViT-B-16")))

    def test_b16_checkpoint_matches_patch_embedding(self):
        nets = nn.ModuleDict({"vision_encoder_rgb": nn.ModuleDict({"conv1": nn.Conv2d(3, 2, 16)})})
        bundle = train.weight_bundle(SimpleNamespace(nets=nets), nn.Linear(1, 1), "depth_state",
                                     "second", "test", "init", vision_encoder="ViT-B-16")
        self.assertEqual(bundle["policy_config"]["vision_encoder"], "ViT-B-16")
        train.check_checkpoint(bundle, "depth_state", "second", "test", "ViT-B-16")
        with self.assertRaisesRegex(ValueError, "Vision encoder"):
            train.check_checkpoint(bundle, "depth_state", "second", "test", "ViT-B-32")
        bundle["policy_config"]["vision_encoder"] = "ViT-B-32"
        with self.assertRaisesRegex(ValueError, "Vision encoder"):
            train.check_checkpoint(bundle, "depth_state", "second", "test")

    def test_latest_observation_uses_original_random_stream_and_crc_reader(self):
        dataset = train.DepthDataset.__new__(train.DepthDataset)
        dataset.samples_lookup = [{"obs_end_idx": 21}, {"obs_end_idx": 40}]
        dataset.condition_encoder = train.encode_observation
        self.assertIs(train.DepthDataset._load_image_frame, train.TrainingDataset._load_image_frame)

        def fetch(ds, index):
            for i in (20, 21):
                frame = {key: np.ones((4, 4), np.float32) for key in train.VISUAL_KEYS}
                frame["robot_obs"] = np.full(15, i, dtype=np.float32)
                ds._read_image_frame(i, frame)
            return {}, "task", torch.rand(1), None, {}

        with torch.random.fork_rng(devices=[]), patch.object(train.CalvinDataset, "__getitem__", fetch):
            state = torch.get_rng_state()
            expected = torch.rand(2)
            torch.set_rng_state(state)
            first, second = dataset[0], dataset[0]
            self.assertTrue(torch.equal(torch.cat((first[2], second[2])), expected))
            self.assertEqual(first[0]["metric_depth"].shape, (4, 64, 64))
            self.assertEqual(first[0]["proprioception"].shape, (25,))
            self.assertEqual(first[0]["proprioception"][-1], 21)
            with self.assertRaisesRegex(RuntimeError, "frame 40"):
                dataset[1]  # Never use a stale state when the current observation is missing.

    def test_adapter_does_not_shift_base_rng_and_roundtrips(self):
        def init(policy, encoder, have_connector):
            nn.Module.__init__(policy)
            policy.nets = nn.ModuleDict({"linear": nn.Linear(2, 2)})

        with torch.random.fork_rng(devices=[]), patch.object(train.DiffusionActionModel, "__init__", init):
            before = torch.get_rng_state()
            nn.Linear(2, 2)
            expected = torch.get_rng_state()
            torch.set_rng_state(before)
            policy = train.DepthPolicy(None, False, torch.device("cpu"))
            self.assertTrue(torch.equal(torch.get_rng_state(), expected))
            policy.adapter.output[-1].weight.detach().fill_(0.25)
            bundle = train.weight_bundle(policy, policy.adapter, "depth_state", "first", "abc", "init")
            train.check_checkpoint(bundle, "depth_state", "first", "abc")
            with self.assertRaises(ValueError):
                train.check_checkpoint(bundle, "baseline", "first", "abc")
            other = train.DepthPolicy(None, False, torch.device("cpu"))
            train.load_weights(bundle, other, other.adapter)
            for name, value in policy.state_dict().items():
                self.assertTrue(torch.equal(other.state_dict()[name], value), name)

    def test_ddpm_batch_uses_only_the_intended_inputs(self):
        obs = {k: torch.tensor(i) for i, k in enumerate(train.VISUAL_KEYS)}
        text, actions = torch.zeros(2, 768), torch.zeros(2, 16, 7)
        batch = obs, None, text, None, {"rel_actions": actions}
        inputs = (*obs.values(), actions, text)

        def forward(*args):
            self.assertEqual(len(args), len(inputs))
            for actual, expected in zip(args, inputs):
                self.assertIs(actual, expected)
            return actions, torch.ones_like(actions)

        self.assertEqual(train.batch_loss(forward, batch, False).item(), 1)
        obs.update(metric_depth=torch.ones(2, 4, 64, 64), proprioception=torch.ones(2, 25))
        inputs += (obs["metric_depth"], obs["proprioception"])
        self.assertEqual(train.batch_loss(forward, batch, True).item(), 1)
        self.assertEqual(train.output_dir(None, False).name, "b32_fabric")
        self.assertNotEqual(train.output_dir(None, False), train.output_dir(None, True))


if __name__ == "__main__":
    unittest.main()
