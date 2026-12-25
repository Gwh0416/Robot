"""Regression checks for the sequential Fabric runs. No CALVIN files needed."""

import random
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.object_relative_motion import output_dir, train


def random_sample(dataset, index):
    return index, random.random(), np.random.random(), torch.rand(()).item()


class PaperTrainingTest(unittest.TestCase):
    def test_sequential_batches_without_custom_seeding(self):
        for workers in (0, 2):
            loader = train.paper_loader(range(7), 3, workers)
            self.assertEqual(list(loader.batch_sampler), [[0, 1, 2], [3, 4, 5], [6]])
            self.assertIsNone(loader.generator)
            self.assertIsNone(loader.worker_init_fn)  # installed later by Fabric
            self.assertFalse(loader.persistent_workers)
            self.assertTrue(loader.pin_memory)
            self.assertEqual(loader.prefetch_factor, 1 if workers else None)

    def test_paper_rng_stream_and_epoch_restore(self):
        ds = train.MotionDataset.__new__(train.MotionDataset)
        ds.motion = None
        state = train.rng_state()
        self.addCleanup(train.restore_rng, state)
        expected = [random_sample(ds, i) for i in [0, 1, 0, 1]]
        train.restore_rng(state)
        with patch.object(train.CalvinDataset, "__getitem__", random_sample):
            first = [ds[i] for i in range(2)]
            saved = train.rng_state()
            second = [ds[i] for i in range(2)]
            train.restore_rng(saved)
            resumed = [ds[i] for i in range(2)]
        self.assertEqual(first + second, expected)
        self.assertEqual(second, resumed)
        self.assertNotEqual(first, second)
        self.assertIs(train.MotionDataset._load_image_frame, train.TrainingDataset._load_image_frame)

    def test_motion_uses_only_paper_inputs_for_forward(self):
        visual = {name: torch.tensor(i) for i, name in enumerate(train.VISUAL_KEYS)}
        actions = torch.zeros(2, 16, 7)
        text = torch.ones(2, 768)
        batch = (visual, ["lift", "push"], text, None, {"rel_actions": actions})
        prediction = torch.ones(2, 3, 6, requires_grad=True)

        def forward(*args):
            self.assertEqual(len(args), 6)
            for arg, expected in zip(args, (*visual.values(), actions, text)):
                self.assertIs(arg, expected)
            return actions, torch.ones_like(actions), prediction

        ddpm, totals = train.batch_loss(forward, batch, None, 0.02, 0)
        self.assertEqual(ddpm.item(), 1)
        self.assertIsNone(totals)
        batch += (torch.zeros_like(prediction), torch.tensor([True, False]))
        loss, totals = train.batch_loss(forward, batch, torch.ones(6), 0.02, 0.5)
        loss.backward()
        self.assertAlmostEqual(loss.item(), 1.01)
        self.assertEqual(totals.tolist(), [1, 0.5, 0.5, 1])
        self.assertGreater(prediction.grad[0].abs().sum().item(), 0)
        self.assertEqual(prediction.grad[1].abs().sum().item(), 0)

    def test_fabric_checkpoints_are_separate(self):
        self.assertEqual(output_dir(None, False).name, "b32_fabric")
        self.assertNotEqual(output_dir(None, True), output_dir(None, False))
        ckpt = dict(arm="baseline", stage="second", experiment="a")
        train.check_checkpoint(ckpt, "second", "a", "baseline")
        with self.assertRaises(ValueError):
            train.check_checkpoint(ckpt, "second", "a", "motion")


if __name__ == "__main__":
    unittest.main()
