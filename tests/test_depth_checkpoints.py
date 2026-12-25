"""CALVIN checkpoint boundaries and replay-free restoration of worker augmentation."""

import argparse
import io
import random
import unittest

import numpy as np
import torch

from experiments.depth_state_scratch.epoch_checkpoint import CheckpointWindows, check_progress, save_batches


class RandomWindows:
    def __init__(self, start=0):
        self.start = start

    def __len__(self):
        return 25

    def __getitem__(self, index):
        if index < self.start:
            raise AssertionError("Resumed loader re-read a completed sample")
        return index, random.random(), np.random.random(), torch.rand(())


class CheckpointTest(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(save_batches("ABC_D", "first", 12558), (6279,))
        self.assertEqual(save_batches("ABC_D", "second", 50231), (12558, 25116, 37674))
        for stage in ("first", "second"):
            self.assertEqual(save_batches("ABC_D", stage, 1), ())
            self.assertEqual(save_batches("ABC_D", stage, 2), (1,))
            self.assertEqual(save_batches("D_D", stage, 50231), ())

    def test_configurable_intervals(self):
        self.assertEqual(save_batches("ABC_D", "first", 12558, "5000"), (5000, 10000))
        self.assertEqual(save_batches("ABC_D", "second", 50231, "25%"), (12558, 25116, 37674))
        self.assertEqual(save_batches("ABC_D", "second", 7, "50%"), (4,))
        self.assertEqual(save_batches("ABC_D", "first", 12, 4), (4, 8))
        for every in (0, "0", "100%", 12, 13):
            self.assertEqual(save_batches("ABC_D", "second", 12, every), ())
        for bad in ("-1", "3.2", "0%", "105%", "bad"):
            with self.assertRaises(argparse.ArgumentTypeError):
                save_batches("ABC_D", "first", 12, bad)

    def test_d_d_b16_intervals(self):
        self.assertEqual(save_batches("D_D", "first", 7252, "50%"), (3626,))
        self.assertEqual(save_batches("D_D", "second", 58015, "20%"), (11603, 23206, 34809, 46412))
        self.assertEqual(save_batches("D_D", "second", 16, "20%"), (4, 7, 10, 13))
        self.assertEqual(save_batches("D_D", "second", 16, 5), (5, 10, 15))
        self.assertEqual(save_batches("D_D", "second", 16, 0), ())

    def test_existing_and_partial_progress(self):
        def validate(bundle):
            check_progress(bundle, "ABC_D", 8, 15, "split", "init")

        old = dict(epoch=5, next_batch=0, update=40, loss_history=[1.] * 5,
                   split_sha256="split", shared_initial_sha256="init")
        validate(old)
        first = dict(old, epoch=0, update=2, loss_history=[], next_batch=2,
                     batch_losses=[1., 2.], epoch_cpu_rng=torch.get_rng_state(), worker_states={})
        validate(first)
        b16 = dict(first, policy_config={"vision_encoder": "ViT-B-16"})
        check_progress(b16, "D_D", 8, 15, "split", "init")
        with self.assertRaises(ValueError):
            check_progress(dict(first, policy_config={"vision_encoder": "ViT-B-32"}),
                           "D_D", 8, 15, "split", "init")
        with self.assertRaises(ValueError):
            check_progress(first, "D_D", 8, 15, "split", "init")
        validate(dict(first, epoch=5, update=42, loss_history=[1.] * 5))
        for bad in (dict(first, update=3), dict(first, batch_losses=[]),
                    dict(first, split_sha256="wrong"), dict(first, next_batch=0)):
            with self.assertRaises(ValueError):
                validate(bad)

    def test_resume_keeps_rng_and_batch_order(self):
        from lightning.fabric import Fabric
        from experiments.object_relative_motion.train import paper_loader, restore_rng, rng_state
        fabric = Fabric(accelerator="cpu", devices=1)
        self.addCleanup(restore_rng, rng_state())
        marks = save_batches("ABC_D", "second", 9)

        def consume(batch):
            return tuple(item.tolist() for item in batch), torch.rand(1).item()

        for workers in (0, 2):
            with self.subTest(workers=workers):
                initial = rng_state()
                base = fabric.setup_dataloaders(paper_loader(RandomWindows(), 3, workers))
                expected = [consume(batch) for batch in base]
                after = torch.get_rng_state()
                restore_rng(initial)
                windows = CheckpointWindows(RandomWindows(), 3, workers, marks)
                loader = paper_loader(windows, 3, workers)
                loader.collate_fn = windows.collate
                saved = io.BytesIO()
                actual = []
                for batch in windows.batches(fabric.setup_dataloaders(loader)):
                    actual.append(consume(batch))
                    if len(actual) == 5:  # Next sample belongs to worker 1. Ignore prefetched batches.
                        torch.save((rng_state(), windows.states), saved)
                self.assertEqual(actual, expected)
                saved.seek(0)
                rng, states = torch.load(saved, map_location="cpu", weights_only=True)
                restore_rng(rng)
                # Changing the interval must not depend on batch 5 still being a save point.
                new_marks = save_batches("ABC_D", "second", 9, "3")
                resumed = CheckpointWindows(RandomWindows(15), 3, workers, new_marks, 5, states)
                loader = paper_loader(resumed, 3, workers)
                loader.collate_fn = resumed.collate
                loader.generator = torch.Generator().set_state(initial["cpu"])
                tail = [consume(batch) for batch in resumed.batches(fabric.setup_dataloaders(loader))]
                self.assertEqual(tail, expected[5:])
                self.assertTrue(torch.equal(torch.get_rng_state(), after))
