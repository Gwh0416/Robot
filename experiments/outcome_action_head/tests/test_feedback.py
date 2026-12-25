"""CPU checks for outcome weighting, executed frames and the epoch sampler."""

import itertools
import unittest

import numpy as np
import torch

from experiments.outcome_action_head.data import candidate_group, candidate_weights
from experiments.outcome_action_head.train import feedback_indices, outcome_loss


class FeedbackTest(unittest.TestCase):
    def test_all_four_candidate_three_seed_outcomes(self):
        for bits in itertools.product((False, True), repeat=12):
            success = np.array(bits).reshape(3, 4)
            wins = success.sum(axis=0)
            gap = (max(wins) - min(wins)) / 3
            weighted = candidate_weights(success, "weighted")
            uniform = candidate_weights(success, "uniform")
            self.assertTrue(np.allclose(uniform, gap / 4))
            self.assertAlmostEqual(float(weighted.sum()), gap, places=6)
            self.assertTrue(np.array_equal(weighted > 0, wins > wins.mean()))
            if gap:
                positive = np.maximum(wins - wins.mean(), 0)
                self.assertTrue(np.allclose(weighted, gap * positive / positive.sum()))

    def test_only_selected_executed_frames_contribute(self):
        trials = [[dict(success=seed < wins, executed_candidate_steps=2 if seed == 0 and wins else 12)
                   for wins in (3, 2, 1, 0)] for seed in range(3)]
        value = dict(trials=trials, plans=np.zeros((4, 16, 7)), condition=np.zeros(1536))
        group, informative = candidate_group(value, "weighted")
        self.assertTrue(informative)
        weights = group["weights"].unsqueeze(0)
        coverage = group["coverage"].unsqueeze(0)
        torch.testing.assert_close(weights, torch.tensor([[0.75, 0.25, 0., 0.]]))
        expected = torch.tensor([0., 1., 1.] + [2/3] * 10 + [0.] * 3)
        torch.testing.assert_close(coverage[0, 0], expected)
        errors = torch.ones_like(coverage, requires_grad=True)
        loss = outcome_loss(errors, coverage, weights)
        self.assertAlmostEqual(loss.item(), 1., places=6)
        loss.backward()
        torch.testing.assert_close(errors.grad.sum(dim=-1), weights)
        self.assertTrue(torch.equal(errors.grad > 0, (coverage > 0) & (weights[..., None] > 0)))

    def test_balanced_replay_is_reproducible_on_resume(self):
        for count in (1, 153, 5101):
            order = feedback_indices(count, 5104, epoch=2)
            self.assertEqual(order, feedback_indices(count, 5104, epoch=2))
            self.assertEqual(len(order), 5104)
            self.assertEqual(set(order[:count]), set(range(count)))
            self.assertLessEqual(np.ptp(np.bincount(order)), 1)
        with self.assertRaises(ValueError):
            feedback_indices(0, 5104, epoch=2)


if __name__ == "__main__":
    unittest.main()
