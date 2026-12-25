"""CPU regression checks; run: python -m unittest discover -s tests -p test_autohorizon.py."""
import argparse
from contextlib import nullcontext
import copy
import json
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from SwinModel.inference.autohorizon import (
    AutoHorizonSelector, bidirectional_horizon, restore_window_attention,
)
from SwinModel.inference.horizon_config import (
    HorizonConfig, add_horizon_arguments, horizon_overrides,
    resolve_horizon_config, resolve_vision_encoder,
)
from SwinModel.inference.transformer_agent import GPTAgent
from SwinModel.models.diffusion.diffusion_modules_Swin import ConditionalSwinUnet1D
from evaluation_calvin import (
    _fresh_model_slot, _load_model_slot, _save_model_slot, _eval_cache_meta,
    _load_eval_cache, _save_eval_cache, _summarize_horizon_stats,
)
from evaluation_runtime import SequenceTrace


class TinyFusion(nn.Module):
    def forward(self, rgb, gripper, depth, depth_gripper, language):
        return language + rgb.mean((1, 2, 3, 4)).unsqueeze(-1)


def tiny_agent(mode="fixed", horizon=12):
    """Use the real step, DDPM and Swin code without loading CLIP or CUDA."""
    model = GPTAgent.__new__(GPTAgent)
    model.device = torch.device("cpu")
    model.obs_horizon, model.pred_horizon, model.action_horizon = 2, 16, horizon
    model.speed_factor = 1.0
    model.horizon_config = HorizonConfig(mode=mode)
    model.horizon_selector = AutoHorizonSelector(model.horizon_config) if mode == "autohorizon" else None
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        denoiser = ConditionalSwinUnet1D(
            input_dim=7, global_cond_dim=4, diffusion_step_embed_dim=8,
            embed_dim=8, depths=[2, 2, 2], num_heads=[2, 2, 2],
            window_size=8, drop_path_rate=0.1,
        )
    model.actor = nn.ModuleDict({
        "noise_pred_net": denoiser, "modality_fusioner": TinyFusion(),
        "language_connecter": nn.Identity(),
    }).eval()
    model.image_processor = lambda image: torch.from_numpy(np.array(image, copy=True)).permute(2, 0, 1).float() / 255
    model.text_feat_cache = {"task": torch.ones(1, 4)}
    model.num_diffusion_iters = 10
    model.noise_scheduler = DDPMScheduler(num_train_timesteps=10, beta_schedule="squaredcos_cap_v2",
                                          clip_sample=True, prediction_type="epsilon")
    for name in ("rgb_statics", "rgb_grippers", "depth_statics", "depth_grippers"):
        setattr(model, name, torch.zeros(1, 2, 3, 4, 4))
    _load_model_slot(model, _fresh_model_slot(model, seed=11))
    return model


def observation(index):
    rgb = np.full((4, 4, 3), index % 255, dtype=np.uint8)
    depth = np.full((4, 4), index % 255, dtype=np.uint8)
    return {"rgb_obs": {"rgb_static": rgb, "rgb_gripper": rgb},
            "depth_obs": {"depth_static": depth, "depth_gripper": depth}}


class KnownSelector:
    def __init__(self, horizons):
        self.horizons = iter(horizons)

    def begin_chunk(self):
        pass

    def capture(self, *args):
        return nullcontext()

    def select(self, start_index):
        assert start_index == 1
        result = next(self.horizons)
        if isinstance(result, Exception):
            raise result
        return result, {}


class HorizonTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_config_overrides_and_old_checkpoint(self):
        parser = argparse.ArgumentParser()
        add_horizon_arguments(parser)
        empty = horizon_overrides(parser.parse_args([]))
        self.assertEqual(resolve_horizon_config({}, empty).mode, "fixed")
        checkpoint = {"execution_horizon_config": HorizonConfig(mode="autohorizon", attention_step=5).to_dict()}
        self.assertEqual(resolve_horizon_config(checkpoint, empty).attention_step, 5)
        explicit = horizon_overrides(parser.parse_args(["--horizon_mode", "fixed"]))
        self.assertEqual(resolve_horizon_config(checkpoint, explicit).mode, "fixed")
        for kwargs in ({"attention_step": 0}, {"attention_step": 11}, {"hold_threshold": float("nan")},
                       {"entropy_quantile": 0}, {"mode": "bad"}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                HorizonConfig(**kwargs)

    def test_backbone_detection(self):
        for patch in (16, 32):
            checkpoint = {"model_state_dict": {"_forward_module.modality_fusioner.vision_encoder.conv1.weight":
                                                torch.empty(1, 3, patch, patch)}}
            self.assertEqual(resolve_vision_encoder(checkpoint), f"ViT-B-{patch}")
            with self.assertRaises(ValueError):
                resolve_vision_encoder(checkpoint, f"ViT-B-{48 - patch}")

    def test_algorithm_edges_and_conventions(self):
        self.assertEqual(bidirectional_horizon(torch.ones(1, 1))[0], 1)
        first_anchor = torch.zeros(5, 5)
        first_anchor[:, 0] = 1
        self.assertEqual(bidirectional_horizon(first_anchor)[0], 1)
        self.assertEqual(bidirectional_horizon(first_anchor, HorizonConfig(variant="paper"))[0], 5)
        self.assertEqual(bidirectional_horizon(torch.eye(5))[0], 5)
        for invalid in (torch.zeros(3, 3), torch.ones(2, 3), torch.full((3, 3), float("nan")), -torch.eye(3)):
            with self.assertRaises(ValueError):
                bidirectional_horizon(invalid)
        for seed in range(10):
            values = torch.rand(15, 15, generator=torch.Generator().manual_seed(seed))
            horizon, details = bidirectional_horizon(values)
            self.assertTrue(1 <= horizon <= 15)
            json.dumps(details, allow_nan=False)
            self.assertEqual(horizon, bidirectional_horizon(values * 123)[0])

    def test_window_positions_shift_padding_and_batch(self):
        for length, shift in ((16, 0), (16, 4), (12, 4)):
            maps = torch.arange(4 * 2 * 8 * 8, dtype=torch.float32).reshape(4, 2, 8, 8)
            actual = restore_window_attention(maps, length, shift)
            expected = torch.zeros(2, length, length)
            for batch in range(2):
                for window in range(2):
                    for i in range(8):
                        for j in range(8):
                            row, col = (window * 8 + i + shift) % 16, (window * 8 + j + shift) % 16
                            if row < length and col < length:
                                expected[batch, row, col] = maps[batch * 2 + window, :, i, j].mean()
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_hooks_leave_forward_and_rng_unchanged(self):
        agent = tiny_agent("autohorizon")
        net, selector = agent.actor["noise_pred_net"], agent.horizon_selector
        sample, cond = torch.ones(1, 16, 7), torch.ones(1, 4)
        state = copy.deepcopy(net.state_dict())
        rng = torch.get_rng_state().clone()
        with torch.no_grad():
            expected = net(sample, 7, cond)
            with selector.capture(net, 2, 16):
                net(sample, 7, cond)
            self.assertEqual(len(selector._maps), 0)
            with selector.capture(net, 3, 16):
                actual = net(sample, 7, cond)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(torch.get_rng_state(), rng))
        self.assertEqual(len(selector._maps), 2)
        horizon, _ = selector.select(1)
        self.assertTrue(1 <= horizon <= 15)
        self.assertEqual(selector._maps, [])
        for name, value in net.state_dict().items():
            torch.testing.assert_close(value, state[name], rtol=0, atol=0)
        with self.assertRaisesRegex(RuntimeError, "test error"):
            with selector.capture(net, 3, 16):
                raise RuntimeError("test error")
        for block in net.enc_layers[0].blocks:
            self.assertFalse(block.attn.attn_drop._forward_pre_hooks)

    def test_dynamic_replanning_and_last_valid_index(self):
        model = tiny_agent("autohorizon")
        model.horizon_selector = KnownSelector([6, 15, 1])
        decisions = []
        for i in range(22):
            model.step(observation(i), "task")
            decisions.append(model.last_step_info)
        self.assertEqual([i for i, d in enumerate(decisions) if d["replanned"]], [0, 6, 21])
        self.assertEqual(decisions[20]["prediction_index"], 15)
        self.assertEqual(decisions[21]["prediction_index"], 1)
        self.assertEqual(decisions[21]["chunk_id"], 2)
        model.reset()
        self.assertIsNone(model.last_step_info)
        self.assertEqual(model.chunk_id, -1)

    def test_invalid_attention_falls_back_and_is_recorded(self):
        model = tiny_agent("autohorizon", horizon=12)
        model.horizon_selector = KnownSelector([ValueError("empty attention")])
        with self.assertLogs("SwinModel.inference.transformer_agent", level="WARNING") as logs:
            model.step(observation(1), "task")
        self.assertEqual(model.active_horizon, 12)
        self.assertTrue(model.last_horizon_decision["fallback"])
        self.assertIn("fixed_horizon=12", logs.output[0])
        self.assertIn("empty attention", logs.output[0])

    def test_fixed_and_attention_produce_same_action_chunk(self):
        fixed, adaptive = tiny_agent(), tiny_agent("autohorizon")
        a, b = fixed.step(observation(0), "task"), adaptive.step(observation(0), "task")
        np.testing.assert_array_equal(a, b)
        torch.testing.assert_close(fixed.action, adaptive.action, rtol=0, atol=0)
        self.assertTrue(torch.equal(fixed.generator.get_state(), adaptive.generator.get_state()))

    def test_fallback_counts_chunks_without_trace_and_logs_each_failure(self):
        model = tiny_agent("autohorizon", horizon=12)
        model.horizon_selector = KnownSelector([ValueError("invalid attention"),
                                              ValueError("invalid attention"), 3])
        trace = SequenceTrace(None, 0, 11)
        with self.assertLogs("SwinModel.inference.transformer_agent", level="WARNING") as logs:
            for index in range(25):
                obs = observation(index)
                action = model.step(obs, "task")
                trace.record(obs, "task", action, model.last_step_info)
        self.assertEqual(len(logs.output), 2)  # Repeated identical causes must still log.
        self.assertEqual(trace.horizon_stats, {"autohorizon_chunks": 3, "fallback_count": 2,
                                             "fallback_reasons": {"invalid attention": 2}})
        self.assertEqual(trace.steps, [])  # No images/hashes/actions retained when tracing is off.
        model.reset()
        model.horizon_selector = KnownSelector([3])
        action = model.step(observation(26), "task")
        trace.record(observation(26), "task", action, model.last_step_info)
        self.assertEqual(trace.horizon_stats["autohorizon_chunks"], 4)  # chunk_id resets per subtask.

    def test_remote_policy_reports_same_counts_without_trace(self):
        from eval_worker import RemotePolicy
        info = dict(replanned=True, decision=dict(mode="autohorizon", fallback=True, reason="bad map"))
        pipe = unittest.mock.Mock()
        pipe.recv.side_effect = [{"action": np.zeros(7), "policy_info": info},
                                 {"action": np.ones(7), "policy_info": {"replanned": False}}]
        remote = RemotePolicy(pipe)
        local_trace, remote_trace = SequenceTrace(None, 0, 1), SequenceTrace(None, 0, 1)
        for decision in (info, {"replanned": False}):
            obs = observation(0)
            action = remote.step(obs, "task")
            remote_trace.record(obs, "task", action, remote.last_step_info)
            local_trace.record(obs, "task", action, decision)
        self.assertEqual(local_trace.horizon_stats, remote_trace.horizon_stats)
        self.assertEqual(remote_trace.horizon_stats["fallback_count"], 1)

    def test_fallback_cache_resume_counts_completed_sequences_once(self):
        from pathlib import Path
        a = dict(autohorizon_chunks=3, fallback_count=2, fallback_reasons={"bad map": 2})
        b = dict(autohorizon_chunks=5, fallback_count=1, fallback_reasons={"no map": 1})
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            meta = dict(num_sequences=2, execution_horizon={"mode": "autohorizon"})
            _save_eval_cache(path, meta, {0: 2}, {}, {0: a, 1: b})  # Ignore unfinished worker 1.
            saved = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(saved["horizon_stats"]["fallback_count"], 2)
            self.assertEqual(set(saved["horizon_stats_by_sequence"]), {"0"})
            results, tasks, stats = _load_eval_cache(path, meta)
            results[1], stats[1] = 4, b
            for _ in range(2):  # Repeated save/progress must replace, never accumulate twice.
                _save_eval_cache(path, meta, results, tasks, stats)
            saved = json.loads(path.read_text(encoding="utf-8"))
            summary = saved["horizon_stats"]
            self.assertEqual(summary["fallback_count"], 3)
            self.assertEqual(summary["autohorizon_chunks"], 8)
            self.assertEqual(summary["fallback_rate"], 3 / 8)
            self.assertEqual(summary["fallback_reasons"], {"bad map": 2, "no map": 1})
            self.assertTrue(summary["stats_complete"])
            self.assertEqual(_load_eval_cache(path, {"num_sequences": 3}), ({}, {}, {}))

    def test_old_cache_marks_unknown_fallback_history(self):
        from pathlib import Path
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "results.json"
            path.write_text(json.dumps(dict(meta={}, results={"0": 4}, task_stats={})), encoding="utf-8")
            results, tasks, stats = _load_eval_cache(path, {})
            self.assertEqual(results, {0: 4})
            self.assertEqual(stats, {})
            summary = _summarize_horizon_stats(results, stats)
            self.assertEqual(summary["unrecorded_sequences"], 1)
            self.assertFalse(summary["stats_complete"])
            self.assertEqual(_load_eval_cache(Path(directory) / "missing.json", {}), ({}, {}, {}))

    def test_interleaved_workers_match_isolated_execution(self):
        shared = tiny_agent("autohorizon")
        independent = [tiny_agent("autohorizon"), tiny_agent("autohorizon")]
        seeds = [21, 87]
        slots = [_fresh_model_slot(shared, seed) for seed in seeds]
        for model, seed in zip(independent, seeds):
            model.reset(seed)
        for i in range(20):
            for worker in (1, 0):
                obs = observation(i + worker * 31)
                expected = independent[worker].step(obs, "task")
                _load_model_slot(shared, slots[worker])
                actual = shared.step(obs, "task")
                _save_model_slot(shared, slots[worker])
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(shared.last_step_info, independent[worker].last_step_info)
                self.assertTrue(torch.equal(shared.generator.get_state(), independent[worker].generator.get_state()))

    def test_cache_and_trace_identify_selected_mode(self):
        with tempfile.TemporaryDirectory() as directory:
            from pathlib import Path
            checkpoint = Path(directory) / "weights.pt"
            checkpoint.write_bytes(b"test")
            kwargs = dict(ckpt_path=str(checkpoint), dataset_path=directory, num_sequences=1,
                          speed_factor=1, fusion_mode="gated_cross_attention")
            with patch("evaluation_calvin._load_or_cache_sequences", return_value=[[{}, ["task"]]]):
                old = _eval_cache_meta(**kwargs)
                fixed = _eval_cache_meta(**kwargs, execution_horizon=HorizonConfig().cache_identity())
                auto = _eval_cache_meta(**kwargs, execution_horizon=HorizonConfig(mode="autohorizon").cache_identity())
            self.assertEqual(old, fixed)
            self.assertNotEqual(fixed, auto)
            trace = SequenceTrace(directory, 0, 1)
            info = dict(selected_horizon=6, replanned=True, chunk_id=0)
            trace.record(observation(0), "task", np.zeros(7), info)
            trace.save(0)
            saved = json.loads((Path(directory) / "sequence_0000.json").read_text())
            self.assertEqual(saved["steps"][0]["policy_info"], info)


if __name__ == "__main__":
    unittest.main()
