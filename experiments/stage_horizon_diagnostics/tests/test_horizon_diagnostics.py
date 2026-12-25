# 用途：独立诊断实验的动作等价、坐标换算、并行状态和JSON续跑回归检查。
"""Fixed execution + read-only stage0/1 suggestions, on the actual CPU Swin/DDPM path."""
import argparse
import copy
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

from experiments.stage_horizon_diagnostics.tests.support import tiny_agent, observation
from SwinModel.inference.autohorizon import AutoHorizonSelector
from experiments.stage_horizon_diagnostics.horizon_config import (
    HorizonConfig, add_horizon_arguments, horizon_overrides, resolve_horizon_config,
)
from experiments.stage_horizon_diagnostics.horizon_diagnostics import StageHorizonDiagnostics
from experiments.stage_horizon_diagnostics.horizon_diagnostic_stats import summarize_diagnostics
from experiments.stage_horizon_diagnostics.evaluate import _fresh_model_slot, _load_model_slot, _save_model_slot, _save_eval_cache, _load_eval_cache
from experiments.stage_horizon_diagnostics.runtime import SequenceTrace


def advice(horizon, valid=True):
    return dict(valid=valid, suggested_horizon=horizon, mean_entropy=0.5,
                full_coverage=horizon == 15, reason="bad map" if not valid else None)


class DiagnosticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_cli_config_and_old_cache_identities(self):
        parser = argparse.ArgumentParser()
        add_horizon_arguments(parser)
        args = parser.parse_args(["--horizon_mode", "fixed", "--horizon_diagnostics"])
        config = resolve_horizon_config(overrides=horizon_overrides(args))
        self.assertTrue(config.diagnostics)
        self.assertEqual(config.mode, "fixed")
        self.assertIsNone(HorizonConfig().cache_identity())
        identity = HorizonConfig(mode="autohorizon").cache_identity()
        self.assertNotIn("diagnostics", identity)
        self.assertEqual(identity["adapter_version"], "swin-encoder16-v1")
        self.assertNotEqual(config.cache_identity(), identity)
        checkpoint = {"execution_horizon_config": config.to_dict()}
        args = parser.parse_args(["--no-horizon_diagnostics"])
        self.assertFalse(resolve_horizon_config(checkpoint, horizon_overrides(args)).diagnostics)
        with self.assertRaises(ValueError):
            HorizonConfig(mode="autohorizon", diagnostics=True)

    def test_stage0_matches_existing_algorithm_and_hooks_are_removed(self):
        model = tiny_agent(diagnostics=True)
        probe = model.horizon_probe
        original = AutoHorizonSelector(HorizonConfig(mode="autohorizon"))
        net = model.actor["noise_pred_net"]
        sample, cond = torch.ones(1, 16, 7), torch.ones(1, 4)
        before = copy.deepcopy(net.state_dict())
        rng = torch.get_rng_state().clone()
        with torch.no_grad():
            expected = net(sample, 7, cond)
            with probe.capture(net, 2, 16):
                net(sample, 7, cond)
            self.assertTrue(all(not maps for maps in probe._maps.values()))
            with probe.capture(net, 3, 16), original.capture(net, 3, 16):
                actual = net(sample, 7, cond)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertTrue(torch.equal(rng, torch.get_rng_state()))
        result = probe.suggest(1)
        horizon, details = original.select(1)
        self.assertEqual(result["stage0"]["suggested_horizon"], horizon)
        for key, value in details.items():
            self.assertEqual(result["stage0"][key], value)
        self.assertTrue(result["stage1"]["valid"])
        self.assertTrue(all(not maps for maps in probe._maps.values()))
        with self.assertRaisesRegex(RuntimeError, "test failure"):
            with probe.capture(net, 3, 16):
                raise RuntimeError("test failure")
        for layer in net.enc_layers[:2]:
            for block in layer.blocks:
                self.assertFalse(block.attn.attn_drop._forward_pre_hooks)
        for name, value in net.state_dict().items():
            torch.testing.assert_close(value, before[name], rtol=0, atol=0)

    def test_coarse_prefix_mapping_and_threshold_units(self):
        for tokens, expected in ((1, 1), (4, 7), (8, 15)):
            probe = StageHorizonDiagnostics(HorizonConfig(diagnostics=True))
            probe._maps = {0: [torch.eye(16)[None]], 1: [torch.eye(8)[None]]}
            details = dict(n_forward=tokens, n_backward=1, full_coverage=tokens == 8)
            with patch("experiments.stage_horizon_diagnostics.horizon_diagnostics.bidirectional_horizon",
                       side_effect=[(6, {}), (tokens, details)]) as algorithm:
                result = probe.suggest(1)
            self.assertEqual(result["stage0"]["suggested_horizon"], 6)
            self.assertEqual(result["stage1"]["suggested_horizon"], expected)
            self.assertEqual(result["stage1"]["token_horizon"], tokens)
            self.assertEqual(algorithm.call_args_list[0].args[0].shape, (15, 15))
            self.assertEqual(algorithm.call_args_list[1].args[0].shape, (8, 8))
            self.assertEqual(algorithm.call_args_list[0].args[1].hold_threshold, 0.3)
            self.assertEqual(algorithm.call_args_list[1].args[1].hold_threshold, 0.15)

    def test_one_stage_can_be_invalid_without_hiding_the_other(self):
        probe = StageHorizonDiagnostics(HorizonConfig(diagnostics=True))
        probe._maps = {0: [torch.zeros(1, 16, 16)], 1: [torch.eye(8)[None]]}
        result = probe.suggest(1)
        self.assertFalse(result["stage0"]["valid"])
        self.assertIn("empty row", result["stage0"]["reason"])
        self.assertTrue(result["stage1"]["valid"])
        self.assertEqual(probe._maps, {0: [], 1: []})

    def test_recording_keeps_actions_rng_and_number_of_forwards_exact(self):
        from SwinModel.inference.transformer_agent import GPTAgent as OriginalAgent
        fixed, diagnostic = tiny_agent(), tiny_agent(diagnostics=True)
        # Compare the experimental reader to the restored production step, not just its own snapshot.
        fixed.step = types.MethodType(OriginalAgent.step, fixed)
        counts = {"fixed": 0, "diagnostic": 0}
        handles = []
        for label, model in (("fixed", fixed), ("diagnostic", diagnostic)):
            def count(module, inputs, output, label=label):
                counts[label] += 1
            handles.append(model.actor["noise_pred_net"].register_forward_hook(count))
        try:
            for index in range(25):
                a = fixed.step(observation(index), "task")
                b = diagnostic.step(observation(index), "task")
                np.testing.assert_array_equal(a, b)
                torch.testing.assert_close(fixed.action, diagnostic.action, rtol=0, atol=0)
                self.assertTrue(torch.equal(fixed.generator.get_state(), diagnostic.generator.get_state()))
                self.assertEqual(diagnostic.active_horizon, 12)
                self.assertEqual(diagnostic.last_step_info["replanned"], index % 12 == 0)
                if index % 12 == 0:
                    self.assertEqual(set(diagnostic.last_step_info["horizon_diagnostics"]), {"stage0", "stage1"})
                else:
                    self.assertNotIn("horizon_diagnostics", diagnostic.last_step_info)
        finally:
            for handle in handles:
                handle.remove()
        self.assertEqual(counts, {"fixed": 30, "diagnostic": 30})
        diagnostic.reset()
        self.assertIsNone(diagnostic.last_horizon_diagnostics)

    def test_independent_entry_defaults_and_production_imports(self):
        import sys
        import evaluation_calvin as production
        import evaluation_runtime as production_runtime
        from experiments.stage_horizon_diagnostics import evaluate as experimental
        captured = {}
        def capture(*args, **kwargs):
            captured.update(kwargs)
        with patch.object(sys, "argv", ["stage_diagnostics", "--num_sequences", "2"]), \
             patch.object(experimental, "eval_one_epoch_calvin", capture):
            experimental.main()
        self.assertEqual(captured["action_horizon"], 12)
        self.assertEqual(captured["num_sequences"], 2)
        self.assertEqual(captured["rollout_protocol"], "calvin_task_reset")
        self.assertEqual(captured["horizon_options"]["mode"], "fixed")
        self.assertTrue(captured["horizon_options"]["diagnostics"])
        self.assertNotIn("last_horizon_diagnostics", production.MODEL_SLOT_ATTRS)
        self.assertNotIn("diagnostics", production_runtime.SequenceTrace(None, 0, 0).horizon_stats)
        self.assertIsNot(experimental.SequenceTrace, production_runtime.SequenceTrace)
        self.assertNotEqual(experimental.EVAL_CACHE_DIR.resolve(), production.EVAL_CACHE_DIR.resolve())

    def test_interleaved_diagnostics_match_separate_environments(self):
        shared = tiny_agent(diagnostics=True)
        separate = [tiny_agent(diagnostics=True), tiny_agent(diagnostics=True)]
        slots = [_fresh_model_slot(shared, seed) for seed in (27, 92)]
        for model, seed in zip(separate, (27, 92)):
            model.reset(seed)
        for index in range(25):
            for worker in (1, 0):
                obs = observation(index + worker * 29)
                expected = separate[worker].step(obs, "task")
                _load_model_slot(shared, slots[worker])
                actual = shared.step(obs, "task")
                _save_model_slot(shared, slots[worker])
                np.testing.assert_array_equal(actual, expected)
                self.assertEqual(shared.last_step_info, separate[worker].last_step_info)

    def test_histograms_transitions_resets_and_invalid_advice(self):
        trace = SequenceTrace(None, 0, 1)
        for chunk, (a, b) in enumerate(zip((2, 15, 15, 2), (7, 7, 9, 15))):
            info = dict(replanned=True, chunk_id=chunk,
                        horizon_diagnostics={"stage0": advice(a), "stage1": advice(b)})
            trace.record({}, "task", np.zeros(7), info)
            trace.record({}, "task", np.zeros(7), {**info, "replanned": False})
        a, b = (trace.horizon_stats["diagnostics"][name] for name in ("stage0", "stage1"))
        self.assertEqual(a["horizon_histogram"], {"2": 2, "15": 2})
        self.assertEqual(a["transition_count"], 3)
        self.assertEqual(a["short_full_jump_count"], 2)
        self.assertEqual(a["large_jump_count_ge6"], 2)
        self.assertEqual(b["horizon_histogram"], {"7": 2, "9": 1, "15": 1})
        self.assertEqual(b["short_full_jump_count"], 0)
        self.assertEqual(b["large_jump_count_ge6"], 1)
        # Restarting the same task's chunk IDs must not produce an artificial 2->15 jump.
        trace.record({}, "task", np.zeros(7), dict(replanned=True, chunk_id=0,
                     horizon_diagnostics={"stage0": advice(15)}))
        self.assertEqual(a["transition_count"], 3)
        trace.record({}, "task", np.zeros(7), dict(replanned=True, chunk_id=1,
                     horizon_diagnostics={"stage0": advice(0, valid=False)}))
        trace.record({}, "task", np.zeros(7), dict(replanned=True, chunk_id=2,
                     horizon_diagnostics={"stage0": advice(2)}))
        self.assertEqual(a["invalid_chunks"], 1)
        self.assertEqual(a["transition_count"], 3)
        self.assertEqual(trace.steps, [])
        self.assertEqual(trace.horizon_stats["autohorizon_chunks"], 0)

    def test_json_resume_and_trace_store_advice_without_double_counting(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = SequenceTrace(directory, 0, 1)
            info = dict(replanned=True, chunk_id=0, selected_horizon=12,
                        horizon_diagnostics={"stage0": advice(2), "stage1": advice(9)})
            trace.record(observation(1), "task", np.zeros(7), info)
            trace.save(0)
            saved_trace = json.loads((Path(directory) / "sequence_0000.json").read_text())
            self.assertEqual(saved_trace["steps"][0]["policy_info"]["selected_horizon"], 12)
            self.assertEqual(saved_trace["steps"][0]["policy_info"]["horizon_diagnostics"], info["horizon_diagnostics"])
            path = Path(directory) / "results.json"
            meta = {"execution_horizon": HorizonConfig(diagnostics=True).cache_identity()}
            records = {0: trace.horizon_stats, 99: trace.horizon_stats}
            for _ in range(2):
                _save_eval_cache(path, meta, {0: 0}, {}, records)
            results, tasks, resumed = _load_eval_cache(path, meta)
            summary = json.loads(path.read_text())["horizon_diagnostics"]
            self.assertTrue(summary["stats_complete"])
            self.assertEqual(summary["recorded_sequences"], 1)
            self.assertEqual(summary["stages"]["stage0"]["horizon_histogram"], {"2": 1})
            self.assertEqual(summary["stages"]["stage1"]["mean_suggested_horizon"], 9)
            self.assertEqual(summary, summarize_diagnostics(results, resumed))
            self.assertNotIn(99, resumed)
            incomplete = summarize_diagnostics({0: 0, 1: 2}, resumed)
            self.assertFalse(incomplete["stats_complete"])
            self.assertEqual(incomplete["unrecorded_sequences"], 1)


if __name__ == "__main__":
    unittest.main()
