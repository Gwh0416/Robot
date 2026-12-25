"""CPU regression checks for fixed-12 communication and legacy resume."""

from copy import deepcopy
import unittest

import numpy as np

from experiments.outcome_action_head import collect
from experiments.outcome_action_head.accelerated import Fixed12Chunks


class Environment:
    def __init__(self):
        self.cameras = ["static", "gripper"]
        self.steps = 0
        self.rendered = []

    def step(self, action):
        self.steps += 1
        if self.cameras:
            self.rendered.append(self.steps)
        return self.steps, 0, False, {"step": self.steps}


class ChunkTest(unittest.TestCase):
    def test_two_observations_per_replan_and_no_extra_steps(self):
        for limit in (1, 10, 11, 12, 13, 24, 29, 360):
            env = Environment()
            cameras = env.cameras
            requests = []
            commands = np.arange(360 * 7, dtype=np.float32).reshape(360, 7)

            def request(cmd, observations):
                self.assertEqual(cmd, "chunk")
                requests.append(observations)
                return commands[env.steps:env.steps + 12]

            for action, obs, info in Fixed12Chunks.steps(env, commands[:12], 360, request):
                self.assertIs(env.cameras, cameras)
                self.assertEqual(obs, info["step"])
                np.testing.assert_array_equal(action, commands[obs - 1])
                if obs == limit:
                    break
            self.assertEqual(env.steps, limit)
            self.assertEqual(requests, [[i - 1, i] for i in range(12, limit, 12)])
            self.assertEqual(env.rendered, [i for i in range(1, limit + 1) if i % 12 in (0, 11)])

    def test_cameras_restored_after_simulator_error(self):
        env = Environment()
        cameras = env.cameras

        def fail(action):
            self.assertFalse(env.cameras)
            raise RuntimeError("simulation interrupted")

        env.step = fail
        with self.assertRaisesRegex(RuntimeError, "simulation interrupted"):
            next(Fixed12Chunks.steps(env, np.zeros((12, 7)), 360, None))
        self.assertIs(env.cameras, cameras)

    def test_only_known_implementation_can_reuse_old_results(self):
        def signed(hashes):
            data = dict(code_sha256=hashes, config=dict(horizon=12), checkpoint_sha256="base",
                        sources=[dict(frame=123, future_seeds=[4, 5, 6])])
            return dict(data, identity=collect.key(data))

        old = signed({collect.COLLECTOR: sorted(collect.COMPATIBLE_COLLECTOR_SHA256)[0],
                      collect.ENGINE: collect.LEGACY_ENGINE_SHA256, "other.py": "same"})
        current = signed({collect.COLLECTOR: "new", collect.ENGINE: "new",
                          collect.ACCELERATOR: "new", "other.py": "same"})
        self.assertEqual(collect.resume_manifest(current, old), old)
        self.assertEqual(collect.resume_manifest(current, deepcopy(current)), current)
        for change in ({"checkpoint_sha256": "other"}, {"identity": "bad"},
                       {"config": dict(horizon=15)}, {"sources": []}):
            with self.assertRaises(ValueError):
                collect.resume_manifest(current, dict(old, **change))
        for name in (collect.COLLECTOR, collect.ENGINE, "other.py"):
            with self.assertRaises(ValueError):
                collect.resume_manifest(current, signed({**old["code_sha256"], name: "unknown"}))


if __name__ == "__main__":
    unittest.main()
