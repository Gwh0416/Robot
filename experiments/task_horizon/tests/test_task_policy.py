from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from experiments.task_horizon.policy import TaskPolicy
from experiments.task_horizon.collection import run_branch


class Head:
    def __init__(self):
        self.calls = 0

    def predict(self, vectors):
        self.calls += len(vectors)
        return np.array([[.2, -.1] if x[1536] == 0 else [-.1, .2] for x in vectors])


class Model:
    def __init__(self, condition):
        self.condition = condition
        self.action_horizon = 12
        self.action = np.zeros((16, 7), dtype=np.float32)
        self.reset()

    def reset(self, seed=None):
        self.action_output_num = 0
        self.active_horizon = self.action_horizon

    def step(self, obs, task):
        if self.action_output_num == 0:
            self.condition[:] = [np.full(1536, obs["robot_obs"][0], dtype=np.float32)]
            self.active_horizon = self.action_horizon
        self.last_horizon_decision = {"selected_horizon": self.active_horizon}
        self.last_step_info = {"selected_horizon": self.active_horizon}
        self.action_output_num = (self.action_output_num + 1) % self.active_horizon
        return np.zeros(7, dtype=np.float32)


def bundle():
    return dict(vocabulary=["task"], task_multimodal=dict(model=Head(), seen_tasks=["task"], margin=.02))


def obs(value=0):
    return {"robot_obs": np.full(15, value, dtype=np.float32)}


class TaskPolicyTest(unittest.TestCase):
    def test_select_once_and_reset_even_if_task_name_repeats(self):
        condition, weights = [], bundle()
        model = Model(condition)
        policy = TaskPolicy(model, weights, condition, "task_multimodal")
        for i in range(36):
            policy.step(obs(0 if i == 0 else 1), "task")
            self.assertEqual(model.active_horizon, 9)
        self.assertEqual(weights["task_multimodal"]["model"].calls, 1)
        self.assertEqual(policy.records[0]["predictions"], 4)
        policy.reset_task()
        model.reset()
        for i in range(31):
            policy.step(obs(1), "task")
            self.assertEqual(model.active_horizon, 15)
        self.assertEqual(weights["task_multimodal"]["model"].calls, 2)
        self.assertEqual([r["horizon"] for r in policy.records], [9, 15])
        self.assertEqual(policy.finish(1)[1]["predictions"], 3)

    def test_shared_model_does_not_share_horizon_latch(self):
        condition, weights = [], bundle()
        model = Model(condition)
        policies = [TaskPolicy(model, weights, condition, "task_multimodal") for _ in range(2)]
        slots = [dict(action_output_num=0, active_horizon=12) for _ in range(2)]
        for _ in range(30):
            for j in range(2):
                for name, value in slots[j].items():
                    setattr(model, name, value)
                policies[j].step(obs(j), "task")
                slots[j] = {name: getattr(model, name) for name in slots[j]}
        self.assertEqual([p.records[0]["horizon"] for p in policies], [9, 15])
        self.assertEqual([p.records[0]["predictions"] for p in policies], [4, 2])
        self.assertEqual(weights["task_multimodal"]["model"].calls, 2)

    def test_training_horizon_stays_fixed_after_first_chunk(self):
        class Env:
            def get_obs(self):
                return obs()
            def get_info(self):
                return {"steps": self.steps}
            def step(self, action):
                self.steps += 1
                return obs(), 0, False, self.get_info()
        env, condition = Env(), []
        model = Model(condition)
        oracle = SimpleNamespace(get_task_info_for_set=lambda start, info, tasks: info["steps"] >= 31)
        cfg = dict(seed=416, collection_dir="unused", vocabulary=["task"], ep_len=50)
        row = dict(frame=1, start_id="start", first_task="task")
        values = []
        with patch("experiments.task_horizon.collection.reset_recorded", side_effect=lambda *a: setattr(env, "steps", 0)):
            for h in (9, 12, 15):
                value, vector = run_branch(model, env, oracle, condition, cfg, row, 0, h)
                values.append(value)
                self.assertEqual(value["chunk_horizons"], {str(h): (31 + h - 1) // h})
                self.assertEqual(value["steps"], 31)
                self.assertTrue(value["success"])
        self.assertEqual(len({r["prefix_sha256"] for r in values}), 1)
        self.assertEqual(len({r["policy_seed"] for r in values}), 1)


if __name__ == "__main__":
    unittest.main()
