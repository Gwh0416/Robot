# 用途：本实验的并行CALVIN环境worker，向主进程请求动作并回传诊断计数。
"""CALVIN environment process; the main process owns the shared GPU policy.

Requests carry the original global sequence index so seeds and cache results
do not depend on round-robin assignment, completion order, or resumed work.
"""
import traceback

import hydra
from omegaconf import OmegaConf

from .runtime import (
    LEGACY_ROLLOUT, SequenceTrace, evaluate_sequence, make_env, sequence_seed,
)


class RemotePolicy:
    def __init__(self, pipe):
        self.pipe = pipe
        self.last_step_info = None

    def step(self, obs, language):
        self.pipe.send({"cmd": "step", "obs": obs, "lang": language})
        response = self.pipe.recv()
        self.last_step_info = response.get("policy_info")
        return response["action"]

    def reset(self):
        self.last_step_info = None
        self.pipe.send({"cmd": "reset_subtask"})
        self.pipe.recv()


def env_worker(worker_id, sequences_chunk, dataset_path, task_cfg_path, pipe,
               show_gui, base_seed=0, ep_len=360, trace_dir=None,
               rollout_protocol=LEGACY_ROLLOUT):
    env = None
    try:
        env = make_env(dataset_path, show_gui)
        task_oracle = hydra.utils.instantiate(OmegaConf.load(task_cfg_path))
        policy = RemotePolicy(pipe)
        time_stats = {"model": 0.0, "env": 0.0, "steps": 0}
        task_stats = {}
        for sequence_index, (initial_state, eval_sequence) in sequences_chunk:
            seed = sequence_seed(base_seed, sequence_index)
            pipe.send({"cmd": "reset", "sequence_index": sequence_index})
            pipe.recv()
            trace = SequenceTrace(trace_dir, sequence_index, seed)
            result, task_stats = evaluate_sequence(
                env, policy.step, task_oracle, initial_state, eval_sequence,
                task_stats, seed, time_stats, ep_len, trace,
                reset_fn=policy.reset, protocol=rollout_protocol,
            )
            pipe.send({
                "cmd": "progress", "worker": worker_id,
                "sequence_index": sequence_index, "result": result,
                "task_stats": task_stats, "time_stats": time_stats,
                "horizon_stats": trace.horizon_stats,
            })
        pipe.send({"cmd": "done", "worker": worker_id})
    except Exception:
        pipe.send({"cmd": "error", "worker": worker_id, "traceback": traceback.format_exc()})
    finally:
        if env is not None:
            env.close()
            env.ownsPhysicsClient = False
        pipe.close()
