# 用途：本实验的CALVIN执行协议、轨迹与建议统计；环境worker无需导入torch。
"""Shared, worker-count independent CALVIN evaluation protocol.

Keep this module free of top-level torch imports: environment workers do not
need a CUDA context. The external calvin_env installation is left untouched.
"""
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from .horizon_diagnostic_stats import record_diagnostics


EVAL_PROTOCOL_VERSION = 2
LEGACY_ROLLOUT = "legacy"
CALVIN_TASK_RESET_ROLLOUT = "calvin_task_reset"
CAMERA_OBS_SPACE = {
    "rgb_obs": ["rgb_static", "rgb_gripper"],
    "depth_obs": ["depth_static", "depth_gripper"],
}


def sequence_seed(base_seed, sequence_index):
    """Use the original global sequence index, never a worker/local index."""
    return (int(base_seed) + int(sequence_index)) % (2 ** 32)


def validate_rollout_protocol(protocol):
    if protocol not in (LEGACY_ROLLOUT, CALVIN_TASK_RESET_ROLLOUT):
        raise ValueError(f"Unknown evaluation rollout protocol: {protocol}")


def configure_determinism(seed):
    # Must be set before the first CUDA operation, including model construction.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import torch

    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Use the same attention implementation for every interleaving.
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.use_deterministic_algorithms(True)


def make_env(dataset_path, show_gui=True):
    from calvin_env.envs.play_table_env import get_env

    # Tactile rendering is unused by this policy and has its own renderer/noise.
    return get_env(Path(dataset_path) / "validation", obs_space=CAMERA_OBS_SPACE, show_gui=show_gui)


def reset_environment(env, initial_state, seed):
    """Start each sequence from a fresh Bullet world and fresh scene objects.

    CALVIN reset() only teleports bodies: contact/solver state and Python state
    (e.g. Button.prev_is_pressed and MixedIK.is_using_IK_fast) can survive it.
    load() rebuilds these while retaining the connection and RGB-D cameras.
    """
    from calvin_agent.evaluation.utils import get_env_state_for_initial_condition

    random.seed(seed)
    np.random.seed(seed)
    env.seed(seed)
    # calvin_env.seed() replaces only env.np_random; scene keeps the old object.
    env.scene.np_random = env.np_random
    env.robot.gripper_action = 1
    env.load()
    # load() calls resetSimulation(), so configure physics AFTER rebuilding.
    env.p.setRealTimeSimulation(0, physicsClientId=env.cid)
    env.p.setTimeStep(1.0 / (env.action_repeat * env.control_freq), physicsClientId=env.cid)
    env.p.setPhysicsEngineParameter(deterministicOverlappingPairs=1, physicsClientId=env.cid)
    for camera in env.cameras:
        if hasattr(camera, "robot_uid"):
            camera.robot_uid = env.robot.robot_uid
    robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
    return env.reset(robot_obs=robot_obs, scene_obs=scene_obs)


class SequenceTrace:
    """Optional exact input/action fingerprints for comparing evaluation runs."""
    def __init__(self, directory, sequence_index, seed):
        self.directory = Path(directory) if directory is not None else None
        self.sequence_index = sequence_index
        self.seed = seed
        self.steps = []
        # Small counters are collected even when detailed tracing is disabled.
        self.horizon_stats = {"autohorizon_chunks": 0, "fallback_count": 0, "fallback_reasons": {}}
        self._previous_horizon_suggestions = {}

    def record(self, obs, language, action, policy_info=None):
        if (policy_info or {}).get("horizon_diagnostics"):
            record_diagnostics(self.horizon_stats.setdefault("diagnostics", {}),
                               self._previous_horizon_suggestions, policy_info, language)
        decision = (policy_info or {}).get("decision") or {}
        if (policy_info or {}).get("replanned") and decision.get("mode") == "autohorizon":
            self.horizon_stats["autohorizon_chunks"] += 1
            if decision.get("fallback"):
                self.horizon_stats["fallback_count"] += 1
                reasons = self.horizon_stats["fallback_reasons"]
                reason = decision.get("reason") or "unknown"
                reasons[reason] = reasons.get(reason, 0) + 1
        if self.directory is None:
            return
        digest = hashlib.sha256()

        def update(value):
            if isinstance(value, dict):
                for key in sorted(value):
                    digest.update(key.encode("utf-8"))
                    update(value[key])
            else:
                array = np.asarray(value)
                digest.update(str((array.shape, array.dtype.str)).encode("ascii"))
                digest.update(array.tobytes())

        update(obs)
        self.steps.append({
            "task": language,
            "obs_sha256": digest.hexdigest(),
            "action_sha256": hashlib.sha256(np.asarray(action).tobytes()).hexdigest(),
            "action": np.asarray(action).tolist(),
        })
        if policy_info is not None:
            self.steps[-1]["policy_info"] = policy_info

    def save(self, result):
        if self.directory is None:
            return
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / f"sequence_{self.sequence_index:04d}.json"
        blob = {"sequence_index": self.sequence_index, "seed": self.seed,
                "result": result, "steps": self.steps, "horizon_stats": self.horizon_stats}
        temporary = path.with_suffix(".tmp")
        temporary.write_text(json.dumps(blob, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(temporary, path)


def rollout(env, step_fn, task_oracle, subtask, time_stats, ep_len=360, trace=None,
            reset_fn=None, protocol=LEGACY_ROLLOUT):
    """Shared local/Pipe rollout; legacy behavior remains the default."""
    validate_rollout_protocol(protocol)
    obs = env.get_obs()
    if protocol == CALVIN_TASK_RESET_ROLLOUT:
        if reset_fn is None:
            raise ValueError("calvin_task_reset requires a policy reset callback")
        # Clear observations/actions only. Do not reset the environment or RNG.
        reset_fn()
    start_info = env.get_info()

    def infer(observation):
        action = step_fn(observation, subtask)
        if trace is not None:
            policy = getattr(step_fn, "__self__", None)
            trace.record(observation, subtask, action, getattr(policy, "last_step_info", None))
        return action

    for _ in range(ep_len):
        t0 = time.perf_counter()
        action = infer(obs)
        t1 = time.perf_counter()
        obs, _, _, current_info = env.step(action)
        t2 = time.perf_counter()
        time_stats["model"] += t1 - t0
        time_stats["env"] += t2 - t1
        time_stats["steps"] += 1
        if task_oracle.get_task_info_for_set(start_info, current_info, {subtask}):
            if protocol == LEGACY_ROLLOUT and "move_slider" in subtask:
                # Preserve the existing protocol's env.step -> inference order.
                for _ in range(10):
                    obs, _, _, current_info = env.step(action)
                    action = infer(obs)
            return True
    return False


def evaluate_sequence(env, step_fn, task_oracle, initial_state, eval_sequence,
                      task_stats, seed, time_stats, ep_len=360, trace=None,
                      reset_fn=None, protocol=LEGACY_ROLLOUT):
    validate_rollout_protocol(protocol)
    reset_environment(env, initial_state, seed)
    result = 0
    for subtask in eval_sequence:
        success = rollout(env, step_fn, task_oracle, subtask, time_stats, ep_len, trace,
                          reset_fn=reset_fn, protocol=protocol)
        stat = task_stats.setdefault(subtask.strip(), {"nums": 0, "success_nums": 0})
        stat["nums"] += 1
        if not success:
            break
        stat["success_nums"] += 1
        result += 1
    if trace is not None:
        trace.save(result)
    return result, task_stats
