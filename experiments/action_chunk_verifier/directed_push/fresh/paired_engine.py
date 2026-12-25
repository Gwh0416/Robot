"""Replay paired push recoveries in CPU environments sharing one GPU policy."""
import hashlib
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import traceback

from ..diagnostics.route_probe import paths
from ..run import block_outcome, replay
from experiments.action_chunk_verifier.run import read
from experiments.denoising_horizon.node_io import fingerprint, sha256_file

import numpy as np


class PolicyClient:
    def __init__(self, pipe):
        self.pipe = pipe
        self.replanned = False

    def request(self, command, **data):
        self.pipe.send(dict(command=command, **data))
        return self.pipe.recv()

    def reset(self, seed):
        self.request("reset", seed=seed)

    def step(self, obs, language):
        result = self.request("step", obs=obs)
        self.replanned = result["replanned"]
        return result["action"]


def execute(env, policy, oracle, directory, row, cached, actions, future_seed, budget):
    _, obs, initial, _ = replay(env, directory, row, cached)
    rng_hash = policy.request("branch", seed=future_seed)
    task = row["task"]
    trace = hashlib.sha256()
    first_support, marks = None, {}
    for index in range(budget):
        predicted = policy.step(obs, task)
        if policy.replanned != (index % 12 == 0):
            raise RuntimeError(f"Fixed-12 replan schedule changed for {row['source_id']}")
        # Advance the same policy history and random stream for each variant.
        action = actions[index].copy() if index < len(actions) else predicted
        obs, _, _, info = env.step(action)
        step = index + 1
        state = block_outcome(initial, info, task)
        trace.update(bytes.fromhex(fingerprint((action, obs["robot_obs"], state))))
        if first_support is None and state["on_original_support"]:
            first_support = step
        if step in (12, 36):
            marks[step] = dict(step=step, **state)
        success = bool(oracle.get_task_info_for_set(initial, info, {task}))
        if success:
            break
    terminal = dict(step=step, **state)
    return dict(success=success, env_steps=step, executed_correction_steps=min(step, len(actions)),
                first_support_step=first_support, after_12=marks.get(12, terminal),
                after_36=marks.get(36, terminal), terminal=terminal, rng_sha256=rng_hash,
                trace_sha256=trace.hexdigest())


def run_anchor(env, policy, oracle, cfg, screen, row):
    directory = Path(cfg["collection_dir"])
    source = screen / f"{row['source_id']}.json"
    frame = directory / f"episode_{row['frame']:07d}.npz"
    if sha256_file(frame) != row["frame_sha256"] or sha256_file(source) != row["screen_sha256"]:
        raise ValueError(f"Screen input changed for {row['source_id']}")
    cached = read(source)
    _, _, initial, anchor = replay(env, directory, row, cached, model=policy)
    policy.request("checkpoint")
    scale = env.robot.max_rel_pos * env.robot.magic_scaling_factor_pos
    plans = {"fixed12": np.empty((0, 7), dtype=np.float32),
             "set_down12": np.asarray(cached["plan"], dtype=np.float32),
             "set_down36": paths(cached["checks"][-1], scale)["diagonal"]}
    budget = cfg["ep_len"] - row["phase"]
    anchor_measure = block_outcome(initial, anchor, row["task"])
    repeats = []
    for future_seed in row["future_seeds"]:
        results = {method: execute(env, policy, oracle, directory, row, cached, actions, future_seed, budget)
                   for method, actions in plans.items()}
        if len({result["rng_sha256"] for result in results.values()}) != 1:
            raise RuntimeError(f"Unmatched continuation RNG for {row['source_id']}")
        repeats.append(dict(seed=future_seed, methods=results))
    return dict(row=row, anchor=anchor_measure, replays=repeats)


def environment_worker(pipe, cfg, screen):
    from calvin_env.envs.play_table_env import get_env
    from evaluation_runtime import CAMERA_OBS_SPACE
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from threadpoolctl import threadpool_limits

    env = None
    try:
        with threadpool_limits(limits=1):
            env = get_env(Path(cfg["collection_dir"]), obs_space=CAMERA_OBS_SPACE, show_gui=False)
            oracle = instantiate(OmegaConf.load(cfg["task_config"]))
            policy = PolicyClient(pipe)
            pipe.send(dict(command="ready"))
            while (row := pipe.recv()) is not None:
                value = run_anchor(env, policy, oracle, cfg, screen, row)
                pipe.send(dict(command="result", value=value))
            pipe.send(dict(command="done"))
    except (EOFError, BrokenPipeError):
        pass
    except Exception:
        pipe.send(dict(command="error", detail=traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
            env.ownsPhysicsClient = False
        pipe.close()


def collect(cfg, screen, rows, workers, save_result):
    from evaluation_calvin import _fresh_model_slot, _load_model_slot, _save_model_slot
    from experiments.denoising_horizon.node_agent import restore_policy, snapshot_policy
    from experiments.multimodal_horizon.rollouts import runtime

    if not rows:
        return
    ctx = mp.get_context("spawn")
    processes, active = {}, {}
    pending = iter(rows)
    try:
        with runtime(cfg, collecting=False, with_env=False) as (model, _, _):
            for _ in range(min(workers, len(rows))):
                pipe, child = ctx.Pipe()
                process = ctx.Process(target=environment_worker, args=(child, cfg, screen))
                process.start()
                child.close()
                processes[pipe] = process
            running = set(processes)
            while running:
                for pipe in wait(list(running)):
                    try:
                        message = pipe.recv()
                    except EOFError as exc:
                        raise RuntimeError("A simulation worker exited before finishing its anchor") from exc
                    command = message["command"]
                    if command == "error":
                        raise RuntimeError(message["detail"])
                    if command == "done":
                        running.remove(pipe)
                        continue
                    if command in ("ready", "result"):
                        if command == "result":
                            value = message["value"]
                            if value["row"] != active.pop(pipe)["row"]:
                                raise RuntimeError("Simulation worker returned a different anchor")
                            save_result(value)
                        row = next(pending, None)
                        if row is not None:
                            active[pipe] = dict(row=row)
                        pipe.send(row)
                        continue

                    job = active[pipe]
                    reply = None
                    if command == "reset":
                        job["slot"] = _fresh_model_slot(model, message["seed"])
                    else:
                        _load_model_slot(model, job["slot"])
                        if command == "step":
                            action = model.step(message["obs"], job["row"]["task"])
                            reply = dict(action=action, replanned=bool(model.last_step_info["replanned"]))
                        elif command == "checkpoint":
                            if model.action_output_num != 0:
                                raise RuntimeError("Replay did not reach a fixed-12 boundary")
                            job["anchor_policy"] = snapshot_policy(model)
                        elif command == "branch":
                            restore_policy(model, job["anchor_policy"])
                            model.generator.manual_seed(message["seed"])
                            reply = fingerprint(model.generator.get_state())
                        else:
                            raise RuntimeError(f"Unknown worker command {command}")
                        _save_model_slot(model, job["slot"])
                    pipe.send(reply)
    finally:
        for pipe, process in processes.items():
            pipe.close()
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join()
