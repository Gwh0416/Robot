"""CPU simulation workers use one frozen GPU model with per-worker policy state."""
from collections import deque
from pathlib import Path
import hashlib
import multiprocessing as mp
from multiprocessing.connection import wait
import random
import time
import traceback


def run_source(env, oracle, pipe, cfg, row, chunk_policy=None):
    import numpy as np
    from experiments.denoising_horizon.node_io import fingerprint, sha256_file
    from experiments.multimodal_horizon.training_data import reset_recorded

    directory = Path(cfg["collection_dir"])
    frame = directory / f"episode_{row['frame']:07d}.npz"
    if sha256_file(frame) != row["frame_sha256"]:
        raise RuntimeError(f"Source frame changed: {frame}")
    task = row["task"]
    prefix = []
    history = deque(maxlen=12)

    def reset():
        reset_recorded(env, row, row["environment_seed"], directory)
        return env.get_obs(), env.get_info()

    def request(command, **fields):
        pipe.send(dict(cmd=command, **fields))
        return pipe.recv()

    def rng_hash():
        rng = env.np_random
        local = rng.bit_generator.state if hasattr(rng, "bit_generator") else rng.get_state()
        return fingerprint((random.getstate(), np.random.get_state(), local))

    obs, start_info = reset()
    info = start_info
    for step in range(row["phase"]):
        action = request("step", obs=obs)["action"]
        prefix.append(action.copy())
        history.append((obs["robot_obs"].copy(), action.copy()))
        obs, _, _, info = env.step(action)
        if oracle.get_task_info_for_set(start_info, info, {task}):
            return dict(row=row, status="ended_before_anchor", steps=step + 1)

    anchor = dict(obs=fingerprint(obs), info=fingerprint(info), start_info=fingerprint(start_info), rng=rng_hash())
    robot_obs = obs["robot_obs"].copy()
    proposal = request("propose", obs=obs)
    commands = proposal.pop("commands")
    budget = cfg["ep_len"] - row["phase"]

    def replay():
        current_obs, initial = reset()
        current_info = initial
        for action in prefix:
            current_obs, _, _, current_info = env.step(action.copy())
        restored = dict(obs=fingerprint(current_obs), info=fingerprint(current_info),
                        start_info=fingerprint(initial), rng=rng_hash())
        if restored != anchor:
            raise RuntimeError(f"{row['source_id']}: branch anchor or simulator RNG differs after replay")
        return current_obs, initial

    def native_steps(candidate, current_obs):
        for offset in range(budget):
            if offset == 0:
                action = commands[candidate, 0].copy()
            else:
                reply = request("step", obs=current_obs)
                action = reply["action"]
                expected_replan = offset % 12 == 0
                if reply["replanned"] != expected_replan:
                    raise RuntimeError("A branch did not follow fixed 12")
            if offset < 12:
                np.testing.assert_array_equal(action, commands[candidate, offset])
            current_obs, _, _, after = env.step(action)
            yield action, current_obs, after

    def execute(candidate, current_obs, initial, *, native=False):
        # Both paths use identical per-step tracing, task checks and stopping criteria.
        if chunk_policy is None or native:
            steps = native_steps(candidate, current_obs)
        else:
            steps = chunk_policy.steps(env, commands[candidate], budget, request)
        trace = hashlib.sha256()
        for offset, (action, current_obs, after) in enumerate(steps):
            trace.update(bytes.fromhex(fingerprint((action, current_obs["robot_obs"], after))))
            success = bool(oracle.get_task_info_for_set(initial, after, {task}))
            if success:
                break
        return dict(success=success, env_steps=offset + 1, later_predictions=offset // 12,
                    executed_candidate_steps=min(offset + 1, 12), trace_sha256=trace.hexdigest())

    def branch(candidate, future_seed):
        resumed_obs, initial = replay()
        restored = request("branch", candidate=candidate, future_seed=future_seed)
        return dict(execute(candidate, resumed_obs, initial), future_seed=future_seed,
                    future_rng_sha256=restored["future_rng_sha256"])

    validation = {}
    if row["pilot"]:
        reference = execute(0, obs, start_info, native=True)
        check = branch(0, None)
        if any(reference[key] != check[key] for key in reference):
            raise RuntimeError("Candidate 0 replay differs from native fixed-12 rollout")
        validation["native_replay"] = reference

    pairs = []
    for repeat, future_seed in enumerate(row["future_seeds"]):
        results = [branch(candidate, future_seed) for candidate in range(cfg["candidates"])]
        if len({v["future_rng_sha256"] for v in results}) != 1:
            raise RuntimeError("Candidates did not begin with the same continuation RNG")
        if row["pilot"] and repeat == 0:
            for candidate in reversed(range(cfg["candidates"])):
                if branch(candidate, future_seed) != results[candidate]:
                    raise RuntimeError("Repeated branch changed after candidate order was reversed")
            validation["reversed_order"] = True
        pairs.append(results)
    if len({pair[0]["future_rng_sha256"] for pair in pairs}) != len(pairs):
        raise RuntimeError("Continuation random streams are not distinct")

    return dict(row=row, status="complete", anchor=anchor, validation=validation, trials=pairs,
                robot_obs=robot_obs, history=[dict(robot_obs=state, action=action) for state, action in history],
                prefix_actions=prefix, **proposal)


def environment_worker(pipe, cfg, chunk_policy=None):
    env = None
    try:
        import hydra
        from omegaconf import OmegaConf
        from threadpoolctl import threadpool_limits
        from calvin_env.envs.play_table_env import get_env
        from evaluation_runtime import CAMERA_OBS_SPACE

        with threadpool_limits(limits=1):
            env = get_env(Path(cfg["collection_dir"]), obs_space=CAMERA_OBS_SPACE, show_gui=False)
            oracle = hydra.utils.instantiate(OmegaConf.load(cfg["task_config"]))
            pipe.send(dict(cmd="ready"))
            while (row := pipe.recv()) is not None:
                value = run_source(env, oracle, pipe, cfg, row, chunk_policy)
                pipe.send(dict(cmd="result", value=value))
            pipe.send(dict(cmd="done"))
    except (EOFError, BrokenPipeError):
        pass
    except BaseException:
        try:
            pipe.send(dict(cmd="error", traceback=traceback.format_exc()))
        except (EOFError, BrokenPipeError):
            pass
    finally:
        if env is not None:
            env.close()
            env.ownsPhysicsClient = False
        pipe.close()


def collect(cfg, rows, num_workers, save_result, *, chunk_policy=None):
    import torch
    from evaluation_calvin import _fresh_model_slot, _load_model_slot, _save_model_slot
    from experiments.denoising_horizon.node_agent import restore_policy, snapshot_policy
    from experiments.denoising_horizon.node_io import fingerprint
    from experiments.multimodal_horizon.rollouts import runtime
    from .proposals import Proposals

    if not rows:
        return
    ctx = mp.get_context("spawn")
    pipes, processes, active = [], [], {}
    pending = iter(rows)
    try:
        with runtime(cfg, collecting=False, with_env=False) as (model, _, __):
            if chunk_policy is not None:
                backend = chunk_policy.prepare(model)
            proposals = Proposals(model)
            for _ in range(min(num_workers, len(rows))):
                parent, child = ctx.Pipe()
                process = ctx.Process(target=environment_worker, args=(child, cfg, chunk_policy))
                process.start()
                child.close()
                pipes.append(parent)
                processes.append(process)
            running = set(pipes)
            while running:
                for pipe in wait(list(running), timeout=1):
                    try:
                        message = pipe.recv()
                    except EOFError as exc:
                        raise RuntimeError("Simulation worker disconnected. Completed sources remain saved.") from exc
                    cmd = message["cmd"]
                    if cmd in ("ready", "result"):
                        if cmd == "result":
                            job = active.pop(pipe)
                            result = message["value"]
                            if result["row"] != job["row"]:
                                raise RuntimeError("Worker returned a different source")
                            result["gpu_policy_seconds"] = job["seconds"]
                            if chunk_policy is not None:
                                result["collection_backend"] = backend
                            save_result(result)
                        row = next(pending, None)
                        if row is not None:
                            active[pipe] = dict(row=row, slot=_fresh_model_slot(model, row["policy_seed"]), seconds=0.0)
                        pipe.send(row)
                    elif cmd in ("step", "propose", "branch", "chunk"):
                        job = active[pipe]
                        _load_model_slot(model, job["slot"])
                        started = time.perf_counter()
                        if cmd == "step":
                            action = model.step(message["obs"], job["row"]["task"])
                            reply = dict(action=action, replanned=bool(model.last_step_info["replanned"]))
                        elif cmd == "chunk":
                            reply = chunk_policy.replan(model, job["row"]["task"], message["observations"])
                        elif cmd == "propose":
                            if "proposals" in job:
                                raise RuntimeError("A source requested more than one proposal set")
                            reply = proposals.sample(message["obs"], job["row"]["task"], job["row"]["alternative_seeds"])
                            job["proposals"] = reply["plans"]
                            job["snapshot"] = snapshot_policy(model)
                        else:
                            candidate = message["candidate"]
                            restore_policy(model, job["snapshot"])
                            model.action = torch.as_tensor(job["proposals"][candidate], device=model.device).clone()
                            if message["future_seed"] is not None:
                                model.generator.manual_seed(message["future_seed"])
                            reply = dict(future_rng_sha256=fingerprint(model.generator.get_state()))
                        job["seconds"] += time.perf_counter() - started
                        _save_model_slot(model, job["slot"])
                        pipe.send(reply)
                    elif cmd == "done":
                        running.remove(pipe)
                    elif cmd == "error":
                        raise RuntimeError(message["traceback"])
                    else:
                        raise RuntimeError(f"Unexpected worker message: {cmd}")
                for pipe, process in zip(pipes, processes):
                    if pipe in running and not process.is_alive() and not pipe.poll():
                        raise RuntimeError(f"Simulation worker stopped with exit code {process.exitcode}")
    finally:
        for pipe in pipes:
            pipe.close()
        for process in processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
