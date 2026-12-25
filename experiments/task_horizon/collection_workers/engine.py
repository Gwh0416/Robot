"""CPU environment workers sharing a single, slotted GPU policy."""
import hashlib
import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import time
import traceback


def environment_worker(pipe, cfg):
    # Do not import the policy/runtime modules in a simulation worker.
    import hydra
    from omegaconf import OmegaConf
    from threadpoolctl import threadpool_limits
    from calvin_env.envs.play_table_env import get_env
    from evaluation_runtime import CAMERA_OBS_SPACE
    from experiments.denoising_horizon.node_io import fingerprint
    from experiments.horizon_dataset.selection import key
    from experiments.multimodal_horizon.training_data import reset_recorded

    env = None
    try:
        with threadpool_limits(limits=1):
            env = get_env(Path(cfg["collection_dir"]), obs_space=CAMERA_OBS_SPACE, show_gui=False)
            oracle = hydra.utils.instantiate(OmegaConf.load(cfg["task_config"]))
            pipe.send({"cmd": "ready"})
            while True:
                job = pipe.recv()
                if job is None:
                    break
                row, repeat, horizon = job["row"], job["repeat"], job["horizon"]
                environment_seed = int(key((cfg["seed"], "environment", row["frame"]))[:8], 16)
                policy_seed = int(key((cfg["seed"], "whole_task", row["frame"], repeat))[:8], 16)
                reset_recorded(env, {"frame": row["frame"]}, environment_seed, Path(cfg["collection_dir"]))
                obs, start_info = env.get_obs(), env.get_info()
                initial_sha = fingerprint(obs)
                prefix, full_trace = [], hashlib.sha256()
                calls, model_wait_seconds, env_seconds = 0, 0.0, 0.0
                for step in range(cfg["ep_len"]):
                    started = time.perf_counter()
                    pipe.send(dict(cmd="step", obs=obs))
                    reply = pipe.recv()
                    model_wait_seconds += time.perf_counter() - started
                    action = reply["action"]
                    if reply["horizon"] != horizon:
                        raise RuntimeError("Shared GPU slot used another branch's horizon")
                    calls += int(reply["replanned"])
                    if step == 0:
                        vector, plan_sha = reply["vector"], reply["first_plan_sha256"]
                    started = time.perf_counter()
                    obs, _, _, info = env.step(action)
                    env_seconds += time.perf_counter() - started
                    full_trace.update(fingerprint((action, obs["robot_obs"], info)).encode())
                    if step < 9:
                        prefix.append(fingerprint((action, obs, info)))
                    success = bool(oracle.get_task_info_for_set(start_info, info, {row["first_task"]}))
                    if success:
                        break
                value = dict(start_id=row["start_id"], task=row["first_task"], repeat=repeat, horizon=horizon,
                    environment_seed=environment_seed, policy_seed=policy_seed, success=success,
                    steps=step + 1, predictions=calls, chunk_horizons={str(horizon): calls},
                    initial_obs_sha256=initial_sha, feature_sha256=fingerprint(vector), first_plan_sha256=plan_sha,
                    prefix_steps=len(prefix), prefix_sha256=fingerprint(prefix), trace_sha256=full_trace.hexdigest(),
                    env_seconds=env_seconds, model_wait_seconds=model_wait_seconds)
                pipe.send(dict(cmd="result", value=value, vector=vector))
            pipe.send({"cmd": "done"})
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


def execute(model, condition, cfg, jobs, num_workers, completed):
    from evaluation_calvin import _fresh_model_slot, _load_model_slot, _save_model_slot
    from experiments.denoising_horizon.node_io import fingerprint
    from experiments.horizon_dataset.run_dataset import ROOT
    from experiments.task_horizon.collection import seeds
    from experiments.task_horizon.features import feature_vector

    if not jobs:
        return
    if num_workers < 1:
        raise ValueError("num_workers must be positive")
    cfg = dict(cfg, task_config=str(ROOT / "calvin_models/conf/callbacks/rollout/tasks/new_playtable_tasks.yaml"))
    ctx = mp.get_context("spawn")
    pipes, processes, active = [], [], {}
    pending = iter(jobs)
    try:
        for _ in range(min(num_workers, len(jobs))):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=environment_worker, args=(child, cfg))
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
                    raise RuntimeError("Collection worker disconnected; completed branches are saved") from exc
                cmd = message["cmd"]
                if cmd in ("ready", "result"):
                    if cmd == "result":
                        job = active.pop(pipe)
                        value = message["value"]
                        if (value["start_id"], value["repeat"], value["horizon"]) != (
                                job["row"]["start_id"], job["repeat"], job["horizon"]):
                            raise RuntimeError("Worker result does not match its assigned branch")
                        value["model_seconds"] = job["model_seconds"]
                        completed(job["row"], job["repeat"], job["horizon"], value, message["vector"])
                    item = next(pending, None)
                    if item is None:
                        pipe.send(None)
                    else:
                        row, repeat, horizon = item
                        _, policy_seed = seeds(cfg, row, repeat)
                        model.action_horizon = horizon
                        slot = _fresh_model_slot(model, policy_seed)
                        active[pipe] = dict(row=row, repeat=repeat, horizon=horizon, slot=slot,
                                            steps=0, model_seconds=0.0)
                        pipe.send(dict(row=row, repeat=repeat, horizon=horizon))
                elif cmd == "step":
                    job = active[pipe]
                    _load_model_slot(model, job["slot"])
                    # This attribute is not included in the shared evaluator's slots.
                    model.action_horizon = job["horizon"]
                    replanned = model.action_output_num == 0
                    if job["steps"] == 0:
                        condition.clear()
                    started = time.perf_counter()
                    action = model.step(message["obs"], job["row"]["first_task"])
                    job["model_seconds"] += time.perf_counter() - started
                    reply = dict(action=action, horizon=model.active_horizon, replanned=replanned)
                    if job["steps"] == 0:
                        if len(condition) != 1:
                            raise RuntimeError("Missing fresh task-start condition")
                        reply.update(vector=feature_vector(condition[0], message["obs"]["robot_obs"],
                                                          job["row"]["first_task"], cfg["vocabulary"]),
                                     first_plan_sha256=fingerprint(model.action))
                    job["steps"] += 1
                    _save_model_slot(model, job["slot"])
                    pipe.send(reply)
                elif cmd == "done":
                    running.remove(pipe)
                elif cmd == "error":
                    raise RuntimeError(message["traceback"])
                else:
                    raise RuntimeError(f"Unexpected collection message: {cmd}")
            for pipe, process in zip(pipes, processes):
                if pipe in running and not process.is_alive() and not pipe.poll():
                    raise RuntimeError(f"Collection worker exited with code {process.exitcode}")
    finally:
        for pipe in pipes:
            pipe.close()
        for process in processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
