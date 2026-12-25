"""Run recovery inside the task-reset CALVIN rollout with a shared GPU policy."""

import multiprocessing as mp
from multiprocessing.connection import wait
from pathlib import Path
import time
import traceback

from evaluation_runtime import CALVIN_TASK_RESET_ROLLOUT, reset_environment, rollout, sequence_seed
from .policy import Recovery, task_family


def run_sequence(env, model, oracle, cfg, job):
    initial, tasks = job["sequence"]
    seed = sequence_seed(cfg["seed"], job["index"])
    reset_environment(env, initial, seed)
    records = []
    timings = dict(model=0.0, env=0.0, steps=0)
    scale = env.robot.max_rel_pos * env.robot.magic_scaling_factor_pos
    for task in tasks:
        recovery = Recovery(scale) if job["mode"] == "recovery" and task_family(task) else None
        steps = predictions = correction_steps = 0
        restarted = False

        def step(obs, language):
            nonlocal steps, predictions, correction_steps, restarted
            if recovery is not None:
                recovery.update(obs, steps)
                if recovery.actions:
                    steps += 1
                    correction_steps += 1
                    return recovery.actions.popleft()
                if recovery.event is not None and not restarted:
                    model.reset()
                    restarted = True
            action = model.step(obs, language)
            predictions += bool(model.last_step_info["replanned"])
            steps += 1
            return action

        success = rollout(env, step, oracle, task, timings, ep_len=cfg["ep_len"],
                          reset_fn=model.reset, protocol=CALVIN_TASK_RESET_ROLLOUT)
        event = None if recovery is None else recovery.event
        records.append(dict(task=task, success=success, steps=steps, predictions=predictions,
                            correction_steps=correction_steps, recovery=event))
        if not success:
            break
    return dict(index=job["index"], mode=job["mode"], completed=sum(row["success"] for row in records),
                steps=timings["steps"], predictions=sum(row["predictions"] for row in records),
                tasks=records, env_seconds=timings["env"])


def environment_worker(pipe, cfg):
    from eval_worker import RemotePolicy
    from evaluation_runtime import make_env
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    from threadpoolctl import threadpool_limits

    env = None
    try:
        with threadpool_limits(limits=1):
            env = make_env(Path(cfg["dataset_path"]), show_gui=False)
            oracle = instantiate(OmegaConf.load(cfg["task_config"]))
            policy = RemotePolicy(pipe)
            pipe.send(dict(cmd="ready"))
            while (job := pipe.recv()) is not None:
                result = run_sequence(env, policy, oracle, cfg, job)
                pipe.send(dict(cmd="result", value=result))
            pipe.send(dict(cmd="done"))
    except (BrokenPipeError, EOFError):
        pass
    except Exception:
        pipe.send(dict(cmd="error", detail=traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
            env.ownsPhysicsClient = False
        pipe.close()


def collect(model, cfg, jobs, num_workers, save_result):
    from evaluation_calvin import _fresh_model_slot, _load_model_slot, _reset_model_slot, _save_model_slot

    if not jobs:
        return
    ctx = mp.get_context("spawn")
    processes, active = {}, {}
    pending = iter(jobs)
    try:
        for _ in range(min(len(jobs), num_workers)):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=environment_worker, args=(child, cfg))
            process.start()
            child.close()
            processes[parent] = process
        running = set(processes)
        while running:
            for pipe in wait(list(running), timeout=1):
                try:
                    message = pipe.recv()
                except EOFError as exc:
                    raise RuntimeError("CALVIN worker disconnected; finished sequences are saved") from exc
                cmd = message["cmd"]
                if cmd == "error":
                    raise RuntimeError(message["detail"])
                if cmd == "done":
                    running.remove(pipe)
                elif cmd in ("ready", "result"):
                    if cmd == "result":
                        value = message["value"]
                        job = active.pop(pipe)
                        if (value["index"], value["mode"]) != (job["index"], job["mode"]):
                            raise RuntimeError("Worker returned a different CALVIN sequence")
                        value["policy_seconds"] = job["policy_seconds"]
                        save_result(value)
                    item = next(pending, None)
                    if item is not None:
                        seed = sequence_seed(cfg["seed"], item["index"])
                        active[pipe] = dict(index=item["index"], mode=item["mode"], policy_seconds=0.0,
                                            slot=_fresh_model_slot(model, seed))
                    pipe.send(item)
                elif cmd == "reset_subtask":
                    _reset_model_slot(model, active[pipe]["slot"])
                    pipe.send(dict(ok=True))
                elif cmd == "step":
                    job = active[pipe]
                    _load_model_slot(model, job["slot"])
                    started = time.perf_counter()
                    action = model.step(message["obs"], message["lang"])
                    job["policy_seconds"] += time.perf_counter() - started
                    _save_model_slot(model, job["slot"])
                    pipe.send(dict(action=action, policy_info=model.last_step_info))
                else:
                    raise RuntimeError(f"Unexpected worker command: {cmd}")
            for pipe in running:
                if not processes[pipe].is_alive() and not pipe.poll():
                    raise RuntimeError("CALVIN worker stopped unexpectedly")
    finally:
        for pipe, process in processes.items():
            pipe.close()
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
