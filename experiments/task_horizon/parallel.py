"""One GPU policy, independent environment processes and task-horizon latches."""
import multiprocessing as mp
from multiprocessing.connection import wait
import time

from experiments.multimodal_horizon.parallel import environment_worker
from .policy import TaskPolicy


def evaluate_parallel(model, cfg, bundle, condition, sequences, pending, num_workers, completed):
    from evaluation_calvin import _fresh_model_slot, _load_model_slot, _save_model_slot, _reset_model_slot
    from experiments.horizon_dataset.run_dataset import ROOT

    ctx = mp.get_context("spawn")
    pipes, processes, active = [], [], {}
    jobs = iter(pending)
    try:
        for _ in range(min(num_workers, len(pending))):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=environment_worker,
                args=(child, cfg["dataset_path"],
                      str(ROOT / "calvin_models/conf/callbacks/rollout/tasks/new_playtable_tasks.yaml"),
                      cfg["closed_ep_len"], cfg["protocol"]))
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
                    raise RuntimeError("Worker disconnected; completed chains are saved") from exc
                command = message["cmd"]
                if command in ("ready", "result"):
                    if command == "result":
                        job = active.pop(pipe)
                        if (message["index"], message["mode"]) != (job["index"], job["mode"]):
                            raise RuntimeError("Worker returned a different job")
                        times = message["times"]
                        times["model_with_wait"], times["model"] = times["model"], job["model_seconds"]
                        completed(job["index"], job["mode"], message["score"], job["policy"], times)
                    item = next(jobs, None)
                    if item is None:
                        pipe.send(None)
                    else:
                        index, mode = item
                        model.action_horizon = 12
                        active[pipe] = dict(index=index, mode=mode, slot=_fresh_model_slot(model, index),
                            policy=TaskPolicy(model, bundle, condition, mode), model_seconds=0.0)
                        pipe.send(dict(index=index, mode=mode, sequence=sequences[index]))
                elif command == "reset_subtask":
                    job = active[pipe]
                    job["policy"].reset_task()
                    model.action_horizon = 12
                    _reset_model_slot(model, job["slot"])
                    pipe.send({"ok": True})
                elif command == "step":
                    job = active[pipe]
                    _load_model_slot(model, job["slot"])
                    started = time.perf_counter()
                    action = job["policy"].step(message["obs"], message["lang"])
                    job["model_seconds"] += time.perf_counter() - started
                    _save_model_slot(model, job["slot"])
                    pipe.send({"action": action})
                elif command == "done":
                    running.remove(pipe)
                elif command == "error":
                    raise RuntimeError(message["traceback"])
                else:
                    raise RuntimeError(f"Unexpected worker message: {command}")
            for pipe, process in zip(pipes, processes):
                if pipe in running and not process.is_alive() and not pipe.poll():
                    raise RuntimeError(f"Environment worker exited with code {process.exitcode}")
    finally:
        for pipe in pipes:
            pipe.close()
        for process in processes:
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
