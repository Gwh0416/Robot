"""Isolate environment workers and share a single frozen GPU policy."""

import multiprocessing as mp
from multiprocessing.connection import wait
import time
import traceback


def worker(pipe, cfg, factory):
    from eval_worker import RemotePolicy

    env = None
    try:
        env, run = factory(cfg)
        policy = RemotePolicy(pipe)
        pipe.send(dict(cmd="ready"))
        while (job := pipe.recv()) is not None:
            pipe.send(dict(cmd="result", value=run(policy, job)))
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


def collect(model, cfg, jobs, factory, num_workers, save):
    from evaluation_calvin import _fresh_model_slot, _load_model_slot, _reset_model_slot, _save_model_slot

    if not jobs:
        return
    ctx = mp.get_context("spawn")
    processes, active = {}, {}
    pending = iter(jobs)
    try:
        for _ in range(min(num_workers, len(jobs))):
            parent, child = ctx.Pipe()
            process = ctx.Process(target=worker, args=(child, cfg, factory))
            process.start()
            child.close()
            processes[parent] = process
        running = set(processes)
        while running:
            for pipe in wait(list(running), timeout=1):
                try:
                    message = pipe.recv()
                except EOFError as exc:
                    raise RuntimeError("A simulator exited without finishing its job") from exc
                cmd = message["cmd"]
                if cmd == "error":
                    raise RuntimeError(message["detail"])
                if cmd == "done":
                    running.remove(pipe)
                elif cmd in ("ready", "result"):
                    if cmd == "result":
                        result = message["value"]
                        job = active.pop(pipe)
                        if result["id"] != job["id"]:
                            raise RuntimeError("Simulator returned a different job")
                        result["policy_seconds"] = job["seconds"]
                        save(result)
                    item = next(pending, None)
                    if item is not None:
                        active[pipe] = dict(id=item["id"], seconds=0.,
                                            slot=_fresh_model_slot(model, item["policy_seed"]))
                    pipe.send(item)
                elif cmd == "reset_subtask":
                    _reset_model_slot(model, active[pipe]["slot"])
                    pipe.send(dict(ok=True))
                elif cmd == "step":
                    job = active[pipe]
                    _load_model_slot(model, job["slot"])
                    start = time.perf_counter()
                    action = model.step(message["obs"], message["lang"])
                    job["seconds"] += time.perf_counter() - start
                    _save_model_slot(model, job["slot"])
                    pipe.send(dict(action=action, policy_info=model.last_step_info))
                else:
                    raise RuntimeError(f"Unknown simulator request {cmd}")
            for pipe in running:
                if not processes[pipe].is_alive() and not pipe.poll():
                    raise RuntimeError("Simulator stopped unexpectedly; completed results are saved")
    finally:
        for pipe, process in processes.items():
            pipe.close()
            process.join(timeout=2)
            if process.is_alive():
                process.terminate()
                process.join(timeout=2)
