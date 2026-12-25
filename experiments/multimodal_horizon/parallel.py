# 用途：独立环境进程并行仿真，主进程共享一份 GPU 模型并隔离每条序列的缓存和随机流。
import multiprocessing as mp
from multiprocessing.connection import wait
import time
import traceback


def environment_worker(pipe, dataset_path, task_cfg_path, ep_len, protocol):
    from eval_worker import RemotePolicy
    from evaluation_runtime import evaluate_sequence, make_env
    import hydra
    from omegaconf import OmegaConf
    from threadpoolctl import threadpool_limits

    env = None
    try:
        with threadpool_limits(limits=1):
            env = make_env(dataset_path, show_gui=False)
            oracle = hydra.utils.instantiate(OmegaConf.load(task_cfg_path))
            policy = RemotePolicy(pipe)
            pipe.send({"cmd": "ready"})
            while True:
                job = pipe.recv()
                if job is None:
                    break
                initial, tasks = job["sequence"]
                times = dict(model=0.0, env=0.0, steps=0)
                score, _ = evaluate_sequence(env, policy.step, oracle, initial, tasks, {},
                                             job["index"], times, ep_len, reset_fn=policy.reset, protocol=protocol)
                pipe.send(dict(cmd="result", index=job["index"], mode=job["mode"], score=score, times=times))
            pipe.send({"cmd": "done"})
    except (EOFError, BrokenPipeError):
        pass  # Parent already closed after interruption or another worker failure.
    except Exception:
        pipe.send(dict(cmd="error", traceback=traceback.format_exc()))
    finally:
        if env is not None:
            env.close()
            env.ownsPhysicsClient = False
        pipe.close()


def evaluate_parallel(model, cfg, selector, condition, sequences, pending, num_workers, completed):
    from evaluation_calvin import _fresh_model_slot, _load_model_slot, _save_model_slot, _reset_model_slot
    from experiments.horizon_dataset.run_dataset import ROOT
    from .rollouts import ChunkPolicy

    count = min(num_workers, len(pending))
    ctx = mp.get_context("spawn")
    pipes, processes = [], []
    jobs = iter(pending)
    active = {}
    try:
        for _ in range(count):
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
            ready = wait(list(running), timeout=1)
            for pipe in ready:
                try:
                    message = pipe.recv()
                except EOFError as exc:
                    raise RuntimeError("Environment worker disconnected; completed sequences are saved") from exc
                command = message["cmd"]
                if command in ("ready", "result"):
                    if command == "result":
                        job = active.pop(pipe)
                        if (message["index"], message["mode"]) != (job["index"], job["mode"]):
                            raise RuntimeError("Worker result does not match its assigned sequence")
                        times = message["times"]
                        times["model_with_wait"] = times["model"]
                        times["model"] = job["model_seconds"]
                        completed(job["index"], job["mode"], message["score"], job["policy"].histogram, times)
                    item = next(jobs, None)
                    if item is None:
                        pipe.send(None)
                    else:
                        index, mode = item
                        active[pipe] = dict(index=index, mode=mode, slot=_fresh_model_slot(model, index),
                                            policy=ChunkPolicy(model, selector, condition, mode), model_seconds=0.0)
                        pipe.send(dict(index=index, mode=mode, sequence=sequences[index]))
                elif command == "reset_subtask":
                    _reset_model_slot(model, active[pipe]["slot"])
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
                    raise RuntimeError(f"Unexpected worker command: {command}")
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
