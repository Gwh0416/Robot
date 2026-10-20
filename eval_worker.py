"""CALVIN 并行评测的环境 worker 进程。

与主进程（模型服务器）通过 Pipe 通信：
- worker 负责环境仿真、任务成功判定、统计汇总；
- 每步把 obs 发给主进程换取 action，环境计算完全并行，模型在主进程串行服务。

协议（worker -> server）:
    {"cmd": "reset"}                              序列开始，请求清空该 worker 的模型推理状态
    {"cmd": "step", "obs": ..., "lang": ...}      请求一步动作
    {"cmd": "progress", ...}                      每条序列结束汇报
    {"cmd": "done", ...}                          自己的序列块全部跑完
协议（server -> worker）:
    {"ok": True} / {"action": ndarray}
"""
import time
import traceback
from pathlib import Path

import hydra
import numpy as np
from omegaconf import OmegaConf

from calvin_agent.evaluation.utils import get_env_state_for_initial_condition
from calvin_env.envs.play_table_env import get_env

EP_LEN = 360

_DIAG_OBS_PRINTED = False


def make_env(dataset_path, show_gui=True):
    val_folder = Path(dataset_path) / "validation"
    return get_env(val_folder, show_gui=show_gui)


def rollout_worker(env, pipe, task_oracle, subtask, time_stats, worker_id=0):
    """与 evaluation_calvin.rollout 逻辑完全一致，仅把 model.step 换成 pipe 请求。"""
    global _DIAG_OBS_PRINTED
    obs = env.get_obs()
    start_info = env.get_info()

    if not _DIAG_OBS_PRINTED:
        rgb = obs["rgb_obs"]["rgb_static"]
        print(f"[w{worker_id}][诊断] rgb_static mean={rgb.mean():.1f} std={rgb.std():.1f} shape={rgb.shape} dtype={rgb.dtype}")
        _DIAG_OBS_PRINTED = True

    first_action_logged = False
    for step in range(EP_LEN):
        t0 = time.perf_counter()
        pipe.send({"cmd": "step", "obs": obs, "lang": subtask})
        action = pipe.recv()["action"]
        t1 = time.perf_counter()

        # 诊断输出（排查异常时取消注释）
        # if not first_action_logged:
        #     print(f"[w{worker_id}] {subtask} 首个action: {np.round(action, 3)}")
        #     first_action_logged = True

        obs, _, _, current_info = env.step(action)
        t2 = time.perf_counter()

        time_stats["model"] += t1 - t0  # 含 pipe 传输的等待时间
        time_stats["env"] += t2 - t1
        time_stats["steps"] += 1

        # check if current step solves a task
        current_task_info = task_oracle.get_task_info_for_set(start_info, current_info, {subtask})

        if len(current_task_info) > 0:
            if "move_slider" in subtask:
                for _ in range(10):
                    obs, _, _, current_info = env.step(action)
                    pipe.send({"cmd": "step", "obs": obs, "lang": subtask})
                    action = pipe.recv()["action"]
            # 诊断输出（排查异常时取消注释）
            # print(f"[w{worker_id}] {subtask}: 成功 @ step {step}")
            return True

    # print(f"[w{worker_id}] {subtask}: 失败（跑满 {EP_LEN} 步）")
    return False


def env_worker(worker_id, sequences_chunk, dataset_path, task_cfg_path, pipe, show_gui):
    try:
        env = make_env(dataset_path, show_gui)
        task_cfg = OmegaConf.load(task_cfg_path)
        task_oracle = hydra.utils.instantiate(task_cfg)

        time_stats = {"model": 0.0, "env": 0.0, "steps": 0}
        results = []
        task_stats = {}

        for initial_state, eval_sequence in sequences_chunk:
            # 让服务器清空本 worker 对应的模型推理状态（等价于原 model.reset()）
            pipe.send({"cmd": "reset"})
            pipe.recv()

            robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
            env.reset(robot_obs=robot_obs, scene_obs=scene_obs)

            success_counter = 0
            for subtask in eval_sequence:
                success = rollout_worker(env, pipe, task_oracle, subtask, time_stats, worker_id)
                task_name = subtask.strip()
                if task_name not in task_stats:
                    task_stats[task_name] = {"nums": 0, "success_nums": 0}
                task_stats[task_name]["nums"] += 1
                if success:
                    task_stats[task_name]["success_nums"] += 1
                    success_counter += 1
                else:
                    break

            results.append(success_counter)
            pipe.send({
                "cmd": "progress",
                "worker": worker_id,
                "result": success_counter,
                "task_stats": task_stats,
                "time_stats": time_stats,
            })

        pipe.send({
            "cmd": "done",
            "worker": worker_id,
            "results": results,
            "task_stats": task_stats,
        })
    except Exception:
        pipe.send({"cmd": "error", "worker": worker_id, "traceback": traceback.format_exc()})
    finally:
        pipe.close()
