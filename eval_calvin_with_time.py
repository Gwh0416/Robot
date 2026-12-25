from pathlib import Path
from omegaconf import OmegaConf
import hydra
import json

from calvin_agent.evaluation.multistep_sequences import get_sequences
from calvin_agent.evaluation.utils import (
    count_success,
    get_env_state_for_initial_condition,
)
from calvin_env.envs.play_table_env import get_env
from tqdm import tqdm

import torch
import numpy as np
import argparse
import os
import time
import psutil
import threading

from preprocessing_val_language import preprocessing_val_languages_clip
from SwinModel.models.fusion.ModalityFusioner import FUSION_MODES


EP_LEN = 360
NUM_SEQUENCES = 10  # 默认跑 10 条序列（可用命令行覆盖）


def make_env(dataset_path):
    val_folder = Path(dataset_path) / "validation"
    env = get_env(val_folder, show_gui=True)
    return env


class StepTimer:
    """统计真实 rollout 中每次 model.step() 的耗时（ms）"""
    def __init__(self, use_cuda=True):
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.times_ms = []

        if self.use_cuda:
            self.starter = torch.cuda.Event(enable_timing=True)
            self.ender = torch.cuda.Event(enable_timing=True)

    def tic(self):
        if self.use_cuda:
            torch.cuda.synchronize()
            self.starter.record()
        else:
            self.t0 = time.perf_counter()

    def toc(self):
        if self.use_cuda:
            self.ender.record()
            torch.cuda.synchronize()
            self.times_ms.append(self.starter.elapsed_time(self.ender))
        else:
            t1 = time.perf_counter()
            self.times_ms.append((t1 - self.t0) * 1000.0)

    def summary(self):
        arr = np.array(self.times_ms, dtype=np.float64)
        if arr.size == 0:
            return {
                "n_steps": 0,
                "lat_ms_mean": float("nan"),
                "lat_ms_p50": float("nan"),
                "lat_ms_p95": float("nan"),
                "throughput_step_per_s": float("nan"),
            }
        mean = float(arr.mean())
        return {
            "n_steps": int(arr.size),
            "lat_ms_mean": mean,
            "lat_ms_p50": float(np.percentile(arr, 50)),
            "lat_ms_p95": float(np.percentile(arr, 95)),
            "throughput_step_per_s": float(1000.0 / mean) if mean > 0 else float("inf"),
        }


class ResourceMonitor:
    """
    评测期间后台采样 GPU/CPU 内存，输出平均值和峰值
    - GPU: allocated / reserved (MiB)  [PyTorch 视角]
    - CPU: RSS (MiB)
    """
    def __init__(self, interval_s=0.05):
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread = None

        self.gpu_alloc_mib = []
        self.gpu_reserved_mib = []
        self.cpu_rss_mib = []

        self.proc = psutil.Process(os.getpid())

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def _run(self):
        while not self._stop.is_set():
            # CPU RSS
            rss = self.proc.memory_info().rss / (1024**2)
            self.cpu_rss_mib.append(float(rss))

            # GPU mem (PyTorch)
            if torch.cuda.is_available():
                alloc = torch.cuda.memory_allocated() / (1024**2)
                reserved = torch.cuda.memory_reserved() / (1024**2)
                self.gpu_alloc_mib.append(float(alloc))
                self.gpu_reserved_mib.append(float(reserved))

            time.sleep(self.interval_s)

    @staticmethod
    def _summ(arr):
        if len(arr) == 0:
            return {"mean": float("nan"), "peak": float("nan")}
        a = np.array(arr, dtype=np.float64)
        return {"mean": float(a.mean()), "peak": float(a.max())}

    def summary(self):
        out = {
            "cpu_rss_MiB": self._summ(self.cpu_rss_mib),
            "sample_interval_s": float(self.interval_s),
            "n_samples": int(len(self.cpu_rss_mib)),
        }
        if torch.cuda.is_available():
            out.update({
                "gpu_alloc_MiB": self._summ(self.gpu_alloc_mib),
                "gpu_reserved_MiB": self._summ(self.gpu_reserved_mib),
                # torch 自带的峰值（不依赖采样间隔）
                "gpu_peak_alloc_MiB_from_torch": float(torch.cuda.max_memory_allocated() / (1024**2)),
                "gpu_peak_reserved_MiB_from_torch": float(torch.cuda.max_memory_reserved() / (1024**2)),
            })
        return out


def eval_one_epoch_calvin(
    checkpoint,
    dataset_path,
    calvin_conf_path,
    speed_factor,
    fusion_mode=None,
    action_horizon=None,
    horizon_options=None,
    vision_encoder=None,
):
    env = make_env(dataset_path)

    from SwinModel.inference.transformer_agent import GPTAgent
    agent_model = GPTAgent(checkpoint, speed_factor, fusion_mode=fusion_mode,
                           action_horizon=action_horizon, horizon_options=horizon_options,
                           vision_encoder=vision_encoder)
    print(f"[eval] vision={agent_model.vision_encoder_name}, horizon={agent_model.horizon_config.to_dict()}")

    results = evaluate_policy(agent_model, env, calvin_conf_path)
    return results


def evaluate_policy(model, env, calvin_conf_path):
    conf_dir = Path(calvin_conf_path)
    task_cfg = OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml")
    task_oracle = hydra.utils.instantiate(task_cfg)

    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")
    val_annotations = preprocessing_val_languages_clip(val_annotations)
    model.val_annotations = val_annotations

    eval_sequences = get_sequences(NUM_SEQUENCES, 4)

    timer = StepTimer(use_cuda=True)

    # reset peaks
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    # resource monitor over whole evaluation
    monitor = ResourceMonitor(interval_s=0.05)
    monitor.start()

    results = []
    task_stats = {}

    eval_sequences = tqdm(eval_sequences, position=0, leave=True)
    input("press enter to start...")

    num = 0
    for initial_state, eval_sequence in eval_sequences:
        num += 1
        model.reset()

        result, task_stats = evaluate_sequence(
            env, model, task_oracle, initial_state, eval_sequence, val_annotations, task_stats, timer
        )
        results.append(result)

        eval_sequences.set_description(
            " ".join([f"{i + 1}/5 : {v * 100:.1f}% |" for i, v in enumerate(count_success(results))])
            + f" Total: {sum(results)/num:.3f} ||"
        )

        print_task_statistics(task_stats)

        # 中途也打印一次统计
        print("[E2E POLICY STEP LATENCY so far]", timer.summary())

    monitor.stop()

    print("\n===== FINAL E2E POLICY STEP LATENCY (model.step only) =====")
    print(timer.summary())

    if torch.cuda.is_available():
        peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
        print(f"[FINAL PEAK GPU MEM allocated] {peak_mib:.2f} MiB")
        peak_res_mib = torch.cuda.max_memory_reserved() / (1024**2)
        print(f"[FINAL PEAK GPU MEM reserved ] {peak_res_mib:.2f} MiB")

    print("\n===== RESOURCE USAGE (sampled over whole evaluation) =====")
    print(monitor.summary())

    return results


def evaluate_sequence(env, model, task_checker, initial_state, eval_sequence, val_annotations, task_stats, timer: StepTimer):
    robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)

    success_counter = 0
    for subtask in eval_sequence:
        success = rollout(env, model, task_checker, subtask, val_annotations, timer)

        task_name = subtask.strip()
        if task_name not in task_stats:
            task_stats[task_name] = {"nums": 0, "success_nums": 0}
        task_stats[task_name]["nums"] += 1

        if success:
            task_stats[task_name]["success_nums"] += 1
            success_counter += 1
        else:
            return success_counter, task_stats

    return success_counter, task_stats


def print_task_statistics(task_stats):
    print(f"{'Task':<30} {'Nums':<10} {'Success Nums':<15} {'Success Rate':<15}")
    for task, stats in task_stats.items():
        success_rate = (stats["success_nums"] / stats["nums"] * 100) if stats["nums"] > 0 else 0
        print(f"{task:<30} {stats['nums']:<10} {stats['success_nums']:<15} {success_rate:.1f}%")


def rollout(env, model, task_oracle, subtask, val_annotations, timer: StepTimer):
    obs = env.get_obs()
    lang_annotation = subtask

    print("the task category is:", lang_annotation)
    start_info = env.get_info()

    for step in range(EP_LEN):
        # 只统计策略推理（model.step），不统计 env.step 仿真耗时
        timer.tic()
        action = model.step(obs, lang_annotation)
        timer.toc()

        obs, _, _, current_info = env.step(action)

        current_task_info = task_oracle.get_task_info_for_set(start_info, current_info, {subtask})
        if len(current_task_info) > 0:
            if "move_slider" in lang_annotation:
                for _ in range(10):
                    obs, _, _, current_info = env.step(action)
                    timer.tic()
                    action = model.step(obs, lang_annotation)
                    timer.toc()
            return True

    return False


if __name__ == "__main__":
    from SwinModel.inference.horizon_config import add_horizon_arguments, horizon_overrides
    parser = argparse.ArgumentParser(description='calvin eval + e2e latency/memory profiling')
    add_horizon_arguments(parser)
    parser.add_argument('--vision_encoder', choices=('ViT-B-16', 'ViT-B-32'), default=None)
    parser.add_argument('--ckpt_path', type=str,
                        default=r"SwinModel\ckpt\Swin_gated_cross_attention\best_model-second-D_D-Swin.pt")
    parser.add_argument('--speed_factor', type=float, default=1.0)
    parser.add_argument('--action_horizon', type=int, default=None,
                        help='fixed执行长度；auto下为异常回退长度。省略时使用 GPTAgent 默认值9')
    parser.add_argument('--num_sequences', type=int, default=100, help="how many sequences to evaluate")
    parser.add_argument('--ep_len', type=int, default=360, help="max env steps per subtask rollout")
    parser.add_argument('--monitor_interval', type=float, default=0.05, help="resource sampling interval (seconds)")
    parser.add_argument('--fusion_mode', choices=FUSION_MODES, default=None)
    args = parser.parse_args()

    NUM_SEQUENCES = args.num_sequences
    EP_LEN = args.ep_len

    ckpt_path = args.ckpt_path
    speed_factor = args.speed_factor
    fusion_mode = args.fusion_mode

    checkpoint = torch.load(ckpt_path, weights_only=False)

    with open("config_path.json", "r") as f:
        loaded_config = json.load(f)

    dataset_path = loaded_config["CALVIN_dataset_path"] + "task_ABC_D"
    calvin_conf_path = "./calvin_models/conf"

    torch.manual_seed(0)
    np.random.seed(0)

    with torch.no_grad():
        eval_one_epoch_calvin(
            checkpoint,
            dataset_path,
            calvin_conf_path,
            speed_factor,
            fusion_mode,
            action_horizon=args.action_horizon,
            horizon_options=horizon_overrides(args), vision_encoder=args.vision_encoder,
        )
