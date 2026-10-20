import time
from pathlib import Path
from omegaconf import OmegaConf
import hydra
import json

from benchmark_agent import make_dummy_obs, benchmark_agent
from calvin_agent.evaluation.multistep_sequences import get_sequences
from calvin_agent.evaluation.utils import (
    collect_plan,
    count_success,
    create_tsne,
    get_default_model_and_env,
    get_env_state_for_initial_condition,
    get_log_dir,
    join_vis_lang,
    print_and_save,
)
from calvin_env.envs.play_table_env import get_env
from tqdm import tqdm
import torch
# import keyboard
import sys
from preprocessing_val_language import preprocessing_val_languages_clip, preprocessing_val_languages_bert
from SwinModel.models.fusion.ModalityFusioner import DEFAULT_FUSION_MODE, FUSION_MODES
import numpy as np
import cv2 as cv
import json
import argparse
import os
import gc
import multiprocessing
from multiprocessing import connection as mp_connection

EP_LEN = 360 #360

NUM_SEQUENCES = 1000

# 模型/环境耗时累计（秒），用于定位瓶颈
TIME_STATS = {"model": 0.0, "env": 0.0, "steps": 0}

observation_sapce = {'rgb_obs': ['rgb_static', 'rgb_gripper'], 'depth_obs': [], 'state_obs': ['robot_obs'],
                     'actions': ['rel_actions'], 'language': ['language']}


class StepTimer:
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
            return {}
        return {
            "n_steps": int(arr.size),
            "lat_ms_mean": float(arr.mean()),
            "lat_ms_p50": float(np.percentile(arr, 50)),
            "lat_ms_p95": float(np.percentile(arr, 95)),
        }


def make_env(dataset_path, show_gui=True):
    val_folder = Path(dataset_path) / "validation"
    env = get_env(val_folder, show_gui=show_gui)

    # insert your own env wrapper
    # env = Wrapper(env)
    return env


def eval_one_epoch_calvin(
    ckpt_path,
    dataset_path,
    calvin_conf_path,
    speed_factor,
    fusion_mode=None,
    show_gui=True,
    num_workers=1,
    restart=False,
):
    model_type = "second"
    ckpt_fusion_mode = None

    if model_type == "second":
        from SwinModel.inference.transformer_agent import GPTAgent
        # from SwinModel.inference.transformer_agent_DPM import GPTAgent
        checkpoint = torch.load(ckpt_path, weights_only=False)
        ckpt_fusion_mode = checkpoint.get("fusion_mode") if isinstance(checkpoint, dict) else None
        agent_model = GPTAgent(checkpoint, speed_factor, fusion_mode=fusion_mode)
        # agent 构造完成后权重已拷入模型，释放 CPU 侧的原始 checkpoint 字典（约 2.5GB）
        del checkpoint
        gc.collect()
        obs = make_dummy_obs(hw=(224, 224), chw=False)  # 建议 HWC uint8
        stats = benchmark_agent(agent_model, obs, language="open the drawer", iters=200, warmup=20, reset_each_iter=False)
        print(stats)
        agent_model.reset()
        torch.cuda.empty_cache()

    # 缓存按「权重 + 实际 fusion_mode + speed_factor + 序列数 + 数据集划分」隔离
    cache_meta = _eval_cache_meta(
        ckpt_path,
        fusion_mode or ckpt_fusion_mode or DEFAULT_FUSION_MODE,
        speed_factor,
        NUM_SEQUENCES,
        dataset_path,
    )
    cache_path = _eval_cache_path(cache_meta)
    if restart and cache_path.exists():
        cache_path.unlink()
        print(f"[eval缓存] 已清除 {cache_path}，从头开始")

    if num_workers > 1:
        evaluate_policy_parallel(
            agent_model, dataset_path, calvin_conf_path, num_workers, show_gui, cache_path, cache_meta
        )
    else:
        env = make_env(dataset_path, show_gui=show_gui)
        evaluate_policy(agent_model, env, calvin_conf_path, cache_path, cache_meta)


def evaluate_policy(model, env, calvin_conf_path, cache_path=None, cache_meta=None):
    conf_dir = Path(calvin_conf_path)
    task_cfg = OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml")
    task_oracle = hydra.utils.instantiate(task_cfg)

    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")
    val_annotations = preprocessing_val_languages_clip(val_annotations)
    model.val_annotations = val_annotations

    # 预编码所有评测任务文本后释放 ViT-L-14（约 1.7GB 显存），编码结果与逐步动态编码完全一致
    model.precompute_text_features(list(val_annotations.keys()))

    # 序列生成是确定性的（temp_seed(0)），落盘缓存避免每次启动重复生成
    eval_sequences = _load_or_cache_sequences()

    cached_results, cached_task_stats = _load_eval_cache(cache_path, cache_meta)
    results = dict(cached_results)
    task_stats = {task: dict(stat) for task, stat in cached_task_stats.items()}

    # 已完成的序列直接跳过：按全局序号续跑，序列之间互不干扰
    pending = [(idx, seq) for idx, seq in enumerate(eval_sequences) if idx not in results]

    eval_sequences = tqdm(
        pending,
        total=len(eval_sequences),
        initial=len(results),
        position=0,
        leave=True,
        ncols=100,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )
    input("press enter to start...")
    for idx, (initial_state, eval_sequence) in eval_sequences:
        model.reset()
        result, task_stats = evaluate_sequence(
            env, model, task_oracle, initial_state, eval_sequence, val_annotations, task_stats
        )
        results[idx] = result

        eval_sequences.set_description(_success_description(results.values()))
        _save_eval_cache(cache_path, cache_meta, results, task_stats)

        # if TIME_STATS["steps"] > 0 and len(results) % 10 == 0:
        #     ms = 1000.0
        #     s = TIME_STATS["steps"]
        #     print(
        #         f"[耗时分布] 平均每步 model: {TIME_STATS['model']/s*ms:.1f}ms | "
        #         f"env: {TIME_STATS['env']/s*ms:.1f}ms | 共 {s} 步"
        #     )

    if len(results) < eval_sequences.total:
        print(f"[警告] 仅完成 {len(results)}/{eval_sequences.total} 条序列，统计基于已完成部分")
    print_task_statistics(task_stats)
    return [results[i] for i in sorted(results)]


# ==================== 并行评测：主进程作为模型服务器 ====================

MODEL_SLOT_ATTRS = [
    "rgb_statics", "rgb_grippers", "depth_statics", "depth_grippers",
    "rgb_static_queue", "rgb_gripper_queue", "depth_static_queue", "depth_gripper_queue",
    "action_output_num", "action",
]


def _load_or_cache_sequences():
    # 序列生成是确定性的（temp_seed(0)），落盘缓存避免每次启动重复生成
    seq_cache = Path(f"eval_sequences_{NUM_SEQUENCES}.pt")
    if seq_cache.exists():
        return torch.load(seq_cache, weights_only=False)
    eval_sequences = get_sequences(NUM_SEQUENCES, 4)
    torch.save(eval_sequences, seq_cache)
    return eval_sequences


# ==================== 评测进度落盘 / 断点续跑 ====================
# 1000 条序列彼此独立，按全局序号落盘结果即可安全续跑。
# 缓存文件名由「模型文件夹名 + 训练数据集 + 本次评测备注」决定，避免不同模型的结果混进同一个文件。
# 注意：评测侧数据集恒为 task_ABC_D（CALVIN 标准协议），无区分度，故文件名里标的是训练时用的数据划分。
EVAL_CACHE_DIR = Path("eval_results")
# 训练侧可选数据划分（与 SwinModel/runners/train.py 的 --dataset_name 保持一致）
TRAIN_DATASETS = ("ABC_D", "ABCD_D", "D_D")
# 本次评测的自定义备注，用于区分同一模型的不同实验（如 base / action_horizon5 / no_history）
EVAL_TAG = "9"


def _eval_cache_meta(ckpt_path, fusion_mode, speed_factor, num_sequences, dataset_path):
    return {
        "ckpt": str(ckpt_path),
        "fusion_mode": str(fusion_mode),
        "speed_factor": float(speed_factor),
        "num_sequences": int(num_sequences),
        "dataset_split": Path(str(dataset_path)).name,
    }


def _eval_cache_path(meta):
    ckpt = Path(meta["ckpt"].replace("\\", "/"))
    model_name = ckpt.parent.name
    # 权重命名：{last|best}_model-{training_mode}-{train_dataset}-{save_name}.pt
    train_dataset = next((p for p in ckpt.stem.split("-") if p in TRAIN_DATASETS), "unknown")
    name = f"{model_name}-{train_dataset}-{EVAL_TAG}.json"
    return EVAL_CACHE_DIR / name


def _summarize(results):
    vals = list(results.values())
    if not vals:
        return {}
    step_success = count_success(vals)
    return {
        "num_done": len(vals),
        "avg_length": float(sum(vals) / len(vals)),
        **{f"task{i + 1}_success": float(v) for i, v in enumerate(step_success)},
    }


def _load_eval_cache(cache_path, meta):
    if cache_path is None or not cache_path.exists():
        return {}, {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            blob = json.load(f)
    except Exception as exc:
        print(f"[eval缓存] 读取 {cache_path} 失败（{exc}），将从头开始")
        return {}, {}

    saved_meta = blob.get("meta") or {}
    for key, value in (meta or {}).items():
        if saved_meta.get(key) != value:
            print(
                f"[eval缓存] 元信息不匹配（{key}: {saved_meta.get(key)!r} != {value!r}），"
                "忽略缓存并从头开始"
            )
            return {}, {}

    results = {int(k): int(v) for k, v in (blob.get("results") or {}).items()}
    task_stats = {task: dict(stat) for task, stat in (blob.get("task_stats") or {}).items()}
    total = (meta or {}).get("num_sequences", len(results))
    print(f"[eval缓存] 从 {cache_path} 恢复 {len(results)}/{total} 条序列结果")
    return results, task_stats


def _save_eval_cache(cache_path, meta, results, task_stats):
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "meta": dict(meta or {}, updated=time.strftime("%Y-%m-%d %H:%M:%S")),
        "summary": _summarize(results),
        "results": {str(k): int(v) for k, v in sorted(results.items())},
        "task_stats": task_stats,
    }
    # 先写临时文件再原子替换，避免中断时留下半截 JSON
    tmp_path = cache_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(blob, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, cache_path)


def _fresh_model_slot(model):
    """为每个 worker 截取一份干净的模型推理状态（obs 队列/缓冲区），权重只有一份、状态彼此隔离。"""
    import queue as _queue
    model.reset()
    return {
        "rgb_statics": model.rgb_statics.clone(),
        "rgb_grippers": model.rgb_grippers.clone(),
        "depth_statics": model.depth_statics.clone(),
        "depth_grippers": model.depth_grippers.clone(),
        "rgb_static_queue": _queue.Queue(),
        "rgb_gripper_queue": _queue.Queue(),
        "depth_static_queue": _queue.Queue(),
        "depth_gripper_queue": _queue.Queue(),
        "action_output_num": 0,
        "action": None,
    }


def _load_model_slot(model, slot):
    for attr in MODEL_SLOT_ATTRS:
        setattr(model, attr, slot[attr])


def _save_model_slot(model, slot):
    for attr in MODEL_SLOT_ATTRS:
        slot[attr] = getattr(model, attr)


def _accumulate_task_stats(total_stats, prev_worker_stats, worker_stats):
    """worker 上报的是本 worker 的累计值，换算成增量后累加，避免续跑时重复计数。"""
    for task, stat in worker_stats.items():
        prev = prev_worker_stats.get(task)
        delta_nums = stat["nums"] - (prev["nums"] if prev else 0)
        delta_success = stat["success_nums"] - (prev["success_nums"] if prev else 0)
        prev_worker_stats[task] = dict(stat)
        if delta_nums == 0 and delta_success == 0:
            continue
        entry = total_stats.setdefault(task, {"nums": 0, "success_nums": 0})
        entry["nums"] += delta_nums
        entry["success_nums"] += delta_success


def _success_description(results):
    vals = list(results)
    if not vals:
        return "Total: 0.000 ||"
    return (
        " ".join([f"{v * 100:.1f}% |" for v in count_success(vals)])
        + f" Total: {sum(vals)/len(vals):.3f} ||"
    )


def evaluate_policy_parallel(model, dataset_path, calvin_conf_path, num_workers, show_gui, cache_path=None, cache_meta=None):
    conf_dir = Path(calvin_conf_path)
    task_cfg_path = conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml"

    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")
    val_annotations = preprocessing_val_languages_clip(val_annotations)
    model.val_annotations = val_annotations
    # 预编码所有评测任务文本后释放 ViT-L-14（约 1.7GB 显存），编码结果与逐步动态编码完全一致
    model.precompute_text_features(list(val_annotations.keys()))

    eval_sequences = _load_or_cache_sequences()

    cached_results, cached_task_stats = _load_eval_cache(cache_path, cache_meta)
    results = dict(cached_results)
    task_stats = {task: dict(stat) for task, stat in cached_task_stats.items()}

    # round-robin 分配，长短序列在 worker 间自动均衡；已完成的序列不再下发给 worker
    all_idx = list(range(len(eval_sequences)))
    chunk_idx = [all_idx[i::num_workers] for i in range(num_workers)]
    pending_idx = [[j for j in chunk if j not in results] for chunk in chunk_idx]
    chunks = [[eval_sequences[j] for j in idxs] for idxs in pending_idx]

    input("press enter to start...")

    # 每个 worker 一份独立的模型推理状态（几 MB 的 obs 队列/缓冲区）
    slots = [_fresh_model_slot(model) for _ in range(num_workers)]

    from eval_worker import env_worker
    ctx = multiprocessing.get_context("spawn")
    pipes, procs = [], []
    for i in range(num_workers):
        parent_conn, child_conn = ctx.Pipe()
        p = ctx.Process(
            target=env_worker,
            args=(i, chunks[i], str(dataset_path), str(task_cfg_path), child_conn, show_gui),
        )
        p.start()
        child_conn.close()
        pipes.append(parent_conn)
        procs.append(p)

    idx_of = {p: i for i, p in enumerate(pipes)}
    finished = set()
    cursor = [0] * num_workers
    prev_worker_stats = [{} for _ in range(num_workers)]
    worker_time_stats = [None] * num_workers

    pbar = tqdm(
        total=len(eval_sequences),
        initial=len(results),
        position=0,
        leave=True,
        ncols=100,
        bar_format="{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]",
    )

    while len(finished) < num_workers:
        alive_pipes = [p for p in pipes if idx_of[p] not in finished]
        if not alive_pipes:
            break
        for conn in mp_connection.wait(alive_pipes, timeout=1.0):
            wid = idx_of[conn]
            try:
                msg = conn.recv()
            except EOFError:
                if wid not in finished:
                    finished.add(wid)
                    print(f"[worker {wid}] 连接断开（未收到 done，可能崩溃）")
                continue

            cmd = msg["cmd"]
            if cmd == "reset":
                fresh = _fresh_model_slot(model)
                slots[wid].clear()
                slots[wid].update(fresh)
                conn.send({"ok": True})
            elif cmd == "step":
                _load_model_slot(model, slots[wid])
                t0 = time.perf_counter()
                action = model.step(msg["obs"], msg["lang"])
                t1 = time.perf_counter()
                _save_model_slot(model, slots[wid])
                TIME_STATS["model"] += t1 - t0
                TIME_STATS["steps"] += 1
                conn.send({"action": action})
            elif cmd == "progress":
                # worker 按自己 chunk 的顺序上报，用游标换回全局序列号
                results[pending_idx[wid][cursor[wid]]] = msg["result"]
                cursor[wid] += 1
                _accumulate_task_stats(task_stats, prev_worker_stats[wid], msg["task_stats"])
                worker_time_stats[wid] = msg["time_stats"]
                # 先改描述并禁止立即重绘，再 update，避免每条序列渲染两行
                pbar.set_description(_success_description(results.values()), refresh=False)
                pbar.update(1)
                _save_eval_cache(cache_path, cache_meta, results, task_stats)
            elif cmd == "done":
                finished.add(wid)
            elif cmd == "error":
                print(f"[worker {msg['worker']}] 崩溃退出:\n{msg['traceback']}")
                finished.add(wid)

    pbar.close()
    if len(results) < len(eval_sequences):
        print(f"[警告] 仅完成 {len(results)}/{len(eval_sequences)} 条序列，统计基于已完成部分")
    for p in procs:
        p.join(timeout=60)
        if p.is_alive():
            p.terminate()
    print_task_statistics(task_stats)
    return [results[i] for i in sorted(results)]


def evaluate_sequence(env, model, task_checker, initial_state, eval_sequence, val_annotations, task_stats):
    robot_obs, scene_obs = get_env_state_for_initial_condition(initial_state)
    env.reset(robot_obs=robot_obs, scene_obs=scene_obs)

    success_counter = 0

    for subtask_i, subtask in enumerate(eval_sequence):
        # model.reset()
        # print("the language instruction is:",val_annotations[subtask][0])
        success = rollout(env, model, task_checker, subtask, val_annotations)
        task_name = subtask.strip()
        if task_name not in task_stats:
            task_stats[task_name] = {"nums":0,"success_nums":0}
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

def rollout(env, model, task_oracle, subtask, val_annotations):
    obs = env.get_obs()
    # get lang annotation for subtask

    lang_annotation = subtask
    # lang_annotation = lang_annotation.split('\n')[0]

    # lang_annotation = subtask#.replace("_"," ")
    print("the task category is:", lang_annotation)

    start_info = env.get_info()

    for step in range(EP_LEN):
        # print(lang_annotation)
        # cv.imshow("static", obs["rgb_obs"]['rgb_static'])
        # cv.waitKey(1)
        t0 = time.perf_counter()
        action = model.step(obs, lang_annotation)
        t1 = time.perf_counter()
        # print(action)
        obs, _, _, current_info = env.step(action)
        t2 = time.perf_counter()

        TIME_STATS["model"] += t1 - t0
        TIME_STATS["env"] += t2 - t1
        TIME_STATS["steps"] += 1

        # if keyboard.is_pressed('q'):
        #    return True
        # check if current step solves a task
        current_task_info = task_oracle.get_task_info_for_set(start_info, current_info, {subtask})

        if len(current_task_info) > 0:
            if "move_slider" in lang_annotation:
                for step in range(10):
                    obs, _, _, current_info = env.step(action)
                    action = model.step(obs, lang_annotation)
                    # print(action)

            return True

    return False

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='configurating the extraction specifications')
    parser.add_argument('--ckpt_path', type=str,
                        default="SwinModel/ckpt/Swin_gated_cross_attention/last_model-second-D_D-Swin.pt")
    parser.add_argument('--speed_factor', type=float, default=1)
    parser.add_argument('--fusion_mode', choices=FUSION_MODES, default=None)
    parser.add_argument('--no_gui', action='store_true', help='关闭 PyBullet 渲染窗口（更快，无法观看）')
    parser.add_argument('--num_workers', type=int, default=2, help='并行环境数量；1 = 原单环境模式')
    parser.add_argument('--restart', action='store_true', help='忽略已有评测缓存，从头重跑')
    args = parser.parse_args()

    ckpt_path = args.ckpt_path
    speed_factor = args.speed_factor
    fusion_mode = args.fusion_mode
    show_gui = not args.no_gui
    num_workers = args.num_workers
    restart = args.restart

    loaded_config = dict()
    with open("config_path.json", "r") as f:
        loaded_config = json.load(f)

    dataset_path = loaded_config["CALVIN_dataset_path"] + "task_ABC_D"
    calvin_conf_path = "./calvin_models/conf"

    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True  # 固定输入形状下自动选择最快卷积kernel
    with torch.no_grad():
        eval_one_epoch_calvin(
            ckpt_path,
            dataset_path,
            calvin_conf_path,
            speed_factor,
            fusion_mode,
            show_gui,
            num_workers,
            restart,
        )
