# 用途：独立stage0/1建议诊断入口；默认reset协议、固定12步、50条序列。
# 启动方式：python -m experiments.stage_horizon_diagnostics.evaluate。
# 实验结果写入本文件夹results/，不使用正式入口的结果目录。
import time
import hashlib
from pathlib import Path
from omegaconf import OmegaConf
import hydra
import json

from benchmark_agent import make_dummy_obs, benchmark_agent
from calvin_agent.evaluation.multistep_sequences import get_sequences
from calvin_agent.evaluation.utils import count_success
from tqdm import tqdm
import torch
from SwinModel.models.fusion.ModalityFusioner import DEFAULT_FUSION_MODE, FUSION_MODES
import numpy as np
import argparse
import os
import gc
from .horizon_config import add_autohorizon_arguments, horizon_overrides
from .horizon_diagnostic_stats import summarize_diagnostics
import multiprocessing
from multiprocessing import connection as mp_connection
from .runtime import (
    EVAL_PROTOCOL_VERSION, SequenceTrace, configure_determinism, sequence_seed,
    make_env, evaluate_sequence as run_sequence, rollout as run_rollout,
    LEGACY_ROLLOUT, CALVIN_TASK_RESET_ROLLOUT, validate_rollout_protocol,
)

EP_LEN = 360 #360

NUM_SEQUENCES = 1000

EVAL_TAG = "9000"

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


def eval_one_epoch_calvin(
    ckpt_path,
    dataset_path,
    calvin_conf_path,
    speed_factor,
    fusion_mode=None,
    show_gui=True,
    num_workers=1,
    restart=False,
    seed=0,
    num_sequences=NUM_SEQUENCES,
    ep_len=EP_LEN,
    auto_start=False,
    skip_benchmark=False,
    trace_dir=None,
    rollout_protocol=LEGACY_ROLLOUT,
    cache_tag=None,
    action_horizon=None,
    horizon_options=None,
    vision_encoder=None,
):
    if num_workers < 1 or num_sequences < 1 or ep_len < 1:
        raise ValueError("num_workers、num_sequences 和 ep_len 必须为正数")
    validate_rollout_protocol(rollout_protocol)
    configure_determinism(seed)
    model_type = "second"
    ckpt_fusion_mode = None

    if model_type == "second":
        from .agent import GPTAgent
        # from SwinModel.inference.transformer_agent_DPM import GPTAgent
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        ckpt_fusion_mode = checkpoint.get("fusion_mode") if isinstance(checkpoint, dict) else None
        agent_model = GPTAgent(checkpoint, speed_factor, fusion_mode=fusion_mode,
                               action_horizon=action_horizon, horizon_options=horizon_options,
                               vision_encoder=vision_encoder)
        # agent 构造完成后权重已拷入模型，释放 CPU 侧的原始 checkpoint 字典（约 2.5GB）
        del checkpoint
        gc.collect()
        if not skip_benchmark:
            obs = make_dummy_obs(hw=(224, 224), chw=False)
            stats = benchmark_agent(agent_model, obs, language="open the drawer", iters=200, warmup=20, reset_each_iter=False)
            print(stats)
        agent_model.reset()
        torch.cuda.empty_cache()

    # 缓存按「权重 + 实际 fusion_mode + speed_factor + 序列数 + 数据集划分」隔离
    cache_meta = _eval_cache_meta(
        ckpt_path,
        fusion_mode or ckpt_fusion_mode or DEFAULT_FUSION_MODE,
        speed_factor,
        num_sequences,
        dataset_path,
        seed=seed, action_horizon=agent_model.action_horizon, ep_len=ep_len,
        rollout_protocol=rollout_protocol,
        execution_horizon=agent_model.horizon_config.cache_identity(),
    )
    cache_path = _eval_cache_path(cache_meta, tag=cache_tag)
    print(f"[eval] rollout={rollout_protocol}, action_horizon={agent_model.action_horizon}, "
          f"language=task_id, cache={cache_path}")
    print(f"[eval] vision={agent_model.vision_encoder_name}, horizon={agent_model.horizon_config.to_dict()}")
    if restart and cache_path.exists():
        cache_path.unlink()
        print(f"[eval缓存] 已清除 {cache_path}，从头开始")

    if num_workers > 1:
        return evaluate_policy_parallel(
            agent_model, dataset_path, calvin_conf_path, num_workers, show_gui, cache_path, cache_meta,
            seed, num_sequences, ep_len, auto_start, trace_dir,
            rollout_protocol=rollout_protocol,
        )
    else:
        env = make_env(dataset_path, show_gui=show_gui)
        try:
            return evaluate_policy(agent_model, env, calvin_conf_path, cache_path, cache_meta,
                                   seed, num_sequences, ep_len, auto_start, trace_dir,
                                   rollout_protocol=rollout_protocol)
        finally:
            env.close()
            env.ownsPhysicsClient = False


def evaluate_policy(model, env, calvin_conf_path, cache_path=None, cache_meta=None,
                    seed=0, num_sequences=NUM_SEQUENCES, ep_len=EP_LEN,
                    auto_start=False, trace_dir=None, rollout_protocol=LEGACY_ROLLOUT):
    validate_rollout_protocol(rollout_protocol)
    conf_dir = Path(calvin_conf_path)
    task_cfg = OmegaConf.load(conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml")
    task_oracle = hydra.utils.instantiate(task_cfg)

    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")
    # The policy consumes task IDs; precompute those with its own text encoder.
    model.val_annotations = val_annotations

    # 预编码所有评测任务文本后释放 ViT-L-14（约 1.7GB 显存），编码结果与逐步动态编码完全一致
    model.precompute_text_features(list(val_annotations.keys()))

    # 序列生成是确定性的（temp_seed(0)），落盘缓存避免每次启动重复生成
    eval_sequences = _load_or_cache_sequences(num_sequences)

    cached_results, cached_task_stats, horizon_stats_by_sequence = _load_eval_cache(cache_path, cache_meta)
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
    if not auto_start:
        input("press enter to start...")
    for idx, (initial_state, eval_sequence) in eval_sequences:
        seq_seed = sequence_seed(seed, idx)
        model.reset(seed=seq_seed)
        trace = SequenceTrace(trace_dir, idx, seq_seed)
        result, task_stats = evaluate_sequence(
            env, model, task_oracle, initial_state, eval_sequence, val_annotations, task_stats,
            seq_seed, ep_len, trace,
            rollout_protocol=rollout_protocol,
        )
        results[idx] = result
        horizon_stats_by_sequence[idx] = trace.horizon_stats

        eval_sequences.set_description(_success_description(results.values()))
        _save_eval_cache(cache_path, cache_meta, results, task_stats, horizon_stats_by_sequence)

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
    "action_output_num", "action", "generator",
    "active_horizon", "last_horizon_decision", "last_step_info", "chunk_id",
    "last_horizon_diagnostics",
]


def _load_or_cache_sequences(num_sequences=NUM_SEQUENCES):
    # 序列生成是确定性的（temp_seed(0)），落盘缓存避免每次启动重复生成
    existing_cache = PROJECT_ROOT / f"eval_sequences_{num_sequences}.pt"
    seq_cache = existing_cache if existing_cache.is_file() else (
        EXPERIMENT_DIR / "cache" / f"eval_sequences_{num_sequences}.pt")
    if seq_cache.exists():
        return torch.load(seq_cache, weights_only=False)
    eval_sequences = get_sequences(num_sequences, 4)
    seq_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(eval_sequences, seq_cache)
    return eval_sequences


# ==================== 评测进度落盘 / 断点续跑 ====================
# 1000 条序列彼此独立，按全局序号落盘结果即可安全续跑。
# 缓存文件名由「模型文件夹名 + 训练数据集 + 本次评测备注」决定，避免不同模型的结果混进同一个文件。
# 注意：评测侧数据集恒为 task_ABC_D（CALVIN 标准协议），无区分度，故文件名里标的是训练时用的数据划分。
PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
EVAL_CACHE_DIR = EXPERIMENT_DIR / "results"
# 训练侧可选数据划分（与 SwinModel/runners/train.py 的 --dataset_name 保持一致）
TRAIN_DATASETS = ("ABC_D", "ABCD_D", "D_D")
# 本次评测的自定义备注，用于区分同一模型的不同实验（如 base / action_horizon5 / no_history）



def _eval_cache_meta(ckpt_path, fusion_mode, speed_factor, num_sequences, dataset_path,
                     seed=0, action_horizon=1, ep_len=EP_LEN,
                     rollout_protocol=LEGACY_ROLLOUT, execution_horizon=None):
    validate_rollout_protocol(rollout_protocol)
    digest = hashlib.sha256()
    with open(ckpt_path, "rb") as checkpoint_file:
        for block in iter(lambda: checkpoint_file.read(8 * 1024 * 1024), b""):
            digest.update(block)
    sequences = _load_or_cache_sequences(num_sequences)
    meta = {
        "protocol_version": EVAL_PROTOCOL_VERSION,
        "seed": int(seed),
        "ckpt": str(ckpt_path),
        "ckpt_sha256": digest.hexdigest(),
        "fusion_mode": str(fusion_mode),
        "speed_factor": float(speed_factor),
        "action_horizon": int(action_horizon),
        "ep_len": int(ep_len),
        "num_sequences": int(num_sequences),
        "dataset_split": Path(str(dataset_path)).name,
        "dataset_path": str(Path(dataset_path).resolve()),
        "sequences_sha256": hashlib.sha256(json.dumps(sequences).encode("utf-8")).hexdigest(),
    }
    # Leave legacy metadata/hash unchanged so existing v2 runs can resume.
    if execution_horizon is not None:
        meta["execution_horizon"] = execution_horizon
    if rollout_protocol == CALVIN_TASK_RESET_ROLLOUT:
        meta.update(rollout_protocol=rollout_protocol, model_reset="subtask",
                    slider_extra_steps=0, language_condition="task_id")
    return meta


def _eval_cache_path(meta, tag=None):
    ckpt = Path(meta["ckpt"].replace("\\", "/"))
    model_name = ckpt.parent.name
    # 权重命名：{last|best}_model-{training_mode}-{train_dataset}-{save_name}.pt
    train_dataset = next((p for p in ckpt.stem.split("-") if p in TRAIN_DATASETS), "unknown")
    # Keep old results intact; worker count deliberately is NOT part of identity.
    identity = hashlib.sha256(json.dumps(meta, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    protocol_label = "-task-reset" if meta.get("rollout_protocol") == CALVIN_TASK_RESET_ROLLOUT else ""
    name = f"{model_name}-{train_dataset}-{EVAL_TAG if tag is None else tag}{protocol_label}-v{EVAL_PROTOCOL_VERSION}-{identity}.json"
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
        return {}, {}, {}
    try:
        with open(cache_path, "r", encoding="utf-8") as f:
            blob = json.load(f)
    except Exception as exc:
        print(f"[eval缓存] 读取 {cache_path} 失败（{exc}），将从头开始")
        return {}, {}, {}

    saved_meta = blob.get("meta") or {}
    for key, value in (meta or {}).items():
        if saved_meta.get(key) != value:
            print(
                f"[eval缓存] 元信息不匹配（{key}: {saved_meta.get(key)!r} != {value!r}），"
                "忽略缓存并从头开始"
            )
            return {}, {}, {}

    results = {int(k): int(v) for k, v in (blob.get("results") or {}).items()}
    task_stats = {task: dict(stat) for task, stat in (blob.get("task_stats") or {}).items()}
    horizon_stats_by_sequence = {int(k): dict(v) for k, v in
                                (blob.get("horizon_stats_by_sequence") or {}).items() if int(k) in results}
    total = (meta or {}).get("num_sequences", len(results))
    print(f"[eval缓存] 从 {cache_path} 恢复 {len(results)}/{total} 条序列结果")
    missing = len(results) - len(horizon_stats_by_sequence)
    if missing and (meta or {}).get("execution_horizon", {}).get("mode") == "autohorizon":
        print(f"[AutoHorizon] {missing} 条旧序列没有回退统计；JSON中会标记统计不完整")
    return results, task_stats, horizon_stats_by_sequence


def _summarize_horizon_stats(results, stats_by_sequence):
    stats = [value for index, value in stats_by_sequence.items() if index in results]
    chunks = sum(item["autohorizon_chunks"] for item in stats)
    fallbacks = sum(item["fallback_count"] for item in stats)
    reasons = {}
    for item in stats:
        for reason, count in item["fallback_reasons"].items():
            reasons[reason] = reasons.get(reason, 0) + count
    return dict(autohorizon_chunks=chunks, fallback_count=fallbacks,
                fallback_rate=fallbacks / chunks if chunks else 0.0,
                fallback_reasons=reasons, recorded_sequences=len(stats),
                unrecorded_sequences=len(results) - len(stats),
                stats_complete=len(stats) == len(results))


def _save_eval_cache(cache_path, meta, results, task_stats, horizon_stats_by_sequence=None):
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    blob = {
        "meta": dict(meta or {}, updated=time.strftime("%Y-%m-%d %H:%M:%S")),
        "summary": _summarize(results),
        "results": {str(k): int(v) for k, v in sorted(results.items())},
        "task_stats": task_stats,
        "horizon_stats": _summarize_horizon_stats(results, horizon_stats_by_sequence or {}),
        "horizon_stats_by_sequence": {str(k): v for k, v in sorted((horizon_stats_by_sequence or {}).items())
                                      if k in results},
    }
    if (meta or {}).get("execution_horizon", {}).get("diagnostics"):
        blob["horizon_diagnostics"] = summarize_diagnostics(results, horizon_stats_by_sequence or {})
    # 先写临时文件再原子替换，避免中断时留下半截 JSON
    tmp_path = cache_path.with_suffix(".tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(blob, f, ensure_ascii=False, indent=2)
    os.replace(tmp_path, cache_path)


def _fresh_model_slot(model, seed=0):
    """为每个 worker 截取一份干净的模型推理状态（obs 队列/缓冲区），权重只有一份、状态彼此隔离。"""
    import queue as _queue
    return {
        "rgb_statics": torch.zeros_like(model.rgb_statics),
        "rgb_grippers": torch.zeros_like(model.rgb_grippers),
        "depth_statics": torch.zeros_like(model.depth_statics),
        "depth_grippers": torch.zeros_like(model.depth_grippers),
        "rgb_static_queue": _queue.Queue(),
        "rgb_gripper_queue": _queue.Queue(),
        "depth_static_queue": _queue.Queue(),
        "depth_gripper_queue": _queue.Queue(),
        "action_output_num": 0,
        "active_horizon": model.action_horizon,
        "last_horizon_decision": None,
        "last_horizon_diagnostics": None,
        "last_step_info": None,
        "chunk_id": -1,
        "action": None,
        "generator": torch.Generator(device=model.device).manual_seed(seed),
    }


def _load_model_slot(model, slot):
    for attr in MODEL_SLOT_ATTRS:
        setattr(model, attr, slot[attr])


def _save_model_slot(model, slot):
    for attr in MODEL_SLOT_ATTRS:
        slot[attr] = getattr(model, attr)


def _reset_model_slot(model, slot):
    """Reset only this worker's policy history, preserving its sequence RNG."""
    _load_model_slot(model, slot)
    model.reset()
    _save_model_slot(model, slot)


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


def evaluate_policy_parallel(model, dataset_path, calvin_conf_path, num_workers, show_gui,
                             cache_path=None, cache_meta=None, seed=0,
                             num_sequences=NUM_SEQUENCES, ep_len=EP_LEN,
                             auto_start=False, trace_dir=None, rollout_protocol=LEGACY_ROLLOUT):
    validate_rollout_protocol(rollout_protocol)
    conf_dir = Path(calvin_conf_path)
    task_cfg_path = conf_dir / "callbacks/rollout/tasks/new_playtable_tasks.yaml"

    val_annotations = OmegaConf.load(conf_dir / "annotations/new_playtable_validation.yaml")
    model.val_annotations = val_annotations
    # 预编码所有评测任务文本后释放 ViT-L-14（约 1.7GB 显存），编码结果与逐步动态编码完全一致
    model.precompute_text_features(list(val_annotations.keys()))

    eval_sequences = _load_or_cache_sequences(num_sequences)

    cached_results, cached_task_stats, horizon_stats_by_sequence = _load_eval_cache(cache_path, cache_meta)
    results = dict(cached_results)
    task_stats = {task: dict(stat) for task, stat in cached_task_stats.items()}

    # round-robin 分配，长短序列在 worker 间自动均衡；已完成的序列不再下发给 worker
    if len(results) == len(eval_sequences):
        print_task_statistics(task_stats)
        return [results[i] for i in sorted(results)]
    all_idx = list(range(len(eval_sequences)))
    chunk_idx = [all_idx[i::num_workers] for i in range(num_workers)]
    pending_idx = [[j for j in chunk if j not in results] for chunk in chunk_idx]
    chunks = [[(j, eval_sequences[j]) for j in idxs] for idxs in pending_idx]

    if not auto_start:
        input("press enter to start...")

    # 每个 worker 一份独立的模型推理状态（几 MB 的 obs 队列/缓冲区）
    slots = [None] * num_workers

    from .worker import env_worker
    ctx = multiprocessing.get_context("spawn")
    pipes, procs = [], []
    for i in range(num_workers):
        parent_conn, child_conn = ctx.Pipe()
        p = ctx.Process(
            target=env_worker,
            args=(i, chunks[i], str(dataset_path), str(task_cfg_path), child_conn, show_gui,
                  seed, ep_len, trace_dir, rollout_protocol),
        )
        p.start()
        child_conn.close()
        pipes.append(parent_conn)
        procs.append(p)

    idx_of = {p: i for i, p in enumerate(pipes)}
    finished = set()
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

    try:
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
                    slots[wid] = _fresh_model_slot(model, sequence_seed(seed, msg["sequence_index"]))
                    conn.send({"ok": True})
                elif cmd == "reset_subtask":
                    _reset_model_slot(model, slots[wid])
                    conn.send({"ok": True})
                elif cmd == "step":
                    _load_model_slot(model, slots[wid])
                    t0 = time.perf_counter()
                    action = model.step(msg["obs"], msg["lang"])
                    t1 = time.perf_counter()
                    _save_model_slot(model, slots[wid])
                    TIME_STATS["model"] += t1 - t0
                    TIME_STATS["steps"] += 1
                    # Counters also need this small decision record without --trace_dir.
                    conn.send({"action": action, "policy_info": model.last_step_info})
                elif cmd == "progress":
                    results[msg["sequence_index"]] = msg["result"]
                    horizon_stats_by_sequence[msg["sequence_index"]] = msg["horizon_stats"]
                    _accumulate_task_stats(task_stats, prev_worker_stats[wid], msg["task_stats"])
                    worker_time_stats[wid] = msg["time_stats"]
                    # 先改描述并禁止立即重绘，再 update，避免每条序列渲染两行
                    pbar.set_description(_success_description(results.values()), refresh=False)
                    pbar.update(1)
                    _save_eval_cache(cache_path, cache_meta, results, task_stats, horizon_stats_by_sequence)
                elif cmd == "done":
                    finished.add(wid)
                elif cmd == "error":
                    print(f"[worker {msg['worker']}] 崩溃退出:\n{msg['traceback']}")
                    finished.add(wid)

    finally:
        pbar.close()
        for conn in pipes:
            conn.close()
        for proc in procs:
            proc.join(timeout=2)
            if proc.is_alive():
                proc.terminate()
                proc.join(timeout=2)
    if len(results) < len(eval_sequences):
        raise RuntimeError(
            f"评测未完成：{len(results)}/{len(eval_sequences)}；已完成序列已保存，可直接续跑"
        )
    print_task_statistics(task_stats)
    return [results[i] for i in sorted(results)]


def evaluate_sequence(env, model, task_checker, initial_state, eval_sequence, val_annotations,
                      task_stats, seed=0, ep_len=EP_LEN, trace=None,
                      rollout_protocol=LEGACY_ROLLOUT):
    return run_sequence(env, model.step, task_checker, initial_state, eval_sequence,
                        task_stats, seed, TIME_STATS, ep_len, trace,
                        reset_fn=model.reset, protocol=rollout_protocol)


def print_task_statistics(task_stats):
    print(f"{'Task':<30} {'Nums':<10} {'Success Nums':<15} {'Success Rate':<15}")
    for task, stats in task_stats.items():
        success_rate = (stats["success_nums"] / stats["nums"] * 100) if stats["nums"] > 0 else 0
        print(f"{task:<30} {stats['nums']:<10} {stats['success_nums']:<15} {success_rate:.1f}%")

def rollout(env, model, task_oracle, subtask, val_annotations):
    return run_rollout(env, model.step, task_oracle, subtask, TIME_STATS, EP_LEN)


def main():
    os.chdir(PROJECT_ROOT)
    parser = argparse.ArgumentParser(description='configurating the extraction specifications')
    # 可在此改默认值为 "fixed" / "autohorizon"；None 表示继承 checkpoint 设置。
    parser.add_argument('--horizon_mode', choices=('fixed', 'autohorizon'), default='fixed',
                        help='执行长度方式；省略继承checkpoint，旧权重默认fixed')
    parser.add_argument('--horizon_diagnostics', action=argparse.BooleanOptionalAction, default=True,
                        help='fixed下记录第一/第二encoder stage的建议长度，仍按action_horizon执行')
    add_autohorizon_arguments(parser)
    parser.add_argument('--vision_encoder', choices=('ViT-B-16', 'ViT-B-32'), default=None,
                        help='省略时从checkpoint的视觉patch尺寸识别')
    parser.add_argument('--ckpt_path', type=str,
                        default="SwinModel/ckpt/Swin_gated_cross_attention/best_model-second-D_D-Swin-ViT-B-32.pt")
    parser.add_argument('--speed_factor', type=float, default=1)
    parser.add_argument('--action_horizon', type=int, default=12,
                        help='fixed执行长度；autohorizon下仅作无效注意力时的回退长度')
    parser.add_argument('--fusion_mode', choices=FUSION_MODES, default=None)
    parser.add_argument('--no_gui', action='store_true', help='关闭 PyBullet 渲染窗口（更快，无法观看）')
    parser.add_argument('--num_workers', type=int, default=4, help='并行环境数量；1 = 原单环境模式')
    parser.add_argument('--restart', action='store_true', help='忽略已有评测缓存，从头重跑')
    parser.add_argument('--seed', type=int, default=0, help='全局序列 i 的随机种子为 seed+i，与 worker 数无关')
    parser.add_argument('--num_sequences', type=int, default=1000)
    parser.add_argument('--ep_len', type=int, default=EP_LEN)
    parser.add_argument('--auto_start', action='store_true', help='不等待回车')
    parser.add_argument('--skip_benchmark', action='store_true', help='跳过正式评测前的延迟基准')
    parser.add_argument('--trace_dir', type=str, default=None, help='保存逐序列观测/动作指纹，用于核对一致性')
    parser.add_argument('--eval_tag', default='fixed12_stage01_diagnostics',
                        help='本次评测备注；仅用于命名，省略时使用 EVAL_TAG')
    args = parser.parse_args()

    ckpt_path = args.ckpt_path
    speed_factor = args.speed_factor
    fusion_mode = args.fusion_mode
    show_gui = False
    num_workers = args.num_workers
    restart = args.restart

    loaded_config = dict()
    with open("config_path.json", "r") as f:
        loaded_config = json.load(f)

    dataset_path = loaded_config["CALVIN_dataset_path"] + "task_ABC_D"
    calvin_conf_path = "./calvin_models/conf"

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
            seed=args.seed,
            num_sequences=args.num_sequences,
            ep_len=args.ep_len,
            auto_start=True,
            skip_benchmark=args.skip_benchmark,
            trace_dir=args.trace_dir,
            action_horizon=args.action_horizon,
            horizon_options=horizon_overrides(args), vision_encoder=args.vision_encoder,
            cache_tag=args.eval_tag,
            rollout_protocol=CALVIN_TASK_RESET_ROLLOUT,
        )


if __name__ == "__main__":
    main()
