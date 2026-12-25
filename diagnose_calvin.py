"""Replay selected cached CALVIN sequences with video and action-chunk logs.

Uses the existing rollout without changing policy decisions or result caches.
Run --help for selection options; --list_only never loads the checkpoint.
"""
import argparse
import csv
from datetime import datetime
import hashlib
import importlib.metadata
import json
from pathlib import Path
import sys

import numpy as np

from evaluation_runtime import (
    EVAL_PROTOCOL_VERSION, LEGACY_ROLLOUT, CALVIN_TASK_RESET_ROLLOUT,
    configure_determinism, make_env, reset_environment, rollout, sequence_seed,
    validate_rollout_protocol,
)


def array_copy(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value).copy()


def json_value(value):
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, set)):
        return [json_value(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def select_indices(results, sequences, explicit=None, failures=5, successes=2):
    """Select original global IDs, preferring different failed task types."""
    available = {int(k): int(v) for k, v in results.items()}
    if explicit is not None:
        indices = [int(v.strip()) for v in explicit.split(",") if v.strip()]
        if not indices or len(indices) != len(set(indices)):
            raise ValueError("sequence_indices must be nonempty and unique")
        if any(i not in available or not 0 <= i < len(sequences) for i in indices):
            raise ValueError("Every requested global index must exist in the source results")
        return indices
    if failures < 0 or successes < 0 or failures + successes == 0:
        raise ValueError("Choose a positive number of failure/control sequences")
    failed = [i for i in sorted(available) if available[i] < len(sequences[i][1])]
    chosen, seen_tasks = [], set()
    for i in failed:
        task = sequences[i][1][available[i]]
        if task not in seen_tasks and len(chosen) < failures:
            chosen.append(i)
            seen_tasks.add(task)
    chosen.extend(i for i in failed if i not in chosen and len(chosen) < failures)
    controls = [i for i in sorted(available) if available[i] == len(sequences[i][1])]
    return chosen + controls[:successes]


class DiagnosticRecorder:
    """Streaming, observer-only log. One video frame per actual env transition."""
    def __init__(self, directory, sequence_index, seed, video=True, fps=10):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.stream = (self.directory / "events.jsonl").open("w", encoding="utf-8")
        self.sequence_index, self.seed = sequence_index, seed
        self.env_steps = self.inferences = 0
        self.latest = None
        self.last_used_inference = None
        self.previous_action = None
        self.task, self.task_index = None, None
        self.task_start_step = 0
        self.tasks = []
        self.writer = None
        self.video = bool(video)
        self.fps = fps
        self.video_frames = 0
        self.emit("sequence_start", sequence_index=sequence_index, seed=seed)

    def emit(self, kind, **fields):
        self.stream.write(json.dumps(json_value(dict(type=kind, **fields)),
                                     ensure_ascii=False, allow_nan=False) + "\n")
        self.stream.flush()

    def begin_task(self, task, index):
        self.task, self.task_index = task, index
        self.task_start_step = self.env_steps
        self.emit("task_start", task=task, task_index=index, next_env_step=self.env_steps)

    def end_task(self, success):
        row = dict(task=self.task, task_index=self.task_index, success=bool(success),
                   start_env_step=self.task_start_step, end_env_step=self.env_steps - 1,
                   env_steps=self.env_steps - self.task_start_step)
        self.tasks.append(row)
        self.emit("task_end", **row)

    def record_transition(self, before, after, action, info):
        decision = dict(self.latest or {})
        inference_id = decision.get("inference_index")
        repeated = inference_id == self.last_used_inference
        sent = array_copy(action)
        phase = ("repeated_command" if repeated else
                 "replan_output" if decision.get("replanned") else "chunk_reuse")
        delta = None if self.previous_action is None else float(
            np.linalg.norm(sent[:6] - self.previous_action[:6]))
        frame_before = self.video_frames - 1 if self.video_frames else None
        if self.video and self.video_frames == 0:
            self.write_frame(before, "INITIAL STATE", decision)
            frame_before = 0
        frame_after = self.video_frames if self.video else None
        self.emit("transition", env_step=self.env_steps,
                  task_step=self.env_steps - self.task_start_step,
                  task=self.task, task_index=self.task_index,
                  inference_index=inference_id, chunk_id=decision.get("chunk_id"),
                  chunk_step=decision.get("chunk_step"),
                  prediction_index=decision.get("prediction_index"), phase=phase,
                  plan_task=decision.get("plan_task"),
                  plan_from_other_task=decision.get("plan_from_other_task"),
                  action=sent, command_delta_l2_first6=delta,
                  robot_obs_before=before.get("robot_obs"), robot_obs_after=after.get("robot_obs"),
                  scene_obs_before=before.get("scene_obs"), scene_obs_after=after.get("scene_obs"),
                  info_after=info, video_frame_before=frame_before, video_frame_after=frame_after)
        if self.video:
            self.write_frame(after, phase.upper(), decision)
        self.previous_action = sent
        self.last_used_inference = inference_id
        self.env_steps += 1

    def write_frame(self, obs, phase, decision):
        import cv2
        canvas = np.zeros((376, 640, 3), dtype=np.uint8)
        for column, key in enumerate(("rgb_static", "rgb_gripper")):
            rgb = np.asarray(obs["rgb_obs"][key], dtype=np.uint8)
            height, width = rgb.shape[:2]
            scale = min(320 / width, 240 / height)
            tile = cv2.resize(rgb, (max(1, round(width * scale)), max(1, round(height * scale))))
            top = (240 - tile.shape[0]) // 2
            left = column * 320 + (320 - tile.shape[1]) // 2
            canvas[top:top + tile.shape[0], left:left + tile.shape[1]] = tile
        color = (255, 100, 80) if phase == "REPLAN_OUTPUT" else (210, 220, 230)
        lines = [
            f"seq={self.sequence_index} env_step={self.env_steps} frame={self.video_frames} {phase}",
            f"task[{self.task_index}]={self.task}  " +
            ("(before first action)" if phase == "INITIAL STATE" else "(state AFTER applied action)"),
            f"inference={decision.get('inference_index')} chunk={decision.get('chunk_id')} "
            f"offset={decision.get('chunk_step')} pred_idx={decision.get('prediction_index')}",
            f"plan_task={decision.get('plan_task')}  stale_task={decision.get('plan_from_other_task')}",
            "offset is zero-based; RGB static (left) / gripper (right)",
        ]
        for line, label in enumerate(lines):
            cv2.putText(canvas, label, (8, 260 + line * 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.40, color, 1, cv2.LINE_AA)
        if self.writer is None:
            path = str(self.directory / "rollout.mp4")
            self.writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), self.fps, (640, 376))
            if not self.writer.isOpened():
                raise RuntimeError("Cannot create MP4; check OpenCV codec support or use --no_video")
        self.writer.write(cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        self.video_frames += 1

    def close(self, result=None, expected=None, error=None):
        if self.writer is not None:
            self.writer.release()
        summary = dict(sequence_index=self.sequence_index, seed=self.seed,
                       result=result, source_result=expected,
                       result_matches_source=(result == expected if result is not None else None),
                       env_steps=self.env_steps, inferences=self.inferences,
                       video_frames=self.video_frames, playback_fps=self.fps,
                       tasks=self.tasks, error=error)
        self.emit("sequence_end", **summary)
        self.stream.close()
        (self.directory / "summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary


class RecordingPolicy:
    def __init__(self, model, recorder):
        self.model, self.recorder = model, recorder
        self.chunk_id = -1
        self.plan_task = None

    def reset(self):
        self.model.reset()
        self.plan_task = None

    def step(self, obs, language):
        offset = int(self.model.action_output_num)
        replanned = offset == 0
        action = self.model.step(obs, language)
        if replanned:
            self.chunk_id += 1
            self.plan_task = language
        row = dict(inference_index=self.recorder.inferences,
                   next_env_step=self.recorder.env_steps, task=language,
                   task_index=self.recorder.task_index, replanned=replanned,
                   chunk_id=self.chunk_id, chunk_step=offset,
                   prediction_index=int(self.model.obs_horizon) - 1 + offset,
                   action_horizon=int(self.model.active_horizon), plan_task=self.plan_task,
                   configured_action_horizon=int(self.model.action_horizon),
                   horizon_decision=self.model.last_horizon_decision,
                   plan_from_other_task=self.plan_task != language,
                   action=array_copy(action))
        if replanned:
            row["raw_plan"] = array_copy(self.model.action)
        self.recorder.emit("inference", **row)
        self.recorder.latest = row
        self.recorder.inferences += 1
        return action


class RecordingEnv:
    def __init__(self, env, recorder):
        self.env, self.recorder, self.previous_obs = env, recorder, None

    def get_obs(self):
        self.previous_obs = self.env.get_obs()
        return self.previous_obs

    def get_info(self):
        return self.env.get_info()

    def step(self, action):
        outcome = self.env.step(action)
        obs, _, _, info = outcome
        self.recorder.record_transition(self.previous_obs, obs, action, info)
        self.previous_obs = obs
        return outcome


class RecordingOracle:
    def __init__(self, oracle, recorder):
        self.oracle, self.recorder = oracle, recorder

    def get_task_info_for_set(self, start, current, tasks):
        result = self.oracle.get_task_info_for_set(start, current, tasks)
        if result:
            self.recorder.emit("task_success", task=self.recorder.task,
                               task_index=self.recorder.task_index,
                               env_step=self.recorder.env_steps - 1)
        return result


def replay_sequence(env, model, oracle, initial_state, tasks, index, seed, protocol,
                    ep_len, recorder):
    """Keep the shared rollout's slider extra steps and reset timing intact."""
    model.reset(seed=seed)
    reset_environment(env, initial_state, seed)
    policy = RecordingPolicy(model, recorder)
    wrapped_env = RecordingEnv(env, recorder)
    wrapped_oracle = RecordingOracle(oracle, recorder)
    timings = {"model": 0.0, "env": 0.0, "steps": 0}
    result = 0
    for task_index, task in enumerate(tasks):
        recorder.begin_task(task, task_index)
        success = rollout(wrapped_env, policy.step, wrapped_oracle, task, timings,
                          ep_len=ep_len, reset_fn=policy.reset, protocol=protocol)
        recorder.end_task(success)
        if not success:
            break
        result += 1
    return result


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_result", required=True, help="原v2评测结果JSON，只读")
    parser.add_argument("--sequence_indices", help="原序列集的全局编号，逗号分隔；保留原编号与种子")
    parser.add_argument("--failure_count", type=int, default=5)
    parser.add_argument("--success_count", type=int, default=2, help="正常成功序列作为对照")
    parser.add_argument("--list_only", action="store_true", help="只列出选择，不加载策略或启动环境")
    parser.add_argument("--output_dir", help="新目录；默认eval_results/diagnostics_时间戳")
    parser.add_argument("--show_gui", action="store_true")
    parser.add_argument("--no_video", action="store_true", help="只保存数值日志")
    parser.add_argument("--fps", type=int, default=10, help="回放帧率，不改变仿真控制频率")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.fps < 1:
        raise ValueError("fps must be positive")
    source_path = Path(args.source_result)
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    meta = source["meta"]
    required = {"protocol_version", "seed", "ckpt", "ckpt_sha256", "fusion_mode",
                "speed_factor", "action_horizon", "ep_len", "num_sequences",
                "dataset_path", "sequences_sha256"}
    if required - meta.keys() or meta["protocol_version"] != EVAL_PROTOCOL_VERSION:
        raise ValueError("Need a v2 source with complete checkpoint/sequence/protocol identity")
    protocol = meta.get("rollout_protocol", LEGACY_ROLLOUT)
    validate_rollout_protocol(protocol)
    sequence_path = Path(f"eval_sequences_{meta['num_sequences']}.pt")
    if not sequence_path.is_file():
        raise FileNotFoundError(f"Original sequence cache is required: {sequence_path}")
    import torch
    sequences = torch.load(sequence_path, map_location="cpu", weights_only=False)
    digest = hashlib.sha256(json.dumps(sequences).encode("utf-8")).hexdigest()
    if digest != meta["sequences_sha256"]:
        raise ValueError("Sequence cache differs from the source evaluation")
    indices = select_indices(source["results"], sequences, args.sequence_indices,
                             args.failure_count, args.success_count)
    if not indices:
        raise ValueError("No completed source sequences match this selection")
    for index in indices:
        length = int(source["results"][str(index)])
        tasks = sequences[index][1]
        failure = tasks[length] if length < len(tasks) else "NONE (success control)"
        print(f"global_index={index} seed={sequence_seed(meta['seed'], index)} "
              f"source_length={length} failed_task={failure}")
    if args.list_only:
        return 0

    if file_sha256(meta["ckpt"]) != meta["ckpt_sha256"]:
        raise ValueError("Checkpoint contents differ from the source evaluation")
    configure_determinism(int(meta["seed"]))
    import gc
    import hydra
    from omegaconf import OmegaConf
    from SwinModel.inference.transformer_agent import GPTAgent

    root = Path(args.output_dir) if args.output_dir else Path("eval_results") / (
        "diagnostics_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    root.mkdir(parents=True, exist_ok=False)
    (root / "source_result.json").write_bytes(source_bytes)
    manifest = dict(source_result=str(source_path.resolve()),
                    source_sha256=hashlib.sha256(source_bytes).hexdigest(),
                    meta=meta, global_indices=indices, show_gui=args.show_gui,
                    source_render_mode="not recorded by source evaluator",
                    python=sys.version, packages={},
                    code_sha256={name: file_sha256(name) for name in (
                        "diagnose_calvin.py", "evaluation_runtime.py",
                        "SwinModel/inference/transformer_agent.py",
                        "SwinModel/inference/autohorizon.py",
                        "SwinModel/inference/horizon_config.py",
                        "SwinModel/models/fusion/ModalityFusioner.py",
                        "SwinModel/models/diffusion/diffusion_modules_Swin.py")})
    for name in ("torch", "diffusers", "numpy", "opencv-python", "open_clip_torch", "pybullet"):
        try:
            manifest["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            manifest["packages"][name] = None
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    conf = Path("calvin_models/conf")
    oracle = hydra.utils.instantiate(OmegaConf.load(conf / "callbacks/rollout/tasks/new_playtable_tasks.yaml"))
    results = []
    with torch.no_grad():
        checkpoint = torch.load(meta["ckpt"], map_location="cpu", weights_only=False)
        model = GPTAgent(checkpoint, meta["speed_factor"], fusion_mode=meta["fusion_mode"],
                         action_horizon=int(meta["action_horizon"]),
                         horizon_options={key: value for key, value in meta.get(
                             "execution_horizon", {"mode": "fixed"}).items()
                             if key in ("mode", "attention_step", "hold_threshold", "entropy_quantile", "variant")})
        del checkpoint
        gc.collect()
        annotations = OmegaConf.load(conf / "annotations/new_playtable_validation.yaml")
        model.precompute_text_features(list(annotations.keys()))
        env = make_env(meta["dataset_path"], args.show_gui)
        try:
            for index in indices:
                seed = sequence_seed(meta["seed"], index)
                recorder = DiagnosticRecorder(root / f"sequence_{index:04d}", index, seed,
                                               video=not args.no_video, fps=args.fps)
                result, error = None, None
                try:
                    initial_state, tasks = sequences[index]
                    result = replay_sequence(env, model, oracle, initial_state, tasks, index,
                                             seed, protocol, int(meta["ep_len"]), recorder)
                except BaseException as exc:
                    error = repr(exc)
                    raise
                finally:
                    summary = recorder.close(result, int(source["results"][str(index)]), error)
                    results.append(summary)
                    (root / "summary.json").write_text(
                        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"sequence={index} result={result} source={summary['source_result']} "
                      f"matches={summary['result_matches_source']}", flush=True)
        finally:
            env.close()
            env.ownsPhysicsClient = False
    with (root / "review.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        fields = ["sequence_index", "task", "source_result_matches", "onset_env_step",
                  "category", "evidence", "confidence"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for summary in results:
            for task in summary["tasks"]:
                if not task["success"]:
                    writer.writerow(dict(sequence_index=summary["sequence_index"], task=task["task"],
                                         source_result_matches=summary["result_matches_source"]))
    print(f"Diagnostics: {root.resolve()}")
    return 0 if all(r["result_matches_source"] for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
