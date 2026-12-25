"""CALVIN-style subtask resets and immediate success transitions.

Only these two rollout behaviors are aligned with CALVIN's default evaluator.
Language remains the existing task-ID encoding. Sequence RNG isolation and
per-sequence Bullet rebuilding are inherited from evaluation_calvin.py.
"""
import argparse
import json
from pathlib import Path

import torch

import evaluation_calvin as base
from SwinModel.inference.horizon_config import add_autohorizon_arguments, horizon_overrides
from evaluation_calvin import (
    EP_LEN, NUM_SEQUENCES, FUSION_MODES, make_env,
    _load_or_cache_sequences, _save_eval_cache,
)
from evaluation_runtime import CALVIN_TASK_RESET_ROLLOUT, rollout as run_rollout


EVAL_TAG = "9_task_reset"


def eval_one_epoch_calvin(*args, **kwargs):
    kwargs["rollout_protocol"] = CALVIN_TASK_RESET_ROLLOUT
    kwargs.setdefault("cache_tag", EVAL_TAG)
    return base.eval_one_epoch_calvin(*args, **kwargs)


def evaluate_policy(*args, **kwargs):
    kwargs["rollout_protocol"] = CALVIN_TASK_RESET_ROLLOUT
    return base.evaluate_policy(*args, **kwargs)


def evaluate_policy_parallel(*args, **kwargs):
    kwargs["rollout_protocol"] = CALVIN_TASK_RESET_ROLLOUT
    return base.evaluate_policy_parallel(*args, **kwargs)


def evaluate_sequence(*args, **kwargs):
    kwargs["rollout_protocol"] = CALVIN_TASK_RESET_ROLLOUT
    return base.evaluate_sequence(*args, **kwargs)


def rollout(env, model, task_oracle, subtask, val_annotations=None, ep_len=EP_LEN):
    return run_rollout(env, model.step, task_oracle, subtask, base.TIME_STATS,
                       ep_len=ep_len, reset_fn=model.reset,
                       protocol=CALVIN_TASK_RESET_ROLLOUT)


def _eval_cache_meta(*args, **kwargs):
    kwargs["rollout_protocol"] = CALVIN_TASK_RESET_ROLLOUT
    return base._eval_cache_meta(*args, **kwargs)


def main():
    parser = argparse.ArgumentParser(
        description="每子任务 reset 模型、成功立即切换；保留现有任务 ID 语言编码"
    )
    parser.add_argument("--ckpt_path", default="SwinModel/ckpt/Swin_gated_cross_attention/last_model-second-D_D-Swin.pt")
    # 可在此改默认值为 "fixed" / "autohorizon"；None 表示继承 checkpoint 设置。
    parser.add_argument('--horizon_mode', choices=('fixed', 'autohorizon'), default=None,
                        help='执行长度方式；省略继承checkpoint，旧权重默认fixed')
    add_autohorizon_arguments(parser)
    parser.add_argument('--vision_encoder', choices=('ViT-B-16', 'ViT-B-32'), default=None)
    parser.add_argument("--speed_factor", type=float, default=1.0)
    parser.add_argument("--action_horizon", type=int, default=12,
                        help="fixed执行长度；autohorizon下仅作无效注意力时的回退长度，默认12")
    parser.add_argument("--fusion_mode", choices=FUSION_MODES, default=None)
    parser.add_argument("--no_gui", action="store_true")
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--restart", action="store_true", help="清除本配置的新协议结果缓存并重跑")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_sequences", type=int, default=NUM_SEQUENCES)
    parser.add_argument("--ep_len", type=int, default=EP_LEN)
    parser.add_argument("--auto_start", action="store_true", help="不等待回车")
    parser.add_argument("--skip_benchmark", action="store_true")
    parser.add_argument("--trace_dir", default=None)
    parser.add_argument("--eval_tag", default=EVAL_TAG, help="本次评测备注；仅用于命名，不控制动作执行长度")
    args = parser.parse_args()

    config = json.loads(Path("config_path.json").read_text(encoding="utf-8"))
    dataset_path = str(Path(config["CALVIN_dataset_path"]) / "task_ABC_D")
    with torch.no_grad():
        eval_one_epoch_calvin(
            args.ckpt_path, dataset_path, "./calvin_models/conf", args.speed_factor,
            fusion_mode=args.fusion_mode, show_gui=False,
            num_workers=args.num_workers, restart=args.restart, seed=args.seed,
            num_sequences=args.num_sequences, ep_len=args.ep_len,
            auto_start=True, skip_benchmark=args.skip_benchmark,
            trace_dir=args.trace_dir, cache_tag=args.eval_tag,
            action_horizon=args.action_horizon,
            horizon_options=horizon_overrides(args), vision_encoder=args.vision_encoder,
        )


if __name__ == "__main__":
    main()
