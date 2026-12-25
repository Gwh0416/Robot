#!/usr/bin/env sh
# 复用历史固定 12，仅任务名和多模态各跑完整 1000 条，默认四环境并发。
set -eu
cd "$(dirname "$0")/../.."
exec python -m experiments.task_horizon.inference_reuse.run "$@" --stage infer
