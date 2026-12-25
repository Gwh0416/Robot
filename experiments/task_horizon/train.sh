#!/usr/bin/env sh
# 整任务配对标签默认四环境并行采集，再拟合选择器；兼容原串行断点。
set -eu
cd "$(dirname "$0")/../.."
exec python -m experiments.task_horizon.collection_workers.run "$@" --stage train
