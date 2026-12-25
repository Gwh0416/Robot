#!/usr/bin/env sh
# 采集训练节点、训练选择器并保存，闭环评测由 infer.sh 单独启动。
set -eu
cd "$(dirname "$0")/../.."
exec python -m experiments.multimodal_horizon.run "$@" --stage train
