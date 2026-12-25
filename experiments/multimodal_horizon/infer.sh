#!/usr/bin/env sh
# 加载已训练的选择器，运行完整 1000 条闭环对照。
set -eu
cd "$(dirname "$0")/../.."
exec python -m experiments.multimodal_horizon.run "$@" --stage infer
