#!/usr/bin/env sh
# 用途：在 Robot 环境从 training 采集节点、训练选择器，并在完整1000条基准序列闭环评测。
set -eu
cd "$(dirname "$0")/../.."
exec python -m experiments.multimodal_horizon.run "$@"
