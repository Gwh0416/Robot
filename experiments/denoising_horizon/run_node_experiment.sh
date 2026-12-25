#!/usr/bin/env sh
# 用途：先校验3个节点，再自动完成30节点的9/12/15匹配分支，并保存去噪特征与收益结果。
# 在Robot环境运行；仅本实验目录新增产物，重复执行自动续跑。
set -eu
node_script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$node_script_dir/../.."
exec python -m experiments.denoising_horizon.run_nodes \
  --num_nodes 30 \
  --pilot_nodes 3 \
  --max_sequences 100 \
  --nodes_per_sequence 3 \
  --phase_steps 0,24,60 \
  --min_remaining 60 \
  --seed 416 \
  "$@"
