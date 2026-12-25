#!/usr/bin/env sh
# 用途：复用已完成的30节点，运行5组新后续随机流的9/12/15步配对分支，并自动校验、续跑和汇总。
set -eu
repeat_script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$repeat_script_dir/../.."
exec python -m experiments.horizon_repeats.run_repeats \
  --source_dir experiments/denoising_horizon/node_runs/nodes30_seed416_7b891c5371 \
  --repeats 5 \
  --repeat_seed 20261103 \
  --validation_nodes 1 \
  "$@"
