#!/usr/bin/env sh
# 用途：排除旧场景，采集150个新轨迹节点并自动完成3组9/12/15配对未来，校验后保存来源划分与汇总。
set -eu
dataset_script_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$dataset_script_dir/../.."
exec python -m experiments.horizon_dataset.run_dataset \
  --num_nodes 150 \
  --nodes_per_sequence 3 \
  --pilot_nodes 3 \
  --phase_steps 0,24,60 \
  --repeats 3 \
  --seed 416 \
  --selection_seed 20261103 \
  --repeat_seed 20261103 \
  "$@"
