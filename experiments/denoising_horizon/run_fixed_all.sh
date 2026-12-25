#!/usr/bin/env sh
# 用途：顺序运行固定9、12、15步三个同条件对照，避免同时争用GPU。
# 任意一个实验失败即停止；在运行前激活Robot环境。
set -eu
fixed_experiment_dir="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
cd "$fixed_experiment_dir/../.."

sh "$fixed_experiment_dir/run_fixed9.sh" "$@"
sh "$fixed_experiment_dir/run_fixed12.sh" "$@"
sh "$fixed_experiment_dir/run_fixed15.sh" "$@"
