#!/usr/bin/env sh
# 用途：独立运行stage0/1建议诊断，实际固定执行12步。
# 默认使用B/32 best权重、reset协议、50条序列和4个worker；运行前激活Robot环境。



python -m experiments.stage_horizon_diagnostics.evaluate --horizon_mode fixed --horizon_diagnostics --skip_benchmark --auto_start --eval_tag fixed12_stage01