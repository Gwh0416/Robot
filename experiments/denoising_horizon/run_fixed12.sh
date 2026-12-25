#!/usr/bin/env sh
# 用途：候选长度对照的基线，B/32 best权重、reset协议、固定12步，关闭注意力诊断。
# 在项目根目录、Robot环境中执行；50条序列、4个worker、seed0，与fixed9/15配对比较。
python -m experiments.stage_horizon_diagnostics.evaluate \
  --ckpt_path SwinModel/ckpt/Swin_gated_cross_attention/best_model-second-D_D-Swin-ViT-B-32.pt \
  --horizon_mode fixed \
  --no-horizon_diagnostics \
  --action_horizon 12 \
  --num_sequences 1000 \
  --num_workers 8 \
  --seed 0 \
  --ep_len 360 \
  --speed_factor 1 \
  --skip_benchmark \
  --auto_start \
  --eval_tag b32_reset_fixed12_n1000 \
  "$@"
