#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

python -m runners.train --config configs/train/ABC_Swin_MultiModlity_first.yaml

python -m runners.train --config configs/train/ABC_Swin_MultiModlity_second.yaml

# 可选：直接运行 training_save 主链
# python -m runners.training_save --training_mode first --dataset_name D_D --batch_size 128 --num_workers 20 --save_name "Swin" --diffusion_model "Swin"
# python -m runners.training_save --training_mode second --dataset_name D_D --batch_size 32 --num_workers 10 --save_name "Swin" --diffusion_model "Swin" --checkpoint "./ckpt_D_D/best_model-first-D_D-Swin.pt"
