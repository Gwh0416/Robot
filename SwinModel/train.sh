#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

python -m runners.train --config configs/train/D_Swin_MultiModlity_first_ViT32.yaml
python -m runners.train --config configs/train/D_Swin_MultiModlity_second_ViT32.yaml

python -m runners.train --config configs/train/D_Swin_MultiModlity_first.yaml

python -m runners.train --config configs/train/D_Swin_MultiModlity_second.yaml

python -m runners.train --config configs/train/D_Swin_MultiModlity_second.yaml --continue_ckpt ckpt/Swin_gated_cross_attention/last_model-second-D_D-Swin.pt


python evaluation_calvin.py --no_gui --num_workers 2 --seed 0 --auto_start

python evaluation_calvin_task_reset.py --no_gui --num_workers 4 --seed 0 --auto_start

python evaluation_calvin_task_reset.py --ckpt_path SwinModel/ckpt/Swin_gated_cross_attention/best_model-second-D_D-Swin-ViT-B-32.pt --eval_tag 32-reset-3 --horizon_mode fixed --action_horizon 3 --num_workers 4


python evaluation_calvin.py --ckpt_path SwinModel/ckpt/Swin_gated_cross_attention/best_model-second-D_D-Swin-ViT-B-32.pt --eval_tag 12-ViT-B-32


python evaluation_calvin_task_reset.py --ckpt_path SwinModel/ckpt/Swin_gated_cross_attention/best_model-second-D_D-Swin-ViT-B-32.pt --eval_tag 32-reset-autohorizon --horizon_mode autohorizon