#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

python -m runners.train --config configs/train/D_Swin_MultiModlity_first.yaml

python -m runners.train --config configs/train/D_Swin_MultiModlity_second.yaml

python -m runners.train --config configs/train/D_Swin_MultiModlity_second.yaml --continue_ckpt ckpt/Swin_gated_cross_attention/last_model-second-D_D-Swin.pt


python .\evaluation_calvin.py --no_gui --num_workers 4