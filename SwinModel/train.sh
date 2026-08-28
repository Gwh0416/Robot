#!/usr/bin/env bash
set -e

cd "$(dirname "$0")"

python -m runners.train --config configs/train/D_Swin_MultiModlity_first.yaml

python -m runners.train --config configs/train/D_Swin_MultiModlity_second.yaml
