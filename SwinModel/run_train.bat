@echo off
cd /d %~dp0

python -m runners.train --config configs/train/D_Swin_MultiModlity_first.yaml

if %errorlevel% neq 0 (
    echo first training failed
    exit /b %errorlevel%
)
echo first training finished

python -m runners.train --config configs/train/D_Swin_MultiModlity_second.yaml

if %errorlevel% neq 0 (
    echo second training failed
    exit /b %errorlevel%
)

echo second training finished
