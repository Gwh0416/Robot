@echo off
cd /d %~dp0

python -m runners.training_save --training_mode first --dataset_name D_D --batch_size 64 --num_workers 8 --save_name "New_2" --diffusion_model "Swin"

if %errorlevel% neq 0 (
    echo first training failed
    exit /b %errorlevel%
)
echo first training finished

python -m runners.training_save --training_mode second --dataset_name D_D --batch_size 8 --num_workers 4 --save_name "New_2" --diffusion_model "Swin" --checkpoint "./ckpt_D_D/best_model-first-D_D-New_2.pt"

if %errorlevel% neq 0 (
    echo second training failed
    exit /b %errorlevel%
)

echo second training finished




@REM python -m legacy.training_second --dataset_name D_D --batch_size 16 --num_workers 10 --save_name "All" --diffusion_model "Swin"
@REM
@REM if %errorlevel% neq 0 (
@REM     echo second training failed
@REM     exit /b %errorlevel%
@REM )
@REM
@REM echo second training finished
