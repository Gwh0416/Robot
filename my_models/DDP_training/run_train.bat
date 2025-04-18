@echo off
python my_train_fp16.py --training_mode first --dataset_name ABC_D --batch_size 64 --num_workers 8
@REM --continue_ckpt ./ckpt/model-2-first-ABC_D.pt

if %errorlevel% neq 0 (
    echo first training failed
    exit /b %errorlevel%
)
echo first training finished

python my_train_fp16.py --training_mode second --dataset_name ABC_D --checkpoint ./ckpt/model-19-first-ABC_D-low.pt --batch_size 16 --num_workers 8

if %errorlevel% neq 0 (
    echo second training failed
    exit /b %errorlevel%
)

echo second training finished