@echo off
python my_train_fp16.py --training_mode first --dataset_name ABC_D --batch_size 64 --num_workers 10 --save_name ViT-B-16

@REM --continue_ckpt ./ckpt/model-2-first-ABC_D.pt

if %errorlevel% neq 0 (
    echo first training failed
    exit /b %errorlevel%
)
echo first training finished

python my_train_fp16.py --training_mode second --dataset_name ABC_D --batch_size 16 --num_workers 10 --checkpoint ./ckpt/best_model-first-ABC_D-ViT-B-16.pt --save_name ViT-B-16

if %errorlevel% neq 0 (
    echo second training failed
    exit /b %errorlevel%
)

echo second training finished