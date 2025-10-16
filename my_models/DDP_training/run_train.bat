@echo off
python training_save.py --training_mode first --dataset_name D_D --batch_size 32 --num_workers 8 --save_name SwinGLSA

@REM --continue_ckpt ./ckpt/model-2-first-ABC_D.pt

if %errorlevel% neq 0 (
    echo first training failed
    exit /b %errorlevel%
)
echo first training finished

python training_save.py --training_mode second --dataset_name D_D --batch_size 16 --num_workers 4 --checkpoint ./ckpt_D_D/best_model-first-D_D-SwinGLSA.pt --save_name SwinGLSA

if %errorlevel% neq 0 (
    echo second training failed
    exit /b %errorlevel%
)

echo second training finished