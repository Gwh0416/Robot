



python my_train_fp16.py --training_mode second --dataset_name ABC_D --continue_ckpt ./ckpt/model-9-second-ABC_D-SwinT.pt --batch_size 16 --num_workers 8


python my_train_fp16.py --training_mode first --dataset_name ABC_D --batch_size 64 --num_workers 8

python my_train_fp16.py --training_mode second --dataset_name ABC_D --batch_size 32 --num_workers 8 --checkpoint ./ckpt/model-19-first-ABC_D-spm.pt