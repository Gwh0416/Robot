


python train.py --config train_configs/ABC_Swin_MultiModlity_first.yaml

python train.py --config train_configs/ABC_Swin_MultiModlity_second.yaml



{
    "CALVIN_dataset_path" : "D:\\CALVIN-data/",
    "BERT_path": "G:\\Master_Project/model/bert-base-uncased/",
    "dataset_wo_image_path" : "G:\\Master_Project/Robot/dataset_wo_image/",
    "XLNet_path": "G:\\Master_Project/model/xlnet-base-cased/"
}

python training_save.py --training_mode first --dataset_name D_D --batch_size 128 --num_works 20 --save_name "Swin" --diffusion_model "Swin"

python training_save.py --training_mode second --dataset_name D_D --batch_size 32 --num_works 10 --save_name "Swin" --diffusion_model "Swin" --checkpoint "./ckpt_D_D/best_model-first-D_D-Swin.pt"