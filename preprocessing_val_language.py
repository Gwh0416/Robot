import torch
from omegaconf import OmegaConf
from transformers import BertModel, BertTokenizer
import open_clip

def preprocessing_val_languages_bert(val_annotations):
    import json

    loaded_config = dict()
    with open('config_path.json', 'r') as f:
        loaded_config = json.load(f)
    BERT_PATH = loaded_config["BERT_path"]

    tokenizer = BertTokenizer.from_pretrained(BERT_PATH)
    bert = BertModel.from_pretrained(BERT_PATH)
    new_val_annotations = dict()
    for task, text in val_annotations.items():
        text = [task.replace("_"," "), text[0]]
        tokens_info = tokenizer(text,
                        padding="max_length",
                        max_length=16,
                        truncation=True,
                        return_tensors="pt"
                        )
        languages_x_dict = bert(input_ids=tokens_info["input_ids"], attention_mask=tokens_info["attention_mask"]) 
        languages_x = languages_x_dict["last_hidden_state"].detach()
        tokens_mask = tokens_info["attention_mask"]
        new_val_annotations[task] = {"text": text, "languages_x": languages_x}

    return new_val_annotations
    
def preprocessing_val_languages_clip(val_annotations):
    # create text encoder
    clip_vision_encoder_path: str = "ViT-L-14"
    clip_vision_encoder_pretrained: str = "openai"
    clip_encoder, _, image_processor = open_clip.create_model_and_transforms(
        clip_vision_encoder_path, pretrained="./my_models/DDP_training/clip_ckpt/ViT-L-14/open_clip_pytorch_model.bin"
    )
    text_encoder = clip_encoder

    tokenizer = open_clip.get_tokenizer('ViT-L-14')

    new_val_annotations = dict()
    for task, text in val_annotations.items():
        text = [task.replace("_"," "), text[0]]
        tokens_info = tokenizer(text)
        languages_x = text_encoder.encode_text(tokens_info).unsqueeze(1).detach()
        new_val_annotations[task] = {"text": text, "languages_x": languages_x}

    return new_val_annotations

# def preprocessing_val_languages_clip(val_annotations, device="cpu"):
#     # —— 1. 创建 CLIP text encoder & tokenizer ——
#     clip_vision_encoder_path: str = "ViT-B-32"
#     clip_vision_encoder_pretrained: str = "openai"
#     clip_model, _, _ = open_clip.create_model_and_transforms(
#         clip_vision_encoder_path, pretrained="./my_models/DDP_training/clip_ckpt/open_clip_pytorch_model.bin"
#     )
#     # model_name = "ViT-L-14"
#     # clip_model, _, _ = open_clip.create_model_and_transforms(
#     #     model_name, pretrained="openai"
#     # )
#     clip_model = clip_model.to(device).eval()
#
#
#     tokenizer = open_clip.get_tokenizer(clip_vision_encoder_path)
#
#     new_val_annotations = {}
#     for task, text_list in val_annotations.items():
#         # text_list 原来是 [human_readable, ...]，我们把它和 task name 拼一起
#         texts = [task.replace("_", " "), text_list[0]]
#
#         # —— 2. Tokenize ——
#         tokens = tokenizer(
#             texts,
#             padding="max_length",
#             truncation=True,
#             max_length=77,
#             return_tensors="pt"
#         ).to(device)
#
#         # —— 3. Encode ——
#         with torch.no_grad():
#             feats = clip_model.encode_text(
#                 tokens["input_ids"],
#                 tokens["attention_mask"]
#             )  # -> [2, embed_dim], embed_dim=768 for L‑14
#
#         # 存回 CPU，后面 eval 用 .to(self.device) 即可
#         new_val_annotations[task] = {
#             "text": texts,
#             "languages_x": feats.cpu()   # Tensor of shape [2, dim]
#         }
#
#     return new_val_annotations

    


if __name__ == "__main__":
    val_annotations = OmegaConf.load("./calvin_models/conf/annotations/new_playtable_validation.yaml")
    print(preprocessing_val_languages(val_annotations))
