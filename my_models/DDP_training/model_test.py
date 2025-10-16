import torch
import open_clip
from open_clip.tokenizer import HFTokenizer

if __name__ == "__main__":

    print("test")


    # EVA02: [('EVA02-B-16', 'merged2b_s8b_b131k'), ('EVA02-L-14', 'merged2b_s4b_b131k'),
    #         ('EVA02-L-14-336', 'merged2b_s6b_b61k'), ('EVA02-E-14', 'laion2b_s4b_b115k'),
    #         ('EVA02-E-14-plus', 'laion2b_s9b_b144k')]

    def count_params(module):
        total = sum(p.numel() for p in module.parameters())
        trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
        return total, trainable

    # clip_vision_encoder_path: str = "ViT-L-14"
    # clip_vision_encoder_pretrained: str = "./clip_ckpt/META-l14/metaclip_l14_fullcc2.5b.bin"
    # clip_encoder, _, image_processor = open_clip.create_model_and_transforms(
    #     clip_vision_encoder_path, pretrained=clip_vision_encoder_pretrained
    # )
    # print(clip_encoder)
    # total_visual, trainable_visual = count_params(clip_encoder.visual)
    # print(f"clip_encoder.visual total params: {total_visual} ({total_visual / 1e6:.3f}M)")
    # print(f"clip_encoder.visual trainable params: {trainable_visual} ({trainable_visual / 1e6:.3f}M)")
    #
    # total_transformer, trainable_transformer = count_params(clip_encoder.transformer)
    # print(f"clip_encoder.transformer total params: {total_transformer} ({total_transformer / 1e6:.3f}M)")
    # print(f"clip_encoder.transformer trainable params: {trainable_transformer} ({trainable_transformer / 1e6:.3f}M)")


    #
    # calvin_dataset = CalvinDataset(
    #     dataset_name="ABCD_D",
    #     image_processor=image_processor,
    #     obs_horizon=14,
    #     pred_horizon=16,
    #     training_mode="second",
    #     test=True
    # )
    #
    # calvin_dataset.__getitem__(80080) #980