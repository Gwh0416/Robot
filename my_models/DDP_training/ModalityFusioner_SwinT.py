import open_clip
import torch
from torch import nn
from positional_encoding import PositionalEncoding
from torch.nn.modules.transformer import _generate_square_subsequent_mask
from einops import rearrange, repeat
from einops.layers.torch import Rearrange
from torch import Tensor
from typing import Optional, Any, Union, Callable
from src.helpers import PerceiverResampler
# 原来使用 open_clip 加载 ViT，现在改为用 timm 加载 Swin Transformer
import timm
from torchvision import transforms

from diffusion_modules import ConditionalUnet1D
from diffusers.schedulers.scheduling_ddpm import DDPMScheduler

from transformers import AutoImageProcessor, Swinv2Model, SwinModel
import torch




# -------------------------
# 以下代码保持不变，继续定义模型其他部分
# -------------------------
class ModalityFusioner(nn.Module):
    def __init__(self,
                 vision_encoder,
                 num_history=10,
                 ):
        super(ModalityFusioner, self).__init__()
        self.language_x_dim = 768
        self.vs_x_dim = 768
        self.vg_x_dim = 768
        self.num_v_token = 49 * 2
        self.num_l_token = 8
        self.decoder_dim = 768
        self.num_history = num_history

        self.vision_encoder = vision_encoder
        # 保证 vision_encoder 输出 tokens
        self.vision_encoder.output_tokens = True
        self.vision_encoder.proj = None

        self.positional_encoding1 = PositionalEncoding(self.decoder_dim, dropout=0, max_len=self.num_v_token)

        modality_fusion_layer = nn.TransformerDecoderLayer(d_model=self.decoder_dim, nhead=8, batch_first=True,
                                                           dropout=0.1)
        self.modality_fusioner = nn.TransformerDecoder(modality_fusion_layer, num_layers=2)

        self.global_1d_pool = nn.AdaptiveMaxPool1d(1)

    def forward(self, rgb_static, rgb_gripper, language_x, language_padding_mask=None, obser_padding_mask=None):
        batch_size, num_history, vs_c, vs_h, vs_w = rgb_static.shape
        batch_size, num_history, vg_c, vg_h, vg_w = rgb_gripper.shape
        batch_size, num_l_token, ld = language_x.shape

        assert num_history == self.num_history, "input data length error"
        assert vs_h == 224 and vg_h == 224, "input data format error"
        assert num_l_token == self.num_l_token, "input language token error"

        rgb_static = rgb_static.view(batch_size * self.num_history, vs_c, vs_h, vs_w)
        rgb_gripper = rgb_gripper.view(batch_size * self.num_history, vg_c, vg_h, vg_w)

        vs_x = self.vision_encoder(rgb_static)[1]  # [(b*t) tokens vd]
        vg_x = self.vision_encoder(rgb_gripper)[1]  # [(b*t) tokens vd]

        v_x = torch.cat((vs_x, vg_x), dim=1)  # [(b*t) 2*num_tokens vd]
        v_x = self.positional_encoding1(v_x)

        language_x = language_x.unsqueeze(1).repeat(1, self.num_history, 1, 1)  # [b, t, ln, ld]
        language_x = language_x.view(batch_size * self.num_history, self.num_l_token, self.decoder_dim)  # [(b*t) ln ld]

        x = self.modality_fusioner(tgt=language_x, memory=v_x)  # [(b*t) ln ld]

        x = rearrange(x, "bt ln ld -> bt ld ln")  # [(b*t) ld ln]
        x = self.global_1d_pool(x)  # [(b*t) ld 1]

        x = x.view(batch_size, self.num_history * self.decoder_dim)  # [b, t*ld]

        return x


class LanguageConnecter(nn.Module):
    def __init__(self):
        super(LanguageConnecter, self).__init__()
        self.num_latents = 8
        self.num_l_token = 16
        self.decoder_dim = 768
        self.language_resampler = PerceiverResampler(dim=self.decoder_dim, depth=2, num_latents=self.num_latents)

    def forward(self, language_x):
        batch_size, num_l_token, ld = language_x.shape
        assert num_l_token == self.num_l_token, "input language token error"

        language_x = language_x.unsqueeze(1).unsqueeze(1)  # [b, 1, 1, ln, ld]
        language_x = self.language_resampler(language_x)  # [b, 1, lan, ld]
        language_x = language_x.view(batch_size, self.num_latents, ld)

        return language_x





class DiffusionActionModel(nn.Module):
    def __init__(self,
                 vision_encoder,
                 pred_horizon=16,
                 obs_horizon=2,
                 obs_dim=768,
                 action_dim=7,
                 have_connector=True
                 ):
        super(DiffusionActionModel, self).__init__()

        self.pred_horizon = pred_horizon
        self.obs_horizon = obs_horizon
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.have_connector = have_connector

        self.nets = None
        if self.have_connector:
            self.nets = nn.ModuleDict({
                'modality_fusioner': ModalityFusioner(vision_encoder=vision_encoder, num_history=obs_horizon),
                'noise_pred_net': ConditionalUnet1D(
                    input_dim=action_dim,
                    global_cond_dim=obs_dim * obs_horizon
                ),
                'language_connecter': LanguageConnecter()
            })
        else:
            self.nets = nn.ModuleDict({
                'modality_fusioner': ModalityFusioner(vision_encoder=vision_encoder, num_history=obs_horizon),
                'noise_pred_net': ConditionalUnet1D(
                    input_dim=action_dim,
                    global_cond_dim=obs_dim * obs_horizon
                ),
            })

        num_diffusion_iters = 10
        self.num_diffusion_iters = num_diffusion_iters
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=num_diffusion_iters,
            beta_schedule='squaredcos_cap_v2',
            clip_sample=True,
            prediction_type='epsilon'
        )

    def forward(self, rgb_static, rgb_gripper, rel_actions, language_x):
        device = next(self.parameters()).device
        B = rgb_static.shape[0]

        if self.have_connector:
            language_x = self.nets['language_connecter'](language_x)

        obs_cond = self.nets['modality_fusioner'](rgb_static, rgb_gripper, language_x)
        noise = torch.randn(rel_actions.shape, device=device)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps,
            (B,), device=device
        ).long()

        noisy_actions = self.noise_scheduler.add_noise(rel_actions, noise, timesteps)
        noise_pred = self.nets['noise_pred_net'](noisy_actions, timesteps, global_cond=obs_cond)

        return noise_pred, noise

    def infer(self, rgb_statics, rgb_grippers, language_x):
        obs_cond = self.nets['modality_fusioner'](rgb_statics, rgb_grippers, language_x)
        naction = torch.randn((1, self.pred_horizon, self.action_dim), device=next(self.parameters()).device)
        self.noise_scheduler.set_timesteps(self.num_diffusion_iters)
        for k in self.noise_scheduler.timesteps:
            noise_pred = self.nets['noise_pred_net'](
                sample=naction,
                timestep=k,
                global_cond=obs_cond
            )
            naction = self.noise_scheduler.step(
                model_output=noise_pred,
                timestep=k,
                sample=naction
            ).prev_sample
        action = naction[0]
        return action


# -------------------------
# 示例主函数：使用 Swin Transformer 版的 vision_encoder 进行测试
# -------------------------
if __name__ == "__main__":
    # -------------------------
    # 定义一个包装器，使得 Swin Transformer 输出与原来 open_clip 模型保持兼容
    # 原代码中调用 vision_encoder(rgb)[1] 得到 token 序列
    # 这里我们采用 timm.create_model(..., features_only=True) 得到各层特征，再选取最后一层特征，
    # 将其 reshape 成 [B, num_tokens, C] 的格式
    # 同时增加 output_tokens 与 proj 属性以便兼容原代码
    # -------------------------
    class SwinWrapper(nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
            self.output_tokens = True
            self.proj = None

        def forward(self, x):
            # x: [B, 3, 224, 224]
            features = self.model(x)  # features: list of feature maps
            feat = features[-1]  # 选取最后一层特征, shape: [B, C, H, W]
            B, C, H, W = feat.shape
            # reshape 为 tokens: [B, H*W, C]
            tokens = feat.view(B, C, H * W).permute(0, 2, 1)
            # 为保持接口一致，返回一个元组，其中 [1] 为 tokens
            return None, tokens

    # -------------------------
    # 加载 Swin Transformer 模型
    # 这里我们使用 'swin_tiny_patch4_window7_224' 版本，同时设置 features_only=True
    # -------------------------
    # swin_model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True, features_only=True)

    image_processor = AutoImageProcessor.from_pretrained("G:\Master_Project\model\swin-tiny-patch4-window7-224")
    model = SwinModel.from_pretrained("G:\Master_Project\model\swin-tiny-patch4-window7-224")
    # model = timm.create_model('swin_tiny_patch4_window7_224', pretrained=True,
    #                           pretrained_cfg_overlay=dict(file='G:/Master_Project/model/swinv2-tiny-patch4-window16-256/pytorch_model.bin'))
    vision_encoder = SwinWrapper(model)

    # -------------------------
    # 定义图片预处理流程，与 Swin Transformer 训练时的要求一致
    # -------------------------
    image_processor = transforms.Compose([
        transforms.Resize(224),
        transforms.CenterCrop((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    print(model)
    print(image_processor)


    num_history = 10
    # 使用 timm 加载的 SwinTransformer 已在上面定义 vision_encoder 和 image_processor
    # 如果需要进行预处理，可以使用 image_processor 进行转换，此处为了测试直接随机生成
    # 构造模型时传入 vision_encoder
    # model = DiffusionActionModel(
    #     vision_encoder=vision_encoder,
    #     pred_horizon=16,
    #     obs_horizon=num_history,
    #     obs_dim=768,
    #     action_dim=7,
    #     have_connector=True  # 根据需求选择是否使用语言连接模块
    # )
    # model.eval()
    #
    # rgb_static = torch.rand(7, num_history, 3, 224, 224)
    # rgb_gripper = torch.rand(7, num_history, 3, 224, 224)
    # language_x = torch.rand(7, 10, 768)
    #
    # noise_pred, noise = model(rgb_static, rgb_gripper, torch.rand(7, 16, 7), language_x)
    # print("noise_pred shape:", noise_pred.shape)
