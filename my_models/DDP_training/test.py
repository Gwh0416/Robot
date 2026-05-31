import numpy as np

data = np.load("D:\CALVIN-data\\task_ABCD_D\\training\\lang_annotations\\auto_lang_ann.npy", allow_pickle=True).item()
indx = data["info"]["indx"]
print(indx)
total_frames = sum(int(end) - int(start) + 1 for start, end in indx)
print("总帧数：", total_frames)


# import numpy as np
# from pathlib import Path
# import shutil
# import argparse
# import sys
#
# def load_obj(path):
#     obj = np.load(path, allow_pickle=True)
#     # 如果是包含一个对象的 ndarray，取出 item()
#     if isinstance(obj, np.ndarray) and obj.dtype == object and obj.size == 1:
#         return obj.item()
#     return obj
#
# def find_indx_in_obj(obj):
#     # 尝试常见嵌套结构查找 indx 字段
#     if isinstance(obj, dict):
#         # 直接键
#         if "indx" in obj:
#             return obj["indx"]
#         # anns -> info -> indx
#         if "anns" in obj and isinstance(obj["anns"], dict):
#             a = obj["anns"]
#             if "info" in a and isinstance(a["info"], dict) and "indx" in a["info"]:
#                 return a["info"]["indx"]
#         # info -> indx
#         if "info" in obj and isinstance(obj["info"], dict) and "indx" in obj["info"]:
#             return obj["info"]["indx"]
#         # 递归查找（深度有限）
#         for v in obj.values():
#             if isinstance(v, dict):
#                 found = find_indx_in_obj(v)
#                 if found is not None:
#                     return found
#     return None
#
# def normalize_pairs(indx):
#     # 将 indx 转为 list of (start,end) 的整数元组
#     arr = indx
#     if isinstance(arr, (list, tuple)):
#         try:
#             # 可能是 list of tuples 或 list of [s,e]
#             pairs = [(int(x[0]), int(x[1])) for x in arr]
#             return pairs
#         except Exception:
#             pass
#     # 转为 numpy 数组再处理
#     a = np.array(indx)
#     if a.ndim == 2 and a.shape[1] >= 2:
#         starts = a[:,0].astype(int)
#         ends   = a[:,1].astype(int)
#         return list(zip(starts.tolist(), ends.tolist()))
#     raise ValueError("无法识别 indx 的结构，请打印 indx 检查格式。")
#
# def copy_ranges_from_npfile(npy_path, src_dir, dst_dir,
#                             prefix="episode_", pad_width=7, ext=".npz",
#                             overwrite=False, show_progress=True):
#     npy_path = Path(npy_path)
#     src_dir = Path(src_dir)
#     dst_dir = Path(dst_dir)
#     dst_dir.mkdir(parents=True, exist_ok=True)
#
#     data = load_obj(npy_path)
#     indx = find_indx_in_obj(data)
#     if indx is None:
#         # 直接尝试把 data 当作 indx
#         indx = data
#
#     pairs = normalize_pairs(indx)
#
#     total_to_copy = 0
#     copied = 0
#     missing = []
#     skipped = 0
#
#     # 预计算总数用于显示（可选）
#     for s,e in pairs:
#         s_i = int(s)
#         e_i = int(e)
#         if e_i < s_i:
#             s_i, e_i = e_i, s_i
#         total_to_copy += (e_i - s_i + 1)
#
#     print(f"发现 {len(pairs)} 个区间，总共预期复制 {total_to_copy} 个文件。")
#     # tqdm 可选显示
#     use_tqdm = False
#     if show_progress:
#         try:
#             from tqdm import tqdm
#             use_tqdm = True
#         except Exception:
#             use_tqdm = False
#
#     iterator = pairs
#     if use_tqdm:
#         # 扁平化到所有 indices 以显示单一进度条
#         all_indices = []
#         for s,e in pairs:
#             s_i = int(s); e_i = int(e)
#             if e_i < s_i:
#                 s_i, e_i = e_i, s_i
#             all_indices.extend(range(s_i, e_i+1))
#         iterable = tqdm(all_indices, desc="Copying files")
#     else:
#         # 若无 tqdm，则逐区间处理并打印简短进度
#         iterable = []
#         for s,e in pairs:
#             s_i = int(s); e_i = int(e)
#             if e_i < s_i:
#                 s_i, e_i = e_i, s_i
#             iterable.extend(range(s_i, e_i+1))
#
#     for idx in iterable:
#         fname = f"{prefix}{idx:0{pad_width}d}{ext}"
#         src_fp = src_dir / fname
#         dst_fp = dst_dir / fname
#         if not src_fp.exists():
#             missing.append(str(src_fp))
#             continue
#         if dst_fp.exists() and not overwrite:
#             skipped += 1
#             continue
#         # copy2 保留 metadata
#         shutil.copy2(src_fp, dst_fp)
#         copied += 1
#
#     print("复制完成。")
#     print(f"已复制: {copied}")
#     print(f"跳过(已存在且未覆盖): {skipped}")
#     print(f"缺失文件数: {len(missing)}")
#     if missing:
#         print("缺失部分文件（示例最多20条）：")
#         for p in missing[:20]:
#             print("  ", p)
#     return {"total_expected": total_to_copy, "copied":copied, "skipped":skipped, "missing":missing}
#
# def main():
#     parser = argparse.ArgumentParser(description="根据 npy 中的 indx 区间，从大文件夹复制 episode_XXXXXX.npz 文件到目标文件夹。")
#     parser.add_argument("--npy_file", default="D:\CALVIN-data\\task_ABCD_D\\training\\lang_annotations\\auto_lang_ann.npy")
#     parser.add_argument("--src_dir", default="D:\CALVIN-data\\task_ABCD_D\\training")
#     parser.add_argument("--dst_dir", default="H:\CALVIN-data\\task_ABCD_D\\training")
#     parser.add_argument("--prefix", default="episode_", help="文件名前缀，默认 'episode_'")
#     parser.add_argument("--pad", type=int, default=7, help="索引补零位数，默认 7")
#     parser.add_argument("--ext", default=".npz", help="文件扩展名，默认 .npz")
#     parser.add_argument("--overwrite", action="store_true", help="是否覆盖目标已存在的文件")
#     args = parser.parse_args()
#
#     copy_ranges_from_npfile(
#         args.npy_file, args.src_dir, args.dst_dir,
#         prefix=args.prefix, pad_width=args.pad, ext=args.ext,
#         overwrite=args.overwrite
#     )
#
# if __name__ == "__main__":
#     main()






# class ModalityFusioner(nn.Module):
#     def __init__(self,
#                  vision_encoder,
#                  num_history=10,
#                  ):
#         super(ModalityFusioner, self).__init__()
#         clip_dim = 768  # CLIP‑ViT‑B/32/16 的 hidden size
#         self.language_x_dim = clip_dim
#         self.vs_x_dim = clip_dim
#         self.vg_x_dim = clip_dim
#         self.num_v_token = 196 * 4  # 每帧 static/gripper 各49 token  ViT-B-16为196
#         self.num_l_token = 1  # 现在只有 1 个全局文本 token
#         self.decoder_dim = clip_dim
#         self.num_history = num_history
#
#         # self.vision_encoder = vision_encoder
#         # self.vision_encoder.output_tokens = True
#         # self.vision_encoder.proj = None
#
#         self.vision_encoder_rgb = vision_encoder
#         self.vision_encoder_rgb.output_tokens = True
#         self.vision_encoder_rgb.proj = None
#
#         self.vision_encoder_depth = vision_encoder
#         self.vision_encoder_depth.output_tokens = True
#         self.vision_encoder_depth.proj = None
#
#         # 只对视觉 tokens 加位置编码
#         self.positional_encoding1 = PositionalEncoding(
#             self.decoder_dim, dropout=0, max_len=self.num_v_token
#         )
#
#         # decoder 层，把 language token(s) 当 tgt，视觉 tokens 当 memory
#         layer = nn.TransformerDecoderLayer(
#             d_model=self.decoder_dim, nhead=8,
#             batch_first=True, dropout=0.1
#         )
#         self.modality_fusioner = nn.TransformerDecoder(layer, num_layers=2)
#
#         # 最后做一下 1D 全局池化
#         self.global_1d_pool = nn.AdaptiveMaxPool1d(1)
#         # self.layer_scale_vs = nn.Parameter(1e-5 * torch.ones(clip_dim))
#         # self.layer_scale_vg = nn.Parameter(1e-5 * torch.ones(clip_dim))
#
#
#         self.rgb_static_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         self.rgb_gripper_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         self.depth_static_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         self.depth_gripper_attention = nn.MultiheadAttention(
#             embed_dim=clip_dim,
#             num_heads=8,
#             dropout=0.1,
#             batch_first=True
#         )
#
#         #
#         # # 融合投影层
#         # self.fusion_proj = nn.Linear(2 * clip_dim, clip_dim)
#         self.layer_norm_vs = nn.LayerNorm(clip_dim)
#         self.layer_norm_vg = nn.LayerNorm(clip_dim)
#         self.layer_norm_vds = nn.LayerNorm(clip_dim)
#         self.layer_norm_vdg = nn.LayerNorm(clip_dim)
#
#
#     def forward(self, rgb_static, rgb_gripper, depth_static, depth_gripper, language_x, *args, **kwargs):
#         """
#         rgb_static: [B, T, 3, 224, 224]
#         rgb_gripper: [B, T, 3, 224, 224]
#         depth_static: [B, T, 3, 224, 224]
#         depth_gripper: [B, T, 3, 224, 224]
#         """
#         B, T, _, H, W = rgb_static.shape
#         assert T == self.num_history
#
#         # flatten 时序维度，用同一个 vision encoder
#         rs = rgb_static.view(B * T, 3, H, W)
#         rg = rgb_gripper.view(B * T, 3, H, W)
#         vs = self.vision_encoder_rgb(rs)[1]
#         vg = self.vision_encoder_rgb(rg)[1]
#
#         ds = depth_static.view(B * T, 3, H, W)
#         dg = depth_gripper.view(B * T, 3, H, W)
#         vds = self.vision_encoder_depth(ds)[1]
#         vdg = self.vision_encoder_depth(dg)[1]
#
#
#         # 交叉注意力，加权add
#         # static
#         vs_q, _ = self.rgb_static_attention(query=vs, key=vds, value=vds)
#
#         vs_q = torch.add(vs_q, vs)
#         vs_q = self.layer_norm_vs(vs_q)
#         vds_q, _ = self.depth_static_attention(query=vds, key=vs, value=vs)
#         # vs_fused = torch.add(vs_q, vds_q)
#         vds_q = torch.add(vds_q, vds)
#         vds_q = self.layer_norm_vds(vds_q)
#
#         # gripper
#         vg_q, _ = self.rgb_gripper_attention(query=vg, key=vdg, value=vdg)
#         vg_q = torch.add(vg_q, vg)
#         vg_q = self.layer_norm_vg(vg_q)
#         vdg_q, _ = self.depth_gripper_attention(query=vdg, key=vg, value=vg)
#         # vg_fused = torch.add(vg_q, vdg_q)
#         vdg_q = torch.add(vdg_q, vdg)
#         vdg_q = self.layer_norm_vdg(vdg_q)
#
#         # vs_add = self.layer_norm_vs(vs + vs_fused * self.layer_scale_vs)
#         # vg_add = self.layer_norm_vg(vg + vg_fused * self.layer_scale_vg)
#         # v_x = torch.cat((vs_add, vg_add), dim=1)
#         v_x = torch.cat((vs_q, vg_q, vds_q, vdg_q), dim=1)
#
#         v_x = self.positional_encoding1(v_x)
#
#         # 处理 language token，添加时序维度后展平
#         # print(language_x.shape)
#         lang = language_x.unsqueeze(1).unsqueeze(2)
#         lang = lang.repeat(1, T, 1, 1)
#         # print(B , T, self.decoder_dim)
#         lang = lang.view(B * T, 1, self.decoder_dim)
#
#         # TransformerDecoder: tgt=lang, memory=v_x
#         x = self.modality_fusioner(tgt=lang, memory=v_x)
#
#         x = rearrange(x, "bt ln ld -> bt ld ln")
#         x = self.global_1d_pool(x).squeeze(-1)
#         x = x.view(B, T * self.decoder_dim)
#         return x
