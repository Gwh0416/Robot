# import numpy as np
#
# path = "D:\CALVIN-data\\task_ABC_D\\validation\\episode_0000000.npz"
# # arr = np.load(path, allow_pickle=True)             # 默认 allow_pickle=False
# # print(arr)                        # 打印数组内容
# # print("shape:", arr.shape, "dtype:", arr.dtype)
#
#
# with np.load(path, allow_pickle=False) as npz:
#     print("keys:", npz.files)    # npz.files 是文件内数组名称的列表
#     for name in npz.files:
#         arr = npz[name]
#         print(name, "shape=", arr.shape, "dtype=", arr.dtype)
#         print(arr)               # 打印该数组内容


import os
import argparse
import numpy as np
from PIL import Image

def array_to_image(arr):
    arr = np.asarray(arr)
    # 处理 channel-first (C,H,W) -> (H,W,C)
    if arr.ndim == 3 and arr.shape[0] in (1,3,4) and arr.shape[0] <= 4 and arr.shape[0] != arr.shape[2]:
        # 很可能是 (C,H,W)
        C, H, W = arr.shape
        arr = np.transpose(arr, (1, 2, 0))

    # 如果是灰度 (H,W) -> 转成单通道图像
    if arr.ndim == 2:
        mode = 'L'
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = arr[:, :, 0]
        mode = 'L'
    elif arr.ndim == 3 and arr.shape[2] in (3,4):
        mode = 'RGBA' if arr.shape[2] == 4 else 'RGB'
    else:
        raise ValueError(f"无法识别数组形状以转换为图像: shape={arr.shape}")

    # 处理数据类型：float -> 假定在 [0,1]，scale 到 0-255；其他类型转为 uint8 并 clip
    if np.issubdtype(arr.dtype, np.floating):
        # 若在 0..1 范围则 scale，否则尝试归一化再 scale（谨慎）
        vmin, vmax = float(arr.min()), float(arr.max())
        if 0.0 <= vmin and vmax <= 1.0:
            arr = (arr * 255.0).round().astype(np.uint8)
        else:
            # 不是 0-1，做线性归一化到 0-255（避免信息丢失）
            if vmax == vmin:
                arr = np.clip(arr, 0, 1)
                arr = (arr * 255.0).round().astype(np.uint8)
            else:
                arr = ((arr - vmin) / (vmax - vmin) * 255.0).round().astype(np.uint8)
    else:
        # 整数类型，直接 clip 到 0-255 并转换
        if not np.issubdtype(arr.dtype, np.uint8):
            arr = np.clip(arr, 0, 255).astype(np.uint8)

    return Image.fromarray(arr, mode=mode)

def process_range(input_dir, output_dir, start, end, prefix="episode_", pad=7, key="rgb_static", overwrite=False):
    os.makedirs(output_dir, exist_ok=True)
    for idx in range(start, end + 1):
        seq = str(idx).zfill(pad)
        fname = f"{prefix}{seq}.npz"
        path = os.path.join(input_dir, fname)
        if not os.path.isfile(path):
            print(f"跳过，文件不存在: {path}")
            continue
        try:
            with np.load(path, allow_pickle=False) as npz:
                if key not in npz:
                    print(f"跳过，key '{key}' 不在文件中: {path}")
                    continue
                arr = npz[key]
        except Exception as e:
            print(f"加载失败 {path}: {e}")
            continue

        try:
            img = array_to_image(arr)
        except Exception as e:
            print(f"数组无法转换为图像 {path}: {e}")
            continue

        out_name = f"{prefix}{seq}.png"  # 或者其他命名规则
        out_path = os.path.join(output_dir, out_name)
        if os.path.exists(out_path) and not overwrite:
            print(f"文件已存在，跳过: {out_path}")
            continue
        try:
            img.save(out_path)
            print(f"已保存: {out_path}")
        except Exception as e:
            print(f"保存失败 {out_path}: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="从 npz 中提取 rgb_static 并保存为图片")
    parser.add_argument("--input_dir",default="D:\\CALVIN-data\\task_ABC_D\\validation")
    parser.add_argument("--output_dir", default="D:\CALVIN-data\some_example\\turn on the led_depth")
    parser.add_argument("--start", type=int, default=24131)
    parser.add_argument("--end", type=int, default=24195)
    parser.add_argument("--prefix", default="episode_", help="文件名前缀，默认 'episode_'")
    parser.add_argument("--pad", type=int, default=7, help="序号零填充长度，默认 7")
    parser.add_argument("--key", default="depth_static", help="npz 中的 key，默认 'rgb_static'")
    parser.add_argument("--overwrite", action="store_true", help="若已存在图片则覆盖")
    args = parser.parse_args()

    process_range(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        start=args.start,
        end=args.end,
        prefix=args.prefix,
        pad=args.pad,
        key=args.key,
        overwrite=args.overwrite
    )
