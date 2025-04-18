import os
import numpy as np
from PIL import Image
import copy
import torch
import torchvision.transforms as transforms
import open_clip
from data_enhence import AddPepperNoise, MySequenceColorJitter, KeepCriticalColor
import concurrent.futures
import h5py  # 引入 h5py 用于 HDF5 文件操作

def process_image(image_np, enhence_transform, myStrongCJ, colorKeeper, image_processor):
    """
    将 numpy 数组转换为 PIL Image，执行数据增强后，
    利用 image_processor 转换为 Tensor，再转换回 numpy 数组保存。
    """
    image = Image.fromarray(image_np)  # 转换为 PIL Image
    ori_image = copy.deepcopy(image)    # 保存原始图像用于颜色恢复
    image = myStrongCJ.ex(image)          # 应用颜色抖动等数据增强
    image = colorKeeper.recover_critical_color("all", ori_image, image)  # 恢复关键颜色
    image = enhence_transform(image)      # 应用额外增强流水线（例如添加椒盐噪声）
    image_tensor = image_processor(image) # 转换为 Tensor
    processed_np = image_tensor.cpu().numpy()  # 转换为 (H, W, C) 格式的 numpy 数组
    return processed_np

def process_single_file(file_name, input_dir, output_dir, vs_enhence, vg_enhence, myStrongCJ, colorKeeper, image_processor):
    """
    处理单个 npz 文件：加载数据，预处理 rgb_static 和 rgb_gripper，
    然后保存为 HDF5 文件，数据集名称与键名对应。
    """
    input_path = os.path.join(input_dir, file_name)
    # 修改输出文件后缀为 .h5
    base_name, _ = os.path.splitext(file_name)
    output_path = os.path.join(output_dir, base_name + ".h5")
    try:
        data = np.load(input_path)
    except Exception as e:
        print(f"加载 {input_path} 失败: {e}")
        return

    if "rgb_static" in data and "rgb_gripper" in data:
        processed_rgb_static = process_image(
            data["rgb_static"], vs_enhence, myStrongCJ, colorKeeper, image_processor
        )
        processed_rgb_gripper = process_image(
            data["rgb_gripper"], vg_enhence, myStrongCJ, colorKeeper, image_processor
        )
    else:
        print(f"{file_name} 中缺少 rgb_static 或 rgb_gripper，跳过...")
        return

    # 使用 h5py 保存为 HDF5 文件，并启用 gzip 压缩
    try:
        with h5py.File(output_path, 'w') as hf:
            hf.create_dataset('rgb_static', data=processed_rgb_static, compression='gzip')
            hf.create_dataset('rgb_gripper', data=processed_rgb_gripper, compression='gzip')
        print(f"已保存预处理文件: {output_path}")
    except Exception as e:
        print(f"保存 {output_path} 失败: {e}")

def offline_preprocess_npz(input_dir, output_dir, training_mode="second", max_workers=8):
    """
    遍历 input_dir 中的 npz 文件，对其中的 rgb_static 和 rgb_gripper
    进行数据增强处理，然后保存为新的 HDF5 文件到 output_dir 中，
    只保存 rgb_static 和 rgb_gripper 两个字段。使用多线程处理。
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)

    # 初始化 open_clip 的图像预处理器
    clip_vision_encoder_path = "ViT-B-32"
    clip_vision_encoder_pretrained = "openai"
    _, _, image_processor = open_clip.create_model_and_transforms(
        clip_vision_encoder_path, pretrained=".././clip_ckpt/open_clip_pytorch_model.bin"
    )

    # 根据训练模式设置增强流水线（这里只做椒盐噪声示例）
    if training_mode == "second":
        vs_enhence = transforms.Compose([AddPepperNoise(0.95, p=0.8)])
        vg_enhence = transforms.Compose([AddPepperNoise(0.95, p=0.8)])
    else:
        vs_enhence = transforms.Compose([AddPepperNoise(0.95, p=0.8)])
        vg_enhence = transforms.Compose([AddPepperNoise(0.95, p=0.8)])

    # 初始化其他自定义增强模块
    myStrongCJ = MySequenceColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.4)
    colorKeeper = KeepCriticalColor()

    # 获取 input_dir 下所有 .npz 文件
    npz_files = sorted([f for f in os.listdir(input_dir) if f.endswith('.npz')])

    # 使用 ThreadPoolExecutor 实现多线程并发处理
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = []
        for file_name in npz_files:
            future = executor.submit(
                process_single_file,
                file_name, input_dir, output_dir,
                vs_enhence, vg_enhence, myStrongCJ, colorKeeper, image_processor
            )
            futures.append(future)
        concurrent.futures.wait(futures)

if __name__ == "__main__":
    # 输入目录：存放原始 npz 文件的目录
    input_dir = "D:\\CALVIN-data\\task_ABC_D\\training"  # 请修改为实际路径
    # 输出目录：存放预处理后 HDF5 文件的目录
    output_dir = "D:\\CALVIN-data\\task_ABC_D\\training_prepare"  # 请修改为实际路径

    # 开始使用多线程进行离线预处理，保存为 HDF5 格式
    offline_preprocess_npz(input_dir, output_dir, training_mode="second", max_workers=4)








# import os
# import numpy as np
# from PIL import Image
# import copy
# import torch
# import torchvision.transforms as transforms
# import open_clip
# from data_enhence import AddPepperNoise, MySequenceColorJitter, KeepCriticalColor
# import concurrent.futures
#
# def process_image(image_np, enhence_transform, myStrongCJ, colorKeeper, image_processor):
#     """
#     将 numpy 数组转换为 PIL Image，执行数据增强后，
#     利用 image_processor 转换为 Tensor，再转换回 numpy 数组保存。
#     """
#     # 将 numpy 数组转换为 PIL Image
#     image = Image.fromarray(image_np)
#     # 保存原始图像用于颜色恢复
#     ori_image = copy.deepcopy(image)
#     # 应用数据增强（例如颜色抖动）
#     image = myStrongCJ.ex(image)
#     # 恢复图像中的关键颜色
#     image = colorKeeper.recover_critical_color("all", ori_image, image)
#     # 应用额外的增强流水线（例如添加椒盐噪声）
#     image = enhence_transform(image)
#     # 使用 image_processor 将 PIL Image 转换为 Tensor
#     image_tensor = image_processor(image)
#     # 转换为 numpy 数组，注意转换为 (H, W, C) 形式
#     processed_np = image_tensor.cpu().numpy().transpose(1, 2, 0)
#     return processed_np
#
# def process_single_file(file_name, input_dir, output_dir, vs_enhence, vg_enhence, myStrongCJ, colorKeeper, image_processor):
#     """
#     处理单个 npz 文件：加载数据，预处理 rgb_static 和 rgb_gripper，然后保存新文件。
#     """
#     input_path = os.path.join(input_dir, file_name)
#     output_path = os.path.join(output_dir, file_name)
#     try:
#         data = np.load(input_path)
#     except Exception as e:
#         print(f"加载 {input_path} 失败: {e}")
#         return
#
#     if "rgb_static" in data and "rgb_gripper" in data:
#         processed_rgb_static = process_image(
#             data["rgb_static"], vs_enhence, myStrongCJ, colorKeeper, image_processor
#         )
#         processed_rgb_gripper = process_image(
#             data["rgb_gripper"], vg_enhence, myStrongCJ, colorKeeper, image_processor
#         )
#     else:
#         print(f"{file_name} 中缺少 rgb_static 或 rgb_gripper，跳过...")
#         return
#
#     new_data = {
#         "rgb_static": processed_rgb_static,
#         "rgb_gripper": processed_rgb_gripper
#     }
#     np.savez_compressed(output_path, **new_data)
#     print(f"已保存预处理文件: {output_path}")
#
# def offline_preprocess_npz(input_dir, output_dir, training_mode="second", max_workers=8):
#     """
#     遍历 input_dir 中的 npz 文件，对其中的 rgb_static 和 rgb_gripper
#     进行数据增强处理，然后保存为新的 npz 文件到 output_dir 中，
#     只保存 rgb_static 和 rgb_gripper 两个字段。使用多线程处理。
#     """
#     if not os.path.exists(output_dir):
#         os.makedirs(output_dir)
#
#     # 初始化 open_clip 的图像预处理器（例如将 PIL Image 转换为 Tensor）
#     clip_vision_encoder_path = "ViT-B-32"
#     clip_vision_encoder_pretrained = "openai"
#     _, _, image_processor = open_clip.create_model_and_transforms(
#         clip_vision_encoder_path, pretrained=".././clip_ckpt/open_clip_pytorch_model.bin"
#     )
#
#     # 根据训练模式设置增强流水线（这里只做椒盐噪声示例）
#     if training_mode == "second":
#         vs_enhence = transforms.Compose([AddPepperNoise(0.95, p=0.8)])
#         vg_enhence = transforms.Compose([AddPepperNoise(0.95, p=0.8)])
#     else:
#         vs_enhence = transforms.Compose([AddPepperNoise(0.95, p=0.8)])
#         vg_enhence = transforms.Compose([AddPepperNoise(0.95, p=0.8)])
#
#     # 初始化其他自定义增强模块
#     myStrongCJ = MySequenceColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.4)
#     colorKeeper = KeepCriticalColor()
#
#     # 获取 input_dir 下所有 .npz 文件
#     npz_files = sorted([f for f in os.listdir(input_dir) if f.endswith('.npz')])
#
#     # 使用 ThreadPoolExecutor 实现多线程并发处理
#     with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as executor:
#         futures = []
#         for file_name in npz_files:
#             future = executor.submit(
#                 process_single_file,
#                 file_name, input_dir, output_dir,
#                 vs_enhence, vg_enhence, myStrongCJ, colorKeeper, image_processor
#             )
#             futures.append(future)
#         # 等待所有线程处理完成
#         concurrent.futures.wait(futures)
#
# if __name__ == "__main__":
#     # 输入目录：存放原始 npz 文件的目录
#     input_dir = "D:\\CALVIN-data\\task_ABC_D\\training"  # 请修改为实际路径
#     # 输出目录：存放预处理后 npz 文件的目录
#     output_dir = "D:\\CALVIN-data\\task_ABC_D\\training_prepare"  # 请修改为实际路径
#
#     # 开始使用多线程进行离线预处理
#     offline_preprocess_npz(input_dir, output_dir, training_mode="second", max_workers=12)
