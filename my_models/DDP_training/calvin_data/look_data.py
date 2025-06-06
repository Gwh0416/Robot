import numpy as np

# 加载npz文件
file_path = 'D:\\CALVIN-data\\task_ABC_D\\training\\episode_0000000.npz'  # 替换为你的npz文件路径
data = np.load(file_path)

# 输出文件中的所有内容和每个数组的shape
for key in data.files:
    print(f"Key: {key}")
    print(f"Shape: {data[key].shape}")
    print(f"Data: {data[key]}")
    print("-" * 40)


# rgb_static
# rgb_gripper
# depth_static
# depth_gripper