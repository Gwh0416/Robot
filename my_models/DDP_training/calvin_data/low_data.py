# import numpy as np
#
# data = np.load(f"D:\CALVIN-data\\task_ABC_D\\training\\lang_annotations\\auto_lang_ann.npy", allow_pickle=True).item()
#
# print(len(data['language']['task']))
# print(len(data['language']['ann']))
# print(len(data['info']['indx']))
# print(data['language']['task'])


# import numpy as np
#
# # 加载原始数据字典
# input_file = r"D:\CALVIN-data\task_ABC_D\training\lang_annotations\auto_lang_ann.npy"
# data = np.load(input_file, allow_pickle=True).item()
#
# # 打印原始长度，确认三个数据的数量
# print("原始 task 数量:", len(data['language']['task']))
# print("原始 ann 数量:", len(data['language']['ann']))
# print("原始 indx 数量:", len(data['info']['indx']))
#
# # 设定采样步长
# step = 10
#
# # 对三个数据按照相同的索引步长进行采样
# new_tasks = data['language']['task'][::step]
# new_anns = data['language']['ann'][::step]
# new_indxs = data['info']['indx'][::step]
#
# # 打印新数据的长度，方便验证
# print("新 task 数量:", len(new_tasks))
# print("新 ann 数量:", len(new_anns))
# print("新 indx 数量:", len(new_indxs))
#
# # 构造新的数据字典，只包含这三个数据
# new_data = {
#     "language": {
#         "task": new_tasks,
#         "ann": new_anns
#     },
#     "info": {
#         "indx": new_indxs
#     }
# }
#
# # 保存新的数据字典到新文件，文件格式可以用 .npy
# output_file = r"auto_lang_ann.npy"
# np.save(output_file, new_data)
# print("新数据已保存到:", output_file)


# import numpy as np
# from collections import Counter
#
# # 加载原始数据
# input_file = r"D:\CALVIN-data\task_ABC_D\training\lang_annotations\auto_lang_ann.npy"
# data = np.load(input_file, allow_pickle=True).item()
#
# # 假设 data['language']['task'] 是一个列表，比如：
# # ["move_slider_right", "lift_blue_block_table", "move_slider_right", ...]
# tasks = data['language']['task']
#
# # 统计每个任务类别的次数
# task_counts = Counter(tasks)
#
# # 按类别打印输出
# for task, count in task_counts.items():python main1.py --workers 0 --dataset MNIST --imb_factor 0.01 --lr 0.01 --b 64 --epochs 100 --data ./data --root_log ./log --mark MNIST
#     print(f"{task}: {count}")

import numpy as np

# 加载原始数据字典
input_file = r"D:\CALVIN-data\task_ABC_D\training\lang_annotations\auto_lang_ann.npy"
data = np.load(input_file, allow_pickle=True).item()

# 获取原始列表
orig_tasks = data['language']['task']   # 任务类别列表（可能有重复）
orig_anns  = data['language']['ann']     # 任务对应的注释（每个样本一个注释，且不重复）
orig_indx  = data['info']['indx']         # 对应的索引数据（可能是列表或数组）

# 记录每个类别已经选择的样本数
counts = {}
selected_indices = []

# 遍历所有样本，按照出现顺序，对每个类别最多选取100个样本
for i, task in enumerate(orig_tasks):
    # 如果该类别还没有出现，初始化计数
    if task not in counts:
        counts[task] = 0
    # 如果该类别还未达到100个，则保留该索引
    if counts[task] < 100:
        selected_indices.append(i)
        counts[task] += 1

# 打印每个类别实际选择的数量（可选）
print("各类别选择的样本数量：")
for task, count in counts.items():
    print(f"{task}: {count}")

# 根据选中的索引构造新数据，每个字段都只保留相应的样本
new_tasks = [orig_tasks[i] for i in selected_indices]
new_anns  = [orig_anns[i]  for i in selected_indices]
new_indx  = [orig_indx[i]  for i in selected_indices]

# 构造新的数据字典
new_data = {
    "language": {
        "task": new_tasks,
        "ann": new_anns
    },
    "info": {
        "indx": new_indx
    }
}

# 保存新的数据字典到新文件
output_file = r"auto_lang_ann.npy"
np.save(output_file, new_data)

print("新数据已保存到:", output_file)
