import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# 数据准备
# data = {
#     'Model': ['DeeR', 'HULC++', 'MDT', 'RoboUniView','SwinRobo (Ours)'],
#     'Params_M': [1000, 1000, 318, 1000,225],
#     'Avg_Length': [2.83, 3.30, 3.72, 3.85,4.09]
# }

data = {
    'Model': ['DeeR', 'RoboUniView', 'MoDE', 'SeeR-Large','SwinRobo (Ours)'],
    'Params_M': [1000, 1000, 436, 315,225],
    'Avg_Length': [2.69, 3.64, 4.01, 4.28,4.33]
}

df = pd.DataFrame(data)

# 设置颜色（可自定义）
palette = sns.color_palette("husl", len(df))

# 创建图形
plt.figure(figsize=(9, 8))
sns.set(style="whitegrid")

# 绘制散点图（气泡图），用 Avg_Length 控制点大小
scatter = plt.scatter(
    df['Params_M'], df['Avg_Length'],
    s=(df['Avg_Length']-2) * 400,  # 点大小与性能成正比
    c=palette,
    alpha=0.8,
    edgecolors='black',
    linewidths=1.0
)

# 添加数据标注
# for i, row in df.iterrows():


# for i, row in df.iterrows():
#     # if row['Model'] == 'SwinRobo (Ours)':
#     #     plt.text(
#     #         row['Params_M'] + 25,  # x方向偏移
#     #         row['Avg_Length'] + 0.05,  # y方向偏移
#     #         f"{row['Model']}\n({row['Params_M']}M, {row['Avg_Length']:.2f})",
#     #         fontsize=14,
#     #         weight='bold',
#     #         color=palette[i]
#     #     )
#
#     plt.text(
#         row['Params_M'] + 25,   # x方向偏移
#         row['Avg_Length'] + 0.05,  # y方向偏移
#         f"{row['Model']}\n({row['Params_M']}M, {row['Avg_Length']:.2f})",
#         fontsize=14,
#         weight='bold',
#         color=palette[i]
#     )

plt.text(
    df['Params_M'][0] + 25,  # x方向偏移
    df['Avg_Length'][0] + 0.05,  # y方向偏移
    f"{df['Model'][0]}\n({df['Params_M'][0]}M, {df['Avg_Length'][0]:.2f})",
    fontsize=14,
    weight='bold',
    color=palette[0]
)

plt.text(
    df['Params_M'][1] + 25,  # x方向偏移
    df['Avg_Length'][1] + 0.05,  # y方向偏移
    f"{df['Model'][1]}\n({df['Params_M'][1]}M, {df['Avg_Length'][1]:.2f})",
    fontsize=14,
    weight='bold',
    color=palette[1]
)

plt.text(
    df['Params_M'][2] + 25,  # x方向偏移
    df['Avg_Length'][2] + 0.05,  # y方向偏移
    f"{df['Model'][2]}\n({df['Params_M'][2]}M, {df['Avg_Length'][2]:.2f})",
    fontsize=14,
    weight='bold',
    color=palette[2]
)

plt.text(
    df['Params_M'][3] + 40,  # x方向偏移
    df['Avg_Length'][3],  # y方向偏移
    f"{df['Model'][3]}\n({df['Params_M'][3]}M, {df['Avg_Length'][3]:.2f})",
    fontsize=14,
    weight='bold',
    color=palette[3]
)

plt.text(
    df['Params_M'][4] + 25,  # x方向偏移
    df['Avg_Length'][4] + 0.1,  # y方向偏移
    f"{df['Model'][4]}\n({df['Params_M'][4]}M, {df['Avg_Length'][4]:.2f})",
    fontsize=14,
    weight='bold',
    color=palette[4]
)


# 坐标轴与标题设置
plt.xlabel("Model Parameters (Million)", fontsize=16)
plt.ylabel("Average Success Length", fontsize=16)
plt.title("CALVIN task_ABC_D Benchmark", fontsize=16, weight='bold')

# 设置范围
plt.xlim(150, 1050)
plt.ylim(2.5, 4.7)

# # 添加趋势线（可选）
# sns.regplot(
#     x='Params_M', y='Avg_Length', data=df,
#     scatter=False, ci=None, color='gray', linestyle='--', label='Trend'
# )

# 添加图例
# for i, m in enumerate(df['Model']):
#     plt.scatter([], [], c=[palette[i]], s=100, edgecolors='black', label=m)
# plt.legend(title="Model", bbox_to_anchor=(1.05, 1), loc='upper left')

# 优化布局与显示
plt.tight_layout()
plt.show()
