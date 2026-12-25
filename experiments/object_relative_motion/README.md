# Motion 和普通 DDPM 的原版训练流程

在仓库根目录执行。默认只训练 Motion，训练结束后自行启动推理。

```powershell
& '.\experiments\object_relative_motion\train.ps1'
& '.\experiments\object_relative_motion\infer.ps1' -NumWorkers 8
```

如需单独训练普通 DDPM 对照，用以下两条命令。该版本直接运行原版 DiffusionActionModel，不加载运动标签，也不安装运动头。

```powershell
& '.\experiments\object_relative_motion\train.ps1' -Arm baseline
& '.\experiments\object_relative_motion\infer.ps1' -Arm baseline -NumWorkers 8
```

| 项目 | 第一阶段 | 第二阶段 |
|---|---:|---:|
| 轮数 | 15 | 15 |
| 批量 | 32 | 16 |
| DataLoader worker | 8 | 6 |
| 每个 worker 预取批数 | 1 | 1 |
| 阶段起始种子 | 416 | 416 |

两组都使用 ViT-B/32，按原始窗口顺序训练。Lightning Fabric 负责 16-mixed、反向传播和 worker 初始化。增强与语言抽样直接调用原版数据集实现。每个阶段从同一种子初始化，脚本保留 PYTHONHASHSEED=416，固定语言集合的遍历顺序。旧实验启动时的哈希种子未知，无法保证逐样本复现历史权重。

正式结果分别保存在本目录的 `runs/b32_fabric/motion` 和 `runs/b32_fabric/baseline`。新训练只复用经校验的运动标签缓存和原版 CLIP 预训练权重。每轮保存 `last.pt`、按平均训练损失选取 `best.pt`，并维护 `train_loss.log`。第二阶段加载本组的 `first/best.pt`。中断后原命令续训，从上个完整 epoch 后开始。worker 数会影响随机增强，续训时保持不变。

推理默认使用对应组的 `second/best.pt`，固定执行 12 步，评测 `task_ABC_D/validation` 的 1000 条序列，复用历史 4.128 结果作对照。旧 Motion 权重及评测仍在 `runs/b32`，需要查看旧结果时可以向推理脚本传入 `-RunDir '.\experiments\object_relative_motion\runs\b32'`。
