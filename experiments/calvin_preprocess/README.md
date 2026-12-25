# CALVIN 训练数据预处理

从项目根目录运行。第一条命令只需在首次使用时执行，出现 `[ready]` 后即可训练。

```powershell
& '.\experiments\calvin_preprocess\prepare.ps1'
& '.\experiments\depth_state_scratch\abc_d.ps1' -Stage Train
```

推理仍按原流程读取验证环境和模型，默认评测完整 1000 条序列。

```powershell
& '.\experiments\depth_state_scratch\abc_d.ps1' -Stage Infer
```

## 保存内容

脚本从 `config_path.json` 的 `CALVIN_dataset_path` 定位原数据盘。当前读取
`D:\CALVIN-data\task_ABC_D\training`，输出到
`D:\CALVIN-data\preprocessed\task_ABC_D\training`，不修改原文件。
ABC_D 的 803,693 个 16 步动作窗口使用 535,359 个不同的观测帧，共约 126.58 GiB。
同一帧只保存一次，训练仍遍历全部窗口。

- 保留两路 RGB 原始像素。原视觉分支的深度图按原 PIL 转换保存一个灰度通道，读取时恢复相同的三个通道。
- 使用原始浮点深度和机器人观测调用同一个 `encode_observation`，以 float32 保存 4×64×64 连续深度与有效性掩码、25 维状态。训练只取第二个观测帧的条件。
- 训练时按需映射分片，继续在线执行原来的颜色增强、椒盐噪声、CLIP 图像变换和可训练 ViT 前向。语言仍由原流程编码与抽样，动作仍读原来的 `dataset_wo_image_ABC_D.pkl`。请保留标注、动作文件和原数据集。
- 训练沿用原 Fabric 配置、窗口顺序、优化器和损失，第二阶段仍从第一阶段的 `best.pt` 初始化。复现实验时应保持相同的 worker 个数和 batch 大小。

## D_D 的 Depth + State 与 ViT-B/16

已有 D_D 缓存可直接复用。先训练，再按需执行推理。

```powershell
& '.\experiments\depth_state_scratch\d_d_b16.ps1' -Stage Train
& '.\experiments\depth_state_scratch\d_d_b16.ps1' -Stage Infer
```

默认只训练 Depth + State，两个阶段各 15 轮。第一阶段 batch 为 32，第二阶段全量微调视觉编码器时，按 12 GB 显存配置将 batch 设为 4。可在首次训练时用 `-FirstBatchSize` 和 `-SecondBatchSize` 调整。视觉编码器使用本地 `ViT-B-16` 权重，语言编码器仍为 `ViT-L-14`。

模型保存在 `experiments/depth_state_scratch/runs/b16_fabric/depth_state`。脚本中的 `FirstSaveEveryBatches` 和 `SecondSaveEveryBatches` 默认为 `'50%'` 和 `'20%'`。每轮第一阶段在 50%、100% 更新 `last.pt`，第二阶段在 20%、40%、60%、80%、100% 更新。也可填正整数指定 batch 间隔，或填 `0` 只在轮末保存。续训从最近断点的下一批开始，`best.pt` 仍按整轮平均 loss 更新。

推理默认使用 `second/best.pt`，可传 `-Checkpoint last`。正式评测在 `task_ABC_D/validation` 跑完整 1000 条序列，固定执行步长 12。

## ABC_D 中断续训

在 `depth_state_scratch/abc_d.ps1` 顶部配置 `FirstSaveEveryBatches` 和 `SecondSaveEveryBatches`，也可以在命令行覆盖。默认值分别是 `'50%'` 和 `'25%'`，按首次达到相应进度的完整 batch 保存。正整数表示每隔多少个 batch 保存一次，`0` 表示只在轮末保存。每轮从头计数，轮末始终保存一次。

例如，第一阶段每 5000 批保存一次，第二阶段每 10000 批保存一次。

```powershell
& '.\experiments\depth_state_scratch\abc_d.ps1' -Stage Train -FirstSaveEveryBatches 5000 -SecondSaveEveryBatches 10000
```

每阶段只保留最新的 `last.pt`，默认目录为 `experiments/depth_state_scratch/runs/b32_fabric_abc_d/depth_state` 下的 `first` 和 `second`。中断后保持其他训练配置不变即可从最近断点的下一批继续，允许调整这两个保存间隔。新间隔仍按当轮的绝对批次计算。已完成批次的 loss 计入本轮均值。只有整轮结束后才写入 `train_loss.log`，并按整轮平均 loss 决定是否更新 `best.pt`。D_D 的 B/32 脚本仍只在每轮结束时保存。

## 进度与校验

- 预处理默认使用 6 个 CPU 进程，可传 `-NumWorkers 4` 调整。用 `-DryRun` 查看路径、帧数和预计空间。
- 每完成 1024 帧就提交一个分片，最后一片按实际帧数保存。中断后重跑同一条命令即可。原 NPZ 读取沿用 CRC 重试、Windows 缓存绕过与退避，出错日志在输出目录的 `crc_errors.jsonl`。
- 训练启动时核对标注、编码函数、缓存版本和分片大小，读取时核对帧号与 CRC。分片缺失时重跑预处理。若报帧 CRC 错误，停训后运行 `& '.\experiments\calvin_preprocess\prepare.ps1' -Verify` 校验所有分片的 SHA-256 并重建损坏分片。
- 缓存假定源 NPZ 内容稳定。替换过源帧、标注或编码逻辑后，请先移走旧缓存并重新生成。`-Verify` 只比对缓存与创建时的校验值。
- `abc_d.ps1` 训练默认要求完整缓存。显式传 `-DataSource npz` 可以用原始读取路径做对照。预处理和训练分别传 `-Smoke` 可做独立的 128 窗口试运行，正式训练不会读取试运行缓存。
- 如需准备 D_D，给预处理脚本传 `-Dataset D_D`。原 `depth_state_scratch\train.ps1` 检测到 D_D 缓存时自动使用，也可传 `-DataSource cache` 强制要求缓存。
