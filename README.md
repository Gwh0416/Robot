# RoboBERT

RoboBERT 是一个面向 CALVIN 长时序机器人操作任务的端到端多模态策略框架。模型接收静态相机、夹爪相机、深度图和自然语言指令，通过多模态融合网络生成扩散策略的条件表示，再预测连续机器人动作。

项目采用两阶段训练：

1. 第一阶段（`first`）：使用稳定、标准化的任务描述学习视觉与动作之间的基础映射。
2. 第二阶段（`second`）：加载第一阶段 checkpoint，使用更丰富的自然语言表达继续训练。

论文：[RoboBERT](https://arxiv.org/abs/2502.07837)

![模型结构](assets/f1.png)

![两阶段训练](assets/two-stage.png)

## 当前代码结构

```text
.
├── config_path.json                         # 数据集和动作缓存路径
├── evaluation_calvin.py                     # 标准 CALVIN 评测入口
├── eval_calvin_with_time.py                 # 带延迟和资源统计的评测入口
├── sparate_action_data.py                   # 从 CALVIN 数据中提取动作缓存
├── calvin_agent/                            # CALVIN agent 代码
├── calvin_models/                           # CALVIN 配置与可安装包
└── my_models/DDP_training/
    ├── configs/train/                       # 训练 YAML
    ├── datasets/calvin/                     # CALVIN Dataset 与数据增强
    ├── inference/                           # 推理 Agent
    ├── models/
    │   ├── common/                          # 公共模型组件
    │   ├── diffusion/                       # 扩散模型
    │   └── fusion/                          # 多模态融合与训练模型
    ├── runners/train.py                     # 当前唯一主训练程序
    └── train.sh                             # 两阶段训练启动脚本
```

`legacy/` 保存旧训练实现，`experiments/` 保存实验代码，二者都不是当前主链路。

## 三个核心入口

### `my_models/DDP_training/runners/train.py`

当前主训练程序，负责：

- 从命令行参数和 YAML 读取训练配置；
- 创建 CLIP 图像处理器和视觉编码器；
- 构建 `CalvinDataset` 与 DataLoader；
- 构建 `DiffusionActionModel`；
- 执行第一阶段或第二阶段训练；
- 恢复模型、优化器、学习率调度器和随机数状态；
- 写入 TensorBoard 日志并保存最佳 checkpoint。

核心调用链：

```text
runners/train.py
  ├── datasets/calvin/data_random.py::CalvinDataset
  └── models/fusion/ModalityFusioner.py::DiffusionActionModel
```

第一阶段会冻结大部分视觉编码器，只训练指定视觉层和策略网络。第二阶段通过配置中的 `checkpoint` 加载第一阶段权重；`continue_ckpt` 用于恢复一次已中断的训练，两者语义不同。

### `evaluation_calvin.py`

标准评测入口，负责：

- 加载训练 checkpoint；
- 创建 CALVIN validation 环境；
- 创建 `inference/transformer_agent.py::GPTAgent`；
- 先执行一次独立的 Agent 性能基准测试；
- 在 CALVIN 多步任务序列上执行 rollout；
- 输出每类任务成功率和连续完成 1 至 5 个任务的比例。

该脚本当前固定使用：

- `task_ABC_D` validation 数据；
- `EP_LEN = 360`；
- `NUM_SEQUENCES = 1000`；
- GUI 环境，并在正式评测前等待回车。

### `eval_calvin_with_time.py`

性能分析版评测入口。评测逻辑与 `evaluation_calvin.py` 接近，但额外统计：

- `model.step()` 的平均、P50 和 P95 延迟；
- 每秒策略步数；
- CPU RSS 内存的平均值和峰值；
- PyTorch 视角下 GPU allocated/reserved 内存的平均值和峰值。

它支持通过 `--num_sequences` 和 `--ep_len` 缩小评测规模，适合性能回归测试，不应替代标准成功率评测。

评测会优先读取 checkpoint 中保存的 `fusion_mode`。旧 checkpoint 没有该字段时，默认使用 `gated_cross_attention`，也可以通过 `--fusion_mode` 显式指定。

虽然脚本声明了 `--monitor_interval`，当前监控器仍固定使用 `0.05` 秒采样间隔。

## 环境准备

推荐使用 Linux、NVIDIA GPU 和 CUDA 11.8。根依赖与 `calvin_models/requirements.txt` 对 PyTorch 的版本约束不一致，不要在同一环境中无条件安装两份 requirements。

以根目录依赖为基准：

```bash
conda create -n robobert python=3.8
conda activate robobert

pip install -r requirements.txt
pip install -e ./calvin_models --no-deps
pip install open_clip_torch tensorboardX psutil fvcore lightning
```

实际 CUDA、PyTorch 和 torchvision 版本必须与机器驱动匹配。

## 数据准备

从 [CALVIN](https://github.com/mees/calvin) 下载数据集，并确保目录结构类似：

```text
/path/to/CALVIN-data/
├── task_ABC_D/
│   ├── training/
│   └── validation/
├── task_ABCD_D/
└── task_D_D/
```

在仓库根目录创建或修改 `config_path.json`：

```json
{
  "CALVIN_dataset_path": "/path/to/CALVIN-data/",
  "dataset_wo_image_path": "/path/to/dataset_wo_image/"
}
```

当前 Dataset 使用字符串拼接路径，因此这两个路径应以 `/` 结尾。

训练会从原始 CALVIN 文件读取图像，从独立 pickle 文件读取动作。先生成动作缓存：

```bash
python sparate_action_data.py \
  --dataset_name D_D \
  --separate_mode language
```

输出文件为：

```text
/path/to/dataset_wo_image/dataset_wo_image_D_D.pkl
```

## 模型权重

训练和评测还依赖本地 OpenCLIP 权重。默认目录为：

```text
my_models/DDP_training/clip_ckpt/
├── ViT-B-16/open_clip_pytorch_model.bin
├── ViT-B-32/open_clip_pytorch_model.bin
└── ViT-L-14/open_clip_pytorch_model.bin
```

具体视觉编码器由 YAML 中的 `clip_vision_encoder_path` 和 `clip_pretrained_path` 控制；数据集文本编码器当前固定使用 ViT-L-14。

## 训练

训练命令依赖相对路径，应从 `my_models/DDP_training` 目录执行。

### 第一阶段

```bash
cd my_models/DDP_training

python -m runners.train \
  --config configs/train/D_Swin_MultiModlity_first.yaml
```

最佳 checkpoint 默认保存为：

```text
ckpt_D_D/best_model-first-D_D-Swin.pt
```

### 第二阶段

先确认第二阶段 YAML 的 `checkpoint` 指向第一阶段产物：

```bash
python -m runners.train \
  --config configs/train/D_Swin_MultiModlity_second.yaml
```

最佳 checkpoint 默认保存为：

```text
ckpt_D_D/best_model-second-D_D-Swin.pt
```

也可以执行两阶段脚本：

```bash
bash train.sh
```

注意：配置文件名中的 `ABC`、`ABCD` 或 `D` 不决定实际数据集，真正生效的是 YAML 内的 `dataset_name`。当前仓库所有训练 YAML 的 `dataset_name` 都是 `D_D`，切换数据集时必须同时修改 `dataset_name`、checkpoint 路径和动作缓存文件。

通过 YAML 中的 `fusion_mode` 选择模态融合方式：

| `fusion_mode` | 融合方式 |
| --- | --- |
| `direct_concat` | 直接拼接 RGB static、RGB gripper、Depth static、Depth gripper |
| `rgb_only` | 只使用两个 RGB 视角，不使用深度 |
| `cross_attention_four_stream` | RGB 与 Depth 双向交叉注意力，保留四路 token |
| `cross_attention_layer_scale` | 双向交叉注意力压缩为两路，并使用小尺度残差 |
| `gated_cross_attention` | 可学习门控的双向交叉注意力，默认模式 |

训练产生的 checkpoint 会记录所选模式。第二阶段、断点恢复和评测时如果显式指定了不同模式，程序会直接报错，避免静默加载错误结构。

`train.py` 暴露了 `lr` 与 `weight_decay` 配置项，但当前优化器仍固定使用 `2e-5` 和 `1e-6`；修改 YAML 中这两个字段暂时不会生效。

## 评测

评测命令依赖仓库根目录下的配置和模型路径，应从仓库根目录执行。

### 标准评测

```bash
python evaluation_calvin.py \
  --ckpt_path my_models/DDP_training/ckpt_D_D/best_model-second-D_D-Swin.pt \
  --speed_factor 1.0
```

### 延迟和资源评测

```bash
python eval_calvin_with_time.py \
  --ckpt_path my_models/DDP_training/ckpt_D_D/best_model-second-D_D-Swin.pt \
  --speed_factor 1.0 \
  --num_sequences 100 \
  --ep_len 360
```

## 训练恢复

`checkpoint` 和 `continue_ckpt` 不应混用：

- `checkpoint`：第二阶段从第一阶段模型权重开始训练。
- `continue_ckpt`：恢复中断训练，包含模型、优化器、学习率调度器、epoch、best loss 和 RNG 状态。

示例：

```bash
python -m runners.train \
  --config configs/train/D_Swin_MultiModlity_second.yaml \
  --continue_ckpt ckpt_D_D/best_model-second-D_D-Swin.pt
```

当前代码只保存 best checkpoint，last checkpoint 的保存调用仍被注释。

## 实验结果

### CALVIN ABCD -> D

| Method | Pretraining | 1 | 2 | 3 | 4 | 5 | Avg Len |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HULC | N | 0.889 | 0.733 | 0.587 | 0.475 | 0.383 | 3.06 |
| RoboFlamingo | Y | 0.964 | 0.896 | 0.824 | 0.740 | 0.660 | 4.08 |
| DeeR | Y | 0.982 | 0.902 | 0.821 | 0.759 | 0.670 | 4.13 |
| GR-1 | Y | 0.949 | 0.896 | 0.844 | 0.789 | 0.731 | 4.21 |
| MoDE (with pretraining) | Y | 0.971 | 0.925 | 0.879 | 0.835 | 0.779 | 4.39 |
| **RoboBERT** | N | **0.988** | **0.952** | **0.911** | **0.865** | **0.809** | **4.52** |

### CALVIN ABC -> D

| Method | Pretraining | 1 | 2 | 3 | 4 | 5 | Avg Len |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboFlamingo | Y | 0.824 | 0.619 | 0.466 | 0.331 | 0.235 | 2.47 |
| DeeR | Y | 0.862 | 0.701 | 0.518 | 0.415 | 0.304 | 2.82 |
| GR-1 | Y | 0.854 | 0.712 | 0.596 | 0.497 | 0.401 | 3.06 |
| 3D Diffuser Actor | N | 0.922 | 0.787 | 0.639 | 0.512 | 0.412 | 3.27 |
| MoDE (without pretraining) | N | 0.915 | 0.792 | 0.673 | 0.558 | 0.453 | 3.39 |
| **RoboBERT** | N | **0.953** | **0.857** | **0.754** | **0.663** | **0.562** | **3.79** |

## 可视化

![数据增强](assets/augmentation.png)

![真实机器人堆叠任务](assets/stacking_c%2000_00_00-00_00_30.gif)

![真实机器人开门任务](assets/opendoor_c%2000_00_00-00_00_30.gif)
