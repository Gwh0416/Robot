# RoboBERT


第三创新点资料（2026-11-20 整理）：[已做验证与结果总记录](第三创新点研究方案/01_历史验证与结果总记录.md) · [当前方案：先验证候选动作评分](第三创新点研究方案/02_当前方案_先验证候选动作评分.md)。旧运行中间文件已清理，紧凑结果与基线位于该目录的 `留存数据/`；原实验代码保留参考。当前新评分模块尚未实现，前两项论文模型保持原样。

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
└── SwinModel/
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

### `SwinModel/runners/train.py`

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
SwinModel/clip_ckpt/
├── ViT-B-16/open_clip_pytorch_model.bin
├── ViT-B-32/open_clip_pytorch_model.bin
└── ViT-L-14/open_clip_pytorch_model.bin
```

具体视觉编码器由 YAML 中的 `clip_vision_encoder_path` 和 `clip_pretrained_path` 控制；数据集文本编码器当前固定使用 ViT-L-14。

## 训练

训练命令依赖相对路径，应从 `SwinModel` 目录执行。

### 第一阶段

```bash
cd SwinModel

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
  --ckpt_path SwinModel/ckpt_D_D/best_model-second-D_D-Swin.pt \
  --speed_factor 1.0
```

### 评测复现与并行环境

两个标准评测入口都支持用 `--eval_tag` 指定结果文件备注，例如：

```bash
python evaluation_calvin.py --no_gui --num_workers 2 --action_horizon 11 --eval_tag 11-1000 --seed 0 --auto_start
```

上述命令默认评测1000条；`--eval_tag` 只改变文件名备注，实际动作执行长度和序列数由 `--action_horizon`、`--num_sequences` 决定。续跑时使用相同备注；省略备注时保留各入口原来的默认命名。

标准评测现采用确定性协议 v2：在相同硬件、依赖和渲染模式下，固定 `--seed`，每条序列使用 `seed + 全局序列编号` 的独立扩散随机数流。单环境与多环境共用 rollout，并在每条序列开始时重建 Bullet 场景，清除物理、按钮和 IK 历史状态。多 worker 仍是并行仿真、主进程串行 GPU 推理。

```bash
python evaluation_calvin.py --no_gui --num_workers 4 --seed 0 --auto_start
```

同一配置下中断后直接重跑即可续评，也可以更换 `--num_workers`。缓存包含协议版本、权重 SHA256、序列集、种子、实际 `action_horizon`、评测步数等身份信息；v2 使用独立文件名，保留旧结果。新协议不保证重现旧版本的一次随机采样成绩。严格确定性计算及每序列重建场景会增加耗时。

核对 worker 数是否改变轨迹，可运行实际权重与环境的小规模检查：

```bash
python tests/check_calvin_reproducibility.py --num_sequences 4 --ep_len 24
python -m unittest discover -s tests -p test_evaluation_reproducibility.py -v
```

第一条命令在新的 `eval_results/repro_check_时间戳/` 中保存 1/2/4 worker 与部分序列续跑的结果及逐步观测/动作指纹，要求完全一致。24 步只是链路检查，不是标准成功率评测；标准协议仍为 1000 条序列、每子任务最多 360 步。正式运行也可通过 `--trace_dir 目录` 留存指纹，`--skip_benchmark` 跳过前置延迟基准，不影响正式序列的随机数流。

### 每个子任务 reset 的评测入口

```bash
python evaluation_calvin_task_reset.py --no_gui --num_workers 2 --action_horizon 9 --seed 0 --auto_start
```

这个新入口只对齐 CALVIN 默认 evaluator 的两项执行行为：每个子任务开始时清理模型的观测历史和剩余动作；所有任务（包括滑门）判定成功后立即进入下一项，取消滑门额外10步。子任务之间保留仿真环境状态，不重新设置随机种子，序列专属扩散 Generator 持续推进。

语言条件按当前项目约定保留任务 ID 编码；每序列重建 Bullet 世界、独立随机数、多 worker 状态隔离和断点续评也继续使用。该入口不等于把所有细节替换成官方 CALVIN evaluator。动作执行长度通过 `--action_horizon` 指定，例如 `--action_horizon 8` 或 `--action_horizon 10`，无需修改 Agent 源码；省略时默认9。当前预测16步、观测2步，有效范围为1到15；这是一次规划后连续执行的动作数，扩散去噪步数仍为10。

旧入口 `evaluation_calvin.py`、性能入口 `eval_calvin_with_time.py` 和复现检查脚本也支持 `--action_horizon`。标准评测两个入口的缓存按实际执行长度隔离，更换该参数会使用对应配置的独立结果，不会混用其他长度的续跑结果。

默认仍是1000条序列、每子任务360步，支持原来的 `--num_sequences`、`--ep_len`、`--skip_benchmark`、`--trace_dir` 等选项；另可用 `--eval_tag 名称` 设置结果备注，备注仅用于命名，不控制动作执行长度。新结果文件名含 `task-reset`，meta 记录 `rollout_protocol=calvin_task_reset`、`model_reset=subtask`、`slider_extra_steps=0`、`language_condition=task_id`，与旧入口结果隔离。旧 `evaluation_calvin.py` 的默认 rollout 和已有缓存身份保持原样。

验证新入口的单/多 worker 与续跑轨迹一致性：

```bash
python tests/check_calvin_reproducibility.py --task_reset --num_sequences 4 --ep_len 48
python -m unittest discover -s tests -p "test_evaluation*.py" -v
```

### 失败过程与动作块诊断

旧 `--trace_dir` 保存的是观测/动作指纹。需要视频和重规划位置时，使用独立入口按原全局编号重放少量已评测序列：

```bash
python diagnose_calvin.py --source_result eval_results/16-log/Swin_gated_cross_attention-D_D-12-1000-v2-e3e1ae94e6e2.json --list_only
python diagnose_calvin.py --source_result eval_results/16-log/Swin_gated_cross_attention-D_D-12-1000-v2-e3e1ae94e6e2.json --failure_count 5 --success_count 2
```

第一条只列出案例；第二条沿用源结果中的权重、执行长度、序列集与seed，单环境保存视频、完整动作计划、逐步状态和任务事件到新的 `eval_results/diagnostics_时间戳/`，不改原缓存。可通过 `--sequence_indices 0,6,7` 指定源结果中的全局编号，`--no_video`只记录数值。先找到视频中最早可见的失败迹象，再查对应动作块位置；超时最后一步不能直接作为失败起点。用法、滑门特殊执行顺序和判断边界见 [历史验证与诊断记录](第三创新点研究方案/01_历史验证与结果总记录.md)。

### 延迟和资源评测

```bash
python eval_calvin_with_time.py \
  --ckpt_path SwinModel/ckpt_D_D/best_model-second-D_D-Swin.pt \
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
