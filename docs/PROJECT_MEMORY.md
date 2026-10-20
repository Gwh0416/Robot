# Robot / SwinRobo 项目记忆

更新：2026-10-20（Asia/Shanghai）。用户要求阅读项目和文档并持久保留上下文。本文件记录当前工作区的事实、文档主张及待核对事项，方便后续会话接续。

## 1. 项目定位与阅读边界

- 工作区：`G:\code\Robot`；首次阅读时 HEAD 为 `2c3003d`（add TODO），记忆基于当时含用户改动的工作区。当前版本以 `git log` 和源码为准。
- 项目由 RoboBERT baseline 演进为 SwinRobo，研究语言条件机器人操作：RGB、Depth、多视角与文本融合，条件扩散生成连续 7D 动作，CALVIN 长时程任务训练和评测。
- 名字中的 Swin 主要指 **动作去噪网络**，当前默认视觉主干仍为 CLIP ViT-B-16。`GPTAgent` 是历史类名，主链路没有调用 GPT API。
- 用户所说的 doc 文件夹实际为 `docs/`。已阅读 README、RESEARCH_LOG、两个 TODO、融合演进存档、开题报告现有文本提取和 SwinRobo 六页论文；直接解析 PDF 并查看其架构页。旧 `.doc` 内容通过仓库配套的 `_extracted.txt` 阅读，未对原 Word 版式逐页检查。
- 代码采用全仓文件/符号扫描与主链路精读；CALVIN 支撑模块和实验/历史代码按职责梳理，不代表每个历史分支均已运行验证。二进制 checkpoint、动作 pickle、TensorBoard 文件只清点位置和大小，未反序列化权重或逐条分析数据/日志。
- 本次为静态熟悉和记忆整理，没有启动训练、完整仿真评测，也没有修改业务逻辑。文件级索引见 `PROJECT_INDEX.md`。

## 2. 目录与主调用链

| 位置 | 职责 |
| --- | --- |
| `SwinModel/runners/train.py` | 当前主训练程序：Fabric、YAML/CLI、两阶段、恢复、日志和 checkpoint |
| `SwinModel/datasets/calvin/data_random.py` | 自定义 `CalvinDataset`，直接供上述训练使用 |
| `SwinModel/datasets/calvin/data_enhence.py` | 噪声、序列一致颜色/几何增强、关键色恢复、mixup |
| `SwinModel/models/fusion/ModalityFusioner.py` | 融合模式、共享视觉编码器、LanguageConnecter、DiffusionActionModel |
| `SwinModel/models/diffusion/diffusion_modules_Swin.py` | 默认 ConditionalSwinUnet1D 动作头 |
| `SwinModel/models/diffusion/{diffusion_modules.py,DiT.py}` | 可选 UNet、DiT 训练动作头 |
| `SwinModel/inference/transformer_agent.py` | 当前 DDPM GPTAgent，观测队列与动作复用 |
| `evaluation_calvin.py` + `eval_worker.py` | 标准评测、进程通信、进度缓存和恢复 |
| `eval_calvin_with_time.py`、`benchmark_agent.py` | rollout 性能统计与 dummy 输入基准 |
| `calvin_agent/` | CALVIN 协议、任务序列/初始状态、MCIL 基线、数据/rollout 工具 |
| `calvin_models/` | 可安装的 CALVIN agent 副本与 Hydra 配置；任务 oracle 配置来自这里 |
| `SwinModel/models/common/src/` | Flamingo/Perceiver 等沿用组件；不等于当前启用了完整 Flamingo |
| `SwinModel/legacy/`、`experiments/` | 历史训练、Core-Set/难样本、AdaGN、GLSA、VQ/EMA、实验 Agent |
| `SwinModel/datasets/pretrain/` | 保留的预训练数据集；当前主 runner 对 pretrain 模式抛 NotImplementedError |

`calvin_agent/` 与 `calvin_models/calvin_agent/` 的 58 个同路径 Python 文件经字节比较，仅 `utils/visualize_annotations.py` 不同；从仓库根目录运行通常优先导入根目录副本。修改 CALVIN 代码时先确定实际导入路径，不要假定两个副本自动同步。

主训练链：`runners.train -> CalvinDataset -> DiffusionActionModel -> ModalityFusioner + noise_pred_net -> MSE(noise_pred, noise)`。

主评测链：`evaluation_calvin -> GPTAgent -> step(obs, task) -> env.step(action) -> task_oracle`；并行环境链为 `eval_worker.env_worker -> Pipe -> 主进程 GPTAgent`。

## 3. 数据契约与预处理

- `config_path.json` 当前指向 `D:\CALVIN-data/` 和 `G:\code\Robot\dataset_wo_image/`。这两个目录检查时均存在；具体数据完整性未检查。
- 数据根下使用 `task_{ABC_D,ABCD_D,D_D}/{training,validation}`，语言标注为 `lang_annotations/auto_lang_ann.npy`，逐帧数据为 `episode_XXXXXXX.npz`。
- Dataset 对部分路径直接字符串拼接，配置目录保留末尾 `/`；Dataset 的 JSON 配置位置按源码文件定位，但 CLIP 权重仍依赖工作目录。
- 动作预提取脚本名确实拼为 `sparate_action_data.py`，CLI 参数为 `--separate_mode`（README 的 `--separate_mode language` 正确）。读取 language 标注范围或全部 episode 范围，保存帧号到 `rel_actions` 的字典。
- 已有三个 `dataset_wo_image_{ABC_D,ABCD_D,D_D}.pkl`。训练只读观测窗口所需的 npz 图像；预测窗口动作查 pickle，避免每个动作都解压图像。
- 34 种任务白名单。每条标注片段构造长度 16 的完整动作滑窗；观测从同一个窗口起点取前 2 帧，不是额外向过去取 2 帧。
- 返回 `(observe_space, task, language_x, padding_mask, action_space)`。四路视觉各为 `[obs_horizon,3,224,224]`；语言 `[768]`；动作 `[pred_horizon,7]`。`robot_obs` 当前为零占位，主策略不使用本体状态；训练没有使用 padding_mask。
- Depth 当前走 `Image.fromarray(...).convert('RGB')` 和 CLIP 图像预处理；这是 PIL 转换，并非已实现的度量深度归一化或 3D 几何投影。后续几何研究应先核对原深度 dtype、数值范围及转换信息损失。
- Dataset 初始化在 CPU 用本地 OpenCLIP ViT-L-14 预编码语言候选，缓存后删除文本模型。first 仅任务名去下划线模板，second 为模板加该任务所有收集到的自然语言标注，样本随机抽一条。
- RGB 当前使用序列一致 ColorJitter（四项 0.4）、关键色恢复（红/粉/蓝）、椒盐噪声（SNR=.95,p=.8）；Depth 只用噪声及 CLIP 处理。几何增强和象限重排等未接入主训练。
- `StrongJittered` 按任务颜色算出但未用于分支，所以各任务仍执行同样的颜色增强。`is_train=False` 也未自动关闭该增强流程。

## 4. 当前模型结构

默认 `obs_horizon=2`、`pred_horizon=16`、`obs_dim=768`、`action_dim=7`。

1. 四路输入是 static/gripper 相机各自的 RGB 与 Depth。RGB 和 Depth 属性引用 **同一个** CLIP 视觉模块，权重共享；设置 `output_tokens=True`、`proj=None`。
2. ViT-B-16 每帧每路输出 196 个 768 维 patch token。各相机内 RGB 与 Depth 双向交叉注意力，static/gripper 之间没有显式几何对齐。
3. 默认 gated 融合：`a=w*Attn(R,D)+(1-w)*Attn(D,R)`，`R'=LN(R+sigmoid(alpha)*a+sigmoid(beta)*D)`。每相机有自己的标量；`w` 原始可学习参数未被 sigmoid 限定，不能严格称其为凸组合。门控不是按样本/去噪步动态路由。
4. 拼接两相机为 392 token，加位置编码；CLIP ViT-L-14 的单个 768 维语言向量作 query，视觉作 memory，经过 2 层、8 头 TransformerDecoder。token 维 MaxPool 后，每帧 768，展平条件 `[B,1536]`。
5. `LanguageConnecter` 虽实例化了 PerceiverResampler，forward 实际直接返回输入；未参与前向的参数仍可能出现在 checkpoint。不要直接删去并破坏旧权重结构。
6. Swin 动作头：7->256 投影，encoder 三层级 256/512/1024，深度 `[2,2,2]`、头数 `[4,8,16]`，时间长度 16->8->4；一个 bottleneck block；decoder 两次上采样、跳连、各 2 blocks；LN+Linear 输出 `[B,16,7]`。
7. 窗口大小 8，交替 shift 0/4，相对位置偏置，DropPath 上限 .1。扩散步正弦嵌入 256 与 obs_cond 拼为 1792 维，块内生成注意力前和 MLP 前的四组 scale/shift。
8. DDPM 训练时间步 **10**，cosine `squaredcos_cap_v2`，`clip_sample=True`，epsilon 预测，MSE 监督。主链路未启用 EMA、v_prediction、flow matching 或 latent diffusion。

融合模式：`direct_concat`、`rgb_only`、`cross_attention_four_stream`、`cross_attention_layer_scale`、`gated_cross_attention`（默认）。四路模式 784 token，两路模式 392 token。模式记录到 checkpoint；显式模式与 checkpoint 不一致时抛错；没有记录的旧权重回退默认。

## 5. 训练与恢复

从 `SwinModel` 目录运行：

```powershell
python -m runners.train --config configs/train/D_Swin_MultiModlity_first.yaml
python -m runners.train --config configs/train/D_Swin_MultiModlity_second.yaml
python -m runners.train --config configs/train/D_Swin_MultiModlity_second.yaml --continue_ckpt ckpt/Swin_gated_cross_attention/last_model-second-D_D-Swin.pt
```

- first：无 connector，所有策略参数可训练，视觉先整体冻结，再只解冻最后一个 transformer block。
- second：有 connector；无 continue_ckpt 且给出 checkpoint 时加载 first 权重，`strict=False`，全参训练。
- `checkpoint` 是阶段初始化；`continue_ckpt` 恢复模型、优化器、调度器、epoch、batch/global step、best_loss 及 Python/NumPy/Torch/CUDA RNG。
- 默认 Fabric(cuda,16-mixed)，seed=416。代码虽然打印 DDP、暴露 world_size，但没有据此完整配置多卡 launcher/strategy；不能仅凭打印认定已执行多卡训练。`seed_bias=100` 变量未被使用，不要沿用历史日志中 second 种子必然 +100 的说法。
- AdamW 仍硬编码 lr=2e-5、weight_decay=1e-6；YAML 同名配置当前不生效。调度默认 cosine、warmup 500。
- YAML 仅覆盖当前值等于 argparse 默认值的字段；所以 CLI 显式设置成默认值仍可能被 YAML 覆盖。`type=bool` 使 CLI 字符串 `False` 不能可靠关闭开关。
- 当前 6 个 YAML 实际都是 D_D。默认 D first：batch32/workers2/10 epochs；D second：batch10/workers3/15 epochs。ViT32 配置 obs_horizon=4；ABC 文件名也不能决定实际数据划分。
- 默认目录 `ckpt/{diffusion_model}_{fusion_mode}/`、`log/{diffusion_model}_{fusion_mode}/`，不同数据集实验可能共用目录，注意 save_name/覆盖路径。
- 保存 best（按训练 epoch 平均 MSE，而非验证成功率）和 last。last 每 epoch 末保存，默认还每 1000 optimizer steps 保存。续训复用该阶段最近的日志目录；默认每 500 步记录窗口 step_loss。
- batch 恢复：shuffle=False 时用 Subset 从 batch*batch_size 开始；shuffle=True 时加载但跳过已训练批次。恢复的部分 epoch 不更新 best。

## 6. 推理与评测协议

- `GPTAgent` 主实现固定 cuda:0、ViT-B-16、obs=2、pred=16、action_horizon=9、Swin 去噪头。训练 YAML 中 action_horizon 只赋值未实际使用，不能改变推理周期。
- 每 9 个环境步运行一次融合+10 步 DDPM，其间复用 chunk，动作索引为 `action_output_num+obs_horizon-1`，即取预测索引 1..9。冷启动重复首观测填满两帧队列。夹爪按正负取 ±1，前六维乘 speed_factor。
- 正式评测当前传入的是 `open_drawer` 等 **带下划线任务标识符**，并不是 val_annotations 中的自然语言。预计算缓存键也为这些任务名。自然语言泛化评测需要单独确认协议。
- 每条 5 子任务序列开始 reset agent；子任务之间 **不 reset**，会延续观测与动作复用状态。滑门任务成功后额外执行 10 个环境步。
- 标准评测固定 `NUM_SEQUENCES=1000`、`EP_LEN=360`，默认读取 task_ABC_D/validation；训练 D_D 不代表评测目录也自动切到 D_D。
- CLI 默认 num_workers=2；`--no_gui` 关闭 GUI；无论 GUI 与否仍有 `input('press enter...')`。先跑 dummy benchmark（warmup20、iters200），再正式评测。
- 多进程使用 spawn + Pipe，各 worker 拥有仿真/oracle；主进程只持有一份权重，**串行**处理推理请求，为 worker 切换观测队列/动作状态，不是 GPU batch 推理。全局序号 round-robin 分配。
- 序列落盘 `eval_sequences_1000.pt`；生成器用 temp_seed(0) 和确定性初始状态。随机去噪仍受运行顺序/RNG 状态影响，续跑及 worker 数改变不保证逐动作完全一致。
- 结果写到 `eval_results/*.json`：meta、summary、逐序号结果、任务计数。每完成序列原子替换写入；启动恢复已完成结果；`--restart` 清除本配置结果缓存。
- 缓存身份含 checkpoint **路径字符串**、fusion_mode、speed_factor、序列数、数据集目录名；不含权重 hash/mtime 或代码版本。同路径换权重后应使用 restart 或隔离结果，不能认为缓存验证了权重内容。
- 评测预计算任务文本后释放 ViT-L-14。若此后向同一 agent 请求未缓存文本，模型已删除，需重新构造/调整缓存生命周期。
- 性能版 CLI 默认 100 序列（文件级常量 10 会被 CLI 覆盖），ep_len360；只计 model.step 延迟及 CPU RSS/GPU allocated/reserved，不含 env.step；仍 GUI + 等回车。monitor_interval 参数未接线，实际 .05s。
- 平均 step 延迟混合了重采样步与动作复用步，不能当作一次完整 diffusion chunk 延迟。标准成功率与性能版流程不完全同步，不要直接混算数据。

从仓库根目录运行：

```powershell
python evaluation_calvin.py --no_gui --num_workers 2
python evaluation_calvin.py --ckpt_path SwinModel/ckpt/Swin_gated_cross_attention/best_model-second-D_D-Swin.pt --no_gui --num_workers 1 --restart
python eval_calvin_with_time.py --ckpt_path SwinModel/ckpt/Swin_gated_cross_attention/best_model-second-D_D-Swin.pt --num_sequences 100 --ep_len 360
```

## 7. 文档、研究目标与数字归属

- 开题题目：《多模态驱动的基于扩散模型的机器人动作生成方法研究》。目标是多模态融合、稳定高效的动作扩散、少步采样，以及公开基准/仿真验证；提及 CALVIN 与 LIBERO。当前仓库主链路只实现 CALVIN，不能把开题中预期的多基准、潜空间扩散或全部约束当作完成状态。
- `docs/SwinRobo.pdf`：两项主要技术是双向 RGB-D 注意力融合和 Conditional Swin-UNet-1D 去噪头；论文报告约 225M 参数，无额外机器人数据预训练（仍使用预训练 CLIP）。
- PDF Table I 报告 D_D AvgLen **4.09±0.06**（Task1..5=97.3/90.3/81.7/73.4/65.8%），ABC_D **4.33±0.09**（98.7/93.2/86.2/80.3/74.1%）。这是论文报告，本次未复现，也未关联到本地具体 checkpoint。
- PDF Table II（RGB/concat/fusion）：D_D=3.76/3.80/4.09，ABC_D=4.20/4.29/4.33；Table III（UNet/DiT/Swin）：D_D=3.83/3.82/4.09，ABC_D=4.07/3.97/4.33。相关实验原始记录仍需定位。
- README 中 **4.52（ABCD_D）/3.79（ABC_D）属于 RoboBERT 原论文**，不是 SwinRobo 当前复现成绩。RESEARCH_LOG 已解释其归属，但“没有 SwinRobo 完整成绩”这一历史结论应结合新增 PDF 更新理解。
- 日志记载语言 BERT->XLNet 效果差、视觉 ViT->Swin 无明显收益、文本换 CLIP 效果好、视觉 B/32->B/16 提高；4.23 来自历史 commit 信息，评测划分等上下文不完整。
- 研究记录历史顺序：RoboBERT->语言/视觉尝试->CLIP 文本->B/16->Depth+Swin 动作头->门控融合->目录重构->fusion_mode 配置化->冻结/数据加载修复->顶层 SwinModel 包。历史归因和机制解释中一些是推断，不是完整消融证据。
- `TODO_第三创新点.md` 明确现有论文已覆盖融合和 Swin 扩散头，学位论文在寻找第三贡献；当前文档推荐 N1：语言意图×去噪时间步的逐层动态路由。其他候选为跨 chunk 多尺度一致性、长时程失败归因。
- 原 TODO 还包括几何双相机对齐、结构化平移/旋转/夹爪头、未来视觉一致性、动作选择 GUI，以及 LeRobot 格式/LIBERO/真机数据扩展；均为候选而非已经实现。
- TODO 中“查新已核实”“剩余空白”等结论只作为历史笔记保存；本次没有重新联网核验其论文名称、编号与创新性。后续做文献论证须重新核查原文，不能据此直接宣布全球首创。

### 2026-10-20 后续文献复核

- 用户明确：前两项创新为 Depth 与 SwinUNet；旧 TODO 想法不一定准确，希望重新检索第三贡献。复核记录见 `THIRD_INNOVATION_REVIEW_2026-10-20.md`，其结论更新此前“未核验”的状态，但不代表旧 TODO 所有引用均已核实。
- CoRE-VLA 原文的路由使用已编码 noisy action/flow time 的层内 token，所以旧 TODO 所称“CoRE 没有时间步条件、语言×时间步×逐层是空白”缺少依据。ST-MoME 是医学 MRI 模态门控先例，并非机器人动作策略。
- 新确认的强相关工作包括 SAIL（误差自适应历史引导）、SEAM/RTC/BID（跨块一致性）、VLA-Corrector（预测/实际视觉偏差与纠正）、AAC/CA3C（自适应执行长度）、Consistency Policy/FA-RDP/RAIN（蒸馏/阶段采样/计算分配）、DIPOLE（互补模态训练）、IMPACT-VLA（闭环模态归因）、SkeleWAM（未来几何结构）。不能直接以这些宽泛概念作为第三创新。
- 暂列三项待验证候选：A 任务有效性驱动的选择性历史片段约束（独立执行层章节，先验证优于整块检测重规划）；B 决策增益监督的 RGB-D 可靠性/价值分离（成本较低，但与第一贡献区分）；C 交互事件保持的少步蒸馏（先确认推理瓶颈，并与标准蒸馏/FA-RDP 思路比较）。这些是建议，用户尚未选定，未实现或验证；没有宣布全球空白。

### 当前确定的两个尝试方向与方案目录

- 用户随后确定两个候选：①任务有效性驱动的选择性历史动作约束；②扩散阶段感知的动态模态路由。最新选择先做①，先比较动作执行长度 `action_horizon=1,3,5,9`，按资源补充 `7`；保持 DDPM 10 步、预测窗口 16、观测窗口 2、同一权重与评测序列，优先单 worker。这里比较的是动作执行长度，并非扩散去噪步数；尚未实现历史动作约束，推理长度目前也仍硬编码为 9。
- 按用户要求，详细方案统一保存在根目录中文文件夹 `第三创新点研究方案/`，不放在 docs：阅读导航、两份详细技术方案、共用实验协议、文献与创新边界、19 条工作版 BibTeX。原 TODO 与此前复核笔记保留。
- 实施关键：①按当前 s=1、H=16、h=9 的索引约定，上一块可对齐到下一块的未执行尾部是 6 步，必须另存原始计划以免就地缩放污染；②建议缓存 RGB/Depth/Full 条件候选，在 Swin 六个层组内按去噪阶段路由，避免每步重复 CLIP。两份文档明确了原型、训练标签、消融、检查点兼容、计算公平性及停止条件；接口均为草案。

## 8. 需要记住的实现差异与待验证问题

以下为阅读所得，并非本次修复或完整代码审计结论：

1. **论文/代码视觉权重不一致**：PDF 明写 RGB/Depth 独立参数，当前实现共享同一模块。训练参数量和对比实验归属需据实际版本确认。
2. **README/历史日志过期**：仍写只存 best、last 注释、batch 恢复未实现、旧 ckpt_D_D/log_D_D 路径等；当前实现已有 last/batch 恢复及新目录。
3. **mixup 未实际写回**：`my_mixup` 循环中仅重绑定局部变量 entity，返回原 entities_list，当前调用不会得到插值结果；且仅 second+ABC_D 分支会调用，默认 D_D 不触发。
4. **batch 恢复跨 epoch 风险**：shuffle=False 构建截断 DataLoader 后，后续 epoch 未恢复完整 loader，batch_offset/resume 标记也没有按 epoch 重置。此为静态发现，需实际恢复测试确认影响；不要宣称恢复与连续训练严格等价。
5. **last 的 best_loss 可能滞后**：epoch 末先保存 last 再更新当轮 best_loss。加载 last 时记录的 best_loss 可能是上一轮值。
6. **并行状态需专门验证**：`_fresh_model_slot` 会先 `model.reset()`；若当前 model 正绑定其他 worker 的可变队列，可能清空那个 worker 的队列。权重共享不自动保证状态隔离实现正确。
7. **DPM 变体不能直接当作当前 checkpoint 的等价加速器**：其视觉塔 B/32、scheduler 1000 train steps、v_prediction、20 inference steps，与默认 B/16+10 train steps+epsilon 不一致；且没有主 Agent 的完整文本缓存接口。
8. **训练头可选，评测头固定**：runner 支持 Swin/DiT/UNet，主 GPTAgent 固定 Swin 和 obs2/B16，不能只换训练配置就直接用同一评测器验证其他结构或 ViT32/obs4 checkpoint。
9. **本地 train.sh 混入手工命令**：first、second 后又无条件续训，并在切到 SwinModel 后调用根目录评测脚本的相对路径；其评测行还使用 Windows 风格路径，不应视为干净的一键跨平台流程。这些追加命令作为本地改动保留，不纳入本次提交。Windows bat 只串行两阶段。
10. **依赖清单并非可复现环境锁**：根 torch2.3.1+cu118 与 calvin_models torch1.13.1、Hydra 版本冲突；根还缺 open_clip_torch/tensorboardX/psutil/fvcore/lightning 等直接使用依赖。`calvin_env` 为外部环境依赖，仓库没有其源码；不能只装根 requirements 就保证能运行。

## 9. 本地产物与后续维护

- 已见 `SwinModel/ckpt/Swin_gated_cross_attention/`：best-first 约 1.92GB、best-second 与 last-second 各约 2.60GB。只检查文件存在，未读取 epoch/损失或权重结构。
- 已见 `SwinModel/log/Swin_gated_cross_attention/` 的两阶段 TensorBoard 记录、动作缓存、`eval_sequences_1000.pt`、`SwinModel/clip_ckpt/` 目录。目录存在不代表所有需要的编码器文件都已校验。
- 提交整理时已补充 `.gitignore`：覆盖新的 `SwinModel/ckpt/`、`SwinModel/log/`、评测序列缓存与结果，以及本地论文/开题原件和提取缓存。源码、配置、研究文档与项目记忆纳入版本管理；`config_path.json` 的本机路径修改和 `train.sh` 的临时追加命令保留在本地。忽略规则不删除现有文件。
- 后续更新记忆时保留：来源、日期、代码实现/论文主张/实测/设想的区别；新成绩应记录数据划分、权重身份、代码版本、随机种子、序列集、评测参数和原始结果位置。
- 新会话先读本文件，再看 git status 与相关源码；需要架构改造时优先确认 checkpoint 键名、fusion_mode、观测/动作形状、训练与推理一致性。
