# Robot / SwinRobo 项目记忆

## 第三创新点当前入口（2026-11-20）

第三点历史结果已合并到 [历史验证与结果总记录](../第三创新点研究方案/01_历史验证与结果总记录.md)，当前任务只按 [先验证候选动作评分，再决定是否按需纠正](../第三创新点研究方案/02_当前方案_先验证候选动作评分.md) 推进。固定已有论文、主模型权重、结构和预处理，新增独立模块。

旧注意力/去噪/多模态/原子任务选步均未建立可靠提升；原子任务多模态全局回退 12，新种子最佳步长复验收益不稳定。当前候选评分尚未实现或验证。不要继续执行旧 TODO，也不要把下面的论文/PPT编辑历史当成最新研究方案。

已清理旧实验运行目录、大节点缓存与重复研究 Markdown。紧凑结果、正式选择器及固定 12 基线位于 `第三创新点研究方案/留存数据/`；原实验代码留作参考，旧缓存相关续跑和全量审计不能原地执行。论文、报告、PPT 和主 checkpoint 保留。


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

- `GPTAgent` 主实现固定 cuda:0、ViT-B-16、obs=2、pred=16、Swin 去噪头；2026-10-22 起 action_horizon 可由评测 CLI 指定，省略时默认9，有效整数范围1到15。训练 YAML 中 action_horizon 只赋值未实际使用，不能改变推理周期。
- 每 action_horizon 个环境步运行一次融合+10 步 DDPM，其间复用 chunk，动作索引为 `action_output_num+obs_horizon-1`；h=1 时每步重规划并取索引1，默认 h=9 时依次取索引1到9。冷启动重复首观测填满两帧队列。夹爪按正负取 ±1，前六维乘 speed_factor。
- 正式评测当前传入的是 `open_drawer` 等 **带下划线任务标识符**，并不是 val_annotations 中的自然语言。预计算缓存键也为这些任务名。自然语言泛化评测需要单独确认协议。
- 每条 5 子任务序列开始 reset agent；子任务之间 **不 reset**，会延续观测与动作复用状态。滑门任务成功后额外执行 10 个环境步。
- 标准评测固定 `NUM_SEQUENCES=1000`、`EP_LEN=360`，默认读取 task_ABC_D/validation；训练 D_D 不代表评测目录也自动切到 D_D。
- CLI 默认 num_workers=2；`--no_gui` 关闭 GUI；默认等待回车，`--auto_start` 可跳过；默认先跑 dummy benchmark（warmup20、iters200），`--skip_benchmark` 可跳过。每条正式序列独立设种子，基准不影响其噪声。
- 多进程使用 spawn + Pipe，各 worker 拥有仿真/oracle；主进程只持有一份权重，**串行**处理推理请求，为 worker 切换观测队列/动作状态，不是 GPU batch 推理。全局序号 round-robin 分配。
- 序列落盘 `eval_sequences_1000.pt`；生成器用 temp_seed(0) 和确定性初始状态。2026-10-21 起标准评测使用独立 CUDA Generator，按 seed+全局序列编号初始化，初始噪声和 DDPM 中间噪声均显式传入；不随 worker 分配/服务顺序/跳过序列变化。
- 结果写到 `eval_results/*.json`：meta、summary、逐序号结果、任务计数。每完成序列原子替换写入；启动恢复已完成结果；`--restart` 清除本配置结果缓存。
- 标准评测缓存 v2 含 checkpoint 路径与 SHA256、fusion_mode、speed_factor、实际 action_horizon、seed、序列集 SHA256、ep_len、序列数与数据集绝对路径；文件名追加协议版本及配置摘要，不覆盖旧协议结果。worker 数不纳入身份，允许更换 worker 数续评。协议实现改变时需提高 EVAL_PROTOCOL_VERSION。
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
- 第三创新点的旧研究候选与实验过程已统一迁入本文件顶部两份研究文档；前两项创新为 RGB-D 融合与 Swin-UNet 动作头。

## 8. 需要记住的实现差异与待验证问题

以下为阅读所得，并非本次修复或完整代码审计结论：

1. **论文/代码视觉权重不一致**：PDF 明写 RGB/Depth 独立参数，当前实现共享同一模块。训练参数量和对比实验归属需据实际版本确认。
2. **README/历史日志过期**：仍写只存 best、last 注释、batch 恢复未实现、旧 ckpt_D_D/log_D_D 路径等；当前实现已有 last/batch 恢复及新目录。
3. **mixup 未实际写回**：`my_mixup` 循环中仅重绑定局部变量 entity，返回原 entities_list，当前调用不会得到插值结果；且仅 second+ABC_D 分支会调用，默认 D_D 不触发。
4. **batch 恢复跨 epoch 风险**：shuffle=False 构建截断 DataLoader 后，后续 epoch 未恢复完整 loader，batch_offset/resume 标记也没有按 epoch 重置。此为静态发现，需实际恢复测试确认影响；不要宣称恢复与连续训练严格等价。
5. **last 的 best_loss 可能滞后**：epoch 末先保存 last 再更新当轮 best_loss。加载 last 时记录的 best_loss 可能是上一轮值。
6. **并行状态隔离已于 2026-10-21 修复**：已最小复现旧 `_fresh_model_slot -> model.reset()` 会清掉其他 worker 队列；现在只创建独立零缓冲、队列、动作计数与 Generator，不修改当前绑定状态。单、多 worker 共用 evaluation_runtime 的序列/rollout 协议。
7. **DPM 变体不能直接当作当前 checkpoint 的等价加速器**：其视觉塔 B/32、scheduler 1000 train steps、v_prediction、20 inference steps，与默认 B/16+10 train steps+epsilon 不一致；且没有主 Agent 的完整文本缓存接口。
8. **训练头可选，评测头固定**：runner 支持 Swin/DiT/UNet，主 GPTAgent 固定 Swin 和 obs2/B16，不能只换训练配置就直接用同一评测器验证其他结构或 ViT32/obs4 checkpoint。
9. **本地 train.sh 混入手工命令**：first、second 后又无条件续训，并在切到 SwinModel 后调用根目录评测脚本的相对路径；其评测行还使用 Windows 风格路径，不应视为干净的一键跨平台流程。这些追加命令作为本地改动保留，不纳入本次提交。Windows bat 只串行两阶段。
10. **依赖清单并非可复现环境锁**：根 torch2.3.1+cu118 与 calvin_models torch1.13.1、Hydra 版本冲突；根还缺 open_clip_torch/tensorboardX/psutil/fvcore/lightning 等直接使用依赖。`calvin_env` 是外部 editable 依赖，2026-10-21 已定位本机源码 `E:/Code/py_tool/calvin/calvin_env/calvin_env`，不在本仓库内；不能只装根 requirements 就保证能运行。本机 Robot Conda 实测 Torch 2.7.1+cu128、Diffusers 0.35.2、RTX 3080，与 requirements 声明不同。

## 9. 本地产物与后续维护

- 已见 `SwinModel/ckpt/Swin_gated_cross_attention/`：best-first 约 1.92GB、best-second 与 last-second 各约 2.60GB。只检查文件存在，未读取 epoch/损失或权重结构。
- 已见 `SwinModel/log/Swin_gated_cross_attention/` 的两阶段 TensorBoard 记录、动作缓存、`eval_sequences_1000.pt`、`SwinModel/clip_ckpt/` 目录。目录存在不代表所有需要的编码器文件都已校验。
- 提交整理时已补充 `.gitignore`：覆盖新的 `SwinModel/ckpt/`、`SwinModel/log/`、评测序列缓存与结果，以及本地论文/开题原件和提取缓存。源码、配置、研究文档与项目记忆纳入版本管理；`config_path.json` 的本机路径修改和 `train.sh` 的临时追加命令保留在本地。忽略规则不删除现有文件。
- 后续更新记忆时保留：来源、日期、代码实现/论文主张/实测/设想的区别；新成绩应记录数据划分、权重身份、代码版本、随机种子、序列集、评测参数和原始结果位置。
- 新会话先读本文件，再看 git status 与相关源码；需要架构改造时优先确认 checkpoint 键名、fusion_mode、观测/动作形状、训练与推理一致性。


### 2026-10-21 标准评测确定性修复

- 本机外部 calvin_env 源码已核对；其 play_table_env.seed 只替换 env RNG，scene/movable objects 留旧引用；普通 reset 不重建世界，也不重置 Button.prev_is_pressed / MixedIK.is_using_IK_fast 等状态。evaluation_runtime.reset_environment 在每条序列按全局编号设种子、重绑 scene RNG，再调用 env.load 重建 Bullet 与场景对象，之后设置固定步长/关闭实时仿真/确定性重叠排序，最后应用标准初始状态。RGB-D 相机连接保留，不加载策略未使用的 tactile。外部依赖文件未修改（其本来已有本地改动）。
- configure_determinism 在模型初始化前设置 CUBLAS_WORKSPACE_CONFIG=:4096:8、关闭 cuDNN benchmark / TF32 / Flash 与 memory-efficient SDPA，启用严格 deterministic algorithms 和 math SDPA。遇到不支持确定性的算子直接报错；不承诺跨硬件、依赖或渲染模式位级一致。
- GPTAgent 初始噪声和 DDPM step 共用序列专属 Generator；输出动作 clone 后再缩放/夹爪离散化，不污染原计划。文本 encoder 显式 eval，预计算可重复调用；标准评测移除原来未使用的额外 CPU 文本编码。
- 新增 --seed / --num_sequences / --ep_len / --auto_start / --skip_benchmark / --trace_dir；默认序列数1000、ep_len360，保留用户 h=1、EVAL_TAG=1。旧结果保留，新协议结果另存；序列内中断会从该完整序列起点重跑。并行 worker 异常导致未完成时保留进度并报错。
- CPU 回归测试 tests/test_evaluation_reproducibility.py 覆盖 h=1/3/9 的真实 GPTAgent.step + DDPM 采样在不同交错/全局 RNG 干扰/续跑下完全一致、创建新 slot 不清理其他队列、动作后处理不修改计划、缓存身份与恢复。2026-10-21 五项测试通过（另含滑门成功后10步稳定过程的顺序检查）。
- 真实环境独立检查：对同一初始状态，执行20步扰动动作后重建并重置，机器人/场景状态及 static RGB/Depth 数组逐元素完全一致。实际权重多进程验证已通过：Robot Conda 环境 + RTX3080 + Windows TinyRenderer，使用 last_model-second-D_D-Swin.pt（SHA256 见报告）、seed=0、h=1、4条序列×每子任务24步，worker=1/2/4 的全部逐步观测与动作指纹、结果和任务统计完全相同；从单worker结果恢复偶数序列并用2worker补齐奇数序列，也与完整运行完全相同。产物 eval_results/repro_check_20261021_110042/report.json 及各 worker 目录，脚本 tests/check_calvin_reproducibility.py。该短轨迹四条均未完成首任务，不是标准1000序列成功率评测，不能用于评价模型成绩。


### 2026-10-22 新增每子任务 reset 评测入口

- 用户要求新建 eval 文件，只对齐 CALVIN 默认 evaluator 的模型 reset 时机和取消滑门成功后额外10步，明确保留现有语言编码方式。新增 `evaluation_calvin_task_reset.py`，默认1000条、360步，继承单/多 worker、独立序列随机数、序列重建 Bullet、文本缓存与断点续评。当前源码的用户 action_horizon 已为9，原入口 EVAL_TAG=9000，本次不改这两个值；新入口备注默认 calvin，可通过 --eval_tag 指定。
- 新 rollout 名为 calvin_task_reset：每个子任务开始、首个策略动作前执行 model.reset()，清除观测队列/剩余动作/计数；仿真状态在子任务间连续，不 reset 环境，不重新设序列 Generator 种子。所有任务在 oracle 首次判成功后立即返回，不再执行滑门额外10步。
- 并行 worker 用 reset_subtask 消息请求主进程先绑定本 worker slot，再 reset/save；不创建新 Generator，不影响其他 worker 历史。完整序列开始仍按 seed+全局序列编号建立独立状态。单环境使用同一 runtime 回调和 rollout 分支。
- evaluation_calvin.py / evaluation_runtime.py / eval_worker.py 增加显式 rollout_protocol 参数，默认 legacy，原行为和旧 v2 缓存 meta/hash 不变。新入口固定 calvin_task_reset，缓存额外记录 model_reset=subtask、slider_extra_steps=0、language_condition=task_id，文件名含 task-reset，避免新旧结果混合。
- 范围说明：语言仍直接编码 open_drawer 等任务ID，不是官方验证自然语言；每序列 Bullet 重建及确定性随机数规则也保留。新入口只对齐上述两项执行行为，不能称全部细节与官方完全一致；不同协议的结果需分开报告。
- 新增 tests/test_evaluation_task_reset.py：验证任务边界立即清理动作、成功无额外10步、失败终止与步数限制、Generator 不重置、其他 slot 不受影响、交错/续跑一致及新旧缓存隔离。2026-10-22 新增6项与原有5项回归测试全部通过。真实环境检查脚本新增 --task_reset 选项；使用真实 last_model-second-D_D-Swin.pt、seed=0、h=9、4条序列×每子任务48步，1/2/4worker及部分序列续跑的逐步观测/动作、结果和任务统计完全一致，包含一次真实成功后的子任务切换。报告位于 eval_results/task_reset_repro_check_20261022_130628/report.json。该检查为短轨迹一致性验证，不是标准1000序列成功率评测。

### 2026-10-22 动作执行长度改为评测参数

- GPTAgent 构造参数新增 action_horizon；省略或传 None 时默认9，仅在 Agent 内保存这一默认值。evaluation_calvin.py、evaluation_calvin_task_reset.py、eval_calvin_with_time.py 和 tests/check_calvin_reproducibility.py 均支持 --action_horizon 并传入构造器，无需再修改 Agent 源码。当前有效整数范围1到15（pred_horizon16 - obs_horizon2 + 1），非法值在分配 CUDA 网络前抛错。它控制每块动作连续执行长度，不改变10步 DDPM。
- 标准评测仍按模型实际 action_horizon 生成缓存身份，h=8与h=10互不混用结果；相同长度及其他配置不变时仍可恢复原缓存。保留用户当前 EVAL_TAG（原入口9000、新入口9_task_reset）；备注只命名，新入口可通过 --eval_tag h10 自定义，实际长度以 --action_horizon 和结果 meta 为准。
- 新增 tests/test_evaluation_action_horizon.py，覆盖构造默认值/显式值、非法范围、实际 GPTAgent.step+DDPM 在h=1/8/10/15时跨两次重规划、两个入口参数传递及h=8/10缓存隔离。Robot Python 下全部15项评测回归测试通过；三个评测 CLI 的 --help 均确认接受新参数。本次未重跑真实权重完整仿真，先前真实轨迹验证边界见上节。

### 2026-10-22 原评测入口支持结果备注参数

- evaluation_calvin.py CLI新增 --eval_tag，通过已有cache_tag参数控制结果文件备注。用户命令 `python evaluation_calvin.py --no_gui --num_workers 2 --action_horizon 11 --eval_tag 11-1000 --seed 0 --auto_start` 可直接使用，默认1000条；省略备注仍使用原EVAL_TAG，协议/配置身份摘要不变。备注不控制h或序列数，续跑需要使用相同备注以定位原缓存。新逐任务reset入口已支持该参数。
- 验证了用户完整命令的参数解析/传递、省略备注的兼容行为、自定义文件名和配置摘要不变；实际 --help 已检查。验证未加载权重或启动仿真评测。

### 2026-10-23 中期报告研究内容修订

- 用户明确中期报告的已完成研究工作仅分为两项：RGB与Depth的模态交互及语言引导融合、条件Swin-UNet-1D动作生成；分别详细介绍，并使用SwinRobo论文中的实验结果。删除原“研究工作五 实验可复现性与执行机制诊断”和报告中的本地旧评测成绩。
- 报告的模态交互依据`ModalityFusioner._fuse_visual_tokens`中的门控分支展开：两方向交叉注意力、方向标量加权、注意力残差门控、Depth直接残差门控、LayerNorm，再拼接双视角并进行语言查询聚合。不得将方向系数称为归一化概率，或将静态标量门控说成逐样本动态路由。
- 用户明确报告中RGB和Depth的ViT采用**独立权重**，本次按该研究架构统一正文与结构图。源码核对边界仍保留：2026-10-23工作区`ModalityFusioner.__init__`仍把两个属性绑定到同一个`vision_encoder`对象；本次只修订文档，没有修改模型、训练程序或checkpoint，不据文档改写而宣称当前工作区已经实现独立参数。
- “存在的问题”保留为三项：多模态互补机制、长时程连续执行、在更多数据集上验证。删去原版本对应与效率统计证据两项。初稿被Word占用，本次成果另存`docs/中期报告/郜文豪_学位论文中期报告_修订稿.docx`，原初稿保留。


### 2026-10-23 中期报告第三研究方向收束为历史动作约束

- 用户要求中期报告将历史动作约束作为第三研究方向，删除“存在的问题”中第一项模态互补问题，以及后期计划中的模态研究工作。已在原修订稿上更新，当前问题仅保留历史动作/长时程执行和更多数据集验证两项并重新编号。
- 后期计划删除动态模态路由及其效率优化备选小节，清理第一章进度表、第二章末的未来路由/模态分析承诺、研究材料和阶段安排中的相关表述；后期工作统一为连续执行基线、任务有效性驱动的选择性历史约束、论文与更多数据集验证。明确先冻结已有网络训练轻量选择模块，模块仍属拟实现、待验证内容，未写成已有成果。
- 原有两项已完成研究的主体、7幅图片、10个公式、5张论文实验表及23条参考文献保留；目录已更新，26页逐页渲染检查通过。修改前版本备份和QA位于本任务临时目录midterm_report/history_focus_20261023/；交付仍为docs/中期报告/郜文豪_学位论文中期报告_修订稿.docx。根目录两份候选研究方案暂保留作历史参考，本次未改动业务代码、权重或评测结果。

### 2026-10-23 中期报告参考样例精简与论文原图替换

- 用户提供`中期答辩报告_陈卓雅_引用与图片补充版.docx`作行文与图文组织参考，要求减少研究工作章节的细碎层级，优先使用`docs/SwinRobo/`中的论文图片。已在原修订稿上更新，第二章仅保留2.1 RGB与Depth双向交互及语言引导融合、2.2 条件Swin-UNet-1D扩散动作生成两个二级标题，删除原12个三级标题并合并重复解释；第二章由12页压缩为6页，全文由26页压缩为20页。
- 全文现为3幅论文原图：`image/Motivation.pdf`、`image/model.pdf`整体框架及其动作生成部分；删除自绘历史约束流程图和过细的结构示意图，图源在图下注明。门控交互仍按当前代码展开，RGB与Depth独立权重按用户前述研究架构要求保留；该表述与当前源码共享对象的核对边界仍见前文，本次未修改实现。论文原图中解码端的标注以正文的上采样实现说明补充。
- 模态消融和动作头消融的数值保持论文原值；两种CALVIN设置的主结果合并为一表，摘录SR5与AvgLen并注明取自论文表I，未引入本地h12等评测数字。现有23条参考文献全部保留且正文均有引用，选择性历史动作约束仍是后期拟实现、待验证的第三研究方向。
- 交付仍为`docs/中期报告/郜文豪_学位论文中期报告_修订稿.docx`。目录、3个可编辑公式、5张表、图片来源和实验数字已核对，最终20页逐页渲染检查通过。修改前备份、生成脚本和QA位于本任务临时目录`midterm_report/paper_figures_simplified_20261023/`。参考样例、论文素材、业务代码、权重和评测结果未修改。

### 2026-10-23 中期报告研究内容与后期安排再次精简

- 用户要求删除主要研究内容中第一项通用框架建设，以及全文“基于RoboBERT”的表述；删除1.3.2进度情况和第二章开头的整体介绍段。本次将1.3直接合并为“课题主要研究内容”，保留并重编号RGB-D融合、Swin动作去噪、基准验证与连续执行三项内容；移除进度表及相关说明。报告内不再出现RoboBERT，项目历史来源记录与源码未因此改写。
- 第三章参考所提供报告的行文格式，保留3.1后期工作和3.2进度安排两个二级标题，改为三条工作内容与三段时间安排，删除三级标题和进度表；后期工作集中于选择性历史约束、更多数据集及实验分析、学位论文撰写，未引入模态路由等备选方向。三项论文实验表、三幅论文原图和三个可编辑公式保持不变。
- 清理删除段落后未再引用的RoboBERT、DDIM和DPM-Solver条目，其余相关研究引用纳入方法背景，参考文献重排为20条且正文均有引用。最终16页逐页渲染检查通过。原修订稿当时被Word占用，故最新交付另存为`docs/中期报告/郜文豪_学位论文中期报告_内容精简版.docx`，原修订稿保留；后续继续编辑优先读取这一最新版本。备份、生成脚本和QA位于本任务临时目录`midterm_report/outline_cleanup_20261023/`。参考样例、业务代码、权重和实验产物未修改。

### 2026-10-23 用户优化版仅做文档格式整理

- 用户随后提供`docs/中期报告/郜文豪_学位论文中期报告_优化版.docx`，明确只优化格式、不修改内容。本轮以这份新文件为准，保留其所有正文、标题层级、第三项进行中研究、公式字符、实验数据、图片和20条参考文献，不依据旧版要求回删内容；本次未重新验证其中研究主张，也未修改实现。
- 格式成果另存为`docs/中期报告/郜文豪_学位论文中期报告_格式优化版.docx`，原输入保留。调整封面对齐、宋体与西文字体、段落行距和标题间距，章另起页，图文配对及三线表，公式编号右对齐，修复自动目录失效书签，采用封面不编号、目录罗马数字、正文从1编号的分节页码。3幅图片、3张实验表及全部文字已经比对保持不变，最终18页逐页渲染检查通过。备份、格式脚本及QA在本任务临时目录`midterm_report/format_only_20261023/`。

### 2026-10-23 中期报告参考文献扩充

- 用户要求对照开题报告与已发表论文补充参考文献。本轮读取原始开题报告和SwinRobo论文的文献表，保留原20条，补充12条相关综述、机器人通用策略、扩散Transformer及实验基线文献，总计32条；新增条目的题名、作者、年份和发表来源已对照原始论文或官方会议页面核验。正文仅补充必要的文献背景、方法与基线出处，并按首次出现顺序统一引用编号，未新增研究结果或修改实验数据。
- 最新交付为`docs/中期报告/郜文豪_学位论文中期报告_参考文献补充版.docx`。原输入保留，全部32条正文均有引用；原有标题、3幅图片、3张表、公式与上下标保持不变，最终18页逐页渲染检查及内容比对通过。备份、条目来源清单、生成脚本与QA在本任务临时目录`midterm_report/references_expanded_20261023/`；业务代码、权重及实验产物未修改。

### 2026-10-23 中期答辩PPT采用jmj模板

- 用户指定以`docs/中期报告汇报ppt_jmj.pptx`提供模板及背景，以`docs/中期报告/郜文豪_学位论文中期报告_最终版.docx`和`docs/SwinRobo/main.tex`提供研究内容。制作24页中期答辩PPT，沿用校徽、校园图片、红蓝配色、页眉页脚与章节背景，按研究内容及进度、已完成方法与结果、后期工作、问题与成果四部分组织，附每页演讲备注及资料出处。
- 交付为`docs/中期报告/答辩PPT制作/交付/郜文豪_学位论文中期答辩_jmj模板.pptx`，配套`交付/网页放映版/index.html`使用tencent-ppt播放器并保留jmj视觉模板。PPT包含7张可编辑表格和1个原生图表，论文与报告原图用于方法说明；已在PowerPoint打开并逐页渲染检查24页，结构、表格及图表检查通过。网页24页、图片、翻页、概览及文本溢出检查通过。构建和验证产物保存在同目录`.build/`。
- 实验页仅采用论文/最终版报告结果：D→D AvgLen4.09±0.06、SR5 65.8%，ABC→D AvgLen4.33±0.09、SR5 74.1%，未混入本地执行长度评测。历史动作约束明确标为进行中、待验证；成果仅写论文稿件已完成。RGB/Depth独立参数沿用用户报告及论文架构表述，备注保留当前源码共享对象的核对边界。本次未改模型实现、原始材料、权重或实验结果。

### 2026-10-24 中期答辩PPT按另一版参考改为图解表达

- 用户提供`docs/中期报告/slides-output/`的另一AI版本作表达参考，要求参考研究背景和已完成工作的前四页，减少公式、说明设计优势，并用图重新讲清第三项研究的问题。本轮保留jmj模板，将背景按训练成本、空间感知、动作时序组织；整体框架、RGB-D交互、语言查询、Swin多尺度结构、扩散训练与推理改为可编辑中文框图，配合设计目的与优势说明。
- 第三项研究由原2页扩展为3页：第18页用时间线解释已执行前段、未执行旧尾部与新块的时间对应；第19页用概念路径对比场景稳定时丢弃参考可能切换模式、物体移动时强保留可能妨碍纠错；第20页说明对齐、轻量选择、弱引导的拟议流程及同状态同预算分支收益监督。明确这些是待诊断的问题假设与待验证方案，时间线方块不代表实际默认步数，未把历史约束写成已完成成果。
- 最新25页交付：`docs/中期报告/答辩PPT制作/交付/郜文豪_学位论文中期答辩_jmj模板_图解修订版_定稿.pptx`；网页配套`交付/网页放映版_图解修订/index.html`。PowerPoint逐页渲染并重点复查修改页，结构检查通过，网页25页、图片、翻页、逐页文本溢出检查通过。原实验表与图表数值比对保持一致。原24页交付、另一AI参考、论文与报告均保留，模型、权重与实验产物未改；本轮构建与检查文件仍在`.build/`。

### 2026-10-24 第7至9页直接复用参考版原图

- 用户不满意第7页整体框架及第8、9页融合简图，明确要求直接复用另一AI版本的现成图。本轮第7页改用`slides-output/assets/media/model-architecture.png`原文件，第8、9页复用`slides-output/index.html`第8、9页的内联SVG，保持图中文字、图元位置与连线，周边保留简洁的作用与优势说明。
- 最新交付`docs/中期报告/答辩PPT制作/交付/郜文豪_学位论文中期答辩_jmj模板_原图复用版.pptx`仍为25页。PowerPoint中两个SVG使用浏览器3倍高清导出，网页`交付/网页放映版_图解修订/index.html`直接内联原SVG（仅补全独立引用时的字体继承），原始SVG和导出图保留在`.build/reuse_assets/`。网页仍使用localhost:8767，原网页HTML/CSS修改前备份在`.build/reuse_web_backup/`。
- 已在PowerPoint检查3个修改页，结构检查及网页25页检查通过；其余22页文字比对保持一致，嵌入的3张图片按SHA256确认与所用原图/高清导出相同。第三项研究的图解与状态不变，原PPT、参考文件、源码、权重与研究数据保留。

### 2026-10-24 答辩PPT结果统一AvgLen并合并消融

- 用户要求删除原第10页，将原第11页改为参考HTML的动作生成模型原图并详细解释Swin-UNet选型，结果删除SR5只保留AvgLen，两组消融合并一页。本轮删去独立模态消融页，总页数由25减至24；新第10页采用`slides-output/assets/media/swin-unet-1d.png`原图，说明局部窗口、移位窗口、多尺度编码解码及跳跃连接的设计目的，未将结构动机或参数量写成已测时延收益。
- 新第12页实验指标仅定义AvgLen，新第13、14页完整保留论文表1的对照方法及AvgLen均值/误差项；新第15页并排展示模态融合和动作头消融，保留论文表2/3全部三组配置与两种数据划分数值，并说明相对直接拼接、UNet和DiT的增量。所有可见正文及演讲备注均移除SR5，未改变原论文数据或第三项研究状态。
- 最新交付为`docs/中期报告/答辩PPT制作/交付/郜文豪_学位论文中期答辩_jmj模板_AvgLen精简版.pptx`。网页仍在`交付/网页放映版_图解修订/index.html`及localhost:8767，修改前网页备份在`.build/avglen_web_backup/`。PowerPoint已渲染24页并检查修改页，结构检查、24页网页与文本溢出检查通过；合并消融表的12个数据值按论文核对通过，SR5清除检查通过。原版PPT及参考源均保留。

### 2026-10-24 答辩PPT主结果合并为一页

- 用户要求将第13、14页的结果合并，去掉单独的大数字和增量解说。本轮新第13页并排展示D→D、ABC→D两张AvgLen表，完整保留原有对照方法、均值和误差项，仅在表内突出SwinRobo。删除两侧独立成绩、相对基线增量及相关解释，总页数由24减至23，原消融页顺延为第14页。
- 最新交付为`docs/中期报告/答辩PPT制作/交付/郜文豪_学位论文中期答辩_jmj模板_结果合并版.pptx`。网页继续使用`交付/网页放映版_图解修订/index.html`及localhost:8767，修改前备份在`.build/merged_results_web_backup/`。PowerPoint已渲染23页并检查合并结果页；其余22页除页码外正文及原生渲染逐像素比对保持一致，原生结果表数据、23页网页及文本溢出检查通过。原PPT、参考HTML、论文、源码及研究数据保留。

### 2026-10-24 答辩PPT增加第三研究方向的概括备选页

- 用户明确历史选择方案尚未具体确定，要求保留原第18页，再新增一页供之后选择。当前应将轻量选择模块、保留模式和收益监督等视作未选定的候选设计，不因旧方案或旧演讲备注而称其已确定。
- 本轮完整保留原第18页“历史选择方案”，新增第19页“后续研究思路”，从合理衔接与依据新观测纠错的目标、历史动作信息参考价值的研究思路、失败案例与不同利用方式的后续验证三个层面概括，明确标注“当前阶段：问题分析与方案论证，具体方法仍待确定”。未承诺特定模块、监督方式或已验证收益。两页暂时并存待用户取舍，其他原有页面内容保留，总页数由23增至24。
- 最新交付为`docs/中期报告/答辩PPT制作/交付/郜文豪_学位论文中期答辩_jmj模板_研究思路备选版.pptx`，网页继续使用`交付/网页放映版_图解修订/index.html`及localhost:8767，备份在`.build/history_alternative_web_backup/`。PowerPoint已渲染24页并检查新页，原23页正文及除页码外的原生渲染逐像素保持一致；结构及24页网页显示检查通过。未修改源码、训练配置或研究结果。

### 2026-10-24 第三方向备选页改为两条候选思路图解

- 用户进一步提出两条可能方向：轻量选择模块判断历史动作参考应释放还是保留；另一种模块结合任务与当前状态，动态判断何时需要新一轮预测。本轮仅将第19页改为两张并排的可编辑概念流程图，分别突出“新预测时旧计划用不用”和“执行中什么时候再预测”，保留原第18页及其余页面，总页数仍为24。
- 两侧分别用场景稳定/目标移动的文字示例说明保留、释放、继续执行与触发新预测的可能行为。明确两条思路均待验证，模块、状态信号与判断依据尚未确定；不预设两种模块必须联合使用，也不把示例写成固定规则、已实现功能或已验证结果。
- 最新交付为`docs/中期报告/答辩PPT制作/交付/郜文豪_学位论文中期答辩_jmj模板_双思路图解版.pptx`，网页仍使用`交付/网页放映版_图解修订/index.html`及localhost:8767，修改前网页备份在`.build/history_two_options_web_backup/`。PowerPoint已渲染24页并检查第19页；其余23页正文及原生渲染逐像素相同，结构、原生图元和网页显示检查通过。未修改源码或研究数据。

### 2026-10-25 中期报告仅按PPT修订工作三与后期安排

- 用户指定`docs/中期报告/郜文豪_学位论文中期报告_最终版.docx`为输入，要求依据PPT工作三只修改2.3节及第三章，其他部分不改。本轮将2.3标题改为“面向连续执行的历史动作利用与动态重预测（进行中）”，研究思路分为轻量历史参考选择、任务状态驱动的动态重预测，以及候选方案的验证与确定；明确模块、状态信号、触发判据与训练方式仍待论证，不再预先确定四种历史模式及其收益监督方案。
- 第三章保留原时间段，安排改为2026年10—12月先复核基线、分析失败案例并对两条思路做初步对照，2027年1—3月围绕后续确定的方案实现模块及必要训练、完成对比消融与数据集验证，2027年4月以后完善论文并衔接学院安排。原3.1第二项实验扩展和最后阶段安排原文保留，未修改第一章、第四章、第五章中的旧第三方向概述，遵从本次明确的局部修改范围。
- 原输入被其他进程占用，成果另存`docs/中期报告/郜文豪_学位论文中期报告_工作三修订版.docx`，原文件保留。正文仅11个指定段落及对应2个目录标题改变，原有段落属性、3幅图、3张表、公式、32条参考文献和其余包部件保持不变。Word导出与文档技能渲染流程检查最终18页，仅目录及正文第9—11页有变化，其余14页逐像素相同，全部页面已逐页检查。备份、修改脚本和QA位于`.codex-tmp/midterm_work3_20261025/`；源码、PPT及实验产物未改。

### 2026-10-25 中期报告进度改为用户指定四阶段时间线

- 用户提供时间表示例，要求更新表单第三部分及中期报告，采用2026年10—11月、2026年12月—2027年1月、2027年2月、2027年3—4月四个阶段。仅借用时间节点，未引入示例中的异构图、候选排序等其他课题内容。
- 在最新“工作三修订版”基础上，仅更新3.2节：第一阶段复核基线、诊断案例并论证历史参考选择/动态重预测原型，形成实施方案；第二阶段围绕确定的方案实现、必要训练并完成核心实验及扩展验证；第三阶段整合三项研究、完善图表与全文、形成论文完整稿；第四阶段核查结论与格式、准备材料并按学院安排送审及开展后续答辩准备。两条候选思路的未定状态和其他正文均保留。
- 最新交付`docs/中期报告/郜文豪_学位论文中期报告_时间安排修订版.docx`，原版本保留。Word及文档技能渲染检查仍为18页，仅正文第11页（物理第13页）变化，其余17页逐像素一致，其他段落、包部件与目录未改。构建、源文件备份及QA位于`.codex-tmp/midterm_timeline_20261025/`；PPT、源码和实验数据未改。

### 2026-10-25 答辩PPT同步四阶段进度安排

- 用户要求PPT时间安排与刚修订的报告一致，本轮仅更新第20页，采用2026.10—11、2026.12—2027.01、2027.02、2027.03—04四个阶段，对应具体实施方案、核心实验与分析、学位论文完整稿、送审稿与送审材料。页下仍说明第三项研究先论证候选思路再据实验确定具体方法，送审及后续答辩衔接学院通知。
- 最新24页交付为`docs/中期报告/答辩PPT制作/交付/郜文豪_学位论文中期答辩_jmj模板_时间安排修订版.pptx`。当前HTML`交付/网页放映版_图解修订/index.html`和CSS仅针对第20页进行局部修改，保留其他页面及现有资源，修改前备份在`.build/timeline_web_backup_20261025/`。未修改另存的网页优化版目录。
- PowerPoint已渲染24页并检查第20页，其余23页文字与原生渲染逐像素一致；结构、可编辑表格和本地文件模式HTML检查通过，其他网页页面及CSS文本保持一致。构建元数据为`.build/timeline_content_20261025.json`，原PPT、报告、源码与实验数据保留。

### 2026-10-28 B/32两阶段配置与当前B/16对齐

- 用户要求检查两个B/32训练脚本、调整save_name及参数，与B/16一致。本次修改`SwinModel/configs/train/D_Swin_MultiModlity_first_ViT32.yaml`和`D_Swin_MultiModlity_second_ViT32.yaml`，依据当前同目录B/16两份YAML逐项对齐；不是反向认定已有B/16 checkpoint必然采用过这些全部设置。
- 第一阶段batch_size=32、num_workers=2；第二阶段batch_size=10、num_workers=3。两阶段均obs_horizon=2、pred_horizon=16、num_epochs=15、seed=416、precision=16-mixed、D_D、Swin、gated_cross_attention、action_horizon=7。未在YAML显式填写的参数沿用同一runner；当前优化器实际lr=2e-5、weight_decay=1e-6，scheduler默认cosine、warmup=500。训练action_horizon不是评测实际执行长度。
- 两阶段统一save_name为`Swin-ViT-B-32`。第二阶段checkpoint改为`./ckpt/Swin_gated_cross_attention/best_model-first-D_D-Swin-ViT-B-32.pt`。runner输出目录仍为`SwinModel/ckpt/Swin_gated_cross_attention/`，best/last文件通过阶段与save_name区分；日志也含相应save_name。核查时四个新目标checkpoint均不存在，B/32 CLIP预训练文件已存在。
- 已用YAML解析逐项确认：B/32与对应B/16只有视觉骨干名、CLIP权重路径、save_name和第二阶段初始化checkpoint不同；第二阶段路径与runner第一阶段命名规则吻合。未启动训练，未改B/16配置、train.sh、训练器或评测Agent。启动B/32需在SwinModel目录显式选择两份ViT32配置；现有主评测Agent仍固定B/16，后续评测B/32需要另行适配。

### 2026-10-28 训练DataLoader预取降为每worker一批

- 用户明确要求不改YAML，直接在代码中将prefetch默认设为1。本次在`SwinModel/runners/train.py`的正常DataLoader及批级断点续训trimmed_loader中均加入`prefetch_factor=1 if args.num_workers > 0 else None`，覆盖B/16、B/32及所有使用此runner的配置，兼容num_workers=0。未新增CLI参数或修改YAML。
- 本次开始时用户已将runner的pin_memory默认值改为False，保留该已有改动。Python语法检查和diff空白检查通过；未启动训练或实测吞吐/峰值内存，已在运行的进程需要重新启动才会使用新代码。

