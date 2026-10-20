# SwinRobo 科研记录（编年体·图解版）

> 本文档按时间顺序记录 SwinRobo 从 RoboBERT baseline 重写以来的每一次改动：**改了什么 → 怎么改的（配图+图注）→ 结果是什么 → 下一步因此怎么调整**。一个提交里包含多个改动时，逐个改动分别记录、分别配图。
> 依据：git 提交历史（13 个提交，2025-03 至 2026-09）、`SwinModel/docs/change.md`、`legacy/`、`experiments/` 目录中的代码存档。
> 标注约定：代码与提交信息可验证的事实直接陈述；"动机/原因"为合理推断时以 *(推断)* 标出；没有留下数字的实验明确写"结果未记录"。每张图下方附 50-100 字**图注**，说明该图展示的架构。

---

## 目录

- [阶段 0：RoboBERT Baseline 导入（2025-03-19）](#阶段-0robobert-baseline-导入2025-03-19)
- [阶段 1：语言编码 BERT → XLNet（2025-04-03）——失败](#阶段-1语言编码-bert--xlnet2025-04-03失败)
- [阶段 2：视觉编码器 ViT → Swin（2025-04-18）——无效](#阶段-2视觉编码器-vit--swin2025-04-18无效)
- [阶段 3：语言编码 BERT → CLIP ViT-L-14（2025-04-30）——关键突破](#阶段-3语言编码-bert--clip-vit-l-142025-04-30关键突破)
- [阶段 4：视觉编码器升级 ViT-B-32 → ViT-B-16（2025-06-06）——有效](#阶段-4视觉编码器升级-vit-b-32--vit-b-162025-06-06有效)
- [阶段 5：架构大改版（2025-10-16）——Swin 动作头诞生、引入 Depth](#阶段-5架构大改版2025-10-16swin-动作头诞生引入-depth)
- [阶段 6：论文版本定稿（2026-05-31）——门控融合定型、成绩定档](#阶段-6论文版本定稿2026-05-31门控融合定型成绩定档)
- [阶段 7：代码库重组（2026-06-18）](#阶段-7代码库重组2026-06-18)
- [阶段 8：fusion_mode 可配置化（2026-08-27）](#阶段-8fusion_mode-可配置化2026-08-27)
- [阶段 9：三连修复与包结构定稿（2026-08-28）](#阶段-9三连修复与包结构定稿2026-08-28)
- [阶段 10：整理 TODO（2026-09-03）](#阶段-10整理-todo2026-09-03)
- [附录 A：编年成绩与结论汇总](#附录-a编年成绩与结论汇总)
- [附录 B：最终模型全貌](#附录-b最终模型全貌)
- [附录 C：文件索引](#附录-c文件索引)
- [附录 D：超参与调参流程](#附录-d超参与调参流程)
- [附录 E：数据增强模块详解](#附录-e数据增强模块详解)

---

## 阶段 0：RoboBERT Baseline 导入（2025-03-19）

**提交**：`0219261 RoboBERT Baseline`

这是整个项目的起点：把 RoboBERT 的策略框架搬进 `my_models/DDP_training/`，配上 CALVIN 官方环境（`calvin_agent/`）与 hydra 配置（`calvin_models/`），搭起"训练→评测"的完整闭环。本阶段包含三个后续所有版本共用的基础设计。

### 改动 0-1：总体架构——"语言查视觉"的融合器

```text
              ┌───────────────────────────────┐
 rgb_static   │  CLIP ViT-B-32 (output_tokens) │──► vs  [B*T, 49, 768]
 rgb_gripper  │  （无 depth，只有 2 路 RGB）      │──► vg  [B*T, 49, 768]
              └───────────────────────────────┘
                              │ concat
                              ▼
                    v_x [B*T, 98, 768] ──► 位置编码
                              ▲
 语言 8 latent [B*T, 8, 768] ──┘
                              │
                              ▼
          TransformerDecoder ×2 (tgt=语言, memory=视觉, nhead=8, dropout=0.1)
                              │
                              ▼
                    按特征维 1D 全局 MaxPool
                              │
                              ▼
                    obs_cond [B, 2×768=1536] ──► 送入动作头
```

**图注**：baseline 的融合范式是"语言查视觉"：两路 RGB 经共享 CLIP ViT-B-32 各编成 49 个 token，拼接为 98 个 token 作 memory；8 个语言 latent 作 tgt，经 2 层 TransformerDecoder 交叉注意力让语言主动聚合视觉信息，最后按特征维 1D 最大池化，压成 1536 维条件向量驱动扩散策略。无深度输入。

### 改动 0-2：语言管线——BERT 序列特征 + PerceiverResampler 压缩

```text
 任务文本 "move slider right"
        │
        ▼
 BERT tokenizer (max_length=16, padding+truncation)
        │
        ▼
 BertModel ──► last_hidden_state  [B, 16, 768]   ← 16 个 token 级特征
        │
        ▼
 LanguageConnecter（PerceiverResampler, depth=2）
   16 个语言 token ──压缩──► 8 个可学习 latent      [B, 8, 768]
        │
        ▼
 8 个语言 token 作为 TransformerDecoder 的 tgt
```

**图注**：baseline 的语言管线要过两次重网络：BERT 先把任务文本编成 16 个 token 级特征，PerceiverResampler 再用 8 个可学习 latent 查询压缩成 8 个语言向量作融合器的 tgt。链路长、计算重，且 8 个 tgt token 拉高融合器开销——这两点分别成为阶段 1/3 和阶段 3 的改造对象。

### 改动 0-3：动作头——ConditionalUnet1D + FiLM 条件注入

```text
      加噪动作 [B, 16, 7]                       扩散步 k ──► SinusoidalPosEmb(256)
           │                                        │
           ▼                                        ▼
     Conv1d + GroupNorm + Mish 残差块        Linear(256→1024) → Mish → Linear(1024→256)
           │                                        │
           │            obs_cond [B,1536] ──────────┘ 拼接 → cond [B,1792]
           │                                        │
           ▼                                        ▼
   ┌─────────────────────────────────────────────────────────┐
   │ 每个 ConditionalResidualBlock1D 内部（FiLM 注入）：         │
   │   cond ──► Mish → Linear → 生成 (scale, bias) 逐通道       │
   │   out = scale × out + bias     ← 条件调制特征             │
   └─────────────────────────────────────────────────────────┘
           │
           ▼
   Down/Up 采样 ×2 级（down_dims [256,512,1024]）+ skip 连接
           │
           ▼
      噪声预测 [B, 16, 7]   ←→ DDPM 真噪声，MSE loss
```

**图注**：动作头为 Diffusion Policy 原版 ConditionalUnet1D：加噪的 16×7 动作序列过 Conv1d+GroupNorm+Mish 残差块；扩散步正弦嵌入与 obs_cond 拼接后，由 FiLM 逐通道生成 scale/bias 调制每层特征；经两级下采样-上采样与跳连输出噪声预测。DDPM 采用 cosine 调度、ε 预测。

### 改动 0-4：训练配置

| 项目 | 配置 | 出处 |
| --- | --- | --- |
| 框架 | Lightning Fabric + 自写 DDP，fp16 | `my_train_fp16.py` |
| 视觉编码器 | CLIP ViT-B-32（本地 `open_clip_pytorch_model.bin`） | `my_train_fp16.py` |
| 优化器 | AdamW，lr=2e-5，weight_decay=1e-6 | 同上 |
| batch size | 32 | 同上 |
| EMA | `EMAModel` 已引入（后续版本中被注释） | 同上 |
| 数据增强 | `my_mixup`（Beta 混合）+ `data_enhence.py` 模块库雏形 | `data_random.py` |

### 结果

baseline 本身的 CALVIN 成绩**没有留下记录**。它只是作为后续所有实验的参照系存在。

---

## 阶段 1：语言编码 BERT → XLNet（2025-04-03）——失败

**提交**：`2419a8f Bert改XLnet，效果很差`

### 改动 1-1：语言塔整体替换为 XLNet

第一个实验动的是语言编码器，方向是"换成更强的通用语言模型"：

```text
        改动前（BERT）                          改动后（XLNet）
 ─────────────────────────              ─────────────────────────
 BertTokenizer (max_len=16)             XLNetTokenizer (max_len≤512)
        │                                       │
 BertModel                              XLNetModel
        │                                       │
 last_hidden_state [B,16,768]           output_hidden_states=True
        │                                取隐层输出 [B,16,768]
 PerceiverResampler → 8 latent                  │
        │                              PerceiverResampler → 8 latent（不变）
 TransformerDecoder 融合                        │
                                       TransformerDecoder 融合（不变）
```

**图注**：这是一次结构同构的对照实验：只把语言塔从 BERT 换成 XLNet（Tokenizer 上限提到 512、取 `output_hidden_states` 隐层输出），PerceiverResampler 压缩与融合器完全不动。代码上同步替换了 `config_path.json` 的路径并加了 512 token 护栏。目的纯粹：验证"更强的通用语言模型能否带来更强的语言条件"。

### 结果

**效果很差。** 实验结论：语言编码器不是"越通用越好"。

### 教训（这次失败直接决定了下一步方向）

*(推断)* BERT/XLNet 这类纯 NLP 预训练表征，与机器人操作所需的"语言-视觉"对齐不匹配；而 CLIP 的文本塔天生与图像语义对齐——这直接引出四周后的第三次尝试。XLNet 方案被完全丢弃，连代码都没保留进后续版本。

---

## 阶段 2：视觉编码器 ViT → Swin（2025-04-18）——无效

**提交**：`44b74e3 ViT改Swin，没什么用，另修改部分逻辑，commit master`

### 改动 2-1：新增 Swin 版融合器（独立文件试水）

XLNet 失败后转向视觉侧，尝试把 ViT 换成当时热门的 Swin Transformer。做法是**新建 `ModalityFusioner_SwinT.py`**（264 行），不污染原文件：

```text
        改动前（ViT 路线）                       改动后（Swin 路线）
 ─────────────────────────              ─────────────────────────
 open_clip.create_model_and_transforms   HuggingFace SwinModel.from_pretrained
   ("ViT-B-32")                            ("swin-tiny-patch4-window7-224")
        │                                （或 timm swin_tiny features_only=True）
 output_tokens=True, proj=None                    │
        │                                SwinWrapper 兼容层：
        │                                  features_only 输出各层特征图
 224×224 图                                取最后一层 [B, C, 7, 7]
        │                                    │
 49 个 patch token                            │
 [B, 49, 768]                       view+permute → tokens [B, 49, 768]
        │                                补 output_tokens/proj 属性
        ▼                                        ▼
   （其余融合器完全不变：位置编码 → TransformerDecoder → 池化）
```

**图注**：Swin 路线的核心是 `SwinWrapper` 兼容层：取 `features_only` 输出的最后一层 7×7 特征图，view+permute 展成 49 个 token，再补上 `output_tokens=True`、`proj=None` 两个属性，让 Swin 能无缝顶替 ViT 在 DiffusionActionModel 里的位置——融合器其余部分零改动。选 swin-tiny 正是因为 224 输入下恰好 49 token，与 ViT-B-32 对齐。

### 改动 2-2：顺带的工程整理

- `data_enhence.py`、`data_random.py` 挪进新建的 `calvin_data/` 子目录；
- 新增 `low_data.py`、`prepare_data.py`（数据准备脚本）；
- `my_train_fp16.py`、`transformer_agent.py` 配合切换的修改。

### 结果

**"没什么用"**（提交原话）。

### 教训

- 视觉塔的胜负手是**预训练的语义对齐质量**（CLIP 图文对齐），不是主干结构本身（ImageNet 预训练的 Swin 缺乏与 CLIP 语言空间的语义对齐）；
- 49 token 分辨率太粗，Swin 的窗口注意力优势发挥不出来；
- SwinT 融合方案在阶段 5 大清理中被整体删除，**但"用 Swin"的想法没有死，只是换了位置**——被搬到了动作头里（阶段 5 的 ConditionalSwinUnet1D），这正是项目后来更名为 SwinRobo 的由来。

---

## 阶段 3：语言编码 BERT → CLIP ViT-L-14（2025-04-30）——关键突破

**提交**：`c5072db Bert改clip_text_encoder，效果很好`

XLNet 失败暴露了问题，这次直接换到图文对齐的 CLIP 文本塔，是项目早期收益最大的一次改动。本提交含三个改动。

### 改动 3-1：语言表征从"16 token 序列"彻底变成"1 个全局向量"

```text
改动前（BERT 路线）                          改动后（CLIP 路线）
──────────────────────                      ──────────────────────
BERT tokenizer → 16 token                   CLIP tokenizer → 77 token
        │                                           │
BertModel → last_hidden_state               ViT-L-14.encode_text(tokens)
  [N, 16, 768] 序列特征                        [N, 768] 全局向量
        │                                           │
PerceiverResampler(16→8)                    （LanguageConnecter 保留但旁路）
  压成 8 个 latent                              │
        │                                           │
8 语言 token 作 tgt                          1 个语言 token 作 tgt
  对 98 视觉 token 交叉注意力                   对 196+ 视觉 token 交叉注意力
```

**图注**：BERT 路线输出 16 个 token 级特征、还需重采样压成 8 个 latent；CLIP 路线的 `encode_text` 一步输出 1 个 768 维全局向量，语言从 8 个 tgt token 变为 1 个。语言表征从"序列压缩"简化为"全局语义点"，融合器的 tgt 侧大幅瘦身，语义质量还更高——这是收益最大的一次语言侧改动。

### 改动 3-2：语言编码搬进 Dataset，训练期零开销

`CalvinDataset.__init__` 里新增离线编码流程：

```text
Dataset 初始化时（一次性）：
 ┌────────────────────────────────────────────────────┐
 │ 加载 OpenCLIP ViT-L-14（本地权重，eval() 冻结）          │
 │    │                                                │
 │ 对每个任务 task：                                      │
 │   first 模式：语言集合 = {任务名模板}                    │
 │   second 模式：语言集合 = {任务名模板} ∪ {人工标注集}      │
 │    │                                                │
 │   tokenizer(每条文本) → [1,77] → stack → [N,77]        │
 │    │                                                │
 │   encode_text → [N, 768]   ← 离线编码完毕              │
 │    │                                                │
 │ 存入 task_languages_x_dict[task]，删掉文本塔           │
 └────────────────────────────────────────────────────┘
                    │
 训练时 __getitem__（每个样本）：
    langs = task_languages_x_dict[task]      # [N, 768]
    language_x = langs[random.randrange(N)]  # 随机抽 1 行
```

**图注**：语言编码从训练循环里彻底搬到 Dataset 初始化：文本塔只在建库时加载一次，把每个任务的全部候选语言离线编码成 [N,768] 矩阵缓存，编码完即释放文本塔。训练时每个样本随机抽一行，既实现零在线编码开销，又天然获得语言多样性（同一任务多条描述随机采样）。

### 改动 3-3：同期附带——难样本重放与 Core-Set 选择实验

本次提交还埋了一个训练策略实验（472 行，`train_Core_Set_Selection.py`，现存 `legacy/`）：

```text
 训练循环中的难样本重放机制：
 ┌───────────────────────────────────────────────────────┐
 │                                                       │
 │  batch ──► 前向/反向，记录每个样本的 loss                  │
 │    │                                                  │
 │    ▼                                                  │
 │  HardSampleBuffer.update(                              │
 │      取 batch 内 loss 最高的 top-16 索引,                │
 │      存入容量 2500 的环形池 )                            │
 │    │                                                  │
 │    ▼                                                  │
 │  下一轮 TaskAdaptiveSampler 采样：                       │
 │  ┌─────────────────────────────┐                      │
 │  │ 30% 概率区(p_hard=0.3)：      │                      │
 │  │   从难样本池随机抽             │                      │
 │  │ 70%：正常分布采样              │                      │
 │  └─────────────────────────────┘                      │
 │  loss 用 EMA(alpha=0.9) 平滑                           │
 └───────────────────────────────────────────────────────┘

 备选方案（代码已注释）：Core-Set Selection
   视觉特征 ──► MiniBatchKMeans 聚 k 簇
            ──► 每簇选离中心最近的代表样本构成核心子集
```

**图注**：难样本重放是一个"采样-缓存-再采样"闭环：每轮把 batch 内 loss 最高的 top-16 索引压入 2500 容量环形池，下一轮采样器以 30% 概率从池中抽难样本、其余按正常分布采，loss 经 EMA 平滑。备选的 Core-Set 方案反过来——聚类后每簇选代表样本构成精简核心集。两方案均未进主链路。

### 结果

**"效果很好"**（提交原话），当时提升最明显的一次改动。CLIP 文本塔从此固定，包括最终 SwinRobo 的 Dataset 文本编码器始终是 **ViT-L-14**。

### 教训

语言-视觉的对齐性 > 语言模型本身的语言能力。这条结论 + 阶段 2 的教训共同构成选型原则：**各模态编码器首选"与下游任务语义空间对齐的预训练"，而不是"更强的单模态模型"。**

---

## 阶段 4：视觉编码器升级 ViT-B-32 → ViT-B-16（2025-06-06）——有效

**提交**：`be259f7 视觉改ViT-B-16，效果有提高，4.23`

### 改动 4-1：视觉塔升级，token 数 98 → 392

顺着"CLIP 对齐预训练最关键"的思路把视觉塔从 B/32 升到 B/16。融合器本体只动 2 行（`num_v_token` 49→196），但信息密度变化巨大：

```text
        ViT-B-32（改动前）                     ViT-B-16（改动后）
 ─────────────────────────            ─────────────────────────
 输入 224×224                          输入 224×224
 patch 32×32                           patch 16×16
        │                                      │
 7×7 patch 网格                          14×14 patch 网格
        │                                      │
 每视角 49 token                        每视角 196 token
 总 98 token（2 路）                     总 392 token（2 路）

  ┌───┬───┬───┬───┬───┬───┬───┐        ┌─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┬─┐
  ├───┼───┼───┼───┼───┼───┼───┤        ├─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┤
  ├───┼───┼───┼───┼───┼───┼───┤   →    ├─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┤
  ├───┼───┼───┼───┼───┼───┼───┤        ├─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┤
  ├───┼───┼───┼───┼───┼───┼───┤        ├─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┤
  ├───┼───┼───┼───┼───┼───┼───┤        ├─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┤
  ├───┼───┼───┼───┼───┼───┼───┤        ├─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┼─┤
  └───┴───┴───┴───┴───┴───┴───┘        └─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┴─┘
      32px 粒度                             16px 粒度（方块/抽屉把手
                                            等小目标终于能占独立 token）
```

**图注**：patch 尺寸从 32×32 减半到 16×16，patch 网格从 7×7 细化为 14×14，单视角 token 由 49 增至 196、总量 98→392。关键收益在粒度：32px 网格里小方块常与背景混在同一 token，16px 网格让方块、抽屉把手等小目标占据独立 token；代价是注意力计算量约 4 倍，推动后续训练效率优化。

### 改动 4-2：同期实验——AdaGN 条件注入（替代 FiLM）

新增 `AdaGN_Attention.py`（503 行），探索 FiLM 之外的条件化方式：

```text
   FiLM（baseline UNet 用）                AdaGN（实验方案）
 ─────────────────────────            ─────────────────────────
 特征先过无仿射 GroupNorm？              特征先过无仿射 GroupNorm
   否：conv→GN→Mish 后乘加               是：x = GN(x)
 cond ──► Linear ──► (scale, bias)     cond ──► Linear(scale) ──► (1+s)
   out = scale·x + bias                 cond ──► Linear(shift) ──► shift
                                          out = x·(1+scale) + shift
                                        ← 乘性围绕 1、加性围绕 0，
                                          训练初期近似恒等，更稳
```

**图注**：FiLM 与 AdaGN 都是用条件特征调制归一化输出，差别在参数化：FiLM 直接预测 scale 和 bias，初值随机、训练初期即扰动特征；AdaGN 把乘性项围绕 1、加性项围绕 0 参数化，零条件时退化为恒等，初始化更温和。配套还有一个全注意力版 1D UNet 动作头。两者均未进主链路。

### 结果

**Avg Len 4.23**（提交信息），较 ViT-B-32 明确提高。ViT-B-16 从此固定。

### 阶段小结

至此（2025-06），模型骨架稳定为：

```text
CLIP ViT-B-16（2 路 RGB，392 token）+ CLIP ViT-L-14 文本（1 token）
        → TransformerDecoder ×2 → obs_cond → ConditionalUnet1D 扩散
```

**图注**：经过四次语言侧/视觉侧行动，模型收敛到这个骨架：视觉与语言都用 CLIP 对齐预训练，视觉 392 token 作 memory、语言 1 token 作 tgt，解码池化后驱动 UNet 扩散头。剩下两个未解决的问题——深度图怎么用、动作头还能怎么更强——引出阶段 5 的大改版。

---

## 阶段 5：架构大改版（2025-10-16）——Swin 动作头诞生、引入 Depth

**提交**：`82d64ea 上传服务器版本`（30 个文件，+4635 / -1385 行，全库最大单次提交）

这是 SwinRobo 成形的一次提交，内部包含**八组改动**，逐个记录。

### 改动 5-1：动作头重写——ConditionalSwinUnet1D（核心）

新增 `diffusion_modules_Swin.py`（593 行）：把 Swin 的窗口注意力搬进 1D 动作序列，API 与 `ConditionalUnet1D` 完全兼容（`forward(sample, timestep, global_cond)`），可一键互换。

**整体数据流**（16 步动作序列，L=16，窗口 8）：

```text
输入 [B, 16, 7] 加噪动作
   │
   ├─ in_proj: Linear(7→256)
   ▼
┌──────────────────────────── Encoder ────────────────────────────┐
│                                                                 │
│ Stage 1  dim=256  L=16   BasicLayer1D ×2（heads=4）              │
│    │        每块: [窗口注意力(window=8) + 条件调制MLP] ×2           │
│    ▼                                                            │
│ PatchMerging1D: 相邻两步拼接 Linear(512)  ──►  L=8,  dim=512      │
│    ▼                                                            │
│ Stage 2  dim=512  L=8    BasicLayer1D ×2（heads=8）              │
│    ▼                                                            │
│ PatchMerging1D                            ──►  L=4,  dim=1024   │
│    ▼                                                            │
└─────────────────────────────────────────────────────────────────┘
│
│ Bottleneck  dim=1024  L=4   BasicLayer1D ×1（heads=16）
│
┌──────────────────────────── Decoder ────────────────────────────┐
│ PatchExpand1D(1024→512): Linear→重排  ──►  L=8                  │
│   ⊕ skip（Stage 2 输出）→ concat(1024) → Linear(512)             │
│   ▼                                                            │
│ Dec Stage  BasicLayer1D ×2（dim=512, heads=8）                   │
│   ▼                                                            │
│ PatchExpand1D(512→256)                    ──►  L=16             │
│   ⊕ skip（Stage 1 输出）→ concat(512) → Linear(256)              │
│   ▼                                                            │
│ Dec Stage  BasicLayer1D ×2（dim=256, heads=4）                   │
└─────────────────────────────────────────────────────────────────┘
   │
   ├─ LayerNorm(256) + Linear(256→7)
   ▼
输出 [B, 16, 7] 噪声预测
```

**图注**：动作序列先线性升到 256 维，进入对称 UNet：编码侧三级（256/512/1024 维）逐级做窗口注意力后 PatchMerging 下采样（长度 16→8→4），1024 维 bottleneck 一个块，解码侧 PatchExpand 上采样并与编码侧跳连拼接还原细节，末端 LayerNorm+Linear 输出 16×7 噪声预测。这是"Swin 用在动作序列"的核心重写，也是项目名 SwinRobo 的来源。

**窗口注意力的 1D 化**（与 2D Swin 逐点对应）：。

```text
 2D Swin（图像）                        1D Swin（动作序列，本项目）
────────────────────                  ─────────────────────────────
H×W 特征图                             L=16 的动作 token 序列
按 window×window 划窗                  按 window=8 划窗:
  e.g. 7×7 划 9 窗                        [t0..t7] [t8..t15] ← 2 窗
SWM: 特征图整体 roll(-1,1)              SWM: 序列整体 roll(-4)
  跨窗 token 混进同一窗                   [t4..t11] [t12..t15|pad]
2D 注意力 mask 防跨区域                  1D 注意力 mask 防跨区域:
                                          ids = arange(L)//8 再 roll，
                                          窗内不等区域对加 -inf
相对位置偏置表 (2W-1)×H                 相对位置偏置表 (2·8-1)×heads
                                        （qkv_bias=True, scale=head_dim^-0.5）
```

**图注**：把 2D Swin 的三件套逐点搬到 1D：划窗从 2D 网格变成对 16 步序列按窗口 8 切成 2 窗；shifted-window 变成序列整体 roll 4 步，让相邻窗的 token 混进同一窗口实现跨窗交互；配套的 1D 区域掩码给窗内不连续区域对加 -inf，再加 1D 相对位置偏置表。动作序列短，两窗交互已足够覆盖全局。

**条件注入方式**（每个 Swin 块内，4 路 scale/shift）：

```text
cond = [扩散步嵌入(256) ⊕ obs_cond(1536)] = [B, 1792]
   │
   ▼ 每块内: cond_proj = Mish → Linear(1792 → 4C)
   │
   ├──► s1, b1  ──► 注意力前:  x = LN(x)·(1+s1) + b1
   └──► s2, b2  ──► MLP 前:    x = LN(x)·(1+s2) + b2

块结构：
 x ─ LN(+cond调制) ─ 窗口注意力 ─ DropPath ─⊕─ x
 x ─ LN(+cond调制) ─ MLP(4×)    ─ DropPath ─⊕─ x
```

**图注**：每个 Swin 块把条件（扩散步嵌入拼 obs_cond，共 1792 维）经 Mish+Linear 投成 4 路通道参数，分别调制注意力前与 MLP 前的 LayerNorm 输出（乘 1+s 加 b）。相比 UNet 每层一处 FiLM，这里每个块有两个注入点，条件渗透更深；残差外挂 DropPath 随机深度正则。

### 改动 5-2：GLSA 变体——bottleneck 处的全局-局部注意力

新增 `diffusion_modules_Swin_GLSA.py`（785 行）：在 Swin-UNet **bottleneck** 加 Global-Local Spatial Attention：

```text
                …… Stage 2 (dim=1024, L=4) ……
                          │
                          ▼
        ┌────────────── GLSA Block（仅 bottleneck）──────────────┐
        │                                                       │
        │   local 分支: 正常 1D 窗口注意力（同主链路块）              │
        │   global 分支:                                         │
        │     16 个可学习全局 token  ◄──（跨样本共享的全局摘要）      │
        │        ▲ query                    ▲ key/value          │
        │        └────── CrossAttention1D ──┘（序列 token 作 KV）  │
        │   两支融合，门控初值 glsa_gate_init=0                     │
        │   （初始不干扰主链路，由训练决定是否启用全局通路）            │
        └───────────────────────────────────────────────────────┘
                          │
                          ▼
                …… Decoder（PatchExpand 上行）……
```

**图注**：GLSA 只加在最深的 bottleneck：局部分支维持常规窗口注意力，全局分支引入 16 个跨样本共享的可学习 token 对序列做交叉注意力，为极短的 4 步 bottleneck 补充全局视野；两支融合的门控初值为 0，保证训练起点等价于原结构，是否启用全局通路完全交给训练决定。结果未记录，未进主链路。

### 改动 5-3：模态融合正式引入 Depth（数据管线）

`ModalityFusioner.forward` 签名从 `(rgb_static, rgb_gripper, language_x)` 变为 `(rgb_static, rgb_gripper, depth_static, depth_gripper, language_x, ...)`。数据集同步改：

```text
        改动前                               改动后
────────────────────                  ────────────────────────────
episode_xxxxxxx.npz                    episode_xxxxxxx.npz
  ├─ rgb_static                         ├─ rgb_static
  ├─ rgb_gripper                        ├─ rgb_gripper
  └─ rel_actions                        ├─ depth_static   ← 新增读取
                                        ├─ depth_gripper  ← 新增读取
                                        └─ rel_actions
                                              │
 PIL Image                            PIL Image.convert("RGB")
   │                                    │   深度图也复制成 3 通道，
   │  （无深度）                           │   走与 RGB 完全相同的
   │                                     │   CLIP 预处理
   ▼                                     ▼
 observe_space:                        observe_space:
   rgb_static, rgb_gripper               rgb_static, rgb_gripper,
                                         depth_static, depth_gripper ← 新增

 深度图的色彩类增强全部禁用：
   ColorJitter / KeepCriticalColor 对 depth 全部注释掉，只保留噪声类增强
   （专门写的 depth_image_processor 也被注释，未启用）
```

**图注**：数据管线从两路 RGB 扩到四路（RGB×2 + Depth×2）：npz 新增读取两个深度字段，深度图复制成 3 通道后与 RGB 走完全相同的 CLIP 预处理——让 RGB 与 Depth 可以共享同一份编码器权重。深度图禁用一切色彩类增强、只保留噪声类，避免破坏深度图的几何语义。

### 改动 5-4：融合策略本身的演进（change.md 存档的四阶段）

本阶段融合器内是"注释存档切换"，四个方案的演进路径被完整写进新增的 `change.md`（811 行）。每个方案一张图：

**方案 a：单一模态（RGB only）——消融基线**

```text
 rgb_static ──► ViT ──► vs ─┐
 rgb_gripper ─► ViT ──► vg ─┴─► concat(98) ──► 位置编码 ──► Decoder ──► obs_cond

 深度图：完全不用
```

**图注**：最简基线：两路 RGB 各自编码后直接拼接送解码器，深度图完全不用。它不是候选方案，而是用来量化"加 depth 到底赚多少"的对照组。

**方案 b：depth cat——4 路直接拼接**

```text
 rgb_static  ──► ViT ──► vs  ─┐
 rgb_gripper ──► ViT ──► vg  ─┤
 depth_static ─► ViT ──► vds ─┼─► concat(196) ──► 位置编码 ──► Decoder
 depth_gripper─► ViT ──► vdg ─┘        （token 数翻倍：98 → 196）

 问题：4 路信息地位平等地塞给 Decoder，没有 RGB-Depth 交互
```

**图注**：四路模态各过编码器后直接拼接，token 翻倍。优点是信息零损失，缺点是四路地位平等、彼此没有任何交互，解码器要在 196 个 token 上自己摸索 RGB 与 Depth 的对应关系，开销也最大。

**方案 c：depth add——可学习标量加权直连**

```text
              w = sigmoid(depth_weight_param)   ← 单个可学习标量
 vs = vs + vds·w ─┐
 vg = vg + vdg·w ─┴─► concat(98) ──► 位置编码 ──► Decoder

 收益：token 数回到 98，depth 信息被"压进"RGB 通路
 问题：RGB 和 Depth 用同一个 w，且是简单逐元素相加
```

**图注**：深度 token 乘一个 sigmoid 加权的可学习标量后逐元素加进 RGB 通路，token 数回到 98。这是"4 路压 2 路"的第一步：结构极简、零额外注意力，但 RGB 和 Depth 共用一个全局标量权重，融合方式只有逐元素相加一种。

**方案 d：交叉注意力融合（阶段 6 三个变体的前身）**

```text
        static 相机分支（gripper 分支对称）
 ┌──────────────────────────────────────────────┐
 │ vs_q  = Attn(q=vs,  kv=vds)   RGB 查 Depth    │
 │ vds_q = Attn(q=vds, kv=vs)    Depth 查 RGB    │
 │ vs_fused  = w·vs_q + (1-w)·vds_q   w 可学习    │
 │ vs = LN(vs + vs_fused·sigmoid(α)              │
 │            + vds·sigmoid(β))                  │
 └──────────────────────────────────────────────┘
 → concat(vs, vg) 98 token ──► Decoder
```

**图注**：引入双向交叉注意力：RGB 查询 Depth、Depth 查询 RGB，两路注意力结果按可学习权重 w 凸组合，再与原始 depth 直连通路各配 sigmoid 门控注入原特征、LayerNorm 收尾。相比方案 c，模态交互从"逐元素相加"升级为"内容寻址的注意力"，且注意力通路与直连通路分开控制。

### 改动 5-5：两阶段训练制度化

新增 `train.py`（365 行正式版主训练程序）+ 6 个 YAML 配置。训练流程从此固定为两段：

```text
 ┌─────────────── 第一阶段 (first) ────────────────┐
 │ 语言：只有任务名模板                                │
 │   "move slider right" / "open drawer" / …      │
 │ 视觉：冻结 CLIP 编码器（阶段 9 起精确为只解冻最后 1 块）│
 │ 目标：学稳定的 视觉→动作 映射                       │
 │ 产物：best_model-first-D_D-Swin.pt               │
 └───────────────────────┬────────────────────────┘
                         │ checkpoint（仅加载模型权重）
                         ▼
 ┌─────────────── 第二阶段 (second) ───────────────┐
 │ 语言：模板 ∪ CALVIN 人工标注的丰富表达              │
 │   "please put the pink block into the drawer"  │
 │ 视觉：全参微调                                    │
 │ 断点恢复：continue_ckpt（模型+优化器+调度器+        │
 │           epoch+best loss+RNG 状态，语义严格区分） │
 │ 产物：best_model-second-D_D-Swin.pt              │
 └─────────────────────────────────────────────────┘
```

**图注**：训练固定为两段接力：first 阶段只喂任务名模板语言、冻结视觉编码器，先学稳"看到什么→做什么"的映射；second 阶段加载其权重，语言换成模板∪人工标注的丰富表达并全参微调。`checkpoint`（阶段衔接）与 `continue_ckpt`（断点恢复，含优化器/调度器/RNG 状态）严格区分语义，避免误用。

### 改动 5-6：动作离散化两条路线立项

**路线 a：VQ + 自回归**（`Discretizer_modules.py`）：

```text
 动作 [B,16,7] ─► MLP 编码器 ─► z [B,16,64]
                    │
                    ▼
        VectorQuantizer（codebook 512×64）
          最近邻查表 → 量化 z_q + commitment loss
                    │
                    ▼
 TransformerActionPredictor（自回归）:
    cond(obs) 作 memory
    causal mask 逐 token 预测下一个动作码
    t1 → t2 → t3 → … → t16
```

**图注**：把连续动作离散化的第一条路线：MLP 把 7 维动作编码到 64 维，VQ 码本（512 项）最近邻量化成离散码；预测端是标准自回归 Transformer——观测条件作 memory、因果掩码保证不偷看未来，逐 token 生成 t1→t16 的动作码。

**路线 b：VQ-EMA + MaskGIT 式并行解码**（`VQEMA.py`）：

```text
 训练：
   动作 → VQ-EMA（EMA 更新码本，decay=0.99，防码本塌缩）
          → 目标码 indices [B,16]
   随机 mask 30% token → [v3][MASK][v1][MASK]…
   Transformer 编码器（+cond token 前置）并行预测被 mask 的码

 推理（迭代解码 5 步）：
   [M][M][M][M][M][M][M][M][M][M][M][M][M][M][M][M]
      → 全部 argmax → [p][p][p][p]…[p]     第 1 步全填
      → 再迭代 4 步精调（仍只更新不确定位置）
      → decode_tokens → 连续动作
```

**图注**：第二条离散化路线学 MaskGIT：训练时 VQ-EMA（指数滑动平均更新码本，防码本塌缩）给出目标码，随机 mask 30% 让编码器并行预测，无需因果掩码；推理从全 [MASK] 起步、5 步迭代解码，并行度远高于自回归。之后经线性层还原连续动作。

**路线 c：DiT 动作头**（`DiT.py`）：

```text
 动作 [B,16,7] ─► in_proj(7→768) + 可学习位置嵌入
 cond = 步嵌入(256) ⊕ obs_cond(1536)
   │
   ▼ ×12 层 TransformerBlock：
   ┌────────────────────────────────────────────┐
   │ AdaLayerNorm(cond→scale/shift) → 自注意力    │
   │ AdaLayerNorm → cross-attn(q=x, kv=cond      │
   │                tokens)   ← cond_token_mlp   │
   │                把 cond 投成 4 个条件 token    │
   │ AdaLayerNorm → MLP（DiT-Zero：末层零初始化，  │
   │                初始近似恒等，训练更稳）        │
   └────────────────────────────────────────────┘
   ▼
 out_proj → [B,16,7]
```

**图注**：DiT 路线把动作序列 token 化到 768 维，堆 12 层 Transformer：每层用 AdaLayerNorm（条件生成 scale/shift）调制三处归一化，中间可选交叉注意力关注由条件投影出的 4 个条件 token，MLP 末层按 DiT-Zero 零初始化保证初始近似恒等。是与 Swin-UNet 竞争的全注意力方案。

> 三条路线结果均未记录，最终都没能替代 Swin-UNet；代码全部保留在 `experiments/`。

### 改动 5-7：推理侧 DPM-Solver 加速

新增 `transformer_agent_DPM.py`：

```text
        DDPM（主链路）                    DPM-Solver++（变体）
 ────────────────────────          ─────────────────────────
 10 步逐步去噪                      20 步，每步解一个 ODE 段
 每步: 预测 ε → 后验采样             每步: scale_model_input → 预测
                                    → solver 单步更新
 成功率基准                          预留 v_prediction 开关
                                    （须与训练时预测类型一致）
                                   另配 ViT-B-32 视觉塔（低算力路线）
```

**图注**：推理加速变体：DDPM 把去噪当马尔可夫链逐步采样（主链路 10 步）；DPM-Solver++ 把去噪视为常微分方程，用解析解思想 20 步内完成更大跨度的更新，并预留 v_prediction 开关。该变体还配 ViT-B-32 视觉塔用于低算力推理，主链路未切换。

### 改动 5-8：清理归档

删除阶段 2/4 的临时文件：`ModalityFusioner_SwinT.py`、`low_data.py`、`prepare_data.py`、`diffusion_attention.py`、`look_data.py`——**"改 Swin 视觉"这条线正式关闭**，Swin 只保留在动作头。

### 结果

结果未单独记录（架构大版本），但它定义了此后所有实验的基座：**ViT-B-16 四路输入 + 门控融合（演进中）+ Swin-UNet 扩散头 + 两阶段训练**。

---

## 阶段 6：论文版本定稿（2026-05-31）——门控融合定型、成绩定档

**提交**：`a45158b feat: 论文版本`（22 个文件，+1991 / -85 行）

### 改动 6-1：模态融合三变体对比，选定 `gated_cross_attention`

阶段 5 方案 d 的交叉注意力继续细化出三个变体（当时以注释切换，阶段 8 配置化）。三张图放在一起看差异：

**变体 A：four_stream（双向交叉注意力，保留 4 路）**

```text
 vs_q = Attn(q=vs, kv=vds)        vds_q = Attn(q=vds, kv=vs)
 vs' = LN(vs + vs_q)              vds' = LN(vds + vds_q)
        （vg / vdg 分支对称）

 输出: concat(vs', vg', vds', vdg') = 784 token
 ✓ 4 路信息全保留      ✗ token 最多，Decoder 最贵
```

**图注**：最保守的交叉注意力用法：RGB↔Depth 双向注意力的结果只作为各自通路的残差修正，四路 token 全部保留拼接（784 个）。信息零损失，但解码器要处理最多的 token，且四路之间仍是"并列"而非"压缩"关系。

**变体 B：layer_scale（双向交叉注意力，压成 2 路，小尺度残差）**

```text
 vs_q = Attn(q=vs, kv=vds)        vds_q = Attn(q=vds, kv=vs)
 vs_fused = vs_q + vds_q                      ← 注意力结果直接相加
 vs' = LN(vs + vs_fused · layer_scale_vs)     ← layer_scale 初值 1e-5
        （vg / vdg 分支对称）

 输出: concat(vs', vg') = 392 token
 ✓ token 减半，残差温和注入   ✗ 没有原始 depth 直连通路
```

**图注**：激进压缩版：双向注意力的两路结果直接相加压成一路，再以初值 1e-5 的可学习 layer_scale 温和注入原 RGB 特征——训练起点几乎不改变特征，由训练决定注入多深。token 减半到 392，但原始 depth 特征没有直连通路，深度信息只能通过注意力间接进入。

**变体 C：gated（最终选定）**

```text
 vs_q = Attn(q=vs, kv=vds)          vds_q = Attn(q=vds, kv=vs)
 vs_fused = w·vs_q + (1-w)·vds_q                ← w 可学习，初值 0.5

 vs' = LayerNorm( vs                              ← 原始 RGB
                  + vs_fused · sigmoid(α)          ← 注意力通路门控
                  + vds      · sigmoid(β) )        ← depth 直连通路门控
      （α, β 可学习，初值 0 → sigmoid=0.5）

 输出: concat(vs', vg') = 392 token
 ✓ token 减半 + 注意力/直连两条通路各自可学习门控，
   网络自己决定"信 RGB 注意力多一点还是信 depth 原始特征多一点"
```

**图注**：最终方案：注意力结果按可学习 w 凸组合后走 sigmoid(α) 门控注入，原始 depth 特征另走 sigmoid(β) 门控直连注入，两通路叠加后 LayerNorm。与变体 B 同为 392 token，但多了可学习的 depth 直连通路；α、β 初值 0 使 sigmoid=0.5，两条通路起点均衡，网络自己学出 RGB/Depth 的依赖程度。

三变体一览：

| 变体 | token 数 | depth 直连 | 门控 | 结论 |
| --- | --- | --- | --- | --- |
| A four_stream | 784 | 有（自保留） | 无（固定残差） | 贵 |
| B layer_scale | 392 | 无 | 固定 1e-5 小尺度 | 温和但无直连 |
| C gated | 392 | 有 | 可学习 sigmoid ×2 | **选定** |

### 改动 6-2：配套工具链（为论文数据服务）

```text
 训练/评测 工具链全景：
 ┌──────────────────────────────────────────────────────┐
 │ benchmark_agent.py                                    │
 │   dummy obs → agent.step() ×200（预热 20）              │
 │   → 独立的推理性能基准（正式评测前先跑一遍）                │
 ├──────────────────────────────────────────────────────┤
 │ eval_calvin_with_time.py（306 行）                     │
 │   正式 rollout 评测 + StepTimer(CUDA Event 计时)         │
 │   → step 延迟 mean / P50 / P95 / 每秒步数               │
 │   + ResourceMonitor 后台线程 0.05s 采样                 │
 │   → CPU RSS、GPU allocated/reserved 均值和峰值           │
 ├──────────────────────────────────────────────────────┤
 │ training_second.py（387 行）二阶段训练独立脚本            │
 │ plot_result.py / show_data.py / test.py   画图/可视化/测试│
 │ *_ViT32.yaml                            低算力配置      │
 └──────────────────────────────────────────────────────┘
```

**图注**：论文定稿配套三层工具：正式评测前先用 dummy 观测跑 benchmark_agent 预热并建立推理基线；主评测器在 rollout 中用 CUDA Event 精确统计每次 model.step 的延迟分布（mean/P50/P95），后台线程 0.05 秒采样 CPU RSS 与 GPU 显存得到均值和峰值——成功率之外补齐了部署视角的性能数据。

### 改动 6-3：GPTAgent 推理时序（复用动作 + 观测队列）

```text
 每个环境步:
   obs ──► 预处理 ──► 压入 4 个观测队列（rgb/depth × static/gripper）
   │
   ├─ action_output_num != 0 ──► 直接取 self.action[num + obs_horizon - 1]
   │                              （复用上次扩散采样的动作序列）
   │
   └─ action_output_num == 0 ──► 触发一次完整采样：
         队列取 2 帧观测 ──► 语言 tokenize → ViT-L-14 encode_text
              ──► ModalityFusioner ──► obs_cond
              ──► naction ~ N(0,1) [1,16,7]
              ──► DDPM 10 步去噪 ──► self.action
   │
   ▼
 夹爪维二值化（>0 → 1，否则 -1）→ 前 6 维 × speed_factor → 返回

 每 9 步（action_horizon=9）重新采样一次；reset() 清空所有队列
```

**图注**：推理用"一次采样、多步复用"的节奏控制算力：每步观测入四个队列维持 2 帧滑窗，仅当动作计数器归零（每 9 环境步）才触发完整链路——语言编码、融合、10 步去噪；其余 8 步直接从上次生成的 16 步动作序列中按位取用。夹爪维度输出前二值化为 ±1，前 6 维乘 speed_factor 微调速度。

### 结果（⚠ 归属修正：此为 RoboBERT 原论文成绩，非 SwinRobo 实测）

> **修正记录**：本节两张表来自 README，但经 git 追溯，它们是 2025-03-19 baseline 提交时就带着进仓库的——当时 README 自述为 "the official implementation of RoboBERT"，表中行名为 RoboBERT(Ours)。即 **4.52 / 3.79 是 RoboBERT 原论文（arXiv 2502.07837）的公开成绩**（baseline 时期旧方法），后续 README 重构未更新表格。SwinRobo 重写后仓库内有记录的实测数字只有 2025-06-06 commit 信息中的 Avg Len 4.23。

**CALVIN ABCD → D（RoboBERT 原论文）**：

| Method | Pretraining | 1 | 2 | 3 | 4 | 5 | Avg Len |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| HULC | N | 0.889 | 0.733 | 0.587 | 0.475 | 0.383 | 3.06 |
| RoboFlamingo | Y | 0.964 | 0.896 | 0.824 | 0.740 | 0.660 | 4.08 |
| DeeR | Y | 0.982 | 0.902 | 0.821 | 0.759 | 0.670 | 4.13 |
| GR-1 | Y | 0.949 | 0.896 | 0.844 | 0.789 | 0.731 | 4.21 |
| MoDE (with pretraining) | Y | 0.971 | 0.925 | 0.879 | 0.835 | 0.779 | 4.39 |
| RoboBERT（原论文，非 SwinRobo） | N | **0.988** | **0.952** | **0.911** | **0.865** | **0.809** | **4.52** |

**CALVIN ABC → D（RoboBERT 原论文）**：

| Method | Pretraining | 1 | 2 | 3 | 4 | 5 | Avg Len |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboFlamingo | Y | 0.824 | 0.619 | 0.466 | 0.331 | 0.235 | 2.47 |
| DeeR | Y | 0.862 | 0.701 | 0.518 | 0.415 | 0.304 | 2.82 |
| GR-1 | Y | 0.854 | 0.712 | 0.596 | 0.497 | 0.401 | 3.06 |
| 3D Diffuser Actor | N | 0.922 | 0.787 | 0.639 | 0.512 | 0.412 | 3.27 |
| MoDE (without pretraining) | N | 0.915 | 0.792 | 0.673 | 0.558 | 0.453 | 3.39 |
| RoboBERT（原论文，非 SwinRobo） | N | **0.953** | **0.857** | **0.754** | **0.663** | **0.562** | **3.79** |

原论文中该方法为两个基准上无预训练方法中的最优。**SwinRobo 自身的完整成绩待补录**（评测脚本与协议已就绪，见附录 D.4）。

---

## 阶段 7：代码库重组（2026-06-18）

**提交**：`a4347a7 refactor: reorganize DDP training codebase`

纯工程整理，不改模型。目录结构从"一个 DDP_training 大目录"分层：

```text
        改动前                              改动后
 ──────────────────────            ──────────────────────────────
 my_models/DDP_training/           my_models/DDP_training/
   ├─ config/                        ├─ configs/train/        ← YAML
   ├─ calvin_data/                   ├─ datasets/calvin/      ← 数据
   ├─ ModalityFusioner.py 等         ├─ models/…              ← 模型
   ├─ VQEMA.py / Discretizer…        ├─ experiments/          ← 实验
   ├─ AdaGN_Attention.py …           ├─ docs/change.md        ← 存档
   └─ training*.py …                 └─ (inference/runners)   ← 主链路
```

**图注**：把扁平的 DDP_training 大目录按职责分层：YAML 进 configs、数据进 datasets、模型进 models、实验代码进 experiments、历史存档进 docs，训练与推理入口独立成 runners/inference。此后"主链路"与"实验"边界清晰，为后续 fusion_mode 重构和顶层包化铺路。

---

## 阶段 8：fusion_mode 可配置化（2026-08-27）

**提交**：`ff8aa71 refactor: make modality fusion configurable`

### 改动 8-1：注释切换 → 运行时配置

阶段 6 的三个变体是"改代码换方案"，这次变成配置项：

```text
        改动前                                改动后
 ──────────────────────────        ─────────────────────────────────
 ModalityFusioner.py 里             单一类 + fusion_mode 分支：
   4~5 个类定义，                      ┌──────────────────────────┐
   用/不用哪个靠注释，                    │ fusion_mode =            │
   切换 = 改代码 + 重启                   │  rgb_only                │
                                       │  direct_concat           │
                                       │  cross_attention_        │
                                       │    four_stream           │
                                       │  cross_attention_        │
                                       │    layer_scale           │
                                       │  gated_cross_attention   │
                                       │    (DEFAULT)             │
                                       └──────────────────────────┘
 切换 = 改一行 YAML，不改代码
```

**图注**：把历史方案的存档方式从"注释掉的多个类定义"重构为单一类内的 `fusion_mode` 分支，五种模式正对应五个历史方案（含 rgb_only 消融基线与 depth cat）。做融合消融从"改代码+重启"变成"改一行 YAML"，实验迭代成本大幅下降。

### 改动 8-2：checkpoint 记录并强校验 fusion_mode

防止"新代码 + 旧权重"或"换模式加载"的静默错配：

```text
 resolve_fusion_mode(显式参数, checkpoint) 的优先级与校验：

   checkpoint 里记录的 fusion_mode ──┐
   命令行/YAML 显式指定的 fusion_mode ──┤
                                     ▼
        ┌────────────────────────────────────────┐
        │ 1. 显式指定了 且 ≠ checkpoint 记录        │
        │      ──► 直接 ValueError 报错            │
        │ 2. 只指定了显式参数 ──► 用它              │
        │ 3. 只有权重记录     ──► 用权重记录          │
        │ 4. 都没有           ──► 默认 gated       │
        └────────────────────────────────────────┘

   checkpoint 保存内容新增:  'fusion_mode': args.fusion_mode
```

**图注**：checkpoint 保存时写入 fusion_mode，加载时三方仲裁：显式指定与权重记录不一致直接报错；仅有权重记录则沿用；两者皆无回落默认 gated。这条规则杜绝了"拿 A 模式的权重去喂 B 模式的网络结构"这类静默错配——权重能加载但行为全错的最难查问题。

### 改动 8-3：全链路暴露参数

所有 YAML 加 `fusion_mode` 字段；`train.py`、`transformer_agent.py`、`transformer_agent_DPM.py`、两个评测脚本加 `--fusion_mode` 参数。做融合消融**不用改代码，改一行 YAML 即可**。

---

## 阶段 9：三连修复与包结构定稿（2026-08-28）

### 提交 1：`cb2159c fix: align vision preprocessing and freezing`

**改动 9-1：视觉冻结策略精确化**——新增 `configure_vision_encoder_trainability`：

```text
        改动前                          改动后
 ──────────────────────        ─────────────────────────────────
 手工指定哪些参数 trainable       configure_vision_encoder_
 （散落在训练脚本里）               trainability(trainable_last_n_blocks=1)

                               CLIP ViT-B-16 共 12 个 transformer block:
                               ┌──────────────┐
                               │ block  1~11   │ ← requires_grad_(False)
                               │ block   12    │ ← requires_grad_(True)
                               └──────────────┘
                               + 结构校验：编码器必须暴露
                                 transformer.resblocks，否则 TypeError
                               + rgb_only / 双塔 两种布局自动适配
                                 （共享权重时自动去重，只冻结一次）
```

**图注**：把散落在训练脚本里的手工冻结逻辑收进统一接口：按 `trainable_last_n_blocks` 从尾部解冻——当前 N=1，即 CLIP ViT-B-16 的 12 个 block 中 11 个冻结、最后 1 个参与训练。接口同时校验编码器结构（必须有 resblocks），并自动处理共享权重双塔的去重冻结。

**改动 9-2**：Dataset 图像预处理与训练目标对齐修正。

### 提交 2：`96378ea perf: reduce dataset worker resource usage`

**改动 9-3：数据加载瘦身**：

```text
        改动前                               改动后
 ────────────────────────────      ─────────────────────────────────
 __getitem__ 每次打开 npz            _load_image_frame(frame_idx)
   读全字段                            按需只读 4 路图像字段
   （rel_actions 也从 npz 读）              │
                                        动作走独立缓存：
                                        sparate_action_data.py 预先把
                                        rel_actions 抽成 pickle
                                        dataset_wo_image_D_D.pkl
                                             │
                                        worker 不再反复解压 npz，
                                        内存占用与 CPU 开销显著下降
```

**图注**：数据加载分两条路瘦身：图像改为按需逐帧读 npz（`_load_image_frame` 只取 4 路图像字段）；动作则完全脱离 npz——由 `sparate_action_data.py` 预先把全部 rel_actions 抽成 pickle 缓存，训练时直接查字典。DataLoader worker 不再重复解压大文件，内存与 CPU 开销显著下降。

### 提交 3：`2dd6541 refactor: promote SwinModel to top-level package`

**改动 9-4：包结构定稿**：

```text
 my_models/DDP_training/   ──►   SwinModel/            ← 提升为顶层包
                                   ├─ configs/train/
                                   ├─ datasets/calvin/
                                   ├─ models/{fusion,diffusion,common}
                                   ├─ runners/train.py
                                   ├─ inference/
                                   ├─ experiments/
                                   ├─ legacy/
                                   └─ docs/change.md
 全部导入路径改为 SwinModel.xxx
 新增 run_train.bat（Windows 一键两阶段）/ train.sh
```

**图注**：项目结构定稿：DDP_training 提升为顶层包 SwinModel，七个子目录各司其职（配置/数据/模型/训练/推理/实验/存档），导入路径统一为 `SwinModel.xxx`，并补上 Windows/Linux 的一键两阶段启动脚本。至此代码库形态与当前仓库一致。

---

## 阶段 10：整理 TODO（2026-09-03）

**提交**：`2c3003d add TODO`

删除 `plot_result.py`；新增 `TODO.md`，4 个研究方向各配一张示意图：

### 方向 1：扩散阶段感知的 RGB-D 动态路由

现状是全局标量门控（所有样本、所有空间位置、所有扩散步共用）：

```text
 现状（gated_cross_attention）              目标（动态路由）
 ───────────────────────────            ─────────────────────────────
 vs' = vs + fused·sigmoid(α)            gate = Router(
 + vds·sigmoid(β)                          语言, 扩散步 t,
                                           RGB 质量, Depth 质量,
 α、β 是全局标量，                            当前 Swin 层号 l)
 一次训练后固定
                                        condition_l =
                                          gate_rgb(l,t) · rgb_feature
                                        + gate_depth(l,t) · depth_feature

 核心假设：
   去噪早期（t 大）──► 更需要语言+RGB 语义，决定动作大方向
   去噪后期（t 小）──► 更需要 Depth 几何，修正接触位置与精细运动
   Depth 缺失/噪声大 ──► Router 自动降低 Depth 权重
 配套训练：随机模态丢弃、深度空洞/噪声、RGB 模糊/亮度扰动、跨模态一致性约束
```

**图注**：现状的门控 α/β 是训练后即固定的全局标量；目标是换成 Router 网络，输入语言、扩散步、模态质量与当前层号，动态输出每层的 RGB/Depth 权重。假设去噪早期靠语言+RGB 定大方向、后期靠 Depth 精修接触，还需配套模态丢弃与扰动训练让 Router 学会降权坏模态。

### 方向 2：几何对齐的双相机融合

现状是两相机各自融合、最后 token 拼接，没有空间对应关系：

```text
 现状                                     目标
 ─────────────────────                  ─────────────────────────────
 static token ─┐                        static RGB-D patch ──► 世界坐标 xyz
 gripper token ┊ 各自融合，                gripper RGB-D patch ──► 世界坐标 xyz
               ┊ 最后 concat                     （利用 Depth + 内外参 + 机器人状态）
               ┊                                │
               └── 没有任何空间对应        只在 3D 位置接近的 token 之间
                                            做 cross-attention：
                                              static token ←→ gripper token
                                            + 语言选择任务相关区域：
                                              "open drawer" → 关注抽屉把手附近
                                            + 未来夹爪轨迹自动生成"交互区域"弱标签

 与 DRACO 的区别（Depth→点云不够新）：
   跨相机 3D 对应 + 语言条件 + 未来交互区域监督
```

**图注**：现状的两相机各自融合后仅 token 拼接，模型并不知道 static 与 gripper 的哪些 token 在看同一处场景。目标用深度图与相机内外参把两侧 patch 投到统一世界坐标，只对空间邻近的 token 做跨相机注意力，并用语言选交互区域、未来夹爪轨迹自动生成弱标签——三点组合区别于已有的 DRACO。

### 方向 3：结构化 7D 动作生成

现状把 7 维动作等价地做高斯扩散：

```text
 现状                                     目标（分头生成）
 ─────────────────────                  ─────────────────────────────
 [x,y,z,roll,pitch,yaw,gripper]         translation [x,y,z]:
        │                                   连续 diffusion / flow
   全部加同一种                              rotation [r,p,y]:
   高斯噪声 + 同一个 ε 预测头                    Lie algebra / geodesic loss
        │                                   gripper [g]:
   问题：夹爪近似二值事件                      二分类 BCE head
   却被加连续噪声；
   欧拉角周期性被忽略
                                        总损失:
                                        L = λ_pos·L_diffusion_pos
                                          + λ_rot·L_rotation
                                          + λ_grip·BCE(gripper)
```

**图注**：7 维动作三种性质被等价对待：夹爪是近似二值事件却加连续高斯噪声，欧拉角的 SO(3) 周期性被欧氏 MSE 抹掉。目标是按物理性质分头：平移保持连续扩散、旋转用李代数/测地线损失、夹爪改二分类 BCE，三路损失加权求和，比 VQ 离散化更贴合机械臂动作结构。

### 方向 4：动作-未来视觉一致性

```text
 现状：只拟合当前动作统计                     目标：额外监督"动作会如何改变场景"
 ─────────────────────                  ─────────────────────────────
 obs(t) + language                      训练时额外读取 t+7 或 t+15 的 RGB-D
   │                                       │
   ▼                                       ▼
 扩散 ──► 动作 [16,7]                    current RGB-D + predicted actions
 MSE(noise_pred, noise)                    ──► 预测未来视觉 latent
                                              │
                                        监督目标 = 冻结视觉编码器(t+7/t+15) 的特征
                                        L = L_diffusion + λ_future·L_future_feature

 推理时删除辅助 head —— 零延迟开销
 对推、拉、开抽屉、移动物体等接触类任务尤其合理
```

**图注**：现有损失只约束"动作数值拟合"。目标是训练时加辅助头：用当前观测与预测动作去预测 t+7/t+15 的视觉 latent，监督信号来自冻结视觉编码器——迫使模型理解"动作会让场景变成什么样"，而非只记动作统计。推理时删掉辅助头，不增加任何延迟。

### 方向 5：GUI 需求

CALVIN 仿真环境下的动作选择按钮界面，点击后由模型执行。

---

## 附录 A：编年成绩与结论汇总

| 时间 | 改动 | 效果 | 状态 |
| --- | --- | --- | --- |
| 2025-03-19 | RoboBERT baseline 建库（ViT-B-32 + BERT 8 token + UNet1D） | 未记录 | 参照系 |
| 2025-04-03 | 语言 BERT → XLNet | **很差** | ❌ 弃用 |
| 2025-04-18 | 视觉 ViT → Swin tiny | **没什么用** | ❌ 弃用（想法转移到动作头） |
| 2025-04-30 | 语言 BERT → CLIP ViT-L-14（16 token→1 全局向量） | **很好** | ✅ 固定 |
| 2025-06-06 | 视觉 ViT-B-32 → ViT-B-16（98→392 token） | **提高，Avg Len 4.23** | ✅ 固定 |
| 2025-10-16 | Swin-UNet 动作头 + Depth 四路输入 + 两阶段训练 + DiT/VQ/GLSA/DPM-Solver 实验 | 未记录（架构大版本） | ✅ 动作头/depth/两阶段进入主链路 |
| 2026-05-31 | 门控交叉注意力定型 + 评测工具链 | 成绩未记录（README 中 4.52/3.79 为 RoboBERT 原论文成绩，非 SwinRobo） | ✅ 方法定稿 |
| 2026-08-27 | fusion_mode 配置化 + checkpoint 强校验 | 工程收益 | ✅ |
| 2026-08-28 | 视觉冻结策略修复 + worker 优化 + SwinModel 顶层包 | 工程收益 | ✅ |

**三条核心选型结论**（由阶段 1-4 的成对实验得出）：

1. 语言编码器：图文对齐的 CLIP 文本塔 ≫ 通用 NLP 模型（BERT/XLNet）——XLNet 甚至差于 BERT。
2. 视觉编码器：CLIP 对齐预训练的含金量 > 主干结构（Swin 换 ViT 无收益，B/32 升 B/16 有收益）。
3. Swin 的正确用法不在视觉塔，而在**动作序列的窗口注意力**（Swin-UNet 扩散头）。

**结果缺口**（代码在、数字无，建议补录）：AdaGN、GLSA、DiT vs Swin-UNet、VQ 自回归、MaskBit-EMA、DPM-Solver 成功率/延迟、难样本重放、Core-Set、fusion 五模式消融对照。

---

## 附录 B：最终模型全貌（截至 2026-09）

```text
                         ┌──────────────────────────────────────────────┐
   rgb_static  (B,T,3,224,224) ─┐                                       │
   rgb_gripper (B,T,3,224,224) ─┤ shared CLIP ViT-B-16 (output_tokens)  │
   depth_static(B,T,3,224,224) ─┤ RGB 与 Depth 共享同一份权重             │
   depth_gripper(B,T,3,224,224)─┘  （各 [B*T, 196, 768] token）          │
                                        │                               │
              ┌──────────────────────────────────────────┐              │
              │  gated_cross_attention                    │             │
              │  vs ←→ vds / vg ←→ vdg 双向交叉注意力        │             │
              │  w·vs_q+(1-w)·vds_q （w 可学习）            │             │
              │  + sigmoid(α/β) 门控注入注意力与 depth 直连   │             │
              │  4 路 → 2 路 ──► 392 token                 │             │
              └──────────────────────────────────────────┘              │
                                        ▼ 位置编码                      │
              ┌──────────────────────────────────────────┐              │
              │  TransformerDecoder ×2 (nhead=8)          │              │
              │  tgt = 语言 1 token ◄── CLIP ViT-L-14      │              │
              │         encode_text（离线编码，随机抽句）     │              │
              └──────────────────────────────────────────┘              │
                                        ▼ 1D 全局 MaxPool                │
                              obs_cond [B, 2×768=1536]                  │
                                        │                               │
              ┌──────────────────────────────────────────┐              │
              │  ConditionalSwinUnet1D                    │             │
              │  1D shifted-window attention UNet          │             │
              │  dims [256,512,1024]，depths [2,2,2]+1     │             │
              │  heads [4,8,16]，window 8，drop_path 0.1    │             │
              │  条件 = step emb(256) ⊕ obs_cond (1536)     │             │
              │  每块 4 路 scale/shift（attn 前 + MLP 前）    │             │
              └──────────────────────────────────────────┘              │
                                        ▼                               │
              DDPM：cosine，10 train steps，ε 预测，MSE loss              │
              动作 [B, 16, 7]：xyz(3) + 欧拉角(3) + 夹爪(1)                │
```

**图注**：最终形态的四段流水线：四路模态（RGB/Depth × 双相机）共享一份 CLIP ViT-B-16 编码；gated 交叉注意力把 4 路 784 token 压成 2 路 392 token；语言 token 作 tgt 的 2 层解码器聚合出 1536 维条件；ConditionalSwinUnet1D 在该条件下对 16×7 动作做 10 步 DDPM 去噪。推理侧每 9 环境步采样一次、中间复用。

---

## 附录 C：文件索引

| 路径 | 内容 |
| --- | --- |
| `SwinModel/runners/train.py` | 主训练程序（Fabric DDP、两阶段、断点恢复） |
| `SwinModel/models/fusion/ModalityFusioner.py` | 5 种 fusion_mode 的模态融合 + DiffusionActionModel |
| `SwinModel/models/diffusion/diffusion_modules_Swin.py` | 最终动作头 ConditionalSwinUnet1D |
| `SwinModel/models/diffusion/diffusion_modules.py` | baseline 动作头 ConditionalUnet1D（保留可切换） |
| `SwinModel/models/diffusion/DiT.py` | ConditionalDiT1D（AdaLayerNorm + cross-attn，未进主链路） |
| `SwinModel/datasets/calvin/data_random.py` | CalvinDataset（语言离线编码、深度读入、增强编排） |
| `SwinModel/datasets/calvin/data_enhence.py` | 13 个序列一致数据增强模块 |
| `SwinModel/inference/transformer_agent.py` | GPTAgent 推理（DDPM 10 步） |
| `SwinModel/inference/transformer_agent_DPM.py` | DPM-Solver++ 推理变体（ViT-B-32 配置） |
| `SwinModel/docs/change.md` | 融合方案四阶段演进的代码存档（单一模态→cat→add→交叉注意力） |
| `SwinModel/experiments/` | VQEMA、Discretizer、GLSA、AdaGN 等未进主链路的实验 |
| `SwinModel/legacy/` | 旧训练脚本（EMA、fp16、难样本重放、Core-Set） |
| `evaluation_calvin.py` | 标准成功率评测（1000 序列） |
| `eval_calvin_with_time.py` | 延迟（P50/P95）与 CPU/GPU 内存评测 |
| `sparate_action_data.py` | 动作缓存生成（训练提速） |
| `TODO.md` | 4 个后续研究方向 + GUI 需求 |

---

## 附录 D：超参与调参流程

> 本附录整理当前代码中实际生效的超参体系、配置覆盖机制、两阶段差异、调参与评测的完整操作循环，以及已知的调参坑。

### D.1 配置加载与覆盖机制

`train.py` 的参数有 CLI 与 YAML 两个入口，覆盖规则并不对称：

```text
 配置解析流程（runners/train.py）：

 parser 定义全部参数（含默认值）
        │
        ├─ defaults = parser.parse_args([])      ← 纯默认值快照
        ├─ args     = parser.parse_args()        ← 实际命令行结果
        │
        ▼
 若指定 --config：
   读 YAML → 逐键覆盖，但仅当
   "当前值 == 默认值" 才写入
        │
        ▼
 效果优先级：
   CLI 显式指定的值  >  YAML 值  >  argparse 默认值
   （YAML 永远覆盖不了已被 CLI 改过的字段）
```

**图注**：配置走"argparse 默认值 → YAML → CLI"三级：YAML 只覆盖仍处于默认值的字段，CLI 显式指定过的字段 YAML 动不了。这个设计让"命令行临时实验"永远压过配置文件，但也意味着想全量用 YAML 时不能在命令行顺手改别的参数。

### D.2 学习率调度

```text
 optimizer = AdamW(lr=2e-5, weight_decay=1e-6)   ← 硬编码，YAML 的 lr/wd 不生效
        │
        ▼
 num_training_steps_total = len(dataloader) × num_epochs
        │
        ▼
 LR
 2e-5 ─            ┌────────────╮
      │            │             ╰─╮
      │           ╱                ╰──  cosine 衰减
      │          ╱
   0  └─────────┘
      0      500 steps            num_training_steps_total
          └─ warmup ─┘└──────── cosine ────────┘
      scheduler: diffusers get_scheduler("cosine")
      warmup 默认 500 步（--num_warmup_steps）
```

**图注**：学习率固定 2e-5、weight_decay 固定 1e-6（优化器构造处硬编码，YAML 同名字段暂不生效）；调度为 500 步线性 warmup 后 cosine 衰减到训练总步数。恢复训练时若 checkpoint 里存有调度器元信息（名称/步数），会按记录重建调度器，否则从头重跑 schedule 并打 WARN。

### D.3 两阶段超参对照

```text
                first 阶段            second 阶段          ViT32 变体(second)
 ─────────────────────────────────────────────────────────────────────────
 batch_size        32                    8                    16
 num_epochs        15                    15                   10
 obs_horizon        2                    2                     4
 视觉塔          ViT-B-16              ViT-B-16              ViT-B-32
 视觉冻结        只解冻最后 1 块          全参微调               全参微调
 语言集合         仅任务名模板            模板 ∪ 人工标注          模板 ∪ 人工标注
 checkpoint      无                    必须指向 first 产物     必须指向 first 产物
 随机种子         seed_everything(416)  416 + bias 100        416 + bias 100
 mixup           关                    仅 ABC_D 数据集开        仅 ABC_D 数据集开
 precision       16-mixed              16-mixed               16-mixed
```

**图注**：两阶段的超参差异不只是"换个语言"：batch 从 32 降到 8（全参微调显存更大）、种子加 100 偏移避免两阶段数据增强序列相同、mixup 只在 ABC_D 数据集的二阶段开启。ViT32 变体展示了另一条调参思路——把 obs_horizon 升到 4 换取更长时序上下文，用更小的视觉塔换取算力平衡。

### D.4 从改配置到出成绩：一次完整实验的循环

```text
 ┌── ① 改配置 ────────────────────────────────────────────────┐
 │ configs/train/D_Swin_MultiModlity_first.yaml / _second.yaml │
 │ 改 fusion_mode / batch_size / num_epochs / 数据集 dataset_name│
 └──────────────────────────┬─────────────────────────────────┘
                            ▼
 ┌── ② 训练 ──────────────────────────────────────────────────┐
 │ bash train.sh / run_train.bat：                              │
 │   first → ckpt_D_D/best_model-first-D_D-Swin.pt             │
 │   second（读 first 权重）→ best_model-second-D_D-Swin.pt     │
 │ TensorBoard: log_D_D/{first,second}-{save_name}-{时间戳}/     │
 └──────────────────────────┬─────────────────────────────────┘
                            ▼
 ┌── ③ 评测 ──────────────────────────────────────────────────┐
 │ python evaluation_calvin.py --ckpt_path … --speed_factor 1.0 │
 │   1000 序列 → 1~5 连续成功率 + 各任务成功率                    │
 │ python eval_calvin_with_time.py --num_sequences 100          │
 │   → step 延迟 P50/P95 + CPU/GPU 内存（性能回归用）             │
 └──────────────────────────┬─────────────────────────────────┘
                            ▼
 ┌── ④ 记录与迭代 ─────────────────────────────────────────────┐
 │ 对比 epoch_loss 曲线与成功率 → 回到 ① 调下一组                 │
 └────────────────────────────────────────────────────────────┘
```

**图注**：标准实验循环四步：改 YAML → 一键两阶段训练（best checkpoint 按"epoch 平均 loss 创新低"落盘）→ 双评测（成功率看 evaluation_calvin 的 1000 序列，性能看 eval_with_time 的小规模延迟/内存）→ 对照 TensorBoard 的 epoch_loss 曲线与任务级成功率表决定下一步。评测从仓库根目录跑、训练从 SwinModel 目录跑，路径约定不能混。

### D.5 断点恢复流程

```text
        checkpoint（阶段衔接）            continue_ckpt（断点恢复）
 ─────────────────────────────    ─────────────────────────────────
 只取 model_state_dict             model_state_dict
 strict=False 加载                  optimizer_state_dict
 （fresh 优化器/调度器）             lr_scheduler_state_dict
                                   epoch / global_step / best_loss
                                   rng_state（python/numpy/torch/CUDA）
                                   scheduler 元信息（名称/warmup/总步数）
                                   fusion_mode（强校验）
                                            │
                                            ▼
                                   从 epoch+1 继续；
                                   start_batch_idx 有记录但默认忽略
                                   （WARN：batch 级断点未实现，按 epoch 恢复）
```

**图注**：两种加载语义严格分开：`checkpoint` 只抽模型权重，用于二阶段初始化，优化器从零开始；`continue_ckpt` 恢复全套训练状态（优化器动量、LR 进度、epoch、best loss、四路 RNG），保证续训与不中断近似等价。注意 last checkpoint 的保存调用当前被注释，恢复用的是最近一次 best 落盘，可能丢最后一个 epoch 的进度。

### D.6 评测侧可调参数

```text
 evaluation_calvin.py / eval_calvin_with_time.py 的调节旋钮：

 ┌────────────────────┬───────────────┬─────────────────────────────┐
 │ 参数                │ 默认           │ 作用                        │
 ├────────────────────┼───────────────┼─────────────────────────────┤
 │ --ckpt_path        │ （旧盘路径）    │ 待评测权重                    │
 │ --fusion_mode      │ None→权重记录   │ 不指定则读 checkpoint 并校验    │
 │ --speed_factor     │ 1.0            │ 前 6 维动作缩放（模拟慢速执行） │
 │ --num_sequences    │ 1000 / 100     │ 评测序列数（时间版默认 100）    │
 │ --ep_len           │ 360            │ 单子任务最大环境步             │
 │ num_diffusion_iters│ 10（写死在agent）│ 去噪步数，影响延迟与成功率     │
 └────────────────────┴───────────────┴─────────────────────────────┘
```

**图注**：评测侧的旋钮分两类：影响成绩语义的（序列数、单任务步长、去噪步数）和影响执行风格的（speed_factor 缩放平移/旋转速度，用于真实机器人慢速部署的等价测试）。`--fusion_mode` 不指定时读权重记录，所以换 checkpoint 评测通常零参数。跑正式成功率用满 1000 序列，性能回归用时间版的 100 序列即可。

### D.7 已知的调参坑

```text
 ① YAML 的 lr / weight_decay 不生效
    └─ 优化器硬编码 2e-5 / 1e-6；改 YAML 无效，要改 train.py

 ② argparse 的 type=bool 陷阱
    └─ --mixup_enabled False 实际会解析成 True（非空字符串均为真），
       关开关只能靠 YAML 覆盖机制

 ③ dataset_name 与动作缓存必须配套
    └─ 换 ABC_D / ABCD_D / D_D 时：
       dataset_name、checkpoint 路径、dataset_wo_image_*.pkl 三者要一起换，
       且 config_path.json 两个路径必须以 / 结尾（字符串直接拼接）

 ④ YAML 文件名里的 ABC/ABCD/D 不决定数据集
    └─ 真正生效的是 YAML 内的 dataset_name 字段

 ⑤ action_horizon 两处含义不同
    ── YAML 的 action_horizon=7 ≈ 动作维度（训练侧未真正使用）
    ── GPTAgent 的 action_horizon=9 = 动作复用周期（每 9 步重采样）
       改 YAML 的 action_horizon 不会影响推理节奏

 ⑥ 训练 shuffle 默认 False
    └─ 样本按任务连续排列，shuffle=False 时批次内任务单一，
       若要打散需显式开 shuffle 或依赖两阶段各自的数据编排

 ⑦ last checkpoint 保存被注释
    └─ continue_ckpt 恢复的是最近 best，最后不满一个 epoch 的进度会丢
```

**图注**：七个实际踩过或代码里可见的坑：两个"配置写了但不生效"（lr/wd、type=bool）、两个数据集配套问题（缓存与路径斜杠、文件名误导）、两个语义易混点（action_horizon 双义、shuffle 默认关）、一个恢复精度限制（last 不落盘）。改超参前先过一遍这张清单，能省掉大部分"训练跑完了才发现配置没吃进去"的返工。

---

## 附录 E：数据增强模块详解

> `data_enhence.py` 共 13 个自研/改造模块。设计上贯穿两条原则：**序列一致性**（同一时间窗的 obs 帧共享同一次随机参数，避免逐帧独立扰动破坏时序）与**颜色保护**（色块类任务的颜色判别信息不被增广破坏）。本附录逐个模块画图说明，并给出当前的启用状态。

### E.0 当前实际编排（data_random.py 中的流水线）

```text
 __getitem__ 内每个样本的增强流水线：

 帧 t 图像 ──► 深拷贝保存原图 ori
    │
    ▼
 ① MySequenceColorJitter.ex        ← 同一样本所有帧共用同一组参数
    │                                （亮度/对比度/饱和度/色相 各 ±0.4）
    ▼
 ② KeepCriticalColor.recover       ← 用原图 HSV 掩码把关键色像素
    │                                从原图贴回增强图（"all"=红/粉/蓝）
    ▼
 ③ AddPepperNoise(SNR 0.95, p=0.8) ← 椒盐噪声（depth 也走这步）
    │
    ▼
 ④ CLIP image_processor            ← resize/normalize，RGB 与 depth 相同

 批级：my_mixup（仅 second 阶段 + ABC_D 数据集）在 DataLoader 之后执行
```

**图注**：RGB 的增强链是"抖动→颜色恢复→椒盐噪声"三步：先故意打乱颜色制造多样性，再用原图掩码把色块颜色补回来，最后叠加传感器式噪声。深度图只走第③步噪声和第④步预处理，色彩类操作全部跳过。批级的 mixup 与逐帧增强相互独立。

### E.1 MySequenceColorJitter——序列一致色彩抖动（启用）

```text
 标准 ColorJitter（逐帧独立）          MySequenceColorJitter（本项目）
 ────────────────────────────      ─────────────────────────────────
 帧1: 独立抽 b1,c1,s1,h1             set_params()（每样本调用一次）:
 帧2: 独立抽 b2,c2,s2,h2               ① 抽一组 b,c,s,h
      （相邻帧颜色"闪烁"！）              ② randperm(4) 决定四种
                                         色彩操作的执行顺序
                                     ex(帧)（逐帧调用）:
                                       所有帧复用同一组参数、同一顺序
```

**图注**：与逐帧独立的 ColorJitter 的本质区别在参数抽取时机：每个样本只在 `set_params` 抽一次（因子 + 操作顺序），后续 `ex` 对 obs_horizon 内所有帧复用。这样相邻帧颜色同步变化，不会出现"帧1偏亮、帧2偏暗"的伪时序信号——这是 CLIP 动作预测任务里逐帧增广做不到的关键点。

### E.2 KeepCriticalColor——关键色恢复（启用）

```text
 ori 原图 ──► RGB→HSV ──► inRange(色域区间) ──► mask [H,W]
             （内置色域: red 两段跨 0/180 环、
               pink 140~160、blue 100~120、"all"=三者并集）
 aug 增强图 ─────────────────────────────────────┐
                                                 ▼
 recovered = (mask & ori) + ((255 - mask) & aug)
     掩码内像素 → 原样取自原图（颜色保真）
     掩码外像素 → 取自增强图（抖动保留）
```

**图注**：用 HSV 颜色空间对原图做阈值分割生成掩码，把红/粉/蓝色块像素从原图"贴回"已抖动的图像——抖动的多样性保留在背景与非关键区域，色块本身的判别颜色一像素不动。`move slider right` 等无色块任务也执行（掩码近似全零，等价于不恢复），代价只是一次 HSV 变换。

### E.3 AddPepperNoise——椒盐噪声（启用）

```text
 以 p=0.8 概率触发，SNR=0.95：
 每像素掷骰子 ──► [ 95% 保持原值 │ 2.5% → 255(盐) │ 2.5% → 0(椒) ]
 作用对象：RGB×2 + Depth×2（当前唯一作用于深度图的增强）
```

**图注**：模拟相机坏点与传输噪声的像素级扰动：掩码按信噪比 0.95 生成，一半概率置白一半置黑。它是四路输入里唯一同时作用于 RGB 和 Depth 的增强——给深度图保留噪声鲁棒性，同时不引入色彩类操作破坏几何语义。

### E.4 几何类（6 个，当前全部注释，备用库）

```text
 单帧独立版                          序列一致版（set_params/ex 两段式）
 ──────────────────────            ─────────────────────────────────────
 AddResizeCrop                      MySequenceRanResizedCrop
   (scale 0.85~1, p=0.5)              (scale 0.85~1；i,j,h,w 一次抽取，
 AddRotation                           10 次重试，失败兜底中心裁剪)
   (±max_angle, p=0.5)              MySequenceAffine
 AddAffine                            (平移 ±10%；NEAREST 插值；
   (平移 ±10%, p=0.5)                   fill 用随机 RGB 颜色)

                                   MyRandomTranslation
                                     (平移 ±15%；边缘循环填充
                                      wrap-around，不出现黑边)
```

**图注**：几何类分两代：早期的单帧独立版直接包一层 torchvision 概率触发；后来重写成序列一致版——裁剪框、仿射参数、平移量每样本抽一次帧间共享。`MyRandomTranslation` 的亮点是循环填充：平移出界的像素从对侧绕回，避免黑边污染。这批模块在"裁剪会破坏色块完整性"的顾虑下暂未启用。

### E.5 结构类探索（2 个，未接线）

```text
 QuadrantShuffle（p=0.5）             EnhenceSequence（二合一）
 ┌────┬────┐                        输入: 图像 + 外部传入的 angle
 │ A  │ B  │   随机打乱              angle ≠ 0 时:
 ├────┼────┤   ───►    ┌────┬────┐      ① F.rotate 旋转
 │ C  │ D  │           │ C  │ A  │      ② 叠加 SNR 0.95 椒盐噪声
 └────┴────┘           ├────┼────┤   angle = 0 时原样返回
 四象限乱序重排          │ D  │ B  │
                       └────┴────┘
```

**图注**：两个探索性模块都没进入编排：QuadrantShuffle 把图像四等分乱序重排——空间结构被破坏，属于激进的"纹理化"增广思路；EnhenceSequence 是"旋转+噪声"的组合变换，angle 由外部传入以便与序列共享。二者更像当时的技术储备，最终未在训练中使用。

### E.6 my_mixup——批级全模态混合（条件启用）

```text
 DataLoader 之后、forward 之前（batch 维操作）：

 lam = np.random.beta(0.4, 0.4)          ← 每个batch抽一次混合系数
 index = torch.randperm(B)               ← 随机配对

 对六路实体同时执行：
   [rgb_static, rgb_gripper,
    depth_static, depth_gripper,     ──►  entity = lam·entity
     rel_actions, language_x]                + (1-lam)·entity[index]

 关键：动作与语言也参与混合
   → "混合观测 → 混合动作/混合语言" 监督自洽
```

**图注**：mixup 的关键设计是六路实体（四路视觉 + 动作 + 语言特征）用**同一个 λ、同一组配对**一起线性插值：观测是两帧场景的加权叠加，监督目标就是两个动作序列和两个语言向量的同权叠加，监督关系天然自洽。注意语言特征是 CLIP 全局向量，线性插值仍在嵌入空间中有效。当前仅 second 阶段 + ABC_D 数据集开启。

### E.7 启用状态总表与一处修正

```text
 模块                    状态        作用对象        备注
 ────────────────────────────────────────────────────────────────
 MySequenceColorJitter   ✅ 启用     RGB×2          四因子全 ±0.4
 KeepCriticalColor       ✅ 启用     RGB×2          "all"，无条件执行
 AddPepperNoise          ✅ 启用     RGB×2+Depth×2  SNR 0.95 / p 0.8
 my_mixup                🔶 条件     全模态×6       second + ABC_D
 几何类 6 个             ⬜ 注释     —              备用库
 QuadrantShuffle         ⬜ 未接线   —              探索性
 EnhenceSequence         ⬜ 未接线   —              旋转+噪声二合一
 StrongJittered 判断     ⚠ 未接线   —              见下方修正
```

**⚠ 修正：任务感知增强当前没有生效。** `data_random.py` 里计算了 `StrongJittered`（任务名含 blue/red/pink 时为 False，否则 True），设计意图是色块任务关闭强抖动；但该变量**算完后没有参与任何条件分支**——当前 ColorJitter 与颜色恢复对所有任务无条件执行。也就是说：现有保护靠的是 KeepCriticalColor 的像素级贴回，而不是"按任务关抖动"。若想让色块任务彻底跳过强抖动（而不只是事后恢复颜色），需要把 `StrongJittered` 接回 `myStrongCJ.ex()` 的调用处。
