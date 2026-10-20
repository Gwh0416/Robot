## 模型

| 优先级 | 方向                 | 预期价值 | 改造成本 |
| --- | ------------------ | ---- | ---- |
| 1   | 扩散阶段感知的 RGB-D 动态路由 | 高    | 中    |
| 2   | 几何对齐的双相机 RGB-D 融合  | 很高   | 高    |
| 3   | 结构化 7D 动作生成        | 中高   | 中    |
| 4   | 动作-未来视觉一致性训练       | 中高   | 中高   |

### 1. 扩散阶段感知的动态模态路由

当前融合权重是全局标量，所有样本、空间位置和扩散步都使用同一组权重。

可以改成：

```text
gate = Router(
    language,
    diffusion timestep,
    RGB quality,
    Depth quality,
    current Swin layer
)
```

然后在每层 Swin 中动态组合：

```text
condition_l =
    gate_rgb(l, diffusion_t)   × rgb_feature
  + gate_depth(l, diffusion_t) × depth_feature
```

核心假设：

- 去噪早期更需要语言和 RGB 语义，决定动作大方向。
- 去噪后期更需要 Depth 几何，修正接触位置和精细运动。
- 深度缺失、噪声大时，Router 自动降低 Depth 权重。

训练时加入：

```text
随机模态丢弃
深度空洞/噪声
RGB 模糊/亮度扰动
跨模态一致性约束
```

这比当前 `gated_cross_attention` 的固定标量更有研究价值。建议名称：

```text
Diffusion-Step-Aware Modality Routing
```

### 2. 几何对齐的双相机融合

当前 static camera 和 gripper camera 分别融合，最后只是 token 拼接，没有建立两台相机之间的空间对应关系。

可以利用 Depth、相机内外参和机器人状态，把 patch 转换到三维坐标：

```text
static RGB-D patch  → world xyz
gripper RGB-D patch → world xyz
```

然后只在三维位置接近的 token 之间做 cross-attention：

```text
static token ←→ gripper token
```

再用语言选择任务相关区域，例如：

```text
"open drawer"
→ 关注抽屉把手附近的跨视角 token
```

进一步可用未来夹爪轨迹自动生成“交互区域”弱标签，不需要人工标注。

已有 DRACO 已经尝试在 CALVIN 中将 Depth 转成三维点并用 PointNet 编码，因此单纯“Depth 转点云”不够新；你的区别应是：

```text
跨相机三维对应
+ 语言条件
+ 未来交互区域监督
```

参考：[DRACO](https://xplorestaging.ieee.org/document/11293556)

### 3. 结构化 7D 动作生成

当前将 7 维动作完全等价地做高斯扩散：

```text
[x, y, z, roll, pitch, yaw, gripper]
```

但三部分性质完全不同：

- 平移：欧氏连续空间
- 旋转：周期性的 SO(3)
- gripper：接近二值事件

可以拆成：

```text
translation：连续 diffusion/flow
rotation：Lie algebra 或 geodesic loss
gripper：二分类事件 head
```

总损失：

```text
L = λ_pos L_diffusion_pos
  + λ_rot L_rotation
  + λ_grip BCE(gripper)
```

这能避免给二值夹爪状态添加连续高斯噪声，也减少欧拉角跳变带来的错误。比普通 VQ 离散化更符合机械臂动作结构。

### 4. 动作-未来视觉一致性

训练时额外读取 `t+7` 或 `t+15` 的 RGB-D 特征，要求模型根据当前观测和动作序列预测未来视觉 latent：

```text
current RGB-D + predicted actions
→ predicted future RGB-D latent
```

监督目标由冻结的视觉编码器生成：

```text
L = L_diffusion + λ_future L_future_feature
```

推理时删除这个辅助 head，不增加延迟。

它迫使模型学习“动作会如何改变场景”，而不是仅拟合动作统计，对推、拉、开抽屉和移动物体尤其合理。

## GUI

- 设计一个GUI界面，有可选择的动作列表按钮，在calvin仿真环境下，选择相应动作，模型执行

## 数据集扩展（摆脱对 CALVIN 的单一依赖）

当前所有训练与评测都绑定 CALVIN（task_D_D / ABC_D / ABCD_D）。CALVIN 的局限：任务域窄（34 个桌面任务）、无真机数据、单臂 Franka、社区已不再大规模更新。下一步值得接入的数据集：

### 候选数据集版图

```text
              机器人操作数据集版图（2026）
 ┌────────────────────────────────────────────────────────┐
 │ 仿真基准（自带评测协议）                                    │
 │   CALVIN(当前用) │ LIBERO(-Plus) │ RoboCasa365 │ RoboTwin │
 └────────────────────────────────────────────────────────┘
 ┌────────────────────────────────────────────────────────┐
 │ 真机数据集                                                │
 │   单臂桌面:  DROID(350h/76k, 众包56场景, Franka)            │
 │              Bridge/Fractal(OXE 核心子集, ~600h)           │
 │   多本体聚合: Open X-Embodiment(1.4M 轨迹, 22种本体聚合)     │
 │   双臂/人形:  AgiBot World(1M+轨迹/217任务, 力控+错误恢复)   │
 │              RoboMIND(107k/479任务, 4本体, 含5k失败示范)    │
 └────────────────────────────────────────────────────────┘
                        ▼  统一格式层（推荐入口）
 ┌────────────────────────────────────────────────────────┐
 │  LeRobotDataset（HuggingFace Hub 社区标准格式）             │
 │    高频传感器+多相机+遥操作状态+任务语言标注，自包含元数据      │
 │    上述多个真机数据集已有现成转换版：                         │
 │    lerobot/droid_100, lerobot/taco_play,                  │
 │    lerobot/berkeley_cable_routing, lerobot/usc_cloth_sim … │
 │    配套: 流式读取 / Hub 上下游 / Dataset Visualizer          │
 └────────────────────────────────────────────────────────┘
```

图：仿真基准负责"可复现评测"，真机数据集负责"数据规模与真实性"，LeRobotDataset 是把两者接进 SwinRobo 的统一格式入口。

### 候选对照表

| 数据集 | 规模 | 本体 | 深度图 | 力/触觉 | 语言标注 | 评测协议 | LeRobot 格式 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CALVIN（当前） | ~24h，34 任务 | 单臂 Franka（仿真） | ✅ 有 | ✗ | ✅ 丰富 | 多步连续任务 oracle | ✗（需自转） |
| **LeRobot 社区数据集** | 数千条起，持续增长 | 多平台 | 多数 ✗ | ✗ | ✅ task 描述 | 依数据集 | ✅ 原生 |
| Open X-Embodiment | 1.4M 轨迹 | 22 种本体 | ✗ | ✗ | ✅ | 无统一 | 部分 |
| DROID | 350h / 76k | Franka 单臂 | ✗ | ✗ | ✅ | 真机 holdout | ✅ droid_100 |
| RoboMIND | 107k / 479 任务 | Franka/UR5e/AgileX 双臂/人形灵巧手 | ✗ | ✗ | ✅ | Isaac Sim 数字孪生 | ✗（ModelScope/HF） |
| AgiBot World | 1M+ / 217 任务 | G1/G2 双臂人形 | ✗ | ✅ 力控 | ✅ 含纠错标注 | 真机 | ✗（自格式） |
| LIBERO(-Plus) | 仿真，130+ 任务变体 | 单臂 | ✗ | ✗ | ✅ | ✅ 标准成功率先horizon评测 | 部分 |

### 与 SwinRobo 的对接映射（以 LeRobot 为例）

```text
 SwinRobo 输入/输出          ←→  LeRobotDataset 字段
 ─────────────────────────────────────────────────────────
 rgb_static                 ←→  observation.images.<外部相机>
 rgb_gripper                ←→  observation.images.<腕部相机>
 depth_static / gripper     ←→  ⚠ 多数真机数据集没有深度！
 rel_actions (7D EE)        ←→  action（⚠ 各本体动作空间不同：
                                   joint pos / EE delta / 二值夹爪，
                                   需按 embodiment 建动作归一化）
 language instruction       ←→  task 字段（encode_text 管线直接可用）
```

### 建议路线

1. **先接 LeRobot 格式**：写一个 `LeRobotCalvinBridge`（把 CALVIN 转成 LeRobotDataset，或反向），让数据层与训练解耦；`rgb_only` fusion_mode 现成可用，正好兜底"无深度"数据集。
2. **仿真评测换血**：加 LIBERO（或 RoboTwin）作为第二评测协议，验证 SwinRobo 不只是过拟合 CALVIN 任务分布。
3. **真机小规模验证**：选 `lerobot/droid_100`（现成、单臂、EE 动作与 CALVIN 最接近）先跑通端到端，再考虑 RoboMIND（多本体）与 AgiBot World（力控/长时序）。
4. **深度缺口是研究机会**：真机数据普遍无深度 → 与 TODO 方向 1"动态模态路由"天然契合：Router 学会在无 Depth 输入时自动降权，让同一模型跨 RGB-D / RGB-only 数据训练。