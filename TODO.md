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