---
title: 端侧编译器论文精读（08）：ISSCC'25 28nm CNN-Transformer 芯片——面向语义分割的层融合调度器
date: 2026-12-23 12:30:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, edge-compiler-papers, Depth-First, Fused-Layer, ViT, 算子融合, 端侧, CNN]
math: true
---

> 论文：A 28nm 0.22μJ/token memory-compute-intensity-aware CNN-Transformer accelerator with hybrid-attention-based layer-fusion and cascaded pruning for semantic-segmentation（Pingcheng Dong, Yonghao Tan et al.，香港科技大学 / AI Chip Center for Emerging Smart System，ISSCC 2025，论文编号 23.2）· [arXiv:2512.17555](https://arxiv.org/abs/2512.17555) · 全文 3 页（Digest of Technical Papers），正文约 2500 词，阅读约 15 分钟。**arXiv 未提供 HTML 版本**，本文基于 arXiv PDF（v2）提取的全文文本整理，图号与原文 Fig. 23.2.1–23.2.7 对应；原文图表为位图，文中未引用图内未在正文出现的数值。

## 0. 一句话总结 & 为什么读它

这是一颗面向**语义分割**的 28 nm CNN-Transformer（论文称 ConvFormer）加速器芯片（13.93 mm²，摘要），要解决的矛盾是：语义分割的 token 长度（Token Length, TL）超过 16K，Backbone 是访存密集的，Segmentation Head 却是计算密集的，而以往的稀疏加速器只针对 1–4K TL 的纯 CNN 或纯 Transformer。芯片用四个互相配合的部分应对：(1) 整体的 **memory-compute-intensity-aware** 架构，把 2 MB 左矩阵缓冲（LMB）、1 MB 右矩阵缓冲（RMB）与二者之间的路由器（LR2）作为骨架，让访存密集的 Backbone 与计算密集的 Seg. Head 各用 dedicated 单元；(2) **混合注意力处理单元（Hybrid Attention Processing Unit, HAPU）**，把大多数 Q tile 改走线性注意力并把计算顺序从 $QK^{T}$ 优先改为 $K^{T}V$ 优先，中间张量从 $O(N^2)$ 降到 $O(C^2)$；(3) **层融合调度器（Layer-Fusion Scheduler, LFS）**，用"KV-权重复用"的顺序把注意力与卷积融合起来，消除冗余的 KV 与权重搬运；(4) **级联特征图剪枝器（Cascaded Fmap Pruner, CFMP）**，在 Seg. Head 中人为注入可控稀疏再剪掉，减少 91.10% 的计算。实测峰值能效 52.90 TOPS/W（INT8，0.65 V、200 MHz），SegFormer-B0 上 0.22 μJ/token，系统级能耗比以往设计低 3.86–10.91 倍（Fig. 23.2.6）。

为什么值得端侧编译器开发者读：

- 它是 ISSCC 短文，但把"**计算重排 → 改变中间张量尺度 → 使融合可行**"这条逻辑链讲得很完整：先让中间张量变小（HAPU），再做层融合（LFS）。这和编译器里"先做算子等价变换再做融合"的顺序是一致的。
- LFS 遇到的"融合边界 tile 不可用"问题，是所有跨层融合都会碰到的；它的解法——把卷积拆成非重叠的几段、边界零填充、靠下一层注意力的长程依赖兜底——提供了一种**用算法容错换硬件开销**的思路，并且给出了精度代价（<0.5%）。
- KV 与卷积权重不能同时驻留片上，于是采用"先复用 KV 算完所有 VA tile，再把 KV 换成权重"的调度顺序——这是一个编译器可以直接借鉴的**片上缓冲分时复用**策略。

## 1. 背景与问题

### 1.1 ConvFormer 与语义分割的负载特征

论文开篇指出，把 CNN 与 Transformer 整合的混合模型（论文统称 ConvFormer，Fig. 23.2.1）在语义分割任务上取得了显著进展（引用 SegFormer、PVT、PVTv2、CMT），而语义分割是自动驾驶与具身智能的关键任务。其中 CNN 增强 Transformer 的多尺度特征提取能力，实现像素级分类；代价是 TL 很大——论文给出的门槛是 **>16K TL**，带来显著的计算与存储开销。

以往的神经网络加速器 [5–12] 表明稀疏计算与剪枝能有效减少计算与权重存储，但它们大多针对纯 CNN 或纯 Transformer、更简单的视觉或语言任务（**1–4K TL**）。ConvFormer 的性能瓶颈来自其**访存密集的 Backbone**与**计算密集的 Seg. Head**，由此引出三个硬件加速挑战（Fig. 23.2.1）：

| 挑战 | 内容 |
|---|---|
| 1. 稀疏注意力也放不下 | 传统稀疏注意力 [5–9] 在 TL 超过 16K 时，即便 90% 稀疏度也无法把注意力特征图缓冲在片上，造成大量外部存储访问（External Memory Access, EMA） |
| 2. 层融合的代价 | 层融合（Layer-Fusion, LF）[13–18] 是减少特征图 EMA 的常用手段，但无法同时把 K、V 与卷积权重缓冲在片上；而且不同的"注意力-卷积"融合层会覆盖不同的 vanilla attention（VA）tile，导致大量冗余的 KV 与权重 EMA |
| 3. Seg. Head 稀疏度低 | Seg. Head 中特征图稀疏度极低，使传统的零跳过（zero-skipping）策略 [11, 12] 难以减少计算量 |

### 1.2 论文要回答的问题

如何让一颗芯片同时应对访存密集的 Backbone 与计算密集的 Seg. Head，并在 TL >16K 的条件下把中间张量留在片上、把层融合的冗余搬运消掉、在低稀疏度的 Seg. Head 里制造可用的稀疏？

### 1.3 四个组件分别解决什么

| 组件 | 针对的挑战 | 核心手段 | 单项收益（原文） |
|---|---|---|---|
| Memory-compute-intensity-aware 架构 | 全局 | LMB 2 MB + RMB 1 MB + LR2 路由；Backbone 走 HAPU+LFS（访存密集），Seg. Head 走 CFMP（计算密集） | — |
| HAPU（混合注意力处理单元） | 挑战 1 | 大多数 Q tile 走线性注意力（LA），$QK^{T}$ 优先改为 $K^{T}V$ 优先，中间张量 $O(N^2)\to O(C^2)$ | EMA 减少 60.2%–78.6% |
| LFS（层融合调度器） | 挑战 2 | KV-权重复用：先用片上 KV 算完所有 VA tile，再把 KV 换成卷积权重做融合 | 总 EMA 减少 86.8%–96.2% |
| CFMP（级联特征图剪枝器） | 挑战 3 | 把每个卷积拆成两个级联子卷积，中间张量扩张后用预训练掩码剪枝，第二个子卷积恢复密度 | Seg. Head 计算减少 91.10% |

论文同时声明：虽然本工作聚焦于加速 ConvFormer 做语义分割，所提方案并不局限于 ConvFormer，也可用于纯 CNN 或纯 Transformer 模型。

## 2. 核心思想

一句话：**先通过改变计算顺序把中间张量缩小到能装进片上，再按"先 KV、后权重"的顺序把注意力与卷积融合起来，最后用可控稀疏对付计算密集的分割头。**

整体架构（Fig. 23.2.2）包含一个 SIMD core、一个顶层控制器、一个 PLL、**2 个 HAPU**、1 个 LFS、1 个 CFMP、一个 64 KB 的 ISA 缓冲，以及由 **2 MB LMB、1 MB RMB 和 LMB-RMB 路由器（LR2）**组成的全局缓冲（GB）。流程可以概括为：

```text
Backbone 阶段（访存密集 → HAPU + LFS）
  RMPI: 先算 K^T、V、K^TV；K^T 经 LR2 从 LMB 片上路由到 RMB（不经过 DDR）
  ACU:  把 VA tile 与 LA tile 重排成两个融合组，配同一个融合卷积 FC
  VACF: 用片上 KV 并行算所有 VA tile
        → 取片外 FC 权重，替换 GB 中的 KV
        → 逐个 VA 输出 tile 做融合卷积
  LACF: K^TV 已在片上、FC 权重已在片上 → 对每个 LA 输入 tile 做层融合
  边界 tile（VA 与 LA 之间）：FC 拆成非重叠的几段 + 零填充，下一层注意力恢复感受野

Seg. Head 阶段（计算密集 → CFMP）
  FMS: 解码预训练掩码 → 未剪枝的列 tile（TC）ID → HAPU 做稀疏卷积
  DRU: 把列 tile ID 转成行 tile（TR）ID → 行方向累加，恢复稠密输出
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：整颗芯片的逻辑是"把 Buffer 用在刀刃上"——1 MB 的 RMB 在 Backbone 阶段先装 KV，再装卷积权重，分时复用；K^T 这种既要做右矩阵又要做左矩阵的操作数，用 LR2 在片上转置搬运，而不是经 DDR 绕一圈。</div>

## 3. 方法拆解

### 3.1 Memory-compute-intensity-aware 的整体架构（Fig. 23.2.2）

全局缓冲被分成 **2 MB 的左矩阵缓冲（LMB）**与 **1 MB 的右矩阵缓冲（RMB）**，中间由 **LMB-RMB 路由器（LR2）**连接。这个划分对应矩阵乘的两个操作数：左矩阵（如 Q、卷积的输入特征图）放 LMB，右矩阵（如 $K^{T}$、V、卷积权重）放 RMB。Backbone 阶段，HAPU 优先生成 $K^{T}$、V 与 $K^{T}V$，其中 $K^{T}$ 再经 LR2 从 LMB 路由到 RMB。随后 LFS 在注意力聚类单元（Attention Cluster Unit, ACU）中把 VA 与 LA tile 聚类，调度 HAPU 复用 KV 并行处理 VA tile；完成后 LFS 把 KV 替换为后续的卷积权重，指挥 HAPU 对每个 VA 输出 tile 做融合卷积；剩下的卷积层再复用这些权重，与各自关联的 LA 输入 tile 融合。Seg. Head 阶段，顶层控制器用预训练的稀疏掩码配置 CFMP。

"memory-compute-intensity-aware"的含义正在于此：访存密集的 Backbone 用 HAPU + LFS 减少外部访问，计算密集的 Seg. Head 用 CFMP 减少计算量——两类瓶颈分别对待，而不是用同一种稀疏机制硬套。

### 3.2 HAPU：混合注意力与 $K^{T}V$ 优先（Fig. 23.2.3）

**核心思想。** 标准 vanilla attention（VA）的计算顺序是先 $QK^{T}$ 得到 $N\times N$ 的注意力矩阵，再乘 V。线性注意力（LA）[19–23] 把 VA 中的指数函数替换为可分离的核函数（如 identity、ReLU 等），使得可以先算 $K^{T}V$（$C\times C$）再乘 Q。论文利用这一性质，让 Backbone 中**大多数 Q tile 走 LA**，只让**少数 Q tile 走 VA**以保证精度（VA 具有全局感受野）。记 TL 为 $N$、通道维为 $C$，有 $C\ll N$，于是中间特征图的存储从 $O(N^{2})$ 降为 $O(C^{2})$。微小的 $K^{T}V$ 可以整体缓冲在片上，EMA 减少 **60.2%–78.6%**。混合化模式（哪些 Q tile 走 VA）在训练时学习得到，呈逐层分布。

**问题一：$K^{T}$ 的存储冲突。** $K^{T}$ 在 VA 的 $QK^{T}$ 中是右矩阵，在 LA 的 $K^{T}V$ 中却是左矩阵。一个操作数不能同时在两个缓冲里，常规做法是让 $K^{T}$ 经 DDR 传输一次。为此论文设计**右矩阵优先初始化器（Right Matrix Prioritized Initializer, RMPI）**：先计算 $K^{T}$、V 与 $K^{T}V$，再解码 LR2 的偏移量，把 $K^{T}$ **在片上**从 LMB 路由到 RMB。

**问题二：某些层 VA 比例仍高。** 部分层保留较高比例的 VA，导致 VA tile 很大、仍可能引发 EMA 问题。**注意力分块管理器（Attention Tiling Manager, ATM）**识别 VA tile 的大小并预测 LMB 是否溢出；若溢出，则把每个 Q tile 细分为更小的片段，顺序处理后再合并。

**收益。** 与逐层（layer-wise）架构相比，对于一个 TL 为 64K、通道维为 32 的注意力层，HAPU 把 EMA 减少 **22.05 倍**、能耗降低 **8.93 倍**。

### 3.3 LFS：KV-权重复用的层融合调度（Fig. 23.2.4）

**动机。** 挑战 2 指出：K、V 与卷积权重无法同时放在片上，而不同的融合层覆盖不同的 VA tile 会带来冗余的 KV 与权重 EMA。HAPU 大幅降低了 VA 的比例，使得对大多数层而言**所有 VA tile 可以并行计算**——这给了调度器重新安排顺序的机会。

**三个子单元。** LFS（图注中称 Data-Reuse Layer-Fusion Scheduler, DR-LFS）由 ACU、**KV 复用的 VA-卷积融合器（VACF）**与**权重复用的 LA-卷积融合器（LACF）**组成：

1. **ACU** 把 VA tile 与 LA tile 重新排序为两个融合组，每组配上同一个融合卷积（Fused Convolution, FC）。
2. **VACF** 为每个 VA tile 解码 LMB ID 生成 Q，复用 RMPI 准备好的 KV **并行执行 VA**。随后 VACF 从片外取回 FC 权重，**替换掉 GB 中的 KV**，再逐个调度每个 VA 输出 tile 做对应的 FC。
3. **LACF**：由于 $K^{T}V$ 已由 RMPI 提前算好且体积小、一直留在片上，而 FC 权重也已经被 VACF 缓冲到片上，LACF 可以直接复用二者，对每个 LA 输入 tile 做层融合。

**边界 tile 问题与非重叠融合。** 在 VACF 中，VA 与 LA 交界处的 tile 无法与卷积融合——因为 LA 的输出 tile 此时还没有算出来。以往的基于切片的层融合方法 [16]（Hiddenite）可以用"覆盖写"（overriding）处理，但每个 VA tile 都要付出额外的存储与计算。论文提出**非重叠层融合**：把 FC 拆成若干互不重叠的 FC，由后续的注意力层借助其固有的长程依赖来恢复被拆开的感受野；边界处不可用的 tile 用零填充。结果是 GB 占用减半（50%）、运算量减少 20%，精度下降 <0.5%。

**收益。** 对一个 TL 为 64K、VA 比例为 50% 的 ConvFormer 子块，EMA 减少 **3.91 倍**、能耗降低 **1.45 倍**。结合 HAPU，整体 EMA 减少 **86.8%–96.2%**。

### 3.4 CFMP：级联特征图剪枝（Fig. 23.2.5）

**核心思想。** Seg. Head 的特征图本身稀疏度极低，零跳过无从下手。CFMP 的做法是**主动注入冗余再剪掉**：把 Seg. Head 中每个卷积的权重分解为两个级联的分量 $W_{0}$ 与 $W_{1}$，第一级把中间特征图 $Z$ **扩张**（注入冗余），然后用预训练的分块掩码（tiled mask）把 $Z$ 剪稀疏；第二级用同一个掩码把输出**恢复为稠密**。这样 $Z$ 是唯一稀疏的特征图，输入与输出特征图都保持稠密，计算量在 Seg. Head 中减少 **91.10%**。

论文还指出 CFMP 可以推广到稀疏 VA：把卷积中的输入特征图、$W_{0}$、$W_{1}$、输出特征图分别替换为 VA 中的 Q、$K^{T}$、V 与输出即可。

**FMS（特征图稀疏化器）。** 解码掩码并切分成多份以流水处理；把每一份展平、提取非零位置，生成列 tile（Tiled Column, TC）偏移。一旦所有有效索引解码完毕，FMS 停止当前掩码的解码、转入下一份，实现提前停止。TC 偏移与来自 LMB/RMB 的基址 ID 拼接后送往 HAPU，由 HAPU 取回未剪枝的 TC，稀疏的 $Z$ 以稠密格式存储。

**DRU（密度恢复单元）。** 需要为每个 $Z$ tile 及其关联掩码找到对应的未剪枝行 tile（Tiled Row, TR），以恢复特征图的密度。难点在于 RMB 的物理存储方式：每个 TC 跨多个 SRAM bank 连续存放，从行的视角看，同一 bank 内交错存放着多个 TR 切片。DRU 把 TC 偏移转换为 TR 形式，通过对来自不同 $Z$ tile 与 TR 切片的乘积结果做累加来恢复密度。

**收益。** 与零跳过方法 [11, 12] 相比，CFMP 在 Seg. Head 中把稀疏度提高 **6 倍**；同时对 VA 与卷积进行剪枝时能耗降低 **2.03 倍**。

## 4. 实验与结果

### 4.1 芯片规格（Fig. 23.2.6、23.2.7）

| 项目 | 数值 |
|---|---|
| 工艺 / 面积 | 28 nm，13.93 mm²（摘要） |
| 频率 / 电压 | 200–625 MHz，0.65–1.0 V |
| 峰值能效 | 52.90 TOPS/W（INT8），在 0.65 V、200 MHz |
| 测试模型 | SegFormer-B0、PVTv1-Ti、PVTv2-B0，Cityscapes 数据集 |
| 片外接口 | 与 [10] 类似的 DDR3 接口 |

### 4.2 单元级与系统级结果

| 对比 | 条件 | 结果 |
|---|---|---|
| HAPU vs 逐层架构 | 单个注意力层，64K TL，通道维 32 | EMA ↓ 22.05×，能耗 ↓ 8.93× |
| LFS（非重叠融合） | ConvFormer 子块，64K TL，VA 比例 50% | EMA ↓ 3.91×，能耗 ↓ 1.45×；GB 占用 50%，运算量 ↓ 20%，精度 ↓ <0.5% |
| HAPU + LFS | Backbone | EMA ↓ 86.8%–96.2% |
| CFMP vs 零跳过 | Seg. Head | 稀疏度 ↑ 6×；同时剪 VA 与卷积时能耗 ↓ 2.03× |
| HAPU + LFS + CFMP vs 基线 | 三个模型 | 加速 **4.66–7.71×**，能耗节省 **4.39–7.10×**，精度损失可忽略 |
| 系统级 vs 以往 SOTA [5–8, 10] | SegFormer-B0 | **0.22 μJ/token**；系统级能耗降低 **3.86–10.91×** |

### 4.3 对比条件——理解 3.86–10.91× 的前提

论文对系统级对比做了两点明确假设，引用这组数字时必须一并说明：

1. 本芯片加入了与 [10]（C-Transformer, ISSCC 2024）类似的 **DDR3 接口**，能耗包含片外访问。
2. 假设所有以往的 SOTA 加速器 [5–8, 10] 都**运行在各自报告的峰值能效**，并采用其报告的技术配置（剪枝率、稀疏注意力模式等），以此公平地评估系统能耗。

换言之，3.86–10.91× 是在"对手都发挥出峰值能效"的前提下，本芯片凭借减少 EMA（HAPU + LFS）与减少计算（CFMP）在系统级取得的能耗优势；它不是芯片峰值 TOPS/W 的比较——52.90 TOPS/W 是峰值指标，与 [7] 的 53.8 TOPS/W 等处于同一量级。

### 4.4 实验设置的局限

- ISSCC 短文没有给出基线的具体定义、三个模型上各自的加速与能耗数字、精度变化的具体数值（仅"可忽略"与"<0.5%"）。
- 混合注意力模式需要**训练时学习**，意味着模型需要重新训练或微调；对现成预训练模型的直接部署不适用，这一点对编译器落地是重要前提。
- CFMP 的掩码同样是预训练的；级联分解带来的额外权重存储（$W_{0}$、$W_{1}$ 之和大于原 $W$）论文未量化。
- 规格表、核照片与电压-频率曲线在 Fig. 23.2.7 中为位图，本文未读取其中数值。

## 5. 对端侧编译器 / Depth-First 融合的启示

1. **先做算子等价变换，再做融合。** HAPU 的本质是一次计算顺序重排（$QK^{T}$ 优先 → $K^{T}V$ 优先），把中间张量从 $N\times N$ 缩到 $C\times C$，融合与片上驻留才成为可能。编译器里对应的 pass 是"线性注意力的重写"或更一般的"结合律重排"（类似 FlashAttention 把 Softmax 分块）。顺序：先重排降尺度，再决定融合。
2. **片上缓冲的分时复用顺序是融合调度的一部分。** KV 与卷积权重不能共存，LFS 的做法是"先把 KV 用到底（算完所有 VA tile），再换入权重"。在 NPU 上对应 UB/L1 的 buffer 复用规划：编译器可以把融合段内的操作数按"生命周期"排序，让互斥的大操作数依次占用同一块缓冲，而不是同时申请。
3. **融合边界 tile 的处理可以靠算法兜底。** 非重叠融合把卷积拆段、边界零填充、由下一层的长程依赖恢复感受野，以 <0.5% 精度损失换取一半的缓冲占用与 20% 的运算量。对编译器的启发是：当融合段边界的数据依赖导致无法无缝衔接时，可以考虑在图改写阶段拆分算子并接受可量化的精度代价，而不是在运行时付出覆盖写与重算的代价。
4. **"既是左矩阵又是右矩阵"的操作数需要片上转置通路。** $K^{T}$ 在 VA 与 LA 中角色不同，LR2 让它在片上完成搬运。在 Ascend 上对应 MatMul 的 transpose 标志与 NZ/ND 格式转换：融合 pass 要检查同一张量在不同算子中的角色，尽量用格式标志而不是额外的转置算子。
5. **稀疏可以是"设计"出来的。** Seg. Head 本身不稀疏，CFMP 通过扩张-剪枝-恢复三级制造可控的、tile 级对齐的稀疏，使零跳过重新有效。这提示编译器：当硬件支持结构化稀疏时，可以通过图改写把稠密层变换成"带掩码的稀疏层"，前提是训练侧配合生成掩码。
6. **融合的前提是模型可训练配合。** 混合注意力模式与 CFMP 掩码都是训练得到的，编译器需要从模型文件中读取这些元数据（哪些 tile 走 VA、掩码位置），并在 tiling 时据此分配缓冲。

## 6. 局限与开放问题

- 论文是 3 页短文，大量实现细节（HAPU 的 PE 组织、LR2 带宽、LFS 的指令格式）未展开；要复现需参考 ISSCC 的后续期刊版本（论文未提及）。
- 线性注意力的精度与 VA 不同，混合比例依赖训练；对不能重训练的模型，HAPU 的收益无法直接获得。
- 非重叠融合的精度代价只在三个模型上报告为 <0.5%，对更大分割模型或其他任务（检测、深度估计）的泛化未知。
- 系统级对比基于"对手处于峰值能效"的假设，真实部署下对手的 EMA 开销可能更大，优势可能更明显；反之若对手模型 TL 更短，优势会缩小。
- 开放问题：如何让编译器自动发现"VA 比例 → VA tile 大小 → LMB 是否溢出 → Q tile 细分"这条决策链，并与 ATM 的硬件预测协同。

## 7. 面试与工作中怎么讲这篇

**Q：这颗芯片为什么要区分"访存密集"和"计算密集"？**
A：因为 ConvFormer 做语义分割时两个部分的瓶颈完全不同。Backbone 的 TL 超过 16K，瓶颈在外部存储访问；Seg. Head 稀疏度极低，瓶颈在计算量。用同一套稀疏机制硬套两边都不奏效，所以 Backbone 用 HAPU + LFS 减少 EMA，Seg. Head 用 CFMP 减少计算。

**Q：HAPU 怎么把中间张量从 O(N²) 降到 O(C²)？**
A：让大多数 Q tile 走线性注意力，把指数换成可分离核函数，这样可以先算 $K^{T}V$（$C\times C$）再乘 Q，不必先算 $N\times N$ 的注意力矩阵。少数 Q tile 保留 vanilla attention 保证全局感受野。$K^{T}$ 在两种注意力里角色不同（右矩阵 vs 左矩阵），所以用 RMPI 先算 $K^{T}$、V、$K^{T}V$，再用 LR2 在片上把 $K^{T}$ 从 LMB 搬到 RMB。

**Q：LFS 的"KV-权重复用"是什么意思？**
A：K、V 和卷积权重不能同时放在片上。LFS 先用片上 KV 并行算完所有 VA tile，然后把 KV 换成片外取回的卷积权重，逐个 VA 输出 tile 做融合卷积；LA 一侧则复用留在片上的 $K^{T}V$ 和已缓冲的卷积权重做融合。VA 与 LA 交界处的 tile 用非重叠融合加零填充处理，精度损失 <0.5%。

**Q：3.86–10.91× 的能耗降低是在什么条件下测的？**
A：芯片加入 DDR3 接口后的系统能耗，对手 [5–8, 10] 被假设运行在各自报告的峰值能效与配置下。这是系统级指标，不是峰值 TOPS/W 的比较；峰值能效 52.90 TOPS/W 是在 0.65 V、200 MHz 下测得。

**Q：CFMP 为什么要先"注入冗余"再剪枝？**
A：Seg. Head 的特征图天然几乎没有稀疏，零跳过无效。CFMP 把卷积拆成两个级联子卷积，第一级把中间特征图扩张，用预训练掩码把它剪成稀疏，第二级用同一个掩码恢复输出的稠密。稀疏只存在于中间层，输入输出仍是稠密的，计算量减少 91.10%。

## 8. 参考资料

- 原文：[arXiv:2512.17555](https://arxiv.org/abs/2512.17555)；ISSCC 2025 Digest of Technical Papers, 论文 23.2（正文第 408–409 页，另附续页与参考文献；arXiv 期刊引用为 vol. 68, pp. 01–03），DOI 10.1109/ISSCC49661.2025.10904499
- SegFormer（Xie et al., NeurIPS 2021）：[arXiv:2105.15203](https://arxiv.org/abs/2105.15203)
- Linear attention：Katharopoulos et al., Transformers are RNNs, ICML 2020；Performers（Choromanski et al., ICLR 2021）；EfficientViT（Cai et al., ICCV 2023）；FLatten Transformer（Han et al., ICCV 2023）；Castling-ViT（You et al., CVPR 2023）
- 层融合前作：Alwani et al., Fused-Layer CNN Accelerators, MICRO 2016；Hiddenite（Hirose et al., ISSCC 2022）；DepFiN（Goetschalckx, Verhelst, VLSI 2021）
- 对比的稀疏 Transformer 加速器：[5] Wang et al., ISSCC 2022；[6] Tu et al., ISSCC 2022；[7] Liu et al., ISSCC 2023；[8] Tambe et al., ISSCC 2023；[10] Kim et al., C-Transformer, ISSCC 2024
- 对比的零跳过 CNN 处理器：[11] Yuan et al., ISSCC 2020；[12] Mo et al., ISSCC 2021

<!-- 事实核对记录
1. 13.93 mm²、3.86–10.91×、52.90 TOPS/W（INT8）：arXiv 摘要；Fig. 23.2.6 正文（52.90 TOPS/W 在 0.65 V、200 MHz）。
2. 三个挑战、60.2–78.6%、86.8–96.2%、91.10%：原文第 1 页正文。
3. 架构组件（2 HAPU、LMB 2 MB、RMB 1 MB、LR2、64 KB ISA 缓冲等）：Fig. 23.2.2 对应正文。
4. HAPU 的 22.05× / 8.93×（64K TL、32 通道）、LFS 的 3.91× / 1.45×（64K TL、50% VA）、50% GB、20%、<0.5%、CFMP 的 6× / 2.03×：Fig. 23.2.3–23.2.5 对应正文。
5. 4.66–7.71× 加速、4.39–7.10× 能耗、0.22 μJ/token、DDR3 接口与峰值能效假设：Fig. 23.2.6 对应正文。
6. 本文中"把 Buffer 用在刀刃上"、"先做算子等价变换再做融合"等表述为本文归纳，非原文措辞。
7. 原文图表（Fig. 23.2.1–23.2.7）为位图，本文未引用任何仅在图中出现、正文未提及的数值（如规格表中的功耗、存储容量等）。
8. 本文基于 arXiv PDF v2 提取的全文文本，arXiv 无 HTML 版本。
-->
