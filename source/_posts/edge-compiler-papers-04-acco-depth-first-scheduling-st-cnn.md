---
title: 端侧编译器论文精读（04）：ACCO——时空 CNN 上的 Depth-First 层融合与硬件联合搜索
date: 2026-12-23 10:30:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, edge-compiler-papers, Depth-First, Fused-Layer, 算子融合, 端侧, CNN]
math: true
---

> 论文：ACCO: Automated Causal CNN Scheduling Optimizer for Real-Time Edge Accelerators（Jun Yin, Linyan Mei, Marian Verhelst，KU Leuven；Andre Guntoro，Robert Bosch GmbH；ICCD 2023，arXiv v1 2024-06）· [arXiv:2406.07161](https://arxiv.org/abs/2406.07161) · 全文约 5000 英文词，阅读约 13 分钟。本文基于 arXiv 全文 v1 整理，章节号与原文对应。

## 0. 一句话总结 & 为什么读它

**一句话**：时空卷积网络（ST-CNN）把时间维当成又一个特征图维度来膨胀，对端侧设备是灾难；ACCO 先用一个**不需要重训练的因果变换**把 ST-CNN 压成"时间展平的输入 + 因果 CNN"（把层的时间步长换成膨胀率，Eq. 1–2），再在这个展平后的负载上做 **Depth-First（DF，即层融合）调度**的两个参数——空间/时间 tile 大小与子栈切分位置——以及子栈间 DRAM 跳过的联合搜索，用基于 DeFiNES 与 CACTI 的能耗/延迟代价模型选点。结果：相对固定的膨胀因果结构 EDP 改善 8.4×，相对 SOTA DF 工具链 Pareto 前沿推进约 20%，相对纯空间 DF 方案平均快 19×、能效高 37×。

为什么端侧编译器开发者要读它：

1. 它是 **DF 层融合从"图像"走向"视频/音频/生理信号"流式负载**的一篇：相邻帧之间大量中间激活是重复的，编译器可以缓存复用，而不是每帧从头算。
2. 它给出了 **时间维与 DF 调度交互的具体形式**：时间维变成展平特征图的 Y 轴，"一次处理几帧"就是时间 tile 大小，而 stride→dilation 变换保证各层仍能取到正确的输入。
3. 它用实验说明了 DF 融合的**边界**：ResNet 这种单层权重就超过片上容量的网络，无论怎样融合都被权重加载支配，ACCO 与 DeFiNES 的结果几乎相同。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：ACCO 的核心是一个"算法变换 + 调度搜索"的联合优化：算法侧把 ST-CNN 变成数学等价的因果 CNN（缓存复用跨帧的重复激活），调度侧在展平负载上做 DF tiling 与层融合范围搜索，再由代价模型在延迟与能耗上选 Pareto 最优。整个过程不改变网络参数，不需要重训练。
</div>

## 1. 背景与问题

### 1.1 ST-CNN 与它的硬件代价

CNN 已从图像处理扩展到时空推理任务：视觉跟踪、声学感知（关键词 spotting、声音事件检测）、脑电/癫痫检测等（§I 引用 [1]–[6]）。SOTA 的时空卷积网络（Spatio-Temporal CNN, ST-CNN）通常直接把输入特征图增加一个时间维，再把已有 CNN 主干的特征图和权重"膨胀"到该维上（Fig. 1a）。按逐帧方式执行（Fig. 1b）会让端侧设备承担巨大的计算与内存开销。

需要重训练的压缩手段——量化、剪枝、换成卷积循环网络（CRNN）等——本文不讨论。ST-CNN 另有一条**无需重训练**的优化路径：由于时空输入特征图在相邻帧之间存在（移位的）数据重复，网络中间激活在后续帧中大量重复出现，这些激活可以**缓存并在相邻帧之间复用**，每帧只需把新到的输入行送入网络（Fig. 1c）。这要求把 **膨胀因果 CNN 拓扑**（WaveNet [7] 一类）与 **DF 执行**（Alwani 等 [8]）结合起来。

### 1.2 膨胀因果卷积与 DF 执行

**膨胀因果卷积**（§II-A）：通过在滤波器元素之间留空隙（膨胀因子控制间距）扩大感受野，不增加参数量；因果性保证信息只从过去流向未来。TCN [9] 用这种结构处理时间序列。Fig. 2a 是它的示意。

**Depth-First 执行**（§II-B）：也叫层融合 [8]。与逐层执行不同，它把每层切成多个可独立调度的 tile，再跨层调度这些 tile，对多个 tile 共同需要的数据要么缓存、要么重算（Fig. 2b）。由于中间激活在层间就地消费，内存占用大幅下降，中间 tile 可以放在更低层级的存储（如全局 buffer）中，省去从 DRAM 取数的开销。DF 执行有很多调度选项——tile 大小、融合层数、跨 tile 重叠数据的处理方式——因此设计空间很大；近期不少加速器 [10]–[14] 都实现了各自的 DF 方案，但 tile 大小、融合深度、重叠数据存储方式都是**手工预设**的，难以论证对目标负载是否最优。

### 1.3 自动调度探索框架都不懂"因果"

§II-C 把自动探索框架拆成"评估"与"探索"两个环节，并点名四个 DF 调度探索框架：DNNFuser [15]（一次性基于 Transformer 的 DF 调度器）、DNNVM [16]（把模型转成 DAG，用启发式子图同构枚举有利的融合机会）、MCUNetV2 [18]（patch 式推理，联合优化网络架构与 DF 调度以降低峰值内存）、DeFiNES [17]（构建三轴 DF 调度设计空间并提出统一解析建模）。这些框架都**没有考虑因果输入关系**。

### 1.4 动机与三个挑战

§II-D 指出膨胀因果卷积与 DF 执行在数据流上高度相似（Fig. 2）：二者都通过串行化计算、复用共享中间结果来缩短每层输入数据的大小与生命周期——每个输入特征或中间激活只在"所有依赖它的输出都算完"之前存在。于是可以在同一个框架里优化 ST-CNN（Fig. 3c、3d）。挑战有三：

1. 把跨时间维的因果重叠转化为 DF 可调度的负载，同时保持与原 ST-CNN 的数学等价；
2. 处理"单帧因果输入"与"整段展平的时空批量"在代价建模与优化上的差异；
3. 在有限片上内存下同时管理变大的中间激活缓存与权重。

## 2. 核心思想

ACCO 的概念链（§III-A，Fig. 3）：

- (a) 原 ST-CNN 的输入特征图：$\mathbf{X}$ 为空间维，$\mathbf{Y}$ 为时间维；相邻帧的特征图有重叠，意味着先前算过的 CNN 激活可以复用。
- (b) 膨胀因果 CNN：**只计算当前输入的最新一行**，其余部分已在之前的时间步算好，按各层的因果依赖复用。
- (c) 时间展平（temporal flattening）：把上述过程看作 CNN 在一张按时间展开的输入特征图上连续处理，因果重叠信息被嵌入到这张展平图中。
- (d) 在展平特征图上沿时间维做 DF 执行。与算法导向的膨胀因果 CNN 不同，DF 调度同时考虑硬件的缓存预热阶段（"Warm-Up"）与缓存更新阶段（"Stable"）。

两种运行模式：**实时单帧更新**每次只算一个时间片（Fig. 3d）；**批量更新**面向触发式处理的片段（如声音事件、生物医学序列）。

形式化的变换（§III-B）：展平输入的时间步长记为 $\mathcal{S}_0$，每来一个新的原始输入，展平图在时间维增长 $\mathcal{S}_0$。若某层的时间步长 $\mathcal{S}_k$ 与 $\mathcal{S}_0$ 不一致（例如 Stride-2 的 POOL-2），重叠模式会在该层输出处改变——Fig. 4 中原本重叠的帧 1、2 变成互斥，帧 1、3 仍重叠。ACCO 先按滑窗计算的时序对齐所有数据（保证 DF 调度时不丢数据），再把**步长换成膨胀率**，使后继层能正确取到输入。对 $N$ 层 ST-CNN 的第 $k$ 层，原文 Eq. 1：

$$
\begin{aligned}
(\boldsymbol{\mathcal{S}}_{k})_{new}&=\gcd(\boldsymbol{\mathcal{S}}_{0},\boldsymbol{\mathcal{S}}_{k})\\
(\boldsymbol{\mathcal{D}}_{k})_{new}&=\frac{(\boldsymbol{\mathcal{I}}_{input})_{k}}{(\boldsymbol{\mathcal{S}}_{k})_{new}}\times\boldsymbol{\mathcal{D}}_{k}\\
(\boldsymbol{\mathcal{I}}_{output})_{k}&=\frac{(\boldsymbol{\mathcal{I}}_{input})_{k}}{(\boldsymbol{\mathcal{S}}_{k})_{new}}\times\boldsymbol{\mathcal{S}}_{k}
\end{aligned},\quad k\in[1,N]
$$

其中 $\boldsymbol{\mathcal{I}}_{input},\boldsymbol{\mathcal{I}}_{output}$ 表示变换后第 $k$ 层展平输入/输出中交织的原始帧数，并传给后继层：$(\boldsymbol{\mathcal{I}}_{input})_{k+1}=(\boldsymbol{\mathcal{I}}_{output})_{k}$。实际中归一化为 $\mathcal{S}_0\equiv1,\mathcal{I}_0\equiv1$，于是 Eq. 2：

$$
\begin{aligned}
(\boldsymbol{\mathcal{S}}_{k})_{new}&\equiv 1\\
(\boldsymbol{\mathcal{D}}_{k})_{new}&=\boldsymbol{\mathcal{D}}_{k}\times\prod_{i}\boldsymbol{\mathcal{S}}_{i},\quad i\in\mathbf{P}
\end{aligned}
$$

$\mathbf{P}$ 是第 $k$ 层所有前驱层的索引集合。即：**新步长恒为 1，新膨胀率 = 原膨胀率 × 前驱层步长之积**。该变换适用于任何滑窗类算子（CONV、POOL、Residual 等）；全连接层留作未来工作。

下面是 ACCO 工作流的概括（本文根据 §III–§IV 整理）：

```text
输入: ST-CNN 模型 (滑窗类算子), 加速器架构 (PE 阵列空间展开方式, 片上存储层次与容量)
1. ST-CNN Transformation:
   对每层 k: 计算 gcd(S0, Sk) 与交织帧数 I; 把时间步长转为膨胀率 (Eq.1/2)
   得到: 时间展平的输入特征图 + 等价的因果 CNN
2. DF 调度设计空间 (两个探索参数):
   a) Computation Tiling Size: 展平图上的 Spatial / Temporal tile 大小
      DF 调度按此切最后一层输出, 自动收集前驱层的依赖计算
   b) Depth-First Layer Fusion Range: 把网络切成若干子栈 (sub-stack), 各自做 DF 调度
3. 子栈间 DRAM Skipping (DS): 若整个负载的 Peak I+O+Cache 能放进 GB,
   子栈间中间激活留在 GB, 不经 DRAM 中转
4. 对每个融合的 DF 子栈调用 DeFiNES 做子栈内 DSE; 激活 tile 放不进片上内存的方案提前终止
5. 汇总所有子栈, 端到端代价建模 (延迟, 能耗, EDP), 选 Pareto 最优
```

## 3. 方法拆解

### 3.1 三种执行模式（§V-A，Tab. I）

| 参数 | Baseline | Real-time | Batch |
|---|---|---|---|
| 计算对象 | 原始 ST-CNN 输入 | 单个时间步的输入更新 | 时间展平的输入 |
| 空间输出 | $OX$ | $OX$ | $OX$ |
| 时间输出 | $OY$ | 1 | $OY\times\prod\boldsymbol{\mathcal{S}}_i$ |
| 时间帧数 | $\prod\boldsymbol{\mathcal{S}}_i$ | 1 | 1 |

$X/Y$ 分别为空间/时间特征，$OX/OY$ 为原 ST-CNN 的输出尺寸。一个 Batch 模式的时间帧等价于 $\prod\boldsymbol{\mathcal{S}}_i$ 个 Baseline 模式帧。作者强调 Real-time 计算与 Baseline 单帧执行在数学上等价。

### 3.2 DF 调度设计空间的两个参数（§III-C）

**计算 tile 大小**：CNN 核可以写成沿核维度与输出张量维度的嵌套循环，把任一循环拆成内外两层并重排，就能实现负载 tiling 以优化内存使用。ACCO 对每层输出维度做 tiling 探索，在展平特征图的空间维与时间维上分别配置 **Spatial Tiling Size** 与 **Temporal Tiling Size**（Fig. 3c）。这两个维度上的 tile 直接决定 DF 调度粒度，影响计算与缓存开销；DF 调度按这些 tile 大小切分**最后一层**的输出特征，并自动收集前层的依赖计算。这一"从最后一层反推前层"的做法与 LoopTree（本系列第 01 篇）的 tile 形状分析同源：只需给出末层 tile，前驱层的 tile 与所需输入区域由数据依赖决定；不同之处在于 ACCO 的展平图上还多了一个时间维，因此时间 tile 的大小实际上决定了"一次更新要缓存并复用多少帧的中间结果"。对跨 tile 重叠的数据，DF 既可以选择缓存也可以选择重算（§II-B），这一选择同样落在 DeFiNES 的子栈内搜索空间里。

**DF 层融合范围**：一个 DNN 负载可以用多种方式切成一组子栈，每个子栈单独做 DF 调度；切分位置即层融合范围，是第二个探索参数。

### 3.3 设计空间的权衡：Fig. 5 的三个角点（§III-D）

直观上"tile 尽量大、层尽量融得深"似乎最好——正如传统膨胀因果 CNN（Fig. 2a）。实际远比这复杂。Fig. 5 用一维输入、三层负载（Conv3-s2、Pool2-s2、Conv3-s1，输入 $1\times12$、输出 $1\times2$）展示三种极端情形：

| 角点 | 配置 | 行为 | 得失 |
|---|---|---|---|
| (a) | 全层融合成一个 DF 栈，输出不切（tile = 输出） | 退化为逐层、逐帧执行，不缓存任何中间结果 | 层内并行度允许权重就地复用/消费，但没有跨帧复用 |
| (b) | 全层融合，输出切 50% | 中间特征图算完即消费，IO 内存高效 | 层内并行度下降，权重复用差，PE 利用率低 |
| (c) | 切成两个子栈，各 50% tiling | 子栈 1 输出更宽，可用更大 tile 并保留 DF 特性 | 活跃数据缓存与 (b) 相同，但获得更多并行度与权重复用；代价是子栈间搬运缓存数据 |

因此，(c) 需要一次 **DRAM Skipping（DS）检查**来改善子栈间的数据局部性。Pareto 最优策略随负载与架构变化，必须依靠可靠的代价模型做完整探索。

把 Fig. 5 的三层负载走一遍更有助于理解（论文只给出输入 $1\times12$、输出 $1\times2$ 与各层的核大小/步长，中间尺寸以图为准，本文不另算）。角点 (a) 把长度 2 的输出整体当作一个 tile，于是最后一个 Conv3 的每个输出都要吃掉 Pool2 的 3 个输出，而 Pool2 的每个输出又依赖前一层 Conv3-s2 的若干输出——整条依赖链回溯到输入的 12 个元素，等于把所有层都算了一遍，这就是"退化为逐层逐帧"的含义：没有任何跨 tile 的中间结果可供复用，自然也没有 DF 的内存优势。角点 (b) 把输出切成两半、各为一个 tile，每个 tile 的依赖链只覆盖前层输出的一部分，中间结果算完即用、缓存可以很小；但单个 tile 提供的并行度只有少量乘加，PE 阵列大量空闲，而每层的权重仍要为每个 tile 重新装载或从上层 buffer 读取，权重流量相对计算量急剧上升。角点 (c) 把网络切成两个子栈，第一个子栈的输出特征图比 (b) 中的输出 tile 宽出数倍，因此第一个子栈可以用更大的 tile 获得并行度与权重复用；第二个子栈仍在 50% tiling 下工作，活跃缓存与 (b) 相同；代价是子栈 1 的输出要先存起来供子栈 2 使用——若这一步经过 DRAM，就引入额外延迟与能耗，这正是 DS 检查要避免的。Fig. 5 下方的 W/I/O、GB、LB、PE 栏目定性地画出了三种情形下权重、输入、输出在各级存储之间的流动与 PE 的占用情况。

### 3.4 ACCO 的实现（§IV）

ACCO 构建为 **DeFiNES [17] 的扩展**——DeFiNES 是一个经过硅验证的调度探索工具，能在给定加速器 PE 架构与片上存储层次时快速做 DF 优化。Fig. 6 的 DSE 流程在 DeFiNES 之上新增四个阶段：(a) tiling 探索；(b) 层融合探索；(c) ST-CNN 变换；(d) 子栈间数据传输优化。对每个融合的 DF 子栈调用 DeFiNES 工具链做子栈内 DSE；为加速扩大后的 DSE，加入**提前终止模块**，不再探索激活 tile 放不进片上内存的调度；最后汇总所有子栈做端到端代价建模。

### 3.5 代价模型包含哪些项

论文在 HTML 正文中没有列出代价模型的公式，只说明（§I、§V-A）：对加速器架构上的**计算与数据搬运**做能耗与延迟建模，硬件建模沿用 DeFiNES 的设置并使用 **CACTI** 内存模型。从 §III-D 与 §V-B 的讨论可以确定模型关注的量：

- 每个 tile 的 **Peak I+O+Cache**——输入、输出与缓存激活的峰值数据量，决定各级 buffer（LB、GB）是否放得下；
- **子栈间数据传输**——切开子栈后中间激活经 DRAM 中转的延迟与能耗（DS 可省去）；
- **权重复用与 PE 利用率**——tile 越小、层内并行度越低，权重加载相对越占主导；
- 端到端 **Latency、Energy 与 EDP**，分别对应 Best-LAT / Best-ENE / Best-EDP 三种代价函数。

## 4. 实验与结果

### 4.1 实验设置（§V-A）

| 项目 | 设置 |
|---|---|
| 负载 | 以 VGG、MobileNetV1、ResNet18 为骨干的四个 ST-CNN（含 STFT-CNN、MobileNet-1.0/0.5、ResNet），去掉最后的全连接层；数据位宽 8 bit |
| 硬件 | Meta 架构 [22]、Edge TPU [23]、Tesla NPU [24]；统一归一化为 1024 个 MAC、2 MiB 全局 buffer，保留各自的空间展开策略与存储层次（Tab. III）；CACTI 内存模型 |
| 执行模式 | Baseline / Real-time / Batch |
| 缩写 | LBL 逐层；DF 深度优先；FT 固定 tiling（按架构展开因子）；TE tiling 探索；LFE 层融合探索；DS 子栈间 DRAM 跳过；Best-LAT/ENE/EDP 三种代价函数 |

（Tab. II、Tab. III 的具体参数在 arXiv HTML 中以图形式给出，文本未能抓取。）

### 4.2 案例研究 1：三个模块的消融（§V-B，Fig. 7）

设置：batch 模式 STFT-CNN，Meta-Edge 加速器，7 种时空 tiling × 3 种融合场景（不切、在 Layer-7 切、在 Layer-5,9 切）。

- **TE（§V-B1）**：三种场景都证明增大 tile 带来的并行化收益——对 STFT-CNN，平均约 **8× 延迟、6× 能耗**的节省在 tile 大小 (16,16) 附近**饱和**；这正对应 Fig. 5a 的情形：tile 超过 STFT-CNN 的输出形状（$16\times16$）后整层一次处理，DF 计算退化为逐层。Tiling-(64,64) 的能耗反而**恶化 40%**，因为 DF 仍试图把所有层的数据搬运当作一个融合块管理，导致 LB 在这个角点溢出。
- **LFE（§V-B2）**：把整个 CNN 切成多个子栈的直接收益是活跃数据量减少（Fig. 5c vs 5a）。对比 Fig. 7b、7c 与 7a，**Peak I+O+Cache 平均降低 20.5%**；但子栈间经 DRAM 传输中间结果会抵消延迟与能耗收益。
- **DS（§V-B3）**：DeFiNES 让子栈间中间结果经 DRAM 同步；若 TE 与 LFE 选得合理（Fig. 7b、7c 中低于 (32,32) 的 tiling），整个负载的 Peak I+O+Cache 可以放进 **全局 buffer（论文此处写 1 MiB）**，中间激活留在 GB 直接供下一子栈使用，省去 DRAM 绕行的延迟与能耗（Fig. 7b、7c 中的红、蓝阴影区域）。

### 4.3 案例研究 2：联合 DSE 的最优结果（§V-C，Fig. 8、Fig. 9）

Fig. 8 画出 batch 模式 STFT-CNN 在 Meta-Edge 上、最多 3 个子栈（Cut #0/1/2）的探索结果：完整 DSE（TE+LFE+DS）把 Pareto 前沿相对参考点推进 **3.3%（Best-LAT）与 4.1%（Best-EDP）**。在三种加速器上做联合 DSE（Fig. 9）：ACCO 给出的最优调度相对 **DF 基线**平均快 **14.3%**、能效高 **24.2%**；相对 **LBL 基线**则为 **30.6%** 延迟与 **73.3%** 能耗。

### 4.4 案例研究 3：与 DeFiNES 比较（§V-D，Fig. 10）

在 TPU-Edge 上对 batch 模式的 STFT-CNN、MobileNet-1.0、ResNet 与 DeFiNES 的 Pareto 最优比较：对前两个负载，TE、LFE、DS 逐步推进 DeFiNES 的最优；以最优 EDP 计，ACCO 在两个负载上平均分别降低 **22% 延迟与 16.2% 能耗**（二者均值约 19%，即摘要的"约 20%"）。MobileNet-1.0 趋势略散乱，说明 ACCO 发现了 DeFiNES 未触及的 Pareto 角点。ResNet 上两者几乎相同：**从第 18 层起每层权重都超过片上内存容量**，即便用 TE+LFE+DS 融合，DF 执行中加载这些层的权重始终是主导能耗与延迟的瓶颈。

### 4.5 案例研究 4：实时执行的 SOTA 比较（§V-E，Fig. 11、Tab. IV）

设置：real-time 模式的 STFT-CNN 与 MobileNet-0.5（权重足够小），Meta-Edge 与 TPU-Edge 两种目标架构。基线：

| 方法 | 优化目标 | 因果感知 | 可调度维度 |
|---|---|---|---|
| DNNVM [16] | 延迟 | 否 | 空间 |
| DeFiNES [17] | 延迟、能耗 | 否 | 空间 |
| TCN [9] | — | 是 | 空间 |
| ACCO | 延迟、能耗、EDP | 是 | 空间 + 时间 |

DNNVM 与 DeFiNES 按原始 ST-CNN 输入帧（Baseline 模式）执行；TCN 是专门的时序网络，其膨胀因果结构相当于 ACCO"把所有层融成一个 DF 块"的角点，这里只做空间调度；TCN 与 ACCO 都在展平输入上求单行因果输出（Real-time 模式）。结果（Fig. 11）：

- STFT-CNN：ACCO 比基线快 **22.9×**、能耗低 **51.5×**；MobileNet-0.5：快 **15.1×**、能耗低 **23.2×**。二者平均分别为 **19.0×** 与 **37.35×**，即摘要中的"平均 19× 更快、37× 更能效"。
- 相对只做空间调度的 TCN，MobileNet-0.5 上 ACCO 能耗低 **3.5×**、延迟低 **2.4×**；$3.5\times2.4=8.4$，与摘要"相对固定膨胀因果转换 EDP 改善 8.4×"吻合（论文正文未逐字点明这一对应关系）。

作者的解释：ST-CNN 从因果变换中获益巨大——尽管因果形式的负载抑制了权重复用，但计算需求的大幅减少超过了原始负载上普通 DF 计算削减的收益；在 MobileNet-0.5 这种"深而窄"的负载上，ACCO DSE 相对 TCN 的优势更明显。

"深而窄"为什么对 ACCO 有利，可以这样理解（以下为本文的解读，论文未展开）：TCN 作为 ACCO 的一个角点，把全部层融成一个 DF 块，这与 Fig. 5(a)/(b) 同属"全层融合"的极端——要么不切 tile 退化为逐层，要么切得很细导致权重复用差。层数越多、每层通道越少，"融成一个块"的极端就越吃亏，因为每一层都要为很小的 tile 重新供给权重；而 ACCO 可以在中间某处切出子栈、给前段更大的 tile，于是把权重流量摊薄。反过来，ResNet 这类每层权重超过片上容量的网络（§V-D）则无论怎样切都被权重加载支配，这从两个方向划定了 DF 融合有效的负载范围：**权重能放进片上、且层数多到单块融合会牺牲并行度**的负载受益最大。

### 4.6 三个头条数字的对比基线

| 数字 | 对比基线 | 负载 / 模式 | 出处 |
|---|---|---|---|
| 8.4× EDP | 固定的膨胀因果转换（TCN，仅空间调度） | MobileNet-0.5，Real-time | 摘要；由 §V-E 的 3.5× 能耗 × 2.4× 延迟推得 |
| 约 20% Pareto 改善 | SOTA DF 工具链 DeFiNES | STFT-CNN、MobileNet-1.0，Batch，TPU-Edge，最优 EDP | §V-D（22% 延迟、16.2% 能耗的平均） |
| 19× 加速、37× 能效 | 仅空间调度的 DF 方案（DNNVM / DeFiNES，Baseline 模式） | STFT-CNN 与 MobileNet-0.5，Real-time，两者的平均 | §V-E |

### 4.7 实验设置的局限

- **代价模型是解析模型**，沿用 DeFiNES + CACTI，不是芯片实测；三种加速器被归一化为 1024 MAC 与 2 MiB GB，与其真实配置不同。
- **对比不完全对等**：DNNVM、DeFiNES 不具备因果感知，被安排在原始帧（Baseline 模式）上运行；19×/37× 很大一部分来自"因果变换本身减少的计算量"，而非调度搜索的优劣。TCN 虽具因果性但只做空间调度。
- **负载有限**：只覆盖滑窗类算子，不含全连接；只在 2D 行优先的 ST-CNN 上验证。
- **数字不一致**：§V-A 说 GB 为 2 MiB，§V-B3 又写 Peak I+O+Cache "within the size of Global Buffer (1 MiB)"，原文未解释。
- Tab. II、Tab. III 的参数未能从 HTML 文本获取，MobileNet-0.5/1.0、STFT-CNN 的具体层数与输入尺寸无法在本文核对。

## 5. 对端侧编译器 / Depth-First 融合的启示

1. **把"时间展平 + stride→dilation"做成一个图变换 pass。** 对视频、音频、雷达、生理信号等流式 CNN，编译器可以在图级别把时间步长为 $\mathcal{S}_k$ 的层改写为步长 1、膨胀率 $\mathcal{D}_k\times\prod_{i\in\mathbf{P}}\mathcal{S}_i$ 的层（Eq. 2），并把输入改造成按时间展开的单张特征图。这一步不涉及权重、不需要重训练，却把跨帧重复计算变成了可缓存的中间激活。前提是网络全部由滑窗类算子组成，且推理框架支持跨帧保留中间激活。

2. **把"一次处理几帧"（Temporal Tiling Size）作为编译期参数，与延迟预算绑定。** 实时模式（每帧只算最新一行）并行度最低、权重加载占比最高；批量模式并行度高但引入响应延迟。ACCO 的 Fig. 5 表明两者之间存在中间点（切 50% + 分子栈）能在相同缓存占用下获得更多并行度。编译器可以针对不同的端侧时延要求给出不同的时间 tile。

3. **用"单层权重是否超过片上容量"作为 DF 融合的前置筛查。** ResNet 的结果（§V-D）说明，当每层权重都放不下时，层融合与 tiling 探索几乎无用。编译器应先计算各层权重体积，对超限层直接采用权重分片加载 + 逐层执行，避免在融合搜索上浪费编译时间。

4. **子栈间结果尽量留在全局 buffer（DRAM Skipping）。** 在 Ascend 术语里，这意味着把融合子图之间的中间张量保留在 L1/UB 或片上 SRAM，而不是写回 GM。实现条件是峰值 I+O+Cache 小于该级容量；编译器需要在切分子栈时同步评估这个峰值。

5. **代价模型至少纳入四项**：峰值 I+O+Cache、子栈间传输、权重复用/PE 利用率、端到端延迟与能耗。ACCO 的消融显示这四项分别对应 TE、LFE、FT/TE 与 DS 的收益来源，缺一项就会重现 Fig. 5 的某个角点错误。

6. **Tiling 不要超过输出尺寸，也不要小到让 LB 溢出。** TE 在 (16,16) 饱和、(64,64) 反而恶化 40%，这是 DF 执行"仍按融合块管理所有层数据"的副作用；编译器应为 tile 大小设置"≤ 输出形状"与"各级 buffer 容量"的双边界。

7. **用提前终止控制编译时间。** ACCO 的两个参数（时空 tile 大小 × 子栈切法）组合起来空间不小，它的做法是在进入子栈内 DeFiNES 搜索之前，先检查各层激活 tile 能否放进片上内存，放不进的方案直接剪掉。对编译器而言，这类"容量可行性剪枝"应当先于任何代价评估执行；由于子栈切法决定各子栈的中间特征图尺寸、tile 大小再决定激活 tile 的尺寸，剪枝需要在这两个参数都给定后才能进行。

## 6. 局限与开放问题

- **只支持滑窗类算子**，全连接层、注意力等留作未来工作；ST-CNN 中常见的多分支结构只以 Residual 的形式提及。
- **实时模式牺牲权重复用**，论文承认并行度下降、权重加载更主导，但未给出"实时模式 vs 批量模式"的量化权衡曲线。
- **与基线不对等**（见 §4.7），19×/37× 不应被理解为"调度器本身"的收益。
- **模型为解析模型且架构被归一化**，对真实端侧 NPU 的多级存储、DMA 与核间同步未建模。
- **开放问题**：展平后时间维很长时的缓存管理策略；与 SoMa 式 DRAM 时序调度的结合；因果变换与量化/剪枝等重训练类方法的叠加收益。

## 7. 面试与工作中怎么讲这篇

**Q：ACCO 的"因果变换"为什么不需要重训练？**
A：它只是重新表达了同一个计算：相邻帧输入有重叠，所以后一帧的大部分中间激活在前一帧已经算过。把时间步长换成膨胀率（Eq. 2）只是让各层从"按时间展开的单张特征图"里正确地取到这些已算好的值，权重和数学结果都不变。

**Q：DF 层融合在这里复用的是什么？膨胀因果结构复用的又是什么？**
A：按摘要的表述，膨胀因果结构复用的是**时间步之间**的计算（跨帧缓存中间激活），DF 层融合复用的是**滑窗之间**的数据（中间激活在层间就地消费，不写回高层级存储）。ACCO 把两者放在同一张展平特征图上：时间维成了 Y 轴，DF 的 tile 大小同时有空间与时间两个分量。

**Q：8.4×、20%、19×/37× 分别是和谁比？**
A：8.4× EDP 是 MobileNet-0.5 实时模式下相对固定膨胀因果结构（TCN，仅空间调度）的 3.5× 能耗 × 2.4× 延迟；约 20% 是 batch 模式下相对 DeFiNES 在最优 EDP 上 22% 延迟与 16.2% 能耗的平均；19×/37× 是实时模式下 STFT-CNN 与 MobileNet-0.5 相对仅空间 DF 方案（DNNVM、DeFiNES，且在原始帧上运行）的平均，其中包含了因果变换本身带来的计算量削减。

**Q：为什么 ResNet 上 ACCO 和 DeFiNES 结果一样？**
A：ResNet18 从第 18 层起每层权重都超过 2 MiB 的片上容量，权重加载在 DF 执行中始终是瓶颈；融合再深、tile 再优也改变不了"权重必须从 DRAM 搬"的事实。这说明 DF 融合的收益前提是权重能驻留片上。

**Q：这套方法对 Transformer 类模型有用吗？**
A：论文没有涉及。注意力不属于滑窗类算子，Eq. 1–2 的步长→膨胀率变换不直接适用；但"跨 token/跨帧缓存中间激活 + DF 调度"的思路与前几篇（LoopTree 的 FLAT 验证、SoMa 的 prefill 分析）可以互相参照。

## 8. 参考资料

- 原文：[arXiv:2406.07161](https://arxiv.org/abs/2406.07161)（v1；ICCD 2023，pp. 391–398，[DOI](https://doi.org/10.1109/ICCD58817.2023.00065)）
- 开源：[KULeuven-MICAS/ACCO](https://github.com/KULeuven-MICAS/ACCO)
- 基础工作：Mei et al., DeFiNES, HPCA 2023；Alwani et al., Fused-Layer CNN Accelerators, MICRO 2016；van den Oord et al., WaveNet, arXiv 2016；Lea et al., Temporal Convolutional Networks, ECCV Workshops 2016
- 对比工具：Xing et al., DNNVM, IEEE TCAD 2019；Kao et al., DNNFuser, arXiv 2022；Lin et al., MCUNetV2
- DF 加速器实例：Lee et al., VLSI 2019（selective caching layer fusion）；Goetschalckx & Verhelst, DepFiN, VLSI 2021；Mo et al., JSSC 2022；Huang et al., ECNN, MICRO 2019

<!-- 事实核对记录
1. 8.4× / ~20% / 19× / 37× 来自摘要与 §VI 结论；19.0× 与 37.35× 为本文按 §V-E 的 22.9×/15.1× 与 51.5×/23.2× 计算的平均；8.4× 与 §V-E 的 3.5××2.4× 吻合，为本文的推断，原文未明说。
2. TE 饱和点 (16,16)、约 8× 延迟 / 6× 能耗、(64,64) 恶化 40%、LFE 降低 Peak I+O+Cache 20.5% 均来自 §V-B。
3. 3.3% / 4.1%、14.3% / 24.2%、30.6% / 73.3%、22% / 16.2% 分别来自 §V-C 与 §V-D。
4. 硬件归一化（1024 MAC、2 MiB GB）来自 §V-A；§V-B3 的 "1 MiB" 与之不一致，本文已标注。
5. Tab. II、Tab. III 在 arXiv HTML 中无文本内容，未能核对负载与架构的具体参数。
6. Eq. 1、Eq. 2 按原文转录；代价模型项根据 §III-D、§V-B 的讨论归纳，原文 HTML 未给出公式。
7. 全文约 5000 英文词为按 HTML 正文（不含参考文献）估算。
-->
