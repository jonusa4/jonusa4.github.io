---
title: 端侧编译器论文精读（01）：LoopTree——把 Fused-Layer 数据流变成一个可系统探索的设计空间
date: 2026-12-23 09:00:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, edge-compiler-papers, Depth-First, Fused-Layer, 算子融合, 端侧, 性能优化]
math: true
---

> 论文：LoopTree: Exploring the Fused-layer Dataflow Accelerator Design Space（Michael Gilbert, Yannan Nellie Wu, Joel S. Emer, Vivienne Sze，MIT / NVIDIA / Google；IEEE TCAS-AI 2024，arXiv v4 2024-10）· [arXiv:2409.13625](https://arxiv.org/abs/2409.13625) · 全文约 1.0 万英文词，阅读约 25 分钟。本文基于 arXiv 全文 v4 整理，章节号与原文对应。

## 0. 一句话总结 & 为什么读它

**一句话**：LoopTree 用"扩展 Einsum + 对最后一层做 rank 切分"的方式，把 fused-layer（层融合）数据流里的 **tiling（怎么切块）、数据保留（留什么、留多大）、重计算（什么不留、重算多少）** 三个维度写成了一个统一、可组合的映射空间（mapspace），再配一个基于多面体（polyhedral）集合运算的解析模型，一次性算出延迟、能耗、片上 buffer 占用和片外传输量；模型对 5 个已发表加速器的复现误差最差 4%，案例研究则揭示了"切最大维度、完整复用最小张量""重计算让 2× buffer 换 10% 算力""per-tensor 保留可把 buffer 需求降一个数量级"等对编译器直接有用的结论。

为什么端侧编译器 / 算子融合的开发者要读它：

1. 它是 **Depth-First 融合的"词典"**：Alwani 等 MICRO'16 的 Fused-Layer CNN、DepFin、ISAAC、PipeLayer、FLAT 这些名字各异的加速器，在 LoopTree 的 taxonomy 下只是几个不同的 mapping choice 组合（Tab. V）。读懂数表就能看懂任何一篇 DF 论文在说"切哪个维度、留哪块、重算什么"。
2. 它把 **重计算从"一个独立的设计选项"降格为"调度 + 保留选择的必然结果"**（§III-D）：一个中间激活既不在片上也不在片外，那就只能重算——这和普通张量"没保留就重新取（refetch）"是同一件事。这个视角能直接简化编译器里 fusion pass 的搜索空间。
3. 它给出了 **可以照抄的经验法则**（Takeaway 1～5）：buffer 不够时先切最大的 rank；buffer 远小于"算法最少片外传输"所需时，层融合反而不如逐层执行；fc+fc 这类没有卷积重用的融合组不存在重计算选项。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：LoopTree 不是又一台加速器，而是一个"加速器设计空间的坐标系"。它的价值在于把前人各自隐含的 tiling / 保留 / 重计算假设显式化，并证明这些选择<em>组合起来</em>探索才会得到更高效的设计——例如同样是达到算法最少的片外传输，不同的切分方式所需 buffer 容量相差可达 10×（§VI-B）。
</div>

## 1. 背景与问题

### 1.1 从逐层执行到 fused-layer 数据流

DNN 由层组成，每层读入输入特征图（fmap）和滤波器（filter），产出输出 fmap。若复用数据的运算属于同一层，称为 **层内复用（intra-layer reuse）**；若属于不同层——前一层的输出 fmap 成为后一层的输入 fmap（即 **中间 fmap，intermediate fmap**）——则称为 **层间复用（inter-layer reuse）**。

大多数加速器采用 **逐层（layer-by-layer）** 执行：一层的所有运算做完再做下一层。这种方式对层内复用友好，但中间 fmap 必须**整张**产生之后才会被下一层消费，于是要么需要一个大到放不下的片上 buffer，要么把中间 fmap 写回片外再读回来。片外带宽有限、片外访问能耗高，这两点正是 fused-layer 数据流要解决的问题。

**Fused-layer（层融合）数据流**（Alwani 等，MICRO'16 [16]）对层做 **层间 tiling（inter-layer tiling）**：把中间 fmap 切成块，调度使得一个中间 fmap 块算完立刻被下一层消费，用完即释放，这样任一时刻只需保留一个块。论文把"整张保留中间 fmap"称为 **untiled fusion**，把"带层间 tiling 的融合"称为 **tiled fusion**。

另一个事实是：在 DNN 加速器里片上 buffer 往往占很大面积 [11, 12, 20]，而计算单元相对充裕、每次运算的能耗比读 buffer 低。于是 fused-layer 加速器可以 **用重计算换 buffer 容量** [16, 21, 22]：重叠区域里的激活不留，下次需要时重算。

### 1.2 前人只探索了设计空间的一个子集

论文用 Tab. I 对照了 7 个代表性框架 / 加速器在四个维度上的能力，这张表是理解"为什么要 LoopTree"的核心：

| 框架 | 可切分的 rank（Partitioned ranks） | 重计算（Recomputation） | 逐中间 fmap 的重计算 | Per-tensor 保留 |
|---|---|---|---|---|
| TANGRAM [19] | Channel | 否 | 否 | 是 |
| DeFiNES [21] | Row, column | 全部 | 否 | 是 |
| ConvFusion [22] | Row, column, channel | 有限 | 否 | 是 |
| Optimus [28] | Row, column | 否 | 否 | 是 |
| SET [29] | Batch | 否 | 否 | 是 |
| FLAT [30] | Batch, Head, Token | 否 | 否 | 是 |
| TileFlow [31] | 任意 | 有限 | 否 | 否 |
| **本文（LoopTree）** | **任意** | **全部** | **是** | **是** |

（来源：原文 Tab. I，§I。）

论文在 §II-D 把局限归纳成四条：

- **Limitation 1：tiling 选择受限。** 切哪个 rank 决定了 Input / Output / Filter 三个张量各自的复用模式（Tab. III），而层的形状多种多样（ResNet-18 与 MobileNetv2 的宽度和通道数相差若干数量级，Fig. 4），所以没有一种切分对所有层形状都最优。§VI 会展示不同切分方式所需 buffer 容量可相差 10×。此前只有 TileFlow 支持任意 rank 切分。
- **Limitation 2：重计算支持不足。** 重计算可以减少 buffer 容量——论文称可减 2× 而只增加 10% 计算——但此前模型要么切分 rank 受限，要么根本不支持重计算。
- **Limitation 3：不能逐中间 fmap 做重计算决策。** 此前所有中间 fmap 必须用同一个保留/重计算策略。
- **Limitation 4：不能逐张量做保留决策。** 已有工作 [27] 表明按每个张量的复用模式分别决定保留多大块能显著提升效率，但解决前两条局限的工作都不支持 per-tensor 保留。

### 1.3 它和 Alwani 的 Fused-Layer CNN、Cocco 是什么关系

**与 Alwani 等 Fused-Layer CNN Accelerators（MICRO'16）**：这篇是 fused-layer 数据流的开山之作，也是 LoopTree 的验证对象之一（§V-C2，"Fused-layer CNN [16]"）。Alwani 的方案切分 P、Q（输出行、列），按 $P,Q$ 顺序处理块，层间以流水方式并行，对重叠区域的激活要么保留、要么重计算。在 LoopTree 的 Tab. I 之外，它对应 §V Tab. V 的一行：Partitioned ranks = Row, column；Retain-recompute = Fully retain（验证时按全保留建模）；Parallelism = parallel（p）。LoopTree 把它的"保留或重算重叠区"推广成了"逐中间 fmap、逐张量"的选择。

**与 Cocco**：Cocco（Tan, Zhu, Ma，ASPLOS'24）是清华马恺声组在 SET（Cai 等，ISCA'23）之后的层融合调度框架，SoMa 论文（本系列第 02 篇）以它为基线。LoopTree 本身**没有引用 Cocco**，Tab. I 里与之间接对应的是同一课题组的 **SET [29]**（Batch 维切分、无重计算、支持 per-tensor 保留）。LoopTree 与 SET/Cocco 的分工是正交的：SET / Cocco / Optimus / ConvFusion 解决"**融合哪些层**（fusion set）"，LoopTree 解决"**给定一个融合集，怎样切、怎样留、怎样重算**"，论文 §VII-B 明确说 LoopTree 可以与这些方法配合使用。

### 1.4 论文要回答的问题

给定一个融合集（若干层）和一个由若干 buffer 与计算单元组成的架构，如何**系统地、组合地**描述并评估 fused-layer 数据流的全部设计选择，使得更高效的设计不会被搜索空间遗漏？

## 2. 核心思想

把 fused-layer 数据流的全部选择写成 6 个 mapping choice（Tab. IV）：

| Mapping choice | 取值空间 |
|---|---|
| Partitioned ranks | 融合集**最后一层**的 rank 的一个子集 |
| Tile shape | 每个被切分 rank 上的一个整数（块长） |
| Tile processing schedule | 被切分 rank 的一个排列（循环顺序） |
| Retain-recompute | 对每个中间 fmap，选一个被切分的 rank（或不保留） |
| Retain-refetch | 对每个非中间 fmap 张量，选一个被切分的 rank（或不保留） |
| Parallelism | "Sequential" 或 "Pipeline" |

三个关键设计决定：

**（1）只需指定最后一层的 tiling。** 用户用扩展 Einsum 描述每一层，例如 1D 卷积（原文 Eq. 2）：

$$\text{Output}_{m,p}^{M=4,P=6}=\text{Input}_{c,p+r}^{C=3,H=8}\,\text{Filter}_{m,c,r}^{M=4,C=3,R=3}$$

切分 Output 的某个 rank（如 $P$）就定义了最后一层的运算块；通过数据依赖可以**反推**出 Input / Filter 的数据块，再反推前一层的运算块……直到融合集第一层（Fig. 5、Fig. 10）。所以 mapping 里只写最后一层的 rank 切分，前面所有层的块形状都由模型推断。

**（2）重计算 = 不保留。** 给定调度和保留选择，若某运算需要访问一个既未保留在片上、也不在片外（中间 fmap 不会写回片外）的激活，就只能重算它。这与非中间张量"没保留就重新取"完全同构，因此两类张量可以用同一种表示：**"以最后一个被切分的 rank 为边界形成的块"**——可以是整张张量、按某个 rank 切出的块，或者不保留（Fig. 8）。

**（3）解析模型而非模拟器。** 运算块与数据访问被表示为带仿射表达式约束的整数集合（多面体），集合运算（交、并、依赖推导）用 ISL 库完成，存储与计算量正比于 tiling 步数和 rank 数，而不是 DNN 规模；每个独特形状的块只分析一次，硬件动作计数乘以 Accelergy 给出的单位能耗即得总能耗。论文引用前人结论，称解析模型可比模拟器快至多 1000× [36]。

下面是把 §III 的 taxonomy 压缩成伪代码的样子（本文根据论文描述整理，非原文）：

```text
输入: 融合集 layers[1..L]（每层一个 Einsum）, 架构 (buffers, compute units)
选择: ranks ⊆ ranks(layers[L])          # 切哪些 rank
      shape[r]  ∈ Z+        for r in ranks   # 每个 rank 的块长
      sched     = ranks 的一个排列            # 块处理顺序
      for 每个中间 fmap f:  retain(f) ∈ ranks ∪ {none}   # none ⇒ 重算
      for 每个其他张量 t:  retain(t) ∈ 所有被切分 rank ∪ {none}  # none ⇒ 重取
      parallel ∈ {Sequential, Pipeline}

分析:
  1. 由 layers[L] 的运算块出发, 沿依赖反推 layers[L-1..1] 的运算块与数据块
     (减去上一轮迭代已保留的部分 ⇒ 需重算的部分)
  2. 对每个独特块形状, 用类 Timeloop 的分析统计读写/计算/NoC 跳数
  3. 汇总: 延迟(顺序求和 或 流水减去隐藏延迟), 能耗, 最大 buffer 占用, 片外传输
```

## 3. 方法拆解

### 3.1 扩展 Einsum 与"切哪个 rank 决定谁的复用"

原文 §II-B 用 1D 卷积说明记号。Eq. 1 是显式求和式，Eq. 2 是等价的 Einsum：张量名大写、rank 大写、索引小写，上标写各 rank 的形状。这个记号在原 Einsum [32] 基础上由 Hegde 等（ExTensor [23]）扩展允许索引中出现仿射表达式（如 $p+r$），LoopTree 进一步把形状写进上标。Tab. II 列出了卷积层与 Transformer 层常用的 rank：卷积层用 $B$（batch）、$P/Q$（输出高/宽）、$M$（输出通道）、$C$（输入通道）、$H/W$（输入高/宽）、$R/S$（核高/宽）；Transformer 层用 $B$、$H$（heads）、$M$（tokens）、$E/D$（输出/输入 embedding）。

有了 Einsum，**复用模式可以直接从索引表达式读出**（Tab. III）：

| 被切分的 rank | Input 复用 | Output 复用 | Filter 复用 |
|---|---|---|---|
| 行、列（$P,Q$） | 卷积复用（块部分重叠） | 无（块不重叠） | 完全复用（每块都要整张 Filter） |
| 输入通道（$C$） | 完全复用 | 完全复用 | 无 |
| Token（$M$） | 无 | 无 | 完全复用 |

以切 $P$ 为例：$P$ 在 Input 中以 $p+r$ 出现，所以 Input 块是滑窗、部分重叠（卷积复用）；$P$ 在 Output 中单独出现，所以 Output 块不重叠；$P$ 不在 Filter 中出现，所以每个运算块都要访问整张 Filter。这张表是后面所有经验法则的源头：**切某个 rank，意味着不含该 rank 的张量必须整张保留才能避免重复取数**。

用案例研究里的 conv+conv 融合集（Tab. X）把这套推理走一遍。两层 3×3 卷积写成：

$$
\begin{aligned}
\text{Fmap2}_{m1,p1,q1}^{M1,P1,Q1}&=\text{Fmap1}_{c1,\,p1+r1,\,q1+s1}^{C1,P1,Q1}\,\text{Filter1}_{c1,m1,r1,s1}^{C1,M1,R1=3,S1=3}\\
\text{Fmap3}_{m2,p2,q2}^{M2,P2,Q2}&=\text{Fmap2}_{c2,\,p2+r2,\,q2+s2}^{C2,P2,Q2}\,\text{Filter2}_{c2,m2,r2,s2}^{C2,M2,R2,S2}
\end{aligned}
$$

若只切最后一层的 $P2$，则 Fmap3 沿行分块、互不重叠；Fmap2 作为第二层的输入，其块是带 halo 的滑窗，相邻迭代在重叠区复用——这就是 Fmap2 存在"保留还是重算"选择的原因；Filter2 不含 $P2$，每个 Fmap3 块都要整张 Filter2，于是要避免反复取数就得把 Filter2 整张留在片上。再往回推一层，Fmap2 的每个块又需要 Fmap1 的一个更大的滑窗区域与整张 Filter1。于是"切 $P2$"的代价是 **Filter1 与 Filter2 整张驻留**，收益是 Fmap1、Fmap2 只保留块。Tab. X 的形状约束里 $C1=M1=C2=M2$，通道数越多 filter 越大，这正是 §VI-B 说"$P2$ 调度在通道多时需要大 buffer"的来源。相比之下，pwise+dwise+pwise 融合集里第一层 Fmap1 的索引是 $p1,q1$（没有 $p1+r1$），逐点卷积没有卷积复用，Fmap2 的块不会重叠，也就没有保留—重算的选择；深度卷积层的 $M2$ 同时出现在 Fmap2、Fmap3 与 Filter2 上，意味着切 $M2$ 时 Filter2 不再被完整复用——MobileNet 风格的层在 LoopTree 的眼里与标准卷积截然不同。

### 3.2 块处理调度与并行度

§III-B 规定调度必须满足"一层输出立即被下一层消费"：若 Conv1 的 Tile0 先于 Tile1 处理，则产出 Fmap2 Tile0 先于 Tile1，于是消费它们的 Conv2 Tile0 也必须先于 Conv2 Tile1。块的遍历顺序由被切分 rank 的排列给出，类似循环嵌套从外到内：$P2,Q2$ 表示先沿行内 $Q2$ 遍历再换行（光栅扫描），$Q2,P2$ 则先沿列遍历。

§III-C 的并行度选择描述相邻层块之间的相对时序：顺序（Fig. 7b）或流水（Fig. 7a）。论文承认这一项不解决 §II-D 的任何局限，加入它只是为了能完整复现已有加速器。

### 3.3 数据保留：统一"保留—重算"与"保留—重取"

§III-D 先给出一个重要观察：前人把重计算当作独立设计选项 [16, 21]，但它其实是调度与保留选择的**后果**。于是两类决策可以用同一机制表达：

- 对每个张量，选"**最后一个被切分以形成保留块的 rank**"（可以是某个被切分 rank，或不保留）以及保留它的 buffer。以切 $P2,Q2$ 为例，Fmap2 可以整张保留、按 $P2$ 切块保留、或按 $P2+Q2$ 切块保留。
- 保留块越大复用越多。按 $P2$ 保留时，$Q2$ 迭代之间和 $P2$ 迭代之间都有复用（Fig. 8b、8c）；按 $P2,Q2$ 保留时，只有 $Q2$ 迭代之间有复用，因为跨 $P2$ 迭代时重叠区的数据不保证还在 buffer 里。
- 约束：**中间 fmap 的保留块必须不小于层间实际产出的中间块**，所以中间 fmap 的保留选择只能在层间 tiling 所切分的 rank 中选；而非中间张量（输入 fmap、filter）的保留选择可以来自包括层内 mapping 在内的任何被切分 rank。

### 3.4 层内 mapping

§III-E 说明块内元素的处理顺序不是本文重点，LoopTree 直接继承了前人 [33, 27, 35–37] 的能力：逐层独立的层内 tiling、多级存储层次映射、块串行或并行、非完美因式分块（imperfect factorization [37]）、per-tensor 保留（Zigzag [27] 称之为 uneven mapping）。

### 3.5 LoopTree 模型的三步分析

**第一步：块形状分析（§IV-A，Fig. 10）**。从最后一层运算块出发：(1) 已知最后一层运算块；(2) 由依赖算出其输入 fmap 的数据块；(3) 减去上一迭代已保留的部分，得到真正需要新产出的部分；(4) 为产出这部分所需的倒数第二层运算块（可能包含重算）；(5) 回到步骤 (1) 处理更前一层，直到第一层。实现上，运算块和数据访问关系都用等式/不等式约束的仿射集合表示（Fig. 11），依赖推导和集合运算交给 ISL [39]。

**第二步：逐块硬件动作计数（§IV-B）**。因为逐层独立分析，方法与逐层框架 [33, 35, 36, 27, 37] 类似（LoopTree 的分析基于 Timeloop [33]），但用集合/关系运算实现以兼容第一步结果。两个值得注意的能力：分析**时间上的数据复用**对 buffer 层级间传输次数的影响（同一数据在两次迭代间被同一 buffer 需要，则不从父 buffer 重取）；分析**空间上的复用**（多个计算单元同时需要同一数据）对读次数的影响（检测组播，只计一次父 buffer 读，并计算 NoC 跳数）。输出是每个 buffer 的读写次数、每个网络的跳数、计算单元处理所有运算的延迟。**相同形状的块行为相同，只分析一次。**

**第三步：最终指标（§IV-C）**。

- *延迟*：顺序处理时为各块延迟之和。流水时更复杂——因为复用部分不需重算，不同迭代的块运算量不同（Fig. 10 中 Tile0 与 Tile1 的 Conv2 运算数不同）。LoopTree 的算法先把各阶段按无并行的顺序排开（Fig. 12b），找出可被流水隐藏的延迟 HiddenLatency₁～₃，取**最小值**作为实际隐藏量，总流水延迟 = 顺序延迟 − 隐藏延迟。此前算出的只是计算延迟；再把各 buffer 读写次数除以带宽得到访存延迟，取二者较大者为最终延迟。模型假设处理过程中做数据布局重排且不增加延迟（引用 Tong 等 Feather [40]），并假设采用 Buffets [41] 式显式数据编排、流水停顿可忽略。
- *能耗*：各动作计数乘以 Accelergy [42] 从架构描述生成的单位能耗。
- *buffer 占用*：由块形状推断每个 buffer 必须容纳的数据，报告**最大**占用。
- *片外传输*：按块累加，也可报告其他 buffer 间传输。

### 3.6 验证方法：5 个加速器、最差 4%

§V 用 C++ 实现 LoopTree，作为 Timeloop [33] 的扩展，集合运算用 ISL [39]，能耗后端用 Accelergy [42]。验证对象覆盖 CNN 与 Transformer、不同切分 rank、顺序与流水并行（Tab. V）：

| 设计 | DNN 类型 | 层类型 | 切分 rank | 保留-重算 | 并行 | 对比指标 | 最大误差 |
|---|---|---|---|---|---|---|---|
| DepFin [43] | CNN（MC-CNN、FSRCNN 等 [44, 45]） | conv, dwise, pwise | Row, column | 全保留 | 顺序 | 能耗、容量、片外传输 | 0% |
| Fused-layer CNN [16] | CNN（AlexNet、VGG）[4, 3] | conv | Row, column | 全保留 | 流水 | 延迟、容量、片外传输 | 1.2% |
| ISAAC [17] | CNN（VGG）[3] | conv | Column | 全保留 | 流水 | 能耗、容量 | 4% |
| PipeLayer [18] | CNN [4, 3] | conv | Batch | 全保留 | 流水 | 延迟 | 3.3% |
| FLAT [30] | Transformer（BERT）[6] | self-attention | Heads, tokens, batch | 全保留 | 顺序 | 延迟、容量、片外传输 | 3.4% |

（来源：原文 Tab. V。）

几个细节（§V-C）：对 DepFin，能耗和片外传输量与论文**完全一致**；对 Fused-layer CNN，因为原文只报告 BRAM 数量，作者按架构描述做了仿真作参考，延迟 422 vs 综合 427 kcycles，片外传输 611 KB（模型/参考）vs 688 KB（综合后），误差均在 1.2% 内，原文未报告能耗（Tab. VI）；对 ISAAC，buffer 容量与原文一致（VGG-1 的 conv1 为 1.96 KB，conv2/3/5 各 21 KB，Tab. VII），能效误差至多 4%，作者归因于 LoopTree 的"动作计数"建模与 ISAAC 的"功率—吞吐"模型之间的细微差异；对 PipeLayer，流水加速比 AlexNet 4.8/4.8、VGG-A 7.9/8.0、MNIST-A 2.0/2.0、MNIST-B 2.9/3.0（Tab. VIII，LoopTree/原文），差异可能来自未建模的 ReRAM 加载权重延迟；对 FLAT，所有实验误差不超过 3.4%，延迟差异最大，源于 FLAT 仿真器中未建模的权重加载与脉动阵列启动。

## 4. 实验与结果

### 4.1 案例研究设置

§VI 用三个融合集（Tab. X）做案例研究，每个案例把某些选择设为自变量、其余搜索以优化某个指标（Tab. IX）：

| 融合集 | Einsum 特征 | 形状约束 | 模仿对象 |
|---|---|---|---|
| conv+conv | 两层 3×3 卷积，Input 索引含 $p+r$（卷积复用） | 行数 $P1=Q1=P2=Q2$；通道 $C1=M1=C2=M2$（加粗者为变量） | ResNet block [34] |
| pwise+dwise+pwise | 逐点层无卷积复用（索引为 $p1$ 而非 $p1+r1$）；深度层无通道复用（$M2$ 被 Fmap2/Fmap3/Filter2 共享） | $P1=Q1=P2=Q2$；$C1=M3$；$C1=\frac{M1}{6}=\frac{M2}{6}=\frac{C3}{6}$ | MobileNetv2 block [1] |
| fc+fc | 两层全连接，只有完全复用与不复用 | $M1=M2$；$E1=D2$；$D1=E2=1024$ | Transformer FFN [8] |

案例 D（§VI-D）只用 conv+conv 且不考虑重计算；案例 E（§VI-E）额外用了一个三层卷积融合集 conv+conv+conv（它有两个中间 fmap，可分别决策）。Tab. IX 给出了每个案例中哪些选择是自变量、哪些交给搜索：案例 B 把切分 rank 与调度设为自变量、tile 形状与保留策略搜索、重算策略在"不允许重算"的约束下确定；案例 C 同样以切分 rank 与调度为自变量，但允许搜索保留—重算；案例 D 以保留策略（非中间张量 per-tensor 还是统一）为自变量，搜索其余；案例 E 以中间 fmap 的保留—重算是否逐张量为自变量；案例 F 全部交给搜索，比较 tiled fusion 与基线。这种"控制变量 + 搜索其余维度"的做法，是案例研究能给出干净结论的原因。

### 4.2 五条 Takeaway 与对应数据

**Takeaway 1（§VI-B）：所需片上 buffer 容量最小的切分与调度，往往是"完整复用最小张量"的那个。** 实验在"达到算法最少片外传输（假设无限片上容量）且不重算"的前提下比较不同切分/调度所需的 buffer 容量（Fig. 14）。切分与调度的影响巨大：$P2$ 与 $C2$ 调度所需容量可相差 **10×**。原因是切分方式决定哪个张量必须整张保留——conv+conv 用 $P2$ 调度时 Filter1、Filter2 被每个运算块完整复用，通道多时它们很大；而含 $P2$ 的张量（如 Fmap1）随 $P2$ 增大而增大、Filter 不随之增大，所以 $P2$ 大时切 $P2$ 反而更省。推论：**最优选择倾向于对应最大的 rank**。pwise+dwise+pwise 趋势类似，但 MobileNet 的 filter 总量小，于是 $P3$ 调度在更多形状下最优。fc+fc 同理：$M2$ 调度要整张保留 filter，$D2$ 调度要整张保留 Fmap1 和 Fmap3。

**Takeaway 2（§VI-C）：保留—重算、切分 rank、调度必须一起探索。** Fig. 15 画 pwise+dwise+pwise 的"重计算量—容量"Pareto 前沿：(a) 无重算时最优是 $P3$，允许重算后变为 $P3,C3,Q3$（Fig. 15b）或 $P3,Q3$（Fig. 15c）；(b) 不同形状下最优不同，所以必须从广泛的切分集合中搜索；(c) Pareto 前沿斜率不同——$C3,P3,Q3$ 调度下 Fmap1、Fmap4 必须整张保留，缩小 Fmap2/Fmap3 块对总容量贡献小，前沿陡峭；$P3,Q3$ 下 fmap 占大头，缩小 fmap 块收益大。此外 **fc+fc 融合集没有任何保留—重算选择**，因为所有切分方式下中间 fmap 块都不重叠。

**Takeaway 3（§VI-D）：per-tensor 保留能显著降低所需容量，因为它让保留块匹配每个张量各自的最小形状。** 对比"所有张量同一保留策略"与"逐张量策略"（conv+conv，不重算，Fig. 16）：正文称 per-tensor 保留最多可降 **9×**，Fig. 16 图注则写"最多 40%"（两处数字不一致，见文末核对记录）。机制见 Fig. 16b 的容量分解：统一保留时 Filter1、Filter2 不得不保留比"避免重复取数"所需更大的块；逐张量保留后它们的占用大幅缩小。

**Takeaway 4（§VI-E）：逐中间 fmap 的保留—重算决策能减少重算的"复合效应"。** conv+conv+conv、$P3,Q3$ 调度下，Fmap2、Fmap3 各自可选"跨 $P3$ 保留"或"跨 $Q3$ 保留"。混合策略在同等重算量下容量更小；而且 **重算 Fmap2、保留 Fmap3** 优于反过来——重算 Fmap3 需要保留更多 Fmap2 作为输入，或者让 Fmap2 的重算量增加。前人 [16] 称之为重计算的复合效应（compounding effect）。

**Takeaway 5（§VI-F）：当 buffer 容量远低于达到算法最少片外传输所需时，fused-layer 数据流往往不如逐层执行。** Fig. 18 在 conv+conv（$P2,Q2$ 最优的形状）上比较"tiled fusion"与"逐层或 untiled fusion 中取优"的基线（不重算）。两个原因：中间 fmap 的层间复用每个激活只省一次读、一次写；而层内复用丰富得多——64 通道时一个激活被 $3\times3\times64=576$ 个运算读取（边界除外）。容量受限时先榨取层内复用更划算。但 tiled fusion 达到算法最少传输所需容量远小于必须整张保留的基线，这是层间 tiling 的优势。论文也指出例外：逐元素运算几乎没有层内复用，或计算单元特别高效使重算便宜时，融合可能仍然占优。

### 4.3 "10× buffer 容量降低"到底是什么案例

摘要里的"up to a 10× buffer capacity reduction to achieve the same off-chip transfers"对应 §VI-D 的 **per-tensor 保留 vs 统一保留**案例（§II-D Limitation 4 也写"per-tensor retention may reduce buffer capacity by 10×"），具体场景是 conv+conv 融合集、不重算、以片外传输最少为目标。注意同一实验正文写 9×、图注写 40%，读者引用时应以"最多约一个数量级"为稳妥表述。另一处 10× 出现在 §VI-B（$P2$ 与 $C2$ 调度之间的容量差），两者不要混用。

### 4.4 实验设置的局限

- 所有 5 个验证对象在 Tab. V 中都是"全保留、不重算"，也就是说**重计算路径的准确性没有经过硬件数据验证**，只在案例研究中使用。
- 验证依赖原文公开数据：Fused-layer CNN 原文没有能耗，作者只好自建仿真器做参考；片外传输 688 vs 611 KB 的差异被归因于理想内存布局假设。
- 案例研究的融合集是人为构造的小组合（2～3 层），不是整网；论文没有报告搜索耗时。
- 延迟模型假设数据重排零开销与 Buffets 式显式编排，这两点在通用商业 NPU 上未必成立。

## 5. 对端侧编译器 / Depth-First 融合的启示

这篇论文虽然面向加速器设计者，但它的 taxonomy 几乎可以逐条映射到图编译器的融合 pass 上。以下是可操作的建议：

1. **用"最后一层切 rank + 块形状 + 循环顺序"三元组来表达一个融合组的 tiling，而不是为每个融合模板手写 shape 推导。** 在 Ascend / Kirin 这类有 UB、L1 分级存储的 NPU 上，做 Conv+BN+ReLU 或多卷积 LBDF 式融合时，编译器真正需要决定的正是"对融合组最末层切哪个维度、块多大、按什么顺序遍历"；前面各层的 tile 形状与 halo 都可以沿数据依赖反推（§IV-A 的五步法）。把这一步做成通用的依赖反推器（论文用 ISL 多面体实现），新增一种融合模式只需提供 Einsum 描述。

2. **把"保留还是重算"做成逐张量、逐中间 fmap 的决策变量，而不是融合模板里的硬编码。** 具体做法：对每个中间 fmap，候选集是"跨哪个被切分 rank 保留 / 不保留（即重算）"；对权重和输入 fmap，候选集是"整张 / 按 rank 分块 / 不保留（重取）"。搜索时用 Takeaway 1 作剪枝初值（切最大 rank、整张复用最小张量），再用 Takeaway 2 校正（允许重算后最优切分会改变）。Takeaway 4 告诉我们优先级：**重算靠前的中间 fmap、保留靠后的**，复合效应更小。

3. **在融合搜索里保留"不融合"作为候选，并用容量阈值判断。** Takeaway 5 说明当可用片上容量远低于达到最少片外传输所需时，逐层执行更优。编译器可以对每个候选融合组先用 LoopTree 式解析模型估一下"算法最少传输所需容量"，若 L1/UB 容量远低于此，就回退到逐层 + 层内复用优化，而不是硬融合后让片外传输反弹。

4. **注意 fc+fc（以及更一般地，中间块不重叠的融合）不存在重计算选项。** 对 Transformer FFN 的两层 MatMul 融合，不要浪费搜索预算去枚举保留—重算策略；真正决定容量的是切 token 维还是 embedding 维（§VI-B 对 $M2$ 与 $D2$ 调度的分析）。

5. **优先用解析模型做搜索、用仿真做验证。** LoopTree 的三步分析（块形状 → 动作计数 → 指标）和"独特块形状只分析一次"的去重，是把 DSE 做快的关键；在编译器里可以对应为"按 tile 形状缓存代价"的 memoization。

## 6. 局限与开放问题

- **融合集是给定的。** LoopTree 不决定融合哪些层，需要与 Optimus、SET、ConvFusion 等配合（§VII-B）。
- **重计算路径缺乏硬件级验证**（见 §4.4）。
- **延迟模型的理想化假设**：数据布局重排零开销、显式数据编排、流水停顿可忽略；对带有复杂 NoC 或软件调度开销的真实芯片需要修正。
- **层内 mapping 沿用 Timeloop 体系**，对脉动阵列等空间架构的建模粒度受限于前人框架。
- **数字不一致**：per-tensor 保留的收益在摘要/§II-D 写 10×、§VI-D 正文写 9×、Fig. 16 图注写 40%，论文未解释差异。
- **开放问题**：如何把 LoopTree 与融合集搜索、与多核/多 cluster 的并行调度结合；fc+fc 之外，注意力层（FLAT 已验证）在更大融合集下的重计算收益如何；模型能否扩展到稀疏与量化带来的不规则访问。

## 7. 面试与工作中怎么讲这篇

**Q：LoopTree 相比 Timeloop / Zigzag / DeFiNES 的核心增量是什么？**
A：三点。（1）层间 tiling 由最后一层的 rank 切分定义、前面层靠依赖反推，而 Timeloop 类工具只做单层；（2）重计算被统一进"保留选择"——不保留即重算，与普通张量的"不保留即重取"同构，从而支持逐中间 fmap 的重计算决策，这是 DeFiNES（全部中间 fmap 同一策略）不具备的；（3）支持 per-tensor 保留并同时支持任意 rank 切分，Tab. I 里此前没有一个框架同时做到。

**Q：为什么"切最大的 rank"通常最省 buffer？什么时候会反转？**
A：切某个 rank 后，不含该 rank 的张量会被每个运算块完整复用，要避免重复取数就得整张保留；含该 rank 的张量只保留一块。所以让最大的张量被切块、最小的张量整张保留，总容量最小——而含最大 rank 的通常就是最大的张量。反转发生在允许重计算时（Takeaway 2）：最优切分可能从 $P3$ 变成 $P3,C3,Q3$；以及 filter 比 fmap 大的形状下，以 $P$ 开头的调度必须整张保留大 filter，不再占优。

**Q：LoopTree 的 4% 误差是怎么验证出来的？可信吗？**
A：用 5 个已发表加速器各自论文里的 DNN 和公开数据，对比延迟、能耗、容量、片外传输（Tab. V）：DepFin 0%、Fused-layer CNN 1.2%、ISAAC 4%、PipeLayer 3.3%、FLAT 3.4%。要注意每个设计只对比了原文公开的指标，而且 5 个都是全保留、不重算的设计，所以 4% 说明的是"层间 tiling + 流水延迟"这部分建模准确，不能直接外推到重计算场景。

**Q：如果让你在手机 NPU 的编译器里落地一条结论，你选哪条？**
A：Takeaway 5 的"容量阈值"判断：先估达到最少片外传输所需的容量，若远大于可用 L1/UB 就不要融合，走逐层 + 层内复用。它最容易被忽略——很多融合 pass 默认"能融就融"，结果在小 buffer 上片外传输反而增加。

**Q：fc+fc 为什么没有重计算选项？**
A：重计算的前提是不同迭代的中间 fmap 块有重叠。全连接层的中间 fmap 索引只有 $m$ 和 $d/e$，按 token 或 embedding 切分后各块互不重叠，所以"不保留"只会导致需要重取，而不是重算——而中间 fmap 又不会写回片外，于是唯一选择就是保留。

## 8. 参考资料

- 原文：[arXiv:2409.13625](https://arxiv.org/abs/2409.13625)（v4，IEEE TCAS-AI 2024，DOI 10.1109/TCASAI.2024.3461716）
- LoopTree 教程仓库：[Accelergy-Project/looptree-tutorial](https://github.com/Accelergy-Project/looptree-tutorial)
- 前作与被验证对象：
  - Alwani et al., Fused-Layer CNN Accelerators, MICRO'16（[DOI](https://doi.org/10.1109/MICRO.2016.7783725)）
  - Parashar et al., Timeloop, ISPASS'19；Wu et al., Accelergy, ICCAD'19；Verdoolaege, ISL, ICMS 2010
  - Mei et al., DeFiNES, HPCA'23；Mei et al., Zigzag, IEEE TC 2021
  - Zheng et al., TileFlow, MICRO'23
  - Cai et al., SET: Inter-layer scheduling space definition and exploration for tiled accelerators, ISCA'23（[DOI](https://doi.org/10.1145/3579371.3589048)）；Tan, Zhu, Ma, Cocco, ASPLOS'24（[DOI](https://doi.org/10.1145/3617232.3624865)，LoopTree 未引用，与本系列第 02 篇 SoMa 对比时使用）
  - Kao et al., FLAT, ASPLOS'23（[arXiv:2107.06419](https://arxiv.org/abs/2107.06419)）；Goetschalckx et al., DepFin, JSSC 2023；Shafiee et al., ISAAC, ISCA'16；Song et al., PipeLayer, HPCA'17
- 扩展 Einsum 相关：Hegde et al., ExTensor, MICRO'52；Nayak et al., FuseMax, MICRO'24；Odemuyiwa et al., EDGE, arXiv:2404.11591

<!-- 事实核对记录
1. Tab. I / Tab. III / Tab. IV / Tab. V / Tab. VI / Tab. VII / Tab. VIII / Tab. X 的内容与数字均来自抓取到的 arXiv v4 HTML 对应表格；Tab. V 中 "Max. error" 列：DepFin 0、Fused-layer CNN 1.2、ISAAC 4、PipeLayer 3.3、FLAT 3.4。
2. "10×"：摘要与 §II-D Limitation 4 指 per-tensor 保留；§VI-B 指 P2 与 C2 调度容量差。§VI-D 正文写 per-tensor 保留 "up to 9×"，Fig. 16 图注写 "up to 40%"，原文自身不一致，本文已标注。
3. "重计算减 2× 容量、增 10% 计算"来自 §II-D Limitation 2。
4. Takeaway 1～5 的措辞为对原文 Takeaway 段落的转述，数字来自对应小节正文。
5. LoopTree 原文未引用 Cocco；本文关于 Cocco 的描述（作者、会议、"探索融合哪些层带来 1.89%～50.33% 提升"）来自 SoMa 论文（arXiv:2501.12634）的引言与参考文献 [49]。
6. 全文约 1.0 万英文词为按 HTML 正文（不含参考文献）估算。
-->
