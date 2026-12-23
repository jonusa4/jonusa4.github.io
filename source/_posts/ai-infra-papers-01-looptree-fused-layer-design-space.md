---
title: AI Infra 论文精读（01）：LoopTree——把 Fused-Layer 数据流变成可系统探索的设计空间
date: 2026-12-23 09:00:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, Fused-Layer, 算子融合, 端侧, 性能优化]
math: true
mermaid: true
---

> 论文：LoopTree: Exploring the Fused-layer Dataflow Accelerator Design Space（Michael Gilbert、Yannan Nellie Wu、Joel S. Emer、Vivienne Sze / MIT EECS，Emer 兼 NVIDIA，Wu 现于 Google、工作完成于 MIT；IEEE TCAS-AI 2024，DOI 10.1109/TCASAI.2024.3461716；arXiv v4，2024-10-14）· [arXiv:2409.13625](https://arxiv.org/abs/2409.13625) · [LoopTree 教程仓库](https://github.com/Accelergy-Project/looptree-tutorial) · 本文约 15000 字，阅读约 40 分钟。覆盖范围：arXiv 全文 v4（含验证与案例研究；论文无附录）。
> 标注约定：**【原文】**= 论文明确写出的内容（附节/式/图表号）；**【推导】**= 本文明示的推导或解释；**【推演】**= 本文作者的工程推演；**【假设】**= 待验证假设。

> 说明：本文未阅读 LoopTree 源码与教程仓库内容，§8 中涉及源码结构的部分只给出明确标注的【推演】建议实现。§6、§7 的小规模手算实例（22×22 → 7×7 stride 2 → 8×8 → 3×3 → 6×6）为本文自造，所有数值已用脚本核对，但属于【推演】而非论文原例。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | LoopTree: Exploring the Fused-layer Dataflow Accelerator Design Space |
| 作者与机构 | Michael Gilbert、Vivienne Sze（MIT EECS）；Joel S. Emer（MIT EECS 兼 NVIDIA）；Yannan Nellie Wu（MIT，现 Google）【原文，作者脚注】 |
| 发表时间、会议或期刊 | IEEE Transactions on Circuits and Systems for Artificial Intelligence（TCAS-AI），2024；arXiv v4 2024-10-14 |
| 原文与官方代码链接 | [arXiv:2409.13625](https://arxiv.org/abs/2409.13625)；教程 [Accelergy-Project/looptree-tutorial](https://github.com/Accelergy-Project/looptree-tutorial)（论文脚注 2 给出） |
| 研究领域 | DNN 加速器的数据流建模与设计空间探索（Design Space Exploration, DSE） |
| 研究对象及硬件平台 | Fused-layer（层融合）数据流加速器的解析性能模型；验证对象为 DepFin、Fused-layer CNN、ISAAC、PipeLayer、FLAT 五个已发表加速器（Tab. V） |
| 阅读难度与前置知识 | 中高。需要：卷积的 Einsum 表示、循环分块（tiling）与数据复用、片上/片外存储层次、Timeloop 类解析建模的基本概念 |
| 复现条件 | 需要 Timeloop/Accelergy 生态（论文称 LoopTree 以 C++ 实现、基于 ISL 库做集合与关系运算）；复现验证结果需要五个对照加速器的原始论文数据 |

**一句话总结**：LoopTree 把"层融合数据流"的四个维度——按哪些 rank 分块、按什么顺序遍历 tile、每个张量保留多大粒度、每个中间 fmap 是否重计算——统一成一个可以用解析模型快速评估的映射空间（mapspace），并证明这四个维度必须**组合探索**才能找到高效设计。【原文，§I、§III】

- **原来有什么问题**：已有的 fused-layer 加速器和 DSE 框架各自只支持这个空间的一个子集——有的只能分行/列、有的不支持重计算、有的要求所有中间 fmap 使用同一种保留策略、有的不支持逐张量保留（Tab. I）。【原文，§II-D】
- **作者发现了什么**：重计算不是独立的设计选项，而是"调度顺序 + 保留选择"的**后果**：若某次运算需要访问一个既未保留在片上、也无法从片外重取的中间激活，就只能重算（§III-D）。基于此，中间 fmap 的"保留-重计算"与非中间张量的"保留-重取"可以用同一套表示法描述。
- **提出了什么**：更大的设计空间、一套系统的分类法（Tab. IV 的六类映射选择）、以及解析模型 LoopTree：从最后一层的 tile 形状反推所有层的 tile 形状（§IV-A），按 tile 统计硬件动作次数（§IV-B），再汇总为延迟、能耗、缓冲占用与片外传输（§IV-C）。
- **效果如何**：对五个已发表加速器的复现误差最大 4%（Tab. V）；案例研究显示分区 rank 与调度选择可使所需片上容量相差达 10×（§VI-B），重计算可以 2× 缩减容量而只增加约 10% 计算（§II-D 引述 §VI 结果），逐张量保留可缩减容量（§VI-D，正文写 9×、摘要与 §II-D 写 10×，Fig. 16 图注写 40%，三处口径不一致，详见 §10）。
- **有哪些限制**：模型假设理想数据布局与显式数据编排，不建模流水线停顿（§IV-C1）；融合集合（fusion set）由用户给定，不负责寻找最优融合边界（§III 开头）；片上容量远小于达到算法最少片外传输所需容量时，融合数据流常常不如逐层处理（Takeaway 5，§VI-F）。

**全文阅读地图**：§I–II 给出动机与四个局限 → §III 定义扩展后的映射空间（分块、调度、并行、保留、层内映射）→ §IV 描述 LoopTree 模型的三步分析与四类输出指标 → §V 用五个加速器验证 → §VI 用六组案例研究解释各选择如何交互并给出五条 Takeaway → §VII 相关工作 → §VIII 结论。

## 3. 背景知识与技术演进

### 3.1 技术演进的五个问题

**1. 最原始的方案是什么？为什么？** 逐层（layer-by-layer）处理：一个层的所有运算完成后再做下一层。这样做的好处是同一层的运算被调度在一起，层内复用（intra-layer reuse，例如同一个滤波器被所有输出像素复用）很容易挖掘；编译与硬件控制也最简单。【原文，§I】

**2. 传统方案的数据流与复杂度？** 逐层处理的代价是层间复用缺失：前一层要**整张**产出中间 fmap 后，后一层才开始消费，于是中间 fmap 必须写到片外再读回来。对 shape 为 $H\times W\times C$、每个激活 $b$ 字节的中间层，这一来一回就是 $2\cdot H\cdot W\cdot C\cdot b$ 字节的片外流量，与计算量无关。【推导】

**3. 规模或硬件变化时出现什么瓶颈？** 片外带宽有限、片外访问能耗高于片上（§I）；同时片上缓冲占芯片面积的很大份额（§I 引 Eyeriss、TPU v4i 等）。于是出现两难：要层间复用就得把整张中间 fmap 留在片上（容量不够），不留就得反复跑片外（带宽/能耗吃亏）。

**4. 之前的改进解决了什么、遗留了什么？** Alwani 等人在 MICRO'16 提出的 fused-layer CNN 加速器把层按行分块，使中间 fmap 的一个 tile 被算出来后立刻被下一层消费，用完即释放，于是任一时刻只需保留一个 tile（§I，Fig. 1(c)(d)）。此后 TANGRAM、ISAAC、PipeLayer、FLAT、DepFin 等在不同维度上扩展，DeFiNES、Optimus、SET、ConvFusion、TileFlow 等则提供了 DSE 框架。但 Tab. I 显示：只有 TileFlow 支持任意 rank 分区，只有 DeFiNES 支持全部重计算选择，没有任何先前工作支持逐中间 fmap 的重计算选择，DeFiNES/ConvFusion/ZigZag 一脉支持逐张量保留但不同时具备前三项。

**5. 本文处于哪个位置？** 它不提出新加速器，而是提出一个**覆盖前述所有维度的统一映射空间 + 解析模型**，让"分块 × 调度 × 保留 × 重计算"可以一起搜索；同时它可以和任何寻找融合集合的方法（Optimus 的动态规划、SET 的模拟退火、ConvFusion 的 Pareto 过滤）配合使用（§VII-B）。【原文】

### 3.2 关键前置概念

**(a) 映射（mapping）与数据流（dataflow）**：映射是"运算与数据如何被分块、调度到缓冲和计算单元"的方式（§III 引 Eyeriss、Timeloop）。直观上，一个映射就是一组循环嵌套及其绑定的存储层次。最小例子：对 1D 卷积 $\text{Output}[m,p]=\sum_{c,r}\text{Input}[c,p+r]\cdot\text{Filter}[m,c,r]$（论文 Eq. 1），先遍历 $m$ 还是先遍历 $p$ 决定了 Input 与 Filter 谁被复用。本文的关系：LoopTree 评估的对象就是一个映射。

**(b) 扩展 Einsum 表示法**：论文用带形状上标的 Einsum 描述层，例如 Eq. 2：$\text{Output}_{m,p}^{M=4,P=6}=\text{Input}_{c,p+r}^{C=3,H=8}\text{Filter}_{m,c,r}^{M=4,C=3,R=3}$。大写字母是 rank（维度名），小写字母是索引，上标给出每个 rank 的大小，索引可以是仿射表达式（$p+r$）。本文的关系：**分块 = 切分 rank**，因此用 Einsum 描述层后，"哪些 rank 可以被切分"就自然对任意 rank 开放（§II-B）。

**(c) 分区 rank 决定复用模式**：Tab. III【原文】：切分 $P,Q$（输出行、列）时，输入 fmap 呈"卷积复用"（相邻 tile 部分重叠），输出无复用，滤波器完全复用；切分 $C$（输入通道）时，输入与输出完全复用，滤波器无复用；切分 $M$（输出通道/token）时，输入输出无复用，滤波器完全复用。这个表是后文所有 buffer 分析的根源。

**(d) 保留（retain）、重取（refetch）与重计算（recompute）**：保留 = 把数据留在片上供后续迭代复用；非中间张量（输入 fmap、滤波器）未保留时可以从片外重取；中间 fmap 未保留时无法重取（它从未被写到片外），只能重算（§III-D）。

**(e) 解析模型 vs 周期精确仿真**：解析模型用闭式表达式由"动作次数 × 单位代价"算出指标，速度比仿真器快可达 1000×，代价是保真度（§IV 引 SparseLoop）。本文的关系：LoopTree 是解析模型，验证误差 ≤4% 就是"快"与"准"之间的折中点。

**(f) 多面体（polyhedral）表示**：把运算集合与数据访问关系表示为由等式/不等式约束的仿射表达式集合（Fig. 11），集合运算（交、并、差）有高效实现（ISL 库）。本文的关系：LoopTree 的 tile 形状分析不显式枚举运算，而是对多面体做运算，存储与时间只与分块步数、rank 数成正比，而与 DNN 规模无关（§IV-A）。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 逐层处理（Eyeriss、TPU 等） | 一层算完再算下一层 | 层内复用充分；控制简单 | 中间 fmap 全部往返片外 | 用层间分块让中间 tile 即产即消 |
| Fused-layer CNN（Alwani，MICRO'16） | 按行分块、流水线处理相邻层 | 首次实现层间片上复用 | 只分 $P,Q$；重计算选择有限（Tab. I） | 分区任意 rank，重计算选择全部开放 |
| DeFiNES（HPCA'23） | 深度优先调度的解析建模 | 支持全部重计算选择 | 所有中间 fmap 必须同一重计算策略 | 逐中间 fmap 决策 |
| TileFlow（MICRO'23） | 树状分析融合数据流 | 任意 rank 分区 | 重计算仅子集；无逐张量保留 | 两者皆支持 |
| ZigZag / Maestro / Timeloop | 层内映射的解析 DSE | 成本模型成熟 | 不建模层间 tile 的反向推导 | 复用其层内分析，补上层间分析 |
| LoopTree（本文） | 统一映射空间 + 多面体解析模型 | 四维联合探索；≤4% 误差 | 融合集合需外部给定；不建模流水线停顿 | — |

## 4. 问题定义与瓶颈分析

### 4.1 形式化的问题

- **输入**：一个融合集合（用户已决定要融合的若干层，以 Einsum 给出，§III 开头）；一个架构（若干缓冲与计算单元）；一个映射（Tab. IV 的六类选择）。
- **输出**：该映射的延迟、能耗、各缓冲的最大占用、片外传输量（§IV-C）。
- **目标**：使设计者能在更大的映射空间里找到"片上容量 – 片外传输 – 重计算量"之间更优的折中。
- **约束**：缓冲占用不得超过容量（§IV-C3）；调度必须满足"上一层输出立即被下一层消费"的顺序约束（§III-B）；中间 fmap 的保留粒度只能是层间分块所切分的 rank 之一（§III-D 末段）。
- **假设**：两级存储层次（片上/片外）用于讨论保留（§III-D）；理想数据布局、显式数据编排使流水线停顿可忽略（§IV-C1）。

**优化目标、硬约束与评价指标的区分**：片上容量在 §VI-B–E 中是**评价指标**（为了达到算法最少片外传输需要多少容量），在 §IV-C3 中是**硬约束**（占用不得超过容量）；片外传输是优化目标；重计算量是代价。三者不能混为一谈——例如 Takeaway 5 说明，容量很小时追求片外传输最少反而会输给逐层处理。【推导】

### 4.2 根因分析：四个局限为什么是"根因"而不是"表象"

**【原文，§II-D】** 四个局限分别是：分块选择受限、重计算支持受限、无逐中间 fmap 重计算、无逐张量保留。它们的根因在于：**分块、调度、保留、重计算四者互相决定**。

- 分块决定复用模式（Tab. III），从而决定哪些张量必须整份驻留。例如对 conv+conv 融合集合，$P2$ 调度下 Filter1 与 Filter2 被每个运算 tile 使用，若不想反复从片外取，就必须整份保留——通道数多时它们会主导片上需求（§VI-B）。这就是"容量相差 10×"的来源。
- 分块决定是否存在重计算选择。按 $P$ 切分产生重叠 tile，于是有"保留重叠区还是重算"的选择；按 $C$ 切分 tile 不重叠，这个选择**根本不存在**（§II-C，Fig. 3）。所以重计算选项不能脱离分块独立评估。
- 保留与重计算决定输入侧的负担。重算后层 fmap 需要更多前层激活作为输入，前层若也选择重算，重计算量会层层放大——论文称之为复合效应（compounding effect，§VI-E 引 Alwani）。
- 逐张量保留之所以重要，是因为不同张量在给定调度下"避免重取所需的最小保留 tile"不同，统一保留粒度会迫使滤波器保留比必要更大的 tile（§VI-D）。

### 4.3 最小反例：按通道分块时没有重计算选择

**【推导】** 取两层 1D 卷积，$C=4$、$M=4$、$R=3$，把第二层的输入通道 $C2$ 切成两半（各 2 个通道）。第二层的输出 tile 0 只累加 Fmap2 的通道 0–1，tile 1 只累加通道 2–3；两个 tile 消费的 Fmap2 激活**集合不相交**，于是既没有重叠、也没有"保留重叠区"的问题——这正是 Fig. 3(b) 的要点。若换成按输出行 $P2$ 切分，tile 0 与 tile 1 需要的 Fmap2 行有 $R2-1$ 行重叠，选择才出现。

### 4.4 定量例子：为什么"最小复用的张量"决定容量

**【原文，§VI-B】** Takeaway 1：使所需片上容量最小的分区与调度，通常是**复用最小张量**的那一个。原因是完全复用的张量必须整份驻留；切分大张量（如 fmap）而整份保留小张量（如滤波器），总容量更小。论文指出：当行数多（$P2$ 大）时 $P2$ 调度更优，因为 Fmap1 的尺寸正比于 $P2$ 而 Filter1 不是；MobileNet 类块的滤波器总量小，于是 $P3$ 调度在更多 shape 下最优。**这一结论直接指导端侧 NPU 的融合策略：先看哪个张量最小，再决定切谁。**

## 5. 核心洞察与创新点

### 5.1 创新一：重计算是"调度 + 保留"的后果，而非独立选项

- **观察到什么现象**：先前的 fused-layer 工作把重计算当作一个独立的设计开关（Alwani、DeFiNES）。作者注意到，只要给定遍历顺序与保留选择，"某个中间激活是否可得"就已被决定——不可得就必须重算（§III-D）。
- **为什么可以利用**：这样可以把"中间 fmap 的保留-重计算"与"非中间张量的保留-重取"统一成同一种表示：为每个张量选择**最后一个被切分以形成保留 tile 的 rank**（可以是其中一个或"无"）以及保留它的缓冲。
- **改变了传统方案的哪一步**：把 DSE 的搜索变量从"分块 + 调度 + 是否重算"变成"分块 + 调度 + 每张量的保留粒度"，重计算量作为导出量被计算，而非被指定。
- **收益来自哪里**：不减少计算，而是**扩大可行空间并简化表示**——不限制空间的前提下减少搜索维度。
- **代价**：模型必须能从保留粒度推出每次迭代实际需要重算的部分（§IV-A 的 Step 3–4），实现上依赖多面体差集运算。
- **去掉会怎样**：退回 Tab. I 中"重计算：无/有限"的先前框架，§VI-C 显示的"重计算改变最优分块选择"的现象将无法被探索到。

### 5.2 创新二：任意 rank 分区 + 任意调度顺序的联合空间

- **观察**：Tab. III 表明分区 rank 决定三类张量的复用模式，而层 shape 多样（Fig. 4：ResNet-18 与 MobileNetv2 各层的宽度和通道相差数个量级），因此不存在对所有 shape 都最优的固定选择。
- **利用方式**：用户以 Einsum 给出层，任意 rank 都可切分，同一 rank 还可多次切分以对应多级缓冲（§III-A）；调度用 rank 的一个排列表示（§III-B），如 $P2,Q2$ 即光栅扫描（先横后竖）。
- **代价**：空间急剧变大，需要快速模型与外部搜索算法（§VII-C 提到动态规划、遗传算法、可微代理）。

### 5.3 创新三：只需指定最后一层 tile 形状，其余层反向推断

- **观察**：融合集合内各层 tile 之间由数据依赖严格约束，给定最后一层的运算 tile，其输入数据 tile、需要新算的部分、再上一层为产生这部分所需的运算 tile……都可以逐步推出（Fig. 10 的五步）。
- **收益**：用户只需指定少量参数；模型用多面体表示，存储与计算量只随分块步数和 rank 数增长（§IV-A）。
- **代价**：步与步之间需要做"从运算 tile 求数据 tile"和"从数据 tile 求运算 tile"的双向推导及集合差运算，实现不平凡（论文将细节留给开源文档，§IV-B 脚注 7）。

### 5.4 创新四：逐张量、逐中间 fmap 的保留选择

- **观察**：同一调度下，不同张量避免重取所需的最小保留 tile 不同（§VI-D）；有多个中间 fmap 时，对哪一个保留、对哪一个重算会影响重计算的复合（§VI-E）。
- **收益**：§VI-D 显示逐张量保留让滤波器只需保留更小的 tile；§VI-E 显示"重算 Fmap2、保留 Fmap3"比反过来所需容量更小。
- **去掉会怎样**：退回"所有张量同一保留粒度"的空间，容量偏大。

### 5.5 新旧方案对照

| 维度 | 先前 fused-layer DSE（Tab. I 范围内） | LoopTree |
|---|---|---|
| 可切分 rank | 多数限行/列/通道之一二 | 任意 rank，可重复切分 |
| 重计算 | 无 / 有限 / 全体同一 | 全部，且逐中间 fmap |
| 保留粒度 | 常为统一 | 逐张量 |
| 重计算的来源 | 独立开关 | 调度 + 保留的导出量 |
| tile 指定 | 各层分别指定 | 只指定最后一层，其余反推 |
| 模型 | 各自专用 | 解析模型，五个加速器 ≤4% 误差 |

### 5.6 数据流示意

```text
逐层处理（中间 fmap 整张往返片外）           Fused-layer（中间 tile 即产即消，仅保留重叠行）

 Fmap1 ──conv1──▶ Fmap2(整张) ──写DDR──▶ 读DDR ──conv2──▶ Fmap3     tile k:  Fmap1[k] ─conv1─▶ Fmap2[k] ─conv2─▶ Fmap3[k]
                                                              │                 │
                                                              │   重叠行 R2-1：保留则复用，不保留则重算
                                                              └── tile k+1 ──────────────────────────────▶ Fmap3[k+1]
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：LoopTree 的核心贡献不是某个新加速器，而是把"分块 × 调度 × 逐张量保留"统一成一个解析可评估的空间，并把重计算降格为这个空间的导出量。</div>

```mermaid
graph LR
  subgraph IN["映射空间输入（用户指定）"]
    EIN["Einsum 层描述<br/>融合集合共 L 层"]
    MAP["映射：只指定最后一层 tile 形状 T<br/>分区 rank π · 调度顺序 · 逐张量保留粒度 ρ"]
    ARCH["硬件架构<br/>缓冲层次 · 带宽 · 算力"]
  end
  subgraph LT["LoopTree 解析模型（论文 Fig. 9 三步）"]
    S1["① tile 形状分析（Fig. 10 五步）<br/>最后一层 OpTile → 输入 DataTile<br/>减去保留部分 → 未保留部分 = 前层 OpTile（含重算）"]
    S2["② 逐 tile 硬件动作计数<br/>缓冲读/写 · NoC 跳数 · 计算延迟<br/>相同 tile 形状只分析一次"]
    S3["③ 汇总最终指标<br/>延迟 = max(T_compute, T_memory)<br/>能耗 · 缓冲占用峰值 · 片外传输"]
  end
  subgraph OUT["输出：设计空间中的一个点"]
    DSE["（延迟, 能耗, 缓冲峰值, 片外字节）<br/>交给外部搜索算法比较"]
  end
  EIN -->|"层与数据依赖"| S1
  MAP -->|"T · π · ρ"| S1
  S1 -->|"每层每 tile 的（运算 tile, 数据 tile, 新算部分）"| S2
  ARCH -->|"带宽 / 单位能耗"| S2
  S2 -->|"各类动作次数"| S3
  ARCH --> S3
  S3 --> DSE
  classDef f01in fill:#fff3e0,stroke:#ef6c00,color:#000;
  classDef f01core fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef f01out fill:#e8f5e9,stroke:#2e7d32,color:#000;
  class EIN,MAP,ARCH f01in;
  class S1,S2,S3 f01core;
  class DSE f01out;
```

图 A（§5）：LoopTree 的整体机制——用户只给最后一层 tile 形状与映射（π、ρ），模型反推各层 tile、扣掉保留部分得到"必须新算"的部分，再把每个 tile 的动作次数汇总为延迟 / 能耗 / 缓冲峰值 / 片外字节。看这张图要抓住的一点：**重算不是输入，而是"减去保留部分"这一步的导出量**。

## 6. 数学建模与公式推导

本节先给论文自身的建模（Einsum、复用模式、模型输出），再按读者场景建立**行级 tile 的符号表与公式**（【推演】），最后用一组小 shape 完整手算。

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值范围 | 是否决策变量 |
|---|---|---|---|---|
| $L$ | 融合集合的层数 | — | ≥2 | 否（用户给定） |
| $R_i,S_i$ | 第 $i$ 层卷积核高、宽 | 元素 | ≥1 | 否 |
| $\sigma_i$ | 第 $i$ 层步长（行方向） | 元素 | ≥1 | 否 |
| $H_i,W_i,C_i$ | 第 $i$ 个 fmap 的高、宽、通道 | 元素 | ≥1 | 否 |
| $T$ | 最后一层输出行方向的 tile 高度 | 行 | $1\le T\le H_{L+1}$ | **是**（tile shape） |
| $n_T$ | 行 tile 数 | 个 | $\lceil H_{L+1}/T\rceil$ | 否 |
| $\pi$ | 调度顺序（被切分 rank 的排列） | — | 如 $P2,Q2$ | **是** |
| $\rho_j$ | 张量 $j$ 的保留粒度（最后一个被切分的 rank 或"无"） | — | 被切分 rank 的子集 | **是**（retain-recompute / retain-refetch） |
| $D_j$ | 从第 $j$ 层到第 $L$ 层的累计行 halo（stride 1 时） | 行 | $\sum_{i=j}^{L}(R_i-1)$ | 否（导出） |
| $N_j(k)$ | 第 $k$ 个 tile 需要的 Fmap$_j$ 行数 | 行 | — | 否（导出） |
| $X_j(k)$ | 第 $k$ 个 tile 中 Fmap$_j$ 需新算的行数 | 行 | — | 否（由 $\rho_j$ 导出） |
| $\text{MAC}_j$ | 第 $j$ 层总乘加次数 | MAC | — | 否 |
| $B_{\max}$ | 片上缓冲峰值占用 | 字节 | — | 否（评价指标/约束） |
| $Q_{\text{off}}$ | 片外总读写字节 | 字节 | — | 否（优化目标） |
| $P_{\text{eff}},BW_{\text{eff}}$ | 有效算力、有效带宽 | MAC/cycle、B/cycle | 硬件给定 | 否 |

### 6.2 论文基础：从 Einsum 看复用

**【原文，§II-B、Tab. III】** 对 1D 卷积 Eq. 1，切分 $P$ 时：$P$ 在 Input 中以 $p+r$ 出现，故 Input tile 成滑动窗、部分重叠（卷积复用）；$P$ 在 Output 中单独出现，故 Output tile 不重叠；$P$ 不在 Filter 中出现，故每个 tile 都需要整份 Filter（完全复用）。

**七步推导（切分 $P2$ 时的行数公式，stride 1）**：

1. **要解决什么**：给定最后一层 tile 高度 $T$，每层 fmap 需要多少行。
2. **出发点**：Fmap$_{L+1}$ 的第 $p$ 行由 Fmap$_L$ 的第 $p,\dots,p+R_L-1$ 行算出（Eq. 1 的滑动窗）。
3. **变换依据**：tile $k$ 覆盖输出行 $[kT,\,kT+T-1]$，对其每一行取输入行范围并求并集。
4. **各项含义**：$N_L(k)=[kT,\,kT+T-1+R_L-1]$，共 $T+R_L-1$ 行；多出的 $R_L-1$ 行是 halo（边界行）。
5. **递推**：对 Fmap$_{L-1}$，它需要产生 Fmap$_L$ 的 $T+R_L-1$ 行，再带自身 halo，得 $T+(R_{L-1}-1)+(R_L-1)$ 行。
6. **一般式**：$N_j(k)=T+D_j$，$D_j=\sum_{i=j}^{L}(R_i-1)$。
7. **成立条件**：各层 stride 为 1；忽略图像边界（无 padding 时最后一个 tile 的 halo 被截断，见 §6.5）。

**相邻 tile 的重叠（保留-重计算选择的来源）**：tile $k-1$ 与 tile $k$ 的 Fmap$_j$ 行区间分别为 $[(k-1)T,\,(k-1)T+T-1+D_j]$ 与 $[kT,\,kT+T-1+D_j]$，交集为 $[kT,\,kT+D_j-1]$，共 $D_j$ 行（当 $D_j\le T$）。于是：

$$
X_j(k)=\begin{cases}
T+D_j, & k=0\ \text{或}\ \rho_j=\text{“无”}\quad(\text{整块重算})\\[2pt]
T, & k\ge 1\ \text{且}\ \rho_j\ \text{覆盖该重叠}
\end{cases}
$$

**总重算量**：$\text{Extra}_j=(n_T-1)\,D_j$ 行，占无重算总量的比例约为 $D_j/T$。这一比例说明：**tile 越矮，重算比例越高**；而 tile 越高，缓冲越大。这就是行级 tile 的核心矛盾。

### 6.3 带步长的行数公式

当第 $j$ 层行方向步长为 $\sigma_j>1$ 时，Fmap$_{j+1}$ 的第 $r$ 行需要 Fmap$_j$ 的行 $[\sigma_j r,\,\sigma_j r+R_j-1]$。要产生 Fmap$_{j+1}$ 的行区间 $[a,b]$，需要 Fmap$_j$ 的行

$$
\text{rows}_j(a,b)=[\sigma_j a,\ \sigma_j b+R_j-1],\qquad \bigl|\text{rows}_j(a,b)\bigr|=(b-a)\,\sigma_j+R_j .
$$

注意这个量**不再是** $(b-a)+R_j-1$：步长把输入行的跨度拉大了 $(b-a)(\sigma_j-1)$ 行。当 $\sigma_j=2$、$R_j=7$ 时，产生 4 行输出需要 $3\cdot2+7=13$ 行输入，而不是 $4+6=10$ 行。相邻 tile 在 Fmap$_j$ 上的重叠同样按此公式计算。**【推演】** 这是论文 Eq. 1 未显式写出、但在多面体实现中由仿射索引自然得到的关系；端侧 stride-2 卷积极常见，所以值得单独记住。

### 6.4 缓冲占用与重计算的两个层次

**【推演】** 把 §6.2 的结论放进行缓冲视角，可以分成两个层次：

**(1) 一维行分块（只切 $P$）**：第 $k$ 个 tile 期间 Fmap$_j$ 的工作集是"保留的重叠行 + 新算的行"，两种策略下的峰值都是 $T+D_j$ 行。也就是说，**一维行分块下，重算并不节省该 fmap 自身的缓冲**，它改变的是（a）重算量；（b）需要前层提供的输入行数——重算 Fmap$_j$ 时需要 Fmap$_{j-1}$ 提供 $T+D_{j-1}$ 行而非 $T+R_{j-1}-1$ 行，这就是复合效应的入口。论文 Fig. 3 用两层一维的例子只是说明"选择存在"；§VI 中真正体现容量-重算权衡的案例（Fig. 15、Fig. 17）全部使用二维调度，这不是偶然。

**(2) 二维分块（切 $P$ 与 $Q$，调度 $P,Q$）**：保留粒度有两种本质不同的选择：

- 保留 $P$-条带（整行宽 $W_j$）：缓冲 $(T_P+D_j)\cdot W_j$，在条带内所有 $Q$ 迭代零重算，条带间保留行 halo 也零重算。
- 保留 $P,Q$-块（只保留上一个块）：缓冲 $(T_P+D_j)\cdot(T_Q+E_j)$，$E_j$ 为列向累计 halo；但换到下一行条带时，行 halo 区域 $D_j\times(T_Q+E_j)$ 不再可得，必须重算。重算比例约为 $\dfrac{D_j}{T_P+D_j}$，缓冲比例约为 $\dfrac{T_Q+E_j}{W_j}$。

取 $T_P=16$、$D_j=2$、$T_Q=32$、$E_j=2$、$W_j=112$：重算约 $2/18\approx 11\%$，缓冲约为 $34/112\approx 30\%$——这就是论文 §II-D 所引"重计算以约 10% 计算换 2× 容量缩减"一类的折中在真实 shape 下的数量级。

**(3) 整个融合集合的峰值**：$B_{\max}=\max_k\sum_{j}\bigl(\text{rows}_j(k)\cdot W_j\bigr)\cdot b+\sum_{\text{filter}}|\text{Filter}_i|\cdot b$，第一项按各张量的保留策略取相应行数/列数，第二项在滤波器整份保留时计入。

### 6.5 小规模数值完整手算：22×22 → 7×7 s2 → 8×8 → 3×3 → 6×6

**【推演】** 设单通道、每激活 1 字节、每乘加 1 MAC：

- Fmap1：$22\times22$；conv1：$R_1=S_1=7$，步长 $\sigma_1=2$，无 padding；
- Fmap2：$H_2=(22-7)/2+1=8$（$7.5$ 向下取整为 7 再加 1；Fmap1 第 21 行永远不会被用到）；conv2：$R_2=S_2=3$，步长 1，无 padding；
- Fmap3：$H_3=8-3+1=6$。

取 $T=2$，$n_T=3$，tile $k$ 覆盖 Fmap3 的行 $[2k,2k+1]$。

**第一步：每个 tile 需要的 Fmap2 行。** Fmap3 第 $p$ 行需要 Fmap2 行 $[p,p+2]$，所以 tile $k$ 需要 Fmap2 行 $[2k,2k+3]$，共 $T+R_2-1=4$ 行。

**第二步：每个 tile 需要的 Fmap1 行（用 §6.3 带步长公式）。** Fmap2 行 $[a,b]=[2k,2k+3]$ 需要 Fmap1 行 $[2a,2b+6]=[4k,4k+12]$，共 $(3)\cdot2+7=13$ 行。

| $k$ | Fmap3 行 | 需要的 Fmap2 行 | 需要的 Fmap1 行 |
|---|---|---|---|
| 0 | 0–1 | 0–3（4 行） | 0–12（13 行） |
| 1 | 2–3 | 2–5（4 行） | 4–16（13 行） |
| 2 | 4–5 | 4–7（4 行） | 8–20（13 行） |

<div class="f01b-fig" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:10px 12px;margin:14px 0;color:#222;overflow-x:auto;">
<style>
.f01b-fig .f01b-title{font-size:15px;font-weight:bold;color:#222;margin:0 0 4px 0;}
.f01b-fig .f01b-legend{font-size:12px;color:#222;line-height:2;margin:0 0 8px 0;}
.f01b-fig .f01b-sw{display:inline-block;width:12px;height:12px;border:1px solid #90a4ae;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;}
.f01b-fig .f01b-row{display:flex;align-items:flex-start;gap:10px;}
.f01b-fig .f01b-panel{background:#fff;border:1px solid #e0e0e0;border-radius:4px;padding:6px 8px;}
.f01b-fig .f01b-h{font-size:12px;font-weight:bold;color:#222;text-align:center;margin:0 0 5px 0;}
.f01b-fig .f01b-body{display:flex;align-items:flex-start;gap:4px;}
.f01b-fig .f01b-idx{display:grid;gap:3px;font-size:10px;color:#222;text-align:right;}
.f01b-fig .f01b-idx span{line-height:14px;}
.f01b-fig .f01b-idx34{display:grid;gap:3px;font-size:11px;color:#222;text-align:right;}
.f01b-fig .f01b-idx34 span{line-height:34px;}
.f01b-fig .f01b-g22{display:inline-grid;grid-template-columns:repeat(22,14px);gap:3px;border:1px solid #90a4ae;}
.f01b-fig .f01b-r22{grid-column:1/-1;height:14px;background-image:repeating-linear-gradient(to right,rgba(144,164,174,.5) 0 1px,transparent 1px 14px);}
.f01b-fig .f01b-g8{display:inline-grid;grid-template-columns:repeat(8,34px);gap:3px;}
.f01b-fig .f01b-g6{display:inline-grid;grid-template-columns:repeat(6,34px);gap:3px;}
.f01b-fig .f01b-c{height:34px;border:1px solid #90a4ae;border-radius:2px;}
.f01b-fig .f01b-t0{background-color:#e3f2fd;}
.f01b-fig .f01b-t1{background-color:#c8e6c9;}
.f01b-fig .f01b-t2{background-color:#ffe0b2;}
.f01b-fig .f01b-ov{background-color:#ffe082;}
.f01b-fig .f01b-t3{background-color:#ef9a9a;}
.f01b-fig .f01b-un{background-color:#eceff1;}
.f01b-fig .f01b-arrow{align-self:center;font-size:12px;color:#222;text-align:center;min-width:86px;line-height:1.5;}
.f01b-fig .f01b-table{border-collapse:collapse;font-size:12px;color:#222;margin-top:10px;}
.f01b-fig .f01b-table th,.f01b-fig .f01b-table td{border:1px solid #e0e0e0;padding:2px 8px;background:#fff;}
.f01b-fig .f01b-note{font-size:12px;color:#222;margin:8px 0 0 0;line-height:1.7;}
</style>
<p class="f01b-title">图 B（§6.5）：行级 tile 推进的物理样子——22×22 →(7×7, 步长 2)→ 8×8 →(3×3, 步长 1)→ 6×6，每个 tile 需要哪些行</p>
<p class="f01b-legend">行色 = 哪些 tile 需要这一行（T=2，n_T=3，tile k 覆盖 Fmap3 行 [2k, 2k+1]）：<span class="f01b-sw" style="background:#e3f2fd"></span>仅 tile 0<span class="f01b-sw" style="background:#c8e6c9"></span>仅 tile 1<span class="f01b-sw" style="background:#ffe0b2"></span>仅 tile 2<span class="f01b-sw" style="background:#ffe082"></span>相邻两个 tile 重叠（halo 行）<span class="f01b-sw" style="background:#ef9a9a"></span>三个 tile 都需要<span class="f01b-sw" style="background:#eceff1"></span>从未用到</p>
<div class="f01b-row">
<div class="f01b-panel"><p class="f01b-h">Fmap1 22×22（输入，22 行）</p><div class="f01b-body"><div class="f01b-idx"><span>0</span><span>1</span><span>2</span><span>3</span><span>4</span><span>5</span><span>6</span><span>7</span><span>8</span><span>9</span><span>10</span><span>11</span><span>12</span><span>13</span><span>14</span><span>15</span><span>16</span><span>17</span><span>18</span><span>19</span><span>20</span><span>21</span></div><div class="f01b-g22">
<i class="f01b-r22 f01b-t0"></i><i class="f01b-r22 f01b-t0"></i><i class="f01b-r22 f01b-t0"></i><i class="f01b-r22 f01b-t0"></i>
<i class="f01b-r22 f01b-ov"></i><i class="f01b-r22 f01b-ov"></i><i class="f01b-r22 f01b-ov"></i><i class="f01b-r22 f01b-ov"></i>
<i class="f01b-r22 f01b-t3"></i><i class="f01b-r22 f01b-t3"></i><i class="f01b-r22 f01b-t3"></i><i class="f01b-r22 f01b-t3"></i><i class="f01b-r22 f01b-t3"></i>
<i class="f01b-r22 f01b-ov"></i><i class="f01b-r22 f01b-ov"></i><i class="f01b-r22 f01b-ov"></i><i class="f01b-r22 f01b-ov"></i>
<i class="f01b-r22 f01b-t2"></i><i class="f01b-r22 f01b-t2"></i><i class="f01b-r22 f01b-t2"></i><i class="f01b-r22 f01b-t2"></i>
<i class="f01b-r22 f01b-un"></i>
</div></div></div>
<div class="f01b-arrow">conv1<br/>7×7 · 步长 2<br/>需要 Fmap2 行 a..b<br/>就要 Fmap1 行 2a..2b+6</div>
<div class="f01b-panel"><p class="f01b-h">Fmap2 8×8（中间 fmap，8 行）</p><div class="f01b-body"><div class="f01b-idx34"><span>0</span><span>1</span><span>2</span><span>3</span><span>4</span><span>5</span><span>6</span><span>7</span></div><div class="f01b-g8">
<i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i>
<i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i>
<i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i>
<i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i>
<i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i>
<i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i><i class="f01b-c f01b-ov"></i>
<i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i>
<i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i>
</div></div></div>
<div class="f01b-arrow">conv2<br/>3×3 · 步长 1<br/>需要 Fmap3 行 p<br/>就要 Fmap2 行 p..p+2</div>
<div class="f01b-panel"><p class="f01b-h">Fmap3 6×6（输出，6 行）</p><div class="f01b-body"><div class="f01b-idx34"><span>0</span><span>1</span><span>2</span><span>3</span><span>4</span><span>5</span></div><div class="f01b-g6">
<i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i>
<i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i><i class="f01b-c f01b-t0"></i>
<i class="f01b-c f01b-t1"></i><i class="f01b-c f01b-t1"></i><i class="f01b-c f01b-t1"></i><i class="f01b-c f01b-t1"></i><i class="f01b-c f01b-t1"></i><i class="f01b-c f01b-t1"></i>
<i class="f01b-c f01b-t1"></i><i class="f01b-c f01b-t1"></i><i class="f01b-c f01b-t1"></i><i class="f01b-c f01b-t1"></i><i class="f01b-c f01b-t1"></i><i class="f01b-c f01b-t1"></i>
<i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i>
<i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i><i class="f01b-c f01b-t2"></i>
</div></div></div>
</div>
<table class="f01b-table"><tr><th>tile k</th><th>Fmap3 行（输出 tile）</th><th>需要的 Fmap2 行</th><th>需要的 Fmap1 行</th></tr><tr><td>0</td><td>0–1</td><td>0–3（4 行）</td><td>0–12（13 行）</td></tr><tr><td>1</td><td>2–3</td><td>2–5（4 行）</td><td>4–16（13 行）</td></tr><tr><td>2</td><td>4–5</td><td>4–7（4 行）</td><td>8–20（13 行）</td></tr></table>
<p class="f01b-note">看图要点：输出 tile 只有 2 行，却要读 Fmap2 的 4 行与 Fmap1 的 13 行；Fmap1 的 13 行里有 9 行与相邻 tile 重叠（步长 2 把重叠放大）。重叠行"保留"时，tile 1 只需新算 Fmap2 的行 4–5，零重算；"不保留"时每个 tile 都算 4 行，多算 4 行 = 50%。</p>
</div>

**第三步：重叠与保留-重算。** 相邻 tile 的 Fmap2 重叠为 $[2k,2k+1]$，即 $R_2-1=2$ 行。

- 保留重叠（$\rho_2=$ "P2"）：tile 0 算 Fmap2 行 0–3，tile 1 只算行 4–5，tile 2 只算行 6–7；合计 8 行 = $H_2$，**零重算**。它们需要的 Fmap1 行分别为 0–12（13 行）、8–16（9 行）、12–20（9 行）。
- 不保留（$\rho_2=$ "无"）：每个 tile 都算 4 行，合计 12 行，**多算 4 行 = 50%**，与 $(n_T-1)(R_2-1)/H_2=2\cdot2/8$ 一致。

**第四步：计算量。**

- conv1 每个激活 $7\cdot7\cdot1=49$ MAC，每行 Fmap2（宽 8）392 MAC。保留：$8\times392=3136$ MAC；重算：$12\times392=4704$ MAC（+1568）。
- conv2 每个激活 9 MAC，$36$ 个激活共 324 MAC，与策略无关。
- 总 MAC：保留 3460；重算 5028（**+45.3%**）。

**第五步：缓冲峰值（字节）。**

| 张量 | 保留重叠 | 不保留 |
|---|---|---|
| Fmap2 工作集 | $4\times8=32$ | $4\times8=32$ |
| Fmap1 tile 0 / tile k≥1 | $13\times22=286$ / $9\times22=198$ | $286$ / $13\times22=286$ |
| Filter1 / Filter2 | 49 / 9 | 49 / 9 |
| Fmap3 输出 tile | $2\times6=12$ | 12 |
| 峰值（tile 0） | **388** | **388** |

印证 §6.4(1)：一维行分块下两种策略的 Fmap2 峰值相同，差别只体现在稳态（$k\ge1$）Fmap1 的 198 vs 286 字节。

**第六步：片外传输（字节）。** Fmap1 被任何 tile 用到的行只有 0–20 共 21 行（第 21 行闲置）。若 Fmap1 的保留-重取策略为"保留行重叠"（$\rho_1=$ "P2"）：tile 0 读 13 行，tile 1、2 各只读新行 13–16、17–20（各 4 行），合计 21 行 = 462 字节；若为"无"：$3\times13=39$ 行 = 858 字节。滤波器整份保留时各读一次（49 + 9）。Fmap3 写出 36。于是融合方案的**算法最少片外传输** $Q_{\text{off}}^{\min}=462+49+9+36=556$ 字节。对照逐层处理：Fmap2 要写 64 再读 64，$Q_{\text{off}}^{\text{LBL}}=556+128=684$ 字节，比值 $684/556=1.23$。

**边界情况讨论**：(i) 最后一个 tile 的 Fmap2 行 6–7 与 Fmap1 行 20 都没有触及 padding，若 conv 有 padding，最后一个 tile 的 halo 会更小，公式需按 $\min(\cdot,H-1)$ 截断；(ii) 若 $T>D_j$ 不成立（例如 $T=1$、$R_2=3$），重叠行数等于整个 tile，重算比例 $(R_2-1)/T=200\%$——重算彻底不可取；(iii) 步长 2 让 Fmap1 的重叠高达 9 行（13 行中的 69%），这就是 §12 要讨论的"Kernel > Stride 重叠行"问题。

**第七步：二维扩展的容量-重算权衡。** 再把 $Q2$ 切成 $T_Q=3$（Fmap3 宽 6 → 2 个列 tile），调度 $P2,Q2$。每个运算 tile 的 Fmap2 块为 $4\times5=20$ 个激活（最后一个列 tile 因无 padding 被截为 5 列），Fmap1 块为 $13\times15=195$。

| 保留粒度 | Fmap2 缓冲 | Fmap1 缓冲 | 峰值合计 | Fmap2 实算激活数 |
|---|---|---|---|---|
| $P$-条带 | $4\times8=32$ | $13\times22=286$ | $286+32+58+12=388$ | 64（零重算） |
| $P,Q$-块 | 20 | 195 | $195+20+58+6=279$ | 88（+37.5%） |

块保留下各 tile 新算的激活数为 20、12、16、12、16、12（换行时角上 4 个激活可从上一块复用，所以略低于 $D_j/(T_P+D_j)=50\%$ 的近似）。这个玩具 shape 的折中很差（容量降 28%，计算增 37.5%），因为 $T_P=2$ 太小；真实 shape 下 $T_P$ 为十几到几十，比例会接近 §6.4(2) 的估算。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：行级 tile 的三个数——tile 高度 $T$、累计 halo $D_j$、步长 $\sigma$——分别控制缓冲（$T+D_j$）、重算比例（$D_j/T$）与输入跨度（$(b-a)\sigma+R$）。一维行分块下重算不省 fmap 自身缓冲，真正的容量收益来自二维"条带→块"的粒度切换与多层复合效应的控制。</div>

## 7. 算法执行流程

### 7.1 整体流程

**【原文，§IV，Fig. 9】** LoopTree 分三步：

1. **tile 形状分析**：由映射（只给最后一层 tile 形状）推出融合集合中所有层的运算 tile 与数据 tile 形状。
2. **逐 tile 硬件动作计数**：给定 tile 形状、架构与层内映射，统计处理每个 tile 时的缓冲读/写、NoC 跳数、计算延迟。
3. **汇总最终指标**：延迟、能耗、缓冲占用、片外传输。

### 7.2 模块拆解

**模块 A：tile 形状分析（Fig. 10 五步）**【原文，§IV-A】

- Step 1：映射给出最后一层（Fig. 10 中 Conv3）的运算 tile。
- Step 2：由运算 tile 求其输入 fmap（Fmap3）的数据 tile（依据数据依赖）。
- Step 3：减去从上一迭代保留下来的部分。
- Step 4：未保留的部分必须由前一层产生——即求出 Conv2 需要执行的运算 tile，其中可能包含重算。
- Step 5：回到 Step 1 的情形，层号减一，重复直到第一层。

输入输出：输入为 Einsum、tile 形状、各张量保留粒度；输出为每层每 tile 的（运算 tile, 数据 tile, 新算部分）三元组。中间状态用多面体（等式/不等式约束的仿射集合）表示，"求输入 tile"与"求运算 tile"分别对应关系（relation）的正向与反向映射，"减去保留部分"对应集合差。

**模块 B：逐 tile 动作计数**【原文，§IV-B】基于 Timeloop 的层内分析，用集合/关系运算实现。两个要点：时间复用（同一数据在同一缓冲内被两次迭代需要时不重复传输）与空间复用（多个子缓冲同时需要同一数据时只计一次父缓冲读，并计算 NoC 跳数）。**相同形状的 tile 行为相同，只分析一次。**

**模块 C：最终指标**【原文，§IV-C】

- 延迟：顺序处理时为各 tile 延迟之和；流水线时先按顺序排布各阶段（Fig. 12(b)），找出可被隐藏的延迟 $\text{HiddenLatency}_1,\dots$，取其最小值为实际可隐藏量，总延迟 = 顺序延迟 − min(可隐藏量)。注意不同迭代的 tile 运算量可能不同（Step 3 的保留使后续 tile 更小），算法会逐 tile 考虑。
- 最终延迟 $=\max(T_{\text{compute}},T_{\text{memory}})$，其中 $T_{\text{memory}}$ 由各缓冲读写次数除以带宽得到；假设布局重排在处理过程中完成且不增加延迟（引 Feather 的 reorder-in-reduction），并假设 Buffets 式显式数据编排使停顿可忽略。
- 能耗：各动作次数 × 单位能耗（Accelergy 生成）。
- 缓冲占用：由 tile 形状得到各缓冲需容纳的数据，取顺序处理各 tile 时的**最大值**。
- 片外传输：逐 tile 求和。

### 7.3 伪代码（【推演】按论文描述整理）

```text
LoopTree(fusion_set ∈ Einsum[], arch, mapping):
  # mapping: partitioned ranks π, tile shape T[·], schedule, ρ[tensor], parallelism, intra-layer mapping
  tiles[L] ← OpTile(last_layer, T)                      # Step 1
  for j ← L downto 1:
     data_in ← InputDataTile(tiles[j], Einsum_j)         # Step 2 (relation forward)
     retained ← RetainedPart(data_in, ρ[Fmap_j], prev_iter)   # Step 3 (set intersection)
     need    ← data_in − retained                        # Step 3 (set difference)
     tiles[j-1] ← OpTileProducing(need, Einsum_{j-1})    # Step 4 (relation inverse)
  for each unique tile shape s in tiles:                 # Step 2 of Fig. 9
     actions[s] ← IntraLayerAnalysis(s, arch, intra_map) # reads/writes/hops/compute latency
  if parallelism == sequential: T_seq ← Σ_k Σ_j actions[tile_{j,k}].latency
  else:                   T_seq ← 同上;  T_pipe ← T_seq − min_stage_hidden_latency(Fig. 12)
  T_mem  ← Σ_buffer actions.reads[b]/BW[b] + actions.writes[b]/BW[b]   (取关键路径)
  return { latency: max(T_seq_or_pipe, T_mem), energy: Σ actions·E_action (Accelergy),
           capacity: max_k occupancy(k), offchip: Σ_k offchip(k) }
```

### 7.4 最小非平凡例子：枚举"保留 vs 重计算"决策

**【推演】** 沿用 §6.5 的 shape。映射空间中与决策相关的维度：分区 rank（$P2$ 或 $P2,Q2$）、$T$、调度、$\rho_{\text{Fmap2}}$、$\rho_{\text{Fmap1}}$、$\rho_{\text{Filter1/2}}$。固定调度 $P2$、并行方式为顺序处理，枚举 7 个候选映射，用 §6 的公式逐项计算：

| 编号 | 分区 / $T$ | $\rho_{\text{Fmap2}}$ | $\rho_{\text{Fmap1}}$ | 滤波器整份保留 | Fmap2 实算行 | conv1 MAC | $Q_{\text{off}}$（B） | 峰值 $B_{\max}$（B） |
|---|---|---|---|---|---|---|---|---|
| M1 | $P2$ / 2 | 保留重叠 | 保留重叠 | 是 | 8 | 3136 | 556 | 388 |
| M2 | $P2$ / 2 | 重算 | 保留重叠 | 是 | 12 | 4704 | 556 | 388 |
| M3 | $P2$ / 2 | 保留重叠 | 重取 | 是 | 8 | 3136 | 556 + 396 = 952 | 388 |
| M4 | $P2$ / 2 | 保留重叠 | 保留重叠 | 否 | 8 | 3136 | 556 + 2·(49+9) = 672 | 330 |
| M5 | $P2$ / 1 | 保留重叠 | 保留重叠 | 是 | 3 + 5·1 = 8 | 3136 | 556 | 242 + 24 + 58 + 6 = 330 |
| M6 | $P2$ / 1 | 重算 | 保留重叠 | 是 | 6·3 = 18 | 7056 | 556 | 330 |
| M7 | $P2,Q2$ / 2×3 | 块保留 | 块保留 | 是 | 88 激活 | 4312 | ≈441 + 58 + 36 ≈ 535 | 279 |

<div class="f01c-fig" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:10px 12px;margin:14px 0;color:#222;overflow-x:auto;">
<style>
.f01c-fig .f01c-title{font-size:15px;font-weight:bold;color:#222;margin:0 0 4px 0;}
.f01c-fig .f01c-legend{font-size:12px;color:#222;line-height:1.9;margin:0 0 8px 0;}
.f01c-fig .f01c-sw{display:inline-block;width:12px;height:12px;border:1px solid #90a4ae;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;}
.f01c-fig .f01c-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;}
.f01c-fig .f01c-card{border:1px solid #e0e0e0;border-left-width:5px;border-radius:6px;padding:8px;background:#fff;}
.f01c-fig .f01c-card.f01c-ok{border-left-color:#2e7d32;background:#f1f8f1;}
.f01c-fig .f01c-card.f01c-cond{border-left-color:#f9a825;background:#fffde7;}
.f01c-fig .f01c-card.f01c-out{border-left-color:#c62828;background:#fff3f3;}
.f01c-fig .f01c-step{font-size:13px;font-weight:bold;color:#222;}
.f01c-fig .f01c-desc{font-size:12px;color:#222;line-height:1.6;margin:4px 0;}
.f01c-fig .f01c-kv{display:flex;flex-wrap:wrap;gap:4px;}
.f01c-fig .f01c-kv span{font-size:11px;background:#eceff1;border:1px solid #e0e0e0;border-radius:3px;padding:1px 6px;color:#222;}
.f01c-fig .f01c-verdict{font-size:12px;font-weight:bold;margin-top:6px;color:#222;line-height:1.5;}
.f01c-fig .f01c-sum{margin-top:8px;border:1px dashed #1565c0;border-radius:6px;padding:8px;background:#e3f2fd;font-size:12px;color:#222;line-height:1.7;}
</style>
<p class="f01c-title">图 C（§7.4）：枚举 M1–M7 的 Pareto 筛选过程——每步看候选、buffer 占用、重算量与去留</p>
<p class="f01c-legend">卡片左边框 = 去留：<span class="f01c-sw" style="background:#c8e6c9"></span>非支配（进入前沿）<span class="f01c-sw" style="background:#ffe082"></span>条件性候选<span class="f01c-sw" style="background:#ef9a9a"></span>被支配，淘汰。三目标：片外 Q_off、峰值 B_max、conv1 MAC（均为正文表格数字）。</p>
<div class="f01c-cards">
<div class="f01c-card f01c-cond"><div class="f01c-step">① M1 基准</div><div class="f01c-desc">P2 / T=2 · ρ_Fmap2 = 保留重叠 · ρ_Fmap1 = 保留重叠 · 滤波器整份保留</div><div class="f01c-kv"><span>Q_off 556 B</span><span>B_max 388 B</span><span>conv1 3136 MAC</span><span>Fmap2 实算 8 行</span></div><div class="f01c-verdict">起点候选；后被 M5 支配（Q_off 与 MAC 相同，B_max 388 高于 330）</div></div>
<div class="f01c-card f01c-out"><div class="f01c-step">② M2 重算 Fmap2</div><div class="f01c-desc">P2 / T=2 · ρ_Fmap2 = 重算 · ρ_Fmap1 = 保留重叠 · 滤波器保留</div><div class="f01c-kv"><span>Q_off 556 B</span><span>B_max 388 B</span><span>conv1 4704 MAC（+45%）</span><span>Fmap2 实算 12 行</span></div><div class="f01c-verdict">被 M1 支配：片外与峰值完全相同，却多 45% conv1 计算 → 淘汰</div></div>
<div class="f01c-card f01c-cond"><div class="f01c-step">③ M3 Fmap1 重取</div><div class="f01c-desc">P2 / T=2 · ρ_Fmap2 = 保留重叠 · ρ_Fmap1 = 重取 · 滤波器保留</div><div class="f01c-kv"><span>Q_off 556 + 396 = 952 B</span><span>B_max 388 B</span><span>conv1 3136 MAC</span><span>Fmap2 实算 8 行</span></div><div class="f01c-verdict">多读 396 字节（+71%），缓冲不变 → 仅当 Fmap1 重叠区无法驻留时才考虑</div></div>
<div class="f01c-card f01c-cond"><div class="f01c-step">④ M4 滤波器不驻留</div><div class="f01c-desc">P2 / T=2 · 保留重叠 · 保留重叠 · 滤波器不保留</div><div class="f01c-kv"><span>Q_off 556 + 2·(49+9) = 672 B</span><span>B_max 330 B</span><span>conv1 3136 MAC</span><span>Fmap2 实算 8 行</span></div><div class="f01c-verdict">省 58 字节缓冲，多读 116 字节；与 M5 组合得 M4′（672, 272, 3136）→ 非支配</div></div>
<div class="f01c-card f01c-ok"><div class="f01c-step">⑤ M5 T=1</div><div class="f01c-desc">P2 / T=1 · 保留重叠 · 保留重叠 · 滤波器保留</div><div class="f01c-kv"><span>Q_off 556 B</span><span>B_max 242+24+58+6 = 330 B</span><span>conv1 3136 MAC</span><span>Fmap2 实算 3+5·1 = 8 行</span></div><div class="f01c-verdict">支配 M1：计算与片外不变，峰值 388 → 330 → 非支配</div></div>
<div class="f01c-card f01c-out"><div class="f01c-step">⑥ M6 T=1 且重算</div><div class="f01c-desc">P2 / T=1 · ρ_Fmap2 = 重算 · ρ_Fmap1 = 保留重叠 · 滤波器保留</div><div class="f01c-kv"><span>Q_off 556 B</span><span>B_max 330 B</span><span>conv1 7056 MAC（+125%）</span><span>Fmap2 实算 6·3 = 18 行</span></div><div class="f01c-verdict">重算比例 (R2−1)/T = 200%；片外、缓冲与 M5 相同 → 淘汰</div></div>
<div class="f01c-card f01c-ok"><div class="f01c-step">⑦ M7 二维块保留</div><div class="f01c-desc">P2,Q2 / 2×3 · 块保留 · 块保留 · 滤波器保留</div><div class="f01c-kv"><span>Q_off ≈441+58+36 ≈ 535 B</span><span>B_max 279 B</span><span>conv1 4312 MAC（+37.5%）</span><span>Fmap2 实算 88 激活</span></div><div class="f01c-verdict">非支配：Pareto 前沿的"低容量、高计算"端，取舍取决于算力富余还是容量紧缺</div></div>
</div>
<div class="f01c-sum">枚举结果——非支配集（Q_off, B_max, MAC）：M5（556, 330, 3136）· M7（≈535, 279, 4312）· M4′（672, 272, 3136）。看这张图要抓住的一点：M2 / M6 说明一维行分块下重算只增加计算、不省缓冲；M5 说明"越小越好"只是解析模型不计 DMA 启动、流水线填充与 tile 间同步的结果。</div>
</div>

**逐项说明与淘汰过程**：

- **M1 vs M2**：片外与峰值完全相同，M2 多 45% conv1 计算 → **M2 被支配，淘汰**。这正是一维行分块下"重算不省缓冲"的直接体现。
- **M3**：放弃 Fmap1 的重叠保留，多读 396 字节（+71%），缓冲不变 → 仅当 Fmap1 重叠区无法驻留时才考虑。
- **M4**：放弃滤波器驻留，省 58 字节缓冲，多读 116 字节。在 388 字节的量级里微不足道，但若滤波器是 $3\cdot3\cdot256\cdot256$ 的 MB 级张量，这个开关就是 §VI-B 所说的 10× 差异来源。
- **M5**：把 $T$ 降到 1。因为保留了重叠，Fmap2 实算仍是 8 行，计算与片外都不变，但 Fmap2 工作集降到 $3\times8=24$、Fmap1 tile 降到 $11\times22=242$，峰值 330 → **M5 支配 M1**（在解析模型里）。
- **M6**：$T=1$ 且重算，重算比例 $(R_2-1)/T=200\%$，conv1 MAC 增至 7056（+125%），而片外、缓冲与 M5 相同 → **淘汰**。
- **M7**：二维块保留。峰值 279（比 M5 低 15%），代价是 conv1 +37.5%。在本玩具 shape 下它落在 Pareto 前沿的"低容量、高计算"端；是否被选取决于硬件是算力富余还是容量紧缺。

**枚举后的结论**：按（$Q_{\text{off}}$, $B_{\max}$, MAC）三目标，非支配集为 {M5（556, 330, 3136），M7（≈535, 279, 4312），M4'（若把 M4 的滤波器不保留与 M5 组合：672, 272, 3136）}。注意 M5 在解析模型中"越小越好"的原因是模型不计每次 DMA 的启动开销、流水线填充与 tile 间同步——这恰恰是端侧实现要补上的项（§12）。

```mermaid
graph LR
  A["最后一层 OpTile<br/>T, π"] --> B["Step2 输入 DataTile"]
  B --> C["Step3 减去保留部分"]
  C --> D["Step4 未保留部分→前层 OpTile"]
  D -->|层号减一| B
  D --> E["Step5 到达第一层"]
  E --> F["逐 tile 动作计数"]
  F --> G["延迟/能耗/占用/片外"]
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：枚举时先算"每个 tile 需要什么"，再算"其中多少已保留"，差集就是必须新算的；一维行分块下重算只会增加计算与输入行数，不会减少 fmap 自身的工作集。</div>

## 8. 深入工程实现

**说明**：本文未读取 LoopTree 源码与教程仓库，以下"论文已说明"部分来自 §IV–V，"建议实现"部分为【推演】。

| 维度 | 论文已说明【原文】 | 建议实现 / 阅读路线【推演】 |
|---|---|---|
| 数据布局 | 假设布局重排在处理中完成且不增加延迟（§IV-C1，引 Feather 的 reorder-in-reduction） | 端侧需验证 ND 连续与分行交错两种布局下 tile 的 DMA 可拼接性 |
| 循环结构 | 调度 = 被切分 rank 的排列（§III-B）；同一 rank 可多次切分对应多级缓冲（§III-A） | 编译器中用 `for` 嵌套的置换表示，tile 形状作为各层循环的 trip count |
| 内存层次 | 讨论保留时假设两级（片上/片外）（§III-D）；层内映射支持多级层次（§III-E） | 端侧 L0/L1/DDR 三级：中间 fmap 的保留粒度可与 L1 对应，块粒度与 L0 对应 |
| 数据搬运 | 时间复用不重复传输；空间复用计一次父缓冲读并算 NoC 跳数（§IV-B）；片外传输逐 tile 求和（§IV-C4） | DMA 描述符按 tile 生成；对"保留重叠"的行区间不发起 DMA |
| 数据复用 | 复用模式由分区 rank 决定（Tab. III）；大 tile 复用更多（§III-D，Fig. 8） | 用 Tab. III 做首帧粗筛，再用公式精算 |
| 调度 | 顺序或流水线（§III-C）；流水线延迟 = 顺序延迟 − min 可隐藏量（§IV-C1） | 端侧双缓冲流水：隐藏量受最小阶段延迟限制 |
| 并行 | 流水线并行由 Fig. 7 建模 | 多核切分（如按 $M$ 切）可作为额外分区 rank 纳入 |
| 编译实现 | C++ 实现，Timeloop 扩展，ISL 做集合/关系运算，Accelergy 做能耗（§V-A） | 建议从教程仓库的示例入手：先跑通 DepFin 验证用例，对照 Tab. V 的 0% 误差 |
| 正确性 | 以五个加速器的公开数据为参照，最大误差 4%（Tab. V） | 自建用例：先核对 tile 行区间（§6.5 表），再核对 MAC 与片外字节 |

**建议的阅读与复现路径**【推演】：(1) 阅读教程仓库的 README 与示例配置，确认 Einsum、架构、映射三者的输入格式；(2) 复现 §V-C1 DepFin（论文称能量与片外传输"精确匹配"），这是检验环境是否正确的最简用例；(3) 复现 §VI-B 的 conv+conv 容量柱状图（Fig. 14），观察 $P2$ 与 $C2$ 调度的 10× 差异；(4) 把 §6.5 的 22×22 例子写成配置，与本文表格逐项对照。

**教学级参考实现（tile 行区间推导，【推演】）**：

```python
def row_extent(h_out, k, T, R, S, halo_depth):
    """输出 tile k 的行区间 -> 本层输入 fmap 的行区间（stride S, kernel R）"""
    a, b = k * T, min(k * T + T - 1 + halo_depth, h_out - 1)   # 需要的输出行（含 halo）
    return S * a, S * b + R - 1                                  # 对应的输入行区间

# 22x22 -> 7x7 s2 -> 8x8 -> 3x3 -> 6x6, T=2:
# k=0: Fmap2 rows (0,3) -> Fmap1 rows row_extent(8, 0, 2, 7, 2, 2) = (0, 12)
```

## 9. 性能模型与收益来源

### 9.1 理想模型

$$
T_{\text{compute}}=\frac{\text{MAC}_{\text{total}}}{P_{\text{eff}}},\qquad
T_{\text{memory}}=\frac{Q_{\text{off}}}{BW_{\text{eff}}}
$$

完全串行时 $T\approx T_{\text{compute}}+T_{\text{memory}}$；理想重叠时 $T\approx\max(\cdot)$。论文采用后者（§IV-C1），并额外要求布局重排不增延迟、停顿可忽略。真实执行还需加流水线启动/排空、依赖等待、共享资源争用、DMA 启动与同步开销，**不能把理想下界当作实测延迟**。

### 9.2 融合前后的变化（【推演】，沿用 §6.5 的 shape）

设 $P_{\text{eff}}=64$ MAC/cycle、$BW_{\text{eff}}=4$ B/cycle（算力/带宽比 16 MAC/B，代表带宽受限的小算力 NPU）【假设】：

| 方案 | MAC | $T_{\text{compute}}$ | $Q_{\text{off}}$（B） | $T_{\text{memory}}$ | $T=\max$ | 相对逐层 |
|---|---|---|---|---|---|---|
| 逐层（Fmap2 往返） | 3460 | 54.1 | 684 | 171.0 | 171.0 | 1.00× |
| 融合 M1/M5（保留重叠） | 3460 | 54.1 | 556 | 139.0 | 139.0 | 1.23× |
| 融合 M2（重算） | 5028 | 78.6 | 556 | 139.0 | 139.0 | 1.23× |
| 融合 M7（块保留） | 4636 | 72.4 | ≈535 | 133.8 | 133.8 | 1.28× |

若换成 $BW_{\text{eff}}=40$ B/cycle（算力受限）：逐层 $T=\max(54.1,17.1)=54.1$，融合 M1 仍为 54.1——**带宽不紧时融合零收益**；M2 变成 78.6（慢 45%），M7 为 72.4（慢 34%）。

**因果链**：融合减少的是中间 fmap 的一写一读（每激活 2 次片外访问），它只在 $T_{\text{memory}}$ 占主导时转化为延迟收益；重算增加的是 $T_{\text{compute}}$，只在算力富余时"免费"。这正是论文 Takeaway 5 的量化版本：容量很小时强行融合会增加片外传输（因为要牺牲更丰富的层内复用），反而不如逐层。

### 9.3 流水线收益（【推演】）

两阶段流水（conv1 → conv2），每 tile 的 conv1 延迟 $t_1$、conv2 延迟 $t_2$。顺序处理 $n_T$ 个 tile：$T_{\text{seq}}=n_T(t_1+t_2)$；流水：$T_{\text{pipe}}\approx\max(t_1,t_2)\cdot n_T+\min(t_1,t_2)$，可隐藏量 $=(n_T-1)\min(t_1,t_2)$。代入 M1（$t_1=2\cdot392/64=12.25$，$t_2=12\cdot9/64=1.69$）：$T_{\text{seq}}=41.8$，$T_{\text{pipe}}=38.4$，仅快 8%——因为 conv2 太轻，瓶颈完全在 conv1。论文 Fig. 12 的"取各阶段可隐藏量的最小值"正是这个机制的一般化。

### 9.4 收益来源归类

- **减少搬运**：中间 fmap 不再往返片外（每激活 2 次访问）。
- **增加复用**：重叠行保留避免了前层激活的重复读取（M3 vs M1 的 396 字节）。
- **不增加计算**：保留策略下 MAC 与逐层相同；重算只在容量极度受限时作为最后手段。
- **付出代价**：片上需同时容纳多个张量的 tile；调度与缓冲管理更复杂。

<div class="f01d-fig" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;margin:14px 0;color:#222;overflow-x:auto;">
<svg class="f01d" viewBox="0 0 680 372" style="width:100%;max-width:680px;font-family:Helvetica,Arial,'PingFang SC','Microsoft YaHei',sans-serif;" xmlns="http://www.w3.org/2000/svg">
<text x="12" y="20" font-size="14" font-weight="bold" fill="#222">图 D（§9.2）：逐层 vs 融合——片外读写字节、片上峰值缓冲与延迟（沿用 §6.5 的 22×22 例子）</text>
<text x="12" y="46" font-size="12" font-weight="bold" fill="#222">片外读写字节 Q_off（B）—— 融合省掉 Fmap2 的一写一读</text>
<text x="12" y="66" font-size="12" fill="#222">逐层（Fmap2 往返）</text>
<rect x="150" y="52" width="400" height="20" fill="#ef9a9a" stroke="#c62828"/>
<text x="556" y="66" font-size="12" fill="#222">684</text>
<text x="12" y="92" font-size="12" fill="#222">融合 M1/M5（保留重叠）</text>
<rect x="150" y="78" width="325" height="20" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="481" y="92" font-size="12" fill="#222">556</text>
<text x="12" y="118" font-size="12" fill="#222">融合 M7（块保留）</text>
<rect x="150" y="104" width="313" height="20" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="469" y="118" font-size="12" fill="#222">≈535</text>
<text x="12" y="152" font-size="12" font-weight="bold" fill="#222">片上峰值缓冲 B_max（B）—— 重算不省缓冲，tile 高度与粒度才省</text>
<text x="12" y="172" font-size="12" fill="#222">融合 M1 / M2 / M3（T=2）</text>
<rect x="150" y="158" width="400" height="20" fill="#e3f2fd" stroke="#1565c0"/>
<text x="556" y="172" font-size="12" fill="#222">388</text>
<text x="12" y="198" font-size="12" fill="#222">融合 M5（T=1）</text>
<rect x="150" y="184" width="340" height="20" fill="#e3f2fd" stroke="#1565c0"/>
<text x="496" y="198" font-size="12" fill="#222">330</text>
<text x="12" y="224" font-size="12" fill="#222">融合 M7（2×3 块）</text>
<rect x="150" y="210" width="288" height="20" fill="#e3f2fd" stroke="#1565c0"/>
<text x="444" y="224" font-size="12" fill="#222">279</text>
<text x="12" y="258" font-size="12" font-weight="bold" fill="#222">延迟 T = max(T_compute, T_memory)（cycle；P_eff = 64 MAC/cycle，BW_eff = 4 B/cycle，带宽受限）</text>
<text x="12" y="278" font-size="12" fill="#222">逐层</text>
<rect x="150" y="264" width="400" height="20" fill="#ef9a9a" stroke="#c62828"/>
<text x="556" y="278" font-size="12" fill="#222">171.0</text>
<text x="12" y="304" font-size="12" fill="#222">融合 M1 / M5</text>
<rect x="150" y="290" width="325" height="20" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="481" y="304" font-size="12" fill="#222">139.0</text>
<text x="12" y="330" font-size="12" fill="#222">融合 M7</text>
<rect x="150" y="316" width="313" height="20" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="469" y="330" font-size="12" fill="#222">133.8</text>
<text x="12" y="352" font-size="12" fill="#222">相对逐层：M1/M5 = 1.23×，M7 = 1.28×；若 BW_eff = 40 B/cycle（算力受限），逐层与融合 M1 同为 54.1 cycle——带宽不紧时融合零延迟收益。</text>
<text x="12" y="368" font-size="11" fill="#222">看图要点：融合减少的是片外字节（684 → 556 B），延迟收益只在 T_memory 占主导时兑现；峰值缓冲 388 B 与策略无关，由 tile 高度 T 和分块粒度决定。</text>
</svg>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 验证 DepFin（§V-C1） | DepFin 架构；FSRCNN、MC-CNN 及原论文两个内部 CNN；分 $P,Q$，顺序，$P,Q$ 调度 | 原论文报告值 | 能量、片外传输精确匹配；容量结论一致；最大误差 0%（Tab. V） | 模型能复现顺序深度优先加速器 | 原论文数据本身的精度 |
| 验证 Fused-layer CNN（§V-C2） | 按原论文伪码自建仿真（原论文只报告 BRAM 数）；分 $P,Q$，流水线 | 仿真 / FPGA 综合结果 | 延迟 422 vs 427 kcycles；WBuf 167 KB、IOBuf 44 KB、TBuf 6 KB 一致；片外 611 vs 611 KB（综合 688 KB）；误差 ≤1.2%（Tab. VI） | 模型能复现最早的 fused-layer 加速器 | 能量未报告；综合的片外 688 KB 与模型差异来自存储块大小与 tile 不对齐 |
| 验证 ISAAC（§V-C3） | 分 $Q$，流水线，均衡吞吐假设 | 原论文 | 缓冲 1.96 KB / 21 KB 与原论文一致（Tab. VII）；能效误差 ≤4% | 模型能复现列分块加速器 | 4% 差异可能来自动作模型 vs 功率-吞吐模型的差异 |
| 验证 PipeLayer（§V-C4） | 分 $B$，顺序与流水线 | 原论文 | 流水线加速比 4.8/4.8、7.9/8.0、2.0/2.0、2.9/3.0（Tab. VIII）；误差 ≤3.3% | 流水线延迟算法有效 | 未建模 ReRAM 权重加载等 |
| 验证 FLAT（§V-C5） | Transformer 自注意力；分 $B,H,M$，顺序 | FLAT 仿真器 | 归一化延迟与片外传输误差 ≤3.4%（Fig. 13） | 模型适用于无卷积复用的注意力层 | 权重加载、脉动阵列启动未建模 |
| 案例研究 B（§VI-B） | conv+conv、pwise+dwise+pwise、fc+fc；无重算；搜索 tile 形状与保留以达到算法最少片外传输 | 两个对照调度 | 不同分区/调度容量差异可达 10×（$P2$ vs $C2$） | Takeaway 1：复用最小张量的调度最优 | 容量为解析值，非实现值 |
| 案例研究 C（§VI-C） | pwise+dwise+pwise；允许重算；Pareto 前沿 | 无重算最优 | 重算后最优调度改变（Fig. 15(b)(c)：$P3,C3,Q3$ / $P3,Q3$） | Takeaway 2：三者需联合探索 | 前沿为归一化曲线，绝对值论文未给 |
| 案例研究 D（§VI-D） | conv+conv；逐张量 vs 统一保留 | 统一保留 | 正文：容量最多降 9×；图注：最多 40% | Takeaway 3：逐张量保留更省容量 | **口径不一致**（见下） |
| 案例研究 E（§VI-E） | conv+conv+conv；两个中间 fmap 各自选择 | 统一选择 | 混合选择更优；重算 Fmap2、保留 Fmap3 优于反向（Fig. 17） | Takeaway 4：逐 fmap 选择抑制复合效应 | 正文写 $P3,Q3$ 调度、图注写 $P2,Q2$ |
| 案例研究 F（§VI-F） | conv+conv（$P2,Q2$ 最优的 shape）；无重算 | 逐层或非分块融合 | 容量低于算法最少传输所需时，基线常更优（Fig. 18） | Takeaway 5 | 未计入重算的补救作用（作者在文末说明） |

**公平性与口径分析**：

1. **验证口径**：五个加速器覆盖 CNN 与 Transformer、顺序与流水线、行/列/通道/batch/head/token 分区（Tab. V），但全部是"完全保留"（fully retain）设计——即**验证集没有覆盖本文新增的重算与逐张量保留选择**，这些选择的正确性依赖模型结构而非对照实验。【推导】
2. **逐张量保留的收益口径**：摘要与 §II-D 写"10×"，§VI-D 正文写"最多 9×"，Fig. 16 图注写"最多 40%"。三处不一致，本文无法判断哪一个是最终口径，引用时应注明。【原文，三处】
3. **案例研究 E 的调度口径**：正文写 $P3,Q3$，Fig. 17 图注写 $P2,Q2$（三层融合时两者可能指同一组 rank 的不同编号习惯，但论文未说明）。【原文】
4. **端到端与局部**：案例研究给出的是容量、重算量、片外传输的折中，**没有**给出整网端到端延迟与能耗的对比；"更高效"指的是 Pareto 前沿的位置，不是某个加速比。【推导】
5. **消融**：案例研究按 Tab. IX 逐个放开维度（B、F 不允许重算；E 固定逐 fmap 选择为自变量），可以分离各维度的贡献，符合"每项创新有对应实验"的要求。

## 11. 局限性与反例

### 11.1 论文自身的边界

- **融合集合外部给定**（§III 开头）：模型不回答"该融合哪几层"，对多分支网络需要与 Optimus/SET/ConvFusion 类方法配合。
- **理想化假设**：布局重排不增延迟、Buffets 式显式编排无停顿（§IV-C1）；两级存储讨论保留（§III-D）。
- **解析模型的固有误差**：权重加载、脉动阵列启动等未建模（§V-C3、V-C5）；片外存储块与 tile 不对齐时片外传输低估（§V-C2）。
- **容量很小时融合反而更差**（Takeaway 5）：层内复用通常远比层间复用丰富——64 通道时每个激活被 $3\cdot3\cdot64=576$ 次运算读取，而层间复用每个激活只节省一读一写（§VI-F）。

### 11.2 值得验证的反例与边界场景

**反例 1：极低容量下的 stride-2 融合。** 【推演】用 §6.5 的例子，若片上可用缓冲只有 200 字节：M5（330）与 M7（279）都放不下；只能退到 $T=1$ 且放弃 Fmap1 重叠保留、放弃滤波器保留——此时 Fmap1 读取从 462 涨到 858 字节，滤波器读 3 次，总片外超过 1000 字节，**劣于逐层的 684 字节**。验证方法：在 LoopTree 或自建模型中把缓冲容量设为 200，看 Pareto 前沿上融合曲线是否整体位于逐层点之上；再在真实 NPU 上用 22×22 输入复测。

**反例 2：逐元素层与深度可分离层。** 【推演】pwise/dwise 层没有卷积复用（Tab. X 的 pwise 索引是 $p1$ 而非 $p1+r1$），dwise 没有通道复用，按 $P$ 切分时中间 tile 不重叠，就没有保留-重算选择；论文自己也指出 fc+fc 融合集合**没有任何**保留-重算选择（§VI-C 末）。对以 1×1 卷积为主的 MobileNet 块，本文新增的"重计算"维度基本不起作用，收益主要来自逐张量保留。验证方法：对 MobileNetv2 一个倒残差块分别用 pwise+dwise+pwise 融合集合跑 Tab. IX 的案例 C，看 Pareto 前沿是否退化成一个点。

**反例 3：动态 shape 与多分支。** 【推演】LoopTree 假设 rank 大小已知且固定；端侧 AIISP 常有运行时可变的输入分辨率，tile 数量 $n_T$ 随之变化，但 §6 的行区间公式是仿射的，可以参数化——真正的问题是编译期选出的 $T$ 与保留策略在分辨率变化后是否仍最优。验证方法：对 720p/1080p 两档分辨率各跑一次 DSE，比较最优 $T$ 是否一致。

**反例 4：保留重叠行的实现成本。** 【推演】模型把"保留重叠"当作零代价，但实现上重叠行必须在一个 tile 结束后继续驻留，而下一 tile 的新行又要写入——若缓冲是单块线性分配，峰值会变成两 tile 的并集而非 §6.4 的 $T+D_j$；需要环形缓冲或分段释放才能达到模型值。验证方法：在 NPU 上分别用"整块分配 + 整块释放"和"环形缓冲"实现 M5，用片上 SRAM 占用计数器对比峰值。

## 12. 面向端侧 AI 编译器的工程迁移

### 12.1 是否适合迁移

【推演】适合，但迁移的是**建模方法与搜索维度**，不是论文的硬件假设。端侧小算力 NPU 的特点是：片上 SRAM 稀缺（容量是硬约束）、DDR 带宽相对算力更紧（$T_{\text{memory}}$ 常占主导）、算力相对富余时重算才可接受。这三条与论文 §VI-F 的结论框架完全兼容：先判断算力/带宽比，再决定是否融合、是否重算。

### 12.2 迁移表

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 分区 rank + 调度决定复用（Tab. III、§VI-B） | 整网融合时按行还是按通道切 tile | Takeaway 1：复用最小的张量；用 Tab. III 粗筛 | 端侧通常只有 L0/L1/DDR 三级，无 NoC 多播 | 把"哪些 rank 可切"开放到编译器 pass，按 shape 自动选择 | DDR 字节、L1 峰值 |
| 保留粒度作为决策、重算作为导出量（§III-D） | 片上 Buffer 不够时的降级策略 | 先决定保留什么，再由公式算重算量 | 端侧算力/带宽比决定重算是否"免费" | 在 cost model 中按 §6.2 公式算 $\text{Extra}_j$ | 延迟、能耗、MAC 增量 |
| 逐张量保留（§VI-D） | 权重、输入激活、中间激活分别规划缓冲 | 不同张量最小无重取 tile 不同 | 权重可常驻 L1，激活走 L0 行缓冲 | 为每类张量独立设置保留策略与缓冲区 | 各缓冲区峰值、重取字节 |
| 最后一层反推（§IV-A） | 编译器 tile 推导 pass | 数据依赖反向传播，多面体集合差 | 端侧 shape 静态已知，可编译期全量推导 | 实现 `row_extent` 类推导（§8）并做一致性测试 | 编译时间、推导正确性 |
| 流水线延迟模型（§IV-C1） | 双缓冲下 conv1→conv2 流水 | 隐藏量 = 各阶段可隐藏量的最小值 | 需加 DMA 启动、同步、排空 | 用实测单 tile 延迟校准后再用公式 | 流水线利用率 |
| 解析模型 + 外部搜索（§VII-C） | 编译期 DSE 的速度 | 闭式公式比仿真快几个量级 | 需加对齐、DMA 粒度、启动开销 | 用 E1 实测校准 $P_{\text{eff}},BW_{\text{eff}}$ | 预测误差 ≤10% |

### 12.3 融合与调度专项分析

**从直线网络到多分支 DAG。** 【推演】论文的融合集合是直线（Tab. X 三个集合都是链式）。端侧 ResNet/MobileNet 的块是菱形 DAG（1×1 → 3×3 dwise → 1×1，再加跳连）。迁移时的关键决策是**融合断点**：

- 分支点前后的层若都进入融合集合，则每个分支的 tile 必须在汇合点对齐——两个分支对同一输出 tile 所需的输入行 halo 不同（1×1 的 $D=0$，3×3 的 $D=2$，再叠加前层），汇合时需要按**最大**累计 halo 决定行缓冲，否则其中一个分支要重算或重读。
- 跳连（identity）分支不计算，但其输出必须与主分支同一 tile 对齐驻留：这是一类"只保留、不计算"的张量，其生命周期从主分支 tile 开始到汇合结束，可与主分支的中间 fmap 共用环形缓冲但需引用计数。
- 【假设】对 MobileNetv2 倒残差块，把 pwise+dwise+pwise 作为融合集合（与 Tab. X 一致）、跳连作为额外的"保留张量"，用 §6.4(2) 的条带/块公式估计容量，再与逐层比较——预期能耗下降但延迟收益取决于 dwise 的算力占比，需要在 E2 阶段实测。

**融合断点如何选择。** 【推演】以 Takeaway 1 为启发：对每个候选融合集合，计算"必须整份驻留的张量"总大小，若超过 L1 的一半则在该层前断开；再以 Takeaway 5 为约束：若片上容量低于达到算法最少片外传输所需的值，优先放弃融合而不是强行缩小 tile。可以把"断点集合"作为外层决策、LoopTree 式评估作为内层，用 Optimus 的动态规划或 Beam Search 组合。

**Kernel > Stride 时的重叠行策略。** 【推演】§6.5 的例子正是这种情况：conv1 的 $R_1=7>\sigma_1=2$，相邻 tile 在 Fmap1 上重叠 9 行（占 tile 的 69%）。对这类重叠区有四种策略：

| 策略 | 片上代价 | DDR 代价 | 计算代价 | 适用条件 |
|---|---|---|---|---|
| 驻留（保留重叠行） | $9\times22=198$ B 常驻 | 0 | 0 | 重叠行能放进 L1 行缓冲 |
| 重读（每次重新 DMA） | 0 | 每.tile 198 B，共 +396 B | 0 | L1 极小且带宽尚有余量 |
| 重算（仅对中间 fmap） | 0 | 0 | 按 $\text{Extra}_j$ | 算力富余、该 fmap 是中间量 |
| 混合 | 驻留一部分行，其余重读 | 按比例 | 0 | 重叠行数超过可用缓冲时 |

对**中间** fmap，四种都可选；对**输入** fmap 与滤波器，只能选驻留或重读。决策变量可以统一为"每个张量保留多少行/列"，这正是论文 §III-D 保留粒度的工程化。

**Tile 高度、Buffer 分配、Ring Buffer、Double Buffer 与流水线的联动。** 【推演】§7.4 中 M5（$T=1$）在解析模型里最优，但实现上 $T$ 越小，DMA 事务越多、流水线填充占比越大、每 tile 的同步开销越显著。建议：

1. 行缓冲采用环形结构，容量按 $T+D_j$ 行（含 halo）分配，新行写入时覆盖最老的已消费行——这才能让实测峰值接近模型值（§11.2 反例 4）。
2. Double buffer 作用在"输入 tile 的 DMA"与"计算"之间：tile $k$ 计算时预取 tile $k+1$ 的 Fmap1 新行（只有新行，不含驻留的重叠行），因此 DMA 缓冲只需 $T\cdot\sigma\cdot W_1$ 大小，与驻留的 halo 行缓冲分离。
3. 输出 Fmap3 的 tile 若后续还有一层（更长的融合集合），应直接写入下一层的输入行缓冲而不是写回 DDR——这是把"融合集合"从两层扩展到三层的自然方式，但会让缓冲峰值按 §6.2 的累计 halo 增长。
4. 权重缓冲独立：Filter1/Filter2 常驻（§7.4 的 M4 表明不驻留要多读 116 字节，真实 MB 级权重下差别巨大），但若权重超过 L1，则按 $C$ 分块加载——此时 Tab. III 告诉我们按 $C$ 切分滤波器无复用，需要额外的部分和缓冲。

**分支共享数据的生命周期、引用计数、同步与资源竞争。** 【推演】多分支下同一输入 tile 被多个分支消费，生命周期应绑定"最后一个消费者完成"而非"生产者完成"；每个 tile 带引用计数，归零时才允许环形缓冲覆盖。两条分支若映射到不同计算核心，halo 行需要多播（论文 §IV-B 的空间复用正是这种情况），端侧实现上是两次 L1 读而非一次 NoC 多播，模型中的"一次读"需改为"两次 L1 读"。

**延迟最优与 DDR 搬运量最优的分别求解。** 【推演】两者常常不一致：延迟最优偏向较大 $T$（减少 DMA 次数与流水线填充）和重读（省同步），DDR 最优偏向保留一切重叠（零重读）甚至重算（零中间写回）。建议维护 Pareto 前沿而非单点：以（$T$, 保留策略向量, 并行方式）为决策，以（延迟, DDR 字节）为双目标。

**建模思路（迁移建议，非论文结论）**：

- 固定参数：$P_{\text{eff}}$、$BW_{\text{eff}}$、L0/L1 容量、单次 DMA 启动周期、单次 tile 同步周期。
- 决策变量：融合边界、每个融合集合的 $T$ 与调度、每张量的保留策略、缓冲分配方式（线性/环形/双缓冲）。
- 状态：已完成 tile 集合、当前活跃 tensor/行块及其存储位置、各缓冲占用、流水线进度（哪个阶段在处理哪个 tile）。
- 约束：依赖合法（tile $k$ 的层 $j+1$ 在层 $j$ 之后）、各缓冲占用 ≤ 容量、DMA 对齐（行宽对齐到突发长度）、资源互斥（同一 DMA 通道）。
- 目标 A：端到端延迟；目标 B：DDR 总读写字节。
- **必须保留的历史信息**：当前驻留的行区间（决定下一 tile 的新算/新读量）、各活跃 tensor 的剩余消费者数、流水线各阶段正在处理的 tile 编号——缺少任一项都会使状态转移错误。
- 小规模 DAG 用穷举建立 oracle；大图用 frontier DP（按已完成的图节点集合与活跃 tensor 集合做状态）、分解（按分支切开）或 Beam Search，并明确这些方法只保证局部最优。若目标是峰值带宽而非总搬运量，需另建时间相关的带宽模型（按 tile 时间轴叠加各 DMA 的瞬时速率）。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：目标 NPU 上逐层执行 §6.5 的两层卷积（22×22 输入）与一个 MobileNetv2 倒残差块 | 原始编译器输出 | 正确性（与框架输出逐元素比对）、延迟、DDR 读写字节（性能计数器）、L1 峰值 | 三次运行延迟波动 <5%；DDR 字节与手算的 684 B（玩具例子）/框架估算（真实块）在 ±10% 内 |
| E1 | 最小融合子图：两层卷积按 $P2$ 分块融合，开关三项机制——Fmap2 重叠保留、Fmap1 重叠保留、滤波器常驻 | E0 逐层 | 单 tile 延迟、各缓冲峰值、DDR 字节、MAC 计数 | Fmap2 中间写回为 0；保留/不保留的 MAC 比与 §6.5 的 3136/4704 一致；DDR 字节接近 556 B |
| E2 | 多层与分支子图：conv+conv+conv（验证复合效应）与 pwise+dwise+pwise + 跳连（验证分支对齐）；枚举 $T\in\{1,2,4,8\}$、条带/块保留、顺序/流水线 | E1 最优配置；逐层 | 延迟、DDR 字节、L1 峰值、流水线利用率、DMA 事务数 | 得到（延迟, DDR）Pareto 前沿；验证 $T$ 减小到某值后延迟因 DMA 开销回升（找到解析模型与实测的分歧点） |
| E3 | 整网：ResNet-18 / MobileNetv2 全网，用 §12.3 的断点规则自动划分融合集合 | 原始编译器方案 | 端到端延迟、DDR 总字节、能耗、精度 | 精度逐元素一致；延迟或能耗至少一项达标（阈值由业务定，本文不预设）；无缓冲溢出 |

**各实验细节**【推演】：

- **E1 输入与变量**：输入固定 22×22×1，硬件固定，变量为三个开关（2³=8 组）。预期：关闭 Fmap2 保留后 conv1 MAC 增加 45%（M2），DDR 不变；关闭 Fmap1 保留后 DDR 增加 71%（M3）。失败判据：若 Fmap2 保留后 MAC 未减少，检查 tile 调度是否真的按 $P2$ 顺序、重叠行是否被下一 tile 命中（打印行区间日志）。
- **E2 预期现象**：conv+conv+conv 中"重算 Fmap2、保留 Fmap3"的缓冲应小于反向（对应 §VI-E）；分支子图中跳连分支的驻留使 L1 峰值上升约一个 Fmap tile。失败判据：峰值超过模型值 20% 以上 → 检查是否为线性分配导致的并集占用（§11.2 反例 4）。
- **E3 采样方法**：每配置运行 10 次取中位数；DDR 字节用片上计数器；能耗用板级功耗采样。下一步排查：若整网无收益，先用 E1 的结果判断该网络处于算力受限还是带宽受限（§9.2）。

**模块、接口与优先级**【推演】：

| 优先级 | 模块 | 接口/数据结构 | 测试用例 |
|---|---|---|---|
| P0（一天内） | tile 行区间推导 | `row_extent(h, k, T, R, S, D) -> (r0, r1)` | §6.5 表格三行；带 padding 的截断 |
| P0 | 重算量与缓冲计算 | `metrics(shape, T, rho) -> (MAC, B_max, Q_off)` | M1–M7 七组 |
| P1 | 环形行缓冲分配器 | `alloc(rows, width)`、`release(row)`，引用计数 | 并发双分支消费同一行 |
| P1 | 融合断点选择 pass | 输入图 + 张量尺寸表 → 融合集合列表 | ResNet-18 基本块、MobileNetv2 倒残差块 |
| P2 | Pareto 搜索 | 枚举 $T$、保留策略、并行方式 | E2 前沿与穷举 oracle 一致 |
| P2 | 校准解析模型 | 用 E1 实测拟合 $P_{\text{eff}},BW_{\text{eff}}$、DMA 开销 | 预测误差 ≤10% |

区分：P0 为一天内可验证的假设（公式与解析模型是否吻合手算）；P1–P2 是需要长期投入的改造（缓冲管理器与图 pass）。

## 14. 论文总结与知识卡片

**一句话思想**：层融合数据流的效率由"分块 × 调度 × 逐张量保留"共同决定，重计算只是前三者的导出量；用一个能反推 tile 形状的解析模型把它们放进同一个空间搜索，才能找到容量、片外传输与计算之间的真正折中。

**核心问题**：先前 fused-layer 加速器与 DSE 框架各自只覆盖映射空间的一个子集，更高效的设计被留在未探索区域。

**关键公式**（本文【推演】整理）：

- 行区间：需要输出行 $[a,b]$ → 输入行 $[\sigma a,\ \sigma b+R-1]$，共 $(b-a)\sigma+R$ 行。
- 累计 halo：$D_j=\sum_{i=j}^{L}(R_i-1)$；每 tile 需 Fmap$_j$ 共 $T+D_j$ 行。
- 重算：$\text{Extra}_j=(n_T-1)D_j$ 行，比例约 $D_j/T$。
- 二维块保留：重算比例约 $D_j/(T_P+D_j)$，缓冲比例约 $(T_Q+E_j)/W_j$。
- 延迟：$T=\max(\text{MAC}/P_{\text{eff}},\ Q_{\text{off}}/BW_{\text{eff}})$；流水线 $T_{\text{seq}}-\min(\text{可隐藏量})$。

**核心算法**：指定最后一层 tile → 反向逐层推导数据 tile 与新算部分 → 按 unique tile 形状统计动作 → 汇总四类指标。

**收益机制**：消除中间 fmap 的片外往返（每激活一读一写）；重叠行保留消除前层激活重读；逐张量保留避免滤波器保留过大 tile。

**局限性**：融合集合外部给定；理想布局与无停顿假设；验证集不含重算与逐张量保留；低容量下劣于逐层。

**工程迁移价值**：为端侧编译器提供了一套可写进 cost model 的闭式公式与一组明确的决策维度。

**下一步实验**：E1 验证 MAC/DDR 与手算一致；E2 找到解析模型与实测在 $T$ 过小时分歧的点。

**可迁移设计原则**：

1. **先看哪个张量最小，再决定切谁**（Takeaway 1）。适用：shape 静态已知、张量尺寸差异大；不适用：所有张量尺寸相近或存在多分支对齐约束。
2. **重计算是保留决策的后果，不要把它当独立开关搜索**（§III-D）。适用：任何有重叠 tile 的融合；不适用：按 $C$ 切分或 pwise 层等无重叠的情形。
3. **一维行分块下别指望重算省缓冲，先考虑二维粒度切换或延长融合集合**（§6.4）。适用：存在 $Q$ 方向可切分的 2D 卷积；不适用：已经是 1D 的层（fc、token 维）。
4. **容量不足时优先放弃融合而不是缩小 tile**（Takeaway 5）。适用：层内复用丰富的卷积；不适用：逐元素层或算力特别高效、重算便宜的场景。
5. **解析模型的结论要补上 DMA 与同步开销再落地**（§7.4 M5 的"越小越好"）。适用：任何 tile 尺寸决策；不适用：只做相对比较、不预测绝对延迟的场合。

## 15. 学习效果测试

**概念选择题**

1. 按 Tab. III，对 conv+conv 融合集合切分输出通道 rank $C2$（第二层输入通道）时，Fmap2 的 tile 之间是否存在重叠？由此是否存在"保留-重计算"选择？
2. 论文把重计算视为哪两个选择的后果？这与 DeFiNES 把重计算当作独立开关的做法相比，搜索空间有何变化？
3. Takeaway 1 说最优调度"通常复用最小的张量"。对 64 通道、56×56 的 conv+conv，$P2$ 调度与 $C2$ 调度哪一个需要把滤波器整份驻留？哪一个需要把更大的 fmap 驻留？

**公式推导题**

4. 用 §6.3 的公式计算：Fmap1 为 56×56，conv1 为 3×3 stride 1，conv2 为 5×5 stride 1，$T=4$。每个 tile 需要 Fmap2 与 Fmap1 各多少行？相邻 tile 在 Fmap1 上重叠多少行？不保留 Fmap3（最后一层输出之前的那张 fmap）重叠时重算比例是多少？
5. 承上题，若把 conv1 改为 stride 2（Fmap1 仍 56×56），Fmap1 行数如何变化？请解释为什么步长会放大输入跨度。

**算法执行题**

6. 按 §7.4 的方法，对 §15 第 4 题的 shape 枚举 $T=2$ 与 $T=4$、保留/不保留 Fmap3 重叠四种组合，列出 Fmap3 实算行数、Fmap2 需要行数与片上 Fmap2 + Fmap1 行数之和。
7. 对 §6.5 的 22×22 例子，把调度改为 $T=3$（两个 tile），重做第三步到第六步，比较与 $T=2$ 的缓冲峰值与片外字节。

**工程设计题**

8. 在端侧 NPU 上实现 §6.5 的 M5（$T=1$，保留重叠）时，若行缓冲采用"整块分配、整块释放"，实测峰值会是多少？设计一个环形缓冲方案使峰值回到模型值，并说明引用计数在何时递减。
9. 对 MobileNetv2 的倒残差块（pwise → dwise → pwise，带跳连），用 §12.3 的规则给出一个融合断点方案，并指出跳连分支的驻留会增加多少 L1 占用（以 112×112×24 输入、扩展 6 倍为例估算）。

**反例分析题**

10. 某 NPU 的 L1 只有 48 KB，要跑 224×224×3 输入、64 通道的第一层 7×7 stride 2 卷积与其后的 3×3 卷积。请判断 Takeaway 5 是否适用，给出融合与逐层的 DDR 字节估算，并说明在什么条件下结论会反转。

## 16. 后续阅读建议

**必要前置**

- Parashar 等，*Timeloop: A Systematic Approach to DNN Accelerator Evaluation*（ISPASS 2019）——理解层内映射、缓冲层次与"动作次数 × 单位代价"的解析方法；LoopTree 的逐 tile 分析即基于它（§IV-B）。重点读成本模型与 mapspace 定义。
- Chen 等，*Eyeriss*（ISCA 2016）——数据流分类（weight/output/input stationary）与层内复用的原始定义。
- Wu 等，*Accelergy*（ICCAD 2019）——能耗估计后端；重点读能量查询表的生成方式。

**直接相关**

- Alwani 等，*Fused-Layer CNN Accelerators*（MICRO 2016）——fused-layer 的起点，也是本文的验证对象之一（§V-C2）；对照 Tab. VI 理解"行分块 + 流水线"的原始设计。
- Mei 等，*DeFiNES*（HPCA 2023）——支持全部重计算选择的深度优先调度解析模型；对照本文 §III-D 理解"重计算作为后果"与"重计算作为开关"的差别。
- Zheng 等，*TileFlow*（MICRO 2023）——任意 rank 分区的融合数据流建模；与 LoopTree 的区别在重计算与逐张量保留（Tab. I）。
- Mei 等，*ZigZag*（IEEE TC 2021）——逐张量保留（uneven mapping）的来源；读其 cost model 部分有助于理解 §VI-D。
- Pellauer 等，*Buffets*（ASPLOS 2019）与 Tong 等，*Feather*（ISCA 2024）——LoopTree 的两个实现假设（显式数据编排、处理中重排）的出处。

**寻找融合集合的方法**（可与 LoopTree 组合，§VII-B）

- Cai 等，*Optimus*（ACM TECS 2022，动态规划）；Cai 等，*SET*（ISCA 2023，模拟退火）；Waeijen 等，*ConvFusion*（IEEE Access 2021，Pareto 过滤）。

**后续改进与扩展**

- Nayak 等，*FuseMax*（MICRO 2024）与 *TeAAL*——用扩展 Einsum 建模注意力加速器，是本文表示法在 Transformer 上的延伸。
- Kao 等，*FLAT*（2021，arXiv:2107.06419）——Transformer 注意力的融合数据流，本文验证对象之一。
- 同一作者在 ISPASS 2023 发表的更早版本 *LoopTree: Enabling Exploration of Fused-layer Dataflow Accelerators*（据任务资料；本文未核对其具体内容）可与 TCAS-AI 版本对照阅读，观察设计空间与案例研究的演进。

**本系列后续**

- 第 02 篇 *SoMa*（HPCA 2025）：在多层融合之后，DRAM 预取/写回的时序成为新的优化维度——可视为 LoopTree "容量-传输"静态折中的时间轴版本。
- 第 03 篇 *Applying Graph Explanation to Operator Fusion*（DAC 2023 WIP）：用图解释定位融合组失效的原因——对应本文未处理的"融合集合如何选"问题。

**推荐阅读顺序**：Timeloop → Alwani → DeFiNES → 本文 → TileFlow → SoMa。前两篇建立"映射"与"融合"的直觉，DeFiNES 给出重计算的传统视角，然后本文的空间统一性才能体现出来；TileFlow 用于对比多面体方法的另一种实现；SoMa 把静态容量折中推进到动态时序。

## 17. 参考资料

- 原文：[arXiv:2409.13625v4](https://arxiv.org/abs/2409.13625)；DOI 10.1109/TCASAI.2024.3461716
- 教程：[github.com/Accelergy-Project/looptree-tutorial](https://github.com/Accelergy-Project/looptree-tutorial)（论文脚注 2）
- [16] Alwani, Chen, Ferdman, Milder. Fused-layer CNN accelerators. MICRO 2016.
- [21] Mei, Goetschalckx, Symons, Verhelst. DeFiNES: Enabling fast exploration of the depth-first scheduling space for DNN accelerators through analytical modeling. HPCA 2023.
- [27] Mei, Houshmand, Jain, Giraldo, Verhelst. ZigZag: Enlarging joint architecture-mapping design space exploration for DNN accelerators. IEEE Transactions on Computers, 2021.
- [28] Cai, Wang, Zhang. Optimus: An operator fusion framework for deep neural networks. ACM TECS 2022.
- [29] Cai, Wei, Wu, Peng, Ma. Inter-layer scheduling space definition and exploration for tiled accelerators (SET). ISCA 2023.
- [31] Zheng et al. TileFlow: A framework for modeling fusion dataflow via tree-based analysis. MICRO 2023.
- [33] Parashar et al. Timeloop: A systematic approach to DNN accelerator evaluation. ISPASS 2019.
- [39] Verdoolaege. isl: An integer set library for the polyhedral model. ICMS 2010.
- [40] Tong, Itagi, Chatarasi, Krishna. Feather: A reconfigurable accelerator with data reordering support. ISCA 2024.
- [41] Pellauer et al. Buffets: An efficient and composable storage idiom for explicit decoupled data orchestration. ASPLOS 2019.
- [42] Wu, Emer, Sze. Accelergy: An architecture-level energy estimation methodology for accelerator designs. ICCAD 2019.
- [43] Goetschalckx, Wu, Verhelst. DepFin: A 12-nm depth-first, high-resolution CNN processor for IO-efficient inference. IEEE JSSC 2023.

<!-- 事实核对记录
- 阅读版本：arXiv 2409.13625v4（2024-10-14），HTML 全文，含 §I–VIII 与参考文献；论文无附录。
- 已核对数字：Tab. I 对比；Tab. III 复用模式；Tab. IV 六类选择；Tab. V 五个验证对象误差 0 / 1.2 / 4 / 3.3 / 3.4%；Tab. VI 422 vs 427 kcycles、167/44/6 KB、611/611/688 KB；Tab. VII 1.96/21 KB；Tab. VIII 四行加速比；Tab. X 三个融合集合；§VI-F 的 3×3×64=576；Takeaway 1–5 原文表述。
- 论文内部口径不一致（已在 §10 标注）：逐张量保留收益在摘要/§II-D 为 10×、§VI-D 正文为 9×、Fig. 16 图注为 40%；§VI-E 正文写 P3,Q3 调度、Fig. 17 图注写 P2,Q2。
- 未核对：ISPASS 2023 早期版本的内容（仅按任务资料提及）；LoopTree 源码与教程仓库（未读取，§8 相关内容标为推演）。
- 本文自造并已脚本核对：§6.5 与 §7.4 的 22×22 例子全部数值（Fmap2 行区间、Fmap1 行区间、MAC 3136/4704/3460/5028、片外 556/684/858、峰值 388/330/279、二维块保留 88 激活）；§9.2/§9.3 的延迟数字基于假设的 P_eff=64、BW_eff=4。
-->
