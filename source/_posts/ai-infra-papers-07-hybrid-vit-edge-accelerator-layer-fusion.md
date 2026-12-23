---
title: AI Infra 论文精读（07）：边缘端 Hybrid ViT 加速器——层内循环重排与 Inverted Bottleneck 层间融合
date: 2026-12-23 12:00:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, ViT, 算子融合, 端侧, CNN, Fused-Layer]
math: true
mermaid: true
---

> 论文：Enabling Efficient Hardware Acceleration of Hybrid Vision Transformer (ViT) Networks at the Edge（Joren Dumoulin, Pouya Houshmand, Vikram Jain, Marian Verhelst / KU Leuven MICAS，arXiv 2025-07）· [arXiv:2507.14651](https://arxiv.org/abs/2507.14651) · [代码](https://github.com/KULeuven-MICAS/hyvit-accelerator)（撰写本文时该链接返回 404，未能读取）· 本文约 1.3 万字，阅读约 45 分钟。覆盖范围：arXiv 全文 v1（6 节、1 张表，无附录；Fig. 3/5/7/8 为位图，只能读到图注，读不到图内数值）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | Enabling Efficient Hardware Acceleration of Hybrid Vision Transformer (ViT) Networks at the Edge |
| 作者与机构 | Joren Dumoulin、Pouya Houshmand、Vikram Jain、Marian Verhelst；比利时鲁汶大学（KU Leuven）ESAT 系 MICAS 实验室【原文】 |
| 发表时间、会议或期刊 | arXiv v1，2025 年 7 月 19 日，cs.AR，CC BY 4.0 许可；正文未标注发表会议，排版为短文格式（论文未明确说明） |
| 原文与官方代码链接 | arXiv:2507.14651；代码仓库 https://github.com/KULeuven-MICAS/hyvit-accelerator（Section V 给出；撰写时返回 404） |
| 研究领域 | 端侧神经网络加速器架构、硬件感知调度（空间映射 / 时间循环 / 层融合） |
| 研究对象及硬件平台 | 目标网络 EdgeNeXt-S【原文 §I】；硬件为 16×16 PE 阵列、8 bit 数据、TSMC 28HPC+ 综合（Table I 标注 "28 nm (synth.)"） |
| 阅读难度与前置知识 | 中等。需要：卷积的嵌套 for-loop 表示、空间数据流（spatial mapping）与时间循环（temporal loop）的概念、LayerNorm 定义、inverted bottleneck（MobileNetV2 倒残差）结构、DDR 与 SRAM 访问能量的量级差异 |
| 复现条件 | 参数化 RTL（论文未写明 HDL 语言；仓库当前不可访问）；TSMC 28HPC+ 标准单元与存储宏（非公开）；ZigZag 设计空间探索框架（开源，arXiv:2007.11360）；EdgeNeXt-S 模型（开源，arXiv:2206.10589） |

**一句话总结**：【原文】本文把"混合视觉 Transformer（hybrid ViT）在边缘端跑不快、跑不省电"拆成三个层级的调度问题——阵列上怎么摆（空间映射）、一个算子内部按什么顺序算（层内时间循环重排）、两个算子能否拼成一个数据流（inverted bottleneck 层融合）——并用一个可重构 PE 阵列、像素级（pixelwise）时间循环顺序和 depth-first 的层融合机制分别解决，在 28nm 综合结果上以 13.16 FPS / 18.4 mW 跑完 EdgeNeXt-S 整网。

**问题、发现、方案、效果与限制**：【原文】混合 ViT（如 EdgeNeXt）把卷积块与 Transformer 块拼在一起，算子类型五花八门（普通卷积、逐点卷积、深度可分离卷积、矩阵乘、LayerNorm、softmax），而且 inverted bottleneck 结构会产生比输入大 4 倍的中间激活，对边缘加速器很不友好。作者发现固定空间数据流的阵列在深度可分离卷积上空间利用率极差、LayerNorm 因需要沿通道维统计而被迫把整张特征图在 SRAM 里来回流一遍、以及 DRAM 访问（按 100 pJ/byte 估计）最多占总能耗的 52%，其中 inverted bottleneck 占全部 DRAM 传输的 63.6%。作者据此提出三项创新：可重构 PE 阵列在 $C\mid K$ 与 $C\mid FX$ 两种数据流间切换（整网延迟省 18%）；像素级时间循环顺序配合写回行缓冲，让 LayerNorm/softmax 与前一层融合计算；对两个堆叠的逐点卷积做 X、C 两维分块的 depth-first 层融合，中间激活不再落 DRAM（总能耗估计降 37.6%）。综合结果：1.48 mm²、100 MHz、峰值 1.39 TOPS/W @ 25.6 GMACs/s。限制在于：所有数字均为 ZigZag 估算或综合后仿真而非流片实测；只支持 8 bit；像素级顺序对 softmax 的支持依赖于"softmax 沿通道维"这一前提；层融合假设两层都是逐点卷积。

**全文阅读地图**：背景（§I，hybrid ViT 兴起但无专用加速器）→ 瓶颈（§II–§IV 与 Fig. 3/5：深度可分离卷积的空间停顿、LayerNorm 的时间停顿、inverted bottleneck 的 DRAM 流量）→ 核心洞察（层级化调度：空间映射 → 时间循环 → 层间融合）→ 算法（§III 像素级循环顺序、§IV 层融合两步法）→ 实现（§V 可重构阵列、写回缓冲、可编程 FSM、综合结果）→ 实验（Fig. 3/5/8 与 Table I）→ 局限（§VI 仅一句总结，本文第 11 节补足）。

## 3. 背景知识与技术演进

### 3.1 按技术演进顺序回答五个问题

**1）最原始的方案是什么？为什么当时采用它？** 【原文 §I】早期直接在 CPU 上跑网络，但 CPU 的通用控制逻辑不适合神经网络这种"数据流确定、并行度极高"的计算【原文引用 12, 13】，于是出现了定制处理器。最早的定制 CNN 加速器（本文 Table I 列出的 UNPU JSSC'19、Envision ISSCC'17）采用固定的空间数据流：把输出像素和通道（或权重）固定映射到二维阵列的某两个轴上，所有卷积层都用这一套映射。

**2）传统方案的计算流程、数据流和复杂度？** 【推导】一层卷积可以写成七重嵌套循环：批次 $N$、输出通道 $K$、输入通道 $C$、卷积核 $F_Y,F_X$、输出坐标 $O_Y,O_X$。每个输出元素要对 $C\cdot F_Y\cdot F_X$ 个乘积求和，总计算量 $\text{MACs}=N\cdot K\cdot C\cdot F_Y\cdot F_X\cdot O_Y\cdot O_X$。二维阵列把其中两个循环"空间展开"（spatial unrolling）到阵列的两个轴上，剩下的循环按时间顺序执行（temporal loops）。哪种映射最优，取决于哪一类操作数能在阵列内被复用：输出平稳（output-stationary）复用部分和，权重平稳复用权重，行平稳（row-stationary）兼顾二者【推导，通用知识】。

**3）当规模扩大或硬件变化时，出现什么瓶颈？** 【原文 §I–§II】当网络从纯 CNN 变成 hybrid ViT，层的种类陡然增多：EdgeNeXt 同时含有下采样步进卷积、普通卷积块、逐点卷积（PW）、深度可分离卷积（DW）、LayerNorm（LN）、激活（AC）、softmax（SM）和矩阵乘（Fig. 2）。固定映射的阵列对普通卷积和矩阵乘高效，但**深度可分离卷积没有通道归约维**，每个输出通道只依赖一个输入通道，阵列中用来做通道求和的加法树全部空闲，利用率极低【原文 §II】。此外 Transformer 块的 LN 与 softmax 需要沿通道维做统计，固定顺序下必须把整张特征图从 SRAM 读进读出两遍【原文 §III】。再往上一层，inverted bottleneck 的中间张量比输入大 4 倍，超出片上 SRAM，只能写到 DRAM 再读回【原文 §IV】。

**4）之前的改进方案解决了什么，又遗留了什么问题？** 【原文 §I】面向 ViT 的加速器（Table I 中的 VAQF，16nm FPGA）能跑完整 ViT，但对混合网络中的卷积部分效率不高，且功耗在瓦级；可重构数据流本身不是新概念（论文用 ZigZag 框架【原文引用 25】做映射探索），时间循环重排也是加速器映射研究的经典课题【推导】。遗留下来的问题是：没有工作把"hybrid 网络的多算子类型""非线性层的统计依赖""inverted bottleneck 的中间张量"三件事放在同一张调度栈里一起解决【原文 §I："so far no work has been published that addresses the development of architectures for hybrid networks"】。

**5）本文处于技术演进的哪个位置？** 【推导】本文处在"从单一数据流加速器走向调度栈协同设计"的位置：它不是发明新的 PE，而是把映射决策分成空间、时间、层间三层，在每一层给出一个最小代价的硬件支撑（可重构互连、写回行缓冲、可编程 FSM），并用同一套 ZigZag 工具评估。

### 3.2 关键前置概念

**概念一：卷积的 for-loop 表示与空间映射。** 【原文 §II】"对于二维阵列，数据流 (Spatial Unrolling X)|(Spatial Unrolling Y) 指定了映射到阵列上的 for 循环"。记号 $A\mid B$ 表示循环 $A$ 展开在阵列的一个轴上、$B$ 展开在另一个轴上。【推导】最小例子：对 $1\times1$ 卷积（逐点卷积），$F_Y=F_X=1$，若用 $C\mid K$ 映射，则阵列第 $i$ 行处理输入通道 $c_0+i$，第 $j$ 列处理输出通道 $k_0+j$，PE $(i,j)$ 持有权重 $W[c_0+i][k_0+j]$，输入 $X[c_0+i]$ 沿行多播、沿列被 16 个 PE 复用，列方向用加法树把 16 个乘积加起来作为部分和——这就是本文 §V-A 描述的"$C\mid K$ 流"。

**概念二：时间循环顺序（temporal loop ordering）。** 【原文 §II】没被空间展开的循环按时间先后执行，它们的排列顺序决定了操作数在各层存储之间的驻留与复用。【推导】对逐点卷积，若按"先遍历所有像素的通道 1，再遍历通道 2……"执行，叫通道优先（channel-major）；若按"对一个像素算完所有通道，再换下一个像素"执行，叫像素优先（pixelwise），即本文 Listing 1 的 $x\to y\to c$ 顺序。两者算术完全相同，但产生的输出**到达顺序**不同，而这决定了后面 LayerNorm 能否"边算边归一化"。

**概念三：inverted bottleneck（倒瓶颈）。** 【原文 §IV】MobileNetV2 提出的倒残差结构先用 $1\times1$ 卷积把通道数扩张（通常 4 倍），经深度可分离卷积等处理后再用 $1\times1$ 卷积投影回原通道数【原文引用 6】。中间张量 $T$ 的尺寸是输入的 $E$ 倍，是整张网里最大的激活。

**概念四：沿通道的统计量与 LayerNorm。** 【原文 §III 式 (1)】非线性层"通常需要沿 C 维动态计算层统计量"，论文写成 $E[X]=\sum_{c}X[ox][oy][c]$（对所有 $ox,oy$）。【推导】LayerNorm 对每个像素的 $C$ 个通道求均值 $\mu$ 与方差 $\sigma^2$，再做 $(X-\mu)/\sqrt{\sigma^2+\varepsilon}\cdot\gamma+\beta$；它必须拿到**同一个像素的全部通道**才能开始。

**概念五：EdgeNeXt 与其通道维注意力。** 【原文 §I、Fig. 2】EdgeNeXt【引用 11】由下采样层（DS，步进卷积）、卷积块（CNN）和视觉 Transformer 块（ViT）组成，逐点卷积记为 PW、深度可分离卷积记为 DW，非线性包括 LN、AC、SM。【推演】据 EdgeNeXt 原文摘要（arXiv:2206.10589），其编码器使用 depthwise 卷积与"跨通道维度的自注意力"（self-attention across channel dimensions）。这一点对理解本文第 7 节很关键：本文像素级顺序把同一像素的全部通道聚合在行缓冲里，正好对应"沿通道维做 softmax"的注意力形态；标准多头自注意力（softmax 沿序列维）并不满足这个前提。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| CPU/GPU 通用执行【原文 §I】 | 通用指令流跑所有算子 | 什么都能跑 | 控制开销大，对确定性数据流不高效 | 定制阵列 + 可编程控制 |
| 固定数据流 CNN 加速器（UNPU、Envision）【原文 Table I】 | 单一空间映射跑所有层 | 对卷积/矩阵乘高效、电路简单 | 深度可分离卷积利用率极低；无 ViT 支持 | 阵列在 $C\mid K$ 与 $C\mid FX$ 间可重构 |
| ViT 专用加速器（VAQF）【原文 Table I】 | 面向 Transformer 块设计 | 支持完整 ViT | 卷积部分效率低；16nm FPGA 功耗 8700 mW | 同时支持 CNN 与 ViT 算子，整网 731.1 FPS/W |
| 单独执行 LN/softmax【原文 §III】 | 统计层作为独立层，整图从 SRAM 读入读出 | 控制简单 | 延迟与能耗开销远超其算术量 | 像素级时间循环 + 写回行缓冲，融合进前一层 |
| 中间张量落 DRAM【原文 §IV】 | 两层逐点卷积各自独立执行 | 调度最简单 | $T$ 的写+读占 DRAM 流量的大头 | X、C 两维分块的 depth-first 层融合 |

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：本文的三项创新对应三个不同的"停顿"来源——空间停顿（阵列空转）、时间停顿（SRAM 来回流）、DRAM 停顿（中间张量落片外）。它们的共同点是：改的都是<b>顺序</b>而不是<b>算术</b>，因此可以在不损失精度的前提下拿到收益。</div>

## 4. 问题定义与瓶颈分析

### 4.1 形式化的问题定义

【原文 §I、§II】【推导】整理如下：

- **输入**：一张 hybrid ViT 计算图 $G=(V,E)$，每个算子 $v\in V$ 带有七重循环表示与算子类型 $\tau(v)\in\{\text{Conv},\text{PW},\text{DW},\text{GeMM},\text{LN},\text{SM},\text{AC}\}$；一个加速器模板（$16\times16$ PE 阵列、8 bit 数据、各层存储容量、DRAM 访问代价 100 pJ/byte）。
- **输出**：每个算子的空间映射 $S(v)$（阵列两轴各放哪个循环）、时间循环顺序 $\pi(v)$、以及层与层之间是否融合及如何分块。
- **优化目标**：整网延迟与整网能耗（论文同时报告 EDP，即 Fig. 8 的三个指标）。
- **硬约束**：片上存储容量（PE 本地权重存储、8 kB 输入存储、24 kB 输出寄存器堆、512 kB 全局 SRAM）、阵列维度 16×16、数据位宽 8 bit、累加位宽 32 bit、DRAM 总线 128 bit。
- **评价指标**：FPS、FPS/W、TOPS/W（峰值）——三者口径不同，见第 10 节。

### 4.2 三个瓶颈的根因与表象

**瓶颈一：深度可分离卷积的空间停顿。** 【原文 §II、Fig. 3】用 ZigZag 对两种架构做探索：上层是固定 $OX\mid C$ 数据流的单阵列，对普通卷积和矩阵乘高效，但对深度可分离卷积"空间和时间利用率都很差"，尽管 DW 层的计算量在全网占比极小，却造成"非常大的延迟开销"。【推导】根因在于 DW 卷积的循环结构退化：$K=C$ 且输出通道 $k$ 只读输入通道 $k$，归约维只剩 $F_Y\cdot F_X$（通常 9 个 tap）。在 $OX\mid C$ 映射下，阵列里 256 个 PE 对应 256 个不同的 $(ox,c)$ 组合，每个 PE 需要一个**不同**的输入值，而本文的输入存储只能沿一个维度多播，每个周期只能供给一行或一列共享的值，于是大部分 PE 等数据。换成 $C\mid FX$ 映射后，输入通道 $c$ 沿 $FX$ 轴多播给持有不同 tap 权重的 PE，输出沿阵列行传播、跨周期累加【原文 §V-A】，输入的复用次数从 1 次变成 $F_X$ 次，与 DW 卷积的循环结构匹配。【推演】Fig. 3 的具体利用率数值在位图中，本文读不到；定性结论以论文文字为准。

**瓶颈二：LayerNorm 的时间停顿。** 【原文 §III、Fig. 3 上层】"LayerNorm 带来显著的延迟开销，而该层的运算量可以忽略不计"。【推导】表象是 LN 慢，根因是**输出到达顺序与统计维度不匹配**：若前一层按通道优先顺序产出输出，那么要凑齐一个像素的全部通道必须等整张特征图算完；而 LN 的统计又要全部像素的通道，于是只能把整张图从 SRAM 读一遍算统计、再读一遍做归一化、再写回——这就是论文说的"需要把完整数据在 SRAM 缓存中流入流出"。

**瓶颈三：inverted bottleneck 的 DRAM 流量。** 【原文 §IV、Fig. 5】"按 100 pJ/byte 的访问代价估计，ZigZag 估计 EdgeNeXt-S 的 DRAM 能耗最多占总能耗的 52%"，"inverted bottleneck 结构占 EdgeNeXt-S 全部 DRAM 传输的 63.6%"。【推导】根因是容量：中间张量 $T$ 的大小为 $H\cdot W\cdot E\cdot C$ 字节（8 bit），当它超过 512 kB 的片上 SRAM 时只能写 DRAM，之后第二层再从 DRAM 读回，一来一回 $2\cdot H\cdot W\cdot E\cdot C$ 字节。第 6 节会用一个具体的块把这笔账算出来。

### 4.3 一个定量例子：为什么"算得快"不等于"跑得快"

【推演】取一个 $56\times56$ 分辨率、输入输出 48 通道、扩张比 $E=4$ 的 inverted bottleneck 块（数值为本文自造，用于说明量级）。两层逐点卷积的乘加数为 $2\cdot 56\cdot56\cdot48\cdot192\approx57.8\text{M}$ MAC，在 25.6 GMACs/s 的峰值下只需 2.26 ms；但中间张量 $T$ 有 $56\cdot56\cdot192=602{,}112$ 字节，比 512 kB 的 SRAM 还大，必须落 DRAM。按 100 pJ/byte 计算，仅 $T$ 的一写一读就是 $1.2\text{ MB}\times100\text{ pJ/B}\approx120\ \mu\text{J}$，与整个块的计算能量在同一量级甚至更高。这就是"减少搬运"比"加快计算"更划算的来源。

## 5. 核心洞察与创新点

### 5.1 创新一：可重构 PE 阵列 $C\mid(K\vee FX)$

- **观察到什么？**【原文 §II】固定 $OX\mid C$ 数据流在 DW 卷积上空间与时间利用率都很差；DW 层算术量极小却拖慢整网。
- **为什么可利用？**【推导】DW 卷积的复用来自卷积核 tap（$F_X$ 次输入复用）而非通道归约；只要把 $C$ 与 $F_X$ 放到阵列的两个轴上，输入就能沿 $F_X$ 轴多播，部分和沿时间累加。
- **改变了哪一步？**【原文 §V-A】阵列从"一套固定互连"变成"两套可切换互连"：$C\mid K$ 模式下列方向加法树累加（服务普通/逐点卷积与 GeMM），$C\mid FX$ 模式下输出沿行传播、跨周期累加（服务 DW）。
- **收益来自？**【原文 §II】提高阵列利用率（并行度），而非减少计算或搬运："与固定数据流设计相比延迟节省 18%"。
- **代价？**【原文 §V-D】可重构带来的硬件开销仅 1.1%，计入 PE 阵列面积；【推导】此外每层需要根据类型选模式，这是调度器/编译器的工作。
- **去掉会怎样？**【原文 §II】固定数据流架构即 Fig. 3 的上层，整网延迟高 18%（基准为本文的 baseline 加速器）。

### 5.2 创新二：像素级时间循环顺序 + 写回缓冲作为非线性引擎

- **观察到什么？**【原文 §III】LN/softmax 的算术量可忽略，但延迟开销显著，因为它们需要沿 C 维的统计量（式 (1)）。
- **为什么可利用？**【推导】统计量只依赖**单个像素内的全部通道**。如果让前一层的输出按"一个像素的全部通道连续产出"的顺序到达，那么只要缓存最内层循环的 $C$ 个值，就拥有了归一化所需的全部信息。
- **改变了哪一步？**【原文 §III、Listing 1】把时间循环顺序改为 $x\to y\to c$（像素级），配合 $C$ 与 $K$ 的空间映射；并在写回路径上加一个写回缓冲（writeback buffer），"在把输出写回本地存储之前先缓冲"，用它直接实现非线性层【原文 §V-B】。
- **收益来自？**【原文 §III】省掉 LN/softmax 作为独立层时整图在 SRAM 的流入流出，即**减少搬运与时间停顿**；"这种非线性层的并行实现可以消除它们对系统性能的延迟与能量开销"。
- **代价？**【推导】像素级顺序约束了空间映射必须是 $C\mid K$ 类（$C$、$K$ 在阵列轴上），并且每像素要先把 $K$ 维全部算完才能触发统计；写回缓冲要容纳一个像素的全部 $K$ 通道（32 bit 累加值）。
- **去掉会怎样？**【原文 §III】回到"整图流入流出 SRAM"的独立 LN 层。

### 5.3 创新三：inverted bottleneck 的 depth-first 层融合

- **观察到什么？**【原文 §IV】剩余开销来自片外 DRAM，而 inverted bottleneck 的临时通道扩张产生大中间激活，受 SRAM 容量限制只能进出 DRAM。
- **为什么可利用？**【推导】第二层逐点卷积对扩张通道做全归约，但它的每个输出像素只依赖**同一位置**的 $T$ 像素（$1\times1$ 核没有空间邻域），所以只要 $T$ 的一个分块算出来，就能立刻用它更新输出的部分和，无需等整张 $T$。
- **改变了哪一步？**【原文 §IV、Fig. 4 下半】把两层"各自算完再交给对方"改成 depth-first：沿 $X$ 和 $C$ 两维对 $T$ 分块，块 $t_1$ 一产出就存入本地存储（步骤 1），随即用它计算输出块 $o_1$ 的部分结果并累加，然后丢弃 $t_1$ 腾出空间（步骤 2）。
- **收益来自？**【原文 Fig. 5】减少 DDR 搬运字节："加入层融合机制后系统总能耗降低 37.6%"（估计值）。
- **代价？**【推导】(a) 输出部分和需以 32 bit 在片上跨 $C$ 块累加，占用片上存储；(b) 两层的循环必须联合分块，调度更复杂；(c) 控制器必须支持操作数来源/目标可编程【原文 §V-C】。
- **去掉会怎样？**【原文 Fig. 5】$T$ 占全网 DRAM 传输 63.6%，这一部分流量全部保留。

### 5.4 新旧方案对照与数据流图

| 维度 | 传统做法 | 本文做法 | 作用层 |
|---|---|---|---|
| 空间映射 | 固定 $OX\mid C$ | 按层类型切换 $C\mid K$ / $C\mid FX$ | 阵列互连 |
| 时间循环 | 通道优先，LN 作为独立层 | 像素级 $x\to y\to c$，LN/softmax 在写回缓冲中完成 | 层内顺序 |
| 层间边界 | 每层独立，中间张量落 DRAM | 两个逐点卷积 depth-first 融合，$T$ 分块即产即消 | 层间调度 |
| 控制 | 固定序列 | 32 bit 指令总线可编程 FSM，操作数来源/目标可编程【原文 §V-C】 | 控制器 |

层融合的数据流（【推导】根据 §IV 文字与 Fig. 4 图注整理）：

```mermaid
graph LR
    X["输入 X<br/>H×W×C<br/>来自 SRAM"] --> PW1["PW1: 1×1 扩张<br/>C → E·C"]
    W1["权重 W1<br/>C×E·C"] --> PW1
    PW1 --> T["T 分块 t1<br/>沿 X、C 分块<br/>存本地存储"]
    T -->|"步骤 2：立即消费"| PW2["PW2: 1×1 投影<br/>E·C → C<br/>部分和累加"]
    W2["权重 W2<br/>E·C×C"] --> PW2
    PW2 --> O["输出分块 o1<br/>32 bit 部分和<br/>跨 C 块累加"]
    O -->|"全部 C 块完成"| Q["量化 → 写回 SRAM/DRAM"]
    T -.->|"丢弃，不落 DRAM"| D(("丢弃"))
```

### 5.5 哪些是真正的新思想，哪些是组合与工程贡献

【推演】(1) 可重构数据流阵列属于**工程实现贡献**：多数据流阵列在加速器文献中已有先例，本文的贡献是针对 hybrid ViT 的层类型分布选出了最小的一组模式（两种），并把开销压到 1.1%。(2) 像素级时间循环顺序属于**已有技术的新用法**：时间循环重排是映射研究的经典工具，但"用顺序换取非线性层可在线计算"并把写回缓冲复用为非线性引擎，是本文的巧思。(3) 层融合的**思想**（fused-layer，让中间分块不落片外）在 CNN 加速器研究中已有渊源（见第 16 节 Alwani 等 2016 年的工作），本文的新意在于把它用在 inverted bottleneck 的两个逐点卷积之间，并给出 X、C 双维分块与可编程操作数来源的实现方式。

**图 A（§5）：加速器整体机制——离线 ZigZag 选映射与循环顺序，片上 FSM 按指令驱动阵列、写回缓冲与层融合，只有未融合的中间张量 T 才经过片外 DRAM**（【推导】按 §II–§V 整理）
图例：橙色 = 离线（主机）；蓝色 = 片上；橙黄圆柱 = 片外 DRAM；边上标注搬运的内容与大小（大小取第 6.3 节的 56×56×48 块）。

```mermaid
graph TD
    subgraph OFF["离线：主机上的 ZigZag 映射"]
        M1["逐层选空间映射<br/>C∣K：Conv / PW / GeMM<br/>C∣FX：DW 卷积"]
        M2["选时间循环顺序<br/>像素级 x→y→c（后接 LN/softmax 时）"]
        M3["生成指令序列<br/>操作数来源 / 目标可编程"]
        M1 --> M3
        M2 --> M3
    end
    subgraph ACC["加速器芯片（片上）"]
        FSM["可编程 FSM 控制器<br/>32 bit 指令总线"]
        IB["输入存储 8 kB<br/>X 分块，沿一维多播"]
        WB["PE 本地权重存储<br/>权重驻留，单播"]
        PE["16×16 可重构 PE 阵列<br/>C∣K：列方向加法树累加<br/>C∣FX：输出沿行传播，跨周期累加"]
        OR["输出寄存器堆 24 kB<br/>32 bit 结果"]
        WR["写回缓冲<br/>缓存一个像素的全部 K 通道"]
        NL["非线性引擎<br/>LN / softmax / 量化 / 激活"]
        SRAM[("全局 SRAM 512 kB")]
        FSM -->|"按指令装 X 分块"| IB
        FSM -->|"按指令装权重"| WB
        IB -->|"多播输入"| PE
        WB -->|"单播权重"| PE
        PE -->|"32 bit 结果"| OR
        OR -->|"同一像素的 K 个通道"| WR
        WR --> NL
        NL -->|"写回"| SRAM
    end
    DDR[("片外 DRAM<br/>100 pJ/byte")]
    M3 -->|"指令"| FSM
    SRAM -->|"未融合：T 整张写出（例 602 kB，放不下）"| DDR
    DDR -->|"未融合：T 读回做 PW2"| SRAM
    classDef off fill:#fff3e0,stroke:#ef6c00,color:#000;
    classDef chip fill:#e3f2fd,stroke:#1565c0,color:#000;
    classDef dram fill:#ffe0b2,stroke:#e65100,color:#000;
    class M1,M2,M3 off;
    class FSM,IB,WB,PE,OR,WR,NL,SRAM chip;
    class DDR dram;
```

要点：三项创新分别作用在"映射（M1/M2）""写回缓冲 WR→NL""层融合时 T 不再走 SRAM↔DDR 的两条边"上；图里唯一通向 DRAM 的数据边就是未融合时 T 的那一写一读。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值范围 | 是否决策变量 |
|---|---|---|---|---|
| $H,W$ | 特征图高、宽 | 像素 | 正整数 | 否（模型给定） |
| $C$ | 块的输入/输出通道数 | 通道 | 正整数 | 否 |
| $E$ | 扩张比 | 无量纲 | 通常 4【原文 §IV】 | 否 |
| $T$ | 中间张量 | $H\times W\times EC$ | — | 否 |
| $X,O$ | 块输入、输出 | $H\times W\times C$ | — | 否 |
| $B$ | 激活/权重的字节数 | 字节 | 本文 1（8 bit） | 否（硬件给定） |
| $Q$ | DRAM 读写字节数 | 字节 | 非负 | 否（由决策决定） |
| $T_X,C_t$ | $T$ 沿 X、C 的分块大小 | 像素、通道 | $1\le T_X\le W$，$1\le C_t\le EC$ | **是**（ZigZag 优化【原文 §IV】） |
| $N_{PE}$ | PE 数 | 个 | 256 | 否（参数化，本文取 16×16） |
| $f$ | 时钟频率 | Hz | 100 MHz【原文 §V-D】 | 否 |
| $P_{peak}$ | 峰值吞吐 | MAC/s | 25.6 G | 否 |
| $e_{DRAM}$ | DRAM 每字节访问能量 | pJ/byte | 100（估计用）【原文 §IV】 | 否 |
| $\mu,\sigma^2$ | 单像素通道均值、方差 | — | — | 否 |
| $\gamma,\beta$ | LN 的缩放与偏移 | $C$ 维向量 | — | 否 |

### 6.2 公式一：沿通道的层统计量与 LayerNorm（论文式 (1) 及其展开）

**它解决什么问题？**【原文 §III 式 (1)】论文把非线性层的共同需求抽象为"沿 C 维计算层统计量"：$E[X]=\sum_{c=0}^{C}X[ox][oy][c]$，对所有 $ox,oy$ 成立。【推导】下面把它展开成 LayerNorm 的完整计算。

**从哪个定义出发？** LayerNorm 的定义：对像素 $p=(ox,oy)$ 的通道向量 $x_p\in\mathbb{R}^{C}$，
$$\mu_p=\frac{1}{C}\sum_{c=0}^{C-1}x_p[c],\qquad \sigma_p^2=\frac{1}{C}\sum_{c=0}^{C-1}\bigl(x_p[c]-\mu_p\bigr)^2,\qquad y_p[c]=\gamma_c\cdot\frac{x_p[c]-\mu_p}{\sqrt{\sigma_p^2+\varepsilon}}+\beta_c.$$

**每一步变换的依据与含义：** (i) 均值是式 (1) 的求和除以 $C$——论文写的是求和，实际 LN 用均值，二者只差一个常数因子【推导】；(ii) 方差采用有偏估计（除以 $C$ 而非 $C-1$），这是 LN 的标准定义；(iii) $\varepsilon$ 防止除零，8 bit 量化场景下 $\sigma^2$ 可能为 0（所有通道相等）；(iv) $\gamma,\beta$ 是逐通道的可学习仿射参数。

**成立条件：** 同一像素的全部 $C$ 个通道**同时可得**。这正是像素级时间循环顺序要保证的。

**七步中的小规模手算：** 取一个像素的 4 个通道值 $x=[1,2,3,6]$，$\gamma=\mathbf{1},\beta=\mathbf{0},\varepsilon\approx0$。
1. 求和：$1+2+3+6=12$；
2. 均值：$\mu=12/4=3$；
3. 偏差：$[-2,-1,0,3]$；
4. 平方和：$4+1+0+9=14$；
5. 方差：$\sigma^2=14/4=3.5$，$\sigma=1.8708$；
6. 归一化：$[-2,-1,0,3]/1.8708=[-1.069,-0.535,0,1.604]$；
7. 仿射：输出 $=[-1.069,-0.535,0,1.604]$。

**在线（流式）版本——Welford 递推：**【推导】如果不想在缓冲上扫两遍，可以在通道值陆续到达时维护 $(n,\text{mean},M_2)$：每来一个值 $x$，$n\leftarrow n+1$，$\delta=x-\text{mean}$，$\text{mean}\leftarrow\text{mean}+\delta/n$，$M_2\leftarrow M_2+\delta\cdot(x-\text{mean})$，最后 $\sigma^2=M_2/n$。对 $[1,2,3,6]$：

| 到达值 | $n$ | $\delta$ | 新 mean | $x-\text{mean}$ | $M_2$ |
|---|---|---|---|---|---|
| 1 | 1 | 1 | 1.0 | 0 | 0 |
| 2 | 2 | 1 | 1.5 | 0.5 | 0.5 |
| 3 | 3 | 1.5 | 2.0 | 1.0 | 2.0 |
| 6 | 4 | 4 | 3.0 | 3.0 | 14.0 |

$\sigma^2=14/4=3.5$，与两遍法一致。但它只解决了统计量的计算，归一化输出仍需要对每个通道值再用一次 $x_p[c]$，所以行缓冲本身不可省。

**边界与数值稳定：** 若所有通道相等则 $\sigma^2=0$，必须靠 $\varepsilon$；8 bit 输入下均值的动态范围最多 8 bit，但平方和需要约 16 bit、$C$ 个平方和的累加需 $\lceil\log_2 C\rceil+16$ 位，这是行缓冲引擎的位宽需求【推演】。

### 6.3 公式二：inverted bottleneck 块的 DRAM 传输量（融合前后）

**它解决什么问题？**【原文 §IV】量化层融合到底省了多少片外传输，并说明节省来自哪里。

**从哪个定义出发？**【推导】把一个块拆成两个逐点卷积：PW1 的权重 $W_1\in\mathbb{R}^{C\times EC}$，PW2 的权重 $W_2\in\mathbb{R}^{EC\times C}$，激活 8 bit。

**逐项写出（未融合）：** 假设 $T$ 超出 SRAM（第 4.3 节例子成立），
$$Q_{\text{unfused}}=\underbrace{B\cdot HWC}_{\text{读 }X}+\underbrace{B\cdot C\cdot EC}_{\text{读 }W_1}+\underbrace{B\cdot HWEC}_{\text{写 }T}+\underbrace{B\cdot HWEC}_{\text{读 }T}+\underbrace{B\cdot EC\cdot C}_{\text{读 }W_2}+\underbrace{B\cdot HWC}_{\text{写 }O}.$$

**逐项写出（融合）：** $T$ 的分块只进本地存储，不进 DRAM：
$$Q_{\text{fused}}=B\cdot\bigl(HWC+C\cdot EC+EC\cdot C+HWC\bigr).$$

**相减得节省量：**
$$\Delta Q=Q_{\text{unfused}}-Q_{\text{fused}}=2\cdot B\cdot H\cdot W\cdot E\cdot C,$$
节省比例（设 $B=1$、输出通道数等于 $C$）：
$$\rho=\frac{\Delta Q}{Q_{\text{unfused}}}=\frac{AE}{A+AE+EC}=\frac{1}{1/E+1+C/A},\qquad A:=HW.$$

**每一项的物理含义：** $AE$ 项是中间张量的读写（可省），$A$ 项是输入读与输出写（不可省，除非再与相邻层融合），$EC$ 项是权重（很小）。当 $A\to\infty$ 时 $\rho\to E/(E+1)=0.8$，即扩张比 4 时**最多省 80% 的块内 DRAM 字节**；当 $A$ 很小（深层低分辨率）或 $E$ 接近 1 时收益下降。

**成立条件：** (a) 两层都是逐点卷积（无空间邻域）；(b) $T$ 的分块与输出部分和能放进本地存储；(c) 第二层对扩张通道的全归约可以在分块间累加（32 bit 部分和）。

**手算（第 4.3 节的块）：** 取 $H=W=56$、$C=48$、$E=4$、$B=1$，则 $A=3136$，$EC=192$：

| 项目 | 字节数 | 说明 |
|---|---|---|
| 读 $X$ | $56\cdot56\cdot48=150{,}528$ | 8 bit |
| 读 $W_1$ | $48\cdot192=9{,}216$ | |
| 写 $T$ | $56\cdot56\cdot192=602{,}112$ | 超过 512 kB SRAM |
| 读 $T$ | $602{,}112$ | |
| 读 $W_2$ | $192\cdot48=9{,}216$ | |
| 写 $O$ | $150{,}528$ | |
| **$Q_{\text{unfused}}$** | **1,523,712** | ≈1.45 MiB |
| **$Q_{\text{fused}}$** | $150{,}528+9{,}216+9{,}216+150{,}528=$ **319,488** | |
| **$\Delta Q$** | $2\cdot3136\cdot192=$ **1,204,224** | |
| **$\rho$** | $1{,}204{,}224/1{,}523{,}712=$ **79.0%** | 公式：$12544/(3136+12544+192)=12544/15872=0.790$ |

按论文的 100 pJ/byte：融合前 DRAM 能量 $1.5237\text{ MB}\times100\text{ pJ/B}\approx152.4\ \mu\text{J}$，融合后 $\approx31.9\ \mu\text{J}$，单块每帧省 $120.4\ \mu\text{J}$【推演】。

<div class="f07-figB">
<style>
.f07-figB{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f07-figB .f07-title{font-weight:bold;margin-bottom:4px;}
.f07-figB .f07-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f07-figB .f07-sw{display:inline-block;width:12px;height:12px;border:1px solid #777;border-radius:2px;vertical-align:-2px;margin:0 3px 0 10px;}
.f07-figB .f07-h{font-weight:bold;font-size:12px;margin:10px 0 4px;}
.f07-figB .f07-scroll{overflow-x:auto;padding-bottom:4px;}
.f07-figB .f07-tensor{display:flex;align-items:center;gap:10px;margin:4px 0;}
.f07-figB .f07-tlabel{flex:0 0 190px;font-size:12px;text-align:right;line-height:1.3;}
.f07-figB .f07-depth{display:inline-grid;gap:3px;}
.f07-figB .f07-depth span{display:block;height:34px;line-height:34px;text-align:center;font-size:12px;border:1px solid #777;border-radius:3px;box-sizing:border-box;background:#e3f2fd;}
.f07-figB .f07-depth span.f07-ddr{background:#ffe0b2;}
.f07-figB .f07-chain{display:flex;align-items:stretch;gap:4px;margin:6px 0;}
.f07-figB .f07-chainname{flex:0 0 100px;display:flex;align-items:center;font-weight:bold;font-size:12px;line-height:1.3;}
.f07-figB .f07-op{flex:0 0 auto;min-width:108px;border:1px solid #777;border-radius:4px;padding:4px 6px;text-align:center;font-size:12px;background:#eceff1;line-height:1.3;}
.f07-figB .f07-op b{display:block;}
.f07-figB .f07-op.f07-ddr{background:#ffe0b2;}
.f07-figB .f07-op.f07-onchip{background:#e3f2fd;}
.f07-figB .f07-op.f07-pass{background:#c8e6c9;}
.f07-figB .f07-ar{flex:0 0 auto;align-self:center;color:#444;font-size:13px;padding:0 1px;}
.f07-figB .f07-total{flex:0 0 auto;align-self:center;font-weight:bold;white-space:nowrap;padding-left:8px;font-size:12px;}
.f07-figB .f07-note{font-size:12px;color:#333;margin-top:8px;border-top:1px dashed #bbb;padding-top:6px;}
</style>
<div class="f07-title">图 B（§6.3）：inverted bottleneck 块（56×56×48，E=4）的逐算子张量与片外字节——融合前 T 整张落 DDR，融合后 T 分块只在片上直通</div>
<div class="f07-legend">色块图例：<span class="f07-sw" style="background:#e3f2fd;"></span>仅片上（X、O、权重）<span class="f07-sw" style="background:#ffe0b2;"></span>经过片外 DRAM（T）<span class="f07-sw" style="background:#c8e6c9;"></span>融合后片上直通、0 B 片外（T 分块）。通道条每个色块 = 12 个通道，三张量的空间尺寸都是 56×56。</div>
<div class="f07-h">① 逐算子张量尺寸（8 bit/元素）：T 的通道数是 X、O 的 E = 4 倍</div>
<div class="f07-scroll">
<div class="f07-tensor"><div class="f07-tlabel">X 块输入 56×56×48<br/>150,528 B（片上）</div><div class="f07-depth" style="grid-template-columns:repeat(4,34px);"><span></span><span></span><span></span><span></span></div></div>
<div class="f07-tensor"><div class="f07-tlabel">T 中间张量 56×56×192<br/>602,112 B（放不进 512 kB SRAM）</div><div class="f07-depth" style="grid-template-columns:repeat(16,34px);"><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span><span class="f07-ddr"></span></div></div>
<div class="f07-tensor"><div class="f07-tlabel">O 块输出 56×56×48<br/>150,528 B（片上）</div><div class="f07-depth" style="grid-template-columns:repeat(4,34px);"><span></span><span></span><span></span><span></span></div></div>
</div>
<div class="f07-h">② 片外 DRAM 字节账（每个方块 = 一次 DRAM 读或写，数字为字节数）</div>
<div class="f07-scroll">
<div class="f07-chain"><div class="f07-chainname">融合前<br/>逐算子独立执行</div><div class="f07-op f07-onchip"><b>读 X</b>150,528 B</div><div class="f07-ar">→</div><div class="f07-op"><b>PW1 读 W₁</b>9,216 B</div><div class="f07-ar">→</div><div class="f07-op f07-ddr"><b>写 T</b>602,112 B</div><div class="f07-ar">→</div><div class="f07-op f07-ddr"><b>读 T</b>602,112 B</div><div class="f07-ar">→</div><div class="f07-op"><b>PW2 读 W₂</b>9,216 B</div><div class="f07-ar">→</div><div class="f07-op f07-onchip"><b>写 O</b>150,528 B</div><div class="f07-total">Q<sub>unfused</sub> = 1,523,712 B</div></div>
<div class="f07-chain"><div class="f07-chainname">融合后<br/>depth-first 层融合</div><div class="f07-op f07-onchip"><b>读 X</b>150,528 B</div><div class="f07-ar">→</div><div class="f07-op"><b>PW1 读 W₁</b>9,216 B</div><div class="f07-ar">→</div><div class="f07-op f07-pass"><b>T 分块片上直通</b>即产即消，0 B 片外</div><div class="f07-ar">→</div><div class="f07-op"><b>PW2 读 W₂</b>9,216 B</div><div class="f07-ar">→</div><div class="f07-op f07-onchip"><b>写 O</b>150,528 B</div><div class="f07-total">Q<sub>fused</sub> = 319,488 B</div></div>
</div>
<div class="f07-note">要点：两种执行方式的计算量完全相同（57.8 MMAC），差别只在 T——融合前它一写一读共 1,204,224 B 必须经过 DRAM（占全部片外字节的 79.0%），融合后这部分为 0；按 100 pJ/byte 折算，单块 DRAM 能量从 152.4 µJ 降到 31.9 µJ【推演】。</div>
</div>

**分块后的片上占用（【推演】，论文未给出具体 $T_X,C_t$）：** 若沿 X 取 $T_X=8$ 列、沿 C 取 $C_t=64$，则 $T$ 分块 $=8\cdot56\cdot64=28{,}672$ 字节（28 kB）；输出部分和 $8\cdot56\cdot48\times4=86{,}016$ 字节（84 kB），需跨 $192/64=3$ 个 C 块累加；X 方向共 $56/8=7$ 个带。片上峰值约 114 kB，远小于未融合时的 602 kB，这就是"把容量需求压回片内"的来源。

**边界情况：** 若 $HWEC<\text{SRAM}$ 容量，未融合时 $T$ 也可以不落 DRAM，$\Delta Q$ 归零，融合只剩省 SRAM 往返的收益；若两层之间有 $3\times3$ DW 卷积，则 $T$ 分块需要额外一列（或一行）halo，见第 11、12 节。

### 6.4 公式三：峰值吞吐与峰值能效（核对 25.6 GMACs/s 与 1.39 TOPS/W）

【推导】$P_{peak}=N_{PE}\cdot f=16\cdot16\cdot100\text{ MHz}=256\cdot10^8=25.6\text{ GMAC/s}$，与论文一致【原文 §V-D】。按 1 MAC = 2 ops 的惯例，峰值算力 $=51.2$ GOPS，于是峰值功耗 $=51.2\text{ GOPS}/1.39\text{ TOPS/W}=36.8$ mW。论文给出的整网运行功耗为 18.4 mW【原文 §V-D】，约为峰值功耗的一半——这与整网利用率不可能达到 100% 一致（非线性层、DW 层、搬运会拉低平均值）。整网能效 $731.1\text{ FPS/W}$【原文 Table I】是另一个口径：$13.16\text{ FPS}/18.4\text{ mW}=715\text{ FPS/W}$，与 731.1 相差约 2%，可能来自四舍五入或测量点不同（论文未说明）。

## 7. 算法执行流程

### 7.1 整体流程

【推导】综合 §II–§V，加速器执行一层或一个融合子图的流程如下：

```text
输入：计算图 G，每层的类型 τ、形状、权重；加速器参数（阵列 16×16、存储容量）
离线（ZigZag）：
  for 每层 v in G:
      候选空间映射 S(v) ∈ {C|K（Conv/PW/GeMM）, C|FX（DW）}
      时间循环顺序 π(v) ← 像素级 x→y→c（若后接 LN/softmax 沿 C 的统计）
      评估延迟/能量，选最优；生成指令序列（操作数来源/目标可编程）
在线（FSM 控制器）：
  for 每个指令:
      按指令把 X 分块装入 8 kB 输入存储（多播）、权重装入 PE 本地存储
      阵列按 S(v) 计算，32 bit 结果进 24 kB 输出寄存器堆
      写回缓冲：处理总线争用；对同一像素的全部通道做 LN/softmax/量化/激活
      写回全局 SRAM（512 kB）或 DRAM
  若为 inverted bottleneck 融合对：
      沿 X、C 分块，T 块即产即消，输出部分和累加后量化写回
```

### 7.2 模块拆解

- **空间映射选择**【原文 §II、§V-A】：输入张量形状 $H\times W\times C$，权重 $K\times C\times F_Y\times F_X$；$C\mid K$ 时列方向加法树累加，$C\mid FX$ 时输出沿行传播跨周期累加。依赖：输出像素依赖其 receptive field 内的输入与全部 $C$ 通道。
- **像素级时间循环**【原文 §III、Listing 1】：循环顺序 $x\in[1,X]$（列）$\to y\in[1,Y]$（行）$\to c\in[1,C]$（通道）。最内层结束后，缓冲里恰好是一个像素的全部通道。
- **写回缓冲 / 非线性引擎**【原文 §V-B】：两个职责——总线争用时暂存；实现 LN、softmax、量化、激活。所需容量：一个像素全部 $K$ 通道的 32 bit 值，$K\le 192$ 时仅 768 字节【推演】。
- **层融合调度**【原文 §IV】：两层循环联合分块；步骤 1 产出 $T$ 块，步骤 2 消费并丢弃。

### 7.3 像素级顺序下的逐点卷积 + LayerNorm 伪代码

【推导】把 §III 与 §V-A/B 串起来：

```text
for x in 1..X:                         # 像素级：列优先
  for y in 1..Y:                       #         行次之
    for kt in 1..K/16:                 # 输出通道块（沿阵列一轴展开 16 个）
      acc[0..15] = 0
      for ct in 1..C/16:               # 输入通道块（另一轴展开，加法树归约）
        从输入存储多播 X[x][y][ct*16 .. ct*16+15]
        acc += adder_tree(X_block · W[kt, ct])      # PE 本地权重单播
      写回缓冲[kt*16 .. kt*16+15] = acc             # 32 bit
    # 此时像素 (x,y) 的全部 K 个通道都在写回缓冲中
    用缓冲计算 μ, σ²（第 6.2 节两遍法或 Welford）→ 归一化 → γ,β → 量化 → 激活
    写回 SRAM
```

每一步的输入输出与开销：内层 $ct$ 循环每次 256 个 MAC、读 16 个输入值与 256 个权重（权重驻留 PE 本地，不必反复读）；每像素需要 $K\cdot C/256$ 个阵列周期。LayerNorm 本身只需 $O(K)$ 次向量运算与一次 $K$ 元素的行缓冲读写，相对卷积可以忽略，这就是"消除其延迟开销"的含义。

### 7.4 最小非平凡例子：手推像素级顺序如何"凑齐"统计量

【推演】取 $X=3$ 列、$Y=2$ 行、$C=4$，只看输出到达顺序（数值任意）。

**像素级顺序（Listing 1）** 产出的通道向量按下面顺序到达写回缓冲：

| 步骤 | 完成的像素 | 缓冲内容 | 能否算 LN |
|---|---|---|---|
| 1 | $(x{=}1,y{=}1)$ | 该像素 4 个通道 | 能，立即计算 |
| 2 | $(x{=}1,y{=}2)$ | 4 个通道 | 能 |
| 3 | $(x{=}2,y{=}1)$ | 4 个通道 | 能 |
| 4 | $(x{=}2,y{=}2)$ | 4 个通道 | 能 |
| 5–6 | 其余 2 个像素 | 4 个通道 | 能 |

每一步只缓存 **4 个值**（最内层 $c$ 循环的长度），LN 在每一步之后立刻触发，不产生任何额外的 SRAM 往返。

**通道优先顺序（反例）** 若按 $c\to y\to x$ 执行，第 1 步产出的是通道 1 在全部 6 个像素上的值，第 2 步是通道 2 的 6 个值……直到第 4 步结束才有第一个像素的全部通道。要在线计算，缓冲必须容纳 $3\cdot2\cdot4=24$ 个值，即**整张特征图**；若缓冲放不下，只能把整图写回 SRAM 再作为独立 LN 层读两遍（统计一遍、归一化一遍）。这就是【原文 §III】"需要把完整数据在 SRAM 缓存中流入流出"的具体含义。被淘汰的方案是通道优先顺序，最终选择是像素级顺序。

**手推 LN 数值**：用第 6.2 节的像素值 $[1,2,3,6]$，得到输出 $[-1.069,-0.535,0,1.604]$；若后续需要 8 bit 量化，取缩放 $s=0.1$（【假设】示例值），输出整数 $[-11,-5,0,16]$。

<div class="f07-figC1">
<style>
.f07-figC1{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f07-figC1 .f07-title{font-weight:bold;margin-bottom:4px;}
.f07-figC1 .f07-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f07-figC1 .f07-sw{display:inline-block;width:12px;height:12px;border:1px solid #777;border-radius:2px;vertical-align:-2px;margin:0 3px 0 10px;}
.f07-figC1 .f07-h{font-weight:bold;font-size:12px;margin:10px 0 4px;}
.f07-figC1 .f07-scroll{overflow-x:auto;padding-bottom:4px;}
.f07-figC1 .f07-fm{display:inline-grid;grid-template-columns:44px repeat(3,54px);grid-auto-rows:34px;gap:3px;}
.f07-figC1 .f07-fm span{display:block;height:34px;line-height:34px;text-align:center;font-size:12px;border:1px solid #777;border-radius:3px;box-sizing:border-box;background:#eceff1;}
.f07-figC1 .f07-fm span.f07-hd{background:#fff;border-style:dashed;color:#555;}
.f07-figC1 .f07-fm span.f07-act{background:#ffe082;font-weight:bold;}
.f07-figC1 .f07-cards{display:flex;gap:6px;}
.f07-figC1 .f07-card{flex:0 0 130px;border:1px solid #777;border-radius:4px;padding:5px 7px;font-size:12px;background:#eceff1;line-height:1.35;}
.f07-figC1 .f07-card b{display:block;margin-bottom:3px;}
.f07-figC1 .f07-card.f07-act{background:#ffe082;}
.f07-figC1 .f07-card.f07-done{background:#c8e6c9;}
.f07-figC1 .f07-card.f07-bad{background:#ef9a9a;}
.f07-figC1 .f07-kv{display:flex;justify-content:space-between;}
.f07-figC1 .f07-kv i{font-style:normal;color:#555;}
.f07-figC1 .f07-note{font-size:12px;color:#333;margin-top:8px;border-top:1px dashed #bbb;padding-top:6px;}
</style>
<div class="f07-title">图 C-1（§7.4）：像素级顺序 x→y→c 下，每个像素的全部通道连续到达写回缓冲——以 (x=1,y=1) 的 4 个通道值 [1,2,3,6] 为例，Welford 统计量随通道到达逐个更新，第 4 个值一到就能算 LN</div>
<div class="f07-legend">色块图例：<span class="f07-sw" style="background:#ffe082;"></span>当前步 / 刚到达的通道<span class="f07-sw" style="background:#c8e6c9;"></span>已完成（通道已计入统计量 / 像素已完成 LN）<span class="f07-sw" style="background:#eceff1;"></span>待处理<span class="f07-sw" style="background:#ef9a9a;"></span>被淘汰的方案（通道优先）</div>
<div class="f07-h">① 像素级顺序：通道向量到达写回缓冲的先后（X=3 列，Y=2 行；格内数字为步序）</div>
<div class="f07-scroll">
<div class="f07-fm"><span class="f07-hd"></span><span class="f07-hd">x=1</span><span class="f07-hd">x=2</span><span class="f07-hd">x=3</span><span class="f07-hd">y=1</span><span class="f07-act">步 1</span><span>步 3</span><span>步 5</span><span class="f07-hd">y=2</span><span>步 2</span><span>步 4</span><span>步 6</span></div>
</div>
<div class="f07-h">② 步 1 内部：像素 (x=1,y=1) 的 4 个通道值陆续到达，Welford 状态 (n, mean, M₂) 逐个更新——每一步只缓存这 4 个值</div>
<div class="f07-scroll">
<div class="f07-cards">
<div class="f07-card f07-done"><b>到达 x[0] = 1</b><div class="f07-kv"><i>n</i><span>1</span></div><div class="f07-kv"><i>δ = x − mean</i><span>1</span></div><div class="f07-kv"><i>新 mean</i><span>1.0</span></div><div class="f07-kv"><i>x − 新 mean</i><span>0</span></div><div class="f07-kv"><i>M₂</i><span>0</span></div></div>
<div class="f07-card f07-done"><b>到达 x[1] = 2</b><div class="f07-kv"><i>n</i><span>2</span></div><div class="f07-kv"><i>δ</i><span>1</span></div><div class="f07-kv"><i>新 mean</i><span>1.5</span></div><div class="f07-kv"><i>x − 新 mean</i><span>0.5</span></div><div class="f07-kv"><i>M₂</i><span>0.5</span></div></div>
<div class="f07-card f07-done"><b>到达 x[2] = 3</b><div class="f07-kv"><i>n</i><span>3</span></div><div class="f07-kv"><i>δ</i><span>1.5</span></div><div class="f07-kv"><i>新 mean</i><span>2.0</span></div><div class="f07-kv"><i>x − 新 mean</i><span>1.0</span></div><div class="f07-kv"><i>M₂</i><span>2.0</span></div></div>
<div class="f07-card f07-act"><b>到达 x[3] = 6（通道齐）</b><div class="f07-kv"><i>n</i><span>4</span></div><div class="f07-kv"><i>δ</i><span>4</span></div><div class="f07-kv"><i>新 mean</i><span>3.0</span></div><div class="f07-kv"><i>x − 新 mean</i><span>3.0</span></div><div class="f07-kv"><i>M₂</i><span>14.0</span></div></div>
<div class="f07-card f07-done"><b>立即做 LN（不访存）</b><div class="f07-kv"><i>σ² = M₂ / n</i><span>14 / 4 = 3.5</span></div><div class="f07-kv"><i>σ</i><span>1.8708</span></div><div class="f07-kv"><i>归一化</i><span>[−1.069, −0.535, 0, 1.604]</span></div><div class="f07-kv"><i>γ=1, β=0 → 输出</i><span>[−1.069, −0.535, 0, 1.604]</span></div><div class="f07-kv"><i>写回</i><span>写回 SRAM</span></div></div>
</div>
</div>
<div class="f07-h">③ 反例：通道优先顺序 c→y→x 被淘汰——每一步产出的是一个通道在全部 6 个像素上的值</div>
<div class="f07-scroll">
<div class="f07-cards">
<div class="f07-card f07-bad"><b>第 1 步</b>通道 1 在全部 6 个像素上的值（6 个）</div>
<div class="f07-card f07-bad"><b>第 2 步</b>通道 2 的 6 个值</div>
<div class="f07-card f07-bad"><b>第 3 步</b>通道 3 的 6 个值</div>
<div class="f07-card f07-bad"><b>第 4 步</b>通道 4 的 6 个值——此时才有第一个像素的全部通道</div>
</div>
</div>
<div class="f07-note">要点：像素级顺序让 LN 的"沿 C 统计"在每个像素的最后一个通道到达时就地完成，缓冲只需 4 个值；通道优先顺序要凑齐一个像素就得等整张图，缓冲需容纳 3·2·4 = 24 个值（整张特征图），放不下就只能整图写回 SRAM 再作为独立 LN 层读两遍。</div>
</div>

### 7.5 最小非平凡例子：手推 inverted bottleneck 层融合

【推演】取 $X=4$ 列、$Y=2$ 行、$C=2$、$E=2$，则 $EC=4$。分块：$T_X=2$ 列、$C_t=2$ 个扩张通道，于是 X 方向 2 个带、C 方向 2 个块，共 4 个 $T$ 块。权重与激活如下（ReLU）：

- $W_1$：$T_1=X_0$，$T_2=X_1$，$T_3=X_0+X_1$，$T_4=-X_0+X_1$（即 $W_1=\begin{bmatrix}1&0&1&-1\\0&1&1&1\end{bmatrix}$）；
- $W_2$：$O_0=\text{act}(T_1)+\text{act}(T_3)+\text{act}(T_4)$，$O_1=\text{act}(T_2)-\text{act}(T_3)+\text{act}(T_4)$。

输入 $X$（每格为 2 个通道）：

| | $x=1$ | $x=2$ | $x=3$ | $x=4$ |
|---|---|---|---|---|
| $y=1$ | (1,2) | (3,1) | (2,4) | (1,1) |
| $y=2$ | (2,0) | (1,3) | (4,1) | (0,2) |

**执行序列（C 块 1 = $\{T_1,T_2\}$，C 块 2 = $\{T_3,T_4\}$）：**

1. **X 带 $x\in\{1,2\}$，C 块 1**：对 $y=1$：$(x{=}1)$ 得 $T_1{=}1,T_2{=}2$；$(x{=}2)$ 得 $T_1{=}3,T_2{=}1$。$y=2$：$(x{=}1)$ 得 $2,0$；$(x{=}2)$ 得 $1,3$。ReLU 不变。存为 $T$ 块（8 个值）。PW2 部分和：$p_0=\text{act}(T_1)$，$p_1=\text{act}(T_2)$，即 $(x{=}1,y{=}1)$：$(1,2)$；$(x{=}2,y{=}1)$：$(3,1)$；$(x{=}1,y{=}2)$：$(2,0)$；$(x{=}2,y{=}2)$：$(1,3)$。累加到 $O$ 部分和（32 bit），**丢弃 $T$ 块**。
2. **同 X 带，C 块 2**：$(x{=}1,y{=}1)$：$T_3=3,T_4=1$，act 后 $(3,1)$，$q=(3+1,\,-3+1)=(4,-2)$；$(x{=}2,y{=}1)$：$T_3=4,T_4=-2\to0$，$q=(4+0,\,-4+0)=(4,-4)$；$(x{=}1,y{=}2)$：$T_3=2,T_4=-2\to0$，$q=(2,-2)$；$(x{=}2,y{=}2)$：$T_3=4,T_4=2$，$q=(6,-2)$。累加后带内输出完成：$(x{=}1,y{=}1)=(1+4,\,2-2)=(5,0)$；$(x{=}2,y{=}1)=(7,-3)$；$(x{=}1,y{=}2)=(4,-2)$；$(x{=}2,y{=}2)=(7,1)$。**写出 $O$ 的前 2 列**。
3. **X 带 $x\in\{3,4\}$，C 块 1**：$y=1$：$(x{=}3)$：$T=(2,4)$；$(x{=}4)$：$(1,1)$。$y=2$：$(x{=}3)$：$(4,1)$；$(x{=}4)$：$(0,2)$。部分和 $p$ 同值。
4. **同 X 带，C 块 2**：$(x{=}3,y{=}1)$：$T_3=6,T_4=2$，$q=(8,-4)$；$(x{=}4,y{=}1)$：$T_3=2,T_4=0$，$q=(2,-2)$；$(x{=}3,y{=}2)$：$T_3=5,T_4=-3\to0$，$q=(5,-5)$；$(x{=}4,y{=}2)$：$T_3=2,T_4=2$，$q=(4,0)$。最终：$(x{=}3,y{=}1)=(2+8,\,4-4)=(10,0)$；$(x{=}4,y{=}1)=(1+2,\,1-2)=(3,-1)$；$(x{=}3,y{=}2)=(4+5,\,1-5)=(9,-4)$；$(x{=}4,y{=}2)=(0+4,\,2+0)=(4,2)$。

**状态变化小结**：$T$ 块峰值占用 $2\cdot2\cdot2=8$ 个值（8 bit），$O$ 部分和峰值 $2\cdot2\cdot2=8$ 个 32 bit 值；$T$ 的 DRAM 写读为 **0**。若未融合，$T$ 整张 $4\cdot2\cdot4=32$ 个值要写 DRAM 再读回，且网络放大到 $56\times56\times192$ 时就是 602 kB。被淘汰的方案是"两层独立执行"，最终选择是"X 带 × C 块"的联合分块。

<div class="f07-figC2">
<style>
.f07-figC2{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f07-figC2 .f07-title{font-weight:bold;margin-bottom:4px;}
.f07-figC2 .f07-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f07-figC2 .f07-sw{display:inline-block;width:12px;height:12px;border:1px solid #777;border-radius:2px;vertical-align:-2px;margin:0 3px 0 10px;}
.f07-figC2 .f07-h{font-weight:bold;font-size:12px;margin:10px 0 4px;}
.f07-figC2 .f07-scroll{overflow-x:auto;padding-bottom:4px;}
.f07-figC2 .f07-sched{display:inline-grid;grid-template-columns:120px repeat(2,150px);grid-auto-rows:34px;gap:3px;}
.f07-figC2 .f07-sched span{display:block;height:34px;line-height:34px;text-align:center;font-size:12px;border:1px solid #777;border-radius:3px;box-sizing:border-box;background:#eceff1;}
.f07-figC2 .f07-sched span.f07-hd{background:#fff;border-style:dashed;color:#555;}
.f07-figC2 .f07-sched span.f07-act{background:#ffe082;font-weight:bold;}
.f07-figC2 .f07-cards{display:flex;gap:8px;align-items:stretch;}
.f07-figC2 .f07-card{flex:0 0 200px;border:1px solid #777;border-radius:4px;padding:6px 8px;font-size:12px;background:#eceff1;line-height:1.35;}
.f07-figC2 .f07-card.f07-act{background:#fff;border-color:#c62828;}
.f07-figC2 .f07-card b{display:block;margin-bottom:4px;}
.f07-figC2 .f07-card.f07-act b{background:#ffe082;margin:-6px -8px 6px;padding:5px 8px;border-radius:3px 3px 0 0;}
.f07-figC2 .f07-sub{font-size:11px;color:#555;margin:4px 0 2px;}
.f07-figC2 .f07-g{display:grid;grid-template-columns:28px repeat(2,72px);grid-auto-rows:28px;gap:2px;}
.f07-figC2 .f07-g span{display:block;height:28px;line-height:28px;text-align:center;font-size:12px;border:1px solid #999;border-radius:3px;box-sizing:border-box;background:#fff;}
.f07-figC2 .f07-g span.f07-lb{border:none;background:transparent;color:#555;}
.f07-figC2 .f07-g span.f07-t{background:#ffe0b2;}
.f07-figC2 .f07-g span.f07-p{background:#eceff1;}
.f07-figC2 .f07-g span.f07-o{background:#e3f2fd;}
.f07-figC2 .f07-act-line{margin-top:6px;font-weight:bold;}
.f07-figC2 .f07-note{font-size:12px;color:#333;margin-top:8px;border-top:1px dashed #bbb;padding-top:6px;}
</style>
<div class="f07-title">图 C-2（§7.5）：X 带 × C 块联合分块的 4 步执行序列（X=4 列，Y=2 行，C=2，E=2；T_X=2 列，C_t=2 个扩张通道）——T 块即产即消，O 的 32 bit 部分和跨 C 块累加</div>
<div class="f07-legend">色块图例：<span class="f07-sw" style="background:#ffe082;"></span>当前步（示例高亮步骤 1）<span class="f07-sw" style="background:#ffe0b2;"></span>本步产出的 T 块（8 bit，用完即丢弃，不落 DRAM）<span class="f07-sw" style="background:#eceff1;"></span>本步 PW2 部分和 / 待执行<span class="f07-sw" style="background:#e3f2fd;"></span>片上 O 部分和（32 bit，跨 C 块累加）</div>
<div class="f07-h">① 调度顺序：外层按 X 带、内层按 C 块（每格 = 一个 T 块的产出与消费）</div>
<div class="f07-scroll">
<div class="f07-sched"><span class="f07-hd"></span><span class="f07-hd">C 块 1 {T₁, T₂}</span><span class="f07-hd">C 块 2 {T₃, T₄}</span><span class="f07-hd">X 带 x∈{1,2}</span><span class="f07-act">步骤 1 → 丢弃 T 块</span><span>步骤 2 → 写出 O 的前 2 列</span><span class="f07-hd">X 带 x∈{3,4}</span><span>步骤 3 → 丢弃 T 块</span><span>步骤 4 → 写出 O 的后 2 列</span></div>
</div>
<div class="f07-h">② 每一步的片上状态（每格为 (通道 0, 通道 1)；行 y=1、y=2；列对应该 X 带的两列）</div>
<div class="f07-scroll">
<div class="f07-cards">
<div class="f07-card f07-act"><b>步骤 1 · X 带 x∈{1,2} × C 块 1</b><div class="f07-sub">T 块（T₁, T₂），ReLU 不变</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-t">(1, 2)</span><span class="f07-t">(3, 1)</span><span class="f07-lb">y=2</span><span class="f07-t">(2, 0)</span><span class="f07-t">(1, 3)</span></div><div class="f07-sub">PW2 部分和 p = (act T₁, act T₂)</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-p">(1, 2)</span><span class="f07-p">(3, 1)</span><span class="f07-lb">y=2</span><span class="f07-p">(2, 0)</span><span class="f07-p">(1, 3)</span></div><div class="f07-sub">O 部分和（累加后）</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-o">(1, 2)</span><span class="f07-o">(3, 1)</span><span class="f07-lb">y=2</span><span class="f07-o">(2, 0)</span><span class="f07-o">(1, 3)</span></div><div class="f07-act-line">动作：丢弃 T 块，等待 C 块 2</div></div>
<div class="f07-card"><b>步骤 2 · 同 X 带 × C 块 2</b><div class="f07-sub">T 块（T₃, T₄），ReLU 后</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-t">(3, 1)</span><span class="f07-t">(4, 0)</span><span class="f07-lb">y=2</span><span class="f07-t">(2, 0)</span><span class="f07-t">(4, 2)</span></div><div class="f07-sub">q = (T₃+T₄, −T₃+T₄)</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-p">(4, −2)</span><span class="f07-p">(4, −4)</span><span class="f07-lb">y=2</span><span class="f07-p">(2, −2)</span><span class="f07-p">(6, −2)</span></div><div class="f07-sub">O 累加后 = 步骤 1 + 步骤 2</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-o">(5, 0)</span><span class="f07-o">(7, −3)</span><span class="f07-lb">y=2</span><span class="f07-o">(4, −2)</span><span class="f07-o">(7, 1)</span></div><div class="f07-act-line">动作：写出 O 的前 2 列，丢弃 T 块</div></div>
<div class="f07-card"><b>步骤 3 · X 带 x∈{3,4} × C 块 1</b><div class="f07-sub">T 块（T₁, T₂）</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-t">(2, 4)</span><span class="f07-t">(1, 1)</span><span class="f07-lb">y=2</span><span class="f07-t">(4, 1)</span><span class="f07-t">(0, 2)</span></div><div class="f07-sub">PW2 部分和 p</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-p">(2, 4)</span><span class="f07-p">(1, 1)</span><span class="f07-lb">y=2</span><span class="f07-p">(4, 1)</span><span class="f07-p">(0, 2)</span></div><div class="f07-sub">O 部分和（新带，从 0 起）</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-o">(2, 4)</span><span class="f07-o">(1, 1)</span><span class="f07-lb">y=2</span><span class="f07-o">(4, 1)</span><span class="f07-o">(0, 2)</span></div><div class="f07-act-line">动作：丢弃 T 块，等待 C 块 2</div></div>
<div class="f07-card"><b>步骤 4 · 同 X 带 × C 块 2</b><div class="f07-sub">T 块（T₃, T₄），ReLU 后</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-t">(6, 2)</span><span class="f07-t">(2, 0)</span><span class="f07-lb">y=2</span><span class="f07-t">(5, 0)</span><span class="f07-t">(2, 2)</span></div><div class="f07-sub">q = (T₃+T₄, −T₃+T₄)</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-p">(8, −4)</span><span class="f07-p">(2, −2)</span><span class="f07-lb">y=2</span><span class="f07-p">(5, −5)</span><span class="f07-p">(4, 0)</span></div><div class="f07-sub">O 最终 = 步骤 3 + 步骤 4</div><div class="f07-g"><span class="f07-lb">y=1</span><span class="f07-o">(10, 0)</span><span class="f07-o">(3, −1)</span><span class="f07-lb">y=2</span><span class="f07-o">(9, −4)</span><span class="f07-o">(4, 2)</span></div><div class="f07-act-line">动作：写出 O 的后 2 列</div></div>
</div>
</div>
<div class="f07-note">要点：T 块的峰值占用始终是 2·2·2 = 8 个 8 bit 值，O 部分和峰值 8 个 32 bit 值，T 的 DRAM 写读为 0；若两层独立执行，T 整张 4·2·4 = 32 个值必须先写 DRAM 再读回——放大到 56×56×192 就是 602 kB。被淘汰：两层独立执行；最终选择：X 带 × C 块的联合分块。</div>
</div>

## 8. 深入工程实现

### 8.1 九维分析表

| 维度 | 论文实现【原文】 | 说明与【推演】 |
|---|---|---|
| 数据布局 | 8 bit 激活与权重，32 bit 累加【§V】；权重分布于每个 PE 的本地权重存储，单播访问；激活沿阵列一个维度多播【§V】 | 像素级顺序要求同一像素的全部通道连续到达写回缓冲；权重布局需与 $C\mid K$ / $C\mid FX$ 两种模式各匹配一次【推演】 |
| 循环结构 | 空间：$C\mid K$ 或 $C\mid FX$；时间：像素级 $x\to y\to c$（Listing 1） | 融合时两层循环联合分块（沿 X、C）【§IV】 |
| 内存层次 | PE 本地权重存储 → 8 kB 输入存储（多播）/ 24 kB 输出寄存器堆 → 512 kB 全局 SRAM → 片外 DRAM（128 bit 总线）【§V】 | 全局 SRAM 由所有下层存储以用户可编程方式共用【§V】 |
| 数据搬运 | 写回缓冲负责与 DRAM/SRAM 的总线争用，总线空闲时写回【§V-B】；DRAM 代价按 100 pJ/byte 估计【§IV】 | 融合后 $T$ 不进 DRAM；输入带可能被多个 C 块重复读取（片上）【推演】 |
| 数据复用 | $C\mid K$：输入沿列被 16 个 PE 复用，权重驻留 PE；$C\mid FX$：输入沿行被 $F_X$ 个 tap 复用，跨周期累加【§V-A】 | 层融合把 $T$ 的复用从"DRAM 读回"变为"本地存储即产即消"【推演】 |
| 调度 | 中央 FSM 控制器，32 bit 指令总线高度可编程；操作数来源与目标可编程到整个存储层次【§V-C】 | 映射与分块由 ZigZag 离线探索，分块大小由 ZigZag 优化【§II、§IV】 |
| 并行 | 256 PE 空间并行；非线性层在写回缓冲上并行实现【§III】 | 像素之间在 LN 阶段天然独立，可流水【推演】 |
| 编译实现 | 无编译器；指令由控制器执行，映射来自 ZigZag | 官方仓库撰写时不可访问，见 8.2 |
| 正确性 | "在不同配置下功能测试"【§V】；融合前后算术相同（只改顺序） | 量化点不同会引入数值差异：未融合时 $T$ 落 DRAM 前量化为 8 bit，融合时 $T$ 可能保持更高精度【假设，论文未说明】 |

### 8.2 官方源码：本节不适用（仓库不可访问）

【原文 §V】论文给出的实现地址为 https://github.com/KULeuven-MICAS/hyvit-accelerator，并说明"PE 阵列维度、总线宽度、存储大小和深度可分离层支持都是参数化的"。**撰写本文时（2026-12-23）该地址返回 HTTP 404**，因此源码部分本节不适用：不提供任何目录、函数名或调用链；以下只给出明确标注的教学实现。

### 8.3 教学参考实现（Python，非生产级）

【推演】以下代码只演示"融合前后算术等价、$T$ 不落片外"的结构，省略量化和阵列映射细节：

```python
import numpy as np

def inverted_bottleneck_unfused(X, W1, W2):
    """X: (H, W, C); W1: (C, E*C); W2: (E*C, C)。T 整张物化，相当于写 DRAM 再读回。"""
    T = np.maximum(X @ W1, 0)        # 中间张量：此处会被写出到片外
    return T @ W2                     # 再从片外读回 T

def inverted_bottleneck_fused(X, W1, W2, Tx, Ct):
    """沿 X 分带（Tx 列）、沿扩张通道分块（Ct 个），T 块即产即消。"""
    H, W, C = X.shape
    EC = W1.shape[1]
    O = np.zeros((H, W, C), dtype=np.int32)       # 32 bit 部分和
    for x0 in range(0, W, Tx):
        xb = slice(x0, min(x0 + Tx, W))           # X 带
        for c0 in range(0, EC, Ct):
            cb = slice(c0, min(c0 + Ct, EC))      # C 块
            T_tile = np.maximum(X[:, xb] @ W1[:, cb], 0)   # 步骤 1：算 T 块，存本地
            O[:, xb] += T_tile @ W2[cb, :]                  # 步骤 2：立即消费并累加
    return O                                      # 全部 C 块完成后再量化、写回

def layernorm_pixel(buf, eps=1e-5):
    """buf: (..., C)，同一批像素的全部通道已在行缓冲中；逐像素沿最后一维归一化。"""
    mu = buf.mean(axis=-1, keepdims=True)
    var = ((buf - mu) ** 2).mean(axis=-1, keepdims=True)   # 有偏方差
    return (buf - mu) / np.sqrt(var + eps)
```

验证方法：随机生成 $X,W_1,W_2$，断言 `inverted_bottleneck_fused(X, W1, W2, Tx=4, Ct=3)` 与未融合版本在 $\pm1$ 个最低位内一致（整数部分和完全一致）。阅读真实 RTL 时，建议按"控制器指令译码 → 操作数来源/目标 → 阵列模式切换 → 写回缓冲非线性引擎"的顺序定位【推演】。

## 9. 性能模型与收益来源

### 9.1 理想模型

【推导】沿用指南的模型：
$$T_{\text{compute}}=\frac{F}{P_{\text{effective}}},\qquad T_{\text{memory}}=\frac{Q}{BW_{\text{effective}}}.$$
完全串行时 $T\approx T_{\text{compute}}+T_{\text{memory}}$；理想重叠时 $T\approx\max(T_{\text{compute}},T_{\text{memory}})$。真实执行还要加上流水线启停、依赖等待、总线争用与 DMA/同步开销，因此**不能把理想下界当作实测延迟**。本文的写回缓冲正是为"总线争用"这一项服务的【原文 §V-B】。

### 9.2 对第 4.3 节的块做符号与数值估算

【推演】$F=2\cdot56\cdot56\cdot48\cdot192=57.8$ MMAC；$P_{\text{effective}}=25.6\text{ GMAC/s}\times u$，$u$ 为阵列利用率。若 $u=1$，$T_{\text{compute}}=2.26$ ms。DRAM 总线 128 bit，若与 100 MHz 同频则 $BW=1.6$ GB/s：未融合 $Q=1.524$ MB → $T_{\text{memory}}=0.95$ ms；融合后 $Q=0.319$ MB → $0.20$ ms。能耗侧：DRAM 能量分别为 152.4 µJ 与 31.9 µJ；若把峰值功耗 36.8 mW（第 6.4 节推导）当作计算期间的近似功耗，计算能量约 $36.8\text{ mW}\times2.26\text{ ms}=83$ µJ。于是 DRAM 占比从未融合的约 $152/(152+83)=65\%$ 降到融合后的约 $31.9/(31.9+83)=28\%$，块能量下降约 51%。这些数字只用于解释因果链，**不是论文的实测值**。

### 9.3 收益的因果链

| 创新 | 改变了哪个量 | 机制 | 论文报告的整网效果 |
|---|---|---|---|
| 可重构阵列 $C\mid(K\vee FX)$ | $P_{\text{effective}}\uparrow$（利用率） | DW 层的空间停顿减少 | 延迟 −18%【原文 §II】 |
| 像素级顺序 + 写回缓冲 | SRAM 往返 $\downarrow$、时间停顿 $\downarrow$ | LN/softmax 不再整图流入流出 | Fig. 8 中的延迟/能量分量（图内数值本文读不到） |
| 层融合 | $Q_{\text{DRAM}}\downarrow$ | $T$ 不落 DRAM，块内最多省 $E/(E+1)$ | 系统能耗 −37.6%【原文 Fig. 5 图注】 |

<div class="f07-figD">
<style>
.f07-figD{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f07-figD .f07-title{font-weight:bold;margin-bottom:4px;}
.f07-figD .f07-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f07-figD .f07-sw{display:inline-block;width:12px;height:12px;border:1px solid #777;border-radius:2px;vertical-align:-2px;margin:0 3px 0 10px;}
.f07-figD svg{display:block;width:100%;max-width:680px;height:auto;}
.f07-figD .f07-note{font-size:12px;color:#333;margin-top:8px;border-top:1px dashed #bbb;padding-top:6px;}
</style>
<div class="f07-title">图 D（§9）：一个 56×56×48 inverted bottleneck 块的片外 DRAM 字节（融合前 vs 融合后，第 6.3 节手算），以及论文报告的两项整网收益（延迟 −18%、系统能耗 −37.6%）</div>
<div class="f07-legend">色块图例：<span class="f07-sw" style="background:#c8e6c9;"></span>读 X / 写 O（不可省）<span class="f07-sw" style="background:#eceff1;"></span>权重 W₁ / W₂（各 9,216 B）<span class="f07-sw" style="background:#ef9a9a;"></span>T 的写 / 读（融合后为 0）<span class="f07-sw" style="background:#ffe082;"></span>本文方案保留的基线比例</div>
<svg viewBox="0 0 680 275" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="融合前后片外字节与整网收益对比">
<defs>
<marker id="f07-arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L7,3 z" fill="#555"/></marker>
</defs>
<text x="10" y="20" font-size="13" font-weight="bold" fill="#222">① 片外 DRAM 字节（B）：条长按字节等比例，总长 = 1,523,712 B</text>
<text x="10" y="60" font-size="12" font-weight="bold" fill="#222">融合前</text>
<text x="10" y="74" font-size="11" fill="#555">逐算子独立执行</text>
<text x="10" y="90" font-size="12" font-weight="bold" fill="#222">合计 1,523,712 B</text>
<rect x="130" y="48" width="53.4" height="26" fill="#c8e6c9" stroke="#777"/>
<rect x="183.4" y="48" width="3.3" height="26" fill="#eceff1" stroke="#777"/>
<rect x="186.7" y="48" width="213.4" height="26" fill="#ef9a9a" stroke="#777"/>
<rect x="400.1" y="48" width="213.4" height="26" fill="#ef9a9a" stroke="#777"/>
<rect x="613.5" y="48" width="3.3" height="26" fill="#eceff1" stroke="#777"/>
<rect x="616.8" y="48" width="53.4" height="26" fill="#c8e6c9" stroke="#777"/>
<text x="293" y="65" font-size="11" text-anchor="middle" fill="#222">写 T 602,112</text>
<text x="507" y="65" font-size="11" text-anchor="middle" fill="#222">读 T 602,112</text>
<text x="156" y="42" font-size="11" text-anchor="middle" fill="#222">读 X 150,528</text>
<text x="643" y="42" font-size="11" text-anchor="middle" fill="#222">写 O 150,528</text>
<text x="185" y="90" font-size="10" text-anchor="middle" fill="#555">W₁</text>
<text x="615" y="90" font-size="10" text-anchor="middle" fill="#555">W₂</text>
<text x="10" y="116" font-size="12" font-weight="bold" fill="#222">融合后</text>
<text x="10" y="130" font-size="11" fill="#555">depth-first 层融合</text>
<text x="10" y="146" font-size="12" font-weight="bold" fill="#222">合计 319,488 B</text>
<rect x="130" y="104" width="53.4" height="26" fill="#c8e6c9" stroke="#777"/>
<rect x="183.4" y="104" width="3.3" height="26" fill="#eceff1" stroke="#777"/>
<rect x="186.7" y="104" width="3.3" height="26" fill="#eceff1" stroke="#777"/>
<rect x="190" y="104" width="53.4" height="26" fill="#c8e6c9" stroke="#777"/>
<text x="130" y="146" font-size="11" fill="#222">读 X 150,528 · W₁ 9,216 · W₂ 9,216 · 写 O 150,528</text>
<line x1="246" y1="156" x2="670" y2="156" stroke="#c62828" stroke-dasharray="4 3" marker-start="url(#f07-arr)" marker-end="url(#f07-arr)"/>
<text x="458" y="172" font-size="12" text-anchor="middle" fill="#c62828">省去 T 的一写一读 1,204,224 B → 片外字节 −79.0%</text>
<text x="10" y="196" font-size="13" font-weight="bold" fill="#222">② 论文报告的整网收益（估计值，条全长 = 基线 100%）</text>
<text x="10" y="220" font-size="11" fill="#222">延迟</text>
<rect x="150" y="206" width="246" height="20" fill="#ffe082" stroke="#777"/>
<rect x="396" y="206" width="54" height="20" fill="#ef9a9a" stroke="#777"/>
<text x="273" y="220" font-size="11" text-anchor="middle" fill="#222">保留 82%</text>
<text x="401" y="220" font-size="11" fill="#222">−18%</text>
<text x="460" y="220" font-size="11" fill="#555">可重构阵列 C∣(K∨FX) vs 固定 OX∣C；整网延迟</text>
<text x="10" y="254" font-size="11" fill="#222">系统能耗</text>
<rect x="150" y="240" width="187.2" height="20" fill="#ffe082" stroke="#777"/>
<rect x="337.2" y="240" width="112.8" height="20" fill="#ef9a9a" stroke="#777"/>
<text x="243" y="254" font-size="11" text-anchor="middle" fill="#222">保留 62.4%</text>
<text x="342" y="254" font-size="11" fill="#222">−37.6%</text>
<text x="460" y="254" font-size="11" fill="#555">加入层融合后；DRAM 按 100 pJ/byte 估计</text>
</svg>
<div class="f07-note">要点：块一级的账（①）解释了整网收益（②）从哪里来——T 的一写一读占块内片外字节的 79.0%，而 inverted bottleneck 占 EdgeNeXt-S 全部 DRAM 传输的 63.6%、DRAM 最多占总能耗 52%【原文 §IV】，所以让 T 不落 DDR 能把系统能耗拉低 37.6%（估计值，口径见 10.1）。两项收益口径不同：18% 是延迟，37.6% 是能耗。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 映射设计空间探索【原文 §II、Fig. 3】 | ZigZag，16×16 PE 阵列，EdgeNeXt-S 逐层与整网 | 固定 $OX\mid C$ 单数据流加速器 | 可重构 $C\mid(K\vee FX)$ 延迟省 18% | DW 层的空间停顿是整网延迟的重要来源 | 估计值；Fig. 3 的具体数值在位图中 |
| DRAM 能量占比【原文 §IV、Fig. 5】 | ZigZag，DRAM 100 pJ/byte | 无层融合 | DRAM 最多占总能耗 52%；inverted bottleneck 占 DRAM 传输 63.6% | 片外传输是剩余能耗的主因 | 依赖单一 DRAM 代价假设 |
| 层融合增益【原文 Fig. 5 图注】 | 同上 | 无层融合的加速器 | 系统总能耗 −37.6% | 融合显著降低整网能耗 | 估计值；口径见 10.1 |
| 综合与功耗仿真【原文 §V-D、Fig. 7】 | TSMC 28HPC+，100 MHz，8 bit | — | 1.48 mm²；可重构开销 1.1%；峰值 1.39 TOPS/W @ 25.6 GMACs/s | 硬件开销小、峰值能效高 | 综合结果，非流片实测 |
| 整网运行【原文 §V-D】 | 同上，EdgeNeXt-S | Section II 的 baseline 加速器（Fig. 8） | 13.16 FPS，18.4 mW，731.1 FPS/W | 整网效率优于对比工作 | 仿真；FPS/W 的口径见 10.1 |
| 对比【原文 Table I】 | 本文 vs UNPU/Envision/ISSCC'21/ISSCC'23/VAQF | 各对比工作 | 731.1 FPS/W @78.8% 精度；VAQF 2.85 FPS/W @81.5% | 兼具层支持范围与整网效率 | 精度、工艺、功耗区间不同 |

### 10.1 三个关键数字的口径核对

- **1.39 TOPS/W @ 25.6 GMACs/s**：【原文 §V-D】是**峰值**能效：$256$ PE × $100$ MHz = $25.6$ GMAC/s（第 6.4 节核对一致），按 1 MAC = 2 ops 得 51.2 GOPS，对应峰值功耗约 36.8 mW【推演】。它是综合后功耗仿真的结果，Table I 明确标注 "28 nm (synth.)"，摘要中"implemented in 28nm CMOS"不应理解为流片。
- **18%**：【原文 §II】是**延迟**节省，比较对象是固定 $OX\mid C$ 单数据流架构，数据来源是 ZigZag 设计空间探索，范围是整网。它不包含后续两项创新的贡献。
- **37.6%**：【原文 Fig. 5 图注】是**系统能耗**降低，条件是"DRAM 访问代价 100 pJ/byte"。图注措辞"with the addition of the layer fusion mechanism"暗示它是在已有前两项优化的加速器上**追加**层融合得到的增量，但论文未明确写出基线是否已含可重构阵列与像素级顺序【假设】。【推演】用第 6.3 节的比例做一致性检查：若融合能去掉 inverted bottleneck 块内约 80% 的 DRAM 字节，而该结构占总 DRAM 传输 63.6%，则总 DRAM 字节下降约 $0.8\times63.6\%\approx51\%$；要让总能耗下降 37.6%，DRAM 在融合前总能耗中的占比需达到约 $37.6/51\approx74\%$，高于 §IV 给出的"最多 52%"。差异的可能解释：52% 是在未优化基线上估的，而经过前两项优化后 SRAM 与计算停顿减少，DRAM 的占比会上升；或 Fig. 8 的 37.6% 含有叠加效应。论文未给出足够数据裁定，读者应把 37.6% 视为**工具估算**而非实测。
- **731.1 FPS/W**：按定义 $13.16\text{ FPS}/18.4\text{ mW}=715\text{ FPS/W}$，与 731.1 相差约 2%，论文未说明原因（可能是四舍五入或不同测量点）。

### 10.2 公平性与消融

【推导】(1) 三项创新在 Fig. 8 中分别给出对延迟、能量、EDP 的归一化贡献，具备消融结构，但图内数值本文读不到。(2) Table I 的对比工作精度从 40.1% 到 81.5% 不等、工艺从 40 nm 到 16 nm FPGA 不等，FPS/W 不能直接横比；本文以 78.8% 精度（Table I 脚注：目标网络 ImageNet Top-1）处于中上位置。(3) 所有数字均未经过硅后测量，DRAM 代价、总线争用、SRAM 能量都是模型参数。(4) 精度方面，论文未报告融合或像素级顺序对网络精度的影响；由于两者都不改变算术，只可能通过量化点变化影响精度（见第 11 节）。

## 11. 局限性与反例

【推导】【推演】整理：

1. **数值精度与量化点**：未融合时 $T$ 写 DRAM 前通常量化为 8 bit；融合后 $T$ 留在片内，可能以更高精度参与第二层。这会改变数值结果（通常更好，但与离线量化校准不一致时可能更差）。论文未说明 $T$ 在融合路径中的位宽【假设】。
2. **像素级顺序与 softmax 的适用范围**：【原文 §V-B】称写回缓冲可实现 softmax。但按第 3.2 节概念五，这只对"沿通道维归一化"的注意力（EdgeNeXt 的 TCA 形态）成立；标准多头自注意力的 softmax 沿序列维，需要同一头在**所有 token**上的分数，像素级顺序不能直接套用，需要改为"按头驻留 + 在线 softmax"的另一类缓冲策略（见第 12 节）。
3. **逐点卷积假设**：若两层逐点卷积之间有 $3\times3$ DW 卷积（EdgeNeXt 编码器含 depthwise 卷积），融合块的 $T$ 分块需要 halo 列，PW1 需为 halo 列多算一列（重算）或从别处读取（重读）；论文 Fig. 4 的描述是"两个堆叠的逐点卷积夹一个激活"，未讨论此情形。
4. **阵列维度整除性**：16×16 阵列要求 $C$、$K$ 是 16 的倍数才能满载；EdgeNeXt 中若有 24 之类的通道数，会损失 8/16 的列利用率【推演】。
5. **多分支结构**：含 Q/K/V 分支的注意力块无法按"像素顺序"融合，中间张量仍需物化，融合收益只覆盖卷积式倒瓶颈。
6. **评估方法**：全部数字为估算或仿真；DRAM 代价取常数 100 pJ/byte，未区分随机访问与突发访问。

**值得验证的反例**：取网络最深层的一个 inverted bottleneck 块，设 $H=W=7$、$C=192$、$E=4$，则 $T=7\cdot7\cdot768=37{,}632$ 字节，远小于 512 kB SRAM——未融合时 $T$ 本来就不落 DRAM，层融合在该块的 DRAM 收益为零，只剩下"避免 SRAM 往返"的小收益，而联合分块带来的控制复杂度与部分和存储开销仍然存在。**验证方法**：对每一块计算 $HWEC$ 并与 SRAM 容量比较，只对超出容量的块启用融合；对比"全融合"与"按需融合"的整网能耗与延迟，若二者在统计上无差异，则说明按需融合可以在不损失收益的前提下简化控制器指令。另一个边界是 $E=1$（无扩张）：此时 $\rho=1/(2+C/A)$ 很小，不值得融合。

## 12. 面向端侧 AI 编译器的工程迁移

### 12.1 是否适合迁移

【推演】本文的三项创新都不依赖特定的电路工艺，而是**调度决策**，非常适合迁移到小算力 NPU 的编译器与算子库：可重构阵列对应"按算子类型选择执行单元与数据流"，像素级顺序对应"行级 Tile 内保持全部通道并融合 LN 尾处理"，层融合对应"两个逐点卷积的 depth-first 融合算子"。不适合直接照搬的部分是它的硬件实现细节（加法树、行传播累加）与 8 bit 假设。

### 12.2 迁移对照表

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 可重构阵列 $C\mid(K\vee FX)$ | CNN/AIISP 中的 DW 卷积在矩阵单元上利用率低 | 按层类型选数据流；DW 走向量/行流水单元，PW/GeMM 走矩阵单元 | NPU 通常已分立方单元（矩阵）与向量单元，不需要可重构互连 | 图优化阶段按算子类型分配执行单元，统一原子接口 | 各层利用率、整网延迟 |
| 像素级时间循环 + 写回缓冲 LN | ViT 块中 LN 作为独立算子带来额外片上往返 | 行级 Tile 产出"整行全部通道"后，在同一 kernel 的尾处理中做 LN | 向量单元有固定长度寄存器，$C$ 需按向量长度分批 | LN 作为矩阵算子的 epilogue 融合；对 $C$ 非对齐做尾部掩码 | 片上读写字节、LN 算子数、精度偏差 |
| inverted bottleneck 层融合 | 中间张量超片上 Buffer 落 DDR | 两个逐点卷积 depth-first 融合，X 带 × C 块分块，部分和 32 bit | 片上 Buffer 容量与论文不同；部分和需落统一缓冲 | 融合算子：PW1+激活+PW2，C 块循环在内、X 带循环在外 | DDR 字节、kernel 数、端到端延迟 |

### 12.3 融合与调度专项分析

**直线网络扩展到多分支 DAG。**【推演】EdgeNeXt 块可抽象为：$X\to\text{PW1}\to\text{DW}\to\{\text{Q},\text{K},\text{V}\}\to\text{注意力}\to\text{PW2}\to(+X)$。注意力节点有多个输入分支且归约维跨 token，因此融合断点应选在它的两侧：前段融合 PW1+DW+激活（输出扩张张量），后段融合 PW2+残差+LN。中间的扩张张量仍需物化，但其生命周期可缩短为"注意力计算期间"。

**融合断点选择。**【推演】候选断点 = {归约维与像素级 Tile 不兼容的算子（softmax 沿 token、全局池化）、多输入汇合点、需要 halo 大于 Buffer 的算子}。本文的像素级顺序能融合 LN 的条件是"归约维 = 通道维且通道在 Tile 内完整"。

**Kernel > Stride 时的重叠行。**【推演】PW 核为 1，无重叠；若融合中含 DW $3\times3$，X 带宽 $T_X$ 列需要 $T_X+2$ 列的 $T$，有三种策略：重算（PW1 为 halo 多算 2 列，代价 $2\cdot H\cdot EC\cdot C$ MAC）、重读（从 SRAM 读相邻带已算的 $T$，需保留边界列）、混合。按第 6.3 节块的量级，重算 2 列的 MAC 仅占整块 $2/56\approx3.6\%$，通常优于把 $T$ 边界写回 SRAM 的搬运。

**Tile 高度、Buffer、Ring/Double Buffer 与流水线联动。**【推演】行级 Tile 的高度 $T_X$ 决定三件事：$T$ 块大小 $T_X\cdot W\cdot C_t$、输出部分和大小 $T_X\cdot W\cdot C\cdot4$、以及 DMA 粒度。$T_X$ 越大，C 块切换时输入带的重读次数越少，但部分和占用越大；可用 Ring Buffer 让"当前带的 PW2 消费"与"下一带的 PW1 生产"重叠，实现计算与搬运流水线。

**分支共享数据的生命周期。**【推演】残差 $X$ 在块首与块尾各用一次；depth-first 融合下，块尾需要重新读 $X$ 带（从 SRAM，代价小）或在片上保留整个块的 $X$（$HWC$ 字节）。引用计数应记录"PW1 读一次、残差读一次"，在第二次读完后才释放。

**延迟最优与 DDR 字节最优。**【推演】二者可能冲突：最小 DDR 字节要求 $C_t=EC$（输入带只读一次）且 $T_X$ 最大，而最小延迟可能要求更小的 $T_X$ 以匹配流水线深度与 Buffer 数量。可维护 Pareto 前沿：以 $(T_X,C_t)$ 为决策变量，状态记录"已完成的 C 块索引、当前带的部分和是否就绪、Buffer 占用"，约束为 Buffer 容量与对齐，目标 A 为端到端延迟、目标 B 为 DDR 字节。

### 12.4 端侧 NPU 上 ViT 块的行级 Tile 与 softmax 归属（重点）

【推演】把本文思想迁移到 NPU 上的 ViT 块时，最关键的两个问题是"行级 Tile 的边界在哪"和"softmax 归谁"：

- **行级 Tile 的边界**：本文像素级顺序的本质是"一个 Tile 内包含一个空间位置的全部通道"。在 NPU 上，自然的 Tile 是"若干行 × 全部通道"，因为 LN 的归约维是通道，全部通道必须在同一个 Tile 内；若 $C$ 大于向量寄存器容量，则 LN 需要跨寄存器分批做两遍统计，等价于把最内层 $c$ 循环再切一层。
- **softmax 的归属**：(a) 若注意力沿通道维（EdgeNeXt 形态），softmax 与 LN 一样是"单像素内"的操作，可以放进 QK^T 之后、AV 之前的同一个行级 Tile 流水里，由向量单元在写回缓冲上完成；(b) 若 softmax 沿 token 维（标准 MHSA），它跨越所有行级 Tile，不能归属任何单个行 Tile——正确做法是把"按头计算的一行分数"做在线 softmax（流式最大值/指数和），并在最后一行 Tile 结束后才产出归一化输出，或采用 FlashAttention 式的二次遍历。本文没有处理这种情形，迁移时不能假设"写回缓冲可实现 softmax"对标准 MHSA 成立。
- **K/V 驻留约束**：行级 Tile 的 Q 需要与全部 K、全部 V 相乘，K/V 必须在所有 Q 行 Tile 期间驻留片上（或按列 Tile 分块并重读）。这与本文"像素独立"的 LN 情形不同——像素级 Tile 对 LN 无跨 Tile 依赖，但对 token 级 softmax 有全局依赖。编译器应为注意力算子单独规划 K/V 的驻留与 Buffer 分配，而不是沿用卷积块的分块参数。

### 12.5 建模思路（【推演】，非论文结论）

- **固定参数**：NPU 有效算力 $P$、有效带宽 $BW$、片上 Buffer 容量 $M$、DMA 与同步成本 $c_{dma},c_{sync}$、向量长度 $L_V$。
- **决策变量**：每个算子的执行单元与数据流、融合边界、Tile 尺寸 $(T_X,C_t)$、驻留策略、Buffer 分配。
- **状态**：已完成的算子与 Tile、活跃 Tensor/行带及其存储位置、Buffer 占用、流水线进度、每个行 Tile 的 LN 统计是否已就绪。
- **约束**：依赖合法、Buffer 容量、对齐（$C_t$ 为 $L_V$ 倍数）、精度（部分和位宽）、资源互斥。
- **目标 A**：端到端延迟最小；**目标 B**：DDR 总读写最小。历史信息中必须保留"每个行带的部分和已被哪些 C 块累加过"，否则无法判断输出能否写回。
- **求解**：小规模 DAG 穷举建立 oracle；大规模用 frontier DP 或 Beam Search，并明确最优性边界；若目标是峰值带宽而非总搬运量，需另建时间相关带宽模型。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 在目标 NPU 上以未融合方式运行一个 inverted bottleneck 块（$56\times56\times48$，$E=4$）与一个含 DW 的块 | 原始编译器输出 | 正确性、延迟、DDR 读写字节、片上峰值 | 结果可重复；DDR 字节与第 6.3 节公式误差在 10% 以内（阈值由实测校准） |
| E1 | 实现 PW1+ReLU+PW2 融合算子，$T_X$、$C_t$ 可配置 | E0 的两个独立 kernel | kernel 数、DDR 字节、片上峰值、数值偏差 | $T$ 的 DDR 字节为 0；输出与未融合在量化误差内一致 |
| E2 | 加入 DW $3\times3$（halo 列）、残差加法与 LN 尾处理；再接入含 Q/K/V 分支的注意力块 | 多种合法策略（重算/重读/混合） | 调度开销、片上峰值、延迟 | halo 策略中至少一种不劣于独立执行；断点选择正确 |
| E3 | 整网（EdgeNeXt-S 类模型）端到端 | 原始编译器方案 | FPS、功耗、FPS/W、精度 | 精度下降在业务允许范围内，端到端收益达标 |

**E1 细节**【推演】：输入 Shape $1\times56\times56\times48$，权重 $48\times192$ 与 $192\times48$，INT8 激活/权重、INT32 累加；变量为 $T_X\in\{4,8,16\}$、$C_t\in\{32,64,192\}$；采样为每配置运行 100 次取中位数；预期现象是 DDR 字节从约 1.52 MB 降到约 0.32 MB；失败判据是融合后延迟反而增加（说明部分和 Buffer 挤占了流水线资源），排查路径为缩小 $T_X$ 或 $C_t$。**E3 细节**：记录每层利用率，核对整网能效与峰值能效的差距是否与第 6.4 节推导的"约一半"量级一致。

**模块、接口与优先级**【推演】：(P0) 融合算子的 Tiling 参数推导接口（输入 Shape、权重、Buffer 容量 → $(T_X,C_t)$）；(P1) 图优化 pass：识别 PW1→AC→PW2 模式并计算 $\rho$，低于阈值不融合（第 11 节反例）；(P2) LN epilogue 融合与向量寄存器分批；(P3) 多分支注意力块的断点与 K/V 驻留规划。一天内可验证的假设："融合后 $T$ 的 DDR 字节为零且数值在量化误差内一致"；需要长期投入的改造：控制器/运行时的跨算子调度与 Buffer 生命周期管理。测试用例至少包含：$C$ 非 16 倍数、$W$ 不能被 $T_X$ 整除、$E=1$、深层小块（反例）。

## 14. 论文总结与知识卡片

**一句话思想**：hybrid ViT 的边缘加速问题应当分三层调度——空间映射、层内时间循环、层间融合——逐层消除空间停顿、时间停顿与 DRAM 停顿。

**核心问题**：算子类型多样导致阵列利用率低；LN/softmax 的沿通道统计导致整图 SRAM 往返；inverted bottleneck 的中间张量超出 SRAM 导致 DRAM 流量。

**关键公式**：$Q_{\text{unfused}}-Q_{\text{fused}}=2\cdot B\cdot H\cdot W\cdot E\cdot C$，节省比例 $\rho=AE/(A+AE+EC)\le E/(E+1)$；$P_{peak}=N_{PE}\cdot f=25.6$ GMAC/s。

**核心算法**：像素级时间循环 $x\to y\to c$ + 写回缓冲在线 LN；X 带 × C 块的 depth-first 层融合（产出 $T$ 块 → 累加到 $O$ 部分和 → 丢弃）。

**收益机制**：减少 SRAM 往返（时间停顿）、减少 DDR 字节（能耗）、提高阵列利用率（延迟）。硬件代价：可重构 1.1% 面积、写回缓冲与可编程 FSM。

**局限性**：估算而非实测；8 bit；逐点卷积假设；softmax 需沿通道维。

**工程迁移价值与下一步**：把 LN 作为矩阵算子的 epilogue、把 PW1+AC+PW2 做成融合算子、按需启用融合；下一步按第 13 节 E1 验证 DDR 字节归零。

**可迁移的设计原则**【推演】：
1. **先改顺序再改算术**：当非线性层的开销来自数据到达顺序而非计算量时，调整循环顺序可以零精度代价地消除开销；适用于归约维可被 Tile 完整包含的算子。
2. **中间张量不落片外**：两个相邻算子的归约维若不跨空间邻域，就能以"即产即消"的方式融合；不适用于有空间邻域（需 halo）或跨 Tile 归约（token 级 softmax）的算子。
3. **按层类型选数据流**：没有归约维的算子（DW）需要与有归约维的算子不同的映射；代价是控制复杂度，收益取决于该类算子在全网的延迟占比。
4. **先消除最大的停顿来源**：空间停顿、时间停顿、DRAM 停顿的量级依次评估；本文的顺序（空间→时间→DRAM）对应 Fig. 3→Fig. 3→Fig. 5 的评估顺序。
5. **估算值要带口径引用**：峰值能效、整网 FPS/W、估算能耗比例是三个不同口径，引用时必须注明。

## 15. 学习效果测试

**概念选择题**

1. 本文的可重构阵列在两种空间映射之间切换，选择依据是什么？A. 输入特征图分辨率 B. 算子是否存在通道归约维 C. 权重量化位宽 D. DRAM 带宽
2. 像素级时间循环顺序相比通道优先顺序，最直接的改变是：A. 减少了乘加次数 B. 改变了输出到达写回缓冲的顺序 C. 减少了权重读取 D. 提高了时钟频率
3. 关于本文层融合的适用条件，下列哪项是正确的？A. 两层之间可以插入任意大小的卷积核 B. 第二层对扩张通道的归约可以在分块间累加 C. 中间张量必须小于 PE 本地存储 D. 必须使用 32 bit 激活

**公式推导题**

4. 一个 inverted bottleneck 块 $H=W=28$、$C=96$、$E=4$、8 bit 激活，写出未融合与融合的 DRAM 字节数，并计算节省比例 $\rho$；与第 6.3 节的块相比，$\rho$ 为何变化？
5. 已知阵列 16×16、100 MHz、峰值能效 1.39 TOPS/W，推导峰值功耗；若整网功耗为 18.4 mW，估算整网平均算力利用率（按 1 MAC = 2 ops），并说明该估算的假设。

**算法手推题**

6. 对 $X=2$ 列、$Y=2$ 行、$C=3$ 的特征图，分别列出像素级顺序与通道优先顺序下前 4 步的输出到达情况，并指出每种顺序下计算 LayerNorm 所需的最小缓冲大小。
7. 用第 7.5 节的权重，把输入改为第 1 行 $(2,2),(1,3),(0,1),(4,0)$、第 2 行 $(1,1),(0,0),(2,2),(3,3)$，手推 $T_X=4$、$C_t=2$ 时的融合执行序列与最终输出。

**工程设计题**

8. 在你的 NPU 上，片上 Buffer 为 64 kB，向量长度 256 字节，目标块为 $H=W=28$、$C=96$、$E=4$、INT8 激活、INT32 部分和。请给出 $(T_X,C_t)$ 的一组可行取值并说明是否需要 Ring Buffer。
9. 设计一个图优化 pass：输入计算图与 Buffer 容量，输出哪些 PW1→AC→PW2 对应融合。写出判定条件（含第 11 节的反例）与需要的信息。

**反例分析题**

10. 某网络的最后一个 inverted bottleneck 块位于 $7\times7$ 分辨率，另有一个块的扩张比为 1。请判断本文层融合对这两个块是否仍然有效，并给出验证方案。

## 16. 后续阅读建议

**前置论文**：
- Sandler 等，MobileNetV2: Inverted Residuals and Linear Bottlenecks（[arXiv:1801.04381](https://arxiv.org/abs/1801.04381)）——理解 inverted bottleneck 的来源与"中间张量最大"的原因；重点读 3.2 节与图 3。
- Horowitz，"1.1 Computing's energy problem (and what we can do about it)"，ISSCC 2014——本文 DRAM/SRAM 能量差异的出处【原文引用 12】；重点看存储访问能量表。
- Mei 等，ZigZag: A Memory-Centric Rapid DNN Accelerator Design Space Exploration Framework（[arXiv:2007.11360](https://arxiv.org/abs/2007.11360)）——本文所有映射与分块评估的工具；重点读代价模型与时间循环枚举。

**直接相关论文**：
- Maaz 等，EdgeNeXt（[arXiv:2206.10589](https://arxiv.org/abs/2206.10589)）——目标网络；重点读 SDTA 编码器与通道维注意力，这决定了本文 softmax 支持的适用范围。
- Mehta 与 Rastegari，MobileViT（[arXiv:2110.02178](https://arxiv.org/abs/2110.02178)）与 Separable Self-attention（[arXiv:2206.02680](https://arxiv.org/abs/2206.02680)）——hybrid ViT 的另外两种形态，可用来检验本文方法对"softmax 沿 token 维"的网络是否仍成立。
- Alwani、Chen、Ferdman、Milder，Fused-Layer CNN Accelerators，IEEE MICRO 2016——层融合思想的早期系统化工作（无 arXiv 链接，按题名检索）；重点读融合时的分块与重计算权衡。

**后续改进方向**【推演】：把层融合扩展到含 DW 与多分支注意力的块；对标准 MHSA 设计跨 Tile 的在线 softmax 缓冲；在硅后测量中验证 100 pJ/byte 的假设；把 $(T_X,C_t)$ 的选择做成编译器 pass 并维护延迟/DDR 字节的 Pareto 前沿。

**推荐阅读顺序**：Horowitz → MobileNetV2 → ZigZag → EdgeNeXt → 本文 → Fused-Layer CNN Accelerators。理由：先建立"能量在哪里花"与"中间张量为何大"的直觉，再理解评估工具与目标网络，最后对照本文与早期层融合工作的异同。

## 17. 参考资料

1. Dumoulin, Houshmand, Jain, Verhelst. Enabling Efficient Hardware Acceleration of Hybrid Vision Transformer (ViT) Networks at the Edge. arXiv:2507.14651v1, 2025. https://arxiv.org/abs/2507.14651
2. 官方代码（撰写时 404）：https://github.com/KULeuven-MICAS/hyvit-accelerator
3. Maaz et al. EdgeNeXt. arXiv:2206.10589. https://arxiv.org/abs/2206.10589
4. Sandler et al. MobileNetV2. arXiv:1801.04381. https://arxiv.org/abs/1801.04381
5. Mei et al. ZigZag. arXiv:2007.11360. https://arxiv.org/abs/2007.11360
6. Mehta, Rastegari. MobileViT. arXiv:2110.02178. https://arxiv.org/abs/2110.02178
7. Mehta, Rastegari. Separable Self-attention for Mobile Vision Transformers. arXiv:2206.02680. https://arxiv.org/abs/2206.02680
8. Horowitz. 1.1 Computing's energy problem. ISSCC 2014.（本文引用 12）
9. Alwani et al. Fused-Layer CNN Accelerators. IEEE MICRO 2016.（按题名检索）

<!-- 事实核对记录
1. 1.39 TOPS/W @ 25.6 GMACs/s、100 MHz、1.48 mm²、1.1%、13.16 FPS、18.4 mW、731.1 FPS/W：原文 §V-D 与 Table I 一致。25.6 = 256×100 MHz 已核算；51.2 GOPS/1.39 = 36.8 mW 为本文推导。
2. 18% 为可重构数据流相对固定 OX|C 的整网延迟节省（§II，ZigZag 估算）；37.6% 为加入层融合后的系统能耗下降（Fig. 5 图注，DRAM 100 pJ/byte 估算）；52% 与 63.6% 来自 §IV 与 Fig. 5 图注。
3. 731.1 FPS/W 与 13.16 FPS / 18.4 mW（=715）存在约 2% 出入，论文未说明。
4. 式 (1) 按原文照录（求和形式，上标 C）；LayerNorm 展开为本文推导。
5. Fig. 3/5/7/8 为位图，仅引用图注文字；未引用图内任何数值。
6. 论文未给出 EdgeNeXt-S 的参数量/计算量；本文未引用。Table I 脚注给出目标网络 Top-1 78.8%，EdgeNeXt 原文摘要为 79.4%（5.6M 参数模型），二者差异论文未说明。
7. 第 4.3、6.3、7.5 节的块尺寸与数值均为本文自造的示例，已标【推演】。
8. 官方仓库链接返回 404，§8 未给出任何源码路径；Python 代码为教学实现。
9. 前置论文 arXiv 编号已通过 arXiv API 核实：1801.04381、2110.02178、2206.02680、2206.10589、2007.11360。
10. 发表会议：正文未标注，未编造。
-->
