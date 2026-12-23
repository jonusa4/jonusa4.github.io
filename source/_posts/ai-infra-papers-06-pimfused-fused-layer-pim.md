---
title: AI Infra 论文精读（06）：PIMfused——把 Fused-Layer 数据流搬进近存 DRAM-PIM
date: 2026-12-23 11:30:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, Fused-Layer, 算子融合, PIM, CNN, 端侧]
math: true
mermaid: true
---

> 论文：PIMfused: Near-Bank DRAM-PIM with Fused-layer Dataflow for CNN Data Transfer Optimization（Simei Yang, Xinyu Shi, Lu Zhao, Yunyu Ling, Quanjun Wang, Francky Catthoor；arXiv 2025-11，预印本，HTML 与 PDF 版均未标注作者单位与会议）· [arXiv:2511.07985](https://arxiv.org/abs/2511.07985) · 代码：论文未给出链接（评测框架基于开源 Ramulator2 与 Accelergy 扩展）· 本文约 12000 字，阅读约 50 分钟。覆盖范围：arXiv 全文 v1（HTML 版；论文无显式公式；图 5–7 的具体数据点未被 HTML 渲染，本文只核对正文给出的数字）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | PIMfused: Near-Bank DRAM-PIM with Fused-layer Dataflow for CNN Data Transfer Optimization |
| 作者与机构 | Simei Yang、Xinyu Shi、Lu Zhao、Yunyu Ling、Quanjun Wang、Francky Catthoor【原文 作者栏】；作者单位在 arXiv 版中未标注，本文未核对 |
| 发表时间、会议或期刊 | arXiv 2511.07985v1 [cs.AR]，2025 年 11 月 11 日；版式为 IEEE 会议模板，但论文未写明会议 |
| 原文与官方代码链接 | [arXiv:2511.07985](https://arxiv.org/abs/2511.07985)；无官方代码仓库；评测框架在 Ramulator2 与 Accelergy 上扩展【原文 §V-A1】 |
| 研究领域 | 近存（near-bank / near-memory）DRAM-PIM 架构；CNN 数据流；跨 bank 数据传输优化 |
| 研究对象及硬件平台 | 16-bank GDDR6 通道上的 DRAM-PIM（基于 GDDR6-AiM），两类配置：16 个 1-bank PIMcore 或 4 个 4-bank PIMcore，加 1 个通道级 GBcore；基准 ResNet18【原文 §III-A、§V-A】 |
| 阅读难度与前置知识 | 中等。需要：DRAM bank/通道结构、PIM 基本概念、CNN 各层张量形状、fused-layer 数据流的 halo 与重算 |
| 复现条件 | 需扩展 Ramulator2 加入自定义 PIM 命令、用 Accelergy 与 22 nm 后综合数据建模 PIMcore/GBcore；论文未给出代码与命令 trace 生成器，完全复现成本较高【原文 §V-A1】 |

**一句话总结**：在近 bank 的 DRAM-PIM 上，逐层（layer-by-layer）数据流因为"下一层需要上一层所有输出通道、而通道被切分到不同 bank"而被迫做大量跨 bank 传输；PIMfused 改用 fused-layer 数据流——按空间维切 tile，让每个 PIMcore 在一个 tile 上算完所有通道并复用中间结果——从而在融合内核内部消除跨 bank 依赖，并在浅层用融合、深层退回逐层的混合策略下跑完整个 ResNet18。【原文 §I、§IV】

**原来有什么问题？** 近存 PIM 的 CNN 加速普遍采用逐层数据流，中间特征图要在层间重组并跨 bank 搬运，而 bank 之间不能直接交换数据，必须经主机或通道级全局缓冲（GBUF）中转，GBUF 又只能一次读一个 bank。【原文 §I、§II】

**作者发现了什么？** 跨 bank 传输的根源不是硬件而是数据流：若按空间维而非输出通道切分工作，每个 PIMcore 就能独立完成一个子内核，中间数据留在本地 bank 或本地缓冲（LBUF）里；代价是一些数据复制与冗余计算，但相比跨 bank 传输的节省是值得的。【原文 §I，Fig. 1】

**提出了什么？** PIMfused 架构（在 GDDR6-AiM 上增加残差加法、池化、每核 LBUF 与自定义命令）、混合数据流（浅层融合、深层逐层）与 PPA 剖析框架。【原文 §III、§IV、§V】

**效果如何？** 4-bank PIMcore 配置在 GBUF 32 KB、LBUF 256 B 下，相对 GDDR6-AiM-like 基线把存储周期降到 30.6%、能耗降到 83.4%、面积降到 76.5%；前 8 层融合成 4 个 tile 时，数据复制 +18.2%、冗余计算 +17.3%，性能提升 91.2%。【原文 摘要、§I、§V-D】

**有哪些限制？** 只评估了 ResNet18；性能指标是存储系统周期而非端到端延迟；面积收益主要来自 PIMcore 数量从 16 减到 4 而非数据流本身；深层仍需逐层执行；没有与 host 中转或专用传输核（McDRAMv2）方案做直接量化对比。【原文 §V；其余为本文 §10、§11 分析】

**全文阅读地图**：§I 动机（逐层数据流造成跨 bank 传输）→ §II 相关工作（UPMEM、FIM、McDRAMv2、AiM、PIMFlow 都是逐层）→ §III-A 架构（PIMcore + GBcore + LBUF + GBUF）→ §III-B 命令 → §IV 数据流（融合 vs 逐行的映射方式、边界重组）→ §V 实验（GBUF、LBUF、两者同时变化，三条 takeaway）。

**阅读建议**：先看 Fig. 1 的两张图，把"按通道切"与"按空间切"的差别弄清楚，再读 §IV 的两段定义（逐层与融合各一句话）；§V 的三组实验对应三个变量（GBUF、LBUF、两者），读的时候始终问自己"这一组实验改变了哪一个复用对象"。论文没有公式，本文 §6 的关系式是理解实验趋势的最短路径，建议先看 §6.4 的表再回到 Fig. 5–7。

## 3. 背景知识与技术演进

### 3.1 技术演进五问

**1. 最原始的方案是什么？为什么当时采用它？** 【原文 §II】最早的商用近存 PIM（UPMEM）在每个 DDR4 bank 旁放一个通用 RISC 核，跨 bank 传输交给主机处理器；三星 FIM 让一个 PIMcore 服务两个相邻 HBM bank，内含 SIMD ALU 与本地寄存器。它们最初面向 GEMV、GEMM 等规则 kernel，工作被平均分到各 PIMcore，自然采用"按输出通道切分"的逐层方式。

**2. 传统方案的计算流程、数据流和复杂度是什么？** 【原文 §I、Fig. 1(a)】逐层数据流：每层依次执行；每个 PIMcore 负责一部分输出通道 $c_{out}$，权重按 $c_{out}$ 段分布到各 bank，输入激活经 GBUF 广播给所有 PIMcore。由于卷积规则，第 $k{+}1$ 层的每个输出需要第 $k$ 层的全部输出通道，而这些通道分散在不同 bank，于是整个中间特征图必须被读出、重组、再分发。【推导】若中间特征图有 $H_k W_k C_k$ 个元素、$B$ 个 bank，则每层边界至少要搬运 $H_k W_k C_k$ 个元素穿过共享总线，并且 GBUF 一次只能服务一个 bank，串行化程度为 $B$。对 $L$ 层网络，总跨 bank 搬运量随 $\sum_k H_k W_k C_k$ 增长，与网络深度和浅层特征图大小成正比——这正是 CNN 浅层（特征图最大）在近存 PIM 上最吃亏、也是 PIMfused 在前 8 层收益最大的原因。

**3. 规模扩大或硬件变化时出现什么瓶颈？** 【原文 §I】CNN 层数深、通道多，层边界的重组次数随深度线性增长；近存 PIM 的片上缓冲很小（AiM 每通道 2 KB GBUF，FIM 只有有限寄存器文件），中间数据放不下，只能写回 bank 再读出，跨 bank 传输成为主要开销。

**4. 之前的改进方案解决了什么、遗留了什么？** 【原文 §II】McDRAMv2 用一个专用"特殊核"处理跨 bank 传输与缩放/偏置/非线性/量化，灵活但控制复杂、面积大，且所有核间数据都要经过它，容易成为瓶颈；AiM 系列（Newton、GDDR6-AiM）用通道级 GBUF 做广播与跨 bank 传输，硬件简单，但 GBUF 一次只能顺序读一个 bank；PIMFlow 增加到 4 个 GBUF 改善复用。它们全都保持逐层数据流，跨 bank 传输的根源没有改变。

**5. 本文处于技术演进的哪个位置？** 【原文 §II 末】作者自称是第一个在近 bank DRAM-PIM 上用 fused-layer 数据流优化跨 bank 传输的工作；fused-layer 数据流本身来自脉动阵列加速器领域（Alwani et al. 的 fused-layer CNN 与 LoopTree 的设计空间探索）【原文 引用 7】。

### 3.2 前置概念

**近存 DRAM-PIM 与 bank 级并行。** 【原文 §I】DRAM 由多个 bank 组成，每个 bank 可以独立读写；近存 PIM 在 bank 旁放置计算单元（PIMcore），数据不必离开 DRAM 芯片即可参与计算，访问能量约为常规 DRAM 访问的一部分（论文假设近 bank 访问消耗 40% 的 DRAM 访问能量，因为绕过了 I/O）【原文 §V-A1】。bank 级并行指多个 bank 同时服务不同请求。

**跨 bank 传输。** 【原文 §I】bank（或 PIMcore）之间不能直接交换数据；数据必须从源 bank 读出，经共享内部总线，由主机或通道级 GBUF 路由，再写入目标 bank。

**通道级全局缓冲（GBUF）与本地缓冲（LBUF）。** 【原文 §III-A】GBUF 是通道级的共享缓冲，用于向所有 PIMcore 广播数据并支持跨 bank 传输；LBUF 是本文为每个 PIMcore 新增的本地缓冲，用于本地复用。【原文 §I、§II】GDDR6-AiM 每通道只有 2 KB GBUF，FIM 的 PIMcore 只有有限的寄存器文件——DRAM die 的面积约束让近存 PIM 的片上缓冲天然很小，这也是论文要专门研究缓冲尺寸的原因。GBUF 的访问规则是"一次只读一个 bank、串行进行"，论文认为这避免了冲突但限制了并行【原文 §II】。

**Layer-by-layer 与 fused-layer 数据流。** 【原文 §IV】逐层：按 $c_{out}$ 切分，LBUF 复用权重，GBUF 复用并广播激活；融合：按空间维 $(o_x,o_y)$ 切分，LBUF 复用激活，GBUF 复用并广播权重。两者的"广播谁、本地复用谁"正好互换。

**Halo（重叠区）与冗余计算。** 【推导】按空间维切 tile 时，相邻 tile 的卷积感受野重叠，边界行/列要被重复计算或重复存储；tile 越小，重叠比例越大。

**最小例子【推演】**：4 个 bank、4 个 PIMcore，L0 输出 4 个通道、每个 PIMcore 算 1 个通道。L1 的任一输出像素需要 L0 的全部 4 个通道，而这 4 个通道分别在 4 个 bank 里——即使 L1 只算 1 个像素，也要从 4 个 bank 各读一次。若改为融合 L0 与 L1 并按空间切成 4 个 tile，每个 PIMcore 在自己的 tile 上算完 L0 的 4 个通道再算 L1，中间结果不必离开本地。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| UPMEM【原文 §II】 | 每 bank 一个 RISC 核，主机管理跨 bank 传输 | 通用可编程 | 传输走主机，延迟高 | 跨 bank 传输用 GBUF，且用数据流消除 |
| 三星 FIM / FIM-DSE【原文 §II】 | 一核服务两 bank，SIMD + 本地寄存器 | 高 bank 并行 | 寄存器有限，整网仍需主机重组 | 加 LBUF 与融合数据流 |
| McDRAMv2【原文 §II】 | 7 个计算核 + 1 个传输专用核 | 传输灵活 | 控制复杂、面积大、专用核可能成瓶颈 | 不用专用核，靠数据流消除依赖 |
| AiM（Newton、GDDR6-AiM）【原文 §II】 | PIMcore 含 MAC/BN/ReLU，GBUF 广播 | 硬件简单 | GBUF 顺序读 bank；逐层数据流 | 保留 GBUF，改数据流 |
| PIMFlow【原文 §II】 | 4 个 GBUF + 编译器/运行时 | 复用更好 | 仍是逐层 | 单 GBUF 下靠融合省传输 |
| PIMfused【原文 §III、§IV】 | 空间切 tile、全通道融合、浅层融合深层逐层 | 内核内零跨 bank 依赖 | 复制与重算；深层退回逐层 | — |

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：跨 bank 传输不是硬件缺陷，而是"按通道切分"这一映射选择的后果；把切分维度换成空间维，依赖就留在本地。</div>

## 4. 问题定义与瓶颈分析

### 4.1 输入、输出、目标、约束与假设

【原文 §III、§IV】输入：CNN 计算图（以 ResNet18 为例）、近存 DRAM-PIM 的硬件配置（PIMcore 数量与共享方式、GBUF/LBUF 容量）。输出：每一层的映射方式（按通道切分还是按空间切分）、融合内核的划分与 tile 划分、数据在 bank/LBUF/GBUF 之间的搬运命令序列。目标：在保持 bank 级并行的前提下减少跨 bank 数据传输，改善 PPA（存储周期、能量、面积）。约束：bank 间不能直接传输；GBUF 一次只能顺序访问一个 bank；LBUF 与 GBUF 容量有限；LBUF 与 GBUF 之间的传输必须经过 bank。假设：INT8 量化的 CNN（评测按字节计）；PIMcore 支持 MAC、BN、ReLU，本文扩展支持残差加法与池化。

### 4.2 根因与表面现象

【推导】表面现象是"近存 PIM 跑 CNN 时 GBUF 很忙、周期数高"。根因是一条依赖链：
1. **映射选择**：逐层数据流按 $c_{out}$ 切分，把一层的输出通道分散到多个 bank。
2. **卷积语义**：下一层的每个输出需要上一层全部输出通道。
3. **硬件限制**：bank 之间没有直连，只能经 GBUF 中转；GBUF 顺序访问。
三者叠加，使每层边界都要把整张中间特征图串行地拉过 GBUF。只改硬件（加 GBUF、加专用核）是在治第 3 条；本文改第 1 条。

### 4.3 优化目标、硬约束与评价指标的区分

【原文 §V + 推导】论文把"减少跨 bank 传输"当作手段，把 PPA 当作评价：性能用 Ramulator2 的存储系统周期数，能量用 Accelergy 的组件级求和，面积用 SRAM（CACTI 22 nm）加 PIMcore/GBcore 的后综合数据。三者不是一回事：减少 GBUF 传输会同时降低周期与能量，但增大 GBUF 会降低周期却提高能量与面积；减少 PIMcore 数量会降低面积与能量却可能提高周期（Fused4 在全网上的表现）。硬约束是 GBUF/LBUF 容量与"一次只读一个 bank"的访问规则，它们不参与优化，只在配置中给定。读者不应把"周期降到 30.6%"理解为"延迟降到 30.6%"，也不应把"面积 76.5%"归因于数据流（见 §10）。

### 4.4 最小定量例子

【推演】用 ResNet18 的第一层（7×7 卷积，3→64，步长 2）说明。逐层方式下 16 个 PIMcore 各算 4 个通道，输出 112×112×64 个元素分散在 16 个 bank；下一层（经池化后 56×56×64）的每个输出都要读全部 64 个通道，于是 56×56×64 = 200,704 个元素必须先按 bank 顺序读进 GBUF，再广播给 16 个 PIMcore。若改成融合第一层与下一层并按空间切成 16 个 tile，每个 PIMcore 在自己的 tile 上算完两层，内核内部跨 bank 传输为 0，只需把两层权重（46,272 个元素）经 GBUF 广播一次。细节见 §6.4。

## 5. 核心洞察与创新点

### 5.1 创新一：用 fused-layer 数据流打破 bank 间依赖

**观察到什么？** 【原文 §I，Fig. 1】跨 bank 传输由数据流诱导：逐层方式把通道分散到 bank，而卷积又要汇总所有通道。【推导，按 Fig. 1(a) 复述】设 4 个 bank、4 个 PIMcore，L0 与 L1 是相邻两层卷积，每个 PIMcore 负责 1/4 的输出通道。L0 执行时，PIMcore0 把自己那 1/4 通道的输出写进 bank0，PIMcore3 写进 bank3。L1 执行时，PIMcore0 要算它那 1/4 通道的 L1 输出，但每个输出像素需要 L0 的全部通道，于是它必须从 bank1、bank2、bank3 取数——论文在图中用高亮标出 PIMcore0 与 PIMcore3 的这类传输。由于 bank 之间没有直连，这些数据要先经 PIM_BK2GBUF 读到通道级 GBUF，再广播或经 PIM_GBUF2BK 写到目标 bank；而 GBUF 一次只能读一个 bank，四个 bank 的读取只能排队。

**为什么可以利用？** 【推导】卷积在空间维上是局部的：一个输出 tile 只依赖于输入的一个局部区域。只要把工作按空间维切分，一个 tile 所需的全部数据（输入区域 + 全部权重）都能被一个 PIMcore 独立获取，中间结果留在本地。

**改变了哪一步？** 把映射的切分维度从 $c_{out}$ 换成 $(o_x,o_y)$，并把"每层一个 kernel"改为"多层一个融合 kernel"；相应地，GBUF 的广播对象从激活换成权重，LBUF 的复用对象从权重换成激活。【原文 §IV】

**收益与代价？** 收益是内核内零跨 bank 传输、bank 级并行得以保留【原文 §I】；代价是 tile 重叠区的数据复制与冗余计算——论文给出的例子是前 8 层融成 4 个 tile 时复制 +18.2%、冗余计算 +17.3%，换来性能 +91.2%【原文 §I，详见 §V-D】。

**去掉会怎样？** 退回 AiM-like 基线：在 ResNet18 前 8 层上，Fused16 的存储周期可降到基线的 3.8%，而 AiM-like 加同样 LBUF 只能到 30.2%【原文 §V-C】。

### 5.2 创新二：面向端到端 CNN 的混合数据流

【原文 §IV】浅层空间维大、通道少，适合空间切分（tile 数量足够分配给所有 PIMcore，且权重总量小，GBUF 能装下）；深层空间维小、通道多，空间 tile 数不足以喂饱 PIMcore 且权重巨大，于是退回逐层。ResNet18_Full 上：Fused16 把前 8 层作为第一个融合内核、接下来 7 层作为第二个，其余按逐层；Fused4 则是 8 + 7 + 7 三个融合内核【原文 §V-A3】。融合内核的边界仍需 GBUF 重组中间数据，因为边界层的输入可能跨越多个 bank【原文 §IV】。

**为什么"广播对象互换"是关键【推导】**：逐层方式把权重按通道分段存到各 bank，每个 PIMcore 只需要自己那一段权重，所以权重天然本地复用；但激活必须人手一份，只能靠 GBUF 广播。融合方式把输入激活按空间段存到各 bank，每个 PIMcore 只需要自己 tile 的激活，激活天然本地复用；但每个 PIMcore 要算全部通道，需要全部权重，权重只能靠 GBUF 广播。于是同一个 GBUF，在逐层方式下装激活块（2 KB 够用），在融合方式下要装权重块（越大越好）——两种数据流对缓冲容量的要求截然不同，这是论文三组实验的逻辑起点。

### 5.3 创新三：架构与命令的配套

【原文 §III】PIMcore 在 MAC/BN/ReLU 之外增加残差加法与池化，使其能执行完整的 BasicBlock；通道级 GBcore 承担池化、残差加法等归约任务；每个 PIMcore 新增 LBUF。自定义命令（表 I）区分"所有 bank 与 LBUF 并发传输"（PIM_BK2LBUF / PIM_LBUF2BK）与"单 bank 与 GBUF 顺序传输"（PIM_BK2GBUF / PIM_GBUF2BK）；一条 PIMcore_CMP 命令并发激活所有 PIMcore。

### 5.4 新旧方案对照与数据流图

| 维度 | 逐层数据流（AiM-like） | 融合数据流（PIMfused 浅层） |
|---|---|---|
| 切分维度 | 输出通道 $c_{out}$ | 空间 $(o_x,o_y)$ |
| 分布到 bank 的数据 | 权重 | 输入激活 |
| GBUF 广播 | 激活 | 权重 |
| LBUF 复用 | 权重 | 激活 |
| 层间中间数据 | 写回 bank → GBUF 重组 → 广播 | 留在本地 bank / LBUF |
| 跨 bank 传输 | 每个层边界一张完整特征图 | 仅融合内核边界 |
| 额外开销 | 无 | halo 复制与重算 |

```text
逐层（Fig. 1a）                              融合（Fig. 1b）
bank0..15 各存 L0 的 4 个 cout               bank0..15 各存输入的一个空间 tile
L0: PIMcore_i 算 cout 段 i，输出写本 bank     L0: PIMcore_i 在 tile_i 上算全部 64 个 cout
L1: 需要 64 个 cout → 从 16 个 bank 读到 GBUF   L1: PIMcore_i 读本地 L0 输出，算 tile_i
    → 广播给 16 个 PIMcore（跨 bank 传输）        （内核内无跨 bank 传输）
```

```mermaid
flowchart LR
  A[浅层: 空间维大 / 通道少] --> B[融合内核<br/>按 ox, oy 切 tile]
  B --> C[GBUF 广播权重<br/>LBUF 复用激活]
  C --> D[PIMcore 在本地 tile 上<br/>算完所有通道]
  D --> E[融合内核边界<br/>GBUF 重组中间数据]
  E --> F{还有可整齐切分的浅层?}
  F -- 是 --> B
  F -- 否 --> G[深层: 逐层数据流<br/>按 cout 切分, GBUF 广播激活]
```

**图 A（§5.4，补）：同一个 GBUF 在两种数据流下搬运的东西**——上面一张图是混合数据流的选择逻辑，这张时序图对照 L0→L1 边界上"谁把什么交给谁"：逐层靠 GBUF 重组并广播激活（跨 bank），融合只靠 GBUF 广播权重、激活留在本地 bank / LBUF。

```mermaid
sequenceDiagram
  participant BK as bank0..15（bank_i 存 PIMcore_i 负责的 4 个 c_out 通道）
  participant G as 通道级 GBUF（一次只读一个 bank）
  participant P as PIMcore0..15
  Note over BK,P: 逐层数据流（AiM-like）：L0 → L1 边界
  BK->>G: PIM_BK2GBUF（池化读，16 个 bank 串行）
  G->>G: GBcore 池化
  G->>BK: PIM_GBUF2BK（写回）
  BK->>G: 为 L1 再读一次
  G-->>P: 广播激活块（每个 PIMcore 需要全部 64 个通道）
  Note over BK,P: 融合数据流（PIMfused）：L0 + 池化 + L1 为一个内核
  BK->>G: PIM_BK2GBUF（权重块，每块不超过 GBUF 容量）
  G-->>P: 广播权重块给所有 PIMcore
  BK->>P: PIM_BK2LBUF（本地 tile 的输入激活）
  P->>BK: PIM_LBUF2BK（中间 tile 写回本地 bank，不跨 bank）
  P->>P: L0 → 池化 → L1 在本地 tile 内闭合
```

## 6. 数学建模与公式推导

**说明**：论文没有给出任何显式公式，其"模型"是由 Ramulator2 命令 trace 驱动的周期计数与 Accelergy 的能量/面积估算。为满足"建立关系式并手算"的要求，本节按论文描述的数据流（§IV）与命令语义（§III-B）建立一组**传输量与缓冲容量的关系式**，全部标注为【推演】，并用 ResNet18 前两层手算。

### 6.1 符号表

| 符号 | 含义 | 单位 | 取值/范围 | 决策变量？ |
|---|---|---|---|---|
| $B$ | 每 bank 组的 bank 数 / PIMcore 数 | 个 | 16（1-bank）或 4（4-bank） | 是（硬件配置） |
| $H_k,W_k,C_k$ | 第 $k$ 层输出特征图的高、宽、通道 | 元素 | ResNet18 conv1 后 112,112,64 | 否 |
| $t$ | 融合内核末层输出的 tile 边长 | 像素 | Fused16: 14；Fused4: 28（56/4, 56/2） | 是 |
| $T$ | tile 数 $=(W_N/t)\times(H_N/t)$ | 个 | 16 或 4 | 派生 |
| $r_k$ | 第 $k$ 层为 tile 需要产出的行数（含 halo） | 行 | 见 §6.2 | 派生 |
| $\mathcal{W}_k$ | 第 $k$ 层权重元素数 | 元素 | conv1: 9,408；首个 3×3: 36,864 | 否 |
| $V_{\mathrm{LB}}$ | 逐层数据流下一个层边界的跨 bank 传输量 | 元素 | — | 派生 |
| $V_{\mathrm{fused}}$ | 融合内核内跨 bank 传输量 | 元素 | 理想为 0 | 派生 |
| $\rho_k$ | 第 $k$ 层的冗余计算比 | — | — | 派生 |
| $S_{\mathrm{GBUF}},S_{\mathrm{LBUF}}$ | GBUF、LBUF 容量 | B | G{m}K_L{n} 记法 | 是 |
| $s_k$ | 第 $k$ 层时间/垂直步长 | — | conv1: 2；3×3: 1 | 否 |
| $k_k$ | 第 $k$ 层垂直核尺寸 | — | 7 或 3 | 否 |

### 6.2 关系式一：逐层数据流的跨 bank 传输量

【推演】第 $k$ 层与第 $k{+}1$ 层之间，若第 $k$ 层输出按 $c_{out}$ 分布在 $B$ 个 bank、第 $k{+}1$ 层的每个 PIMcore 需要全部 $C_k$ 个通道，则层边界经 GBUF 的传输量：

$$V_{\mathrm{LB}}(k)=\underbrace{H_kW_kC_k}_{\text{bank}\to\text{GBUF 读取}}+\underbrace{H_kW_kC_k}_{\text{GBUF 写回（池化等归约）}}+\underbrace{H_kW_kC_k}_{\text{GBUF 为第 }k+1\text{ 层再读}}$$

$$\text{广播量}=B\cdot H_kW_kC_k\quad(\text{GBUF}\to\text{各 PIMcore})$$

由于 GBUF 一次只服务一个 bank，若每次 GBUF 传输 $S_{\mathrm{GBUF}}$ 字节，则一个层边界上 GBUF 被串行占用的次数为

$$N_{\mathrm{GBUF}}(k)=\frac{3\,H_kW_kC_k}{S_{\mathrm{GBUF}}}$$

【推演】以 §6.4 的 L0→L1 边界与 2 KB GBUF 为例：$1{,}204{,}224/2{,}048\approx 588$ 次串行 GBUF 传输；而融合数据流只对权重做 $\lceil 46{,}272/2{,}048\rceil=23$ 次传输。

**七步说明**：(1) 解决"逐层方式到底搬多少"的量化问题；(2) 出发点是论文 §IV 对 Fig. 3(b) 的描述：PIMcore 把输出写回本地 bank，GBUF 经 PIM_BK2GBUF 取回供 GBcore 池化，溢出部分经 PIM_GBUF2BK 写回，然后为下一层再读并广播；(3) 三项各对应一次完整的 $H_kW_kC_k$ 读取/写入；(4) 广播量乘 $B$ 是因为每个 PIMcore 都需要全部通道；(5) GBUF 一次只服务一个 bank，所以这 $B$ 次读取在时间上是串行的；(6) 成立条件：中间特征图不能全部驻留 GBUF（论文的 2 KB GBUF 远小于特征图）；(7) 它与 tile 大小无关——逐层方式没有 tile 概念，这正是它的病根。

### 6.3 关系式二：融合数据流的 tile 依赖、冗余与缓冲需求

【推演】对一个由 $N$ 层卷积（垂直步长 $s_k$、核高 $k_k$）构成的融合内核，末层输出 tile 高 $t$，反向推导各层需要产出的行数：

$$r_N=t,\qquad r_{k}=(r_{k+1}-1)\,s_{k+1}+k_{k+1}-1+1=(r_{k+1}-1)s_{k+1}+k_{k+1}$$

$$\rho_k=\frac{T\cdot r_k^2\cdot C_k}{H_kW_kC_k}-1\quad\text{（}T=(H_N/t)(W_N/t)\text{；当各层空间尺寸相同即步长为 1 时，}\rho_k=\frac{r_k^2}{t^2}-1\text{）}$$

内核内跨 bank 传输与缓冲需求：

$$V_{\mathrm{fused}}=0\ \text{（内部）},\qquad V_{\mathrm{boundary}}=H_NW_NC_N\ \text{（每个融合内核边界一次）}$$

$$S_{\mathrm{GBUF}}\ \ge\ \sum_{k}\mathcal{W}_k\ \Rightarrow\ \text{权重一次广播；否则权重分块经 GBUF，每块读自 bank 的次数}=\Big\lceil \tfrac{\sum_k\mathcal{W}_k}{S_{\mathrm{GBUF}}}\Big\rceil$$

$$S_{\mathrm{LBUF}}\ \ge\ r_k^2C_k\ \Rightarrow\ \text{第 }k\text{ 层的 tile 中间结果留在 LBUF；否则写回本地 bank 再读回（核内传输，非跨 bank）}$$

**七步说明**：(1) 解决"融合到底省了多少、代价是多少、要多大缓冲"；(2) 出发点是卷积的局部性：输出行 $o$ 依赖输入行 $s\cdot o$ 到 $s\cdot o+k-1$；(3) 反向推导公式的依据是行索引区间取并集；(4) 冗余比是"tile 带 halo 的面积之和 / 原面积 − 1"，tile 越小 halo 占比越大，与 $1/t$ 同阶；(5) 融合后中间数据在本地 bank 或 LBUF 中流动，不经过 GBUF，所以核内 $V=0$；但边界层输入可能跨 bank，需要 GBUF 重组一次【原文 §IV】；(6) GBUF 的角色从"广播激活"变为"广播权重"，所以需要容纳权重总量才有最好的复用——这正是论文 Takeaway 1 的来源；(7) LBUF 的作用是把 tile 的中间结果留在片上，容量不足时退化为本地 bank 的写-读，仍不跨 bank——这是 Takeaway 2 的来源。成立条件：权重与激活为 INT8、按字节计；tile 为正方形且整除；不考虑池化的额外 halo（手算中单独处理）。

### 6.4 手算：ResNet18 前两层

**张量【推演，按 ResNet18 标准结构】**：L0 = conv1，7×7、3→64、步长 2、输入 224×224×3（150,528 个元素），输出 112×112×64（802,816）；随后 3×3、步长 2 的最大池化 → 56×56×64（200,704）；L1 = 第一个 BasicBlock 的首个 3×3 卷积，64→64，输出 56×56×64（200,704）。权重：$\mathcal{W}_0=64\cdot3\cdot49=9{,}408$，$\mathcal{W}_1=64\cdot64\cdot9=36{,}864$，合计 46,272。

**逐层数据流（16 个 1-bank PIMcore，各算 4 个通道）**：按 §6.2，L0→L1 边界的 GBUF 传输量 $=802{,}816\ (\text{池化读})+200{,}704\ (\text{池化写回})+200{,}704\ (\text{L1 读})=1{,}204{,}224$ 个元素，并且对 bank 的访问按 16 次 $50{,}176$ 元素串行进行；广播给 16 个 PIMcore 的激活量 $=16\times200{,}704=3{,}211{,}264$。GBUF 只需装下当前广播块，2 KB 足够——这与论文"AiM-like 在 2 KB 下已足够复用激活、增大 GBUF 收益甚微"的观察一致【原文 §V-B】。

**融合数据流（L0 + 池化 + L1 为一个内核）**：

| 项目 | Fused16：$t=14$，$T=16$ | Fused4：$t=28$，$T=4$ |
|---|---|---|
| L1 输入（池化后）行数 $r_1$ | 16 | 30 |
| 所需 L0 输出行数（池化行 $p$ 用 L0 行 $2p..2p{+}2$） | 33 | 61 |
| 所需输入行数（L0 行 $o$ 用输入行 $2o..2o{+}6$） | 71 | 127 |
| 输入复制比 $T\cdot r_{in}^2\cdot 3/150{,}528-1$ | +60.7% | +28.6% |
| L0 冗余计算比 $T\cdot r_0^2\cdot 64/802{,}816-1$ | +38.9% | +18.7% |
| L1 冗余计算比 $T\cdot r_1^2\cdot 64/200{,}704-1$ | +30.6% | +14.8% |
| 核内跨 bank 传输 | 0 | 0 |
| GBUF 权重广播 | 46,272 一次 | 46,272 一次 |
| 中间 tile（池化后）大小 | 16×16×64 = 16 KB | 30×30×64 = 57.6 KB |
| 中间 tile（池化前 L0 输出）大小 | 33×33×64 ≈ 68 KB | 61×61×64 ≈ 232 KB |

【推演】解读：(1) 核内 GBUF 传输量从 1.20 M 降到 46 K（权重一次），减少约 26 倍——与论文 ResNet18_First8Layers 上 Fused16 存储周期降到 3.8% 的量级相符（8 层累积的节省更大）。(2) tile 越小冗余越大：Fused16 的冗余计算约三成，Fused4 约一到两成；论文报告 8 层 4 tile 时 +17.3%，与本表 Fused4 一列同量级。(3) 中间 tile 远大于 64–512 B 的 LBUF，所以实际系统里中间数据"spill 到本地 bank"（论文原话），LBUF 的作用是复用输入激活与权重，而不是装下整个中间 tile；只有论文提到的 G64K_L100K 这种 100 KB 级 LBUF 才能装下全部中间数据，但能量与面积急剧上升【原文 §V-D】。(4) 两层权重 46 KB 超过 2 KB GBUF，权重必须分 23 块（$\lceil 46{,}272/2048\rceil$）经 GBUF 流过；增大 GBUF 到 32 KB 可一次装下大部分权重，这是 Takeaway 1"PIMfused 需要更大的 GBUF（8 KB、16 KB）"的直接原因【原文 §V-B】。

<div class="f06-figb" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:13px;line-height:1.5;">
<style>
.f06-figb .f06-cap{font-weight:bold;margin-bottom:6px;}
.f06-figb .f06-legend{display:flex;flex-wrap:wrap;gap:4px 14px;margin:4px 0 10px;font-size:12px;}
.f06-figb .f06-legend span{display:inline-flex;align-items:center;gap:5px;}
.f06-figb .f06-sw{display:inline-block;width:14px;height:14px;border:1px solid #9e9e9e;border-radius:2px;}
.f06-figb .f06-scroll{overflow-x:auto;}
.f06-figb .f06-panels{display:inline-flex;gap:28px;align-items:flex-start;}
.f06-figb .f06-panel{width:548px;}
.f06-figb .f06-ptitle{font-size:12px;font-weight:bold;margin-bottom:6px;}
.f06-figb .f06-grid16{display:grid;grid-template-columns:repeat(4,132px);gap:4px;}
.f06-figb .f06-bk{border:1px solid #9e9e9e;border-radius:4px;background:#fff3e0;padding:3px 6px;font-size:11px;line-height:1.35;min-height:46px;}
.f06-figb .f06-bk b{font-size:12px;}
.f06-figb .f06-bk.f06-focus{background:#e3f2fd;border:2px solid #1565c0;}
.f06-figb .f06-arrow{text-align:center;font-size:12px;font-weight:bold;margin:4px 0;}
.f06-figb .f06-red{color:#c62828;}
.f06-figb .f06-green{color:#2e7d32;}
.f06-figb .f06-gbuf{border:1px solid #9e9e9e;border-radius:4px;background:#ffe0b2;padding:5px 8px;font-size:11px;text-align:center;}
.f06-figb .f06-grid4{display:grid;grid-template-columns:repeat(2,268px);gap:6px;}
.f06-figb .f06-core{border:1px solid #9e9e9e;border-radius:4px;background:#e8f5e9;padding:4px 6px;font-size:11px;line-height:1.35;}
.f06-figb .f06-core b{font-size:12px;}
.f06-figb .f06-bks{display:grid;grid-template-columns:repeat(4,1fr);gap:3px;margin-top:3px;}
.f06-figb .f06-bks i{display:block;border:1px solid #9e9e9e;border-radius:3px;background:#fff3e0;font-style:normal;text-align:center;font-size:10px;padding:2px 0;}
.f06-figb .f06-note{font-size:11px;color:#444;margin-top:3px;}
.f06-figb .f06-dep{margin-top:10px;font-size:12px;padding:6px 8px;border:1px dashed #ef9a9a;border-radius:4px;background:#fff;}
.f06-figb .f06-take{margin-top:10px;font-size:12px;color:#333;}
</style>
<div class="f06-cap">图 B（§6.4）：near-bank PIM 的两种配置——1-bank × 16 PIMcore 逐层执行时 L0→L1 的跨 bank 依赖，vs 4-bank × 4 PIMcore 融合执行时的本地闭合</div>
<div class="f06-legend"><span><i class="f06-sw" style="background:#fff3e0"></i>bank（存数据）</span><span><i class="f06-sw" style="background:#e8f5e9"></i>PIMcore + 本地 bank 组</span><span><i class="f06-sw" style="background:#ffe0b2"></i>通道级 GBUF（一次只服务一个 bank）</span><span><i class="f06-sw" style="background:#e3f2fd"></i>发起读取的 PIMcore</span></div>
<div class="f06-scroll"><div class="f06-panels">
<div class="f06-panel"><div class="f06-ptitle">1-bank 配置：16 个 bank × 16 个 PIMcore，逐层执行 L0 → L1</div>
<div class="f06-grid16">
<div class="f06-bk f06-focus"><b>bank0 · PIMcore0</b><br/>存 L0 输出的 4 个 c_out 通道<br/>算 L1 需要全部 64 个通道</div>
<div class="f06-bk"><b>bank1 · PIMcore1</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank2 · PIMcore2</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank3 · PIMcore3</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank4 · PIMcore4</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank5 · PIMcore5</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank6 · PIMcore6</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank7 · PIMcore7</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank8 · PIMcore8</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank9 · PIMcore9</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank10 · PIMcore10</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank11 · PIMcore11</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank12 · PIMcore12</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank13 · PIMcore13</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank14 · PIMcore14</b><br/>存 L0 输出的 4 个通道</div>
<div class="f06-bk"><b>bank15 · PIMcore15</b><br/>存 L0 输出的 4 个通道</div>
</div>
<div class="f06-arrow f06-red">▼ PIMcore0 需要 bank1…bank15 里的通道，但 bank 之间没有直连 → PIM_BK2GBUF ×16，GBUF 一次只读一个 bank（串行）</div>
<div class="f06-gbuf"><b>通道级 GBUF</b>（逐层方式下装激活块，2 KB 够用）：读出 → GBcore 池化 / 写回 → 为 L1 再读 → 广播</div>
<div class="f06-arrow f06-red">▲ 广播激活块给 16 个 PIMcore：16 × 200,704 = 3,211,264 个元素（跨 bank 传输）</div>
</div>
<div class="f06-panel"><div class="f06-ptitle">4-bank 配置：4 个 PIMcore × 各 4 个 bank，融合执行 L0 + 池化 + L1（Fused4，T = 4 个 tile）</div>
<div class="f06-grid4">
<div class="f06-core"><b>PIMcore0</b> · 空间 tile 0（2×2 tile 的左上）<div class="f06-bks"><i>bank</i><i>bank</i><i>bank</i><i>bank</i></div><div class="f06-note">输入激活按空间段存入；中间结果留本地，LBUF 复用激活</div></div>
<div class="f06-core"><b>PIMcore1</b> · 空间 tile 1（右上）<div class="f06-bks"><i>bank</i><i>bank</i><i>bank</i><i>bank</i></div><div class="f06-note">同上</div></div>
<div class="f06-core"><b>PIMcore2</b> · 空间 tile 2（左下）<div class="f06-bks"><i>bank</i><i>bank</i><i>bank</i><i>bank</i></div><div class="f06-note">同上</div></div>
<div class="f06-core"><b>PIMcore3</b> · 空间 tile 3（右下）<div class="f06-bks"><i>bank</i><i>bank</i><i>bank</i><i>bank</i></div><div class="f06-note">同上</div></div>
</div>
<div class="f06-arrow f06-green">核内跨 bank 传输 = 0：各 PIMcore 在自己的 tile 上独立算完全部 64 个通道（bank 级并行得以保留）</div>
<div class="f06-gbuf"><b>通道级 GBUF</b>（融合方式下装权重块，越大越好）：PIM_BK2GBUF 读权重块 → 广播</div>
<div class="f06-arrow f06-green">▲ 广播权重块给 4 个 PIMcore：两层权重 46,272 个元素，2 KB GBUF 下分 23 块</div>
</div>
</div></div>
<div class="f06-dep"><b>逐层执行时的跨 bank 依赖：</b>PIMcore0 算 L1 的任一输出像素都需要 L0 的全部 64 个通道，其中只有 4 个在 bank0，其余都在 bank1…bank15 里。<span class="f06-red">bank 之间没有直连 ⇒ 数据必须 bank → GBUF → PIMcore（或 GBUF → 目标 bank）绕行，且 16 个 bank 的读取只能排队。</span>融合后同一条依赖链在 tile 内闭合：<span class="f06-green">本地 bank → LBUF → PIMcore0</span>，GBUF 只负责送权重。</div>
<div class="f06-take">看这张图要抓住的一点：跨 bank 传输不是硬件缺陷，而是"按 c_out 切分"这一数据流诱导出来的；把切分维度换成 (o_x, o_y)，"需要全部通道"的依赖就从跨 bank 变成本地，GBUF 的角色也随之从"广播激活"变成"广播权重"。</div>
</div>

**边界条件与特殊情况【推演】**：当 $T<B$（tile 数少于 PIMcore 数）时部分 PIMcore 空闲，这正是深层退回逐层的原因；当 $t$ 不能整除 $H_N$ 时边缘 tile 更小，论文规定这些层按逐层执行【原文 §V-A3】；池化层若由 GBcore 执行则会引入一次跨 bank 往返，PIMfused 把池化下沉到 PIMcore 正是为了避免这一点【原文 §III-A】。

**从传输量到周期数的换算【推演】**：论文的周期数由 Ramulator2 按命令时序统计，本文无法复现其绝对值，但可以用传输次数做相对估计。逐层方式下，L0→L1 边界的 GBUF 串行传输约 588 次；融合方式下核内为 0、权重广播 23 次，节省约 25 倍。这个比值与论文 ResNet18_First8Layers 上 Fused16 存储周期降到 3.8%（约 26 倍）吻合——当然 8 层累积的节省与各层形状不同，数值一致只是量级上的印证，不是因果证明。

## 7. 算法执行流程

### 7.1 整体流程

【原文 §IV，Fig. 3(c)】(1) 把 CNN 图按"可整齐切分的浅层"划成若干融合内核；(2) 每个融合内核按 $(o_x,o_y)$ 切 tile，输入激活按空间段预先分布到各 bank；(3) 执行时 GBUF 广播权重、PIMcore 在本地 tile 上逐层计算并把中间数据写入 LBUF 或本地 bank；(4) 融合内核边界由 GBUF 重组中间数据；(5) 剩余深层按逐层数据流执行。

**融合内核如何划分【原文 §V-A3 + 推导】**：论文的划分依据是"该层的输出能否被 tile 边长整除"——Fused16 用 4×4 tile，所以输出空间维能被 4 整除的浅层进入融合内核，ResNet18_Full 上前 8 层为第一个、接下来 7 层为第二个；Fused4 用 2×2 tile，形成 8 + 7 + 7 三个内核；不能整除的层按逐层执行。逐元素算子（BN、ReLU）默认并入前一层，视作同一层【原文 §IV】。更深一层的判据是空间维是否足够大：56×56 可以切 16 份，7×7 切 4 份后每份只有 3×3，无法喂饱 16 个 PIMcore，所以深层自然被排除。

### 7.2 模块拆解

1. **内核划分与 tile 划分**：Fused16 用 4×4、Fused4 用 2×2；ResNet18_Full 上分别形成 2 个与 3 个融合内核【原文 §V-A3】。
2. **命令生成**：按网络、硬件配置与映射策略生成命令 trace，输入扩展后的 Ramulator2【原文 §V-A1】。
3. **PIMcore 执行**：一条 PIMcore_CMP 并发激活所有 PIMcore，标志位选择 CONV_BN / CONV_BN_RELU / POOL / ADD_RELU【原文 §III-B，表 I】。
4. **数据搬运**：PIM_BK2LBUF / PIM_LBUF2BK 并发；PIM_BK2GBUF / PIM_GBUF2BK 顺序；LBUF 与 GBUF 之间必须经 bank【原文 §III-B】。
5. **GBcore**：池化、残差加法与归约【原文 §III-A】。

### 7.3 伪代码

```text
PIMfused_Run(CNN, HW):
  kernels ← partition_shallow_layers(CNN, tile = 4x4 or 2x2)   # 可整齐切分的浅层
  for K in kernels:                                              # 融和数据流
    distribute_input_activations_by_spatial_tile(K)              # 各 bank 存一个空间 tile
    for each weight chunk w in K.weights (顺序, 每块 ≤ S_GBUF):
      PIM_BK2GBUF(w); broadcast(w)                               # GBUF 复用并广播权重
    for each layer k in K (按拓扑序):
      PIMcore_CMP(flags[k])        # 所有 PIMcore 并发: 读本地 tile 输入(LBUF 复用), 算全部 cout
      if 中间 tile 放不进 LBUF: PIM_LBUF2BK(中间数据 → 本地 bank)  # 核内传输, 不跨 bank
      else:                       留在 LBUF
    PIM_BK2GBUF / PIM_GBUF2BK     # 融合内核边界: GBUF 重组下一内核的输入
  for k in deep_layers:                                          # 逐层数据流
    distribute_weights_by_cout(k); PIM_BK2GBUF(激活块); broadcast(激活块)   # GBUF 广播激活
    PIMcore_CMP(CONV_BN_RELU); PIM_LBUF2BK(输出 → 本地 bank)
    if POOL/ADD: PIM_BK2GBUF(→ GBcore); GBcore_CMP; PIM_GBUF2BK
```

### 7.4 一个 tile 的数据流完整手推

以 §6.4 的 Fused4（$t=28$）为例，跟踪 PIMcore0 处理左上角 tile【推演，命令与规则来自原文 §III-B、§IV】：

| 步骤 | 命令 | 数据 | 位置变化 | 跨 bank？ |
|---|---|---|---|---|
| 1 | 准备 | 输入区域 127×127×3 | 主机写入 bank0（空间段 0） | 否（初始装载） |
| 2 | PIM_BK2GBUF × 23 | 两层权重 46,272 个元素，按 2 KB 分块 | 各 bank → GBUF（顺序） | 是（每块读一个 bank） |
| 3 | 广播 | 每个权重块 | GBUF → 4 个 PIMcore 并发 | 否（广播） |
| 4 | PIM_BK2LBUF | 输入 tile 的一部分到 LBUF | bank0 → LBUF0 | 否 |
| 5 | PIMcore_CMP(CONV_BN_RELU) | L0：在 127×127 输入上算 61×61×64 | PE 阵列；权重来自广播，激活来自 LBUF0/bank0 | 否 |
| 6 | PIM_LBUF2BK | L0 输出 tile 61×61×64 ≈ 232 KB | LBUF 放不下 → 写回 bank0 | 否 |
| 7 | PIMcore_CMP(POOL) | 池化 → 30×30×64 = 57.6 KB | 读 bank0；结果写回 bank0 | 否 |
| 8 | PIMcore_CMP(CONV_BN_RELU) | L1：算 28×28×64 = 50,176 | 权重来自广播，输入来自 bank0 | 否 |
| 9 | PIM_LBUF2BK | L1 输出 tile | 写回 bank0 | 否 |
| 10 | 边界 | 全部 4 个 tile 完成 | 若下一内核输入跨 bank：PIM_BK2GBUF → PIM_GBUF2BK 重组 | 是（仅此处） |

整个 tile 的计算在 PIMcore0 内闭合，唯一的顺序 GBUF 流量是第 2–3 步的权重广播；与之对照，逐层数据流中同一 tile 的 L0 输出必须先分散写回、再由 GBUF 逐 bank 读出重组后才能算 L1。【推导】对比论文 §V-C：增加 64–512 B LBUF 使 Fused16 的前 8 层周期降到 3.8%，对应第 4 步的输入激活在 64 个输出通道与 9 个卷积抽头之间被本地复用；若 LBUF 为 0，第 4 步退化为反复访问 bank0，周期上升到 Fig. 5 中无 LBUF 的水平。

<div class="f06-figc" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:13px;line-height:1.5;">
<style>
.f06-figc .f06-cap{font-weight:bold;margin-bottom:8px;}
.f06-figc .f06-legend{display:flex;flex-wrap:wrap;gap:4px 14px;margin:0 0 8px;font-size:12px;}
.f06-figc .f06-legend span{display:inline-flex;align-items:center;gap:5px;}
.f06-figc .f06-sw{display:inline-block;width:14px;height:14px;border:1px solid #9e9e9e;border-radius:2px;}
.f06-figc .f06-steps{display:flex;gap:8px;overflow-x:auto;padding-bottom:6px;}
.f06-figc .f06-step{flex:0 0 185px;background:#fff;border:1px solid #e0e0e0;border-top:3px solid #1565c0;border-radius:6px;padding:6px 8px;font-size:11px;line-height:1.45;}
.f06-figc .f06-step b{display:block;font-size:12px;color:#1565c0;margin-bottom:2px;}
.f06-figc .f06-step.f06-x{border-top-color:#ef9a9a;}
.f06-figc .f06-step.f06-x b{color:#c62828;}
.f06-figc .f06-step.f06-cmp{border-top-color:#43a047;}
.f06-figc .f06-step.f06-cmp b{color:#2e7d32;}
.f06-figc .f06-step.f06-bnd{border-top-color:#8d6e63;}
.f06-figc .f06-step.f06-bnd b{color:#4e342e;}
.f06-figc .f06-tw{overflow-x:auto;}
.f06-figc table{border-collapse:collapse;margin-top:10px;font-size:12px;min-width:640px;}
.f06-figc th,.f06-figc td{border:1px solid #e0e0e0;padding:4px 6px;text-align:center;white-space:nowrap;color:#222;}
.f06-figc th{background:#eceff1;font-weight:bold;}
.f06-figc td.f06-a{background:#ffe082;}
.f06-figc td.f06-s{background:#e3f2fd;}
.f06-figc td.f06-x{background:#ef9a9a;font-weight:bold;}
.f06-figc td.f06-n{background:#eceff1;color:#90a4ae;}
.f06-figc .f06-take{margin-top:10px;font-size:12px;color:#333;}
</style>
<div class="f06-cap">图 C（§7.4）：Fused4（t=28）下一个 tile 的 10 步命令级数据流——PIMcore0 处理左上角 tile，每步高亮活跃的 bank / buffer（数字与 §7.4 正文一致）</div>
<div class="f06-legend"><span><i class="f06-sw" style="background:#ffe082"></i>● 活跃：正在读 / 写 / 计算</span><span><i class="f06-sw" style="background:#e3f2fd"></i>○ 来源 / 去向（权重广播源、溢出去向）</span><span><i class="f06-sw" style="background:#ef9a9a"></i>✗ 跨 bank / 放不下</span><span><i class="f06-sw" style="background:#eceff1"></i>— 不参与</span></div>
<div class="f06-steps">
<div class="f06-step"><b>1 · 准备</b>输入区域 127×127×3 由主机写入 bank0（空间段 0）。初始装载，不跨 bank。</div>
<div class="f06-step f06-x"><b>2 · PIM_BK2GBUF ×23</b>两层权重 46,272 个元素，按 2 KB 分块；各 bank → GBUF，顺序执行。<b>跨 bank</b>（每块读一个 bank）。</div>
<div class="f06-step"><b>3 · 广播</b>每个权重块：GBUF → 4 个 PIMcore 并发。广播，不跨 bank。</div>
<div class="f06-step"><b>4 · PIM_BK2LBUF</b>输入 tile 的一部分：bank0 → LBUF0。并发路径，不跨 bank。</div>
<div class="f06-step f06-cmp"><b>5 · PIMcore_CMP(CONV_BN_RELU)</b>L0：在 127×127 输入上算 61×61×64；权重来自广播，激活来自 LBUF0 / bank0。</div>
<div class="f06-step"><b>6 · PIM_LBUF2BK</b>L0 输出 tile 61×61×64 ≈ 232 KB，LBUF 放不下 → 写回 bank0（核内传输）。</div>
<div class="f06-step f06-cmp"><b>7 · PIMcore_CMP(POOL)</b>池化 → 30×30×64 = 57.6 KB；读 bank0，结果写回 bank0。</div>
<div class="f06-step f06-cmp"><b>8 · PIMcore_CMP(CONV_BN_RELU)</b>L1：算 28×28×64 = 50,176；权重来自广播，输入来自 bank0。</div>
<div class="f06-step"><b>9 · PIM_LBUF2BK</b>L1 输出 tile 写回 bank0（核内传输）。</div>
<div class="f06-step f06-bnd"><b>10 · 边界</b>全部 4 个 tile 完成；若下一内核的输入跨 bank：PIM_BK2GBUF → PIM_GBUF2BK 重组。<b>跨 bank（仅此处）</b>。</div>
</div>
<div class="f06-tw"><table>
<tr><th>步</th><th>命令</th><th>bank0（本地）</th><th>GBUF</th><th>LBUF0</th><th>PIMcore0</th><th>其他 bank</th><th>跨 bank？</th></tr>
<tr><td>1</td><td>准备</td><td class="f06-a">● 写入输入 127×127×3</td><td class="f06-n">—</td><td class="f06-n">—</td><td class="f06-n">—</td><td class="f06-n">—</td><td class="f06-n">否</td></tr>
<tr><td>2</td><td>PIM_BK2GBUF ×23</td><td class="f06-a">● 读权重块</td><td class="f06-a">● 顺序接收</td><td class="f06-n">—</td><td class="f06-n">—</td><td class="f06-a">● 读权重块</td><td class="f06-x">是</td></tr>
<tr><td>3</td><td>广播</td><td class="f06-n">—</td><td class="f06-a">● 广播权重块</td><td class="f06-n">—</td><td class="f06-a">● 收权重</td><td class="f06-n">—</td><td class="f06-n">否</td></tr>
<tr><td>4</td><td>PIM_BK2LBUF</td><td class="f06-a">● 读输入 tile</td><td class="f06-n">—</td><td class="f06-a">● 写入</td><td class="f06-n">—</td><td class="f06-n">—</td><td class="f06-n">否</td></tr>
<tr><td>5</td><td>PIMcore_CMP(CONV_BN_RELU)</td><td class="f06-a">● 读激活</td><td class="f06-s">○ 权重来源</td><td class="f06-a">● 读激活</td><td class="f06-a">● L0：61×61×64</td><td class="f06-n">—</td><td class="f06-n">否</td></tr>
<tr><td>6</td><td>PIM_LBUF2BK</td><td class="f06-a">● 写回 L0 输出 ≈ 232 KB</td><td class="f06-n">—</td><td class="f06-x">✗ 放不下</td><td class="f06-n">—</td><td class="f06-n">—</td><td class="f06-n">否</td></tr>
<tr><td>7</td><td>PIMcore_CMP(POOL)</td><td class="f06-a">● 读 / 写 57.6 KB</td><td class="f06-n">—</td><td class="f06-n">—</td><td class="f06-a">● 池化</td><td class="f06-n">—</td><td class="f06-n">否</td></tr>
<tr><td>8</td><td>PIMcore_CMP(CONV_BN_RELU)</td><td class="f06-a">● 读输入</td><td class="f06-s">○ 权重来源</td><td class="f06-n">—</td><td class="f06-a">● L1：28×28×64 = 50,176</td><td class="f06-n">—</td><td class="f06-n">否</td></tr>
<tr><td>9</td><td>PIM_LBUF2BK</td><td class="f06-a">● 写回 L1 输出 tile</td><td class="f06-n">—</td><td class="f06-n">—</td><td class="f06-n">—</td><td class="f06-n">—</td><td class="f06-n">否</td></tr>
<tr><td>10</td><td>边界</td><td class="f06-n">—</td><td class="f06-a">● 重组下一内核输入</td><td class="f06-n">—</td><td class="f06-n">—</td><td class="f06-a">● 读 / 写</td><td class="f06-x">是（仅此处）</td></tr>
</table></div>
<div class="f06-take">看这张图要抓住的一点：10 步里只有第 2 步（权重块读入 GBUF）和第 10 步（内核边界重组）经过 GBUF；第 4–9 步的激活与中间数据始终在 bank0 ↔ LBUF0 ↔ PIMcore0 之间流动——这就是"核内零跨 bank 传输"，而 LBUF 的价值体现在第 4–5 步的本地激活复用。</div>
</div>

## 8. 深入工程实现

**说明**：论文没有公开代码；以下"论文中的做法"来自 §III–§V，其余为【推演】。

| 维度 | 论文中的做法 |
|---|---|
| 数据布局 | 逐层：权重按 $c_{out}$ 段分布到各 bank；融合：输入激活按空间 tile 分布到各 bank【原文 §IV】 |
| 循环结构 | 融合内核内按拓扑序逐层执行，每层在 tile 上计算全部输出通道；tile 为 4×4 或 2×2【原文 §V-A3】 |
| 内存层次 | DRAM bank → LBUF（每 PIMcore）→ PE；通道级 GBUF；LBUF 与 GBUF 之间必须经 bank【原文 §III-B】 |
| 数据搬运 | 四条搬运命令；LBUF 路径并发、GBUF 路径顺序；近 bank 访问能量按 DRAM 访问的 40% 建模【原文 §III-B、§V-A1】 |
| 数据复用 | 逐层：LBUF 复用权重、GBUF 复用激活；融合：LBUF 复用激活、GBUF 复用权重【原文 §IV】 |
| 调度 | 浅层融合内核 → 边界重组 → 深层逐层；一条命令并发激活所有 PIMcore【原文 §IV、§III-B】 |
| 并行 | bank 级并行：融合内核内各 PIMcore 独立；1-bank（16 核）与 4-bank（4 核）两种配置【原文 §III-A】 |
| 编译实现 | 按网络/硬件/映射生成命令 trace；框架基于 Ramulator2 + Accelergy；SRAM 用 CACTI 22 nm，PIMcore/GBcore 用 22 nm 后综合数据【原文 §V-A1】 |
| 正确性 | 融合是卷积局部性的直接应用，halo 重算保证数值等价；论文未报告精度验证 |

**复现要点【推演】**：(1) 在 Ramulator2 中加入表 I 的六条命令与 GBUF/LBUF 的容量、并发规则；(2) 写一个 trace 生成器，输入 ResNet18 的层表与 tile 划分，输出命令序列；(3) 用 Accelergy 为 PIMcore 的加法器/乘法器/比较器/桶形移位器建复合组件；(4) 先复现 §V-B 的"AiM-like 对 GBUF 不敏感"，再复现 Fused16 的 6.5%/57.7%。教学级的传输量估算骨架（对应 §6 的关系式）：

```python
def fused_tile_rows(t, layers):
    """layers: 自末层向上 [(stride, kernel), ...]；返回各层需产出的行数（末层在前）"""
    rows = [t]
    for s, k in layers[1:]:
        rows.append((rows[-1] - 1) * s + k)
    return rows

def transfer_bytes(shape_out, weights, B, S_gbuf, fused):
    H, W, C = shape_out
    if not fused:                                   # 逐层：池化读+写回、下一层再读，均经 GBUF
        return 3 * H * W * C, 3 * H * W * C // S_gbuf
    w = sum(weights)                                # 融合：核内 0 跨 bank，仅权重分块广播
    return w, -(-w // S_gbuf)                       # ceil 除法
```

## 9. 性能模型与收益来源

【推导】论文的性能指标是 Ramulator2 报告的**存储系统周期**，不是端到端延迟；它衡量的是"存储系统忙了多久"，隐含假设计算被访存掩盖。按指南的 $T_{compute}=F/P_{effective}$、$T_{memory}=Q/BW_{effective}$，PIMfused 改善的是 $Q$ 中经过 GBUF 的部分以及 GBUF 的串行化程度；PIMcore 的 MAC 吞吐并未改变。因此论文的"memory cycles 降到 30.6%"不能直接读作"快 3.3 倍"——冗余计算增加的 MAC 时间、GBUF 顺序访问的排队效应都只部分体现在周期数里。

**收益的因果链**【推导，结合原文】：(1) 消除核内跨 bank 传输：$V$ 从每层一张特征图降到 0，GBUF 串行访问次数随之下降；(2) 保留 bank 级并行：各 PIMcore 在自己的 tile 上独立运行，论文强调这是相对"把数据集中到 GBUF 再算"的关键优势【原文 §I】；(3) 权重复用：GBUF 装下权重后一次广播给所有 tile，增大 GBUF 对融合数据流有效而对逐层无效（Takeaway 1）【原文 §V-B】；(4) 激活复用：小 LBUF 让 tile 输入在通道与抽头之间本地复用，256 B 后饱和（Takeaway 2）【原文 §V-C】；(5) 代价是 halo 复制与重算，tile 越小越大，但论文认为"相比优化后的融合数据流的收益仍然很小"【原文 §I】。

**能量为何只降 16.6%【推演】**：论文的能量模型中近 bank 访问只按常规 DRAM 访问能量的 40% 计【原文 §V-A1】，这意味着"在 bank 内读写"本来就便宜，融合省掉的 GBUF 传输与写回只占系统能量的一部分；同时 Fused4 的 GBUF 从 2 KB 增到 32 KB、新增 4 个 256 B LBUF、PIMcore 增加了残差加法与池化单元，这些都增加静态与访问能量；冗余计算增加 17% 左右的 MAC 能量。三项相抵，能量只降到 83.4%。论文在结论中把"改进 DRAM 能量估计"列为未来工作，也说明作者意识到能量口径的粗糙。

**Fused16 与 Fused4 的取舍【推导】**：用指南的 $T_{memory}=Q/BW_{effective}$ 看，Fused16 有 16 个 PIMcore 并发访问各自的 bank，有效带宽高，但 tile 更小、冗余计算与复制更多，且 16 个核的面积大；Fused4 只有 4 个 PIMcore 共享 16 个 bank，并发度低，但 tile 大、冗余少、面积小。论文的结论是两者在能量上接近、Fused16 性能高、Fused4 面积效率高，构成 Pareto 关系【原文 §V-D】。这提示端侧设计者：核数与 tile 数应当匹配，而不是越多越好。

<svg class="f06-figd" viewBox="0 0 680 262" xmlns="http://www.w3.org/2000/svg" style="display:block;width:100%;max-width:680px;height:auto;background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;margin:16px 0;">
<text x="14" y="20" font-size="13" font-weight="bold" fill="#222">图 D（§6.4 / §9 / §10）：逐层 vs 融合的 GBUF 传输量（左，ResNet18 前两层手算）与 PIMfused 的 PPA（右，Fused4 @ G32K_L256）</text>
<text x="174" y="58" font-size="12" font-weight="bold" fill="#222" text-anchor="middle">L0→L1 边界经 GBUF 的传输量（元素）</text>
<text x="508" y="58" font-size="12" font-weight="bold" fill="#222" text-anchor="middle">相对 AiM-like G2K_L0 基线（= 100%）</text>
<rect x="30" y="75" width="70" height="100" fill="#eceff1" stroke="#9e9e9e"/><text x="65" y="70" font-size="11" fill="#222" text-anchor="middle">1,204,224</text>
<rect x="120" y="173" width="70" height="2" fill="#c8e6c9" stroke="#43a047"/><text x="155" y="168" font-size="11" font-weight="bold" fill="#2e7d32" text-anchor="middle">0</text>
<rect x="210" y="171.2" width="70" height="3.8" fill="#c8e6c9" stroke="#9e9e9e"/><text x="245" y="166" font-size="11" fill="#222" text-anchor="middle">46,272</text>
<line x1="354" y1="75" x2="662" y2="75" stroke="#ef9a9a" stroke-dasharray="4,3"/><text x="662" y="71" font-size="10" fill="#c62828" text-anchor="end">基线 = 100%</text>
<rect x="366" y="144.4" width="70" height="30.6" fill="#c8e6c9" stroke="#9e9e9e"/><text x="401" y="139" font-size="11" font-weight="bold" fill="#2e7d32" text-anchor="middle">30.6%</text>
<rect x="456" y="91.6" width="70" height="83.4" fill="#ffe082" stroke="#9e9e9e"/><text x="491" y="86" font-size="11" fill="#222" text-anchor="middle">83.4%</text>
<rect x="546" y="98.5" width="70" height="76.5" fill="#ffe082" stroke="#9e9e9e"/><text x="581" y="93" font-size="11" fill="#222" text-anchor="middle">76.5%</text>
<line x1="14" y1="175" x2="666" y2="175" stroke="#9e9e9e"/>
<text x="65" y="190" font-size="11" fill="#222" text-anchor="middle">逐层 L0→L1 边界</text><text x="65" y="204" font-size="10" fill="#555" text-anchor="middle">池化读 + 写回 + L1 再读</text>
<text x="155" y="190" font-size="11" fill="#222" text-anchor="middle">融合 · 核内</text><text x="155" y="204" font-size="10" fill="#555" text-anchor="middle">跨 bank 传输</text>
<text x="245" y="190" font-size="11" fill="#222" text-anchor="middle">融合 · 权重广播</text><text x="245" y="204" font-size="10" fill="#555" text-anchor="middle">两层权重，一次</text>
<text x="401" y="190" font-size="11" fill="#222" text-anchor="middle">存储周期</text><text x="491" y="190" font-size="11" fill="#222" text-anchor="middle">能量</text><text x="581" y="190" font-size="11" fill="#222" text-anchor="middle">面积</text>
<text x="401" y="204" font-size="10" fill="#555" text-anchor="middle">Fused4 @ G32K_L256</text>
<text x="14" y="222" font-size="10" fill="#555">2 KB GBUF 下：逐层 ≈ 588 次串行传输；融合权重广播 23 次，核内 0 次。</text>
<text x="14" y="240" font-size="11" fill="#333">看这张图要抓住的一点：融合把 GBUF 从"每个层边界重组一张完整特征图"变成"一次广播权重"，传输量降约 26 倍；</text>
<text x="14" y="256" font-size="11" fill="#333">但 PPA 的收益并不对称——周期降到 30.6%，能量与面积只降到 83.4% / 76.5%（近 bank 访问本就便宜、GBUF 变大、冗余计算）。</text>
</svg>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 动机例子（§I，引 §V-D） | 前 8 层融成 4 tile | 逐层 | 数据复制 +18.2%，冗余计算 +17.3%，性能 +91.2% | 融合收益远大于代价 | "性能"的指标未在该处说明 |
| GBUF 变化，无 LBUF（Fig. 5，§V-B） | GBUF 2–64 KB，LBUF 0；ResNet18 前 8 层 / 全网 | AiM-like G2K_L0 | AiM-like 几乎不变；Fused16 @32 KB：周期 6.5%（前 8 层）/ 57.7%（全网），面积 +55.1–72.4%；Fused4 全网不如 AiM-like 与 Fused16，面积 44.6–63.1% | 融合数据流需要更大 GBUF 复用权重（Takeaway 1） | 无 LBUF 时中间数据全走 bank |
| LBUF 变化，GBUF 固定 2 KB（Fig. 6，§V-C） | LBUF 64 B–100 KB | 同上 | 前 8 层周期：30.2% / 3.8% / 14.2%（AiM-like / Fused16 / Fused4）；全网：67.9% / 43.7% / 1.1×；256 B 后饱和；Fused4 面积 44.6–58.1% | 小 LBUF 即可高效复用激活（Takeaway 2） | Fused4 在全网并行度不足 |
| 两者同时变化（Fig. 7，§V-D） | G32K_L256 等；ResNet18 全网 | 同上 | Fused4 @G32K_L256：周期 30.6%，能量 83.4%，面积 76.5%；G64K_L256 周期更低但能量面积更高；G64K_L100K 性能与 G64K_L256 相近但能量面积剧增；Fused16 性能最高、面积更大 | 联合调节优于单调一项（Takeaway 3）；Fused4 与 Fused16 构成性能-面积 Pareto | 仅 ResNet18；周期数为存储系统口径 |

**三个头条数字的基线核对【原文 摘要、§V-D】**：30.6% / 83.4% / 76.5% 均相对"AiM-like，G2K_L0"基线——即 GDDR6-AiM 架构加一个 GBcore、16 个 1-bank 轻量 PIMcore、GBUF 2 KB、无 LBUF、逐层数据流【原文 §V-A3】；对照的 PIMfused 配置是 **Fused4（4 个 4-bank PIMcore）在 G32K_L256（GBUF 32 KB、LBUF 256 B）**。面积"降到 76.5%"意为面积是基线的 76.5%（减少 23.5%）。

**1-bank 与 4-bank 条件【原文 §V-B–D】**：Fused16（1-bank，16 核）性能最好但面积高出基线 55–72%；Fused4（4-bank，4 核）性能略低、面积只有基线的 45–63%，能量略优（tile 少 → 复制与重算少）。摘要选择报告 Fused4 的数字，因为它在三项 PPA 上同时优于基线。

**前 8 层与全网的差距【推导】**：Fused16 在前 8 层上可把周期降到 3.8%–6.5%，全网却只能到 43.7%–57.7%。差距来自两部分：深层按逐层执行，其周期与基线相同，在全网中占比随层数增加；融合内核的边界重组也引入 GBUF 传输。用加权平均估算：若前 8 层融合后周期为基线前 8 层的 4%，深层周期不变，则全网周期比 $=0.04\,w+(1-w)$，其中 $w$ 为前 8 层在基线总周期中的占比；令其等于 0.437，解得 $w\approx0.58$，即前 8 层约占 ResNet18 基线存储周期的一半多——这与浅层特征图大、传输量大的直觉一致。论文 §I 提到的"性能 +91.2%"应与前 8 层场景相关，但该处未说明指标，本文不作进一步推断。

**公平性与口径分析**【推导】：
- **面积收益的来源**：Fused4 只有 4 个 PIMcore，基线有 16 个；论文自己也指出 Fused4 的面积优势来自更少的核。因此 76.5% 的面积主要是"PIMcore 数量减 3/4 抵消了 GBUF 从 2 KB 增到 32 KB 与新增 LBUF"的结果，不能归功于数据流本身。若比较 Fused16，面积反而更高。
- **能量收益较小**（83.4%）：GBUF 增大 16 倍带来静态与访问能量，近 bank 访问又只按 40% 计，融合节省的是"本来就不算太贵"的传输；论文在结论中也把改进 DRAM 能量估计列为未来工作。
- **性能口径**：存储周期数不等同于延迟，冗余计算（+17%）的 MAC 时间未计入。
- **基线选择**：只与 AiM-like 比较，没有与 McDRAMv2 式专用传输核或主机中转方案做同框架量化；PIMFlow 的 4 GBUF 也未纳入。
- **覆盖面**：仅 ResNet18、仅推理；训练与更多网络列为未来工作。
- **精度**：融合与重算不改变数值；论文未报告精度实验。

## 11. 局限性与反例

**适用范围**【原文 + 推导】：(1) 深层通道多、空间小，空间 tile 不足以喂饱 PIMcore，论文只能退回逐层，融合的收益随深度衰减——全网周期只降到 30.6%–57.7%，而前 8 层可到 3.8%–6.5%。(2) 权重体量大的融合内核需要大 GBUF，与 DRAM die 面积约束冲突。(3) GBUF 顺序访问的瓶颈在边界重组与权重广播时仍然存在。(4) 只评估了 4×4 与 2×2 两种 tile，没有做 tile 尺寸的搜索。

**规模扩展性【推导】**：通道数更多的网络（如 ResNet50 或 ViT）在浅层就有 64–256 个通道，单个 tile 的中间结果更大（§6.4 表中 16 KB–232 KB），在 DRAM die 的缓冲预算下只能 spill 到 bank；而 bank 带宽在所有 PIMcore 同时 spill 时是否足够，论文没有讨论。另外，PIMcore 数量固定为 4 或 16，对层数更深、分支更多的网络（如 DenseNet 的多次 concat）如何划分融合内核，论文也没有给出通用规则。

**反例一【假设】：通道数极多、空间极小的网络。** 设某层输出 7×7×512，按 2×2 切 tile 只有 4 个且每个仅 3×3，16 个 PIMcore 中 12 个空闲；冗余计算比接近 $(5/3)^2-1=178\%$。预期 PIMfused 在此类层上不优于逐层。**验证方法**：在 trace 生成器中强制对 ResNet18 layer4 使用融合数据流，比较周期数与逐层版本。

**反例二【假设】：LBUF 极小时输入 tile 反复从 bank 读。** 融合数据流让 LBUF 复用激活；若 LBUF = 0，每个输出通道、每个卷积抽头都要重新访问本地 bank。虽然仍是核内访问，但 bank 带宽可能成为新瓶颈。验证：在 Fig. 5（无 LBUF）与 Fig. 6（有 LBUF）之间对比 Fused16 的周期数差，若差距大于 30% 则说明 LBUF 是融合数据流的必要条件而非锦上添花——论文的 Takeaway 2 已部分支持这一点。

**反例三【假设】：多分支网络。** ResNet 的残差分支在 ADD 处汇合，论文把 ADD_RELU 放到 PIMcore 或 GBcore；若两个分支的 tile 不在同一 bank，ADD 需要跨 bank 取数。验证：检查 ResNet18 中每个 BasicBlock 的 ADD 是否触发了 PIM_BK2GBUF/PIM_GBUF2BK，并统计其在总周期中的占比。

**实现复杂度与隐含假设【推导】**：PIMfused 要求 PIMcore 支持残差加法与池化，并且命令要能并发驱动所有 PIMcore；它假设输入激活可以按空间段预先分布到各 bank（这需要主机或编译器在运行前完成一次分布，论文未讨论这次分布的开销）；它还假设所有 PIMcore 的 tile 大小相同、同步推进，对不能整除的层只能退回逐层。这些假设在真实部署中都需要额外的编译器支持。

## 12. 面向端侧 AI 编译器的工程迁移

**适用性判断【推演】**：端侧 NPU 通常没有 DRAM-PIM，但有多核 + 共享内存（DDR/LPSS）+ 片上 SRAM 的层次，其"跨核/跨通道依赖"与 PIM 的"跨 bank 依赖"同构。PIMfused 的核心思想——**按空间维切分让每个核在本地闭合一个 tile 的多层计算，把广播对象从激活换成权重**——可以直接迁移到多核 NPU 的 tiling 与融合策略中；而它的教训（深层退回逐层、需要大缓冲装权重、边界仍要重组）也同样适用。

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 按 $(o_x,o_y)$ 切 tile 替代按 $c_{out}$ 切 | 多核 NPU 融合时中间张量跨核/跨通道传输 | 空间切分使依赖留在本地 | 端侧核间有 NoC，可直接传输，但带宽与功耗仍贵 | tiling pass 以"每核闭合一个空间 tile"为约束 | 跨核传输字节、DDR 字节 |
| GBUF 广播权重、LBUF 复用激活 | 权重多播 vs 激活多播的选择 | 切分维度决定广播对象 | 端侧权重通常在 DDR，多播经 NoC 或共享 L2 | 权重预取到共享缓冲并多播 | 多播带宽、L2 命中率 |
| 浅层融合、深层逐层 | 融合断点选择 | 以 tile 数是否喂饱核、权重是否装得下为判据 | 端侧核数与 SRAM 容量不同 | 断点规则：$T\ge$ 核数且 $\sum\mathcal{W}\le S_{\mathrm{shared}}$ | 融合子图数、PE 利用率 |
| 边界由 GBUF 重组 | 融合子图之间的 Tensor 放置 | 边界只重组一次，内部零跨核 | 端侧可让下一子图直接从上一子图的输出所在的核读取 | 内存规划时把边界张量标记为"需重分布" | 重分布字节 |
| LBUF 并发 / GBUF 顺序 | 共享资源的串行化 | 并发本地访问优于串行共享访问 | 端侧共享 L2/NoC 也可能串行化 | 代价模型区分本地/共享路径 | 共享资源占用率 |

**融合与调度专项分析【推演】**：
- **直线网络到多分支 DAG**：PIMfused 用 PIMcore 内的 ADD_RELU 与 GBcore 处理残差；端侧编译器应把分支汇合节点安排在持有两个分支 tile 的核上，或在汇合处做一次显式的跨核拷贝。
- **Kernel > Stride 的重叠行**：§6.3 的 $r_k$ 公式直接给出 tile 的 halo；论文用重算（+17%）换取零传输，端侧可选择驻留（占 SRAM）或重读（多 DMA），由代价模型决定。
- **Tile 高度、Buffer 与流水线联动**：tile 越小冗余越大但中间 tile 越小（§6.4 表），存在"中间 tile 恰好装入本地 SRAM"的临界 tile 高度；Double Buffer 要求本地 SRAM 同时容纳两个 tile 的输入，临界值减半。
- **延迟最优与 DDR 搬运量最优**：融合减少跨核/DDR 传输但增加 MAC，二者可能在某个 tile 尺寸交换次序；维护 Pareto 前沿。

**迁移建模思路（迁移建议，非论文结论）【推演】**：固定参数——核数、每核本地 SRAM 容量、共享缓冲容量与其串行访问规则、本地与共享路径的有效带宽、权重多播成本；决策变量——每层切分维度（通道或空间）、融合内核边界、tile 边长、重叠行策略（重算/驻留/重读）；状态——已完成的融合内核、各核当前持有的 tile 与中间数据位置、共享缓冲占用；约束——依赖合法性、本地 SRAM 容量、tile 整除、共享缓冲一次一源的访问规则；目标 A——端到端延迟，目标 B——跨核/DDR 传输字节数。历史信息中必须保留"每个中间 tile 当前在哪一级存储、还被哪些消费者需要"，否则边界重组与释放时机会算错。小规模子图用穷举建立 oracle；整网用逐层贪心（按 §6.3 的 $r_k$ 与 $\rho_k$ 估计）加局部搜索，并明确其非最优性。

**PIM 思想对端侧 NPU + 共享内存系统的启发【推演】**：
1. **把"数据在哪里算"放在"怎么算"之前**：PIMfused 的全部收益来自改变数据驻留位置而非计算方式；端侧编译器应把"tile 的中间数据不离开本核 SRAM"作为融合的首要约束。
2. **广播对象与切分维度绑定**：按通道切分就要广播激活，按空间切分就要广播权重；端侧应选"更小的那个作为广播对象"——浅层激活大、权重小，正适合空间切分。
3. **共享缓冲的串行化是隐形瓶颈**：GBUF 一次读一个 bank 等价于端侧共享 L2 或 NoC 的单端口争用；代价模型要区分本地与共享路径的带宽。
4. **深层要有退路**：当 tile 数不足以喂饱核或权重装不下时，融合反而有害；编译器需要逐层判断而非全局一刀切。
5. **用共享内存做多核间的"边界重组"**：PIMfused 只在融合内核边界经 GBUF 重组，端侧可把边界张量放在共享内存并由消费者直接读取，避免额外的 DDR 往返。

**一个 AIISP 的例子【推演】**：多帧降噪网络的浅层是 3×3 卷积链，输入 112×112×8（8 帧×RGB 取平均后按通道拼接），输出通道 16、32、64。若 4 个 NPU 核按通道切分，每层边界都要把 112×112×64 的中间图经共享 L2 重组；若按空间 2×2 切分，每核在 56×56 的 tile（含 halo 后第一层需算 60×60）上算完三层，中间数据留在各核 SRAM（最大的中间 tile 是第二层输出的 58×58×32 ≈ 105 KB INT8，SRAM 需 128 KB 以上），权重（三层合计 $1{,}152+4{,}608+18{,}432=24{,}192$ 个元素，约 24 KB）经共享缓冲多播一次。这正是 PIMfused 在端侧的对应物：用空间切分把依赖锁在核内，用多播把小权重复用到所有核。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：端侧多核 NPU 上 ResNet18 前 8 层的逐层执行（按通道切分） | 原始编译器 | 正确性、延迟、跨核/DDR 传输字节 | 可重复 |
| E1 | 最小机制：前两层按空间切成与核数相同的 tile，每核闭合计算 | E0 | 跨核传输字节、延迟、MAC 数 | 跨核字节显著下降，延迟不劣化 |
| E2 | 多层/分支子图：前 8 层 + 一个 BasicBlock，比较 2×2 与 4×4 tile、LBUF（本地 SRAM）大小 | E1 | 冗余计算比、峰值 SRAM、延迟 | 找到冗余与传输的平衡点 |
| E3 | 整网：ResNet18 全网采用"浅层融合、深层逐层" | 原始编译器 | 端到端延迟、DDR 字节、功耗、精度 | 精度比特一致；延迟或 DDR 字节达到业务阈值 |

**E1 细节【推演】**：输入 224×224×3 INT8；硬件为端侧多核 NPU 开发板；变量为 tile 数（等于核数）与是否融合；采样 100 次取中位数；预期跨核字节从约 1.2 M（§6.4）降到接近 0，MAC 增加 15%–40%；失败判据：延迟劣化 > 10%，排查权重多播带宽与本地 SRAM 容量。

**E2 细节【推演】**：子图为 ResNet18 前 8 层（含一个 BasicBlock 的残差 ADD）；变量为 tile 划分（2×2 / 4×4 / 7×7）与本地 SRAM 配额（64 / 128 / 256 KB）；采集冗余计算比（按 §6.3 公式预测并与实测 MAC 计数对照）、峰值 SRAM、延迟；预期 4×4 比 2×2 的跨核字节相同但冗余更高、中间 tile 更小，存在一个由 SRAM 配额决定的临界 tile；失败判据：所有 tile 划分的延迟均劣于 E0，排查残差 ADD 的跨核取数与共享缓冲争用。

**建议模块与优先级**：(P0) tiling pass 增加"空间切分、全通道闭合"模式；(P0) 代价模型区分本地/共享路径；(P1) 融合断点规则（tile 数 ≥ 核数且权重装得下）；(P2) 边界张量的共享内存放置。一天内可验证：前两层融合能否消除跨核传输；长期投入：多分支 DAG 的 tile 对齐与共享内存规划。**测试用例**：单层按空间切分的输出与参考实现逐元素一致；融合内核内跨核传输计数为零；边界重组字节数等于边界层输出大小。

## 14. 论文总结与知识卡片

- **一句话思想**：跨 bank 传输是逐层"按通道切分"的后果；按空间切 tile 让每个 PIMcore 本地闭合多层计算，核内零跨 bank 传输，深层退回逐层。
- **核心问题**：近存 DRAM-PIM 上 CNN 的层间重组与跨 bank 传输。
- **关键关系式**：$V_{\mathrm{LB}}=3\,H_kW_kC_k$（层边界经 GBUF）对 $V_{\mathrm{fused}}=0$（核内）；$r_k=(r_{k+1}-1)s_{k+1}+k_{k+1}$（tile 的 halo）；$S_{\mathrm{GBUF}}\ge\sum\mathcal{W}$、$S_{\mathrm{LBUF}}\ge r_k^2C_k$（缓冲条件）【推演】。
- **核心算法**：浅层融合内核 → GBUF 广播权重、PIMcore 本地算全部通道 → 边界重组 → 深层逐层。
- **收益机制**：消除核内跨 bank 传输、保留 bank 级并行、权重复用；代价是 halo 复制与重算。
- **局限性**：仅 ResNet18；周期数口径；面积收益来自核数减少；深层退化；无代码。
- **工程迁移价值**：空间切分闭合 tile、广播对象与切分维度绑定、共享缓冲串行化建模。
- **下一步实验**：§13 的 E1。

**卡片使用说明【推演】**：把这张卡片与第 04 篇（ACCO）对照阅读会很有收获——两者都在做 fused-layer，但目标硬件相反：ACCO 面向有片上全局缓冲的加速器，融合的目的是让中间激活留在片上、省 DRAM；PIMfused 面向没有大缓冲的近存 PIM，融合的目的是让依赖留在 bank 内、省跨 bank 传输。同一个"空间切 tile"的思想在两种硬件上分别对应"减少 DDR 字节"与"减少共享总线占用"，迁移到端侧 NPU 时两者都要同时考虑。

**可迁移设计原则**：
1. **依赖留在本地优先于传输更快**：改变切分维度消除跨单元依赖，通常优于优化传输路径；适用于卷积等局部算子，不适用于全连接/注意力等全局归约。
2. **广播较小的那个操作数**：按通道切分广播激活，按空间切分广播权重，选体积小的；不适用于权重与激活都很大的层。
3. **共享资源要按串行建模**：GBUF 一次一 bank、共享 L2 单端口，都是隐藏的串行化点。
4. **融合要有退路**：tile 数不足或权重装不下时退回逐层，逐层判断。
5. **缓冲大小由复用对象决定**：复用权重要大 GBUF，复用激活只需小 LBUF；先定复用对象再定容量。

## 15. 学习效果测试

**概念选择题**
1. 近存 PIM 上逐层数据流产生跨 bank 传输的根本原因是？A. bank 之间没有总线；B. 按输出通道切分使下一层需要所有 bank 的数据；C. GBUF 容量太小；D. PIMcore 算力不足。
2. PIMfused 融合数据流中，GBUF 与 LBUF 分别复用什么？A. 激活、权重；B. 权重、激活；C. 都复用权重；D. 都复用激活。
3. 为什么深层要退回逐层数据流？A. 深层权重太小；B. 深层空间维小、tile 数不足以分配给 PIMcore 且权重大；C. 深层没有卷积；D. 深层的 bank 更多。

**公式与数值推导题**
4. 用 §6.3 的 $r_k$ 公式计算：末层 tile 高 $t=7$，上面一层是 3×3 步长 1 卷积，再上面是 7×7 步长 2 卷积，求最上层需产出的行数与输入行数。
5. 对 §6.4 的两层，若 GBUF 为 8 KB，权重需要分几块经 GBUF 广播？若 Fused4 的 4 个 PIMcore 同时消费这些权重，总 GBUF 读量为多少？

**算法手推题**
6. 按 §7.4 的步骤，写出 Fused16（$t=14$）下 PIMcore5 处理第 2 行第 2 列 tile 时第 5–8 步的数据量。
7. 若把最大池化改由 GBcore 执行，§7.4 的命令序列会多出哪些步骤？哪些步骤会成为跨 bank 传输？

**工程设计题**
8. 为多核端侧 NPU 设计一个"空间切分闭合 tile"的融合 pass，说明如何选择 tile 数、如何在核间多播权重、如何处理 BasicBlock 的残差 ADD。
9. 给定共享 L2 单端口的端侧 SoC，建立一个区分本地 SRAM 访问与共享 L2 访问的代价模型，并说明如何用它判断某个融合子图是否应当退回逐层。

**反例分析题**
10. 某网络浅层输出 14×14×256、权重 1.2 MB，共 16 个 PIMcore。判断 PIMfused 的融合数据流是否仍有收益，并用 §6.3 的关系式给出定量依据与验证方案。

## 16. 后续阅读建议

- **前置**：Alwani et al., Fused-Layer CNN Accelerators, MICRO 2016——融合数据流与 halo 重算的来源。
- **前置**：Kwon et al., GDDR6-AiM, IEEE JSSC 2023【原文 引用 4】——本文架构的基础，重点读 GBUF 广播与 PIMcore 的 MAC/BN/ReLU。
- **直接相关**：Gilbert, Wu, Emer, Sze. LoopTree: Exploring the Fused-Layer Dataflow Accelerator Design Space. IEEE TCAS-AI 2024【原文 引用 7】——融合数据流设计空间的系统方法。
- **直接相关**：Shin et al., PIMFlow: Compiler and Runtime Support for CNN Models on Processing-in-Memory DRAM. CGO 2023【原文 引用 6】——4 个 GBUF 的 AiM 扩展，可与本文对比。
- **直接相关**：Cho et al., McDRAM v2. IEEE Access 8, 2020【原文 引用 10】——专用传输核路线。
- **工具**：Luo et al., Ramulator 2.0. IEEE CAL 2023；Wu, Emer, Sze, Accelergy. ICCAD 2019【原文 引用 11、12】。
- **阅读顺序**：Fused-Layer → GDDR6-AiM → LoopTree → PIMfused → PIMFlow/McDRAMv2。读 PIMfused 时建议把 Fig. 1 画成自己的 4-bank 草图并标出每一次 bank→GBUF→bank 的路径，再对照表 I 的命令名理解 §III-B；由于论文没有公式，读者可先用本文 §6 的关系式在自己的网络形状上估一遍传输量与冗余比，再去看 Fig. 5–7 的趋势，会更容易把"缓冲大小—复用对象—PPA"三者的因果串起来。

## 17. 参考资料

1. 原文：[arXiv:2511.07985](https://arxiv.org/abs/2511.07985)（v1，2025-11-11）。
2. Devaux. The True Processing In Memory Accelerator. Hot Chips 2019（UPMEM）。
3. Kwon et al. A 20nm 6GB Function-in-Memory DRAM. ISSCC 2021（三星 FIM）。
4. He et al. Newton: A DRAM-Maker's Accelerator-in-Memory Architecture for Machine Learning. MICRO 2020.
5. Kwon et al. A 1ynm 1.25V 8Gb 16Gb/s/pin GDDR6-Based Accelerator-in-Memory. IEEE JSSC 58(1), 2023（GDDR6-AiM）。
6. Shin et al. PIMFlow. CGO 2023.
7. Gilbert, Wu, Emer, Sze. LoopTree. IEEE TCAS-AI 2024.
8. Cho et al. McDRAM v2. IEEE Access 8, 2020.
9. Luo et al. Ramulator 2.0. IEEE CAL 23(1), 2023；Wu, Emer, Sze. Accelergy. ICCAD 2019。

<!-- 事实核对记录
- 作者、arXiv 版本：arXiv HTML 页眉与 PDF 首页，已核对；作者单位与会议：两处均未标注，未核对。
- 架构、命令表 I、数据流描述、三组实验的正文数字（6.5%/57.7%、30.2%/3.8%/14.2%、67.9%/43.7%/1.1×、30.6%/83.4%/76.5%、+18.2%/+17.3%/+91.2%）：arXiv HTML 正文，已核对。
- 图 5–7 的其余数据点：HTML 未渲染，未核对。
- 论文无显式公式；§6 的全部关系式与手算数值为本文自建（【推演】），已用脚本复算（逐层 GBUF 传输 1,204,224；Fused16 冗余 L0 +38.9%/L1 +30.6%；Fused4 +18.7%/+14.8%）。
- ResNet18 前两层的张量尺寸按标准 ImageNet 结构假定，论文未给出其"前 8 层"的具体定义。
- 代码：论文未给出链接。
-->
