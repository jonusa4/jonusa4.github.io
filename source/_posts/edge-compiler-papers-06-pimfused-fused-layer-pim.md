---
title: 端侧编译器论文精读（06）：PIMfused——把 Fused-Layer 数据流搬进近存 DRAM-PIM
date: 2026-12-23 11:30:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, edge-compiler-papers, Depth-First, Fused-Layer, 算子融合, PIM, CNN, 端侧]
math: true
---

> 论文：PIMfused: Near-Bank DRAM-PIM with Fused-layer Dataflow for CNN Data Transfer Optimization（Simei Yang et al.，arXiv 2025 年 11 月）· [arXiv:2511.07985](https://arxiv.org/abs/2511.07985) · 全文约 5000 词，阅读约 25 分钟。本文基于 arXiv 全文 v1 整理，章节号与原文对应。

## 0. 一句话总结 & 为什么读它

近存 DRAM-PIM（Near-Bank Processing-in-Memory）把轻量计算核（PIMcore）放到 DRAM bank 旁边，用"少搬数据"换能效。但在 PIM 上跑 CNN 时，业界惯用的**逐层（layer-by-layer）数据流**会让相邻两层之间产生跨 bank 依赖：第 $l$ 层的每个 PIMcore 只算一部分输出通道，而第 $l+1$ 层需要**全部**输入通道，于是中间特征图必须经共享总线或通道级全局缓冲（GBUF）在 bank 之间来回倒腾。PIMfused 的核心主张是：把脉动阵列加速器里常见的**融合层数据流（fused-layer dataflow）**搬到 near-bank PIM 上——按特征图的空间维（$ox,oy$）而不是输出通道维（$c_{out}$）切分，让每个 PIMcore 在自己那块空间区域内算完融合起来的所有层、所有通道。这样既提升了层间复用，更重要的是**打破了跨 bank 依赖**，在不牺牲 bank 级并行度的前提下消除跨 bank 传输。代价是一些数据复制与冗余计算——论文的例子是把 ResNet18 前 8 层融合成 4 个 tile，数据复制增加 18.2%、冗余计算增加 17.3%，换来 91.2% 的性能提升（§I）。

为什么值得端侧编译器开发者读：

- 它把 Depth-First / Fused-Layer 数据流的价值从"减少片外访存"扩展到了"**消除核间通信**"。在多核 NPU 上，这个价值同样成立：按空间切分让每个核独立完成一个子图，就不需要核间同步与数据重分布。
- 它给出了一个诚实的混合策略：浅层（空间分辨率大）用融合、深层（输出通道多）退回逐层。融合不是越多越好，而是取决于层的形状。
- 它系统地回答了"融合中间张量到底要多大的缓冲"：每个 PIMcore 128–256 B 的本地缓冲就够了，超大缓冲不划算（§V-C、§V-D）。对 NPU 上 UB/L1 的分配有直接参考价值。

## 1. 背景与问题

### 1.1 近存 DRAM-PIM 的基本形态

论文 §I 列举了三类工业界 near-bank PIM：UPMEM（Devaux, Hot Chips 2019）、Samsung Function-in-Memory（FIM, Kwon et al., ISSCC 2021）、SK Hynix AiM（He et al., MICRO 2020；Kwon et al., JSSC 2022）。它们的共同点是把计算单元放在 DRAM bank 旁边，缩短数据搬运距离、降低访问延迟，并利用 bank 级并行。CNN 虽然计算量大，但片上存储有限导致频繁访存，因此也是工业 PIM 原型的常见基准。

理解这篇论文的定位需要先接受一个前提：在 near-bank PIM 上跑 CNN，**瓶颈不是算力而是数据搬运**。每个 PIMcore 只有少量的 MAC 单元，但真正拖慢端到端执行的是中间特征图在 bank 之间的反复倒腾——这一点在 §II 对现有系统的回顾中被反复印证：UPMEM 把跨 bank 传输交给主机，FIM 只评估了负载均匀分布的 GEMV/CONV kernel，McDRAM v2 用一个专用核处理所有核间数据而担心它成为瓶颈。换言之，近存 PIM 把"处理器到 DRAM"的搬运缩短了，却把"bank 到 bank"的搬运暴露了出来；而后者受制于共享总线与顺序访问的 GBUF，比人们直觉中的要昂贵得多。PIMfused 正是从数据流入手，试图让这类搬运在结构上消失。

### 1.2 逐层数据流为什么会产生跨 bank 依赖

论文 §II 回顾了现有系统在 CNN 上的做法，它们的共同点是**逐层执行**：

| 系统 | PIMcore 设计 | 跨 bank 传输机制 | 问题 |
|---|---|---|---|
| UPMEM | 每个 DDR4 bank 旁一个通用 RISC 核 | 由主机处理器管理 | 全 CNN 执行需要重排中间特征图，全部经主机 |
| Samsung FIM / FIM-DSE | 一个 PIMcore 由同一伪通道内两个相邻 HBM bank 共享；SIMD 单元 + 若干本地寄存器；FIM-DSE 探索了每核 4–32 个寄存器、多种 DRAM 标准 | 由主机管理 | 只评估了 GEMV/CONV 等负载均匀分布的 kernel |
| SideDRAM | 软件定义 SIMD 数据通路，按行宽寄存器一次访问多个 bank | — | 同上 |
| McDRAM v2 | 每个 LPDDR4 通道 7 个计算 PIMcore（16×16 脉动阵列）+ 1 个专用核 | 专用核负责跨 bank 传输以及缩放、偏置、非线性、量化 / 反量化 | 控制复杂、面积开销大；所有核间数据都要经过专用核，容易成为瓶颈 |
| AiM（Newton、GDDR6-AiM） | PIMcore 内含 MAC、BN、ReLU；通道级 GBUF 用于广播和跨 bank 传输 | GBUF，一次只能顺序读一个 bank | 设计简单但并行度受限 |
| PIMFlow | 在 AiM 基础上增加到 4 个 GBUF，并提供编译器与运行时支持 | GBUF | 仍是逐层数据流 |

问题可以用论文 Figure 1(a) 的例子说清楚。假设 DRAM-PIM 有 4 个 bank 和 4 个 PIMcore，连续两个卷积层 L0、L1。逐层数据流下，每个 PIMcore 负责 L0 的一部分输出通道 $c_{out}$（这也是 GDDR6-AiM 与 PIMFlow 的做法）。但按照卷积的规则，L1 的每个输出都需要 L0 **全部**输出通道（即 L1 的全部输入通道）。于是 PIMcore 0 算出的那部分通道，必须送到 PIMcore 1、2、3；反过来亦然。而 bank（或 PIMcore）之间通常**不能直接交换数据**：数据必须先从源 bank 读出，经过共享内部总线，经由主机或通道级 GBUF 之类的中介路由，再写入目标 bank（§I）。这些传输是昂贵的。

### 1.3 论文要回答的问题

能否用融合层数据流——把多个连续层（不只是 CONV 后接逐元素操作，而是多个 CONV 层）合并成一个计算 kernel——来消除 near-bank PIM 上的跨 bank 依赖？如果可以，需要多大的缓冲、多少 PIMcore 并行度才能让收益兑现？

## 2. 核心思想

一句话：**换一个切分维度。** 逐层数据流按 $c_{out}$ 切分，使层与层之间"你中有我"；融合层数据流按特征图空间维 $ox,oy$ 切分，让每个 PIMcore 在一块空间区域内把融合的所有层、所有通道全部算完（论文 Figure 1(b)）。

```text
逐层数据流（按 c_out 切分）              融合层数据流（按 ox,oy 切分）

 PIMcore0: L0 的 c[0:64]   ──┐            PIMcore0: 区域[0:64,0:64] 的 L0 全通道
 PIMcore1: L0 的 c[64:128] ──┼── 经 GBUF ──►  PIMcore1: 区域[64:128,0:64] 的 L0 全通道
 PIMcore2: L0 的 c[128:192]─┤   重分布       PIMcore2: 区域[0:64,64:128] 的 L0 全通道
 PIMcore3: L0 的 c[192:256]─┘                PIMcore3: 区域[64:128,64:128] 的 L0 全通道
        │                                     │
        ▼                                     ▼
 每个 PIMcore 算 L1 时需要全部 c_in      每个 PIMcore 用本区域 L0 输出直接算 L1（全通道）
        => 跨 bank 传输                          => 无跨 bank 传输，但区域边缘需要 halo（复制）
```

融合层数据流在脉动阵列 CNN 加速器中已被广泛用于挖掘层间复用（论文引用的是 LoopTree，Gilbert et al., TCASAI 2024）。本文的新贡献是把它的另一个效果——**解耦 bank 间依赖**——用到 near-bank PIM 上。这个效果来自一个简单的观察：卷积是局部操作，只要每个 PIMcore 拿到自己区域加上一圈边缘（halo）的输入，就能独立算出该区域的输出，并且对融合的每一层都成立。

用具体的形状说明冗余从哪里来（以下为本文的解释性示例，非原文数据）：假设 L0 的输出特征图为 $64\times 64$，L1 使用 $3\times 3$ 卷积核，把 L0 与 L1 融合后按空间切成 4 块 $32\times 32$ 的区域。为了让 L1 在某块区域内的输出正确，负责该区域的 PIMcore 需要 L0 在该区域**向外扩一圈**（1 个像素）范围内的输出；于是在计算 L0 时，这个 PIMcore 要多算一圈宽度为 1 的像素，这就是冗余计算的来源；而为了算这一圈，它还需要多读一圈 L0 的输入，这就是数据复制的来源。融合的层数越多，每经过一层 $3\times 3$ 卷积，所需的 halo 就向外扩 1 个像素，冗余比例随融合深度上升；区域切得越小，边缘相对于面积的比例越大，冗余也越大。论文在 §V-D 观察到 Fused16（4×4 tile）的能耗略高于 Fused4（2×2 tile），正是因为前者 tile 更小、边缘占比更高。

代价有二：(1) 数据复制——相邻区域的 halo 需要重复读取；(2) 冗余计算——为了让下一层的 halo 可用，本层要多算一圈。论文给出的量化例子是：把 ResNet18 前 8 层融合成 4 个 tile，数据复制增加 18.2%、冗余计算增加 17.3%，性能提升 91.2%（§I，并指向 §V-D）。作者认为与优化的融合数据流带来的性能收益相比，这些代价很小。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：融合层数据流在 PIM 上有两个收益，论文强调的是第二个。第一个收益是层间复用（中间特征图留在本地 bank 或本地缓冲）；第二个收益是**依赖解耦**——按空间切分后，PIMcore 之间不再需要交换中间结果，跨 bank 传输被结构性消除，而不是被"优化得更快"。</div>

## 3. 方法拆解

### 3.1 PIMfused 架构（§III-A）

架构以 GDDR6-AiM（Kwon et al., JSSC 2022）为基础，论文 Figure 2 用红色标出了相对 GDDR6-AiM 新增的部分：

| 组件 | 层级 | 功能 |
|---|---|---|
| PIMcore（新增功能） | bank 级 | 原本支持 MAC、BN、ReLU；本文增加**残差加法**与**池化**，以支持更灵活的 kernel 融合。其具体功能取决于所运行的融合 kernel 的需求 |
| GBcore（新增） | 通道级 | 负责池化、残差加法以及其他数据归约任务 |
| LBUF（新增） | PIMcore 内 | 每个 PIMcore 一个本地缓冲，用于本地数据复用 |
| GBUF | 通道级 | 沿用 AiM 的通道级全局缓冲，用于向 PIMcore 广播数据以及跨 bank 传输 |

PIMcore 与 GBcore 都支持残差加法与池化，使得端到端 CNN 的执行更灵活。论文评估两种 PIMcore 配置以研究 PPA 权衡：(1) **1-bank PIMcore**——每个 bank 有专属 PIMcore；(2) **4-bank PIMcore**——一个 PIMcore 由四个 bank 共享。

### 3.2 定制的 PIM 命令（§III-B，Table I）

| 类型 | 命令 | 说明 |
|---|---|---|
| PIM 计算 | `PIMcore_CMP` | 在**所有** PIMcore 中执行融合操作。执行标志：`CONV_BN`、`CONV_BN_RELU`、`POOL`、`ADD_RELU`。例如一个融合 kernel 包含 CONV、BN、ReLU、POOL，则启用 `CONV_BN_RELU` 与 `POOL` 两个标志 |
| PIM 计算 | `GBcore_CMP` | 在 GBcore 中执行操作。执行标志：`POOL`、`ADD_RELU` |
| 数据搬运 | `PIM_BK2LBUF` / `PIM_LBUF2BK` | 所有 bank 与各自 LBUF 之间的传输；多个 PIMcore 可以**并发**访问自己的本地 bank |
| 数据搬运 | `PIM_BK2GBUF` / `PIM_GBUF2BK` | 单个 bank 与通道级 GBUF 之间的传输；沿用 AiM 的做法，**顺序**执行——一次只从一个 bank 取数写入 GBUF 再处理下一个，以简化控制、避免冲突 |

一条来自内存控制器的 `PIMcore_CMP` 会同时激活所有 PIMcore 并行执行。因此，向 LBUF 的传输因为所有 PIMcore（及其 LBUF）都有并行带宽而更快，向 GBUF 的传输因为顺序访问而较慢。PIMfused 中数据**不能**从 LBUF（或 PIMcore）直接进入 GBUF，所有 LBUF 与 GBUF 之间的交换都要经过 bank，这与 AiM 一致，以保证行为可预测、控制简单。

### 3.3 混合数据流（§IV）

PIMfused 数据流是融合层与逐层的**混合策略**。两种数据流的差别在于计算如何映射到 PIMcore，以及数据如何经 LBUF 与 GBUF 复用和广播：

| | 逐层数据流 | 融合层数据流 |
|---|---|---|
| 切分维度 | 输出通道 $c_{out}$ | 空间维 $ox,oy$ |
| bank 间如何分布 | 按 $C_{out}$ 段分布**权重** | 按空间段分布**输入激活** |
| LBUF 复用什么 | CNN 权重 | CNN 激活 |
| GBUF 复用 / 广播什么 | 激活，广播给所有 PIMcore | 权重，广播给所有 PIMcore |

选择依据是层的形状：CNN **浅层**通常空间尺寸（$ox,oy$）大、通道少，适合融合层处理；**深层**输出通道（$c_{out}$）多、空间尺寸小，融合的空间切分不再划算，于是切换回逐层处理（§IV）。这背后的权衡可以直接从两种数据流的搬运量看出来（以下为本文的定性分析）：逐层数据流下，每个 PIMcore 需要的输入激活是完整的（经 GBUF 广播），权重只是自己那一段 $C_{out}$；融合层数据流下，每个 PIMcore 需要的权重是完整的（经 GBUF 广播），激活只是自己那一段空间。于是当"权重总量"大于"激活总量"时（通道多、空间小），逐层更省；当"激活总量"大于"权重总量"时（空间大、通道少），融合更省。再加上融合带来的 halo 冗余随空间尺寸缩小而占比上升，深层退回逐层就成了自然的选择。

一个相关的细节是残差连接的处理：在 PIMfused 中，`ADD_RELU` 既可由 PIMcore 执行，也可由 GBcore 执行，因此残差块的融合方式比逐层数据流灵活得多——逐层数据流里所有非 CONV 操作都必须经过 GBcore 与 GBUF 的往返，而融合数据流允许把残差加法留在 PIMcore 内完成。不过论文没有给出 ResNet18 中哪些残差块实际走了 PIMcore 路径，这一点论文未明确说明。

论文 Figure 3 用一个 4 PIMcore + 1 GBcore 的系统对比了两种数据流在一个完整 CNN（如 ResNet18）上的执行过程。全文默认把逐元素融合操作（如 `CONV_BN_RELU`）视为单层。

**逐层数据流（Figure 3(b)）。** PIMcore 执行 CONV 层（`CONV_BN_RELU`），GBcore 处理非 CONV 层（`POOL`、`ADD_RELU`）。以第一层 L0 为例：每个 PIMcore（或其 LBUF）从 bank 载入自己那份权重（不同的 $C_{out}$），GBUF 把输入激活广播给所有 PIMcore。由于 LBUF 容量有限，PIMcore 把 L0 的输出写回本地 bank。然后 GBUF 逐个 bank 取回这些输出（`PIM_BK2GBUF`）供 GBcore 计算 L1；如果 GBUF 溢出，一部分数据再写回 bank（`PIM_GBUF2BK`）。之后系统把 L1 的输出（即 L2 的输入）广播给 PIMcore 计算 L2，中间结果又写回 bank。如此循环直到网络结束。在这个数据流中，GBUF 频繁地在 bank 与自身之间倒腾中间数据——要么为了 GBcore 的计算，要么为了向 PIMcore 广播——跨 bank 传输开销很高。

**PIMfused 数据流（Figure 3(c)）。** 对示例 CNN，L0–L4 构成第一个融合 kernel，L5–L7 构成第二个。第一个融合 kernel 中，所有 PIMcore（或 LBUF）从 bank 取 L0 的输入，各自处理不同的空间段（Figure 1(b)），GBUF 广播权重。PIMcore 把 L0 的输出写入 LBUF（容量允许时）或本地 bank。LBUF 有限时，中间数据在 LBUF 与 DRAM 之间溢出；理想大小的 LBUF 则给出性能上界，代价是额外的能耗与面积（§V-D）。L0 之后，PIMcore 从 bank 或 LBUF 取中间数据计算 L1，重复直到融合 kernel 完成。在融合 kernel 的**边界**，GBUF 为下一个融合 kernel 重组中间数据（Figure 3(c) 中的橙色方块），因为边界层的输入可能跨越多个 bank 或 PIMcore。所有融合 kernel 完成后，更深的层回到逐层数据流。与逐层执行相比，PIMfused 减少了每个融合 kernel **内部**的跨 bank 传输。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：跨 bank 传输并没有被完全消灭，而是被**集中到融合 kernel 的边界**。kernel 内部零传输，边界处由 GBUF 做一次重组。这给编译器一个明确的优化目标：让融合 kernel 尽量覆盖整张网络，并把边界放在层形状发生质变（空间尺寸骤降、通道数骤增）的地方。</div>

### 3.4 实验方法学（§V-A）

| 项目 | 设置 |
|---|---|
| 仿真框架 | 基于开源 Ramulator 2.0（Luo et al., CAL 2023）与 Accelergy（Wu, Emer, Sze, ICCAD 2019）自建的 PPA 剖析框架。Ramulator2 被扩展为在 16-bank GDDR6 通道上建模 PIMfused，加入 Table I 的定制命令 |
| trace 生成 | 根据目标 CNN、DRAM-PIM 架构（PIMcore 数、缓冲大小）与映射策略（逐层 / 融合层）生成命令 trace |
| 性能指标 | 内存系统周期数（Ramulator2 输出） |
| 能耗 / 面积 | Accelergy 逐组件估算。SRAM 缓冲用内置 CACTI 集成，22 nm；PIMcore 与 GBcore 由原语单元（加法器、乘法器、除法器、比较器、桶形移位器）组合而成，用作者内部 22 nm 综合后数据标定；DRAM-PIM 用抽象 DRAM 模型，GDDR6 访问能耗由 GDDR5 数值缩放，近 bank 访问假设为其 40%（绕过 I/O）；bank 与 GBUF 之间的内部总线用连线模型 |
| 基准 | ResNet18。两个场景：`ResNet18_First8Layers`（只跑前 8 层，衡量纯融合层数据流 vs 逐层）与 `ResNet18_Full`（端到端） |
| 基线 | GDDR6-AiM 架构 + 为公平比较端到端 CNN 支持而加入的 GBcore，构成"GDDR6-AiM-like"系统；默认缓冲配置 GBUF = 2 KB、LBUF = 0（沿用 GDDR6-AiM）。所有结果相对于该基线归一化 |

三种被评估的系统：

| 系统 | PIMcore | 数据流 |
|---|---|---|
| AiM-like | GBcore + 16 个轻量 PIMcore（1-bank），支持 MAC、BN、ReLU | 逐层；MAC 在 PIMcore，非 MAC 在 GBcore |
| Fused16 | GBcore + 16 个 PIMcore（1-bank） | ResNet18 端到端中，每个融合层沿 $ox,oy$ 分成 4×4 个 tile；前 8 层为第一个融合 kernel，接下来 7 层为第二个；不能整除 4×4 的剩余层逐层执行 |
| Fused4 | GBcore + 4 个 PIMcore（4-bank） | 每个融合层分成 2×2 段；前 8 层、接下来 7 层、再 7 层分别构成三个融合 kernel；剩余层逐层执行 |

缓冲配置记作 `GmmK_Lnn`，表示 GBUF = mm KB、LBUF = nn B。

## 4. 实验与结果

### 4.1 只增大 GBUF、无 LBUF（§V-B，Figure 5）

| 观察 | 内容 |
|---|---|
| AiM-like | GBUF 增大几乎不改善性能——2 KB 已足够复用激活 |
| Fused16 / Fused4 | 从更大的 GBUF 获益，内存周期下降，原因是**权重**复用更好。激活大多在单层内复用，权重更大且跨层共享，增大 GBUF 减少了频繁的跨 bank 传输 |
| GBUF = 32 KB 时 | Fused16 在 `ResNet18_First8Layers` 上内存周期降至基线的 6.5%，在 `ResNet18_Full` 上降至 57.7%；面积增加 55.1%–72.4%。全模型收益较小的原因是更深的融合层需要更多权重存储在 GBUF 中，且融合层收益被逐层执行部分抵消 |
| Fused4 | 在 `ResNet18_Full` 上不如 AiM-like 与 Fused16，因为 PIMcore 并行度更低；但面积只有基线的 44.6%–63.1% |

**Takeaway 1**：GBUF = 2 KB 对逐层数据流复用激活已足够，但 PIMfused 数据流需要更大的 GBUF（如 8 KB、16 KB）来支持有效的权重复用。

### 4.2 固定 GBUF = 2 KB、增大 LBUF（§V-C，Figure 6）

| 观察 | 内容 |
|---|---|
| 总体 | 更大的 LBUF 改善性能——AiM-like 用于复用权重，Fused16 / Fused4 用于复用激活；收益在 256 B 之后饱和 |
| `ResNet18_First8Layers`，LBUF 64–512 B | 内存周期降至基线的 30.2%（AiM-like）、3.8%（Fused16）、14.2%（Fused4） |
| `ResNet18_Full`，同范围 | 降幅较小：67.9%、43.7%、1.1×（Fused4 无改善），因为深层的逐层执行稀释了浅层融合的收益 |
| Fused4 | 内存周期不如 Fused16 与 AiM-like（并行度低），但面积只有基线的 44.6%–58.1% |
| 面积 | LBUF 从 64 B 增至 512 B 几乎不增加面积，因为小 SRAM（远小于 1 KB）在 CACTI 模型中由外围电路主导 |

**Takeaway 2**：每个 PIMcore 一个小 LBUF（如 128 B、256 B）就能让 PIMfused 获得高性能与高能效，途径是复用 CNN 激活。

### 4.3 同时增大 GBUF 与 LBUF（§V-D，Figure 7，`ResNet18_Full`）

| 观察 | 内容 |
|---|---|
| 总体 | 相比只增大一种缓冲，同时增大两者进一步改善性能与能效 |
| Fused16 vs Fused4 | 两者能耗相近，Fused4 略高效——tile 更少（4 vs 16）意味着更少的数据复制与冗余计算。Fused16 性能最高但面积更大；Fused4 面积效率最好，性能略低但仍优于 AiM-like。两者构成性能-面积的 Pareto 权衡 |
| **G32K_L256** | **Fused4 内存周期降至基线 30.6%，能耗降至 83.4%，面积为基线的 76.5%**——这是摘要中引用的配置，也是 Fused4 在所有 PPA 指标上全面优于基线的配置 |
| G64K_L256 | 内存周期进一步下降，但能耗与面积更高 |
| G64K_L100K（极大 LBUF，可容纳融合 kernel 全部中间数据） | 性能与 G64K_L256 相近，能耗与面积急剧上升 |

**Takeaway 3**：同时探索 LBUF 与 GBUF 的大小比只增大一种获得更好的 PPA；对近最优性能而言，极大的 LBUF 是不必要的。

### 4.4 三条 Takeaway 汇总与缓冲尺寸的直觉

把三组实验放在一起看，可以得到一张"缓冲该多大"的决策表：

| 缓冲 | 复用什么 | 对逐层数据流 | 对融合层数据流 | 建议 |
|---|---|---|---|---|
| GBUF（通道级） | 逐层：激活，广播给所有 PIMcore；融合层：权重，广播给所有 PIMcore | 2 KB 已足够 | 需要更大（8 KB、16 KB 乃至 32 KB）以容纳跨层共享的权重 | 融合数据流下优先扩大 GBUF |
| LBUF（PIMcore 内） | 逐层：权重；融合层：激活 | 无 LBUF 也能运行，加入后用于权重复用 | 64–512 B 即可，256 B 后饱和 | 128–256 B 的"小缓冲"性价比最高 |

两种缓冲的物理代价差异很大：GBUF 是通道级的大 SRAM，增大它会线性增加面积（GBUF = 32 KB 时面积增加 55.1%–72.4%）；LBUF 是每个 PIMcore 一个的小 SRAM，在 CACTI 模型中小于 1 KB 的 SRAM 由外围电路主导，从 64 B 增到 512 B 几乎不增加面积。这解释了为什么论文的最终推荐配置 G32K_L256 是"大 GBUF + 小 LBUF"的组合：用便宜的 LBUF 承担融合数据流最需要的激活复用，用 GBUF 承担权重复用。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：融合层数据流把复用对象从"权重放本地、激活走广播"翻转成"激活放本地、权重走广播"。于是缓冲需求的重心也从"PIMcore 能放多少权重"变成"GBUF 能放多少权重、LBUF 能放多少激活 tile"。Fused4 在 G32K_L256 下同时赢得三项 PPA 指标，靠的正是这一翻转加上更少的 tile 数。</div>

### 4.5 对核心数字的解读

摘要中的"内存周期 30.6% / 能耗 83.4% / 面积 76.5%"需要连同以下条件一起理解：

- 对比基线是 GDDR6-AiM-like 系统（加入 GBcore、默认 GBUF = 2 KB、LBUF = 0），不是裸的 GDDR6-AiM 芯片。
- 配置是 **Fused4（4-bank PIMcore）** 在 **G32K_L256** 下；Fused16 的性能更好但面积更大。
- 负载是端到端 ResNet18，其中只有前若干层走融合数据流，其余逐层执行。
- 结果来自 Ramulator2 + Accelergy 的仿真，22 nm 工艺假设，DRAM 能耗由 GDDR5 缩放而来，近 bank 访问能耗按 40% 假设。
- 能耗降低 83.4% 是相对于基线系统总能耗，包含了缓冲与 PIMcore 的开销，不只是 DRAM 访问。

### 4.6 实验设置的局限

- 只有一个基准网络（ResNet18）；作者在结论中也把更多基准（特别是训练负载）列为未来工作。
- 仿真器层面的评估，没有流片或 FPGA 原型验证；PIMcore 增加池化 / 残差加法后的时序影响未讨论。
- DRAM 能耗模型较粗（GDDR5 缩放、40% 假设），作者承认需要改进 DRAM 能耗估算。
- tile 划分（4×4、2×2）是手工指定的，没有探索最优的空间切分或最优的融合边界。
- 性能指标是"内存周期数"而非端到端延迟；PIMcore 的计算时间、命令调度的开销是否被完整计入，论文未明确说明。
- 16-bank 单通道的建模规模较小，多通道 / 多 rank 下的 GBUF 争用会如何影响融合数据流的收益，是未覆盖的方向。

## 5. 对端侧编译器 / Depth-First 融合的启示

1. **切分维度的选择决定是否需要核间通信。** PIMfused 的核心观察对多核 NPU 同样成立：按输出通道（N / $C_{out}$）切分，下一层需要全部通道，核之间就要交换数据；按空间维（H/W）或 batch 切分，每个核可以独立算完一个区域。在 Ascend 这类多核架构上，写 tiling 时如果融合了两层以上，优先考虑让同一个核在切分后的区域上连续完成所有融合层，把通信变成"零"而不是"快"。
2. **融合深度由层的形状决定。** 浅层空间大、通道少，融合收益高；深层通道多、空间小，退回逐层。编译器可以按"空间尺寸 / 通道数"的比值自动决定融合段边界，而不是固定地融合 N 层。PIMfused 在 ResNet18 上用的 8 + 7（+7）层分段，就是一个具体的参考。
3. **中间张量不必完全驻留。** LBUF 128–256 B 即可接近饱和，极大 LBUF 反而得不偿失。对 NPU 上的融合算子，这意味着 UB/L1 不需要为中间张量预留全部空间，允许部分 spill 到 GM；融合收益的大头来自**避免重分布**，而不是**避免所有写回**。
4. **融合边界需要一次数据重组。** 在融合 kernel 的边界，GBUF 要重组中间数据。对应到编译器：融合段之间的衔接处是同步与重排的成本集中点，应尽量把边界放在张量形状变化最大的地方（例如 stride-2 下采样之后），让重组的数据量最小。
5. **冗余计算换通信是划算的，但要量化。** 17.3% 的冗余计算换 91.2% 的性能，前提是"通信远比计算贵"。在 NPU 上，片外 DRAM 访问能耗通常是 MAC 的几十到上百倍，这个前提成立；但如果融合的两层之间数据量很小（例如 1×1 卷积之后接的小张量），复制 halo 的比例会上升，需要用代价模型逐层评估。
6. **权重与激活谁走"广播"、谁走"本地"。** 逐层数据流把权重放本地、激活广播；融合层数据流反过来。这个切换在编译器里体现为：融合段内权重要能被所有核共享读取（放在共享缓存或 GM 上用多播 DMA），而激活 tile 要能留在核内。

## 6. 局限与开放问题

- 融合带来的数据复制与冗余计算随 tile 数增加而增加（Fused16 的 tile 数是 Fused4 的 4 倍，能耗略高）。如何在给定 PIMcore 数下选最优 tile 形状，论文没有给出算法。
- 空间切分要求卷积核相对特征图较小；对于全局感受野的操作（全局池化、大核注意力）不适用，需要回退。
- 融合层数据流下 GBUF 需要更大的容量来复用权重，这与 DRAM die 的面积约束存在张力；8–16 KB 的 GBUF 在实际 PIM 上是否可接受，论文未说明。
- 只评估推理；训练时的反向传播需要跨层梯度，融合数据流的适用性未知。
- 残差连接（ResNet 的 `ADD_RELU`）由 GBcore 处理，意味着每个残差块都要经过一次 GBUF 往返；如何在融合数据流内处理跨多层的跳连是开放问题。

## 7. 面试与工作中怎么讲这篇

**Q：融合层数据流在 PIM 上到底解决了什么问题？**
A：两个问题。一是层间复用——中间特征图留在本地 bank 或 LBUF，不用写回再读出；二是更重要的依赖解耦——按空间切分后每个 PIMcore 独立算完一块区域的所有融合层，不再需要把部分通道的结果送给其他 PIMcore。第二个效应把跨 bank 传输从"每层都有"变成了"只在融合 kernel 边界有一次重组"。

**Q：代价是什么？为什么可以接受？**
A：数据复制和冗余计算。相邻区域要有 halo 才能独立计算，融合的层数越多，halo 越大。论文的数据是 ResNet18 前 8 层融合成 4 个 tile：复制 +18.2%、冗余计算 +17.3%，性能 +91.2%。在 PIM 上通信远比计算贵，所以划算；但 tile 划得越细（Fused16 的 4×4 比 Fused4 的 2×2）复制越多，这也是 Fused4 能效略高的原因。

**Q：摘要里 30.6% / 83.4% / 76.5% 是怎么来的？**
A：Fused4（4 个 4-bank PIMcore）、GBUF 32 KB、LBUF 256 B，在端到端 ResNet18 上相对 GDDR6-AiM-like 基线（加 GBcore，GBUF 2 KB，无 LBUF）的内存周期、能耗、面积。仿真平台是 Ramulator2 + Accelergy，22 nm。

**Q：为什么 LBUF 不用做大一点，把中间数据全放进去？**
A：实验表明 256 B 之后收益饱和；能容纳全部中间数据的 100 KB LBUF 性能与 256 B 几乎一样，但能耗和面积急剧上升。融合收益的大头是不做重分布，而不是零写回。

**Q：对手机 NPU 的编译有什么直接启发？**
A：融合多层时优先按空间维切分并让单核独立完成整个融合段；按层的形状决定融合边界；中间张量允许部分 spill；把融合段边界放在张量形状骤变处以减少重组数据量。

## 8. 参考资料

- 原文：[arXiv:2511.07985](https://arxiv.org/abs/2511.07985)
- GDDR6-AiM：Kwon et al., A 1ynm 1.25V 8Gb 16Gb/s/pin GDDR6-based Accelerator-in-Memory Supporting 1TFLOPS MAC Operation and Various Activation Functions, JSSC 2022
- Newton：He et al., Newton: A DRAM-Maker's Accelerator-in-Memory Architecture for Machine Learning, MICRO 2020
- Samsung FIM：Kwon et al., A 20nm 6GB Function-in-Memory DRAM Based on HBM2 with a 1.2TFLOPS Programmable Computing Unit, ISSCC 2021
- UPMEM：Devaux, The True Processing In Memory Accelerator, Hot Chips 2019
- PIMFlow：Shin et al., PIMFlow: Compiler and Runtime Support for CNN Models on Processing-in-DRAM, CGO 2023
- McDRAM v2：Cho et al., IEEE Access 2020
- LoopTree：Gilbert, Wu, Emer, Sze, Exploring the Fused-Layer Dataflow Accelerator Design Space, IEEE TCASAI 2024（论文引用的融合层数据流前作）
- Ramulator 2.0：[github.com/CMU-SAFARI/ramulator2](https://github.com/CMU-SAFARI/ramulator2)；Accelergy：[github.com/Accelergy-Project/accelergy](https://github.com/Accelergy-Project/accelergy)

<!-- 事实核对记录
1. 30.6% / 83.4% / 76.5%：摘要、§V-D（配置 Fused4，G32K_L256，ResNet18_Full）、§VI。
2. 18.2% / 17.3% / 91.2%：§I（ResNet18 前 8 层融合成 4 个 tile）。
3. 三条 Takeaway 及各节数字（6.5%、57.7%、55.1–72.4%、44.6–63.1%、30.2%、3.8%、14.2%、67.9%、43.7%、1.1×、44.6–58.1%）：§V-B、§V-C。
4. 架构组件、命令表、两种数据流的切分与复用方式：§III-A、§III-B Table I、§IV。
5. 仿真平台与工艺假设（22 nm、GDDR5 缩放、40%）：§V-A1。
6. 原文抓取页面未显示作者机构，本文未标注。
7. 原文 Figure 1–7 为图片，本文对其内容的描述基于图注与正文，未读取图中的具体数值。
8. §2 中的示意图为本文根据 Figure 1 文字描述绘制，非原文图。
-->
