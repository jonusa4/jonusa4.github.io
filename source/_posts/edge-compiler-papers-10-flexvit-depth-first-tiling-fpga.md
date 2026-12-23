---
title: 端侧编译器论文精读（10）：FlexViT——FPGA 上混合 ViT 的 Depth-First Tiling 与双模数据流
date: 2026-12-23 13:30:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, edge-compiler-papers, Depth-First, ViT, FPGA, 端侧, 算子融合]
math: true
---

> 论文：FlexViT: A Flexible FPGA-based Accelerator for Edge Vision Transformers（Hubert Dymarkowski et al., University of Glasgow，arXiv 2026 年 6 月，v1）· [arXiv:2606.31938](https://arxiv.org/abs/2606.31938) · 全文约 6300 词（英文），阅读约 35 分钟。本文基于 arXiv 全文 v1 整理，章节号与原文对应。

## 0. 一句话总结 & 为什么读它

FlexViT 是一个部署在 PYNQ-Z2（AMD Zynq-7000，Cortex-A9 + 小容量 FPGA）上的 INT8 视觉 Transformer 加速器：它把全连接层（FC）和卷积层（CONV）统一映射到**同一个 GEMM 引擎**（卷积在 CPU 上做运行时 im2col），用**双模数据流**（输入广播 / 权重广播）在每层启动前按形状选择复用方式，并用作者称为 **depth-first tiling** 的策略让每个输出分块沿归约维 $K$ **一趟累加完成**，从而不向片外写任何 32 位部分和。在五个 ViT 模型上，被卸载的 FC / CONV 层最高加速 2.74×，端到端最高 1.40×，功耗仅 2.19～2.29 W。

对端侧编译器开发者来说，这篇论文的价值不在于数字——1.40× 的端到端加速并不惊人——而在于三件事：第一，它用实测数据展示了"**单一 GEMM 引擎 + 廉价布局变换**"在资源极少的平台上比"多个专用引擎"更划算，这是一条可以直接写进算子下降（lowering）策略的原则；第二，它的 **Algorithm 1** 给出了一个极简的逐层数据流选择判据（利用率阈值 + DMA 流量估算），可以直接移植为 MatMul tiling 中的多核切分方向决策；第三，它提醒我们**"depth-first"这个词在不同论文里指的不是同一件事**——这里的 depth-first 是"归约深度一趟走完"，而不是本系列前几篇讨论的跨层行缓冲融合，§5 会专门辨析两者，并讨论在 FPGA 上对注意力算子做跨算子 depth-first 调度还缺什么。

## 1. 背景与问题

### 1.1 两类 ViT 与一个裂缝

标准 ViT（ViT-T、DeiT-T、Swin-T）把图像切成 patch 序列送进 Transformer 编码器，计算几乎全部由参数稠密的 FC 层构成。混合 ViT（MobileViT、EfficientViT）则为端侧而生：用卷积提取局部低层特征，用轻量 Transformer 块捕捉全局上下文，计算图是 CONV 与各类 FC 的异构混合。论文表 I 指出，现有 FPGA ViT 加速器各有偏科：ViTA（Nag 等，ISCAS 2023）和 Cao 等（FCCM 2025）只支持标准 ViT；Shao 等（ISCAS 2024）和 M2ViT（Liang 等，TVLSI 2025）只支持混合 ViT；没有一个既覆盖两类又开源。

作者把边缘 FPGA 上的难点归纳为三条：

- **层异构性（Layer Heterogeneity）**：FC 与 CONV 的数据复用模式、访存模式都不同，为单一模式优化的架构在另一类层上利用率很低。
- **维度多变性（Dimensional Variance）**：形状在模型之间和模型内部都剧烈变化——EfficientViT 的序列长度从早期 stem 的 12,000 个 token 跌到后期阶段的 49 个，通道宽度从 MobileViT 早期的 16 一直到 EfficientViT 的 1536。im2col 之后，CONV 层常常变成"又高又瘦"的矩阵（空间维 $N$ 很大、通道维 $M$ 很窄），固定数据流的加速器在这类形状上严重欠载。
- **资源受限（Resource Constraints）**：PYNQ-Z2 这类板子的 BRAM 与 DSP 远少于数据中心级 FPGA，而现有 ViT 加速器往往依赖大容量片上缓冲。

### 1.2 前人怎么做，痛在哪

论文 §V-C 把已有 ViT 加速器的问题概括为"在高资源平台上报告性能"：它们大多在 Xilinx ZCU102、Alveo U50 上评估，功耗 18.2～39 W；Shao 等在 ZCU102 上只用 40.6% 的 DSP，但那也超过 1000 个 DSP，接近 PYNQ-Z2 全部 DSP 容量的 5 倍。另一类问题是评估方式：ViTA 的吞吐来自综合结果的估算而不是物理执行；Cao 等省略了内存映射与驱动接口等关键实现细节，难以复现。压缩类方法（Auto-ViT-Acc 的定点与 2 的幂次量化、VAQF 的二值权重、token 剪枝 / 合并、DRViT）需要修改模型或增加专用硬件；数据流类方法则往往只针对 FC 主导的标准 ViT、Swin 的特定执行，或某一种混合架构。

### 1.3 论文要回答的问题

能否用一个**统一的、可重构的**加速器，在资源受限的边缘 FPGA 上同时高效支持标准与混合 ViT，并且用**真实部署、端到端可测**的方式证明有效？具体拆成三个子问题：FC 与 CONV 能否共享一个 GEMM 引擎？形状差异很大时如何保持 PE 利用率？在 BRAM 装不下大缓冲的前提下如何避免片外部分和往返？

## 2. 核心思想

FlexViT 的答案由三个相互咬合的机制组成：

1. **统一原语**：自定义 TFLite delegate 在运行时拦截 FC 与 CONV 算子，CONV 先在 CPU 上做 im2col 把 3D 卷积输入线性化成 2D 矩阵，于是两者都变成同一个 GEMM 原语：$\mathrm{Input}\times\mathrm{Weights}+\mathrm{Bias}$，形状记为 $(N,M,K)$——$N$ 是输入行数（通常来自空间 patch），$M$ 是输出列数（滤波器或神经元），$K$ 是归约维。
2. **双模数据流**：每层启动前，主机驱动把维度填充到 $(\tilde N,\tilde M,\tilde K)$，并在两种模式中选一种——**输入广播（Input-Broadcast, IB）**：外层沿 $\tilde N$ 以 $T_N$ 步进，一个输入分块只加载一次并广播给全部 $C$ 个核，内层沿 $\tilde M$ 以 $C\,T_M$ 步进，每个核拿不同的权重分块；**权重广播（Weight-Broadcast, WB）**：外层沿 $\tilde M$ 以 $T_M$ 步进，一个权重分块加载一次并广播，内层沿 $\tilde N$ 以 $C\,T_N$ 步进，每个核拿不同的输入分块。两种模式的算术数据通路完全相同，差别只在片上缓冲的管理与路由。
3. **单趟累加（论文称 depth-first tiling）**：每个核固定计算 $T_N\times T_M=64\times64$ 的输出分块，片上输入与权重缓冲的深度 $T_K=1024$ 足以装下一个分块的**全部**归约深度，于是完整点积在 PE 的本地寄存器里一趟累加完，**32 位部分和从不写入主存**，只有最终量化后的 8 位结果会写出去。

把 IB / WB 两种模式的分块遍历写成伪代码（按 §III-B 与 §IV-A 的描述整理）：

```text
# C 个核, 每核分块 T_N × T_M, 归约深度 T_K
if mode == Input-Broadcast:            # 输入复用: 适合 M 宽的 FC 层
    for n in range(0, Ñ, T_N):         # 外层: 输入分块只加载一次
        load input_tile[n : n+T_N] → 广播到所有核
        for m in range(0, M̃, C*T_M):  # 内层: 每核一个不同权重分块
            for c in range(C): load weight_tile[m + c*T_M] → 核 c
            all cores: accumulate over K in steps of T_K (单趟), requantize, write back
else:                                   # Weight-Broadcast: 权重复用, 适合 CONV
    for m in range(0, M̃, T_M):
        load weight_tile[m : m+T_M] → 广播到所有核
        for n in range(0, Ñ, C*T_N):
            for c in range(C): load input_tile[n + c*T_N] → 核 c
            all cores: accumulate over K in steps of T_K (单趟), requantize, write back
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：FlexViT 的"灵活"不是靠多个引擎，而是靠<b>一个 GEMM 引擎 + 两种缓冲路由</b>。IB 模式让一个输入分块被所有权重分块复用（激活复用），WB 模式让一个权重分块被所有输入分块复用（权重复用）；算术单元一行都没改。而它所谓的 depth-first tiling，指的是归约维 <code>K</code> 一趟走完、不落部分和——与跨层的行缓冲融合不是一回事，§5.1 会专门辨析。</div>

## 3. 方法拆解

### 3.1 SECDA-TFLite 与运行时 im2col（§II-C、§III-A）

SECDA-TFLite（Haris 等，JPDC 2023）建立在 SECDA 方法论之上，利用 TensorFlow Lite 的 delegate 机制把模型的一部分或全部交给专用硬件执行。这个选择对论文很关键：它让作者能用**真实的模型图与运行时算子形状**做性能剖析，而不是在理想化形状上估算——表 II 的层占比就是在 Zynq-7000 CPU 上用 SECDA-TFLite 的 benchmarking 工具跑出来的。

| 类型 | 模型 | FC 占比 | CONV 占比 | Other 占比 |
|---|---|---|---|---|
| 标准 | ViT-T | 45.14% | 1.22% | 53.64% |
| 标准 | DeiT-T | 45.14% | 1.23% | 53.63% |
| 标准 | Swin-T | 50.45% | 0.33% | 49.22% |
| 混合 | MobileViT-S | 16.20% | 29.93% | 53.87% |
| 混合 | EfficientViT-b1 | 0.54% | 40.29% | 59.17% |

两个观察决定了后续设计：标准 ViT 的 CONV 几乎可以忽略，混合 ViT 的 CONV 占到 30%～40%；而**两类模型的 "Other" 都超过 49%**——Softmax、LayerNorm、内存重排等算子在 CPU 上执行。作者刻意不把它们卸载到 FPGA：这些非线性算子需要专用函数单元，会消耗边缘 FPGA 上宝贵的逻辑与 DSP；只有当某个非线性算子在所有 ViT 变体中都是一致的主要瓶颈时，才值得为它做架构取舍。这个决定把工作负载严格切开：CPU 负责不规则的、访存受限的激活与控制流，FPGA 全部资源用于 FC 与 CONV 的并行计算。代价在 §4 会看到——Amdahl 定律让端到端加速被 "Other" 封顶。

### 3.2 统一 INT8 GEMM 引擎（§III-C、§IV-C）

引擎实例化为 $C=3$ 个并行核，每个核是一个向量处理单元，沿 $K$ 维执行分块点积，采用**输出驻留**数据流：中间部分和固定在 PE 内，输入与权重流过，不存在部分和到片上存储的流量。累加器放在本地寄存器而不是 BRAM，以减少端口争用。几个参数值得记住（原文表 III）：

| 符号 | 值 | 含义 |
|---|---|---|
| $T_N$ | 64 | 每核行分块 |
| $T_M$ | 64 | 每核输出通道分块 |
| $T_K$ | 1024 | 最大缓冲归约深度 |
| $C$ | 3 | 并行 GEMM 核数 |
| $K_f$ | 16 | 沿归约维的 SIMD 宽度 |

**混合算术拆分**是资源受限下的一个巧思：PE 的内层计算循环被结构性地拆成两半——点积的"低 8 位"综合到 FPGA 的逻辑（LUT）上，"高 8 位"映射到硬核 DSP 切片。这样在 DSP 数量受限的 SoC 上，每周期退休的 MAC 数超过了纯 DSP 实现能达到的上限。所有部分和累加到 32 位寄存器，保证整个点积深度内的精度，最后再量化。

**计算流**：每个核是一个 SIMD 向量引擎，内层循环沿 $K$ 以 $K_f=16$ 展开。每个周期，一个 PE 从分银行缓冲里读 $K_f$ 个激活与对应权重向量，执行全流水的 INT8 MAC——延迟 7 周期，启动间隔（II）1 周期；重复 $T_K$ 次即走完一个分块的归约深度，中间部分和始终留在本地寄存器。由于软件侧 im2col 已经把异构层归一化为 GEMM，IB 与 WB 两种模式只在操作数分发上不同。

**为什么是 3 核而不是 4 核**：作者的解释是 4 核会超出器件的 BRAM 容量，3 核恰好把可用片上存储用满；本地缓冲的宽度按最大化 BRAM 带宽来定，保证权重与输入可以同时高吞吐访问而不让计算引擎停顿。

### 3.3 双模数据流与逐层模式选择（§III-B、§IV-A、§IV-B）

两种模式的适用条件在 §2 已经描述，这里补上选择逻辑。原文 Algorithm 1：

```text
Algorithm 1  Dynamic Per-Layer Mode Selection
输入: 层类型 L ∈ {FC, CONV}; 填充后的维度 (Ñ, M̃, K̃)
常量: 每核分块 (T_N, T_M), 核数 C; W_dense ← C × T_M
if L == FC then                              # 投影层的空间启发式
    if M̃ ≥ W_dense then mode ← Input-Broadcast else mode ← Weight-Broadcast
else                                         # 高方差 CONV 层的解析 DMA 估算
    b_IB ← EstimateTransferBytes(IB, Ñ, M̃, K̃)
    b_WB ← EstimateTransferBytes(WB, Ñ, M̃, K̃)
    mode ← Input-Broadcast if b_IB ≤ b_WB else Weight-Broadcast
return mode
```

对 FC 层只用一个利用率阈值：只要填充后的输出宽度 $\tilde M$ 能让 $C$ 个核同时拿到宽度为 $T_M$ 的权重分块（$\tilde M\ge C T_M=192$），就选 IB；否则说明层"太窄"，选 WB 沿 $N$ 方向把输入分给各核。对 CONV 层则改成解析估算：两种模式各算一遍预计的 DMA 传输字节数，取小者。按 §III-B 的循环结构可以把两种模式的流量写成（本文按原文描述推导，论文未给出估算公式）：

$$\mathrm{Bytes}_{IB}\approx \underbrace{\tilde N K}_{\text{输入各加载一次}}+\underbrace{\frac{\tilde N}{T_N}\,\tilde M K}_{\text{权重每个 }N\text{ 分块重载一次}}+\underbrace{\tilde N\tilde M}_{\text{输出}},\qquad \mathrm{Bytes}_{WB}\approx \underbrace{\tilde M K}_{\text{权重各加载一次}}+\underbrace{\frac{\tilde M}{T_M}\,\tilde N K}_{\text{输入每个 }M\text{ 分块重载一次}}+\underbrace{\tilde N\tilde M}_{\text{输出}}$$

这组式子说明了两种模式的差别所在：当 $T_N=T_M=64$ 时，两个"重载项"在形式上完全相同（都是 $\tilde N\tilde M K/64$），真正不同的是"只加载一次"的那一项——IB 模式是输入 $\tilde N K$，WB 模式是权重 $\tilde M K$。所以 IB 在 $\tilde N<\tilde M$ 时更省流量，这正是 FC 层的典型形状（行数 $N$ 等于序列长度，列数 $M$ 是输出神经元数，往往比行数多）；WB 则在 $\tilde M<\tilde N$ 时更省，对应 im2col 后"瘦高"的 CONV 矩阵（$M$ 只有十几个通道，$N$ 却有成千上万个空间位置）。在此基础上再叠加一个利用率约束：IB 要求 $\tilde M\ge C T_M=192$ 才能让所有核都拿到有效的权重列，窄 $M$ 被填充到 192 后大部分列是空的，却照样要传输与计算；WB 填充的是本来就很宽的 $N$，浪费比例小得多。这就是 Algorithm 1 对 FC 只查利用率阈值、对 CONV 还要再比较流量的原因。

调度器（§IV-A）负责实现这个选择：它从专用 AXI-stream 通道读取层配置包（维度、模式标志、量化参数），用解耦的握手协议与各级流水通信——各级自主运行、完成本地任务后才应答，这样 DRAM 访问的可变延迟被局部屏蔽，不会让整条流水因一次访存停顿。配置好之后，调度器严格按 Algorithm 1 以分块粒度运行：IB 模式外层遍历 $\tilde N$ 分块、内层遍历 $\tilde M$ 分块，WB 模式把两层循环交换；然后决定一个到达的分块是"广播给全部 $C$ 核"还是"切分给各核"。

**读单元**（§IV-B）负责把模式选择落到实处。推理前先把全部权重从片外 DRAM 预加载到 DMA 缓冲，把这次批量传输与执行阶段解耦；运行时用四条独立的 AXI 流分别承载层元数据、输入、权重、偏置，三者可以并发读取而无争用；读单元以 32 位的 AXI4 突发事务读取连续数据块。IB 模式下 ReadInp 填充一个共享缓冲、把同一输入分块复制到所有核，ReadWgt 填充分区缓冲、每核一个不同权重分块；WB 模式两者角色互换。ReadBias 顺带读取该层的再量化变量（zero-point 修正项），供 PPU 使用。片上缓冲采用循环分区（cyclic partitioning）分银行，相邻元素轮流放进不同物理 bank，向量处理单元可以单周期取出连续数据块，避免高带宽并行访问时的 bank 冲突。

### 3.4 单趟累加与缓冲深度 $T_K$（§III-C）

这是论文冠以 "depth-first tiling" 之名的部分。为了让单趟累加在资源受限器件上成立，FlexViT 固定每个核的执行粒度并据此定片上缓冲：输入与权重缓冲的深度取 $T_K=1024$，足以装下一个 $64\times64$ 输出分块归约所需的全部深度，PE 阵列就能在本地寄存器里累加出完整点积。因为累加完全本地化，**设计从不向主存写 32 位部分和，只写最终量化的 8 位值**。

$T_K=1024$ 的覆盖率是作者给出的关键论据：它覆盖 ViT、DeiT、Swin 和 MobileViT 中 **100%** 的层；在 EfficientViT 中覆盖整个特征提取骨干（44 层），只有最后一个分类层（$T_K=1536$）例外。也就是说五个模型里有四个完全不需要沿 $K$ 做任何切分，彻底消除了部分和的换入换出。BRAM 占用高达 83.9%（§V-B2）正是这一策略的直接后果——作者把"最大可能的 working set 放在片上"视为刻意选择。

需要特别指出：这一机制作用于**层内**。结论部分明确写到，当前仍是"逐层执行模型"，未来工作才是"更深的系统级优化以缓解内存瓶颈"。所以 FlexViT 的 depth-first 消除的是**层内部分和**的片外流量，而每一层的输出仍然要写回主存、再被下一层读出。

### 3.5 后处理单元：量化与偏置的并行数据通路（§IV-D）

PPU 是并行架构的汇聚点，深度流水化，延迟 29 周期、启动间隔 2 周期。它有两个设计点：

- **偏置 / 量化偏移与主计算路径解耦**。朴素的串行数据通路会形成一条长依赖链——计算引擎必须停下来等偏置与量化偏移从内存取回。FlexViT 把它拆成两条并发通路：一条给 PE，一条给偏置，并行执行。
- **FC 与 CONV 的再量化在同一单元内切换**。TFLite 中 FC 层用 per-tensor 缩放因子，CONV 层用 per-channel 缩放因子数组；PPU 根据调度器的层控制信号，把结果路由到 per-tensor 或 per-channel 的再量化块。32 位累加结果缩放回 8 位用定点数完成：一次映射到 DSP 的 32 位整数乘法，再一次按位移位（$S\approx M\cdot2^{-n}$）。最终结果打包成 32 位包，经 AXI-Stream 送回主机。

这一小节看起来只是工程细节，但"按层类型选择 per-tensor / per-channel 再量化"正是让**一个**引擎同时服务两类层所必需的胶水。

## 4. 实验与结果

### 4.1 实验设置（§V-A）

| 项目 | 设置 |
|---|---|
| 平台 | PYNQ-Z2：AMD Zynq-7000 SoC（边缘 FPGA + ARM Cortex-A9） |
| 基线 | 板载 CPU，开启 NEON SIMD；100 次运行取平均 |
| 加速器时钟 | 200 MHz（综合） |
| 功耗测量 | Makerfire USB 功率计；CPU-only 测量时不烧写 FlexViT 逻辑，只用最小基线比特流，避免 FPGA 静态功耗虚高 |
| 模型 | 五个全量化 INT8 TFLite 模型：ViT-T（ImageNet-21k 预训练）、DeiT-T、Swin-T、MobileViT-S、EfficientViT-b1（ImageNet-1k 预训练）；输入 224×224 或 256×256 |
| 正确性 | 运行未修改的 INT8 TFLite 模型，精度与软件基线一致；硬件输出与 CPU 输出的余弦相似度 > 99% |

模型规模（原文表 IV）：ViT-T 5.7M 参数 / 5.7 MB（224）；DeiT-T 5.7M / 5.7 MB（224）；Swin-T 28M / 27.7 MB（224）；MobileViT-S 5.6M / 5.7 MB（256）；EfficientViT-b1 9.1M / 9.6 MB（224）。

### 4.2 延迟与能量（§V-B1，原文表 V，100 次平均）

| 模型 | 配置 | FC (s) | CONV (s) | Other (s) | 总计 (s) | 卸载层加速 | 端到端加速 | 能量 (J) | 能量比 |
|---|---|---|---|---|---|---|---|---|---|
| ViT-T | CPU | 0.92 | 0.02 | 1.10 | 2.04 | — | — | 3.53 | — |
| ViT-T | CPU+Acc | 0.35 | 0.01 | 1.10 | 1.46 | 2.61× | 1.40× | 3.31 | 1.07× |
| DeiT-T | CPU | 0.93 | 0.03 | 1.08 | 2.04 | — | — | 3.56 | — |
| DeiT-T | CPU+Acc | 0.34 | 0.01 | 1.11 | 1.46 | 2.74× | 1.40× | 3.28 | 1.09× |
| Swin-T | CPU | 3.87 | 0.03 | 3.77 | 7.67 | — | — | 12.96 | — |
| Swin-T | CPU+Acc | 1.88 | 0.02 | 3.78 | 5.68 | 2.05× | 1.35× | 12.56 | 1.03× |
| MobileViT-S | CPU | 0.69 | 1.28 | 2.30 | 4.27 | — | — | 7.31 | — |
| MobileViT-S | CPU+Acc | 0.27 | 0.84 | 2.31 | 3.42 | 1.77× | 1.25× | 7.49 | 0.98× |
| EfficientViT-b1 | CPU | 0.01 | 0.69 | 1.01 | 1.71 | — | — | 2.95 | — |
| EfficientViT-b1 | CPU+Acc | 0.01 | 0.34 | 1.027 | 1.377 | 2.00× | 1.24× | 3.16 | 0.93× |

读这张表的几个要点：

- **卸载层加速与端到端加速之间的落差完全由 "Other" 解释**。ViT-T 与 DeiT-T 有超过 45% 的基线时间在稠密 FC 层上，加速器可以长时间不间断执行，层级加速 2.61× / 2.74×，端到端 1.40×；混合 ViT 的层级加速 1.77× / 2.00× 不算差，但超过 50% 的时间在 CPU 上的 Softmax、LayerNorm、内存重排等算子上，端到端只剩 1.25× / 1.24×——作者自己引用了 Amdahl 定律。MobileViT-S 卸载了约 46% 的运行时间，EfficientViT-b1 约 41%（本文按表中 FC+CONV 占比计算）。
- **能量几乎持平**。计算密集的 DeiT-T 因为总时间缩短带来净节能（1.09×）；EfficientViT-b1 只卸载约 41%，FPGA 织物的动态功耗反而让每次推理能量略微上升（0.93×）。原因是异构执行时 CPU 与 FPGA 始终同时活跃：CPU 主导的阶段 FPGA 在维持基础功耗，FPGA 执行时 CPU 也在工作。整系统功耗按表中能量除以延迟换算约 2.19～2.29 W（与 §V-C 文字一致），而相关工作报告的功耗在 18.2～39 W。
- **"Other" 的执行时间在基线与加速两次运行中几乎一致**，差异落在 100 次运行的测量方差之内，说明运行时驱动切换的软件开销可以忽略。

### 4.3 资源利用率（§V-B2）

| 资源 | 占用 | 作者给出的解释 |
|---|---|---|
| BRAM | 83.9% | 切分策略最大化片上分块，支撑单趟累加 |
| DSP | 71.8% | GEMM 核的密集并行 |
| LUT | 69.3% | 双模调度器的动态路由逻辑 + 混合算术拆分把一部分乘加卸载到 LUT |

### 4.4 与 SotA 的比较（§V-C）

作者没有做吞吐数字上的直接对比，理由是平台差距太大——ZCU102 的逻辑资源超过 PYNQ-Z2 的 10 倍，片上缓冲更大，自然能减少片外流量。于是改为三个维度的定性比较：**端到端可验证性**（所有数字来自真实部署，包含 DRAM 延迟、AXI 总线争用、CPU-FPGA 同步等系统级开销，而 ViTA 报告的是综合估算）；**边缘约束下的资源效率**（对手依赖高端平台）；**架构覆盖**（ViTA 绑定注意力块的矩阵向量乘、不支持 CONV；M2ViT 高度特化于 EfficientViT）。作者声称 FlexViT 是首个在边缘级平台上端到端验证、并在统一架构下同时覆盖标准与混合 ViT 的 FPGA 加速器。

### 4.5 实验设置的局限

- 端到端延迟以秒计（ViT-T 1.46 s），离实时很远；论文没有讨论如何处理占一半以上时间的非线性算子。
- 运行时 im2col 在 CPU 上执行，其开销包含在 CONV 列的时间里，但论文没有单独报告 im2col 占比，也没有与"硬件直接卷积"做对比。
- 论文没有给出每层实际选择的模式（IB 还是 WB），也没有给出 Algorithm 1 中 DMA 估算的具体公式，双模数据流相对单模的收益没有消融。
- 能量测量用 USB 功率计取整板功耗，无法区分 FPGA 织物、CPU 与 DRAM 各自的份额；"0.93×"说明卸载比例低时加速器会让能量变差。
- 注意力块中的两个批量矩阵乘是否被 delegate 拦截，论文没有说明——拦截范围只写了 FC 与 CONV 两类算子。

## 5. 对端侧编译器 / Depth-First 融合的启示

### 5.1 这里的 "depth-first tiling" 与经典 LBDF 层融合是不是一回事

不是。把它们放在一张表里对照就清楚了：

| 维度 | 经典行缓冲深度优先（LBDF）层融合 | FlexViT 的 depth-first tiling |
|---|---|---|
| "深度"指什么 | 层的深度：第 $L$ 层的输出在落地前直接被第 $L{+}1$ 层消费 | 归约深度：一个输出分块沿 $K$ 维的全部累加一次完成 |
| 被消除的片外流量 | 层间激活（中间特征图） | 层内 32 位部分和 |
| 片上需要常驻什么 | 行缓冲：下一层算出当前窗口所需的上一层若干行 | 一个分块的全部输入与权重：$(T_N+T_M)\times T_K$ 字节 |
| 对执行顺序的要求 | 以最终输出窗口为单位递归向下，生产者必须按消费者的感受野顺序产出 | 以输出分块为单位，$K$ 维不跨分块 |
| 对布局变换的态度 | 通常要求消费者能从行缓冲直接取数（直接卷积） | 依赖 CPU 侧 im2col 先把卷积变成 GEMM |
| 实测收益 | 中间特征图片外流量 | 消除部分和换入换出；代价是 BRAM 占用 83.9% |

两者**正交**：一个解决层与层之间的激活落地，一个解决层内沿 $K$ 切分后的部分和落地。FlexViT 只做了后者，结论部分也把"缓解逐层执行模型的内存瓶颈"留作未来工作。如果要在 FlexViT 这类架构上做跨层 depth-first，至少缺三样东西：第一，**硬件侧的 im2col 或直接卷积数据通路**——现在 im2col 在 CPU 上做，第 $L$ 层的输出必须先回到 CPU 才能变成第 $L{+}1$ 层的 GEMM 输入，跨层融合在结构上就被打断了；第二，**生产者按消费者感受野排序的分块遍历**——PPU 得把输出分块写进 BRAM 环形缓冲而不是主存，并且按行优先顺序填满消费者需要的窗口；第三，**分块级的生产者-消费者握手**——这其实与现有调度器的解耦握手协议是同一套机制，差别只是队列放在 BRAM 而不是 DRAM。

### 5.2 在 FPGA 上对注意力算子做 depth-first 调度可行吗

论文对注意力块的处理是"卸载其中的 GEMM、把 Softmax 留在 CPU"。Softmax 一定在 CPU 上，意味着注意力分数至少要在 FPGA 与 CPU 之间往返一次；至于 $QK^{T}$ 与 $AV$ 这两个批量矩阵乘是否被拦截，论文没有说明。不管哪种情况，$S\times S$ 的分数矩阵都是完整落地的——这正是本系列第 09 篇用 depth-first 切分消除的东西。

在 FlexViT 这一级硬件上做注意力的 depth-first 调度是否可行？以 ViT-T（序列长度 197、每头维度 64）估算（本文按模型结构推算，非论文数据）：一头的 $K$、$V$ 各 197×64 ≈ 12.6 KB，合计约 25 KB INT8；$Q$ 的 64 行分块 4 KB，注意力分数分块 64×197 ≈ 12.6 KB；第二个 GEMM 的归约维 $K=S=197$ 远小于 $T_K=1024$。也就是说，第 09 篇那套"沿 $Q$ 行切、$K/V$ 整头常驻、softmax 融进第一个 GEMM 的行 epilogue、第二个 GEMM 直接产出最终输出"的调度，在存储上完全放得下 FlexViT 的缓冲，**真正缺的是一个 softmax 引擎**——而论文恰恰出于资源考虑把它排除在外。所以对 FPGA 而言，注意力 depth-first 调度的可行性瓶颈不在切分而在非线性算子：行 softmax 需要最大值、指数、求和三类运算，作者不愿为它们占用 DSP / LUT；但如果不做，注意力图的往返与 CPU 上的 softmax 就是 "Other" 那 50% 的一部分。

### 5.3 可以搬进图编译器 / tiling / 融合 pass 的具体建议

**建议一：把 Algorithm 1 的两级判据移植为 MatMul 的多核切分方向决策。** 对 FC（在 NPU 上就是普通 MatMul），只做利用率检查：若输出列数 $M$ 小于"核数 × baseN"，沿 $M$ 切会留下大量空核，应改为沿行 $N$ 切、让权重（B 矩阵）在核间共享——这正是 Weight-Broadcast 的本质；否则沿 $N$ 切、让激活在核间复用。对形状不规则的层（卷积、im2col 后的 GEMM、分组矩阵乘），再加上 §3.3 那组流量估算作为 tie-breaker。这个判据只用编译期 shape，开销极小，却能避免小 $M$ 层的核空转。

**建议二：把"归约维一趟走完"作为 L1 tiling 的首选约束，并量化跨核切 $K$ 的代价。** FlexViT 用 $T_K=1024$ 覆盖了五个模型中四个的全部层，换来零部分和流量。在 NPU 上对应的决策是：优先让 $K$ 在单个核的 L1 预算内装下（INT8 下 $K\times(\text{baseM}+\text{baseN})$ 字节），确有必要再沿 $K$ 切；而**跨核**切 $K$ 的代价是每个输出分块都要写一遍 $N\times M\times4$ 字节的 32 位部分和到 workspace 再读回做归约，应作为最后手段。对 ViT-Tiny 这类隐藏维 192、MLP 维 768 的模型，绝大多数 FC 层的 $K$ 都能一趟装下，编译器应明确检测并利用这一点。

**建议三：在资源受限的目标上，优先用"一个 MatMul 模板 + 廉价布局变换"覆盖异构算子，而不是为每类算子写专用路径。** FlexViT 用 CPU im2col 把 CONV 并入 GEMM 引擎，并用一个按层类型切换的再量化 epilogue（per-tensor / per-channel）把 FC 与 CONV 的差异吃掉。映射到算子下降（lowering）策略：Conv、FC、注意力投影、甚至 1D 卷积都可以落到同一个 MatMul tiling 模板，差异通过前置的布局变换（im2col、reshape、转置）与后置的 epilogue 参数表达。前提是**布局变换的代价要被测量而不是假设**——FlexViT 把 im2col 放在 CPU 上并计入总时间，但未单独报告；编译器应把这类变换当成独立算子纳入代价模型。

**建议四：非线性算子的归属决定端到端上限，编译器应做 Cube 与 Vector 的任务级并行调度。** 混合 ViT 的端到端加速被 "Other" 封顶在 1.25× 左右，而 NPU 恰好有现成的 Vector 单元可以承担 Softmax、LayerNorm、GELU。编译器要做的不是把这些算子留在 CPU，而是把它们与 Cube 上的 GEMM 放到**不同的核**上并发执行（论文调度器里"PPU 处理分块 $t$ 时读单元预取 $t{+}1$"是同一思想在 FPGA 上的体现）。对注意力块，更进一步的做法是第 09 篇的融合切分：Softmax 作为第一个 MatMul 的逐行 epilogue，$K/V$ 常驻，注意力图不落地。

**建议五：混合算术拆分的思想——当主算力单元受限时，把一部分算术卸载到另一类单元。** FlexViT 把 INT8 点积的低 8 位放到 LUT、高 8 位放到 DSP，以提高每周期 MAC 密度。NPU 的 Cube 是固定的，无法照搬，但类比之下有一个实用做法：当 Cube 的瓶颈在 L0 容量或利用率时，可以把一部分逐元素或低维度的乘加（例如注意力分数的缩放、per-channel 再量化、小 $K$ 的点积）交给 Vector 单元，让两类单元同时工作。这是类比而不是直接映射，需结合具体芯片的 Vector 指令能力评估。

**建议六：评估方式本身也是编译器的产出。** 论文用 TFLite delegate 在真实图、真实形状上剖析，才发现"Other 超过 49%"与"CONV 占 30%～40%"这两个决定架构的事实。编译器的 profiling 工具链应能按算子类别输出占比，并支持"只卸载一类算子"的实验，否则很容易为一个占比不到一半的算子类别做过度优化。

## 6. 局限与开放问题

- **"Other" 是天花板**。Softmax、LayerNorm、reshape 留在 CPU 上，让混合 ViT 的端到端加速停在 1.24～1.25×；能量在卸载比例低时反而变差（0.93×）。如何在不耗尽资源的前提下把非线性算子搬上 FPGA，或者把它们交给另一个可并行的单元，是最大的开放问题。
- **仍是逐层执行**。每层输出写回主存再读回；论文把跨层的系统级优化留作未来工作。真正的 depth-first（跨层）需要硬件侧 im2col 或直接卷积通路，以及 BRAM 里的分块队列。
- **双模数据流缺少消融**。论文没有报告每层选了哪种模式、IB 相对 WB 或相对固定数据流带来多少收益，Algorithm 1 的 DMA 估算公式也未给出。
- **im2col 的代价没有单独量化**。它既占用 CPU 时间，也会把输入膨胀 $K_{\text{conv}}$ 倍（$K_{\text{conv}}$ 为卷积核元素数），对访存带宽的压力未讨论。
- **绝对性能离实用有距离**。ViT-T 端到端 1.46 s，Swin-T 5.68 s；论文评估的输入分辨率 224/256 下，这种延迟只适合低帧率或离线场景。
- **精度**：运行未修改的 INT8 TFLite 模型，精度等同于软件基线，但 INT8 量化本身的精度损失不在论文讨论范围内。

## 7. 面试与工作中怎么讲这篇

**Q：FlexViT 的 depth-first tiling 和 CNN 加速器里的 fused-layer / depth-first 执行是同一个概念吗？**

不是。FlexViT 的 depth-first 指的是一个输出分块沿归约维 $K$ 的累加在片上一趟完成，片上缓冲深度 $T_K=1024$ 装下全部 $K$，所以不向主存写 32 位部分和。它仍然是逐层执行，每层输出照常写回 DRAM。经典 fused-layer 是跨层的：中间特征图不落地，层间用行缓冲衔接。两者消除的片外流量不同，互相正交。

**Q：为什么要两种数据流模式？只用一种不行吗？**

因为 im2col 之后 CONV 层常常变成 $N$ 很大、$M$ 很窄的"瘦高"矩阵。如果固定用输入广播（沿 $M$ 把权重分给各核），$M$ 不够宽时大量核拿不到有效权重列；改成权重广播，把窄的权重加载一次、沿 $N$ 把输入分给各核，利用率就上来了。FC 层通常 $M$ 足够宽，用输入广播复用激活更划算。选择在每层启动前由主机驱动决定，算术单元不变，只改缓冲路由。

**Q：层级加速 2.74×，为什么端到端只有 1.40×？混合 ViT 更是只有 1.24×？**

Amdahl 定律。标准 ViT 有 45% 以上的时间在 FC 上，卸载后收益明显；但 Softmax、LayerNorm、reshape 等"Other"算子占 49%～59%，全部留在 CPU 上，这部分时间在加速前后几乎不变。混合 ViT 的卸载比例只有 41%～46%，所以端到端收益更小，而 FPGA 织物持续消耗的动态功耗还让能量略微变差。

**Q：把 FC 和 CONV 统一成一个 GEMM 引擎，代价是什么？**

代价一是 im2col：它在 CPU 上做，占用 CPU 时间并让输入膨胀；代价二是 BRAM：为了单趟累加，输入和权重缓冲要装下整个归约深度，BRAM 占到 83.9%，这也是只能放 3 个核而不是 4 个的原因；代价三是再量化要同时支持 per-tensor 和 per-channel 两套参数。收益则是一个引擎、一套控制逻辑、更少的资源冗余，以及能同时覆盖标准与混合 ViT。

**Q：如果让你在这块板上继续优化注意力块，你会做什么？**

把注意力块按第 09 篇的方式做融合切分：$K/V$ 整头常驻片上，沿 $Q$ 行切块，Softmax 作为第一个 GEMM 的行 epilogue，第二个 GEMM 直接产出输出，注意力图不落地。以 ViT-T 估算，一头的 $K/V$ 只有约 25 KB，第二个 GEMM 的归约维 197 远小于 $T_K$，存储上放得下。真正的难点是 Softmax 引擎的资源开销，这正是论文刻意回避的部分，也是把 "Other" 那 50% 拉下来的关键。

## 8. 参考资料

- 原文：[arXiv:2606.31938 — FlexViT: A Flexible FPGA-based Accelerator for Edge Vision Transformers](https://arxiv.org/abs/2606.31938)
- 开源代码：[gicLAB/FlexViT](https://github.com/gicLAB/FlexViT)
- 工具链与方法论：
  - Haris et al., [SECDA-TFLite: A Toolkit for Efficient Development of FPGA-Based DNN Accelerators for Edge Inference](https://doi.org/10.1016/j.jpdc.2022.11.003)，Journal of Parallel and Distributed Computing 2023
  - Haris et al., SECDA: Efficient Hardware/Software Co-Design of FPGA-Based DNN Accelerators for Edge Inference，2021（论文参考文献 [19]）
- 对比的 ViT 加速器：
  - Nag et al., ViTA: A Vision Transformer Inference Accelerator for Edge Applications，IEEE ISCAS 2023
  - Shao et al., An FPGA-Based Reconfigurable Accelerator for Convolution-Transformer Hybrid EfficientViT，IEEE ISCAS 2024
  - Cao et al., An Energy-Efficient FPGA-Based Vision Transformer Accelerator via Software-Hardware Co-Design，IEEE FCCM 2025
  - Liang et al., M2-ViT: Accelerating Hybrid Vision Transformers with Two-Level Mixed Quantization，IEEE TVLSI 2025
- 模型：
  - Dosovitskiy et al., [An Image Is Worth 16×16 Words: Transformers for Image Recognition at Scale](https://arxiv.org/abs/2010.11929)，ICLR 2021
  - Touvron et al., [Training Data-Efficient Image Transformers & Distillation Through Attention](https://arxiv.org/abs/2012.12877)，ICML 2021
  - Liu et al., [Swin Transformer: Hierarchical Vision Transformer Using Shifted Windows](https://arxiv.org/abs/2103.14030)，ICCV 2021
  - Mehta & Rastegari, [MobileViT: Light-Weight, General-Purpose, and Mobile-Friendly Vision Transformer](https://arxiv.org/abs/2110.02178)，ICLR 2022
  - Liu et al., [EfficientViT: Memory Efficient Vision Transformer with Cascaded Group Attention](https://arxiv.org/abs/2305.07027)，CVPR 2023
- 相关工作：Auto-ViT-Acc、VAQF、DRViT（压缩类 ViT 加速）；本系列第 09 篇《MCU 上的 Tiny Transformer》（注意力块的 depth-first 切分）

<!-- 事实核对记录
1. 2.74× 卸载层加速、1.40× 端到端加速：来自摘要、§I 贡献列表与表 V（DeiT-T / ViT-T 端到端 1.40×；DeiT-T 层级 2.74×）。基线为板载 Cortex-A9 开启 NEON、100 次平均（§V-A）。
2. 五个模型的 FC/CONV/Other 占比来自表 II（Zynq-7000 CPU 上用 SECDA-TFLite benchmarking 工具测得）。
3. 架构参数 T_N=64、T_M=64、T_K=1024、C=3、K_f=16 来自表 III 与 §III-C；T_K 覆盖率（四个模型 100%，EfficientViT 除最后一层 K=1536 外全部 44 层）来自 §III-C。
4. 资源占用 BRAM 83.9% / DSP 71.8% / LUT 69.3% 来自 §V-B2；功耗 2.19～2.29 W 来自 §V-C，本文另按表 V 能量除以延迟复核（2.19～2.29 W）。
5. MobileViT-S 卸载约 46%、EfficientViT-b1 约 41%：41% 来自 §V-B1 原文，46% 为本文按表 V (FC+CONV)/Total 计算。
6. §3.3 的 DMA 流量估算式为本文根据 §III-B 循环结构推导，论文只给出 Algorithm 1 的调用名 EstimateTransferBytes，未给出公式。
7. §5.2 中 ViT-T（序列长度 197、每头维度 64）的缓冲估算为本文按模型结构推算，非论文数据；论文未说明 QK^T / AV 两个批量矩阵乘是否被 delegate 拦截。
8. "FPL 2026" 为任务分配给出的会议信息，抓取的 arXiv HTML 全文中未出现，正文仅按 arXiv v1（2026-06-30）引用。
9. 表 V 中 EfficientViT-b1 CPU+Acc 的 Other 为 1.027 s、Total 为 1.377 s，为原文数值。
10. 参考资料中的外部链接（SECDA-TFLite、各模型论文）为公开资料链接，未逐一抓取核验。
-->
