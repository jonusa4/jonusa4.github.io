---
title: AI Infra 论文精读（09）：MCU 上的 Tiny Transformer——MHSA 的 Depth-First Tiling 与 Fused-Weight Self-Attention
date: 2026-12-23 13:00:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, MCU, Attention, 端侧, 算子融合]
math: true
mermaid: true
---

> 论文：Optimizing the Deployment of Tiny Transformers on Low-Power MCUs（Victor J. B. Jung, Alessio Burrello, Moritz Scherer, Francesco Conti, Luca Benini / ETH Zürich IIS、University of Bologna、Politecnico di Torino；arXiv 2024-04，预印本注明投稿 IEEE Transactions on Computers）· [arXiv:2404.02945](https://arxiv.org/abs/2404.02945) · [代码](https://github.com/pulp-platform/pulp-transformer)（QuantLib：[链接](https://github.com/pulp-platform/quantlib)）· 本文约 1.2 万字，阅读约 45 分钟。覆盖范围：arXiv 全文 v1（6 节、5 张表、14 张图；Fig. 10–14 为位图，仅读到图注）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | Optimizing the Deployment of Tiny Transformers on Low-Power MCUs |
| 作者与机构 | Victor J. B. Jung、Moritz Scherer、Luca Benini（苏黎世联邦理工学院 IIS）；Alessio Burrello、Francesco Conti、Luca Benini（博洛尼亚大学）；A. Burrello 兼属都灵理工大学【原文脚注】 |
| 发表时间、会议或期刊 | arXiv v1，2024 年 4 月 3 日（cs.LG）；"Pre-print manuscript submitted for review to IEEE Transactions on Computers"【原文】；CC BY-NC-SA 4.0 |
| 原文与官方代码链接 | arXiv:2404.02945；https://github.com/pulp-platform/pulp-transformer；量化库 https://github.com/pulp-platform/quantlib |
| 研究领域 | TinyML / 端侧 Transformer 部署 / 注意力算子库与分块调度 |
| 研究对象及硬件平台 | encoder-only Tiny Transformer（TR-Former、EEGFormer、ECGFormer）；STM32H7（Cortex-M7）、STM32L4（Cortex-M4）、GAP9（9 核 RV32IMC-XpulpV2）【原文 §II-B】 |
| 阅读难度与前置知识 | 中等。需要：MHSA 的定义与张量维度、INT8 量化与再量化、softmax 的归约维、矩阵乘的循环顺序与数据布局、层间分块（layer-wise vs depth-first tiling） |
| 复现条件 | 开源代码与 QuantLib；三块商用开发板（NUCLEO-H743ZI2、STM32L476、GAP9）；功耗测量用 Nordic PPK2；模型权重需 QAT 训练 |

**一句话总结**：【原文】本文给出一条"PyTorch → ONNX → 可选的 FWSA 图变换 → QuantLib 整数量化 → DORY/DumpO 部署"的端到端流程，并用一套面向 MHSA 的 INT8 算子库、一种把两个 GEMM 与 softmax 融合的 Depth-First Tiling（DFT）和一种离线融合 Q/K 投影权重的 Fused-Weight Self-Attention（FWSA），让 Tiny Transformer 在无缓存的 MCU 上跑得更快、更省内存。

**问题、发现、方案、效果与限制**：【原文】早期在 MCU 上部署 Transformer 的工作"高度模型与平台专用"，没有解决"数据分块与计算调度"这个关键问题。作者发现 MHSA 的难点不在 GEMM 本身，而在：中间结果（$S\times S$ 的注意力图）内存峰值高；投影之间频繁的转置/拼接等数据搬运（marshaling）在多核上无法被计算掩盖，可占网络延迟的 20%；现成的 CMSIS-NN/PULP-NN 不融合搬运、不针对注意力做循环排序、没有高效的整数 softmax。作者提出三项贡献：(1) ISA 无关的 MHSA/FWSA 算子库，按算子定制循环顺序与数据布局以消除搬运、最大化复用；(2) DFT 把 $QK^{\top}$、softmax、$\cdot V$ 三个算子按 Q 的行分块融合，从不物化整张注意力图，内存峰值最多降 6.19×；FWSA 离线计算 $W^{*}=W_QW_K^{\top}$，在线 GEMM 从三次减为两次，运行时间降 1.53×、参数降 25%；(3) 在三个真实任务（雷达手势、脑电癫痫检测、心电心律失常分类）上端到端部署。效果：相对 PULP-NN 与 CMSIS-NN，注意力块平均延迟分别低 4.80×（GAP9）与 1.57×/2.43×（STM32L4/H7）；GAP9 上三个网络端到端延迟 9.42/2.85/5.49 ms，最省能配置下 310/90/207 µJ。限制：DFT 不改变延迟（只在传输已被双缓冲掩盖时省内存）；FWSA 只在 $E$ 较小时有利；论文正文未给出量化后的精度数字；所有结果基于 INT8 与 QAT。

**全文阅读地图**：背景（§II：MHSA 的维度与参数/MAC 计数、三块 MCU）→ 相关工作（§III：拓扑/软件/硬件三类注意力优化，TinyML 算子库）→ 方法（§IV：工具链、FWSA、QuantLib、DFT、算子库、三个应用）→ 结果（§V：微基准、并行扩展、端到端、消融、SotA 对比）→ 结论（§VI）。

## 3. 背景知识与技术演进

### 3.1 五个问题

**1）最原始的方案？** 【原文 §I】把 Transformer 当作普通 DNN 交给通用算子库（CMSIS-NN、PULP-NN），用现成的 Linear/GEMM 核加上循环、转置与整数 softmax 拼出注意力块。

**2）传统方案的流程与复杂度？** 【原文 §II-A、Table I】每个头做三次线性投影 $Q,K,V=XW$（各 $S\cdot E\cdot P$ MAC）、两次 GEMM（$QK^{\top}$ 与 $\text{softmax}(A)V$，各 $S^2P$ MAC），再做一个输出投影；MHSA 的参数为 $4HEP$（Table I 写作 $4SEPH$，本文认为其中的 $S$ 是笔误，因为参数量不应随序列长度变化【推导】），MAC 为 $2SPH(2E+S)$【原文 Table I】。

**3）规模扩大或硬件变化时的瓶颈？** 【原文 §I、§IV-F】注意力图 $A$ 的尺寸为 $H\times S\times S$，是内存峰值的来源；投影后的转置/重排/拼接在多核上只能由单核顺序执行，无法被计算掩盖；softmax 的延迟随 $S$ 线性增长但不计入 MAC，使"按 MAC 衡量"的效率随 $S$ 下降【原文 §V-B1】。

**4）此前改进及其遗留问题？** 【原文 §III】拓扑类（线性注意力、MQA/GQA）会改变模型或损失精度，作者选择加速"传统注意力"；软件类（FlashAttention 的在线 softmax 与分块）面向 GPU，其分块方式在 MCU 上不一定有利，本文反而采用输出平稳的分块以**避免**在线 softmax；硬件加速器灵活度不足；现有 TinyML 算子库缺少搬运融合、灵活并行与高效 softmax。

**5）本文的位置？** 【推导】本文是"把云侧的算子工程方法（循环排序、布局定制、分块融合）系统地搬到无缓存 MCU"的工作：它不改变模型（FWSA 是等价变换），而是把注意力块当一个整体来做布局、并行与分块设计，并把分块决策接入现有部署框架 DORY。

### 3.2 关键前置概念

**概念一：MHSA 的四个维度。** 【原文 §II-A】序列长度 $S$、嵌入维 $E$、投影维 $P$、头数 $H$。输入 $X\in\mathbb{R}^{S\times E}$，每个头的 $Q,K,V\in\mathbb{R}^{S\times P}$，权重 $W_{query},W_{key},W_{value}\in\mathbb{R}^{H\times E\times P}$。【推导】通常 $H\cdot P=E$，例如 EEGFormer 的 $E=32,H=8,P=32$ 时 $HP=256\ne E$（"全头"投影），而 ECGFormer 的 $E=16,H=8,P=2$ 恰好 $HP=E$；两种情形本文都支持。

**概念二：Layer-Wise Tiling（LWT）与 Depth-First Tiling（DFT）。** 【原文 §IV-E】LWT 逐层分块，每层算完把完整中间张量搬到下一层；DFT 把多层一起分块，减少向最低层存储的搬运、把计算密集与访存密集的核配对、并通过不重建大中间张量来降低峰值内存。

**概念三：数据搬运（data marshaling）与数据布局。** 【原文 §IV-F】注意力块里每层之后都有转置、重排或拼接；它们只有数据移动，无法被计算掩盖。本文用 $HPS$、$HSP$、$SHS$ 等布局记号描述"哪个维度在最外/最内"，并通过让上游直接按下游需要的布局产出来消灭搬运算子。

**概念四：INT8 量化与再量化。** 【原文 §IV-C】GEMM 输出为 INT32，需再量化为 INT8；本文用 TQT 的对称量化器，缩放因子限定为 2 的幂，用移位实现；softmax、GELU、LayerNorm 用 I-BERT 的整数版本；采用 QAT。

**概念五：输出平稳（output stationarity）。** 【原文 §IV-F1】部分和留在寄存器中累加，避免把 INT32 部分结果写回内存，同时让 SIMD 点积指令的利用率最高。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| CMSIS-NN / PULP-NN 拼注意力【原文 §III-B】 | 用通用 Linear/GEMM 核 + 外层循环 + 搬运算子 | 现成、稳定 | 不融合搬运；softmax 与搬运由单核串行；并行扩展差 | 按算子定制布局与循环，融合 softmax，消除搬运 |
| FlashAttention 式分块【原文 §III-A2】 | 在线 softmax + 分块，面向 GPU | 大模型上极高效 | 在 MCU 上在线归一化是额外开销 | 输出平稳的 DFT：K、V 全驻留，按 Q 行分块，无需在线 softmax |
| 线性注意力 / MQA / GQA【原文 §III-A1】 | 改变注意力拓扑 | 降低复杂度或 KV 带宽 | 精度下降或需改模型 | 保持传统注意力，做等价的权重融合（FWSA） |
| LWT 部署框架 DORY【原文 §IV-D】 | 逐层分块 + 双缓冲 DMA | 成熟、自动 | 只支持卷积网络、单条跳连 | 扩展 Transformer 算子、DFT 分块、多条跳连 |
| 硬件加速器【原文 §III-A3】 | 固定数据流 | 高能效 | 灵活性差、当前 MCU 没有 | 纯软件，ISA 无关（ARM/RISC-V） |

### 3.4 三个评测网络：形状决定了难点各不相同

【原文 §IV-G、Table III】本文用三个真实任务检验方法，它们的超参数刻意拉开差距：

| 网络 | 任务与数据集 | 前端 | $S$ | $E$ | $P$ | $H$ | 整网 MAC | 主要难点【推导】 |
|---|---|---|---|---|---|---|---|---|
| TR-Former【引用 10】 | 雷达手势识别，TinyRadar（11 类手势、26 人、1 万余条记录） | 3 个卷积块（PW+DW+池化）+ Linear 投影到 $E=32$ | 5 | 32 | 32 | 8 | 6.00 M | $S$ 极小，并行度与 tile 高度受限；峰值在 Linear V 步 |
| EEGFormer【引用 16】 | 癫痫检测，CHB-MIT | 两层 1D 卷积把 2048 个样本变成 $81\times32$ | 81 | 32 | 32 | 8 | 7.35 M | $Q,K,V$ 本身就大（62 kB），softmax 随 $S$ 变重 |
| ECGFormer【引用 44】 | 心律失常分类，MIT-BIH（198 样本，RR 间期） | 一层卷积；单个编码块 | 66 | 16 | 2 | 8 | 0.97 M | $P=2$ 使以 $P$ 为内层的 GEMM 无法用 SIMD；$A$ 占峰值的 89% |

三点观察【推导】：(1) 三个网络都满足 $H\cdot P\ge E$，其中 ECGFormer 恰为 $HP=E$，另两个是"全头"投影；(2) $S/P$ 比值从 0.16（TR）到 33（ECG）横跨两个数量级，这直接决定了 DFT 的收益从 0% 到 84%；(3) $E$ 与 $2P$ 的关系决定了 FWSA 是否可用：TR/EEG 的 $E=2P$ 处于参数收益的边界 $E<2P$ 之内（$32<64$），ECG 的 $E=16>4$ 不满足。论文正是据此对前两者用 FWSA、对 ECG 用 MHSA【原文 §V-C】。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：本文的核心不是某个更快的 GEMM，而是把注意力块视为一个整体做<b>布局、循环顺序与分块</b>的联合设计：让上游直接按下游要的布局产出（消灭搬运），让 softmax 融进 GEMM 的行产出（消灭串行段），让 K、V 驻留后按 Q 行分块（消灭整张注意力图）。</div>

## 4. 问题定义与瓶颈分析

### 4.1 形式化定义

【推导】按【原文 §IV】整理：

- **输入**：encoder-only Transformer 的浮点 ONNX 图；四个维度 $(S,E,P,H)$；目标平台（有无缓存、核数、L1/L2 容量、SIMD 宽度）。
- **输出**：整数化 ONNX 图；每个算子的核选择（含循环顺序、布局、并行维）；DORY 的分块方案（LWT 或 DFT，tile 尺寸）；生成的 C 代码。
- **优化目标**：注意力块延迟与能耗、L2 内存峰值；评价指标还有 MAC/cycle、GMAC/s、GMAC/s/W。
- **硬约束**：INT8 激活/权重（缩放因子与偏置 16 bit）；GAP9 每核 L1 128 kB、L2 1.5 MB、9 核；STM32H7 1 MB RAM + 64 kB 快速数据内存 + 缓存；STM32L4 640 kB RAM、无缓存【原文 §II-B】。
- **假设**：batch = 1；不做模型切分；不使用 NE16 加速器；热启动（忽略权重从 L3 到 L2 的一次性搬运）【原文 §III-A2、§II-B2、§V-A】。

### 4.2 根因与表象

**瓶颈一：内存峰值。** 【原文 §IV-E】峰值来自重建 $H\times S\times S$ 的注意力图 $A$。【推导】以 ECGFormer（$S=66,H=8$）为例，$A$ 有 $8\times66\times66=34{,}848$ 字节，而 $Q,K,V$ 各只有 $8\times66\times2=1{,}056$ 字节——注意力图是其他中间量的 33 倍，峰值几乎全部由它贡献（Table IV：LWT 峰值 39.0 kB）。

**瓶颈二：数据搬运。** 【原文 §IV-F】投影层之后需要 $HSP$ 与 $HPS$ 两种布局，标准做法是插入转置/拼接算子；在多核上这些算子由 CORE 0 串行执行，形成固定的串行段【原文 §V-B2】。

**瓶颈三：softmax。** 【原文 §V-B1】softmax 不计 MAC，但延迟随向量长度 $S$ 增长；$S$ 从 16 增到 128 时，softmax 在注意力块中的时间占比提高 3.3×。在 PULP-NN 的实现里，所有核在 softmax 前必须同步，softmax 由 CORE 0 执行【原文 §V-B2】。

**瓶颈四：并行维度选择。** 【原文 §V-B2】PULP-NN 在 GEMM 的归约维上分工，导致 softmax 前的全局同步；1→8 核只提速 2.75×，而本文核提速 7.84–7.87×。【推演】用 Amdahl 定律反推串行占比：8 核加速 2.75× 意味着 $\frac{1}{(1-s)/8+s}=2.75$，解得 $s\approx27\%$——PULP-NN 版注意力块里约四分之一的工作量在 8 核上仍然是串行的（softmax、搬运、同步）；本文核的 7.84× 对应 $s\approx0.3\%$，串行段几乎被完全消除。这个对比说明"融合 softmax、消灭搬运"不是锦上添花，而是多核扩展的前提。

### 4.3 定量例子：ECGFormer 的内存峰值

【推演】用第 6.4 节的公式：LWT 的理论峰值 $=\underbrace{SE}_{X}+\underbrace{3HSP}_{Q,K,V}+\underbrace{HS^2}_{A}=1{,}056+3{,}168+34{,}848=39{,}072$ 字节 $\approx38.2$ kB，与 Table IV 的 39.0 kB 仅差约 0.8 kB（其余为输出与对齐）；DFT 后注意力步只需 K、V 全驻留（$2HPS=2{,}112$ 字节）加每头的工作区，峰值转移到线性投影步，Table IV 给出 6.3 kB。$39.0/6.3=6.19$，这就是摘要"最多 6.19×"的来源。

## 5. 核心洞察与创新点

### 5.1 创新一：面向 MHSA 的算子库（布局定制 + 循环排序 + 融合 softmax）

- **观察**：【原文 §IV-F】每层之后都有搬运算子；通用库不定制布局、不针对注意力调并行维。
- **为何可利用**：【推导】搬运算子的存在是因为上游产出布局与下游消费布局不一致；若让上游核直接按下游布局产出，搬运算子可以整体删除。softmax 的归约维是 $A$ 的一行，若 GEMM 按行产出，softmax 可以在行产出后立即执行，不需要同步。
- **改变哪一步**：【原文 §IV-F2、§IV-F3】线性层分两种：WRL（权重复用，用于 $V$，循环 $H\to P\to S\to E$，输出 $HPS$）与 IRL（输入复用，用于 $Q,K$，循环 $H\to S\to P\to E$，输出 $HSP$）；Matmul-Softmax 融合 $QK^{\top}$ 与 softmax，循环 $S\to H\to S$，每产出 $A$ 的一行就做 softmax；输出投影用 $S\to E\to H\times P$，把 $H\times P$ 作为归约维以避免拼接。
- **收益来源**：减少内存访问（消灭搬运）、减少同步（并行于 $H$ 或 $S$ 而非归约维）、提高 SIMD 利用率（输出平稳、$4\times2$ 展开、8 个累加器）。
- **代价**：【推导】核的数量与变体增多（`_H`/`_S` 两种并行版本）；布局约定要求部署框架按核的输入输出布局匹配相邻算子。另一个隐性代价是寄存器压力【原文 §IV-F2】：内层循环用 `sdot4` 做 4 个 MAC，每次迭代对 4 个输入、2 个权重做 $4\times2=8$ 个点积，结果放进 8 个寄存器分配的累加器；加上 4 个输入寄存器与 4 个权重寄存器恰好用满 16 个寄存器。若把每次产出的输出增至 16 个，需要 24 个寄存器，本文使用的 gcc-9.4.0 工具链会把部分累加器溢出到栈，反而增加 load/store；若减少累加器，又会降低 MAC/load 比。$4\times2$ 是在这两个方向之间实测得到的折中。
- **去掉会怎样**：【原文 §V-E】回到 CMSIS-NN/PULP-NN 的拼接实现，GAP9 上慢 4.80×。

### 5.2 创新二：MHSA 的 Depth-First Tiling

- **观察**：【原文 §IV-E】LWT 必须重建整张 $A$，峰值随 $S^2$ 增长。
- **为何可利用**：【推导】$A$ 的第 $i$ 行只依赖 $Q$ 的第 $i$ 行与完整的 $K$、$V$；只要 K、V 驻留在 L1，就可以按 Q 的 $x$ 行为单位，把"$QK^{\top}$ → softmax → $\cdot V$"一次做完，直接产出 $M1$ 的 $x$ 行，$A$ 只以 $x\times S$ 的 tile 存在。
- **改变哪一步**：【原文 §IV-E】把两个 GEMM 与 softmax 一起分块，强制输出平稳；输入为一个头的 $K$、$V$ 与 $x$ 行 $Q$，输出为 $x$ 行 $M1$；所需 L1 为 $\textit{Mem}_{\text{DFT}}(x)=(2P+S)x+2PS$（式 12）；放不下时退回 LWT。
- **收益来源**：内存峰值（不重建 $A$）。【原文 Table IV】ECGFormer −84%（6.19×）、EEGFormer −24%、TR-Former 0%。
- **代价**：【原文 §V-C、§V-D】DFT 不改变延迟——GAP9 的 L2 足够大且传输已被双缓冲掩盖；只省内存。
- **去掉会怎样**：LWT 的峰值由 $HS^2$ 主导，对 $S/P$ 比值大的网络不可接受。

**思想渊源与定位**【推导】：DFT 属于"多层联合分块"这一脉思想——Alwani 等的 Fused-Layer CNN Accelerators【引用 41】把相邻卷积层按 tile 融合以省片外带宽，DeFiNES【引用 40】把 depth-first 调度空间的形式化探索做得更系统；本文的不同之处在于被融合的是"两个 GEMM 夹一个非线性"，并且目标是**峰值内存**而非带宽，因为 MCU 的瓶颈是 L2 容量而不是 DDR 带宽。它与 FlashAttention【引用 28】形似（都按 Q 行分块、都不物化 $A$），但本文刻意让 K、V 全驻留以避免在线 softmax，这是"内存够用时用驻留换计算"的选择，与云侧"内存永远不够、用计算换内存"的选择正好相反。

### 5.3 创新三：Fused-Weight Self-Attention（FWSA）

- **观察**：【原文 §IV-B】小规模 Transformer 的 $E$ 往往很小，而 $P$ 可能不小。
- **为何可利用**：【推导】$A=\phi(XW_Q(XW_K)^{\top})$ 中 $X$ 出现两次，利用结合律可以把 $W_QW_K^{\top}$ 离线乘好，在线只做两次 GEMM。
- **改变哪一步**：【原文 式 (4)–(6)】定义 $W^{*}=W_QW_K^{\top}\in\mathbb{R}^{E\times E}$，$A=\phi(XW^{*}X^{\top})$；核分两段：先算 $M2=XW^{*}$（$HSE$ 布局），再算 $M2\cdot X^{\top}$ 并融合 softmax（归约维从 $P$ 变为 $E$）。
- **收益来源**：减少参数（$\theta$ 从 $2HPE$ 到 $HE^2$，式 8）与在线 GEMM 次数；条件是 $E<2P$（参数）与式 (9)（MAC）。
- **代价**：【原文 §V-D】MAC 在部分配置下反而增加（ECGFormer），且需要 QAT 重新训练以校准新的量化点。
- **去掉会怎样**：TR-Former 的注意力块周期从 34K 回到 52K（1.53×）。

### 5.4 新旧对照与数据流

| 维度 | 传统（LWT + 通用核） | 本文 |
|---|---|---|
| 注意力图 | 整张 $H\times S\times S$ 物化 | 只存在 $x\times S$ 的 tile |
| 投影输出布局 | 固定布局 + 转置/拼接 | 按下游需要产出 $HPS$ / $HSP$ |
| softmax | 独立算子，单核执行，前需同步 | 融合进 $QK^{\top}$ 的行产出 |
| 并行维 | 归约维（需同步） | $H$ 或 $S$（最外层） |
| Q/K 投影 | 两个 Linear + 一次 GEMM | 离线融合权重，$XW^{*}$ + $\cdot X^{\top}$ |

**三项创新如何叠加**【推导】：算子库作用于"每个算子内部"（布局、循环、寄存器），DFT 作用于"算子之间"（哪些算子共用一个 tile 循环），FWSA 作用于"图结构"（减少一个节点、改变一个归约维）。三者正交：Table IV 中 FWSA 的列都是在 LWT 下测得的，Table V 中"Ours"的核都是算子库的核；端到端实验（Table III）则把三者同时打开（EEG/TR 用 FWSA，全部用算子库，GAP9 上因 L2 足够大而未启用 DFT）。唯一的耦合点是 FWSA 的 $M2$ 复用了 IRL 核、其第二段复用了 Matmul-Softmax 核——图变换本身依赖算子库提供"归约维为 $E$"的变体。

DFT 的数据流（【推导】按 §IV-E 整理）：

```mermaid
graph LR
    KV["K, V 一个头<br/>2PS 字节 驻留 L1"] --> S1
    Q["Q 的 x 行<br/>Px 字节"] --> S1["QKᵀ: x×S tile<br/>Sx 字节"]
    S1 --> SM["整数 softmax 逐行<br/>I-BERT"]
    SM --> AV["· V: x×P tile<br/>输出平稳"]
    AV --> M1["M1 的 x 行<br/>Px 字节 → 写回 L2"]
    S1 -.->|"下一个 x 行"| Q
```

**图 A（§5）：一个注意力块在 GAP9 上的数据流——线性核按下游布局产出 Q/K/V（或 FWSA 的 M2），DFT 让每个头的 K、V 驻留 L1，按 Q 的 x 行为单位把 QKᵀ → softmax → ·V 一次做完，只把 M1 的 x 行写回 L2**（【推导】按 §IV-D/E/F 整理）
图例：橙黄 = L2 中的张量与写回；橙色 = 算子库的线性核；蓝色 = DFT 循环内驻留 L1 的部分；绿色 = 块的输出。边上标注搬运的内容与大小（符号同式 12）。

```mermaid
graph TD
    X["X（S×E，INT8，在 L2）"]
    X --> IRL["IRL 核（输入复用）<br/>Q、K 投影：循环 H→S→P→E<br/>输出布局 HSP，内嵌再量化"]
    X --> WRL["WRL 核（权重复用）<br/>V 投影：循环 H→P→S→E<br/>输出布局 HPS"]
    X -->|"FWSA：离线融合 W* = W_Q·W_Kᵀ"| M2["M2 = X·W*（布局 HSE）<br/>替代 Q、K 两次投影"]
    subgraph DFT["DFT：每个头的 K、V 驻留 L1（2PS 字节）"]
        QT["取 Q 的 x 行（Px 字节）"]
        MS["Matmul-Softmax<br/>循环 S→H→S，每产出 A 的一行就做整数 softmax"]
        AV["Matmul ·V<br/>循环 S→H→P，输出平稳"]
        QT -->|"QKᵀ → A tile x×S（Sx 字节）"| MS
        MS -->|"softmax 后的 A tile（只在 L1）"| AV
        AV -->|"M1 的 x 行（Px 字节）"| WB["写回 L2（DMA 异步），丢弃 A tile"]
    end
    IRL --> QT
    M2 --> MS
    WRL -->|"V 驻留 L1"| AV
    WB -->|"全部 x 行完成"| LO["Linear-O 输出投影<br/>循环 S→E→H×P，归约维含 H 与 P，无需拼接"]
    LO --> Y["Y → 残差 / LayerNorm / FFN（DORY 其余核）"]
    classDef io fill:#ffe0b2,stroke:#e65100,color:#000;
    classDef lin fill:#fff3e0,stroke:#ef6c00,color:#000;
    classDef dftc fill:#e3f2fd,stroke:#1565c0,color:#000;
    classDef out fill:#c8e6c9,stroke:#2e7d32,color:#000;
    class X,QT,WB io;
    class IRL,WRL,M2 lin;
    class MS,AV dftc;
    class LO,Y out;
```

要点：整张 S×S 的注意力图 A 在图里不存在——它只以 x×S 的 tile 出现在蓝色的 L1 循环内；L2 看到的只有 X、Q/K/V（或 M2）和 M1。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值范围 | 是否决策变量 |
|---|---|---|---|---|
| $S$ | 序列长度 | token | 5–128+ | 否（模型给定） |
| $E$ | 嵌入维 | 通道 | 16–32（Tiny） | 否 |
| $P$ | 每头投影维 | 通道 | 2–32 | 否 |
| $H$ | 头数 | 个 | 8 | 否 |
| $x$ | DFT 中 Q 的行 tile 大小 | 行 | $1\le x\le S$ | **是** |
| $A$ | 注意力图（softmax 后） | $S\times S$ 每头 | — | 否 |
| $M1$ | 注意力输出 | $S\times P$ 每头 | — | 否 |
| $M2$ | FWSA 的中间量 $XW^{*}$ | $S\times E$ 每头 | — | 否 |
| $W^{*}$ | 融合权重 | $E\times E$ 每头 | — | 否（离线算） |
| $O,\theta$ | MAC 数、参数量 | 个 | — | 否 |
| $b$ | 量化位宽 | bit | 8 | 否 |
| $\epsilon_{mul},\epsilon_{div}$ | 再量化乘子与移位 | — | 训练得到 | 否 |

本文不涉及动态规划或最优调度求解；DORY 的 tile 尺寸由"约束优化 + 最大化 L1 利用率等手工启发式"决定【原文 §IV-D】，论文未给出目标函数，故指南中最优性证明的要求在此不适用。

### 6.2 公式一：MHSA 的定义与计算量（式 1–3，Table I）

【原文 式 (1)】$Q=XW_{query},K=XW_{key},V=XW_{value}$；【式 (2)】$\text{Attention}(Q,K,V)=\text{Softmax}(QK^{\top}/\sqrt d)\,V$，softmax 逐行；【式 (3)】$\text{Softmax}(x)_i=e^{x_i-\max(x)}/\sum_j e^{x_j-\max(x)}$。

**每项含义**【推导】：$QK^{\top}$ 每头 $S\cdot S\cdot P$ MAC；$\cdot V$ 同为 $S^2P$；三次投影各 $S\cdot E\cdot P$；输出投影 $S\cdot(H P)\cdot E=SHPE$。合计 $\text{MAC}_{\text{MHSA}}=4SHPE+2S^2PH=2SPH(2E+S)$，与 Table I 一致；参数 $4HEP$。

**手算（EEGFormer，$S=81,E=P=32,H=8$）**：每头 $4\cdot81\cdot32\cdot32=331{,}776$，$2\cdot81^2\cdot32=419{,}904$，每头合计 $751{,}680$；8 头 $6.01$ MMAC。Table III 给出 EEGFormer 整网 7.35 MMAC，若按 MHSA 计，一个注意力块就相当于整网的 82%；若按 FWSA 计（$668{,}736\times8=5.35$ MMAC）则为 73%【推演，编码块数论文未明说】——两种口径都说明 EEGFormer 的计算几乎全部落在注意力块里。

### 6.3 公式二：FWSA 的等价变换与成立条件（式 4–10）

**问题**：能否不改变输出，减少在线 GEMM 与参数？【原文 §IV-B】

**推导**【原文 式 (4)–(6)】【推导】：
$$A=\phi\bigl(XW_Q\cdot(XW_K)^{\top}\bigr)=\phi\bigl(XW_QW_K^{\top}X^{\top}\bigr)=\phi\bigl(XW^{*}X^{\top}\bigr),\qquad W^{*}:=W_QW_K^{\top}.$$
第一步到第二步用了转置的反序律 $(XW_K)^{\top}=W_K^{\top}X^{\top}$ 与结合律；第二步到第三步只是定义 $W^{*}$。等价性成立的前提是**浮点**计算；INT8 下 $M2=XW^{*}$ 的量化点与原来 $Q,K$ 分别量化的量化点不同，故需 QAT（§IV-C）【推导】。

**计算量与参数（式 7、8）**【原文】：只看 $Q,K$ 投影与 $QK^{\top}$（每头）：
$$O_{\text{MHSA}}=2SPE+S^2P,\qquad O_{\text{FWSA}}=SE^2+S^2E;\qquad \theta_{\text{MHSA}}=2PE,\qquad \theta_{\text{FWSA}}=E^2.$$
**成立条件（式 9、10）**【原文】：$O_{\text{FWSA}}<O_{\text{MHSA}}\Leftrightarrow E<P-\tfrac S2+\tfrac{\sqrt{4P^2+S^2}}2$；$\theta_{\text{FWSA}}<\theta_{\text{MHSA}}\Leftrightarrow E<2P$。

**式 (9) 的完整求解**【推导】：从 $O_{\text{FWSA}}<O_{\text{MHSA}}$ 出发，两边除以正数 $HS$：$E^2+SE<2PE+S^2\cdot\frac{P}{S}$，即 $E^2+SE<2PE+SP$。移项得关于 $E$ 的二次不等式
$$E^2-(2P-S)E-SP<0.$$
该二次式开口向上，两根为
$$E_{\pm}=\frac{(2P-S)\pm\sqrt{(2P-S)^2+4SP}}{2}=\frac{(2P-S)\pm\sqrt{4P^2-4PS+S^2+4SP}}{2}=\frac{(2P-S)\pm\sqrt{4P^2+S^2}}{2},$$
即 $E_{+}=P-\tfrac S2+\tfrac{\sqrt{4P^2+S^2}}2$，$E_{-}=P-\tfrac S2-\tfrac{\sqrt{4P^2+S^2}}2<0$（因为 $\sqrt{4P^2+S^2}>S$）。不等式在两根之间成立，而 $E>0$，故等价于 $E<E_{+}$，即式 (9)。当 $S\to0$ 时 $E_+\to2P$，退化为参数条件 (10)；当 $S$ 增大时 $E_+$ 增大，说明序列越长，FWSA 在计算量上越"宽容"——因为 $S^2E$ 与 $S^2P$ 两项的差异相对于 $S^2$ 主项变小了。

**手算（Fig. 4 的配置 $S=32,P=32$）**：MAC 条件 $E<32-16+\sqrt{4\cdot32^2+32^2}/2=16+\sqrt{5120}/2=16+35.78=51.78\approx52$；参数条件 $E<64$。与【原文 Fig. 4 图注】"交点在 $E=52$ 与 $E=64$"一致。

**25% 参数节省的来源**【推导】：整个注意力块的权重为 $W_Q,W_K,W_V,W_{out}$ 共 $4HEP$。FWSA 用 $W^{*}$（$HE^2$）替换 $W_Q,W_K$（$2HEP$），总参数变为 $HE^2+2HEP$。节省比例
$$\frac{4HEP-(HE^2+2HEP)}{4HEP}=\frac{2P-E}{4P}=\frac12-\frac{E}{4P}.$$
当 $E=P$（EEGFormer、TR-Former）时为 $1/2-1/4=25\%$，即摘要的 25%。当 $E=2P$ 时为 0，这就是式 (10) 的物理含义。

**整块 MAC 的节省（与论文 11%/23% 对账）**【推演】：把 $V$ 投影、输出投影与 $\cdot V$（两方案相同，合计 $2SHPE+S^2PH$）加回去，每头总 MAC 为：MHSA $4SHPE+2S^2PH$，FWSA $3SHPE+S^2PH+SHE^2+S^2HE$。代入 EEGFormer：$751{,}680$ vs $668{,}736$，省 **11.0%**；TR-Former（$S=5$）：$22{,}080$ vs $16{,}960$，省 **23.2%**——与【原文 §V-D】"EEGFormer 11%、TR-Former 23%"一致，说明论文的百分比是按整块计算的。ECGFormer（$S=66,E=16,P=2$）按同一公式为 $25{,}872$ vs $99{,}528$（+285%），与论文的"+30%"不符；按式 (7) 只算 $Q,K$ 部分则为 +569%，也不符。论文的 30% 无法由式 (7) 复现【不确定事实】。无论如何 ECGFormer 不满足 $E<2P$（$16<4$ 为假），论文对该网络使用 MHSA 而非 FWSA【原文 §V-C】。

**边界与数值稳定**：$W^{*}$ 是两个权重矩阵的乘积，其元素幅度约放大 $P$ 倍，INT8 量化时需重新校准缩放因子；$E$ 越接近 $2P$，参数收益越小。

### 6.4 公式三：内存峰值与 DFT 的 L1 需求（式 12）

**问题**：为什么 DFT 能把峰值从 $O(HS^2)$ 降到 $O(HPS)$ 量级？

**LWT 的理论峰值**【推导】：对单头、INT8（每元素 1 字节），执行到 softmax 步时同时存活的张量有 $X$（$SE$）、$Q,K,V$（$3SP$）、$A$（$S^2$），峰值
$$\textit{Mem}_{\text{LWT}}\ge SE+3HSP+HS^2\quad(\text{多核并行时乘以并行头数}).$$

**DFT 的 L1 需求**【原文 式 (12)】：$\textit{Mem}_{\text{DFT}}(x)=(2P+S)x+2PS$，其中 $Px$ 为 Q 的 tile、$Sx$ 为 $A$ 的 tile、$Px$ 为 $M1$ 的输出 tile，$2PS$ 为"一个头的 Q 和 K"——按 §IV-E 的输入定义（K、V 与 Q 的 $x$ 行），这一项应为**一个头的 K 和 V**，本文按 K、V 理解【推导，原文疑似笔误】。

**手算一（ECGFormer，$S=66,E=16,P=2,H=8$）**：
- LWT：$X=1{,}056$，$Q,K,V=3\times1{,}056=3{,}168$，$A=8\times66^2=34{,}848$，合计 $39{,}072$ B ≈ 38.2 kB（Table IV：39.0 kB）。
- DFT 注意力步（8 头并行，每头 $x=1$）：每头 $(2\cdot2+66)\cdot1+2\cdot2\cdot66=70+264=334$ B，8 头 $2{,}672$ B ≈ 2.6 kB。
- DFT 后峰值转移到线性投影步：$X+Q+K+V=4{,}224$ B，加上输出与对齐约 6 kB（Table IV：6.3 kB）。
- 降幅：$39.0/6.3=\mathbf{6.19\times}$【原文摘要、Table IV】。

**手算二（EEGFormer，$S=81,E=P=32,H=8$）**：
- LWT：$X=2{,}592$，$Q,K,V=3\times20{,}736=62{,}208$，$A=8\times81^2=52{,}488$，合计 $117{,}288$ B ≈ 114.5 kB（Table IV 的 129.3 kB 还包含 DORY 的双缓冲分配与对齐，论文未给出逐项构成）。
- DFT 注意力步：K、V 全驻留 $2\times8\times32\times81=41{,}472$ B，加每头工作区 $145x$ B；若 8 头同时各取 $x=1$，共 $41{,}472+1{,}160=42{,}632$ B ≈ 41.6 kB。
- Table IV：DFT 峰值 97.1 kB，仅比 LWT 低 24%，因为 EEGFormer 的 $Q,K,V$（62 kB）本身就很大，峰值不再由 $A$ 单独决定。

**LWT 的逐步内存账（EEGFormer，本文推导）**【推演】：按"每一步结束时完整张量驻留 L2"的 LWT 语义列出各步末尾的存活张量：

| 步骤 | 新产出 | 存活张量（字节） | 步末合计 |
|---|---|---|---|
| 1 投影 $Q,K,V$ | $Q,K,V$ 各 20,736 | $X$ 2,592 + $Q,K,V$ 62,208 | 64,800 |
| 2 $QK^{\top}$（分数） | $A_f$ 52,488 | 64,800 + 52,488 | 117,288 |
| 3 softmax | $A$ 52,488（可原地覆盖 $A_f$） | 117,288 | 117,288 |
| 4 $\cdot V$ | $M1$ 20,736 | $Q,K,V,A,M1$ = 135,432（$X$ 已释放） | ≈135,432 |
| 5 输出投影 | $Y$ 2,592 | $M1,Y$，其余释放 | 23,328 |

理论峰值约 117–135 kB，取决于 $A_f$ 与 $A$ 能否原地覆盖、$X$ 何时释放；Table IV 的 129.3 kB 落在这个区间内，差额来自 DORY 的双缓冲与对齐。DFT 把第 2–4 步合并为"按 $x$ 行产出 $M1$"，存活张量只剩 $X$、$Q,K,V$ 与 $M1$ 的增量，因此峰值降到投影步量级（Table IV：97.1 kB）。

**边界**：当 $2PS\cdot(\text{并行头数})>\text{L1}$ 时，连 $x=1$ 都放不下，退回 LWT【原文 §IV-E】；TR-Former（$S=5$）的峰值发生在 Linear V 步，DFT 完全不降（Table IV：34.2 kB → 34.2 kB）。

### 6.5 公式四：TQT 再量化（式 11）

【原文 式 (11)】$\psi(x)=\max\bigl(2^{b-1},\min((x\cdot\epsilon_{mul})\gg\epsilon_{div},\,2^{b-1}-1)\bigr)$。【推导】整数 GEMM 的输出是 INT32，乘以 $\epsilon_{mul}$ 再右移 $\epsilon_{div}$ 位得到 INT8，并饱和到 $[-2^{b-1},2^{b-1}-1]$；缩放因子被约束为 2 的幂（$2^{\epsilon_{div}}$ 的倒数），便于移位；每个算子核都内嵌再量化，因此算子之间传递的都是 8 bit【原文 §IV-F】。本文按原文照录，式中的 $\max/\min$ 顺序（先 $\min$ 后 $\max$）在饱和语义下等价于先 $\max$ 后 $\min$。

## 7. 算法执行流程

### 7.1 整体流程与伪代码

【推导】按【原文 §IV-D、§IV-E、§IV-F】整理一个注意力块在 GAP9 上的执行：

```text
输入：X (S×E, INT8)，各头权重；DORY 生成的分块参数；核选择（MHSA 或 FWSA）
线性投影（每核负责 H/CORES 个头）:
    Q,K ← IRL(X, W_Qᵀ/W_Kᵀ)：循环 H→S→P→E，输出布局 HSP，内嵌再量化
    V   ← WRL(X, W_Vᵀ)：     循环 H→P→S→E，输出布局 HPS
    （FWSA 时改为 M2 ← IRL(X, W*ᵀ)，布局 HSE）
注意力（DFT，每头 K、V 驻留 L1；核在 H 或 S 上并行）:
    for q_tile in Q 的 x 行:
        A_tile = Matmul-Softmax(Q[q_tile], K)：循环 S→H→S，每产出一行即做整数 softmax
        M1[q_tile] = Matmul(A_tile, V)：循环 S→H→P，归约维为 A_tile 的列，输出平稳
        写回 M1 的 x 行到 L2（DMA 异步）
输出投影:  Y ← Linear-O(M1)：循环 S→E→H×P，归约维含 H 与 P，无需拼接
残差与 LayerNorm、FFN 由 DORY 的其余核处理
```

每一步的输入输出与开销：IRL/WRL 每个 MAC 读一个输入与一个权重，输出平稳使累加器留在寄存器；Matmul-Softmax 的归约维为 $P$，每行 $S$ 个元素各需 $P$ 个 MAC 再加一次 softmax；DFT 的 L1 占用由式 (12) 给出。

<div class="f09-figB">
<style>
.f09-figB{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f09-figB .f09-title{font-weight:bold;margin-bottom:4px;}
.f09-figB .f09-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f09-figB .f09-sw{display:inline-block;width:12px;height:12px;border:1px solid #777;border-radius:2px;vertical-align:-2px;margin:0 3px 0 10px;}
.f09-figB .f09-cols{display:flex;flex-wrap:wrap;gap:12px;align-items:stretch;}
.f09-figB .f09-panel{flex:1 1 300px;min-width:280px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;overflow-x:auto;}
.f09-figB .f09-h{font-weight:bold;font-size:12px;margin-bottom:6px;}
.f09-figB .f09-row{display:flex;align-items:center;gap:10px;flex-wrap:nowrap;margin:4px 0;}
.f09-figB .f09-g{display:inline-grid;gap:3px;flex:none;}
.f09-figB .f09-g span{display:block;width:34px;height:34px;line-height:34px;text-align:center;font-size:12px;border:1px solid #777;border-radius:3px;box-sizing:border-box;background:#eceff1;}
.f09-figB .f09-g span.f09-act{background:#ffe082;font-weight:bold;}
.f09-figB .f09-g span.f09-res{background:#e3f2fd;}
.f09-figB .f09-g span.f09-out{background:#c8e6c9;}
.f09-figB .f09-g span.f09-lwt{background:#ffe0b2;}
.f09-figB .f09-g span.f09-none{background:#fff;border-style:dashed;color:#999;}
.f09-figB .f09-g span.f09-hd{background:#fff;border:none;color:#555;width:auto;padding:0 4px;}
.f09-figB .f09-g span.f09-wide{width:60px;}
.f09-figB .f09-lab{font-size:11px;color:#333;line-height:1.3;white-space:nowrap;}
.f09-figB .f09-ar{color:#444;font-size:11px;padding:0 2px;white-space:nowrap;text-align:center;}
.f09-figB .f09-sub{font-size:11px;color:#555;margin-top:6px;}
.f09-figB .f09-note{font-size:12px;color:#333;margin-top:8px;border-top:1px dashed #bbb;padding-top:6px;}
</style>
<div class="f09-title">图 B（§7.1）：MHSA 的 S×S 注意力图按 Q 的 x 行切块——每个头内 K、V 常驻 L1，一个行块的 QKᵀ → softmax → AV 一次做完就产出 M1 的 x 行；跨头看，作业网格是"行块 × 头"</div>
<div class="f09-legend">色块图例：<span class="f09-sw" style="background:#ffe082;"></span>当前行块（x 行）的 Q 与其 A tile<span class="f09-sw" style="background:#e3f2fd;"></span>驻留 L1 的 K、V（整头）<span class="f09-sw" style="background:#c8e6c9;"></span>产出的 M1 的 x 行（写回 L2）<span class="f09-sw" style="background:#eceff1;"></span>尚待处理的行块<span class="f09-sw" style="background:#ffe0b2;"></span>LWT 物化的整张 A<span class="f09-sw" style="background:#fff;border-style:dashed;"></span>DFT 中不存在的部分。示例取 §7.2：S=4，P=2，x=2，每格 1 个元素。</div>
<div class="f09-cols">
<div class="f09-panel">
<div class="f09-h">① 一个头内：行块 0 的数据流（黄 → 蓝 → 绿）</div>
<div class="f09-row"><div><div class="f09-lab">Q（S×P）<br/>行块 0 = 第 0–1 行</div><div class="f09-g" style="grid-template-columns:repeat(2,34px);"><span class="f09-act"></span><span class="f09-act"></span><span class="f09-act"></span><span class="f09-act"></span><span></span><span></span><span></span><span></span></div><div class="f09-lab">行块 1 = 第 2–3 行（待处理）</div></div><div class="f09-ar">QKᵀ<br/>→</div><div><div class="f09-lab">A tile（x×S）<br/>Sx = 8 B，只在 L1</div><div class="f09-g" style="grid-template-columns:repeat(4,34px);"><span class="f09-act"></span><span class="f09-act"></span><span class="f09-act"></span><span class="f09-act"></span><span class="f09-act"></span><span class="f09-act"></span><span class="f09-act"></span><span class="f09-act"></span><span class="f09-none"></span><span class="f09-none"></span><span class="f09-none"></span><span class="f09-none"></span><span class="f09-none"></span><span class="f09-none"></span><span class="f09-none"></span><span class="f09-none"></span></div><div class="f09-lab">虚线格：A 的其余行不存在于 DFT</div></div><div class="f09-ar">逐行<br/>softmax<br/>→ ×V →</div><div><div class="f09-lab">M1 的 x 行（x×P）<br/>Px = 4 B → 写回 L2</div><div class="f09-g" style="grid-template-columns:repeat(2,34px);"><span class="f09-out"></span><span class="f09-out"></span><span class="f09-out"></span><span class="f09-out"></span><span class="f09-none"></span><span class="f09-none"></span><span class="f09-none"></span><span class="f09-none"></span></div><div class="f09-lab">行块 1 处理后才产出第 2–3 行</div></div></div>
<div class="f09-row"><div><div class="f09-lab">K（S×P）常驻 L1</div><div class="f09-g" style="grid-template-columns:repeat(2,34px);"><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span></div></div><div><div class="f09-lab">V（S×P）常驻 L1</div><div class="f09-g" style="grid-template-columns:repeat(2,34px);"><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span><span class="f09-res"></span></div></div><div class="f09-lab">K、V 共 2PS = 16 B<br/>= 式 (12) 的常驻项；<br/>行块处理完只丢弃 A tile，<br/>K、V 留给下一个行块</div></div>
</div>
<div class="f09-panel">
<div class="f09-h">② 跨头：作业网格 = 行块 × 头（H=8），每格一个 A tile</div>
<div class="f09-row"><div class="f09-g" style="grid-template-columns:repeat(9,34px);"><span class="f09-hd" style="width:34px;"></span><span class="f09-hd">头0</span><span class="f09-hd">头1</span><span class="f09-hd">头2</span><span class="f09-hd">头3</span><span class="f09-hd">头4</span><span class="f09-hd">头5</span><span class="f09-hd">头6</span><span class="f09-hd">头7</span><span class="f09-hd">行块 0</span><span class="f09-act"></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span class="f09-hd">行块 1</span><span></span><span></span><span></span><span></span><span></span><span></span><span></span><span></span></div></div>
<div class="f09-sub">每头各自驻留一份 K、V（2PS）；核在 H 或 S 维并行，行块在头内按 QKᵀ → softmax → AV 的顺序逐块处理（depth-first）。示例高亮：头 0 的行块 0。</div>
<div class="f09-h" style="margin-top:10px;">③ 对照：LWT 先物化整张 A（S×S）再做 softmax 与 ·V</div>
<div class="f09-row"><div class="f09-g" style="grid-template-columns:repeat(4,34px);"><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span><span class="f09-lwt"></span></div><div class="f09-lab">整张 A（S² = 16 B）落在 L2；<br/>LWT 峰值 = Q,K,V 24 B + A 16 B + M1 8 B = 48 B<br/>DFT 峰值 = 2PS + (2P+S)x = 16 + 8·2 = 32 B</div></div>
</div>
</div>
<div class="f09-note">要点：DFT 不改变任何一次乘加，只改变"A 的哪些部分同时活着"——同一时刻只有 x×S 的 A tile 存在，K、V 作为常驻项被所有行块复用；代价是 L1 必须放得下 2PS（整头的 K、V），放不下就退回 LWT。</div>
</div>

### 7.2 最小非平凡例子：DFT 下一个 tile 的 QKᵀ → softmax → AV 手推

【推演】取 $S=4$、$P=2$、$H=1$、$x=2$（省略 $1/\sqrt d$ 以便手算；实际核中由缩放因子吸收）：
$$Q=\begin{bmatrix}1&0\\0&1\\1&1\\2&1\end{bmatrix},\quad K=\begin{bmatrix}1&0\\0&1\\1&1\\1&0\end{bmatrix},\quad V=\begin{bmatrix}1&0\\0&1\\1&1\\2&0\end{bmatrix}.$$

**驻留**：K、V 全部进 L1（$2PS=16$ B）。

**Tile 1（Q 的第 0–1 行，$Px=4$ B）**：
1. $QK^{\top}$：第 0 行 $q_0=(1,0)$ 与四个键的点积为 $[1,0,1,1]$；第 1 行 $q_1=(0,1)$ 得 $[0,1,1,0]$。得到 $2\times4$ 的 $A$ tile（$Sx=8$ B）。
2. 逐行 softmax：第 0 行 $\exp=[2.718,1,2.718,2.718]$，和 $9.154$，权重 $[0.297,0.109,0.297,0.297]$；第 1 行 $\exp=[1,2.718,2.718,1]$，和 $7.436$，权重 $[0.134,0.366,0.366,0.134]$。
3. $\cdot V$：$M1[0]=0.297(1,0)+0.109(0,1)+0.297(1,1)+0.297(2,0)=(1.188,\,0.406)$；$M1[1]=0.134(1,0)+0.366(0,1)+0.366(1,1)+0.134(2,0)=(0.768,\,0.732)$。
4. 写回 $M1$ 的第 0–1 行（$Px=4$ B），**丢弃 $A$ tile**。

**Tile 2（第 2–3 行）**：分数 $[1,1,2,1]$ 与 $[2,1,3,2]$；权重 $[0.175,0.175,0.475,0.175]$ 与 $[0.196,0.072,0.535,0.196]$；$M1[2]=(1.000,\,0.650)$，$M1[3]=(1.124,\,0.607)$。

**内存对比**：DFT 峰值 $=2PS+(2P+S)x=16+8\cdot2=32$ B；LWT 需同时持有 $Q,K,V$（24 B）与整张 $A$（16 B）及 $M1$（8 B），共 48 B。在本例中 $S$ 很小，差距只有 1.5×；当 $S=66$、$P=2$ 时，$A$ 占 34.8 kB 而 K、V 只有 2.1 kB，差距即 6.19×。

**与 FlashAttention 的区别**【推导】：本文的 tile 拥有完整的 K、V，因此 softmax 的分母一次算准，不需要在线最大值/指数和的修正；FlashAttention 把 K、V 也分块，必须用在线 softmax。前者省计算、要求 K/V 驻留；后者省内存、多出重标定开销。

<div class="f09-figC">
<style>
.f09-figC{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f09-figC .f09-title{font-weight:bold;margin-bottom:4px;}
.f09-figC .f09-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f09-figC .f09-sw{display:inline-block;width:12px;height:12px;border:1px solid #777;border-radius:2px;vertical-align:-2px;margin:0 3px 0 10px;}
.f09-figC .f09-h{font-weight:bold;font-size:12px;margin:10px 0 4px;}
.f09-figC .f09-scroll{overflow-x:auto;padding-bottom:4px;}
.f09-figC .f09-cards{display:flex;gap:8px;align-items:stretch;}
.f09-figC .f09-card{flex:0 0 212px;border:1px solid #777;border-radius:4px;padding:6px 8px;font-size:12px;background:#eceff1;line-height:1.4;}
.f09-figC .f09-card.f09-act{background:#fffbe6;border-color:#c62828;}
.f09-figC .f09-card b{display:block;margin-bottom:4px;}
.f09-figC .f09-card ul{margin:0;padding-left:16px;}
.f09-figC .f09-g{display:inline-grid;gap:3px;margin:3px 0;}
.f09-figC .f09-g span{display:block;height:26px;line-height:26px;text-align:center;font-size:11px;border:1px solid #777;border-radius:3px;box-sizing:border-box;background:#ffe082;min-width:40px;padding:0 4px;white-space:nowrap;}
.f09-figC .f09-g span.f09-out{background:#c8e6c9;}
.f09-figC .f09-mem{margin-top:6px;font-size:11px;}
.f09-figC .f09-bar{display:flex;height:14px;border:1px solid #777;border-radius:3px;overflow:hidden;background:#fff;margin-top:2px;}
.f09-figC .f09-bar i{display:block;height:14px;}
.f09-figC .f09-peak{font-weight:bold;}
.f09-figC .f09-note{font-size:12px;color:#333;margin-top:8px;border-top:1px dashed #bbb;padding-top:6px;}
</style>
<div class="f09-title">图 C（§7.2）：DFT 下一个 tile 的 QKᵀ → softmax → AV 手推（S=4，P=2，H=1，x=2）——两个行块各 4 步，每步标出 L1 中同时存活的张量与占用变化</div>
<div class="f09-legend">L1 占用条图例：<span class="f09-sw" style="background:#e3f2fd;"></span>K、V 常驻 16 B（2PS）<span class="f09-sw" style="background:#ffe082;"></span>Q 的行块 4 B（Px）与 A tile 8 B（Sx）<span class="f09-sw" style="background:#c8e6c9;"></span>M1 的行块 4 B（Px）<span class="f09-sw" style="background:#fff;"></span>空闲。条全长 = 48 B（LWT 峰值），便于对照。</div>
<div class="f09-h">① Tile 1：Q 的第 0–1 行（行块 0）</div>
<div class="f09-scroll">
<div class="f09-cards">
<div class="f09-card f09-act"><b>1. QKᵀ（Matmul-Softmax 的前半）</b><ul><li>行 0：q₀=(1,0) 与四个键的点积 = <b>[1, 0, 1, 1]</b></li><li>行 1：q₁=(0,1) → <b>[0, 1, 1, 0]</b></li><li>得到 2×4 的 A tile（Sx = 8 B）</li></ul><div class="f09-g" style="grid-template-columns:repeat(4,40px);"><span>1</span><span>0</span><span>1</span><span>1</span><span>0</span><span>1</span><span>1</span><span>0</span></div><div class="f09-mem">L1：K、V 16 + Q 行块 4 + A tile 8 = <span class="f09-peak">28 B</span><div class="f09-bar"><i style="width:33.3%;background:#e3f2fd;"></i><i style="width:8.3%;background:#ffe082;"></i><i style="width:16.7%;background:#ffe082;opacity:0.6;"></i></div></div></div>
<div class="f09-card"><b>2. 逐行整数 softmax（行产出即做）</b><ul><li>行 0：exp = [2.718, 1, 2.718, 2.718]，和 9.154 → <b>[0.297, 0.109, 0.297, 0.297]</b></li><li>行 1：exp = [1, 2.718, 2.718, 1]，和 7.436 → <b>[0.134, 0.366, 0.366, 0.134]</b></li><li>分母一次算准：K、V 全在，无需在线修正</li></ul><div class="f09-mem">L1 不变：<span class="f09-peak">28 B</span>（A tile 原地更新）<div class="f09-bar"><i style="width:33.3%;background:#e3f2fd;"></i><i style="width:8.3%;background:#ffe082;"></i><i style="width:16.7%;background:#ffe082;opacity:0.6;"></i></div></div></div>
<div class="f09-card"><b>3. ·V（Matmul，输出平稳）</b><ul><li>M1[0] = 0.297(1,0) + 0.109(0,1) + 0.297(1,1) + 0.297(2,0) = <b>(1.188, 0.406)</b></li><li>M1[1] = 0.134(1,0) + 0.366(0,1) + 0.366(1,1) + 0.134(2,0) = <b>(0.768, 0.732)</b></li><li>M1 的行块 2×2（Px = 4 B）</li></ul><div class="f09-g" style="grid-template-columns:repeat(2,60px);"><span class="f09-out">1.188</span><span class="f09-out">0.406</span><span class="f09-out">0.768</span><span class="f09-out">0.732</span></div><div class="f09-mem">L1：28 + M1 行块 4 = <span class="f09-peak">32 B（DFT 峰值）</span><div class="f09-bar"><i style="width:33.3%;background:#e3f2fd;"></i><i style="width:8.3%;background:#ffe082;"></i><i style="width:16.7%;background:#ffe082;opacity:0.6;"></i><i style="width:8.3%;background:#c8e6c9;"></i></div></div></div>
<div class="f09-card"><b>4. 写回 L2，丢弃 A tile</b><ul><li>M1 的第 0–1 行（Px = 4 B）异步 DMA 写回 L2</li><li><b>丢弃 A tile</b>；K、V 留给行块 1</li><li>峰值 = 2PS + (2P+S)x = 16 + 8·2 = 32 B</li></ul><div class="f09-mem">L1 回落：K、V 16 B 常驻，其余释放<div class="f09-bar"><i style="width:33.3%;background:#e3f2fd;"></i></div></div></div>
</div>
</div>
<div class="f09-h">② Tile 2：Q 的第 2–3 行（行块 1），K、V 复用，L1 占用同样从 28 B 走到 32 B</div>
<div class="f09-scroll">
<div class="f09-cards">
<div class="f09-card"><b>1. QKᵀ</b><ul><li>行 2：q₂=(1,1) → <b>[1, 1, 2, 1]</b></li><li>行 3：q₃=(2,1) → <b>[2, 1, 3, 2]</b></li></ul><div class="f09-g" style="grid-template-columns:repeat(4,40px);"><span>1</span><span>1</span><span>2</span><span>1</span><span>2</span><span>1</span><span>3</span><span>2</span></div><div class="f09-mem">L1：<span class="f09-peak">28 B</span><div class="f09-bar"><i style="width:33.3%;background:#e3f2fd;"></i><i style="width:8.3%;background:#ffe082;"></i><i style="width:16.7%;background:#ffe082;opacity:0.6;"></i></div></div></div>
<div class="f09-card"><b>2. 逐行 softmax</b><ul><li>行 2 → <b>[0.175, 0.175, 0.475, 0.175]</b></li><li>行 3 → <b>[0.196, 0.072, 0.535, 0.196]</b></li></ul><div class="f09-mem">L1 不变：<span class="f09-peak">28 B</span><div class="f09-bar"><i style="width:33.3%;background:#e3f2fd;"></i><i style="width:8.3%;background:#ffe082;"></i><i style="width:16.7%;background:#ffe082;opacity:0.6;"></i></div></div></div>
<div class="f09-card"><b>3. ·V</b><ul><li>M1[2] = <b>(1.000, 0.650)</b></li><li>M1[3] = <b>(1.124, 0.607)</b></li></ul><div class="f09-g" style="grid-template-columns:repeat(2,60px);"><span class="f09-out">1.000</span><span class="f09-out">0.650</span><span class="f09-out">1.124</span><span class="f09-out">0.607</span></div><div class="f09-mem">L1：<span class="f09-peak">32 B</span><div class="f09-bar"><i style="width:33.3%;background:#e3f2fd;"></i><i style="width:8.3%;background:#ffe082;"></i><i style="width:16.7%;background:#ffe082;opacity:0.6;"></i><i style="width:8.3%;background:#c8e6c9;"></i></div></div></div>
<div class="f09-card"><b>4. 写回 L2</b><ul><li>M1 的第 2–3 行写回（4 B）</li><li>整张 M1（S×P）就位，A 从未完整存在</li></ul><div class="f09-mem">L1：K、V 16 B 可释放<div class="f09-bar"><i style="width:33.3%;background:#e3f2fd;"></i></div></div></div>
</div>
</div>
<div class="f09-note">要点：两个行块的峰值都停在 32 B = 2PS + (2P+S)x，而 LWT 要同时持有 Q、K、V（24 B）、整张 A（16 B）与 M1（8 B）共 48 B；本例 S 很小差距只有 1.5×，当 S=66、P=2 时 A 占 34.8 kB 而 K、V 只有 2.1 kB，差距就是 6.19×。与 FlashAttention 的区别：这里 K、V 整头驻留，softmax 分母一次算准，不需要在线最大值 / 指数和修正。</div>
</div>

### 7.3 最小非平凡例子：FWSA 的两段 GEMM 手推

【推演】沿用上例的 $X=Q$（$S=4,E=2$），设 $W_Q=\begin{bmatrix}1&0\\0&1\end{bmatrix}$、$W_K=\begin{bmatrix}1&0\\0&1\end{bmatrix}$（即恒等），则 $W^{*}=W_QW_K^{\top}=I$，$M2=XW^{*}=X$，$A=\phi(M2X^{\top})$ 与上例的分数矩阵相同——验证了等价性。换成非平凡的 $W_Q=\begin{bmatrix}1&1\\0&1\end{bmatrix}$、$W_K=\begin{bmatrix}2&0\\1&1\end{bmatrix}$：$W^{*}=W_QW_K^{\top}=\begin{bmatrix}2&2\\0&1\end{bmatrix}$。在线计算：先 $M2=XW^{*}$（每行 4 次 MAC，共 16 次），再 $M2X^{\top}$（每元素 2 次 MAC，共 32 次），合计 48 次；传统路径：$Q=XW_Q$（16 次）、$K=XW_K$（16 次）、$QK^{\top}$（32 次），合计 64 次。本例 $E=P$，$Q,K$ 投影的 32 次 MAC 被一次 16 次的 $XW^{*}$ 取代，省 25%；参数从 $2PE=8$ 降到 $E^2=4$，省 50%（仅 Q、K 部分）。

### 7.4 DORY 生成的双缓冲代码逐行解读（Fig. 5）

【原文 Fig. 5】对比了两个平台生成的代码。ARM/DumpO 只有一行核调用 `kernel(X, Y, kernel_params)`，因为 Cortex-M 有硬件缓存，分块交给缓存；GAP9/DORY 则生成了一个带双缓冲的 tile 循环。【推导】逐行解读 DORY 的伪代码：

```text
for i = 0 .. Ntile-1:
    DMA_wait(L1X_next); swap(L1X_next, L1X_current);   # 等下一块输入到达，切换"下一块/当前块"
    DMA_transfer_async(L1X_next <- L2X[i]);            # 立刻发起再下一块的预取
    Kernel(L1X_current, L1Y_current, kernel_params);   # 在当前块上计算，与预取重叠
    DMA_wait(L1Y_previous); swap(L1X_current, L1X_previous);  # 等上一块输出写回完成，回收其 L1
    DMA_transfer_async(L2Y[i] <- L1Y_previous);        # 异步写回上一块输出，与下一轮计算重叠
```

关键点有三：(1) 输入与输出各有两块 L1 缓冲（`next/current`、`current/previous`），因此 L1 需求是单块的约两倍——这也是 Table IV 的内存峰值高于第 6.4 节理论值的原因；(2) `swap` 的技巧在于让"刚写完的输出块"在下一轮变成"输入块"，减少了缓冲数量；(3) 核在每个 tile 上是输出平稳的，所以 `L1Y` 不需要 INT32 部分和。DFT 改变的只是"哪些算子被合并进同一个 `Kernel`"，双缓冲的外壳不变。

### 7.5 整数 softmax 的计算要点

【原文 §IV-C、§IV-F】本文用 I-BERT 的整数 softmax/GELU/LayerNorm【引用 45】，每个核内嵌再量化。【推导】整数 softmax 要解决两个非整数运算：指数与除法。I-BERT 的做法是用整数多项式近似指数，并用整数算术实现除法（具体阶数与迭代方式以 I-BERT 原文为准，本文未逐项核对）。在 Matmul-Softmax 核中，softmax 的输入是一行 $QK^{\top}$ 的 INT32 结果：先减去行最大值以保证数值稳定（式 (3) 的 $\max$ 项在整数下同样必要），再对每个元素做多项式求值、累加分母，最后做整数除法与再量化得到 INT8 的 $A$ 行。这一步的开销随 $S$ 线性增长，且完全不含 MAC——这正是第 4.2 节"softmax 不计 MAC 却计入延迟"的实现层原因。

### 7.6 DORY 中的分块决策：DFT 改变了什么

【原文 §IV-D、§IV-E】【推导】DORY 的基本单位是"计算步"：一个计算步在 tiled 输出重建为完整输出张量时结束；每个计算步独立做 tile 尺寸的约束优化（最大化 L1 利用率等启发式），并配一组双缓冲。LWT 下一个注意力块至少包含"投影""$QK^{\top}$""softmax""$\cdot V$""输出投影"等计算步，每一步结束时完整的中间张量（包括 $A$）落在 L2。【原文 §V-D】指出 DFT 把计算步数量减少了一个——因为两个 GEMM 与 softmax 被合并成同一个 tile 循环，只重建 $M1$。代价是约束更紧：合并后的计算步必须同时满足三个算子的 L1 需求（式 12），可行的 tile 空间比任一单独算子都小；这正是【原文 §IV-E】所说"层越多，搜索空间越受限"。论文的处理方式是手工指定这一个 DFT 模式（两个 GEMM + softmax），而不是自动搜索所有层的组合——这是一个务实的工程取舍：自动搜索 depth-first 空间（如 DeFiNES）仍留给未来工作。

## 8. 深入工程实现

### 8.1 九维分析表

| 维度 | 论文实现【原文】 | 说明 |
|---|---|---|
| 数据布局 | WRL 输出 $HPS$，IRL 输出 $HSP$，Matmul-Softmax 输出 $SHS$（头与序列交错，避免拼接），FWSA 的 $M2$ 为 $HSE$【§IV-F2、§IV-F3、§IV-F4】 | 布局由下游核决定，上游直接按该布局产出 |
| 循环结构 | WRL $H\to P\to S\to E$；IRL $H\to S\to P\to E$；Linear-O $S\to E\to H\times P$；Matmul-Softmax $S\to H\to S$（归约 $P$）；Matmul $S\to H\to P$（归约 $S$）【§IV-F】 | 内层用 `sdot4`（4 MAC/指令），$4\times2$ 展开产生 8 个累加器【§IV-F2、Fig. 8】 |
| 内存层次 | GAP9：每核 L1 128 kB，L2 1.5 MB，两级 DMA；STM32H7：1 MB RAM + 64 kB 快速内存 + 缓存 + DMA；STM32L4：无缓存，常量放 Flash【§II-B、§V-A】 | DFT 工作区在 L1；LWT 的中间张量在 L2 |
| 数据搬运 | DORY 生成双缓冲 DMA（Fig. 5）：异步预取下一个输入 tile、异步写回上一个输出 tile【§IV-D】 | 搬运算子（转置/拼接）被布局定制消灭 |
| 数据复用 | IRL：每次 $S$ 循环一个输入样本乘整个权重头；WRL：每次 $P$ 循环整个输入乘一个权重样本；输出平稳，部分和驻留寄存器【§IV-F2】 | 寄存器分配：8 累加器 + 4 输入 + 4 权重；增至 16 累加器会溢出【§IV-F2】 |
| 调度 | DORY 做层间分块（约束优化 + 启发式），本文加入 DFT 与多跳连支持；DumpO 为 ARM 生成直接调用核的代码【§IV-D】 | L1 放不下时退回 LWT |
| 并行 | 优先在 $H$ 上并行（各头独立、无竞争）；核被 $H$ 分块时改在最外层非 $H$ 维并行【§IV-F1】 | 1→8 核提速 7.84–7.87× vs PULP-NN 2.75×【§V-B2】 |
| 编译实现 | QuantLib 把 ONNX 的算子替换为整数版本（含 I-BERT 的 softmax/GELU/LN），加再量化节点，导出给 DORY/DumpO；FWSA 是 QuantLib 之前的可选图变换（Fig. 2）【§IV-A、§IV-C】 | 图级 pass：替换节点、插入再量化、匹配核布局 |
| 正确性 | QAT 校准量化参数；测试目录含 GoldenModel 与 `compareOutput.py`（见 8.2） | 论文正文未报告量化后精度数字 |

### 8.2 官方源码结构（已核对目录，未逐行阅读）

【原文 §I、§VI】代码开源于 https://github.com/pulp-platform/pulp-transformer。撰写本文时通过 GitHub API 核对了目录结构（2026-12-23）：

```text
pulp-transformer/
├── Kernel/
│   ├── includes/
│   └── src/
│       ├── iSoftmax.c            # 整数 softmax（I-BERT 风格）
│       ├── gelu.c  layerNorm.c  bnEmbedding.c
│       ├── linearQK_4x2_H.c      # IRL：Q/K 投影（HSP 布局）
│       ├── linearV_4x2_H.c       # WRL：V 投影（HPS 布局）
│       ├── linearO_4x2_H.c       # 输出投影（归约 H×P）
│       ├── matmulSoftmax_4x2_H.c / _S.c        # QKᵀ + softmax，两种并行维
│       ├── matmul_4x2_H.c / _S.c               # softmax(A)·V
│       ├── matmulSoftmax_FWA_v1.c / _v2.c / _v3_H.c / _v3_S.c   # FWSA 核
│       └── pulp_nn_linear_i8_i8_i8.c / _u8_i8_i8.c
├── Test/
│   ├── GoldenModel/  Helpers/  TestTemplate/
│   ├── generateIoAndTemplate.py  kernelTest.sh  testConfig.yml
│   └── compareOutput.py  extractProfilingData.py
└── Legacy/
```

【推演】文件名与论文的对应关系：`linearQK` 对应 §IV-F2 的 IRL，`linearV` 对应 WRL，`matmulSoftmax` 对融合 softmax 的 $QK^{\top}$ 核，`_H`/`_S` 后缀对应"在 $H$ 还是 $S$ 上并行"的两种变体，`FWA` 即 Fused-Weight Attention，`4x2` 对应 §IV-F2 的 $4\times2$ 循环展开窗口。复现路径建议：先跑 `Test/kernelTest.sh`（配合 `GoldenModel` 比对），再用 `extractProfilingData.py` 读取性能计数器；本文未逐行阅读源码，函数级调用链以仓库为准。

**QuantLib 的图变换流程**【原文 §IV-C、§IV-D】【推导】：QuantLib 分三步把浮点 ONNX 图变成整数 ONNX 图：(1) 逐节点替换——MatMul/Conv/Gemm 换成整数核对应的节点，softmax/GELU/LayerNorm 换成 I-BERT 的整数版本；(2) 插入再量化节点——凡是输出不是 8 bit 的算子（如整数 GEMM 的 INT32 输出）后面加一个 TQT 量化节点，本文的核把这一步内嵌进核内，因此部署框架在匹配到这些核时可以把再量化节点吸收掉；(3) 导出——新增的导出模块把图整理成 DORY 或 DumpO 能解析的格式。FWSA 发生在 QuantLib **之前**（Fig. 2）：先在浮点图上把 `Linear-Q`、`Linear-K` 与随后的 `MatMul` 三个节点替换成"$XW^{*}$ + `MatMul`"两个节点，$W^{*}$ 在浮点下算好，再被 QuantLib 量化。因此 FWSA 对 QuantLib 与部署框架是"透明"的——它们只看到一个形状不同的 Linear。

### 8.3 教学参考实现（Python，非生产级）

【推演】以下代码演示 DFT 的按行分块与 LWT 的等价性，并给出式 (12) 的内存核算：

```python
import numpy as np

def softmax_rows(a):
    m = a.max(axis=-1, keepdims=True)
    e = np.exp(a - m)
    return e / e.sum(axis=-1, keepdims=True)

def attention_lwt(Q, K, V):
    A = softmax_rows(Q @ K.T)          # 整张 S×S 物化
    return A @ V

def attention_dft(Q, K, V, x):
    S, P = Q.shape
    out = np.empty((S, P))
    for i in range(0, S, x):           # K、V 全驻留，按 Q 的 x 行分块
        q = Q[i:i + x]
        a = softmax_rows(q @ K.T)      # x×S tile，用完即弃
        out[i:i + x] = a @ V           # 输出平稳：直接写 M1 的 x 行
    return out

def mem_dft(S, P, x):                  # 式 (12)，单头，INT8
    return (2 * P + S) * x + 2 * P * S
```

验证：随机 $Q,K,V$（$S=17,P=3$）下 `attention_dft(..., x=4)` 与 `attention_lwt` 的结果在浮点误差内一致；`mem_dft(66, 2, 1) = 334` 字节与第 6.4 节一致。

## 9. 性能模型与收益来源

【推导】沿用 $T_{\text{compute}}=F/P_{\text{effective}}$、$T_{\text{memory}}=Q/BW_{\text{effective}}$。GAP9 的 L1–L2 DMA 峰值带宽按原文为"2 GB"（单位疑为 GB/s，论文写作 $2\,\mathrm{GB}$）【原文 §II-B2】；在双缓冲下，输入预取与输出写回与计算重叠，$T\approx\max(T_{\text{compute}},T_{\text{memory}})$。

- **为什么 DFT 不降延迟**【原文 §V-C】：对这三个网络，L2 足够大，传输完全被计算掩盖，减少传输量不改变 $\max$ 的结果；DFT 的价值在于内存峰值（多网络共存时关键）。
- **为什么算子库降延迟**：消灭搬运算子减少 $Q$ 与串行段；融合 softmax 消除同步；输出平稳与循环展开提高 $P_{\text{effective}}$（MAC/cycle）。Table V 中 GAP9 的 MAC/cycle 从 PULP-NN 的 1.03/0.06/1.85 提高到 5.94/0.37/5.19。
- **为什么 FWSA 降延迟**：减少 GEMM 次数（$F$ 下降）并把归约维从 $P$ 改为 $E$，对 $P$ 很小的网络提升 SIMD 利用率——ECGFormer 的周期只增加 3% 而不是 MAC 推算的 30%【原文 §V-D】。
- **softmax 的地位**：不计入 $F$ 却计入 $T$，是"用 MAC 衡量效率"失真的来源；$S$ 越大越严重。

**MACs/cycle 的交叉验证**【推演】：Table V 给出每个块的 MACs/cycle 与周期数，二者相乘可反推"核实际执行的 MAC 数"，再与第 6 节的理论值比较：TR-Former $5.19\times34\text{K}\approx176\text{K}$，理论 FWSA 块 $16{,}960\times8=135{,}680$、MHSA 块 $176{,}640$——与 MHSA 吻合，说明 Table V 中 TR-Former 的 MAC 数是按等价的 MHSA 统计的（核走的是 FWSA 路径但 MAC 按 MHSA 计）；ECGFormer $0.37\times553\text{K}\approx205\text{K}$，理论 MHSA 块 $25{,}872\times8=207{,}000$，吻合；EEGFormer $5.94\times1.01\text{M}\approx5.99\text{M}$，理论 FWSA 块 5.35 MMAC，比值 1.12，差额对应 softmax、LayerNorm 等不计入 MAC 的周期。这组交叉验证说明论文的效率指标口径一致，也提醒读者：**GMAC/s 与 GMAC/s/W 都是按"等价 MHSA 的 MAC 数"计算的**，FWSA 实际执行的 MAC 更少，因此其真实硬件利用率比指标显示的更高。

**三个网络的传输/计算比**【推演】：按 LWT 语义估算各注意力块的 L1↔L2 流量与传输时间（按原文的 DMA 带宽量级 2 GB/s）：EEGFormer 的流量为 $X$ 2.6 kB + $Q,K,V$ 62.2 kB + $A$ 的写回与读回 104.9 kB + $M1$ 20.7 kB + $Y$ 2.6 kB ≈ 189 kB，传输约 95 µs，而 Table V 的计算时间为 2.84 ms，占比 3.5%；ECGFormer 约 76 kB（$A$ 的往返占 92%）→ 38 µs，计算 1.49 ms，占比 2.5%；TR-Former 约 6 kB → 3 µs，计算 92 µs，占比 3%。三个网络的传输都被计算掩盖，与【原文 §V-C】"DFT 只减少 L2 内存消耗，不改善延迟"的结论一致：DFT 省掉 $A$ 的往返（EEGFormer 约 102 kB，51 µs）后，$\max(T_{\text{compute}},T_{\text{memory}})$ 仍由计算决定。只有当 $S$ 更大（$A$ 的流量按 $S^2$ 增长）或多个网络共享 L2 时，DFT 才会转化为延迟或容量收益；而 ECGFormer 的 $A$ 往返占比最高，正是它从 DFT 获益最大（峰值 −84%）的原因——DFT 省掉的是**容量**，容量在这里恰好是瓶颈。

【推演】用 Table V 的 EEGFormer 数据做一致性检查：GAP9 上 $1.01$ M 周期 @370 MHz = 2.73 ms，论文报告 2.84 ms（含循环与同步开销）；能耗 136 µJ 对应平均功率 $136\ \mu\text{J}/2.84\ \text{ms}=47.9$ mW，与 50 mW 的配置一致。STM32H7：$13.6$ M 周期 @480 MHz = 28.3 ms，能耗 $662.98\ \mu\text{J}$ 对应 234 mW，与 §II-B 的功耗一致。

<div class="f09-figD">
<style>
.f09-figD{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f09-figD .f09-title{font-weight:bold;margin-bottom:4px;}
.f09-figD .f09-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f09-figD .f09-sw{display:inline-block;width:12px;height:12px;border:1px solid #777;border-radius:2px;vertical-align:-2px;margin:0 3px 0 10px;}
.f09-figD svg{display:block;width:100%;max-width:680px;height:auto;}
.f09-figD .f09-note{font-size:12px;color:#333;margin-top:8px;border-top:1px dashed #bbb;padding-top:6px;}
</style>
<div class="f09-title">图 D（§9）：三个网络的注意力块内存峰值（LWT vs DFT，Table IV）与 FWSA 的参数节省（E = P 时 25%）</div>
<div class="f09-legend">色块图例：<span class="f09-sw" style="background:#ffe0b2;"></span>基线：LWT（整张 A 物化）/ MHSA 权重 4HEP<span class="f09-sw" style="background:#c8e6c9;"></span>本文：DFT（只存 x×S 的 A tile）/ FWSA 权重 HE² + 2HEP。条长按 kB 与参数比例等比例。</div>
<svg viewBox="0 0 680 290" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="内存峰值与参数节省对比">
<defs>
<marker id="f09-arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L7,3 z" fill="#555"/></marker>
</defs>
<text x="10" y="20" font-size="13" font-weight="bold" fill="#222">① 注意力块内存峰值（kB，Table IV）：条长按 kB 等比例</text>
<text x="10" y="60" font-size="12" font-weight="bold" fill="#222">ECGFormer</text>
<text x="10" y="75" font-size="11" fill="#555">S=66, P=2</text>
<text x="125" y="60" font-size="11" text-anchor="end" fill="#555">LWT</text>
<rect x="130" y="46" width="162.9" height="16" fill="#ffe0b2" stroke="#777"/>
<text x="297" y="59" font-size="11" fill="#222">39.0 kB</text>
<text x="125" y="82" font-size="11" text-anchor="end" fill="#555">DFT</text>
<rect x="130" y="68" width="26.3" height="16" fill="#c8e6c9" stroke="#777"/>
<text x="161" y="81" font-size="11" fill="#222">6.3 kB</text>
<text x="330" y="74" font-size="12" font-weight="bold" fill="#2e7d32">−84%（6.19×）</text>
<text x="10" y="118" font-size="12" font-weight="bold" fill="#222">EEGFormer</text>
<text x="10" y="133" font-size="11" fill="#555">S=81, P=32</text>
<text x="125" y="118" font-size="11" text-anchor="end" fill="#555">LWT</text>
<rect x="130" y="104" width="540" height="16" fill="#ffe0b2" stroke="#777"/>
<text x="640" y="117" font-size="11" fill="#222">129.3 kB</text>
<text x="125" y="140" font-size="11" text-anchor="end" fill="#555">DFT</text>
<rect x="130" y="126" width="405.5" height="16" fill="#c8e6c9" stroke="#777"/>
<text x="540" y="139" font-size="11" fill="#222">97.1 kB</text>
<text x="330" y="132" font-size="12" font-weight="bold" fill="#2e7d32">−24%</text>
<text x="10" y="176" font-size="12" font-weight="bold" fill="#222">TR-Former</text>
<text x="10" y="191" font-size="11" fill="#555">S=5</text>
<text x="125" y="176" font-size="11" text-anchor="end" fill="#555">LWT</text>
<rect x="130" y="162" width="142.8" height="16" fill="#ffe0b2" stroke="#777"/>
<text x="277" y="175" font-size="11" fill="#222">34.2 kB</text>
<text x="125" y="198" font-size="11" text-anchor="end" fill="#555">DFT</text>
<rect x="130" y="184" width="142.8" height="16" fill="#c8e6c9" stroke="#777"/>
<text x="277" y="197" font-size="11" fill="#222">34.2 kB</text>
<text x="330" y="190" font-size="12" font-weight="bold" fill="#555">不变（峰值在 Linear V 步）</text>
<line x1="130" y1="212" x2="675" y2="212" stroke="#555" marker-end="url(#f09-arr)"/>
<text x="10" y="212" font-size="10" fill="#555">kB</text>
<text x="10" y="242" font-size="13" font-weight="bold" fill="#222">② FWSA 的参数：注意力块权重从 4HEP 降到 HE² + 2HEP（E = P 时）</text>
<text x="125" y="262" font-size="11" text-anchor="end" fill="#555">MHSA</text>
<rect x="130" y="248" width="300" height="16" fill="#ffe0b2" stroke="#777"/>
<text x="435" y="261" font-size="11" fill="#222">4HEP（W_Q, W_K, W_V, W_out）= 100%</text>
<text x="125" y="284" font-size="11" text-anchor="end" fill="#555">FWSA</text>
<rect x="130" y="270" width="225" height="16" fill="#c8e6c9" stroke="#777"/>
<text x="360" y="283" font-size="11" fill="#222">HE² + 2HEP（W*, W_V, W_out）= 75% → 省 25%</text>
</svg>
<div class="f09-note">要点：DFT 省的是"峰值内存"而不是延迟——ECGFormer 的 A（34.8 kB）远大于 K、V（2.1 kB），所以峰值从 39.0 kB 压到 6.3 kB（6.19×）；EEGFormer 的 Q、K、V 本身就有 62 kB，只降 24%；TR-Former 的峰值发生在 Linear V 步，DFT 完全不起作用。FWSA 的 25% 来自用 W*（HE²）替换 W_Q、W_K（2HEP），前提是 E &lt; 2P。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 输入尺寸扫描【原文 §V-B1、Fig. 10–11】 | GAP9（GVSoC 扩大 L1 以排除搬运）、STM32H7；$H=8$/1 | — | $S$ 增大效率下降；softmax 占比随 $S$ 从 16 到 128 增 3.3×；$E\|P$ 从 16 到 128（$S=128$）效率提高 4.7×（GAP9），H7 在 $S=64$ 时 1.72× | softmax 与归约维长度决定效率 | 位图，仅引用正文数值 |
| 与 SotA 库的吞吐对比【原文 §V-B1、Fig. 12】 | GAP9 / STM32H7 | PULP-NN / CMSIS-NN | GAP9：MHSA 4.04×、FWSA 4.53×；H7：3.28×、4.45× | 核心优势来自布局、并行与 softmax 融合 | 各尺寸平均 |
| 并行扩展【原文 §V-B2、Fig. 13】 | GAP9，1/2/4/8 核，$S=E=P=64,H=8$ | PULP-NN | 1→8 核：PULP-NN 2.75×，FWSA 7.87×，MHSA 7.84× | 消除串行段与同步 | — |
| 端到端【原文 Table III】 | GAP9，370 MHz/50 mW 与 230 MHz/20 mW | — | EEG/ECG/TR：9.42/2.85/5.49 ms，460/120/315 µJ；省能配置 13.76/4.28/8.52 ms，310/90/207 µJ | 满足实时约束 | 仅 GAP9；热启动 |
| 消融【原文 §V-D、Table IV】 | GAP9 | LWT + MHSA | DFT 峰值：EEG 129.3→97.1 kB，ECG 39.0→6.3 kB，TR 不变；FWSA：TR 峰值 34.2→24.9 kB，周期 EEG −6%、TR −35%、ECG +3% | 两项优化各司其职 | 仅内存与周期 |
| SotA 对比【原文 §V-E、Table V】 | GAP9 / STM32L4 / STM32H7 | PULP-NN / CMSIS-NN | 周期平均加速 4.80× / 1.57× / 2.43×；GAP9 能耗最多省 5.1×（EEG），ARM 最多 2.9×（H7 TR） | 跨 ISA 有效 | 基线为作者用通用核拼装 |

### 10.1 摘要与 Table V 的口径核对

【原文 摘要】"相对 CMSIS-NN（ARM）与 PULP-NN（RISC-V）分别平均降低延迟 4.79× 与 2.0×"。按 Table V 的周期数计算：GAP9（基线 PULP-NN）三任务加速为 $5.85/1.01=5.79$、$3.21/0.553=5.80$、$95/34=2.79$，平均 **4.80×**；STM32L4 与 STM32H7（基线 CMSIS-NN）平均分别为 1.57× 与 2.43×，二者再平均为 **2.0×**。因此 4.79× 对应的是 **PULP-NN/GAP9**，2.0× 对应的是 **CMSIS-NN/ARM**，摘要中的"respectively"把两个库名的对应关系写反了。本文以 Table V 与 §V-E 的文字（"4.80×、1.57×、2.43×"）为准。

### 10.2 其他口径

- 测量方法：GAP9 用内部性能计数器测周期，PPK2 以 100 kHz 采样测功耗（含集群、fabric 控制器、片外 RAM 与 Flash），热启动；STM32 用硬件计数器测周期，功耗取"相同负载下测得的常数"估算能量【原文 §V-A】。
- 基线构造：用 PULP-NN/CMSIS-NN 的优化 Linear 核加外层循环、搬运算子与 I-BERT 整数 softmax 拼出注意力【原文 §V-E】——这是"用通用库能做到的最好"，不是专门优化过的注意力核。
- 精度：正文未报告量化或 FWSA 后的精度数字，只说明使用 QAT【原文 §IV-C】。
- 端到端延迟与周期数的关系：Table III 的 EEGFormer 3.33 M 周期 @370 MHz 为 9.0 ms，报告 9.42 ms；差异来自周期计数未覆盖的部分开销（论文未说明）。

### 10.3 按平台看"最大的收益来自哪里"

【原文 §V-E】【推导】三个平台上收益最大的注意力块各不相同，这本身就是一条证据——说明优势来自"按形状定制"而非某一处通用加速：

| 平台 | 收益最大的块 | 倍数 | 原因（按原文） |
|---|---|---|---|
| GAP9（9 核） | EEGFormer（$S=81,P=32$） | 5.80× | 可在 $P$ 维充分用 SIMD，并在 $S$ 维并行；PULP-NN 的 softmax 与搬运由 CORE 0 串行 |
| STM32L4（单核 M4） | ECGFormer（$P=2$） | 1.73× | 通用核在 $P=2$ 时 SIMD 失效；本文核靠循环重排仍保持数据复用 |
| STM32H7（单核 M7） | TR-Former（$S=5$） | 2.91× | 通用核在 $S=5$ 时并行度不足；本文核的搬运融合与复用不受 $S$ 影响 |

能效方面（Table V）：GAP9 上本文核为 46.09/3.63/58.51 GMAC/s/W（EEG/ECG/TR），PULP-NN 为 8.88/0.66/15.60；STM32H7 上为 9.07/2.04/11.89，CMSIS-NN 为 3.38/1.24/4.08。ECGFormer 在所有平台上都是最低效的块，因为 $P=2$ 使归约维过短——这是形状问题而非实现问题，也解释了为什么 FWSA 把归约维从 $P=2$ 改为 $E=16$ 后，ECGFormer 的周期只增加 3% 而不是 MAC 公式预测的更多【原文 §V-D】。

## 11. 局限性与反例

【推导】【推演】
1. **DFT 要求 K、V 驻留**：$\textit{Mem}_{\text{DFT}}$ 随 $H\cdot P\cdot S$ 增长；$S$ 大、$H\cdot P$ 大的模型在 128 kB 的 L1 上放不下，只能退回 LWT 或引入在线 softmax（本文未做）。
2. **DFT 不降延迟**：只在传输未被掩盖时才能转化为延迟收益；GAP9 上三个网络都不满足这一条件。
3. **FWSA 的适用区**：$E\ge2P$ 时参数不省，$E$ 大时 MAC 反而增加；ECGFormer 不满足条件，论文对其未用 FWSA。
4. **量化与精度**：$W^{*}$ 的动态范围与原权重不同，必须 QAT；正文无精度数据。
5. **极端形状**：$P=2$ 使以 $P$ 为内层的 GEMM 无法用 SIMD；$S=5$ 使并行度不足。本文的核缓解但未消除这些问题（ECGFormer 的 MAC/cycle 仅 0.37）。
6. **平台范围**：不含 Helium（M55/M85）与单核 RISC-V；未用 NE16。
7. **FWSA 的边界**：当 $E=2P$ 时参数节省为零，而式 (9) 在 $E=2P$ 处是否成立取决于 $S$：代入 $E=2P$ 得 $2P<P-\tfrac S2+\tfrac{\sqrt{4P^2+S^2}}2\Leftrightarrow 2P+S<\sqrt{4P^2+S^2}$，两边平方得 $4P^2+4PS+S^2<4P^2+S^2$，不成立。因此在参数收益归零的点，计算量已经**增加**，FWSA 的可用区应取两个条件的交集。
8. **DFT 的收益口径是"容量"而非"带宽"**：【原文 §V-D】明确指出，在目标检测等场景里多个网络常驻同一平台，降低单个网络的内存峰值才至关重要。读者若把 DFT 当作带宽优化来评估，会得到"无效"的结论；正确的评价指标是 L2 峰值占用与"同一 L2 下可并存的网络数"。另外，论文选择 INT8 而非 4 bit 的理由是缺少 4 bit SIMD 支持、执行效率反而下降【原文 §IV-G】，这也意味着所有内存数字都对应 INT8。

**可验证的反例**：取 $S=512$、$P=64$、$H=8$、INT8，K、V 全驻留需 $2HPS=524{,}288$ 字节，超过 GAP9 每核 L1（128 kB）——即使 $x=1$ 也放不下，DFT 必须退回 LWT，峰值回到 $HS^2=2$ MB 量级，超过 L2 的 1.5 MB。**验证方法**：用第 8.3 节的 `mem_dft` 与 $\textit{Mem}_{\text{LWT}}$ 公式分别计算，并在 GVSoC 上尝试分配；预期分配失败。此情形下正确的替代方案是 FlashAttention 式 K/V 分块 + 在线 softmax，这正是本文为省计算而放弃的路径。

## 12. 面向端侧 AI 编译器的工程迁移

### 12.1 迁移判断

【推演】本文的三项创新都在"编译器 + 运行时"层面，对小算力 NPU 的迁移价值很高：(1) 布局定制与搬运消灭对应图优化里的布局推断与 transpose 消除；(2) DFT 对应 attention 算子的行级 Tile 与 K/V 驻留规划；(3) FWSA 对应一个带量化重校准的图改写 pass。不能照搬的是其"无缓存 + 软件管理 L1"的 DMA 双缓冲代码形态——NPU 有自己的片上 Buffer 与搬运引擎。

### 12.2 迁移对照表

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 布局定制（$HPS$/$HSP$/$SHS$）消灭 transpose/concat | ViT 块中 reshape/transpose 算子多、占用 Vector 单元 | 让上游算子直接按下游布局输出；拼接通过归约维吸收 | NPU 的 Cube/Vector 单元各有固定布局（如 ND/NZ） | 图优化 pass：布局推断 + transpose 消除；算子支持多输出布局 | 算子数、Vector 周期、精度 |
| Matmul-Softmax 融合 | softmax 作为独立算子需读写 $A$ | softmax 作为 $QK^{\top}$ 的 epilogue，按行触发 | NPU 的 softmax 通常已是融合算子（FusedInferAttention） | 确认融合路径对 $S$ 小、$H$ 小的形状是否高效 | softmax 占比、DDR 字节 |
| DFT（K、V 驻留 + Q 行分块） | 大 $S$ 的 ViT/AIISP attention 分数图放不下 | 行级 Tile 高度 $x$ 由 Buffer 容量决定：$(2P+S)x\le M_{\text{free}}-2HPS$ | NPU 片上 Buffer 远大于 128 kB，但多算子共享 | Tiling pass 的容量约束；放不下时切换到在线 softmax 路径 | 片上峰值、是否退化 |
| FWSA | 小 $E$ 的 ViT 块参数与 GEMM 数 | 离线 $W_QW_K^{\top}$，归约维 $P\to E$ | 需要权重量化重校准 | 图改写 pass（条件 $E<2P$ 与式 (9)）+ QAT | 参数量、周期、精度 |
| 并行于 $H$ | 多 Vector 流水线/多核的并行维选择 | 在最外层非归约维并行，避免 softmax 前同步 | NPU 的并行由硬件流水线而非软件线程控制 | 只影响 tile 顺序与同步点 | 同步次数、利用率 |

**改造要点展开**【推演】：(1) **布局推断**：为每个算子声明"可产出的布局集合"（如 MatMul 可输出 ND 或 NZ），在图上做一次反向传播——从最终的消费算子反推上游应产出的布局，能删掉的 transpose 就删，删不掉的留给 Vector 单元并计入其开销。(2) **行级 Tile 的容量约束**：在 Tiling pass 中为 attention 增加一条规则——先算 $2HPS\cdot b$ 看能否驻留，能则按 $(2P+S)x\le M_{\text{free}}$ 推 $x$，不能则切换到在线 softmax 路径；这需要运行时暴露"当前 Buffer 中还有哪些活跃张量"。(3) **FWSA pass**：匹配 `Linear-Q → Linear-K → MatMul(Q,Kᵀ)` 模式，检查 $E<2P$ 与式 (9)，再做浮点下的 $W_QW_K^{\top}$ 并触发权重的重新量化校准；这一步必须与 QAT 流程衔接，否则 $W^{*}$ 的动态范围会让 INT8 精度下滑。(4) **并行维**：NPU 没有软件线程，但"并行于 $H$"的等价物是"让各头的 tile 在同一批次内相邻"，以便 Vector 单元以最大的批量做 softmax 与再量化，减少流水线排空次数。

### 12.3 迁移到端侧 NPU attention 算子的 K/V 驻留约束（重点）

【推演】DFT 的本质是一条**容量约束下的执行顺序**：K、V 必须在所有 Q 行 tile 处理期间驻留，Q 行 tile 顺序执行，$A$ 的 tile 即产即消。迁移到 NPU 时把它写成决策规则：

1. **驻留可行性**：若 $2HPS\cdot b\le M_{\text{buffer}}-\text{其他活跃张量}$，则 K、V 驻留，行级 Tile 高度 $x=\lfloor(M_{\text{free}}-2HPSb)/((2P+S)b)\rfloor$，softmax 一次算准（无需在线修正）。
2. **不驻留时的替代**：K、V 沿 $S$ 分块（FlashAttention 式），需要在线 softmax 与对 $M1$ 部分和的重标定；这会增加 Vector 单元的计算量，但峰值内存与 $S$ 无关。
3. **行级 Tile 与 DDR 搬运的联动**：DFT 不减少 $Q$ 的 DDR 读与 $M1$ 的写（它们本来就只读写一次），只减少**片上**峰值；若 NPU 的瓶颈在 DDR 而非片上容量，DFT 不是正确的工具。
4. **多分支与残差**：注意力块的 $X$ 同时输入 Q/K/V 投影与残差加法，DORY 原本只支持一条跳连，本文扩展为多条【原文 §IV-D】；在 NPU 上这意味着 $X$ 的生命周期横跨整个注意力块，Buffer 规划需按引用计数释放。
5. **量化点**：融合后 $A$ 的 tile 不再落 L2，其 INT8 量化（或保持 INT32 到 softmax）成为算子内部决策；本文把再量化内嵌在每个核中【原文 §IV-F】。

**算例（NPU 片上 Buffer 256 kB，$S=256,P=32,H=8$，INT8）**【推演】：K、V 全部头驻留需 $2HPS=2\times8\times32\times256=131{,}072$ 字节（128 kB）；预留 32 kB 给双缓冲的 Q 行输入与 $M1$ 输出后，剩 96 kB。若 8 头并行，每头工作区 $(2P+S)x=320x$，$8\times320x\le98{,}304\Rightarrow x\le38$，取对齐值 $x=32$（占用 80 kB，其中 $A$ tile 每头 8 kB）。若改为逐头串行、每头取整段 $Q$（$x=256$），单头需 $320\times256+131{,}072=212{,}992$ 字节（208 kB），也能放下，但失去了头间并行。两种都是合法的 DFT 调度，选择依据是"头间并行度"与"DMA 次数"的权衡；若 Buffer 只有 128 kB，则 K、V 已占满，必须走 K/V 分块 + 在线 softmax 路径。

### 12.4 融合断点与 Pareto

【推演】本文给出的断点经验：GEMM 与 softmax 可以按行融合（归约维在行内）；Q/K/V 投影与 $QK^{\top}$ 之间通过布局而非融合衔接（投影输出必须整体可用于每个 Q 行 tile 的 $QK^{\top}$——实际上只需 K、V 整体与 Q 的行，因此 Q 投影也可以按行融合进 DFT）；输出投影通过归约维吸收拼接。延迟最优（最少同步与搬运）与片上峰值最优（最少驻留）在此一致，因为 K、V 驻留对二者都有利；当容量不足时二者分离，需要维护 Pareto 前沿。

### 12.5 建模思路（【推演】，非论文结论）

固定参数：Cube/Vector 算力、Buffer 容量 $M$、DMA 带宽与启动成本、向量长度；决策变量：K/V 是否驻留、行级 Tile 高度 $x$、是否 FWSA、并行维、布局；状态：已处理的 Q 行区间、K/V 是否在片上、$A$ tile 是否存活、Buffer 占用；约束：容量（式 12）、依赖（softmax 需整行）、对齐（$P$ 为向量长度倍数）、精度；目标 A：延迟最小，目标 B：片上峰值最小。历史信息中必须保留"K/V 是否已加载、是否还有 Q 行未处理"，否则无法决定能否释放 K/V。小规模用穷举，大规模用启发式（本文的规则 1/2 即是）。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 在目标 NPU 上以 LWT + 独立 softmax + 独立 transpose 执行一个注意力块（$S=66,E=16,P=2,H=8$ 与 $S=81,E=32,P=32,H=8$） | 原始编译器输出 | 正确性、延迟、片上峰值、DDR 字节、算子数 | 可重复；片上峰值与式 $\textit{Mem}_{\text{LWT}}$ 的偏差可解释 |
| E1 | (a) transpose/concat 消除的布局 pass；(b) $QK^{\top}$+softmax 融合；(c) K/V 驻留 + Q 行 tile 的 DFT | E0 | 算子数、同步点数、片上峰值 | transpose 算子数降为 0；峰值符合式 (12) |
| E2 | FWSA 图改写（含权重量化重校准）；并行维切换；极端形状（$P=2$、$S=5$） | MHSA | 参数量、周期、精度 | $E<2P$ 时参数减少；精度在阈值内 |
| E3 | 整网（EEGFormer/TR-Former 类）端到端 | 原始编译器方案 | 延迟、能耗、精度 | 端到端收益与精度达标 |

**E1 细节**【推演】：输入 Shape $1\times81\times32$（INT8），8 头；变量为行级 Tile 高度 $x\in\{1,4,16,81\}$ 与并行维 $\{H,S\}$；采样每配置 100 次取中位数；预期 K、V（41.5 kB）驻留后 $A$ 不再整体物化；失败判据：$x=81$ 时片上峰值超过 LWT（说明 Buffer 规划未释放 $A$ tile），排查路径为打印 tile 级 Buffer 分配日志。**E2 细节**【推演】：FWSA 的输入 Shape 与 E1 相同，但权重改为浮点下 $W_QW_K^{\top}$ 后再量化的版本；变量为是否启用 FWSA 与并行维 $\{H,S\}$；精度指标用原任务的验证集准确率（阈值由业务确定）；预期 EEGFormer 形状的参数减少 25%、周期下降约 6%（对照 Table IV）；失败判据：精度下降超过阈值——排查路径为先检查 $W^{*}$ 的量化缩放因子是否重新校准，再检查是否误用于 $E\ge2P$ 的块。极端形状用例（$P=2$、$S=5$）只要求"不劣于基线"，因为它们受限于 SIMD 宽度而非调度。**E3 细节**：输入为整网的端到端推理，记录每层周期与整网能耗，对照 Table III 的 9.42/2.85/5.49 ms 与 460/120/315 µJ 的量级（阈值由目标 NPU 的算力与功耗校准）；失败判据是整网收益远小于注意力块的局部收益——说明 FFN、LayerNorm 或残差成了新瓶颈，下一步转向这些算子的融合。**模块与优先级**：(P0) 布局推断与 transpose 消除；(P1) attention 行级 Tile 的容量约束推导；(P2) FWSA pass + QAT 流程；(P3) 多跳连的 Buffer 生命周期。一天内可验证的假设："K/V 驻留后 $A$ 的片上峰值为 $(2P+S)x$ 字节"；长期改造：DFT 与 FlashAttention 两条路径的自动切换。

## 14. 论文总结与知识卡片

**一句话思想**：把注意力块当一个整体做布局、循环与分块的联合设计——上游按下游布局产出、softmax 融进行产出、K/V 驻留后按 Q 行分块、Q/K 权重离线融合——在 INT8 MCU 上得到跨 ISA 的数倍加速与最多 6.19× 的内存峰值下降。

**核心问题**：注意力图 $HS^2$ 的内存峰值；投影间搬运算子的串行开销；通用库的同步与低 SIMD 利用率。

**关键公式**：$\textit{Mem}_{\text{DFT}}(x)=(2P+S)x+2PS$；$W^{*}=W_QW_K^{\top}$；$E<2P$（参数）与 $E<P-\frac S2+\frac{\sqrt{4P^2+S^2}}2$（MAC）；参数节省 $\frac12-\frac{E}{4P}$。

**核心算法**：IRL/WRL 两种投影核的循环顺序与布局；Matmul-Softmax 按行融合；DFT 按行 tile；FWSA 两段 GEMM。

**收益机制**：减少搬运与同步（延迟）、减少片上峰值（内存）、减少 GEMM 与参数（FWSA）。

**局限性**：K/V 必须驻留；DFT 不降延迟；FWSA 限小 $E$；无精度数据。

**工程迁移价值与下一步**：布局消除 transpose、attention 行级 Tile 的容量约束、FWSA 图 pass；下一步做 E1。

**可迁移的设计原则**【推演】：
1. **布局是接口，不是实现细节**：让每个算子声明它能直接产出的布局，可以整体消灭搬运算子；适用于布局可由循环顺序决定的算子，不适用于硬件固定布局的单元。
2. **归约维在行内就能融合**：softmax 的归约维是一行，按行产出的 GEMM 可以把它作为 epilogue；token 级归约若跨 tile 则需在线算法。
3. **驻留换计算**：K、V 驻留使 softmax 一次算准，代价是容量；容量不足时用在线 softmax 换回内存。
4. **等价变换要看量化点**：浮点等价的图改写（如 FWSA）在 INT8 下改变了量化位置，必须配合 QAT 与精度回归。
5. **用周期而不是 MAC 评估注意力**：softmax、同步与搬运不计 MAC 却计入延迟，优化目标应以周期为准。

## 15. 学习效果测试

**概念选择题**

1. 本文的 DFT 相比 FlashAttention 的主要区别是：A. 使用线性注意力 B. K、V 全驻留因而无需在线 softmax C. 在 GPU 上运行 D. 使用 4 bit 量化
2. IRL 与 WRL 两种线性层核的主要区别是：A. 数值精度不同 B. 循环顺序与输出布局不同，以匹配下游 GEMM C. 是否使用 SIMD D. 是否并行
3. FWSA 在什么条件下节省参数？A. $E<2P$ B. $S>P$ C. $H>8$ D. $E>2P$

**公式推导题**

4. 取 $S=128$、$E=P=64$、$H=8$、INT8：分别计算 LWT 理论峰值与 DFT 在 $x=8$、8 头并行时的 L1 需求，并判断在 128 kB 的 L1 上是否可行。
5. 对 $S=5$、$E=P=32$，验证整块 MAC 节省 23.2%，并解释为何只按式 (7) 计算会得到 46.4%。

**算法手推题**

6. 用第 7.2 节的数据，取 $x=1$，按 DFT 顺序写出 4 个 tile 的 $A$ 行、softmax 权重与 $M1$ 行。
7. 对第 7.3 节的非平凡 $W_Q,W_K$，手算 $XW_Q$、$XW_K$ 与 $QK^{\top}$，验证与 $M2X^{\top}$ 的结果一致。

**工程设计题**

8. 你的 NPU 片上 Buffer 为 256 kB，目标 attention 为 $S=256$、$P=32$、$H=8$、INT8。请判断 K、V 能否驻留，给出可行的行级 Tile 高度与 DFT/FlashAttention 路径选择。
9. 设计一个图优化 pass，把 `Linear-Q → Linear-K → Matmul → Softmax → Matmul` 改写为 FWSA 形式，并说明需要哪些条件检查与量化重校准步骤。

**反例分析题**

10. 某 ViT 块的 $E=192$、$P=64$、$H=3$。请判断 FWSA 是否适用并说明理由；若 $S=1024$，DFT 在 128 kB 的 L1 上是否可行？

## 16. 后续阅读建议

**前置论文**：
- Vaswani 等，Attention Is All You Need（NeurIPS 2017）【原文引用 8】——注意力定义。
- Garofalo 等，PULP-NN（Phil. Trans. R. Soc. A 2020）【引用 18】与 Lai 等，CMSIS-NN（[arXiv:1801.06601](https://arxiv.org/abs/1801.06601)）【引用 19】——两个基线库。
- Burrello 等，DORY（IEEE TC 2021）【引用 11】——本文扩展的部署框架；重点读其 tile 尺寸的约束优化与双缓冲。
- Kim 等，I-BERT（ICML 2021）【引用 45】——整数 softmax/GELU/LayerNorm 的来源。

**直接相关论文**：
- Dao，FlashAttention-2（ICLR 2024）【引用 28】与 Milakov、Gimelshein，Online normalizer calculation for softmax（[arXiv:1805.02867](https://arxiv.org/abs/1805.02867)）【引用 31】——与 DFT 对照的在线 softmax 路径。
- Burrello 等，A Microcontroller Is All You Need（COINS 2021）【引用 10】——本文的前序工作（TR-Former）。
- Busia 等，EEGFormer（IEEE BioCAS 2024）【引用 16】与 ECGFormer（[arXiv:2402.10748](https://arxiv.org/abs/2402.10748)）【引用 44】——两个评测网络。
- Ivanov 等，Data Movement Is All You Need（MLSys 2021）【引用 37】——搬运算子占 20% 延迟的出处。
- Alwani 等，Fused-Layer CNN Accelerators（MICRO 2016）【引用 41】与 Mei 等，DeFiNES（HPCA 2023）【引用 40】——depth-first 调度的来源。

**后续改进方向**【推演】：K/V 不驻留时的在线 softmax 路径；与 NE16 等加速器的配合；FWSA 的精度报告与更大 $E$ 的混合策略；Helium 平台移植。

**推荐阅读顺序**：Attention Is All You Need → PULP-NN/CMSIS-NN → DORY → 本文 → FlashAttention-2/I-BERT。理由：先掌握算子与两个基线库，再理解部署框架如何分块，最后对照在线 softmax 与整数算子两条延伸线。

## 17. 参考资料

1. Jung, Burrello, Scherer, Conti, Benini. Optimizing the Deployment of Tiny Transformers on Low-Power MCUs. arXiv:2404.02945v1, 2024. https://arxiv.org/abs/2404.02945
2. 代码：https://github.com/pulp-platform/pulp-transformer ；QuantLib：https://github.com/pulp-platform/quantlib
3. Lai, Suda, Chandra. CMSIS-NN. arXiv:1801.06601. https://arxiv.org/abs/1801.06601
4. Milakov, Gimelshein. Online normalizer calculation for softmax. arXiv:1805.02867. https://arxiv.org/abs/1805.02867
5. Busia et al. A noisy beat is worth 16 words (ECGFormer). arXiv:2402.10748. https://arxiv.org/abs/2402.10748
6. Burrello et al. DORY. IEEE TC 2021；Burrello et al. A Microcontroller Is All You Need. COINS 2021.
7. Garofalo et al. PULP-NN. Phil. Trans. R. Soc. A 2020；Kim et al. I-BERT. ICML 2021；Dao. FlashAttention-2. ICLR 2024.

<!-- 事实核对记录
1. 平台参数（STM32H7 480 MHz/234 mW/1 MB/64 kB；STM32L4 80 MHz/13.63 mW/640 kB/2 MB；GAP9 9 核、L1 128 kB、L2 1.5 MB、370 MHz/50 mW、230 MHz/20 mW）取自 §II-B、Table III、Table V。
2. 式 (1)–(12)、Table I、Table III–V 的数值均按原文照录；Table I 的参数量 "4SEPH" 疑为笔误（应为 4HEP），已标注。
3. 式 (12) 的 "2PS bytes are used to store a head of Q and K" 与 §IV-E 的输入定义（K、V）不一致，本文按 K、V 理解并标注。
4. 摘要 4.79×/2.0× 与 CMSIS-NN/PULP-NN 的对应关系与 Table V 相反，本文以 Table V 为准（GAP9/PULP-NN 4.80×；ARM/CMSIS-NN 1.57×/2.43×，均值 2.0×）。
5. FWSA 整块 MAC 节省：EEGFormer 11.0%、TR-Former 23.2% 可由本文公式复现；ECGFormer 的 "+30%" 无法由式 (7) 或整块公式复现，已标【不确定事实】。
6. 第 6.4 节的 LWT 理论峰值为本文推导，与 Table IV 的 DORY 分配值存在差异，已说明原因。
7. 第 7.2、7.3 节的数值为本文自造示例并用 NumPy 核对。
8. 源码目录与文件名通过 GitHub API 于 2026-12-23 核对；文件与论文算子的对应关系为【推演】，未逐行阅读源码。
9. 预印本注明投稿 IEEE Transactions on Computers，正式发表信息未核实，未编造。
10. 论文正文未给出量化后精度数字，本文未引用任何精度数值。
-->
