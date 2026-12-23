---
title: 端侧编译器论文精读（14）：DVM——用字节码虚拟机让运行时编译重新变得可行
date: 2026-12-23 15:30:00
categories: [论文精读, 端侧编译器与融合策略]
tags: [论文精读, edge-compiler-papers, Compiler, 算子融合, NPU, 端侧, 性能优化]
math: true
---

> 论文：DVM: A Bytecode Virtual Machine Approach for Dynamic Tensor Computation（Jingzhi Fang, Xiong Gao et al.，华为 / MindSpore 团队，arXiv 2026-03）· [arXiv:2603.24239](https://arxiv.org/abs/2603.24239) · 全文约 9,500 词，本文约 7,500 字，阅读约 19 分钟。本文基于 arXiv 全文 v2 整理，章节号与原文对应。代码开源于 [gitcode.com/mindspore/dvm](https://gitcode.com/mindspore/dvm)。

## 0. 一句话总结 & 为什么读它

一句话：**DVM 把"编译"这个动作从生成机器码降级为生成字节码——在 CPU 上把算子程序编码成 tile 级的字节码，在 NPU 上由每个 AI Core 的虚拟机解码成虚拟指令直接执行。** 因为字节码生成只是做一次轻量的 shape tiling 加编码，编译时间从 TorchInductor 的数十秒级降到亚毫秒级，运行时编译（runtime compilation）对动态 shape 和动态控制流的模型重新变得可行。在此基础上 DVM 做了静态图上的符号推导融合和动态图上的流式运行时融合，支持 pattern-based 与 stacking-based 两类融合。在 Ascend 910B/910 上，相比 TorchInductor、PyTorch eager 和 MindSpore graph-O0，单算子/模型效率最高 11.77×，最大编译时间快 5 个数量级。

为什么读它：

1. 本系列前面讨论的融合都假设 shape 在编译期已知。DVM 直接面对"shape 运行时才知道、控制流运行时才知道"的场景，并且给出了一个不缓存 kernel、不枚举 shape 的解法。
2. 它把 JVM/Python 那种"字节码 + 虚拟机"的思路搬到了 NPU 上，并且解释了为什么这在 Ascend 架构上能隐藏解码开销（标量单元解码，向量/立方体单元执行，二者并行）。这个分析对理解 Ascend 的 SPMD 编程模型很有帮助。
3. 它的两类融合（pattern-based 与 stacking-based）和"静态图符号推导 / 动态图流式融合"的双轨设计，对端侧静态图编译器处理 LLM 变长序列有直接参考价值——§5 会展开。

## 1. 背景与问题

### 1.1 动态性从哪里来

AI 计算中的动态性主要来自两处（§1）：一是大语言模型的输入序列长度在运行时变化，使算子张量形状动态；二是模型中的控制流使计算图结构本身动态。论文开头给了一个让人望而却步的数字：按他们的实验，TorchInductor 编译一个给定输入的算子实例可能需要数十秒，可以达到算子运行时间的 $10^5$ 倍以上。因此现有动态模型编译器大多依赖离线编译。

### 1.2 离线编译的两难

预编译 kernel 要么为了覆盖动态模型所有可能的执行实例付出巨大的编译时间和设备内存代价，要么为了可用性牺牲优化机会。论文从算子优化和算子融合两方面展开（§1）。

**算子优化。** 最朴素的方法是给每个可能的 shape 都生成一个 kernel，这在对 LLM 做 batch 推理时（$[\text{batch size}, \text{sequence length}]$ 的组合可能有数万个）不现实。于是出现了两类方法：

- **分桶（bucketing）**：把 shape 范围切成若干桶，每维填充到桶内最大值，只为每个桶的最大 shape 生成 kernel。代价是填充带来的冗余计算。
- **微内核（micro-kernels）**：DietCode、BladeDISC、Helix 等工作把算子拆成可复制的单元计算块，不同 shape 共享同一组微内核，运行时按 shape 选择。DietCode、BladeDISC 需要预先知道可能的 shape 范围来定义搜索空间，shape 维度多时搜索代价高；Helix 不需要 shape 范围，直接按架构层级构造微内核。

论文指出，分桶和微内核都是在"kernel 数量（编译开销、内存占用）"与"算子效率"之间做权衡，并且在 shape 空间未知时可能失效。所有预编译方法还有一个共同局限：kernel 只能在**不同输入 shape** 之间复用，不能在**不同计算表达式**之间复用——对于维度数动态、带隐式广播的算子，或者计算密集算子与各种逐元素消费者灵活融合的情形，需要准备的 kernel 数量会爆炸。

**算子融合。** 现有工作在融合动态 shape 算子时依赖符号 shape 等价性检查。论文给了一个精准的例子：有 $A+B$ 和 $A+C$ 两个算子，$A$、$B$、$C$ 的 shape 分别是 $[1, 20]$、$[b, 20]$、$[c, 20]$，只有 $b = c$ 时二者才能融合（这样 $A$ 只需加载一次）。如果这个等式在执行前无法确定——例如 $b$、$c$ 由 `nonzero` 这类数据依赖操作决定——那么即使某些实例里 $b = c$，融合也不会发生。

控制流让融合更难。Tempo、Cocktailer、DyCL 分别处理循环、分支、递归，它们要么把控制流转成数据流（把循环写进 kernel 或做提升），要么从计算图中抽出不含控制流的子图单独编译。对于跨多个分支的潜在融合，现有方法要么保守地不融合，要么枚举所有可能的融合并各自准备 kernel。Lazy Tensors 把算子执行推迟以积累一张图，再交给 XLA 编译，可以用上真实执行路径和 shape，但需要对积累的图做哈希以避免不必要的重编译；PyTorch 2 则根据 shape 推理只选一个分支进行特化，假设不变时才复用。两者都受困于耗时的即时重编译。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：论文对"运行时编译为什么以前不可行"的诊断很清楚——要么等编译完成才能运行，要么不断缓存 kernel 但遇到新 shape 时仍然要等。所以关键是<b>加速编译</b>或者<b>隐藏编译开销</b>。DVM 的答案是两者都做：字节码让编译变快两个数量级以上，再把字节码解码与指令执行流水化，把剩下的开销藏进计算延迟里。
</div>

### 1.3 论文要回答的问题

能否设计一个面向 Ascend NPU 的运行时编译器，对每个动态算子实例（给定其输入）都能高效编译，并且不缓存融合决策或算子 kernel？

## 2. 核心思想

DVM 由两部分组成：一个**基于字节码虚拟机的运行时算子编译器**，和一个**算子融合器**。它的核心机制可以这样理解：

```text
传统编译：  算子程序 ──► 图优化/ lowering ──► 生成机器码 ──► 加载到设备 ──► 执行
            （数十秒级）                                  （文件 I/O）

DVM：      算子程序 ──► shape tiling ──► 编码为字节码（CPU 侧，亚毫秒）
                                              │
                                              ▼
                                     字节码程序发往设备
                                              │
                                              ▼
            每个 AI Core 的虚拟机：解码一条字节码 → 调用预编译的虚拟指令函数 → 下一条
            （标量单元解码 ‖ 向量/立方体/DMA 单元执行 → 解码开销被流水隐藏）
```

三个设计选择支撑了这个机制：

1. **tile 级字节码，而不是标量级。** 每条字节码代表"一个 tile 的某种计算"，而不是一次标量运算。同一个程序需要的指令数大幅减少，编码和解码时间也随之缩短；并且 tile 与 Ascend NPU 的 SIMD 架构对齐，计算资源能被充分利用。
2. **硬件对齐的轻量 shape tiling，不做硬件测量。** 给定融合算子图和确切的 shape，用基于内存约束和简单代价模型的模板算法切分迭代空间，几百微秒内完成。
3. **两级流水隐藏开销。** 一是把不同融合算子的字节码生成与解释流水化，二是把同一程序内的字节码解码与指令执行流水化。后者依赖 Ascend 的两个硬件特性：标量、向量、矩阵三类计算流并行运行；解码是标量计算，通常远快于指令执行。

在融合层面，DVM 把算子分为两类融合（§5.1）：

- **pattern-based 融合**：按特定模式合并多个算子的迭代。两种典型模式是向量–向量融合（中间结果留在本地内存而不是写回全局内存）和立方体–向量融合（目前只支持一个立方体算子后面跟多个逐元素向量算子，向量与立方体单元可以并行以重叠计算延迟）。这类融合生成的 kernel（包括单个未融合算子的 kernel）称为 **meta-kernel**。
- **stacking-based 融合**：把不同的 meta-kernel 在时间或空间上堆叠。空间堆叠把独立算子的 tile 调度到不同 AI Core，提高资源利用率；时间堆叠把不同算子的 tile 调度到同一个 AI Core 顺序执行，减少运行时调度开销，且不要求算子相互独立。

对静态图（结构固定、shape 未知），融合条件通过**符号推导**检查；对动态图（结构未知），用**算子缓冲区**让算子执行变懒，在运行时按真实 shape 和执行路径做**流式融合**。因为动态结构和动态 shape 都在运行时处理，DVM 不需要缓存融合决策或算子 kernel，内存效率高。

## 3. 方法拆解

### 3.1 背景：Ascend NPU 的异步计算流

论文 §2.1 描述的 AI Core 抽象（对应 A2/A3 架构）包含四类单元：标量单元做标量计算并把收到的指令分发给对应单元；向量单元做向量计算；立方体单元做矩阵计算；DMA 单元负责不同内存层之间的数据搬运。向量、立方体、DMA 三个单元各自有指令队列，可以并行运行；由于不同队列的指令之间可能存在依赖，标量单元会在必要时向相应单元发出同步指令。典型的数据流是：DMA 先把数据从全局内存搬到本地内存，向量/立方体单元计算并把结果留在本地内存，再由 DMA 搬回全局内存。

Ascend NPU 以 SPMD（单程序多数据）方式工作：并行的 AI Core 运行同一个程序处理不同数据，每个核一个线程。Host 侧调用函数时，Device 加载相应任务（指定所需 AI Core 数和任务类型），调度到空闲核上运行。

### 3.2 虚拟指令集

DVM 的每条虚拟指令对应设备上一个预编译的 kernel 函数，执行某个计算的**一个 tile**。例如 $\texttt{Add(xd, xm, xn, size)}$ 计算两个长度为 size 的输入张量之和，结果写到地址 xd。论文表 1 把虚拟指令分成两类：

| 类别 | 指令 | 语义要点 |
|---|---|---|
| 内存 | Load / ViewLoad | 从全局内存加载连续 / 非连续 tile 到本地内存 |
| 内存 | Store / ViewStore | 从本地内存存储 tile 到连续 / 非连续全局内存 |
| 计算 | Copy、Broadcast | 本地内存内拷贝；把 $[M, 1, N]$ 广播到 $[M, \text{size}, N]$ |
| 计算 | Sqrt、Abs、Log、Exp、Pow、Round、Floor、IsFinite | 逐元素一元 / 二元运算 |
| 计算 | Adds、Muls | 与标量相加 / 相乘 |
| 计算 | Add、Sub、Mul、Div、Min、Max | 逐元素二元运算 |
| 计算 | Cmp（EQ/NE/LT/LE/GT/GE） | 逐元素比较 |
| 计算 | Cast | 类型转换 |
| 计算 | Sum、Max、Min（归约版） | 沿倒数第二维归约，$[M, \text{size}, N] \to [M, 1, N]$ |
| 计算 | Select | 按条件逐元素选择 |

一个重要的设计约束是：DVM 保证本地内存中的数据布局与计算类虚拟指令期望的布局一致，所以内存类虚拟指令在全局与本地内存之间搬运数据时会**自动完成布局转换**。这样就不需要为不同数据布局设计不同的计算指令，精简了指令集。

### 3.3 Shape Tiling

字节码编译分两步：shape tiling 和字节码编码。论文为不同类型的（融合）算子设计了专用的 tiling 模板，并用硬件资源约束和一个轻量代价模型剪枝。

对向量算子，算法如下（原文 Algorithm 1）：

```text
算法 1  Shape Tiling（向量算子）
输入：基本算子计算图 G，本地内存大小 M
输出：切分后的计算图 G'
1  S_d ← G 的主导 shape（维数最多、各维最大，能覆盖 G 中所有算子的空间维度）
2  n_max ← G 中活跃算子数的峰值
3  L ← S_d 的总大小
4  T_max ← M / n_max                          # tile 大小上限
5  i ← S_d 的最外层维度；G' ← G
6  while L > T_max do
7      ℓ ← S_d[i]
8      if L / ℓ > T_max then t ← 1；L ← L / ℓ          # 该维整维切掉仍超限
9      else L' ← L / ℓ
10         t ← hardware_align_div(T_max, L')           # 在代价模型下选最小代价 tile
11         L ← t × L'
12     for op ∈ G' do                                  # 非主导算子按同一切分
13         if op.shape[dim] ≠ 1 then op.shape[dim] ← t   # 跳过广播/归约维度
14     i ← S_d 的下一内层维度
15 return G'
```

其中代价模型非常简单：一个切分方案的成本是

$$
\left\lceil \frac{\#\text{tiles}}{N} \right\rceil \times (\tilde{L} + 2)
$$

$\#\text{tiles}$ 是 tile 数量，$N$ 是 AI Core 数，$\tilde{L}$ 是 tile 大小，常数 2 代表每个 tile 的额外开销（如解码字节码）。这个公式建模的是"所有 AI Core 中最繁忙那个的负载"。`hardware_align_div` 选出最小代价的 tile 大小后，再向上取整到硬件指令宽度的倍数，同时不超过 $T_{\max}$。

论文用图 6 给了一个具体例子：两个 $[32, 1024]$ 的 float16 张量做逐元素加法，NPU 有 40 个 AI Core，硬件指令宽度 32 字节。`hardware_align_div` 先找到最小代价的 tile 大小 820（40 个 tile，尾 tile 788），再向上取整到 832（尾 tile 不填充）。

对矩阵算子，每个 tile 的输出是二维的，以对齐立方体单元的内在函数；切分后还要选择 swizzle 策略。当一个矩阵算子后面融合了多个向量算子时，约束条件是：向量算子能从一个矩阵算子 tile 的输出中获得完整的输入数据。

### 3.4 字节码编码

每个融合算子的字节码程序由代码头和代码体组成（§4.2、图 7）：

- **代码体**包含融合算子中每个算子的字节码。每条算子字节码编码：操作类型（对应的虚拟指令 ID）、字节码长度（用于后续解码定位）、输入输出 tile 地址、计算大小（对应虚拟指令的 size 参数）以及其他信息（例如 Select 的条件）。
- **代码头**包含三项：kernel 类型（KernelType，例如在向量单元上运行的 meta-kernel，或在空间上并行多个 meta-kernel 的 stacking-based kernel）、代码大小（CodeSize，用于确定代码体边界）、tile 总数（供 AI Core 确定各自的工作量）。

论文图 6 打印了一个可读格式的示例程序：tile 数（block_dim）、每个 AI Core 的 tile 数（body_tile）、kernel 类型（向量单元 meta-kernel 为 "vmain.aiv"）。程序体是各算子的字节码，加上自动插入的同步操作。

### 3.5 虚拟机

虚拟机是 NPU 上的一个 kernel 函数，通过把字节码解码为预定义的虚拟指令并调用对应的虚拟指令函数来解释执行。每个 AI Core 运行一个虚拟机实例；解码由标量单元完成，虚拟指令函数由对应单元执行（原文 Algorithm 2）：

```text
算法 2  Virtual Machine
输入：字节码程序 P，虚拟指令表 I（虚拟指令 ID → 函数）
1  id ← 当前 AI Core 的 ID；N ← 运行 P 的 AI Core 总数；M ← P 指定的 tile 总数
2  m ← ⌈M / N⌉
3  for i ∈ [m·id, min(M, m·(id+1))) do             # 本核负责的 tile 区间
4      p, p_0 ← P 代码体的起始地址
5      while p < p_0 + P.CodeSize do
6          b ← 地址 p 处的算子字节码
7          f ← I[b.Insn_ID]
8          if f 是内存操作 then f(b, i)              # 内存操作需要 tile ID 来定位全局地址
9          else f(b)
10         p ← p + b.Insn_Len
```

解码开销能被很好地隐藏，原因有二：解码与指令执行可以流水化；解码是标量计算，远快于向量、矩阵和 DMA 指令。

### 3.6 融合器：静态图用符号推导，动态图用流式融合

**静态计算图**（§5.2）的结构在执行前固定已知，所以即使没有具体 shape，也能通过符号推导检查"两个算子的迭代是否可合并"这类融合条件。流程是：先把基本算子分组为簇以降低融合复杂度；对每个簇的子图，按预定义规则切成多个融合子图——对一个立方体算子，尝试把它与后面的逐元素向量算子融合；对向量算子，如果迭代空间可合并就做 pattern-based 融合，否则做 stacking-based 融合。

**动态计算图**的结构在执行前不确定，DVM 以流式方式做融合决策：模型运行时，能确定的算子被依次加入一个缓冲区，融合决策立即按与静态图相同的规则做出；当满足某些条件时——例如新加入的算子无法与缓冲区中的算子融合，或者计算结果必须送回 Host 侧（如打印）——融合的算子被冲刷到算子编译器进行编译和执行。

论文图 10 的例子：模型的一部分先计算 $c = a + b$、$d = \sqrt{c}$，然后打印 $d$。运行时 `add` 和 `sqrt` 以及必要的 `load` 算子被加入缓冲区，按向量–向量模式融合；`print` 要求结果回到 Host，于是融合器停止融合，加入必要的 `store`，把融合算子冲刷给算子编译器。

## 4. 实验与结果

### 4.1 实验设置

| 项目 | 配置 |
|---|---|
| 测试床 | 主要结果：openEuler 22.03，4×鲲鹏 920（64 核，共 256 逻辑处理器），8×Ascend 910B2，2 TB 内存；BERT、MMoE、Qwen3-14B 的结果在 8×Ascend 910（架构与 910B 相似但算力更高）上获得 |
| 软件栈 | torch-npu 2.7.1，CANN 8.5.0，triton-ascend 3.4.0，MindSpore 2.7.2（Llama3.1-8B）/ 2.8.0（Qwen3-14B） |
| 算子级 | 动态 matmul，$m \in [1, 8192]$，$(n, k)$ 取自常见 LLM 的 9 组组合（如 (4096, 4096)、(11008, 4096)、(8192, 28672) 等） |
| 子图级 | LayerNorm（$b \in [1, 60]$，$s = 8192$，$h \in \{1024, 2048, 3072, 4096\}$）、addmm、if-else-add（$(a > b\,?\,2x : 4x) + y$，$b \in [1, 256]$，$s \in [1, 512]$，$f \in [1, 8192]$，同时具有动态 shape 和动态控制流） |
| 模型级 | BERT（训练，$b \in \{2, 4, 8, 16\}$，$s = 128$）、MMoE（推理，$b \in \{2048, \dots, 16384\}$，$f = 47104$）、Qwen3-14B（微调，模型并行 8，$b \in \{1, 2, 4, 8\}$，$s = 4096$）、Llama3.1-8B（微调，数据并行 2 × 模型并行 4，$b \in \{1, 2, 3, 4\}$，$s = 8192$） |
| 采样 | 每个动态算子/子图随机采样 60 个 shape；if-else-add 同时随机设置条件值以走不同分支；动态模型枚举所有可能 shape |
| 基线 | PyTorch-eager（torch-npu，基于 AOL kernel，无自动融合）；TorchInductor-recompile（每个新 shape 重编译）；TorchInductor-dynamic（按首个输入的 size 假设只编译一次，假设不成立时 JIT 重编译）；MindSpore graph-O0（基于 AOL，无自动融合） |
| DVM 实现 | PT-DVM（torch-npu 后端）、MS-DVM（MindSpore 后端）；torch-npu 上的模型级评测中 PT-DVM 沿用 Inductor 的融合决策（融合器尚未集成），MindSpore 上的 LLM 评测使用 DVM 的静态图融合器 |
| 指标 | 算子/子图/模型实例的运行时间（含 Host 侧开销，如动态计算缓冲区 shape）；编译时间。Inductor 的运行时间不含编译时间（编译在测试前完成），DVM 的编译与运行混合，只把 Host 侧时间记为编译时间。算子/子图为 100 次执行平均，模型为 10 次平均；每次执行前清 L2 缓存 |

### 4.2 运行时间

**单算子 matmul**（§6.1.1、表 3）。所有基线都调用对应的 AOL kernel，结果差异来自 Host 侧开销：Inductor-r 把实例当静态处理，Inductor-d 则要为每个实例计算输出缓冲区 shape；两者启动 kernel 的操作都比 eager 多。PT-DVM 相对三个基线的平均加速分别为 1.19×（Inductor-r，范围 0.88–2.18）、1.31×（Inductor-d，0.93–2.62）、1.09×（PT-eager，0.91–1.27）。论文强调这个数字已经包含了字节码生成和解码的时间。

**子图**（§6.1.2）。DVM 对所有测试子图都成功融合；Inductor-r/d 能融合 LayerNorm 和 if-else-add，但对 addmm 直接调用厂商 AOL kernel（内部不融合）；PT-eager 对所有子图都调 AOL kernel，只有 LayerNorm 是融合的。

| 子图 | vs Inductor-r | vs Inductor-d | vs PT-eager | 备注 |
|---|---|---|---|---|
| LayerNorm | 1.09×（1.01–1.45） | 1.63×（1.01–11.77） | 1.32×（1.19–1.67） | Inductor-d 生成的 kernel 只在 56% 的实例上胜过 eager，说明其动态 kernel 未完全覆盖 shape 范围 |
| if-else-add | 1.21×（1.03–3.21） | 1.58×（1.06–6.88） | 1.47×（0.93–1.63） | PT-DVM 每次实例都要生成含所选分支的函数定义，FLOPs 很小（<0.007 ms）时略逊于 eager |
| addmm | 1.73×（0.90–6.59） | 1.82×（0.94–6.81） | 1.59×（0.94–5.96） | 98% 的实例胜出；最大加速来自融合 |

**模型**（§6.1.3）。PT-DVM 相对 PT-eager 快 1.05–1.26×，相对 Inductor-r 快 0.97–1.64×；由于 torch-npu 上 PT-DVM 与 Inductor-r 共享图级优化，这个结果体现的是算子级优化的效果。Inductor-r 在 BERT batch 16 时因 NPU 本地内存 OOM 而缺失数据。MS-DVM 相对 MS-O0 快 1.07–1.21×，体现了静态图上的图级优化能力。

### 4.3 编译时间

这是 DVM 最突出的数字（§6.2、表 4）：

| 测试 | 方法 | 最大编译时间 (ms) | 总编译时间 (ms) | 总运行时间 (ms) | 总编译 / 总运行 |
|---|---|---|---|---|---|
| matmul | PT-DVM | 0.11 | 0.48 | 123.26 | 3.89e-3 |
| | Inductor-r | 115.88 | 4,339.33 | 125.92 | 34.5 |
| | Inductor-d | 200.99 | 354.53 | 133.79 | 2.65 |
| LayerNorm | PT-DVM | 0.10 | 1.51 | 271.14 | 5.57e-3 |
| | Inductor-r | 37,802.36 | 1,517,938.56 | 282.74 | 5.37e3 |
| | Inductor-d | 35,696.20 | 108,446.42 | 357.43 | 303 |
| if-else-add | PT-DVM | 0.05 | 2.12 | 97.79 | 2.17e-2 |
| | Inductor-r | 35,352.37 | 1,683,099.71 | 106.74 | 1.58e4 |
| | Inductor-d | 35,425.44 | 66,679.14 | 120.13 | 555 |
| addmm | PT-DVM | 0.11 | 1.41 | 127.12 | 1.11e-2 |
| | Inductor-r | 521.79 | 6,242.67 | 168.29 | 37.1 |
| | Inductor-d | 288.30 | 444.56 | 172.67 | 2.58 |

LayerNorm 上 Inductor-r 的最大编译时间约 37.8 秒，PT-DVM 为 0.10 ms，相差约 $3.8 \times 10^{5}$ 倍——这就是摘要中"5 个数量级"的来源。论文解释：Inductor 在 LayerNorm 和 if-else-add 上触发了真正的算子编译（多次硬件候选 kernel 测量、重度图级分析、多轮方言转换），而 matmul 上 Inductor 选择直接用厂商库，编译时间只是走完流程的时间。Inductor-d 对 if-else-add 每个分支生成一个 kernel，对 LayerNorm 则假设归约维静态，于是四种 $h$ 值触发了四次 JIT 编译。PT-DVM 在所有算子/子图测试中编译时间不到总运行时间的 2.17%。

模型级（表 5、表 6）：MMoE 上 Inductor-r 编译 4.84e5–3.76e6 ms，PT-DVM 为 27.1–204 ms；BERT 上 Inductor-r 1.50e5–3.43e5 ms，PT-DVM 4.09e4–4.23e4 ms（这部分是 torch-npu 图级编译的时间，而非 DVM 算子编译）。MindSpore 上 MS-DVM 与 MS-O0 的编译时间接近（Qwen：278–302 vs 266–841 ms；Llama：127–128 vs 118–129 ms），说明 DVM 的静态图编译本身也很轻。

### 4.4 实验设置的局限

基线只有 Ascend 上可用的编译器，没有与 Helix、BladeDISC 等专门的动态 shape 编译器对比（论文解释是它们没有 Ascend 实现）。PT-DVM 在 torch-npu 上的模型级评测沿用了 Inductor 的融合决策，所以动态图流式融合的端到端收益没有在模型级单独量化。所有测试都在数据中心级 910/910B 上完成，论文没有在端侧 Ascend 芯片上的数据。LayerNorm 上 11.77× 的极值来自 Inductor-d 的动态 kernel 未覆盖 shape 范围，是相对基线表现不佳而非 DVM 本身极快（PT-DVM 相对 PT-eager 是 1.32×）。

## 5. 对端侧编译器 / Depth-First 融合的启示

本系列关注的端侧编译器大多是静态图编译器：离线把模型编译成一个固定产物，部署到手机 NPU。LLM 上端之后，变长序列成了常态，静态图编译器如何借鉴 DVM？下面是我的几点思考。

### 5.1 端侧的"两难"和数据中心不一样，但结论相似

数据中心可以用"多编译几个 shape、多占点内存"换效率，端侧不行：手机 NPU 的固件包大小和运行时内存都有硬预算，为几十个序列长度各编译一份 kernel 不可接受。于是端侧常见做法是分桶 + padding，付出的代价是短序列被填充到桶上限，白算很多 token。DVM 的思路——不为每个 shape 编译 kernel，而是在运行时用亚毫秒级的 tiling + 编码生成一个可解释的字节码程序——对端侧的吸引力在于：产物只有一个（虚拟指令函数库 + 虚拟机 kernel），任何 shape 都能处理。

前提条件有三个：（1）端侧 NPU 要有类似 Ascend 的"标量单元做控制流、向量/立方体单元做计算"的异构执行结构，这样解码开销才能被流水隐藏；（2）运行时能拿到确切的 shape 并且允许 Host 侧参与（DVM 的 tiling 在 Host 侧 CPU 上做）；（3）端侧运行时有加载和启动虚拟机 kernel 的权限。对于封闭的厂商 NPU 驱动栈，第（3）点往往是最难满足的。

### 5.2 即使不做完整虚拟机，"运行时 tiling"也值得借鉴

DVM 的 shape tiling 算法（Algorithm 1）本身非常轻：找一个主导 shape，按本地内存除以活跃算子峰值得到 tile 上限，从外向内逐维切，用 $\lceil \#\text{tiles}/N \rceil \times (\tilde{L} + 2)$ 选最小代价。这个算法可以在运行时 Host 侧执行，输出只是一组 tile 参数。端侧编译器即使坚持离线生成机器码 kernel，也可以把 kernel 写成"tile 参数作为运行时输入"的形式，让同一份机器码适应不同 shape——这其实是一类受限的"微内核"方法，但用 DVM 的代价模型来在线选 tile，而不是离线为每个桶固定一组参数。它比 DVM 的完整方案保守，但不需要改变驱动栈。

### 5.3 动态控制流：用"算子缓冲区 + 流式融合"替代分支枚举

端侧模型里的控制流（例如多模态模型里按输入类型走不同分支、MoE 的路由）会让静态图编译器要么为每条路径各编译一份，要么保守地不融合。DVM 的流式融合给出第三条路：运行时把已确定的算子放进缓冲区，按真实路径决定融合，遇到不能融合或需要回 Host 的点再冲刷。这对端侧的意义在于**不需要预先知道所有路径**。前提是运行时有能力即时生成融合后的 kernel——这又回到了字节码/虚拟机，或者至少是"参数化的融合模板"。

### 5.4 Stacking-based 融合：端侧 NPU 上减少调度开销的工具

端侧推理每次 dispatch 都有 Host–Device 同步开销。DVM 的时间堆叠（不同算子的 tile 放到同一个 AI Core 顺序执行）正是减少 dispatch 次数的手段，而且它不要求算子相互独立——只要数据依赖在核内可满足。这与本系列的 Depth-First 融合目标一致（减少中间结果回写和调度），但实现路径不同：DF 融合是在一个 kernel 内把算子串起来，时间堆叠是把多个 meta-kernel 的字节码串在一个虚拟机程序里。后者对算子的限制更松（不要求迭代空间可合并），代价是每个 meta-kernel 之间仍要经过本地内存中转。

### 5.5 与 Depth-First 融合的结合点

DVM 的向量–向量 pattern 融合，本质上就是最简单的一层 Depth-First：中间结果留在本地内存，不写回全局内存。把 DVM 的思路用在 DF 融合上，可以做到"按运行时 shape 决定融合深度"——shape 大、本地内存装不下时少融合几层，shape 小时多融合几层，而不必离线为最坏情况规划。这是静态图 DF 融合做不到的：它必须假设最大 shape，于是融合层数被最坏情况锁死。

## 6. 局限与开放问题

**平台依赖。** DVM 依赖 Ascend 的三类计算流并行和标量单元解码能力。论文说设计可以适配到"支持不同类型并行计算流"的其他加速器，但没有给出其他硬件上的验证。对于没有独立标量控制单元的 NPU，解码开销能否隐藏是未知数。

**立方体–向量融合受限。** 目前只支持一个立方体算子后面跟多个逐元素向量算子，不支持更复杂的 Cube–Vector 交错（例如立方体算子前面有向量算子、或两个立方体算子之间夹向量算子）。

**融合器集成不完整。** torch-npu 后端上动态图流式融合尚未集成，模型级评测沿用 Inductor 的融合决策，所以运行时融合在端到端模型上的收益没有单独量化。

**小算子上不占优。** if-else-add 在 FLOPs 小于 0.007 ms 时 PT-DVM 略逊于 eager，因为每次都要生成函数定义。运行时编译在极小算子上的固定开销是一个结构性问题。

**端侧缺失。** 所有实验在 910/910B 上，没有端侧 Ascend 芯片的数据，而端侧正是动态 shape 问题最尖锐、资源约束最严的场景。

**开放问题。** 论文没有讨论：当模型有大量算子时，Host 侧 tiling 的累计开销（虽然单个算子亚毫秒）；虚拟机解释执行相对生成机器码的稳态性能差距（表 3 显示多数情况下 DVM 不慢，但 matmul 上有 0.88× 的实例）；以及字节码程序本身的缓存策略——论文说不缓存 kernel，但 Host 侧是否缓存字节码程序未明确说明。

## 7. 面试与工作中怎么讲这篇

**Q：DVM 为什么能把编译时间降低 5 个数量级？**

A：因为它不生成机器码。传统流程要经过多轮方言 lowering、候选 kernel 的硬件测量、代码生成和加载，LayerNorm 上要 37.8 秒；DVM 只在 Host 侧做一次轻量 tiling 然后编码成字节码，0.10 ms。执行靠 NPU 上预编译的虚拟指令函数，解码由标量单元完成并与计算流水化。

**Q：虚拟指令为什么设计成 tile 级而不是标量级？**

A：两个原因：指令数少，编解码时间短；tile 与 Ascend 的 SIMD 架构对齐，计算资源利用率高。代价是指令集要为每类计算定义带 size 参数的 tile 语义，并且要保证本地内存布局统一（由内存类指令在搬运时自动转换布局）。

**Q：pattern-based 和 stacking-based 融合的区别是什么？**

A：pattern-based 是把多个算子的迭代合并，中间结果留在本地内存（向量–向量），或者让立方体和向量单元并行（立方体–向量）；生成的是 meta-kernel。stacking-based 是把已有的 meta-kernel 在空间上（不同 AI Core）或时间上（同一 AI Core 顺序执行）堆叠，时间堆叠不要求算子独立。

**Q：11.77× 是怎么来的？能说明 DVM 很快吗？**

A：是 LayerNorm 上 PT-DVM 相对 Inductor-d 的单实例最大加速。Inductor-d 的动态 kernel 只在 56% 的实例上胜过 eager，所以这个数字更多反映基线的动态 kernel 没覆盖 shape 范围。PT-DVM 相对 PT-eager 的平均加速是 1.32×，相对 Inductor-d 平均 1.63×。

**Q：端侧静态图编译器能从 DVM 学到什么？**

A：即使不能部署完整虚拟机，也可以借鉴运行时 tiling：把 tile 参数做成 kernel 的运行时输入，用 DVM 的轻量代价模型在线选 tile，替代离线分桶 + padding。对控制流，可以用"算子缓冲区 + 流式融合"的思路按真实路径决定融合，而不是枚举所有分支。

## 8. 参考资料

- 原文：[DVM: A Bytecode Virtual Machine Approach for Dynamic Tensor Computation](https://arxiv.org/abs/2603.24239)（arXiv:2603.24239v2，2026-03）
- 开源代码：[mindspore/dvm](https://gitcode.com/mindspore/dvm)
- Ascend 架构抽象与编程模型：论文引用的华为文档"Hardware architecture abstraction"、"Heterogeneous parallel programming model"、"Ascend Operator Library"
- 动态 shape 编译：DietCode（MLSys 2022）、BladeDISC（SIGMOD 2023）、Helix（SC25，"A sample-free compilation framework for efficient dynamic tensor computation"）、DISC（MLSys 2021）
- 动态控制流编译：Tempo（SOSP 2025）、Cocktailer（OSDI 2023）、DyCL（ISSTA 2023）、Nimble（MLSys 2021）
- 延迟执行与图捕获：LazyTensor（[arXiv:2102.13267](https://arxiv.org/abs/2102.13267)）、PyTorch 2 / TorchDynamo（[arXiv:2305.05330](https://arxiv.org/abs/2305.05330)）

<!-- 事实核对记录
1. 11.77× 与 5 个数量级：来自摘要与 §1；11.77× 的具体来源（LayerNorm 上相对 Inductor-d 的单实例最大值）来自 §6.1.1 表 3 与 §6.1.2；
2. 表 3 运行时间加速、表 4 编译时间的全部数值：逐项来自 §6 对应表格；
3. 表 2 动态 shape 范围、基线定义、测试床与软件栈版本：来自 §6；
4. 算法 1 的代价公式 ⌈#tiles/N⌉×(L̃+2)、add 例子中的 820/788/832：来自 §4.2；
5. Inductor-d 在 LayerNorm 上仅 56% 实例胜过 eager、PT-DVM 在 FLOPs <0.007 ms 时略逊于 eager、Inductor-r 在 BERT batch 16 时 OOM：来自 §6.1.2、§6.1.3；
6. 作者单位：论文 HTML 显示 Jingzhi Fang、Xiong Gao 等为 Huawei，Lei Chen 为 HKUST，Jie Zhao 为 Hunan University；本文题头写"华为 / MindSpore 团队"是按一作单位与开源仓库归属的概括；
7. 论文未声明发表会议，本文仅标注 arXiv 2026-03；§5 中关于端侧适用性、前提条件和与 Depth-First 融合结合的讨论为本文作者推演，非论文原文。
-->
