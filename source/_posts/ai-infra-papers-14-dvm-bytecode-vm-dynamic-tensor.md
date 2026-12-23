---
title: AI Infra 论文精读（14）：DVM——用字节码虚拟机让运行时编译重新可行
date: 2026-12-23 15:30:00
categories: [论文精读, 端侧编译器与融合策略]
tags: [论文精读, ai-infra-papers, AI-Infra, Compiler, 算子融合, NPU, 端侧, 性能优化]
math: true
mermaid: true
---

> 论文：DVM: A Bytecode Virtual Machine Approach for Dynamic Tensor Computation（Jingzhi Fang、Xiong Gao、Renwei Zhang、Zichun Ye、Chengnuo Huang、Hui Xu、Xuefeng Jin / 华为；Lei Chen / HKUST 与 HKUST(GZ)；Jie Zhao / 湖南大学；arXiv 2026-03，v2 为 2026-04-02，cc-by-nc-nd 4.0）· [arXiv:2603.24239](https://arxiv.org/abs/2603.24239) · [代码：mindspore/dvm](https://gitcode.com/mindspore/dvm) · 本文约 1.7 万字，阅读约 45 分钟。覆盖范围：arXiv 全文 v2（§1–§8、Algorithm 1–2、Table 1–6、Figure 1–16 的图注与正文描述；论文无附录），以及代码仓库的目录结构、`README.md`、`docs/tutorial.md` 与 `include/dvm.h` 的接口签名（未逐行阅读源码实现）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | DVM: A Bytecode Virtual Machine Approach for Dynamic Tensor Computation |
| 作者与机构 | Jingzhi Fang、Xiong Gao、Renwei Zhang、Zichun Ye、Chengnuo Huang、Hui Xu、Xuefeng Jin（华为）；Lei Chen（HKUST、HKUST(GZ)）；Jie Zhao（湖南大学）。论文脚注标有"共同一作"记号，记号出现在第一作者姓名之后，具体人选以原文 PDF 为准 |
| 发表时间、会议或期刊 | arXiv:2603.24239，2026 年 3 月首发，本文依据的 v2 版本日期为 2026-04-02，分类 cs.PL；正文未注明会议 |
| 原文与官方代码链接 | [arXiv:2603.24239](https://arxiv.org/abs/2603.24239)；代码 <https://gitcode.com/mindspore/dvm>（Apache-2.0，C++） |
| 研究领域 | AI 编译器后端；动态 Shape / 动态图算子的运行时编译；面向 Ascend NPU 的字节码虚拟机；算子融合 |
| 研究对象及硬件平台 | 动态算子（matmul）、动态子图（LayerNorm、addmm、if-else-add）与动态模型（BERT、MMoE、Qwen3-14B、Llama3.1-8B）；硬件为华为 Ascend 910B2 与 Ascend 910 NPU |
| 阅读难度与前置知识 | 中等偏难。需要：编译器基本流程（图捕获、lowering、codegen、autotuning）、算子融合、tile 与局部内存、SIMD 向量单元、SPMD 多核执行模型、字节码虚拟机概念 |
| 复现条件 | Ascend 910B/910 系列 NPU、CANN 8.5.0、torch-npu 2.7.1、triton-ascend 3.4.0、MindSpore 2.7.2/2.8.0；仓库 README 另称支持 c220 与 c310 两种芯片架构，以及算力 ≥ 7.0 的 NVIDIA GPU（如 V100）【原文-仓库文档】 |

**一句话总结**：【原文】DVM 把"为每个动态算子实例生成机器码"换成"在 Host 上把算子程序编码成 tile 级字节码、在 NPU 上由虚拟机解码成虚拟指令直接执行"，使单实例编译时间从秒级降到 0.1 ms 量级，从而让运行时编译在动态模型上重新变得可行，并借此在运行时做更多的算子融合（§1、§3）。

原来有什么问题？动态 Shape 与动态控制流让"离线为所有实例预编译"要么编译时间与内核缓存内存不可接受，要么牺牲优化机会；而现有运行时编译（TorchInductor 等）编译一个算子实例要数十秒，远超算子运行时间【原文 §1】。作者发现了什么？运行时编译失败的根本原因不是"运行时编译"这个思路，而是编译过程本身太重（候选内核实测、多层 dialect 转换、机器码生成与加载）；同时 Ascend NPU 的标量单元、向量单元、Cube 单元与 DMA 各有独立指令队列并行执行，标量解码远快于向量/矩阵/DMA 指令执行，解码开销可以被流水线掩盖【原文 §1、§2.1、§4.3】。提出了什么？一个由"运行时算子编译器 + 算子融合器"组成的实时编译器 DVM：tile 级虚拟指令集（Table 1）、无实测的硬件对齐 tiling 算法（Algorithm 1）与代价模型、字节码程序格式（Figure 7）、设备端虚拟机（Algorithm 2），以及基于符号推导的静态图融合与基于缓冲区的动态图流式融合（§5）。效果如何？相对 TorchInductor、PyTorch-eager 与 MindSpore-graph-O0，算子/模型效率最高提升 11.77×，最大编译时间最高快 5 个数量级【原文 §6】。有哪些限制？仅评估了 Ascend 上可用的编译器作为基线；模型级评估中 PT-DVM 沿用了 Inductor 的融合决策；代价模型不考虑带宽与内存层次；Cube 后融合只支持逐元素向量算子；未报告精度对比（详见 §10、§11）。

**全文阅读地图**：§1 引言先用"算子优化"和"算子融合"两条线说明预编译方法的两种代价（枚举所有实例 → 编译时间与内存；分桶/微内核 → 牺牲效率或要求已知 shape 范围），再把问题重新表述为"运行时编译要么加速、要么隐藏"；§2 介绍 Ascend AI Core 抽象（三类计算单元 + DMA + 独立指令队列）和字节码虚拟机；§3 给出 DVM 总览；§4 是核心：虚拟指令、字节码编译器（tiling + 编码）、虚拟机；§5 讲两类融合（pattern-based、stacking-based）与两种图上的融合策略；§6 在算子、子图、模型三个层级评估运行时间与编译时间；§7 相关工作；§8 结论。读本文时建议把 §4.2 的 Algorithm 1 与 Figure 6 例子、§4.3 的 Algorithm 2 对照着看，这是理解"为什么编译能这么快"的关键。

## 3. 背景知识与技术演进

### 3.1 技术演进五问

**（1）最原始的方案是什么？为什么当时采用它？** 最原始的方案是"一个 shape 一个内核"（one-kernel-per-shape），代表是 XLA、PyTorch/XLA 与 Lazy Tensors 这类系统【原文 §7】。当时采用它是因为静态 shape 能让编译器做最激进的特化：循环展开、寄存器分配、指令调度、tuning 都可以针对一个确切 shape 进行。在"编译一次、运行千万次"的静态模型时代，几十秒的编译时间可以完全摊销。

**（2）传统方案的计算流程、数据流和复杂度是什么？** 【推导】一条典型的编译流程是：图捕获 → 图级优化（融合、布局）→ 多层 IR lowering（dialect 转换）→ 算子级 tiling 搜索与候选内核生成 → 在硬件上实测候选内核（autotuning）→ 生成机器码 → 加载到设备。设一个动态算子有 $S$ 个可能的 shape 实例，每个实例的编译时间为 $T_c$，则离线枚举的总编译时间为 $S\cdot T_c$，内核缓存大小为 $S\cdot K$（$K$ 为单个内核二进制大小）。论文实测 TorchInductor 编译一个 LayerNorm 实例平均约 25.3 s（Table 4：Inductor-r 对 60 个实例的总编译时间 1,517,938.56 ms ÷ 60）【原文 §6.2，除法为本文推导】。

**（3）当规模扩大或硬件变化时，出现什么瓶颈？** LLM 的输入序列长度可变，使算子 shape 动态；控制流使计算图结构动态【原文 §1】。批推理任务可能有数万个可能输入 shape【原文 §1】。此时：离线枚举的编译时间与内存随 $S$ 线性增长；带缓存的即时编译（JIT）会在遇到新 shape 时产生数十秒的服务时间抖动，且缓存内存问题依旧【原文 §1】。

**（4）之前的改进方案解决了什么，又遗留什么问题？** 论文把改进分成两类【原文 §1】。一类是**分桶（bucketing）**【原文 引文 15】：把可能的 shape 范围切成若干桶，每个桶内把各维填充到最大值，只需为每个桶的最大 shape 生成内核；它减少了内核数量，但填充带来无效计算。另一类是**微内核（micro-kernels）**【原文 引文 20–22】：把算子拆成可复制的单元计算块，不同 shape 共享同一组微内核，运行时按 shape 选择；它需要在编译前知道 shape 范围来定义搜索空间，多维动态 shape 下难以高效搜索。Helix【原文 引文 22】离线按架构层次构造微内核，不要求输入 shape 范围，但仍属预编译方法——对于维度数动态、隐式广播、或"计算密集算子与多种逐元素消费者灵活融合"的情况，一个内核无法在不同计算表达式之间复用，必须准备大量内核【原文 §1】。在融合侧，Lazy Tensors 延迟执行以累积图再交给 XLA 编译，但要对累积图做哈希以避免重编译；PyTorch 2 根据 shape 推理选择一条分支并特化 trace，假设不成立就重编译；两者都受耗时的 JIT 重编译困扰【原文 §1】。动态 shape 融合方面，BladeDISC 用 shape 之间的相等关系而非具体值来检查局部性；控制流方面，Tempo 通过 lifting 消除循环模式，DyCL 把动态网络改写成多个静态子网络分别编译，Cocktailer 把控制流逻辑放进 GPU 内核；但这些方法仍不能灵活处理复杂控制流中的融合机会，例如跨多个分支的融合【原文 §7】。

**（5）本文处于技术演进的哪个位置？** 【推导】DVM 站在"运行时编译"这一支上，但它不改进传统的代码生成流程，而是**换掉了代码生成的目标**：从"生成机器码"变成"生成可被设备端虚拟机解释的 tile 级字节码"。它把分桶/微内核那支"预先准备可复用单元"的思想保留下来（预编译好的虚拟指令函数就是微内核），但把"如何用这些单元拼出完整算子"的决策推迟到运行时，并以微秒级的编码完成。因此它既不需要枚举实例，也不要求已知 shape 范围。

### 3.2 关键前置概念

**动态 Shape 与动态图。** 定义：算子张量维度在执行前不确定（动态 Shape），或计算图结构在执行前不确定（动态控制流）。直观例子：LLM 的 `matmul` 输入为 $[m,k]$，$m$ 是当前 batch 的 token 总数；`if-else-add` 子图 $(a>b\ ?\ 2x:4x)+y$ 根据条件走不同分支【原文 §6，Table 2】。最小例子：两个算子 $A+B$ 与 $A+C$，$A$ 的 shape 为 $[1,20]$，$B$ 为 $[b,20]$，$C$ 为 $[c,20]$，只有 $b=c$ 时才能融合（融合后 $A$ 只需加载一次）；若 $b$ 由数据依赖算子（如 `nonzero`）决定，离线就无法确定这个相等条件，即使某些实例确实满足 $b=c$，融合也不会发生【原文 §1】。与本文的关系：这正是 DVM 要把融合决策推迟到运行时的直接动机。

**算子编译器的编译开销来源。** 定义：编译器为一个算子实例产出可执行内核所需的时间。它由三部分构成：图级分析与 IR 转换、算子级 tiling 候选搜索与硬件实测、机器码生成与加载【推导，与 §6.2 对 Inductor 的描述一致】。直观理解：传统编译器像"为每位顾客的脚单独做一双鞋"，而动态模型每天有数万个不同的脚。

**分桶与微内核。** 定义见 3.1（4）。最小例子【推演】：把 $m\in[1,8192]$ 分成 4 个桶，则 $m=100$ 的请求被填充到 2048，MatMul 做 20 倍无效计算。微内核例子【推演】：固定 $16\times16\times16$ 的矩阵乘基本块，任意 $[m,k]\times[k,n]$ 都由它铺满，但边界块利用率低。

**字节码与虚拟机。** 定义：程序被编码成字节码，由虚拟机逐条解码成虚拟指令并执行（解释执行），而不是编译成机器码；Java 与 Python 都有这样的虚拟机【原文 §2.2，引文 16–17】。直观理解：机器码像已印好的书，字节码像乐谱，虚拟机像能即时视奏的乐手。它的好处是不需要生成或加载任何文件，也不需要在执行前编译成机器码；由于字节码逐条解释，解码与执行可以流水线化【原文 §2.2，Figure 4】。与本文的关系：DVM 的"乐谱"是 tile 级的——一个音符对应一整块 tile 的计算，而不是一个标量运算。

**Ascend NPU 的 AI Core 抽象。** 【原文 §2.1，Figure 2–3】每颗 Ascend NPU 有多个可并行的 AI Core；每个 AI Core 有三类计算单元——Scalar 单元（标量计算并把收到的指令分发给对应单元）、Vector 单元（向量计算）、Cube 单元（矩阵计算）——以及局部内存和 DMA 单元（负责不同内存层之间的数据搬运）。Vector、Cube、DMA 各有自己的指令队列，可以并行运行；不同队列的指令之间可能有依赖，必要时由 Scalar 单元向对应单元发射同步指令。典型数据流是：DMA 先把数据从 Global Memory 搬到 Local Memory，Vector/Cube 单元计算并把结果放在 Local Memory，再由 DMA 搬回 Global Memory。执行方式是 SPMD：并行的 AI Core 运行同一份程序处理不同数据，每个核一个线程；Host 侧调用函数时，对应的任务（指定所需 AI Core 数量与任务类型）由 Device 加载并调度到空闲 AI Core 上运行内核函数【原文 §2.1，引文 7】。与本文的关系：Scalar 单元解码字节码、Vector/Cube/DMA 执行虚拟指令，三者并行——这是"解码开销可被隐藏"的硬件前提。

**算子融合与局部内存。** 定义：把多个算子的迭代合并到一个内核中，使中间结果留在局部内存而不写回全局内存。最小例子【原文 §5.1，Figure 8】：$c=a+b$，$c=\sqrt{c}$，融合后 $a+b$ 的结果直接放在局部内存供 `sqrt` 读取，省去一次全局内存的写与读。与本文的关系：融合决策依赖 shape，DVM 让这个决策在运行时基于真实 shape 做出。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 一个 shape 一个内核（XLA、PyTorch/XLA、Lazy Tensors、PyTorch 2 recompile）【原文 §1、§7】 | 对每个遇到的 shape 重新编译 | 每个 shape 都得到充分特化的内核 | 编译时间以秒计，服务期抖动；缓存压力大；Lazy Tensors 需对累积图哈希；PyTorch 2 遇 shape 推理失败就 graph break | 保留"按实例特化"，但把编译目标从机器码换成字节码，单实例 0.05–0.11 ms（Table 4） |
| 分桶【原文 引文 15】 | 填充到桶内最大 shape | 内核数量 = 桶数 | 填充导致无效计算；要求知道 shape 范围 | 不填充，按真实 shape tiling（尾 tile 不填充，Figure 6） |
| 微内核 / Helix【原文 引文 20–22】 | 预编译可复制的单元计算块 | 不同 shape 共享内核 | 需 shape 范围定义搜索空间；多维动态时难搜；无法覆盖灵活融合的组合爆炸 | 虚拟指令函数即"微内核"，但组合方式在运行时编码 |
| TorchInductor dynamic（Inductor-d）【原文 §6】 | 用首个输入生成的尺寸假设只编译一次 | 编译次数少 | 假设不成立触发 JIT；LayerNorm 上只在 56% 实例胜过 PT-eager | 每个实例都编码，但编码只需几十微秒 |
| 动态图方法（Tempo、DyCL、Cocktailer）【原文 §7】 | lifting、拆成多个静态子图、把控制流放进内核 | 处理循环/分支/递归 | 跨多分支等复杂控制流的融合仍不支持 | 流式融合：算子进缓冲区即决策，遇不可融合或需回传 Host 时冲刷（§5.2，Figure 10） |

## 4. 问题定义与瓶颈分析

### 4.1 输入、输出、目标、约束与假设

【原文 §3、§5】**输入**：一个由基本算子（如 `matmul`、`add`、`sqrt`）组成的计算图，其中算子 shape 可能动态（部分维度在执行时才知道），图结构也可能动态（分支在执行时才知道）；复合算子先被分解为基本算子，例如 `addmm` 分解为 `matmul` 与 `add`【原文 §3】。**输出**：在 Ascend NPU 上高效执行每个（融合后的）算子实例，且不需要为所有可能的实例预先准备内核。**目标**：最小化包含编译开销在内的算子/模型端到端运行时间，同时控制编译内存占用【原文 §1】。**约束**【推导，综合 §4–§5】：tile 的活跃数据不超过局部内存；tile 尺寸对齐硬件指令宽度；依赖关系需要同步指令；Cube 后融合只支持逐元素向量算子，且向量算子要能从一个矩阵 tile 的输出获得完整输入【原文 §4.2】。**假设**：目标硬件具有并行运行的不同类型计算流（标量/向量/矩阵）【原文 §1】；预编译的虚拟指令函数已经存在。

### 4.2 根因与表象

**表象**是"动态 shape 导致重编译、服务时间抖动"。**根因**【推导】是传统编译流程为"编译一次、运行多次"设计，其成本分布在三处：(a) 候选内核生成与硬件实测；(b) 重型的图级分析与多层 dialect 转换；(c) 机器码生成与加载。论文对 Inductor 的描述直接点明："Inductor-r 和 Inductor-d 都会进行多次硬件候选内核测量、重型的图级分析和漫长的编译流程（例如多次 dialect 转换）"【原文 §6.2】。只要这三处不被绕开，无论把编译放在离线还是运行时，成本都相同；而放在离线又必须乘以实例数。

### 4.3 最小反例与定量例子

**融合丢失的反例**已在 3.2 给出（$A+B$、$A+C$，$b$ 由 `nonzero` 决定）【原文 §1】。**编译时间的定量例子**【原文 §1、§6.2】：论文实验中 TorchInductor 编译一个算子实例需要数十秒，可能超过算子运行时间的数万倍；Table 4 显示 Inductor-r 在 LayerNorm 上的最大单实例编译时间为 37,802.36 ms，而 PT-DVM 为 0.10 ms。

**目标与指标的区分**【原文 §6 Metrics】：论文使用两个指标——(1) 算子/子图/模型实例的运行时间（计入 Host 侧开销，例如动态计算缓冲区 shape），(2) 编译时间。对 Inductor，运行时间不含编译时间（编译在测试前完成）；对 DVM，编译与运行交织，只把 Host 侧时间计入编译时间。算子/子图运行时间取 100 次执行的平均，模型取 10 次；每次执行前清空 L2 缓存【原文 §6】。【推导】因此 Table 4 的"Total CT / Total RT"是衡量"编译开销相对于执行是否可忽略"的核心口径，而不是把编译时间与带宽或搬运字节数混为一谈。

## 5. 核心洞察与创新点

### 5.1 创新一：用字节码虚拟机替代机器码生成（运行时算子编译器）

**观察到什么现象？** NPU 上已经有一个可编程的 Scalar 单元在分发指令，而且 tile 级的计算（一段向量的加、一个矩阵 tile 的乘）可以写成预编译好的函数；真正昂贵的不是"决定怎么算"，而是"把决定变成机器码"【推导，基于 §2.1 与 §4.1】。**为什么可以利用？** 因为对给定算子类型，tile 的划分只依赖 shape 与局部内存大小，可以用一个无实测的轻量算法在 Host 上算出（Algorithm 1），然后把"哪个指令、哪些地址、多大尺寸"编码成字节码；设备端只需解码并调用预编译函数（Algorithm 2）。**改变了传统方案的哪一步？** 把"lowering → autotuning → 机器码生成 → 加载"替换成"tiling → 编码（Host）→ 解码（Device）"【原文 §2.2 Figure 4、§3】。**收益来自哪里？** 来自减少编译期工作（无候选实测、无机器码生成），而不是减少运行期计算或搬运。**代价是什么？** 每条虚拟指令需要解码；虚拟指令内部的调度、寄存器分配是固定的，无法针对实例再优化。**去掉会怎样？** 回到秒级编译，运行时编译在动态模型上不可行【原文 §1】。

### 5.2 创新二：tile 级（而非标量级）字节码与虚拟指令

【原文 §4.1】每条虚拟指令对应设备上一个执行"某类计算的一个 tile"的内核函数，例如 $\mathsf{Add(xd,xm,xn,size)}$ 对地址 $\mathsf{xm}$、$\mathsf{xn}$ 处的两个输入张量 $\mathsf{A[size]}$、$\mathsf{B[size]}$ 做加法并写到 $\mathsf{xd}$。相对标量级虚拟指令有两个优势：(1) 同一程序所需指令更少，编码与解码时间更短；(2) tile 与 Ascend NPU 的 SIMD 架构对齐，计算资源充分利用【原文 §4.1】。此外，DVM 保证局部内存中的数据布局与计算类虚拟指令期望的一致，由访存类指令在全局与局部内存之间搬运时自动完成布局转换，因此不需要为不同布局设计不同的计算指令，指令集规模更小【原文 §4.1】。【推导】代价是：tile 级指令的粒度决定了"解码/计算比"的下限——tile 很小时解码开销占比上升（见 §11）。

### 5.3 创新三：硬件对齐、无实测的 tiling 算法与轻量代价模型

【原文 §4.2】为不同类型的（融合）算子设计专用 tiling 模板，用硬件资源约束与轻量代价模型剪枝。向量算法的 tiling 见 Algorithm 1（§7 详解），代价为 $\lceil \mathsf{\#tiles}/N\rceil\cdot(\tilde L+2)$，其中 $N$ 是 AI Core 数，$\tilde L$ 是 tile 大小，常数 2 表示每个 tile 的额外开销（如解码字节码）；该式建模的是所有 AI Core 中瓶颈核的负载【原文 §4.2】。矩阵算子的每个 tile 输出为二维以对齐 Cube 单元内建指令，tiling 后再选择 swizzle 策略【原文 §4.2】。【推导】收益：编译时间与 shape 无关地稳定在微秒级，且不需要在目标硬件上做任何测量；代价：代价模型不建模带宽、缓存与尾效应，对 MatMul 这类对 tiling 极敏感的算子可能不如 autotuning（§10 中 matmul 的最小加速比为 0.88 即是证据）。

### 5.4 创新四：静态图符号推导融合 + 动态图运行时流式融合；pattern-based 与 stacking-based 两类融合

【原文 §5】融合分两类：**pattern-based fusion** 按特定模式合并多个算子的迭代，Ascend 上有两种典型模式——向量算子之间的融合、Cube 与向量算子之间的融合；由此生成的内核（含单个未融合算子的内核）称为 **meta-kernel**。**stacking-based fusion** 把不同的 meta-kernel 在空间与时间上堆叠：空间堆叠把相互独立的算子的 tile 调度到不同 AI Core 以提高利用率；时间堆叠把不同算子的 tile 调度到同一 AI Core 顺序执行以减少运行时调度开销，且不要求算子相互独立【原文 §5.1，Figure 9】。静态图上用符号推导检查融合条件；动态图上用算子缓冲区让执行延迟，基于真实 shape 与执行路径做流式融合，因此不需要缓存融合决策【原文 §5.2】。【推导】这一创新本身是已有技术（模式融合、符号推导、惰性执行）的组合，但其可行性完全建立在创新一之上：只有每个融合组的编译只需几十微秒，才敢在运行时反复做融合决策。

### 5.5 创新五：三层流水线隐藏编译开销

【原文 §3】DVM 通过三种流水线隐藏编译开销：(1) 不同融合算子的字节码生成与解释相互流水；(2) 同一程序内字节码解码与指令执行流水；(3) 依赖硬件特性——不同类型计算流并行、标量解码远快于指令执行【原文 §1、§4.3】。

### 5.6 新旧方案对照与数据流

| 维度 | 传统编译（Inductor 等） | DVM |
|---|---|---|
| 编译产物 | 机器码内核，需生成与加载文件 | 内存中的字节码程序（header + body），不生成/加载文件【原文 §2.2】 |
| 编译位置与时间 | 执行前，数十秒/实例（LayerNorm、if-else-add 上）| 运行时 Host 侧，0.05–0.11 ms/实例（Table 4） |
| tiling 决策 | 候选搜索 + 硬件实测 | 约束剪枝 + 解析代价模型，无实测 |
| 设备端执行 | 直接执行机器码 | Scalar 单元解码 → 调用预编译虚拟指令函数 |
| 融合决策时机 | 编译前（静态图）或重编译 | 静态图：符号推导；动态图：运行时流式 |
| 内核/决策缓存 | 需要，随 shape 数增长 | 不缓存（动态场景），内存高效【原文 §3】 |

```mermaid
graph LR
  subgraph TRAD["传统编译"]
    A1["图捕获"] --> A2["图级优化"] --> A3["IR lowering"] --> A4["候选内核 + 硬件实测"] --> A5["机器码生成/加载"] --> A6["设备执行"]
  end
  subgraph DVMG["DVM"]
    B1["基本算子图 + 真实 shape"] --> B2["融合决策: 符号推导 / 流式"] --> B3["Algorithm 1 tiling"] --> B4["字节码编码 Header+Body"] --> B5["Host→Device 发送字节码"]
    B5 --> B6["每个 AI Core: Scalar 解码"] --> B7["Vector / Cube / DMA 执行虚拟指令"]
  end
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：DVM 的所有创新都服务于一个不等式——<b>每个实例的编码时间 ≪ 该实例的运行时间，或编码下一算子的时间 ≤ 执行当前算子的时间</b>。只要这个不等式成立，运行时编译就从"服务期不可接受的停顿"变成"可忽略的 Host 侧开销"。</div>

图 A（§5）：Host 侧"tiling → 编码"与 Device 侧"Scalar 解码 → 三个单元执行"的结构图，标出每条边上传的是什么。蓝色为 Host 侧编译逻辑，橙色为 AI Core 内的执行单元，绿色为存储层次。

```mermaid
graph LR
  subgraph HOST["Host 侧：每个实例编码 0.05–0.11 ms（Table 4 最大编码时间）"]
    G["基本算子图 G + 真实 shape"] --> T["Algorithm 1 ShapeTiling：无硬件实测，按局部内存 M 与核数 N 剪枝 → tile 化的图 G'"]
    T --> ENC["字节码编码：header（KernelType、CodeSize、TileNum）+ body（Insn_ID、Insn_Len、src、dst、ComputeSize、附加信息），自动插入同步"]
  end
  subgraph DEV["Device 侧：SPMD，每个 AI Core 运行一份虚拟机（Algorithm 2）"]
    VM["Scalar 单元：按 Insn_ID 查表得到虚拟指令函数，p += Insn_Len 逐条解码"]
    VM -->|"访存类指令额外接收 tile ID i，用于算全局地址"| DMA["DMA 单元：Load / ViewLoad / Store / ViewStore"]
    VM --> CUBE["Cube 单元：矩阵 tile 指令（二维输出对齐内建指令）"]
    VM --> VEC["Vector 单元：向量 tile 指令（Add、Broadcast 等）"]
    DMA --> LM[("Local Memory：tile 大小上限 = M / 活跃算子峰值")]
    CUBE --> LM
    VEC --> LM
    LM --> DMA
  end
  ENC -->|"发送字节码程序：只在内存中，不生成也不加载文件"| VM
  GM[("Global Memory")] -->|"Load / ViewLoad：Global → Local，搬运时顺带完成布局转换"| DMA
  DMA -->|"Store / ViewStore：Local → Global 写回"| GM
  classDef host fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef unit fill:#ffe0b2,stroke:#ef6c00,color:#000;
  classDef mem fill:#c8e6c9,stroke:#2e7d32,color:#000;
  class G,T,ENC host;
  class VM,DMA,CUBE,VEC unit;
  class LM,GM mem;
```

*看图要点：Host 只做"决定 tile 怎么切、每条指令带什么参数"这两件标量运算，产物是一段可发送的字节码；真正耗时的机器码生成与加载被彻底去掉。设备端每个核用同一份字节码、靠 tile ID 处理不同数据——这就是"编码时间 ≪ 运行时间"的结构性来源。*

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值范围 | 是否决策变量 |
|---|---|---|---|---|
| $S$ | 动态算子在服务期内出现的不同 shape 实例数 | 个 | 1 ~ 数万【原文 §1】 | 否（由工作负载决定） |
| $R$ | 每个实例平均执行次数 | 次 | ≥ 1 | 否 |
| $T_c$ | 传统后端编译一个实例的时间 | ms | 实测 522 ~ 37,802（Table 4 最大值） | 否 |
| $T_r$ | 一个实例的运行时间 | ms | 实测 0.05 ~ 数十 ms | 否 |
| $T_e$ | 字节码编码（含 tiling）时间 | ms | 实测 0.05 ~ 0.11（Table 4 最大 CT） | 否 |
| $K$ | 单个机器码内核的二进制大小 | MB | 论文未给出 | 否 |
| $G$、$G'$ | 基本算子计算图、tile 化后的图 | — | — | — |
| $S_d$ | $G$ 的主导 shape（覆盖所有空间维的最大维数与最大尺寸） | 维向量 | — | 否 |
| $M$ | 局部内存大小 | 元素或字节（论文未说明单位，本文按元素计）【推演】 | 硬件常量 | 否 |
| $n_{\mathsf{max}}$ | $G$ 中活跃算子数的峰值 | 个 | ≥ 1 | 否 |
| $T_{\mathsf{max}}$ | tile 大小上限 $= M/n_{\mathsf{max}}$ | 同 $M$ | — | 否 |
| $L$、$L'$、$\ell$、$t$ | 当前 tile 大小、沿维 $i$ 切分前的每片大小、维 $i$ 的长度、维 $i$ 上的 tile 长度 | 元素 | — | $t$ 是决策变量 |
| $\tilde L$ | 某个 tiling 方案的 tile 大小 | 元素 | ≤ $T_{\mathsf{max}}$ | 是 |
| $\mathsf{\#tiles}$ | tile 总数 | 个 | — | 由 $\tilde L$ 决定 |
| $N$ | 参与执行的 AI Core 数 | 个 | 硬件常量（实验平台 40 核示例）【原文 Figure 6 例子】 | 否 |
| $W$ | 硬件指令宽度 | 字节 | 32 B【原文 Figure 6 例子】 | 否 |
| $E$ | 主导 shape 的元素总数 | 元素 | — | 否 |
| $d$ | 每条虚拟指令的解码时间 | ns | 硬件常量【推演】 | 否 |
| $\tau_j$ | 第 $j$ 条虚拟指令的执行时间 | ns | — | 否 |
| $\varepsilon$ | 可接受的编译开销比例 | 无量纲 | 业务目标【推演】 | 否 |

### 6.2 公式一：三种编译策略的端到端时间与内存模型

**它解决什么问题？** 回答"为什么运行时编译以前不可行、DVM 为什么可行"，并给出可行性的判据。

**从什么出发？** 【推演】把一个动态算子在服务期内的总代价写成编译时间与运行时间之和。设每个实例运行 $R$ 次：

- 离线枚举全部实例：$\displaystyle T_{\mathsf{offline}}=\sum_{i=1}^{S}T_c+R\sum_{i=1}^{S}T_{r,i}$，内存 $\;S\cdot K$。
- 运行时 JIT + 缓存（Inductor-r）：编译次数等于实际出现的实例数 $S'$，$\displaystyle T_{\mathsf{jit}}=\sum_{i=1}^{S'}T_c+R\sum_{i=1}^{S'}T_{r,i}$，且每个新实例首次出现时停顿 $T_c$；内存 $\;S'\cdot K$。
- 字节码 VM：每个实例每次运行都编码，但编码只占运行的 $\varepsilon_{\mathsf{vm}}=T_e/T_r$：$\displaystyle T_{\mathsf{vm}}=\sum_{i=1}^{S'}(1+\varepsilon_{\mathsf{vm}})\,R\,T_{r,i}$，内存 ≈ 0（不缓存内核与融合决策【原文 §3】）。

**每一步的依据与含义。** 第一项是编译代价，它只与"编译次数 × 单次编译时间"有关，与运行次数无关；第二项是运行代价。离线枚举与 JIT 的差别只在编译发生的时机（以及 $S$ 与 $S'$ 的差别），总量级相同——这正是论文说"预编译方法本质上无法处理一般动态性"的原因【原文 §1】。字节码 VM 把第一项压到与第二项成比例，于是总代价由运行时间主导。

**成立条件。** (i) 编码在 Host 上进行且能在运行之间或与运行重叠完成；(ii) 设备端虚拟机的解释开销已被流水线掩盖（§6.4）；(iii) 虚拟指令函数已预编译。

**可行性判据。** 【推演】运行时编译可行的充要条件是单实例编译时间满足 $T_{\mathsf{compile}}\le\varepsilon\cdot T_r$（可接受的开销比例），或者更强地，$T_{\mathsf{compile}}^{(k+1)}\le T_r^{(k)}$（第 $k+1$ 个算子的编译能藏进第 $k$ 个算子的执行里）。

**小规模数值手算。** 取 LayerNorm 的 Table 4 数据（60 个实例，每个 100 次执行）【原文 §6.2】，按实例平均的值为本文计算【推演】：

| 量 | Inductor-r | Inductor-d | PT-DVM |
|---|---|---|---|
| 总编译时间 Total CT | 1,517,938.56 ms | 108,446.42 ms | 1.51 ms |
| 总运行时间 Total RT | 282.74 ms | 357.43 ms | 271.14 ms |
| 单实例平均编译时间（CT ÷ 60） | 25,299 ms ≈ 25.3 s | 1,807 ms | 0.0252 ms = 25.2 µs |
| 单实例平均运行时间（RT ÷ 60 ÷ 100） | 0.0471 ms | 0.0596 ms | 0.0452 ms |
| 编译/运行比 | $5.37\times10^{3}$ | $3.03\times10^{2}$ | $5.57\times10^{-3}$ |
| 端到端总时间（CT + RT） | 1,518.22 s | 108.80 s | 0.2727 s |

逐项验算：$1{,}517{,}938.56+282.74=1{,}518{,}221.3$ ms $\approx 1518.2$ s；$1.51+271.14=272.65$ ms；二者之比 $1{,}518{,}221/272.65\approx 5.57\times10^{3}$。即在这 60 个实例上，Inductor-r 的总时间中 99.98% 是编译，而 DVM 的编译只占 0.56%。

再用【推演】的服务场景放大：LLM 批推理有 $S=10{,}000$ 个可能 shape（论文说"数万个"【原文 §1】），每个出现 1 次（$R=1$），$T_c=25.3$ s、$T_r=4.7$ ms 沿用上表。离线枚举或首次 JIT 的编译总量 $=10^4\times25.3\ \mathrm{s}=2.53\times10^{5}\ \mathrm{s}\approx70.3$ 小时；运行总量 $=47$ s。字节码 VM：$10^4\times(4.52+0.0252)\ \mathrm{ms}=45.5$ s。若单个机器码内核 $K=1$ MB【假设】，缓存需 10 GB；DVM 不缓存。

**边界与特殊情况。** 当 $R\to\infty$ 且 $S$ 很小时，离线编译被完全摊销，DVM 没有编译时间优势，只剩融合机会与 tiling 质量的比拼——这正是静态图场景；仓库文档也说明静态 Shape 下字节码只需生成一次、之后只做地址重定位【原文-仓库文档 tutorial.md §2.2】。当 $T_r$ 极小（论文报告 FLOPs 小于 0.007 ms 的 if-else-add 实例）时，$\varepsilon_{\mathsf{vm}}$ 上升，DVM 略慢于 PT-eager【原文 §6.1.2】——这是模型 (iii) 项失效的边界。

### 6.3 公式二：tiling 代价模型与 Algorithm 1 的逐步推导

**它解决什么问题？** 在不测量硬件的前提下，给定 shape、局部内存与核数，选出一个"瓶颈核负载最小"的 tile 大小。

**出发点。** 【原文 §4.2】代价 $\;\mathsf{cost}(\tilde L)=\big\lceil \mathsf{\#tiles}/N\big\rceil\cdot(\tilde L+2)$，其中 $\mathsf{\#tiles}=\lceil E/\tilde L\rceil$（对一维展开的主导 shape），约束 $\tilde L\le T_{\mathsf{max}}$ 且 $\tilde L$ 对齐到 $W$ 换算的元素数。

**推导（七步）。**
1. **物理含义**：每个 AI Core 分到 $\lceil \mathsf{\#tiles}/N\rceil$ 个 tile（Algorithm 2 第 4 行的 $m$），每个 tile 耗时近似为"数据量 $\tilde L$ + 固定开销 2"，最慢的核决定总时间。
2. **单调性**：对固定的 $k=\lceil \mathsf{\#tiles}/N\rceil$，代价随 $\tilde L$ 单调递增，所以在同一 $k$ 内应取最小可行的 $\tilde L$。
3. **跨档比较**：档 $k$ 要求 $\mathsf{\#tiles}\le kN$，即 $\tilde L\ge E/(kN)$；该档最小代价为 $k\cdot(E/(kN)+2)=E/N+2k$。因此 $k=1$ 永远不劣于 $k\ge2$，最优解是 $\tilde L^\ast=\lceil E/N\rceil$，即"让每个核恰好拿一个 tile 的最小 tile"。
4. **对齐**：$\tilde L$ 向上取整到 $W$ 对应的元素数（fp16、32 B → 16 个元素），但要保证 $\mathsf{\#tiles}$ 不超过 $N$【原文 §4.2：向上取整且尾 tile 不填充】。
5. **内存约束**：若 $\lceil E/N\rceil>T_{\mathsf{max}}$（数据远大于 $N\cdot T_{\mathsf{max}}$），则只能在 $\tilde L\le T_{\mathsf{max}}$ 内取，此时 $k\ge2$，最优是"在满足 $k$ 最小的前提下取最小 $\tilde L$"，等价于取最大的 $t$ 使 $t\cdot L'\le T_{\mathsf{max}}$ 中代价最小者（Algorithm 1 第 13–15 行）。
6. **多维**：从最外维开始（第 5 行），逐维尝试缩小（第 9–11 行），直到某维上"存在落在上限内的 tile 尺寸"（第 12 行）再用代价模型选 $t$（第 14 行）；广播或归约维（长度为 1）跳过（第 16–19 行）。
7. **非主导算子**：其余算子按主导 shape 的切分同步设置（第 16–19 行）。

**手算一（论文 Figure 6 例子）【原文 §4.2】。** 两个 fp16 张量 $[32,1024]$ 相加，$E=32\times1024=32{,}768$ 个元素，$N=40$，$W=32$ B（即 16 个 fp16 元素）。整个张量能放进局部内存，所以只需 $\mathsf{\#tiles}\le40$：

| $\tilde L$ | $\mathsf{\#tiles}=\lceil 32768/\tilde L\rceil$ | 尾 tile | $k=\lceil\mathsf{\#tiles}/40\rceil$ | 代价 $k(\tilde L+2)$ |
|---|---|---|---|---|
| 819 | 41（$819\times40=32{,}760<32{,}768$） | 8 | 2 | 1,642 |
| **820** | 40 | $32768-39\times820=788$ | 1 | **822** |
| 832 | 40 | $32768-39\times832=320$ | 1 | 834 |
| 1024 | 32 | 0 | 1 | 1,026 |
| 2048 | 16 | 0 | 1 | 2,050 |

最小代价在 $\tilde L=820$（tile 数 40，尾 tile 788）——与论文一致；随后向上对齐到 16 的倍数得 832，尾 tile 320 不填充【原文 §4.2】。注意从 819 到 820 代价减半，这就是"多一个 tile 就让一半的核做两倍工作"的档位效应。

**手算二（内存受限情形）【推演】。** 设向量融合算子的主导 shape $S_d=[256,8192]$（fp16，$E=2{,}097{,}152$），局部内存 $M=131{,}072$ 个 fp16 元素（256 KB）【假设】，$n_{\mathsf{max}}=3$，则 $T_{\mathsf{max}}=\lfloor131072/3\rfloor=43{,}690$；$N=32$。Algorithm 1 的执行：

- 初始 $L=2{,}097{,}152>T_{\mathsf{max}}$，$i=0$（最外维），$\ell=256$。
- 第 9 行：$L/\ell=8192\le T_{\mathsf{max}}$，进入 else 分支：$L'=8192$；候选 $t\in\{1,\dots,\lfloor43690/8192\rfloor=5\}$，代价如下：

| $t$ | $L=t\cdot L'$ | $\mathsf{\#tiles}=\lceil256/t\rceil$ | $k=\lceil\mathsf{\#tiles}/32\rceil$ | 代价 $k(L+2)$ |
|---|---|---|---|---|
| 1 | 8,192 | 256 | 8 | 65,552 |
| 2 | 16,384 | 128 | 4 | 65,544 |
| 3 | 24,576 | 86 | 3 | 73,734 |
| **4** | 32,768 | 64 | 2 | **65,540** |
| 5 | 40,960 | 52 | 2 | 81,924 |

- 选 $t=4$，$L=32{,}768\le T_{\mathsf{max}}$，循环结束；所有非广播维的第 0 维设为 4，得到 64 个 $[4,8192]$ 的 tile，每个核 $\lceil64/32\rceil=2$ 个。
- **解读**：在"数据远大于 $N\cdot T_{\mathsf{max}}$"的区域，模型倾向于"在 $k$ 最小的档内取最大 tile"以摊薄每个 tile 的固定开销 2；而在手算一"数据与 $N\cdot T_{\mathsf{max}}$ 同量级"的区域，模型倾向于"填满所有核"。常数 2 的引入使 $t=4$ 以 4 个单位的优势胜过 $t=2$，这说明该模型在 $k$ 相同时的判别完全依赖这个启发式常数，而非带宽或缓存行为（见 §11）。

**边界情况。** 若最外维缩到 1 仍超出上限，则进入下一维（第 20 行）；尾 tile 的大小由 `tile_size` 字段描述，不填充全局内存【原文 §4.2】。矩阵算子不适用本算法，其 tile 输出固定为二维并对齐 Cube 内建指令【原文 §4.2】。

### 6.4 公式三：解码开销的隐藏条件

**它解决什么问题？** 解释为什么"解释执行"不会拖慢运行。**模型【推演】。** 设一个 tile 的字节码有 $J$ 条虚拟指令，第 $j$ 条解码 $d$、执行 $\tau_j$。串行时每 tile 耗时 $\sum_j(d+\tau_j)$；若解码（Scalar）与执行（Vector/Cube/DMA）流水，则每 tile 耗时近似 $\max\big(J\,d,\ \sum_j\tau_j\big)$ 加上流水线填充/排空。隐藏条件是 $J\,d\le\sum_j\tau_j$。

**手算【推演，数值为假设】。** 一个 $[4,8192]$ fp16 的向量融合 tile（16 KB）有 $J=5$ 条指令（2 次 Load、2 次向量运算、1 次 Store），$d=20$ ns，则 $Jd=100$ ns。执行侧：每次 DMA 搬 16 KB，按每核 32 GB/s 计约 512 ns，两次共 1,024 ns；两次向量运算各处理 8192 个元素，按每核 200 G 元素/s 计各约 41 ns；$\sum\tau_j\approx1{,}106$ ns。比值 $Jd/\sum\tau_j\approx9\%$，解码可被完全掩盖。若 tile 缩到 16 个元素（例如 $b=1$、$h=16$ 的极小实例），DMA 与计算时间按比例缩小到约 2 ns 量级而 $Jd$ 不变，比值反转，解码成为瓶颈——这给出了 §11 反例的定量判据。

**成立条件。** (1) 硬件的标量解码与向量/矩阵/DMA 执行在不同单元并行【原文 §2.1】；(2) 字节码逐条解释，可以边解码边执行【原文 §2.2】；(3) tile 足够大。论文的定性结论与此一致："解码运行标量计算，远快于向量/矩阵/DMA 指令"【原文 §4.3】。

## 7. 算法执行流程

### 7.1 整体流程

【原文 §3、§4】整体分四段：

1. **分解与融合决策**（Host）。复合算子分解为基本算子；静态图上按符号推导分组、按预定义规则切分成融合子图（Cube 算子尝试与后续逐元素向量算子融合；向量算子之间迭代空间可合并则 pattern-based 融合，否则 stacking-based 融合）；动态图上算子进入缓冲区即按同样规则决策，遇"新算子不可融合"或"结果需回传 Host"时冲刷【原文 §5.2】。
2. **Shape tiling**（Host，Algorithm 1）。输入基本算子图 $G$ 与局部内存大小 $M$，输出 tile 化的图 $G'$。每个算子的 tile 形状、tile 总数在这一步确定。
3. **字节码编码**（Host，§4.2）。为每个融合算子生成程序：header（KernelType、CodeSize、tile 总数）+ body（每个操作的指令 ID、指令长度、src/dst tile 地址、ComputeSize 及附加信息如 `Select` 的 cond），并自动插入必要的同步操作【原文 §4.2，Figure 7】。
4. **解码执行**（Device，Algorithm 2）。按程序所需激活 AI Core，tile 均匀分配；每个核上的虚拟机解码字节码并调用虚拟指令函数；访存类指令额外接收 tile ID 以计算全局地址【原文 §3、§4.3】。

### 7.2 模块伪代码

```text
# Host 侧：对每个融合算子实例
function compile_and_launch(G, shapes, M_local, N_cores):
    G' <- ShapeTiling(G, M_local)              # Algorithm 1；矩阵算子走二维 tile 模板
    for each op in G' (按拓扑序):
        emit bytecode(op): {Insn_ID, Insn_Len, src[], dst[], ComputeSize, extras}
        if 需要同步: emit Sync()                # 自动插入
    header <- {KernelType, CodeSize = len(body), TileNum = #tiles}
    send(header + body) to device
    launch VM kernel with block_dim = min(N_cores, #tiles)

# Device 侧：每个 AI Core 运行一份（Algorithm 2）
function vm(P, I):                               # I: 指令 ID -> 虚拟指令函数
    id <- 当前 AI Core 编号; N <- P 指定的核数; M <- P.TileNum
    m <- ceil(M / N)
    for i in [m*id, min(M, m*(id+1))):           # 本核负责的 tile 区间
        p <- code body 起始地址
        while p 未到 body 边界:
            b <- 地址 p 处的操作字节码
            f <- I[b.Insn_ID]
            if f 是访存指令: f(b, i)              # 用 tile ID 计算全局地址
            else:             f(b)
            p <- p + b.Insn_Len
```

**每一步的输入输出与开销。** ShapeTiling 的复杂度为 $O(\text{维数}\times\text{候选}t\text{ 数}\times|G|)$，纯 Host 标量运算；编码的开销与算子数成正比，与 shape 大小无关；设备端每 tile 解码 $J$ 条指令，执行 $J$ 次 tile 级计算与搬运。

### 7.3 最小非平凡例子：动态 M 的 MatMul + Bias（addmm）从程序到虚拟指令

**问题设定【推演，数值为本文假设，机制遵循原文】。** `addmm`：$Y=\mathrm{MatMul}(A_{[M,K]},B_{[K,N]})+\mathrm{bias}_{[N]}$，fp16，$K=256$、$N=256$ 固定，$M$ 动态（LLM 中 $M$ 为 token 数）；本次实例 $M=300$。Cube 内建指令按 $16\times16\times16$ 分形【假设】，输出 tile 取 $128\times128$【推演】，参与执行的 AI Core 数 $N_{\mathsf{core}}=4$。

**第 1 步：分解与融合决策。** `addmm` 分解为 `matmul` + `add`【原文 §3】。符号推导：`matmul` 输出的迭代空间符号为 $[M,N]$，`add` 的输入之一是该输出，另一个是 $\mathrm{bias}$ 沿 $M$ 广播后同样为 $[M,N]$；两者迭代空间可合并，且 `add` 是 Cube 算子之后的逐元素向量算子，命中 cube-vector 模式【原文 §5.2】，融合为一个 Mix 类 meta-kernel（仓库中的 `kMix`【原文-仓库文档 tutorial.md §4.3】）。约束：向量算子要能从一个矩阵 tile 的输出取得完整输入【原文 §4.2】——因此 bias 的 tile 取对应列块、沿行广播。

**第 2 步：Shape tiling（矩阵模板）。** 输出 $[300,256]$ 按 $128\times128$ 切分：行方向 $\lceil300/128\rceil=3$ 块（行区间 $[0,128)$、$[128,256)$、$[256,300)$，最后一块只有 44 行，不填充），列方向 $256/128=2$ 块，共 $M_{\mathsf{tiles}}=3\times2=6$ 个 tile。tile 编号 $i\in[0,6)$，行块 $r=\lfloor i/2\rfloor$，列块 $c=i\bmod 2$，起始行 $r_0=128r$，行数 $m_i=\min(128,\,300-128r)$，起始列 $c_0=128c$。局部内存核算：每个 tile 需要同时容纳 $A$ tile（最多 $128\times256$）、$B$ tile（$256\times128$）、输出 tile（$128\times128$）与广播后的 bias（$128\times128$），合计 $131{,}072$ 个 fp16 元素 = 256 KB【推演，与 6.3 手算二的 $M$ 一致，这里 $n_{\mathsf{max}}=4$】。

**第 3 步：字节码编码。** header：$\{\mathsf{KernelType}=\textsf{Mix},\ \mathsf{TileNum}=6,\ \mathsf{CodeSize}=\text{body 字节数}\}$。body 中每个 tile 的指令序列（$i$ 为运行时的 tile ID）：

| # | 虚拟指令 | 关键字段 | 作用 |
|---|---|---|---|
| 1 | `ViewLoad(A_t, A, tile_stride=[256], tile_size=[m_i,256], tile_dims=2)` | src 基址 $A+r_0\cdot K$ | 行内连续、行间跨 256 元素，非连续 tile |
| 2 | `ViewLoad(B_t, B, tile_stride=[256], tile_size=[256,128], tile_dims=2)` | src 基址 $B+c_0$ | 取 $B$ 的列块 $[c_0,c_0+128)$ |
| 3 | `MatMul(C_t[m_i,128], A_t, B_t)`【推演记法，Table 1 未列出矩阵指令】 | ComputeSize 由 $m_i,128,256$ 决定 | 一个 tile 的矩阵乘；$K$ 循环是在指令内部还是字节码层展开，论文未明确说明 |
| 4 | `Load(bias_t, bias + c_0, tile_stride=128, tile_size=128)` | 128 个元素 | 对应列块的 bias |
| 5 | `Broadcast(bias2d, bias_t, M=1, size=m_i, N=128)` | $[1,1,128]\to[1,m_i,128]$ | 沿行广播【原文 Table 1】 |
| 6 | `Add(out_t, C_t, bias2d, size=m_i×128)` | 逐元素相加【原文 Table 1】 | bias 相加 |
| 7 | `ViewStore(Y + r_0·N + c_0, out_t, tile_stride=[256], tile_size=[m_i,128], tile_dims=2)` | dst 列间跨 256 元素 | 写回全局内存的列块 |

此外在 3 与 6 之间、6 与 7 之间由编码器自动插入同步操作（Cube 单元与 Vector 单元、Vector 单元与 DMA 之间的依赖）【原文 §4.2 末段、§2.1】。每个 tile 共 7 条虚拟指令外加同步指令；若按标量级指令展开，仅矩阵乘就需要 $300\times256\times256\approx1.97\times10^{7}$ 次乘加对应的标量操作，这就是 5.2 所述"tile 级指令数更少"的直观来源。

<div class="f14-figb">
<style>
.f14-figb{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:12px;line-height:1.45}
.f14-figb-title{font-weight:bold;font-size:14px;margin-bottom:4px;color:#222}
.f14-figb-lg{font-size:12px;color:#222;margin:4px 0 8px}
.f14-figb-sw{display:inline-block;width:14px;height:14px;vertical-align:-2px;margin:0 4px 0 8px;padding:0;border:1px solid #777;border-radius:2px}
.f14-figb-cols{display:flex;flex-wrap:wrap;gap:10px}
.f14-figb-col{flex:1 1 200px;min-width:200px;border:1px solid #e0e0e0;background:#fff;border-radius:6px;padding:8px}
.f14-figb-col h4{margin:0 0 6px;font-size:12px;color:#222}
.f14-figb-op{display:flex;align-items:center;gap:6px;border:1px solid #cfd8dc;border-radius:4px;padding:3px 6px;margin:3px 0;background:#fafafa;color:#222}
.f14-figb-op i{font-style:normal;font-size:10px;padding:1px 4px;border-radius:3px;color:#222;white-space:nowrap}
.f14-figb-dma{background:#ffe0b2;border:1px solid #ef6c00}
.f14-figb-cube{background:#c8e6c9;border:1px solid #2e7d32}
.f14-figb-vec{background:#e3f2fd;border:1px solid #1565c0}
.f14-figb-sync{border:1px dashed #c62828;background:#ffcdd2;color:#222;border-radius:4px;padding:3px 6px;margin:3px 0;font-size:11px}
.f14-figb-hdr{display:flex;gap:3px;margin:4px 0 6px}
.f14-figb-hdr span{background:#cfd8dc;border:1px solid #546e7a;border-radius:3px;padding:3px 4px;font-size:11px;color:#222;white-space:nowrap}
.f14-figb-rec{display:flex;gap:2px;margin:3px 0}
.f14-figb-rec span{border-radius:2px;padding:3px 3px;font-size:10px;color:#222;border:1px solid #777;text-align:center;white-space:nowrap}
.f14-figb-id{background:#e3f2fd;border-color:#1565c0}
.f14-figb-len{background:#eceff1;border-color:#607d8b}
.f14-figb-addr{background:#ffe0b2;border-color:#ef6c00}
.f14-figb-cs{background:#c8e6c9;border-color:#2e7d32}
.f14-figb-ex{background:#ffe082;border-color:#f9a825}
.f14-figb-syncrec{background:#ef9a9a;border-color:#c62828;flex:1}
.f14-figb-p{font-size:11px;color:#222;margin:4px 0;border-left:3px solid #1565c0;padding-left:6px}
.f14-figb-step{border:1px solid #b0bec5;background:#eceff1;border-radius:4px;padding:4px 6px;margin:4px 0;color:#222}
.f14-figb-step b{font-size:12px}
.f14-figb-step.on{border-color:#1565c0;background:#e3f2fd}
.f14-figb-step.br{border-color:#ef6c00;background:#ffe0b2}
.f14-figb-ar{color:#555;text-align:center;font-size:11px}
.f14-figb-note{font-size:12px;color:#222;margin-top:8px}
</style>
<div class="f14-figb-title">图 B（§7.1 / §7.3 第 3–4 步）：算子程序 → 字节码（编码字段布局）→ NPU 虚拟指令（解码）的三段式数据流</div>
<div class="f14-figb-lg">字段图例：<span class="f14-figb-sw f14-figb-id" style="margin-left:0"></span>Insn_ID<span class="f14-figb-sw f14-figb-len"></span>Insn_Len<span class="f14-figb-sw f14-figb-addr"></span>src / dst tile 地址<span class="f14-figb-sw f14-figb-cs"></span>ComputeSize<span class="f14-figb-sw f14-figb-ex"></span>附加信息（如 Select 的 cond）<span class="f14-figb-sw f14-figb-syncrec"></span>自动插入的同步记录<span class="f14-figb-sw" style="background:#cfd8dc;border-color:#546e7a"></span>header 字段</div>
<div class="f14-figb-cols">
<div class="f14-figb-col">
<h4>① 算子程序（Host）：融合算子 addmm，本实例 M=300，输出按 128×128 切成 6 个 tile</h4>
<div class="f14-figb-op"><span>1 ViewLoad(A_t ← A)</span><i class="f14-figb-dma">DMA</i></div>
<div class="f14-figb-op"><span>2 ViewLoad(B_t ← B)</span><i class="f14-figb-dma">DMA</i></div>
<div class="f14-figb-op"><span>3 MatMul(C_t = A_t · B_t)</span><i class="f14-figb-cube">Cube</i></div>
<div class="f14-figb-sync">Sync ①（编码器自动插入：Cube → Vector 依赖）</div>
<div class="f14-figb-op"><span>4 Load(bias_t ← bias + c₀)</span><i class="f14-figb-dma">DMA</i></div>
<div class="f14-figb-op"><span>5 Broadcast(bias2d)</span><i class="f14-figb-vec">Vector</i></div>
<div class="f14-figb-op"><span>6 Add(out_t = C_t + bias2d)</span><i class="f14-figb-vec">Vector</i></div>
<div class="f14-figb-sync">Sync ②（编码器自动插入：Vector → DMA 依赖）</div>
<div class="f14-figb-op"><span>7 ViewStore(Y ← out_t)</span><i class="f14-figb-dma">DMA</i></div>
<div style="font-size:11px;color:#444;margin-top:4px">每个 tile 7 条虚拟指令 + 同步指令；6 个 tile 共用同一份指令序列，差别只在 tile ID</div>
</div>
<div class="f14-figb-col">
<h4>② 字节码程序 = header + body（只在内存中，不生成/不加载文件）</h4>
<div class="f14-figb-hdr"><span>KernelType = Mix</span><span>CodeSize = body 字节数</span><span>TileNum = 6</span></div>
<div style="font-size:11px;color:#444">body：每条操作一个记录，字段依次为</div>
<div class="f14-figb-rec"><span class="f14-figb-id">Insn_ID</span><span class="f14-figb-len">Insn_Len</span><span class="f14-figb-addr">src[]</span><span class="f14-figb-addr">dst[]</span><span class="f14-figb-cs">ComputeSize</span><span class="f14-figb-ex">extras</span></div>
<div class="f14-figb-rec"><span class="f14-figb-id">op 1</span><span class="f14-figb-len">len</span><span class="f14-figb-addr">A 基址 + r₀·K</span><span class="f14-figb-addr">A_t</span><span class="f14-figb-cs">[mᵢ, 256]</span><span class="f14-figb-ex">stride</span></div>
<div class="f14-figb-rec"><span class="f14-figb-id">op 2</span><span class="f14-figb-len">len</span><span class="f14-figb-addr">B 基址 + c₀</span><span class="f14-figb-addr">B_t</span><span class="f14-figb-cs">[256, 128]</span><span class="f14-figb-ex">stride</span></div>
<div class="f14-figb-rec"><span class="f14-figb-id">op 3</span><span class="f14-figb-len">len</span><span class="f14-figb-addr">A_t, B_t</span><span class="f14-figb-addr">C_t</span><span class="f14-figb-cs">mᵢ·128·256</span><span class="f14-figb-ex">—</span></div>
<div class="f14-figb-rec"><span class="f14-figb-syncrec">Sync ①</span></div>
<div class="f14-figb-rec"><span class="f14-figb-id">op 4</span><span class="f14-figb-len">len</span><span class="f14-figb-addr">bias + c₀</span><span class="f14-figb-addr">bias_t</span><span class="f14-figb-cs">128</span><span class="f14-figb-ex">—</span></div>
<div class="f14-figb-rec"><span class="f14-figb-id">op 5</span><span class="f14-figb-len">len</span><span class="f14-figb-addr">bias_t</span><span class="f14-figb-addr">bias2d</span><span class="f14-figb-cs">mᵢ × 128</span><span class="f14-figb-ex">M=1, N=128</span></div>
<div class="f14-figb-rec"><span class="f14-figb-id">op 6</span><span class="f14-figb-len">len</span><span class="f14-figb-addr">C_t, bias2d</span><span class="f14-figb-addr">out_t</span><span class="f14-figb-cs">mᵢ × 128</span><span class="f14-figb-ex">—</span></div>
<div class="f14-figb-rec"><span class="f14-figb-syncrec">Sync ②</span></div>
<div class="f14-figb-rec"><span class="f14-figb-id">op 7</span><span class="f14-figb-len">len</span><span class="f14-figb-addr">out_t</span><span class="f14-figb-addr">Y + r₀·N + c₀</span><span class="f14-figb-cs">[mᵢ, 128]</span><span class="f14-figb-ex">stride</span></div>
<div class="f14-figb-p">指针 p 从 body 起始地址出发；每解码一条记录，p += Insn_Len；到 body 边界即本 tile 结束。</div>
</div>
<div class="f14-figb-col">
<h4>③ 解码（Device）：每个 AI Core 运行一份 Algorithm 2</h4>
<div class="f14-figb-step"><b>核间均分</b>：m = ⌈M / N⌉ = ⌈6 / 4⌉ = 2，本核负责 tile 区间 [m·id, min(M, m·(id+1)))</div>
<div class="f14-figb-ar">▼ 对区间内每个 tile</div>
<div class="f14-figb-step"><b>p ← body 起始地址</b></div>
<div class="f14-figb-step on"><b>b ← 地址 p 处的操作字节码</b></div>
<div class="f14-figb-ar">▼</div>
<div class="f14-figb-step on"><b>f ← I[b.Insn_ID]</b>：查指令表，得到预编译的虚拟指令函数</div>
<div class="f14-figb-ar">▼ 按指令类型分派</div>
<div class="f14-figb-step br"><b>访存类：f(b, i)</b> — 额外传入 tile ID i，由 i 算出 r₀ = 128·⌊i/2⌋、mᵢ = min(128, 300 − 128·⌊i/2⌋)、c₀ = 128·(i mod 2)，再得到全局地址</div>
<div class="f14-figb-step br"><b>计算类：f(b)</b> — Cube / Vector 单元在 Local Memory 上执行一个 tile 的计算</div>
<div class="f14-figb-ar">▼</div>
<div class="f14-figb-step"><b>p += b.Insn_Len</b>，回到"读出 b"；p 到达 body 边界 → 进入下一个 tile</div>
</div>
</div>
<div class="f14-figb-note">看这张图要抓住的一点：header 只回答"这是什么内核、多长、几个 tile"，body 里每条记录只回答"调哪个预编译函数、操作哪些 tile 地址、多大"——没有任何机器码。tile 相关的全部变化（mᵢ、地址）都在解码时由 tile ID 现场算出，所以 M 从 300 变成 1 时指令序列一字不改，只改字段数值。</div>
</div>

**第 4 步：设备端解码（Algorithm 2）。** $N=4$、$M=6$，$m=\lceil6/4\rceil=2$：

| AI Core id | tile 区间 $[m\cdot id,\ \min(M,\ m\cdot(id+1)))$ | 实际 tile | 行块 / 列块 |
|---|---|---|---|
| 0 | $[0,\min(6,2))$ | 0, 1 | 行 0 × 列 0, 1 |
| 1 | $[2,4)$ | 2, 3 | 行 1 × 列 0, 1 |
| 2 | $[4,6)$ | 4, 5 | 行 2（44 行）× 列 0, 1 |
| 3 | $[6,\min(6,8))$ | 空 | 空闲 |

对 tile $i=4$（$r_0=256$，$m_i=44$，$c_0=0$）：指针 $p$ 从 body 起始处出发，读出指令 1，`Insn_ID` 查表得到 `ViewLoad` 函数，因是访存指令以 $(b,4)$ 调用——函数内由 $i=4$ 算出 $r_0=256$、$m_i=44$，从 $A+256\times256$ 处按行搬 44 行；$p\mathrel{+}=\mathsf{Insn\_Len}$；依次执行到指令 7 后 $p$ 到达 body 边界，进入下一个 tile。

<div class="f14-figc">
<style>
.f14-figc{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:12px;line-height:1.45}
.f14-figc-title{font-weight:bold;font-size:14px;margin-bottom:4px;color:#222}
.f14-figc-lg{font-size:12px;color:#222;margin:4px 0 8px}
.f14-figc-sw{display:inline-block;width:14px;height:14px;vertical-align:-2px;margin:0 4px 0 8px;padding:0;border:1px solid #777;border-radius:2px}
.f14-figc-card{border:1px solid #e0e0e0;background:#fff;border-radius:6px;padding:8px 10px;margin:8px 0}
.f14-figc-card h4{margin:0 0 6px;font-size:12px;color:#222}
.f14-figc-scroll{overflow-x:auto}
.f14-figc-row{display:flex;align-items:center;gap:10px;min-width:560px}
.f14-figc-grid{display:grid;grid-template-columns:36px 118px 118px;grid-template-rows:22px 52px 52px 22px;gap:3px}
.f14-figc-hd{display:flex;align-items:center;justify-content:center;font-size:11px;color:#222;background:#fff}
.f14-figc-t{display:flex;flex-direction:column;align-items:center;justify-content:center;font-size:11px;border:2px solid #1565c0;background:#e3f2fd;border-radius:4px;color:#222}
.f14-figc-t b{font-size:12px}
.f14-figc-t.on{background:#ffe082;border-color:#f9a825}
.f14-figc-t.idle{background:#eceff1;border-color:#90a4ae}
.f14-figc-chips{display:flex;flex-wrap:wrap;gap:4px;align-items:center}
.f14-figc-chip{border:1px solid #777;border-radius:4px;padding:3px 6px;font-size:11px;color:#222;white-space:nowrap}
.f14-figc-chip b{font-size:12px}
.f14-figc-dma{background:#ffe0b2;border-color:#ef6c00}
.f14-figc-cube{background:#c8e6c9;border-color:#2e7d32}
.f14-figc-vec{background:#e3f2fd;border-color:#1565c0}
.f14-figc-sync{background:#ffcdd2;border:1px dashed #c62828}
.f14-figc-ar{color:#555;font-size:11px}
.f14-figc-cores{display:grid;grid-template-columns:70px 150px 1fr;gap:4px;font-size:11px;align-items:center}
.f14-figc-cores div{border:1px solid #cfd8dc;border-radius:4px;padding:3px 6px;background:#fff;color:#222}
.f14-figc-cores .hd{background:#eceff1;font-weight:bold}
.f14-figc-cores .on{background:#ffe082;border-color:#f9a825}
.f14-figc-cores .idle{background:#eceff1;color:#777}
.f14-figc-mini{display:grid;grid-template-columns:36px 118px 118px;grid-template-rows:22px 22px;gap:3px}
.f14-figc-note{font-size:12px;color:#222;margin-top:6px}
.f14-figc-kv{font-size:11px;color:#333;margin:4px 0 0}
</style>
<div class="f14-figc-title">图 C（§7.3）：M=300 的 addmm 手推——6 个 128×128 tile、每 tile 7 条虚拟指令、4 个 AI Core 的 Algorithm 2 分配，以及 M 变为 1 时哪些东西不变</div>
<div class="f14-figc-lg">图例：<span class="f14-figc-sw f14-figc-t" style="margin-left:0"></span>输出 tile（行块 × 列块）<span class="f14-figc-sw f14-figc-t on"></span>当前高亮的 tile / 核<span class="f14-figc-sw f14-figc-sync"></span>编码器自动插入的同步<span class="f14-figc-sw f14-figc-t idle"></span>空闲核 / 不填充</div>
<div class="f14-figc-card">
<h4>第 2 步 · Shape tiling：输出 [300, 256] 按 128×128 切分 → 3 行块 × 2 列块 = 6 个 tile（最后一块只有 44 行，不填充）</h4>
<div class="f14-figc-scroll">
<div class="f14-figc-row">
<div class="f14-figc-grid">
<div class="f14-figc-hd"></div><div class="f14-figc-hd">列块 0 · [0, 128)</div><div class="f14-figc-hd">列块 1 · [128, 256)</div>
<div class="f14-figc-hd">行块 0 · [0,128)</div><div class="f14-figc-t"><b>tile 0</b>128 行</div><div class="f14-figc-t"><b>tile 1</b>128 行</div>
<div class="f14-figc-hd">行块 1 · [128,256)</div><div class="f14-figc-t"><b>tile 2</b>128 行</div><div class="f14-figc-t"><b>tile 3</b>128 行</div>
<div class="f14-figc-hd">行块 2 · [256,300)</div><div class="f14-figc-t on"><b>tile 4</b>44 行</div><div class="f14-figc-t"><b>tile 5</b>44 行</div>
</div>
<div style="font-size:11px;color:#222;min-width:200px">编号：i ∈ [0, 6)，r = ⌊i/2⌋，c = i mod 2<br>起始行 r₀ = 128·r，行数 mᵢ = min(128, 300 − 128·r)，起始列 c₀ = 128·c<br><br><b>高亮 tile 4</b>：r₀ = 256，mᵢ = 44，c₀ = 0<br>局部内存核算：A tile + B tile + 输出 tile + 广播 bias = 131,072 个 fp16 元素 = 256 KB（n_max = 4）</div>
</div>
</div>
</div>
<div class="f14-figc-card">
<h4>第 3 步 · 字节码 body：每个 tile 的 7 条虚拟指令（+ 2 个自动同步）；6 个 tile 共用同一序列</h4>
<div class="f14-figc-scroll">
<div class="f14-figc-chips" style="min-width:560px">
<span class="f14-figc-chip f14-figc-dma"><b>1</b> ViewLoad A_t ← A</span><span class="f14-figc-ar">→</span>
<span class="f14-figc-chip f14-figc-dma"><b>2</b> ViewLoad B_t ← B</span><span class="f14-figc-ar">→</span>
<span class="f14-figc-chip f14-figc-cube"><b>3</b> MatMul C_t = A_t·B_t</span><span class="f14-figc-ar">→</span>
<span class="f14-figc-chip f14-figc-sync">Sync ①</span><span class="f14-figc-ar">→</span>
<span class="f14-figc-chip f14-figc-dma"><b>4</b> Load bias_t ← bias + c₀</span><span class="f14-figc-ar">→</span>
<span class="f14-figc-chip f14-figc-vec"><b>5</b> Broadcast bias2d</span><span class="f14-figc-ar">→</span>
<span class="f14-figc-chip f14-figc-vec"><b>6</b> Add out_t = C_t + bias2d</span><span class="f14-figc-ar">→</span>
<span class="f14-figc-chip f14-figc-sync">Sync ②</span><span class="f14-figc-ar">→</span>
<span class="f14-figc-chip f14-figc-dma"><b>7</b> ViewStore Y ← out_t</span>
</div>
</div>
<div class="f14-figc-kv">若按标量级指令展开，仅矩阵乘就需要 300×256×256 ≈ 1.97×10⁷ 次乘加对应的标量操作——这是"tile 级指令数更少"的直观来源（§5.2）。</div>
</div>
<div class="f14-figc-card">
<h4>第 4 步 · Algorithm 2 核间分配：N = 4，M = 6，m = ⌈6/4⌉ = 2；核 id 负责 [m·id, min(M, m·(id+1)))</h4>
<div class="f14-figc-scroll">
<div class="f14-figc-cores" style="min-width:560px">
<div class="hd">AI Core id</div><div class="hd">tile 区间</div><div class="hd">实际 tile / 行块 × 列块</div>
<div>0</div><div>[0, min(6, 2)) = [0, 2)</div><div>tile 0, 1 · 行块 0 × 列块 0, 1</div>
<div>1</div><div>[2, 4)</div><div>tile 2, 3 · 行块 1 × 列块 0, 1</div>
<div class="on">2</div><div class="on">[4, 6)</div><div class="on">tile 4, 5 · 行块 2（44 行）× 列块 0, 1 ← 含高亮的 tile 4</div>
<div class="idle">3</div><div class="idle">[6, min(6, 8)) = [6, 6)</div><div class="idle">空 · 空闲</div>
</div>
</div>
<div class="f14-figc-kv">对 tile 4：指针 p 从 body 起始处读出指令 1，Insn_ID 查表得 ViewLoad，因是访存指令以 (b, 4) 调用——由 i = 4 算出 r₀ = 256、mᵢ = 44，从 A + 256×256 处按行搬 44 行；依次执行到指令 7 后 p 到达 body 边界，进入 tile 5。</div>
</div>
<div class="f14-figc-card">
<h4>第 5 步 · 下一实例 M = 1（解码阶段）：TileNum 变为 2，指令序列与指令函数完全不变</h4>
<div class="f14-figc-scroll">
<div class="f14-figc-row">
<div class="f14-figc-mini">
<div class="f14-figc-hd"></div><div class="f14-figc-hd">列块 0</div><div class="f14-figc-hd">列块 1</div>
<div class="f14-figc-hd">行块 0</div><div class="f14-figc-t"><b>tile 0</b>mᵢ = 1</div><div class="f14-figc-t"><b>tile 1</b>mᵢ = 1</div>
</div>
<div style="font-size:11px;color:#222;min-width:200px">行块只有 1 个且 mᵢ = 1 → TileNum = 6 变 2；所有 tile_size / ComputeSize 字段随之改变；Host 重新编码一次（addmm 最大编码时间 0.11 ms），设备端无需任何编译或加载。</div>
</div>
</div>
</div>
<div class="f14-figc-note">看这张图要抓住的一点：动态 shape 带来的全部变化都被压缩进 header 的 TileNum 和 body 里的地址 / 尺寸字段；"程序长什么样"（指令序列）与"程序怎么执行"（预编译函数 + 核间均分）在实例之间保持不变。</div>
</div>

**第 5 步：M 变化时发生什么。** 下一实例 $M=1$（解码阶段）：行块只有 1 个且 $m_i=1$，`TileNum` 变为 2，所有 `tile_size`/`ComputeSize` 字段随之改变，但指令序列与指令函数完全不变——Host 重新编码一次（Table 4 中 addmm 的最大编码时间 0.11 ms【原文】），设备端无需任何编译或加载。对比 Inductor-d 对 `addmm` 直接调用厂商库、Inductor-r 对每个实例重编译【原文 §6.1.2】，这就是"按实例特化"以微秒级代价实现的含义。

**动态图上的融合流程（对照 Figure 10）【原文 §5.2】。** 模型片段 $c=a+b$、$d=\sqrt{c}$、`print(d)`：运行时 `add` 与 `sqrt` 依次进入缓冲区（并补入必要的 `load`）；二者符合向量-向量融合模式，合并；`print` 需要把结果送回 Host，融合器停止融合、补入必要的 `store`，把这个融合算子冲刷给算子编译器编译执行。

```mermaid
graph LR
  O1["add 进缓冲区"] --> O2["sqrt 进缓冲区: 可与 add 向量-向量融合"] --> O3{"print 到达: 需回传 Host"}
  O3 -- 不可融合 --> O4["补入 store, 冲刷融合组 add+sqrt"] --> O5["ShapeTiling → 编码 → Launch"]
```

## 8. 深入工程实现

### 8.1 九维分析

| 维度 | DVM 的做法 | 依据 |
|---|---|---|
| 数据布局 | 局部内存中的布局与计算类虚拟指令期望的一致；`Load/ViewLoad/Store/ViewStore` 在全局与局部之间搬运时完成地址/布局转换，使全局侧布局多样性对计算指令透明。矩阵 tile 输出为二维并对齐 Cube 内建指令，tiling 后选择 swizzle 策略 | 【原文 §4.1、§4.2】 |
| 循环结构 | Host：按维由外向内的 tiling 循环（Algorithm 1）。Device：三层——核间 tile 均分、核内 tile 循环、tile 内逐条解码；矩阵 $K$ 循环的位置论文未说明 | 【原文 Algorithm 1–2】 |
| 内存层次 | Global Memory ↔ Local Memory 由 DMA 搬运，计算在 Local Memory 上进行；tile 大小上限 = 局部内存 / 活跃算子峰值 | 【原文 §2.1、Algorithm 1 第 4 行】 |
| 数据搬运 | 连续 tile 用 `Load/Store`（`tile_stride, tile_size`），非连续 tile 用 `ViewLoad/ViewStore`（`tile_stride[], tile_size[], tile_dims`）；访存指令接收 tile ID 计算全局地址 | 【原文 Table 1、Algorithm 2 第 10–11 行】 |
| 数据复用 | 向量-向量融合让中间结果留在局部内存；Cube-向量融合让向量算子直接消费一个矩阵 tile 的输出；bias 等 broadcast 操作数每 tile 加载一次后广播 | 【原文 §5.1、§4.2】 |
| 调度 | tile 在核间均分 $\lceil M/N\rceil$；空间堆叠把独立算子分配到不同核，时间堆叠把多个算子的 tile 放同一核顺序执行；动态图按流式规则冲刷融合组 | 【原文 §5.1、§5.2】 |
| 并行 | SPMD 多核；Scalar 解码与 Vector/Cube/DMA 执行分属不同单元与指令队列；编码器自动插入同步指令；Host 编码与 Device 解释流水 | 【原文 §2.1、§3、§4.3】 |
| 编译实现 | Host 侧 tiling + 编码，无硬件实测、无机器码生成；字节码程序 = header（KernelType、CodeSize、TileNum）+ body；每条虚拟指令对应一个预编译内核函数 | 【原文 §4.2、§4.3】 |
| 正确性 | 每次形状变化重新做 shape 推导（仓库 `Normalize`）；尾 tile 不填充，由 `tile_size`/`ComputeSize` 界定循环边界；跨单元依赖由同步指令保证；动态 shape 用重定位表在编码时填入真实地址；调试版本保留断言 | 【原文-仓库文档 tutorial.md §3、§5.3】 |

### 8.2 官方代码仓库：已核实的结构与接口

以下目录与文件名于 2026-12-23 通过 GitCode API 读取 `mindspore/dvm` 仓库 `master` 分支得到【原文-仓库】，本文**未逐行阅读源码实现**，文件职责的对应关系为【推演】：

- 顶层：`docs/`、`examples/`、`include/`、`packages/`、`prebuild/`、`python/`、`scripts/`、`src/`、`tests/`、`torch/`，以及 `Makefile`、`build.sh`、`env.sh`、`env_gpu.sh`、`README.md`、`README.zh.md`、`version.txt` 等。
- `include/`：`dvm.h`（主头文件，830 行）、`dvm_py.h`。
- `src/`：`code.cc/.h`、`comm.cc/.h`、`dry_run.cc`、`dvm.cc`、`gkernel.cc/.h`、`isa.h`、`kernel.cc/.h`、`msprof.cc/.h`、`ops.cc/.h`、`ops_c.cc/.h`、`ops_m.cc/.h`、`pass.cc/.h`、`pybind_api.cc/.h`、`runtime.h`、`schedule.cc/.h`、`system.cc/.h`、`utils.cc/.h`、`vf_fusion.cc/.h`、`vm_aic.cce/.h`、`vm_aic_c310.cce`、`vm_aiv.cce/.h`、`vm_aiv_c310.cce`、`vm_gpu.cu/.h`、`xkernel.cc/.h`。
- `docs/`：`tutorial.md`（应用开发指南）、`development.md`、`pytorch.md`、`figures/`。
- `examples/`：`cc/`（含 `muladd.cc`）、`01_add.py`、`02_batchnorm.py`、`03_attention.py`、`04_matmul_post_fusion.py`。

**与论文概念的对应【推演，基于文件名与文档】**：`vm_aiv.cce` 与 `vm_aic.cce` 很可能分别对应 Figure 6 中标为 "vmain.aiv" 的 Vector 单元虚拟机与 Cube 单元虚拟机（`_c310` 后缀对应 README 所说的 c310 架构），`vm_gpu.cu` 对应 README 所说的 NVIDIA GPU 支持；`isa.h` 对应 Table 1 的虚拟指令集；`code.cc` 对应 Algorithm 1 的 tiling 与字节码编码；`kernel.cc` 对应 `Kernel` 类的生命周期；`vf_fusion.cc` 与 `schedule.cc` 分别对应向量融合规则与堆叠调度；`pass.cc` 对应图上的分组与切分；`torch/` 对应 torch-npu 集成（论文中的 PT-DVM）。这些对应需阅读源码确认。

**`include/dvm.h` 中已核实的接口签名【原文-仓库】**：第 102–109 行定义 `enum KernelType { kVector = 0, kCube, kMix, kParallel, kSequence, kSplit, kEager }`，注释依次为"仅向量操作的内核 / 仅 Cube 操作的内核 / 一个 Cube 操作加若干后融合向量操作的内核 / 多个子内核在不同核并行 / 多个子内核顺序执行 / 自动子内核拆分 / eager 构图"；第 115 行 `kDynamic = 0x1`、第 118 行 `kLazyCodeGen = 0x8` 为 `KernelFlag`；第 243 行 `class DVM_API Kernel`；第 630 行 `void Normalize();`（注释：基于最新 shape 做推导，Codegen 前必须调用）；第 638 行 `void CodeGen(const RelocEntry *relocs, size_t reloc_size, WsAllocator *ws_alloc);`；第 645 行 `int Launch(void *stream);`；第 650 行 `void Clear();`（仅 `kEager`）；第 656 行 `size_t PreCodeGen();` 与第 665 行带重定位参数的 `Launch`（提前生成代码、之后再填地址）；第 694 行附近的注释对应"导出内核反汇编字符串"的接口（教程中称为 `Kernel.Das`）。

### 8.3 Kernel 生命周期与两种图上的调用方式（仓库教程）

【原文-仓库文档 tutorial.md §3】用户使用 DVM 的典型步骤为：创建 `Kernel` 对象并 `Reset` 为相应 `KernelType` → 用元算子接口构图（`Load`、`Binary<kAdd>`、`Unary<kSqrt>`、`MatMul`、`Store` 等）→ `Normalize`（按最新输入 shape 推导；每次 shape 变化都要重新推导）→ `CodeGen`（动态 shape 每次 Launch 前都要编译，静态 shape 只编译一次）→ `Launch`（经运行时下发，由设备端虚拟机解释执行）。动态 shape 需在 `Reset` 时加 `kDynamic` 标志，并在 `CodeGen` 时通过 `RelocEntry` 重定位表填入真实的输入输出地址；Eager 模式使用 `kEager`，无需单独 `Normalize`，DVM 内部自动切图融合，上次 `Launch` 后需 `Clear` 以复用对象。

```cpp
// 静态图 + 动态 shape：tensor_c = (tensor_a + 0.5) * tensor_a   【原文-仓库文档 tutorial.md §2.1 节选】
dvm::Kernel k;
k.Reset(dvm::kVector, dvm::kDynamic);
IntArrayRef shape_ref;
auto a = k.Load(nullptr, &shape_ref, dvm::kFloat32);   // 编译期地址未知，用 shape 引用
auto b = k.Binary<dvm::kAdd>(a, 0.5);
auto c = k.Binary<dvm::kMul>(b, a);
auto out = k.Store(nullptr, c);
// ---- 执行阶段：shape 变了就重新 Normalize + CodeGen ----
std::vector<int64_t> shape = {32, 1024};
shape_ref = shape;
k.Normalize();
std::vector<RelocEntry> relocs;
relocs.emplace_back(a, tensor_a.addr());
relocs.emplace_back(out, tensor_c.addr());
k.CodeGen(relocs.data(), relocs.size(), ws_alloc);
k.Launch(stream);
```

```cpp
// 动态图：tensor_c = a + b; tensor_d = sqrt(c); print(d)  —— 对应论文 Figure 10 【原文-仓库文档 tutorial.md §2.3 节选】
dvm::Kernel k;
k.Reset(dvm::kEager, 0);
auto a = k.Load(tensor_a.addr(), shape_a, dvm::kFloat32);
auto b = k.Load(tensor_b.addr(), shape_a, dvm::kFloat32);
auto c = k.Binary<dvm::kAdd>(a, b);
auto d = k.Unary<dvm::kSqrt>(c);                      // 遇到 print：需提交执行
k.Store(tensor_d.addr(), d);
k.CodeGen(nullptr, 0, ws_alloc);
k.Launch(stream);
```

【原文-仓库文档】教程把内核类型归纳为：元 Kernel（`kVector`、`kCube`、`kMix`）与堆叠 Kernel（`kParallel`、`kSequence`、`kSplit`、`kEager`）；向量元 Kernel 在 AIV 核的 Unified Buffer 上计算与交换数据，Cube 元 Kernel 只支持 MatMul/GroupedMatMul（fp16/bf16、支持 bias 与转置、最多 2 个 batch 维），Mix 在 AIC 核做 Cube、AIV 核做向量并在 Cube tile 粒度上重叠；`kSplit` 用于图模式（缓存构图），`kEager` 用于动态图（每次重新构图）。这与论文 §5.1 的"pattern-based 产生 meta-kernel、stacking-based 堆叠 meta-kernel"一一对应，并补充了论文未展开的实现细节。

### 8.4 教学参考实现（非生产级）

下面用 Python 复现 Algorithm 1 的向量 tiling 与 Algorithm 2 的解释循环，仅用于理解机制【推演】：

```python
import math

def hardware_align_div(t_max, unit, align, n_cores, total_outer):
    """在 t*unit <= t_max 的候选中，按 ceil(#tiles/N)*(L+2) 选最小代价的 t。"""
    best = None
    for t in range(1, t_max // unit + 1):
        L = t * unit
        L_aligned = ((L + align - 1) // align) * align     # 对齐到指令宽度（元素数）
        if L_aligned > t_max:
            continue
        tiles = math.ceil(total_outer / t)
        cost = math.ceil(tiles / n_cores) * (L_aligned + 2)
        if best is None or cost < best[0]:
            best = (cost, t, L_aligned, tiles)
    return best

def shape_tiling(shape, mem_elems, n_live, n_cores, align=16):
    t_max = mem_elems // n_live
    tile = list(shape)
    L = math.prod(shape)
    for dim in range(len(shape)):                            # 由外向内
        if L <= t_max:
            break
        unit = math.prod(shape[dim + 1:])                    # 切分当前维后每片的大小 L'
        if L // unit > t_max:                                # 即使切成 1 仍超限
            tile[dim] = 1; L = unit; continue
        _, t, L_aligned, tiles = hardware_align_div(t_max, unit, align, n_cores, shape[dim])
        tile[dim] = t; L = t * unit
    return tile, math.ceil(math.prod(shape) / math.prod(tile))

def vm_interpret(program, insn_table, n_cores):
    """Algorithm 2：每个核负责 ceil(M/N) 个 tile，逐条解码并执行。"""
    M = program["tile_num"]; m = math.ceil(M / n_cores)
    for core in range(n_cores):
        for i in range(m * core, min(M, m * (core + 1))):
            for b in program["body"]:                        # p 每次前进 Insn_Len，这里以列表代替
                f = insn_table[b["id"]]
                f(b, i) if f.is_memory else f(b)
```

与生产实现的差距：生产实现需处理广播/归约维跳过（第 16–19 行）、矩阵模板与 swizzle、同步指令插入、重定位表、多核真实并行与流水线；教学实现只保留了"约束剪枝 + 代价模型选 t"与"核间均分 tile、逐条解释"两条主线。

## 9. 性能模型与收益来源

### 9.1 算子级成本模型

【推导】对一个算子实例，令 $F$ 为 FLOPs，$Q$ 为 DDR 读写字节数，$P_{\mathsf{effective}}$ 为有效计算吞吐，$BW_{\mathsf{effective}}$ 为有效带宽，则

$$T_{\mathsf{compute}}=\frac{F}{P_{\mathsf{effective}}},\qquad T_{\mathsf{memory}}=\frac{Q}{BW_{\mathsf{effective}}}.$$

完全串行时 $T\approx T_{\mathsf{compute}}+T_{\mathsf{memory}}$；理想重叠时 $T\approx\max(T_{\mathsf{compute}},T_{\mathsf{memory}})$。真实执行还需加上流水线填充与排空、依赖等待、共享资源争用、DMA 启动与同步开销；DVM 还多出一项每 tile 的解码开销 $J\,d$（§6.4），以及 Host 侧编码时间 $T_e$。因此对 DVM 更完整的写法是 $T_{\mathsf{DVM}}=T_e+\sum_{\mathsf{cores}}\max\big(Jd,\ \text{tile 执行}\big)+\text{同步开销}$，其中瓶颈核决定第二项。

**LayerNorm 的量级估算【推演，参数为假设】。** 取最大实例 $[60,8192,4096]$ fp16：元素数 $2.01\times10^{9}$，单张量 4.03 GB。最小访存（读 $x$ 一次、写 $y$ 一次）$Q_{\min}=8.05$ GB；LayerNorm 约需 6～7 次逐元素运算，$F\approx1.3\times10^{10}$。若 $BW_{\mathsf{effective}}=1.0$ TB/s、$P_{\mathsf{effective}}=4\times10^{12}$ 逐元素运算/s，则 $T_{\mathsf{memory}}\approx8.1$ ms、$T_{\mathsf{compute}}\approx3.3$ ms，访存受限。Table 4 中 PT-DVM 对 60 个实例（$b\in[1,60]$，平均约 30）的平均运行时间为 4.52 ms【原文】，对应的平均实例最小访存约 4.0 GB → 约 4 ms，量级吻合。这说明 LayerNorm 的收益空间主要在"是否只做一次读、一次写"以及 tile 对齐带来的带宽利用率，而不是计算量。

### 9.2 融合带来的 DDR 字节节省

【推导】逐元素链 $c=a+b$、$d=\sqrt{c}$，张量字节数为 $|T|$：未融合访存 = 读 $a$、$b$ + 写 $c$ + 读 $c$ + 写 $d$ = $5|T|$；融合后 = 读 $a$、$b$ + 写 $d$ = $3|T|$，减少 40%。对 `addmm` $Y=AB+\mathrm{bias}$：未融合多出中间矩阵 $C_{[M,N]}$ 的一次写与一次读，即 $4MN$ 字节（fp16）。以 $M=N=K=4096$ 为例：多出 67 MB，按 1 TB/s 计 67 µs；而矩阵乘 $F=2MNK=1.37\times10^{11}$，按 Cube 吞吐 $2\times10^{14}$ FLOP/s【假设】计约 0.69 ms——访存节省约 10%。但 Table 3 中 addmm 相对未融合的 PT-eager 平均加速 1.59×、最高 5.96×【原文】，远超 10%，说明其余收益来自小 shape 下 launch/Host 开销的摊薄与 tile 实现质量，而不只是 DDR 字节。这一因果链提醒我们：融合的收益不能只用带宽模型解释，必须结合 shape 分布看。

### 9.3 收益来源的因果链

| 收益来源 | 作用机制 | 论文证据 | 适用范围 |
|---|---|---|---|
| 编译时间 | 每实例编码 $T_e$ 取代数十秒的 $T_c$；不缓存内核 | Table 4：CT/RT 为 $3.89\times10^{-3}$ ～ $2.17\times10^{-2}$；Inductor 最高 $1.58\times10^{4}$ | 动态 shape/动态图；静态场景收益消失 |
| 运行时融合 | 基于真实 shape 与路径做决策，不漏掉离线无法判定的融合 | if-else-add 相对 PT-eager 平均 1.47×；addmm 相对未融合基线 1.59～1.82× | 存在可融合 neighbors 且基线未融合时 |
| 按实例 tiling | 每个实例用自己的 tile，而不是 shape-general 内核 | LayerNorm 相对 Inductor-d 平均 1.63×、最高 11.77×；Inductor-d 只在 56% 实例胜过 PT-eager | shape 范围跨度大时 |
| 堆叠 | 空间堆叠提高核利用率；时间堆叠减少调度开销 | 论文未单独消融 | 多算子、多核场景 |
| Host 开销 | DVM 把 Host 侧编码计入运行时间仍胜出 | 单算子 matmul 平均 1.09～1.31× | 中大 shape |

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：DVM 的性能收益有两类——<b>编译时间</b>（在动态工作负载中是主导项，可达 3～5 个数量级）与<b>运行时间</b>（来自融合与按实例 tiling，典型 1.1～1.8×，极值 11.77×）。两者口径不同，不能把前者说成"模型快了 5 个数量级"。</div>

<div class="f14-figd">
<style>
.f14-figd{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:12px;line-height:1.45;overflow-x:auto}
.f14-figd-title{font-weight:bold;font-size:14px;margin-bottom:4px;color:#222}
.f14-figd-lg{font-size:12px;color:#222;margin:4px 0 6px}
.f14-figd-sw{display:inline-block;width:14px;height:14px;vertical-align:-2px;margin:0 4px 0 10px;padding:0;border:1px solid #777;border-radius:2px}
.f14-figd-note{font-size:12px;color:#222;margin-top:6px}
</style>
<div class="f14-figd-title">图 D（§9）：三种编译策略的"编译时间 – 内存 – 运行效率"对比（§6.2 手算：LayerNorm 子图，60 个实例 × 100 次执行，对数坐标）</div>
<div class="f14-figd-lg">图例：<span class="f14-figd-sw" style="margin-left:0;background:#ef9a9a;border-color:#c62828"></span>总编译时间 CT<span class="f14-figd-sw" style="background:#90caf9;border-color:#1565c0"></span>总运行时间 RT（含 DVM 的 Host 侧编码与设备端解码）<span class="f14-figd-sw" style="background:#c8e6c9;border-color:#2e7d32"></span>字节码 VM（PT-DVM）</div>
<svg viewBox="0 0 680 330" style="width:100%;max-width:680px" xmlns="http://www.w3.org/2000/svg">
<rect x="0" y="0" width="680" height="330" fill="#ffffff" stroke="#e0e0e0"/>
<text x="170" y="18" font-size="12" font-weight="bold" fill="#222">时间（对数坐标，ms）</text>
<text x="470" y="18" font-size="12" font-weight="bold" fill="#222">端到端 / 编译占比 / 内核缓存内存</text>
<line x1="206" y1="26" x2="206" y2="200" stroke="#e0e0e0"/><line x1="242" y1="26" x2="242" y2="200" stroke="#e0e0e0"/><line x1="278" y1="26" x2="278" y2="200" stroke="#e0e0e0"/><line x1="314" y1="26" x2="314" y2="200" stroke="#e0e0e0"/><line x1="350" y1="26" x2="350" y2="200" stroke="#e0e0e0"/><line x1="386" y1="26" x2="386" y2="200" stroke="#e0e0e0"/><line x1="422" y1="26" x2="422" y2="200" stroke="#e0e0e0"/>
<line x1="170" y1="200" x2="440" y2="200" stroke="#555"/>
<text x="170" y="216" font-size="10" fill="#222" text-anchor="middle">1 ms</text><text x="206" y="216" font-size="10" fill="#222" text-anchor="middle">10</text><text x="242" y="216" font-size="10" fill="#222" text-anchor="middle">100</text><text x="278" y="216" font-size="10" fill="#222" text-anchor="middle">1 s</text><text x="314" y="216" font-size="10" fill="#222" text-anchor="middle">10 s</text><text x="350" y="216" font-size="10" fill="#222" text-anchor="middle">100 s</text><text x="386" y="216" font-size="10" fill="#222" text-anchor="middle">10³ s</text><text x="422" y="216" font-size="10" fill="#222" text-anchor="middle">10⁴ s</text>
<text x="166" y="54" font-size="11" fill="#222" text-anchor="end" font-weight="bold">Inductor-r</text>
<text x="166" y="68" font-size="10" fill="#444" text-anchor="end">每实例重编译（≈ 运行时 JIT / 离线枚举）</text>
<rect x="170" y="40" width="222.5" height="14" fill="#ef9a9a" stroke="#c62828"/><text x="397" y="51" font-size="10" fill="#222">CT 1,517,938.56 ms</text>
<rect x="170" y="58" width="88.3" height="14" fill="#90caf9" stroke="#1565c0"/><text x="263" y="69" font-size="10" fill="#222">RT 282.74 ms</text>
<text x="470" y="46" font-size="10" fill="#222">端到端 CT + RT = 1,518.22 s</text>
<text x="470" y="60" font-size="10" fill="#222">编译占总时间 99.98%；编译/运行比 5.37×10³</text>
<text x="470" y="74" font-size="10" fill="#222">内存 S·K：每个实例缓存一个机器码内核</text>
<text x="166" y="110" font-size="11" fill="#222" text-anchor="end" font-weight="bold">Inductor-d</text>
<text x="166" y="124" font-size="10" fill="#444" text-anchor="end">shape-general 内核，一种尺寸编译一次</text>
<rect x="170" y="96" width="181.3" height="14" fill="#ef9a9a" stroke="#c62828"/><text x="356" y="107" font-size="10" fill="#222">CT 108,446.42 ms</text>
<rect x="170" y="114" width="91.9" height="14" fill="#90caf9" stroke="#1565c0"/><text x="267" y="125" font-size="10" fill="#222">RT 357.43 ms</text>
<text x="470" y="102" font-size="10" fill="#222">端到端 CT + RT = 108.80 s</text>
<text x="470" y="116" font-size="10" fill="#222">编译/运行比 3.03×10²</text>
<text x="470" y="130" font-size="10" fill="#222">内存 S'·K：按 h 触发 JIT（4 种 h 共 4 次）</text>
<text x="166" y="166" font-size="11" fill="#222" text-anchor="end" font-weight="bold">PT-DVM</text>
<text x="166" y="180" font-size="10" fill="#444" text-anchor="end">字节码 VM：每实例 Host 编码</text>
<rect x="170" y="152" width="6.4" height="14" fill="#ef9a9a" stroke="#c62828"/><text x="182" y="163" font-size="10" fill="#222" font-weight="bold">CT 1.51 ms（单实例 25.2 µs）</text>
<rect x="170" y="170" width="87.6" height="14" fill="#90caf9" stroke="#1565c0"/><text x="262" y="181" font-size="10" fill="#222" font-weight="bold">RT 271.14 ms</text>
<text x="470" y="158" font-size="10" fill="#222" font-weight="bold">端到端 CT + RT = 0.2727 s</text>
<text x="470" y="172" font-size="10" fill="#222" font-weight="bold">编译只占 0.56%；编译/运行比 5.57×10⁻³</text>
<text x="470" y="186" font-size="10" fill="#222" font-weight="bold">内存 ≈ 0：不缓存内核与融合决策</text>
<text x="10" y="242" font-size="11" fill="#222">• 编译时间：Inductor-r 的总时间里 99.98% 是编译，字节码 VM 只有 0.56%；三者总时间之比约 1,518,221 / 272.65 ≈ 5.57×10³（Table 4 数据）。</text>
<text x="10" y="260" font-size="11" fill="#222">• 运行效率：PT-DVM 的 RT（271.14 ms）低于 Inductor-r（282.74）与 Inductor-d（357.43）——把 Host 侧编码计入运行时间仍最快，对应 Table 3 相对 Inductor-d 平均 1.63×、最高 11.77×。</text>
<text x="10" y="278" font-size="11" fill="#222">• 服务场景放大（S = 10,000 个 shape，各出现 1 次，T_c = 25.3 s、T_r = 4.7 ms）：离线枚举或首次 JIT 的编译总量 2.53×10⁵ s ≈ 70.3 小时、缓存需 10 GB（K = 1 MB【假设】）；</text>
<text x="18" y="294" font-size="11" fill="#222">字节码 VM 端到端 10⁴ × (4.52 + 0.0252) ms = 45.5 s。</text>
<text x="10" y="312" font-size="11" fill="#222">• 边界：R → ∞ 且 S 很小时编译被摊销，DVM 没有编译时间优势（静态图场景）；T_r 极小的实例（if-else-add，FLOPs &lt; 0.007 ms）上 DVM 略慢于 PT-eager。</text>
</svg>
<div class="f14-figd-note">看这张图要抓住的一点：三条红色 CT 条横跨 6 个数量级，而三条蓝色 RT 条几乎一样长——DVM 的“5 个数量级”赢在编译时间，运行效率只是略优（1.1–1.8×）；两者口径不同，不能把前者说成“模型快了 5 个数量级”。</div>
</div>

## 10. 实验结果与证据

### 10.1 实验总表

实验平台【原文 §6】：主要为 openEuler 22.03 LTS-SP4、4 颗 64 核鲲鹏 920（256 逻辑核）、8 张 Ascend 910B2、2 TB 内存；BERT、MMoE、Qwen3-14B 的结果来自另一台 4 颗 48 核 CPU（384 逻辑核）、8 张 Ascend 910（与 910B 架构相似但算力更高）、2 TB 内存的机器。软件：torch-npu 2.7.1、CANN 8.5.0、triton-ascend 3.4.0、MindSpore 2.7.2（Llama3.1-8B）/ 2.8.0（Qwen3-14B）。

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 单算子 matmul（§6.1.1，Table 3–4） | 910B2，单卡；$m\in[1,8192]$，$(n,k)$ 取 9 组 LLM 常见值（Table 2）；随机 60 个 shape，每实例 100 次 | PT-eager、Inductor-r、Inductor-d | PT-DVM 平均加速 1.09 / 1.19 / 1.31×；范围 0.91–1.27 / 0.88–2.18 / 0.93–2.62×；加速 >1 的实例占 93% / 62% / 93%；最大编译时间 0.11 ms 对 115.88 / 200.99 ms | 含编码与解码开销的实现仍能与调优内核持平或更快 | 四种方法都调 AOL 内核，差异来自 Host 开销；38% 实例不如 Inductor-r |
| 子图 LayerNorm（§6.1.2） | 910B2；$b\in[1,60]$，$s=8192$，$h\in\{1024,2048,3072,4096\}$；60 个 shape | 同上 | 相对 PT-eager / Inductor-r / Inductor-d 平均 1.32 / 1.09 / 1.63×；范围 1.19–1.67 / 1.01–1.45 / 1.01–11.77×；均 100% 实例 >1；CT/RT 5.57×10⁻³ 对 5.37×10³ / 3.03×10² | 按实例 tiling 优于 Inductor-d 的 shape-general 内核 | 11.77× 是单实例极值；Inductor-d 对 4 种 $h$ 共触发 4 次 JIT |
| 子图 addmm（§6.1.2） | 910B2；$m\in[1,8192]$，$(n,k)$ 同 matmul | 同上 | 平均 1.59 / 1.73 / 1.82×；范围 0.94–5.96 / 0.90–6.59 / 0.94–6.81×；98% 实例 >1 | Cube-向量融合有效 | Inductor 直接调厂商库、PT-eager 未融合，对照并非"最优融合基线" |
| 子图 if-else-add（§6.1.2，Figure 13） | 910B2；$b\in[1,256]$，$s\in[1,512]$，$f\in[1,8192]$；随机 shape 与分支 | 同上 | 平均 1.47 / 1.21 / 1.58×；范围 0.93–1.63 / 1.03–3.21 / 1.06–6.88×；CT/RT 2.17×10⁻² 对 1.58×10⁴ / 5.55×10² | 动态控制流下运行时融合可行且编译开销可忽略 | FLOPs < 0.007 ms 的实例略逊 PT-eager；DVM 的 CT/RT 在此最高 |
| 模型 BERT（训练）/ MMoE（推理）（§6.1.3，Figure 15，Table 5） | 910；BERT $b\in\{2,4,8,16\}$、$s=128$；MMoE $b\in\{2048,\dots,16384\}$、$f=47104$；每点 10 次 | PT-eager、Inductor-r | PT-DVM 比 PT-eager 快 1.05–1.26×，比 Inductor-r 快 0.97–1.64×；Inductor-r 在 BERT $b=16$ 时局部内存 OOM；编译时间 MMoE 27.1–204 ms 对 4.84×10⁵–3.76×10⁶ ms，BERT 4.09×10⁴–4.23×10⁴ ms 对 1.50×10⁵–3.43×10⁵ ms | 算子编译器在模型级有效 | PT-DVM 沿用 Inductor 的融合决策，未体现 DVM 融合器；BERT 上 DVM 的编译时间含图级编译，CT/RT 达 1.11×10³–1.28×10³ |
| LLM Qwen3-14B / Llama3.1-8B 微调（§6.1.3，Figure 16，Table 6） | 8×910；Qwen3-14B 模型并行 8，$b\in\{1,2,4,8\}$、$s=4096$；Llama3.1-8B 数据并行 2 × 模型并行 4，$b\in\{1,2,3,4\}$、$s=8192$ | MS-O0 | MS-DVM 比 MS-O0 快 1.07–1.21×；编译时间 Qwen 278–302 ms 对 266–841 ms，Llama 127–128 ms 对 118–129 ms | 静态图融合器加算子编译器在 LLM 上有效，图级编译时间与 O0 相当 | 仅静态图（微调）；无 Inductor 对照；融合器与算子编译器的贡献未拆分 |
| 编译时间（§6.2，Table 4） | 910B2 | Inductor-r、Inductor-d | 单实例最大编译时间：LayerNorm 0.10 ms 对 37,802.36 / 35,696.20 ms；if-else-add 0.05 ms 对 35,352.37 / 35,425.44 ms；matmul 0.11 ms 对 115.88 / 200.99 ms；addmm 0.11 ms 对 521.79 / 288.30 ms | 最大编译时间最高快 5 个数量级 | 口径为单实例最大值，且只在 Inductor 真正触发编译的两个子图上成立 |

### 10.2 口径核对

**11.77× 的口径。** 【原文 Table 3】11.77× 是 LayerNorm 上 PT-DVM 相对 **Inductor-d** 的**单实例最大**加速比；相对 Inductor-d 的平均加速为 1.63×，范围 1.01–11.77×；相对 **PT-eager** 的平均加速为 **1.32×**，范围 1.19–1.67×；相对 Inductor-r 平均 1.09×。它不是模型级或平均意义上的提升，论文摘要中"最高 11.77×"的措辞对应的是这一极值。

**"5 个数量级"的口径。** 【原文 §1、§8】指"最大编译时间"。按 Table 4 计算【推导】：LayerNorm 上 Inductor-r 与 PT-DVM 的单实例最大编译时间之比为 $37{,}802.36/0.10\approx3.8\times10^{5}$，Inductor-d 为 $35{,}696.20/0.10\approx3.6\times10^{5}$；if-else-add 上 Inductor-r 为 $35{,}352.37/0.05\approx7.1\times10^{5}$，Inductor-d 为 $35{,}425.44/0.05\approx7.1\times10^{5}$——均达到 5 个数量级以上（约 5.6～5.8 个数量级）。但在 matmul 与 addmm 上，Inductor 直接调用厂商库而不编译算子，其编译时间只是走完流程的开销，比值分别约 $115.88/0.11\approx1.1\times10^{3}$ 与 $521.79/0.11\approx4.7\times10^{3}$，只有 3～4 个数量级。

### 10.3 公平性与消融分析

- **基线选择。** 论文说明由于多数现有工作未在 Ascend NPU 上实现，只与 Ascend 上可用的编译器比较【原文 §6】。因此没有与 Helix、BladeDISC、DietCode 等动态 shape 方法直接对比。
- **时间统计口径。** Inductor 的运行时间不含编译时间（对 DVM 有利）；DVM 的运行时间包含 Host 侧编码与设备端解码（对 DVM 不利）；DVM 的"编译时间"只统计 Host 侧【原文 §6 Metrics】。两种口径并存，Table 3 的加速比与 Table 4 的 CT/RT 应分开解读。
- **模型级评估的归因。** torch-npu 上的 PT-DVM 沿用 Inductor 的融合决策（DVM 融合器当时尚未集成进 torch-npu）【原文 §6】，因此 1.05–1.64× 的模型级收益只反映算子编译器；融合器的能力只通过 MindSpore 上 MS-DVM 对 MS-O0 的 1.07–1.21× 间接体现，且其中图级融合与算子优化的贡献没有拆分。
- **消融。** 论文没有对"tile 级 vs 标量级字节码""代价模型 vs autotuning""流水线隐藏""空间/时间堆叠"做逐项消融。间接证据是 Table 4 的 CT/RT 比例（说明编码与解码开销可忽略）与 Figure 6 的例子（说明代价模型的行为）。
- **精度。** 论文未报告数值误差对比；融合本身不改变逐元素计算的顺序语义，但按实例 tiling 可能改变归约的分块顺序，这一点论文未讨论。
- **覆盖面。** 4 个算子/子图、4 个模型；LLM 只评估微调（静态图）；动态图融合只在 if-else-add 上验证；论文未说明 torch-npu 子图实验中动态图融合器是如何驱动的（§6 提到融合器尚未集成进 torch-npu，但 if-else-add 的结果又要求每次生成正确的函数定义），这一点存疑。

## 11. 局限性与反例

**（1）硬件依赖。** 设计要求目标加速器具备可并行运行的不同类型计算流【原文 §1】，实际上还需要一个能运行解释循环的可编程标量单元，以及预编译的虚拟指令函数库。没有标量单元的固定功能加速器无法直接照搬（§12 讨论替代形态）。

**（2）极小实例上的解释开销。** 由 §6.4 的模型，tile 越小，$Jd/\sum\tau_j$ 越大。论文自己的证据：if-else-add 在 FLOPs 小于 0.007 ms 时 PT-DVM 略逊于 PT-eager，且该子图的 CT/RT 是四个测试中最高的 2.17%【原文 §6.1.2、§6.2】。

**（3）无 autotuning 的代价模型。** 代价模型只有 tile 数、tile 大小与常数 2，不建模带宽、缓存、尾效应与 Cube 的分形利用率。matmul 上 PT-DVM 在 38% 的采样实例不如 Inductor-r，最小加速比 0.88【原文 Table 3】。对 Cube 这类对 tiling 极敏感的算子，按实例编码并不等于按实例最优。

**（4）融合模式有限。** Cube 后融合目前只支持逐元素向量算子【原文 §5.1】；仓库文档进一步说明向量元 Kernel 中归约后接向量算子不保证总能融成单一内核，Cube 只支持 fp16/bf16、最多 2 个 batch 维【原文-仓库文档 tutorial.md §4.1–4.2】。

**（5）动态图融合的评估不足。** 流式融合把算子延迟到冲刷条件出现，增加了首算子的等待；论文只在 if-else-add 上验证，且融合器在模型级评估时尚未集成进 torch-npu。

**（6）"不缓存"的另一面。** 不缓存内核与融合决策节省了内存，但每个实例都要在 Host 侧重新编码与决策；静态 shape 场景下仓库实际上会缓存字节码、之后只做地址重定位【原文-仓库文档 tutorial.md §2.2】，这说明"每次都编译"只在 shape 真正变化时才是必要代价。

**（7）精度风险。** 论文未讨论按实例 tiling 导致的归约顺序变化对数值结果的影响。

### 11.1 值得验证的反例与边界场景

**反例 A：小 tile、低算术强度链。** 场景：一串逐元素操作作用在很小的张量上（如 $b=1$、$s=1$、$f=16$ 的 if-else-add）。预测：$T_e$（约 50 µs）与 $Jd$ 都无法被 $\mu$s 级的执行掩盖，PT-DVM 明显慢于直接调用 AOL 内核。验证方法：固定 $s=1$、$f\in\{16,64,256,1024\}$ 扫描，记录运行时间与 `Das()` 导出的指令数，计算 $Jd/\sum\tau_j$，并与 PT-eager 对比；预期在某个 $f$ 处出现交叉。

**反例 B：Inductor 胜出的 matmul shape。** 场景：Table 3 中 38% 的实例 Inductor-r 更快。假设：这些实例集中在 $(n,k)=(28672,8192)$ 等大 shape 上，autotuned tiling 的 Cube 利用率优势超过 DVM 的 Host 开销优势【假设】。验证方法：按 $(n,k)$ 分组重跑 Figure 11 的数据，比较每组的中位数；若假设成立，应在大 $k$ 组看到 Inductor-r 领先，并可用 Cube 利用率计数器确认。

**反例 C：解码无法隐藏的指令组合。** 场景：以 `Copy`/`Broadcast` 为主、缺少长耗时 DMA 或矩阵指令的 tile（例如纯布局转换算子）。预测：Scalar 解码成为瓶颈。验证方法：对比"同一 tile 拆成多条小指令"与"合并为一条大指令"两种编码的运行时间，若差异显著则解码未被隐藏。

**反例 D：多分支跨分支融合。** 论文声称能比现有方法更灵活地处理跨分支融合，但只验证了每个分支内部的融合。验证方法：构造两个分支输出汇合后再接逐元素算子的子图，检查流式融合器是否在汇合点前冲刷；若冲刷，则跨分支融合仍未发生。

## 12. 面向端侧 AI 编译器的工程迁移

### 12.1 是否适合迁移：先做判断

读者场景是**小算力 NPU 上的 CNN / AIISP / ViT 推理**：整网融合、图优化、行级 tile、DDR 与片内 Buffer、跨算子调度、计算与搬运流水线。这类平台与论文的 910B 有三点根本差异：(i) 核数少（通常 1～4 个计算核，甚至是纯流水线而非 SPMD 多核）；(ii) 大多没有可运行解释循环的 Scalar 单元，而是由命令处理器消费 DMA 描述符与层描述符；(iii) 片内 SRAM 只有几百 KB 到几 MB，tile 高度往往由行缓冲决定。

因此【推演】：**DVM 的虚拟机本体不应原样照搬，但它的核心思想——"把 shape 相关的 lowering 推迟到运行时，以微秒级编码生成一份 tile 级的紧凑程序，由预编译好的积木执行"——非常适合端侧**，形态可以从"字节码 + 虚拟机"变为"描述符程序 + 命令处理器"。端侧常见的动态来源（AIISP 输入分辨率、ViT 的 token 数、检测后处理的动态数量）恰恰是离线编译器要么分桶要么枚举的痛点。

### 12.2 迁移对照表

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 运行时 tiling（Algorithm 1）与代价模型 | 动态分辨率 / 动态 token 数下，离线只能分桶填充或枚举 | 以"片内 Buffer ÷ 活跃张量峰值"为上限，由外向内剪枝，解析代价模型选 tile；无硬件实测 | SRAM 小、核少、tile 高度受行缓冲与突发长度约束；无 40 核均分 | 代价模型改为 $\min_k\{k\cdot(T_{\mathsf{tile}}+T_{\mathsf{launch}})\}$ 并显式加入 DDR 字节项；tile 高度对齐到行/突发 | 编码时间（< 50 µs 量级【推演目标】）、片内峰值、DDR 字节 |
| tile 级字节码 + header/body | 每个实例需要一份"怎么搬、怎么算"的程序，但不能重新编译内核 | header（类型、代码长度、tile 数）+ body（指令、地址、大小）；一条指令 = 一个 tile 的搬运或计算 | 端侧由 DMA 2D 描述符 / 层描述符驱动，不是 Scalar 单元解码 | 把 `Load/ViewLoad/Store/ViewStore` 映射为 DMA 描述符（stride/size 字段天然对应），计算指令映射为层描述符 | 描述符条数、命令处理器吞吐、描述符内存 |
| 布局由访存指令处理 | 多输入布局、拼接、对齐要求 | 计算内核与全局布局解码，布局转换在搬运时完成 | 端侧布局转换常由 DMA 重排或专用单元完成 | 描述符增加转置/重排/对齐字段 | 布局转换耗时、正确性 |
| 符号推导融合（静态图） | CNN/ViT 整网融合要在 H、W 未知时决定 | 融合条件写成符号等式（如 $b=c$），离线判定、运行时只做形状推导 | 端侧几乎都是静态图，这一条比动态图融合更重要 | 把符号化融合条件嵌入离线图优化 pass；运行时 shape 推导替代 `Normalize` | 融合覆盖率、DDR 字节、片内峰值 |
| 流式融合（动态图缓冲区） | 原型/调试阶段的 eager 执行；数据依赖的后处理 | 算子进缓冲区即决策，不可融合或需回传时冲刷 | 端侧通常不运行动态图 | 只用于工具链的 eager 模式或后处理子图 | 融合机会数、首算子延迟 |
| 空间/时间堆叠（Figure 9） | 多分支 DAG 核利用率低；多算子 launch 开销高 | 空间：独立算子分核；时间：依赖算子同核顺序执行、合并为一次下发 | 核少，空间堆叠收益有限；时间堆叠对应命令链（command list）合并 | 以命令链减少 Host-设备交互；双分支按核数拆分 | 利用率、launch 次数、端到端延迟 |
| 隐藏编译开销（§3） | Host CPU 弱，编码不能占用执行时间 | 编码下一层与执行当前层流水；tile 级指令让编码量与 shape 无关 | 编码必须更轻，CPU 可能还要跑别的任务 | 预编码指令模板，运行时只填地址与大小（类似 `PreCodeGen` + 重定位） | CPU 占用、端到端延迟抖动 |

### 12.3 融合与调度专项分析【推演】

**直线网络到多分支 DAG。** DVM 的融合组是线性的（Cube 后接若干逐元素算子，或向量链），时间堆叠允许依赖但仍是串行执行。端侧的 ViT block、MobileNet 的跳跃连接、AIISP 中多路统计汇合都是 DAG：分支各自可融合成直线组，汇合点是天然的融合断点候选，但若汇合后的算子只需分支输出的一行（行级 tile），则可以让两个分支在同一个行区间上"伪直线"融合——这正是 DVM "向量算子从一个矩阵 tile 取得完整输入"约束在行维上的类比。**融合断点选择**：在以下位置断开——片内 Buffer 无法同时容纳所有活跃分支的行块、分支 tile 高度不同、需要全局归约（如 LayerNorm 的均值）或跨行依赖（如大核卷积）。

**Kernel > Stride 时的重叠行。** 当卷积核高度 $K_h$ 大于步进 $S$ 时，相邻行块共享 $K_h-S$ 行输入。四种策略：(a) 驻留——共享行留在片内 Buffer，要求 Buffer 预留 $ (K_h-S)\times W\times C_{\mathsf{in}}$；(b) 重读——从 DDR 再读一次，多付 DDR 字节但省 Buffer；(c) 重算——对共享行重新执行上一层融合组，省 Buffer 与 DDR 但多付计算；(d) 混合——按行块位置选择。DVM 的代价模型只有 $k(\tilde L+2)$，不含 DDR 字节项，迁移时必须扩展为 $k\cdot(T_{\mathsf{tile}}+T_{\mathsf{launch}})+Q/BW$，并以 (a)～(d) 为决策变量之一。

**Tile 高度、Buffer 分配、Ring Buffer、双缓冲与流水线的联动。** 行级 tile 的高度 $H_t$ 同时决定：片内峰值（输入行块 + 输出行块 + 中间行块）、DMA 效率（行块越大，2D 搬运越接近突发长度）、流水线深度（双缓冲需要两份输入行块；Ring Buffer 需要多份）、以及重叠行驻留的可行性。建议把它们放在同一个约束求解里：决策变量 $(H_t,\ \text{驻留策略},\ \text{Buffer 分配},\ \text{缓冲份数})$，约束为片内容量与对齐，目标为延迟与 DDR 字节。

**分支共享数据的生命周期与同步。** 多分支共享的输入行块需要引用计数：所有消费分支都完成该行块后才能释放或覆盖；若分支在不同核上执行，还需要事件/信号量同步。引用计数与同步信息必须进入调度状态（见 12.4），否则状态转移会漏掉"某个行块仍被另一分支持有"这一事实。

**延迟最优与 DDR 最优分别求解，维护 Pareto 前沿。** 延迟最优倾向于大 tile、多缓冲、驻留；DDR 最优倾向于避免重读、少缓冲。两者常常冲突，建议对小规模 DAG 穷举得到 Pareto 前沿，再由业务约束（如功耗预算、热约束）选点。

### 12.4 建模思路（迁移建议，非论文结论）

- **固定参数**：有效计算能力 $P$、有效带宽 $BW$、片内容量 $M$、DMA 启动与同步成本 $c_{\mathsf{dma}}$、$c_{\mathsf{sync}}$、编码单条指令的成本 $c_{\mathsf{enc}}$。
- **决策变量**：合法调度顺序、融合边界、tile 高度、重叠行驻留策略、缓冲分配与份数、核间分配。
- **状态**：已完成的算子/行块集合、活跃 Tensor 与行块及其存储位置（DDR/片内）、片内占用、流水线进度（哪个缓冲在搬运、哪个在计算）、每个共享行块的引用计数。
- **约束**：依赖合法性、片内容量、对齐、精度（如 AIISP 整数路径要求位精确）、资源互斥（同一计算核同一时刻只跑一个 tile）。
- **目标 A**：最小化端到端延迟 $\max_{\text{核}}\sum(\text{tile 执行})+\text{流水线排空}$；**目标 B**：最小化 DDR 总读写字节数。
- **必须保留的历史信息**：每个活跃行块的位置与剩余引用数、每个缓冲的占用状态、每个核的当前进度；缺少引用计数会导致提前释放，缺少缓冲状态会导致覆盖未读数据。
- **求解**：小规模 DAG（≤ 10 个算子、≤ 3 个分支）用穷举建立 oracle；更大规模用 frontier DP（状态为各分支的进度与片内占用）、分解（分支内先融合，分支间再调度）、剪枝（丢弃被支配的 $(T,Q)$ 点）或 Beam Search，并明确这些方法只保证近似最优。若目标是峰值带宽而非总搬运量，需要另行建立时间相关的带宽模型（例如以固定时间窗统计字节数）。

### 12.5 一个"描述符级 DVM"的落地方案【推演】

1. **离线层**：对整网做图优化与符号化融合（借鉴 DVM 的符号推导），为每个融合组预编译计算内核模板与描述符模板；模板中的地址、tile 高度、大小字段留空。
2. **运行时层**：拿到真实 shape 后，用扩展的 Algorithm 1 求 tile 高度与重叠行策略，把参数填入描述符模板，形成 header（组类型、描述符数、tile 数）+ body（DMA/计算描述符）；这一步对应 DVM 的 `Normalize + CodeGen`，耗时应在几十微秒量级。
3. **设备层**：命令处理器按描述符执行，双缓冲/Ring Buffer 让第 $i+1$ 行块的搬运与第 $i$ 行块的计算重叠；多个融合组的时间堆叠合并成一条命令链，减少 Host 交互。
4. **不建议迁移的场景**：以极小算子为主的图（描述符开销占比高）、没有命令处理器只能由 CPU 逐条下发的平台、对 Host 抖动有严格实时约束的系统。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：现有端侧编译器对一组固定 shape（如 ViT block 的 3 种 token 数、CNN block 的 3 种分辨率、AIISP 的 2 种输入分辨率）离线编译并执行 | 原始实现（分桶或逐 shape 离线编译） | 正确性、延迟（取 100 次中位数）、DDR 读写字节（性能计数器）、片内峰值、各 shape 内核二进制总大小 | 结果可重复（变异系数 < 5%），计数器口径确认 |
| E1 | 最小融合组：一个向量链（如 LayerNorm 或 Conv→BN→ReLU 的行级 tile 版本）用运行时 tile 计算生成描述符程序 | 同一融合组的逐 shape 离线内核；机制开关：固定 tile 高度 vs 运行时 tile 高度 | 局部延迟、片内峰值、编码时间、描述符条数、DDR 字节 | 延迟达到离线内核的 95% 以上；编码时间 < 50 µs【推演目标】；片内峰值不超预算 |
| E2 | 多层/分支子图：ViT block（注意力分支 + MLP 分支 + 残差汇合）或双分支 CNN 块，动态 token 数/分辨率；比较空间/时间堆叠与四种重叠行策略 | 多种合法策略穷举（小 DAG oracle） | 调度开销、片内峰值、延迟、DDR 字节的 Pareto 点 | 运行时策略落在 oracle 的 Pareto 前沿附近（差距阈值由 E2 的穷举结果确定）；泛化到未参与调参的 shape |
| E3 | 整网：ViT-S/16 或移动 CNN 或完整 AIISP 流水线在目标板运行，全部融合组走运行时描述符生成 | 原始编译器方案（离线、分桶） | 端到端延迟、首次运行延迟（无编译停顿）、内核/描述符内存、精度 | 精度达标（整数路径位精确；浮点路径误差在业务容差内）；端到端延迟不劣于逐 shape 离线方案；内核内存下降；首帧无编译停顿 |

**E1 的细节。** 输入 shape：$[1, T, C]$，$T\in\{49,196,577\}$（ViT 常见 token 数），$C=384$；硬件：目标端侧 NPU（片内 SRAM 记为 $M$）。变量：tile 高度 $H_t$ 由 Algorithm 1 扩展版计算；采样：每个 shape 100 次取中位数。预期现象：延迟与离线内核持平，编码时间与 $T$ 无关、只与算子数有关。失败判据：延迟差距 > 10%——下一步排查 tile 对齐（行/突发长度）、DMA 2D 描述符效率、同步粒度；编码时间 > 100 µs——检查是否把 shape 推导与描述符生成串行化了。

**E2 的细节。** 输入：ViT block，$T$ 动态；变量：分支核分配（单核时间堆叠 vs 双核空间堆叠）、重叠行策略、缓冲份数（1/2/3）。预期：小 $T$ 时时间堆叠更优（launch 开销主导），大 $T$ 时空间堆叠更优（利用率主导）；存在交叉点。失败判据：运行时选择的策略与 oracle 差距 > 阈值——检查状态中是否遗漏引用计数或缓冲占用。

**建议模块与接口【推演】。** (1) `ShapeDeduction`：输入符号图与真实 shape，输出每个张量的具体 shape（对应 `Normalize`）；(2) `TilePlanner`：输入 shape、$M$、核数、带宽参数，输出 tile 高度与重叠行策略（Algorithm 1 的扩展）；(3) `DescriptorEmitter`：输入 tile 计划与内核/描述符模板，输出 header + body；(4) `CommandProcessor` 驱动：双缓冲/Ring Buffer；(5) `Oracle`：小 DAG 穷举器，离线运行。数据结构：描述符 `{type, src, dst, stride[], size[], extra}`；调度状态 `{完成集, 活跃行块→位置/引用数, 缓冲占用, 各核进度}`。测试用例：尾 tile 不填充的正确性；广播维跳过；重叠行驻留与重读的等价性；多分支引用计数释放时机。优先级：E1（一天内可验证"运行时 tile 参数 + 离线内核模板能否持平"）→ E2（一周量级）→ E3（长期，需要整网图优化与命令处理器配合）。

## 14. 论文总结与知识卡片

**一句话思想**：把动态算子的编译目标从机器码换成 tile 级字节码，让"按实例编译"的成本从秒级降到微秒级，从而使运行时编译与运行时融合在动态模型上可行。

**核心问题**：动态 shape 与动态图下，离线预编译要么编译时间/内存不可接受，要么牺牲优化机会；现有运行时编译又太慢。

**关键公式**：编译可行性 $T_{\mathsf{compile}}\le\varepsilon\,T_r$ 或 $T^{(k+1)}_{\mathsf{compile}}\le T^{(k)}_r$；tiling 代价 $\lceil\mathsf{\#tiles}/N\rceil\cdot(\tilde L+2)$，$\tilde L\le M/n_{\mathsf{max}}$；解码隐藏条件 $Jd\le\sum_j\tau_j$。

**核心算法**：Algorithm 1（由外向内 tiling，约束剪枝 + 代价模型）与 Algorithm 2（核间均分 tile，逐条解码执行）。

**收益机制**：编译时间 3～5 个数量级的下降；运行时融合与按实例 tiling 带来 1.1～1.8× 的运行时间收益。

**局限性**：依赖可编程标量单元；极小实例解释开销显露；无 autotuning；融合模式有限；动态图融合评估不足；精度未讨论。

**工程迁移价值**：对端侧编译器，可迁移的是"运行时生成 tile 级程序"的思想（描述符化），而不是虚拟机本体；对图优化器，可迁移的是"融合条件符号化、运行时只做形状推导"。

**下一步实验**：§13 的 E1——用一个行级 tile 的向量融合组验证"运行时 tile 参数 + 离线内核模板"能否持平逐 shape 离线内核。

**可迁移的设计原则**：
1. **把昂贵的部分换成便宜的等价物，而不是优化昂贵部分。** DVM 没有让 autotuning 更快，而是绕开了它。适用于编译瓶颈来自流程本身而非搜索质量的场景；不适用于搜索质量本身就是性能来源的场景（如大矩阵乘的 tiling）。
2. **粒度决定解释开销。** tile 级指令让指令数与 shape 脱钩。适用于有 SIMD/ tile 架构的硬件；不适用于只能逐标量执行的设备。
3. **把依赖 shape 的决策推迟到 shape 已知时，前提是决策成本与 shape 无关。** 适用于编码/推导时间只随算子数增长的设计；不适用于每次决策都要搜索或测量的系统。
4. **用硬件的并行流隐藏控制开销。** 适用于标量控制与数据路径分离的架构；不适用于单流水线、控制与计算争用同一资源的架构。
5. **不缓存也是一种优化。** 当单次生成足够便宜时，省去缓存管理的内存与一致性成本。适用于生成成本远低于缓存查找与维护成本的场景；不适用于生成仍需毫秒以上的场景。

## 15. 学习效果测试

**概念选择题**

1. DVM 相对传统运行时编译器（如 TorchInductor）把单实例编译时间降低约 5 个数量级，最直接的原因是：A. 使用了更快的 tiling 搜索算法；B. 不再生成机器码，而是在 Host 编码 tile 级字节码、在设备解码执行；C. 把编译结果缓存起来复用；D. 使用了更多的 AI Core 并行编译。
2. 关于 pattern-based fusion 与 stacking-based fusion，下列说法正确的是：A. 两者都要求算子相互独立；B. 时间堆叠要求算子相互独立；C. 空间堆叠把独立算子的 tile 调度到不同 AI Core，时间堆叠把不同算子的 tile 放到同一核顺序执行且不要求独立；D. stacking-based fusion 直接把两个算子的迭代合并。
3. 在 Ascend NPU 上，DVM 的字节码解码开销能够被隐藏，主要依赖：A. 更大的局部内存；B. Scalar 单元解码与 Vector/Cube/DMA 执行分属不同单元且解码远快于指令执行；C. 更高的 DDR 带宽；D. Host 侧的缓存。

**公式与数值推导题**

4. 某向量融合算子的主导 shape 为 $[64, 4096]$（fp16），$N=32$ 个 AI Core，局部内存足够容纳整个张量，指令宽度 32 字节。请按 $\lceil\mathsf{\#tiles}/N\rceil\cdot(\tilde L+2)$ 求最小代价的 tile 大小，并给出对齐后的 tile 大小与尾 tile 大小。
5. 设某动态算子在服务期内出现 $S'=2000$ 个实例，每个运行 1 次，$T_r=2$ ms。传统后端 $T_c=10$ s，DVM 的 $T_e=0.05$ ms。请分别计算离线枚举、JIT + 缓存、字节码 VM 三种策略的端到端总时间，并求出使运行时编译"可接受"（$\varepsilon\le1\%$）的 $T_{\mathsf{compile}}$ 上限。

**算法执行题**

6. 对主导 shape $[128, 2048]$（fp16）、$M=65{,}536$ 个元素、$n_{\mathsf{max}}=2$、$N=8$，逐行执行 Algorithm 1：写出每一步的 $i$、$\ell$、$L/\ell$、进入的分支、候选 $t$ 与代价，给出最终 tile 形状与 tile 数。
7. 某融合算子的字节码 body 含 6 条指令，程序指定 10 个 tile、使用 4 个 AI Core。请写出 Algorithm 2 中每个核的 $m$ 与 tile 区间，并说明访存类指令比计算类指令多接收什么参数、为什么。

**工程设计题**

8. 你在为一款没有 Scalar 单元、由 DMA 描述符与层描述符驱动的端侧 NPU 设计动态分辨率支持。请说明如何把 DVM 的 header/body 字节码、`ViewLoad` 的 stride/size 语义与 Algorithm 1 映射到描述符程序，并指出代价模型需要增加哪一项。
9. 给定一个两分支汇合的 ViT block（token 数动态），请设计融合断点与调度状态的表示，使 frontier DP 能正确处理分支共享行块的引用计数；说明哪些历史信息不能省略。

**反例分析题**

10. 某移动端模型的后处理由几十个作用于 $[1, 1, 16]$ 张量上的逐元素算子组成，部署团队报告 DVM 风格的运行时编码方案比直接调用预编译内核慢。请用 §6.4 的解码隐藏条件与 §6.2 的可行性判据解释原因，并提出一个验证实验与一种修改方案。

## 16. 后续阅读建议

**前置阅读**（理解论文的基线与方法）：
- Ansel 等，*PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*，ASPLOS 2024【论文引文 1】——论文的 Inductor-r/Inductor-d 基线来源，重点读 dynamic shape 与重编译策略。
- *LazyTensor: Combining Eager Execution with Domain-Specific Compilers*，arXiv:2102.13267【论文引文 12】——"延迟执行累积图再编译 + 哈希"的思路，是 DVM 动态图融合的对照。
- XLA 官方博客 *XLA - TensorFlow, Compiled*（2017）【论文引文 14】与 Apache TVM 议题 *[RFC] Dynamic Shape Support - Graph Dispatching*（2019，GitHub issue 4118）【论文引文 15】——分桶策略的来源。

**直接相关论文**（动态 shape 算子优化与动态图融合）：
- Zheng 等，*BladeDISC: Optimizing Dynamic Shape Machine Learning Workloads via Compiler Approach*，SIGMOD 2023【论文引文 21】——用 shape 相等关系做融合决策，与 DVM 的符号推导融合对照阅读。
- Zheng 等，*DietCode: Automatic Optimization for Dynamic Tensor Programs*，MLSys 2022【论文引文 20】——微内核方法的代表，理解"预先准备可复用计算块"的思路与局限。
- Zhou 等，*A Sample-Free Compilation Framework for Efficient Dynamic Tensor Computation*（Helix），SC 2025【论文引文 22】——不依赖 shape 范围的预编译方法，是论文认定的"仍受限于预编译"的最新对照。
- Silvestre 与 Pietzuch，*Tempo: Compiled Dynamic Deep Learning with Symbolic Dependence Graphs*，SOSP 2025【论文引文 11】；Chen 等，*DyCL: Dynamic Neural Network Compilation via Program Rewriting and Graph Optimization*，ISSTA 2023【论文引文 2】；Zhang 等，*Cocktailer: Analyzing and Optimizing Dynamic Control Flow in Deep Learning*，OSDI 2023【论文引文 19】——三条处理控制流的路线（lifting、拆分子网络、控制流进内核），对比 DVM 的流式融合。
- Shen 等，*Nimble: Efficiently Compiling Dynamic Neural Networks for Model Inference*，MLSys 2021【论文引文 10】；Zhu 等，*DISC: A Dynamic Shape Compiler for Machine Learning Workloads*，MLSys 2021 Workshop【论文引文 23】——内存密集算子的基础融合与动态 shape 编译器。

**硬件与工具文档**：
- 华为 Ascend 文档中的 *Hardware architecture abstraction*、*Heterogeneous parallel programming model*、*Ascend Operator Library*【论文引文 4、5、7】——理解 AI Core 抽象、SPMD 执行与 AOL 内核。
- MindSpore *Introduction to graph mode programming*【论文引文 8】——O0 图模式的定义。
- 仓库 `docs/tutorial.md` 与 `docs/development.md`——Kernel 生命周期、KernelType、调试方法。

**推荐阅读顺序**：先读 PyTorch 2 与 LazyTensor 建立对"运行时编译为何慢"的认识；再读 DietCode 与 BladeDISC 理解预编译与符号融合两条路线；然后回到本文 §4–§5；最后读 Helix、Tempo、DyCL、Cocktailer 作为最新对照。阅读本文时建议同步在仓库中用 `examples/01_add.py` 或 `examples/cc/muladd.cc` 跑通一个内核，并用 `Das()` 观察反汇编出的虚拟指令序列。

## 17. 参考资料

- 原文：<https://arxiv.org/abs/2603.24239>（v2，2026-04-02）。
- 代码仓库：<https://gitcode.com/mindspore/dvm>（Apache-2.0；`README.md`、`docs/tutorial.md`、`include/dvm.h`）。
- torch-npu（Ascend extension for PyTorch，论文引文 6）：<https://gitcode.com/Ascend/pytorch>。
- MindSpore（论文引文 9）：<https://www.mindspore.cn/>；图模式编程介绍（论文引文 8）：<https://www.mindspore.cn/tutorials/en/r2.8.0/compile/static_graph.html>。
- Ascend 硬件架构抽象（论文引文 5）：<https://www.hiascend.com/document/detail/en/canncommercial/800/opdevg/Ascendcopdevg/atlas_ascendc_10_0015.html>；异构并行编程模型（论文引文 7）：<https://www.hiascend.com/document/detail/zh/canncommercial/850/opdevg/Ascendcopdevg/atlas_ascendc_10_00028.html>；Ascend Operator Library（论文引文 4）：<https://www.hiascend.com/document/detail/en/canncommercial/800/apiref/aolapi/operatorlist_00001.html>。
- LazyTensor（论文引文 12）：<https://arxiv.org/abs/2102.13267>。
- XLA 博客（论文引文 14）：<https://developers.googleblog.com/xla-tensorflow-compiled/>；TVM dynamic shape RFC（论文引文 15）：<https://github.com/apache/tvm/issues/4118>。
- 其余前作（PyTorch 2、BladeDISC、DietCode、Helix、Tempo、DyCL、Cocktailer、Nimble、DISC、PluS）的标题、作者与会议信息以论文 §References 为准，本文未逐一核实其在线链接，故不列出 URL。

<!-- 事实核对记录
1. 论文版本：arXiv:2603.24239v2 [cs.PL]，页面标注 02 Apr 2026，许可 CC BY-NC-ND 4.0（纯文本第 41 行与页面底部）。已核对。
2. 作者与机构：Jingzhi Fang、Xiong Gao、Renwei Zhang、Zichun Ye（华为）、Lei Chen（HKUST, HKUST(GZ)）、Jie Zhao（Hunan University）、Chengnuo Huang、Hui Xu、Xuefeng Jin（华为）。"共同一作"脚注记号位于第一作者之后，第二位共同一作的身份未能在纯文本中确认。存疑。
3. Table 2 的 shape 范围、Table 3 的平均加速/范围/比例、Table 4 的全部数值、Table 5/6 的数值均取自本地 HTML（/tmp/papers/2603.24239.html）中 <math> 的 alttext 恢复结果，并与正文叙述交叉核对（如 LayerNorm 相对 Inductor-d 1.01–11.77、相对 PT-eager 平均 1.32；matmul 最大 CT 0.11 ms、Inductor-r/d 115.88/200.99 ms；if-else-add CT/RT 2.17%；Inductor-r 在 matmul 上总编译时间为总运行时间的 34.5×）。已核对。
4. "5 个数量级"的口径：论文摘要与结论写"maximum compilation time"；本文按 Table 4 最大 CT 自行计算得 LayerNorm 约 3.8×10^5、if-else-add 约 7.1×10^5，matmul/addmm 仅 10^3～10^4。计算为本文推导。
5. Algorithm 1 与 Algorithm 2 的行号与公式来自 HTML alttext 恢复；Algorithm 2 第 7 行 while 的条件表达式在 HTML 中不完整，本文以"未到 body 边界"描述，未编造具体表达式。
6. Figure 6 例子中的 820/788/832 为论文原文；"819 → 41 个 tile → 代价 1642"等对比行为本文按论文代价公式计算。
7. 代码仓库目录、文件名、README 内容（Apache-2.0、c220/c310、GPU cc≥7.0、被 MindSpore 与 TorchNPU 使用）于 2026-12-23 通过 GitCode API 与 raw 文件读取核实；dvm.h 的行号（KernelType 第 102–109 行、kDynamic 第 115 行、Kernel 类第 243 行、Normalize 第 630 行、CodeGen 第 638 行、Launch 第 645 行、Clear 第 650 行、PreCodeGen 第 656 行）来自当日抓取的 master 分支文件，后续提交可能使行号变化。源码文件与论文概念的对应关系为推测，未阅读实现。
8. tutorial.md 中的 Kernel 生命周期、KernelType 分类、动态 shape 与 Eager 用法、Mix 示例为仓库文档原文；本文 C++ 代码段为文档节选。
9. 论文未说明：矩阵虚拟指令的名称与 Table 1 未列出的原因；K 循环在指令内还是字节码层展开；局部内存大小的单位；torch-npu 子图实验中动态图融合器的驱动方式；精度对比。文中均已标注"论文未明确说明"或"存疑"。
10. §6.2 服务场景（S=10,000、K=1 MB）、§6.3 手算二（M=131,072 元素、N=32）、§6.4（d=20 ns、DMA 32 GB/s、向量 200 G 元素/s）、§7.3（K=N=256、M=300、128×128 tile、16^3 分形、4 核）、§9.1（1 TB/s、4×10^12 逐元素运算/s）、§9.2（Cube 2×10^14 FLOP/s）均为本文自造的推演数值，已标注【推演】或【假设】。
11. §16 列出的前作标题、作者、会议均来自论文参考文献列表；除论文给出链接者外未核实在线链接。
-->
