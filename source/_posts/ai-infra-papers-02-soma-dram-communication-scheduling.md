---
title: AI Infra 论文精读（02）：SoMa——多层融合之后，DRAM 通信时序才是新的优化空间
date: 2026-12-23 09:30:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, Fused-Layer, 算子融合, 端侧, 性能优化]
math: true
mermaid: true
---

> 论文：SoMa: Identifying, Exploring, and Understanding the DRAM Communication Scheduling Space for DNN Accelerators（Jingwei Cai、Xuan Wang、Mingyu Gao、Sen Peng、Zijian Zhu、Yuchen Wei、Zuotong Wu、Kaisheng Ma / 清华大学、西安交通大学、IIISCT、上海人工智能实验室、上海期智研究院；HPCA 2025；arXiv v1，2025-01-22）· [arXiv:2501.12634](https://arxiv.org/abs/2501.12634) · [代码（GitHub）](https://github.com/SET-Scheduling-Project/SoMa-HPCA2025) · [Zenodo 归档](https://doi.org/10.5281/zenodo.14599935) · 本文约 14500 字，阅读约 40 分钟。覆盖范围：arXiv 全文 v1（含 Artifact Appendix）。
> 标注约定：**【原文】**= 论文明确写出的内容（附节/式/图表号）；**【推导】**= 本文明示的推导或解释；**【推演】**= 本文作者的工程推演；**【假设】**= 待验证假设。

> 说明：本文未阅读 SoMa 开源仓库代码，§8 中涉及目录与模块的内容以论文 Artifact Appendix 为限，其余为标注的【推演】。§6、§7 的两层网络手算例子为本文自造，DRAM 时序已用脚本逐步核对，数值属于【推演】。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | SoMa: Identifying, Exploring, and Understanding the DRAM Communication Scheduling Space for DNN Accelerators |
| 作者与机构 | Jingwei Cai、Mingyu Gao、Zijian Zhu、Yuchen Wei、Kaisheng Ma（通讯，清华大学）；Xuan Wang、Zuotong Wu（西安交通大学 / IIISCT）；Sen Peng（西安交通大学 / IIISCT）；Mingyu Gao 兼上海人工智能实验室、上海期智研究院【原文，作者栏】 |
| 发表时间、会议或期刊 | HPCA 2025（arXiv v1 页眉标注 "HPCA 2025 Submission #78"）；arXiv 2025-01-22 |
| 原文与官方代码链接 | [arXiv:2501.12634](https://arxiv.org/abs/2501.12634)；[GitHub](https://github.com/SET-Scheduling-Project/SoMa-HPCA2025)；Zenodo 10.5281/zenodo.14599935；AGPL-3.0 许可【原文，§V-F、Appendix A】 |
| 研究领域 | DNN 加速器的编译器 / 调度框架；DRAM 通信调度 |
| 研究对象及硬件平台 | 通用"DRAM – 全局缓冲 GBUF – 多核（PE 阵列 + 向量单元 + L0）"加速器模板（Fig. 1）；实验配置为 16 TOPS 边缘平台与 128 TOPS 云端平台；已用于一款接近量产的商业加速器编译流【原文，§II、§V-E】 |
| 阅读难度与前置知识 | 中等。需要：层融合（fused-layer）的基本概念、双缓冲（double buffering）、片上/片外存储层次、模拟退火（SA）的基本形式 |
| 复现条件 | C++17 环境、GNU make；推荐 96 核以上服务器；复现 Fig. 6 与 Fig. 7 共 432 组实验在 192 核 Xeon Platinum 8260 上约需 2 天【原文，Appendix A】 |

**一句话总结**：当片上缓冲大到足以装下大多数单层权重后，单层数据流优化的边际收益消失；SoMa 把"层融合"与"预取 / 延迟写回"两个范式合并定义为 **DRAM 通信调度空间**，用一个六属性的 Tensor-centric Notation 编码，再用"缓冲分配器 + 两阶段模拟退火"搜索，相比 SOTA 框架 Cocco 同时取得 2.11× 性能与 37.3% 能耗下降。【原文，§I、§VI-B】

- **原来有什么问题**：现有层融合工作（Cocco、DeFiNES 等）只探索"融合哪些层"或"tile 多大"中的一两个维度；而传统双缓冲（上一 tile 预取、下一 tile 写回）在层融合后暴露出严重的 DRAM 与计算负载不均衡——有权重层的第一个 tile 要搬权重（DRAM 拥塞），后续 tile 几乎不访问 DRAM（带宽浪费）。【原文，§III-A、§III-B】
- **作者发现了什么**：各层的"DRAM 需求 / 计算需求"比值差异很大，融合后每个 tile 的比值差异**更大**（Fig. 3）。Cocco 调度下 Fig. 2 两种情形的 DRAM / 计算利用率分别只有 52.69% / 62.64% 与 72.45% / 45.84%。【原文，§III-B】
- **提出了什么**：(1) Tensor-centric Notation——两类六属性（层融合相关 LFA：计算顺序、细粒度融合切分 FLC、Tiling Number、DRAM Cut；DRAM 读写相关 DLSA：DRAM Tensor Order、Living Duration）及其解析方法；(2) SoMa 框架——Buffer Allocator 外层迭代，两阶段 SA 分别搜索 LFA 与 DLSA，精确评估器给出延迟与能耗；(3) 从模型输入到指令生成的完整编译流。【原文，§IV、§V】
- **效果如何**：相对 Cocco，第一阶段平均 1.82× 性能、−37.3% 能耗，第二阶段再 1.16×，合计 2.11×；第二阶段结果距理论上界平均仅 3.1%。ResNet-50 / ResNet-101 / Inception-ResNet-v1 / RandWire / GPT-2-Prefill / GPT-2-Decode 分别为 2.15×、2.18×、2.01×、2.61×、2.55×、1.14×。【原文，§VI-B】
- **有哪些限制**：GPT-2 Decode 阶段几乎无优化空间（1.14×，−3.1%），因为计算密度极低、延迟由权重与 KV cache 加载主导；Tiling 的切分维度由启发式决定（batch → 高 → 宽，不切通道）；SA 不保证最优；评估器把 load/store/compute 抽象为同步的指令组，不建模多 DMA 通道并行。【原文，§IV-A1、§VI-B；最后一点为【推导】】

**全文阅读地图**：§II 给出硬件模板与三类抽象指令 → §III 从层融合的不足引出"预取与延迟写回"这一被忽视的维度，并说明二者耦合 → §IV 定义 Tensor-centric Notation 与解析方法，并比较空间大小 → §V 描述 SoMa 框架（Buffer Allocator、两阶段 SA、评估器）→ §VI 实验与 LLM 现象分析 → §VII 设计空间探索的两条 Insight 与一个实际执行图的剖析 → §VIII 结论 → Appendix A 复现指南。

## 3. 背景知识与技术演进

### 3.1 技术演进的五个问题

**1. 最原始的方案是什么？** 单层数据流优化：把一层切成小 tile，调整 tile 的计算顺序与驻留位置，让权重、输入或输出之一驻留片上（weight / input / output stationary）。这是 Eyeriss、Timeloop、Maestro、Interstellar 等一系列工作的核心。【原文，§III 开头】

**2. 传统方案的数据流与复杂度？** 每层独立处理：读入该层输入与权重，计算，写回输出；层与层之间通过 DRAM 交换 fmap。对第 $i$ 层，DRAM 流量约为 $|\text{ifmap}_i|+|W_i|+|\text{ofmap}_i|$，整网为各层之和。【推导】

**3. 规模或硬件变化时出现什么瓶颈？** DRAM 带宽增长落后于晶体管密度增长，且加速器的专用计算单元占比更高，使带宽瓶颈更突出（§I 引 Wulf & McKee 的"内存墙"）。业界的应对是把 GBUF 做到几十甚至上百 MB（§III 引 TPUv4i、MTIA、Groq 等）。缓冲一大，单层的权重与 fmap 几乎都能装下，单层优化的收益就消失了——优化的主战场转移到**跨层**。【原文，§III】

**4. 之前的改进解决了什么、遗留了什么？** 层融合（Alwani MICRO'16 起）让前层输出留在片上供后层直接消费，省掉一写一读。Cocco（ASPLOS'24）探索"融合哪些层"，仅此一项就带来 1.89%–50.33% 的性能提升；DeFiNES（HPCA'23）分析了 tile 粒度（Tiling Number）对缓冲、halo 重叠与核内效率的影响；SET（ISCA'23，同组前作）定义了层间调度空间。遗留：这些维度没有被**联合**定义和探索；更关键的是，所有人的预取 / 写回都沿用传统双缓冲，没有把"何时搬"当作可调量。【原文，§III-A、§IV-B】

**5. 本文处于哪个位置？** 它把层融合范式（LFA）与预取 / 延迟写回范式（DLSA）合并成一个空间，用统一表示法编码，并提供端到端框架搜索；作者称据其所知这是首个全面定义与分析 DRAM 通信调度空间的工作（§I）。它与本系列上一篇 LoopTree 互补：LoopTree 把"分块 × 调度 × 保留"做成解析模型，SoMa 则把"融合边界 × tile 粒度 × 搬运时序"做成可编译的搜索框架。【推演】

### 3.2 关键前置概念

**(a) 硬件模板与三类指令**【原文，§II】：DRAM → GBUF（所有核共享）→ 每核私有的 $WL0,AL0,OL0$ 小缓冲 / 寄存文件 → PE 阵列（GEMM/Conv）与向量单元（逐元素、池化、LayerNorm）。论文把一组的 load（DRAM→GBUF）、compute（GBUF↔L0 与计算，抽象为一条）、store（GBUF→DRAM）作为抽象指令。在 DRAM-COMPUTE 图（Fig. 4 右侧）中，DRAM 行与 COMPUTE 行各用块表示，任一指令的起止都可以作为另一指令的开始标记。**最小例子**：一个 tile 的生命周期 = load 其 ifmap/权重 → compute → store 其 ofmap。

**(b) 层融合组（Layer-fusion Group, LG）与细粒度融合组（FLG）**【原文，§IV-A1】：LG 之间有 DRAM Cut，数据必须经 DRAM 往返；FLG 是 LG 内更细的切分，FLG 之间数据留在片上，但前一个 FLG 要把各 tile 的 ofmap **聚合**后才能交给后一个 FLG。切 FLG 的收益是能提前释放前段的权重。

**(c) Tiling Number 与 halo**【原文，§IV-A1】：一个 FLG 的 Tiling Number 决定其中每层被切成几个 tile；切分优先 batch（无 halo）、再高、宽，不切通道（切通道会让下一层拿不到全部通道，无法融合超过两层）。卷积 / 池化层的中间 tile 会产生 halo 重叠，所以中间层 tile 可能大于 $1/\text{Tiling Number}$。tile 越小，缓冲越省，但 halo 重算与访存越多、核内复用越少。

**(d) 传统双缓冲**【原文，§III-B】："在上一 tile 预取数据，在下一 tile 写回数据"。它假设每个 tile 的 DRAM 需求与计算时间大致匹配；层融合后这个假设被打破。

**(e) 模拟退火（SA）**【原文，§V-C】：以概率 $p=e^{(c-c')/(cT_n)}$ 接受更差的解，温度 $T_n=T_0\frac{1-n/N}{1+\alpha n/N}$ 随迭代下降。

**(f) 计算利用率与理论上界**【原文，Fig. 6 说明】：$Util(t)=\text{总运算量}/(\text{峰值算力}\times t)$；第二阶段的理论上界为 $Util(\min\{\sum_{\text{Tile}}T_{\text{cmp}},\ \sum_{\text{Tensor}}T_{\text{DRAM}}\})$，即 DRAM 或计算之一完全无停顿。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 单层数据流优化（Timeloop、Maestro 等） | 层内 tiling 与驻留 | 成熟、解析 | GBUF 变大后收益消失 | 把优化对象移到跨层 |
| Alwani fused-layer（MICRO'16） | 行分块融合相邻层 | 首次层间片上复用 | 固定粒度、固定双缓冲 | 粒度与时序都成为搜索维度 |
| Cocco（ASPLOS'24） | 搜索融合哪些层 | 仅此一项即 1.89%–50.33% | FLC 集合 ≡ DRAM Cut 集合；tile 粒度由启发式决定；双缓冲固定 | 开放 FLC、Tiling Number、DRAM 顺序、Living Duration |
| DeFiNES（HPCA'23） | 解析建模深度优先调度，分析 tile 粒度 | 给出粒度权衡 | LG 固定、粒度按间隔枚举，未联合探索 | 两阶段联合搜索 |
| SET（ISCA'23） | 定义层间调度空间 | 同组前作，空间定义 | 未含预取时序 | 纳入 DLSA |
| SoMa（本文） | 六属性编码 + 缓冲分配器 + 两阶段 SA | 2.11× / −37.3%；已落地编译器 | 启发式切分维度；SA 无最优保证；Decode 收益极小 | — |

## 4. 问题定义与瓶颈分析

### 4.1 形式化的问题

- **输入**：硬件配置（核数与组织、DRAM 带宽、缓冲大小）；框架配置（优化目标、搜索超参）；PyTorch 等框架生成的模型描述。【原文，§V-A】
- **输出**：指令；能耗与延迟报告；详细的调度方案（即六属性编码）。【原文，§V-A】
- **目标函数**：$Energy^{n}\times Delay^{m}$，$n,m$ 可调；实验取 $n=m=1$。【原文，§V-A、§VI-A1】
- **决策变量**：六属性（§3.2(b)(c) 与 §6.2）。
- **约束**：计算顺序不能有"从右到左"的依赖（§IV-A1）；DRAM Cut 集合 ⊆ FLC 集合（§IV-A1）；缓冲占用不超过容量（§V-B）；DRAM 张量的加载必须在其生产者（若有）写回完成之后（§V-D）；tile 启动必须等所有所需数据就绪且所有 $End\le$ 该 tile 的 DRAM 张量完成（§V-D）。
- **假设**：DRAM 读写按 DRAM Tensor Order **串行**进行（§V-D 条件 1）；load/store/compute 三类指令内部同步（§II）。

**优化目标、硬约束与评价指标的区分**：能耗与延迟是目标；缓冲容量是硬约束；"计算利用率"只是延迟的另一种表达（$Util(t)$ 与 $t$ 成反比），"平均缓冲占用"是诊断量。带宽、搬运字节数与延迟不能混为一谈：第二阶段只改时序、不改字节，所以能提升延迟却**不**降低 DRAM 能耗（§10 详述）。【推导】

### 4.2 根因：层融合放大了 tile 间的不均衡

**【原文，§III-B】** 观察：层与层之间的 DRAM/计算比值差异大（Fig. 3(a)(b)），融合后每个 tile 的比值更分散（Fig. 3(c)(d)）。机制：

1. 有权重的层，其**第一个 tile** 要加载权重（Fig. 2 的 $A_1,B_1,C_1$），DRAM 需求高 → 靠近纵轴的点；
2. 融合消除了大量 fmap 的 DRAM 访问（$A_i,B_i$ 的 ofmap 留在片上），许多 tile **完全没有** DRAM 需求（$B_2,B_3,B_4$）→ 靠近横轴的点。

传统双缓冲在这样的负载下：DRAM 繁忙时计算停等，DRAM 空闲时带宽白白浪费。Cocco 调度下 Fig. 2(c) 的 DRAM / 计算利用率为 52.69% / 62.64%，Fig. 2(d) 为 72.45% / 45.84%——两种资源都没有用满，这就是"重叠不足"的定量证据。【原文，§III-B】

**最小场景**【原文，§III-B、Fig. 2】：三层网络 A、B（有权重）与 C（池化），Tiling Number 为 4。$A_1,B_1,C_1$ 要搬权重（DRAM 拥塞），$B_2,B_3,B_4$ 的输入都在片上、没有任何 DRAM 访问（带宽闲置）。同一组内两类 tile 交替出现，传统双缓冲却假定每个 tile 的 DRAM 需求均匀——这是它失效的最小场景。

### 4.3 最小定量例子（【推演】，与 §7 手算一致）

两层网络 A（有权重）→ B（有权重），在 B 前切 DRAM，各切 2 个 tile。B 的权重很大（60 µs 传输），A 的 tile 计算 45 µs。传统双缓冲把 B 的权重放在 A2 期间才开始搬，A2 算完时权重只搬了一部分，B1 必须停等 27 µs；而 A1 期间 DRAM 却空闲了 36 µs。把 B 权重的预取提前到 A1 的空闲窗口并把它在 DRAM 队列里挪到 A1 输出写回之前，停顿消失，总时长 202 µs → 175 µs（§7.3 逐步手推）。这个例子说明：**瓶颈不是带宽总量，而是时序**。

### 4.4 两个范式为何耦合

**【原文，§III-C】** (1) 层融合与预取 / 延迟写回都在"用缓冲换 DRAM 优化"，二者竞争同一块 GBUF；(2) 融合选择决定了哪些张量需要与 DRAM 交互，从而决定预取 / 写回的可行空间。因此不能先固定一个再优化另一个，而要在一个空间里联合探索——但联合搜索代价高，这是 §V 采用两阶段 + 缓冲分配器的直接原因。

## 5. 核心洞察与创新点

### 5.1 创新一：识别"预取与延迟写回"为独立且被忽视的优化维度

- **观察到什么**：§4.2 的不均衡现象。
- **为什么可以利用**：DRAM 空闲窗口（无 DRAM 需求的 tile）与 DRAM 拥塞窗口（首次加载权重的 tile）在时间上交替出现，把搬运在时间轴上平移即可削峰填谷，**不增加任何带宽**。
- **改变了哪一步**：传统流程中"预取下一 tile、写回上一 tile"这条固定规则，变成每个 DRAM 张量一对可调的 $(Start,End)$。
- **收益来源**：减少流水线等待（计算停顿）与带宽浪费，不减少计算也不减少搬运字节。
- **代价**：提前预取意味着数据更早占用缓冲（与层融合竞争）；延迟写回意味着输出更晚离开缓冲。
- **去掉会怎样**：退回 Cocco 的双缓冲，§VI-B 显示第二阶段的 1.16× 将丢失。

### 5.2 创新二：Tensor-centric Notation——两类六属性

- **观察**：现有工作的调度方案都可以用"层序列怎么切、每段切几个 tile、DRAM 张量按什么顺序、各自活多久"来描述。
- **利用方式**：把这四个问题形式化为六属性，并给出两段式解析：先解析 LFA 得到计算序列、片上复用张量的占用、所有需与 DRAM 交互的张量；再解析 DLSA 得到每个 DRAM 张量的时序与占用。【原文，§IV-A】
- **代价**：空间是六维的，需要 SA 搜索；属性之间有依赖（DRAM Cut ⊆ FLC），操作时要保持合法。
- **去掉会怎样**：无法比较不同工作的空间大小（§IV-B），也无法让同一个 SA 引擎同时覆盖两类范式。

### 5.3 创新三：Buffer Allocator + 两阶段 SA

- **观察**：LFA 的微小变化（增删一个 DRAM Cut、改 Tiling Number）会让已优化的 DLSA 失效；而两阶段之间存在协同——第一阶段倾向减少 fmap 相关的 DRAM 访问，使剩余 DRAM 张量以权重为主（依赖少、可自由调整），第二阶段的优化空间反而更大。【原文，§V-A】
- **设计**：外层 Buffer Allocator 每轮把第一阶段的缓冲上限削减 $Buffer_{max}$ 的 $a\%$（实验取 10%），把省下的缓冲让给第二阶段；两轮连续不改进即停。【原文，§V-B】
- **代价**：两轮连续不改进即停是启发式，可能过早停止；每轮都是完整的两阶段搜索，总代价 ≈ 轮数 × 两阶段代价。
- **去掉会怎样**：单阶段混合搜索会让 DLSA 的好解在 LFA 变动时失效（§V-A 理由 1）。

### 5.4 创新四：带 Living Duration 语义的评估器

- **观察**：评估一个调度方案需要知道每个 DRAM 张量"最早何时可以开始"与"最晚何时必须结束"，以及计算 tile 的启动条件。
- **设计**：DRAM 张量启动三条件（前序张量完成；ifmap/权重的 $Start\le$ 当前 tile；ofmap 等生产 tile 完成）；tile 启动两条件（所需数据就绪；所有 $End\le$ 该 tile 的张量完成）。【原文，§V-D】
- **代价**：DRAM 队列串行假设简化了多通道 DMA 的真实情况。

### 5.5 新旧方案对照与数据流图

| 维度 | Cocco | DeFiNES | SoMa |
|---|---|---|---|
| 可变属性 | 计算顺序、DRAM Cut | LG 固定；Tiling Number 启发式或按间隔枚举 | 全部六属性 |
| FLC 集合 vs DRAM Cut 集合 | 相同 | — | 可不同（FLG 间片上传递） |
| 预取 / 写回 | 传统双缓冲 | 传统双缓冲 | DRAM Tensor Order + Living Duration |
| 搜索 | 硬件-映射协同探索 | 解析模型 + 枚举 | 缓冲分配器 + 两阶段 SA |
| 产物 | 调度方案 | 调度方案 | 指令 + 报告 + 方案（编译流） |

```text
传统双缓冲（层融合后）                      SoMa（预取提前、写回延后）
DRAM   [W_A I_A1][W_B....][O_B1 I_A2]      DRAM   [W_A I_A1][W_B......][O_B1 I_A2]
CMP      [A1 ][B1][A2 ][B2]                   CMP      [A1 ][B1][A2 ][B2]
              ^^ 停等 W_B                                   ^^ 无停等：W_B 在 A1 空闲期已搬完
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：SoMa 的核心不是新的融合算法，而是把"何时搬"提升为与"融合谁、切多大"同级的搜索维度，并证明二者必须在一个空间里联合探索。</div>

```mermaid
graph LR
  subgraph IN["输入"]
    HW["硬件配置<br/>算力 · DRAM 带宽 · GBUF 容量"]
    MD["模型描述<br/>层序列 · 张量形状"]
  end
  subgraph BA["Buffer Allocator（外层迭代）"]
    BL["每轮把第一阶段的缓冲上限下调 10%<br/>相邻两轮无改进即停"]
  end
  subgraph S1["阶段一 SA：搜索 LFA（决定有哪些 DRAM 张量）"]
    LFA["计算顺序 L · FLC 集合 F<br/>DRAM Cut D ⊆ F · Tiling Number τ"]
    DB["DLSA = 传统双缓冲<br/>按首次需要排序"]
  end
  subgraph S2["阶段二 SA：LFA 固定，搜索 DLSA（决定何时搬）"]
    DLSA["DRAM Tensor Order π<br/>Living Duration (s_t, e_t)"]
  end
  subgraph EV["评估器（带 Living Duration 语义）"]
    TL["三个 max 约束排 DRAM 时间轴<br/>计算 tile 的启动条件"]
    ED["Energy × Delay"]
  end
  subgraph OUT["输出"]
    IR["IR Generator → Instruction Generator"]
    INSN["指令 + 报告 + 方案"]
  end
  HW --> BL
  MD --> BL
  BL -->|"缓冲上限"| LFA
  LFA --> DB
  DB -->|"LFA 固定 · DRAM 张量集合（种类 / 数量 / 字节）"| DLSA
  DLSA --> TL
  TL --> ED
  ED -->|"Cost_temp 与 Cost_best 比较"| BL
  BL -->|"停止：输出最优编码"| IR
  IR --> INSN
  classDef f02in fill:#fff3e0,stroke:#ef6c00,color:#000;
  classDef f02ba fill:#ffe082,stroke:#f9a825,color:#000;
  classDef f02s1 fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef f02s2 fill:#ffe0b2,stroke:#ef6c00,color:#000;
  classDef f02ev fill:#c8e6c9,stroke:#2e7d32,color:#000;
  classDef f02out fill:#eceff1,stroke:#607d8b,color:#000;
  class HW,MD f02in;
  class BL f02ba;
  class LFA,DB f02s1;
  class DLSA f02s2;
  class TL,ED f02ev;
  class IR,INSN f02out;
```

图 A（§5）：SoMa 的整体机制——前四个属性（LFA）决定"有哪些 DRAM 张量"，后两个属性（DLSA：Tensor Order 与 Living Duration）决定"它们何时搬"；两阶段搜索由外层 Buffer Allocator 每轮让出 10% 缓冲来耦合。看这张图要抓住的一点：**第二阶段只改时间轴、不改字节数**，所以它的收益全在延迟（Energy × Delay 中的 Delay），而不在 DRAM 能耗。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值范围 | 是否决策变量 |
|---|---|---|---|---|
| $\mathcal{L}=(L_1,\dots,L_N)$ | 计算顺序（层的序列） | — | 依赖合法的排列 | **是**（LFA） |
| $\mathcal{F}$ | FLC 集合 | 切点位置集合 | $\subseteq\{1,\dots,N-1\}$ | **是**（LFA） |
| $\mathcal{D}$ | DRAM Cut 集合 | 切点位置集合 | $\mathcal{D}\subseteq\mathcal{F}$ | **是**（LFA） |
| $\tau_g$ | FLG $g$ 的 Tiling Number | 个 | 正整数 | **是**（LFA） |
| $\pi$ | DRAM Tensor Order | DRAM 张量的排列 | — | **是**（DLSA） |
| $(s_t,e_t)$ | DRAM 张量 $t$ 的 Living Duration | tile 编号 | — | **是**（DLSA） |
| $V_t$ | DRAM 张量 $t$ 的字节数 | B | — | 否 |
| $BW_{r},BW_{w}$ | DRAM 读、写带宽 | B/s | 硬件给定 | 否 |
| $T_t^{d}=V_t/BW$ | 张量 $t$ 的传输时间 | s | — | 否 |
| $T_k^{c}$ | tile $k$ 的计算时间 | s | 由核内调度器评估 | 否 |
| $P$ | 峰值算力 | OP/s | 硬件给定 | 否 |
| $Ops$ | 网络总运算量 | OP | — | 否 |
| $Buf$ | GBUF 容量 | B | 硬件给定 | 否（第一阶段上限由缓冲分配器决定） |
| $E,D$ | 一批样本的总能耗、总延迟 | J、s | — | 目标 |

### 6.2 六属性的形式化定义与两层例子逐条手写

**【原文，§IV-A】** 六属性分两类。下面用一个两层网络把每个符号写出来【推演】。设：

- 层 A：3×3 卷积，有权重 $W_A$，输入 $I$ 来自 DRAM；
- 层 B：1×1 卷积，有权重 $W_B$，输出 $O$ 写回 DRAM；
- B 的 ifmap 就是 A 的 ofmap。

**属性 1：计算顺序 $\mathcal{L}$**。只有一种合法顺序 $(A,B)$；$(B,A)$ 非法，因为 B 需要的数据在 A 算完前不存在（§IV-A1："从右到左的依赖"不允许）。

**属性 2：FLC 集合 $\mathcal{F}$**。两种典型取值：

- $\mathcal{F}=\{\}$：A、B 在同一个 FLG $[A,B]$ 内，按 tile 粒度交替执行 $A_1,B_1,A_2,B_2,\dots$；
- $\mathcal{F}=\{1\}$：切成两个 FLG $[A]$、$[B]$；A 的所有 tile 算完、ofmap 在片上**聚合**后，B 再开始；A 算完即可释放 $W_A$，代价是 A 的全部 ofmap tile 必须同时驻留。

**属性 3：Tiling Number $\tau$**。每个 FLG 一个。设 $\tau=2$：A、B 各切两个 tile。论文的启发式切分顺序是 batch → 输出高 → 输出宽，且高宽尽量相等以减少 halo（§IV-A1）。对中间层（卷积/池化）的 tile，因 halo 重叠，实际尺寸可能大于 $1/\tau$；具体算法沿用 Cocco 与 DeFiNES。

**属性 4：DRAM Cut 集合 $\mathcal{D}$**。

- 若 $\mathcal{D}=\{\}$（且 $\mathcal{F}=\{\}$）：A、B 融合为一个 LG，A 的 ofmap 全程留在片上；
- 若 $\mathcal{D}=\{1\}$：B 的 ifmap 必须从 DRAM 读，于是 A 的每个 ofmap tile 都要写回。

**由前四个属性导出 DRAM 请求集合**【原文规则，§IV-A1】：有权重的层 → 每个有权重层一个权重加载请求；前向依赖跨越 LG（或输入是网络输入）→ 相关 tile 的 ifmap 加载请求；后向依赖跨越 LG（或输出是网络输出）→ 相关 tile 的 ofmap 写回请求。

以 $\mathcal{F}=\{1\},\mathcal{D}=\{1\},\tau_A=\tau_B=2$ 为例，DRAM 张量共 10 个：

| 张量 | 类型 | 字节数（本文设定） | 传输时间 @16 GB/s |
|---|---|---|---|
| $W_A$ | 权重 | 160 KB | 10 µs |
| $I_{A1},I_{A2}$ | ifmap | 144 KB ×2 | 9 µs ×2 |
| $O_{A1},O_{A2}$ | ofmap（写） | 96 KB ×2 | 6 µs ×2 |
| $W_B$ | 权重 | 960 KB | 60 µs |
| $I_{B1},I_{B2}$ | ifmap（= $O_{A\cdot}$ 的回读） | 96 KB ×2 | 6 µs ×2 |
| $O_{B1},O_{B2}$ | ofmap（写） | 96 KB ×2 | 6 µs ×2 |

若 $\mathcal{D}=\{\}$，则 $O_{A\cdot}$ 与 $I_{B\cdot}$ 四个张量消失，只剩 6 个——这就是"层融合决定 DRAM 张量的种类与数量"。

**属性 5：DRAM Tensor Order $\pi$**。传统双缓冲按"首次需要"排序：$\pi_{c}=[W_A,I_{A1},I_{A2},O_{A1},W_B,I_{B1},O_{A2},I_{B2},O_{B1},O_{B2}]$。SoMa 可以把它改成 $\pi_{s}=[W_A,I_{A1},I_{A2},W_B,O_{A1},I_{B1},\dots]$，即把 $W_B$ 提到 $O_{A1}$ 之前。

**属性 6：Living Duration $(s_t,e_t)$**。语义【原文，§IV-A2】：(i) 在 $[s_t,e_t]$ 这段 tile 区间内，该张量占用缓冲；(ii) 对 ifmap 与权重，$e_t$ 固定为"最后一个需要它的 tile 的下一个"（即可释放的时刻），$s_t$ 是**可以开始加载**的最早 tile；对 ofmap，$s_t$ 固定为生产它的 tile（算完即可开始写回），$e_t$ 是"必须在此之前完成写回、否则该 tile 停等"的 tile。

对上例（tile 编号 $A1=0,A2=1,B1=2,B2=3$）：

| 张量 | 传统双缓冲 $(s_t,e_t)$ | SoMa 调整后 | 说明 |
|---|---|---|---|
| $W_A$ | $(0,\,1)$ | 同 | A2 后释放 |
| $I_{A1}$ | $(0,\,1)$ | 同 | A1 后释放 |
| $I_{A2}$ | $(0,\,2)$ | 同 | 在 A1 期间预取 |
| $O_{A1}$ | $(0,\,2)$ | $(0,\,2)$ | A1 算完即可写；必须在 B1 前完成（因 $I_{B1}$ 依赖它） |
| $W_B$ | $(1,\,4)$ | $(0,\,4)$ | **Start 从 A2 提前到 A1** |
| $I_{B1}$ | $(1,\,2)$ | $(1,\,2)$ | 必须等 $O_{A1}$ 写完 |
| $O_{A2}$ | $(1,\,3)$ | 同 | 必须在 B2 前完成 |
| $I_{B2}$ | $(2,\,3)$ | 同 | 在 B1 期间加载，等 $O_{A2}$ 写完 |
| $O_{B1}$ | $(2,\,4)$ | 同 | B2 期间写回 |
| $O_{B2}$ | $(3,\,\infty)$ | 同 | 最后写出 |

<div class="f02b-fig" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:10px 12px;margin:14px 0;color:#222;overflow-x:auto;">
<style>
.f02b-fig .f02b-title{font-size:15px;font-weight:bold;color:#222;margin:0 0 4px 0;}
.f02b-fig .f02b-legend{font-size:12px;color:#222;line-height:1.9;margin:0 0 8px 0;}
.f02b-fig .f02b-sw{display:inline-block;width:12px;height:12px;border:1px solid #90a4ae;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;}
.f02b-fig .f02b-panels{display:flex;gap:16px;align-items:flex-start;}
.f02b-fig .f02b-panel{background:#fff;border:1px solid #e0e0e0;border-radius:4px;padding:6px 8px;}
.f02b-fig .f02b-h{font-size:13px;font-weight:bold;color:#222;text-align:center;margin:0 0 4px 0;}
.f02b-fig .f02b-row{display:flex;align-items:center;height:22px;}
.f02b-fig .f02b-name{width:40px;font-size:12px;font-weight:bold;color:#222;}
.f02b-fig .f02b-meta{width:150px;font-size:11px;color:#222;}
.f02b-fig .f02b-track{position:relative;width:276px;height:20px;background:#eceff1;border:1px solid #cfd8dc;}
.f02b-fig .f02b-head{display:flex;align-items:center;height:20px;}
.f02b-fig .f02b-head .f02b-track{background:#e3f2fd;border-color:#90caf9;}
.f02b-fig .f02b-tick{position:absolute;top:0;width:66px;text-align:center;font-size:11px;line-height:20px;color:#222;border-right:1px dashed #90caf9;}
.f02b-fig .f02b-inf{position:absolute;top:0;left:264px;width:12px;font-size:11px;line-height:20px;color:#222;text-align:center;}
.f02b-fig .f02b-col{position:absolute;top:0;bottom:0;width:66px;border-right:1px dashed #cfd8dc;}
.f02b-fig .f02b-bar{position:absolute;top:2px;height:16px;background:#90caf9;border:1px solid #1565c0;border-radius:2px;font-size:10px;line-height:16px;color:#222;text-align:center;overflow:hidden;white-space:nowrap;}
.f02b-fig .f02b-bar.f02b-w{background:#b0bec5;border-color:#546e7a;}
.f02b-fig .f02b-bar.f02b-hot{background:#ffe082;border-color:#f9a825;font-weight:bold;}
.f02b-fig .f02b-note{font-size:12px;color:#222;margin:8px 0 0 0;line-height:1.7;}
</style>
<p class="f02b-title">图 B（§6.2）：两层网络 10 个 DRAM 张量的 Living Duration 甘特条——横轴是 tile 编号（A1=0，A2=1，B1=2，B2=3），条 = 张量占用缓冲的区间 [s_t, e_t)</p>
<p class="f02b-legend"><span class="f02b-sw" style="background:#b0bec5"></span>权重加载<span class="f02b-sw" style="background:#90caf9"></span>ifmap 加载 / ofmap 写回<span class="f02b-sw" style="background:#ffe082"></span>SoMa 第二阶段调整的张量；虚线 = tile 边界；表头括号内为该 tile 的计算时间（A 层 45 µs，B 层 30 µs）。字节与传输时间取自 §6.2 表（16 GB/s）。</p>
<div class="f02b-panels">
<div class="f02b-panel"><p class="f02b-h">传统双缓冲（π_c）</p>
<div class="f02b-head"><div class="f02b-name"></div><div class="f02b-meta"></div><div class="f02b-track"><div class="f02b-tick" style="left:0">A1（45 µs）</div><div class="f02b-tick" style="left:66px">A2（45 µs）</div><div class="f02b-tick" style="left:132px">B1（30 µs）</div><div class="f02b-tick" style="left:198px;border-right:none">B2（30 µs）</div><div class="f02b-inf">∞</div></div></div>
<div class="f02b-row"><div class="f02b-name">W_A</div><div class="f02b-meta">权重 160 KB · 10 µs · (0, 1)</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar f02b-w" style="left:0;width:66px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">I_A1</div><div class="f02b-meta">ifmap 144 KB · 9 µs · (0, 1)</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:0;width:66px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">I_A2</div><div class="f02b-meta">ifmap 144 KB · 9 µs · (0, 2)</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:0;width:132px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">O_A1</div><div class="f02b-meta">ofmap 96 KB · 6 µs · (0, 2)</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:0;width:132px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">W_B</div><div class="f02b-meta">权重 960 KB · 60 µs · (1, 4)</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar f02b-w" style="left:66px;width:198px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">I_B1</div><div class="f02b-meta">ifmap 96 KB · 6 µs · (1, 2)</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:66px;width:66px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">O_A2</div><div class="f02b-meta">ofmap 96 KB · 6 µs · (1, 3)</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:66px;width:132px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">I_B2</div><div class="f02b-meta">ifmap 96 KB · 6 µs · (2, 3)</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:132px;width:66px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">O_B1</div><div class="f02b-meta">ofmap 96 KB · 6 µs · (2, 4)</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:132px;width:132px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">O_B2</div><div class="f02b-meta">ofmap 96 KB · 6 µs · (3, ∞)</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:198px;width:78px">→ ∞</div></div></div>
</div>
<div class="f02b-panel"><p class="f02b-h">SoMa 调整后（π_s）</p>
<div class="f02b-head"><div class="f02b-name"></div><div class="f02b-meta"></div><div class="f02b-track"><div class="f02b-tick" style="left:0">A1（45 µs）</div><div class="f02b-tick" style="left:66px">A2（45 µs）</div><div class="f02b-tick" style="left:132px">B1（30 µs）</div><div class="f02b-tick" style="left:198px;border-right:none">B2（30 µs）</div><div class="f02b-inf">∞</div></div></div>
<div class="f02b-row"><div class="f02b-name">W_A</div><div class="f02b-meta">权重 160 KB · 10 µs · (0, 1) 同</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar f02b-w" style="left:0;width:66px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">I_A1</div><div class="f02b-meta">ifmap 144 KB · 9 µs · (0, 1) 同</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:0;width:66px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">I_A2</div><div class="f02b-meta">ifmap 144 KB · 9 µs · (0, 2) 同</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:0;width:132px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">O_A1</div><div class="f02b-meta">ofmap 96 KB · 6 µs · (0, 2) 同</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:0;width:132px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">W_B</div><div class="f02b-meta">权重 960 KB · 60 µs · <b>(0, 4)：Start 从 A2 提前到 A1</b></div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar f02b-hot" style="left:0;width:264px">可在 A1 期间开始加载</div></div></div>
<div class="f02b-row"><div class="f02b-name">I_B1</div><div class="f02b-meta">ifmap 96 KB · 6 µs · (1, 2) 同</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:66px;width:66px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">O_A2</div><div class="f02b-meta">ofmap 96 KB · 6 µs · (1, 3) 同</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:66px;width:132px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">I_B2</div><div class="f02b-meta">ifmap 96 KB · 6 µs · (2, 3) 同</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:132px;width:66px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">O_B1</div><div class="f02b-meta">ofmap 96 KB · 6 µs · (2, 4) 同</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:132px;width:132px"></div></div></div>
<div class="f02b-row"><div class="f02b-name">O_B2</div><div class="f02b-meta">ofmap 96 KB · 6 µs · (3, ∞) 同</div><div class="f02b-track"><div class="f02b-col" style="left:66px"></div><div class="f02b-col" style="left:132px"></div><div class="f02b-col" style="left:198px"></div><div class="f02b-bar" style="left:198px;width:78px">→ ∞</div></div></div>
</div>
</div>
<p class="f02b-note">看图要点：10 个 DRAM 张量里，SoMa 只改了 W_B 一行——Start 从 A2（tile 1）提前到 A1（tile 0），End 不变；其余 9 个张量的 Living Duration 与传统双缓冲完全相同。"可以开始"不等于"实际开始"：W_B 真正何时搬运还取决于它在 π 中排在前序张量 I_A2 之后。</p>
</div>

**注意"可以开始"不等于"实际开始"**【原文，§IV-A2】：实际开始时刻还取决于前序张量是否完成、依赖是否就绪。例如论文 Fig. 4 中 $I_{C2}$ 的 $Start$ 是 $C_1$，但前面的 $W_D$ 传输很长，实际到 $E_1$ 中段才开始；$W_B$ 的 $Start$ 是 $B$，前序张量虽早已完成，却仍要等到 $A_2$ 算完才能开始。

### 6.3 DRAM 时间轴的三个公式

**【原文，§V-D】** 对 DRAM 张量 $t$（按 $\pi$ 串行）：

$$
t^{start}_t=\max\Bigl(t^{end}_{prev(t)},\ \ T^{begin}_{tile(s_t)}\ \text{或}\ T^{end}_{prod(t)},\ \ t^{end}_{dep(t)}\Bigr),\qquad t^{end}_t=t^{start}_t+\frac{V_t}{BW}
$$

其中第一项是前序 DRAM 张量完成时刻，第二项对 ifmap/权重取 $s_t$ 对应 tile 的开始时刻、对 ofmap 取生产 tile 的结束时刻，第三项是依赖（如 $I_{B1}$ 依赖 $O_{A1}$）的完成时刻。

对计算 tile $k$：

$$
T^{begin}_k=\max\Bigl(T^{end}_{k-1},\ \max_{t\in req(k)}t^{end}_t,\ \ \max_{t:\,e_t\le k}t^{end}_t\Bigr)
$$

**七步说明**：(1) 解决"给定编码何时发生停顿"；(2) 出发点是串行资源（DRAM、计算阵列）的占用区间不重叠；(3) 每个张量取三个约束的最大值，依据是"必须同时满足"；(4) 第一项反映 DMA 通道独占，第二项反映 Living Duration 的语义，第三项反映数据依赖；(5) tile 的三个条件分别对应阵列独占、数据就绪、写回期限；(6) 总延迟 $D=\max_k T^{end}_k$ 与最后一个写回完成时刻的较大者；(7) 成立条件：单 DMA 通道、带宽恒定、计算与 DMA 可完全并行。

### 6.4 理想 DDR 模型与利用率上界

**【原文，Fig. 6 说明】** $Util(t)=\dfrac{Ops}{P\cdot t}$；第二阶段的理论上界

$$
Util^{*}=Util\Bigl(\min\Bigl\{\sum_{k}T^{c}_k,\ \sum_{t}T^{d}_t\Bigr\}\Bigr),
$$

即 DRAM 或计算之一连续无停顿。**【推导】** 任何调度满足 $D\ge\max(\sum_k T^c_k,\sum_t T^d_t)$；若再加首 tile 的加载与末 tile 的写回不可重叠，则 $D\ge \max(\sum_k T^c_k,\sum_t T^d_t)+\min(T^{d}_{first},T^{d}_{last})$ 这一项实际上常被忽略。把 §6.2 的数值代入：$\sum T^c=45+45+30+30=150$ µs，$\sum T^d=10+9+9+6+6+60+6+6+6+6=124$ µs，下界 150 µs。传统双缓冲 202 µs（$Util=74.3\%$），SoMa 调整后 175 µs（$85.7\%$），距下界还有 25 µs——这是首尾不可重叠的 DMA（$W_A+I_{A1}=19$ µs 与 $O_{B2}=6$ µs）与 0 µs 停顿之和，已经贴着下界。

### 6.5 空间大小与能耗

**【原文，§IV-B】** Cocco 只能改变计算顺序与 DRAM Cut，且 $\mathcal{F}\equiv\mathcal{D}$，其余四属性由启发式决定；DeFiNES 固定 LG，Tiling Number 或启发式或按间隔枚举，且未联合探索。SoMa 的六维空间严格包含二者。

**能耗**【原文，§V-D】：DRAM 张量能耗 $=$ 读写字节 × 单位能耗；tile 能耗由核内调度器评估；总能耗为各部分之和。单位能耗来自作者自研加速器 RTL 综合与仿真（§VI-A1）。由此可得一个重要推论：**DLSA 只改时序不改字节，所以第二阶段不会降低 DRAM 能耗**——§VI-B 中第一阶段与总体都报告 37.3%，正与此一致。【推导】

### 6.6 边界与特殊情况

- ofmap 的 $e_t$ 若设为生产 tile 本身，则写回与下一 tile 的计算不能重叠，等价于关闭延迟写回。
- 若某 tile 所需 ifmap 的 $s_t$ 晚于该 tile 的前一个 tile，则 tile 必然停等——这是 SA 算子必须避免的非法/劣质解。
- 对无权重的层（池化、逐元素），没有权重加载请求，但其 ofmap 若跨 LG 仍需写回（论文 Fig. 4 的 $C$ 层）。
- Decode 阶段：每个 tile 的计算极少，$\sum T^c\ll\sum T^d$，$Util^*$ 本身就极低，时序优化无用武之地（§10 详述）。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：六属性中前四个决定"有哪些 DRAM 张量"，后两个决定"它们何时搬"；时间轴由三个 max 约束唯一确定，利用率的理想上界只取决于 $\sum T^c$ 与 $\sum T^d$ 的较小者。</div>

## 7. 算法执行流程

### 7.1 整体流程

```mermaid
graph LR
  H["硬件配置"] --> B["Buffer Allocator<br/>外层迭代"]
  M["模型描述"] --> B
  B --> S1["阶段一 SA<br/>搜索 LFA<br/>DLSA = 传统双缓冲"]
  S1 --> S2["阶段二 SA<br/>LFA 固定<br/>搜索 DLSA"]
  S2 --> E["评估器<br/>Energy × Delay"]
  E -->|Cost_temp| B
  B -->|两轮无改进| O["方案 / 报告 / IR → 指令"]
```

**【原文，§V-A、§V-B】**

1. 第一轮：约束仅为"缓冲占用 ≤ 容量"，做完整两阶段搜索；记录第一阶段的最大缓冲占用 $Buffer_{max}$、最优编码与代价 $Cost_{best}$。
2. 之后每轮：第一阶段缓冲上限降低 $a\%\cdot Buffer_{max}$（$a=10$），超限解视为无效；记录 $Cost_{temp}$，若优于 $Cost_{best}$ 则更新。
3. 相邻两轮的最优代价都没有超过 $Cost_{best}$ 时停止。
4. 停止后直接输出编码与报告，或经 IR Generator 生成 IR，再由 Instruction Generator 生成指令。

**为什么两阶段而不是联合搜索**【原文，§V-A】：LFA 一变，DLSA 的好解可能失效；而两阶段有协同——第一阶段倾向减少 fmap 的 DRAM 访问，剩下的 DRAM 张量以权重为主，依赖少、调整自由；融合越多，计算时间越"纯"，第二阶段的削峰填谷空间越大。唯一风险是第一阶段占满缓冲，由缓冲分配器化解。

### 7.2 模块拆解与伪代码

**SA 公式**【原文，§V-C】：新解代价 $c‘$ 高于 $c$ 时以 $p=\exp\bigl((c-c’)/(c\,T_n)\bigr)$ 接受；$T_n=T_0\frac{1-n/N}{1+\alpha n/N}$；$N=\beta X$，第一阶段 $\beta=100$、$X=$ 层数，第二阶段 $\beta=1000$、$X=$ DRAM 张量数；可设终止时间，到达后再迭代 $Y$ 次只接受改进解。

**阶段一算子**【原文，§V-C1】：改变计算顺序；Tiling Number ×2 或 ÷2；增 / 删 FLC（删时新 FLG 的 Tiling Number 按原两段层数比例随机继承）；增 / 删 DRAM Cut（新增的必须在 $\mathcal{F}$ 中）。初始解：每层自成一个 LG 与 FLG、Tiling Number 取核阵列并行的最小粒度、DLSA 为传统双缓冲。

**阶段二算子**【原文，§V-C2】：改变 DRAM Tensor Order；改变 Living Duration（ifmap/权重改 $s_t$，ofmap 改 $e_t$）。被选中张量的概率与其字节数成正比。

```text
SoMa(hw, cfg, model):
  best ← ∞
  for round ← 1..∞:                        # Buffer Allocator
      limit ← (round==1) ? ∞ : Buf_max_stage1 − (round−1)·a%·Buf_max_stage1
      lfa ← SA_stage1(model, limit, dlsa = classical_double_buffer, β=100·|layers|)
      Buf_max_stage1 ← round==1 ? occupancy(lfa) : Buf_max_stage1
      enc ← SA_stage2(lfa fixed, operators = {reorder, shift_living_duration}, β=1000·|dram tensors|)
      c ← Energy(enc)^n · Delay(enc)^m   # 评估器：§6.3 时间轴 + 核内调度器
      if c < best: best ← c; best_enc ← enc; no_improve ← 0 else no_improve++
      if no_improve ≥ 2: break
  return IR(best_enc) → instructions
```

### 7.3 最小非平凡例子：手推一种调度方案的 DRAM 时序

**【推演】** 沿用 §6.2 的例子：$\mathcal{F}=\mathcal{D}=\{1\}$，$\tau=2$，带宽 16 GB/s（= 16 KB/µs），$A$ 的 tile 计算 45 µs、$B$ 的 tile 计算 30 µs，字节与传输时间见 §6.2 表。

**方案一：传统双缓冲**（$\pi_c$，$W_B$ 的 $s_t=A2$）。按 §6.3 逐事件推进，谁先可开始就先推进谁：

| 时间（µs） | 资源 | 事件 | 触发条件 |
|---|---|---|---|
| 0→10 | DRAM | $W_A$ | 队首 |
| 10→19 | DRAM | $I_{A1}$ | $W_A$ 完成 |
| 19→28 | DRAM | $I_{A2}$ | $s_t=A1$，A1 于 19 开始 |
| 19→64 | 计算 | $A1$ | $W_A,I_{A1}$ 就绪 |
| 64→70 | DRAM | $O_{A1}$ | A1 完成（$s_t=A1$） |
| 64→109 | 计算 | $A2$ | $I_{A2}$ 就绪 |
| 70→130 | DRAM | $W_B$ | $s_t=A2$ ✓、前序 $O_{A1}$ 完成 |
| 130→136 | DRAM | $I_{B1}$ | 依赖 $O_{A1}$ ✓、前序 $W_B$ 完成 |
| **109→136** | 计算 | **停等 27 µs** | $B1$ 需 $W_B$（130）与 $I_{B1}$（136） |
| 136→166 | 计算 | $B1$ | |
| 136→142 | DRAM | $O_{A2}$ | A2 完成 |
| 142→148 | DRAM | $I_{B2}$ | 依赖 $O_{A2}$ |
| 166→172 | DRAM | $O_{B1}$ | B1 完成 |
| 166→196 | 计算 | $B2$ | $I_{B2}$ 就绪 |
| 196→202 | DRAM | $O_{B2}$ | B2 完成 |

总时长 **202 µs**；计算忙 150 µs（74.3%），DRAM 忙 124 µs（61.4%）；A1 期间 DRAM 空闲 28→64（36 µs），B1 前停等 27 µs。

**方案二：SoMa 第二阶段的两个算子**。观察到 $W_B$ 依赖最少（只需 $s_t\le B1$），而 A1 期间有 36 µs 的 DRAM 空闲。执行：

1. **改变 DRAM Tensor Order**：把 $W_B$ 移到 $O_{A1}$ 之前 → $\pi_s=[W_A,I_{A1},I_{A2},W_B,O_{A1},I_{B1},O_{A2},I_{B2},O_{B1},O_{B2}]$；
2. **改变 Living Duration**：$W_B$ 的 $s_t$ 从 $A2$ 改为 $A1$。

重新推进：

| 时间（µs） | 资源 | 事件 | 说明 |
|---|---|---|---|
| 0→19 | DRAM | $W_A,I_{A1}$ | 同方案一 |
| 19→28 | DRAM | $I_{A2}$ | |
| 19→64 | 计算 | $A1$ | |
| **28→88** | DRAM | $W_B$ | $s_t=A1$ ✓，A1 空闲窗口被利用 |
| 64→109 | 计算 | $A2$ | |
| 88→94 | DRAM | $O_{A1}$ | A1 早已完成，但队列排在 $W_B$ 后 |
| 94→100 | DRAM | $I_{B1}$ | 依赖 $O_{A1}$ ✓ |
| **109→139** | 计算 | $B1$ **无停等** | $W_B$（88）、$I_{B1}$（100）均就绪 |
| 109→115 | DRAM | $O_{A2}$ | |
| 115→121 | DRAM | $I_{B2}$ | |
| 139→169 | 计算 | $B2$ | |
| 139→145 | DRAM | $O_{B1}$ | |
| 169→175 | DRAM | $O_{B2}$ | |

总时长 **175 µs**（1.154×），计算忙 85.7%，DRAM 忙 70.9%。与 §6.4 的下界 150 µs 相差 25 µs = 开头 19 µs 不可重叠加载 + 结尾 6 µs 写回，已无任何计算停顿。这与论文报告的第二阶段平均 1.16× 同一量级。【推演】

<div class="f02c-fig" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:10px 12px;margin:14px 0;color:#222;overflow-x:auto;">
<style>
.f02c-fig .f02c-title{font-size:15px;font-weight:bold;color:#222;margin:0 0 4px 0;}
.f02c-fig .f02c-legend{font-size:12px;color:#222;line-height:1.9;margin:0 0 8px 0;}
.f02c-fig .f02c-cards{display:grid;grid-template-columns:repeat(2,minmax(230px,1fr));gap:8px;}
.f02c-fig .f02c-card{border:1px solid #e0e0e0;border-left-width:5px;border-radius:6px;padding:8px;background:#fff;}
.f02c-fig .f02c-card.f02c-wide{grid-column:1/-1;}
.f02c-fig .f02c-card.f02c-base{border-left-color:#607d8b;}
.f02c-fig .f02c-card.f02c-look{border-left-color:#f9a825;background:#fffde7;}
.f02c-fig .f02c-card.f02c-op{border-left-color:#1565c0;background:#f3f8fd;}
.f02c-fig .f02c-card.f02c-res{border-left-color:#2e7d32;background:#f1f8f1;}
.f02c-fig .f02c-card.f02c-bad{border-left-color:#c62828;background:#fff3f3;}
.f02c-fig .f02c-step{font-size:13px;font-weight:bold;color:#222;}
.f02c-fig .f02c-desc{font-size:12px;color:#222;line-height:1.65;margin:4px 0;}
.f02c-fig .f02c-chip{display:inline-block;font-size:11px;background:#eceff1;border:1px solid #e0e0e0;border-radius:3px;padding:1px 6px;color:#222;margin:2px 4px 2px 0;}
.f02c-fig .f02c-chip.f02c-hot{background:#ffe082;border-color:#f9a825;font-weight:bold;}
.f02c-fig .f02c-chip.f02c-red{background:#ef9a9a;border-color:#c62828;}
.f02c-fig .f02c-chip.f02c-green{background:#c8e6c9;border-color:#2e7d32;}
.f02c-fig .f02c-tl{display:block;margin:4px auto 0 auto;}
.f02c-fig .f02c-note{font-size:12px;color:#222;margin:8px 0 0 0;line-height:1.7;}
</style>
<p class="f02c-title">图 C（§7.3）：DRAM 时序状态机——传统双缓冲 202 µs → 调整 Tensor Order + Living Duration 后 175 µs</p>
<p class="f02c-legend">横轴 0–240 µs（2 px = 1 µs），上轨 DRAM、下轨计算阵列；<span class="f02c-chip f02c-hot" style="margin-left:10px">黄</span>SoMa 调整的 W_B<span class="f02c-chip f02c-red">红</span>计算停等<span class="f02c-chip f02c-green">绿</span>计算 tile。时间轴里每个区间的起止与正文 §7.3 两张事件表逐行一致。</p>
<div class="f02c-cards">
<div class="f02c-card f02c-wide f02c-base"><div class="f02c-step">① 方案一：传统双缓冲（π_c，W_B 的 s_t = A2）—— 谁先可开始就先推进谁</div><div class="f02c-desc">W_A 0→10、I_A1 10→19、I_A2 19→28；A1 19→64 期间 DRAM 空闲 28→64（36 µs）。W_B 必须等 A2 开始（64）才能启动，70→130；I_B1 130→136。B1 需要 W_B（130）与 I_B1（136），于是 109→136 停等 27 µs。总 202 µs，计算忙 150 µs（74.3%），DRAM 忙 124 µs（61.4%）。</div>
<svg class="f02c-tl" viewBox="0 0 540 82" style="width:100%;max-width:540px;font-family:Helvetica,Arial,'PingFang SC','Microsoft YaHei',sans-serif;" xmlns="http://www.w3.org/2000/svg">
<text x="4" y="17" font-size="10" fill="#222">DRAM</text>
<text x="4" y="47" font-size="10" fill="#222">计算</text>
<rect x="50" y="4" width="480" height="18" fill="#eceff1" stroke="#cfd8dc"/>
<rect x="50" y="34" width="480" height="18" fill="#eceff1" stroke="#cfd8dc"/>
<rect x="50" y="5" width="20" height="16" fill="#b0bec5" stroke="#546e7a"/><text x="60" y="16" font-size="7" fill="#222" text-anchor="middle">W_A</text>
<rect x="70" y="5" width="18" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="88" y="5" width="18" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="178" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="190" y="5" width="120" height="16" fill="#b0bec5" stroke="#546e7a"/><text x="250" y="16" font-size="9" fill="#222" text-anchor="middle">W_B 70→130</text>
<rect x="310" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="322" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="334" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="382" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="442" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="88" y="35" width="90" height="16" fill="#c8e6c9" stroke="#2e7d32"/><text x="133" y="46" font-size="9" fill="#222" text-anchor="middle">A1</text>
<rect x="178" y="35" width="90" height="16" fill="#c8e6c9" stroke="#2e7d32"/><text x="223" y="46" font-size="9" fill="#222" text-anchor="middle">A2</text>
<rect x="268" y="35" width="54" height="16" fill="#ef9a9a" stroke="#c62828"/><text x="295" y="46" font-size="9" fill="#222" text-anchor="middle">停等 27</text>
<rect x="322" y="35" width="60" height="16" fill="#c8e6c9" stroke="#2e7d32"/><text x="352" y="46" font-size="9" fill="#222" text-anchor="middle">B1</text>
<rect x="382" y="35" width="60" height="16" fill="#c8e6c9" stroke="#2e7d32"/><text x="412" y="46" font-size="9" fill="#222" text-anchor="middle">B2</text>
<rect x="106" y="5" width="72" height="16" fill="none" stroke="#f9a825" stroke-width="1.5" stroke-dasharray="3,2"/>
<text x="142" y="31" font-size="9" fill="#222" text-anchor="middle">空闲 36 µs</text>
<line x1="350" y1="2" x2="350" y2="58" stroke="#2e7d32" stroke-dasharray="3,3"/>
<text x="346" y="68" font-size="9" fill="#2e7d32" text-anchor="end">下界 150</text>
<line x1="454" y1="2" x2="454" y2="58" stroke="#c62828" stroke-width="1.5"/>
<text x="458" y="68" font-size="9" fill="#c62828">总 202 µs</text>
<line x1="50" y1="54" x2="50" y2="58" stroke="#222"/><line x1="150" y1="54" x2="150" y2="58" stroke="#222"/><line x1="250" y1="54" x2="250" y2="58" stroke="#222"/><line x1="350" y1="54" x2="350" y2="58" stroke="#222"/><line x1="450" y1="54" x2="450" y2="58" stroke="#222"/>
<text x="50" y="79" font-size="9" fill="#222" text-anchor="middle">0</text><text x="150" y="79" font-size="9" fill="#222" text-anchor="middle">50</text><text x="250" y="79" font-size="9" fill="#222" text-anchor="middle">100</text><text x="450" y="79" font-size="9" fill="#222" text-anchor="middle">200 µs</text>
</svg></div>
<div class="f02c-card f02c-look"><div class="f02c-step">② 观察：哪里有窗口、哪个张量依赖最少</div><div class="f02c-desc">A1 计算期间 DRAM 空闲 <span class="f02c-chip f02c-hot">36 µs</span>；W_B 是依赖最少的大张量——只需 <span class="f02c-chip">s_t ≤ B1</span> 即可开始，但传输需要 <span class="f02c-chip f02c-hot">60 µs</span>。把它挪进 A1 的空闲窗口，就能削峰填谷而不增加带宽。</div></div>
<div class="f02c-card f02c-op"><div class="f02c-step">③ 算子 1：改 DRAM Tensor Order</div><div class="f02c-desc">把 W_B 移到 O_A1 之前——这决定 W_B <b>实际排在哪个前序张量之后</b>。<br/><span class="f02c-chip">π_c：W_A, I_A1, I_A2, O_A1, W_B, I_B1, …</span><br/><span class="f02c-chip f02c-hot">π_s：W_A, I_A1, I_A2, W_B, O_A1, I_B1, O_A2, I_B2, O_B1, O_B2</span></div></div>
<div class="f02c-card f02c-op"><div class="f02c-step">④ 算子 2：改 Living Duration</div><div class="f02c-desc">W_B 的 <span class="f02c-chip f02c-hot">(s_t, e_t)：(1, 4) → (0, 4)</span>，Start 由 A2 提前到 A1——这决定它<b>最早可以何时搬</b>。按三个 max 约束，最早可开始 = max(前序 I_A2 完成 28，A1 开始 19) = <span class="f02c-chip f02c-hot">28 µs</span>。</div></div>
<div class="f02c-card f02c-wide f02c-res"><div class="f02c-step">⑤ 重新推进 → 175 µs（1.154×）</div><div class="f02c-desc">W_B 28→88 填满 A1 窗口；O_A1 88→94、I_B1 94→100；B1 在 109 开始时 W_B（88）与 I_B1（100）均已就绪 → 无停等。总 175 µs，计算忙 85.7%，DRAM 忙 70.9%；距下界 150 µs 还差 25 µs = 开头 19 µs 不可重叠加载 + 结尾 6 µs 写回。</div>
<svg class="f02c-tl" viewBox="0 0 540 82" style="width:100%;max-width:540px;font-family:Helvetica,Arial,'PingFang SC','Microsoft YaHei',sans-serif;" xmlns="http://www.w3.org/2000/svg">
<text x="4" y="17" font-size="10" fill="#222">DRAM</text>
<text x="4" y="47" font-size="10" fill="#222">计算</text>
<rect x="50" y="4" width="480" height="18" fill="#eceff1" stroke="#cfd8dc"/>
<rect x="50" y="34" width="480" height="18" fill="#eceff1" stroke="#cfd8dc"/>
<rect x="50" y="5" width="20" height="16" fill="#b0bec5" stroke="#546e7a"/><text x="60" y="16" font-size="7" fill="#222" text-anchor="middle">W_A</text>
<rect x="70" y="5" width="18" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="88" y="5" width="18" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="106" y="5" width="120" height="16" fill="#ffe082" stroke="#f9a825" stroke-width="1.5"/><text x="166" y="16" font-size="9" fill="#222" text-anchor="middle">W_B 28→88</text>
<rect x="226" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="238" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="268" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="280" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="328" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="388" y="5" width="12" height="16" fill="#90caf9" stroke="#1565c0"/>
<rect x="88" y="35" width="90" height="16" fill="#c8e6c9" stroke="#2e7d32"/><text x="133" y="46" font-size="9" fill="#222" text-anchor="middle">A1</text>
<rect x="178" y="35" width="90" height="16" fill="#c8e6c9" stroke="#2e7d32"/><text x="223" y="46" font-size="9" fill="#222" text-anchor="middle">A2</text>
<rect x="268" y="35" width="60" height="16" fill="#c8e6c9" stroke="#2e7d32"/><text x="298" y="46" font-size="8" fill="#222" text-anchor="middle">B1 无停等</text>
<rect x="328" y="35" width="60" height="16" fill="#c8e6c9" stroke="#2e7d32"/><text x="358" y="46" font-size="9" fill="#222" text-anchor="middle">B2</text>
<text x="228" y="31" font-size="9" fill="#222" text-anchor="middle">W_B 填满 A1 期间的 DRAM 空闲窗口</text>
<line x1="350" y1="2" x2="350" y2="58" stroke="#2e7d32" stroke-dasharray="3,3"/>
<text x="346" y="68" font-size="9" fill="#2e7d32" text-anchor="end">下界 150</text>
<line x1="400" y1="2" x2="400" y2="58" stroke="#c62828" stroke-width="1.5"/>
<text x="404" y="68" font-size="9" fill="#c62828">总 175 µs</text>
<line x1="50" y1="54" x2="50" y2="58" stroke="#222"/><line x1="150" y1="54" x2="150" y2="58" stroke="#222"/><line x1="250" y1="54" x2="250" y2="58" stroke="#222"/><line x1="350" y1="54" x2="350" y2="58" stroke="#222"/><line x1="450" y1="54" x2="450" y2="58" stroke="#222"/>
<text x="50" y="79" font-size="9" fill="#222" text-anchor="middle">0</text><text x="150" y="79" font-size="9" fill="#222" text-anchor="middle">50</text><text x="250" y="79" font-size="9" fill="#222" text-anchor="middle">100</text><text x="450" y="79" font-size="9" fill="#222" text-anchor="middle">200 µs</text>
</svg></div>
<div class="f02c-card f02c-bad"><div class="f02c-step">⑥ 被淘汰的候选</div><div class="f02c-desc"><span class="f02c-chip f02c-red">W_B 提到最前（s_t = 0，排在 W_A 之前）</span> → A1 推迟 60 µs 开始 → 总 <b>235 µs</b>，劣于方案一。<br/><span class="f02c-chip f02c-red">只改 Living Duration、不改顺序</span>（W_B 仍在 O_A1 之后）→ DRAM 队列串行，无任何变化，仍 <b>202 µs</b>。<br/>两个 DLSA 算子必须配合：Living Duration 决定"可以何时搬"，Tensor Order 决定"实际排在谁后面"。</div></div>
</div>
<p class="f02c-note">看图要点：对比 ① 与 ⑤ 的两条时间轴——计算轨上的红色停等消失了，DRAM 轨上 W_B 从 A2 期间整体左移到 A1 的空闲窗口；两条轴的 DRAM 字节数完全相同（1984 KB），SoMa 第二阶段改的只是时间。</p>
</div>

**方案三：第一阶段改变 LFA 的对照**。若把 DRAM Cut 去掉（$\mathcal{F}=\mathcal{D}=\{\}$，A、B 融合，$\tau=2$）：tile 顺序变为 $A1,B1,A2,B2$，$W_B$ 必须在 B1 前就绪，而 B1 紧随 A1 之后，A1 只有 45 µs，装不下 60 µs 的 $W_B$ → B1 停等 15 µs，总时长 190 µs【推演，手算】；$\tau=1$ 时同样 190 µs。但它**少搬 384 KB**（无 $O_A$ 写回与 $I_B$ 回读）：融合方案 1600 KB，DRAM Cut 方案 1984 KB。

**三方案的 Pareto 分析**：

| 方案 | 延迟（µs） | DRAM 字节（KB） | 计算利用率 |
|---|---|---|---|
| 一：DRAM Cut + 双缓冲 | 202 | 1984 | 74.3% |
| 二：DRAM Cut + SoMa DLSA | **175** | 1984 | 85.7% |
| 三：融合（LFA 改变） | 190 | **1600** | 78.9% |

延迟最优是方案二，字节最优是方案三。以 $E\times D$ 为目标、假设 DRAM 能耗与字节成正比而计算能耗相同，则方案三的 $(1600\times190)=304{,}000$ 优于方案二的 $(1984\times175)=347{,}200$——SA 会倾向方案三；若目标是纯延迟，则选方案二。这正是 §12 要讨论的"分别求延迟最优与搬运量最优、维护 Pareto 前沿"。

**被淘汰的候选**：把 $W_B$ 提到最前（$s_t=0$，排在 $W_A$ 之前）会让 A1 推迟 60 µs 开始，总时长 235 µs，劣于方案一；只改 Living Duration 不改顺序（$W_B$ 仍在 $O_{A1}$ 之后）则因队列串行而无任何变化（本文用脚本验证过，仍为 202 µs）。这说明**两个 DLSA 算子必须配合**：Living Duration 决定"可以何时搬"，Tensor Order 决定"实际排在谁后面"。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：手推时间轴的方法是"对每个 DRAM 张量与每个 tile 取三个约束的最大值，谁先可开始就先推进"；本例中 SoMa 的收益完全来自把大权重的预取挪进前一层计算的 DRAM 空闲窗口。</div>

## 8. 深入工程实现

**说明**：本文未阅读 SoMa 开源代码；下表"论文已说明"列来自 §V 与 Appendix A，"建议实现"列为【推演】。

| 维度 | 论文已说明【原文】 | 建议实现 / 阅读路线【推演】 |
|---|---|---|
| 数据布局 | 未涉及张量在 GBUF 内的物理布局；抽象指令层面只关心张量块 | 端侧需补 ND/NZ 布局与 tile 在 GBUF 中的对齐、是否可拼接 |
| 循环结构 | tile 顺序由 $\mathcal{L},\mathcal{F},\tau$ 决定；FLG 内按 tile 粒度交替 | 编译器中生成 tile 序列的嵌套循环，FLG 边界插入聚合点 |
| 内存层次 | DRAM – GBUF – L0 三级；评估器分别评估 GBUF↔L0 与计算 | 端侧 L0 行缓冲与 GBUF 的关系对应本文的 L0 与 GBUF |
| 数据搬运 | load/store 为 DRAM↔GBUF；按 $\pi$ 串行；Living Duration 决定起止 | DMA 描述符按张量生成，带 earliest / deadline 两个时间戳，由 DMA 调度器按序下发 |
| 数据复用 | 跨 FLG 的 fmap 片上聚合；跨 LG 的经 DRAM | 为片上聚合区设计引用计数 |
| 调度 | Buffer Allocator + 两阶段 SA；SA 公式与算子见 §7.2 | 直接按 §7.2 伪代码实现，先跑通两层例子 |
| 并行 | 核内由 Core Array Scheduler 切子 tile（采用经典调度器 [32,42]） | 多核多播读 GBUF 的建模需自行补充 |
| 编译实现 | C++17、Makefile；`./build.sh` 生成 `./build/soma`；`run.sh --eta` 读 `args.txt`（算力、带宽、目录、随机种子）；`get_results.sh` 产出 `overall.csv`、`stats.log`、`dse.csv`、热力图；IR Generator → Instruction Generator | 从 `args.txt` 入手：同一配置下 Cocco 与 SoMa 使用相同种子 |
| 正确性 | `compare.sh` 用 diff 对比 `overall.csv`、`stats.log`、`dse.csv` 与期望结果 | 自建用例：§7.3 的 202/175 µs 作为回归 |

**复现要点**【原文，Appendix A】：432 组实验（Fig. 6 96 组、Fig. 7 332 组）在 192 核 Xeon Platinum 8260 上约 2 天，95% 在 3.5 小时内完成，batch=64 的需满 2 天；推荐 `nohup`/`screen`。作者因 IP 限制未能开放完整编译器，但开放了调度引擎与编译流示例目录 `Compiler-IR`。

**教学级参考实现（时间轴评估器，【推演】）**：

```python
def timeline(order, start, dur, tiles, comp, req, prod, dep, bw):
    """order: DRAM Tensor Order; start: {tensor: tile idx}; prod: {ofmap: tile idx};
       dep: {ifmap: ofmap it reads back}; returns total time and event list."""
    INF = float('inf'); ts = [INF]*len(tiles); te = [INF]*len(tiles); done = {}
    ev = []; df = 0; p = 0; i = 0; cf = 0
    while i < len(tiles) or p < len(order):
        d_ear = df if p < len(order) else INF
        if p < len(order):
            t = order[p]
            if t in start: d_ear = max(d_ear, ts[start[t]])
            if t in prod:  d_ear = max(d_ear, te[prod[t]])
            if t in dep:   d_ear = max(d_ear, done.get(dep[t], INF))
        c_ear = cf if i < len(tiles) else INF
        if i < len(tiles):
            for r in req[tiles[i]]: c_ear = max(c_ear, done.get(r, INF))
        if d_ear <= c_ear:
            ev.append((d_ear, d_ear + dur[t]/bw, 'DMA', t)); done[t] = d_ear + dur[t]/bw; df = done[t]; p += 1
        else:
            ev.append((c_ear, c_ear + comp[tiles[i]], 'CMP', tiles[i])); ts[i] = c_ear; te[i] = c_ear + comp[tiles[i]]; cf = te[i]; i += 1
    return max(e for _, e, _, _ in ev), sorted(ev)
```

## 9. 性能模型与收益来源

### 9.1 理想模型

$$
T_{\text{compute}}=\sum_k T^c_k=\frac{Ops}{P_{\text{eff}}},\qquad
T_{\text{memory}}=\sum_t T^d_t=\frac{\sum_t V_t}{BW_{\text{eff}}},\qquad
D\ge\max\bigl(T_{\text{compute}},\,T_{\text{memory}}\bigr)
$$

论文的第二阶段理论上界正是 $Util(\min\{\cdot\})$，即把上式取等。真实执行还需加首 tile 加载、末 tile 写回、依赖等待、DMA 启动与同步——§6.4 的例子说明这些加起来可能是可观的（150 → 175 µs）。

### 9.2 收益的分解：2.11× 从哪里来

**【原文，§VI-B、§VI-B1】**

| 阶段 | 性能 | 能耗 | 来源 |
|---|---|---|---|
| 第一阶段（LFA） | 1.82× | −37.3%（Core Array −34.8%，DRAM −44.3%） | 每网络 tile 数 7962 → 751（tile 更大、核内复用更多）；LG 数 13.0 → 2.5（融合更多层、DRAM 访问更少）；FLG 数平均 3.9（用 FLC 释放权重而不过 DRAM） |
| 第二阶段（DLSA） | 再 1.16× | ≈0（字节不变） | 利用 DRAM 空闲窗口预取、延迟写回，消除计算停顿 |
| 合计 | 2.11×（$=1.82\times1.16$） | −37.3% | 距理论上界 3.1% |

**口径核对**【推导】：六个负载的加速比 $2.15,2.18,2.01,2.61,2.55,1.14$ 的算术平均为 $12.64/6=2.107$；能耗降幅 $39.5,41.0,46.0,47.1,47.0,3.1$ 的平均为 $223.7/6=37.28\%$。二者与论文报告的 2.11× / 37.3% 一致，说明"平均"是六个负载上的算术平均（Fig. 6 含多个 batch size，是否再对 batch 取平均论文未明确说明）。$1.82\times1.16=2.111$ 亦吻合。

### 9.3 边缘平台的带宽 / 算力比核对（【推演】）

边缘配置 16 TOPS、16 GB/s、8 MB【原文，§VI-A1】。以 ResNet-50（约 25.5 M 参数、约 3.86 G MACs，公开数据）在 batch=1 下估算：权重 25.5 MB（INT8）需 1.59 ms；计算 7.7 GOPs 需 0.48 ms。$T_{\text{memory}}/T_{\text{compute}}\approx3.3$，**batch=1 的边缘 ResNet-50 是彻底的带宽受限**——这与 Insight 1（小 batch 下 DRAM 带宽比起缓冲大小更具决定性）一致，也解释了为什么 SoMa 在此情形下仍无法让利用率超过权重加载的约束。batch=16 时计算约 7.7 ms，权重仍只加载一次（若缓冲允许），转为计算受限，缓冲大小的作用才显现。【假设：ResNet-50 的参数量与 MACs 为公开近似值，未在论文中核对】

### 9.4 收益来源归类

- **减少搬运**：第一阶段更多融合（LG 13.0 → 2.5）减少 fmap 往返；FLG 让权重早释放从而腾出缓冲。
- **减少计算**：tile 更大 → halo 重算更少（Cocco 的细粒度 tile 累积回溯 halo 开销，§VI-B1）。
- **提高并行度 / 重叠**：第二阶段让 DMA 与计算的重叠接近理论上界。
- **不增加带宽**：所有收益都在既定带宽下取得。

### 9.5 能耗口径的分解

**【推演】** 设 DRAM 每字节能耗 $e_d$、计算每 MAC 能耗 $e_c$，总能耗近似 $E=e_d\cdot Q_{\text{off}}+e_c\cdot Ops$（忽略 GBUF / L0 访问）。第二阶段只改时序，$Q_{\text{off}}$ 与 $Ops$ 都不变，故 $\Delta E_{\text{stage2}}=0$；第一阶段把 LG 数从 13.0 降到 2.5，主要减少 fmap 往返（DRAM 能耗 −44.3%），同时 tile 变大减少了核内重复读取与 halo 重算（Core Array 能耗 −34.8%），合成 −37.3%（§VI-B1）。若目标硬件的 $e_d/e_c$ 比论文平台更高（端侧 DDR 相对片上计算更贵），第一阶段的能耗收益会更显著，而第二阶段对能耗仍然没有贡献——这与论文两处报告的 37.3% 完全一致。

<div class="f02d-fig" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;margin:14px 0;color:#222;overflow-x:auto;">
<svg class="f02d" viewBox="0 0 680 448" style="width:100%;max-width:680px;font-family:Helvetica,Arial,'PingFang SC','Microsoft YaHei',sans-serif;" xmlns="http://www.w3.org/2000/svg">
<text x="12" y="20" font-size="14" font-weight="bold" fill="#222">图 D（§9.2）：两阶段收益分解——性能 1.82× → 2.11×，能耗 −37.3%（六个负载的算术平均）</text>
<text x="12" y="46" font-size="12" font-weight="bold" fill="#222">性能（相对基线，×）—— 第二阶段在第一阶段之上再乘 1.16×（1.82 × 1.16 = 2.11）</text>
<text x="12" y="66" font-size="12" fill="#222">基线（传统双缓冲）</text>
<rect x="150" y="52" width="190" height="20" fill="#eceff1" stroke="#607d8b"/>
<text x="346" y="66" font-size="12" fill="#222">1.00×</text>
<text x="12" y="92" font-size="12" fill="#222">第一阶段（LFA：融合与 tile 划分）</text>
<rect x="150" y="78" width="345" height="20" fill="#e3f2fd" stroke="#1565c0"/>
<text x="501" y="92" font-size="12" fill="#222">1.82×</text>
<text x="12" y="118" font-size="12" fill="#222">第一 + 第二阶段（DLSA：时序）</text>
<rect x="150" y="104" width="400" height="20" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="556" y="118" font-size="12" fill="#222">2.11×</text>
<text x="12" y="152" font-size="12" font-weight="bold" fill="#222">能耗变化（相对基线，负值为节省）—— 第二阶段只改时序、不改字节，能耗 ≈ 0</text>
<text x="12" y="172" font-size="12" fill="#222">Core Array（tile 更大、halo 重算更少）</text>
<rect x="150" y="158" width="314" height="20" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="470" y="172" font-size="12" fill="#222">−34.8%</text>
<text x="12" y="198" font-size="12" fill="#222">DRAM（LG 数 13.0 → 2.5，fmap 往返更少）</text>
<rect x="150" y="184" width="400" height="20" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="556" y="198" font-size="12" fill="#222">−44.3%</text>
<text x="12" y="224" font-size="12" fill="#222">合计（第一阶段 = 总体）</text>
<rect x="150" y="210" width="337" height="20" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="493" y="224" font-size="12" fill="#222">−37.3%</text>
<text x="12" y="250" font-size="12" fill="#222">第二阶段（DLSA）</text>
<rect x="150" y="236" width="3" height="20" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="159" y="250" font-size="12" fill="#222">≈0</text>
<text x="12" y="282" font-size="12" font-weight="bold" fill="#222">各负载加速比（×，按正文 §9.2 口径核对的顺序；算术平均 12.64 / 6 = 2.107）</text>
<text x="12" y="301" font-size="11" fill="#222">负载 1</text>
<rect x="150" y="290" width="329" height="14" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="485" y="301" font-size="11" fill="#222">2.15</text>
<text x="12" y="321" font-size="11" fill="#222">负载 2</text>
<rect x="150" y="310" width="334" height="14" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="490" y="321" font-size="11" fill="#222">2.18</text>
<text x="12" y="341" font-size="11" fill="#222">负载 3</text>
<rect x="150" y="330" width="308" height="14" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="464" y="341" font-size="11" fill="#222">2.01</text>
<text x="12" y="361" font-size="11" fill="#222">负载 4</text>
<rect x="150" y="350" width="400" height="14" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="556" y="361" font-size="11" fill="#222">2.61</text>
<text x="12" y="381" font-size="11" fill="#222">负载 5</text>
<rect x="150" y="370" width="391" height="14" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="547" y="381" font-size="11" fill="#222">2.55</text>
<text x="12" y="401" font-size="11" fill="#222">负载 6</text>
<rect x="150" y="390" width="175" height="14" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="331" y="401" font-size="11" fill="#222">1.14</text>
<text x="12" y="424" font-size="12" fill="#222">对照 §7.3 手推例子：传统双缓冲 202 µs → SoMa 175 µs（1.154×），与第二阶段平均 1.16× 同一量级；距离理论上界 3.1%。</text>
<text x="12" y="440" font-size="11" fill="#222">看图要点：能耗节省全部来自第一阶段（更少 DRAM 字节）；第二阶段的贡献只体现在延迟——把 DMA 与计算的重叠推近理论上界。</text>
</svg>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 总体对比（Fig. 6，§VI-B） | 边缘 16 TOPS / 8 MB / 16 GB/s；云端 128 TOPS / 32 MB / 128 GB/s；TSMC 12 nm、1 GHz；batch 1–64；目标 $E^1D^1$ | Cocco（同种子） | 两阶段合计 2.11×、−37.3%；第二阶段距理论上界 3.1% | 两阶段框架有效 | 仅一个 baseline；平均口径见 §9.2 |
| 分网络（§VI-B） | 同上 | Cocco | 2.15× / 2.18× / 2.01× / 2.61× / 2.55× / 1.14×；能耗 −39.5% / −41.0% / −46.0% / −47.1% / −47.0% / −3.1% | 对 CNN 与 Prefill 一致有效；Decode 几乎无效 | Decode 的 1.14× 中能耗仅 −3.1% |
| 第一阶段分析（§VI-B1） | 同上 | Cocco | tile 数 7962 → 751；LG 13.0 → 2.5；FLG 3.9；Core Array 能耗 −34.8%、DRAM 能耗 −44.3% | LFA 联合搜索是主要收益来源 | 未单独报告 Tiling Number 与 FLC 各自的贡献 |
| 第二阶段分析（§VI-B2、§VII-B2） | 边缘默认配置；ResNet-50 与 GPT-2-XL-Prefill 一个 block 的执行图（Fig. 8） | Cocco 与第一阶段 | ResNet-50：第一阶段 1.57×、−36.1%，第二阶段再 1.25×，合计 1.96× | 预取 / 延迟写回消除停顿 | 执行图为仿真结果 |
| LLM 现象（§VI-B） | GPT-2-Small（512 token，边缘）/ GPT-2-XL（1024，云端） | — | Decode 利用率：Small 0.66% / 2.03% / 4.26% / 5.84%，XL 0.60% / 1.90% / 4.13% / 5.83%（batch 1/4/16/64） | Decode 几乎无优化空间；利用率随 batch 增长递减（KV cache 变得与权重相当） | 未给出 KV cache 的具体字节 |
| DSE（Fig. 7，§VII-A） | 16 TOPS；扫描缓冲大小 × 带宽 × 网络 × batch | Cocco | Insight 1：小 batch 带宽主导，大 batch 缓冲作用上升；Insight 2：大缓冲 + 高带宽浪费，存在红色包络线 | 缓冲可部分补偿带宽 | 仿真而非实测硅片 |

**公平性与口径分析**：

1. **Baseline 选择**：只与 Cocco 比较；DeFiNES 仅在空间大小上定性比较（§IV-B），没有数值对比。【推导】
2. **同种子**：Appendix A 说明每种配置下 Cocco 与 SoMa 使用相同随机种子，减少了搜索随机性带来的不公平。
3. **Tiling 启发式的差异**：Cocco 按核阵列 KC 并行度启发式设定 Tiling Number（ResNet-50 前段 8、后段 16），SoMa 可降至 1（§VII-B1）。第一阶段的 1.82× 中有相当部分来自"tile 更大"，这与 halo 重算的减少和核内复用的增加都有关，论文未拆分二者。【推导】
4. **能耗口径**：单位能耗来自作者自研加速器的 RTL 综合（§VI-A1），与边缘 / 云端参考平台（Snapdragon、Orin、TPUv4i）的算力并不严格对应；能耗结论的可移植性需在目标硬件上重新标定。【推导】
5. **Decode 的低收益**：1.14× 与 −3.1% 说明该方法对自回归解码基本无效，论文给出了明确的物理解释（计算密度极低）。
6. **实测 vs 仿真**：全部数据来自评估器仿真，没有板级实测；但编译流已在商业加速器上落地（§V-E），说明编码到指令的路径是真实可执行的。

## 11. 局限性与反例

### 11.1 论文自身的边界

- **切分维度启发式**：batch → 高 → 宽，不切通道（§IV-A1）。对 batch=1 的 AIISP 类工作负载，只能切高宽，halo 代价无法避免。
- **SA 无最优保证**：温度与迭代次数（$\beta=100/1000$）是经验值；缓冲分配器"两轮无改进即停"可能过早停止（§V-B）。
- **单 DMA 通道串行假设**：DRAM Tensor Order 的语义要求传输按序进行（§V-D 条件 1）。
- **Decode 无效**（§VI-B）。
- **tile 尺寸算法沿用 Cocco / DeFiNES**（§IV-A1），本文未改进 halo 计算。
- **tile 内部的重叠未报告**：评估器把 load/store/compute 抽象为同步的指令组（§II），GBUF↔L0 搬运与计算在 tile 内部的重叠程度由核内调度器决定，论文只给出 tile 级的总时间。

### 11.2 值得验证的反例与边界场景

**反例 1：多 DMA 通道。** 【推演】若 NPU 有两个独立 DMA 通道（读写分离或双通道），§6.3 的"前序张量完成"约束变成"同通道前序完成"，§7.3 中方案一与方案二的差距会缩小（$W_B$ 与 $O_{A1}$ 可并行），SoMa 相对双缓冲的第二阶段收益也会缩小。验证方法：在评估器中加通道维度，对 Fig. 8 的 ResNet-50 执行图重算，观察 1.25× 降到多少。

**反例 2：逐元素层密集的 AIISP。** 【推演】AIISP 管线含大量无权重的小算子（逐元素、池化），每个 tile 的 $T^c$ 很小、DRAM 张量很少；此时 LFA 的主要作用是把它们全部融合以避免 fmap 往返，DLSA 的空间（DRAM 张量数）很小。预期第二阶段收益接近 Decode 的情形。验证方法：取一段 5 层 AIISP 子图，统计 DRAM 张量数与 $\sum T^d/\sum T^c$，若比值 <0.3 则第二阶段理论上界与第一阶段结果之差应很小。

**反例 3：缓冲极小时 FLC 的代价。** 【推演】FLG 之间要求前段 ofmap 在片上聚合（§IV-A1）。若缓冲只够放一个 tile，任何 FLC 都不可行，SoMa 退化为"只改 DRAM Cut 与 Tiling Number"；论文 §VII-B1 指出 ResNet-50 第一个 FLG 的 Tiling Number 为 2 时缓冲不足，说明该约束在 8 MB 下已经生效，更小的端侧 SRAM 会更频繁触发。验证方法：把缓冲设为 1 MB 跑 Fig. 7 的 ResNet-50 列，观察 SA 搜索到的 FLC 集合是否退化为 $\mathcal{F}=\mathcal{D}$。

**反例 4：动态 shape。** 【推演】Living Duration 以 tile 编号表达，分辨率或 batch 变化会改变 tile 总数与字节数，编译期搜出的编码在运行时可能不再是好解；论文的模型描述是静态的。验证方法：对同一网络两种分辨率分别搜索，比较编码是否一致。

## 12. 面向端侧 AI 编译器的工程迁移

### 12.1 是否适合迁移

【推演】非常适合，而且 SoMa 的硬件模板（DRAM – GBUF – 多核 L0）与端侧 NPU 的典型结构（DDR – 片上 SRAM – 核内 L0）同构；论文的边缘配置（16 TOPS、8 MB、16 GB/s）本身就参照了手机 SoC。迁移的核心是把 Living Duration 变成编译器 IR 中 DMA 描述符的时间约束，并把 Buffer Allocator 的"缓冲分配"做成编译期的存储规划决策。需要注意的差异：端侧 DDR 带宽更低（§9.3 显示 batch=1 时权重加载主导），DLSA 的收益在小 batch 下可能被首 tile 的权重加载抵消（Insight 1）。

### 12.2 迁移表

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| FLC 释放权重、聚合 fmap（§IV-A1） | 小 SRAM 下想融合更多层 | 用 FLG 边界在不访问 DDR 的前提下切换粒度与释放权重 | 端侧 L1 只有几百 KB 到几 MB | 把 FLG 边界与权重缓冲释放绑定；聚合区用引用计数 | 融合层数、L1 峰值 |
| Tiling Number 作为搜索变量（§VII-B1） | 行级 Tile 高度选择 | tile 越大核内复用越多、halo 越少，但受缓冲约束 | 端侧 PE 阵列小，最小并行粒度更小 | 把 $T$（行数）纳入 cost model，与 LoopTree 式 halo 公式联动 | 延迟、halo 重算 MAC |
| DRAM Tensor Order + Living Duration（§IV-A2） | DMA 双缓冲只能"上一 tile 预取" | 每个 DMA 描述符带 earliest / deadline，由调度器排序 | 端侧 DMA 通道数少、启动开销占比大 | 在 DMA 调度器中实现 §6.3 的三约束；描述符增加两个时间戳字段 | 计算停顿周期、DDR 带宽利用率 |
| Buffer Allocator（§V-B） | 融合（驻留 fmap）与预取（提前占缓冲）争 SRAM | 按比例把缓冲在两类用途间分配，迭代到无改进 | 端侧 SRAM 远小于 8 MB，分配更敏感 | 以行缓冲 / 权重缓冲 / 预取缓冲三个池子为分配单位 | 各池峰值、总延迟 |
| 两阶段 SA（§V-C） | 编译期搜索时间受限 | 先定融合边界再定搬运时序；权重优先调整 | 端侧编译时间预算紧 | 缩减 $\beta$、用启发式初解、或换 Beam Search | 编译时间、解质量 |
| 评估器（§V-D） | 快速评估整网调度 | 时间轴由三个 max 约束决定 | 需加 DMA 启动、同步、对齐开销 | 用实测单 tile 延迟与 DDR 带宽校准 | 预测误差 |

### 12.3 融合与调度专项分析

**从直线网络到多分支 DAG。** 【推演】论文的计算顺序是层的一个线性序列（§IV-A1），残差分支、Inception 分支被排成一个合法序列后，分支的 tile 必须在汇合点对齐。迁移时的要点：

- **融合断点**：DRAM Cut 的位置就是断点。按论文的规则，断点处的 ofmap 要写回、ifmap 要读回，代价是两次 DDR 访问；但断点也带来"用后层计算时间预取前层无法容纳的权重"的机会（§7.3 方案二）。建议把断点作为第一阶段 SA 的决策，与 LoopTree 的"复用最小张量"启发式结合做初解。
- **分支共享数据的生命周期**：残差分支的输入同时被主分支与跳连消费，其 Living Duration 的 $e_t$ 应取最后一个消费者的下一个 tile；若两个分支的 Tiling Number 不同，共享 tile 需要按较大者切分并多播到两个 FLG。
- **活跃 Tensor 生命周期与引用计数**：聚合区的 fmap tile、驻留权重、预取中的权重三类共用 GBUF，建议在 IR 中为每个张量记录 $(s_t,e_t)$ 与剩余消费者数，$e_t$ 到达且计数归零时才允许覆盖。

**Kernel > Stride 时的重叠行。** 【推演】论文把 halo 的具体计算交给 Cocco / DeFiNES；对端侧行级 Tile，可用本系列上一篇的公式：需要输出行 $[a,b]$ → 输入行 $[\sigma a,\sigma b+R-1]$。Kernel > Stride 时重叠行占比高，Tiling Number 增大会显著放大重算与访存（§VI-B1 对 Cocco 的分析正是这一点），所以端侧更应偏向"缓冲允许下的最大 $T$"，再用 FLG 释放权重。

**Tile 高度、Buffer、Ring Buffer、Double Buffer 与流水线的联动。** 【推演】Living Duration 本质上是对双缓冲的推广：传统双缓冲是 $s_t=$ 上一 tile、$e_t=$ 下一 tile 的特例。端侧实现建议：

1. DMA 描述符 = (地址, 长度, earliest tile, deadline tile)；调度器按 DRAM Tensor Order 下发，但允许在 earliest 未到时跳过并先执行后续可行者——这与论文"实际开始取决于前序是否完成"一致。
2. 预取缓冲与驻留缓冲分离：预取缓冲按最大单张量分配（本例 960 KB 的 $W_B$），驻留缓冲按 FLG 聚合需求分配；Buffer Allocator 的比例分配对应这两个池子的容量比。以 §7.3 为例：预取池需容纳最大单张量 $W_B$（960 KB）；驻留池需容纳 $W_A$、两个 $I_A$ tile 与一个 $O_A$ tile ≈ 160 + 288 + 96 = 544 KB；两池合计约 1.5 MB。若 SRAM 只有 1 MB，缓冲分配器会压低第一阶段的驻留上限或推迟 $W_B$ 的 $Start$，第二阶段的收益随之缩水。
3. 行缓冲用环形结构，与 LoopTree 一文相同；区别在于 SoMa 的 tile 粒度由 Tiling Number 统一给定，而环形缓冲的行数由 halo 公式给出，二者需在同一 cost model 中对齐。
4. 流水线：计算与 DMA 的重叠率可直接用 $Util(D)/Util^*$ 度量（§6.4），作为 E1 的采集指标。

**分支共享数据的同步与资源竞争。** 【推演】两个分支若映射到不同核组，共享 tile 的加载应计一次 DRAM 读、两次 GBUF 读（论文 §II 的多核共享 GBUF 模型）；若映射到同一核组，则顺序执行即可。竞争主要发生在 GBUF 带宽，论文的评估器评估了 GBUF↔L0 的每次交互（§V-D），端侧需用实测的 SRAM 带宽代入。

**延迟最优与 DDR 搬运量最优的分别求解。** 【推演】§7.3 的 Pareto 表已经显示二者可分离：延迟最优倾向于在断点处"用计算换预取窗口"，搬运量最优倾向于不断开。建议在第一阶段 SA 中同时记录两个目标，输出 Pareto 前沿（论文用 $E^nD^m$ 把二者合成一个目标，$n,m$ 可调即隐含了这一点，§V-A）。

**建模思路（迁移建议，非论文结论）**：

- 固定参数：$P_{\text{eff}}$、DDR 有效带宽、SRAM 各池容量、DMA 启动周期、同步周期。
- 决策变量：$\mathcal{L},\mathcal{F},\mathcal{D},\tau,\pi,(s_t,e_t)$、缓冲池分配比例。
- 状态：当前 tile 编号、DRAM 队列位置、各缓冲池占用、每个活跃张量的 $(s_t,e_t)$ 与剩余消费者数、流水线各阶段进度。
- 约束：§4.1 的全部约束，加上 DMA 对齐与通道互斥。
- 目标 A：延迟；目标 B：DDR 总字节。
- **必须保留的历史信息**：每个驻留张量的生产时刻与 deadline、DRAM 队列中最后一个已完成张量的完成时刻、当前 tile 的开始时刻（DLSA 的 $s_t$ 以它为基准）。
- 小规模 DAG 穷举建立 oracle；大图按 LG 切分后对每个 LG 独立做两阶段搜索，LG 之间用动态规划衔接（与 SET / Optimus 的层间 DP 思路一致），并明确局部最优边界。若目标是峰值带宽而非总字节，需在时间轴上按 tile 叠加各 DMA 的瞬时速率建立时间相关模型。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：目标 NPU 上按逐层执行跑 ResNet-50 的一个 stage（约 10 层）与一段 AIISP 子图；记录每 tile 的计算周期、DMA 周期 | 原始编译器输出 | 正确性、延迟、DDR 读写字节、每 tile 的 DMA/计算重叠率 | 三次运行延迟波动 <5%；重叠率可从硬件计数器读出 |
| E1 | 最小子图：§7.3 的两层网络（或一个 ResNet 基本块），固定融合与 Tiling Number，只切换 DLSA（传统双缓冲 vs 手工指定的 Tensor Order + Living Duration） | E0 的双缓冲 | 计算停顿周期、DDR 利用率、L1 峰值 | 停顿周期下降 ≥20%；与 §6.3 时间轴公式的预测误差 ≤15% |
| E2 | 多层与分支子图：把 FLC、Tiling Number 纳入搜索（先用枚举，再换 SA）；对比"只搜 LFA"、"只搜 DLSA"、"两阶段" | E1 最优 | 延迟、DDR 字节、L1 峰值、编译时间 | 两阶段优于任一单阶段；得到（延迟, 字节）Pareto 前沿 |
| E3 | 整网：ResNet-50 / MobileNetv2 / 目标 AIISP 全网，batch 1 与 16 | 原始编译器方案 | 端到端延迟、DDR 总字节、能耗、精度 | 精度逐元素一致；延迟或能耗至少一项达标（阈值由业务定）；无缓冲溢出 |

**各实验细节**【推演】：

- **E1 输入与变量**：输入 shape 固定；变量为 DMA 描述符的 earliest/deadline。预期：按 §7.3，把后层大权重的预取提前到前层计算的空闲窗口后停顿消失。失败判据：停顿未减少 → 检查 DMA 调度器是否真的按 Tensor Order 串行下发，以及 DDR 带宽是否被其他主控流量占用。
- **E2 预期现象**："只搜 DLSA"的收益随 DRAM 张量数减少而下降（逐元素层密集的子图接近 Decode 情形）；"只搜 LFA"在高带宽下接近两阶段。失败判据：SA 搜索时间超过编译预算 → 缩减 $\beta$ 或用启发式初解。
- **E3 采样**：每配置 10 次取中位数；batch=1 与 16 分别对应延迟敏感与吞吐场景（§V-A）。下一步排查：若 batch=1 无收益，先用 §9.3 的带宽/算力比判断是否为权重加载主导。

**模块、接口与优先级**【推演】：

| 优先级 | 模块 | 接口 / 数据结构 | 测试用例 |
|---|---|---|---|
| P0（一天内） | 时间轴评估器 | §8 的 `timeline(...)` | §7.3 的 202 / 175 µs |
| P0 | Living Duration 到 DMA 描述符的映射 | `(tensor, s_tile, e_tile) → (addr, len, earliest, deadline)` | 单张量提前 / 延后各一例 |
| P1 | 缓冲池分配器 | 三个池子的容量比例 → 第一阶段上限 | 比例扫描 0%–100% 的延迟曲线 |
| P1 | 两阶段搜索（先用枚举） | 枚举 $\mathcal{F},\mathcal{D},\tau$ + 枚举 $\pi$ 的局部交换 | 两层例子与手算 Pareto 一致 |
| P2 | SA 引擎与随机种子管理 | 同配置同种子 | 结果可复现 |
| P2 | 多分支对齐与引用计数 | 分支 DAG → 线性序列 + 对齐点 | ResNet 基本块、Inception 块 |

## 14. 论文总结与知识卡片

**一句话思想**：层融合之后，决定性能的不再是"搬多少"而是"何时搬"；把融合边界、tile 粒度、DRAM 访问顺序与每个 DRAM 张量的生命周期放进同一个六属性空间，用"缓冲分配器 + 两阶段模拟退火"搜索，就能在既定带宽下把计算停顿压到接近理论上界。

**核心问题**：层融合范式下的优化维度未被完整定义；预取 / 延迟写回作为独立维度被忽视；两个范式争夺缓冲、相互影响，需要联合探索。

**关键公式**：

- DRAM 张量开始时刻 $=$ max(前序张量完成, $s_t$ 对应 tile 开始 / 生产 tile 结束, 依赖完成)。
- tile 开始时刻 $=$ max(前 tile 结束, 所需数据完成, $e_t\le$ 本 tile 的张量完成)。
- $Util(t)=Ops/(P\cdot t)$；上界 $Util^*=Util(\min\{\sum T^c,\sum T^d\})$。
- SA：$p=\exp((c-c')/(cT_n))$，$T_n=T_0\frac{1-n/N}{1+\alpha n/N}$。

**核心算法**：Buffer Allocator 外层迭代削减第一阶段缓冲上限 → 阶段一 SA 搜 LFA（DLSA 为双缓冲）→ 阶段二 SA 搜 DLSA（LFA 固定）→ 评估器按三约束算时间轴。

**收益机制**：LFA 减少 fmap 往返与 halo 重算、增大核内复用；DLSA 用空闲带宽预取、延后写回，消除停顿。

**局限性**：切分维度启发式；单 DMA 通道假设；SA 无最优保证；Decode 无效；全部为仿真结果。

**工程迁移价值**：为端侧编译器提供了 DMA 描述符级的时间约束语义与"先融合边界、后搬运时序"的两阶段搜索结构。

**下一步实验**：E1 验证 Living Duration 调整能消除停顿且与时间轴公式预测一致。

**可迁移设计原则**：

1. **先定"搬什么"，再定"何时搬"**（§V-A）。适用：任何有跨层融合的调度；不适用：DRAM 张量极少、计算密度极低的 Decode 类负载。
2. **把双缓冲推广为每个张量的 (earliest, deadline)**（§IV-A2）。适用：DMA 可按描述符调度的硬件；不适用：只有固定"乒乓"寄存器、无法延迟写回的极简加速器。
3. **依赖最少的张量最先调整**（权重优先于 fmap，§V-A）。适用：权重占 DRAM 字节主导的 CNN；不适用：KV cache 主导的大 batch Decode。
4. **缓冲在"驻留"与"预取"之间按比例分配并迭代**（§V-B）。适用：两类用途竞争同一 SRAM；不适用：有独立预取 SRAM 的架构。
5. **用 $Util^*$ 判断还值不值得优化时序**（§VI-B）。适用：任何 DLSA 搜索前的前置评估；不适用：多 DMA 通道使串行上界失真的场景。

## 15. 学习效果测试

**概念选择题**

1. 传统双缓冲在层融合后失效的直接原因是什么？是带宽总量不足、缓冲不足，还是 tile 间 DRAM/计算需求不均衡？
2. FLC 与 DRAM Cut 的区别是什么？为什么 FLC 集合必须包含 DRAM Cut 集合？只用 FLC 不用 DRAM Cut 能带来什么收益、付出什么代价？
3. 为什么第二阶段（DLSA）能提升性能却几乎不降低 DRAM 能耗？这与论文报告的 37.3% 在第一阶段与总体相同是否一致？

**公式推导题**

4. 对 §6.2 的例子，把带宽改为 8 GB/s（所有 $T^d$ 翻倍），重新计算 $\sum T^c$、$\sum T^d$ 与 $Util^*$，并判断此时还是否值得做 DLSA 优化。
5. 写出 SA 在 $n=0$、$n=N/2$、$n=N$ 时的温度 $T_n$（用 $T_0,\alpha$ 表示），并说明接受概率随温度下降如何变化。

**算法执行题**

6. 对 §7.3 的方案二，若把 $W_B$ 的 $s_t$ 改为 $A2$ 但保持 Tensor Order 为 $\pi_s$（$W_B$ 在 $O_{A1}$ 之前），重新推进时间轴并给出总时长。
7. 对 §7.3 的例子，若改为融合（$\mathcal{D}=\{\}$）且 $\tau=3$，写出 tile 顺序与 DRAM 张量集合，并估算 B 的第一个 tile 前的停顿。

**工程设计题**

8. 在端侧 NPU 上，DMA 描述符需要增加哪些字段才能表达 Living Duration？DMA 调度器应如何处理"earliest 未到但后续描述符可执行"的情况？
9. 对 ResNet-50 的一个 bottleneck 块（1×1 → 3×3 → 1×1，带残差），给出一个合理的 $\mathcal{F},\mathcal{D},\tau$ 初解，并说明残差分支的 fmap 应以什么 Living Duration 驻留。

**反例分析题**

10. 某 AIISP 管线由 6 个逐元素 / 池化层与 1 个 3×3 卷积组成，输入 12 MP、batch=1。请判断 SoMa 的两个阶段各自能带来多大收益，并给出验证方法。

## 16. 后续阅读建议

**必要前置**

- Parashar 等，*Timeloop*（ISPASS 2019）与 Kwon 等，*Maestro*（MICRO 2019）——论文核内调度与评估器的来源（§V-D 引 [32,42]）。
- Alwani 等，*Fused-Layer CNN Accelerators*（MICRO 2016）——层融合的起点。
- Pellauer 等，*Buffets*（ASPLOS 2019）——显式数据编排的背景，与本系列第 01 篇共用。

**直接相关**

- Tan、Zhu、Ma，*Cocco: Hardware-Mapping Co-exploration towards Memory Capacity-Communication Optimization*（ASPLOS 2024）——本文的 baseline；重点读其融合搜索与 tile 尺寸启发式，理解 §VII-B1 对它的批评。
- Mei 等，*DeFiNES*（HPCA 2023）——tile 粒度与 halo 的解析建模；本文沿用其 tile 尺寸计算。
- Cai 等，*SET: Inter-layer Scheduling Space Definition and Exploration for Tiled Accelerators*（ISCA 2023）——同组前作，层间调度空间的早期定义。
- Cai 等，*Gemini*（HPCA 2024）——同组的多芯片映射协同探索，可看 SoMa 思想在 chiplet 上的延伸。
- Zheng 等，*Chimera*（HPCA 2023）与 *Atomic Dataflow*（HPCA 2022）——计算密集算子融合与图级调度，对多分支网络的融合边界选择有参考价值。

**后续改进与扩展**

- Patel 等，*Splitwise*（ISCA 2024）——论文引用它来解释 Decode 的低计算密度；读它理解 Prefill / Decode 分相的调度含义。
- Nayak 等，*FuseMax*（MICRO 2024）——用扩展 Einsum 建模注意力加速器，可视为对 LLM 调度空间的另一种形式化。

**本系列关联**

- 第 01 篇 *LoopTree*：静态的"分块 × 调度 × 保留"解析模型；与本篇的关系是——LoopTree 回答"tile 多大、保留多少"，SoMa 回答"何时搬"。
- 第 03 篇 *Applying Graph Explanation to Operator Fusion*：回答"融合组为什么会失效"，对应本文第一阶段中 FLC / DRAM Cut 的选择问题。

**推荐阅读顺序**：Alwani → Cocco → DeFiNES → 本篇 → SET → Splitwise。先理解层融合与 Cocco 的融合搜索，再读 DeFiNES 的粒度分析，本文"两类六属性"的必要性才会清晰；SET 补充层间空间定义的历史；Splitwise 解释 LLM 两相的差异。

## 17. 参考资料

- 原文：[arXiv:2501.12634v1](https://arxiv.org/abs/2501.12634)
- 代码：[github.com/SET-Scheduling-Project/SoMa-HPCA2025](https://github.com/SET-Scheduling-Project/SoMa-HPCA2025)；Zenodo [10.5281/zenodo.14599935](https://doi.org/10.5281/zenodo.14599935)（AGPL-3.0）
- [3] Alwani, Chen, Ferdman, Milder. Fused-layer CNN accelerators. MICRO 2016.
- [7] Cai, Wei, Wu, Peng, Ma. Inter-layer scheduling space definition and exploration for tiled accelerators (SET). ISCA 2023.
- [8] Cai et al. Gemini: Mapping and architecture co-exploration for large-scale DNN chiplet accelerators. HPCA 2024.
- [32] Kwon, Chatarasi, Pellauer, Parashar, Sarkar, Krishna. Understanding reuse, performance, and hardware cost of DNN dataflow: A data-centric approach (Maestro). MICRO 2019.
- [37] Mei, Goetschalckx, Symons, Verhelst. DeFiNES. HPCA 2023.
- [42] Parashar et al. Timeloop. ISPASS 2019.
- [43] Patel et al. Splitwise: Efficient generative LLM inference using phase splitting. ISCA 2024.
- [49] Tan, Zhu, Ma. Cocco: Hardware-mapping co-exploration towards memory capacity-communication optimization. ASPLOS 2024.
- [60] Zheng et al. Chimera: An analytical optimizing framework for effective compute-intensive operators fusion. HPCA 2023.

<!-- 事实核对记录
- 阅读版本：arXiv 2501.12634v1（2025-01-22），HTML 全文，含 §I–IX、参考文献与 Artifact Appendix A。页眉标注 "HPCA 2025 Submission #78 / Confidential Draft"，HPCA 2025 发表信息按任务资料与页眉记录。
- 已核对数字：Fig. 2 利用率 52.69%/62.64%、72.45%/45.84%；Cocco 1.89%–50.33%；两阶段 1.82× / 1.16× / 2.11× / 37.3% / 3.1%；分网络六个加速比与六个能耗降幅；Decode 利用率两组各四个值；tile 7962 vs 751、LG 13.0 vs 2.5、FLG 3.9、Core Array −34.8%、DRAM −44.3%；硬件配置 16/128 TOPS、8/32 MB、16/128 GB/s、12 nm、1 GHz；ResNet-50 实例 1.57× / 36.1% / 1.25× / 1.96×；Tiling Number 8/16；权重 2304 KB；SA 公式与 β 值；缓冲分配器 10%、两轮停止；Artifact 432 组实验、192 核、2 天、95% 在 3.5 小时内、AGPL-3.0、Zenodo DOI。
- 论文内部观察：第一阶段与总体均报告 37.3%，与"DLSA 不改字节"一致；六个数值的算术平均与 2.11×、37.3% 吻合，是否再对 batch 取平均论文未说明。论文将 DeFiNES 拼写为 "DeFENIS"，本文按原论文名写 DeFiNES。
- 未核对：Fig. 4 中具体 tile 编号与 Living Duration 示例（仅依据正文文字描述）；SoMa 开源代码（未读取，§8 标注）；ResNet-50 参数量与 MACs 为公开近似值（§9.3 标为假设）。
- 本文自造并已脚本核对：§6.2/§7.3 两层例子的全部字节、时间与传统双缓冲 202 µs、SoMa 方案 175 µs（1.154×）、利用率 74.3%/85.7% 与 61.4%/70.9%；融合方案 190 µs 与 1600/1984 KB 为手算。
-->
