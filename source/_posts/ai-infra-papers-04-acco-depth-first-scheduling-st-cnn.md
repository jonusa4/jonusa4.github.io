---
title: AI Infra 论文精读（04）：ACCO——时空 CNN 上的 Depth-First 层融合与硬件联合搜索
date: 2026-12-23 10:30:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, Fused-Layer, 算子融合, 端侧, CNN]
math: true
mermaid: true
---

> 论文：ACCO: Automated Causal CNN Scheduling Optimizer for Real-Time Edge Accelerators（Jun Yin, Linyan Mei, Marian Verhelst / KU Leuven ESAT-MICAS；Andre Guntoro / Robert Bosch GmbH；ICCD 2023，arXiv v1 2024-06）· [arXiv:2406.07161](https://arxiv.org/abs/2406.07161) · [代码](https://github.com/KULeuven-MICAS/ACCO) · 本文约 12400 字，阅读约 50 分钟。覆盖范围：arXiv 全文 v1（HTML 版；论文无附录；表 II、表 III 的具体数值未被 HTML 渲染，本文未核对）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | ACCO: Automated Causal CNN Scheduling Optimizer for Real-Time Edge Accelerators |
| 作者与机构 | Jun Yin、Linyan Mei、Marian Verhelst（KU Leuven ESAT-MICAS）；Andre Guntoro（Robert Bosch GmbH）【原文，作者栏】 |
| 发表时间、会议或期刊 | 2023 IEEE 41st International Conference on Computer Design（ICCD 2023），DOI 10.1109/ICCD58817.2023.00065；arXiv 2406.07161v1，2024 年 6 月 11 日【原文，页脚与版权栏】 |
| 原文与官方代码链接 | [arXiv:2406.07161](https://arxiv.org/abs/2406.07161)；代码 [github.com/KULeuven-MICAS/ACCO](https://github.com/KULeuven-MICAS/ACCO)（论文脚注 1 与仓库 README） |
| 研究领域 | 端侧 DNN 加速器的调度与设计空间探索（Design Space Exploration, DSE）；时空 CNN（Spatio-Temporal CNN, ST-CNN）；Depth-First（DF）层融合 |
| 研究对象及硬件平台 | 仅含滑窗类算子（CONV、POOL、Residual）的 ST-CNN；三类边缘加速器架构（Meta 原型、Edge TPU、Tesla NPU）的解析代价模型，统一归一化为 1024 个 MAC 单元与 2 MiB 全局缓冲【原文 §V-A】 |
| 阅读难度与前置知识 | 中等偏难。需要：卷积的 stride/dilation 概念、层融合（fused-layer）数据流、循环分块与片上缓冲的关系、能量-延迟积（EDP） |
| 复现条件 | 仓库提供 conda 环境（`environment.yml`）、三步脚本与 CACTI 源码；底层依赖同组的 DeFiNES 工具链；论文结果来自解析代价模型而非实测板卡【原文 §IV、§V-A；仓库 README】 |

**一句话总结**：ACCO 把"时间维上的因果重叠"转换成一个等价的、在时间展平特征图上执行的因果 CNN，再把这个因果 CNN 交给扩展过的 Depth-First 调度探索器，用解析代价模型联合搜索 tile 尺寸、层融合范围与子栈间数据搬运方式，在给定的边缘加速器上找到延迟或能耗的 Pareto 最优调度。【原文 §I、§III】

**原来有什么问题？** 时空 CNN 把时间当作普通特征维度，每来一帧输入就把整网重算一遍，而相邻帧的输入内容大部分重叠，大量中间激活被反复计算并往返 DRAM。【原文 §I】

**作者发现了什么？** 膨胀因果卷积（只算最新一行输出、复用历史中间结果）与 Depth-First 层融合（把中间激活留在片上、按 tile 跨层消费）在数据流上同构：两者都在"最小化每层输入数据的大小与生命周期"。【原文 §II-D、§III-A】

**提出了什么？** ACCO：一个 ST-CNN 到"时间展平 + stride 转 dilation"模型的形式化变换（式 (1)(2)），加上两个新的探索维度（时空 tile 尺寸、层融合切分）、子栈间 DRAM Skipping 策略，以及在 DeFiNES 之上实现的开源 DSE 工具链。【原文 §III、§IV】

**效果如何？** 相对固定膨胀因果转换，时间维优化取得 8.4× 的 EDP 改善；相对 SotA 的 DF 探索工具链，空间 DF 优化把 Pareto 前沿推进约 20%；联合优化后，平均比纯空间 DF 方案快 19×、能效高 37×。【原文 摘要、§VI】

**有哪些限制？** 不支持全连接层；代价模型是解析模型而非板级实测；对权重体量主导的网络（如 ResNet18 第 18 层以后单层权重超过片上容量）几乎无收益；实时模式降低了帧内并行度，权重加载占比上升。【原文 §III-B、§V-D、§I】

**全文阅读地图**：§I 背景与动机（ST-CNN 的帧间冗余）→ §II 瓶颈（膨胀因果 CNN 与 DF 各自为战、现有加速器的 tile/融合深度都是手工定的）→ §II-D 核心洞察（两者数据流相似）→ §III 算法（变换式 (1)(2)、设计空间、权衡）→ §IV 实现（DeFiNES 扩展、早停）→ §V 实验（四组案例：消融、联合 DSE、对比 DeFiNES、实时模式对比）→ 局限（本文 §11 分析）。

## 3. 背景知识与技术演进

### 3.1 技术演进五问

**1. 最原始的方案是什么？为什么当时采用它？** 【原文 §I】时空任务（视觉跟踪、声学感知、生物医学信号）最早直接把 CNN 扩展到时空输入：把时间当作特征图的一个额外维度（Fig. 1a），复用成熟的 CNN 骨干（VGG、MobileNet、ResNet）。这样做的理由很实际——无需重新设计网络，训练工具链现成。

**2. 传统方案的计算流程、数据流和复杂度是什么？** 【推导】设骨干网络单帧计算量为 $F$、单帧中间激活总量为 $A$。传统帧式执行每来一帧输入就完整跑一遍网络：计算量 $\approx F$/帧，中间激活写-读 DRAM $\approx 2A$/帧。若网络的时间感受野为 $T$ 行、输入每步滑动 $S_0$ 行，则相邻两步的输入重叠比例为 $1 - S_0/T$，这部分重叠区域对应的中间结果在每一步都被重算，但在因果条件下其数值不变。

**3. 规模扩大或硬件变化时出现什么瓶颈？** 【原文 §I】"adding the required time dimension to these CNNs inflates the CNN models with massive but unnecessary hardware overhead that hinders real-time edge processing"。在端侧，瓶颈不是算力而是访存：中间激活往返 DRAM 消耗带宽与能量，而帧间冗余让这些搬运被重复支付。

**4. 之前的改进方案解决了什么、遗留了什么？**
- 膨胀因果卷积 / TCN【原文 §II-A】：通过 dilation 扩大感受野而不增加参数，因果性保证只依赖过去；只计算最新输出、复用历史中间结果。遗留：它是固定的算法结构，不考虑硬件缓冲容量与权重复用；论文称其为 ACCO"把所有层融成一个 DF 块"的角落情形【原文 §V-E】。
- Depth-First 层融合【原文 §II-B，Alwani et al. MICRO 2016】：把每层切成可独立调度的 tile，跨层调度，中间激活在片上就地消费。遗留：只针对帧内（空间）处理，无法追踪跨帧的时间关系；已发表加速器的 tile 尺寸、融合深度、重叠数据处理方式都是"ad-hoc and pre-defined"。
- 自动调度探索框架【原文 §II-C】：DNNFuser（一次性 Transformer 调度器）、DNNVM（子图同构枚举融合机会）、MCUNetV2（patch 推理，联合优化网络结构与 DF 调度）、DeFiNES（三轴 DF 设计空间 + 解析建模）。遗留：都不知道输入的因果关系。

**5. 本文处于技术演进的哪个位置？** 【推导】ACCO 是首个把"因果变换"与"硬件感知 DF 调度"放进同一个 DSE 的框架（摘要："no hardware-aware approach has been proposed that jointly explores the optimal strategy from a scheduling as well as a hardware point of view"）。它不改变网络参数、不需要重训练，收益完全来自"少算（因果复用）+ 少搬（层融合）"。

### 3.2 前置概念

**时空 CNN 与时间展平。** 【原文 §III 开头与 §III-A】ACCO 关注 2D ST-CNN，行主序执行；特征图的 $X$ 维是空间维，$Y$ 维是时间维。原始 ST-CNN 每来一个新输入，特征图在时间维以步长 $\mathcal{S}_0$ 增长。Fig. 3a 中相邻输入帧的特征图在数值上大量重叠；Fig. 3c 把这些帧按时间顺序拼成一个"时间展平"的特征图，重叠信息就被嵌入了这个展开图。

最小例子【推演】：设时间感受野为 3 行、$\mathcal{S}_0=1$，输入是一个连续的行流 $r_0, r_1, r_2, \dots$。

```text
时刻 0 的输入帧 = [r0 r1 r2]     →  输出 o0
时刻 1 的输入帧 = [r1 r2 r3]     →  输出 o1   （r1、r2 对应的中间结果与时刻 0 完全相同）
时刻 2 的输入帧 = [r2 r3 r4]     →  输出 o2
时间展平后：Y 维就是 r0 r1 r2 r3 r4 …，每来一帧只多 1 行
```

**膨胀因果卷积（Dilated Causal Convolution）。** 【原文 §II-A】dilation 在滤波器元素之间引入间隔，以少量参数扩大感受野；causality 保证信息只从过去流向未来。WaveNet【原文引用 7】是代表。在时间展平图上，因果卷积只计算最新一行的输出，所需的历史中间结果由前面的时间步缓存下来（Fig. 3b）。

最小例子【推演】：时间核长 3、dilation 2 的因果卷积，计算第 $y$ 行输出时读取第 $y,\ y-2,\ y-4$ 行输入——3 个抽头覆盖 5 行感受野；因果性保证它不会读取第 $y+1$ 行。若每来一个新输入只计算最新一行，那么第 $y+1$ 行输出只新增读取第 $y+1,\ y-1,\ y-3$ 行，其中 $y-1$、$y-3$ 行对应的中间结果（更深层的情形）在前一步已经算过，可以直接从缓存取用。

**Depth-First 执行（层融合）。** 【原文 §II-B】与逐层执行不同，DF 把每层切成多个可独立调度的 tile，跨层调度这些 tile，并对多个 tile 共同需要的数据"缓存或重算"（Fig. 2b）。由于中间激活 tile 可以留在低层存储（如全局缓冲 GB）中，省去了大量高成本的高层存储（DRAM）读取。DF 的设计空间包括 tile 尺寸、融合层数、跨 tile 重叠数据的处理方式等。

**层优先（Layer-First / LBL）与深度优先的数据流差异。** 【推导】两者的差别可以用"中间激活在哪里、活多久"概括：

```text
Layer-first（LBL）                       Depth-first（DF，融合 L1+L2）
                                        
I ──► L1 全量计算 ──► A 全量 ──► DRAM     tile0: I[需要的行] ─► A[需要的行] ─► O[0..t-1]
DRAM ──► A ──► L2 全量计算 ──► O          tile1: I[需要的行] ─► A[需要的行] ─► O[t..2t-1]
                                        
A 的生命周期 = 整层计算 + 一次 DRAM 往返   A 的生命周期 = 当前 tile 内，不落 DRAM
权重只读一次，并行度满                     权重每个 tile 读一次；tile 间重叠行需缓存/重读/重算
```

**三轴 DF 设计空间与 DeFiNES。** 【原文 §II-C】DeFiNES【原文引用 17，HPCA 2023】是经硅验证的调度探索工具，构造了三维 DF 调度设计空间并用解析模型快速评估；ACCO 在它之上扩展（§IV）。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 帧式 ST-CNN（Baseline）【原文 §I】 | 时间维当作普通特征维，每帧整网重算 | 直接复用 CNN 骨干 | 中间结果帧间重复计算、往返 DRAM | 因果变换去掉重复计算 |
| 膨胀因果 CNN / TCN【原文 §II-A】 | 只算最新输出，缓存历史中间结果 | 无需重训练，计算量大幅下降 | 固定结构，不考虑硬件；权重复用差 | 把它当作 DF 设计空间的一个角落，用 DSE 找更优解 |
| DF 层融合（Alwani et al.）【原文 §II-B】 | tile 跨层调度，中间激活片上消费 | 减少 DRAM 访问 | 只处理空间维；tile/融合深度手工定 | 扩展到时间维并自动探索 |
| DeFiNES / DNNVM / DNNFuser / MCUNetV2【原文 §II-C】 | 自动探索 DF 调度 | 快速评估、Pareto 前沿 | 无因果感知 | 加入 ST-CNN 变换与时间 tile |
| ACCO【原文 §III、§IV】 | 因果变换 + 时空 tile + 融合范围 + DRAM Skipping 联合 DSE | 兼得"少算"与"少搬" | 不支持 FC；依赖解析模型 | — |

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：ACCO 的核心不是发明新的硬件，而是发现"膨胀因果卷积"和"DF 层融合"在做同一件事——缩短每份数据的生命周期——并把两者放进同一个可搜索的空间。</div>

## 4. 问题定义与瓶颈分析

### 4.1 输入、输出、目标、约束与假设

【原文 §III-C、§IV】
- **输入**：一个由滑窗类算子（CONV、POOL、Residual 等）组成的 ST-CNN；一个固定空间展开（spatial unrolling）与片上存储层次的加速器模型。
- **输出**：(a) 时间展平后的等价因果 CNN（各层的新 stride/dilation）；(b) 每个子栈（sub-stack）的输出 tile 尺寸，含空间 tile 尺寸与时间 tile 尺寸；(c) 层融合切分位置（把网络切成若干子栈）；(d) 跨 tile 重叠数据的缓存方式与子栈间中间结果是走 DRAM 还是留在 GB。
- **目标**：在延迟、能量或 EDP 上取得 Pareto 最优调度（Best-LAT / Best-ENE / Best-EDP）【原文 §V-A 缩写表】。
- **约束**：片上存储容量（全局缓冲 GB、本地缓冲 LB）；固定空间展开下的 PE 阵列。
- **假设**：2D ST-CNN、行主序执行；归一化 $\mathcal{S}_0\equiv 1,\ \mathcal{I}_0\equiv 1$【原文 §III-B】；数据 8 bit【原文 §V-A】；不含全连接层。

### 4.2 根因与表面现象

【推导】表面现象是"ST-CNN 在端侧慢且耗电"。拆开看有三个根因：
1. **计算冗余**：帧式执行每步重算整个时间窗，而因果性保证历史输出不变——这部分是纯粹的浪费。
2. **数据搬运**：逐层执行迫使中间激活完整地写入 DRAM 再读回。
3. **缓存压力**：要复用历史中间结果就必须缓存它们；论文明确指出"cached data puts additional pressure on the memory system, even more so when execution is progressing in batches of several input frames"【原文 §I】。同时，时间维被缓存替代后，单帧内的并行度下降，"hardware accelerator could be under-utilized, and the weight loading will become more dominant"【原文 §I】。

第 3 点是本文最有工程味道的观察：因果变换把"计算"换成了"存储"，这笔交易是否划算取决于 tile 大小与片上容量，所以必须做硬件感知的搜索。

### 4.3 三种执行模式（表 I）

【原文 §V-A、表 I】ACCO 用三种模式评估 ST-CNN：Baseline（在原始输入上计算）、Real-time（单个时间步的输入更新）、Batch（在时间展平的输入上计算）。表 I 给出的参数关系如下（$OX$、$OY$ 为原 ST-CNN 输出的空间/时间尺寸，$\prod\mathcal{S}_i$ 为所有层时间 stride 之积）：

| 参数 | Baseline | Real-time | Batch |
|---|---|---|---|
| 空间输出 | $OX$ | $OX$ | $OX$ |
| 时间输出 | $OY$ | 1 | $OY\times\prod\mathcal{S}_i$ |
| 时间帧数 | $\prod\mathcal{S}_i$ | 1 | 1 |

【推导】读法：Baseline 模式每次处理一个原始输入帧，输出完整的时间维 $OY$，而为了产生"一整段"输出需要 $\prod\mathcal{S}_i$ 个输入帧；Real-time 模式每步只产生 1 行时间输出，这是因果复用的直接体现；Batch 模式把 $\prod\mathcal{S}_i$ 个原始帧拼成一个展平帧，一次产生 $OY\times\prod\mathcal{S}_i$ 行输出。表 I 脚注说明：一个 Batch 模式的时间帧等价于 $\prod\mathcal{S}_i$ 个 Baseline 模式帧。论文同时指出 Real-time 计算在数学上等价于 Baseline 的单帧执行【原文 §V-A】。§III-A 还把硬件执行分成缓存预填充的"Warm-Up"阶段与缓存更新的"Stable"阶段：实时单帧更新只计算一个时间切片；批量更新则面向触发式处理（如声音事件、生物医学序列）【原文 §III-A】。

### 4.4 最小定量例子

【推演】用本文 §6 的小网络（输入 8×6，两层 3×3 卷积，中间激活 48 个元素，输出 4×2）做一个思想实验。若整网融成一个 DF 块且不切 tile，GB 必须同时容纳输入 48 + 两层权重 36 + 中间激活 48 + 输出 8 = 140 B；若 GB 只有 128 B，这个方案直接不可行，必须切 tile。而切 tile 之后，相邻 tile 需要的重叠行要么重算、要么重读、要么驻留，三者各有代价。这个"切不切、切多大、重叠怎么办"的三角关系，就是论文 Fig. 5 的核心，也是不能用一个固定规则解决的原因。

## 5. 核心洞察与创新点

### 5.1 创新一：ST-CNN 到因果 CNN 的形式化变换（stride 转 dilation）

**观察到什么？** 【原文 §III-A、Fig. 3】相邻输入帧的特征图数值重叠，说明"后一帧"的大部分中间结果在前一帧已经算过。

**为什么可以利用？** 【推导】因为网络由滑窗算子构成，滑动窗口在连续行流上的输出只依赖于窗口内容；只要窗口内容相同，输出就相同。因果性保证"未来"的行不会影响"过去"的输出，所以只需要计算新行所影响的输出。

**改变了哪一步？** 【原文 §III-B】DF 调度此前只能处理帧内数据；ACCO 在调度前插入一个工作负载变换：先把输入时间展平（Fig. 3c），再把原网络变成在展开图上运行的等价因果网络（Fig. 3d）。关键难点是时间步长不匹配：若某层的时间 stride $\neq \mathcal{S}_0$，重叠模式会在该层输出处改变。Fig. 4 的例子中，Stride-2 的 POOL-2 之后，原本重叠的帧 1 与帧 2 变成互斥，帧 1 与帧 3 仍重叠。ACCO 先按滑窗计算的时间顺序对齐数据，再把 stride 换成 dilation，让后续层能正确地从展开图中取到自己的输入。

**收益与代价？** 【推导】收益是计算量按因果复用比例下降、无需重训练；代价是引入中间结果缓存，并且变换只对滑窗算子成立（全连接层留作未来工作）。

**去掉会怎样？** 【原文 §V-E】DNNVM 与 DeFiNES 直接在原始 ST-CNN 帧上调度（Baseline 模式），即使有 DF 优化，也远不如带因果变换的方案（详见 §10）。

### 5.2 创新二：带时间维的 DF 设计空间——时空 tile 与层融合范围

**观察到什么？** 【原文 §III-D，Fig. 5】"tile 越大、融合越深越好"的直觉是错的。Fig. 5 用一个 3 层网络（Conv3-s2、Pool2-s2、Conv3-s1，输入 1×12、输出 1×2）展示三个角落：(a) 全融合、输出 100% 不切——退化成逐层逐帧执行，不缓存中间结果；(b) 全融合、输出 50% 切分——中间结果及时消费，但层内并行度下降、权重复用差、PE 利用率低；(c) 切成两个子栈、各 50% 切分——活跃缓存不变，但获得更多计算并行度与权重复用，代价是子栈间要搬运缓存数据。

**为什么可以利用？** 【推导】tile 大小同时控制三件事：层内并行度（权重复用）、中间激活驻留量、重叠区重算量。三者方向相反，所以存在随网络与硬件变化的最优点。

**Fig. 5 三个角落的走读【原文 §III-D，本文复述】**：论文用 1D 输入、3 层网络（Conv3-s2、Pool2-s2、Conv3-s1，输入 1×12、输出 1×2）画出每个 tile 的计算量与定性硬件开销，图中绿色为活跃缓存、橙色为并行度、红色为权重复用。(a) 全融合、输出 100% 不切：计算退化为逐层逐帧执行，不缓存中间结果，但每层内部并行度最高，权重可被局部复用或一次性消费。(b) 全融合、输出 50% 切分：中间特征图"算完即用"，IO 内存使用高效，但层内并行度下降，权重复用差、PE 利用率低。(c) 切成两个子栈、各 50% 切分：第一个子栈的输出更宽，可以用更大的 tile 而仍保持 DF 特性，于是活跃缓存与 (b) 相同（同为 50% DF 比例），却换来更多并行度与权重复用；代价是缓存数据要在子栈间搬运，这就是 DRAM Skipping 要解决的问题。论文据此总结：实际 Pareto 最优策略随工作负载与加速器架构而变，"A careful exploration with a reliable cost model is required"。

**具体做法？** 【原文 §III-C】两个探索参数：每层输出维度上的空间 tile 尺寸与时间 tile 尺寸；以及层融合范围——把网络切成若干子栈，DF 调度分别在子栈内进行。DF 调度"按 tile 尺寸切分最后一层的输出特征，并自动从前面各层收集相关计算"。

### 5.3 创新三：子栈间 DRAM Skipping（DS）

【原文 §III-D 末、§V-B3】子栈切得浅会增加活跃数据量以外的另一项开销：子栈间的中间结果要经 DRAM 同步（这是基线工具链 DeFiNES 的做法）。ACCO 检查整个工作负载的 Peak I+O+Cache 是否能装进 GB；若能，中间结果直接留在 GB 供下一个子栈使用，跳过 DRAM 绕行。

### 5.4 新旧方案对照与数据流图

| 维度 | 传统帧式 ST-CNN + LBL | 固定膨胀因果 CNN（TCN） | DeFiNES 等空间 DF DSE | ACCO |
|---|---|---|---|---|
| 时间冗余 | 全部重算 | 因果复用 | 全部重算 | 因果复用 |
| 中间激活 | 往返 DRAM | 取决于实现 | 片上消费（空间 tile） | 片上消费（时空 tile） |
| tile / 融合深度 | 无 | 固定（全融合） | 空间维自动探索 | 空间 + 时间维自动探索 |
| 子栈间数据 | — | — | 走 DRAM | 可留在 GB（DS） |
| 优化目标 | — | — | LAT、ENE【原文 表 IV】 | LAT、ENE、EDP【原文 表 IV】 |

```mermaid
graph LR
  A["原始 ST-CNN<br/>滑窗算子"] --> B["ST-CNN 变换<br/>时间展平 + stride→dilation<br/>式 1 / 式 2"]
  B --> C["层融合范围探索<br/>切成子栈"]
  C --> D["时空 tile 探索<br/>反向推导各层所需输入"]
  D --> E{"活跃数据峰值<br/>≤ 片上容量?"}
  E -- 否 --> F["早停丢弃"]
  E -- 是 --> G["DeFiNES 子栈内 DSE<br/>空间/时间映射 + 内存分配"]
  G --> H["子栈间传输<br/>可驻留 GB 则 DRAM Skipping"]
  H --> I["端到端延迟 / 能量 / EDP<br/>取 Pareto 最优"]
```

**图 A（§5.4，补）：ACCO 各阶段之间的数据交接**——上面一张图是控制流，这张时序图回答"每个阶段把什么交给谁"：变换后的因果 CNN、候选 (cut, $t_x$, $t_y$, cache)、各层所需行数、子栈代价，直到端到端 Pareto 最优。

```mermaid
sequenceDiagram
  participant M as 主脚本 DfStackCutAndXform
  participant T as ST-CNN 变换
  participant C as 切分与 tile 枚举
  participant D as DepthFirstStage
  participant F as DeFiNES 子栈内 DSE
  participant R as 端到端聚合与选择
  M->>T: 原始 ST-CNN（滑窗算子）
  T-->>M: 时间展平 + stride 转 dilation 的因果 CNN（式 1、式 2）
  M->>C: 变换后网络 + 切点候选 + tile 尺寸 + 缓存开关
  C->>D: 一个候选 (cut, t_x, t_y, cache) 及其子栈
  D->>D: backpropagate_tilesize 反推各层所需行数
  alt 活跃数据峰值超过片上容量
    D-->>C: 早停丢弃该候选
  else 峰值可容纳
    D->>F: 子栈 + 各层行边界
    F-->>D: 空间映射 + 时间映射 + 内存分配 → 延迟、能耗
    D->>R: 子栈代价 + 中间结果能否驻留 GB 的判定
    R->>R: 驻留 GB 则 DRAM Skipping，否则计入 DRAM 传输
    R-->>M: 端到端 LAT、ENE、EDP 与 Pareto 最优
  end
```

### 5.5 真正的新思想与工程贡献

【推导】真正的思想贡献是"把因果变换纳入 DF 可调度空间"以及"用式 (1) 解决 stride 失配"；时空 tile 与子栈切分是对已有 DF 设计空间的扩展；DRAM Skipping 与早停属于工程实现贡献；开源自证了可复现性。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值范围 | 决策变量？ |
|---|---|---|---|---|
| $\mathcal{S}_0$ | 时间展平输入的时间步长（每个新输入帧让展平图在时间维增长的行数） | 行 | 正整数，归一化为 1 | 否（输入属性） |
| $\mathcal{S}_k,\ \mathcal{D}_k$ | 第 $k$ 层原始的时间 stride 与 dilation | — | 正整数 | 否 |
| $(\mathcal{S}_k)_{new},\ (\mathcal{D}_k)_{new}$ | 变换后第 $k$ 层的 stride 与 dilation | — | 正整数 | 由变换决定 |
| $(\mathcal{I}_{input})_k,\ (\mathcal{I}_{output})_k$ | 变换后第 $k$ 层展开输入/输出中交错的原始终帧数 | — | 正整数 | 否 |
| $\mathbf{P}$ | 第 $k$ 层所有前驱层的索引集合 | — | — | 否 |
| $OX,\ OY$ | 原 ST-CNN 输出的空间/时间尺寸 | 元素 | — | 否 |
| $t_x,\ t_y$ | 末层输出的空间/时间 tile 尺寸 | 元素 | 仓库默认 $t_y\in\{1,2,4,8,16,32,64\}$，$t_x\in\{1,\dots,512\}$【代码 主脚本】 | 是 |
| cut | 层融合切分位置集合 | 层号 | 子栈数 ≤ 3（Fig. 8） | 是 |
| $c_x,c_y$ | 空间/时间方向的跨 tile 缓存开关 | 布尔 | 仓库枚举 {(F,F),(T,F),(F,T)} | 是 |
| $k_y^{(k)}$ | 第 $k$ 层时间维卷积核尺寸 | 元素 | — | 否 |
| $n$ | 时间方向 tile 数 $= OY/t_y$ | 个 | — | 派生 |
| $F$ | MAC 总数 | 次 | — | 派生 |
| $B_{GB}^{peak}$ | 片上活跃数据峰值 | B | — | 派生 |
| $B_{DRAM}$ | DRAM 读写字节总数 | B | — | 派生 |
| $P$ | 有效算力（MAC/周期） | MAC/cycle | 本文手算取 8 | 硬件参数 |
| $BW$ | DRAM 有效带宽 | B/cycle | 本文手算取 1 | 硬件参数 |
| $e_{mac},e_{gb},e_{dram}$ | 单位能耗 | 归一化 | 本文取 1 / 10 / 100 | 硬件参数 |

### 6.2 式 (1)：stride 到 dilation 的变换

【原文 §III-B，式 (1)】对 $N$ 层 ST-CNN 的第 $k$ 层：

$$\begin{aligned}
(\mathcal{S}_k)_{new}&=\gcd(\mathcal{S}_0,\mathcal{S}_k)\\
(\mathcal{D}_k)_{new}&=\frac{(\mathcal{I}_{input})_k}{(\mathcal{S}_k)_{new}}\times\mathcal{D}_k,\quad k\in[1,N]\\
(\mathcal{I}_{output})_k&=\frac{(\mathcal{I}_{input})_k}{(\mathcal{S}_k)_{new}}\times\mathcal{S}_k
\end{aligned}$$

其中 $(\mathcal{I}_{input})_{k+1}=(\mathcal{I}_{output})_k$。归一化 $\mathcal{S}_0\equiv 1,\ \mathcal{I}_0\equiv 1$ 后得到式 (2)：

$$\begin{aligned}
(\mathcal{S}_k)_{new}&\equiv 1\\
(\mathcal{D}_k)_{new}&=\mathcal{D}_k\times\prod_{i}\mathcal{S}_i,\quad i\in\mathbf{P}
\end{aligned}$$

**七步推导：**

1. **要解决什么问题？** 时间展平后，每个新输入只让展平图增长 $\mathcal{S}_0$ 行；若某层原时间 stride 为 $\mathcal{S}_k\neq\mathcal{S}_0$，其输出行的"时间间隔"与输入不同步，直接在展平图上按原 stride 取数会取错行。
2. **出发点？** 展平图上"每行"对应一个原始终帧；第 $k$ 层的输出在展平图上以 $\mathcal{S}_k/\mathcal{S}_0$ 行的间隔排列，并且把来自 $\mathcal{S}_k/\gcd(\mathcal{S}_0,\mathcal{S}_k)$ 个不同相位的帧交错编织在一起。【推导】
3. **第一步变换依据：** 公共步长取最大公约数，$(\mathcal{S}_k)_{new}=\gcd(\mathcal{S}_0,\mathcal{S}_k)$，使变换后的层在展平图上每步只前进 $\gcd$ 行。
4. **第二步依据：** 输入中交错着 $(\mathcal{I}_{input})_k$ 个帧序列，本层属于其中一条；要在同一序列内跳过一行，需要在展平图上跳过 $(\mathcal{I}_{input})_k/(\mathcal{S}_k)_{new}$ 行，故 dilation 乘上这个因子。
5. **第三步依据：** 本层输出交错的帧数由输入交错数与本层 stride 共同决定：$(\mathcal{I}_{output})_k=(\mathcal{I}_{input})_k\,\mathcal{S}_k/(\mathcal{S}_k)_{new}$。
6. **传递关系：** 输出的交错数作为下一层的输入交错数，$(\mathcal{I}_{input})_{k+1}=(\mathcal{I}_{output})_k$。
7. **成立条件：** 所有层都是时间维上的滑窗算子；$\mathcal{S}_0$ 与各 $\mathcal{S}_k$ 为整数。归一化后 $(\mathcal{S}_k)_{new}\equiv 1$，dilation 变成"本层 dilation × 所有前驱层 stride 之积"。

**小规模数值（复现论文 Fig. 4 的结构）【推导】**：网络 Conv(s=1) → POOL-2(s=2) → Conv(s=1)，$\mathcal{S}_0=1$，$\mathcal{I}_0=1$。

| 层 | $\mathcal{S}_k$ | $\mathcal{D}_k$ | $(\mathcal{S}_k)_{new}=\gcd(1,\mathcal{S}_k)$ | $(\mathcal{I}_{input})_k$ | $(\mathcal{D}_k)_{new}=\mathcal{I}_{input}\cdot\mathcal{D}_k$ | $(\mathcal{I}_{output})_k=\mathcal{I}_{input}\cdot\mathcal{S}_k$ |
|---|---|---|---|---|---|---|
| Conv-1 | 1 | 1 | 1 | 1 | 1 | 1 |
| POOL-2 | 2 | 1 | 1 | 1 | 1 | 2 |
| Conv-3 | 1 | 1 | 1 | 2 | 2 | 2 |

验证式 (2)：Conv-3 的 $(\mathcal{D}_3)_{new}=1\times(1\times2)=2$，与表中一致。直观含义：POOL 之后，展平图上的输出行在两个"相位"之间交替（帧 1、2 → 一个序列，帧 3、4 → 另一个序列……论文 Fig. 4b 称帧 1 与 2 变为互斥、帧 1 与 3 保持重叠）；Conv-3 必须沿同一相位取数，所以每跳一行要隔 2 行。代码实现与此对应：`classes/stages/DepthFirstStage.py` 的 `causal_to_tcn_transform()` 逐层维护 `dy_factor`，遇到 $s_y\neq 1$ 的层就执行 `dy_factor *= sy_old / sy_ref`【代码，L285–L330】。

### 6.3 代价模型（教学版）

【原文 §IV】ACCO 的真实代价模型继承自 DeFiNES：给定 PE 架构与片上存储层次，对计算与数据搬运建模，存储能耗/延迟来自 CACTI。**论文正文没有给出显式的代价方程**，以下为本文为手算而建立的教学模型，结构与论文描述的四个观测量（计算量、片上 buffer、DRAM 访问、能耗）一一对应。【推演】

**(a) 计算量**：对时间 stride 全为 1 的 $N$ 层栈，末层输出 tile 高 $t_y$ 反向推导第 $j$ 层需要产出的行数

$$r_j=t_y+\sum_{i=j+1}^{N}\big(k_y^{(i)}-1\big),\qquad j=1,\dots,N$$

栈内 MAC 总数 $F=n\sum_j r_j\cdot W_j\cdot C_j\cdot k_x^{(j)}\cdot C_{in}^{(j)}$，其中 $W_j$、$C_j$ 为第 $j$ 层输出的空间宽度与通道数。

若第 $j+1$ 层的时间 stride 为 $s_y^{(j+1)}>1$，则它需要的第 $j$ 层输出行数为 $r_j=(r_{j+1}-1)\,s_y^{(j+1)}+k_y^{(j+1)}$，stride 为 1 时退化为上式【推演】。经式 (1) 变换后各层 stride 归一为 1 而 dilation 变为 $(\mathcal{D}_k)_{new}$，此时"需要的行数"要按 dilation 放大：$r_j=(r_{j+1}-1)\cdot 1+(\,(k_y^{(j+1)}-1)\,\mathcal{D}_{new}+1\,)$，这正是变换让时间关系显式化的好处——调度器只需处理统一的 stride-1 形式。

**(b) 片上 buffer 峰值**（整 tile 驻留的上界估计）：

$$B_{GB}^{peak}=\max_j\Big(B_{input\ rows}(r_1)+\sum_j B_{W_j}+B_{act,j}(r_j)+B_{out}(t_y)\Big)$$

**(c) DRAM 访问**：$B_{DRAM}=B_{in}+n\sum_j B_{W_j}+B_{out}+B_{interstack}$，其中 $B_{in}$ 取决于重叠输入行是缓存还是重读，$B_{interstack}$ 在 DRAM Skipping 成立时为 0。

**(d) 延迟与能耗**：串行模型 $T=F/P+B_{DRAM}/BW$；$E=F\,e_{mac}+B_{GB}\,e_{gb}+B_{DRAM}\,e_{dram}$，$B_{GB}$ 为 GB 读写总字节。

### 6.4 手算：DF 与 layer-first 的代价对比

**工作负载【推演】**：时间展平输入 $I$：$Y=8$（时间）、$X=6$（空间）、$C=1$，共 48 个元素。L1：3×3 卷积，stride 1，无填充，$C_{out}=2$ → $A$：$6\times4\times2=48$ 个元素，权重 18 个。L2：3×3 卷积，stride 1，无填充，$C_{out}=1$ → $O$：$4\times2\times1=8$ 个元素，权重 18 个。MAC：L1 $=48\times9=432$，L2 $=8\times18=144$，合计 576。

**硬件假设【推演】**：$P=8$ MAC/cycle，$BW=1$ B/cycle，GB 容量 128 B，8 bit 数据；$e_{mac}=1$，$e_{gb}=10$/B，$e_{dram}=100$/B（比值参照常见 SRAM/DRAM/MAC 能耗量级，绝对值不重要）。

**方案 LBL（逐层，中间结果往返 DRAM）**：L1 读输入 48 + 权重 18，写 $A$ 48 → 114 B；L2 读 $A$ 48 + 权重 18，写 $O$ 8 → 74 B。$B_{DRAM}=188$ B，GB 流量同为 188 B。$T=576/8+188=260$ cycle；$E=576+1880+18800=21256$。

**方案 DF 全融合，$t_y=4$（不切 tile，即 Fig. 5a 角落）**：若坚持把 $A$ 留在片上，$B_{GB}^{peak}=48+36+48+8=140$ B > 128 B，不可行 → 早停丢弃。若让 $A$ 走 DRAM，则与 LBL 完全相同。

**方案 DF 全融合，$t_y=2$（2 个 tile）**：每个 tile 需要 $A$ 的 $t_y+2=4$ 行（32 个元素）、$I$ 的 $t_y+4=6$ 行（36 B）。每 tile MAC $=4\cdot4\cdot2\cdot9+2\cdot2\cdot1\cdot18=288+72=360$；两个 tile 共 720（比 LBL 多 144，即 tile 1 重算 $A$ 的第 2、3 行）。$B_{GB}^{peak}=36+18+18+32+4=108$ B ≤ 128 B ✓。
- 不缓存输入：$B_{DRAM}=2\times36+2\times36+8=152$ B；GB 流量 $=72+72+8+2\times64=280$ B。$T=720/8+152=242$；$E=720+2800+15200=18720$。
- 缓存输入（tile 1 复用 tile 0 的第 2–5 行，24 B 已在 GB 中）：$B_{DRAM}=48+72+8=128$ B；GB 流量 $=48+72+8+128=256$ B。$T=90+128=218$；$E=720+2560+12800=16080$。

**方案 DF 全融合，$t_y=1$（4 个 tile）**：每 tile 需要 $A$ 3 行（24 个元素）、$I$ 5 行（30 B）；每 tile MAC $=24\times9+2\times18=252$，四个 tile 共 1008（多出 432，因为 $A$ 的第 2、3 行各被算 3 次，第 1、4 行各 2 次）。$B_{GB}^{peak}=30+36+24+2=92$ B。$B_{DRAM}=4\times30+4\times36+8=272$ B（比 LBL 还多！）；GB 流量 464 B。$T=126+272=398$；$E=1008+4640+27200=32848$。即便开启输入缓存（输入只读 48 B），$B_{DRAM}=200$ B、$T=326$、$E=24928$，仍全面劣于 LBL。

| 方案 | MAC | $B_{GB}^{peak}$ | $B_{DRAM}$ | GB 流量 | $T$（cycle） | $E$ | 相对 LBL |
|---|---|---|---|---|---|---|---|
| LBL | 576 | 114 B | 188 B | 188 B | 260 | 21256 | — |
| DF $t_y=4$ | 576 | 140 B ✗ | — | — | — | — | 早停 |
| DF $t_y=2$，不缓存 | 720 | 108 B | 152 B | 280 B | 242 | 18720 | $T$ −6.9%，$E$ −12.0% |
| DF $t_y=2$，缓存输入 | 720 | 108 B | 128 B | 256 B | 218 | 16080 | $T$ −16.2%，$E$ −24.3% |
| DF $t_y=1$ | 1008 | 92 B | 272 B | 464 B | 398 | 32848 | $T$ +53%，$E$ +54% |

**解读【推导】**：(1) tile 太小（$t_y=1$）时，权重被每个 tile 重读一次、重叠行被重算多次，两项开销压倒了"中间结果不落 DRAM"的收益——这正是论文 Fig. 5b 描述的"reduced intra-layer parallelism, poor weight data reuse"。(2) tile 太大（$t_y=4$）时片上放不下。(3) 最优点在中间，并且依赖硬件比例：若 $BW$ 更宽、$P$ 更小，DF 的优势会被重算吃掉；若 DRAM 能耗占比更高，DF 的优势会放大。(4) 实时模式（只算 $O$ 的最后一行）需要的 $A$ 为第 1–3 行、$I$ 为第 1–5 行：MAC $=3\cdot4\cdot2\cdot9+36=252$，DRAM 68 B，GB 峰值 92 B，$T=252/8+68=99.5$，$E=252+1640+6800=8692$——单步计算量降至 LBL 的 43.8%，这就是"因果复用"的直接收益。

<div class="f04-figb" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:13px;line-height:1.5;">
<style>
.f04-figb .f04-cap{font-weight:bold;margin-bottom:4px;}
.f04-figb .f04-legend{display:flex;flex-wrap:wrap;gap:4px 14px;margin:4px 0 10px;font-size:12px;}
.f04-figb .f04-legend span{display:inline-flex;align-items:center;gap:5px;}
.f04-figb .f04-sw{display:inline-block;width:14px;height:14px;border:1px solid #9e9e9e;border-radius:2px;font-style:normal;}
.f04-figb .f04-scroll{overflow-x:auto;}
.f04-figb .f04-panels{display:inline-flex;gap:12px;align-items:flex-start;padding-bottom:4px;}
.f04-figb .f04-panel{text-align:center;}
.f04-figb .f04-ptitle{font-size:12px;font-weight:bold;margin-bottom:6px;}
.f04-figb .f04-grid{display:grid;gap:3px;}
.f04-figb .f04-row{display:grid;gap:3px;grid-template-columns:26px repeat(6,34px);}
.f04-figb .f04-row.f04-ga{grid-template-columns:26px repeat(4,34px);}
.f04-figb .f04-row.f04-go{grid-template-columns:26px repeat(2,34px);}
.f04-figb .f04-row i{display:block;height:34px;line-height:34px;font-size:12px;text-align:center;border:1px solid #9e9e9e;border-radius:2px;background:#eceff1;color:#222;font-style:normal;}
.f04-figb .f04-row i.f04-rl{border:none;background:transparent;font-size:11px;color:#555;text-align:right;padding-right:3px;}
.f04-figb .f04-row.f04-t0 i:not(.f04-rl){background:#e3f2fd;}
.f04-figb .f04-row.f04-t1 i:not(.f04-rl){background:#ffe082;}
.f04-figb .f04-row.f04-ov i:not(.f04-rl){background:#c8e6c9;}
.f04-figb .f04-row.f04-rc i:not(.f04-rl){background:#ef9a9a;}
.f04-figb .f04-arrow{align-self:center;text-align:center;font-size:18px;color:#555;padding:0 2px;}
.f04-figb .f04-arrow small{display:block;font-size:11px;color:#222;line-height:1.3;}
.f04-figb .f04-note{font-size:11px;color:#444;margin-top:5px;max-width:250px;}
.f04-figb .f04-gb{margin-top:10px;font-size:12px;}
.f04-figb .f04-bar{display:flex;width:100%;max-width:440px;height:22px;border:1px solid #9e9e9e;border-radius:3px;overflow:hidden;margin-top:4px;}
.f04-figb .f04-bar i{display:block;height:100%;font-style:normal;font-size:11px;line-height:22px;text-align:center;color:#222;}
.f04-figb .f04-take{margin-top:10px;font-size:12px;color:#333;}
</style>
<div class="f04-cap">图 B（§6.4）：DF 全融合 t_y=2 —— 两个 tile 沿时间轴 Y 滑窗，重叠的 A 行被重算、重叠的 I 行留在 GB 复用（行号从 0 起，与正文一致）</div>
<div class="f04-legend"><span><i class="f04-sw" style="background:#e3f2fd"></i>仅 tile 0 需要</span><span><i class="f04-sw" style="background:#ffe082"></i>仅 tile 1 需要</span><span><i class="f04-sw" style="background:#ef9a9a"></i>重叠 A 行：tile 1 重算（多 144 次 MAC）</span><span><i class="f04-sw" style="background:#c8e6c9"></i>重叠 I 行：已在 GB，tile 1 直接复用（24 B）</span></div>
<div class="f04-scroll"><div class="f04-panels">
<div class="f04-panel"><div class="f04-ptitle">输入 I：8 行 × 6 列（每行 6 B）</div><div class="f04-grid">
<div class="f04-row f04-t0"><i class="f04-rl">行 0</i><i></i><i></i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-t0"><i class="f04-rl">行 1</i><i></i><i></i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-ov"><i class="f04-rl">行 2</i><i></i><i></i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-ov"><i class="f04-rl">行 3</i><i></i><i></i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-ov"><i class="f04-rl">行 4</i><i></i><i></i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-ov"><i class="f04-rl">行 5</i><i></i><i></i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-t1"><i class="f04-rl">行 6</i><i></i><i></i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-t1"><i class="f04-rl">行 7</i><i></i><i></i><i></i><i></i><i></i><i></i></div>
</div><div class="f04-note">tile 0 读行 0–5（36 B）；tile 1 读行 2–7，其中行 2–5 共 24 B 已在 GB，开缓存时不重读</div></div>
<div class="f04-arrow">→<small>L1 3×3<br/>W1 18 B<br/>每 tile 读一遍</small></div>
<div class="f04-panel"><div class="f04-ptitle">L1 输出 A：6 行 × 4 列 × 2 通道（每行 8 B）</div><div class="f04-grid">
<div class="f04-row f04-ga f04-t0"><i class="f04-rl">行 0</i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-ga f04-t0"><i class="f04-rl">行 1</i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-ga f04-rc"><i class="f04-rl">行 2</i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-ga f04-rc"><i class="f04-rl">行 3</i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-ga f04-t1"><i class="f04-rl">行 4</i><i></i><i></i><i></i><i></i></div>
<div class="f04-row f04-ga f04-t1"><i class="f04-rl">行 5</i><i></i><i></i><i></i><i></i></div>
</div><div class="f04-note">tile 0 产行 0–3，tile 1 产行 2–5；行 2–3 被重算（+144 MAC），但 A 全程留在片上、不写 DRAM</div></div>
<div class="f04-arrow">→<small>L2 3×3<br/>W2 18 B<br/>每 tile 读一遍</small></div>
<div class="f04-panel"><div class="f04-ptitle">L2 输出 O：4 行 × 2 列（每行 2 B）</div><div class="f04-grid">
<div class="f04-row f04-go f04-t0"><i class="f04-rl">行 0</i><i></i><i></i></div>
<div class="f04-row f04-go f04-t0"><i class="f04-rl">行 1</i><i></i><i></i></div>
<div class="f04-row f04-go f04-t1"><i class="f04-rl">行 2</i><i></i><i></i></div>
<div class="f04-row f04-go f04-t1"><i class="f04-rl">行 3</i><i></i><i></i></div>
</div><div class="f04-note">tile 0 → 行 0–1，tile 1 → 行 2–3；输出写 DRAM 共 8 B</div></div>
</div></div>
<div class="f04-gb">单个 tile 的片上峰值（全融合，t_y=2）：I 36 B + W1 18 B + W2 18 B + A 32 B + O 4 B = 108 B（GB 容量 128 B）<div class="f04-bar"><i style="width:28.1%;background:#e3f2fd">I 36</i><i style="width:14.1%;background:#ffe082">18</i><i style="width:14.1%;background:#ffe082">18</i><i style="width:25%;background:#ef9a9a">A 32</i><i style="width:3.1%;background:#c8e6c9"></i><i style="width:15.6%;background:#eceff1">余量</i></div></div>
<div class="f04-take">看这张图要抓住的一点：DF 的收益来自让 A 不落 DRAM（省掉 LBL 中 A 的 48 B 写 + 48 B 读）；代价是红色重叠行被重算、权重被每个 tile 重读一遍（多 36 B）——tile 越小（t_y=1），红色与重读的占比越大，直至全面劣于 LBL。</div>
</div>

**边界条件与数值稳定性【推演】**：$t_y$ 必须整除 $OY$（否则最后一个 tile 更小）；$k_y^{(i)}=1$ 的层（如 1×1 卷积）不引入额外行；时间 stride 不为 1 时 $r_j$ 的推导要按式 (1) 的 dilation 改写，手算中未展开。该模型为确定性解析式，无数值稳定性问题。

## 7. 算法执行流程

### 7.1 整体流程

【原文 §IV、Fig. 6】ACCO 在 DeFiNES 之上增加了四个阶段：a) tile 探索，b) 层融合探索，c) ST-CNN 变换，d) 子栈间数据传输优化；每个融合后的 DF 子栈调用 DeFiNES 做栈内 DSE；一个早停模块阻止探索"激活 tile 放不进片上存储"的调度；最后把所有子栈的评估结果汇聚为端到端代价。

### 7.2 模块拆解

1. **变换模块**【代码 `causal_to_tcn_transform()`】：按拓扑序遍历，逐层累积 `dy_factor`；`dry_run=True` 时只计算变换后各层的输出尺寸并求和（`_sum_bits`），与片上 L1/L2 容量比较并打印溢出提示【代码 `DepthFirstStage.run()`，L654–L690】。
2. **切分候选枚举**【代码 `DepthFirstStage.run()`，L590–L646】：以显式切点 `df_stack_cuts` 为基础，再叠加至多 `df_tcn_substack_cut_max` 个自动切点，用 `itertools.combinations` 枚举；剔除穿过残差分支且不在多输出节点结束的非法切分（代码注释承认该检查"not exhaustive"）。
3. **tile 反向推导**【代码 `backpropagate_tilesize()`，L129】：从末层输出 tile 尺寸反推各层需要的输入行数（对应 §6.3 的 $r_j$）。
4. **早停与缓存判定**【代码 `get_largest_alive_size()`，L58；`determine_caching_for_tilesize()`，L1198】：计算最大同时活跃数据量，决定重叠数据能否驻留以及驻留在哪一级存储。
5. **子栈内 DSE**：DeFiNES 的 `SpatialMappingGeneratorStage` → `LomaStage`（时间映射与内存分配）→ `ZigZagCostModelStage`（代价）【代码 主脚本 import 列表】。【推导，据 ZigZag/DeFiNES 一脉的命名】"空间映射"决定卷积的哪些循环维度展开到 PE 阵列的哪个方向（受加速器固定空间展开约束）；"时间映射"决定其余循环维度在各存储层级的分块与顺序；"内存分配"决定每个操作数（I/W/O）驻留在哪一级存储。三者共同决定每一级存储的读写量与 PE 利用率，再由 CACTI 给出的存储能耗/延迟与 MAC 能耗合成子栈代价。ACCO 不改这部分，只是把变换后的子栈与 tile 边界喂给它，并在外层做切分、缓存与早停。
6. **端到端聚合**：`explore_pickle_compile_readings.py` 把每个子栈的代价整理成帧级/层级/总开销报告；`explore_pickle_hierarchy_cache_allocation.py` 在整网范围选择最佳策略与缓存分配【仓库 README 步骤 2、3】。主脚本会为每个场景输出形如 `{tile_x}_{tile_y}_{hc}_{vc}_{cuts}.pkl` 的结果文件，已存在则跳过，便于断点续跑【代码 主脚本 L120–L127】。

### 7.3 伪代码

```text
ACCO_DSE(workload W, accelerator H, objective ∈ {LAT, ENE, EDP}):
  # 1. 工作负载变换（§III-B，式 (1)/(2)）
  W' ← ST_CNN_transform(W)               # 所有层 (S_k)_new ← gcd(S_0,S_k)，(D_k)_new ← D_k·∏S_i
  best ← ∅;  pareto ← ∅
  # 2. 枚举层融合切分（含"不切"与至多 df_tcn_substack_cut_max 个额外切点），剔除非法切分
  for cut in valid_cuts(W'):
    # 3. 枚举 tile 尺寸与缓存开关（df_x_tilesizes / df_y_tilesizes / df_caching_list）
    for (t_x, t_y) in tile_sizes:
      for cache_xy in {(F,F),(T,F),(F,T)}:
        cost ← 0; feasible ← True
        for sub in sub_stacks(W', cut):
          # 4. 由末层输出 tile 反向推导各层所需输入行
          rows ← backpropagate_tilesize(sub, t_x, t_y, cache_xy)
          # 5. 早停：活跃数据峰值超过片上容量 → 放弃该组合
          if peak_alive_bits(rows, H) > H.onchip_capacity:
            feasible ← False; break
          # 6. 子栈内 DSE（DeFiNES：空间映射 + 时间映射 + 内存分配 → 延迟/能耗）
          cost ← cost + DeFiNES_DSE(sub, rows, H, objective)
        if not feasible: continue
        # 7. 子栈间传输：中间结果能驻留 GB 则跳过 DRAM（DS）
        cost ← cost + inter_substack_transfer(cut, H, skip_dram = fits_GB(rows))
        if cost dominates best: best ← (cut, t_x, t_y, cache_xy, cost)
        pareto ← pareto_update(pareto, cost)
  return best (或 pareto)
```

### 7.4 最小非平凡例子完整手推

沿用 §6.4 的 2 层网络与 128 B 的 GB，目标为 Best-LAT【推演】。

**第 0 步：变换。** 所有层时间 stride 为 1，$\mathcal{S}_0=1$，式 (2) 给出所有 $(\mathcal{D}_k)_{new}=1$，网络不变。

**第 1 步：候选枚举。** 切分候选：{不切} ∪ {在 L1 后切一刀}（2 层网络最多 2 个子栈）。tile 候选：$t_y\in\{1,2,4\}$（$t_x=2$ 为输出全宽）。缓存候选：{时间方向缓存开/关}。共 $1\times3\times2+1\times1\times2=8$ 个组合；切一刀等价于 LBL（两个单层子栈，中间结果必须经 DRAM），只有缓存开关有意义。

**第 2 步：反向推导。** $t_y=4$：L2 需 4 行，L1 需 6 行，输入需 8 行。$t_y=2$：L2 需 2 行，L1 需 4 行，输入需 6 行。$t_y=1$：L2 需 1 行，L1 需 3 行，输入需 5 行。

**第 3 步：早停。** $t_y=4$ 全融合：$B_{GB}^{peak}=140>128$ → 丢弃两种缓存设置。其余组合的峰值分别为 108 B（$t_y=2$）与 92 B（$t_y=1$），通过。

**第 4 步：代价评估。** 对通过早停的 6 个组合计算 §6.4 表中的 $(T,E)$。

**第 5 步：选择。** Best-LAT：$t_y=2$ + 时间方向缓存，$T=218$（LBL 为 260，$t_y=1$ 为 398）。Best-ENE 同为该组合，$E=16080$。本例中它同时支配其他所有点，Pareto 前沿只有一个点；【推导】在真实加速器上，空间映射利用率、GB 能耗与权重体量会使不同 tile 尺寸各有所长，前沿会呈现多个点（论文 Fig. 8、Fig. 9 即如此）。

**被淘汰的方案及原因**：$t_y=4$（片上放不下）；$t_y=1$（权重重读与重算占主导）；切一刀（中间结果必走 DRAM，等于 LBL）；无缓存 $t_y=2$（多读 24 B 输入，延迟与能耗都略差）。

<div class="f04-figc" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:13px;line-height:1.5;">
<style>
.f04-figc .f04-cap{font-weight:bold;margin-bottom:8px;}
.f04-figc .f04-steps{display:flex;gap:10px;overflow-x:auto;padding-bottom:6px;}
.f04-figc .f04-step{flex:0 0 215px;background:#fff;border:1px solid #e0e0e0;border-top:3px solid #1565c0;border-radius:6px;padding:8px 10px;font-size:12px;line-height:1.5;}
.f04-figc .f04-step b{display:block;font-size:12px;color:#1565c0;margin-bottom:3px;}
.f04-figc .f04-step.f04-stop{border-top-color:#ef9a9a;}
.f04-figc .f04-step.f04-stop b{color:#c62828;}
.f04-figc .f04-step.f04-win{border-top-color:#43a047;background:#c8e6c9;}
.f04-figc .f04-step.f04-win b{color:#2e7d32;}
.f04-figc .f04-step.f04-eval{border-top-color:#f9a825;}
.f04-figc .f04-step.f04-eval b{color:#f57f17;}
.f04-figc .f04-tag{display:inline-block;padding:0 6px;border-radius:3px;font-size:11px;border:1px solid #9e9e9e;background:#eceff1;margin-right:3px;}
.f04-figc .f04-tw{overflow-x:auto;}
.f04-figc table{border-collapse:collapse;margin-top:10px;font-size:12px;min-width:600px;}
.f04-figc th,.f04-figc td{border:1px solid #e0e0e0;padding:4px 8px;text-align:center;white-space:nowrap;color:#222;}
.f04-figc th{background:#eceff1;font-weight:bold;}
.f04-figc .f04-drop{background:#eceff1;color:#78909c;}
.f04-figc .f04-lose{background:#ffe082;}
.f04-figc .f04-best{background:#c8e6c9;font-weight:bold;}
.f04-figc .f04-take{margin-top:10px;font-size:12px;color:#333;}
</style>
<div class="f04-cap">图 C（§7.4）：手推 ACCO 搜索流程——8 个候选 → 反向推导 → 早停 → 代价评估 → 选最优（数字与 §6.4 / §7.4 正文一致）</div>
<div class="f04-steps">
<div class="f04-step"><b>第 0 步 · 变换</b>所有层时间 stride 为 1，S₀ = 1，式 (2) 给出所有 (D_k)_new = 1 → 网络不变。</div>
<div class="f04-step"><b>第 1 步 · 候选枚举</b>切分 {不切, L1 后切一刀} × tile t_y ∈ {1, 2, 4} × 时间缓存 {开, 关}<br/>= 1×3×2 + 1×1×2 = <b>8 个组合</b></div>
<div class="f04-step"><b>第 2 步 · 反向推导</b>由末层 tile 反推各层所需行数（L2 / L1 / 输入）：<br/><span class="f04-tag">t_y=4</span>4 / 6 / 8 行<br/><span class="f04-tag">t_y=2</span>2 / 4 / 6 行<br/><span class="f04-tag">t_y=1</span>1 / 3 / 5 行</div>
<div class="f04-step f04-stop"><b>第 3 步 · 早停</b><span class="f04-tag">t_y=4 全融合</span>峰值 140 B &gt; 128 B → 丢弃 2 个缓存设置<br/><span class="f04-tag">t_y=2</span>108 B ✓ 通过<br/><span class="f04-tag">t_y=1</span>92 B ✓ 通过</div>
<div class="f04-step f04-eval"><b>第 4 步 · 代价评估</b>对通过早停的 6 个组合计算 §6.4 表中的 (T, E)（串行模型 T = F/P + B_DRAM/BW）。</div>
<div class="f04-step f04-win"><b>第 5 步 · 选择</b>Best-LAT：t_y=2 + 时间方向缓存，T = 218（LBL 260，t_y=1 为 398）；Best-ENE 同一组合，E = 16080。本例它支配所有其他点，Pareto 前沿只有 1 个点。</div>
</div>
<div class="f04-tw"><table>
<tr><th>#</th><th>切分</th><th>t_y</th><th>时间缓存</th><th>片上峰值</th><th>T（cycle）</th><th>E</th><th>结局与原因</th></tr>
<tr class="f04-drop"><td>1</td><td>不切</td><td>4</td><td>关</td><td>140 B ✗</td><td>—</td><td>—</td><td>早停：片上放不下</td></tr>
<tr class="f04-drop"><td>2</td><td>不切</td><td>4</td><td>开</td><td>140 B ✗</td><td>—</td><td>—</td><td>早停：片上放不下</td></tr>
<tr class="f04-lose"><td>3</td><td>不切</td><td>2</td><td>关</td><td>108 B</td><td>242</td><td>18720</td><td>落选：多读 24 B 输入</td></tr>
<tr class="f04-best"><td>4</td><td>不切</td><td>2</td><td>开</td><td>108 B</td><td>218</td><td>16080</td><td>★ Best-LAT / Best-ENE</td></tr>
<tr class="f04-lose"><td>5</td><td>不切</td><td>1</td><td>关</td><td>92 B</td><td>398</td><td>32848</td><td>落选：权重重读与重算占主导</td></tr>
<tr class="f04-lose"><td>6</td><td>不切</td><td>1</td><td>开</td><td>92 B</td><td>326</td><td>24928</td><td>落选：同上，仍全面劣于 LBL</td></tr>
<tr class="f04-lose"><td>7</td><td>L1 后切一刀</td><td>—</td><td>关</td><td>—</td><td>260（= LBL）</td><td>21256</td><td>落选：中间结果必走 DRAM</td></tr>
<tr class="f04-lose"><td>8</td><td>L1 后切一刀</td><td>—</td><td>开</td><td>—</td><td>260（= LBL）</td><td>21256</td><td>落选：同上</td></tr>
</table></div>
<div class="f04-take">看这张图要抓住的一点：8 个候选里 2 个被早停、6 个进入代价评估；最优解不在"tile 最大"也不在"tile 最小"，而在片上放得下且重算 / 重读最少的中间点——t_y=2 + 时间方向缓存。</div>
</div>

## 8. 深入工程实现

**说明**：以下目录与函数名来自 GitHub 仓库 `KULeuven-MICAS/ACCO` 的 main 分支文件树与本文实际阅读的片段（主脚本 `DfStackCutAndXform_mp_misc.py`、`classes/stages/DepthFirstStage.py` 的部分函数）；未逐行阅读全部源码，其余为【推演】的阅读建议。

| 维度 | 论文/代码中的做法 |
|---|---|
| 数据布局 | 时间展平特征图：$X$ 为空间维、$Y$ 为时间维，行主序【原文 §III】。变换后各层以 dilation 在 $Y$ 维取数【代码 `causal_to_tcn_transform()`】 |
| 循环结构 | 以末层输出 tile 为根反向推导各层循环边界；`backpropagate_tilesize()` 修正各层 `loop_dim_size`【代码 L129】 |
| 内存层次 | 加速器建模为多级存储（LB/GB/DRAM），操作数 I/W/O 各有存储层次，`mh.get_memory_levels('O')[-2]` 取片上 L2 容量做溢出判断【代码 L651–L653】 |
| 数据搬运 | 子栈间中间结果默认经 DRAM；DS 成立时驻留 GB【原文 §V-B3】 |
| 数据复用 | 时间维因果复用（历史中间结果）+ 空间维 DF 复用（tile 内就地消费）+ 跨 tile 缓存开关 `df_caching_list`【代码 主脚本】 |
| 调度 | 子栈切分 × tile 尺寸 × 缓存方式的笛卡尔积，按目标（energy / latency）择优【代码 主脚本 `opt_strategy_list`】 |
| 并行 | 硬件空间展开固定；DSE 本身用 `multiprocessing.Pool`（最多 32 进程）并行评估场景【代码 主脚本】 |
| 编译实现 | 基于 Stage 的流水线：`DfStackCutAndXform` → `DfStackCutIfWeightsOverflowStage` → `DepthFirstStage` → `SpatialMappingConversionStage` → `LomaStage`/`SalsaStage` → `ZigZagCostModelStage` → `ReduceStages`（`MinimalEnergyStage`/`MinimalLatencyStage`）→ `DumpStage`【代码 主脚本 import 列表】 |
| 正确性 | 依赖式 (1) 的等价变换；代码对残差切分有 `DFMultiOutputVilation` 检查但注释标注不完整；仓库未提供数值等价性测试的说明（本文未在仓库中找到）【不确定】 |

**如何阅读与复现**【推演】：(1) 先读 `inputs/WL/Meta_prototype/workload_stftCNN.py` 类的工作负载定义，理解层的 `pr_scaling_factors`（如 `IY` 维对 `oy`/`fy` 的 stride/dilation 因子）；硬件定义在 `inputs/HW/` 下，带 `_DF` 后缀的文件（如 `Meta_prototype_DF.py`、`Edge_TPU_like_DF.py`、`Tesla_NPU_like_DF.py`）是 DF 调度用的加速器模型，仓库中还有一个 `Ascend_like.py`，但论文实验未使用它；(2) 读 `causal_to_tcn_transform()` 对照式 (1)；(3) 读 `DepthFirstStage.run()` 的切分枚举与早停，注意 `DfStackCutIfWeightsOverflowStage`（`classes/stages/`）先按入度/出度把网络划成"不可分割单元"（分支汇合之间的层序列），累加各单元的权重比特数，一旦超过权重所在片上存储层的容量就插入切分点；若单个单元的权重本身超限，则对该单元每层之后都切分（代码注释自嘲为"still an ugly patch"）——这与 §V-D 中 ResNet 第 18 层以后的现象直接对应；(4) 按 README 三步运行：`DfStackCutAndXform_mp_misc.py` 生成代价集合（.pkl），`explore_pickle_compile_readings.py` 汇总，`explore_pickle_hierarchy_cache_allocation.py` 做整网选择。需要 conda 环境 `ACCOenv`（由 `environment.yml` 创建）与 CACTI 编译。

**教学实现**（对应 §6.4 手算，非生产级）【推演】：

```python
def df_tile_cost(t_y, cache_input, GB=128, P=8, BW=1, e_mac=1, e_gb=10, e_dram=100):
    """2 层 ST-CNN：I 8x6x1 -> L1 3x3 C=2 -> A 6x4x2 -> L2 3x3 C=1 -> O 4x2x1"""
    n = 4 // t_y
    rows_A, rows_I = t_y + 2, t_y + 4            # 反向推导：A 需 t_y+2 行，I 需 t_y+4 行
    macs = n * (rows_A * 4 * 2 * 9 + t_y * 2 * 1 * 18)
    gb_peak = rows_I * 6 + 18 + 18 + rows_A * 4 * 2 + t_y * 2
    if gb_peak > GB:
        return None                              # 早停
    in_bytes = 48 if cache_input else n * rows_I * 6
    dram = in_bytes + n * 36 + 8
    gb = in_bytes + n * 36 + 8 + 2 * n * rows_A * 4 * 2
    return dict(macs=macs, dram=dram, gb_peak=gb_peak,
                T=macs / P + dram / BW, E=macs * e_mac + gb * e_gb + dram * e_dram)
```

## 9. 性能模型与收益来源

【推导】按指南的理想模型：$T_{compute}=F/P_{effective}$，$T_{memory}=Q/BW_{effective}$。完全串行时 $T\approx T_{compute}+T_{memory}$；理想充分重叠时 $T\approx\max(T_{compute},T_{memory})$。真实执行还要加上流水线启动/排空、依赖等待、共享资源争用、DMA 启动与同步开销。本文 §6 的手算用的是串行模型；论文的 DeFiNES 代价模型对每一级存储与计算分别建模后相加，更接近串行假设，因此**不能**把其结果当作实测延迟。

**收益的因果链**【推导，结合原文 §V】：
1. 时间维（因果变换）：只算新行影响的输出 → MAC 与输入读取按复用比例下降；代价是需要缓存历史中间结果，并行度下降。
2. 空间维（DF + 时空 tile）：中间激活不落 DRAM → $Q$ 下降；代价是重叠行重算/重读与权重按 tile 重读。
3. 融合范围 + DS：切浅减少活跃数据，让中间结果留在 GB → 子栈间 $Q$ 进一步下降。
4. 三者相互牵制，所以必须搜索。Fig. 7 显示 tile 从小到大时延迟与能耗先改善约 8× / 6× 后饱和，$(64,64)$ 反而恶化 40%（LB 溢出）【原文 §V-B1】；切分子栈让 Peak I+O+Cache 平均下降 20.5%【原文 §V-B2】。

**三类收益的量级对比【推导，据 §10 表】**：在同一个时间展平工作负载上，ACCO 的空间 DSE 相对基本 DF 延迟再降 14.3%、能耗再降 24.2%（Fig. 9），相对 DeFiNES 的 Pareto 前沿推进 16%–22%（Fig. 10）——这是"少搬"这一层的边际收益。而因果变换让同一网络相对无因果感知的空间 DF 方案快 15–23×（Fig. 11）——这是"少算"这一层的收益。两者相差一个数量级，说明在端侧时空工作负载上，**消除帧间冗余计算是主项，层融合与 tiling 是在剩余计算上做二次优化**；ACCO 的价值在于证明二次优化与主项并不冲突，并且能自动找到两者的组合点。这也解释了为什么论文要单独报告两组数字（8.4× 与约 20%）而不是只报一个总和。

<svg class="f04-figd" viewBox="0 0 680 274" xmlns="http://www.w3.org/2000/svg" style="display:block;width:100%;max-width:680px;height:auto;background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;margin:16px 0;">
<text x="14" y="20" font-size="13" font-weight="bold" fill="#222">图 D（§6.4 / §9）：2 层 ST-CNN 手算——LBL vs DF 的计算量 / 片上峰值 / DRAM 字节 / 能耗（数字取自 §6.4 表）</text>
<rect x="14" y="30" width="12" height="12" fill="#eceff1" stroke="#9e9e9e"/><text x="30" y="40" font-size="11" fill="#222">LBL 逐层（A 往返 DRAM）</text>
<rect x="190" y="30" width="12" height="12" fill="#c8e6c9" stroke="#9e9e9e"/><text x="206" y="40" font-size="11" fill="#222">DF t_y=2 + 缓存输入（最优）</text>
<rect x="390" y="30" width="12" height="12" fill="#ffe082" stroke="#9e9e9e"/><text x="406" y="40" font-size="11" fill="#222">DF t_y=1（tile 太小）</text>
<text x="90" y="58" font-size="12" font-weight="bold" fill="#222" text-anchor="middle">MAC 总数（次）</text>
<text x="258" y="58" font-size="12" font-weight="bold" fill="#222" text-anchor="middle">片上峰值（B）</text>
<text x="426" y="58" font-size="12" font-weight="bold" fill="#222" text-anchor="middle">DRAM 读写字节（B）</text>
<text x="594" y="58" font-size="12" font-weight="bold" fill="#222" text-anchor="middle">能耗 E（归一化）</text>
<rect x="26" y="130.7" width="40" height="74.3" fill="#eceff1" stroke="#9e9e9e"/><text x="46" y="125" font-size="11" fill="#222" text-anchor="middle">576</text>
<rect x="70" y="112.1" width="40" height="92.9" fill="#c8e6c9" stroke="#9e9e9e"/><text x="90" y="107" font-size="11" fill="#222" text-anchor="middle">720</text>
<rect x="114" y="75" width="40" height="130" fill="#ffe082" stroke="#9e9e9e"/><text x="134" y="70" font-size="11" fill="#222" text-anchor="middle">1008</text>
<line x1="186" y1="75" x2="344" y2="75" stroke="#ef9a9a" stroke-dasharray="4,3"/><text x="344" y="71" font-size="10" fill="#c62828" text-anchor="end">GB 容量 128 B</text>
<rect x="194" y="89.2" width="40" height="115.8" fill="#eceff1" stroke="#9e9e9e"/><text x="214" y="84" font-size="11" fill="#222" text-anchor="middle">114</text>
<rect x="238" y="95.3" width="40" height="109.7" fill="#c8e6c9" stroke="#9e9e9e"/><text x="258" y="90" font-size="11" fill="#222" text-anchor="middle">108</text>
<rect x="282" y="111.6" width="40" height="93.4" fill="#ffe082" stroke="#9e9e9e"/><text x="302" y="106" font-size="11" fill="#222" text-anchor="middle">92</text>
<rect x="362" y="115.1" width="40" height="89.9" fill="#eceff1" stroke="#9e9e9e"/><text x="382" y="110" font-size="11" fill="#222" text-anchor="middle">188</text>
<rect x="406" y="143.8" width="40" height="61.2" fill="#c8e6c9" stroke="#9e9e9e"/><text x="426" y="139" font-size="11" fill="#222" text-anchor="middle">128</text>
<rect x="450" y="75" width="40" height="130" fill="#ffe082" stroke="#9e9e9e"/><text x="470" y="70" font-size="11" fill="#222" text-anchor="middle">272</text>
<rect x="530" y="120.9" width="40" height="84.1" fill="#eceff1" stroke="#9e9e9e"/><text x="550" y="116" font-size="11" fill="#222" text-anchor="middle">21256</text>
<rect x="574" y="141.4" width="40" height="63.6" fill="#c8e6c9" stroke="#9e9e9e"/><text x="594" y="136" font-size="11" fill="#222" text-anchor="middle">16080</text>
<rect x="618" y="75" width="40" height="130" fill="#ffe082" stroke="#9e9e9e"/><text x="638" y="70" font-size="11" fill="#222" text-anchor="middle">32848</text>
<line x1="14" y1="205" x2="666" y2="205" stroke="#9e9e9e"/>
<text x="46" y="221" font-size="11" fill="#222" text-anchor="middle">LBL</text><text x="90" y="221" font-size="11" fill="#222" text-anchor="middle">DF t_y=2</text><text x="134" y="221" font-size="11" fill="#222" text-anchor="middle">DF t_y=1</text>
<text x="214" y="221" font-size="11" fill="#222" text-anchor="middle">LBL</text><text x="258" y="221" font-size="11" fill="#222" text-anchor="middle">DF t_y=2</text><text x="302" y="221" font-size="11" fill="#222" text-anchor="middle">DF t_y=1</text>
<text x="382" y="221" font-size="11" fill="#222" text-anchor="middle">LBL</text><text x="426" y="221" font-size="11" fill="#222" text-anchor="middle">DF t_y=2</text><text x="470" y="221" font-size="11" fill="#222" text-anchor="middle">DF t_y=1</text>
<text x="550" y="221" font-size="11" fill="#222" text-anchor="middle">LBL</text><text x="594" y="221" font-size="11" fill="#222" text-anchor="middle">DF t_y=2</text><text x="638" y="221" font-size="11" fill="#222" text-anchor="middle">DF t_y=1</text>
<text x="14" y="240" font-size="11" fill="#333">看这张图要抓住的一点：DF t_y=2 多算 144 次 MAC（重算重叠行），</text>
<text x="14" y="255" font-size="11" fill="#333">换来 DRAM 字节 188→128 B、能耗 21256→16080、延迟 260→218 cycle；</text>
<text x="14" y="270" font-size="11" fill="#333">t_y=1 重算与权重重读失控（DRAM 272 B），全面劣于 LBL；t_y=4 需片上 140 B，超过 128 B 被早停。</text>
</svg>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 消融：tile 探索（Fig. 7，§V-B1） | batch 模式 STFT-CNN；Meta-Edge（1024 MAC、2 MiB GB）；7 种时空 tile × 3 种切分 | 同一网络的小 tile | 延迟约 8×、能耗约 6× 改善后在 tile (16,16) 饱和；tile (64,64) 能耗 +40% | tile 增大提升并行度，但受片上容量约束 | 仅一个网络、一个加速器；解析模型 |
| 消融：层融合探索（§V-B2） | 同上 | 不切分 | Peak I+O+Cache 平均 −20.5% | 切分子栈减少活跃数据 | 子栈间 DRAM 传输会抵消收益 |
| 消融：DRAM Skipping（§V-B3） | 同上，tile < (32,32) | DeFiNES 默认经 DRAM 同步 | 延迟/能耗额外节省（Fig. 7b、7c 阴影） | 中间结果驻留 GB 可行 | 依赖 GB 容量 |
| 联合 DSE（Fig. 8，§V-C） | 同上，最多 3 个子栈 | Fig. 7 的最佳参考点 | Pareto 前沿前推 3.3%（Best-LAT）、4.1%（Best-EDP） | 完整 DSE 优于单项最优的组合 | 改善幅度小 |
| 三种加速器联合 DSE（Fig. 9，§V-C） | Meta、Edge TPU、Tesla NPU 模型；batch STFT-CNN | 基本 DF；LBL | 相对 DF：延迟 −14.3%、能耗 −24.2%；相对 LBL：−30.6%、−73.3% | ACCO 调度跨架构有效 | 平均值，未给方差 |
| 对比 DeFiNES（Fig. 10，§V-D） | TPU-Edge；STFT-CNN、MobileNet-1.0、ResNet | DeFiNES 最优 | Best-EDP 下延迟 −22%、能耗 −16.2%（前两个网络）；ResNet 几乎相同 | 新维度确实找到新的 Pareto 角落 | 权重主导的网络无收益 |
| 实时模式对比（Fig. 11，§V-E） | Meta-Edge、TPU-Edge；STFT-CNN、MobileNet-0.5 | DNNVM、DeFiNES（Baseline 模式）；TCN（实时模式） | STFT-CNN：22.9× 快、51.5× 省能；MobileNet-0.5：15.1×、23.2×；对 TCN（MobileNet-0.5）：2.4× 延迟、3.5× 能耗 | 因果变换 + 空间 DSE 联合收益最大 | 对比口径不对等（见下） |

**三个头条数字的基线核对【推导】**：
- **8.4× EDP**：摘要与 §VI 说明基线是"fixed dilated causal conversion"，即 TCN 式的固定膨胀因果转换。§V-E 给出 MobileNet-0.5 上相对 TCN 的 2.4× 延迟与 3.5× 能耗，二者相乘 $2.4\times3.5=8.4$，与头条数字吻合；论文未明说这一推导，本文判断 8.4× 来自 MobileNet-0.5 对 TCN 的 EDP。
- **19× 加速 / 37× 能效**：基线是"single spatial DF schemes"，即 DNNVM 与 DeFiNES 在原始 ST-CNN 帧（Baseline 模式）上的最优结果，硬件为 Meta-Edge 与 TPU-Edge。STFT-CNN 与 MobileNet-0.5 的平均值 $\approx(22.9+15.1)/2=19.0$、$(51.5+23.2)/2=37.35$，与头条一致。
- **约 20% 对 SotA DF 工具链**：基线是 DeFiNES，Best-EDP 下延迟 22%、能耗 16.2%（§V-D）。

**公平性与口径分析**：
- Fig. 11 的对比是"有因果感知"对"无因果感知"，而非调度器对调度器；DNNVM 与 DeFiNES 并非为时空工作负载设计（表 IV）。同口径的调度器比较应看 Fig. 10。
- 精度：因果变换是等价变换，不涉及重训练或量化误差；论文未报告数值等价性的实测验证。
- 硬件归一化（1024 MAC、2 MiB GB）使三种架构可比，但也抹平了真实差异。
- **不一致之处**：§V-A 写全局缓冲 2 MiB，§V-B3 写"within the size of Global Buffer (1 MiB)"；Fig. 11 标题引用 DeFiNES 为 [26] 而正文为 [17]【原文】。本文按 2 MiB 理解，标注为不确定。
- 消融覆盖了 TE、LFE、DS 三项，但 Fig. 7–11 的具体数据点在 HTML 版中不可读取，本文只核对正文给出的数字。

## 11. 局限性与反例

**算法与适用范围**【原文 + 推导】：
1. 只支持滑窗类算子，全连接层留作未来工作（§III-B）；带注意力或动态控制的网络不在范围内。
2. 权重主导的网络无收益：ResNet18 从第 18 层起单层权重超过片上容量，DF 执行中权重加载始终是瓶颈，ACCO 与 DeFiNES 结果几乎相同（§V-D）。
3. 实时模式降低帧内并行度，权重加载占比上升（§I）；对 PE 阵列大、权重体量大的加速器，因果变换可能得不偿失。
4. 残差分支的切分检查在代码中标注为不完整（`not exhaustive`），复杂 DAG 上的合法性可能漏判。

**硬件与模型依赖**：结果来自解析模型 + CACTI，未在板级验证 ACCO 生成的调度；片上容量的归属（LB 与 GB 的分配）对结果敏感。

**规模扩展与动态 Shape【推导】**：主脚本用笛卡尔积枚举硬件 × 工作负载 × 初始 dilation × tile 尺寸 × 缓存方式 × 切分 × 优化目标，README 明示大规模组合会显著增加运行时间与磁盘占用；切分候选随 `df_tcn_substack_cut_max` 增长呈组合数增长（代码中用 `itertools.combinations` 枚举）。论文实验把子栈数限制在 3 以内（Fig. 8），更深网络的可扩展性未报告。动态 Shape 方面，式 (1) 只依赖 stride/dilation 而不依赖特征图尺寸，变换本身对输入尺寸鲁棒；但 tile 尺寸与早停判定依赖具体尺寸，运行时改变输入分辨率需要重新做 DSE 或预先为若干分辨率缓存调度结果。

**多分支依赖【推导】**：代码用入度/出度计数划出"不可分割单元"，并要求子栈在多输出节点结束或完全避开它们；论文网络（MobileNetV1、ResNet18、VGG、STFT-CNN）中只有 ResNet 含残差分支，而 ResNet 的结果因权重体量与 DeFiNES 几乎相同（§V-D），所以多分支场景下 ACCO 切分策略的有效性实际上没有被实验充分检验。

**额外成本**：tile 重叠带来的重算与权重重读；缓存历史中间结果占用的片上空间；DSE 本身的探索时间（主脚本 README 提醒大规模组合会显著增加运行时间与磁盘占用）。

**值得验证的反例【假设】**：当 GB 容量不足以同时容纳相邻两层的权重时，全融合不可行，ACCO 只能切成单层子栈，此时 DS 不成立、DF 退化为 LBL，预期收益归零。**验证方法**：在仓库中把 `inputs/HW/Meta_prototype_DF.py` 的 GB 容量改为低于单层权重最大值（或直接用 ResNet18 配置），运行主脚本后用 `explore_pickle_compile_readings.py` 比较 ACCO 最优与 LBL 的延迟/能耗，若差异低于 5% 则反例成立。另一个边界是时间 stride 与 $\mathcal{S}_0$ 不互质时 dilation 取整的问题，可用式 (1) 对 $\mathcal{S}_0=2$、$\mathcal{S}_k\in\{2,3\}$ 手算并与 `causal_to_tcn_transform()` 的输出比对。

## 12. 面向端侧 AI 编译器的工程迁移

**适用性判断【推演】**：端侧 NPU 的 CNN 与 AIISP 流水线大量使用滑窗算子，且 DDR 带宽与功耗通常是首要瓶颈，ACCO 的"时空 tile + 融合范围 + 子栈间驻留"三件事可以直接映射到编译器的 tiling 与融合策略搜索。但端侧 NPU 的片上 Buffer 通常由编译器静态分配、DMA 为行级粒度，直接照搬 DeFiNES 式的解析 DSE 需要把 Buffer 分配与流水线纳入模型，这正是下面要改造的地方。

举一个贴近业务的例子【推演】：AIISP 的多帧降噪把连续 3 帧的图像沿"时间维"堆叠后送入 CNN，每一帧到来时都重新推理整网，这与 ST-CNN 的 Baseline 模式完全同构——相邻两次推理的输入有 2/3 重叠。更自然的做法是像 ACCO 那样把时间维展平：每来一帧只新增一行（或一组行）输入，只计算受新行影响的输出 tile，历史中间结果留在片上。这时立即遇到论文讨论的三个问题：缓存历史的中间激活要占多少片上 Buffer、新行的计算并行度是否足以喂饱 PE、以及融合到哪一层时权重与缓存的和超过 Buffer 容量。ACCO 给出的回答是用代价模型在候选 tile 高度与融合断点上搜索，而不是固定一个"融合全部层"的规则。

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 末层 tile 反向推导各层输入行（§III-C1） | 行级 Tile 的 halo 计算 | 用 $r_j$ 公式精确算每层需要多少行，不多读 | 端侧 NPU 常按整行/对齐粒度搬运，tile 高度需对齐 | 把 $r_j$ 做成 tiling pass 的约束求解器，输出对齐后的 tile 高度 | DDR 读字节、片上峰值 |
| 层融合范围（子栈切分，§III-C2） | 融合断点选择 | 断点由活跃数据量与权重体量共同决定 | 端侧 Buffer 容量小，断点更密 | 在图优化 pass 中以"权重 + 活跃激活 ≤ Buffer"为硬约束枚举断点 | 峰值 Buffer、融合子图数 |
| 跨 tile 缓存开关（`df_caching_list`） | Kernel > Stride 时重叠行的处理 | 重叠行驻留/重读/重算三选一由代价模型决定 | 端侧 DMA 启动开销大，重读代价高 | 为每个融合子图输出 overlap 策略标签，交给内存规划 pass | 重叠行字节、DMA 次数 |
| DRAM Skipping（§III-D） | 融合断点间的中间 Tensor 放置 | 断点间 Tensor 能留在片上就不落 DDR | 端侧通常把断点间 Tensor 默认写回 DDR | 内存规划中增加"跨子图驻留"对象与生命周期 | DDR 写字节 |
| 早停（§IV） | 搜索空间过大 | 放不下的组合不评估 | — | 在 DSE 徚举前做容量过滤 | 搜索时间 |

**融合与调度专项分析【推演】**：
- **直线网络到多分支 DAG**：ACCO 代码只处理"子栈以多输出节点结束"的情况；端侧编译器需要把分支共享的 Tensor 生命周期建模为引用计数，切分点必须同时满足所有分支的依赖。ResNet 的跳跃连接使"全融合"往往不可行，断点应选在分支汇合节点之后。
- **Kernel > Stride 的重叠行**：以 3×3、stride 1 为例，tile 高 $t$ 需要 $t+2$ 行输入；相邻 tile 共享 2 行。四种策略：驻留（占 Buffer，省 DDR）、重读（省 Buffer，多 DDR 与 DMA）、重算（多 MAC，省 DDR）、混合（顶部重叠行驻留、底部重读）。ACCO 用代价模型选择，端侧可用同样的 $T=F/P+Q/BW$ 做快速估算，再用实测校正 DMA 开销。
- **Tile 高度、Buffer、Ring Buffer、Double Buffer 与流水线的联动**：tile 越高，DMA 一次搬运的行越多、启动开销摊得越薄，但 Buffer 峰值与重叠行也越多；Double Buffer 要求 Buffer 能同时容纳当前 tile 与下一 tile 的输入；Ring Buffer 适合行级流式消费，但要求消费速度不低于生产速度。建议把 tile 高度 $t$ 作为决策变量，Buffer 分配与流水线深度作为派生量一并评估。
- **分支共享数据**：引用计数归零才释放；汇合节点的两个前驱若进度不一致，需要同步点并为此预留 Buffer。
- **延迟最优与 DDR 搬运量最优**：两者可能冲突（重算换重读）；可维护 Pareto 前沿，由业务约束（功耗预算或帧率）选点。

**建模思路（迁移建议，非论文结论）**【推演】：固定参数——硬件有效算力 $P$、有效带宽 $BW$、片内容量、DMA 与同步成本；决策变量——合法调度顺序、融合边界、tile 高度、重叠行策略、Buffer 分配；状态——已完成节点、活跃 Tensor/行块、存储位置、资源占用与流水线进度；约束——依赖合法性、片内容量、对齐、资源互斥；目标 A——端到端延迟，目标 B——DDR 总读写字节。历史信息中必须保留"每个活跃 Tensor 还有哪些消费者未完成"以及"重叠行当前驻留在哪一级存储"，否则状态转移会算错释放时机。小规模 DAG 可穷举建立 oracle；大规模 DAG 用 frontier DP 或带剪枝的 Beam Search，并明确其最优性边界。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：原始编译器对一个 2 层 3×3 CNN 子图（输入 64×64×16 → 3×3/16 → 3×3/32）的逐层执行 | 原始实现 | 正确性、端到端延迟、DDR 读写字节（profiler） | 结果可重复，三次运行延迟偏差 < 5% |
| E1 | 最小子图：固定融合两层，只扫 tile 高度 $t\in\{2,4,8,16,32\}$，重叠行策略固定为重读 | E0 的逐层执行 | 局部延迟、DDR 字节、片上峰值 | 存在某个 $t$ 使 DDR 字节下降且延迟不劣化，验证"融合省搬运"假设 |
| E2 | 多层/分支子图：加入第 3 层与一条残差分支，扫融合断点与重叠行策略（驻留/重读/重算） | E1 的最佳 $t$ | 调度搜索耗时、峰值 Buffer、DDR 字节 | 断点选择随 Buffer 容量变化而变化，验证泛化 |
| E3 | 整网：在 ResNet18 的前 10 层与一个 AIISP 子网络上运行完整策略搜索 | 原始编译器方案 | 端到端延迟、功耗、精度 | 精度比特一致；延迟或 DDR 字节改善达到业务阈值（阈值由实测确定） |

**E1 细节【推演】**：输入 Shape 64×64×16 INT8；硬件为端侧 NPU 开发板，Buffer 容量按编译器报告值；变量为 $t$；采样为每档 100 次取中位数；预期 DDR 读字节随 $t$ 增大先降后升（重算/重读占比变化）；失败判据：所有 $t$ 的延迟均劣于 E0，排查方向是 DMA 启动开销与 Buffer 分配粒度。

**建议模块与优先级**：(P0) tiling pass 中实现 $r_j$ 反向推导与容量过滤；(P0) 内存规划增加跨子图驻留对象；(P1) 重叠行策略选择器；(P2) 整网 Pareto 搜索。一天内可验证的假设：融合两层并把中间 Tensor 留在片上能否减少 DDR 字节；需要长期投入的改造：多分支 DAG 的生命周期管理与流水线联动。

## 14. 论文总结与知识卡片

- **一句话思想**：把时间维的因果重叠变成可调度的 DF 工作负载，再用硬件代价模型联合搜索 tile、融合范围与子栈间放置。
- **核心问题**：ST-CNN 在端侧的帧间冗余计算与中间激活 DRAM 往返。
- **关键公式**：式 (1)(2)：$(\mathcal{S}_k)_{new}=\gcd(\mathcal{S}_0,\mathcal{S}_k)$，$(\mathcal{D}_k)_{new}=\mathcal{D}_k\prod_{i\in\mathbf{P}}\mathcal{S}_i$（归一化后）。
- **核心算法**：变换 → 枚举切分/tile/缓存 → 反向推导 → 早停 → DeFiNES 栈内 DSE → DS 与端到端聚合 → Pareto 选择。
- **收益机制**：因果复用减少计算；DF 减少中间激活往返；切分与 DS 控制片上峰值。
- **局限性**：不含 FC；解析模型；权重主导网络无收益；实时模式并行度下降。
- **工程迁移价值**：行级 tile 的 halo 计算、融合断点的容量约束、重叠行策略与跨子图驻留。
- **下一步实验**：§13 的 E1。

**可迁移设计原则**：
1. **先减少工作，再优化搬运**：因果/增量计算这类"少算"的收益通常大于任何调度技巧，但要把其存储代价纳入模型。适用于输入有重叠或增量的流水线（视频、音频、AIISP 多帧）；不适用于每帧独立输入的场景。
2. **tile 大小是三方博弈**：并行度、片上驻留、重叠重算三者方向相反，不存在固定最优；适用一切滑窗融合；不适用无重叠的 1×1 算子链。
3. **融合深度由片上容量而非层数决定**：以"权重 + 活跃激活 ≤ Buffer"作为断点约束；在权重体量大的网络上融合自然失效。
4. **子栈之间优先考虑驻留**：中间结果能留在片上就不要落 DDR，但必须验证容量与生命周期。
5. **用解析模型做剪枝，用实测做裁决**：解析 DSE 负责把组合空间缩小，最终选择要在真实硬件上验证 DMA 与同步开销。

## 15. 学习效果测试

**概念选择题**
1. 在 ACCO 中，对网络做时间展平后，为什么需要把某些层的时间 stride 换成 dilation？A. 为了减少参数量；B. 为了让后续层在展平图上按正确相位取到输入；C. 为了增大感受野；D. 为了降低量化误差。
2. 按 Fig. 5 的分析，全融合且输出 100% 不切 tile 时，DF 调度会退化为哪种执行？A. 逐层逐帧执行且不缓存中间结果；B. 权重复用最优的执行；C. 完全流水化的执行；D. 零 DRAM 访问的执行。
3. 下列哪项最能解释"切分成两个子栈后，活跃缓存不变但计算并行度与权重复用提高"？A. 子栈的输出更宽，可以选更大的 tile；B. 子栈之间不再需要权重；C. 子栈的中间结果不再需要缓存；D. 切分减少了层数。

**公式与数值推导题**
4. 网络 Conv(s=1) → POOL-2(s=2) → Conv(s=2) → Conv(s=1)，$\mathcal{S}_0=1$，用式 (1) 求每层变换后的 dilation 与交错帧数。
5. 在 §6.4 的例子中，若 GB 容量改为 96 B，哪些 tile 尺寸可行？此时 Best-LAT 是哪个方案？

**算法手推题**
6. 对 §6.4 的网络，把 $t_y$ 改为在空间维 $X$ 上切分（$t_x=1$，输出宽 2 → 2 个 tile，$t_y=4$），推导每个 tile 需要的 $A$ 列数与输入列数，并判断 GB 峰值是否超过 128 B。
7. 在 §7.4 的搜索中，若目标改为 Best-ENE 且 GB 能耗 $e_{gb}$ 升到 50，重算 $t_y=2$（缓存）与 LBL 的能耗并给出新的最优点。

**工程设计题**
8. 设计一个端侧 NPU 编译器 pass，输入为直线卷积链与 Buffer 容量，输出为融合断点与每段 tile 高度；说明如何处理 Kernel > Stride 的重叠行，以及如何与 Double Buffer 配合。
9. 给定一个带残差分支的 4 层块（Conv-ReLU-Conv + 跳跃 Add），说明为什么不能在第二层之后切分子栈，并给出一个可行的断点。

**反例分析题**
10. 某网络前 3 层为 1×1 卷积（权重很小），之后是两层 7×7 卷积（权重很大）。判断 ACCO 的 DF 调度在此网络上是否仍有收益，并给出验证方案与预期现象。

## 16. 后续阅读建议

- **前置**：Alwani et al., "Fused-Layer CNN Accelerators", MICRO 2016【原文引用 8】——理解层融合的 halo 与缓存/重算的来源，重点读第二节的融合数据流图。
- **前置**：van den Oord et al., "WaveNet: A Generative Model for Raw Audio", arXiv 2016【原文引用 7】——膨胀因果卷积的原始定义，重点读因果与 dilation 的组合方式。
- **直接相关**：Mei et al., "DeFiNES: Enabling Fast Exploration of the Depth-First Scheduling Space for DNN Accelerators through Analytical Modeling", HPCA 2023【原文引用 17；仓库 README 给出 arXiv:2212.05344】——ACCO 的代价模型与 DSE 框架都来自它，必须读其三轴设计空间与解析模型。
- **直接相关**：Lea et al., "Temporal Convolutional Networks: A Unified Approach to Action Segmentation", ECCV Workshops 2016【原文引用 9】——ACCO 在实时模式下的对照基线。
- **后续改进**：Mei et al., "ZigZag: Enlarging Joint Architecture-Mapping Design Space Exploration for DNN Accelerators", IEEE TCAD 2021【原文引用 26】与同组 Stream 框架【仓库 README 链接 github.com/KULeuven-MICAS/stream】——把调度探索扩展到多核与数据流。
- **阅读顺序**：WaveNet → Fused-Layer → DeFiNES → ACCO → ZigZag/Stream。

## 17. 参考资料

1. 原文：[arXiv:2406.07161](https://arxiv.org/abs/2406.07161)；DOI 10.1109/ICCD58817.2023.00065。
2. 代码：[KULeuven-MICAS/ACCO](https://github.com/KULeuven-MICAS/ACCO)（README 的三步运行说明；`environment.yml`）。
3. DeFiNES：[arXiv:2212.05344](https://arxiv.org/abs/2212.05344)（仓库 README 给出）。
4. Alwani, Chen, Gopalakrishnan, et al. Fused-Layer CNN Accelerators. MICRO 2016.
5. van den Oord et al. WaveNet. arXiv 2016.
6. Lea, Flynn, Vidal, Reiter, Hager. Temporal Convolutional Networks. ECCV Workshops 2016.
7. Stream 框架：[github.com/KULeuven-MICAS/stream](https://github.com/KULeuven-MICAS/stream)（ACCO README 提及）。

<!-- 事实核对记录
- 作者、机构、会议、DOI、arXiv 版本：arXiv HTML 页眉/版权栏，已核对。
- 式 (1)(2)、Table I、表 IV、Fig. 5 网络配置、Fig. 7/8/10/11 的正文数字：arXiv HTML 正文，已核对。
- 表 II、表 III 具体数值：HTML 未渲染，未核对。
- 8.4× 的推导（2.4×3.5）：论文未明说，标为【推导】。
- GB 容量 2 MiB 与 1 MiB 的不一致：原文存在，已标注。
- 代码路径与函数名：GitHub main 分支文件树 + 部分文件片段，已核对存在性；未逐行阅读全部源码。
- 本文 §6 手算的所有数值：自造，已用文中 Python 片段复算。
-->
