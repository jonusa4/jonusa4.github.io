---
title: 端侧编译器论文精读（02）：SoMa——多层融合之后，DRAM 通信时序才是新的优化空间
date: 2026-12-23 09:30:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, edge-compiler-papers, Depth-First, Fused-Layer, 算子融合, 端侧, 性能优化]
math: true
---

> 论文：SoMa: Identifying, Exploring, and Understanding the DRAM Communication Scheduling Space for DNN Accelerators（Jingwei Cai et al.，清华大学 / 西安交通大学 / IIISCT / 上海人工智能实验室 / 上海期智研究院；HPCA 2025，arXiv v1 2025-01）· [arXiv:2501.12634](https://arxiv.org/abs/2501.12634) · 全文约 8800 英文词，阅读约 22 分钟。本文基于 arXiv 全文 v1 整理，章节号与原文对应；注意 v1 的 HTML 页眉仍保留 "HPCA 2025 Submission #78" 的投稿稿字样。

## 0. 一句话总结 & 为什么读它

**一句话**：SoMa 指出当片上 buffer 大到能装下大多数单层权重之后，"优化单层 dataflow"对 DRAM 通信的边际收益急剧下降；它把 **层融合（融合哪些层、切多细、在哪切）** 与 **预取 / 延迟写回（每个 DRAM 张量什么时候开始搬、最晚什么时候搬完）** 两个范式定义为一个耦合的"DRAM 通信调度空间"，用 6 个属性的 Tensor-centric Notation 编码，用"Buffer Allocator + 两阶段模拟退火"搜索，并用一个评估器算延迟与能耗。相比同组的 SOTA 框架 Cocco，SoMa 平均 **性能提升 2.11×、能耗降低 37.3%**，而且已经做成一款接近量产的商用加速器的编译器。

为什么端侧编译器开发者要读它：

1. 它把 **"融合组怎么切"从启发式变成了搜索变量**。Cocco 按计算阵列并行度（Kernel-Channel 并行）保守地决定 tile 数，SoMa 搜索后 tile 数可以低到 1，每网 tile 数从平均 7962 降到 751，这是第一阶段性能提升的主要来源之一（§VI-B1）。
2. 它把 **双缓冲推广成任意时序**。传统双缓冲只在"上一个 tile 预取、下一个 tile 写回"，SoMa 用 Living Duration $(Start, End)$ 让任何 DRAM 张量在任意 tile 边界开始/结束搬运，专门对付层融合后"有的 tile 纯搬权重、有的 tile 零 DRAM 访问"的失衡（§III-B）。
3. 它给出了关于 **LLM 的冷静结论**：decode 阶段计算密度极低，DRAM 调度几乎无用（GPT-2-Decode 仅 1.14× / 3.1%），增大 batch 对利用率的提升也被 KV cache 的增长抵消。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：SoMa 的核心不是又一个层融合算法，而是把"哪些数据什么时候在片上"这件事从隐式的双缓冲规则变成了显式、可搜索的编码。层融合决定了<em>有哪些</em> DRAM 张量，预取/延迟写回决定<em>它们何时</em>搬运，两者争夺同一块 buffer，所以必须联合探索。
</div>

## 1. 背景与问题

### 1.1 DRAM 带宽是瓶颈，buffer 越做越大

论文开篇（§I）陈述两个事实：DRAM 带宽的增长落后于晶体管密度增长，而且在专用计算单元占比更高的 DNN 加速器上更严重；于是架构师给加速器配了越来越大的片上 buffer，容量达到数十甚至数百 MB（§III 引用 TPUv4i、DaVinci、MTIA 等 [25, 34, 16, 2, 31, 24]）。**当 buffer 大到能装下大多数网络的大多数单层权重时，单层 dataflow 优化对 DRAM 通信的影响就显著减弱**——这正是标题里"多层融合之后"的含义。

### 1.2 层融合范式：前人探索了什么

层融合把前面层产生的 fmap 留在片上供后续层直接读取，省去"写回 DRAM 再读"的开销。论文点名的前作与局限：

- **Alwani 等 Fused-Layer CNN**（MICRO'16 [3]）开创了这一范式；
- **Cocco**（Tan, Zhu, Ma，ASPLOS'24 [49]）探索"融合哪些层"，仅此一项就带来 1.89%～50.33% 的性能提升；
- **DeFiNES**（Mei 等，HPCA'23 [37]）分析了 tile 粒度这一维度，但没有和"融合哪些层"联合探索；
- 多数其他工作用启发式规则处理粒度 [49, 59]。

论文的判断是：即便"融合哪些层"和"切多细"这两个维度都缺乏系统的联合探索，更别提尚未被定义的其他维度。

### 1.3 被忽视的另一半：预取与延迟写回

论文识别出另一条几乎被忽略的优化路径：**调整数据从 DRAM 取出 / 写回 DRAM 的时间点**。动机来自 Fig. 3 的观察：在 ResNet-50 和 Transformer-Large 上，各层的 DRAM 访问量与计算量差异巨大（Fig. 3a、3b）；用 Cocco 调度成 tile 之后，tile 之间的"访存/计算比"离散程度更大（Fig. 3c、3d）。原因是融合组内**每层第一个 tile 要搬权重**（Fig. 2 中的 $A_1,B_1,C_1$），对应靠近 Y 轴的点；而**后续 tile 不搬权重、中间 fmap 又因融合不再访问 DRAM**，于是很多 tile 几乎没有 DRAM 需求（$B_2,B_3,B_4$），对应靠近 X 轴的点。

这种失衡让传统双缓冲（上一 tile 预取、下一 tile 写回）的重叠不足。用 Fig. 2 的三层融合组走一遍：网络由 $A$、$B$、$C$ 三层组成，batch 为 1、Tiling Number 为 4，高、宽各切 2。第一个 tile $A_1$ 要从 DRAM 读输入 $I_{A1}$ 和权重 $W_A$，计算量却只有整层的四分之一，于是 DRAM 忙、计算等；随后的 $A_2,A_3,A_4$ 不再需要权重，但双缓冲只会提前一个 tile 预取 $W_B$，而 $B_1$ 还要等 $A$ 的全部 ofmap 在片上聚齐才能开始。进入 $B$ 之后，$B_1$ 要读 $W_B$，而 $B_2,B_3,B_4$ 的输入全在片上、输出也只给 $C$ 消费，**一个字节的 DRAM 都不碰**，此时 DRAM 总线闲置，却又没有机制把 $W_C$ 提前搬进来。作者用 Cocco 策略统计：Fig. 2(c) 的场景 DRAM 利用率 52.69%、计算利用率 62.64%；Fig. 2(d) 分别是 72.45% 和 45.84%（利用率定义为所有 DRAM 张量 / 计算 tile 的时间之和除以总运行时间）。两种资源都没用满，意味着有大量可重叠的机会——而可重叠的前提，是允许"提前多个 tile 预取"和"推迟若干 tile 写回"这种超出双缓冲的时序控制。

### 1.4 两个范式为何耦合，论文要回答什么

§III-C 指出两层耦合：其一，两者都在"用 buffer 换 DRAM 通信"，争夺同一块 buffer；其二，层融合决定了需要与 DRAM 交互的张量的种类与数量，直接改变预取/写回的优化空间。论文把由此形成的复杂空间命名为 **DRAM 通信调度空间（DRAM Communication Scheduling Space）**，要回答三个问题：如何**定义**它、如何**高效探索**它、以及能从中**理解**什么。

## 2. 核心思想

SoMa 的编码（§IV，Fig. 4）用 **6 个属性、2 大类** 描述一个调度方案：

| 类别 | 属性 | 含义 |
|---|---|---|
| LFA（层融合相关） | Computing Order | 层的粗粒度串行顺序，不能出现从右到左的依赖 |
| | Fine-grained Layer-fusion Cut（FLC） | 把层序列切成细粒度融合组 FLG 的切点集合 |
| | Tiling Number | 每个 FLG 的 tile 数（计算粒度） |
| | DRAM Cut | FLC 的子集；跨过它的依赖必须经过 DRAM，由此得到层融合组 LG |
| DLSA（DRAM 读写相关） | DRAM Tensor Order | 所有 DRAM 张量的访问顺序 |
| | Living Duration | 每个 DRAM 张量的 $(Start, End)$，元素是 tile 编号 |

解析分两阶段：先解析 LFA，得到计算顺序、粒度、片上复用张量的 buffer 占用，以及**哪些张量需要和 DRAM 交互**；再解析 DLSA，得到这些张量的具体搬运时机与 buffer 占用。

一个贯穿全文的例子（Fig. 4，五层网络 $A$ 到 $E$）：

- 层被切成三个 FLG：$[A],[B],[C,E,D]$，Tiling Number 分别为 2、1、2；FLC 集合为 $\{1,2\}$，DRAM Cut 集合为 $\{2\}$（$C$ 依赖 $B$，中间必须过 DRAM）。
- 需要搬 DRAM 的张量：有权重的层要加载权重（$C$ 是池化层无权重）；前向依赖跨越 LG 的层要加载 ifmap；后向依赖跨越 LG（或是网络输出）的层要写回 ofmap。
- Living Duration 的语义：$W_E$ 的 Living Duration 是 $(B, D_2)$，即从 tile $B$ 到 $D_2$ 占着 buffer；对 ifmap/权重，$End$ 固定为最后一个需要它的 tile 的下一个（可释放时刻），$Start$ 可调（最早可加载时刻）；对 ofmap，$Start$ 固定为产生它的 tile，$End$ 可调（必须搬完的时刻，否则后续 tile 停顿）。例如 $O_{E1}$ 的 $End$ 是 $D_1$，若未搬完 $D_1$ 不能开始。**实际开始时间还取决于前序 DRAM 张量是否完成**：$I_{C2}$ 的 $Start$ 是 $C_1$，但前面的 $W_D$ 很大，实际到 $E_1$ 中段才开始加载。

下面是框架主干（本文根据 §V 整理）：

```text
输入: 硬件配置(核数/组织, DRAM 带宽, buffer 大小), 框架配置(目标 Energy^n×Delay^m, 超参), DNN 描述
Buffer Allocator:
  第 1 轮: 仅约束 buffer 用量 ≤ 容量, 完整跑一次两阶段搜索, 记录 Buffer_max, Cost_best
  之后每轮: 第一阶段 buffer 上限 -= a% × Buffer_max (实验 a=10), 再跑两阶段, 记 Cost_temp
  若 Cost_temp 更优则更新; 连续两轮不优于 Cost_best 则停止
第一阶段 (LFA 搜索, DLSA 用经典双缓冲):
  初始: 每层自成一个 LG/FLG, Tiling Number 取核阵列并行所需最小值
  SA 算子: 改 Computing Order / Tiling Number ×2 或 ÷2 / 增删 FLC / 增删 DRAM Cut
第二阶段 (DLSA 搜索, LFA 固定为第一阶段最优):
  SA 算子: 改某 DRAM 张量的 Order / 改其 Start(ifmap,权重) 或 End(ofmap)
  选中某张量的概率 ∝ 其大小
评估器: 逐 tile 用核阵列调度器算能耗与时间; DRAM 张量能耗=体积×单位能耗, 时间=体积/带宽
输出: 调度方案, 延迟/能耗报告, 或经 IR Generator → Instruction Generator 生成指令
```

## 3. 方法拆解

### 3.1 硬件抽象与三类指令（§II）

SoMa 的加速器模板（Fig. 1）由 DRAM、所有核共享的全局 buffer（GBUF）和若干核组成；每个核有私有的小 buffer / 寄存器堆（$WL0, AL0, OL0$）、一个算 GEMM/Conv 的 PE 阵列和一个算逐元素 / 池化 / LayerNorm 等的向量单元。作者称这一模板代表了许多主流商用加速器（引用 TPU、TPUv4i、DaVinci、MTIA 等）。

指令被抽象成三类：**load**（DRAM→GBUF）、**store**（GBUF→DRAM）、**compute**。张量先被切成由核组顺序处理的小张量，再切成核内并行处理的子张量；从 GBUF 装入 L0、计算、写回 GBUF 这一组同步出现的指令被合并为一条 compute。在 DRAM–COMPUTE 图中，load/store 和 compute 分别是 DRAM 行与 COMPUTE 行里的张量块，任何指令的起止都可以作为另一条指令开始的标记。

### 3.2 LFA：四个层融合属性（§IV-A1）

**Computing Order**：层排成串行序列，不能存在从右到左的依赖。Fig. 4 中交换 $D$、$E$ 合法，交换 $A$、$B$ 不合法。

**FLC 与 Tiling Number**：FLC 把层序列切成 FLG，FLG 内各层以 tile 粒度连续处理，而不是做完一层再做下一层。给定 Tiling Number 后，论文用启发式沿多维度切分：**优先切 batch 维**（不产生 halo），**再尽量均分输出 fmap 的高、宽**以减少重叠；**不切通道维**，因为切通道会让下一层拿不到全部通道，无法融合两层以上。涉及卷积/池化等产生 halo 的中间层，每块可能大于 fmap 的 $1/\text{Tiling Number}$；halo 下块尺寸的确定方法直接沿用 Cocco [49] 与 DeFiNES [37]。Tiling Number 的权衡是：块越细 buffer 占用越小，但 halo 带来的额外计算与访问越多，核阵列内复用机会也越少 [57]。

**DRAM Cut**：它是 FLC 的子集，跨 LG 的依赖必须经 DRAM 中转。DRAM Cut 越少（融合层数越多），DRAM 访问越少，但 buffer 需求越大。不跨 DRAM Cut 的 fmap 直接在片上复用，占用时间从产生它的 tile 到消费它的 tile。解析完这一步，每个 tile 与 DRAM 的交互请求就完全确定：有权重的层有加载权重请求；前向依赖跨越 LG（或是整个网络的输入）的层，其相关 tile 的 ifmap 要从 DRAM 加载；后向依赖跨越 LG（或是整个网络的输出）的层，其相关 tile 的 ofmap 要写回 DRAM。以 Fig. 4 为例，除池化层 $C$ 之外的各层都要加载权重 $W_M$，$A$ 的 tile 要加载网络输入 $I_{Ai}$，$C$ 因依赖跨越 DRAM Cut 要加载 $I_{Ci}$。这些请求与 Living Duration 相结合，才构成完整的 DLSA。

**细粒度 tile 的隐性代价**：§VI-B1 在解释 Cocco 的 LG 数偏多时指出，卷积和池化层每切一块都要把 halo 区域重算一遍，tile 越细、 halo 在整张 fmap 上"回溯"累积的开销越大，这部分额外计算与访存会反过来吃掉层融合省下的 DRAM 访问，使 Cocco 倾向于少融几层。SoMa 因为能联合调整 tile 数与切分位置，更容易找到 halo 开销与 buffer 占用之间的平衡点。

**FLC 单独的价值**：DRAM Cut 集合是 FLC 集合的子集，所以每个 LG 含一个或多个 FLG。不同 FLG 之间有依赖时，前一个 FLG 要先把各 tile 的 ofmap 汇聚起来才能给后一个 FLG 用；而**一个 FLG 算完，其各层权重即可释放**。因此 FLC 的权衡是：以 fmap 汇聚为代价释放权重占用的 buffer；并且不同 FLG 可以有不同的 Tiling Number，即**不访问 DRAM 就能切换计算粒度**。

### 3.3 DLSA：两个时序属性（§IV-A2）

**DRAM Tensor Order** 决定所有 DRAM 张量的访问顺序。**Living Duration** 是二元组 $(Start, End)$，有双重含义：一是这段时间内 buffer 分配给该张量，二是它规定了加载/写回的时间窗。§V-C2 给了一个微调的例子：Fig. 4(b) 中把 $W_B$ 的 $Start$ 从 $B$ 提前 1 个 tile 到 $A_2$，就消除了 $A_2$ 与 $B$ 之间的 STALL，代价是 $W_B$ 从 $A_2$ 起占用 buffer。

### 3.4 空间大小对比：Cocco 与 DeFiNES 只覆盖一小块（§IV-B）

把 Cocco 能表达的方案映射到 SoMa 的记号：**只有 Computing Order 和 DRAM Cut 可变**，FLC 集合恒等于 DRAM Cut 集合，其余四个属性由启发式显式或隐式决定。DeFiNES 则用仿真器评估了"不同 LG + 启发式 tile 数"和"同一 LG 按固定间隔枚举 tile 数"两类方案，单独分析了这两个属性，但没有联合探索，更没有涉及另外四维。

### 3.5 SoMa 框架（§V）

**输入输出**：输入是硬件配置（核数与组织、DRAM 带宽、buffer 大小）、框架配置（优化目标与搜索超参）以及 PyTorch 等高层框架生成的模型描述；输出是指令、能耗与延迟报告、详细调度方案。优化目标是 $Energy^{n}\times Delay^{m}$，$n,m$ 可调以偏向能效或性能；小 batch 对应延迟优先场景，大 batch 对应吞吐优先场景。

**为什么要两阶段 + Buffer Allocator（§V-A）**：（1）LFA 的一次改动（增删 DRAM Cut、改 Tiling Number）会显著改变 DRAM 张量集合，先前优化好的 DLSA 可能变成次优甚至无效，所以难以在连续变动 LFA 的同时保留好的 DLSA 解；（2）两阶段有协同效应——第一阶段的优化倾向于减少 fmap 相关的 DRAM 访问，使剩余 DRAM 访问中权重占比更大，而权重依赖约束少、调整更自由；同时更彻底的融合让计算时间更"纯"，给第二阶段更大空间。唯一风险是第一阶段占满 buffer，压缩第二阶段的空间，这就是 Buffer Allocator 要解决的问题。

**Buffer Allocator（§V-B）**：第一轮只约束总用量不超过容量，记录第一阶段的最大 buffer 用量 $Buffer_{max}$ 与最优代价 $Cost_{best}$；之后每轮把第一阶段上限减少 $Buffer_{max}$ 的 $a\%$（实验取 10%），超限方案视为无效，记录 $Cost_{temp}$，更优则更新；连续两轮最优代价都不优于 $Cost_{best}$ 时停止。理由是两个阶段的收益都随 buffer 增大而递减，小步长调整容易找到两者之和的甜点。

**模拟退火（§V-C）**：新方案代价 $c'$ 高于当前 $c$ 时以 $p=e^{(c-c')/(cT_n)}$ 接受，否则必然接受；温度 $T_n=T_0\frac{1-n/N}{1+\alpha n/N}$；总迭代数 $N=\beta X$，第一阶段 $\beta=100$、$X$ 为层数，第二阶段 $\beta=1000$、$X$ 为 DRAM 张量数。还可设时间上限，到达后再迭代 $Y$ 次且只接受改进解。

**第一阶段算子**：Change Computing Order（随机选一层移到另一合法位置）；Change Tiling Number（随机选一个 FLG，tile 数乘或除 2）；Add/Delete An FLC（加：把一个 FLG 切成两个继承原 tile 数的 FLG；删：合并两个 FLG，新 tile 数按层数比随机继承）；Add/Delete A DRAM Cut（新增的切点必须在 FLC 集合内）。此阶段 DLSA 用经典双缓冲。

**第二阶段算子**：Change DRAM Tensor Order；Change Living Duration（随机改 ifmap/权重的 $Start$ 或 ofmap 的 $End$）。选中某 DRAM 张量的概率与其大小成正比。

### 3.6 评估器（§V-D）

采用"局部到全局"的流程。对每个计算 tile（如 $A_1$），ifmap 与权重已在 GBUF，ofmap 写回 GBUF；核阵列调度器探索如何把 tile 进一步切成子 tile 给各核，以最大化并行与复用，评估器计算每次 GBUF–L0 交互与计算的能耗与时间，取搜索到的最优方案的能耗与时间作为该 tile 的代价——这一块沿用经典调度器/评估器 [32, 42]。每个 DRAM 张量的能耗为读、写数据量分别乘单位能耗之和，时间为数据量除以带宽。

总时间由依赖关系推演：一个 DRAM 张量开始执行需满足（1）前一个 DRAM 张量完成；（2）ifmap/权重的 $Start$ 不大于当前 tile 号；（3）ofmap 需等产生它的 tile 完成。一个计算 tile 开始需满足（1）所需数据全部就绪；（2）所有 $End$ 不大于该 tile 的 DRAM 张量都已完成。总能耗为各部分之和。

Fig. 6 定义了两个关键度量：**计算资源利用率** $Util(t)=\text{网络总运算量}/(\text{峰值算力}\times t)$，等价于性能的倒数；**理论最大利用率**为 $Util(\min\{\sum_{\text{Tile}}\text{计算时间},\ \sum_{\text{Tensor}}\text{DRAM 访问时间}\})$，即所有 DRAM 张量或所有计算 tile 连续无停顿执行时的上限，用来衡量第二阶段的优化空间。注意这个上限**只对第二阶段有意义**：它是在 LFA 已经固定（DRAM 张量集合与 tile 集合都已确定）之后计算的，所以第二阶段做得再好也不能突破"搬运总量"与"计算总量"中较大的那一个；要突破只能回到第一阶段减少 DRAM 访问或改变 tile 数。SoMa 第二阶段的结果与该上限平均只差 3.1%，意味着在给定 LFA 下，预取/延迟写回的时序优化已接近榨干。Fig. 6 还定义了**平均 buffer 占用** $\sum_{\text{Tile}}(\text{buffer 占用}\times\text{该 tile 计算时间})/\text{总计算时间}$，用于观察两阶段对 buffer 的实际使用强度。

### 3.7 通用性、可移植性与编译器落地（§V-E、§V-F、附录 A）

通用性来自模板足够一般（覆盖工业界 TPU、TPUv4i、DaVinci、MTIA、寒武纪 MLU 等与学术界 Dadiannao、Neurocube、TETRIS 等）以及编码所描述的硬件行为（计算、加载、存储、指令依赖）足够一般。可移植性来自模块化：更换核阵列调度器/评估器模块和指令生成模块即可适配不同微架构。附录 A-E3 说明作者为高性能商用 AI 加速器与 ZEBU FPGA 验证平台建立了完整编译流程，但因 IP 限制只开源了调度引擎核心与 IR 示例；许可证 AGPL-3.0，Zenodo 存档 10.5281/zenodo.14599935；复现 Fig. 6 与 Fig. 7 共 432 组实验（96 + 332）在 192 核 Xeon 8260 上约 2 天，95% 在 3.5 小时内完成。

## 4. 实验与结果

### 4.1 实验设置（§VI-A）

| 项目 | 设置 |
|---|---|
| 边缘平台 | 16 TOPS（参考骁龙 8 Gen 3 的 15 TOPS、Apple A15 15.8 / A16 17 TOPS）；buffer 8 MB；DRAM 带宽 16 GB/s |
| 云平台 | 128 TOPS（参考 NVIDIA Orin 138 TOPS、TPU v4i 136 TOPS）；buffer 32 MB；128 GB/s |
| 工艺 / 频率 | TSMC 12 nm，1 GHz；各类单位能耗来自作者加速器 RTL 综合与仿真的实际结果 |
| 优化目标 | $Energy^{1}\times Delay^{1}$ |
| 工作负载 | ResNet-50、ResNet-101、Inception-ResNet-v1（IRes）、Randwire、GPT-2（边缘 GPT-2-Small 512 token：prefill 512 + 解码第 513 个；云 GPT-2-XL 1024 token） |
| batch | 1～64 |
| 基线 | Cocco [49]（探索层融合，采用主流 tiling 与预取/延迟写回策略） |

### 4.2 总体对比（§VI-B，Fig. 6）

| 指标 | Cocco → SoMa 第一阶段 | → 第二阶段（最终） |
|---|---|---|
| 平均性能 | 1.82× | 再 ×1.16，合计 **2.11×** |
| 平均能耗 | −37.3% | −37.3%（能耗收益主要来自第一阶段） |
| 与理论最大利用率的差距 | — | 平均仅 3.1% |

逐网络（相对 Cocco）：ResNet-50 2.15× / −39.5%，ResNet-101 2.18× / −41.0%，IRes 2.01× / −46.0%，RandWire 2.61× / −47.1%，GPT-2-Prefill 2.55× / −47.0%，**GPT-2-Decode 1.14× / −3.1%**。

### 4.3 第一阶段为什么快（§VI-B1）

第一阶段使 **核阵列能耗降低 34.8%、DRAM 能耗降低 44.3%**。核阵列能耗的下降来自 Tiling Number 可调：Cocco 只按计算单元的基本并行需求选 tile 大小，SoMa 每网平均 tile 数 751，而 Cocco 为 7962；tile 更大，核阵列调度器有更多复用与优化机会。DRAM 能耗的下降来自融合更多层：SoMa 每网平均 LG 数 2.5，Cocco 为 13.0。原因有二：（1）Cocco 的细粒度 tile 在卷积/池化层上累积了可观的回溯 halo 开销；（2）SoMa 能用 FLC（每网平均 3.9 个 FLG）代替 DRAM Cut 来释放权重并调整 Tiling Number——腾出的 buffer 让更多层得以融合，且不同 FLG 可在不同粒度上运行而无需访问 DRAM。

### 4.4 第二阶段为什么还能快（§VI-B2、§VII-B2）

第二阶段的收益来自利用 §III-B 描述的 DRAM 使用失衡：智能预取与延迟写回填满 DRAM 空闲期、减少计算停顿。Fig. 8 的 ResNet-50 实例中，SoMa 把 $LG_2$ 首层的权重提前若干 tile 预取，把 $FLG_2$ 末层的 ofmap 延迟一个 tile 并与 $LG_2$ 首层的 ifmap 交换位置，从而消除 $FLG_2$–$LG_2$ 边界处的停顿。$LG_2$ 里有多个大权重（最大的三个按 INT8 计各达 2304 KB），8 MB buffer 不允许全部提前，于是 SoMa 只把 $LG_2$ 前部两个较大的权重挪到 $FLG_2$ 尾部的 DRAM 空闲期，其余权重只改 Living Duration 向前推；剩下的停顿处 buffer 占用已达 8 MB，说明无法再预取。

### 4.5 实战图对比：ResNet-50 上的两阶段分解（§VII-B）

以默认边缘加速器为例：第一阶段相对 Cocco 平均 1.57× 性能、−36.1% 能耗；第二阶段再 1.25×；合计 1.96×。两条经验：（1）按网络特性与 buffer 大小**自适应调整 Tiling Number** 非常重要——Cocco 依据核阵列 Kernel-Channel 并行度设定 tile 数，ResNet-50 后段核与通道更大，tile 数为 16，前段为 8；SoMa 则让 tile 数随网络加深、fmap 变小而**单调下降**，ResNet-50 最后一个 LG 与 GPT-2-XL-Prefill 第一个 FLG 的 Tiling Number 为 1，每处理完一个 tile（或一层）就能立即释放权重；（2）FLG 能在不访问 DRAM 的情况下清理权重、聚合 fmap 并切换粒度——ResNet-50 中若第一个 FLG 的 tile 数等于 2（与下一个 FLG 相同），buffer 就不够；GPT-2-XL-Prefill 中只有第一个 FLG 的 tile 数为 1，才能及时清出权重容纳 Q、K、V。

### 4.6 对 LLM 的分析结论（§VI-B）

两条结论都针对 decode：（1）decode 的计算密度极低，延迟由权重与 KV cache 加载主导，DRAM 调度的优化潜力极小，优化后计算利用率仍然极低；（2）增大 batch 并不能线性提高利用率——优化后 GPT-2-Small-Decode 在 batch 1/4/16/64 下的利用率为 0.66% / 2.03% / 4.26% / 5.84%，GPT-2-XL-Decode 为 0.60% / 1.90% / 4.13% / 5.83%，因为 KV cache 随 batch 增长到与权重相当甚至超过，抵消了计算密度的提升。

### 4.7 架构 DSE 的两条洞察（§VII-A，Fig. 7）

对 16 TOPS 边缘加速器在 buffer 大小 × DRAM 带宽上做 DSE：**洞察 1**：小 batch（尤其 1）时 DRAM 带宽比 buffer 更决定性能——fmap 小，最小 buffer 已几乎能全放片上；权重无论如何要搬，而计算量小使 SoMa 缺少用预取/延迟写回隐藏传输的机会，权重加载停顿主导延迟。batch 增大后 buffer 的影响上升，因为 fmap 变大、计算时间变长，有更多机会用 buffer 做隐藏。**洞察 2**：同时配大 buffer 和高带宽往往浪费——Fig. 7 右下角许多配置性能相近（红色包络线），带宽超过阈值后延迟由计算时间主导。这个"下三角"特征在 Cocco 中不存在，说明 SoMa 的高效 buffer 利用能让片上 buffer 补偿 DRAM 带宽；考虑到 HBM 成本高，适度增大 buffer 并选用更便宜的 DRAM 可能是可行的差异化策略。对编译器工程师而言，这两条洞察还有一层含义：**同一个调度器在不同硬件配置下的"瓶颈资源"是不同的**。小 batch 下编译器应当优先保证权重加载与计算的重叠、减少权重加载导致的停顿；大 batch 下则应优先把 buffer 用满，用更大的 tile 和更深的融合换取复用。也就是说，调度目标最好能读取硬件配置参数（算力、带宽、buffer）后自适应，而不是为所有配置使用同一组启发式。

### 4.8 "2.11× / 37.3%"的出处与实验局限

两个数字均来自 §VI-B 正文对 Fig. 6 的描述（跨 ResNet-50、ResNet-101、IRes、RandWire、GPT-2-Prefill、GPT-2-Decode 及不同 batch 的平均），由第一阶段的 1.82× 乘以第二阶段的 1.16× 得到 2.11×；37.3% 是第一阶段即已取得的能耗降幅，第二阶段未进一步降低能耗。局限：

- 评估基于作者自己的评估器与从 RTL 综合得到的单位能耗，不是芯片实测；商用加速器未具名。
- 基线只有 Cocco，没有与 DeFiNES、LoopTree 等其他工具横向比较。
- 硬件模板把 GBUF 建模为单一级别，核内 L0 的细节交给经典调度器，不考虑多核 NoC 争用。
- arXiv v1 仍是投稿稿格式，部分图的数值只能从正文读取。

## 5. 对端侧编译器 / Depth-First 融合的启示

1. **把 DRAM（GM）搬运时机做成显式的调度维度，而不是固定双缓冲。** 在 Ascend / Kirin 的图编译器里，L1/UB 的双缓冲对应"上一 tile 预取下一 tile 数据"，这正是 SoMa 说的传统策略。可借鉴的做法是：以 tile 编号为时间轴，为每个需要从 GM 搬运的张量记录 $(Start, End)$，在依赖与 buffer 容量约束下搜索这两个值；至少可以先把"下一层权重提前到当前层无 DRAM 需求的 tile 期间搬"做成一条规则。

2. **tile 数（Tiling Number）应当是搜索变量，并允许为 1。** Cocco 按核阵列并行度定 tile 数在 ResNet-50 上后段为 16、前段为 8；SoMa 让它随 fmap 变小而单调下降到 1，以便逐 tile 释放权重。对端侧编译器而言，这意味着 tiling 的目标不只是"填满多核"，还要兼顾"尽早释放权重以容纳后续层"，两者应在同一个代价模型里权衡。

3. **引入"不经过 DRAM 的层切分"（FLG）作为融合组内部的子结构。** 一个融合组内部可以有不同的 tile 粒度，子组之间通过片上 fmap 汇聚衔接，子组完成后释放权重。在 Ascend 的 Cube+Vector 融合算子里，这对应于在同一融合 kernel 内为不同阶段选择不同的分块策略，并把中间结果留在 L1/UB 而非写回 GM。

4. **对 LLM decode 场景不要期待 DRAM 调度带来收益。** SoMa 的数据（1.14× / 3.1%，利用率 0.6%～5.8%）说明 decode 是纯带宽受限，编译器的精力应放在权重/KV cache 的布局、量化和 batch 策略上；prefill 则仍能受益（2.55× / −47.0%）。

5. **用 $Energy^{n}\times Delay^{m}$ 作为统一目标，并把 buffer 分配做成外层循环。** 编译器里常见做法是先固定 buffer 划分再搜索调度；SoMa 的 Buffer Allocator 提示：两阶段各自"喂饱"buffer 并不最优，按 10% 步长从第一阶段回收 buffer 给第二阶段，往往能找到更好的整体解。

6. **切分维度的优先级可直接借用**：先 batch，再均分高/宽，不切通道。这是在 Fusion 场景下保证后继层能拿到完整通道的必要条件。

## 6. 局限与开放问题

- **单层 GBUF 模型**：真实端侧 NPU 有 L1、L0A/L0B、UB 等多级存储，SoMa 把核内细节交给经典调度器，对多级 buffer 之间的搬运时序没有建模。
- **评估器与基线单一**：结论建立在自研评估器上，商用芯片 unnamed，且只与 Cocco 比较。
- **LLM 分析限于 GPT-2**：prefill/decode 二分、batch 与 KV cache 的结论是在 GPT-2-Small/XL 上得出的，对更长上下文、GQA/MQA 等结构未验证。
- **算子粒度**：compute 指令把一整组 L0 装载、计算、写回合并，意味着算子内部的调度不受 SoMa 控制。
- **开放问题**：与 LoopTree 那类"给定融合集求最优 mapping"的模型如何衔接；Core Array Scheduler 若换成可学习调度器是否会改变两阶段的协同效应；多核间 NoC 争用与 DRAM 通道级并行如何纳入 Living Duration。

## 7. 面试与工作中怎么讲这篇

**Q：SoMa 和 Cocco 都是层融合调度框架，本质区别在哪？**
A：Cocco 只探索"融合哪些层"（对应 Computing Order 与 DRAM Cut），tile 数和搬运时序由启发式决定。SoMa 把 tile 数、不经过 DRAM 的层切分（FLC）、DRAM 张量访问顺序和每个张量的 $(Start, End)$ 都变成搜索变量，并用 Buffer Allocator 协调两阶段对 buffer 的争夺。结果是每网 LG 数从 13.0 降到 2.5、tile 数从 7962 降到 751。

**Q：为什么两阶段搜索要分开 LFA 和 DLSA，而不是一起搜？**
A：LFA 一次改动就会改变 DRAM 张量集合，之前调好的 DLSA 可能失效；同时第一阶段减少 fmap 相关 DRAM 访问后，剩余访问以权重为主，而权重依赖少、更容易被提前或推后，所以第二阶段的空间反而更大。Buffer Allocator 用每轮回收 10% buffer 的方式防止第一阶段独占 buffer。

**Q：2.11× 和 37.3% 是怎么来的？**
A：都是相对 Cocco、跨 5 个 CNN 工作负载与 GPT-2 的 prefill/decode、batch 1～64 的平均。第一阶段 1.82× 性能、−37.3% 能耗；第二阶段再把性能乘 1.16×，合计 2.11×，距理论最大利用率平均 3.1%。能耗收益全部来自第一阶段。

**Q：SoMa 对 LLM 给了什么结论？对编译器意味着什么？**
A：decode 阶段计算密度极低，DRAM 调度几乎无效（1.14× / 3.1%），且 batch 增大后 KV cache 与权重相当，利用率增长趋缓（最高 5.84%）。意味着 decode 应优先优化权重/KV 布局与带宽，prefill 仍可从融合与调度中受益（2.55×）。

**Q：这套方法能直接搬到 Ascend 这类多级存储的 NPU 上吗？**
A：框架层面可以——作者强调模块化，替换核阵列调度器与指令生成器即可移植。但 SoMa 只建模单级 GBUF，L1/L0/UB 之间的搬运时序需要由替换进去的核内调度器处理，这是移植时要补的主要工作。

## 8. 参考资料

- 原文：[arXiv:2501.12634](https://arxiv.org/abs/2501.12634)（v1，HPCA 2025）
- 开源：[SET-Scheduling-Project/SoMa-HPCA2025](https://github.com/SET-Scheduling-Project/SoMa-HPCA2025)（AGPL-3.0）；Zenodo 存档 10.5281/zenodo.14599935
- 基线与前作：Tan, Zhu, Ma, Cocco, ASPLOS'24（[DOI](https://doi.org/10.1145/3617232.3624865)）；Cai et al., SET, ISCA'23（[DOI](https://doi.org/10.1145/3579371.3589048)）；Cai et al., Gemini, HPCA'24；Mei et al., DeFiNES, HPCA'23；Alwani et al., Fused-Layer CNN Accelerators, MICRO'16
- 评估器参考：Kwon et al., Maestro, MICRO'19；Huang et al., CoSA, ISCA'21
- 硬件参考：Jouppi et al., TPUv4i, ISCA'21；Jouppi et al., TPU ISCA'17；Liao et al., DaVinci, Hot Chips 2019；Firoozshahian et al., MTIA, ISCA'23
- LLM 计算密度：Patel et al., Splitwise, ISCA'24

<!-- 事实核对记录
1. 2.11× / 37.3%：来自 §VI-B 正文（Fig. 6 描述），第一阶段 1.82× / −37.3%，第二阶段 ×1.16，最终 2.11× / −37.3%；逐网络数字亦来自 §VI-B。
2. 核阵列能耗 −34.8%、DRAM 能耗 −44.3%、tile 数 7962→751、LG 13.0→2.5、FLG 3.9 均来自 §VI-B1。
3. 利用率 52.69%/62.64%/72.45%/45.84% 来自 §III-B；decode 利用率来自 §VI-B；ResNet-50 实例 1.57× / −36.1% / 1.25× / 合计 1.96× 来自 §VII-B。
4. "Cocco 仅探索融合哪些层带来 1.89%～50.33%"来自 §I 引言。
5. 硬件与工作负载参数来自 §VI-A；Artifact 信息来自附录 A。
6. arXiv v1 页眉为 "HPCA 2025 Submission #78 Confidential Draft"，任务分配标注 HPCA 2025；本文按 HPCA 2025 引用并注明。
7. 全文约 8800 英文词为按 HTML 正文（不含参考文献）估算。
-->
