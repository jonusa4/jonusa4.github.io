---
title: AI Infra 论文精读（05）：FADiff——用可微代价模型同时搜索层内映射与层间融合
date: 2026-12-23 11:00:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, Fused-Layer, 算子融合, 端侧, LLM, 性能优化]
math: true
mermaid: true
---

> 论文：FADiff: Fusion-Aware Differentiable Optimization for DNN Scheduling on Tensor Accelerators（Shuao Jia, Zichao Ling, Kang Zhao, Jianwang Zhai / 北京邮电大学；Chen Bai / 复旦大学；Bei Yu / 香港中文大学；ASPDAC 2027，arXiv v3 2026-10）· [arXiv:2511.22348](https://arxiv.org/abs/2511.22348) · 代码：论文未给出链接 · 本文约 12000 字，阅读约 50 分钟。覆盖范围：arXiv 全文 v3（HTML 版，无附录；图 2(a) 的硬件参数表与图 4–8 的数据点未被 HTML 渲染，本文只核对正文与表 1）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | FADiff: Fusion-Aware Differentiable Optimization for DNN Scheduling on Tensor Accelerators |
| 作者与机构 | Shuao Jia、Zichao Ling、Kang Zhao、Jianwang Zhai（通信作者，北京邮电大学）；Chen Bai（复旦大学）；Bei Yu（香港中文大学）【原文 作者栏】 |
| 发表时间、会议或期刊 | 32nd Asia and South Pacific Design Automation Conference（ASPDAC '27），2027 年 1 月 25–28 日，东京；DOI 10.1145/3840404.3848216；arXiv 2511.22348v3，2026 年 10 月 26 日【原文 页眉】 |
| 原文与官方代码链接 | [arXiv:2511.22348](https://arxiv.org/abs/2511.22348)；论文正文未给出代码仓库链接 |
| 研究领域 | DNN 编译器 / 加速器映射的空间探索（mapping DSE）；可微代价模型；层融合 |
| 研究对象及硬件平台 | CNN（VGG16/19、MobileNetV1、ResNet18）与 GPT-3-6.7B 的 MHA/FFN 块；Gemmini 生成器两种配置：大（32×32 脉动阵列、64 KB L1、512 KB L2）与小（16×16、8 KB L1/L2）【原文 §4.1】 |
| 阅读难度与前置知识 | 中等偏难。需要：loop tiling 与数据流（Timeloop 术语）、Gumbel-Softmax 与直通估计、约束规划（CP-SAT）、增广拉格朗日法、自动微分 |
| 复现条件 | 论文未公开代码；需自行实现式 (3)–(16) 的可微代价模型、CP-SAT 枚举与多起点梯度搜索；硬件参数取自 DOSA 与 CACTI【原文 §4.1】 |

**一句话总结**：FADiff 把"每层怎么分块（层内映射）"和"哪些层融合在一起（层间融合）"写进同一个可微的能量-延迟模型，用连续松弛 + 周期性投影到 CP-SAT 预枚举的合法候选、用 Gumbel-STE 选择融合模板、用增广拉格朗日惩罚维持可行性，以多起点梯度下降直接优化 EDP。【原文 §3】

**原来有什么问题？** 启发式搜索（TVM、DeFiNES、SoMa、Klotski）与学习式搜索（主动学习、深度高斯迁移学习）收敛慢、可解释性差；已有的可微方法（DOSA、Felix）只能逐层优化映射，因为"融合哪些层"是离散决策，没有自然梯度。【原文 §1】

**作者发现了什么？** 融合决策虽然离散，但可以用"每层连续的分块因子 + 每个内核的融合模板 logits"两组参数统一表示，模板选择用 Gumbel-Softmax 松弛，分块因子用连续松弛并周期性投影到合法候选，整个 EDP 目标可以对两组参数自动求导。【原文 §3.1】

**提出了什么？** 一个同时刻画层内映射与层间融合的可微解析代价模型；把合法性约束嵌入 CP-SAT 预枚举、把增广拉格朗日惩罚加入目标；多起点端到端优化算法（Algorithm 1）。【原文 §1 贡献列表】

**效果如何？** 在 5 个工作负载 × 2 种 Gemmini 配置上，EDP 全部最低，相对各自最强基线平均降低 38.8%；同等预算下比遗传算法与贝叶斯优化更快收敛到更低 EDP。【原文 §4.3、图 5、表 1】

**有哪些限制？** 融合的收益只在代价模型里体现为"中间张量留在片上"，延迟模型按层求和、没有建模融合带来的流水重叠；候选池有上限；仅评估了 Gemmini；没有公开代码；在小 Gemmini 上的 ResNet18 相对最强基线只降 1.2%。【原文 表 1；其余为本文 §11 分析】

**全文阅读地图**：§1 背景（映射与融合的联合空间）→ §2 问题（DAG、最小化 EDP、片上容量与数据流约束）→ §3.1 连续表示（分块因子 + 融合模板 logits）→ §3.2 可微代价模型（式 3–12）→ §3.3 约束（式 13–16，硬约束 + 软惩罚）→ §3.4 多起点优化（Algorithm 1）→ §4 实验（代价模型验证、与 GA/BO/DOSA 对比、消融）。

## 3. 背景知识与技术演进

### 3.1 技术演进五问

**1. 最原始的方案是什么？为什么当时采用它？** 【原文 §1】最早把模型部署到张量加速器上依赖手工指定的分块与调度，随后出现以 Timeloop/Accelergy【原文 §4.2 引用】为代表的解析代价模型，让"给定一个映射，算出访存、延迟与能量"成为可能。采用解析模型的原因是它比周期精确模拟器快几个数量级，又能保持排序一致。

**2. 传统方案的计算流程、数据流和复杂度是什么？** 【原文 §1】传统 DSE 是"枚举—评估"循环：枚举器生成候选映射（启发式如 TVM、DeFiNES、SoMa、Klotski，或学习式如主动学习、深度高斯迁移学习），评估器用代价模型打分，反复迭代逼近 Pareto 前沿。设每层有 $m$ 种合法映射、$L$ 层，则逐层独立的搜索空间为 $m^L$；若再考虑相邻层是否融合，每一对相邻层多一个二值决策，空间至少再乘 $2^{L-1}$。

**3. 规模扩大或硬件变化时出现什么瓶颈？** 【原文 §1】"as networks deepen and accelerator architectures grow more complex, this coupled mapping-fusion space becomes prohibitively difficult to explore"。基于高斯过程的贝叶斯优化要反转 $N\times N$ 协方差矩阵，代价 $O(N^3)$，高维空间里 $N$ 迅速增长。

**4. 之前的改进方案解决了什么、遗留了什么？** 【原文 §1】DOSA 与 Felix 开创了"把离散设计空间写成可微的能量/延迟模型，用梯度下降搜索"的范式，解决了收敛速度与可解释性问题（"analytical gradients in a theoretically sound way … explicitly modeling parameter sensitivities"）；但它们只做逐层映射优化，融合仍交给独立的启发式或学习式 pass，因此无法全局协同优化融合结构与层内映射。根本原因是融合决策天然离散，"choosing which layers to merge admits no natural gradient"。启发式一侧，SoMa 关注 DRAM 通信调度空间的识别与探索，Klotski 面向数据流架构做模型编排；学习式一侧，主动学习与深度高斯迁移学习分别用代理模型与经验迁移减少评估次数——它们的共同问题是"iterative surrogate evaluation and empirical search"，收敛慢、可解释性差、缺理论支撑。

**5. 本文处于技术演进的哪个位置？** 【推导】FADiff 是"可微 DSE"这条线上第一个把层间融合纳入同一可微框架的工作（图 1：(A) 启发式/学习式只探索局部子区域，(B) 逐层梯度法困在单轴，(C) 本文在联合空间中搜索）。

### 3.2 前置概念

**映射（Mapping）与分块因子。** 【原文 §3.1】一层卷积的映射由所有问题维度在所有存储层级上的分块因子完全决定。FADiff 采用 7 维问题空间 $\{N,K,C,P,Q,R,S\}$：$N$ 批大小，$K$/$C$ 输出/输入通道，$P$/$Q$ 输出空间维，$R$/$S$ 卷积核高宽；GEMM 令 $P=Q=R=S=1$。存储层次 4 级：$L3$（DRAM）、$L2$（scratchpad）、$L1$（累加器）、$L0$（PE 寄存器）。时间分块因子 $T_{t,d,m}$ 表示维度 $d$ 在第 $m$ 级被循环的次数，空间分块因子 $T_{s,d,m}$ 表示维度 $d$ 在第 $m$ 级被展开到硬件并行的份数。

最小例子【推演】：一层 $K=8$ 的 GEMM，若 $T_{s,K,0}=4,\ T_{t,K,2}=2$，表示 4 个 PE 同时各算一个输出通道，剩下 2 组输出通道在 $L2$ 层以循环方式分两次完成。

**数据流与融合（Fusion）。** 【原文 §1、§3.1】层内映射决定数据复用与访存；层间融合把连续层分到一组联合执行，使中间张量留在片上，减少片外访存。融合的合法性由生产者-消费者的张量依赖决定（§2 的 DAG 边）。

**可微松弛、Gumbel-Softmax 与直通估计（STE）。** 【原文 §3.1】离散选择没有梯度；Gumbel-Softmax 用可学习 logits 加 Gumbel 噪声做 softmax，得到各类别的松弛概率（式 1）；STE 前向取硬样本、反向按软概率回传梯度。

**CP-SAT 与增广拉格朗日法。** 【原文 §3.1、§3.3】CP-SAT 是约束规划求解器，用于在硬约束下枚举所有合法候选；增广拉格朗日法把约束 $g(x)\le 0$ 以 $\lambda g(x)+\tfrac{\mu}{2}\max(0,g(x))^2$ 的形式加入目标，并提供可微的"推回可行域"的梯度。

**能量-延迟积（EDP）。** 【原文 §2】优化目标，单位是能量×时间。

**Roofline 与多播复用。** 【原文 §3.2，式 7、式 10】roofline 模型把一层延迟写成"计算时间与各级访存时间取最大"，隐含计算与访存完全重叠。多播复用因子 $\mathrm{Bcast}_T$ 的直观含义：若输出通道维 $K$ 被展开到 4 个 PE，则同一份输入激活可以同时喂给这 4 个 PE，从最内级缓冲读出的次数就减少为 $1/4$；同理 $P$ 方向展开让权重被多播。最小例子【推演】：$\mathrm{Ops}=4608$，$T_{s,K,0}=4$，则输入的 PE 供给读 $=1152$；若改成 $T_{s,K,0}=8$，降到 576，但 $P$ 方向展开必须相应缩小，权重的供给读就会上升——这就是分块因子之间此消彼长的来源。

**Gumbel-Softmax 的最小例子【推演】**：两个模板、logits $l=(0,0.3)$、温度 $\lambda=8$，采样到噪声 $g=(1.2,-0.5)$，则 $p\propto(e^{0.15},e^{-0.025})=(1.162,0.975)$，归一化为 $(0.544,0.456)$；温度越低，同样的 logit 差异被放大得越厉害，$\lambda\to0.1$ 时几乎变成硬选择。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 启发式搜索（TVM、DeFiNES、SoMa、Klotski）【原文 §1】 | 枚举 + 代价评估 | 成熟、可解释 | 组合爆炸、收敛慢 | 用解析梯度替代迭代评估 |
| 学习式（主动学习、深度高斯迁移学习）【原文 §1】 | 代理模型 / 经验迁移 | 减少评估次数 | 依赖代理精度、缺理论支撑 | 直接对可微模型求导 |
| 贝叶斯优化【原文 §1】 | 高斯过程代理 | 小空间有效 | $O(N^3)$，高维不可行 | 梯度下降 |
| DOSA、Felix【原文 §1】 | 可微能量/延迟模型 | 收敛快、可解释 | 只做逐层映射，不建模融合 | 融合模板 logits 与分块因子联合可微 |
| FADiff【原文 §3】 | 统一可微模型 + CP-SAT 预枚举 + 增广拉格朗日 + 多起点 | 联合空间、始终可行 | 模型近似、候选池上限、无公开代码 | — |

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：FADiff 的关键不是"用梯度下降"，而是让梯度能够穿过"融合哪些层"这个离散决策——方法是把融合表示为模板的松弛概率，把分块表示为可投影的连续因子。</div>

## 4. 问题定义与瓶颈分析

### 4.1 输入、输出、目标、约束与假设

【原文 §2】DNN 建模为有向无环图 $G=(V,E)$，顶点是算子层，边是张量依赖（决定融合合法性）。一个部署策略 = 网络在目标硬件上完整的时空执行方式，由层内映射与层间融合共同决定。目标：在片上缓冲容量与数据流约束下最小化 EDP。假设：4 级存储层次、张量加速器（脉动阵列）、单层代价可由分块因子解析计算、层间延迟可直接相加【原文 §3.1、§3.2】。

### 4.2 根因与表面现象

【推导】表面现象是"DSE 慢且结果不够好"。根因有两个：
1. **离散性**：分块因子是整数且必须恰好铺满维度，融合是离散选择；两者都无法直接求导。已有可微方法只能对分块做连续松弛，对融合无能为力。
2. **耦合性**：融合是否划算取决于融合组内各层的 tile 是否对齐、中间张量能否留在片上——而这些又由分块因子决定。分开优化（先融合再映射，或反之）会错过"为融合而调 tile"的解。

### 4.3 为什么现有方案不能直接解决

【原文 §1 + 推导】三条路线各有结构性障碍：
- **贝叶斯优化**：高斯过程要对 $N$ 个已评估样本求协方差矩阵的逆，代价 $O(N^3)$。以 §6.4 的两层网络为例，每层至少 7 个维度 × 4 个层级 ≈ 28 个分块变量，再加 1 个融合决策；要让代理模型在 29 维空间里有意义，样本数 $N$ 至少数百，$N^3$ 达 $10^7$ 量级的矩阵运算每轮迭代都要重做。论文的原话是"BO quickly intractable"。
- **遗传算法 / 随机搜索**：评估次数随空间体积线性增长，而空间是"astronomically large"【原文 §4.3】；GA 还容易过早收敛。
- **逐层可微方法（DOSA、Felix）**：对分块因子有梯度，但融合是离散变量，"This discontinuity breaks the assumptions underlying standard backpropagation"，所以只能逐层独立优化，融合交给另外的 pass。结果是"先定融合、再调 tile"或"先调 tile、再看能否融合"，两者都错过了为融合量身定做 tile 的解。

### 4.4 最小定量例子

【推演】两层卷积，第一层输出 128 个元素。不融合时这 128 个元素写一次 DRAM、再读一次；融合且 tile 对齐时，它们只需写入 $L2$ scratchpad 并从那里被读取。在本文 §6 的归一化能耗下，这一项节省约 4 万单位能量，占两层总能耗的 20%。但融合要求第一层的输出 tile 与第二层的输入 tile 形状一致；如果第二层的输入 tile 需要的通道数不是第一层 $K$ 的整数倍，融合就不可行——这就是必须联合搜索的原因。

## 5. 核心洞察与创新点

### 5.1 创新一：统一刻画映射与融合的可微解析代价模型

**观察到什么？** 【原文 §3.2】数据搬运在张量加速器中同时主导延迟与能量，而搬运量是分块因子的显式函数；融合对代价的影响可以通过"中间张量驻留片上"在同一个函数里表达。

**为什么可以利用？** 【推导】因为分块因子到各级存储流量的映射（式 3–9）是乘积形式，对连续因子也可微；融合只改变中间张量"落在哪一级存储"，不改变公式的形状。

**改变了哪一步？** 把"融合 pass"与"映射 pass"合并成一次对 $\Theta$ 的梯度优化（式 2）。

**代价？** 模型是解析近似：访存量预测 96% 准确，能量排序 Kendall $\tau=0.78$【原文 §4.2】。

### 5.2 创新二：连续松弛 + CP-SAT 预枚举 + 周期投影

【原文 §3.1、§3.4】每层的合法映射由 CP-SAT 预先枚举（含硬约束），连续因子在松弛空间中沿梯度移动，每 $\Delta$ 步投影到最近的合法候选；这样既避免了在巨大离散空间上直接做离散选择，又保证每一步投影后的解合法。

### 5.3 创新三：基于内核模板的融合表示与 Gumbel-STE 选择

【原文 §3.1、图 3】模型先编译为图级 IR，做窥孔融合（ReLU、Clip 并入前面的计算密集层），再切成可优化的子图——"内核"（kernel），典型拓扑有 attention、residual、fork-join、chain。每个内核 $k$ 有一个模板库 $\mathcal{T}_k$，模板编码融合算子组 $\mathcal{G}_{k,\tau}$（深度决定中间缓冲占用）、tile 对齐约束与中间张量驻留约束，全部由 CP-SAT 生成。模板选择用 Gumbel-Softmax + STE（式 1）。融合于是变成两级问题：每个内核选模板（离散）+ 融合组内联合映射（连续）。

### 5.4 创新四：增广拉格朗日惩罚 + 多起点

【原文 §3.3、§3.4】三类约束（映射合法性、容量、tile 对齐）既作为 CP-SAT 的硬约束，也作为可微的惩罚项引导连续轨迹；$N$ 条轨迹以 maximin 准则初始化以覆盖非凸 landscape。

### 5.5 去掉某项创新会怎样

【推导，结合原文消融】
- 去掉**融合建模**：退化为 DOSA，表 1 中 DOSA 在 Large Gemmini 上平均 EDP 为 FADiff 的 1.87 倍（$2.971\times10^{13}$ 对 $1.587\times10^{13}$），在 Small Gemmini 上为 4.94 倍（$4.024\times10^{14}$ 对 $8.143\times10^{13}$）——片上资源越紧张，联合优化越重要。
- 去掉**连续松弛**、改用 Gumbel-Softmax 直接在候选上选：图 8 显示它在空间变大时退化最严重，因为加权平均的前向不再对应任何合法映射【原文 §4.4】。
- 去掉**增广拉格朗日**：连续轨迹可能漂移到远离任何合法候选的区域，投影后的解"合法但不优"；论文的表述是惩罚项让最终投影"yield strong—not merely legal—solutions"【原文 §3.4】。
- 去掉**多起点**：非凸 landscape 下单条轨迹依赖初始化；图 6 显示 GA 热启动对规则 CNN 有益、对 GPT-3 有害，说明没有一种初始化通吃，多起点是必要的保险。

### 5.6 新旧方案对照与数据流图

| 维度 | 逐层可微（DOSA/Felix） | FADiff |
|---|---|---|
| 决策变量 | 每层分块因子 | 分块因子 $\cup$ 每内核模板 logits（式 2） |
| 融合 | 不建模 / 交给独立 pass | 模板选择，组内联合映射 |
| 可行性 | 投影 | CP-SAT 硬约束 + 增广拉格朗日软约束 + 投影 |
| 搜索 | 梯度下降 | 多起点梯度下降 + Gumbel-STE |

```text
不融合（左）                          融合 L1+L2，tile 对齐（右）
L1: W,I ← DRAM ; O → DRAM             L1: W,I ← DRAM ; O → L2 scratchpad
L2: W,I ← DRAM(=L1 的 O) ; O → DRAM   L2: W ← DRAM, I ← L2 ; O → DRAM
中间张量 DRAM 往返: 128 写 + 128 读     中间张量 DRAM 往返: 0
```

```mermaid
flowchart LR
  A[ONNX 图] --> B[图级 IR + 窥孔融合]
  B --> C[切分为内核 kernel]
  C --> D[CP-SAT: 每层合法映射候选池<br/>+ 每内核融合模板库]
  D --> E[连续分块因子 + 模板 logits<br/>maximin 多起点初始化]
  E --> F[Gumbel-STE 采样模板]
  F --> G[可微代价模型 EDP<br/>+ 增广拉格朗日惩罚]
  G --> H[梯度下降]
  H --> I{每 Δ 步}
  I -- 投影 --> J[投影到最近合法候选]
  J --> F
  H -- 收敛 --> K[离散化, 取最优轨迹]
```

**图 A（§5.6，补）：单条轨迹的状态机**——上面一张图是编译/优化流水线，这张状态图跟踪一条轨迹从 maximin 初始化到被选中或淘汰的全过程：STE 采样 → 可微评估 → 梯度步 → 每 $\Delta$ 步投影，收敛后离散化评估。

```mermaid
stateDiagram-v2
  state "maximin 初始化起点 Θ_n" as S0
  state "Gumbel-STE 采样模板 τ_k" as S1
  state "可微评估 J（EDP + 增广拉格朗日惩罚）" as S2
  state "梯度步 Θ ← Θ − η∇J，更新乘子 λ_j" as S3
  state "投影到最近合法候选" as S4
  state "离散化后评估 EDP" as S5
  state "最优轨迹（全局返回）" as S6
  state "被淘汰轨迹" as S7
  [*] --> S0
  S0 --> S1
  S1 --> S2
  S2 --> S3
  S3 --> S1 : 未到 Δ 的倍数且未收敛
  S3 --> S4 : 每 Δ 步
  S4 --> S1 : 未收敛
  S3 --> S5 : 收敛
  S5 --> S6 : N 条轨迹中 EDP 最低
  S5 --> S7 : 其余轨迹
  S6 --> [*]
  S7 --> [*]
```

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值范围 | 决策变量？ |
|---|---|---|---|---|
| $d\in\{N,K,C,P,Q,R,S\}$ | 问题维度 | — | 正整数 | 否 |
| $m\in\{0,1,2,3\}$ | 存储层级，$L3$ 为 DRAM、$L0$ 为 PE 寄存器 | — | — | 否 |
| $T_{t,d,m}$ | 维度 $d$ 在第 $m$ 级的时间分块因子 | 无量纲 | 连续松弛，$\ge 1$ | 是 |
| $T_{s,d,m}$ | 维度 $d$ 在第 $m$ 级的空间分块因子 | 无量纲 | 连续松弛 | 是 |
| $\mathcal{D}(T)$ | 张量 $T$ 关联的维度集合，权重为 $\{R,S,C,K\}$ | — | — | 否 |
| $\mathrm{Ops}$ | 一层的 MAC 数 | 次 | — | 否 |
| $\mathrm{Bcast}_T,\ \mathrm{Reduce}_T$ | 多播复用因子、空间归约因子 | 无量纲 | — | 否 |
| $N_{\mathrm{PE}}$ | PE 阵列大小 | 个 | Gemmini 为 1024 或 256 | 否 |
| $C_i$ | 第 $i$ 级物理容量 | 元素 | — | 否 |
| $l_{k,\tau},\ p_{k,\tau}$ | 内核 $k$ 选模板 $\tau$ 的 logit 与松弛概率 | — | 实数 / $[0,1]$ | 是 |
| $g_{k,\tau},\ \lambda$ | Gumbel 噪声、温度 | — | $\lambda$: $8\to1\to0.1$【原文 §4.3】 | 否 |
| $\mathrm{EPA}_i,\ \mathrm{EnergyPerOp},\ BW_i$ | 各级单位访问能量、单次 MAC 能量、各级带宽 | 归一化 | 本文取 EPA $=(0.1,1,10,100)$，$\mathrm{EnergyPerOp}=1$，$BW=(8,8,4,1)$【推演】 | 否 |

### 6.2 式 (3)–(5)：填充流量

【原文 §3.2】对张量 $T\in\{I,W\}$，填入第 $i$ 级的流量：

$$\mathrm{Fill}(L_i,T)=\mathrm{TileSize}(i,T)\cdot\mathrm{FetchCount}(i,T)$$

$$\mathrm{TileSize}(i,T)=\prod_{d\in\mathcal{D}(T)}\prod_{k=0}^{i}T_{t,d,k}\,T_{s,d,k},\qquad \mathrm{FetchCount}(i,T)=\prod_{d\in\mathcal{D}(T)}\prod_{k=i+1}^{M}T_{t,d,k}$$

**七步推导：**
1. **解决什么问题？** 给定分块因子，算出每一级存储要写入多少数据，这是能量与带宽估计的输入。
2. **出发点？** 第 $i$ 级保存的是"内层所有分块因子的乘积"那么大的一块数据；它要被重新装入的次数等于"外层所有时间循环的迭代次数"。
3. **TileSize 的依据：** 第 0 到 $i$ 级的所有因子（时间与空间）相乘，就是第 $i$ 级一个 tile 在维度 $d$ 上的长度；对 $T$ 关联的所有维度连乘得到元素数。
4. **FetchCount 的依据：** 第 $i+1$ 到最外层 $M$ 级的时间因子是 tile 被重新装载的次数；空间因子不产生重复装载（它们是并行的）。
5. **两者相乘的物理含义：** 第 $i$ 级的总写入量 = 单块大小 × 装载次数。
6. **成立条件：** 分块因子恰好铺满维度（式 14）；各维独立；输入 tile 按乘积形式计算（见下文的 halo 说明）。
7. **可微性：** 全是乘积，$\partial\,\mathrm{Fill}/\partial T_{t,d,k}$ 直接可求。

**一个有用的恒等式【推导】**：把式 (14) 代入式 (3)–(5)，得到

$$\mathrm{Fill}(L_i,T)=\Big(\prod_{d\in\mathcal{D}(T)}D_d\Big)\cdot\prod_{d\in\mathcal{D}(T)}\frac{T_{s,d,\le i}}{T_{s,d,\le M}}$$

即"第 $i$ 级的填充量 = 张量总大小 × 内层空间展开占全部空间展开的比例"。它说明：时间分块因子怎么分配根本不影响填充总量，填充量只由**空间展开放在哪一级**决定；时间因子影响的是各级的 tile 大小（容量占用）和 PE 供给读。这也解释了 §6.4 手算中 $W$、$I$ 的 Fill 在每一级都相同的现象——本例所有空间展开都在 $L0$。若把一部分 $K$ 的空间展开挪到 $L2$（例如脉动阵列的二级展开），内层 $L0$、$L1$ 的填充量就会按比例下降。

**数值稳定性【推演】**：分块因子的连乘在真实网络（如 $K=4096$、$P=Q=1024$）下会超出 float32 的精度舒适区，工程上应在对数域累加 $\log T$ 再取指数，或直接把 $\log T$ 作为优化变量；论文未说明其实现细节。

**延迟与能量（式 10–12）的七步**：(1) 目标是给每个候选一个可比较的时间/能量标量；(2) 出发点是 roofline——计算与访存各自需要的时间取较大者；(3) 计算项 $\mathrm{Ops}/\mathrm{PEs}$，$\mathrm{PEs}$ 由 $L0$ 的空间因子乘积决定；(4) 访存项对每一级取 $\mathrm{Access}(L_i)/BW_i$ 再取最大，意味着瓶颈由最慢的一级决定；(5) 层间求和得到总延迟；(6) 能量把计算与每一级的访问量分别乘以单位能量后相加，不做 max，因为能量是可加量；(7) 成立条件是完全重叠、忽略启动/排空与同步，且各层串行。

**读流量（式 6–7）与写回（式 8–9）**【原文 §3.2】：存储级之间的读 $\mathrm{Read}(L_{i+1},T)=\mathrm{TileSize}(i,T)\cdot\mathrm{FetchCount}(i,T)$，等于填入下一级的量，无多播；供给 PE 的读 $\mathrm{Read}(L_0,T)=\mathrm{Ops}/\mathrm{Bcast}_T$，其中 $\mathrm{Bcast}_T=\prod_{d\notin\mathcal{D}(T)}T_{s,d,0}$——不在 $T$ 索引中的维度被空间展开得越多，同一份数据被多播给越多 PE，读次数越少。完成的输出 tile 从 $L1$ 排到 DRAM：$\mathrm{WriteBack}=\mathrm{TileSize}\cdot\mathrm{WriteCount}$；部分和在 PE 阵列内空间归约后写入 $L1$：$\mathrm{WriteBack}(L_1,T)=\mathrm{Ops}/\mathrm{Reduce}_T$。

**延迟与能量（式 10–12）**【原文 §3.2】：roofline 式，计算与访存完全重叠，取最大值；总延迟按层求和。能量 = 计算能量 + 各级访问量 × 单位能量。目标函数为 EDP，所有分量可微，梯度由自动微分得到。

### 6.3 离散决策的连续表示

**分块因子。** 【原文 §3.1】除最外层外的各级因子作为连续变量优化；最外层因子由维度总长除以内部因子得到，保证乘积不超过维度；增广拉格朗日项保证 $T_{d,m}\ge 1$；每 $\Delta$ 步投影到 CP-SAT 枚举的最近合法候选。【推导】这样做的理由是：式 (14) 要求每维因子连乘恰好等于维度长度 $D_d$，若把最外层因子写成 $D_d/\prod_{k<M}T_{d,k}$，等式自动成立，少一个等式约束；代价是当内部因子连乘超过 $D_d$ 时最外层因子会小于 1，所以要再用惩罚项把它推回 $\ge 1$。

**融合决策。** 【原文 §3.1，式 1】

$$p_{k,\tau}=\frac{\exp\big((l_{k,\tau}+g_{k,\tau})/\lambda\big)}{\sum_{\tau'\in\mathcal{T}_k}\exp\big((l_{k,\tau'}+g_{k,\tau'})/\lambda\big)}$$

【推导】读法：每个内核一组 logits，前向用 Gumbel 噪声扰动后取硬样本（STE），反向按 $p_{k,\tau}$ 回传，于是"选哪个融合模板"获得了梯度。温度 $\lambda$ 从 8 退火到 0.1【原文 §4.3】：前期探索、后期 exploit。

**增广拉格朗日项的作用。** 【原文 §3.3】对三类约束（式 13：空间并行度 $\prod_d T_{s,d,m}\le N_{\mathrm{PE}}$；式 14：$\prod_m T_{t,d,m}T_{s,d,m}=D_d$；式 15：融合组内权重与激活同时驻留 $\le C_i$；式 16：生产者输出 tile = 消费者输入 tile），目标写成

$$\mathcal{J}(\Theta)=\mathrm{EDP}(\Theta)+\sum_j\Big[\lambda_j\,g_j(\Theta)+\frac{\mu}{2}\max\big(0,g_j(\Theta)\big)^2\Big]$$

【推演，形式按标准增广拉格朗日写法，论文只说明"add an augmented-Lagrangian penalty term"】其中 $g_j\le 0$ 为不等式约束。一次项提供"推回可行域"的恒定梯度，二次项随违反程度增大；乘子 $\lambda_j$ 在外层迭代中更新，使轨迹在投影前就停留在合法且高质量的邻域。

### 6.4 手算：两层网络的一次代价评估（含融合节省）

**工作负载【推演】**：L1 为卷积 $N{=}1,K{=}8,C{=}4,P{=}Q{=}4,R{=}S{=}3$，$\mathrm{Ops}=8\cdot4\cdot16\cdot9=4608$，权重 288、输出 128 个元素；L2 为卷积 $K{=}4,C{=}8,P{=}Q{=}2,R{=}S{=}3$，$\mathrm{Ops}=4\cdot8\cdot4\cdot9=1152$，权重 288、输入（按式 4 乘积形式）288、输出 16。L2 的输入通道 8 等于 L1 的 $K$，两者构成一个 chain 内核。

**L1 的映射【推演】**：

| 层级 | 空间因子 $T_{s}$ | 时间因子 $T_{t}$ |
|---|---|---|
| $L0$ | $K{:}4,\ P{:}2$（8 个 PE） | — |
| $L1$ | — | $C{:}2,\ Q{:}2$ |
| $L2$ | — | $K{:}2,\ P{:}2,\ R{:}3,\ S{:}3,\ C{:}2$ |
| $L3$ | — | $Q{:}2$ |

验证式 (14)：$K=4\cdot2=8$，$P=2\cdot2=4$，$Q=2\cdot2=4$，$C=2\cdot2=4$，$R=S=3$ ✓；式 (13)：$4\cdot2=8\le N_{\mathrm{PE}}=8$ ✓。

**L1 的各级流量【推演，按式 3–9】**：

| 张量 | 量 | $L0$ | $L1$ | $L2$ | $L3$ |
|---|---|---|---|---|---|
| $W$ | TileSize | 4 | 8 | 288 | 288 |
| | FetchCount | 72 | 36 | 1 | 1 |
| | Fill | 288 | 288 | 288 | 288 |
| $I$ | TileSize | 2 | 8 | 288 | 576 |
| | FetchCount | 288 | 72 | 2 | 1 |
| | Fill | 576 | 576 | 576 | 576 |
| $O$ | 累加写入（式 9，$\mathrm{Reduce}_O=1$） | — | 4608 | — | — |
| | 排出（式 8，$16\times 8$） | — | 128 读 | — | 128 写 |
| PE 供给读（式 7） | $W$: $4608/2$；$I$: $4608/4$ | 2304 + 1152 | — | — | — |

【推演】按"写入该级 + 从该级读到下一级 + PE 读（仅 $L0$）+ 写回"的口径汇总：$\mathrm{Access}(L_0)=864+3456=4320$；$\mathrm{Access}(L_1)=864+864+4608+128=6464$；$\mathrm{Access}(L_2)=864+864=1728$；$\mathrm{Access}(L_3)=864+128=992$。

能量：$E=4608+0.1\cdot4320+1\cdot6464+10\cdot1728+100\cdot992=4608+432+6464+17280+99200=127984$。
延迟：$\max(4608/8,\ 4320/8,\ 6464/8,\ 1728/4,\ 992/1)=\max(576,540,808,432,992)=992$。

**L2 的映射与代价【推演】**：$L0$：$T_{s,K}=4,T_{s,P}=2$；$L1$：$T_{t,C}=4,T_{t,Q}=2$；$L2$：$T_{t,R}=3,T_{t,S}=3,T_{t,C}=2$；$L3$ 无循环。同法算得 $W$、$I$ 的 Fill 在每级均为 288，$\mathrm{Access}=(1440,2320,1152,592)$，$E=1152+144+2320+11520+59200=74336$，$T=\max(144,180,290,288,592)=592$。

**不融合**：$E=202320$，$T=1584$，$\mathrm{EDP}=3.20\times10^{8}$。

**融合 L1+L2（chain 模板，tile 对齐）**：L1 的输出 tile 不再写 DRAM 而写入 $L2$ scratchpad；L2 的输入不再从 DRAM 读。【推演】按式 (4) 的乘积形式，L2 的输入 tile 计为 288（它把 $R,S$ 维也计入，是 halo 的上界近似；按对齐后的实际中间张量应为 L1 的输出 tile 128 个元素）。于是：
- L1：$\mathrm{Access}(L_2)=1728+128=1856$，$\mathrm{Access}(L_3)=864$ → $E=4608+432+6464+18560+86400=116464$，$T=\max(576,540,808,464,864)=864$。
- L2：$\mathrm{Access}(L_3)=288+16=304$ → $E=1152+144+2320+11520+30400=45536$，$T=\max(144,180,290,288,304)=304$。
- 合计：$E=162000$（−19.9%），$T=1168$（−26.3%），$\mathrm{EDP}=1.89\times10^{8}$（−41.0%）。节省的 DRAM 访问 $=1584-1168=416$ 次读写，对应能量 $416\times100-128\times10=40320$，与 $E$ 的差值一致。

**tile 对齐检查（式 16）**【推演】：融合组内 L1 的输出 tile $(o_p,o_q,o_k)$ 必须等于 L2 的输入 tile $(i_h,i_w,i_c)$。上表中 L1 在 $L2$ 级的输出 tile 为 $K{:}8\times P{:}4\times Q{:}4$，而 L2 的输入 tile 为 $P{:}2\times Q{:}4\times C{:}8$，空间维不匹配。把 L1 的 $P$ 循环从 $L2$ 移到 $L3$（$T_{t,P,2}=1,\ T_{t,P,3}=2$）后输出 tile 变为 $8\times2\times4$，与 L2 的输入 tile 对齐；在乘积形式下各级流量不变，但 $L2$ 的输入 tile 占用从 288 降到 144。这正是 CP-SAT 在预枚举时要替梯度法排除的非法组合。

**边界与数值说明【推演】**：式 (4) 对输入张量采用乘积形式，会高估含 halo 的输入 tile；本文手算沿用论文公式以保持一致，读者迁移到自己的代价模型时应改为 $(T_P-1)\cdot\mathrm{stride}+R$ 的精确形式。EDP 对 $T$ 的梯度经过 $\max$ 只流向占主导的那一项（本例为 DRAM 项），计算项的梯度为零——这是 roofline 模型的固有性质。

## 7. 算法执行流程

### 7.1 整体流程

【原文 §3.4，Algorithm 1】多起点端到端优化：$N$ 条轨迹 maximin 初始化；每条轨迹做 $R$ 步：先用 STE 采样模板，再对映射因子做一步梯度下降，每 $\Delta$ 步投影一次，收敛则停止；最后投影、评估、保留最优轨迹。实验取 $N=20$、$R=1000$、$\Delta=100$，候选池上限 10000（单层）/ 30000（融合组）【原文 §4.3】。

### 7.2 模块拆解

1. **前端（图 3 五步）**：ONNX → 图级 IR → 窥孔融合轻量算子 → 切分内核 → 为每个内核生成模板库。
2. **CP-SAT 预枚举**：对每层、每个融合组的每个模板，在式 (13)–(16) 的硬约束下枚举合法映射候选。
3. **可微评估**：给定松弛因子与模板概率，按式 (3)–(12) 算 EDP，加惩罚项。
4. **梯度步与 STE 采样**：映射因子梯度下降；模板 logits 通过 Gumbel-STE 更新。
5. **投影与选择**：每 $\Delta$ 步投影；收敛后离散化并取最优。

**为什么映射用连续松弛、模板用 Gumbel-STE【推导，据原文 §4.4 图 8】**：映射候选池有上万个点，且点之间有"远近"（分块因子相差 2 倍比相差 10 倍更近），连续松弛能保留这种局部梯度结构，投影到最近邻也合理；模板库通常只有几个到十几个类别，类别之间没有有意义的"距离"，Gumbel-STE 的硬前向正好避免 Gumbel-Softmax 加权平均产生"两个模板各取一半"的非法前向。论文在 GPT-3 上的对比验证了这一分工：连续松弛 > Gumbel-STE > Gumbel-Softmax 的可扩展性排序。

**maximin 初始化【原文 §3.4】**：$N$ 个起点在参数空间中彼此尽量远，以覆盖非凸 landscape 的多个盆地；相比随机初始化，它减少了两条轨迹落入同一盆地的概率。

### 7.3 伪代码

```text
FADiff(G, HW):
  kernels ← partition(peephole_fuse(to_IR(G)))
  for k in kernels:  T_k ← CP_SAT_templates(k);  CAND[k] ← CP_SAT_mappings(k, T_k)   # 硬约束
  Θ_n ← MaximinInit(n) for n = 1..N
  best ← ∞
  for n = 1..N:
    for r = 1..R:
      τ_k ~ Gumbel_STE(l_k, λ(r))                 # 前向硬样本, 反向软梯度
      J ← EDP(Θ_n, {τ_k}) + Σ_j [λ_j g_j + (μ/2) max(0,g_j)^2]
      Θ_n ← Θ_n − η ∇_Θ J                        # 自动微分
      λ_j ← λ_j + μ max(0, g_j)                   # 乘子更新
      if r mod Δ == 0:  Θ_n ← project(Θ_n, CAND)  # 最近合法候选
      if converged: break
    Θ_n ← project(Θ_n, CAND);  best ← min(best, EDP(Θ_n))
  return best
```

### 7.4 最小非平凡例子完整手推

沿用 §6.4 的两层网络，只跟踪一个模板 logits 与一个映射变量【推演】。

**第 0 步：CP-SAT 预枚举。** 对 chain 内核 {L1, L2}，模板库 $\mathcal{T}=\{\tau_1:\{\{L1\},\{L2\}\}\ \text{不融合},\ \tau_2:\{\{L1,L2\}\}\ \text{融合}\}$。对 L1 枚举的合法候选包括 $c_0=(s_K4,s_P2;\,t_{C,1}2,t_{Q,1}2;\,t_{K,2}2,t_{P,2}2,t_{C,2}2;\,t_{Q,3}2)$（§6.4 的映射，融合时需改为 $t_{P,2}{=}1,t_{P,3}{=}2$）、$c_1=(s_K4,s_P2;\,2,4;\,2,2,2;\,1)$、$c_2=(s_K8,s_P1;\,2,2;\,1,2,2;\,2)$ 等；融合模板下只有对齐的组合被保留。

<div class="f05-figb" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:13px;line-height:1.5;">
<style>
.f05-figb .f05-cap{font-weight:bold;margin-bottom:6px;}
.f05-figb .f05-legend{display:flex;flex-wrap:wrap;gap:4px 14px;margin:4px 0 10px;font-size:12px;}
.f05-figb .f05-legend span{display:inline-flex;align-items:center;gap:5px;}
.f05-figb .f05-sw{display:inline-block;width:14px;height:14px;border:1px solid #9e9e9e;border-radius:2px;}
.f05-figb .f05-scroll{overflow-x:auto;}
.f05-figb .f05-grid{display:inline-grid;grid-template-columns:130px repeat(3,200px);gap:4px;font-size:12px;margin-bottom:14px;}
.f05-figb .f05-hd{background:#eceff1;border:1px solid #e0e0e0;border-radius:4px;padding:6px;font-weight:bold;text-align:center;}
.f05-figb .f05-rowh{background:#e3f2fd;border:1px solid #e0e0e0;border-radius:4px;padding:6px 8px;font-weight:bold;}
.f05-figb .f05-cell{border:1px solid #e0e0e0;border-radius:4px;padding:6px 8px;line-height:1.45;background:#fff;}
.f05-figb .f05-best{background:#c8e6c9;}
.f05-figb .f05-worse{background:#ffe082;}
.f05-figb .f05-unknown{background:#eceff1;color:#555;}
.f05-figb .f05-ptitle{font-size:12px;font-weight:bold;margin:6px 0;}
.f05-figb .f05-align{display:inline-flex;gap:18px;align-items:center;margin-bottom:12px;}
.f05-figb .f05-tg{display:grid;gap:2px;margin-top:4px;}
.f05-figb .f05-tg i{display:block;width:18px;height:18px;border:1px solid #9e9e9e;background:#fff;font-style:normal;}
.f05-figb .f05-tg.f05-bad i{background:#ef9a9a;}
.f05-figb .f05-tg.f05-good i{background:#c8e6c9;}
.f05-figb .f05-tgbox{text-align:center;font-size:11px;}
.f05-figb .f05-vs{font-size:12px;color:#333;text-align:center;padding:0 4px;line-height:1.4;}
.f05-figb .f05-big{font-size:20px;color:#555;}
.f05-figb .f05-map{display:flex;gap:3px;margin:4px 0;font-size:11px;}
.f05-figb .f05-map i{display:block;border:1px solid #9e9e9e;border-radius:3px;padding:4px 6px;font-style:normal;text-align:center;min-width:130px;}
.f05-figb .f05-map i b{display:block;font-size:11px;margin-bottom:2px;}
.f05-figb .f05-l0{background:#e3f2fd;}
.f05-figb .f05-l1{background:#e8f5e9;}
.f05-figb .f05-l2{background:#fff8e1;}
.f05-figb .f05-l3{background:#ffe0b2;}
.f05-figb .f05-mv{color:#c62828;font-weight:bold;}
.f05-figb .f05-take{margin-top:10px;font-size:12px;color:#333;}
</style>
<div class="f05-cap">图 B（§7.4 第 0 步）：FADiff 的二维决策空间——层间融合模板（行）× 层内映射候选（列），颜色即 CP-SAT 预枚举后的可行性</div>
<div class="f05-legend"><span><i class="f05-sw" style="background:#c8e6c9"></i>合法且本例最优</span><span><i class="f05-sw" style="background:#ffe082"></i>合法但更差</span><span><i class="f05-sw" style="background:#ef9a9a"></i>非法：违反硬约束，CP-SAT 不生成</span><span><i class="f05-sw" style="background:#eceff1"></i>合法候选，本例未评估 / 需通过对齐检查</span></div>
<div class="f05-scroll"><div class="f05-grid">
<div class="f05-hd">模板 ↓ / 候选 →<br/>（L0 空间; L1 时间; L2 时间; L3 时间）</div>
<div class="f05-hd">c0 = (s_K4, s_P2; 2,2; 2,2,2; 2)</div>
<div class="f05-hd">c1 = (s_K4, s_P2; 2,4; 2,2,2; 1)</div>
<div class="f05-hd">c2 = (s_K8, s_P1; 2,2; 1,2,2; 2)</div>
<div class="f05-rowh">τ1 = {L1} + {L2}<br/>不融合<br/><small>中间张量经 DRAM</small></div>
<div class="f05-cell f05-worse">合法 ✓<br/>不融合模板下按 §6.4 映射评估，EDP = 3.20×10⁸（第 6 步：采到 τ1 的轨迹被淘汰）</div>
<div class="f05-cell f05-unknown">CP-SAT 枚举的合法映射；本例未评估</div>
<div class="f05-cell f05-unknown">合法；P 方向只展开 1 → Bcast_W = 1，PE 读翻倍（落选原因）</div>
<div class="f05-rowh">τ2 = {L1, L2}<br/>融合（chain 模板）<br/><small>中间张量驻留 L2</small></div>
<div class="f05-cell f05-best">原样 <span style="color:#c62828">✗ 违反式 16（tile 不对齐），CP-SAT 不生成</span><br/>改为 t_P,2=1, t_P,3=2 后合法 ✓<br/>投影后 EDP = 1.89×10⁸ ★ 最优</div>
<div class="f05-cell f05-unknown">仅当通过式 16 的 tile 对齐检查时才被保留</div>
<div class="f05-cell f05-unknown">仅当通过式 16 的 tile 对齐检查时才被保留</div>
</div></div>
<div class="f05-ptitle">式 (16) tile 对齐的物理样子：L1 的输出 tile 必须等于 L2 的输入 tile（每个色块 = 一个 (p, q) 位置，通道维另计）</div>
<div class="f05-scroll"><div class="f05-align">
<div class="f05-tgbox">L1 在 L2 级的输出 tile<br/>K8 × P4 × Q4<div class="f05-tg f05-bad" style="grid-template-columns:repeat(4,18px)"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div></div>
<div class="f05-vs">P 维 4 ≠ 2<br/><b style="color:#c62828">✗ 不对齐</b></div>
<div class="f05-tgbox">L2 的输入 tile<br/>C8 × P2 × Q4<div class="f05-tg f05-bad" style="grid-template-columns:repeat(4,18px)"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div></div>
<div class="f05-vs f05-big">→</div>
<div class="f05-tgbox">L1 输出 tile（P 循环移到 L3）<br/>K8 × P2 × Q4<div class="f05-tg f05-good" style="grid-template-columns:repeat(4,18px)"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div></div>
<div class="f05-vs">P 维 2 = 2<br/><b style="color:#2e7d32">✓ 对齐</b>，L2 输入 tile 占用 288 → 144</div>
<div class="f05-tgbox">L2 的输入 tile<br/>C8 × P2 × Q4<div class="f05-tg f05-good" style="grid-template-columns:repeat(4,18px)"><i></i><i></i><i></i><i></i><i></i><i></i><i></i><i></i></div></div>
</div></div>
<div class="f05-ptitle">同一候选 c0 的循环归属：融合时把 P 循环从 L2 移到 L3——各级 Fill 不变，但输出 tile 对齐了</div>
<div class="f05-scroll"><div style="display:inline-block">
<div class="f05-map"><i class="f05-l0"><b>L0 空间因子</b>K4 · P2</i><i class="f05-l1"><b>L1 时间因子</b>C2 · Q2</i><i class="f05-l2"><b>L2 时间因子</b>K2 · <span class="f05-mv">P2</span> · R3 · S3 · C2</i><i class="f05-l3"><b>L3 时间因子</b>Q2</i></div>
<div class="f05-map"><i class="f05-l0"><b>L0 空间因子</b>K4 · P2</i><i class="f05-l1"><b>L1 时间因子</b>C2 · Q2</i><i class="f05-l2"><b>L2 时间因子</b>K2 · R3 · S3 · C2</i><i class="f05-l3"><b>L3 时间因子</b><span class="f05-mv">P2</span> · Q2</i></div>
</div></div>
<div class="f05-take">看这张图要抓住的一点：FADiff 的搜索空间是"模板 × 映射"的二维格；CP-SAT 先用硬约束（式 13–16）把非法格剔除、把需要对齐的格标出来，梯度法只在剩下的合法格里连续移动并定期投影——所以"融合"不是事后 pass，而是与 tiling 一起被选出来的。</div>
</div>

**第 1 步：松弛初始化。** 设轨迹起点 $x=T_{s,P,0}=2.3$，$T_{s,K,0}=3.4$（乘积 7.82 ≤ 8），其余因子接近 $c_0$。

**第 2 步：Gumbel-STE 采样模板。** logits $l=(0,\ 0.3)$，温度 $\lambda=8$，采样到 Gumbel 噪声 $g=(1.2,\ -0.5)$：$p\propto(e^{0.15},\,e^{-0.025})=(1.162,\ 0.975)$，归一化得 $p=(0.544,\ 0.456)$。前向取硬样本（假设为 $\tau_2$ 融合），反向梯度按 $p$ 回传。

**第 3 步：一次梯度步。** 在融合模板下评估 EDP。对 $x=T_{s,P,0}$ 求导：沿式 (14) 的可行流形（同时令 $T_{t,P,2}=4/x$），各级 Fill 不变，只有 PE 供给读变化——$\mathrm{Bcast}_W=x$，$W$ 的 PE 读 $=4608/x$，$\partial E/\partial x=0.1\times(-4608/x^2)=-115.2$（在 $x=2$ 处）。延迟由 DRAM 项主导，计算项梯度为零。所以 $\partial\,\mathrm{EDP}/\partial x=T\times(-115.2)=992\times(-115.2)\approx-1.14\times10^{5}$：梯度希望**增大** $P$ 方向的空间展开，让权重被更多 PE 多播复用。

**第 4 步：约束反推。** 取学习率 $\eta=10^{-6}$，$x\leftarrow 2.3+0.114=2.414$；与 $T_{s,K,0}=3.4$ 的乘积为 8.2，违反式 (13)：$g_{\mathrm{PE}}=0.2$。惩罚项 $\lambda_{\mathrm{PE}}g_{\mathrm{PE}}+\tfrac{\mu}{2}g_{\mathrm{PE}}^2$ 对 $x$ 的梯度为 $(\lambda_{\mathrm{PE}}+\mu g_{\mathrm{PE}})\cdot T_{s,K,0}$，方向为负，把 $x$ 往回推；外层更新 $\lambda_{\mathrm{PE}}\leftarrow\lambda_{\mathrm{PE}}+\mu\cdot0.2$，使下一次迭代推力更强。式 (14) 的惩罚项同理抵消"只增大 $x$ 不同时减小 $T_{t,P,2}$"造成的 Fill 膨胀分量，使有效梯度就是第 3 步的流形梯度。

**第 5 步：投影。** 第 $\Delta=100$ 步时，把 $(2.41,\ 3.4,\ \dots)$ 投影到候选池中最近的合法点：对数空间距离最小的是 $c_0$（$T_{s,P}=2,\ T_{s,K}=4$）而非 $c_2$（$8,1$）。投影后按 §6.4 算得融合 EDP $=1.89\times10^{8}$。

**第 6 步：多起点与终止。** 另一条轨迹若采到 $\tau_1$（不融合），投影后 EDP $=3.20\times10^{8}$，被淘汰。20 条轨迹跑完后返回全局最优。

**模板 logits 如何被更新【推导】**：STE 的反向把目标对"硬样本"的梯度当作对软概率 $p_{k,\tau}$ 的梯度：$\partial\mathcal{J}/\partial l_{k,\tau}\approx\partial\mathcal{J}/\partial p_{k,\tau}\cdot p_{k,\tau}(1-p_{k,\tau})/\lambda$（softmax 的链式法则）。本例中融合模板 $\tau_2$ 的 EDP 更低，于是 $\tau_2$ 的 logit 在多次采样后逐步升高、$p_{k,\tau_2}$ 趋近 1；温度退火到 0.1 后，采样几乎总是落在 $\tau_2$ 上，搜索于是集中到"融合模板下的映射微调"。这也是为什么温度计划要分两段：先让模板有足够机会被探索，再让映射收敛。

**被淘汰的方案及原因**：$c_2$（$P$ 方向只展开 1，权重多播复用 $\mathrm{Bcast}_W=1$，PE 读翻倍）；融合但不对齐的 $(c_0,\tau_2)$（违反式 16，CP-SAT 不生成）；$x$ 继续增大（违反式 13，被乘子推回）。

<div class="f05-figc" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:13px;line-height:1.5;">
<style>
.f05-figc .f05-cap{font-weight:bold;margin-bottom:8px;}
.f05-figc .f05-steps{display:flex;gap:10px;overflow-x:auto;padding-bottom:6px;}
.f05-figc .f05-step{flex:0 0 225px;background:#fff;border:1px solid #e0e0e0;border-top:3px solid #1565c0;border-radius:6px;padding:8px 10px;font-size:12px;line-height:1.5;}
.f05-figc .f05-step b{display:block;font-size:12px;color:#1565c0;margin-bottom:3px;}
.f05-figc .f05-step.f05-enum{border-top-color:#5c6bc0;}
.f05-figc .f05-step.f05-enum b{color:#3949ab;}
.f05-figc .f05-step.f05-grad{border-top-color:#f9a825;}
.f05-figc .f05-step.f05-grad b{color:#f57f17;}
.f05-figc .f05-step.f05-pen{border-top-color:#ef9a9a;}
.f05-figc .f05-step.f05-pen b{color:#c62828;}
.f05-figc .f05-step.f05-win{border-top-color:#43a047;background:#c8e6c9;}
.f05-figc .f05-step.f05-win b{color:#2e7d32;}
.f05-figc .f05-step.f05-end{border-top-color:#8d6e63;}
.f05-figc .f05-step.f05-end b{color:#4e342e;}
.f05-figc .f05-step s{color:#78909c;}
.f05-figc .f05-tw{overflow-x:auto;}
.f05-figc table{border-collapse:collapse;margin-top:10px;font-size:12px;min-width:600px;}
.f05-figc th,.f05-figc td{border:1px solid #e0e0e0;padding:4px 8px;text-align:center;white-space:nowrap;color:#222;}
.f05-figc th{background:#eceff1;font-weight:bold;}
.f05-figc td.f05-l{text-align:left;white-space:normal;}
.f05-figc .f05-bad{background:#ffe082;}
.f05-figc .f05-illegal{background:#ef9a9a;}
.f05-figc .f05-best{background:#c8e6c9;font-weight:bold;}
.f05-figc .f05-mut{background:#eceff1;color:#555;}
.f05-figc .f05-take{margin-top:10px;font-size:12px;color:#333;}
</style>
<div class="f05-cap">图 C（§7.4）：手推一次"采样 → 评估 → 梯度 → 惩罚 → 投影"——从松弛起点 x = 2.3 到投影回 c0，融合 EDP 3.20×10⁸ → 1.89×10⁸（数字与正文一致）</div>
<div class="f05-steps">
<div class="f05-step f05-enum"><b>第 0 步 · CP-SAT 预枚举</b>chain 内核 {L1, L2} 的模板库 T = {τ1 不融合, τ2 融合}；L1 的合法候选含 c0、c1、c2 …；融合模板下只保留 tile 对齐（式 16）的组合。</div>
<div class="f05-step"><b>第 1 步 · 松弛初始化</b>轨迹起点 x = T_s,P,0 = 2.3，T_s,K,0 = 3.4（乘积 7.82 ≤ 8，满足式 13）；其余因子接近 c0。</div>
<div class="f05-step f05-enum"><b>第 2 步 · Gumbel-STE 采样模板</b>logits l = (0, 0.3)，温度 λ = 8，噪声 g = (1.2, −0.5) → p ∝ (1.162, 0.975) → p = (0.544, 0.456)；前向取硬样本 τ2（融合），反向按 p 回传。</div>
<div class="f05-step f05-grad"><b>第 3 步 · 一次梯度步</b>在 τ2 下评估 EDP。沿式 14 的流形只有 PE 供给读变化：∂E/∂x = 0.1 × (−4608/x²) = −115.2（x = 2）；∂EDP/∂x = 992 × (−115.2) ≈ −1.14×10⁵ → 梯度希望<b>增大</b> P 方向的空间展开。</div>
<div class="f05-step f05-pen"><b>第 4 步 · 约束反推</b>η = 10⁻⁶ → x ← 2.3 + 0.114 = 2.414；与 3.4 的乘积 8.2 &gt; 8，g_PE = 0.2。惩罚项把 x 往回推，并更新 λ_PE ← λ_PE + μ·0.2。</div>
<div class="f05-step f05-win"><b>第 5 步 · 投影</b>第 Δ = 100 步，把 (2.41, 3.4, …) 投到对数空间最近的合法点 <b>c0（2, 4）</b>，而非 c2（8, 1）；投影后融合 EDP = 1.89×10⁸。</div>
<div class="f05-step f05-end"><b>第 6 步 · 多起点与终止</b>另一条轨迹采到 τ1（不融合），投影后 EDP = 3.20×10⁸，被淘汰；20 条轨迹跑完后返回全局最优。</div>
</div>
<div class="f05-tw"><table>
<tr><th>跟踪量</th><th>第 1 步</th><th>第 2 步</th><th>第 3 步</th><th>第 4 步</th><th>第 5 步</th><th>第 6 步</th></tr>
<tr><td class="f05-l">x = T_s,P,0</td><td>2.3</td><td>2.3</td><td>2.3（在此求梯度）</td><td class="f05-bad">2.414（乘积 8.2，违反式 13）</td><td class="f05-best">2（投影到 c0）</td><td>2</td></tr>
<tr><td class="f05-l">模板样本 τ（p_τ2）</td><td class="f05-mut">—</td><td>τ2 融合（0.456）</td><td>τ2</td><td>τ2</td><td>τ2</td><td>τ2；另一轨迹 τ1</td></tr>
<tr><td class="f05-l">EDP</td><td class="f05-mut">—</td><td class="f05-mut">—</td><td>梯度 ≈ −1.14×10⁵</td><td class="f05-mut">—</td><td class="f05-best">1.89×10⁸</td><td class="f05-best">1.89×10⁸ ★<br/><span style="font-weight:normal">3.20×10⁸ ✗（τ1 轨迹）</span></td></tr>
</table></div>
<div class="f05-tw"><table>
<tr><th>被淘汰的方案</th><th>原因</th></tr>
<tr><td class="f05-bad">c2（s_K8, s_P1）</td><td class="f05-l">P 方向只展开 1，权重多播复用 Bcast_W = 1，PE 读翻倍；且离 (2.41, 3.4) 的对数距离比 c0 远</td></tr>
<tr><td class="f05-illegal">融合但不对齐的 (c0 原样, τ2)</td><td class="f05-l">违反式 16，CP-SAT 不生成</td></tr>
<tr><td class="f05-bad">x 继续增大</td><td class="f05-l">违反式 13（空间因子乘积 &gt; 8），被乘子推回</td></tr>
<tr><td class="f05-bad">τ1 不融合的轨迹</td><td class="f05-l">EDP 3.20×10⁸，高于融合模板下的 1.89×10⁸</td></tr>
</table></div>
<div class="f05-take">看这张图要抓住的一点：梯度只在连续映射变量上走一小步（2.3 → 2.414），合法性完全交给 CP-SAT 候选池 + 惩罚项 + 周期投影来保证；真正决定 EDP 的是"选了融合模板"这一步，映射微调是在模板给定的流形上做二次优化。</div>
</div>

## 8. 深入工程实现

**说明**：论文没有公开代码，以下"论文/算法中的做法"来自正文与 Algorithm 1，其余为【推演】的参考实现建议。

| 维度 | 论文/算法中的做法 |
|---|---|
| 数据布局 | 7 维问题空间 $\{N,K,C,P,Q,R,S\}$，GEMM 退化为 $P=Q=R=S=1$；4 级存储 $L3/L2/L1/L0$【原文 §3.1】 |
| 循环结构 | 每维在每级的 $T_{t,d,m}$ 与 $T_{s,d,m}$ 完全决定循环顺序与分块；最外层因子由维度总长导出【原文 §3.1】 |
| 内存层次 | DRAM / scratchpad / 累加器 / PE 寄存器；输出与部分和只驻留累加器与 DRAM【原文 §3.2】 |
| 数据搬运 | Fill / Read / WriteBack 三类流量按级统计（式 3–9）；融合把中间张量从 DRAM 往返改为片上驻留【原文 §3.2、§3.3】 |
| 数据复用 | 多播复用因子 $\mathrm{Bcast}_T$（空间展开）与时间复用（外层循环）共同决定 PE 供给读；融合组内中间张量片上复用【原文 §3.2】 |
| 调度 | 多起点梯度下降；每 $\Delta$ 步投影；模板 Gumbel-STE 退火【原文 §3.4、§4.3】 |
| 并行 | $N=20$ 条轨迹相互独立，可并行【推导】 |
| 编译实现 | ONNX → 图级 IR → 窥孔融合 → 内核切分 → 模板库（图 3 五步）；CP-SAT 生成模板与候选【原文 §3.1】 |
| 正确性 | 硬约束保证候选合法；投影后评估保证最终解可行【原文 §3.3】；数值等价性由融合的代数恒等保证（ReLU/Clip 并入前层等窥孔规则），论文未报告端到端精度验证 |

**参考实现建议【推演】**：(1) 用 PyTorch 张量表示 $\{T_{t,d,m},T_{s,d,m}\}$，把式 (3)–(12) 写成对数域的乘积和以避免溢出；(2) 用 OR-Tools 的 CP-SAT 做候选枚举，约束直接照抄式 (13)–(16)；(3) 投影用对数空间的最近邻；(4) 先在 Timeloop 上验证单层访存量，再做多层。前端可用 ONNX 图遍历工具实现"窥孔融合 → 内核切分"：按算子类型把 ReLU/Clip/Sigmoid 等逐元素算子并入前驱，再用拓扑模式匹配（attention、residual、fork-join、chain）切内核；切分结果需要记录每个内核的输入/输出张量与内部中间张量清单，作为模板库生成的输入。教学级核心函数骨架：

```python
def layer_edp(T, dims, hw, pe_level=0):
    """T: dict[(tensor, d, level)] -> factor（连续）；dims: 各维长度；hw: EPA、BW、EnergyPerOp"""
    access = [0.0] * hw.levels
    for Tn, D in (("I", dims.I), ("W", dims.W)):
        for i in range(hw.levels):
            tile = prod(T[Tn, d, k] for d in D for k in range(i + 1))
            fetch = prod(T[Tn, d, k] for d in D for k in range(i + 1, hw.levels))
            access[i] += tile * fetch                    # Fill(L_i) 式(3)
        access[0] += dims.Ops / bcast(T, D, pe_level)     # PE 供给读 式(7)
    access[1] += dims.Ops                                 # 累加写入 式(9)
    access[-1] += dims.O                                  # 输出写出 式(8)
    E = dims.Ops * hw.EnergyPerOp + sum(a * e for a, e in zip(access, hw.EPA))
    Lat = max(dims.Ops / hw.PEs(T), *(a / bw for a, bw in zip(access, hw.BW)))
    return E * Lat
```

## 9. 性能模型与收益来源

【推导】FADiff 的延迟模型（式 10）假设计算与访存完全重叠，单层延迟取两者的最大值——这是指南中"理想充分重叠"的下界；总延迟按层相加，没有建模层间流水。因此论文的延迟与 EDP 是**解析模型的相对量**，用于排序与搜索，不能当作实测延迟。真实执行还要加上流水线启动/排空、DMA 启动与同步开销；融合带来的层间重叠反而会使实测延迟优于式 (10) 的按层求和。

**收益来源的因果链**【推导，结合 §6.4】：(1) 融合把中间张量的 DRAM 读写替换为 $L2$ 读写，节省 $(\mathrm{EPA}_{L3}-\mathrm{EPA}_{L2})\times$ 字节数，并缩短该层延迟的 DRAM 分量；(2) 联合搜索能为融合"量身定做"tile（对齐、驻留），这是逐层方法做不到的；(3) 相对 GA/BO，解析梯度在同等预算下更快到达低 EDP 区域（图 5）。论文的消融显示：候选空间越大 EDP 越低，GPT-3 在融合组维度上收益最显著【原文 §4.4，图 7】——说明"融合模板的丰富程度"是 LLM 这类强耦合工作负载的关键。

**用表 1 分解收益来源【推导】**：在 Large Gemmini 上，FADiff 相对最强基线的降幅为 4.2%（MobileNetV1）到 39.3%（GPT-3）；在 Small Gemmini 上为 1.2%（ResNet18）到 93.6%（VGG19）。两种趋势值得注意：一是结构规则、权重与中间张量都很大的 VGG 在小缓冲上收益最大——DOSA 逐层选出的映射在 8 KB 缓冲下频频"放不下"，联合搜索通过融合减少驻留量后优势被放大；二是深度可分离的 MobileNetV1 收益最小——逐层权重很小，融合节省的中间张量相对总访存占比低。这与 §6.4 手算的结论一致：融合节省的能量正比于中间张量大小乘以 DRAM 与片上的单位能量差，权重主导的层从中获利有限。

<svg class="f05-figd" viewBox="0 0 680 246" xmlns="http://www.w3.org/2000/svg" style="display:block;width:100%;max-width:680px;height:auto;background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;margin:16px 0;">
<text x="14" y="20" font-size="13" font-weight="bold" fill="#222">图 D（§6.4 / §9）：两层 chain 网络手算——不融合 τ1 vs 融合 L1+L2（tile 对齐）的 EDP / 能量 / 延迟 / DRAM 访问（数字取自 §6.4）</text>
<rect x="14" y="30" width="12" height="12" fill="#eceff1" stroke="#9e9e9e"/><text x="30" y="40" font-size="11" fill="#222">不融合 τ1：中间张量经 DRAM（128 写 + 288 读）</text>
<rect x="330" y="30" width="12" height="12" fill="#c8e6c9" stroke="#9e9e9e"/><text x="346" y="40" font-size="11" fill="#222">融合 τ2：中间张量驻留 L2 scratchpad</text>
<text x="90" y="58" font-size="12" font-weight="bold" fill="#222" text-anchor="middle">EDP（×10⁸）</text>
<text x="258" y="58" font-size="12" font-weight="bold" fill="#222" text-anchor="middle">能量 E（归一化）</text>
<text x="426" y="58" font-size="12" font-weight="bold" fill="#222" text-anchor="middle">延迟 T（cycle）</text>
<text x="594" y="58" font-size="12" font-weight="bold" fill="#222" text-anchor="middle">DRAM（L3）访问次数</text>
<rect x="32" y="75" width="48" height="110" fill="#eceff1" stroke="#9e9e9e"/><text x="56" y="70" font-size="11" fill="#222" text-anchor="middle">3.20</text>
<rect x="88" y="120" width="48" height="65" fill="#c8e6c9" stroke="#9e9e9e"/><text x="112" y="115" font-size="11" fill="#222" text-anchor="middle">1.89</text>
<text x="112" y="132" font-size="10" fill="#2e7d32" text-anchor="middle">−41.0%</text>
<rect x="200" y="75" width="48" height="110" fill="#eceff1" stroke="#9e9e9e"/><text x="224" y="70" font-size="11" fill="#222" text-anchor="middle">202320</text>
<rect x="256" y="96.9" width="48" height="88.1" fill="#c8e6c9" stroke="#9e9e9e"/><text x="280" y="92" font-size="11" fill="#222" text-anchor="middle">162000</text>
<text x="280" y="109" font-size="10" fill="#2e7d32" text-anchor="middle">−19.9%</text>
<rect x="368" y="75" width="48" height="110" fill="#eceff1" stroke="#9e9e9e"/><text x="392" y="70" font-size="11" fill="#222" text-anchor="middle">1584</text>
<rect x="424" y="103.9" width="48" height="81.1" fill="#c8e6c9" stroke="#9e9e9e"/><text x="448" y="99" font-size="11" fill="#222" text-anchor="middle">1168</text>
<text x="448" y="116" font-size="10" fill="#2e7d32" text-anchor="middle">−26.3%</text>
<rect x="536" y="75" width="48" height="110" fill="#eceff1" stroke="#9e9e9e"/><text x="560" y="70" font-size="11" fill="#222" text-anchor="middle">1584</text>
<rect x="592" y="103.9" width="48" height="81.1" fill="#c8e6c9" stroke="#9e9e9e"/><text x="616" y="99" font-size="11" fill="#222" text-anchor="middle">1168</text>
<text x="616" y="116" font-size="10" fill="#2e7d32" text-anchor="middle">−416 次</text>
<line x1="14" y1="185" x2="666" y2="185" stroke="#9e9e9e"/>
<text x="56" y="200" font-size="11" fill="#222" text-anchor="middle">不融合</text><text x="112" y="200" font-size="11" fill="#222" text-anchor="middle">融合</text>
<text x="224" y="200" font-size="11" fill="#222" text-anchor="middle">不融合</text><text x="280" y="200" font-size="11" fill="#222" text-anchor="middle">融合</text>
<text x="392" y="200" font-size="11" fill="#222" text-anchor="middle">不融合</text><text x="448" y="200" font-size="11" fill="#222" text-anchor="middle">融合</text>
<text x="560" y="200" font-size="11" fill="#222" text-anchor="middle">不融合</text><text x="616" y="200" font-size="11" fill="#222" text-anchor="middle">融合</text>
<text x="14" y="222" font-size="11" fill="#333">看这张图要抓住的一点：融合把中间张量的 DRAM 读写换成 L2 读写——节省 416 次 DRAM 访问（L1 输出 128 写 + L2 输入 288 读），</text>
<text x="14" y="238" font-size="11" fill="#333">对应能量 416×100 − 128×10 = 40320，恰等于 E 的差值 202320 − 162000；EDP 因此降 41.0%，延迟与能量同时下降。</text>
</svg>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 代价模型验证（§4.2） | 单层：标准/深度/逐点/大核卷积与全连接；多层融合：2、3 层 | Timeloop/Accelergy；DeFiNES | 访存量 96% 准确；延迟排序 $\tau=\rho=1.0$；能量 $\tau=0.78,\rho=0.92$；融合趋势 Z-score 归一化后与 DeFiNES 一致（图 4） | 模型保留优化所需的相对排序 | 只比排序不比绝对值；能量排序相关性有限 |
| 搜索效率（图 5） | Large Gemmini，同等评估预算 | GA、BO（同一代价模型与候选空间） | FADiff 更快收敛到更低 EDP | 解析梯度优于启发式/代理搜索 | 图中数据点未在 HTML 渲染 |
| 端到端 EDP（表 1） | 5 工作负载 × 2 Gemmini 配置 | RD、GA、BO、DOSA | 10 个组合全部最低；平均降 38.8% | 联合优化有效，小 Gemmini 上收益更大 | 相对"各自最强基线"的平均；ResNet18-small 仅 1.2% |
| 初始化策略（图 6） | Large Gemmini，5 工作负载 | 随机 maximin vs GA 热启动 | GA 热启动在 MobileNetV1/VGG16/VGG19 更好；GPT-3 随机更好；ResNet18 居中 | 初始化影响非凸搜索 | 未给出数值 |
| 候选空间大小（图 7） | Large Gemmini，3 工作负载 | 不同候选池规模 | 空间越大 EDP 越低；GPT-3 在融合维度收益最大；ResNet18 中等规模饱和；MobileNetV1 早早饱和 | 强耦合负载需要丰富的融合空间 | 边际收益递减 |
| 离散策略对比（图 8） | GPT-3 6.7B，Large Gemmini | 连续松弛+投影 vs Gumbel-Softmax vs Gumbel-STE | 可扩展性排序：连续松弛 > Gumbel-STE > Gumbel-Softmax | 映射用连续松弛、模板用 STE 的分工合理 | 仅一个工作负载 |

**表 1 数据（EDP，照录）【原文 表 1】**：

| 模型 | Gemmini large：RD / GA / BO / DOSA / FADiff | Gemmini small：RD / GA / BO / DOSA / FADiff |
|---|---|---|
| VGG19 | 3.890e13 / 2.100e13 / 4.200e13 / 4.540e13 / **1.730e13** | 1.510e14 / 9.060e13 / 2.030e14 / 7.380e13 / **4.710e12** |
| VGG16 | 2.560e13 / 1.780e13 / 2.830e13 / 1.610e13 / **1.210e13** | 1.040e14 / 4.930e13 / 7.860e13 / 1.700e13 / **3.240e12** |
| MobileNetV1 | 3.760e12 / 1.670e12 / 2.010e12 / 3.230e12 / **1.600e12** | 7.200e12 / 4.810e12 / 6.690e12 / 1.030e13 / **3.620e12** |
| GPT3-6.7B | 2.170e14 / 7.920e13 / 1.110e14 / 8.330e13 / **4.810e13** | 1.530e15 / 1.170e15 / 1.140e15 / 1.910e15 / **3.950e14** |
| ResNet18 | 6.570e11 / 4.300e11 / 1.130e12 / 5.030e11 / **2.740e11** | 1.080e12 / 5.710e11 / 1.500e12 / 8.600e11 / **5.640e11** |
| Average | 5.718e13 / 2.402e13 / 3.689e13 / 2.971e13 / **1.587e13** | 3.587e14 / 2.631e14 / 2.860e14 / 4.024e14 / **8.143e13** |

**38.8% 的口径核对【推导】**：对 10 个"工作负载 × 硬件"配置分别取四个基线中的最小值，计算 $1-\mathrm{FADiff}/\min(\text{基线})$：

| 配置 | Large Gemmini | Small Gemmini |
|---|---|---|
| VGG19 | 17.6%（最强基线 GA） | 93.6%（最强基线 DOSA） |
| VGG16 | 24.8%（DOSA） | 80.9%（DOSA） |
| MobileNetV1 | 4.2%（GA） | 24.7%（GA） |
| GPT3-6.7B | 39.3%（GA） | 65.4%（BO） |
| ResNet18 | 36.3%（GA） | 1.2%（GA） |
| 算术平均 | 24.4% | 53.2% |

十个数字的算术平均恰为 38.8%。因此该数字是"相对各自最强基线的平均降幅"，不是相对某一个固定基线：相对 DOSA 单独平均降 57.8%，而几何平均口径为 51.5%。表 1 的 Average 行与各列均值一致。

**公平性与口径分析**：(1) GA、BO 与 FADiff 共用同一代价模型与候选空间，比较的是搜索算法本身，公平；DOSA 是逐层可微方法，比较的是"是否建模融合"。(2) 所有数字来自解析代价模型，不是实测；代价模型本身用 Timeloop/DeFiNES 校验过排序。(3) 小 Gemmini 上 DOSA 在 VGG16/VGG19 反而比 GA 差，说明逐层方法在小缓冲下容易选到在片上放不下的映射，而 FADiff 的联合搜索放大了这一差距——所以 93.6% 这类数字包含"基线失误"的成分，更稳健的参照是 MobileNetV1/GPT-3 的 25%–65%。(4) 精度：融合是代数等价变换，论文未报告精度实验。(5) 实验平台为 Intel Xeon Platinum 8375C 服务器，Gemmini 参数（带宽、DRAM EPA、MAC 能量）取自 DOSA，片上 EPA 为 CACTI 拟合的 MLP 代理【原文 §4.1】。

## 11. 局限性与反例

**松弛间隙与局部最优【推导】**：连续松弛的最优解投影后不一定是最优离散解——梯度轨迹可能在两个相距较远的合法候选之间收敛到一个"平坦区"，投影时被吸到次优点。论文用三种手段缓解：多起点（$N=20$）、丰富候选池（图 7 显示空间越大 EDP 越低）、以及 GA 热启动（对规则 CNN 有效，但对 GPT-3 反而有害，图 6）。这些是经验性的，没有最优性保证；论文也没有报告与穷举 oracle 的差距。

**模型近似**：(1) 输入 tile 的乘积形式高估 halo；(2) 延迟按层求加、取 max 的 roofline 忽略流水与 DMA 开销；(3) 能量排序相关性 $\tau=0.78$，说明约两成配对关系的能量高低可能被排错；(4) 融合的收益只体现为中间张量驻留，未建模融合后层间并行度变化与寄存器压力。

**规模与可扩展性**：候选池上限 10000/30000 是人为截断，对 GPT-3 这类负载论文自己观察到"越大越好"，意味着上限处仍有未挖掘的空间；CP-SAT 枚举本身的耗时未报告。

**反例一【假设】：权重体量超过片上缓冲的网络。** 若相邻两层权重之和大于 $L2$ 容量，式 (15) 使融合模板无合法候选，FADiff 退化为逐层优化，与 DOSA 的差距应接近 0。**验证方法**：把 Gemmini small 的 L2 设为小于单层权重的值，在 ResNet18 上比较 FADiff 与 DOSA 的 EDP，若差异 < 5% 则反例成立；表 1 中 ResNet18-small 仅 1.2% 已经是一个佐证。

**反例二【假设】：融合模板库未覆盖的拓扑。** 论文列出 attention、residual、fork-join、chain 四类；若网络包含控制流（如 MoE 路由）或自定义算子，这些子图不能被切分为已知内核，FADiff 只能按不融合处理。验证：对一个含 Mul 门控的 SwiGLU 块检查模板库是否生成融合候选，并对比手工融合的 EDP。

**实现复杂度**：需要同时维护 CP-SAT 枚举、可微模型与投影三套逻辑并保证它们对约束的理解一致；论文未公开代码，复现成本高。

**超参数敏感性【假设】**：温度退火计划（$8\to1\to0.1$）、投影间隔 $\Delta=100$ 与轨迹数 $N=20$ 都是论文给出的一组取值，没有给出敏感性分析。可以预期的风险是：$\Delta$ 太小会让轨迹频繁被拉回、无法穿越平坦区；太大则长时间停留在非法区域、乘子震荡。验证方法：在 GPT-3 配置上扫 $\Delta\in\{20,50,100,200\}$，记录最终 EDP 与投影后合法率。

**动态 Shape 与多分支**：式 (3)–(16) 对具体尺寸是 symbolic 的，但候选池是按具体尺寸枚举的，输入分辨率变化需要重新枚举或为多个分辨率预生成候选池；多分支依赖由内核切分与式 (16) 处理，但论文只在 ResNet18 与 GPT-3 的块上验证，更复杂的 DAG（如跨内核的共享激活）未被覆盖。

## 12. 面向端侧 AI 编译器的工程迁移

**适用性判断【推演】**：端侧 NPU 的 tiling 搜索今天多靠专家规则或小型枚举；FADiff 的"可微代价模型 + 候选池投影"提供了一条中间路线——代价模型与梯度步在 CPU 上毫秒级完成，CP-SAT 枚举可离线做。它适合迁移到**离线/提前编译（AOT）**阶段，不适合运行时搜索；LLM 的 MHA/FFN 融合模板对端侧 LLM 推理直接有参考价值。但端侧 NPU 的代价模型校准（DMA 开销、片上 Buffer 分配粒度、流水线）比 Gemmini 复杂，必须先用实测数据校准后再信任其排序。

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 式 (3)–(9) 乘积形式流量模型 | tiling 的 DDR 字节估算 | 分块因子到各级流量的可微闭式 | 端侧多级 Buffer 命名/容量不同；输入 halo 需精确式 | 用 $(T_P-1)s+R$ 替换乘积形式；加 DMA 启动开销项 | 估算 DDR 字节与 profiler 的误差 |
| 连续松弛 + 周期投影 | 枚举空间过大 | 梯度指方向、投影保合法 | 端侧 tiling 需对齐（如 16 字节/32 通道） | 候选池按对齐约束枚举；投影距离加对齐惩罚 | 搜索耗时、最终 EDP |
| 融合模板 + Gumbel-STE | 融合断点选择 | 把"融不融"写成可学习 logits | 端侧融合受 Kernel/Buffer 硬约束更大 | 模板库按 Conv-Conv、Conv-Eltwise、Attention 块定制 | 融合子图数、峰值 Buffer |
| 式 (16) tile 对齐 | 行级 Tile 的重叠处理 | 生产者输出 tile = 消费者输入 tile 才可融合 | 行级 DMA 要求 tile 高度对齐 | 把对齐作为硬约束放入枚举 | 融合可行性比例 |
| 增广拉格朗日惩罚 | 多约束下的搜索 | 软约束引导 + 硬约束兜底 | — | 直接复用 | 投影后合法率 100% |

**融合与调度专项分析【推演】**：
- **直线到多分支 DAG**：论文用内核切分处理 residual/fork-join；端侧编译器可把ResNet 块、Attention 块当作内核，分支汇合点必须是模板边界。
- **Kernel > Stride 的重叠行**：融合组内消费者输入 tile 含 halo，式 (16) 的对齐要按 halo 后的尺寸算；重叠行可驻留（占 Buffer）或重读（多 DMA），应由代价模型决定。
- **Tile 高度、Buffer 与流水线联动**：式 (15) 把权重与激活同时驻留作为容量约束，端侧还要把 Double Buffer 的双份输入计入容量；式 (10) 的按层求和低估了融合的流水收益，迁移时应改成"融合组内取最大、组间求和"。
- **延迟最优与 DDR 字节最优**：两者在融合上通常一致（少搬运也快），但在空间展开上冲突（多展开多播省读但增 PE 占用）；可维护 Pareto 前沿。

**一个端侧 ViT 的 Attention 内核例子【推演】**：设序列长 196、头维 64、8 头。Q/K 投影（GEMM $196\times512\to196\times512$）→ 打分 MatMul（$196\times64$ 乘 $64\times196$）→ Softmax → V MatMul。按论文的 attention 模板，最浅的模板是四层各自独立，中间张量 $196\times196$ 的打分矩阵要往返片外；更深的模板把打分 MatMul 与 Softmax、V MatMul 融合，打分矩阵按行块（例如 16 行）驻留片上，Softmax 沿行归一化正好可以在行块内完成。此时式 (16) 要求打分 MatMul 的输出行块等于 Softmax 的输入行块，且 V MatMul 的输入 tile 的序列维与之一致；式 (15) 要求 Q 行块、K 全体（$196\times64$）、V 行块与输出行块同时驻留。端侧 NPU 的片上 Buffer 若为 1 MB INT8，$K$ 全体 12.5 KB、行块打分 $16\times196=3$ KB，容量绰绰有余，瓶颈变成 Softmax 这类非 MatMul 算子的实现方式——这正是模板库需要为端侧定制的原因。

**迁移建模思路（非论文结论）**：固定参数——校准后的 $BW_i$、$\mathrm{EPA}_i$、DMA 开销；决策——分块因子、融合模板 logits；状态——当前松弛点与乘子；约束——式 (13)–(16) 加对齐约束；目标——EDP 或延迟/能耗 Pareto。小规模子图用穷举建 oracle 校准可微模型的排序，再放到整网。

**开销估计【假设】**：论文报告单次优化需 20 条轨迹 × 1000 步，在服务器上完成，未给具体耗时（图 5 有时间轴但数据未渲染）。端侧 AOT 编译若限定每内核候选池 ≤ 1000、轨迹 ≤ 5、步数 ≤ 200，预计可在秒级完成，需实测。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：端侧 NPU 上一个 Conv3×3(16→32) + Conv3×3(32→32) 子图的逐层执行 | 原始编译器 | 正确性、延迟、DDR 字节 | 可重复 |
| E1 | 最小机制：固定融合两层，用式 (3)–(9) 估算不同 tile 高度下的 DDR 字节，与 profiler 对比 | E0 | 估算误差、实测 DDR 字节、延迟 | 估算误差 < 15%，且融合后 DDR 字节下降 |
| E2 | 多层/分支子图：加入第三层与残差分支，用连续松弛 + 投影搜索 tile 与融合模板 | 专家规则 tiling | 搜索耗时、EDP 估算、实测延迟 | 搜索解不劣于专家规则 |
| E3 | 整网：MobileNetV1 或端侧 ViT 块的 AOT 编译 | 原始编译器 | 端到端延迟、功耗、精度 | 精度比特一致；延迟或 DDR 字节改善达到业务阈值 |

**E1 细节【推演】**：输入 56×56×16 INT8；硬件为端侧 NPU 开发板；变量为 tile 高度 $\{4,8,16,28\}$；采样 100 次取中位数；预期 DDR 字节随 tile 增大先降后平；失败判据：估算与实测偏差 > 30%，排查 DMA 粒度与 halo 计数。

**E2 细节【推演】**：子图为 Conv3×3(16→32) → ReLU → Conv3×3(32→32) 与一条 1×1 卷积分支在 Add 汇合，输入 56×56×16；候选池按"融合前两层 / 融合全部 / 不融合"三种模板 × tile 高度 $\{4,8,16,28\}$ × 空间展开 $\{16,32\}$ 枚举，约 24 个候选，可同时用穷举得到 oracle；采集搜索耗时（含 CP-SAT 枚举与梯度步）、估算 EDP 与实测延迟；验收：投影搜索的最优解与穷举 oracle 一致，且搜索耗时在 AOT 可接受范围内；若不一致，记录两者的 EDP 差作为松弛间隙的第一个实测数据点。

**建议模块与优先级**：(P0) 可微代价模型（先支持 Conv/GEMM 两类算子）；(P0) CP-SAT 候选枚举 + 对齐约束；(P1) 投影式梯度搜索；(P2) 融合模板库与 Gumbel-STE。一天内可验证：融合两层能否省掉中间张量的 DDR 往返；长期投入：多分支内核的模板库与代价模型校准。**测试用例**：单层 GEMM 的访存量与 Timeloop 对齐；两层融合的中间张量零 DRAM 往返；违反式 (15) 的候选被枚举器排除；投影后解 100% 合法。

## 14. 论文总结与知识卡片

- **一句话思想**：把层内映射写成连续分块因子、把层间融合写成模板 logits，在一个可微 EDP 模型上联合求导，用 CP-SAT 候选池投影保证合法。
- **核心问题**：映射与融合的联合空间离散且巨大，已有可微方法不能处理融合。
- **关键公式**：式 (4)(5) 的 TileSize/FetchCount 乘积形式；式 (1) Gumbel-Softmax；式 (13)–(16) 三类约束。
- **核心算法**：多起点 → STE 采样模板 → 梯度步（含增广拉格朗日）→ 每 $\Delta$ 步投影 → 取最优。
- **收益机制**：融合让中间张量驻留片上；联合搜索为融合定制对齐 tile；解析梯度比 GA/BO 收敛快。
- **局限性**：模型近似（halo 乘积形式、按层求和延迟）、无最优性保证、候选池上限、无公开代码。
- **工程迁移价值**：可微流量模型用于 tiling 估算；对齐约束作为融合硬约束；AOT 阶段做投影式搜索。
- **下一步实验**：§13 的 E1。

**可迁移设计原则**：
1. **把离散决策分成"可松弛"与"可枚举"两类**：数值型（分块因子）用连续松弛 + 投影；类别型（融合模板）用 logits + STE；合法性交给枚举器。适用于搜索空间大但约束清晰的问题；不适用于无法写出可微代价的目标。
2. **软约束引导、硬约束兜底**：增广拉格朗日让轨迹少走弯路，候选池保证投影后合法；两者缺一不可。
3. **融合的收益要在模型里"看得见"**：只有当代价模型能表达"中间张量落在哪一级存储"时，融合才可能被优化器发现。
4. **候选池的丰富度决定上限**：空间越大结果越好但边际递减，对强耦合负载（LLM）应优先扩大融合维度。
5. **先校准排序再相信搜索**：可微模型的价值在于排序正确，用 Timeloop/实测校验排序后再用于整网。

## 15. 学习效果测试

**概念选择题**
1. FADiff 相对 DOSA 的核心区别是什么？A. 用了更大的候选池；B. 把层间融合表示为模板 logits 并与分块因子联合可微；C. 用 CP-SAT 替代梯度下降；D. 只优化能量不优化延迟。
2. 为什么映射因子用连续松弛而融合模板用 Gumbel-STE？A. 映射因子是类别变量；B. 融合模板空间小且类别化，映射空间大且数值化；C. Gumbel-STE 不能用于数值变量；D. 连续松弛不能保证合法性。
3. 投影（projection）在算法中的作用是？A. 减少梯度噪声；B. 把松弛因子拉回 CP-SAT 枚举的合法候选；C. 替代增广拉格朗日；D. 增大学习率。

**公式与数值推导题**
4. 对 §6.4 的 L1 映射，若把 $T_{s,K,0}$ 改为 8、$T_{s,P,0}$ 改为 1，重算 $W$ 与 $I$ 的 PE 供给读（式 7），说明哪个变大、为什么。
5. 在 §6.4 中，若 $\mathrm{EPA}_{L2}$ 从 10 升到 50，融合相对不融合的能量节省变成多少？此时融合还划算吗？

**算法手推题**
6. 用 logits $l=(0.5,\ 0)$、Gumbel 噪声 $g=(0.2,\ 1.0)$、温度 $\lambda=1$ 计算模板概率与 STE 前向采样结果。
7. 在 §7.4 中，若第 3 步的延迟由计算项而非 DRAM 项主导，$\partial\,\mathrm{EDP}/\partial x$ 的符号与大小如何变化？

**工程设计题**
8. 为端侧 NPU 编译器设计一个 AOT tiling 搜索 pass：说明候选池如何按对齐约束枚举、代价模型需要哪些校准参数、如何用投影保证合法。
9. 给定一个 Attention 块（Q/K 投影 → MatMul → Softmax → V MatMul），按论文的内核-模板思路列出至少两个融合模板，并说明各自的 tile 对齐约束。

**反例分析题**
10. 某端侧芯片的 $L2$ 只有 64 KB，而某网络每层权重 48 KB。判断 FADiff 的融合模板在该网络上是否还有合法候选，并设计实验验证你的判断。

## 16. 后续阅读建议

- **前置**：Timeloop【原文 §4.2 引用 Parashar et al. 2019】与 Accelergy【Wu et al. 2019】——理解映射到访存/能量的解析建模，重点读 fanout、multicast 与 buffer 级别的定义。
- **前置**：DOSA（Hong et al., MICRO 2023）【原文 引用】——可微 DSE 的起点，重点读它如何把分块因子写成连续变量以及为何只做逐层。
- **直接相关**：DeFiNES（Mei et al., HPCA 2023）【原文 引用】——本文用其校验融合代价模型的排序，也是第 04 篇 ACCO 的基础。
- **直接相关**：Klotski（Bai et al., ICCAD 2023；Bai et al., TCAD 2025）【原文 引用】——合著者的数据流架构模型编排框架，可对比其融合枚举与 FADiff 的模板库。
- **后续方向**：Gumbel-Softmax / STE（Jang et al. 2017）与增广拉格朗日方法的教科书推导——理解松弛间隙与乘子更新。
- **阅读顺序**：Timeloop → DOSA → DeFiNES → FADiff → Klotski。读 FADiff 时建议先手算一遍 §6.4 的例子再对照式 (3)–(9)，因为论文的公式是在 Timeloop 术语体系下写的，没有给出数值示例；读完 §3.3 后再回头看 Algorithm 1，会发现投影与乘子更新的位置决定了整个算法的"软硬结合"结构。

## 17. 参考资料

1. 原文：[arXiv:2511.22348](https://arxiv.org/abs/2511.22348)；DOI 10.1145/3840404.3848216（ASPDAC '27）。
2. Hong, Huang, Dinh, Subedar, Shao. DOSA: Differentiable Model-Based One-Loop Search for DNN Accelerators. MICRO 2023.
3. Mei, Goetschalckx, Symons, Verhelst. DeFiNES. HPCA 2023.
4. Parashar et al. Timeloop: A Systematic Approach to DNN Accelerator Evaluation. ISPASS 2019（论文 §4.2 引用）。
5. Wu et al. Accelergy: An Architecture-Level Energy Estimation Framework for Accelerators. HPCA 2019（论文 §4.2 引用）。
6. Genc et al. Gemmini: Enabling Systematic Deep-Learning Architecture Evaluation via Full-Stack Integration. DAC 2021（论文 §4.1 引用）。
7. Bai, Wei, Zhuo, et al. Klotski: DNN Model Orchestration Framework for Dataflow Architecture Accelerators. ICCAD 2023；Klotski v2. IEEE TCAD 44(3), 2025（论文 §1 引用）。

<!-- 事实核对记录
- 作者、机构、会议、DOI、arXiv 版本：arXiv HTML 页眉与作者栏，已核对。
- 式 (1)–(16)、Algorithm 1、§4.3 的超参数（N=20、R=1000、Δ=100、λ 退火、候选池 10000/30000）：正文，已核对。
- 表 1 全部数字：照录 HTML 表格；Average 行与各列均值一致，已核对。
- 38.8%：按"相对各配置最强基线的算术平均"复算一致；其他口径（57.8%、51.5%）为本文计算。
- 图 2(a) 硬件参数、图 4–8 数据点：HTML 未渲染，未核对；本文能耗/带宽参数为自造并已标注【推演】。
- 代码：论文未给出链接。
- §6.4 手算数值：自造，已用脚本复算（不融合 E=202320, T=1584；融合 E=162000, T=1168）。
-->
