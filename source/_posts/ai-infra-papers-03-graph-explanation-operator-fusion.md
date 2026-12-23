---
title: AI Infra 论文精读（03）：用图解释定位"谁让融合组失效"——Graph Explanation for Operator Fusion
date: 2026-12-23 10:00:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, Fused-Layer, 算子融合, 端侧, CNN]
math: true
mermaid: true
---

> 论文：Applying Graph Explanation to Operator Fusion（Keith G. Mills、Mohammad Fetrat Qharabagh、Weichen Qiu、Fred X. Han、Mohammad Salameh、Wei Lu、Shangling Jui、Di Niu / 阿尔伯塔大学电子与计算机工程系、华为 Technologies（埃德蒙顿）、华为麒麟解决方案（上海）；任务资料标注为 DAC 2023 WIP，arXiv v1 为 2024-12-31）· [arXiv:2501.00636](https://arxiv.org/abs/2501.00636) · 论文未给出官方代码链接 · 本文约 13000 字，阅读约 35 分钟。覆盖范围：arXiv 全文 v1（短篇，含 Algorithm 1 与全部表格；论文无附录）。
> 标注约定：**【原文】**= 论文明确写出的内容（附节/式/图表号）；**【推导】**= 本文明示的推导或解释；**【推演】**= 本文作者的工程推演；**【假设】**= 待验证假设。

> 说明：这是一篇短篇工作（WIP），论文**没有**给出缓冲需求函数 $F_\beta$ 与 DRAM 代价函数 $F_D$ 的具体公式，只说明它们与融合类型相关并指向原始文献（LBDF 见 [4]，BRR 即 Optimus [2]）。因此本文 §4 的无效条件与 §7 的手推实例中的所有数值都基于一个明确标注的【推演】代价模型，用于展示算法流程，不代表论文原始数据。arXiv HTML 版在 Algorithm 1 与 Eq. 2 的不等号处有截断，本文按 §III-D 正文的分类定义补全。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | Applying Graph Explanation to Operator Fusion |
| 作者与机构 | Keith G. Mills、Mohammad Fetrat Qharabagh、Weichen Qiu、Di Niu（阿尔伯塔大学 ECE）；Fred X. Han、Mohammad Salameh、Wei Lu（华为 Technologies，埃德蒙顿）；Shangling Jui（华为麒麟解决方案，上海）【原文，作者脚注；作者顺序按 arXiv 页面】 |
| 发表时间、会议或期刊 | 任务资料：DAC 2023 WIP；arXiv v1 2024-12-31（[cs.LG]）。arXiv 正文未注明会议【原文】 |
| 原文与官方代码链接 | [arXiv:2501.00636](https://arxiv.org/abs/2501.00636)；论文未提供代码链接 |
| 研究领域 | 算子融合（层融合）的图划分搜索；可解释 AI（图解释技术 GET）在编译器优化中的应用 |
| 研究对象及硬件平台 | CNN 推理加速器上的两类层融合执行方式——LBDF（Line-Buffer Depth-First）与 BRR（Buffer Requirement Reduction）；片上缓冲 128 KB–2 MB；网络包括 ResNet、MobileNetV2/V3、EfficientNet-B0/B3、SqueezeNet、VGG16、DeepLabV3+MobileNetV3 |
| 阅读难度与前置知识 | 中等。需要：DAG / 计算图、层融合的基本动机、图神经网络（GNN）分类的基本概念、模拟退火 / 进化算法的常识 |
| 复现条件 | PyTorch Geometric 风格的 k-GNN 训练（4 层、隐层 128）；ONNX 计算图；OpenBox 实现 NSGA-II；论文未开放代码，$F_\beta$ 与 $F_D$ 需按 [2][4] 自行实现 |

**一句话总结**：把"一个融合组为什么会超出片上缓冲"建模为 GNN 的二分类问题，再用图解释技术（GNNExplainer、PGExplainer、RG-Explainer）找出"最该为此负责"的边，沿着这些边把无效融合组贪心、递归地切开，从而让随机搜索、局部搜索、NSGA-II 在相同预算下找到 DRAM 访问更低的融合划分。【原文，§I、§III】

- **原来有什么问题**：整网融合受片上缓冲硬约束限制，必须切成多个融合组；搜索算法会提出大量**无效**的融合组（超缓冲），传统做法要么丢弃整个划分、要么随机切开，二者都浪费搜索预算且不顾 DRAM 代价。【原文，§I、§III 开头】
- **作者发现了什么**：无效融合组的"责任"集中在少数几条边上（例如 SE 模块的 Conv→Matmul 跳连与 padding 操作，Fig. 4），这些边可以用 GNN 的解释子图定位；把二分类器 $F_\beta$ 的判定过程交给 GNN 模仿后，就能用现成的 GET 得到可解释的边集合。【原文，§III-A、§IV-C】
- **提出了什么**：(1) 用 GNN 模仿有效性检查（Eq. 3）并用 GET 返回候选切边集合（Eq. 4）；(2) 处理跳连的"多边切除"规则（§III-C）；(3) 贪心树状递归拆分算法（Algorithm 1），把候选解分为三类并优先选择"两边都有效"的切法。【原文，§III】
- **效果如何**：在 256 KB 缓冲、5k 预算下，EfficientNet-B3 的 DRAM 访问从 NSGA-II 的 77.334 MB 降到 61.265 MB（−20.8%，NSGA-II+GNNE），从局部搜索的 90.500 MB 降到 73.569 MB（−18.7%，LS+PG）；ResNet-152 降低 5–19 MB；GET 与 1k 预算可胜过基线 4k 预算（Fig. 5(b)）；MBv2 上矫正率 GNNE 83.1%、PG 59.1%、RG 94.0%（局部搜索）。【原文，§IV】
- **有哪些限制**：只报告可融合算子之间的 DRAM 访问（不可融合的大算子被预先剔除）；BRR 不适用于含 SE 模块的 MobileNetV3 / EfficientNet；GNN 需要 >54k 样本训练且每种融合类型各训一个；随机搜索下有个别配置 GET 变体反而略差（Table IV，ResNet-50 BRR）。【原文，§IV；最后一点为【推导】】

**全文阅读地图**：§I 动机与贡献 → §II-A 融合划分的形式化（DAG、划分方案 $\Phi$、弱连通）→ §II-B 三种 GET 的原理 → §III 方法：代价模型粒度、用 GNN 模仿有效性、跳连的多边切除、贪心树状递归 → §IV 实验：GNN 训练数据与精度、三种搜索算法、大网络结果、跨融合类型与网络的比较、预算曲线、矫正率与时间 → §V 结论。

## 3. 背景知识与技术演进

### 3.1 技术演进的五个问题

**1. 最原始的方案是什么？** 逐层执行：每个算子的输出写回 DRAM，下一个算子再读出。简单、通用，但每条边都是一次写 + 一次读。【原文，§II-A："每个节点自成一组"的划分方案需要对 $\mathcal{V}_\Phi$ 中每条边做一次 DRAM-缓冲事务】】

**2. 传统方案的数据流与复杂度？** 把 DNN 表示为计算图 $G$（节点 = 算子，边 = 前向数据流），融合优化就是找一个划分方案 $\Phi$——若干互不相交、各自弱连通的融合子图，加上连接它们的边子集 $\mathcal{V}_\Phi$。只有跨越 $\mathcal{V}_\Phi$ 的张量需要进出 DRAM。【原文，§II-A】

**3. 规模或硬件变化时出现什么瓶颈？** 现代网络有几百层，全部融合不可能；每个融合组有一个最小内存需求，而片上缓冲 $\beta$ 固定，超限即不可执行。于是问题变成带硬约束的组合优化，搜索空间随层数指数增长。【原文，§I】

**4. 之前的改进解决了什么、遗留了什么？** 两类执行范式解决了"怎么融合才省缓冲"：LBDF（Shi 等，JETCAS 2021）用行缓冲让堆叠卷积按行深度优先执行，代价是所有权重必须同时驻留；BRR（Optimus，LCTES 2021）允许把权重分块顺序加载，代价是要处理分支路径的共驻激活。搜索算法（EA、LS、RS、NSGA-II）解决了"怎么找划分"。遗留：所有搜索算法都会撞上无效解，而处理无效解的方式（丢弃或随机切分）与 DRAM 代价脱钩。【原文，§I、§II】

**5. 本文处于哪个位置？** 它不提出新的融合执行方式，也不提出新的搜索算法，而是给现有搜索算法加一个"无效融合组修复器"：用 GET 定位责任边，用贪心树状递归选择代价最低的切法。在本系列中，它回答的是 LoopTree 与 SoMa 都搁置的问题——"融合集合（DRAM Cut / FLC 的位置）到底该怎么选，当选错时如何低成本地纠正"。

### 3.2 关键前置概念

**(a) 计算图与划分方案**【原文，§II-A】：$G=(\mathcal{E}_G,\mathcal{V}_G)$；划分 $\Phi$ 含 $N$ 个不相交融合组 $\mathcal{E}_\Phi=\{\phi_0,\dots,\phi_{N-1}\}$ 与边子集 $\mathcal{V}_\Phi\subseteq\mathcal{V}_G$；$\Phi$ 也是 DAG；每个 $\phi_n$ 必须弱连通（底层无向图连通）。最小例子：三个串联算子 $a\to b\to c$，$\Phi=\{\{a,b\},\{c\}\}$，$\mathcal{V}_\Phi=\{(b,c)\}$——只有 $b$ 的输出需要写回 DRAM 再读出。

**(b) LBDF（Line-Buffer Depth-First）**【原文，§II、Fig. 1】：对一个由堆叠卷积组成的融合组，按行滑动窗口执行——为产生最后一层的一行输出，只需加载输入 fmap 的若干行并保留中间 fmap 的若干行；但组内**所有**卷积的权重必须在整段执行期间驻留片上。若某个算子的权重张量本身大于缓冲，该算子不能用 LBDF。**最小例子**：两个 3×3 卷积串联，输出一行需要输入 3 行、中间 fmap 3 行（Fig. 1 的红框）。

**(c) BRR（Buffer Requirement Reduction）**【原文，§II】：放宽"权重全部驻留"，允许把权重切成子组顺序加载（参数引入的 DRAM 访问），因此适合包含分支路径、共享中间值的融合组；但为经典 CNN 设计，对 SE（Squeeze-and-Excite）模块不友好。

**(d) 有效性检查 $F_\beta$ 与代价 $F_D$**【原文，§III 开头】：$F_\beta(\phi)$ 查询融合组的缓冲需求，$F_D(\phi)$ 计算执行该融合组的 DRAM 访问代价。优化目标 Eq. 2：$\min_\Phi\sum_{\phi_n\in\Phi}F_D(\phi_n)$，s.t. 对所有 $\phi_n$，$F_\beta(\phi_n)\le\beta$。论文未给出二者的解析式。

**(e) 图解释技术（GET）**【原文，§II-B】：给定 GNN 参数 $\theta$ 与输入图 $G$，GNN 输出类别分布 $p(G|\theta)$；GET 找出一个对预测影响最大的子图 $G^*\subseteq G$。GNNExplainer（GNNE）用互信息度量重要性（Eq. 1）；PGExplainer（PG）在 GNN 之上预训练一个 MLP，把每条边两端节点嵌入拼接后映射到预测，从而快速选边；RG-Explainer（RG）用强化学习生成**连通**的解释子图（选起点 → 迭代加入邻居 → 终止动作，奖励为交叉熵差并惩罚半径与节点数）。GNNE 每个图都要从头解释，PG 最快，RG 略慢于 PG。

GNNE 与 PG 按节点 / 边的独立重要性选边，解释子图**不保证连通**；RG 用 RL 生成连通解释（§II-B）。对本篇而言，连通性影响的是切分后的结果：沿一条孤立边切分通常能得到恰好两段弱连通子图，而沿一个不连通解释的多条边同时切分，可能得到三段以上的片段或切出非弱连通的组（§II-A 要求每个融合组弱连通），需要 Algorithm 1 之外的处理。

**(f) 三种搜索算法**【原文，§IV-B】：随机搜索（RS）每步随机生成划分；局部搜索（LS）维护 top-$K$（$K=10$）划分，每轮对每个方案做一次单点变异（移动算子、合并或拆分组）；NSGA-II 在 top-$K$ 上加入交叉与变异，用 OpenBox 实现。预算 = 可生成的划分方案数。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 丢弃无效划分 | 重新采样 | 简单 | 浪费预算，可能丢掉方案中优质的融合组 | 只切无效组，保留其余 |
| 随机切分无效组 | 随机切成更小的组 |总能得到可执行方案 | 不顾 DRAM 代价，可能切得过碎 | 沿解释边、按代价贪心切 |
| LBDF（[4]） | 行缓冲深度优先，权重全驻留 | 激活占用极小 | 权重超限即不可用；跳连不友好 | 作为两种执行范式之一纳入搜索 |
| BRR / Optimus（[2]） | 权重分块加载，降低缓冲需求 | 可融合带分支的组 | 不适配 SE 模块 | 同上 |
| 直接解释 $F_\beta$ 的公式 | 从解析式找责任 | 精确 | 公式随融合类型变化，不通用，且无法用 GET | 用 GNN 模仿 $F_\beta$，再对 GNN 用 GET |
| 本文（GET + 贪心树状递归） | 定位责任边后代价感知地切分 | 三种搜索算法、两种融合类型均改进 | 需训练 GNN；WIP 篇幅，公式与细节有限 | — |

## 4. 问题定义与瓶颈分析

### 4.1 形式化的问题

- **输入**：计算图 $G$（由 ONNX 模型转换）；片上缓冲容量 $\beta$；融合执行方式（LBDF 或 BRR）；搜索预算。
- **输出**：划分方案 $\Phi$（互不相交、弱连通的融合组集合）。
- **目标**：Eq. 2，$\min_\Phi\sum_{\phi_n}F_D(\phi_n)$。
- **硬约束**：$\forall\phi_n,\ F_\beta(\phi_n)\le\beta$；每个 $\phi_n$ 弱连通；不可融合算子（如 ResNet-101 中权重超限的大卷积）在优化前剔除，不计入报告的 DRAM 访问。【原文，§II-A、§IV-B】
- **子问题（本文核心）**：给定搜索算法产生的一个无效融合组 $\phi_n$，如何把它切成若干有效融合组，使新增的 DRAM 访问最小、且对 $F_\beta$、$F_D$ 的查询次数尽量少。【原文，§III-D 末段】

**核心张力**【推导】：跨组边子集 $\mathcal{V}_\Phi$ 越小、其上流动的张量越小，DRAM 访问越少，这倾向于把组做大；而组越大，$F_\beta$ 越容易超过 $\beta$，这迫使把组切小。两类融合范式只是改变了"大"的方向——LBDF 怕权重多、BRR 怕激活共驻多——张力本身不变。

**目标、约束与评价指标的区分**：DRAM 访问（MB）是目标；缓冲容量是约束；最大缓冲占用（MBU）是诊断指标——"越高越好但不能超过 $\beta$"（Table II 脚注 3）；矫正率与搜索时间是算法效率指标。搜索预算固定时，本文方法改善的是**同一预算下找到的解的质量**，而不是运行时的计算量。【推导】

### 4.2 两类融合的无效条件

论文没有写出 $F_\beta$ 的公式，但明确给出了两类融合的内存行为。据此可以把无效条件归纳如下【推导，基于 §I、§II 的陈述】：

**LBDF 的无效条件**

1. **权重条件**：组内所有卷积的权重之和超过 $\beta$，即 $\sum_{i\in\phi}|W_i|>\beta$。由于权重必须整段驻留，这是最直接的条件。单算子 $|W_i|>\beta$ 时该算子"不可融合"，应在搜索前剔除（§III-D 末段、§IV-B）。
2. **行缓冲条件**：为产生最后一层一行输出所需的输入行、各中间 fmap 行，加上权重和输出行，总和超过 $\beta$。行数由累计 halo 决定（本系列第 01 篇：需要输出行 $[a,b]$ → 输入行 $[\sigma a,\sigma b+R-1]$）。
3. **跳连 / 算子类型条件**（定性）：跨分辨率的残差跳连破坏行对齐，使跳连张量需要整张驻留（§II 引 [4] 用 ReLU 压缩与 tiling 缓解）；SE 模块的 Conv→Matmul 跳连对 LBDF 不友好（§IV-C 对 Fig. 4 的讨论）。

**BRR 的无效条件**

1. **激活共驻条件**：BRR 按层顺序执行、权重分块流式加载，缓冲由激活主导；在任一执行步，所有"已产生且仍有消费者"的激活张量之和加当前权重块超过 $\beta$ 即无效。分支路径在汇合点前需要多条分支输出同时驻留（§II "branching operation paths"），是最典型的触发场景。
2. **SE 模块条件**：全局池化 → 全连接 → 逐通道缩放使整张 fmap 的生命周期贯穿整个块，无法按层释放，BRR 对其"不友好"（§II）；因此论文不为 MobileNetV3 与 EfficientNet 训练 BRR 的 GNN（Fig. 3 说明）。

### 4.3 最小反例

**LBDF 反例（权重条件）**【推演】：两个串联的 3×3 卷积，256 输入通道、256 输出通道，INT8。每个权重 $3\cdot3\cdot256\cdot256=589{,}824$ B ≈ 576 KB；两个共 1.18 MB。取 $\beta=1$ MB：整组无效（权重和超限）；切成两个单层组，各 576 KB 有效。这说明 LBDF 下"堆叠越多越省 DRAM"的直觉在通道数大时被权重条件直接否决。

**BRR 反例（激活共驻条件）**【推演】：MobileNetV2 的倒残差块在 56×56 分辨率、输入 24 通道、扩展 6 倍：输入 75.3 KB，扩展后的中间 fmap 451.6 KB，1×1 卷积极少（24×144×1 B = 3.4 KB）。执行扩展层时输入与输出共驻 = 526.9 KB。取 $\beta=512$ KB：该层**单独**就无法用 BRR 执行，与权重无关；而同一层用 LBDF 只需 3.4 KB 权重 + 一行输入 + 一行输出（约 9.5 KB）。两类融合的有效域互补：LBDF 适合激活大、权重小的层（深度卷积、移动端网络前段），BRR 适合权重大、激活小的层（后段 1×1 卷积、全连接）。

### 4.4 根因：无效解处理的代价

**【原文，§I】** 搜索以固定预算运行；若算法频繁产生无效划分或次优融合组，预算被浪费。两种简单处理都有缺陷：丢弃整个划分会连带丢掉其中优质的融合组；随机切分不顾 DRAM 代价。**【推导】** 根因在于：有效性检查 $F_\beta$ 是黑盒数值函数，只告诉"超了多少"，不告诉"是哪些边导致的超限"；而 GET 恰好能把黑盒分类器的判责以子图形式暴露出来——前提是分类器是一个 GNN。这就是本文把 $F_\beta$ 包一层 GNN 的根本原因（§III-A）。

## 5. 核心洞察与创新点

### 5.1 创新一：把有效性检查包装成 GNN 二分类，从而可以解释

- **观察到什么**：$F_\beta$ 的公式随融合类型而异、不通用，且 GET 只能作用于 GNN（需要节点 / 边的 latent 表示才能避免穷举）。
- **为什么可以利用**：GNN 可以以 >95% 的精度模仿 $F_\beta$（§IV-A）；一旦分类器是 GNN，三类现成 GET 都能直接用。
- **改变了哪一步**：原来"数值函数 → 超限 → 随机切"变成"数值函数 → 训练 GNN 模仿 → GET 给边 → 代价感知地切"。
- **收益**：解释边集合通常远小于全部内部边，减少 $F_\beta$、$F_D$ 查询；切分点更有可能一次得到有效组（矫正率 50.7%–94.0%，Table V）。
- **代价**：每种融合类型训练一个 GNN（几分钟）加 PG/RG 的预训练参数（数小时）；需要 >54k 样本。
- **去掉会怎样**：退回随机切分，Table II–IV 的基线列即为其结果。

### 5.2 创新二：跳连下的多边切除规则

- **观察**：残差、SE 等结构使删一条边不足以把融合组分成两个不连通子图。
- **设计**【原文，§III-C】：先对全图拓扑排序并给节点升序编号（输入为 0，输出为 $|\mathcal{E}|-1$，边满足 $i<j$）。若删 $(i,j)$ 不能分离，分两种情况：(a) $(i,j)$ 本身是跳连，且 $\phi^i$ 与 $\phi^j$ 之间还有其他边——逐一尝试追加删除，仍连通则为嵌套跳连（SE 模块），递归追加；(b) $(i,j)$ 被至少一条跳连包围——找出并一并删除。对重叠的边集保持最小解集合（Fig. 2(c) 的解释最终只产生三个解）。
- **代价**：候选解数量可能增长，需去重与最小化。

### 5.3 创新三：贪心树状递归拆分

- **观察**：候选切法可以按"产生多少个有效组"粗分为三类；优先级应是"两边都有效" > "一边有效" > "两边都无效"。
- **设计**【原文，Algorithm 1】：对每条解释边 $(i,j)$ 切分并检查：Cat.1 两边都有效 → 收入 $\mathcal{S}_1$；否则（且 $\mathcal{S}_1$ 为空时）一边有效 → $\mathcal{S}_2$，两边无效 → $\mathcal{S}_3$。若 $\mathcal{S}_1\neq\emptyset$，返回其中 $F_D$ 最小者；否则若 $\mathcal{S}_2\neq\emptyset$，取**有效组节点数最多**的解，对无效组递归；否则对所有 $\mathcal{S}_3$ 中的两边分别递归，返回总 $F_D$ 最小者。
- **收益**：Cat.1 一步到位；Cat.2 的贪心让已确定有效的部分尽量大，减少递归深度；Cat.3 保证最坏情况下仍能终止。
- **代价**：Cat.3 需要双路递归，查询数指数增长的隐患由解释边集合小与记忆化（§IV-B）抑制。
- **单节点退化**：$\phi$ 只含一个节点时解释边集为空，返回"无法融合"（如 LBDF 下权重超限的单算子），这类节点应在搜索前剔除。

### 5.4 新旧方案对照与流程图

| 维度 | 随机切分 | 本文 |
|---|---|---|
| 切分依据 | 随机 | GET 解释边（含跳连增补） |
| 候选数量 | 任意内部边 | 解释子集中的边（更少） |
| 选择准则 | 无 | Cat.1 最小 $F_D$；Cat.2 最大有效节点；Cat.3 全递归取最小 |
| 查询开销 | 每次切分都要查 $F_\beta$ | 同左，但候选更少、记忆化缓存 |
| 与搜索算法的关系 | 内置于 RS/LS/NSGA-II | 替换其"切分"步骤，其余不变 |

```text
(a) 搜索算法 ──▶ 划分方案 Φ ──▶ F_β 逐组检查 ──▶ 无效组 φ_n
(b) φ_n ──▶ GNN θ（模仿 F_β）──▶ GET Θ ──▶ 解释边集 ε（跳连需多边）
(c) 对 ε 中每条边：切分 → 检查两侧 ──▶ 分类 S1 / S2 / S3
(d) S1 非空：取 min F_D ；否则 S2：最大有效组 + 递归；否则 S3：双路递归
```

```text
随机切分树（一种可能路径）                       GET 引导的贪心树（§7.3）
{0,1,2,3,4} ✗                                    {0,1,2,3,4} ✗   ε={(0,1),(1,2)}
 └─(0,1)→ {0} ✓ | {1,2,3,4} ✗                     └─(1,2)→ {0,1} ✗ | {2,3,4} ✓   Cat.2，有效组最大
             └─(2,3)→ {1,2} ✗ | {3,4} ✓                      └─(0,1)→ {0} ✓ | {1} ✓   Cat.1
                       └─(1,2)→ {1} ✓ | {2} ✓
结果：4 组，≈359 KB                               结果：3 组，≈334 KB
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：本文的价值在于把"无效融合组"从一个只能丢弃或随机处理的搜索副产品，变成一个可解释、可代价感知修复的对象；代价是多训练一个 GNN。</div>

```mermaid
graph LR
  subgraph SRCH["搜索算法（RS / LS / NSGA-II）"]
    PHI["划分方案 Φ：互不相交、弱连通的融合组 φ_n"]
  end
  subgraph CHK["有效性检查（Fig. 2a）"]
    FB["分析式检查器 F_β<br/>逐组判定 F_β(φ_n) ≤ β ？"]
  end
  subgraph EXPL["图解释（Fig. 2b–c）"]
    GNN["GNN θ：模仿 F_β 的二分类器<br/>测试准确率与 F1 > 95%"]
    GET["GET Θ（GNNE / PG / RG）<br/>输出解释边集 ε"]
    SKIP["跳连多边切除（§III-C）<br/>被跳连包围 → 一并删；嵌套跳连 → 递归追加"]
  end
  subgraph SPLIT["代价感知切分（Algorithm 1，Fig. 2d）"]
    CUT["对 ε 中每条边 (i,j) 切分<br/>F_β 检查两侧 → Cat.1 / Cat.2 / Cat.3"]
    REC["Cat.1 取 min F_D；Cat.2 取最大有效组 + 递归<br/>Cat.3 双路递归取总 F_D 最小"]
    MEM["记忆化缓存<br/>以原无效组为键"]
  end
  subgraph OUT["输出"]
    FD["有效划分 Φ*<br/>目标 Eq. 2：Σ F_D(φ_n) 最小"]
  end
  PHI --> FB
  FB -->|"有效"| FD
  FB -->|"无效组 φ_n"| GNN
  GNN --> GET
  GET --> SKIP
  SKIP -->|"解释边集 ε"| CUT
  CUT --> REC
  REC -->|"仍无效的子组"| CUT
  REC --> MEM
  MEM -->|"命中即返回"| REC
  REC -->|"有效子组"| FD
  classDef f03in fill:#fff3e0,stroke:#ef6c00,color:#000;
  classDef f03chk fill:#eceff1,stroke:#607d8b,color:#000;
  classDef f03exp fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef f03spl fill:#ffe082,stroke:#f9a825,color:#000;
  classDef f03out fill:#c8e6c9,stroke:#2e7d32,color:#000;
  class PHI f03in;
  class FB f03chk;
  class GNN,GET,SKIP f03exp;
  class CUT,REC,MEM f03spl;
  class FD f03out;
```

图 A（§5）：整体机制——搜索算法给出划分 Φ，F_β 逐组判有效性；无效组交给 GNN + GET 得到解释边集 ε（跳连需多边切除），再按 Algorithm 1 对 ε 中的边切分、分类、递归，直到所有组都有效。看这张图要抓住的一点：**GET 把"切哪里"从随机试探变成有依据的少量候选**，F_β 与 F_D 的查询因此变少、切分点更可能一次命中有效组。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值范围 | 是否决策变量 |
|---|---|---|---|---|
| $G=(\mathcal{E}_G,\mathcal{V}_G)$ | 计算图 | — | DAG | 否 |
| $\Phi=(\mathcal{E}_\Phi,\mathcal{V}_\Phi)$ | 划分方案 | — | 互不相交、弱连通 | **是** |
| $\phi_n$ | 第 $n$ 个融合组（子图） | — | $\subseteq G$ | **是** |
| $\beta$ | 片上缓冲容量 | B | 实验取 128/256/512/1024/2048 KB | 否（超参） |
| $F_\beta(\phi)$ | 融合组缓冲需求 | B | — | 否（黑盒） |
| $F_D(\phi)$ | 融合组 DRAM 访问 | B（报告为 MB） | — | 否（黑盒） |
| $\theta$ | GNN 参数 | — | 4 层 k-GNN，隐层 128 | 训练得到 |
| $\Theta$ | GET（GNNE / PG / RG） | — | — | 选择 |
| $p(G\|\theta)$ | GNN 对 $G$ 的类别分布 | 概率 | [0,1] | — |
| $G^*$ | 解释子图 | — | $\subseteq G$ | GET 输出 |
| $\epsilon_{(\phi,\beta)}$ | 解释边集合 | 边集 | $\subseteq\mathcal{E}_\phi$ | GET 输出 |
| $\mathcal{S}_1,\mathcal{S}_2,\mathcal{S}_3$ | 三类候选解 | 集合 | — | 算法内部 |
| $K$ | LS / NSGA-II 的 top-$K$ | 个 | 10 | 否 |

### 6.2 四个关键公式

**Eq. 1（GNNExplainer 目标）**【原文，§II-B】：

$$
\max_{G^*}\ MI\bigl(p(G|\theta),G^*\bigr)=H\bigl(p(G|\theta)\bigr)-H\bigl(p(G^*|\theta)\bigr)
$$

七步说明：(1) 目的：找出对预测影响最大的子图；(2) 出发点：互信息 $MI(X,Y)=H(X)-H(X|Y)$，这里把 $G^*$ 当作观测；(3) 变换依据：把 $H(X|G^*)$ 近似为 $H(p(G^*|\theta))$，即"只看子图时 GNN 预测分布的熵"；(4) 含义：若子图足以复现原预测，其分布与原分布同样"尖锐"（熵相近），MI 大；(5) 求解：GNNE 用分数邻接矩阵控制候选子图数量，每个新图从头解释；(6) 成立条件：GNN 对子图的预测 $p(G^*|\theta)$ 有定义（需对遮蔽后的图做前向）；(7) 特殊情况：PG 与 RG 不直接优化 Eq. 1，而是分别用预训练 MLP 与 RL 策略近似。

**一个数值提醒**【推导】：以自然对数为底，$H(0.98)=-0.98\ln0.98-0.02\ln0.02=0.098$ nats，$H(0.90)=0.325$ nats。若遮蔽某条边后 GNN 对"无效"的预测概率从 0.98 降到 0.90，按 Eq. 1 的近似 $MI=0.098-0.325<0$。这说明 Eq. 1 的近似只在"遮蔽后预测仍保持同类且置信度不降"的子图上才有意义；GNNE 因此用分数邻接矩阵做软遮蔽，并对子图规模加正则，使解释子图是"最小但足以维持原预测"的那一部分。对本篇的用法而言，解释边集 $\epsilon$ 可以理解为"维持无效判定所依赖的最小边集"——这些边两端的融合是超限的主要来源，沿它们切开，剩下的部分才有可能被判为有效。

**Eq. 2（优化问题）**【原文，§III】：

$$
\min_{\Phi}\ \sum_{\phi_n\in\Phi}F_D(\phi_n)\qquad\text{s.t.}\ \forall\phi_n\in\Phi:\ F_\beta(\phi_n)\le\beta
$$

约束是对每个组单独成立的硬约束；目标对所有组求和。

**Eq. 3（GNN 模仿有效性）**【原文，§III-B】：$Validity=\sigma\bigl(p(y|\phi,\beta,\theta)\bigr)$，$y$ 为"是否无效"的离散标签，$\sigma$ 为 argmax。节点特征包含算子类型、输入 / 输出张量形状、权重张量大小以及**缓冲容量 $\beta$ 本身**（§IV-A）——这一点很关键：同一个融合组在不同 $\beta$ 下标签不同，把 $\beta$ 作为特征使一个 GNN 能覆盖多个容量。

**Eq. 4（解释边集）**【原文，§III-B】：$\epsilon_{(\phi_n,\beta)}=\Theta(\phi_n,\beta,\theta)=\{(i,j)\}\in\mathcal{E}_\phi$。每条边 $(i,j)$ 代表一对节点，它们的"融合代价"对无效性有贡献；在边上切分得到 $\phi^i_n$ 与 $\phi^j_n$。

### 6.3 本文手推用的代价模型（【推演】，非论文公式）

为了让 §7 可以手算，下面给出一个**透明的**模型。空间分辨率 28×28，INT8，每像素每通道 1 B；一行 16 通道记 $c_X=28\cdot16=448$ B，一行 96 通道记 $c_E=28\cdot96=2688$ B。

**LBDF 缓冲需求**：

$$
F_\beta^{\text{LBDF}}(\phi)=\sum_{i\in\phi}|W_i|\ +\ \sum_{\text{fmap }f\text{ 在 }\phi\text{ 内被消费}}rows(f)\cdot c(f)\ +\ \text{输出行},
$$

其中 $rows(f)=1+\sum_{i\text{ 在 }f\text{ 之后、组内最后一个卷积之前}}(R_i-1)$（累计 halo，步长为 1），尾部逐元素 / Add 节点原地覆盖输出行，不额外占用。

**BRR 缓冲需求**：

$$
F_\beta^{\text{BRR}}(\phi)=\max_{\text{步 }t}\Bigl[\sum_{f\text{ 在步 }t\text{ 存活}}|f|\ +\ \min(|W_t|,\kappa)\Bigr],
$$

按层顺序执行，激活张量从产生到最后一个消费者完成时存活，权重按不超过 $\kappa$（取 4 KB）的分块流式加载。

**DRAM 代价**：

$$
F_D(\Phi)=\sum_{(i,j)\in\mathcal{V}_\Phi}2\,|T_{ij}|\ +\ \sum_{\phi\in\Phi}\ \sum_{i\in\phi}|W_i|\ +\ \sum_{\text{网络输入被各组读取}}|X|\ +\ |\text{网络输出}|,
$$

跨组张量一写一读各计一次；每个组执行时加载一次权重。

### 6.4 小规模数值：各子组的缓冲需求（β = 12 KB = 12288 B）

**【推演】** 融合组候选为 MobileNetV2 式倒残差块，节点编号按拓扑序：

| 节点 | 算子 | 权重 | 输出 fmap | 行字节 |
|---|---|---|---|---|
| 0 | Conv1×1，16→96（扩展 6×） | 1536 B | 28×28×96 = 75264 B（73.5 KB） | $c_E$ |
| 1 | DWConv3×3，96 | 864 B | 73.5 KB | $c_E$ |
| 2 | Conv1×1，96→16（投影） | 1536 B | 28×28×16 = 12544 B（12.25 KB） | $c_X$ |
| 3 | Add(X, 节点 2 输出)（跳连 X→3） | 0 | 12.25 KB | $c_X$ |
| 4 | ReLU | 0 | 12.25 KB | $c_X$ |

输入 $X$：12.25 KB。内部边：0→1、1→2、2→3、3→4；外部边：X→0、X→3。

| 子组 | 计算 | $F_\beta^{\text{LBDF}}$ | 12 KB 下 |
|---|---|---|---|
| {0,1,2,3,4} | 3936 + 3×448 + 3×2688 + 2688 + 448 | 16480 B = 16.09 KB | 无效 |
| {0} | 1536 + 1×448 + 2688 | 4672 B = 4.56 KB | 有效 |
| {1} | 864 + 3×2688 + 2688 | 11616 B = 11.34 KB | 有效 |
| {0,1} | 2400 + 1344 + 8064 + 2688 | 14496 B = 14.16 KB | 无效 |
| {1,2,3,4} | 2400 + 8064 + 2688 + 448 + 448(X 行) | 14048 B = 13.72 KB | 无效 |
| {0,1,2} | 3936 + 1344 + 8064 + 2688 + 448 | 16480 B = 16.09 KB | 无效 |
| {2,3,4} | 1536 + 1×2688 + 448 + 448 | 5120 B = 5.00 KB | 有效 |
| {3,4} | 448 + 448 | 896 B | 有效 |
| {4} | 448 | 448 B | 有效 |

**BRR 对照**（同一组）：{0,1,2,3,4} 在执行节点 1 时存活 X(12.25 KB) + 节点 0 输出(73.5 KB) + 节点 1 输出(73.5 KB) + 权重块 ≈ 160 KB；{0,1} ≈ 148 KB；{1} 单独 ≈ 148 KB；{2,3,4} ≈ 87 KB；{0} ≈ 87 KB。于是在 β = 128 KB 下，LBDF 可以整块融合（16 KB < 128 KB）而 BRR 连节点 1 单独都放不下；在 β = 8 KB 下，LBDF 只能融合 {2,3,4}、{3,4}、{4}，节点 1 单独（11.3 KB）也不可行。这正是 §4.3 "有效域互补"的数值体现。

**边界情况**：(i) 步长为 2 的块，累计 halo 按本系列第 01 篇的带步长公式计算，行数会增大；(ii) 若跳连跨越分辨率变化（X 与节点 2 输出行数不同），Add 需要上采样，行缓冲无法覆盖，LBDF 需整张 X 驻留（12.25 KB），整组需求升至约 28 KB；(iii) BRR 的 $\kappa$ 若取更大（权重不分块），则权重条件重新出现，两类融合的边界向 LBDF 靠拢。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：论文只给出 $F_\beta$ 与 $F_D$ 的角色，不给公式；做手推时必须自己定义模型并保持一致——本文用"权重全驻留 + 累计 halo 行缓冲"描述 LBDF，用"按层执行 + 激活存活区间"描述 BRR。</div>

## 7. 算法执行流程

### 7.1 整体流程

**【原文，Fig. 2、Algorithm 1】**

1. 搜索算法（RS / LS / NSGA-II）生成划分方案 $\Phi$；分析式检查器 $F_\beta$ 逐组判定（Fig. 2(a)）。
2. 对每个无效组 $\phi_n$，送入 GNN $\theta$ 与 GET $\Theta$，得到解释边集 $\epsilon$；按 §III-C 处理跳连，增补必须同时删除的边（Fig. 2(b)(c)）。
3. 对 $\epsilon$ 中每条边 $(i,j)$ 切分，用 $F_\beta$ 检查两侧，归入三类（Fig. 2(d)）。
4. 按 Cat.1 → Cat.2 → Cat.3 的优先级返回或递归。
5. 用记忆化缓存递归结果（以原无效组为键）、以及每个融合组的 $F_\beta$、$F_D$ 值（§IV-B）。

```mermaid
sequenceDiagram
  participant SA as 搜索算法（RS / LS / NSGA-II）
  participant FB as F_β 分析式检查器
  participant GE as GNN θ + GET Θ
  participant SP as Split 递归拆分（Algorithm 1）
  participant MEM as 记忆化缓存
  SA->>FB: 划分方案 Φ，逐组检查
  FB-->>SA: 有效组通过；无效组 φ_n 送解释
  SA->>GE: 无效组 φ_n 与容量 β
  GE-->>SP: 解释边集 ε（已含跳连多边增补）
  loop 对 ε 中每条边 (i,j)
    SP->>FB: 切分两侧 φ_i、φ_j 的 F_β
    FB-->>SP: 两侧有效性 → Cat.1 / Cat.2 / Cat.3
  end
  SP->>MEM: 以原无效组为键写入拆分结果
  MEM-->>SP: 再次遇到同一无效组时直接返回
  SP-->>SA: 有效子组（Cat.1 最小 F_D / Cat.2 递归 / Cat.3 双路递归）
```

编译期一次"无效组修复"的交互时序（§7.1 五步）：F_β 查询只发生在"逐组检查"与"切分后检查两侧"两处；解释边集 ε 越小、递归越浅，查询越少。

### 7.2 伪代码（按 Algorithm 1 整理，补全被截断的不等号）

```text
function Split(φ, β, F_β, F_D, θ, Θ):
    ε ← Θ(φ, β, θ)                       # 解释边集，已含跳连增补
    S1, S2, S3 ← ∅, ∅, ∅
    for (i,j) in ε:
        φ_i, φ_j ← Partition((i,j), φ)
        if F_β(φ_i) ≤ β and F_β(φ_j) ≤ β:            # Cat.1
            S1 ← S1 ∪ {(φ_i, φ_j)}
        else if S1 = ∅:                                # 仅在尚无 Cat.1 解时记录
            if F_β(φ_i) ≤ β or F_β(φ_j) ≤ β:          # Cat.2（一边有效）
                φ_valid, φ_invalid ← Sort(φ_i, φ_j)
                S2 ← S2 ∪ {(φ_valid, φ_invalid)}
            else:                                      # Cat.3（两边无效）
                S3 ← S3 ∪ {(φ_i, φ_j)}
    if S1 ≠ ∅:  return argmin_{S1} (F_β 合法下) F_D(φ_i)+F_D(φ_j)
    elif S2 ≠ ∅:
        (φ*_valid, φ*_invalid) ← argmax_{S2} |nodes(φ_valid)|
        return (φ*_valid, Split(φ*_invalid, β, F_β, F_D, θ, Θ))
    else:
        S3* ← ∅
        for (φ_i, φ_j) in S3:
            S3* ← S3* ∪ {(Split(φ_i,…), Split(φ_j,…))}
        return argmin_{S3*} total F_D
    # φ 只含 1 个节点时 ε 为空，返回“无法融合”
```

**注意一个实现细节**【推导】：Algorithm 1 第 8 行的 `else if S1 = ∅` 意味着一旦出现 Cat.1 解，后续候选不再记录为 Cat.2 / Cat.3；这是合理的剪枝，但也意味着 Cat.1 内部仍需遍历全部 $\epsilon$ 以取最小 $F_D$。

### 7.3 最小非平凡例子：5 节点倒残差块的完整手推

**【推演】** 用 §6.4 的图，$\beta=12$ KB，融合方式 LBDF。搜索算法给出候选划分 $\Phi=\{\{0,1,2,3,4\}\}$。

**第一步：判定无效。** $F_\beta^{\text{LBDF}}(\{0,\dots,4\})=16480$ B $>12288$ B → 无效。

**第二步：GNNExplainer 式打分。** 真实的 GNNE 按 Eq. 1 用分数邻接矩阵遮蔽边并测 $p(G^*|\theta)$ 的熵；这里用一个与之一致的透明代理【推演】：边的重要性 = 切掉该边后峰值缓冲需求的下降量，$imp(i,j)=F_\beta(\phi)-\max\bigl(F_\beta(\phi^i),F_\beta(\phi^j)\bigr)$。因为 GNN 模仿的是 $F_\beta$，"遮蔽后预测有效性概率上升最多"的边与此代理在单调意义上等价。

| 候选边 | 切分后两侧需求 | $\max$ | $imp$ |
|---|---|---|---|
| (0,1) | {0} 4672；{1,2,3,4} 14048 | 14048 | 2432 B |
| (1,2) | {0,1} 14496；{2,3,4} 5120 | 14496 | 1984 B |
| (2,3) | {0,1,2} 16480；{3,4} 896 | 16480 | 0 |
| (3,4) | {0,1,2,3} 16480；{4} 448 | 16480 | 0 |

取阈值 1 KB，解释边集 $\epsilon=\{(0,1),(1,2)\}$——只有这两条边"对无效性有实质贡献"，因为权重 3.9 KB 与扩展层行缓冲 8 KB 都集中在块的前半部分。切 (2,3)、(3,4) 完全不降低峰值。

**跳连处理（§III-C）**：本组内跳连 X→3 的源节点 X 在组外，所以删任一内部边都能分离组，无需增补。若把上一块的 ReLU（记为节点 5，输出 X）也并入组，则 $\phi'=\{5,0,1,2,3,4\}$，边 5→0 与 5→3 构成"被跳连包围"的情形（情况 (b)）：候选边 (5,0) 必须与 (5,3) 一同删除；候选边 (5,3) 是跳连本身（情况 (a)），需追加 (5,0)。两个候选给出同一个解 $\{5\}|\{0,\dots,4\}$，最小化后只剩一个。

**第三步：贪心树状递归（第一层）。** 对 $\epsilon$ 中两条边切分并分类：

| 候选 | 左侧 | 右侧 | 分类 |
|---|---|---|---|
| (0,1) | {0} 4.56 KB ✓ | {1,2,3,4} 13.72 KB ✗ | Cat.2，有效组 1 个节点 |
| (1,2) | {0,1} 14.16 KB ✗ | {2,3,4} 5.00 KB ✓ | Cat.2，有效组 3 个节点 |

$\mathcal{S}_1=\emptyset$，$\mathcal{S}_2$ 有两个解。贪心选择**有效组节点数最多**者 → 切 (1,2)，接受 {2,3,4}，对 {0,1} 递归。

**第四步：递归（第二层）。** $\text{Split}(\{0,1\})$：$F_\beta=14496$ 无效；解释边集 $\epsilon'=\{(0,1)\}$；切分得 {0} 4.56 KB ✓ 与 {1} 11.34 KB ✓ → **Cat.1**，$\mathcal{S}_1$ 只有一个解，返回。

**第五步：最终分组与 DRAM 访问。** $\Phi^*=\{\{0\},\{1\},\{2,3,4\}\}$。按 §6.3 的 $F_D$：

- 跨组边 (0,1)：节点 0 输出 73.5 KB × 2 = 147 KB；跨组边 (1,2)：73.5 KB × 2 = 147 KB；
- X 被 {0} 与 {2,3,4} 各读一次：2 × 12.25 KB = 24.5 KB；
- 权重各加载一次：1536 + 864 + 1536 = 3936 B ≈ 3.8 KB；
- 网络输出写回：12.25 KB。
- 合计 $F_D\approx 147+147+24+3.8+12\approx 334$ KB。

<div class="f03b-fig" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;margin:14px 0;color:#222;overflow-x:auto;">
<svg class="f03b" viewBox="0 0 680 392" style="width:100%;max-width:680px;font-family:Helvetica,Arial,'PingFang SC','Microsoft YaHei',sans-serif;" xmlns="http://www.w3.org/2000/svg">
<defs><marker id="f03b-arrow" markerWidth="8" markerHeight="8" refX="7" refY="4" orient="auto"><path d="M0,0 L8,4 L0,8 z" fill="#455a64"/></marker></defs>
<text x="8" y="18" font-size="14" font-weight="bold" fill="#222">图 B（§7.3）：5 节点倒残差块 + 跳连的计算图，框选最终融合组 {0} | {1} | {2,3,4}，并标出每个张量的活跃区间</text>
<text x="8" y="38" font-size="11" fill="#222">虚线框 = 融合组（β = 12 KB 下全部有效）；下方横条 = 张量在哪些组里被读 / 写：<tspan fill="#f9a825" font-weight="bold">■ 经 DRAM</tspan>　<tspan fill="#2e7d32" font-weight="bold">■ 片上直接传递</tspan>。字节数取自 §6.4 表。</text>
<rect x="70" y="54" width="104" height="70" fill="none" stroke="#2e7d32" stroke-width="1.5" stroke-dasharray="5,3"/>
<text x="72" y="50" font-size="11" font-weight="bold" fill="#2e7d32">{0}</text>
<rect x="180" y="54" width="104" height="70" fill="none" stroke="#2e7d32" stroke-width="1.5" stroke-dasharray="5,3"/>
<text x="182" y="50" font-size="11" font-weight="bold" fill="#2e7d32">{1}</text>
<rect x="290" y="54" width="334" height="70" fill="none" stroke="#2e7d32" stroke-width="1.5" stroke-dasharray="5,3"/>
<text x="292" y="50" font-size="11" font-weight="bold" fill="#2e7d32">{2,3,4}</text>
<rect x="8" y="62" width="52" height="54" fill="#fff3e0" stroke="#ef6c00"/>
<text x="34" y="84" font-size="10" fill="#222" text-anchor="middle">X 输入</text>
<text x="34" y="100" font-size="10" fill="#222" text-anchor="middle">12.25 KB</text>
<rect x="76" y="62" width="92" height="54" fill="#e3f2fd" stroke="#1565c0"/>
<text x="122" y="78" font-size="10" fill="#222" text-anchor="middle">0 · Conv1×1 16→96</text>
<text x="122" y="92" font-size="10" fill="#222" text-anchor="middle">权重 1536 B</text>
<text x="122" y="106" font-size="10" fill="#222" text-anchor="middle">输出 73.5 KB</text>
<rect x="186" y="62" width="92" height="54" fill="#e3f2fd" stroke="#1565c0"/>
<text x="232" y="78" font-size="10" fill="#222" text-anchor="middle">1 · DWConv3×3 96</text>
<text x="232" y="92" font-size="10" fill="#222" text-anchor="middle">权重 864 B</text>
<text x="232" y="106" font-size="10" fill="#222" text-anchor="middle">输出 73.5 KB</text>
<rect x="296" y="62" width="92" height="54" fill="#e3f2fd" stroke="#1565c0"/>
<text x="342" y="78" font-size="10" fill="#222" text-anchor="middle">2 · Conv1×1 96→16</text>
<text x="342" y="92" font-size="10" fill="#222" text-anchor="middle">权重 1536 B</text>
<text x="342" y="106" font-size="10" fill="#222" text-anchor="middle">输出 12.25 KB</text>
<rect x="406" y="62" width="92" height="54" fill="#e3f2fd" stroke="#1565c0"/>
<text x="452" y="78" font-size="10" fill="#222" text-anchor="middle">3 · Add(X, 节点 2)</text>
<text x="452" y="92" font-size="10" fill="#222" text-anchor="middle">权重 0</text>
<text x="452" y="106" font-size="10" fill="#222" text-anchor="middle">输出 12.25 KB</text>
<rect x="516" y="62" width="92" height="54" fill="#e3f2fd" stroke="#1565c0"/>
<text x="562" y="78" font-size="10" fill="#222" text-anchor="middle">4 · ReLU</text>
<text x="562" y="92" font-size="10" fill="#222" text-anchor="middle">权重 0</text>
<text x="562" y="106" font-size="10" fill="#222" text-anchor="middle">输出 12.25 KB</text>
<line x1="60" y1="89" x2="74" y2="89" stroke="#455a64" stroke-width="1.5" marker-end="url(#f03b-arrow)"/>
<line x1="168" y1="89" x2="184" y2="89" stroke="#455a64" stroke-width="1.5" marker-end="url(#f03b-arrow)"/>
<line x1="278" y1="89" x2="294" y2="89" stroke="#455a64" stroke-width="1.5" marker-end="url(#f03b-arrow)"/>
<line x1="388" y1="89" x2="404" y2="89" stroke="#455a64" stroke-width="1.5" marker-end="url(#f03b-arrow)"/>
<line x1="498" y1="89" x2="514" y2="89" stroke="#455a64" stroke-width="1.5" marker-end="url(#f03b-arrow)"/>
<line x1="608" y1="89" x2="640" y2="89" stroke="#455a64" stroke-width="1.5" marker-end="url(#f03b-arrow)"/>
<text x="644" y="93" font-size="10" fill="#222">输出</text>
<path d="M34,116 L34,150 L452,150 L452,118" fill="none" stroke="#c62828" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#f03b-arrow)"/>
<text x="243" y="146" font-size="10" fill="#c62828" text-anchor="middle">跳连 X → 3（源节点 X 在组外）</text>
<text x="128" y="206" font-size="11" font-weight="bold" fill="#2e7d32" text-anchor="middle">组 {0}</text>
<text x="238" y="206" font-size="11" font-weight="bold" fill="#2e7d32" text-anchor="middle">组 {1}</text>
<text x="460" y="206" font-size="11" font-weight="bold" fill="#2e7d32" text-anchor="middle">组 {2,3,4}</text>
<line x1="183" y1="212" x2="183" y2="330" stroke="#2e7d32" stroke-dasharray="3,3"/>
<line x1="293" y1="212" x2="293" y2="330" stroke="#2e7d32" stroke-dasharray="3,3"/>
<text x="8" y="226" font-size="10" fill="#222">X 12.25 KB</text>
<rect x="80" y="214" width="96" height="16" fill="#ffe082" stroke="#f9a825"/><text x="128" y="226" font-size="10" fill="#222" text-anchor="middle">读 ← DRAM</text>
<rect x="300" y="214" width="320" height="16" fill="#ffe082" stroke="#f9a825"/><text x="460" y="226" font-size="10" fill="#222" text-anchor="middle">读 ← DRAM（Add 的跳连输入）</text>
<text x="8" y="234" font-size="9" fill="#222">读 2 次 = 24.5 KB</text>
<text x="8" y="246" font-size="10" fill="#222">节点 0 输出 73.5 KB</text>
<rect x="80" y="234" width="96" height="16" fill="#ffe082" stroke="#f9a825"/><text x="128" y="246" font-size="10" fill="#222" text-anchor="middle">写 → DRAM</text>
<rect x="190" y="234" width="96" height="16" fill="#ffe082" stroke="#f9a825"/><text x="238" y="246" font-size="10" fill="#222" text-anchor="middle">读 ← DRAM</text>
<text x="8" y="254" font-size="9" fill="#222">跨组边 (0,1)：×2 = 147 KB</text>
<text x="8" y="266" font-size="10" fill="#222">节点 1 输出 73.5 KB</text>
<rect x="190" y="254" width="96" height="16" fill="#ffe082" stroke="#f9a825"/><text x="238" y="266" font-size="10" fill="#222" text-anchor="middle">写 → DRAM</text>
<rect x="300" y="254" width="320" height="16" fill="#ffe082" stroke="#f9a825"/><text x="460" y="266" font-size="10" fill="#222" text-anchor="middle">读 ← DRAM</text>
<text x="8" y="274" font-size="9" fill="#222">跨组边 (1,2)：×2 = 147 KB</text>
<text x="8" y="286" font-size="10" fill="#222">节点 2 输出 12.25 KB</text>
<rect x="300" y="274" width="320" height="16" fill="#c8e6c9" stroke="#2e7d32"/><text x="460" y="286" font-size="10" fill="#222" text-anchor="middle">产生 → 消费，都在组 {2,3,4} 内：片上传递</text>
<text x="8" y="294" font-size="9" fill="#222">组内：0</text>
<text x="8" y="306" font-size="10" fill="#222">网络输出 12.25 KB</text>
<rect x="300" y="294" width="320" height="16" fill="#ffe082" stroke="#f9a825"/><text x="460" y="306" font-size="10" fill="#222" text-anchor="middle">写 → DRAM（网络输出写回）</text>
<text x="8" y="314" font-size="9" fill="#222">写回 = 12.25 KB</text>
<text x="8" y="326" font-size="10" fill="#222">权重</text>
<rect x="80" y="314" width="96" height="16" fill="#ffe082" stroke="#f9a825"/><text x="128" y="326" font-size="10" fill="#222" text-anchor="middle">加载 W0 1536 B</text>
<rect x="190" y="314" width="96" height="16" fill="#ffe082" stroke="#f9a825"/><text x="238" y="326" font-size="10" fill="#222" text-anchor="middle">加载 W1 864 B</text>
<rect x="300" y="314" width="320" height="16" fill="#ffe082" stroke="#f9a825"/><text x="460" y="326" font-size="10" fill="#222" text-anchor="middle">加载 W2 1536 B</text>
<text x="8" y="334" font-size="9" fill="#222">各一次 = 3.8 KB</text>
<text x="8" y="356" font-size="12" font-weight="bold" fill="#222">合计 F_D ≈ 147 + 147 + 24 + 3.8 + 12 ≈ 334 KB</text>
<text x="8" y="374" font-size="11" fill="#222">看图要点：12 KB 缓冲下这个块只能切成 3 组，扩展层的两个 73.5 KB 激活各自跨越一条组边界，于是一写一读各计两次——</text>
<text x="8" y="388" font-size="11" fill="#222">334 KB 里几乎全是这两次往返（147 + 147）；整块融合（β ≥ 16.1 KB）时它们在片上直接传递，F_D 只剩约 28 KB。</text>
</svg>
</div>

**第六步：与其他切法对比。**

| 方案 | 来源 | 组数 | 跨组张量 | $F_D$ | $F_\beta$ 查询次数 |
|---|---|---|---|---|---|
| {0}\|{1}\|{2,3,4} | 本文贪心 | 3 | 73.5, 73.5 | ≈334 KB | 2（判无效）+ 4（两层）+ 2（递归判无效）= 8 |
| {0}\|{1}\|{2}\|{3,4} | 随机切分的典型结果 | 4 | 73.5, 73.5, 12.25 | ≈359 KB | 更多（每层 2 次 × 4 层） |
| 整块 | 若 $\beta\ge16.1$ KB | 1 | 无 | ≈28 KB | — |

整块融合只需约 28 KB 的 DRAM 访问，而 12 KB 缓冲下最优可行方案需要 334 KB（11.8×）——多出来的几乎全是扩展层 73.5 KB 激活的两次往返。这说明在小缓冲下，MobileNetV2 的扩展层天然是融合断点，而**选在 (1,2) 而不是 (0,1)** 的差别是 25 KB 与更少的组数。

<div class="f03c-fig" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:10px 12px;margin:14px 0;color:#222;overflow-x:auto;">
<style>
.f03c-fig .f03c-title{font-size:15px;font-weight:bold;color:#222;margin:0 0 4px 0;}
.f03c-fig .f03c-legend{font-size:12px;color:#222;line-height:1.9;margin:0 0 8px 0;}
.f03c-fig .f03c-sw{display:inline-block;width:12px;height:12px;border:1px solid #90a4ae;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;}
.f03c-fig .f03c-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:8px;}
.f03c-fig .f03c-card{border:1px solid #e0e0e0;border-left-width:5px;border-radius:6px;padding:8px;background:#fff;}
.f03c-fig .f03c-card.f03c-bad{border-left-color:#c62828;background:#fff3f3;}
.f03c-fig .f03c-card.f03c-look{border-left-color:#f9a825;background:#fffde7;}
.f03c-fig .f03c-card.f03c-exp{border-left-color:#1565c0;background:#f3f8fd;}
.f03c-fig .f03c-card.f03c-op{border-left-color:#ef6c00;background:#fff8f0;}
.f03c-fig .f03c-card.f03c-res{border-left-color:#2e7d32;background:#f1f8f1;}
.f03c-fig .f03c-step{font-size:13px;font-weight:bold;color:#222;}
.f03c-fig .f03c-desc{font-size:12px;color:#222;line-height:1.65;margin:4px 0;}
.f03c-fig .f03c-strip{display:flex;align-items:center;gap:3px;flex-wrap:wrap;margin:4px 0;}
.f03c-fig .f03c-n{display:inline-block;min-width:24px;text-align:center;font-size:11px;font-weight:bold;border:1px solid #90a4ae;border-radius:3px;padding:2px 5px;color:#222;background:#eceff1;}
.f03c-fig .f03c-n.f03c-ok{background:#c8e6c9;border-color:#2e7d32;}
.f03c-fig .f03c-n.f03c-badn{background:#ef9a9a;border-color:#c62828;}
.f03c-fig .f03c-n.f03c-cur{background:#ffe082;border-color:#f9a825;}
.f03c-fig .f03c-cut{color:#c62828;font-weight:bold;font-size:12px;padding:0 2px;}
.f03c-fig .f03c-chip{display:inline-block;font-size:11px;background:#eceff1;border:1px solid #e0e0e0;border-radius:3px;padding:1px 6px;color:#222;margin:1px 3px 1px 0;}
.f03c-fig .f03c-chip.f03c-hot{background:#ffe082;border-color:#f9a825;font-weight:bold;}
.f03c-fig .f03c-chip.f03c-red{background:#ef9a9a;border-color:#c62828;}
.f03c-fig .f03c-chip.f03c-green{background:#c8e6c9;border-color:#2e7d32;}
.f03c-fig .f03c-note{font-size:12px;color:#222;margin:8px 0 0 0;line-height:1.7;border-top:1px dashed #e0e0e0;padding-top:6px;}
</style>
<p class="f03c-title">图 C（§7.3）：手推过程——无效判定 → 边重要性打分 → 跳连多边切除 → 两层贪心递归 → 最终分组 {0} | {1} | {2,3,4}</p>
<p class="f03c-legend">节点方块：<span class="f03c-sw" style="background:#ef9a9a"></span>无效（F_β &gt; β）<span class="f03c-sw" style="background:#c8e6c9"></span>有效<span class="f03c-sw" style="background:#ffe082"></span>当前候选边 / 被选中的切法<span class="f03c-sw" style="background:#eceff1"></span>未判定；<span class="f03c-cut">✂</span> = 切分边。β = 12 KB = 12288 B，所有数值取自 §6.4 / §7.3 表。</p>
<div class="f03c-cards">
<div class="f03c-card f03c-bad"><div class="f03c-step">① 判定无效</div><div class="f03c-strip"><span class="f03c-n f03c-badn">0</span><span class="f03c-n f03c-badn">1</span><span class="f03c-n f03c-badn">2</span><span class="f03c-n f03c-badn">3</span><span class="f03c-n f03c-badn">4</span></div><div class="f03c-desc">F_β^LBDF({0,…,4}) = <span class="f03c-chip f03c-red">16480 B = 16.09 KB</span> &gt; β = <span class="f03c-chip">12288 B</span> → 整块无效，送入 GNN θ + GET Θ。</div></div>
<div class="f03c-card f03c-look"><div class="f03c-step">② 边重要性打分（GNNE 的透明代理）</div><div class="f03c-desc">imp(i,j) = F_β(φ) − max(F_β(φⁱ), F_β(φʲ))：<br/><span class="f03c-chip">(0,1)：{0} 4672 | {1,2,3,4} 14048 → max 14048</span><span class="f03c-chip f03c-hot">imp 2432 B ✓</span><br/><span class="f03c-chip">(1,2)：{0,1} 14496 | {2,3,4} 5120 → max 14496</span><span class="f03c-chip f03c-hot">imp 1984 B ✓</span><br/><span class="f03c-chip">(2,3)：{0,1,2} 16480 | {3,4} 896 → max 16480</span><span class="f03c-chip f03c-red">imp 0 ✗</span><br/><span class="f03c-chip">(3,4)：{0,1,2,3} 16480 | {4} 448 → max 16480</span><span class="f03c-chip f03c-red">imp 0 ✗</span><br/>阈值 1 KB → 解释边集 <span class="f03c-chip f03c-hot">ε = {(0,1), (1,2)}</span>。权重 3.9 KB 与扩展层行缓冲 8 KB 都集中在块的前半部分，切 (2,3)、(3,4) 完全不降低峰值。</div></div>
<div class="f03c-card f03c-exp"><div class="f03c-step">③ 跳连多边切除（§III-C）</div><div class="f03c-desc">本组：跳连 X→3 的源节点 X 在组外 → 删任一内部边都能把组分离，<b>无需增补</b>。<br/>若把上一块的 ReLU（节点 5，输出 X）并入：<br/><span class="f03c-chip">(5,0) 被 (5,3) 包围 → 必须与 (5,3) 一同删</span><br/><span class="f03c-chip">(5,3) 本身是跳连 → 追加 (5,0)</span><br/>两个候选给出同一个解 <span class="f03c-chip f03c-green">{5} | {0,…,4}</span>，最小化后只剩一个。</div></div>
<div class="f03c-card f03c-op"><div class="f03c-step">④ 第一层贪心：对 ε 中两条边切分并分类</div><div class="f03c-desc">候选 (0,1)：</div><div class="f03c-strip"><span class="f03c-n f03c-ok">0 ✓ 4.56 KB</span><span class="f03c-cut">✂ (0,1)</span><span class="f03c-n f03c-badn">1</span><span class="f03c-n f03c-badn">2</span><span class="f03c-n f03c-badn">3</span><span class="f03c-n f03c-badn">4 ✗ 13.72 KB</span><span class="f03c-chip">Cat.2 · 有效组 1 个节点</span></div><div class="f03c-desc">候选 (1,2)：</div><div class="f03c-strip"><span class="f03c-n f03c-badn">0</span><span class="f03c-n f03c-badn">1 ✗ 14.16 KB</span><span class="f03c-cut">✂ (1,2)</span><span class="f03c-n f03c-ok">2</span><span class="f03c-n f03c-ok">3</span><span class="f03c-n f03c-ok">4 ✓ 5.00 KB</span><span class="f03c-chip f03c-hot">Cat.2 · 有效组 3 个节点 → 选中</span></div><div class="f03c-desc">S1 = ∅，S2 有两个解 → 取<b>有效组节点数最多</b>者 (1,2)：接受 {2,3,4}，对 {0,1} 递归。</div></div>
<div class="f03c-card f03c-res"><div class="f03c-step">⑤ 第二层递归：Split({0,1})</div><div class="f03c-desc">F_β = 14496 B 无效；ε′ = {(0,1)}；切分得：</div><div class="f03c-strip"><span class="f03c-n f03c-ok">0 ✓ 4.56 KB</span><span class="f03c-cut">✂ (0,1)</span><span class="f03c-n f03c-ok">1 ✓ 11.34 KB</span><span class="f03c-chip f03c-green">Cat.1 · S1 只有一个解 → 返回</span></div></div>
<div class="f03c-card f03c-res"><div class="f03c-step">⑥ 最终分组与 DRAM 访问</div><div class="f03c-strip"><span class="f03c-n f03c-ok">0</span><span class="f03c-cut">|</span><span class="f03c-n f03c-ok">1</span><span class="f03c-cut">|</span><span class="f03c-n f03c-ok">2</span><span class="f03c-n f03c-ok">3</span><span class="f03c-n f03c-ok">4</span><span class="f03c-chip f03c-green">3 组 · ≈334 KB · F_β 查询 8 次</span></div><div class="f03c-desc">对照：<span class="f03c-chip">随机切分典型结果 {0} | {1} | {2} | {3,4}：4 组 · ≈359 KB · 查询更多</span><span class="f03c-chip">整块（β ≥ 16.1 KB）：1 组 · ≈28 KB</span></div></div>
</div>
<p class="f03c-note">看图要点：imp 更高的 (0,1) 没有被选——它只留下一个 1 节点的有效组，{1,2,3,4} 仍要再拆；贪心按"有效组节点数最多"选 (1,2)，于是递归只再做一层（⑤）就全部有效。选 (1,2) 而不是 (0,1) 的差别是 25 KB 与更少的组数。</p>
</div>

**被淘汰的方案**：(0,1) 切法虽然 $imp$ 更高，但留下一个仍然无效的 4 节点组，递归后很可能得到 4 个组；若先切 (2,3) 或 (3,4)（$imp=0$），峰值不变，纯属浪费查询。随机切分若首先选中 (0,1)，再在 {1,2,3,4} 中随机选 (2,3)，得 {1,2} ✗|{3,4} ✓，再递归 {1,2} → {1}|{2}，最终 4 个组、359 KB。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：手推的关键量是"切掉一条边后两侧各自的缓冲需求"——它同时决定了分类（Cat.1/2/3）、贪心选择（有效组大小）与解释边的代理重要性（峰值下降量）。</div>

## 8. 深入工程实现

**说明**：论文未开放代码，以下"论文已说明"列来自 §III–IV，"建议实现"列为【推演】。

| 维度 | 论文已说明【原文】 | 建议实现【推演】 |
|---|---|---|
| 数据布局 | ONNX 计算图转为 GNN 数据；节点特征 = 算子类型、输入 / 输出张量形状、权重张量大小、缓冲容量 $\beta$ | 用 ONNX 的 shape 推断填充特征；$\beta$ 归一化后作为节点级常量特征 |
| 循环结构 | 不涉及执行循环；关心图的划分 | — |
| 内存层次 | $F_\beta$ 查询融合组缓冲需求；LBDF 权重全驻留、BRR 权重分块 | 端侧按 L0 行缓冲 / L1 两级分别建模 |
| 数据搬运 | 只有 $\mathcal{V}_\Phi$ 中的边产生 DRAM 事务 | 跨组张量按写 + 读各计一次 |
| 数据复用 | 融合组内复用由执行范式决定（LBDF 行复用、BRR 分支共享） | — |
| 调度 | 递归拆分嵌入 RS / LS / NSGA-II 的"切分"步骤 | 先实现 RS + GET，再接入 LS |
| 并行 | 未讨论 | — |
| 编译实现 | GNN：4 层 k-GNN、隐层 128、ReLU、求和聚合（图嵌入为节点嵌入之和），50 epoch，80/10/10 划分；PG / RG 额外预训练 25 / 10 epoch；NSGA-II 用 OpenBox | 训练数据用随机搜索在 ONNX 图上采样融合组（>10.8k 组 × 5 种 $\beta$ = >54k 样本） |
| 正确性 | GNN 测试集准确率与 F1 均 >95% | 用 $F_\beta$ 真值定期抽检 GNN 预测；记录 GNN 误判导致的错误切分 |

**数据集分布**【原文，Table I】：VGG16 715、SqueezeNet 795、MobileNetV2 1100、MobileNetV3-Small 203、MobileNetV3-Large 251、ResNet-18 715、ResNet-101 3476、EfficientNet-B0 1364、EfficientNet-B3 2247，合计 10866 个融合组样本。Fig. 3：随 $\beta$ 从 128 KB 倍增到 2048 KB，有效比例单调上升但收益递减；BRR 的有效比例在 25%–80%，LBDF 可从 0% 到 100%。

**教学级参考实现（递归拆分骨架，【推演】）**：

```python
def split(group, beta, F_beta, F_D, explain, memo):
    if len(group) == 1: return None                      # 不可融合的单节点
    key = (frozenset(group), beta)
    if key in memo: return memo[key]
    S1, S2, S3 = [], [], []
    for (i, j) in explain(group, beta):                   # GET + 跳连增补
        a, b = partition(group, (i, j))
        va, vb = F_beta(a) <= beta, F_beta(b) <= beta
        if va and vb: S1.append((a, b))
        elif not S1:
            (S2 if (va or vb) else S3).append((a, b) if va or not vb else (b, a))
    if S1:   res = min(S1, key=lambda p: F_D(p[0]) + F_D(p[1]))
    elif S2: v, inv = max(S2, key=lambda p: len(p[0]))   # 已按 (valid, invalid) 排序
             res = (v, split(inv, beta, F_beta, F_D, explain, memo))
    else:    res = min(((split(a, …), split(b, …)) for a, b in S3),
                      key=lambda p: total_fd(p))
    memo[key] = res; return res
```

## 9. 性能模型与收益来源

### 9.1 理想模型

融合组 $n$ 的执行时间近似为

$$
T_n=\max\Bigl(\frac{MAC_n}{P_{\text{eff}}},\ \frac{F_D(n)}{BW_{\text{eff}}}\Bigr),\qquad
D_{\text{total}}=\sum_{n\in\Phi}\max\bigl(T^{\text{cmp}}_n,T^{\text{mem}}_n\bigr)
$$

（组间按顺序执行，不做跨组重叠）。本文方法**不改变** $MAC_n$，只改变 $F_D(n)$ 的总和：在访存受限的组上直接缩短 $T_n$；在计算受限的组上无延迟收益但仍有能耗收益（DRAM 访问能耗）。因此论文只用 DRAM 访问（MB）作为目标，延迟与能耗需要由目标硬件的 $P_{\text{eff}}/BW_{\text{eff}}$ 换算。【推导】

### 9.2 用 §7.3 的例子看收益来源

**【推演】** 设 $P_{\text{eff}}=64$ MAC/cycle、$BW_{\text{eff}}=4$ B/cycle、1 GHz。块内 MAC：节点 0 $=28\cdot28\cdot16\cdot96\approx1.2$ M，节点 1 $\approx28\cdot28\cdot9\cdot96\approx0.68$ M，节点 2 $\approx1.2$ M，合计约 3.1 M → $T_{\text{compute}}\approx48$ k cycle。DRAM：整块 28 KB → 7.2 k cycle（计算受限，$D\approx48$ k）；12 KB 方案 334 KB → 85.5 k cycle（访存受限，$D\approx86$ k）。于是小缓冲让这个块的延迟变为 1.8×，其中 GET 方案（334 KB）相对随机切分（359 KB）再省 7%。能耗按 DRAM 字节计：334/359 = 0.93。收益机制是"减少搬运"，不是"减少计算"。

### 9.3 搜索侧的开销与收益

**【原文，Table V、Fig. 5】** 以 MBv2 / LBDF 为例：LS+GNNE 矫正率 83.1%、168 s；LS+PG 59.1%、72 s；LS+RG 94.0%、99 s；RS 对应 72.1%/106 s、50.7%/32 s、91.4%/42 s。RG 矫正率最高、时间居中；GNNE 最慢（每个图从头解释）；PG 最快但矫正率最低。Fig. 5(b)：GET 加持的 1k 预算可优于基线 4k 预算——相当于把有效预算放大 4× 以上。【推导】编译期的收益来自两点：候选边更少（$F_\beta$ 查询更少）与一次切中有效组的概率更高（递归更浅）。

**查询次数的一般化**【推演】：设无效组有 $m$ 条内部边、解释边集大小为 $k$。本文方法每层对 $k$ 条候选各做 2 次 $F_\beta$ 查询，Cat.1 一步终止、Cat.2 只对一侧递归；随机切分每层只做 2 次查询，但切中有效组的概率约为 $1/m$ 量级，递归深度期望更大。§7.3 中 $m=4$、$k=2$，本文方法共 8 次查询得到 3 组方案；随机切分若依次选中 (0,1)、(2,3)、(1,2)，共 6 次查询却得到 4 组方案——查询数相近，解的质量差异来自切分点的选择，而不是查询数本身。只有在 $m$ 很大（ResNet-101 级别）时，$k\ll m$ 带来的查询节省才会显著。

<div class="f03d-fig" style="background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;margin:14px 0;color:#222;overflow-x:auto;">
<svg class="f03d" viewBox="0 0 680 326" style="width:100%;max-width:680px;font-family:Helvetica,Arial,'PingFang SC','Microsoft YaHei',sans-serif;" xmlns="http://www.w3.org/2000/svg">
<text x="12" y="20" font-size="14" font-weight="bold" fill="#222">图 D（§9.2）：几种分组方式的 DRAM 访问量 F_D（KB）与延迟——小缓冲把扩展层激活变成融合断点</text>
<text x="12" y="46" font-size="12" font-weight="bold" fill="#222">DRAM 访问量 F_D（KB）—— 跨组张量一写一读各计一次</text>
<text x="12" y="66" font-size="12" fill="#222">整块 {0,…,4}（β ≥ 16.1 KB，1 组）</text>
<rect x="150" y="52" width="31" height="20" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="187" y="66" font-size="12" fill="#222">≈28</text>
<text x="12" y="92" font-size="12" fill="#222">本文贪心 {0} | {1} | {2,3,4}（12 KB，3 组）</text>
<rect x="150" y="78" width="372" height="20" fill="#e3f2fd" stroke="#1565c0"/>
<text x="528" y="92" font-size="12" fill="#222">≈334</text>
<text x="12" y="118" font-size="12" fill="#222">随机切分 {0} | {1} | {2} | {3,4}（12 KB，4 组）</text>
<rect x="150" y="104" width="400" height="20" fill="#ef9a9a" stroke="#c62828"/>
<text x="556" y="118" font-size="12" fill="#222">≈359</text>
<text x="12" y="152" font-size="12" font-weight="bold" fill="#222">≈334 KB 的构成（堆叠条）</text>
<rect x="150" y="160" width="164" height="24" fill="#ef9a9a" stroke="#c62828"/><text x="232" y="176" font-size="10" fill="#222" text-anchor="middle">147</text>
<rect x="314" y="160" width="164" height="24" fill="#ffe0b2" stroke="#ef6c00"/><text x="396" y="176" font-size="10" fill="#222" text-anchor="middle">147</text>
<rect x="478" y="160" width="27" height="24" fill="#ffe082" stroke="#f9a825"/>
<rect x="505" y="160" width="4" height="24" fill="#90caf9" stroke="#1565c0"/>
<rect x="509" y="160" width="14" height="24" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="530" y="176" font-size="10" fill="#222">24.5 + 3.8 + 12.25</text>
<text x="12" y="200" font-size="11" fill="#222"><tspan fill="#c62828" font-weight="bold">■</tspan> 147：跨组边 (0,1)，节点 0 输出 73.5 KB × 2　<tspan fill="#ef6c00" font-weight="bold">■</tspan> 147：跨组边 (1,2)，节点 1 输出 73.5 KB × 2</text>
<text x="12" y="216" font-size="11" fill="#222"><tspan fill="#f9a825" font-weight="bold">■</tspan> 24.5：X 被 {0} 与 {2,3,4} 各读一次　<tspan fill="#1565c0" font-weight="bold">■</tspan> 3.8：权重 1536 + 864 + 1536 B　<tspan fill="#2e7d32" font-weight="bold">■</tspan> 12.25：网络输出写回</text>
<text x="12" y="244" font-size="12" font-weight="bold" fill="#222">块延迟（k cycle；P_eff = 64 MAC/cycle，BW_eff = 4 B/cycle，1 GHz，块内约 3.1 M MAC）</text>
<text x="12" y="264" font-size="12" fill="#222">整块（28 KB，计算受限）</text>
<rect x="150" y="250" width="223" height="20" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="379" y="264" font-size="12" fill="#222">≈48</text>
<text x="12" y="290" font-size="12" fill="#222">12 KB 方案（334 KB，访存受限）</text>
<rect x="150" y="276" width="400" height="20" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="556" y="290" font-size="12" fill="#222">≈86</text>
<text x="12" y="312" font-size="12" fill="#222">小缓冲让这个块的延迟变为 1.8×；GET 方案（334 KB）相对随机切分（359 KB）再省 7%；能耗按 DRAM 字节计为 334 / 359 = 0.93。</text>
</svg>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| GNN 模仿 $F_\beta$（§IV-A） | 4 层 k-GNN，隐层 128；>54k 样本；5 种 $\beta$ | — | LBDF 与 BRR 的 GNN 测试准确率与 F1 均 >95% | GNN 可替代黑盒检查器供 GET 使用 | 训练分布限于 9 个 CNN 的随机融合组 |
| 大网络、LBDF、256 KB、预算 5k（Table II，§IV-C） | EfficientNet-B3（300²）、ResNet-152、DeepLabV3+MBv3（513²） | RS / LS / NSGA-II 无 GET | EB3：LS 90.500 → +GNNE 78.007 / +PG 73.569 / +RG 78.433 MB；NSGA-II 77.334 → 61.265 / 61.792 / 61.535；RS 172.802 → 169.928 / 164.086 / 162.774。RN-152：LS 80.733 → 74.461 / 76.421 / 75.245；NSGA-II 77.205 → 68.581 / 67.013 / 66.621；RS 113.661 → 96.021 / 96.413 / 94.453。DLv3+MBv3：LS 116.644 → 113.942–114.440；NSGA-II 114.351 → 113.602–113.840；RS 148.153 → 142.548–147.022 | 三种搜索算法在三种 GET 下均改进（EB3、RN-152 显著） | DLv3+MBv3 改进很小（高分辨率使可融合算子更少）；MBU 多数接近 256 KB |
| 跨融合类型与网络、128 KB、预算 2k（Table III/IV，§IV-D） | MBv2、VGG16、RN-50、RN-18、SqueezeNet；LS 与 RS；BRR 与 LBDF | 无 GET 的 LS / RS | LS：MBv2 BRR 15.101 → 13.401（GNNE）；LBDF 9.803 → 8.823；RN-50 LBDF 25.764 → 24.196（RG）；VGG16 / RN-18 LBDF 持平。RS：MBv2 BRR 16.195 → 12.593；RN-50 LBDF 39.092 → 32.036（RG）；**RN-50 BRR 91.866 → 92.376（RG，略差）** | 方法对融合类型与网络规模均有效；小网络上 LS 已能穷尽 | MBv3 / EfficientNet 不做 BRR（SE 不兼容） |
| 预算曲线（Fig. 5，§IV-E） | SqueezeNet BRR+LS、MBv2 LBDF+LS、VGG LBDF+RS | 无 GET | 每个预算点 GET 版本均优于基线；1k GET 优于 4k 基线（Fig. 5(b)） | 预算效率提升 | 三个网络 |
| 矫正率与时间（Table V） | MBv2 LBDF | — | 见 §9.3 | GNNE / RG 优于 PG；RG 综合最优（作者倾向） | 单一网络 |

**口径分析**：

1. **EfficientNet-B3 的"20%"**：摘要写"over 20% DRAM access reduction on EfficientNet-B3"。核对 Table II：NSGA-II 77.334 → NSGA-II+GNNE 61.265 MB，降幅 $16.069/77.334=20.8\%$；NSGA-II+PG 为 $20.1\%$、+RG 为 $20.4\%$；局部搜索 LS 90.500 → LS+PG 73.569 MB 为 $18.7\%$，LS+GNNE 为 $13.8\%$，LS+RG 为 $13.3\%$；随机搜索最好为 RS+RG $5.8\%$。因此"over 20%"对应 **NSGA-II+GNNE 的 20.8%**，"over 15 MB or 20%"（§IV-C 正文）对 LS 而言是 16.9 MB / 18.7%。引用时应注明搜索算法与 GET 的组合。
2. **MBU**：EB3 上 LS+GNNE / +RG 的 MBU 为 254.240 KB，接近 256 KB 上限，而 LS 基线为 248.674 KB；说明 GET 版本找到了更大、更充分用满缓冲的融合组。
3. **"DRAM 访问从不增加"的范围**：该陈述针对 Table II；Table IV 中 RS+RG 在 RN-50 BRR 上为 92.376 MB，略高于基线 91.866 MB，是全文唯一反例。【推导】
4. **可融合算子口径**：所有 DRAM 数字只统计可融合算子之间；RN-101 等的大卷积被剔除。跨网络比较绝对值没有意义。
5. **基线公平性**：GET 版本与基线使用相同预算与相同 $K=10$；但 GET 版本额外消耗了 GNN / GET 的推理时间（Table V 的搜索时间已包含，GNNE 版本约为 PG 的 2–3 倍），这部分在"预算 = 划分方案数"的口径下不计费。【推导】
6. **无消融**：没有单独报告"解释边集合大小"或"跳连增补规则"各自的贡献；三类候选的分布（Cat.1/2/3 比例）也未报告。
7. **ResNet-152 与 DeepLabV3+MBv3 的降幅**【推导】：RN-152 上 LS 80.733 → GNNE 74.461（−7.8%）/ PG 76.421（−5.3%）/ RG 75.245（−6.8%）；NSGA-II 77.205 → RG 66.621（−13.7%）；RS 113.661 → RG 94.453（−16.9%）。DLv3+MBv3 上 LS 116.644 → RG 113.942 仅 −2.3%。作者的解释（§IV-C）是 513² 的高分辨率让单个算子的缓冲需求更大、256 KB 下可融合的算子更少，搜索空间本身就小，GET 能修复的无效组也少。这说明 GET 的收益与"可融合算子比例 × 搜索空间大小"正相关：网络越复杂、缓冲越紧张（但不至于让大多数算子不可融合），收益越大。

## 11. 局限性与反例

### 11.1 论文自身的边界

- WIP 篇幅：$F_\beta$、$F_D$ 未给公式，训练超参与搜索预算的敏感性未讨论。
- 只考虑单一硬约束（缓冲容量）；作者指出可以替换为更复杂的检查器（§IV-A），但未实验。
- BRR 不覆盖含 SE 模块的现代网络；LBDF 不覆盖权重超限的算子（直接剔除）。
- GNN 需要 >54k 样本与按融合类型分别训练；PG / RG 还需数小时预训练。
- 全部结果来自分析模型，无硬件实测。

### 11.2 值得验证的反例与边界场景

**反例 1：GNN 误判导致的错误解释。** 【推演】GNN 精度 >95% 意味着约 5% 的无效组被误判为有效（或反之）。若无效组被误判为有效，它会被直接接受，生成**不可执行**的划分——这是正确性问题而非性能问题。验证方法：在最终划分上强制再跑一次真值 $F_\beta$，统计被 GNN 漏判的组数；预期与 1 − 精度同阶。

**反例 2：解释边集为空或全在尾部。** 【推演】若 GET 返回的边都在缓冲占比很小的尾部（如 §7.3 的 (2,3)、(3,4)），切分后两侧都无效，进入 Cat.3 双路递归；最坏情况下递归树指数增长。验证方法：对 ResNet-101（3476 个样本来源）统计递归深度分布与 Cat.3 触发比例。

**反例 3：嵌套跳连（SE 模块）。** 【推演】EfficientNet 的 MBConv 含 SE：Conv → GAP → FC1 → FC2 → 缩放，缩放节点的输入来自块首的 Conv 输出与 FC2 输出，形成嵌套跳连。按 §III-C 情况 (a) 需递归追加边，候选解可能多于 Fig. 2(c) 的三个；论文只说"需要递归考虑更多边"，未报告代价。验证方法：对 EB0 的一个 MBConv 块手工枚举 §III-C 的增补过程，统计候选数。

**反例 4：端侧 AIISP 的长链小算子。** 【推演】AIISP 管线多为逐元素 / 小卷积长链、几乎无分支，无效组主要由累计行缓冲触发（而非权重）；解释边会集中在行缓冲膨胀处（大核或 stride 变化处）。验证方法：取一段 10 层 AIISP 子图，用 §6.3 的 LBDF 模型生成标签训练 GNN，观察解释边是否落在核尺寸变化处。

**反例 5：不连通的解释边集。** 【推演】GNNE 与 PG 不保证解释连通（§II-B）。若解释返回两条不相邻的边，例如 Fig. 2(c) 中被跳连包围的情形之外还有一种——两条边分别位于组的两端——同时切除会得到三段，违反弱连通约束，Algorithm 1 的 `Partition` 只处理单边切分。验证方法：对 EB0 的样本统计解释边集的连通分量数，以及按 Algorithm 1 增补后的实际切分数；若出现三段，需要补一条"选择其中两段合并"的规则。

## 12. 面向端侧 AI 编译器的工程迁移

### 12.1 是否适合迁移

【推演】适合，但要分两层看。(1) **思想层**：把"无效融合组"当作可解释、可修复的对象，而不是丢弃——这在端侧编译器里对应"融合 pass 失败后的回退策略"，几乎可以直接落地。(2) **工具层**：GNN + GET 需要训练数据与额外复杂度；对形状已知、网络固定的端侧场景，一个基于解析 $F_\beta$ 的**确定性**责任边打分（如 §7.3 的峰值下降量代理）可能比 GET 更便宜、更可控。建议先用代理验证收益，再决定是否引入 GNN。

### 12.2 迁移表

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 有效性检查 + 硬约束（Eq. 2） | 整网融合时片上 SRAM 不足 | 融合组逐组检查，超限即不可执行 | 端侧 L0/L1 两级，行缓冲 + 权重缓冲分开 | $F_\beta$ 按两级分别建模，取各级峰值 | 各级 SRAM 峰值 |
| GNN 模仿 $F_\beta$（Eq. 3） | 编译期反复调用代价模型 | 用学习模型替代黑盒以获得可解释性 | 端侧 shape 固定，可直接用解析代理 | 先用确定性代理，必要时再训 GNN | 代理与真值的排序一致性 |
| GET 解释边（Eq. 4） | 不知道切哪里 | 责任边 = 切掉后峰值下降最多的边 | — | 实现为"逐边试切 + 峰值差"排序 | 候选边数、查询次数 |
| 跳连多边切除（§III-C） | 多分支 DAG 的融合断点 | 拓扑编号 + 两类情况的增补规则 | 端侧 ResNet/MobileNet 同样有跳连 | 直接实现；对 SE 需递归 | 断点数、递归深度 |
| 贪心树状递归（Algorithm 1） | 融合 pass 失败后的回退 | Cat.1 优先、Cat.2 取最大有效组 | — | 作为融合 pass 的 `repair()` 子程序 | 回退后的 DRAM 字节 |
| 记忆化（§IV-B） | 编译时间 | 以 (组, β) 为键缓存 | — | 编译器 pass 内部缓存 | 编译时间 |

### 12.3 融合与调度专项分析

**多分支 DAG 的融合断点选择。** 【推演】以 ResNet 基本块 $X\to C1\to C2\to \text{Add}\leftarrow X$ 与 MobileNetV2 倒残差块为例：

- **断点候选**：分支内部的边（如 (0,1)、(1,2)）与汇合前的边（(2,Add)）。§7.3 显示在 LBDF 下断在 (1,2)（扩展层之后、投影层之前）比断在 (0,1) 少一个组、少 25 KB DRAM——因为 73.5 KB 的扩展激活只跨组一次而非两次。一般规律：**把断点放在张量最小的边上**，这与 LoopTree 的 Takeaway 1（复用最小张量）同源。
- **跳连源在组内时的多边切除**：若把上一块的输出节点并入，切 (prev, 0) 必须同时切 (prev, Add)，这正是 §III-C 情况 (b)。端侧编译器实现时，可以先对每个节点预计算"被哪些跳连包围"，切分时查表增补。
- **SE 模块**：缩放节点同时依赖块首 Conv 输出（整张 fmap）与 FC2 输出，嵌套跳连使候选边集增长；论文对 BRR 直接排除这类网络，对 LBDF 则靠递归增补。端侧若要融合 SE，建议把 SE 的 GAP→FC1→FC2 作为独立组，只融合"块首 Conv + 缩放"之外的直链部分。

**活跃 Tensor 生命周期。** 【推演】用 BRR 的"存活区间"视角看多分支块：

- 跳连张量 X 从块输入读入起，到 Add 完成止一直存活；若块内有扩展层，X（12.25 KB）与扩展激活（73.5 KB）在执行 DWConv 时与 DWConv 的输出共驻（§6.4 的 160 KB 峰值）。这解释了为什么 BRR 在倒残差块上需要大缓冲，而 LBDF（按行）不需要。
- 分支输出在汇合点前必须同时存活：Inception 式多分支 concat 前，各分支输出之和是 BRR 缓冲的下界。
- 端侧实现应为每个张量维护 (生产者, 最后消费者) 区间与引用计数，在最后消费者完成时才允许覆盖；环形缓冲按区间分配，而不是按层释放。

**Kernel > Stride 与行缓冲。** 【推演】§6.3 的 LBDF 模型用累计 halo 计算行数；对 stride-2 的块，输入行数按 $(b-a)\sigma+R$ 增长，解释边更容易落在大核 / 步长变化处。端侧 NPU 的行缓冲通常固定为若干行，这会直接转化为 $F_\beta$ 的常量项，应作为硬件参数输入搜索。

**延迟最优与 DDR 字节最优。** 【推演】本文只优化 DDR 字节。在端侧，组数增加还带来组间启动 / 同步开销与流水线排空，延迟最优的划分可能比字节最优的划分数目更少（更大的组）；反之在高带宽 NPU 上字节差异对延迟影响小。建议同时记录两个目标，输出 Pareto 前沿，再用硬件的 $P_{\text{eff}}/BW_{\text{eff}}$ 与组启动开销选择。以 §7.3 为例：字节最优是整块（28 KB），在 12 KB 下不可行；可行方案中 3 组（334 KB）优于 4 组（359 KB）。若每次组启动 / 排空的开销为 $c_s$ 周期，而 25 KB 的字节差在 $BW_{\text{eff}}$ 下折合 $25\text{KB}/BW_{\text{eff}}$ 周期，则只有当 $c_s$ 大于该折合值时延迟最优才会偏离字节最优；端侧小 NPU 的组启动通常在百周期量级，远小于 25 KB 的搬运时间，所以两者在多数情况下一致。

**建模思路（迁移建议，非论文结论）**：

- 固定参数：各级 SRAM 容量、行缓冲行数、权重块上限 $\kappa$、组启动开销。
- 决策变量：划分方案 $\Phi$（等价于融合断点集合）。
- 状态：已分组的前缀节点集合、当前活跃张量及其存活区间、各级缓冲占用。
- 约束：弱连通、$F_\beta\le\beta$（分级）、依赖合法。
- 目标 A：延迟（含组启动）；目标 B：DDR 字节。
- **必须保留的历史信息**：活跃张量的最后消费者编号（决定何时释放）、跳连包围关系（决定多边切除）、当前组内权重和（决定 LBDF 有效性）。
- 小规模 DAG 穷举建立 oracle；大图按块（block）切分后对每块独立搜索，块间断点用动态规划衔接（与 Optimus / SET 的层间 DP 思路一致），并说明局部最优边界。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：目标 NPU 上逐层执行 MobileNetV2 一个倒残差块与 ResNet 一个基本块；实现解析 $F_\beta$（LBDF 行缓冲模型 + BRR 存活区间模型） | 原始编译器输出 | 正确性、延迟、DDR 字节、SRAM 峰值 | $F_\beta$ 预测的峰值与实测 SRAM 占用误差 ≤10% |
| E1 | 最小机制：固定搜索为随机搜索，比较"随机切分"与"代理解释边 + 贪心递归"（§7.3）在 β=12/64/128 KB 下的结果 | E0 随机切分 | 最终 DDR 字节、$F_\beta$ 查询次数、组数 | GET 版本 DDR 字节不高于基线且查询次数减少 ≥30% |
| E2 | 多分支子图：ResNet-50 stage、MobileNetV2 全网；引入跳连增补规则；对比 LS 与 LS+GET | E1 最优；无 GET 的 LS | 延迟、DDR 字节、编译时间、递归深度 | 多分支下 GET 版本仍不劣于基线；Cat.3 比例 <20% |
| E3 | 整网：ResNet-50 / MobileNetV2 / AIISP 管线，预算 1k–5k | 原始编译器方案 | 端到端延迟、DDR 总字节、能耗、精度 | 精度一致；延迟或能耗达标（阈值由业务定）；GNN 误判导致的无效组为 0（用真值复核） |

**各实验细节**【推演】：

- **E1 变量**：切分策略 × β。预期：β 越小，无效组越多，GET 版本优势越大；β 大到整网可融合时二者趋同。失败判据：GET 版本查询次数未减少 → 检查解释边集是否过大（阈值过松）。
- **E2 预期**：跳连源在组内时必须多边切除；若实现遗漏，会出现"切了一边仍连通"的非法组。失败判据：出现非弱连通组 → 增补规则有漏洞。
- **E3 采样**：每个预算点 5 个随机种子取中位数；记录 GNN 推理时间（Table V 口径）。

**模块、接口与优先级**【推演】：

| 优先级 | 模块 | 接口 / 数据结构 | 测试用例 |
|---|---|---|---|
| P0（一天内） | 解析 $F_\beta$（LBDF / BRR） | `(graph, group, beta) -> bytes` | §6.4 表格全部行 |
| P0 | 代理解释边 | `(group) -> sorted edges by imp` | §7.3 第二步表格 |
| P1 | 递归拆分 + 记忆化 | §7.2 伪代码 | §7.3 全流程；单节点退化 |
| P1 | 跳连增补 | 拓扑编号 + 包围关系表 | ResNet 基本块、SE 块 |
| P2 | 接入 LS / NSGA-II | 替换"切分"回调 | Table III 口径复现 |
| P2 | GNN 模仿（可选） | k-GNN 节点特征 | 准确率 >95% 后再接入 |

## 14. 论文总结与知识卡片

**一句话思想**：融合组超限时不要丢弃也不要乱切——用一个模仿有效性检查的 GNN 配合图解释找出"责任边"，再按"两边都有效 > 一边有效 > 都无效"的贪心树状递归沿这些边切开，就能在相同搜索预算下得到 DRAM 访问更低的划分。

**核心问题**：整网融合受片上缓冲硬约束；搜索算法大量产生无效融合组；现有处理方式与 DRAM 代价脱钩。

**关键公式**：Eq. 1 互信息解释目标；Eq. 2 带缓冲约束的 DRAM 最小化；Eq. 3 $Validity=\sigma(p(y|\phi,\beta,\theta))$；Eq. 4 $\epsilon=\Theta(\phi,\beta,\theta)$。

**核心算法**：Algorithm 1——解释边 → 三类候选 → Cat.1 取最小 $F_D$ / Cat.2 最大有效组 + 递归 / Cat.3 双路递归。

**收益机制**：减少无效组处理对预算的浪费；一次切中有效组；切分点选在 DRAM 代价最低处。

**局限性**：WIP 篇幅；单约束；BRR 不覆盖 SE；需训练 GNN；全为分析模型结果。

**工程迁移价值**：提供融合 pass 失败时的修复策略骨架与跳连多边切除规则；代理式责任边打分可在不引入 GNN 的情况下先验证收益。

**下一步实验**：E1 验证代理解释边在 12 KB 缓冲的倒残差块上优于随机切分。

**可迁移设计原则**：

1. **无效解是信息，不是垃圾**（§III 开头）。适用：任何带硬约束的图划分搜索；不适用：约束几乎不会被触发的场景（缓冲极大）。
2. **要让黑盒可解释，先把黑盒包装成可解释的模型**（§III-A）。适用：代价模型复杂、随范式变化；不适用：代价模型本身就是解析且可微的情形——可直接用梯度或灵敏度。
3. **切分点选在张量最小、峰值下降最多的边上**（§7.3）。适用：LBDF 类行缓冲执行；不适用：BRR 下应看激活存活区间而非权重。
4. **跳连意味着多边切除**（§III-C）。适用：任何含残差 / SE 的 DAG；不适用：纯链式网络（AIISP 直链）。
5. **记忆化与真值复核缺一不可**（§IV-B、§11.2 反例 1）。适用：学习型代理参与编译决策的所有场景。

## 15. 学习效果测试

**概念选择题**

1. LBDF 与 BRR 各自的缓冲需求由什么主导？为什么 MobileNetV2 的扩展层在 BRR 下可能单独就无效，而在 LBDF 下可以？
2. 为什么作者不直接对 $F_\beta$ 的解析式求解释，而要先训练一个 GNN 来模仿它？
3. Algorithm 1 中一旦出现 Cat.1 解，为什么后续候选不再记录为 Cat.2 / Cat.3？这样做会损失什么？

**公式推导题**

4. 用 §6.3 的 LBDF 模型计算：把节点 0 改为 3×3 卷积（权重 $9\cdot16\cdot96=13824$ B），整块的 $F_\beta$ 变为多少？在哪一步（权重和 / 行缓冲）增长最多？
5. 对 §7.3 的例子，若 $\beta=15$ KB，整块仍无效吗？此时 (1,2) 切法的两侧 {0,1} 与 {2,3,4} 分别属于哪一类？

**算法执行题**

6. 对 §7.3 的例子，若 GET 返回的解释边集只有 {(0,1)}，写出递归过程与最终分组，并计算 $F_D$。
7. 把节点 5（上一块输出，X 的生产者）并入组后，列出 §III-C 两种情况下需要同时删除的边集合，并说明最小化后剩几个候选。

**工程设计题**

8. 在端侧编译器中，如何用解析代理（逐边试切 + 峰值差）替代 GNNExplainer？它的复杂度是多少，何时需要换成 GNN？
9. 为 ResNet-50 的 bottleneck 块（1×1 → 3×3 → 1×1 + 跳连）设计活跃张量的 (生产者, 最后消费者) 区间表，并据此给出 BRR 下的缓冲峰值位置。

**反例分析题**

10. 某 GNN 把一个实际无效的融合组判为有效，搜索算法据此接受了该划分。请分析后果，设计一道编译器末尾的真值复核，并说明复核失败时的回退策略。

## 16. 后续阅读建议

**必要前置**

- Ying 等，*GNNExplainer: Generating Explanations for Graph Neural Networks*（NeurIPS 2019）——Eq. 1 的出处；重点读分数邻接矩阵与互信息目标的优化。
- Luo 等，*PGExplainer: Parameterized Explainer for Graph Neural Network*（NeurIPS 2020）——预训练 MLP 的边选择方式。
- Shan 等，*Reinforcement Learning Enhanced Explainer for Graph Neural Networks*（NeurIPS 2021）——RL 生成连通解释的三阶段方法。
- Morris 等，*Weisfeiler and Leman Go Neural: Higher-Order Graph Neural Networks*（AAAI 2019）——论文使用的 k-GNN。

**直接相关**

- Shi、Houshmand、Mei、Verhelst，*Hardware-Efficient Residual Neural Network Execution in Line-Buffer Depth-First Processing*（IEEE JETCAS 2021）——LBDF 的原始定义与跳连处理。
- Cai、Wang、Zhang，*Optimus: Towards Optimal Layer-Fusion on Deep Learning Processors*（LCTES 2021）——BRR 的出处；与本系列第 01 篇引用的 ACM TECS 2022 版本为同一工作线的不同版本，阅读时注意区分。
- Waeijen 等，*ConvFusion*（IEEE Access 2021）——不规则结构（分支、跳连）的层融合建模。
- Zheng 等，*Efficient Scheduling of Irregular Network Structures on CNN Accelerators*（IEEE TCAD 2020）——不规则结构的调度。
- Li 等，*OpenBox*（KDD 2021）——NSGA-II 的实现来源。

**后续改进与扩展**

- 本系列第 01 篇 *LoopTree*：给定融合集合后的分块 / 保留 / 重计算解析模型；可与本文的"选集合"阶段串联。
- 本系列第 02 篇 *SoMa*：用 SA 搜索融合边界与 DRAM 时序；其第一阶段的"增删 DRAM Cut"算子可用本文的解释边指导，是一个自然的结合点。
- Dao 等，*FlashAttention*（NeurIPS 2022）——论文在相关工作中提到的另一类融合（注意力算子内部），可对照理解"算子内融合"与"算子间融合"的差异。

**推荐阅读顺序**：GNNExplainer → Shi 等（LBDF）→ Optimus（BRR）→ 本篇 → LoopTree → SoMa。先掌握 GET 的目标函数与两类融合的内存行为，本篇的方法才不显得突兀；之后用 LoopTree / SoMa 补上"集合选定后如何切 tile、何时搬运"。

## 17. 参考资料

- 原文：[arXiv:2501.00636v1](https://arxiv.org/abs/2501.00636)
- [2] Cai, Wang, Zhang. Optimus: Towards optimal layer-fusion on deep learning processors. LCTES 2021.
- [4] Shi, Houshmand, Mei, Verhelst. Hardware-efficient residual neural network execution in line-buffer depth-first processing. IEEE JETCAS 2021.
- [12] Ying, Bourgeois, You, Zitnik, Leskovec. GNNExplainer. NeurIPS 2019.
- [13] Luo, Cheng, Xu, Yu, Zong, Chen, Zhang. PGExplainer. NeurIPS 2020.
- [14] Shan, Shen, Zhang, Li, Li. Reinforcement learning enhanced explainer for graph neural networks. NeurIPS 2021.
- [15] Yusoff, Ngadiman, Zain. Overview of NSGA-II for optimizing machining process parameters. Procedia Engineering 2011.
- [19] Waeijen, Sioutas, Peemen, Lindwer, Corporaal. ConvFusion. IEEE Access 2021.
- [22] Morris et al. Weisfeiler and Leman go neural. AAAI 2019.
- [25] Li et al. OpenBox: A generalized black-box optimization service. KDD 2021.

<!-- 事实核对记录
- 阅读版本：arXiv 2501.00636v1（2024-12-31，cs.LG），HTML 全文；短篇（§I–V + 参考文献），无附录、无代码链接。会议信息"DAC 2023 WIP"来自任务资料，arXiv 正文未注明。
- arXiv HTML 在 Eq. 2 约束、Algorithm 1 第 6/9 行、§III-D Category 1 定义处的不等号被截断；本文按 §III-D 正文的"两边有效 / 一边无效 / 两边无效"分类补全。
- 已核对数字：Table I 九组样本数（合计 10866）；>10.8k / >54k 样本；5 种缓冲容量；GNN 结构与 50 epoch、80/10/10、>95%、PG 25 / RG 10 epoch；K=10；Table II 全部 36 个 DRAM 值与 MBU；Table III/IV 全部值；Table V 六行；EB3 20.8% / 18.7% / 13.8% / 20.1% 的换算；输入分辨率 300²/513²/224²。
- 论文内部观察："DRAM access cost never increases"仅对 Table II 成立，Table IV 的 RS+RG（RN-50 BRR 92.376 vs 91.866）为反例；摘要"over 20%"对应 NSGA-II+GNNE。
- 未核对：作者顺序以 arXiv 页面 HTML 为准（渲染有错位，按脚注归属整理）；$F_\beta$、$F_D$ 的真实公式（论文未给，本文 §6.3 为自造模型）。
- 本文自造：§6.4 与 §7.3 的 5 节点例子全部数值（16480 / 4672 / 11616 / 14496 / 14048 / 5120 / 896 B；F_D 334 / 359 / 28 KB；BRR 160 / 148 / 87 KB），已用脚本与手算交叉核对；§9.2 的延迟数字基于假设的 P_eff=64、BW_eff=4。
-->
