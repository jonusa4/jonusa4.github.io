---
title: AI Infra 论文精读（08）：ISSCC'25 28nm CNN-Transformer 芯片——面向语义分割的层融合调度器
date: 2026-12-23 12:30:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, ViT, 算子融合, 端侧, CNN, Fused-Layer]
math: true
mermaid: true
---

> 论文：A 28nm 0.22μJ/Token Memory-Compute-Intensity-Aware CNN-Transformer Accelerator with Hybrid-Attention-Based Layer-Fusion and Cascaded Pruning for Semantic-Segmentation（Pingcheng Dong, Yonghao Tan, Xuejiao Liu, …, Fengbin Tu, Kwang-Ting Cheng / 香港科技大学 HKUST、AI Chip Center for Emerging Smart System (ACCESS)；ISSCC 2025，Session 23 AI-Accelerators，Paper 23.2，pp. 408–409）· [arXiv:2512.17555](https://arxiv.org/abs/2512.17555) · 代码：论文未给出 · 本文约 0.9 万字，阅读约 30 分钟。覆盖范围：ISSCC 3 页短文的全部**文字**（正文、图注、23 条参考文献），用 pypdf 从 PDF 提取；Fig. 23.2.1–23.2.7 为位图，其中的对比表（Fig. 23.2.6）与规格表（Fig. 23.2.7）**未能读取**，本文引用的全部数字均来自正文或 arXiv 摘要。
> 标注约定：【原文】= 论文明确写出的内容（附图号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | A 28nm 0.22μJ/Token Memory-Compute-Intensity-Aware CNN-Transformer Accelerator with Hybrid-Attention-Based Layer-Fusion and Cascaded Pruning for Semantic-Segmentation |
| 作者与机构 | Pingcheng Dong*、Yonghao Tan*（共同一作）、Xuejiao Liu、Peng Luo、Yu Liu、Luhong Liang、Yitong Zhou、Di Pang、Man-To Yung、Dong Zhang、Xijie Huang、Shih-Yang Liu、Yongkun Wu、Fengshi Tian、Chi-Ying Tsui、Fengbin Tu、Kwang-Ting Cheng；香港科技大学与 AI Chip Center for Emerging Smart System（ACCESS），中国香港【原文】 |
| 发表时间、会议或期刊 | ISSCC 2025（2025 年 2 月 19 日），Paper 23.2；DOI 10.1109/ISSCC49661.2025.10904499；arXiv v1 2025-12-19，v2 2026-01-01 |
| 原文与官方代码链接 | arXiv:2512.17555；论文未给出代码 |
| 研究领域 | 面向语义分割的 CNN-Transformer 混合模型（ConvFormer）加速器芯片 |
| 研究对象及硬件平台 | SegFormer-B0、PVTv1-Ti、PVTv2-B0，Cityscapes 数据集【原文】；28nm 流片芯片，200–625 MHz，0.65–1.0 V，INT8【原文、arXiv 摘要】 |
| 阅读难度与前置知识 | 中等偏高（短文信息密度大）。需要：softmax 注意力与线性注意力的代数形式、token 分块（Q tile）与 K/V 复用、层融合中的 halo/重叠问题、结构化剪枝与掩码、零跳过 |
| 复现条件 | 无公开代码与 RTL；需要自行实现 HAPU/LFS/CFMP 的调度模型；模型与数据集公开（SegFormer、PVT、Cityscapes） |

**一句话总结**：【原文】这是一颗面向语义分割 ConvFormer 的 28nm 芯片，核心观察是网络的 Backbone 受**访存**限制、分割头（Seg. Head）受**计算**限制，于是分别用"混合注意力处理单元（HAPU）+ 层融合调度器（LFS）"把片外访存（EMA）压下来、用"级联特征图剪枝器（CFMP）"把分割头的计算压下来，最终在 SegFormer-B0 上做到 0.22 μJ/token。

**问题、发现、方案、效果与限制**：【原文】语义分割要求 token 长度（TL）超过 16K，带来巨大的计算与访存开销；现有稀疏加速器多面向 1–4K TL 的纯 CNN 或纯 Transformer。作者发现三个具体障碍：(1) 常规稀疏注意力在 TL > 16K 时，即使 90% 稀疏也无法把注意力特征图缓冲在片上；(2) 层融合（LF）虽能减少特征图 EMA，但无法同时把 K、V 与卷积权重放在片上，且不同的融合注意力-卷积层会覆盖不同的 vanilla attention（VA）tile，造成冗余的 KV 与权重 EMA；(3) 分割头的特征图稀疏度极低，传统零跳过无效。对应三项方案：HAPU 让多数 Q tile 走线性注意力（LA），把中间特征图存储从 $O(N^2)$ 降到 $O(C^2)$，只有少数 Q tile 走 VA 保精度，节省 60.2–78.6% EMA；LFS 先用片上 KV 算完所有 VA tile，再用卷积权重替换 KV，并把卷积依次融合到每个 VA 输出 tile 与 LA 输入 tile，整体 EMA 降 86.8–96.2%；CFMP 把分割头的卷积拆成两个级联子卷积，中间扩张的特征图用预训练掩码剪枝，减少 91.10% 计算。实测峰值能效 52.90 TOPS/W（0.65 V、200 MHz），相对基线 4.66–7.71× 加速、4.39–7.10× 省能，系统级能耗相对此前工作降低 3.86–10.91×。限制：对比数据包含大量假设（见第 10 节）；非重叠层融合带来 <0.5% 精度损失；芯片架构细节只在图中。

**全文阅读地图**：背景（语义分割 → ConvFormer → 16K+ TL 的三大挑战）→ 三项特性（HAPU / LFS / CFMP）→ 整体架构（Fig. 23.2.2）→ 逐模块机制（Fig. 23.2.3–23.2.5）→ 测量结果（Fig. 23.2.6–23.2.7）。

## 3. 背景知识与技术演进

### 3.1 五个问题

**1）最原始的方案？** 【原文】通用处理器或纯稠密加速器直接执行 ConvFormer：注意力的 $QK^{\top}$ 产生 $N\times N$ 的分数矩阵，分割任务 $N>16\text{K}$ 时该矩阵无法放入片上，只能写回片外。

**2）传统方案的流程与复杂度？** 【推导】标准注意力对每个头计算 $S=QK^{\top}/\sqrt d$（$N\times N$）、softmax（沿 $N$ 归约）、$O=\text{softmax}(S)V$（$N\times C$）。计算量 $2N^2C$，中间存储 $N^2$；若 $S$ 落片外，则为 $2N^2$ 字节的额外 EMA（8 bit）。

**3）规模扩大后的瓶颈？** 【原文】TL > 16K 时，"即使 90% 稀疏，常规稀疏注意力也无法把注意力特征图缓冲在片上"，导致大量 EMA。此外 Backbone 的卷积与注意力交错，分别执行会产生大量特征图往返。

**4）此前改进及其遗留问题？** 【原文】(a) 稀疏计算与剪枝 [5–12] 能减少计算与权重存储，但面向 1–4K TL 的较简单任务；(b) 层融合 [13–18]（Alwani 等的 Fused-Layer、Hiddenite 的 slice-based LF 等）能减少特征图 EMA，但在注意力-卷积混合块里"无法同时缓冲 K、V 与卷积权重"，且不同融合层覆盖不同 VA tile，带来冗余 KV 与权重 EMA；(c) 零跳过 [11,12] 依赖特征图稀疏度，而分割头几乎没有稀疏度。

**5）本文的位置？** 【推导】本文处在"按资源瓶颈类型分区优化"的位置：把网络拆成访存密集的 Backbone 与计算密集的分割头，分别用"数据复用调度"与"注入冗余再剪枝"两种思路，并把调度逻辑做成硬件单元（LFS）而非编译器 pass。

### 3.2 关键前置概念

**概念一：vanilla attention（VA）与 Q tile。** 【推导】VA 即标准 softmax 注意力。把 Q 沿 token 维切成 $T_q$ 行的 tile，每个 tile 与全部 K、V 计算，得到 $T_q\times N$ 的分数 tile；只要 $T_q\cdot N$ 放得进片上缓冲，$S$ 就不必落片外。K、V 被所有 Q tile 复用，若能驻留片上则只需读一次。

**概念二：线性注意力（LA）与 $K^{\top}V$ 优先。** 【原文】【推导】LA 用核函数 $\phi(\cdot)$ 替代 softmax 的指数：$O=\phi(Q)\bigl(K^{\top}\phi(V)\bigr)$ 类形式（论文用 $K^{\top}V$ 表示该中间量）。先算 $K^{\top}V$（$C\times C$）再左乘 $Q$，中间特征图从 $N\times N$ 变为 $C\times C$。论文指出 LA 用"可分离核函数（如 identity、ReLU）替代 VA 的指数函数"。

**概念三：混合注意力（hybrid attention）。** 【原文 Fig. 23.2.3】多数 Q tile 走 LA，少数 Q tile 走 VA 以保证全局感受野与精度；"混合模式在训练中学习并呈逐层分布"。

**概念四：层融合（LF）与边界 tile。** 【原文 Fig. 23.2.4】把注意力后紧跟的卷积（FC，fused convolution）与注意力融合，使注意力输出 tile 不落片外就直接卷积。难点：卷积核跨 tile，VA 区域与 LA 区域交界处的卷积需要"尚未算出"的 LA 输出 tile。

**概念五：级联剪枝。** 【原文 Fig. 23.2.5】把卷积权重 $W$ 分解为级联的 $W_0$、$W_1$，中间特征图 $Z$ 被人为放大（"注入冗余"），再用预训练的分块掩码剪掉大部分 $Z$，使"输入、输出稠密，只有 $Z$ 稀疏"。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 稠密注意力逐层执行【原文】 | $QK^{\top}$→softmax→$\cdot V$ 各自独立 | 简单 | $S$ 为 $N^2$，16K+ TL 必落片外 | LA 优先 + 少量 VA tile，中间量 $C^2$ |
| 稀疏注意力加速器 [5–9]【原文】 | 利用注意力稀疏跳过计算 | 高 TL 下有效 | 16K TL 下 90% 稀疏仍放不下 | 用 LA 从结构上消除 $N^2$ |
| 传统层融合 [13–18]【原文】 | 相邻层按 tile 融合，减少特征图 EMA | 减少 EMA | KV 与权重争片上容量；VA tile 冗余；边界 tile 需重叠计算 | LFS：KV 用完即被权重替换；非重叠 LF |
| 零跳过 [11,12]【原文】 | 跳过零值计算 | 对稀疏 CNN 有效 | 分割头几乎无稀疏 | CFMP 注入冗余后剪枝 |
| 面向 1–4K TL 的 Transformer 芯片 [5–8,10]【原文】 | 稀疏 + CIM 等 | 峰值能效高 | 未针对 16K+ TL 分割 | 实测 0.22 μJ/token，系统级 3.86–10.91× |

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：本文的"memory-compute-intensity-aware"不是说某个算子的算术强度，而是说<b>网络的不同部分受不同资源限制</b>——Backbone 访存密集，用复用调度解决；分割头计算密集，用剪枝解决。读懂全文的关键是抓住这两条主线。</div>

## 4. 问题定义与瓶颈分析

### 4.1 形式化定义

【推导】根据【原文】整理：

- **输入**：ConvFormer 网络划分成 Backbone（多级混合注意力块 + 卷积）与 Seg. Head（多头卷积/上采样）；输入分辨率与 TL 固定（分割任务通常为静态 shape，Cityscapes）；每个注意力层的"VA/LA 模式图"由训练决定；分割头卷积的剪枝掩码预训练。
- **输出**：芯片上每个 tile 的调度顺序（RMPI → ACU 分组 → VACF → LACF）、缓冲区内容的生命周期（KV → 权重替换）、非重叠 FC 的拆分与边界补零、分割头的稀疏索引流。
- **优化目标**：系统级能耗（μJ/token）与速度；评价指标还有峰值 TOPS/W。
- **硬约束**：GB 总容量 3 MB（2 MB LMB + 1 MB RMB）【原文 Fig. 23.2.2】；2 个 HAPU；64 KB ISA 缓冲；INT8。
- **评价口径**：EMA 字节数（估算）、能耗（估算 + 实测）、精度（Cityscapes）。

### 4.2 根因与表象

**瓶颈一（Backbone，访存）：** 【原文】TL > 16K 时注意力特征图无法片上缓冲。【推导】根因是 VA 的中间量尺寸为 $T_q\times N$（按 tile）或 $N\times N$（按层），随 TL 平方增长；而 K、V 本身只有 $NC$，随 TL 线性增长。只要避开 $N^2$，EMA 就能回到线性。

**瓶颈二（Backbone，融合）：** 【原文】LF 时无法同时缓冲 K、V 和卷积权重；不同融合层覆盖不同 VA tile 导致冗余 KV 与权重 EMA。【推导】根因是三类数据（KV、权重、$K^{\top}V$）的**生命周期重叠**：VA tile 需要 KV，卷积需要权重，LA tile 需要 $K^{\top}V$；若不安排顺序，三者必须同时在片上，或者反复从片外读取。

**瓶颈三（Seg. Head，计算）：** 【原文】分割头特征图稀疏度极低，零跳过无效。【推导】根因是分割头的特征图本来就是稠密的低层语义细节，没有可跳过的零。

### 4.3 定量例子：16K TL 下注意力特征图有多大

【推演】取 TL $N=16\text{K}=16384$、头维 $C=32$、INT8。按层计算的 $S$ 为 $N^2=2.68\times10^8$ 字节 ≈ 268 MB，是 3 MB GB 的 90 倍；即使 90% 稀疏，剩余 10% 也有 27 MB，仍放不下——这就是【原文】"即使 90% 稀疏也无法片上缓冲"的量级解释。而 $K^{\top}V$ 只有 $C^2=1024$ 字节。

## 5. 核心洞察与创新点

### 5.1 创新一：HAPU——线性注意力优先的混合注意力

- **观察**：【原文】VA 的特征图存储为 $O(N^2)$，LA 为 $O(C^2)$，而 $C\ll N$；但纯 LA 会损失精度。
- **为何可利用**：【推导】把计算从"$QK^{\top}$ 优先"改为"$K^{\top}V$ 优先"后，中间量只与 $C$ 有关；同时保留少数 VA tile 就能维持全局感受野。
- **改变哪一步**：【原文 Fig. 23.2.3】RMPI（右矩阵优先初始化器）先算 $K^{\top}$、$V$、$K^{\top}V$，再通过 LR2 路由把 $K^{\top}$ 从 LMB 搬到 RMB（因为 $K^{\top}$ 在 VA 里是右矩阵、在 LA 里是左矩阵，存储位置冲突，否则要经 DDR 中转）；ATM（注意力 tile 管理器）推测 VA tile 是否会让 LMB 溢出，若溢出则把每个 Q tile 再切成小段顺序处理并合并。
- **收益来源**：减少 EMA（而非计算）。【原文】对一个 64K TL、32 通道维的注意力层，相对逐层架构 EMA 减少 22.05×、能耗减少 8.93×；Backbone 整体节省 60.2–78.6% EMA。
- **代价**：【推导】LA 需要训练时的混合模式；ATM 的切分带来额外控制；VA 比例高的层仍需大缓冲。
- **去掉会怎样**：回到 $N^2$ 的中间量，16K+ TL 必落片外。

### 5.2 创新二：LFS——KV-权重复用的层融合调度器

- **观察**：【原文】LF 的障碍是 KV、权重、$K^{\top}V$ 三者的容量冲突与冗余 EMA。
- **为何可利用**：【推导】VA tile 需要 KV，LA tile 只需要 $K^{\top}V$；卷积需要权重。只要**先把所有 VA tile 算完**，KV 就再也不被需要，可以原地被卷积权重替换；而 $K^{\top}V$ 很小，可以一直留在片上供 LA tile 使用。
- **改变哪一步**：【原文 Fig. 23.2.4】ACU 把 tile 重排为"VA 融合组"和"LA 融合组"（同一 FC 的 tile 排在一起）；VACF 为每个 VA tile 解码 LMB ID 生成 Q，复用 RMPI 准备好的 KV 并行算 VA，随后取回片外 FC 权重替换 KV，逐个把 VA 输出 tile 与对应的 FC 融合；LACF 对每个 LA 输入 tile 复用已在片上的 $K^{\top}V$ 与 FC 权重完成融合。
- **边界 tile 问题**：【原文】VA 区域边缘的卷积需要尚未就绪的 LA 输出 tile；Hiddenite [16] 的 slice-based LF 用"覆盖（overriding）"处理，但每个 VA tile 要额外存储与计算。本文提出**非重叠 LF**：把 FC 拆成若干互不重叠的 FC，由后续注意力层的长程依赖"恢复"被打破的感受野，并对不可用的边界 tile 补零；结果 GB 用量减半、运算减少 20%、精度下降 <0.5%。
- **收益**：【原文】对一个 64K TL、VA 比例 50% 的 ConvFormer 子块，EMA 减少 3.91×、能耗减少 1.45×；整体 EMA（含 HAPU）降 86.8–96.2%。
- **代价**：<0.5% 精度损失；调度器硬件。

### 5.3 创新三：CFMP——级联特征图剪枝器

- **观察**：【原文】分割头特征图几乎不稀疏，零跳过无效。
- **为何可利用**：【推导】如果一个卷积的中间结果可以人为"撑大"，那就可以在撑大的维度上人为制造稀疏，并把稀疏放在**中间**而不是输入输出，这样对外接口仍然稠密。
- **改变哪一步**：【原文 Fig. 23.2.5】把 $W$ 分解为 $W_0$、$W_1$，中间 $Z$ 被放大并用预训练分块掩码剪枝；FMS（特征图稀疏化器）解码掩码、分块流水、展平后提取非零位置得到 TC（分块列）偏移，支持提前停止；HAPU 只取未剪的 TC 并以稠密格式存 $Z$；DRU（密度恢复单元）把 TC 偏移转成 TR（分块行）形式，通过行级累加恢复输出密度。论文还指出 CFMP 可推广到稀疏 VA（把输入、$W_0$、$W_1$、输出分别换成 $Q$、$K^{\top}$、$V$、输出）。
- **收益**：【原文】分割头计算减少 91.10%；相对零跳过，分割头稀疏度提升 6×，同时剪枝 VA 与卷积时能耗减少 2.03×。
- **代价**：【推导】分解本身增加了计算（中间维放大），必须靠高剪枝率抵消；掩码需预训练。

### 5.4 新旧对照与数据流

| 维度 | 传统 | 本文 |
|---|---|---|
| 注意力中间量 | $QK^{\top}$：$O(N^2)$ | 多数 tile 走 LA：$K^{\top}V$ 为 $O(C^2)$ |
| KV 生命周期 | 整个注意力层 | 所有 VA tile 完成后被 FC 权重替换 |
| 层融合边界 | 重叠/覆盖计算 | 非重叠 FC + 边界补零 |
| 分割头稀疏 | 依赖天然稀疏 | 注入冗余后按掩码剪枝 |

LFS 的调度数据流（【推导】按 Fig. 23.2.4 图注与正文整理）：

```text
RMPI:  读 K, V ─► 算 Kᵀ, V, KᵀV ─► Kᵀ 经 LR2 从 LMB 路由到 RMB（片内，0 EMA）
ACU:   Q tiles ─► 重排为 {VA 融合组, LA 融合组}（同一 FC 的 tile 相邻）
VACF:  对每个 VA tile: 读 Q tile ─► 复用片上 KV 算 VA ─► 输出 tile 直接做 FC ─► 写出
       所有 VA tile 完成 ─► 从片外读 FC 权重 ─► 替换 GB 中的 KV
LACF:  对每个 LA tile: 读 Q tile ─► 用片上 KᵀV 算 LA ─► 复用片上 FC 权重做 FC ─► 写出
边界:  非重叠 FC；不可用的边界 tile 补零
```

**图 A（§5）：CNN-Transformer 芯片整体数据流——RMPI 先备好 Kᵀ、KᵀV，ACU/ATM 把 tile 分成 VA 组与 LA 组，VACF/LACF 让 HAPU 的每个输出 tile 就地与 FC 融合；KV 用完即被 FC 权重原地覆盖**（【推导】按 Fig. 23.2.2–23.2.4 与正文整理）
图例：橙黄圆柱 = 片外 DDR3；蓝色 = 片上全局缓冲 GB（LMB / RMB）；橙色 = LFS 调度器单元；绿色 = 计算与写出。边上是搬运的内容，"0 EMA" 表示不产生片外访存。

```mermaid
graph TD
    DDR[("片外 DDR3<br/>所有 EMA 的来源与去向")]
    subgraph GB["片上全局缓冲 GB（3 MB）"]
        LMB["LMB 2 MB（左矩阵）<br/>Q tile、VA 分数 tile 都在片上<br/>Kᵀ 先写入此处"]
        RMB["RMB 1 MB（右矩阵）<br/>K、V：VA tile 全部算完后被 FC 权重原地覆盖<br/>KᵀV：常驻到注意力层结束"]
    end
    subgraph LFS["LFS 层融合调度器"]
        RMPI["RMPI 右矩阵优先初始化器<br/>读 K、V，算 Kᵀ 与 KᵀV"]
        ACU["ACU<br/>tile 重排：VA 融合组 / LA 融合组<br/>同一 FC 的 tile 排在一起"]
        ATM["ATM 注意力 tile 管理器<br/>推测 LMB 是否溢出，溢出则再切 Q tile"]
        VACF["VACF<br/>VA tile：复用片上 KV 算 VA，再与 FC 融合"]
        LACF["LACF<br/>LA tile：复用片上 KᵀV 与 FC 权重完成融合"]
    end
    HAPU["2× HAPU 混合注意力单元<br/>VA：Q·Kᵀ → softmax → ·V<br/>LA：φ(Q)·KᵀV"]
    OUT["非重叠 FC（边界 tile 补零）<br/>逐 tile 写出"]
    DDR -->|"读 K、V（EMA 2NC 字节）"| RMPI
    RMPI -->|"K、V 写入 RMB"| RMB
    RMPI -->|"Kᵀ 先写 LMB"| LMB
    LMB -->|"Kᵀ 经 LR2 片内路由（0 EMA）"| RMB
    RMPI -->|"KᵀV 写入 RMB 常驻"| RMB
    RMPI -->|"初始化完成"| ACU
    ACU -->|"VA 组 / LA 组"| ATM
    ATM -->|"VA tile"| VACF
    ATM -->|"LA tile"| LACF
    RMB -->|"片上 KV（VA 用）/ KᵀV（LA 用）"| VACF
    RMB -->|"片上 KᵀV"| LACF
    VACF -->|"Q tile"| HAPU
    LACF -->|"Q tile"| HAPU
    HAPU -->|"注意力输出 tile"| VACF
    HAPU -->|"注意力输出 tile"| LACF
    DDR -->|"所有 VA tile 完成后：读 FC 权重"| VACF
    VACF -->|"FC 权重原地覆盖 RMB 中的 KV"| RMB
    VACF --> OUT
    LACF --> OUT
    OUT -->|"写出（EMA）"| DDR
    classDef ddr fill:#ffe0b2,stroke:#e65100,color:#000;
    classDef gb fill:#e3f2fd,stroke:#1565c0,color:#000;
    classDef lfs fill:#fff3e0,stroke:#ef6c00,color:#000;
    classDef comp fill:#c8e6c9,stroke:#2e7d32,color:#000;
    class DDR ddr;
    class LMB,RMB gb;
    class RMPI,ACU,ATM,VACF,LACF lfs;
    class HAPU,OUT comp;
```

要点：整张图里只有三处碰 DDR——读 K、V，VA 算完后读一次 FC 权重，以及最终的 tile 写出；VA 分数 tile、Kᵀ 的搬运和 KV→权重的替换全部发生在片上。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 是否决策变量 |
|---|---|---|---|
| $N$ | token 长度 TL | token（16K–64K） | 否 |
| $C$ | 每头通道维 | 通道（论文例子 32） | 否 |
| $B$ | 每元素字节数 | 字节（INT8 取 1） | 否 |
| $r$ | VA tile 比例 | 无量纲（例子 50%） | 训练决定 |
| $T_q$ | Q tile 的 token 数 | token | 是（ATM 可再切分） |
| $S$ | VA 分数矩阵 | $N\times N$ | — |
| $K^{\top}V$ | LA 中间量 | $C\times C$ | — |
| $Q_{ema}$ | 片外访存字节数 | 字节 | 否 |
| $W_0,W_1$ | 级联子卷积权重 | $C_{in}\times C_z$，$C_z\times C_{out}$ | 否（训练） |
| $s$ | $Z$ 的剪枝比例 | 无量纲 | 训练掩码 |

本文不涉及动态规划或优化问题求解，指南中关于最优性证明的要求在此不适用；分块尺寸 $T_q$ 的选取在论文中以 ATM 的溢出推测方式给出，未提供优化模型。

### 6.2 公式一：注意力中间量的存储复杂度 $O(N^2)$ vs $O(C^2)$

**问题**：量化 HAPU 为何能把注意力特征图放回片上。【原文】"把计算从 $QK^{\top}$ 优先重排为 $K^{\top}V$ 优先，Fmap 存储从 $O(N^2)$ 降到 $O(C^2)$"。

**推导**【推导】：VA：$S=\text{softmax}(QK^{\top}/\sqrt d)$，$S\in\mathbb{R}^{N\times N}$，元素数 $N^2$。LA（以 $\phi$ 为核、省略归一化）：$O=\phi(Q)\cdot(K^{\top}\phi(V))$，中间量 $K^{\top}\phi(V)\in\mathbb{R}^{C\times C}$，元素数 $C^2$。两者之比 $N^2/C^2=(N/C)^2$。

**手算**【推演】：按论文的例子 $N=64\text{K}=65536$，$C=32$：$N^2=4{,}294{,}967{,}296$ 个元素，INT8 约 4.29 GB；$C^2=1024$ 个元素，1 kB；比值 $(65536/32)^2=2048^2=4{,}194{,}304$。换言之，中间量缩小了约 420 万倍，从"远超任何片上 SRAM"变成"1 kB"。

**条件与边界**：LA 的中间量与 $N$ 无关，但 LA tile 的输出仍需 $\phi(Q)$（$T_q\times C$）；若使用带归一化的 LA，还需 $K^{\top}\phi(V)$ 之外的和向量；精度由 VA tile 补偿。

### 6.3 公式二：注意力的访存量与"内存-计算强度"

**问题**：给出 Backbone 为何"访存密集"的定量依据，并核对论文 22.05× 的量级。

**逐层 VA（中间量落片外）**【推导】：读 $Q,K,V$ 各 $NC$，写、读 $S$ 各 $N^2$，写 $O$ $NC$：
$$Q_{ema}^{VA}=B\bigl(2N^2+4NC\bigr),\qquad \text{MACs}^{VA}=2N^2C.$$
**LA（中间量在片上）**：$Q_{ema}^{LA}=B\cdot4NC$，$\text{MACs}^{LA}=2NC^2$。

**手算（$N=65536$，$C=32$，$B=1$）**：
- $NC=2{,}097{,}152$；$4NC=8{,}388{,}608$ 字节 ≈ 8.39 MB；$2N^2=8{,}589{,}934{,}592$ 字节 ≈ 8.59 GB。
- $Q_{ema}^{VA}\approx8.598$ GB；$Q_{ema}^{LA}=8.39$ MB；比值 $\approx1024$（$=N/(2C)$）。
- 计算：$\text{MACs}^{VA}=2\cdot N^2\cdot C=2.75\times10^{11}$；$\text{MACs}^{LA}=2NC^2=1.34\times10^{8}$；比值 $=N/C=2048$。
- 内存-计算强度（每字节 EMA 对应的 MAC）：VA $=2N^2C/(2N^2+4NC)\approx C=32$ MAC/byte；LA $=2NC^2/(4NC)=C/2=16$ MAC/byte。注意 LA 的强度更低，但**绝对**访存量少了 1024×，计算少了 2048×——这正是"Backbone 访存密集"的含义：减少 EMA 比减少计算更关键。

**与论文数字的核对**【推演】：论文说 HAPU 相对逐层架构 EMA 减少 22.05×（64K TL、32 维）。若逐层架构的 EMA 为上面的 8.59 GB 量级，22.05× 对应约 390 MB，远高于纯 LA 下界 8.39 MB。差异只能来自：VA tile 仍占一部分并产生 K/V 重读或分数 tile 的部分片外溢出、以及多头的累加；具体分解在 Fig. 23.2.3 中，本文无法读取，故**不对其做进一步断言**。

### 6.4 公式三：级联剪枝的计算量

**问题**：CFMP 把一个卷积拆成两个，为什么反而省计算？

**推导**【推导】：原卷积每 token 计算 $C_{in}C_{out}$。分解后中间维 $C_z=\alpha C$（设 $C_{in}=C_{out}=C$）：稠密分解的计算为 $C\cdot C_z+C_z\cdot C=2\alpha C^2$，是原来的 $2\alpha$ 倍。若 $Z$ 被剪掉比例 $s$，且 $W_0$ 只算未剪的 TC、$W_1$ 只乘未剪的 TR：
$$\text{MACs}_{\text{CFMP}}=2(1-s)\,\alpha\,C^2,\qquad \frac{\text{MACs}_{\text{CFMP}}}{\text{MACs}_{\text{orig}}}=2(1-s)\alpha.$$
要优于原卷积需 $2(1-s)\alpha<1$。论文报告分割头计算减少 91.10%【原文】，即 $2(1-s)\alpha\approx0.089$。

**手算**【推演】：取 $C=32$、$\alpha=2$（$C_z=64$）、16 个 TC 中保留 1 个（$s=15/16$）：原卷积每 token $1024$ MAC；稠密分解 $2\cdot2\cdot1024=4096$ MAC；剪枝后 $4096/16=256$ MAC，比原卷积少 75%，比稠密分解少 16×。$Z$ 的存储从 $N\cdot64$ 字节降到 $N\cdot4$ 字节（$N=64\text{K}$ 时 4 MB → 256 kB，可放片上）。若要达到论文的 91.10%，在 $\alpha=2$ 下需 $1-s\approx2.2\%$，在 $\alpha=4$ 下需 $1-s\approx1.1\%$；论文称相对零跳过"稀疏度提升 6×"，与"分割头天然稀疏度极低、需人为制造 >97% 稀疏"的图像一致【假设：$\alpha$ 的具体取值论文未给出】。

### 6.5 公式四：非重叠层融合的运算节省

**问题**：非重叠 LF 为什么能减少 20% 运算？

**推导**【推演】：设 FC 为 $3\times3$ 卷积，Q tile 的大小为 $T\times T$。若每个 tile 独立融合并把跨 tile 的 tap 视为零（补零），一个 tile 内总 tap 数 $9T^2$，其中落在 tile 内部的为 $9(T-2)^2+24(T-2)+16=9T^2-12T+4$，被丢弃的比例为
$$\frac{12T-4}{9T^2}.$$
$T=6$ 时为 $68/324=21.0\%$，$T=7$ 时为 $80/441=18.1\%$，与论文"运算减少 20%"吻合，说明论文的 tile 尺寸大约在 6–7 量级【假设：论文未给出 $T$，此为反推】。该式仅刻画"每个 tile 边界都补零"的解释；若只在 VA/LA 交界补零，节省会更少，论文的 20% 支持前者。

## 7. 算法执行流程

### 7.1 整体流程与伪代码

【推导】按【原文 Fig. 23.2.2–23.2.4】整理一个 Backbone 子块（混合注意力 + FC）的执行：

```text
输入：Q, K, V（N×C，多头时逐头），每 tile 的模式 m[t] ∈ {VA, LA}，FC 权重
RMPI:  从片外读 K, V；算 Kᵀ、KᵀV；Kᵀ 经 LR2 从 LMB 路由到 RMB；KᵀV 留在片上
ACU:   按模式把 tile 分成 VA 组与 LA 组，同组内按所属 FC 重排
ATM:   对每个 VA tile，估计 Tq·N 的分数 tile 是否超出 LMB；超出则把 Q tile 切成小段
VACF:  for t in VA 组（2 个 HAPU 并行）:
           读 Q[t] → S = Q[t]·Kᵀ（片上）→ softmax → O[t] = S·V
           非重叠 FC(O[t]，边界补零) → 写出
       从片外读 FC 权重 → 覆盖 GB 中的 KV
LACF:  for t in LA 组:
           读 Q[t] → O[t] = φ(Q[t])·KᵀV（复用片上 KᵀV）
           非重叠 FC(O[t]，边界补零，复用片上权重) → 写出
```

每个步骤的输入输出与开销：RMPI 的 EMA 为 $2NC$（K、V）；VACF 每个 VA tile 读 $T_qC$、写 $T_qC$，分数 tile $T_qN$ 在片上；LACF 每个 LA tile 同样读写 $T_qC$；权重只读一次。

<div class="f08-figB">
<style>
.f08-figB{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f08-figB .f08-title{font-weight:bold;margin-bottom:4px;}
.f08-figB .f08-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f08-figB .f08-ln{display:inline-block;width:22px;height:0;border-top:3px solid #777;vertical-align:middle;margin:0 4px 0 12px;}
.f08-figB .f08-ln.dash{border-top-style:dashed;}
.f08-figB svg{display:block;width:100%;max-width:680px;height:auto;}
.f08-figB .f08-note{font-size:12px;color:#333;margin-top:8px;border-top:1px dashed #bbb;padding-top:6px;}
</style>
<div class="f08-title">图 B（§7.1）：芯片内四个调度单元与 GB 的物理布局——RMPI → ACU → ATM → VACF / LACF，以及 K、V、FC 权重、剪枝掩码各自的流向</div>
<div class="f08-legend">流向图例：<i class="f08-ln" style="border-color:#ef6c00;"></i>K、V（VA 用，之后被覆盖）<i class="f08-ln" style="border-color:#1565c0;"></i>Kᵀ（LR2 片内路由）与 KᵀV（常驻）<i class="f08-ln" style="border-color:#2e7d32;"></i>FC 权重（覆盖 KV）<i class="f08-ln" style="border-color:#555;"></i>tile 写出（EMA）<i class="f08-ln dash" style="border-color:#c62828;"></i>预训练剪枝掩码（CFMP，分割头路径）</div>
<svg viewBox="0 0 680 480" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="LFS 调度器与全局缓冲的框图">
<defs>
<marker id="f08-arr-o" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L7,3 z" fill="#ef6c00"/></marker>
<marker id="f08-arr-b" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L7,3 z" fill="#1565c0"/></marker>
<marker id="f08-arr-g" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L7,3 z" fill="#2e7d32"/></marker>
<marker id="f08-arr-k" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L7,3 z" fill="#555"/></marker>
<marker id="f08-arr-r" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L7,3 z" fill="#c62828"/></marker>
<marker id="f08-arr-y" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L7,3 z" fill="#999"/></marker>
</defs>
<rect x="10" y="10" width="660" height="28" rx="4" fill="#ffe0b2" stroke="#e65100"/>
<text x="340" y="29" font-size="12" font-weight="bold" text-anchor="middle" fill="#222">片外 DDR3（所有 EMA 的来源与去向）</text>
<rect x="10" y="56" width="200" height="416" rx="4" fill="#e3f2fd" stroke="#1565c0"/>
<text x="110" y="74" font-size="12" font-weight="bold" text-anchor="middle" fill="#222">片上全局缓冲 GB（3 MB）</text>
<rect x="20" y="86" width="180" height="120" rx="3" fill="#fff" stroke="#1565c0"/>
<text x="28" y="104" font-size="12" font-weight="bold" fill="#222">LMB 2 MB（左矩阵）</text>
<text x="28" y="122" font-size="11" fill="#222">Q tile（从 DDR 读入）</text>
<text x="28" y="140" font-size="11" fill="#222">VA 分数 tile Tq×N（片上）</text>
<text x="28" y="158" font-size="11" fill="#222">Kᵀ 先写入此处</text>
<text x="28" y="176" font-size="11" fill="#1565c0">→ 经 LR2 片内路由到 RMB</text>
<rect x="20" y="222" width="180" height="236" rx="3" fill="#fff" stroke="#1565c0"/>
<text x="28" y="240" font-size="12" font-weight="bold" fill="#222">RMB 1 MB（右矩阵）</text>
<rect x="40" y="252" width="150" height="44" rx="3" fill="#ffe0b2" stroke="#e65100"/>
<text x="115" y="269" font-size="11" font-weight="bold" text-anchor="middle" fill="#222">K、V</text>
<text x="115" y="286" font-size="10" text-anchor="middle" fill="#222">VA 全部算完后被 FC 权重覆盖</text>
<rect x="40" y="304" width="150" height="36" rx="3" fill="#e3f2fd" stroke="#1565c0"/>
<text x="115" y="326" font-size="11" text-anchor="middle" fill="#222">KᵀV（常驻）</text>
<rect x="40" y="348" width="150" height="36" rx="3" fill="#e3f2fd" stroke="#1565c0"/>
<text x="115" y="370" font-size="11" text-anchor="middle" fill="#222">Kᵀ（LA 的左矩阵）</text>
<rect x="40" y="392" width="150" height="40" rx="3" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="115" y="409" font-size="11" font-weight="bold" text-anchor="middle" fill="#222">FC 权重</text>
<text x="115" y="424" font-size="10" text-anchor="middle" fill="#222">覆盖 KV 后驻留</text>
<polyline points="30,206 30,366 40,366" fill="none" stroke="#1565c0" stroke-width="2" marker-end="url(#f08-arr-b)"/>
<text x="27" y="290" font-size="10" fill="#1565c0" text-anchor="middle" transform="rotate(-90 27 290)">LR2 片内路由</text>
<rect x="290" y="56" width="360" height="300" rx="4" fill="#fff3e0" stroke="#ef6c00"/>
<text x="470" y="74" font-size="12" font-weight="bold" text-anchor="middle" fill="#222">LFS 层融合调度器</text>
<rect x="300" y="86" width="320" height="44" rx="3" fill="#fff" stroke="#777"/>
<text x="308" y="104" font-size="12" font-weight="bold" fill="#222">RMPI 右矩阵优先初始化器</text>
<text x="308" y="121" font-size="11" fill="#222">读 K、V → 算 Kᵀ、KᵀV；Kᵀ 经 LR2 路由到 RMB</text>
<rect x="300" y="142" width="320" height="44" rx="3" fill="#fff" stroke="#777"/>
<text x="308" y="160" font-size="12" font-weight="bold" fill="#222">ACU</text>
<text x="308" y="177" font-size="11" fill="#222">tile 重排为 VA 融合组 / LA 融合组（同一 FC 的 tile 相邻）</text>
<rect x="300" y="198" width="320" height="44" rx="3" fill="#fff" stroke="#777"/>
<text x="308" y="216" font-size="12" font-weight="bold" fill="#222">ATM 注意力 tile 管理器</text>
<text x="308" y="233" font-size="11" fill="#222">推测 LMB 是否溢出；溢出则把 Q tile 再切成小段</text>
<rect x="300" y="254" width="320" height="44" rx="3" fill="#fff" stroke="#777"/>
<text x="308" y="272" font-size="12" font-weight="bold" fill="#222">VACF</text>
<text x="308" y="289" font-size="11" fill="#222">VA tile：取 Q → 复用片上 KV 算 VA → 与 FC 融合写出</text>
<rect x="300" y="310" width="320" height="44" rx="3" fill="#fff" stroke="#777"/>
<text x="308" y="328" font-size="12" font-weight="bold" fill="#222">LACF</text>
<text x="308" y="345" font-size="11" fill="#222">LA tile：复用片上 KᵀV 算 LA → 复用片上 FC 权重融合</text>
<line x1="460" y1="130" x2="460" y2="142" stroke="#999" stroke-width="2" marker-end="url(#f08-arr-y)"/>
<line x1="460" y1="186" x2="460" y2="198" stroke="#999" stroke-width="2" marker-end="url(#f08-arr-y)"/>
<line x1="460" y1="242" x2="460" y2="254" stroke="#999" stroke-width="2" marker-end="url(#f08-arr-y)"/>
<line x1="460" y1="298" x2="460" y2="310" stroke="#999" stroke-width="2" marker-end="url(#f08-arr-y)"/>
<rect x="300" y="368" width="320" height="52" rx="3" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="308" y="384" font-size="12" font-weight="bold" fill="#222">2× HAPU 混合注意力单元</text>
<text x="308" y="399" font-size="11" fill="#222">VA：Q·Kᵀ → softmax → ·V（分数 tile 在片上）</text>
<text x="308" y="414" font-size="11" fill="#222">LA：φ(Q)·KᵀV</text>
<rect x="300" y="432" width="170" height="40" rx="3" fill="#fff" stroke="#777"/>
<text x="385" y="449" font-size="12" font-weight="bold" text-anchor="middle" fill="#222">FMS 特征图稀疏化器</text>
<text x="385" y="464" font-size="11" text-anchor="middle" fill="#222">解码剪枝掩码 → TC 偏移</text>
<rect x="490" y="432" width="130" height="40" rx="3" fill="#fff" stroke="#777"/>
<text x="555" y="449" font-size="12" font-weight="bold" text-anchor="middle" fill="#222">DRU 密度恢复单元</text>
<text x="555" y="464" font-size="11" text-anchor="middle" fill="#222">TC→TR，行级累加</text>
<line x1="590" y1="38" x2="590" y2="86" stroke="#ef6c00" stroke-width="2" marker-end="url(#f08-arr-o)"/>
<text x="584" y="66" font-size="10" text-anchor="end" fill="#ef6c00">读 K、V</text>
<polyline points="300,98 262,98 262,262 190,262" fill="none" stroke="#ef6c00" stroke-width="2" marker-end="url(#f08-arr-o)"/>
<text x="257" y="180" font-size="10" fill="#ef6c00" text-anchor="middle" transform="rotate(-90 257 180)">K、V 写入 RMB</text>
<line x1="300" y1="110" x2="202" y2="110" stroke="#1565c0" stroke-width="2" marker-end="url(#f08-arr-b)"/>
<text x="236" y="105" font-size="10" fill="#1565c0" text-anchor="middle">Kᵀ</text>
<polyline points="300,122 248,122 248,318 190,318" fill="none" stroke="#1565c0" stroke-width="2" marker-end="url(#f08-arr-b)"/>
<text x="243" y="220" font-size="10" fill="#1565c0" text-anchor="middle" transform="rotate(-90 243 220)">KᵀV 常驻</text>
<line x1="190" y1="274" x2="300" y2="270" stroke="#ef6c00" stroke-width="2" marker-end="url(#f08-arr-o)"/>
<line x1="190" y1="332" x2="300" y2="326" stroke="#1565c0" stroke-width="2" marker-end="url(#f08-arr-b)"/>
<polyline points="640,38 640,292 620,292" fill="none" stroke="#2e7d32" stroke-width="2" marker-end="url(#f08-arr-g)"/>
<text x="634" y="165" font-size="10" fill="#2e7d32" text-anchor="middle" transform="rotate(-90 634 165)">FC 权重（所有 VA tile 完成后读入，覆盖 KV）</text>
<polyline points="620,262 658,262 658,38" fill="none" stroke="#555" stroke-width="2" marker-end="url(#f08-arr-k)"/>
<line x1="620" y1="332" x2="658" y2="332" stroke="#555" stroke-width="2"/>
<polyline points="620,452 658,452 658,332" fill="none" stroke="#555" stroke-width="2"/>
<text x="667" y="150" font-size="10" fill="#555" text-anchor="middle" transform="rotate(-90 667 150)">tile 写出（EMA）</text>
<polyline points="222,38 222,452 300,452" fill="none" stroke="#c62828" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#f08-arr-r)"/>
<text x="216" y="240" font-size="10" fill="#c62828" text-anchor="middle" transform="rotate(-90 216 240)">预训练剪枝掩码</text>
<line x1="385" y1="432" x2="385" y2="420" stroke="#c62828" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#f08-arr-r)"/>
<text x="391" y="428" font-size="10" fill="#c62828">TC 偏移</text>
<line x1="555" y1="420" x2="555" y2="432" stroke="#c62828" stroke-width="2" stroke-dasharray="5 3" marker-end="url(#f08-arr-r)"/>
<text x="561" y="428" font-size="10" fill="#c62828">Z 的非零块</text>
</svg>
<div class="f08-note">要点：GB 里 K、V 与 FC 权重共用同一块 RMB——VA 组先于 LA 组执行，KV 一用完就被权重原地替换，KᵀV 则从头驻留到尾；只有 K、V、FC 权重的读入与 tile 的写出经过 DDR，Kᵀ 从 LMB 到 RMB 的搬运走片内 LR2。</div>
</div>

### 7.2 最小非平凡例子：4 个 token 的 LFS 调度手推

【推演】取 $N=4$、$C=2$，Q tile 含 2 个 token：$t_0$（token 0–1）为 VA，$t_1$（token 2–3）为 LA（$\phi$ 取 identity，省略 softmax 的 $1/\sqrt d$ 与 LA 归一化以便手算）。FC 为一维核 3、权重 $[1,2,1]/4$、"same"边界。

数据：
$$Q=\begin{bmatrix}1&0\\0&1\\1&1\\2&0\end{bmatrix},\quad K=\begin{bmatrix}1&0\\0&1\\1&1\\1&0\end{bmatrix},\quad V=\begin{bmatrix}1&2\\0&1\\1&0\\2&1\end{bmatrix}.$$

**步骤 0（RMPI）**：读 K、V（各 8 字节，共 16 B EMA）；算 $K^{\top}V=\sum_k K_k^{\top}V_k$：$K_0^{\top}V_0=\begin{bmatrix}1&2\\0&0\end{bmatrix}$，$K_1^{\top}V_1=\begin{bmatrix}0&0\\0&1\end{bmatrix}$，$K_2^{\top}V_2=\begin{bmatrix}1&0\\1&0\end{bmatrix}$，$K_3^{\top}V_3=\begin{bmatrix}2&1\\0&0\end{bmatrix}$，求和得 $\begin{bmatrix}4&3\\1&1\end{bmatrix}$（4 B，片上）。

**步骤 1（ACU）**：VA 组 $=\{t_0\}$，LA 组 $=\{t_1\}$。

**步骤 2（VACF，先算 VA）**：读 $Q[t_0]$（4 B）。
- token 0：分数 $[1,0,1,1]$，$\exp=[2.718,1,2.718,2.718]$，和 $9.154$，权重 $[0.297,0.109,0.297,0.297]$；$O[0]=0.297(1,2)+0.109(0,1)+0.297(1,0)+0.297(2,1)=(1.188,\,1.000)$。
- token 1：分数 $[0,1,1,0]$，权重 $[0.134,0.366,0.366,0.134]$；$O[1]=(0.769,\,0.769)$。
- 非重叠 FC（token 2 属于 LA 组，尚未就绪 → 补零）：$\text{out}[0]=(2O[0]+O[1])/4=(0.786,\,0.692)$；$\text{out}[1]=(O[0]+2O[1]+0)/4=(0.682,\,0.635)$。写出（4 B）。读 FC 权重（3 B），**覆盖 KV**。

**步骤 3（LACF）**：读 $Q[t_1]$（4 B）。$O[2]=q_2\cdot K^{\top}V=(1,1)\begin{bmatrix}4&3\\1&1\end{bmatrix}=(5,4)$；$O[3]=(2,0)\cdot K^{\top}V=(8,6)$。非重叠 FC（token 1 属于 VA 组，但已就绪——若按"每组独立补零"则补零；这里按 VA/LA 交界补零）：$\text{out}[2]=(0+2O[2]+O[3])/4=(4.5,\,3.5)$；$\text{out}[3]=(O[2]+2O[3])/4=(5.25,\,4.0)$。写出（4 B）。

**与未融合对照**：逐层执行时 FC 看到完整序列，$\text{out}[1]=(O[0]+2O[1]+O[2])/4=(1.932,\,1.634)$，$\text{out}[2]=(O[1]+2O[2]+O[3])/4=(4.692,\,3.692)$。非重叠 LF 在交界处分别丢掉 1 个 tap（共 10 个有效 tap 中的 2 个，20%），差异由此而来；论文依赖"后续注意力层的长程依赖"来弥补，实测精度下降 <0.5%【原文】。

**EMA 账本**：融合调度 16（K、V）+ 4（Q t0）+ 3（权重）+ 4（写出）+ 4（Q t1）+ 4（写出）= **35 B**；逐层执行 16 + 4 + 4（Q、写 O）... 即读 Q、K、V 24 + 写 O 8 + 读 O 8 + 读权重 3 + 写出 8 = **51 B**。省 16 B（31%）。在这个玩具例子里 K、V 占比过大，所以节省不显著；在 64K TL 下，被省掉的是 VA 分数 tile 的片外往返与 KV 的重复读取，量级完全不同（第 6.3 节）。

**状态变化小结**：GB 中的 KV 在步骤 2 结束后失效并被权重覆盖；$K^{\top}V$ 自步骤 0 起一直驻留；每个 tile 的输出在产生后立即被 FC 消费，不落片外。被淘汰的方案：Hiddenite 式"覆盖"（需为每个 VA tile 多算并多存重叠部分）。

<div class="f08-figC">
<style>
.f08-figC{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f08-figC .f08-title{font-weight:bold;margin-bottom:4px;}
.f08-figC .f08-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f08-figC .f08-sw{display:inline-block;width:12px;height:12px;border:1px solid #777;border-radius:2px;vertical-align:-2px;margin:0 3px 0 10px;}
.f08-figC .f08-h{font-weight:bold;font-size:12px;margin:10px 0 4px;}
.f08-figC .f08-scroll{overflow-x:auto;padding-bottom:4px;}
.f08-figC .f08-cards{display:flex;gap:8px;align-items:stretch;}
.f08-figC .f08-card{flex:0 0 236px;border:1px solid #777;border-radius:4px;padding:6px 8px;font-size:12px;background:#eceff1;line-height:1.4;}
.f08-figC .f08-card.f08-act{background:#fffbe6;border-color:#c62828;}
.f08-figC .f08-card b{display:block;margin-bottom:4px;}
.f08-figC .f08-units{display:flex;gap:3px;margin-bottom:6px;}
.f08-figC .f08-units span{flex:1;text-align:center;font-size:11px;line-height:22px;border:1px solid #999;border-radius:3px;background:#eceff1;color:#555;}
.f08-figC .f08-units span.f08-on{background:#ffe082;color:#222;font-weight:bold;border-color:#777;}
.f08-figC .f08-toks{display:flex;gap:3px;margin-bottom:6px;}
.f08-figC .f08-toks span{flex:1;text-align:center;font-size:11px;line-height:22px;border:1px solid #999;border-radius:3px;}
.f08-figC .f08-toks span.f08-va{background:#e3f2fd;}
.f08-figC .f08-toks span.f08-la{background:#c8e6c9;}
.f08-figC .f08-toks span.f08-on{outline:2px solid #c62828;font-weight:bold;}
.f08-figC .f08-gb{display:flex;gap:3px;margin-bottom:6px;}
.f08-figC .f08-gb span{flex:1;text-align:center;font-size:11px;line-height:20px;border:1px solid #999;border-radius:3px;padding:2px 0;}
.f08-figC .f08-gb span.f08-kv{background:#ffe0b2;}
.f08-figC .f08-gb span.f08-kv.f08-dead{background:#ef9a9a;text-decoration:line-through;}
.f08-figC .f08-gb span.f08-ktv{background:#e3f2fd;}
.f08-figC .f08-gb span.f08-w{background:#c8e6c9;}
.f08-figC .f08-gb span.f08-none{background:#eceff1;color:#888;}
.f08-figC .f08-ema{margin-top:6px;font-weight:bold;}
.f08-figC .f08-sub{font-size:11px;color:#555;margin:4px 0 2px;}
.f08-figC .f08-grid{display:inline-grid;gap:3px;}
.f08-figC .f08-grid span{display:block;height:34px;line-height:34px;text-align:center;font-size:11px;border:1px solid #777;border-radius:3px;box-sizing:border-box;background:#e3f2fd;white-space:nowrap;padding:0 4px;}
.f08-figC .f08-grid span.f08-hd{background:#fff;border-style:dashed;color:#555;}
.f08-figC .f08-grid span.f08-drop{background:#ef9a9a;}
.f08-figC .f08-grid span.f08-edge{background:#eceff1;color:#777;}
.f08-figC .f08-ledger{display:flex;align-items:center;gap:8px;font-size:12px;margin-top:6px;}
.f08-figC .f08-bar{display:flex;height:16px;width:300px;max-width:100%;border:1px solid #777;border-radius:3px;overflow:hidden;}
.f08-figC .f08-bar i{display:block;height:16px;}
.f08-figC .f08-note{font-size:12px;color:#333;margin-top:8px;border-top:1px dashed #bbb;padding-top:6px;}
</style>
<div class="f08-title">图 C（§7.2）：4 个 token 的 LFS 调度手推（N=4，C=2，Q tile 含 2 个 token：t₀ 为 VA、t₁ 为 LA）——RMPI → ACU → VACF → LACF 逐步执行，KV 在 VA 算完后被 FC 权重覆盖，边界 tile 补零</div>
<div class="f08-legend">色块图例：<span class="f08-sw" style="background:#ffe082;"></span>本步活跃的单元<span class="f08-sw" style="background:#e3f2fd;"></span>VA 组（t₀）<span class="f08-sw" style="background:#c8e6c9;"></span>LA 组（t₁）<span class="f08-sw" style="background:#ffe0b2;"></span>GB 中的 K、V<span class="f08-sw" style="background:#ef9a9a;"></span>被覆盖 / 被补零丢掉的 tap<span class="f08-sw" style="background:#eceff1;"></span>不活跃 / 空白。每张卡片：上为单元条（高亮 = 活跃），中为 token 条（红框 = 本步处理的 tile）与 GB 三个区域的状态，下为累计 EMA。</div>
<div class="f08-scroll">
<div class="f08-cards">
<div class="f08-card f08-act"><b>步骤 0 · RMPI：初始化</b><div class="f08-units"><span class="f08-on">RMPI</span><span>ACU</span><span>ATM</span><span>VACF</span><span>LACF</span></div><div class="f08-toks"><span class="f08-va">t₀: token 0</span><span class="f08-va">token 1</span><span class="f08-la">t₁: token 2</span><span class="f08-la">token 3</span></div><div class="f08-sub">GB 状态</div><div class="f08-gb"><span class="f08-kv">K、V 装入</span><span class="f08-ktv">KᵀV 算出</span><span class="f08-none">权重 —</span></div>读 K、V 各 8 B → EMA 16 B<br/>KᵀV = Σₖ KₖᵀVₖ = [[1,2],[0,0]] + [[0,0],[0,1]] + [[1,0],[1,0]] + [[2,1],[0,0]] = <b>[[4,3],[1,1]]</b>（4 B，片上）<br/>Kᵀ 经 LR2 从 LMB 路由到 RMB（0 EMA）<div class="f08-ema">EMA 累计：16 B</div></div>
<div class="f08-card"><b>步骤 1 · ACU：tile 重排</b><div class="f08-units"><span>RMPI</span><span class="f08-on">ACU</span><span>ATM</span><span>VACF</span><span>LACF</span></div><div class="f08-toks"><span class="f08-va">t₀: token 0</span><span class="f08-va">token 1</span><span class="f08-la">t₁: token 2</span><span class="f08-la">token 3</span></div><div class="f08-sub">GB 状态</div><div class="f08-gb"><span class="f08-kv">K、V 驻留</span><span class="f08-ktv">KᵀV 常驻</span><span class="f08-none">权重 —</span></div>VA 融合组 = {t₀}<br/>LA 融合组 = {t₁}<br/>同一 FC 的 tile 排在一起；本例无 LMB 溢出，ATM 不切分<div class="f08-ema">EMA 累计：16 B</div></div>
<div class="f08-card"><b>步骤 2 · VACF：先算 VA，再融合 FC</b><div class="f08-units"><span>RMPI</span><span>ACU</span><span>ATM</span><span class="f08-on">VACF</span><span>LACF</span></div><div class="f08-toks"><span class="f08-va f08-on">token 0</span><span class="f08-va f08-on">token 1</span><span class="f08-la">token 2</span><span class="f08-la">token 3</span></div><div class="f08-sub">GB 状态（本步末）</div><div class="f08-gb"><span class="f08-kv f08-dead">K、V 被覆盖</span><span class="f08-ktv">KᵀV 常驻</span><span class="f08-w">FC 权重 3 B</span></div>读 Q[t₀] 4 B<br/>token 0：分数 [1,0,1,1] → 权重 [0.297, 0.109, 0.297, 0.297] → O[0] = (1.188, 1.000)<br/>token 1：分数 [0,1,1,0] → 权重 [0.134, 0.366, 0.366, 0.134] → O[1] = (0.769, 0.769)<br/>非重叠 FC（token 2 未就绪 → 补零）：out[0] = (0.786, 0.692)，out[1] = (0.682, 0.635)；写出 4 B<br/>读 FC 权重 3 B，<b>覆盖 KV</b><div class="f08-ema">EMA 累计：16 + 4 + 3 + 4 = 27 B</div></div>
<div class="f08-card"><b>步骤 3 · LACF：LA tile 复用 KᵀV 与权重</b><div class="f08-units"><span>RMPI</span><span>ACU</span><span>ATM</span><span>VACF</span><span class="f08-on">LACF</span></div><div class="f08-toks"><span class="f08-va">token 0</span><span class="f08-va">token 1</span><span class="f08-la f08-on">token 2</span><span class="f08-la f08-on">token 3</span></div><div class="f08-sub">GB 状态</div><div class="f08-gb"><span class="f08-kv f08-dead">K、V 已失效</span><span class="f08-ktv">KᵀV 常驻</span><span class="f08-w">FC 权重驻留</span></div>读 Q[t₁] 4 B<br/>O[2] = q₂·KᵀV = (5, 4)，O[3] = (8, 6)<br/>非重叠 FC（token 1 交界补零）：out[2] = (4.5, 3.5)，out[3] = (5.25, 4.0)；写出 4 B<div class="f08-ema">EMA 累计：27 + 4 + 4 = 35 B</div></div>
</div>
</div>
<div class="f08-h">非重叠 FC（核 [1,2,1]/4）的 tap 网格：每行一个输出 token，每格为该位置的 tap；红 = 被补零丢掉的交界 tap，灰 = "same" 边界本来就要补的零</div>
<div class="f08-scroll">
<div class="f08-grid" style="grid-template-columns:64px repeat(3,110px);"><span class="f08-hd"></span><span class="f08-hd">左 tap ×1</span><span class="f08-hd">中 tap ×2</span><span class="f08-hd">右 tap ×1</span><span class="f08-hd">out[0]</span><span class="f08-edge">0（边界）</span><span>2·O[0]</span><span>O[1]</span><span class="f08-hd">out[1]</span><span>O[0]</span><span>2·O[1]</span><span class="f08-drop">0 ← O[2] 未就绪</span><span class="f08-hd">out[2]</span><span class="f08-drop">0 ← O[1] 交界</span><span>2·O[2]</span><span>O[3]</span><span class="f08-hd">out[3]</span><span>O[2]</span><span>2·O[3]</span><span class="f08-edge">0（边界）</span></div>
</div>
<div class="f08-ledger"><span>EMA 账本：</span><span>融合调度 35 B</span><span class="f08-bar"><i style="width:68.6%;background:#c8e6c9;"></i><i style="width:31.4%;background:#ef9a9a;"></i></span><span>逐层执行 51 B（省 16 B，31%）</span></div>
<div class="f08-note">要点：GB 里的 K、V 在步骤 2 末被 FC 权重原地覆盖（KᵀV 自步骤 0 起一直驻留），每个 tile 的注意力输出一产生就被 FC 消费、不落片外；代价是交界处各丢 1 个 tap（10 个有效 tap 中的 2 个，20%）——逐层执行时 out[1] = (1.932, 1.634)、out[2] = (4.692, 3.692)，论文靠后续注意力层的长程依赖弥补，精度下降 &lt;0.5%。被淘汰：Hiddenite 式"覆盖"。</div>
</div>

### 7.3 最小非平凡例子：CFMP 的索引流水手推

【推演】设 $Z$ 有 4 个 TC（每个 TC 含若干列），掩码为 $[1,0,0,1]$（保留 TC0、TC3）。FMS 展平掩码、提取非零位置得到 TC 偏移 $\{0,3\}$，与 RMB 基址相加后送往 HAPU；HAPU 只计算 $Z$ 的第 0、3 块并以稠密格式连续存放（2 块）。DRU 把 TC 偏移 $\{0,3\}$ 转为 $W_1$ 的 TR 偏移 $\{0,3\}$，HAPU 计算 $O=Z_{0}\cdot W_1[0,:]+Z_{3}\cdot W_1[3,:]$，两块结果行级累加后输出稠密的 $O$。若掩码全零，FMS 在解码到"无非零"时提前停止，HAPU 跳过整个 token 的卷积。这里的"分块列 → 分块行"转换就是论文 DRU 解决的"RMB 中 TC 跨 bank 连续存放导致 TR 切片交错"问题的抽象。

## 8. 深入工程实现

| 维度 | 论文实现【原文】 | 说明 |
|---|---|---|
| 数据布局 | GB 分为 2 MB LMB（左矩阵）、1 MB RMB（右矩阵）；$K^{\top}$ 在 VA 中是右矩阵、在 LA 中是左矩阵，故需 LR2 路由 | RMB 的物理存储使每个 TC 跨 bank 连续存放，TR 切片在同一 bank 内交错，DRU 为此做 TC→TR 转换 |
| 循环结构 | RMPI 先于注意力；VA 组先于 LA 组；FC 在 tile 级顺序融合 | ACU 负责 tile 重排 |
| 内存层次 | 片上 GB 3 MB + 64 KB ISA 缓冲；片外 DDR3 接口（与 [10] 类似） | $K^{\top}V$、FC 权重、KV 的生命周期由 LFS 管理 |
| 数据搬运 | KV 用完后被片外读入的 FC 权重**原地替换**；$K^{\top}$ 经 LR2 片内路由，避免经 DDR | 这是"消除冗余 EMA"的关键 |
| 数据复用 | 2 个 HAPU 并行复用同一份 KV 算所有 VA tile；LA tile 复用 $K^{\top}V$ 与权重 | — |
| 调度 | LFS 硬件单元：ACU、VACF、LACF；ATM 做 LMB 溢出推测与 Q tile 再切分 | 指令由 64 KB ISA 缓冲与顶层控制器驱动 |
| 并行 | 2 HAPU；VA tile 并行；FMS 掩码解码分块流水 | — |
| 编译实现 | **本节不适用（部分）**：论文未描述编译器或工具链，只提到 SIMD core、顶层控制器与 ISA 缓冲；tile 分组与模式来自训练 | 迁移到编译器 pass 的讨论见第 12 节 |
| 正确性 | 非重叠 LF 精度下降 <0.5%；整体"精度损失可忽略" | 掩码与混合模式需训练阶段配合 |

**官方源码**：本节不适用——论文未给出代码或 RTL 的公开链接，本节不提供任何文件路径或函数名。

## 9. 性能模型与收益来源

【推导】沿用 $T_{\text{compute}}=F/P_{\text{effective}}$、$T_{\text{memory}}=Q/BW_{\text{effective}}$：串行时相加，理想重叠时取最大值；真实执行还有 ATM 切分、LR2 路由、权重替换的流水线停顿。本文没有给出延迟的绝对值（Fig. 23.2.7 的规格表未能读取），只给出 4.66–7.71× 的加速比，因此这里只做符号分析。

- **Backbone（访存密集）**：$Q$ 项主导。HAPU 把 VA 的 $2N^2$ 项替换为 LA 的 $4NC$ 项（$N>2C$ 时严格更小），LFS 再去掉注意力输出与卷积输入之间的特征图往返（$2\cdot N\cdot C_{out}$）以及 KV/权重的重复读取。因果链：$Q\downarrow\Rightarrow T_{\text{memory}}\downarrow$，能耗随 EMA 线性下降。
- **Seg. Head（计算密集）**：$F$ 项主导。CFMP 把 $F$ 降到 $2(1-s)\alpha$ 倍；代价是 $Z$ 的片上存储与索引解码。
- **【推演】用第 6.3 节的数字**：VA 层 $Q=8.59$ GB，若 DDR 带宽按 DDR3-1600 的 12.8 GB/s 估算，$T_{\text{memory}}\approx0.67$ s；LA 层 $Q=8.39$ MB，$T_{\text{memory}}\approx0.65$ ms。计算 $2.75\times10^{11}$ MAC（$5.5\times10^{11}$ ops）在 100 TOPS（INT8 峰值量级）下约 5.5 ms。于是 VA 层是访存主导（0.67 s ≫ 2.75 ms），LA 层是计算主导——这就是论文标题"memory-compute-intensity-aware"的定量含义。

<div class="f08-figD">
<style>
.f08-figD{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f08-figD .f08-title{font-weight:bold;margin-bottom:4px;}
.f08-figD .f08-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f08-figD .f08-sw{display:inline-block;width:12px;height:12px;border:1px solid #777;border-radius:2px;vertical-align:-2px;margin:0 3px 0 10px;}
.f08-figD svg{display:block;width:100%;max-width:680px;height:auto;}
.f08-figD .f08-note{font-size:12px;color:#333;margin-top:8px;border-top:1px dashed #bbb;padding-top:6px;}
</style>
<div class="f08-title">图 D（§9/§10）：能耗与加速倍数的区间条（3.86–10.91×、4.66–7.71×、4.39–7.10×）以及 52.90 TOPS/W、0.22 μJ/token 两个单值指标——数字全部取自第 10 节与 10.1 的口径核对</div>
<div class="f08-legend">色块图例：<span class="f08-sw" style="background:#ffe082;"></span>系统能耗 vs 此前加速器 [5–8,10]（含 DDR3 接口；对方按其峰值能效与各自论文配置假设）<span class="f08-sw" style="background:#c8e6c9;"></span>端到端 vs 基线（三个模型上的区间）<span class="f08-sw" style="background:#e3f2fd;"></span>单值指标（非倍数，单独标出）。条的两端 = 区间下限与上限。</div>
<svg viewBox="0 0 680 275" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="能耗与加速倍数对比">
<defs>
<marker id="f08-arrD" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L7,3 z" fill="#555"/></marker>
</defs>
<text x="10" y="20" font-size="13" font-weight="bold" fill="#222">① 倍数对比（×）：条长按倍数等比例，0–12×</text>
<text x="10" y="60" font-size="12" font-weight="bold" fill="#222">系统能耗</text>
<text x="10" y="75" font-size="11" fill="#555">vs 此前加速器 [5–8,10]</text>
<rect x="284.4" y="48" width="282" height="22" fill="#ffe082" stroke="#777"/>
<text x="280" y="63" font-size="12" text-anchor="end" fill="#222">3.86×</text>
<text x="571" y="63" font-size="12" fill="#222">10.91×</text>
<text x="425" y="63" font-size="11" text-anchor="middle" fill="#222">能耗更低</text>
<text x="10" y="105" font-size="12" font-weight="bold" fill="#222">端到端加速</text>
<text x="10" y="120" font-size="11" fill="#555">vs 基线（3 个模型）</text>
<rect x="316.4" y="93" width="122" height="22" fill="#c8e6c9" stroke="#777"/>
<text x="312" y="108" font-size="12" text-anchor="end" fill="#222">4.66×</text>
<text x="443" y="108" font-size="12" fill="#222">7.71×</text>
<text x="10" y="150" font-size="12" font-weight="bold" fill="#222">端到端省能</text>
<text x="10" y="165" font-size="11" fill="#555">vs 基线（3 个模型）</text>
<rect x="305.6" y="138" width="108.4" height="22" fill="#c8e6c9" stroke="#777"/>
<text x="301" y="153" font-size="12" text-anchor="end" fill="#222">4.39×</text>
<text x="419" y="153" font-size="12" fill="#222">7.10×</text>
<line x1="130" y1="188" x2="612" y2="188" stroke="#555" marker-end="url(#f08-arrD)"/>
<line x1="130" y1="184" x2="130" y2="192" stroke="#555"/><line x1="210" y1="184" x2="210" y2="192" stroke="#555"/><line x1="290" y1="184" x2="290" y2="192" stroke="#555"/><line x1="370" y1="184" x2="370" y2="192" stroke="#555"/><line x1="450" y1="184" x2="450" y2="192" stroke="#555"/><line x1="530" y1="184" x2="530" y2="192" stroke="#555"/><line x1="610" y1="184" x2="610" y2="192" stroke="#555"/>
<text x="130" y="204" font-size="10" text-anchor="middle" fill="#555">0</text><text x="210" y="204" font-size="10" text-anchor="middle" fill="#555">2×</text><text x="290" y="204" font-size="10" text-anchor="middle" fill="#555">4×</text><text x="370" y="204" font-size="10" text-anchor="middle" fill="#555">6×</text><text x="450" y="204" font-size="10" text-anchor="middle" fill="#555">8×</text><text x="530" y="204" font-size="10" text-anchor="middle" fill="#555">10×</text><text x="610" y="204" font-size="10" text-anchor="middle" fill="#555">12×</text>
<text x="10" y="232" font-size="13" font-weight="bold" fill="#222">② 单值指标（不是倍数，不能与上面的条混读）</text>
<rect x="10" y="242" width="320" height="26" rx="3" fill="#e3f2fd" stroke="#1565c0"/>
<text x="170" y="259" font-size="12" text-anchor="middle" fill="#222">峰值能效 52.90 TOPS/W（INT8，0.65 V，200 MHz）</text>
<rect x="350" y="242" width="320" height="26" rx="3" fill="#e3f2fd" stroke="#1565c0"/>
<text x="510" y="259" font-size="12" text-anchor="middle" fill="#222">任务级能耗 0.22 μJ/token（含 DDR3 接口）</text>
</svg>
<div class="f08-note">要点：3.86–10.91× 的三条对比假设——(1) 本文芯片计入 DDR3 接口后的系统能耗；(2) 假设此前加速器都在其峰值能效下工作、并各用其论文报告的配置；(3) 对比对象是 [5–8,10] 五篇——这是"把对方放在最有利假设下仍领先"的估算，并非同条件重测；52.90 TOPS/W 是电压-频率曲线最低点的实测峰值，不代表分割任务运行时的能效。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| HAPU 单层评估【原文 Fig. 23.2.3】 | 64K TL、32 通道维的注意力层 | 逐层（layer-wise）架构 | EMA −22.05×，能耗 −8.93× | LA 优先 + RMPI 路由能大幅降低 EMA | 估算；分解细节在图中 |
| HAPU Backbone 评估【原文】 | Backbone 全部注意力层 | 逐层架构 | EMA −60.2–78.6% | 收益随层而异（VA 比例不同） | 区间来源未说明 |
| LFS 子块评估【原文 Fig. 23.2.4】 | 64K TL、VA 比例 50% 的子块 | 无 LFS | EMA −3.91×，能耗 −1.45× | KV-权重复用有效 | 估算 |
| 非重叠 LF【原文 Fig. 23.2.4】 | 同上 | Hiddenite 式覆盖 | GB 用量 50%，运算 −20%，精度 −<0.5% | 边界补零可行 | 精度代价 |
| HAPU+LFS 整体【原文】 | Backbone | — | EMA −86.8–96.2% | 两项叠加 | 估算 |
| CFMP【原文 Fig. 23.2.5】 | Seg. Head | 零跳过 [11,12] | 计算 −91.10%；稀疏度 ×6；能耗 −2.03×（同时剪 VA 与卷积） | 注入冗余后剪枝有效 | 需预训练掩码 |
| 芯片测量【原文 Fig. 23.2.6–7】 | 28nm，200–625 MHz，0.65–1.0 V | — | 峰值 52.90 TOPS/W @0.65 V、200 MHz | 工艺实现成功 | 峰值在最低压频点 |
| 端到端【原文 Fig. 23.2.6】 | SegFormer-B0、PVTv1-Ti、PVTv2-B0，Cityscapes | 同芯片关闭三项特性的基线（论文未明说，【假设】） | 加速 4.66–7.71×，省能 4.39–7.10×，精度损失可忽略 | 三项特性在整网有效 | 基线定义未写明 |
| 系统级对比【原文 Fig. 23.2.6】 | 含 DDR3 接口；SegFormer-B0 | 此前加速器 [5–8,10] | 0.22 μJ/token；能耗 −3.86–10.91× | 系统能耗领先 | 见 10.1 的假设 |

### 10.1 对比条件核对

- **52.90 TOPS/W**：【原文】实测峰值，条件是 INT8（arXiv 摘要）、0.65 V、200 MHz，即电压-频率曲线的最低点；它不代表运行分割任务时的能效（0.22 μJ/token 才是任务级口径）。
- **3.86–10.91×**：【原文】比较条件有三条：(1) 本文芯片计入"与 [10] 类似的 DDR3 接口"后的系统能耗；(2) 假设此前所有加速器 [5–8,10] 都在**其峰值能效**下工作，并各自使用其论文报告的配置（剪枝率、稀疏注意力模式等）；(3) 对比对象是 [5–8,10] 五篇。这是一个"把对方放在最有利假设下仍领先"的估算，但并非同条件重测：对方是否计入 DRAM 能耗、是否按本文的 16K+ TL 负载运行，论文正文未说明（Fig. 23.2.6 的表格未能读取）。
- **4.66–7.71× / 4.39–7.10×**：【原文】相对"基线"，在三个模型上取得；基线具体是"同芯片关闭三项特性"还是"逐层架构"，正文只说"compared to the baseline"【假设】。
- **22.05× 与 60.2–78.6%**：均为 EMA 估算，与第 6.3 节的手算量级不矛盾，但具体分解无法从文字复核。

## 11. 局限性与反例

【推导】【推演】
1. **精度依赖训练**：混合模式与掩码都在训练中学习，换成未训练的模型（如把方法套到一个现成的 SegFormer 权重上）不能直接获得收益。
2. **LA 的表达力**：LA tile 占比越高越省，但纯 LA 会掉精度，VA 比例是硬下限；若某层 VA 比例接近 100%，HAPU 的收益退化为 RMPI 路由与 ATM 切分，$N^2$ 问题重现（论文用 ATM 切分缓解，但只是把大 tile 化小，EMA 未必下降）。
3. **非重叠 LF 的感受野**：补零丢掉边界 tap，靠"后续注意力层恢复"是一个经验性结论，<0.5% 是在 Cityscapes 三个模型上的结果；对边缘细节敏感的任务（如细小目标）可能放大误差。
4. **CFMP 的中间维**：$\alpha$ 越大，$Z$ 越大，需要越高的剪枝率才能回本（$2(1-s)\alpha<1$）；掩码若在运行时变化（动态形状）则 FMS 的提前停止与 DRU 的转换需要重算。
5. **对比口径**：系统级对比含多项假设（10.1）。
6. **可复现性**：无代码，图中数据不可读（对本文而言）。

**可验证的反例**：构造一个 VA 比例 100%、$N=64\text{K}$、$C=32$ 的注意力层，按第 6.3 节计算 EMA；再构造 VA 比例 0% 的同一层。比较二者在"KV 驻留片上"与"KV 不驻留"两种情况下的 EMA。预期：VA 100% 且 KV 不驻留时 EMA 回到 $N^2$ 量级，LFS 的"先 VA 后 LA"顺序也不再带来任何可释放的 KV。验证方法：用第 8 节的调度模型（或任何支持 tile 级依赖追踪的模拟器）统计 EMA 字节，若与 $2N^2+4NC$ 的相对误差在 10% 以内，则说明该配置下论文方法失效，需要退回 FlashAttention 式的在线 softmax。

## 12. 面向端侧 AI 编译器的工程迁移

### 12.1 迁移判断

【推演】本文的 HAPU/LFS/CFMP 都是**调度与数据布局**层面的创新，迁移到小算力 NPU 的编译器与运行时是可行的，而且比迁移到硬件更便宜：端侧 NPU 已有片上 Buffer、DMA 与向量/矩阵单元，缺的是"tile 级依赖追踪 + 缓冲区原地替换"的调度能力。CFMP 需要训练侧配合，迁移优先级最低。

### 12.2 迁移对照表

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| HAPU：LA 优先、$K^{\top}V$ 驻留 | ViT/AIISP 中大分辨率的 attention 分数图放不下 | 把 $QK^{\top}$ 优先改为 $K^{\top}V$ 优先；少数 VA tile 保精度 | NPU 矩阵单元可直接算 $K^{\top}V$；核函数 $\phi$ 用向量单元 | 图优化 pass 识别 LA 子图；LA 作为融合算子（$\phi$ + 两次小矩阵乘） | 分数图 DDR 字节、精度 |
| LFS：先 VA 后 LA、KV 被权重替换 | attention 后接卷积时的 K/V 驻留与权重读取冲突 | 用执行顺序缩短 KV 生命周期；权重原地覆盖 | 编译器需知道 GB 的分段与复用 | 运行时支持"缓冲区引用计数归零后原地重用"；tile 级依赖图 | K/V 重读次数、权重读取次数、DDR 字节 |
| ATM：LMB 溢出推测与 Q tile 切分 | 行级 Tile 大小与 Buffer 容量的联动 | 按分数 tile 大小 $T_q\cdot N$ 动态决定 $T_q$ | NPU 的 Buffer 分配由编译器静态完成 | Tiling pass 加入容量约束 $T_q\le M/(N\cdot B)$ | 片上峰值、是否溢出 |
| 非重叠 FC + 边界补零 | 融合断点处的 halo 行：驻留/重读/重算/补零 | 用"补零 + 后续层补偿"替代重叠计算 | 需要精度验证 | 融合算子按 tile 独立卷积；提供"完整 halo"开关做 A/B | 精度偏差、运算量、GB 用量 |
| CFMP | 分割头等计算密集子图 | 注入冗余 + 结构化掩码剪枝 | 需要稀疏索引解码 | 低优先级；需训练配合 | 计算量、精度 |

### 12.3 层融合调度器：硬件单元还是编译器 pass？（重点）

【推演】把 LFS 拆成四个功能，分别判断归属：

| 功能 | 性质 | 硬件单元（本文） | 编译器 pass | 建议 |
|---|---|---|---|---|
| ACU：tile 重排分组 | 纯静态的组合决策 | 需要运行时查表 | 形状静态时可离线完成，零运行时开销 | **编译器** |
| VACF/LACF 的地址生成与 tile 遍历 | 规则的地址流水 | 专用地址生成器，不占指令带宽 | 会膨胀指令流（每 tile 数条指令） | **硬件/运行时 DMA** |
| KV → 权重的原地替换时机 | 依赖缓冲区生命周期 | 顺序执行天然保证 | 需要 tile 级引用计数与释放点标注 | **编译器标注 + 运行时执行** |
| ATM：溢出推测与再切分 | 依赖运行时形状（$N$ 变化） | 动态处理 | 静态形状下可离线算出 $T_q$ | 静态形状走**编译器**，动态形状走**硬件** |
| 非重叠 FC 拆分与补零 | 图变换 | 由 ISA 控制 | 纯图优化 | **编译器** |

取舍要点：(1) 分割输入通常是静态分辨率，编译器完全可以离线产出"VA 组 → 权重替换 → LA 组"的扁平指令流，省掉 ACU 硬件；(2) 硬件 LFS 的价值在于**形状变化时不重新编译**以及**不消耗指令带宽**，这对多输入分辨率（AIISP 的多档分辨率）有价值；(3) 两者都需要运行时提供"缓冲区分段 + 引用计数 + 原地覆盖"的能力，这恰恰是多数端侧编译器运行时缺失的接口，是迁移的第一优先级。

### 12.4 K/V 驻留约束与行级 Tile

【推演】本文的调度顺序隐含了一条对端侧 NPU 同样成立的规则：**K/V 必须驻留到所有 VA Q tile 完成，LA tile 不需要 K/V**。迁移到 attention 算子时：
- 行级 Tile（Q 的若干行）按"VA 行优先、LA 行在后"排序，最后一行 VA 行完成后即可释放 K/V 的 Buffer 给卷积权重（或下一层）。
- $K^{\top}V$（或 FlashAttention 中的累加器）与 K/V 的生命周期不同，需分别计入 Buffer 规划；若 Buffer 不足以同时容纳 K、V 与当前行的分数 tile，则按 ATM 的规则缩小行级 Tile 高度 $T_q\le M_{\text{free}}/(N\cdot B)$。
- 非重叠 FC 的补零策略等价于"融合断点处不做 halo 驻留/重读/重算，直接补零"，是融合断点 halo 四种策略之外的第五种，必须配合精度回归。

### 12.5 建模思路（【推演】，非论文结论）

固定参数：矩阵/向量单元算力、DDR 带宽、Buffer 容量 $M$、DMA 成本；决策变量：tile 顺序、$T_q$、融合边界、补零策略、Buffer 分配；状态：已完成的 VA/LA tile、KV 是否仍在片上、$K^{\top}V$ 是否在片上、权重是否已加载、Buffer 占用；约束：依赖合法（FC 需要同组相邻 tile 就绪或补零）、容量、对齐；目标 A：延迟最小，目标 B：EMA 字节最小。历史信息中必须保留"KV 是否已被覆盖"，否则后续 LA tile 若被误调度为 VA 将产生错误结果。小规模 tile 图穷举建立 oracle，大规模用 frontier DP 或 Beam Search；本文的"VA 先、LA 后"可作为启发式初始解。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 在 NPU 上逐层执行一个"混合注意力 + 3×3 卷积"子块（$N=16\text{K}$、$C=32$、单头） | 原始编译器输出 | 正确性、延迟、DDR 字节、片上峰值 | 可重复；DDR 字节与第 6.3 节公式误差在 10% 内（阈值由实测校准） |
| E1 | (a) LA tile 用 $K^{\top}V$ 优先；(b) VA 行先算、算完释放 K/V；(c) 卷积权重原地覆盖 K/V | E0 | 每阶段 DDR 字节、K/V 重读次数 | $K^{\top}V$ 不落 DDR；K/V 读取次数为 1 |
| E2 | 加入非重叠 FC 与边界补零；tile 高度 $T_q$ 扫描（4/8/16） | 完整 halo 的传统融合 | 精度（mIoU 或代理指标）、运算量、片上峰值 | 精度下降在业务阈值内；片上峰值不超限 |
| E3 | 整网（SegFormer-B0 类模型，Cityscapes 或代理数据） | 原始编译器方案 | μJ/token、延迟、精度 | 端到端收益与精度达标 |

**E1 细节**【推演】：输入 Shape $Q,K,V:1\times1\times16384\times32$（单头），INT8；变量为行级 Tile 高度 $\{8,16,32\}$ 与 VA 行比例 $\{0,25,50\%\}$；采样每配置 100 次取中位数；预期 $K^{\top}V$（1 kB）驻留片上、K/V（各 512 kB）只读一次；失败判据：K/V 被重读（说明 tile 顺序或引用计数有误），排查路径为打印 tile 级依赖日志。**E2 细节**：精度用 Cityscapes val 的 mIoU，阈值由业务确定；若掉点超过阈值，改为只在 VA/LA 交界补零。**模块与优先级**：(P0) 运行时缓冲区引用计数与原地覆盖接口；(P1) LA 融合算子；(P2) tile 重排 pass；(P3) 非重叠 FC 图变换；(P4) CFMP（需训练）。一天内可验证的假设："先 VA 后 LA 的顺序使 K/V 读取次数为 1"；长期改造：tile 级依赖追踪的运行时。

## 14. 论文总结与知识卡片

**一句话思想**：把 ConvFormer 按"访存密集 / 计算密集"分区，Backbone 用"LA 优先 + 先 VA 后 LA 的层融合调度"消灭 $N^2$ 中间量与冗余 KV/权重访存，分割头用"注入冗余再剪枝"制造可跳过的稀疏。

**核心问题**：16K+ TL 下注意力特征图放不下；层融合时 KV、权重、$K^{\top}V$ 争片上容量；分割头无稀疏。

**关键公式**：中间量 $N^2\to C^2$；$Q_{ema}^{VA}=B(2N^2+4NC)$ vs $Q_{ema}^{LA}=4BNC$；$\text{MACs}_{\text{CFMP}}/\text{MACs}_{\text{orig}}=2(1-s)\alpha$；非重叠 FC 丢弃比例 $(12T-4)/(9T^2)$。

**核心算法**：RMPI → ACU 分组 → VACF（VA 并行、权重替换 KV）→ LACF（LA 复用 $K^{\top}V$ 与权重）→ 边界补零；FMS/DRU 的 TC→TR 转换。

**收益机制**：减少 EMA（Backbone）、减少计算（分割头）。**代价**：训练配合、<0.5% 精度、专用调度硬件。

**工程迁移价值与下一步**：把 LFS 的静态部分做成编译器 pass、动态部分留给运行时；先实现缓冲区引用计数与原地覆盖（E1）。

**可迁移的设计原则**【推演】：
1. **先分类瓶颈再选武器**：同一网络里访存密集部分与计算密集部分要用不同优化；判断依据是 $T_{\text{memory}}$ 与 $T_{\text{compute}}$ 的量级比较。
2. **用执行顺序缩短数据的生命周期**：把"需要同一份数据的 tile 连续执行"，就能在它们结束后立即释放/覆盖缓冲区；不适用于数据被交替访问的图结构。
3. **代数重排可以改变存储复杂度**：$QK^{\top}$ 优先与 $K^{\top}V$ 优先在数学上相近但存储量级不同；代价是表达力（需 VA 补偿）。
4. **把稀疏放在中间层而不是接口上**：对外稠密、对内稀疏，使剪枝对上下游透明；代价是中间维放大，需要足够高的剪枝率。
5. **边界处理要量化精度代价**：补零替代重叠计算是"用精度换带宽与算力"的交易，必须给出阈值与回退开关。

## 15. 学习效果测试

**概念选择题**

1. HAPU 把注意力中间特征图从 $O(N^2)$ 降到 $O(C^2)$，依赖的是：A. 减少头数 B. 把计算从 $QK^{\top}$ 优先改为 $K^{\top}V$ 优先 C. 降低量化位宽 D. 增大 Q tile
2. LFS 为什么先算所有 VA tile 再算 LA tile？A. VA 计算量更大 B. VA tile 需要 K/V 而 LA tile 只需要 $K^{\top}V$，先算完 VA 就能释放 K/V C. LA 精度更高 D. 卷积权重只能在 VA 之后加载
3. CFMP 相比零跳过的关键区别是：A. 更低的量化位宽 B. 先放大中间特征图再按掩码剪枝，使输入输出保持稠密 C. 跳过注意力而不是卷积 D. 使用更大的片上缓存

**公式推导题**

4. 取 $N=32\text{K}$、$C=64$、INT8，分别计算 VA（分数图落片外）与 LA 的 EMA 字节数和 MACs，并给出两者的比值。
5. 一个分割头卷积 $C_{in}=C_{out}=64$，分解后 $C_z=192$，掩码保留 1/32 的 $Z$。计算原卷积、稠密分解、剪枝后三者的每 token MACs，并判断剪枝后是否优于原卷积。

**算法手推题**

6. 用第 7.2 节的数据，把 $t_1$ 也改为 VA（即 VA 比例 100%），重算 $O[2]$、$O[3]$ 与非重叠 FC 的输出。
7. 对第 7.3 节的例子，把掩码改为 $[0,1,1,0]$，写出 TC 偏移、TR 偏移与输出表达式。

**工程设计题**

8. 在你的 NPU 上，片上 Buffer 为 1 MB，$N=16\text{K}$、$C=32$、INT8。若 K、V 需同时驻留，剩余 Buffer 能支持多大的行级 Tile（分数 tile 为 $T_q\times N$）？
9. 设计一个编译器 pass，把"attention → conv3×3"的子图改写为"先 VA 行、后 LA 行、权重原地覆盖 K/V"的调度，并说明需要运行时提供哪些接口。

**反例分析题**

10. 某 ConvFormer 层的 VA 比例为 100%，且输入分辨率在运行时可变。请分析本文 HAPU/LFS 在该层是否仍有收益，并给出验证方案。

## 16. 后续阅读建议

**前置论文**：
- Xie 等，SegFormer（NeurIPS 2021）【原文引用 1】——目标模型；重点读 EfficientSelf-Attention 的序列缩减（SR），它决定了实际 TL。
- Katharopoulos 等，Transformers are RNNs: Fast Autoregressive Transformers with Linear Attention（ICML 2020）【原文引用 19】——线性注意力的代数形式。
- Alwani 等，Fused-Layer CNN Accelerators（MICRO 2016）【原文引用 13】与 Hirose 等，Hiddenite（ISSCC 2022）【原文引用 16】——层融合的早期工作与 slice-based LF 的"覆盖"方案。

**直接相关论文**：
- Cai 等，EfficientViT（ICCV 2023）【原文引用 21】、Han 等，FLatten Transformer（ICCV 2023）【引用 22】、You 等，Castling-ViT（CVPR 2023）【引用 23】——混合注意力的三种来源。
- Wang 等，Pyramid Vision Transformer（ICCV 2021）与 PVT v2（2022）【引用 2、3】——另两个评测模型。
- Kim 等，C-Transformer（ISSCC 2024）【引用 10】——本文 DDR3 接口与系统级对比的参照。

**后续改进方向**【推演】：把 LFS 的静态部分交给编译器；为 VA 比例高的层引入在线 softmax；在动态形状下验证 ATM 的收益；CFMP 的掩码与量化联合训练。

**推荐阅读顺序**：线性注意力 → SegFormer → Fused-Layer/Hiddenite → 本文 → EfficientViT/FLatten/Castling-ViT。理由：先理解 LA 的代数形式与目标网络，再理解层融合的边界问题，最后对照三种混合注意力的实现差异。

## 17. 参考资料

1. Dong, Tan, Liu, et al. A 28nm 0.22μJ/Token Memory-Compute-Intensity-Aware CNN-Transformer Accelerator ... ISSCC 2025, Paper 23.2, pp. 408–409. DOI 10.1109/ISSCC49661.2025.10904499；arXiv:2512.17555. https://arxiv.org/abs/2512.17555
2. Xie et al. SegFormer. NeurIPS 2021.
3. Wang et al. Pyramid Vision Transformer. ICCV 2021；PVT v2. Computational Visual Media 2022.
4. Katharopoulos et al. Transformers are RNNs. ICML 2020.
5. Cai et al. EfficientViT. ICCV 2023. Han et al. FLatten Transformer. ICCV 2023. You et al. Castling-ViT. CVPR 2023.
6. Alwani et al. Fused-Layer CNN Accelerators. MICRO 2016. Hirose et al. Hiddenite. ISSCC 2022.
7. Kim et al. C-Transformer. ISSCC 2024.

<!-- 事实核对记录
1. 期刊/会议信息：ISSCC 2025 Session 23 Paper 23.2，pp. 408–409，DOI 与日期取自 PDF 页眉页脚；arXiv v1 2025-12-19、v2 2026-01-01 取自 arXiv API。
2. 芯片数字：200–625 MHz、0.65–1.0 V、52.90 TOPS/W @0.65 V/200 MHz、0.22 μJ/token、3.86–10.91×、4.66–7.71×、4.39–7.10× 均来自正文 Fig. 23.2.6 对应段落；13.93 mm² 与 INT8 来自 arXiv 摘要。
3. 模块数字：22.05×/8.93×、60.2–78.6%、86.8–96.2%、3.91×/1.45×、50% GB/20%/<0.5%、91.10%、6×、2.03× 均来自正文。
4. Fig. 23.2.6 对比表与 Fig. 23.2.7 规格表为位图，当前模型无法读图，未引用其中任何数值。
5. 第 6.3、6.4、6.5、7.2、7.3 节的数值均为本文自造示例并已标【推演】；6.5 节反推的 tile 尺寸为【假设】。
6. "基线"的定义正文未明确，已标【假设】。
7. 论文未给出代码链接；§8 源码部分标为不适用。
8. LA 的核函数形式：正文只提到 identity、ReLU 等可分离核，本文的 O = φ(Q)(Kᵀφ(V)) 为标准写法【推导】，具体归一化方式论文未说明。
-->
