---
title: 端侧编译器论文精读（09）：MCU 上的 Tiny Transformer——MHSA 的 Depth-First Tiling 与 Fused-Weight Self-Attention
date: 2026-12-23 13:00:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, edge-compiler-papers, Depth-First, MCU, Attention, 端侧, 算子融合]
math: true
---

> 论文：Optimizing the Deployment of Tiny Transformers on Low-Power MCUs（Victor J. B. Jung et al., ETH Zürich / University of Bologna，arXiv 2024 年 4 月，v1）· [arXiv:2404.02945](https://arxiv.org/abs/2404.02945) · 全文约 1.1 万词（英文），阅读约 60 分钟。本文基于 arXiv 全文 v1 整理，章节号与原文对应。

## 0. 一句话总结 & 为什么读它

这篇论文把"Depth-First"从 CNN 的层融合（fused-layer）搬进了 Transformer 的注意力块：作者把多头自注意力（Multi-Head Self-Attention, MHSA）里的两个 GEMM 和 softmax 当作一个整体来切分（Depth-First Tiling, DFT），以 $x$ 行 query 为输出驻留单元，从不把 $H\times S\times S$ 的注意力图完整落到内存里，在 ECGFormer 的注意力块上把 L2 内存峰值从 39.0 KB 压到 6.3 KB（6.19×）。另一个贡献是离线的权重融合（Fused-Weight Self-Attention, FWSA）：利用矩阵乘的结合律把 $W_Q W_K^{T}$ 预先算成一个小矩阵，把在线 GEMM 从三次减到两次，在 TR-Former 上把运行时间降到 $1/1.53$，整个注意力块的参数量减少 25%。再配上一套"按算子定制数据布局、消灭转置与拼接"的 INT8 核函数库，在三款商用 MCU 上相对 CMSIS-NN / PULP-NN 把注意力块延迟平均降低 4.80×（GAP9）、1.57×（STM32L4）和 2.43×（STM32H7）。

对端侧编译器 / 算子融合开发者来说，它值得读的原因有三点：第一，它给出了一种**面向注意力算子的 depth-first 切分公式**（原文式 12），可以直接写进编译器的可行性检查；第二，它清楚地回答了"depth-first 在注意力上到底省什么"——省的是内存峰值，而不是延迟（§V-C 明确说 DFT 不改善端到端延迟）；第三，它把 FlashAttention 的思路在**无缓存、显式内存层级**的 MCU 上重新推导了一遍，并且因为采用输出驻留而**不需要在线 softmax**，这对理解 NPU 上 FlashAttention 类算子为什么需要 online softmax、什么时候不需要，是一个很好的对照。

## 1. 背景与问题

### 1.1 Tiny Transformer 的来路

Transformer 已经是自然语言处理、视觉和音频处理的常用骨干，而 TinyML 领域也在把它压缩到 MCU 上。作者的早期工作（Burrello 等，COINS 2021，"A Microcontroller Is All You Need"）第一次在 MCU 上跑通了纯编码器 Tiny Transformer，但论文自己也承认那条路径高度依赖具体模型和平台，没有处理数据切分与调度这两个实用部署绕不开的问题。同一团队后来提出的 EEGFormer、ECGFormer 在各自的时序任务上相对 CNN 对手取得了更好的表现（论文 §IV-G 的说法是三个基准网络中有两个如此）。

一个 Transformer block 由 MHSA 阶段和全连接（Fully-Connected, FC）阶段组成。FC 阶段在 CNN 里已经出现过无数次，优化手段成熟；真正的新东西是 MHSA。用原文符号，$S$ 是序列长度，$E$ 是嵌入维度，$P$ 是每头的投影维度，$H$ 是头数，第一步是把 $X\in\mathbb{R}^{S\times E}$ 投影成 $Q,K,V\in\mathbb{R}^{S\times P}$（每头），然后是

$$\mathrm{Attention}(Q,K,V) \coloneqq \mathrm{Softmax}\!\left(\frac{QK^{T}}{\sqrt{d}}\right)V \tag{原文式 2}$$

原文表 I 给出两个阶段的参数量与乘加（MAC）数：MHSA 阶段 $2SPH(2E+S)$ 次 MAC、FC 阶段 $2S(FE+2F+E)$ 次 MAC（$F$ 为 FFN 隐藏维度）。注意作者特别强调：softmax、转置、拼接、GELU 这些"零 MAC"的算子同样会强烈影响总延迟——这句话是后文核函数库设计的出发点。

### 1.2 前人怎么做，痛在哪

论文 §III 把 MHSA 的优化分成三类：

- **拓扑改写**：线性注意力（核技巧 / 低秩近似）、多查询注意力 MQA 和分组查询注意力 GQA。它们要么掉点，要么在 TinyML 领域还没有被验证；作者明确不去碰传统注意力的数学定义，GQA 核函数也只需从基础核函数派生。
- **软件优化**：FlashAttention / FlashAttention-2 用在线 softmax 与在线归一化打破行依赖，在 GPU 上效果很好；PagedAttention 这类服务系统的 KV 管理与 MCU 无关。作者的判断很直接：这些工作"不能直接搬到边缘端"，但他们**借用了其中分块与融合的思想**，并刻意选择了与 FlashAttention 不同的输出驻留方案（见 §3.3）。
- **硬件加速器**：ELSA 等固定数据流的专用单元，灵活性和成本都不适合当前这一代 MCU。

更具体的痛点来自核函数库这一层。论文表 II 对比了 XNNPACK、CMSIS-NN、PULP-NN 与作者的库（TinyFormer）：CMSIS-NN 与 PULP-NN 都是单库、支持 SIMD 与循环展开，但**都不支持融合的数据重排（fused data marshaling）**，PULP-NN 支持多核而 CMSIS-NN 不支持。Ivanov 等人的 profiling（MLSys 2021）表明数据搬运动作可以占到 Transformer 执行延迟的 20%，而注意力层后面紧跟的转置、reshape、拼接恰好就是纯数据搬运，无法在计算后面隐藏延迟。此外，两个库都没有针对 MHSA 的并行化方案，也没有高效的整数 softmax。

### 1.3 论文要回答的问题

综合起来，这篇论文要回答四个问题：（1）怎样把纯编码器 Tiny Transformer 以**模型无关、平台无关**的方式部署到 ARM 与 RISC-V MCU 上？（2）注意力图的内存峰值能不能通过切分方案消掉？（3）MHSA 的 GEMM 次数和参数量能不能通过离线改写进一步减少？（4）这些优化在真实应用（雷达手势、癫痫检测、心律失常分类）上能带来多少延迟与能量收益？

## 2. 核心思想

论文的核心可以压缩成一句话：**把注意力块当成一个可以"按行吃、按行吐"的算子来切分，并把能离线做的矩阵乘全部挪到离线。** 前半句对应 Depth-First Tiling，后半句对应 Fused-Weight Self-Attention。

FWSA 利用的是矩阵乘的结合律与转置的反序律。记注意力图为 $A$、softmax 为 $\phi$，经典路径是

$$A=\phi\!\left(X\cdot W_Q\cdot\left(X\cdot W_K\right)^{T}\right) \tag{原文式 4}$$

把 $(X W_K)^T = W_K^T X^T$ 代入并重新结合：

$$A=\phi\!\left(X\cdot W_Q\cdot W_K^{T}\cdot X^{T}\right)=\phi\!\left(X\cdot W^{*}\cdot X^{T}\right),\quad W^{*}=W_Q\cdot W_K^{T} \tag{原文式 5、6}$$

$W^*\in\mathbb{R}^{E\times E}$ 在离线阶段算好，当成固定参数存起来；在线阶段只需要先算 $M_2 = X W^*$，再算 $A=\phi(M_2 X^T)$，三次 GEMM变成两次。

DFT 的核心则体现在原文式 12 给出的内存需求公式里。对单个头，DFT 的输入是整头的 $K$、$V$ 以及 $Q$ 的 $x$ 行，输出是 $M_1$ 的 $x$ 行；所需的 L1 内存为

$$\mathrm{Mem}_{\mathrm{DFT}}(x)=(2P+S)\,x+2PS \tag{原文式 12}$$

其中 $Px$ 字节存 $Q$ 的分块、$Sx$ 字节存注意力图的分块、$Px$ 字节存输出的分块，$2PS$ 字节存一整头的 $K$ 和 $V$。当 $x=1$ 都放不下时，退回逐层切分（Layer-Wise Tiling, LWT）。用伪代码把 DFT 的执行顺序写出来（按 §IV-E 与 §IV-F3 的描述整理，非原文伪代码）：

```text
# 单个头、x 行 Q 的 DFT 调度（输出驻留）
输入: Q_h ∈ R^{S×P}, K_h ∈ R^{S×P}, V_h ∈ R^{S×P}, x
输出: M1_h ∈ R^{S×P}
把 K_h、V_h 整体搬入 L1（2PS 字节）
for q_tile in Q_h 按 x 行分块:                 # 外层：沿 S 切 Q
    搬入 Q_tile (x 行, Px 字节)
    A_tile = softmax_rowwise(Q_tile · K_h^T)    # 第一 GEMM + 行 softmax, Sx 字节
    M1_tile = A_tile · V_h                      # 第二 GEMM, 累加在寄存器
    直接写出 M1_tile 到 M1_h                    # 输出驻留，无部分和
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：DFT 把 MHSA 的"两个 GEMM + softmax"视为一个融合组，以 <code>x</code> 行 <code>Q</code> 为单位把整条链路一次算完；注意力图 <code>A</code> 只以 <code>x×S</code> 的分块形式短暂存在，这是它与经典逐层切分最本质的区别。FWSA 则是图改写层面的优化——改的是算子本身，不依赖任何硬件细节。</div>

## 3. 方法拆解

### 3.1 部署工具链总览（§IV-A、§IV-D）

工具链的输入是 PyTorch 模型导出的 ONNX 图。流程依次是：可选的 FWSA 改写节点 → QuantLib 量化与图变换 → 部署框架（带作者的核函数库与 DFT 调度）→ 目标平台上的 C 代码。两个部署后端对应两类硬件：

- **ARM（STM32L4 / STM32H7）**：使用内部工具 DumpO 生成 C 代码，后端核函数可以是 CMSIS-NN，也可以是作者的库。这类处理器有硬件管理的缓存，代码生成不需要显式切分。
- **RISC-V（GAP9）**：GAP 系列没有硬件缓存，数据搬运与切分必须由软件显式管理。作者基于 DORY（Burrello 等，IEEE TC 2021）扩展：DORY 负责多层级的逐层切分、双缓冲 DMA、把搬运藏在计算后面，分块尺寸由带约束的优化和"最大化 L1 利用率"这类手工启发式决定。作者给 DORY 加上了 MHSA、GELU、LayerNorm、softmax 的支持，接入了新核函数库，并加入了 DFT 调度与多跳连分支支持（原版 DORY 只支持一条跳连，能跑 MobileNetV2 但跑不了 SSD）。

论文图 5 对比了两边生成的代码骨架：DumpO 版本就是一句 `kernel(X, Y, params)`；DORY 版本则是 `for i in tiles { DMA_wait; swap; DMA_transfer_async(next tile); Kernel(current); ... }` 的双缓冲循环——这段伪代码值得记住，因为后文解释"为什么 DFT 不省延迟"时要用到它。

### 3.2 FWSA：数学等价性与收益边界（§IV-B）

**等价性**本身在 §2 已经给出：两次矩阵乘被重新结合成一次，没有任何近似。值得注意的是条件 $E$ 很小：在小规模 Transformer 里嵌入维度往往只有几十，所以 $W^*\in\mathbb{R}^{E\times E}$ 是一个很小的矩阵。

**什么时候划算**。作者只比较注意力路径上会变的部分：MHSA 需要 $Q$、$K$ 两次投影（$2HSPE$ 次 MAC）和 $QK^T$（$HS^2P$ 次 MAC）；FWSA 需要 $M_2=XW^*$（$HSE^2$ 次 MAC）和 $M_2X^T$（$HS^2E$ 次 MAC）（原文式 7）。参数量方面，MHSA 存 $W_Q,W_K$（$2HPE$），FWSA 存 $W^*$（$HE^2$）（原文式 8）。令 FWSA 更优，就得到两个不等式（原文式 9、10）：

$$E < P-\frac{S}{2}+\frac{\sqrt{4P^{2}+S^{2}}}{2}\quad(\text{MAC 更少}),\qquad E<2P\quad(\text{参数更少})$$

第一个式子其实就是解二次方程 $E^2+E(S-2P)-SP<0$ 取正根；第二个是 $E^2<2PE$。论文图 4 取 $S=32,P=32,H=8$ 画出了两条曲线：MAC 的交点在 $E=52$，参数的交点在 $E=64$。因此 $E<52$ 时 FWSA 的 MAC 与参数都更少；$52\le E<64$ 时参数更少但 MAC 更多；$E\ge64$ 时 MHSA 更优。

摘要里"参数量减少 25%"怎么来的？按原文表 I 的口径，整个 MHSA 阶段有 $Q,K,V$ 与输出投影四个权重矩阵，每个 $H\times P\times E$，共 $4HPE$；FWSA 把其中两个换成 $W^*$，变成 $H(E^2+2PE)$。当 $E=P$ 时就是 $4HP^2\to3HP^2$，减少 25%（这是本文按原文式 8 与表 I 推算的，论文没有单独写出这个算式）。

**量化怎么处理**。按工具链顺序，FWSA 节点在 QuantLib 之前执行，所以 $W^*$ 是在浮点图上生成、再被 QuantLib 当成普通权重量化。论文没有单独说明 $W^*$ 的量化误差或是否需要重新训练，这一点在 §6 会作为开放问题提到。

### 3.3 MHSA 的 Depth-First Tiling（§IV-E）

先把两种切分方式的定义说清楚。**逐层切分（LWT）**是边缘部署的默认做法：每一层单独切分，中间激活在每层之后整体搬到内存层级的下一层。**Depth-First Tiling（DFT）**则把若干层一起切分，相当于把 LWT 作用在一个"层组"上。作者总结 DFT 相对 LWT 有三个好处：减少到最低层内存的搬运次数；把计算受限与访存受限的核函数配在一起以平衡每个分块的计算通信比；以及最关键的——不需要重建大的中间特征图，从而大幅降低峰值内存。代价是设计空间随可融合层数指数增长，自动搜索很难。

论文的 DFT 方案专为一头 MHSA 设计，灵感来自 FlashAttention，目标是消除重建注意力图 $A$ 带来的内存峰值：

1. **融合范围**：MHSA 的两个 GEMM 和 softmax 一起切分；三个线性投影与最后的输出投影不在此列。
2. **输出驻留**：中间张量强制输出驻留，这样就不需要累加部分输出，也省去了 int32 部分和的存储空间。
3. **分块维度**：沿 $Q$ 的行（即 $S$ 维）切，每块 $x$ 行；$K$、$V$ 整头常驻。
4. **内存公式**：原文式 12（见 §2）。可以用 ECGFormer 验证一下量级：$S=66,P=2$，$x=1$ 时单头只需 $(2\cdot2+66)\cdot1+2\cdot2\cdot66=330$ 字节，整头的 $K,V$ 只有 264 字节；而完整注意力图是 $8\times66\times66=34{,}848$ 字节。差距就是在这里拉开的。

**为什么不需要在线 softmax**。FlashAttention 沿 $K/V$ 分块，一个 $Q$ 行要经过多个 $K/V$ 块才能得到完整的 softmax 分母，所以需要在线最大值与在线求和的 rescaling。这篇论文反过来沿 $Q$ 分块、$K/V$ 常驻，每产生一行 $A$，这一行的所有 $S$ 个分数就都已经齐了，可以直接做普通 softmax。作者在 §III-A2 明确说"我们倾向输出驻留切分而不是 FlashAttention-2 的分块方案，从而免除在线 softmax 与归一化的需要"。

**退回策略**。当 $x=1$ 仍放不下 L1 时，退回 LWT——这意味着 DFT 在编译器里必须是一个带可行性检查的选项，而不是无条件的默认值。

### 3.4 核函数库：用数据布局消灭数据搬运（§IV-F）

核函数库的设计遵循三条准则：（i）尽可能在头数 $H$ 维并行；（ii）输出驻留；（iii）输出张量按顺序产生——最内维的第 $i+1$ 个元素总是紧跟第 $i$ 个元素生成，避免内层循环里额外计算地址。

**线性层的两种实现**（§IV-F2）。图 6 给出两种循环顺序：**权重复用线性层（Weight-Reuse Linear, WRL）**用于从 $X$ 投影 $V$，循环顺序 $H\to P\to S\to E$，输出布局为 $HPS$；**输入复用线性层（Input-Reuse Linear, IRL）**用于 $Q$、$K$，循环顺序 $H\to S\to P\to E$，输出布局为 $HSP$（原文式 13：$\varphi_{IRL}(X,W^T)=O$，$\varphi_{WRL}(X,W^T)=O^T$）。为什么要两种布局？因为后面的 GEMM 对 $Q$、$K$ 与对 $V$ 的读取方式不同：Matmul-Softmax 要求 $Q$、$K$ 的 $P$ 维连续（$HSP$），而 Matmul-4 要求 $V$ 的 $S$ 维连续（$HPS$）。让生产者直接按消费者的顺序输出，转置算子就不存在了。

图 8 给出了 IRL 在 GAP9 上的伪代码：四层循环 $H\to S\to P\to E$，最内层对 $E$ 按 4 展开用 `sdot4` 指令（一条指令 4 次 MAC），并把 $P$ 与 $S$ 各按 2 展开形成 $4\times2=8$ 个累加器。为什么不展开到 16 个累加器？作者解释：那需要 24 个寄存器（16 个输出、4 个输入、4 个权重），GAP9 的 gcc-9.4.0 工具链无法把所有累加器留在寄存器里，溢出到栈反而更慢；减少寄存器又会降低 MAC/load 比。

**矩阵乘的两种实现**（§IV-F3）。**Matmul-Softmax（③）**把 $QK^T$ 与整数 softmax 融合，循环顺序 $S\to H\to S$，$P$ 是归约维；每轮 $H$ 循环产生一行 $A$，立即对这一行做 softmax。**Matmul（④）**计算 $M_1=A\cdot V$，循环顺序 $S\to H\to P$，归约维是 $M_1$ 最内层的 $S$。关键的布局技巧在输出投影上：最后的线性层要沿 $H\times P$ 拼接维归约，于是作者让 ④ 的输出布局为 $SHS$——头与序列长度交错——拼接算子就消失了。最后的线性层按 $S\to E\to H\times P$ 排列，并在最外层的 $S$ 维并行。

**FWSA 核函数**（§IV-F4）由两部分拼成：计算 $M_2$ 的部分从 IRL 派生，循环顺序 $H\to S\to E$，输出 $HSE$ 布局；计算 $A$ 的部分从 Matmul-Softmax 派生，只是归约维从 $P$ 换成 $E$。

**量化与整数算子**（§IV-C）。QuantLib 把 ONNX 图里的算子替换成整数版本，softmax、GELU、LayerNorm 的整数实现取自 I-BERT；所有输出不是 8 位的算子后面加一步再量化，再量化使用 TQT 的对称均匀量化器，缩放因子被约束为 2 的幂（原文式 11），于是可以用移位实现；激活与权重均为 per-tensor 缩放；使用量化感知训练（QAT）——对小模型来说 QAT 是负担得起的。作者也解释了不用 4 位的原因：这些 MCU 没有 4 位 SIMD，只有内存占用的好处，没有执行效率的好处。

### 3.5 三个端到端应用（§IV-G）

| 网络 | 任务 / 数据集 | 序列 $S$ | 嵌入 $E$ | 投影 $P$ | 头数 $H$ | 备注 |
|---|---|---|---|---|---|---|
| TR-Former | 雷达手势识别 / TinyRadar（10K+ 记录、11 类、26 人） | 5 | 32 | 32 | 8 | 3 个 CNN tokenizer 块 + 6 个编码器块 |
| EEGFormer | 癫痫检测 / CHB-MIT | 81 | 32 | 32 | 8 | 2 层 1D 卷积前端，2048 采样点 → 81×32 |
| ECGFormer | 心律失常分类 / MIT-BIH | 66 | 16 | 2 | 8 | 单编码器块，输入 198 采样点 |

这三个网络的形状差异极大——$S$ 从 5 到 81，$P$ 从 2 到 32——正好覆盖了后文"DFT 什么时候有效""FWSA 什么时候有效"的两个边界。

## 4. 实验与结果

### 4.1 实验设置（§V-A）

| 平台 | 核心 | 频率 / 功耗 | 内存 | 测量方法 |
|---|---|---|---|---|
| GAP9 | 9 核 RV32IMC-XpulpV2（4 级顺序单发射，SIMD 8 位），未用 NE16 加速器 | 370 MHz / 50 mW（最快）；230 MHz / 20 mW（最省能） | 每核 L1 128 KB，L2 1.5 MB，两路 DMA | 片上性能计数器测周期；GVSoC 周期精确模拟更大 L1；PPK2 以 100 kHz 采样测功耗；热启动，忽略 L3→L2 权重搬运 |
| STM32H7（NUCLEO-H743ZI2） | Cortex-M7 | 480 MHz / 234 mW | 1 MB RAM + 64 KB 快速数据内存，有 I/D 缓存与 DMA | 硬件计数器测周期，恒定功耗估算能量；权重与激活放 SRAM |
| STM32L4（STM32L476） | Cortex-M4 | 80 MHz / 13.63 mW（§II-B1；表 V 写 10 mW） | 640 KB RAM，2 MB Flash，无缓存 | 同上；常量放 Flash 只读区 |

作者没有纳入带 Helium 扩展的 Cortex-M55/M85（市场尚不普及），也没有纳入 ESP32-C3 这类原生 RV32 单核（性能与能效被 XpulpV2 核全面压过）。

### 4.2 微基准：吞吐随形状与核数的变化（§V-B）

在 GVSoC 上把 L1 放大到能装下全部权重与激活，以单独观察核函数的效率（头数固定为 8，STM32H7 为 1）。两条主要趋势：

- **序列越长效率越低**，原因是 softmax：它不计 MAC，但延迟与 $S$ 成正比。从 $S=16$ 到 $S=128$，softmax 占比在两个平台上都增长 3.3×（图 11）。
- **$E$、$P$ 越大效率越高**：GAP9 上 $S=128$ 时 $E|P=128$ 比 $E|P=16$ 高 4.7×，因为 6 个矩阵乘里有 5 个沿 $P$ 或 $E$ 归约，归约维越长 SIMD 利用率越高；STM32H7 上 $S=64$ 时同样条件下高 1.72×。

与 SotA 库的对比（图 12）：GAP9 上 MHSA、FWSA 核函数的吞吐平均分别是 PULP-NN 实现的 4.04× 与 4.53×；STM32H7 上相对 CMSIS-NN 分别是 3.28× 与 4.45×。

并行扩展（图 13，$S=E=P=64,H=8$）：从 1 核到 8 核，PULP-NN 只加速 2.75×，而作者的 FWSA 与 MHSA 分别达到 7.87× 与 7.84×。作者给出三点解释：（i）自己的核函数在最外层循环并行，同步更少；（ii）PULP-NN 用独立的线性核做 GEMM，各核切在了 softmax 要作用的同一维上，softmax 前必须全员同步、由 CORE 0 串行执行；（iii）自己的方案消除了 PULP-NN 中由 CORE 0 串行执行的数据重排。

### 4.3 端到端性能（§V-C，原文表 III，仅 GAP9）

| 任务 | MACs | 周期 | 370 MHz / 50 mW 延迟 / 能量 | 230 MHz / 20 mW 延迟 / 能量 |
|---|---|---|---|---|
| EEGFormer | 7.35M | 3.33M | 9.42 ms / 460 µJ | 13.76 ms / 310 µJ |
| ECGFormer | 0.97M | 1.15M | 2.85 ms / 120 µJ | 4.28 ms / 90 µJ |
| TR-Former | 6.00M | 1.92M | 5.49 ms / 315 µJ | 8.52 ms / 207 µJ |

端到端只报告了"最佳组合"：EEGFormer 与 TR-Former 用 FWSA，ECGFormer 用 MHSA；**三个网络都没有用 DFT**。原因说得很直白：DFT 只降低 L2 内存峰值，而单个 Transformer 在 GAP9 上 L2 足够大，双缓冲已经把搬运完全藏在计算后面，减少搬运时间不会改善延迟。这是全文最重要的一句"负结果"。

### 4.4 消融：FWSA 与 DFT 各自贡献了什么（§V-D，原文表 IV）

| 任务 | 内存峰值：MHSA+LWT | MHSA+DFT | FWSA+LWT | 周期：MHSA | FWSA | FWSA 的 MAC 变化（按式 7 计算） |
|---|---|---|---|---|---|---|
| EEGFormer | 129.3 KB | 97.1 KB（−24%） | 121.2 KB | 1.07M | 1.01M（−6%） | −11% |
| ECGFormer | 39.0 KB | 6.3 KB（−84%，6.19×） | 38.5 KB | 553K | 569K（+3%） | +30% |
| TR-Former | 34.2 KB | 34.2 KB（0） | 24.9 KB | 52K | 34K（−35%，1.53×） | −23% |

三条结论值得逐条读：

- **DFT 只在注意力图是内存主因时有效**。ECGFormer 的 $S/P=33$，注意力图占了 LWT 峰值的绝大部分，所以 6.19×；EEGFormer 降 24%；TR-Former 的 $S=5$，注意力图只有 200 字节，峰值出现在 Linear V 那一步，DFT 毫无帮助。图 14 进一步显示，DFT 让 EEGFormer 的计算步骤减少了一步（只需重建 $M_1$），峰值从 129 KB 移到 97 KB。
- **FWSA 的收益取决于超参数**。TR-Former 周期减少 35%（$52K\to34K=1.53\times$）；EEGFormer 的 MAC 少了 11% 但周期只少 6%，差值来自 softmax 不计入 MAC；ECGFormer 的 MAC 多了 30% 但周期只多 3%，因为归约维从 $P=2$ 变成 $E=32$，SIMD 与循环展开的效率大幅提高。
- **FWSA 对内存峰值的帮助有限**：只有 TR-Former 下降（34.2 → 24.9 KB），因为 FWSA 不再需要为了生成 $A$ 而保存 $Q$、$K$，但只有当这一步就是内存峰值所在时才有收益。

### 4.5 与 SotA 库的对比（§V-E，原文表 V）

基线的构造方式需要说明：作者用 PULP-NN / CMSIS-NN 的优化线性层核函数，加上额外的循环、数据重排和 I-BERT 的整数 softmax 拼出注意力层。

| 注意力块 | 平台 | 本文最优核 | 周期 | 基线周期 | 延迟比 | 能量（本文 / 基线） | MACs/cycle（本文 / 基线） |
|---|---|---|---|---|---|---|---|
| EEGFormer | GAP9 | FWSA | 1.01M | PULP-NN 5.85M | 5.80× | 136 / 683 µJ | 5.94 / 1.03 |
| EEGFormer | STM32L4 | FWSA | 39.71M | CMSIS-NN 60.17M | 1.52× | 4963.8 / 7521.3 µJ | 0.15 / 0.10 |
| EEGFormer | STM32H7 | FWSA | 13.6M | CMSIS-NN 36.47M | 2.68× | 662.98 / 1777.87 µJ | 0.44 / 0.16 |
| ECGFormer | GAP9 | MHSA | 553K | PULP-NN 3.21M | 5.80× | 62.1 / 316.0 µJ | 0.37 / 0.06 |
| ECGFormer | STM32L4 | MHSA | 3.28M | CMSIS-NN 5.75M | 1.75× | 410 / 718.75 µJ | 0.05 / 0.03 |
| ECGFormer | STM32H7 | MHSA | 1.77M | CMSIS-NN 2.98M | 1.68× | 86.28 / 142.34 µJ | 0.10 / 0.06 |
| TR-Former | GAP9 | FWSA | 34K | PULP-NN 95K | 2.79× | 4.92 / 11.40 µJ | 5.19 / 1.85 |
| TR-Former | STM32L4 | FWSA | 1.18M | CMSIS-NN 1.71M | 1.45× | 147.5 / 213.73 µJ | 0.17 / 0.12 |
| TR-Former | STM32H7 | FWSA | 357K | CMSIS-NN 1.04M | 2.91× | 17.4 / 50.70 µJ | 0.58 / 0.20 |

三个平台上延迟改善的平均值分别是 **4.80×（GAP9）、1.57×（STM32L4）、2.43×（STM32H7）**（延迟比一列是本文按表中周期数算出的，与原文文字一致）。能量方面，GAP9 上最高 5.1×（ECGFormer），ARM 平台上最高 2.9×（STM32H7 上的 TR-Former）。结论段给出的"RISC-V 与 ARM 平台上平均加速 2.94×"是三个平台平均值的再平均。

一个必须指出的口径问题：摘要写"相对 CMSIS-NN（ARM）与 PULP-NN（RISC-V）分别平均降低 4.79× 与 2.0×"，但按表 V 与 §V-E 的文字，4.80× 对应的是 GAP9（基线 PULP-NN），而 1.57× 与 2.43× 的均值 2.0× 才对应 CMSIS-NN——摘要把两个库的名字写反了。本文按表 V 的口径引用。

### 4.6 实验设置的局限

- 只考虑 batch = 1、纯编码器、$S\le 81$ 的小模型；解码器与 KV 缓存场景不在讨论范围内。
- 端到端结果只在 GAP9 上给出，因为只有 GAP9 能同时用上多核并行、FWSA 与 DFT；两块 STM32 只报告了注意力块。
- 基线是作者自己用 SotA 线性核拼出来的，并非库的原生注意力实现（这些库本来就没有）；CMSIS-NN 的数据没有 Helium 加持。
- DFT 的收益只以 L2 内存峰值衡量，没有报告它对 DMA 次数或能耗的独立影响。

## 5. 对端侧编译器 / Depth-First 融合的启示

这一节讨论两件事：这篇论文的 depth-first 切分与经典的行缓冲深度优先（Line-Buffer Depth-First, LBDF）层融合到底是不是一回事；以及把注意力算子按 depth-first 调度，在手机 NPU / Kirin / Ascend 这类图编译器上是否可行、怎么落地。

### 5.1 与经典 LBDF 层融合的异同

先回顾 LBDF（Alwani 等，MICRO 2016，即本文参考文献 [41]）：把相邻的卷积层融合成一个组，中间特征图不再整体落地，而是在层间放一组行缓冲，只保留下一层计算当前输出窗口所需的那几行输入；执行顺序是"深度优先"——为了产出第 $L{+}1$ 层的一个输出窗口，先递归地把第 $L$ 层对应的输入区域算完。它带来的收益与代价都很有代表性：中间特征图的片外流量几乎归零，但权重复用变差（每个窗口都要重新加载一遍卷积核），且层间 PE 并行度下降。

把它与本文的 DFT 逐项对比：

| 维度 | 经典 LBDF 层融合 | 本文的 MHSA DFT |
|---|---|---|
| 融合对象 | 相邻的卷积层（跨层） | 同一注意力块内的两个 GEMM + softmax（跨算子、不跨层） |
| 被消除的中间量 | 层间特征图 | 注意力图 $A\in\mathbb{R}^{H\times S\times S}$ |
| 输出驻留单元 | 下一层的一个输出窗口 / 若干行 | $x$ 行 $Q$ 对应的 $M_1$ |
| 层间缓冲大小 | 由感受野决定（核高 × 宽 × 通道），与 $S$ 无关 | 由 $K$、$V$ 决定：$2PS$ 字节 / 头，随序列长度线性增长 |
| 非线性处理 | ReLU 等逐元素操作，无跨元素依赖 | 行 softmax 有跨元素依赖；靠"整行一次算完"规避在线 softmax |
| 代价 | 权重复用变差、并行度下降 | $K$、$V$ 必须整头常驻；当 $2PS+(2P+S)$ 放不下时退回 LWT |
| 实测收益 | 片外流量 | 内存峰值（最高 6.19×）；延迟无收益 |

相同之处是精神层面的：两者都是"以一个最终输出单元为单位，把它依赖的所有中间计算在片上一口气做完，不落地中间量"，都把"融合组"的边界交给一个内存公式来判定。不同之处则源于注意力的**感受野是全局的**：卷积第 $L{+}1$ 层的一个输出只依赖第 $L$ 层的一个局部窗口，所以行缓冲可以很小；而 $M_1$ 的一行依赖 $A$ 的整行，$A$ 的整行又依赖整头的 $K$，$M_1$ 的累加还要整头的 $V$。这意味着注意力上的 depth-first 调度**不能靠缩小缓冲来换可行性**——缓冲的下限就是整头的 $K$、$V$，能缩的只有 $Q$ 的分块 $x$。这解释了为什么论文的公式是 $(2P+S)x+2PS$：前一半随 $x$ 线性可缩，后一半是常数门槛。

还有一个容易被忽略的差别：LBDF 融合的是"同构"的层（都是卷积），而 DFT 融合的是**计算受限与访存受限异构的算子**（GEMM 与 softmax）——这恰好呼应了论文 §IV-E 列出的 DFT 第二个好处"把计算受限与访存受限的核函数配在一起"。对编译器来说，这意味着融合组的候选不应该只在同类算子里找。

### 5.2 对注意力算子做 depth-first 调度的可行性

这篇论文用一个很小的 MCU 证明了一件事：**注意力的 depth-first 调度是可行的，而且比卷积更"自然"**。原因是注意力的两个 GEMM 本身就是以 $Q$ 的行为独立单位的——$M_1$ 的第 $i$ 行只依赖 $Q$ 的第 $i$ 行、整头 $K$ 和整头 $V$，行与行之间没有任何依赖。只要 $K$、$V$ 能放进片上内存，沿 $Q$ 行做 depth-first 就不需要任何 rescaling。把条件写成一般形式：对一头，需要 $2 S d_{head}$ 字节的 $K$、$V$（$d_{head}=P$）加上 $x$ 行的工作区；对 INT8 的 Tiny Transformer 这是几百字节到几 KB 的事；对 FP16 的长序列模型，$S=4096$、$d_{head}=128$ 时每头约 2 MB，是否可行完全取决于 L1 / L0 的容量——这也正是 FlashAttention 系列"沿 $K/V$ 再切一层、引入在线 softmax"的出发点。

可行性还要分场景看：

- **编码器 / 预填充（prefill）**：$Q$ 有很多行，DFT 沿 $Q$ 切，$K$、$V$ 常驻，每个分块的 $QK^T$ 与 $AV$ 都是规整 GEMM，Cube 利用率好。这是最理想的场景。
- **解码（decode）**：$Q$ 只有 1 行，depth-first 退化为"一行到底"，$K$、$V$ 就是 KV 缓存；此时瓶颈在 $K$、$V$ 的带宽，depth-first 调度本身不是重点，但"不落地注意力图"的性质仍然成立。
- **约束**：$K$、$V$ 放不下时必须沿 $K/V$ 切，就要引入在线 softmax（FlashAttention 路线）；多头并行时每个核至少要装下一头的 $K$、$V$，头数少而核多时还要在 $S$ 维做第二级切分——这正是论文"两种核函数变体"的由来。

### 5.3 可以搬进图编译器 / tiling / 融合 pass 的具体建议

**建议一：把"注意力块融合切分"实现为一个带内存公式的调度选项，而不是融合规则。** 在图编译器里，注意力块通常被拆成 MatMul、Softmax、MatMul 三个算子各自 tiling。可以增加一个"块级调度"决策：当注意力图 $H S^2$ 字节超过某个阈值（例如 L1 的 1/4）且 $2PS+(2P+S)\le$ L1 可用容量时，选择 DFT 调度——以 $x$ 行 $Q$ 为单位，$K$、$V$ 常驻 L1，softmax 作为第一个 MatMul 的逐行 epilogue，第二个 MatMul 的结果直接写最终输出；否则退回逐算子 tiling。论文的式 12 可以直接作为这个 pass 的可行性判据，而且它只在编译期用到 shape 信息，不依赖任何运行时数据。

**建议二：把 FWSA 实现为一个带形状条件的离线图改写 pass。** 判据就是原文式 9、10：$E<2P$ 保证参数更少，$E<P-\frac{S}{2}+\frac{\sqrt{4P^2+S^2}}{2}$ 保证 MAC 更少。对 Tiny Transformer 一类的编码器图，这个 pass 可以把 Q/K 投影合并成一个 $E\times E$ 的 MatMul，减少一次 Cube 调用和一次中间张量的往返。前提条件有两个：其一，它是**训练侧或离线改写**，而不是纯运行时编译——因为 $W^*$ 要重新量化（论文里这一步在 QuantLib 之前完成），更稳妥的做法是改写后做一次 QAT 或至少重新校准缩放因子；其二，它只对 $E$ 远小于 $2P$ 的图有效，对 $E\ge 2P$ 的模型反而更慢，pass 必须带条件而不是默认开启。

**建议三：用"消费者决定布局"的原则重写注意力相关算子的输出布局，消灭 Transpose / Concat。** 论文的做法是：投影 $Q$、$K$ 时输出 $HSP$，投影 $V$ 时输出 $HPS$，第二个 GEMM 输出 $SHS$ 以便输出投影直接沿 $H\times P$ 归约。映射到 NPU 上，就是在 MatMul 的 tiling 阶段为每次 Cube 调用选择输出格式（ND / NZ / 转置），让下一个算子能连续读取，而不需要单独的 Transpose 算子或 Concat 算子。对 Ascend C 的融合算子（例如 `flash_attention_score` 或自定义的 attention 融合算子），这一步体现为：Q/K 投影的结果按 head 分块连续写入、V 的投影结果按序列连续写入，再由同一个 kernel 内的两次 MatMul 分别消费。

**建议四：在并行维度上优先取头维，其次取序列维，并把 softmax 的并行边界对齐到核边界。** 论文的并行扩展实验说明，若各核切在 softmax 的作用维上，softmax 前就需要一次全核同步并交由一个核串行执行（PULP-NN 从 1 核到 8 核只有 2.75×）。把这条经验搬到 NPU 上，就是让每个 AI Core 负责整数个头（或整数个 $Q$ 行块），softmax 在核内逐行完成，核间无需同步；头数少于核数时再在 $S$ 维二级切分。

**建议五：把"内存峰值"作为与延迟并列的调度目标，并让它们各自有明确的触发条件。** 论文最重要的工程结论之一是 DFT 不改善延迟——在双缓冲已经隐藏了搬运的平台上，它只改善内存峰值。编译器的代价模型应该区分两种目标：追求延迟时优先保证 DMA 与计算重叠；追求内存峰值时（例如多个网络共享 SRAM、或论文提到的目标检测场景）优先选择 DFT。对运行时调度器来说，DFT 带来的"每个网络少占 84% 的 L2 峰值"可以直接转化为可并发驻留的网络数量。

## 6. 局限与开放问题

- **DFT 的收益没有体现在延迟与能耗上**。作者只在 GAP9 上以 L2 峰值衡量 DFT；它对 DMA 事务数、L2 带宽竞争、能耗的独立影响没有报告，也没有在 STM32 这类有缓存的平台上验证。
- **FWSA 的量化细节未说明**。$W^*=W_QW_K^T$ 是两个 INT8 矩阵的乘积，动态范围与原始权重不同；论文没有讨论 $W^*$ 的量化误差、是否需要重新做 QAT，以及在 INT8 下等价性是否仍然严格成立。
- **摘要与正文的口径不一致**。4.79× / 2.0× 对应的库名在摘要与表 V 中互换（见 §4.5），读者引用时需注意。
- **规模与范围有限**。$S\le 81$、$E\le 32$ 的纯编码器、batch = 1；DFT 面对长序列时的"整头 $K$、$V$ 常驻"约束没有被讨论；解码器、KV 缓存、GQA 等都没有涉及。
- **基线是拼装的**。PULP-NN / CMSIS-NN 的注意力结果由作者用其线性核 + I-BERT softmax 拼出，不能等同于"库的原生最优实现"。
- **自动搜索仍是开放问题**。作者自己也指出 DFT 的设计空间随融合层数指数增长；本文的 DFT 是针对 MHSA 手工设计的方案，如何让编译器自动找到这样的融合组，仍然没有答案。

## 7. 面试与工作中怎么讲这篇

**Q：这篇论文的"Depth-First Tiling"和 FlashAttention 是一回事吗？**

不是，但目标相同。两者都不把 $S\times S$ 的注意力图落地。FlashAttention 沿 $K/V$ 切块，一个 $Q$ 行要经过多个 $K/V$ 块，所以需要在线 softmax 与 rescaling；这篇论文反过来沿 $Q$ 行切、让 $K/V$ 整头常驻，每行 $A$ 一次算完，直接用普通 softmax。代价是 $K$、$V$ 必须放得下片上内存，放不下就退回逐层切分。

**Q：FWSA 为什么能减少计算？什么时候反而更慢？**

它利用矩阵乘结合律把 $XW_QW_K^TX^T$ 里的 $W_QW_K^T$ 离线算成 $W^*\in\mathbb{R}^{E\times E}$，在线少做一次 GEMM。MAC 更少的条件是 $E<P-\frac{S}{2}+\frac{\sqrt{4P^2+S^2}}{2}$，参数更少的条件是 $E<2P$。当 $E$ 接近或超过 $2P$ 时（论文例子中 $E\ge64$、$P=32$），MHSA 更划算。还有一个微妙点：即便 MAC 变多，如果归约维从很小的 $P$ 变成更大的 $E$，SIMD 效率提升也可能让周期几乎不变——ECGFormer 就是 MAC 多 30% 但周期只多 3%。

**Q：为什么 DFT 在三个网络上的内存峰值降低差别那么大（6.19× / 24% / 0）？**

因为 DFT 消除的是注意力图 $H\times S\times S$。ECGFormer 的 $S=66$、$P=2$，注意力图占了峰值的绝大部分，所以降低 84%；EEGFormer 降 24%；TR-Former 的 $S=5$，注意力图只有 200 字节，峰值出现在 Linear V 这一步，DFT 不起作用。这提醒我们：任何"融合"优化的收益都取决于被消除的中间量是不是真正的瓶颈。

**Q：既然 DFT 不省延迟，为什么还要用它？**

论文的论据是实际系统里经常有多个网络共享同一个 MCU，单个网络的内存峰值决定了能同时驻留多少网络。另外在 L2 较小或 DMA 无法被计算隐藏的平台上，减少搬运本身也可能带来延迟收益——只是论文没有在这类平台上做实验。

**Q：如果把这套方法搬到 NPU 上，最大的障碍是什么？**

首先是 $K$、$V$ 常驻的容量约束：长序列、多头的模型每头 $K$、$V$ 可能达到 MB 级，需要配合沿 $K/V$ 的二级切分与在线 softmax。其次是融合组的边界：论文只融合了两个 GEMM 和 softmax，LayerNorm、残差、FFN 仍逐层执行，若要进一步跨块融合，设计空间会迅速膨胀。最后是 FWSA 的量化：它改变权重的数值分布，需要重新量化或 QAT，因此更适合作为离线图改写而不是运行时 pass。

## 8. 参考资料

- 原文：[arXiv:2404.02945 — Optimizing the Deployment of Tiny Transformers on Low-Power MCUs](https://arxiv.org/abs/2404.02945)
- 开源代码：[pulp-platform/pulp-transformer](https://github.com/pulp-platform/pulp-transformer)
- 量化库：[pulp-platform/QuantLib](https://github.com/pulp-platform/quantlib)
- 前作与关键参考：
  - Burrello et al., [DORY: Automatic End-to-End Deployment of Real-World DNNs on Low-Cost IoT MCUs](https://ieeexplore.ieee.org/document/9387086)，IEEE TC 2021（部署框架）
  - Burrello et al., A Microcontroller Is All You Need: Enabling Transformer Execution on Low-Power IoT Endnodes，IEEE COINS 2021（作者早期的 MCU Transformer 工作）
  - Garofalo et al., [PULP-NN: Accelerating Quantized Neural Networks on Parallel Ultra-Low-Power RISC-V Processors](https://doi.org/10.1098/rsta.2019.0155)，Phil. Trans. R. Soc. A 2020
  - Lai et al., [CMSIS-NN: Efficient Neural Network Kernels for ARM Cortex-M CPUs](https://arxiv.org/abs/1801.06601)，arXiv 2018
  - Dao, [FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning](https://arxiv.org/abs/2307.08691)，ICLR 2024
  - Alwani et al., [Fused-Layer CNN Accelerators](https://doi.org/10.1109/MICRO.2016.7783725)，MICRO 2016（depth-first 层融合的经典工作，本文参考文献 [41]）
  - Mei et al., [DeFiNES: Enabling Fast Exploration of the Depth-First Scheduling Space for DNN Accelerators Through Analytical Modeling](https://doi.org/10.1109/HPCA57046.2023.00057)，HPCA 2023
  - Kim et al., [I-BERT: Integer-Only BERT Quantization](https://arxiv.org/abs/2104.10437)，ICML 2021（整数 softmax / GELU / LayerNorm）
  - Jain et al., Trained Quantization Thresholds for Accurate and Efficient Fixed-Point Inference of Deep Neural Networks，MLSys 2020（TQT 量化器）
  - Ivanov et al., [Data Movement Is All You Need: A Case Study on Optimizing Transformers](https://arxiv.org/abs/2007.00072)，MLSys 2021（数据搬运算子占 Transformer 延迟 20%）
  - Busia et al., [EEGformer: Reducing False Alarms in Wearable Seizure Detection with a Compact Transformer Model for MCUs](https://arxiv.org/abs/2309.13522)，IEEE BioCAS 2024
  - Busia et al., [A Noisy Beat Is Worth 16 Words: A Tiny Transformer for Low-Power Arrhythmia Classification on Microcontrollers](https://arxiv.org/abs/2402.10748)，arXiv 2024

<!-- 事实核对记录
1. 6.19× 内存峰值降低：来自 §V-D 与原文表 IV，ECGFormer 注意力块（S=66, E=16, P=2, H=8）在 GAP9 上的 L2 内存峰值 39.0 KB → 6.3 KB；EEGFormer 为 129.3 KB → 97.1 KB（−24%），TR-Former 无变化（34.2 KB）。端到端实验（§V-C）未使用 DFT，因 GAP9 的 L2 足够大且 DFT 不改善延迟。
2. FWSA 1.53× 运行时间：表 IV 中 TR-Former 注意力块周期 52K → 34K（本文计算 52/34 ≈ 1.53）；EEGFormer 1.07M → 1.01M（−6%），ECGFormer 553K → 569K（+3%）。"参数减少 25%" 出自摘要与 §I 贡献列表；"4HPE → H(E²+2PE)，E=P 时减少 25%" 为本文按原文式 8 与表 I 推算，论文未写出该算式。
3. 4.79× / 2.0×：出自摘要；摘要标注的对应库名（CMSIS-NN 4.79×、PULP-NN 2.0×）与表 V / §V-E（GAP9 对 PULP-NN 平均 4.80×，STM32L4/H7 对 CMSIS-NN 平均 1.57× / 2.43×，二者均值 2.0×）不一致，正文已按表 V 口径引用并说明。
4. 式 9、10 的推导（解二次方程、E<2P）为本文根据原文式 7、8 复算；E=52 / E=64 两个交点来自 §IV-B 与图 4 说明。
5. 表 V 中的"延迟比"一列由本文按原文周期数计算（如 5.85M/1.01M ≈ 5.80×），与 §V-E 文字给出的 5.80×、1.73×、2.91× 一致。
6. STM32L4 功耗：§II-B1 正文写 13.63 mW，表 V 写 10 mW / 80 MHz，正文两处均已标注。
7. 平台参数（GAP9 每核 L1 128 KB、L2 1.5 MB、9 核 + NE16；STM32H7 1 MB RAM + 64 KB 数据内存、480 MHz / 234 mW；STM32L4 640 KB RAM / 2 MB Flash、80 MHz）来自 §II-B。STM32H7 "64 kB" 为原文表述，未与芯片手册核对。
8. 并行扩展数据（PULP-NN 2.75×，FWSA 7.87×，MHSA 7.84×）与吞吐对比（GAP9 4.04× / 4.53×，STM32H7 3.28× / 4.45×）来自 §V-B1、§V-B2。
9. §2 中的 DFT 伪代码为本文根据 §IV-E 与 §IV-F3 的文字描述整理，原文未给出该伪代码。
10. 参考资料中的部分外部链接（DORY、Alwani、DeFiNES、EEGformer 等）为公开资料链接，未逐一抓取核验。
-->
