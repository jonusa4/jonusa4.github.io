---
title: AI Infra 论文精读（10）：FlexViT——FPGA 上混合 ViT 的 Depth-First Tiling 与双模数据流
date: 2026-12-23 13:30:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, ViT, FPGA, 端侧, 算子融合]
math: true
mermaid: true
---

> 论文：FlexViT: A Flexible FPGA-based Accelerator for Edge Vision Transformers（Hubert Dymarkowski, Xingjian Fu, Rappy Saha, Jude Haris, José Cano / School of Computing Science, University of Glasgow，arXiv 2026-06）· [arXiv:2606.31938](https://arxiv.org/abs/2606.31938) · [代码](https://github.com/gicLAB/FlexViT) · 本文约 1.2 万字，阅读约 35 分钟。覆盖范围：arXiv 全文 v1（§I–§VII、Table I–V、Algorithm 1、Figure 1–3；该版本没有附录）；另外阅读了 GitHub 仓库中 `src/src/secda_delegates/vit_delegate/v9/` 下的调度器、PE 与主机驱动源码，用于 §6 的搬运量公式与 §8 的实现分析。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | FlexViT: A Flexible FPGA-based Accelerator for Edge Vision Transformers |
| 作者与机构 | Hubert Dymarkowski、Xingjian Fu、Rappy Saha、Jude Haris、José Cano；School of Computing Science, University of Glasgow, Scotland, UK |
| 发表时间、会议或期刊 | arXiv v1，2026-06-30（cs.AR）；论文正文未标注会议 |
| 原文与官方代码链接 | [arXiv:2606.31938](https://arxiv.org/abs/2606.31938)；[github.com/gicLAB/FlexViT](https://github.com/gicLAB/FlexViT) |
| 研究领域 | 端侧 FPGA 加速器、ViT 推理、软硬件协同设计 |
| 研究对象及硬件平台 | 标准 ViT（ViT-T、DeiT-T、Swin-T）与混合 ViT（MobileViT-S、EfficientViT-b1）的 INT8 FC/CONV 层；PYNQ-Z2 开发板（AMD Zynq-7000 SoC：ARM Cortex-A9 + FPGA fabric），综合时钟 200 MHz |
| 阅读难度与前置知识 | 中等。需要：GEMM 分块与数据流（weight-stationary / output-stationary）、im2col、INT8 量化与重定标、FPGA 的 BRAM/DSP 资源模型、AXI-Stream/DMA 基本概念 |
| 复现条件 | PYNQ-Z2 板卡、SECDA-TFLite 工具链、Xilinx HLS/Vivado（论文未说明具体版本）；官方仓库包含 5 个 INT8 TFLite 模型、已综合的 bitstream（.bit/.hwh）与 SystemC 加速器源码 |

**一句话总结**：FlexViT 把 ViT 里的 FC 层和 CONV 层统一成一个 INT8 GEMM 引擎，用"按层在两种数据流之间切换"解决形状差异，用"归约维 K 不切分、单趟累加"消灭片外部分和（partial sum），在一块低端 FPGA 上实测得到算子级 2.74× 、端到端 1.40× 的加速。

**问题、发现、方案、效果、限制**【原文】：ViT 在边缘设备上的困难不只是计算量大，更在于现代"混合 ViT"同时包含 FC 与 CONV，张量形状差异极大，而既有 FPGA 加速器要么只支持 FC 主导的标准 ViT，要么只支持某一种混合架构，且多数依赖高端 FPGA 的大片上缓存（§I、Table I）。作者发现三件事可以利用：（1）CONV 经 im2col 后与 FC 一样是 GEMM，因此一个引擎就够；（2）GEMM 的行数 $N$ 与列数 $M$ 谁大谁小因层而异，所以"广播谁、切分谁"应当在运行时按层选择；（3）绝大多数层的归约深度 $K$ 不超过 1024，只要片上缓冲能装下一个 tile 的完整 $K$ 深度，部分和就可以全程留在寄存器里，不需要写回 DRAM。据此他们提出了统一的 GEMM 引擎 + 双模数据流（Input-Broadcast / Weight-Broadcast）+ depth-first tiling（单趟累加），在 PYNQ-Z2 上对 5 个 ViT 模型做了实测：加速器执行的 FC/CONV 层加速 1.77×–2.74×，端到端加速 1.24×–1.40×，资源占用 BRAM 83.9%、DSP 71.8%、LUT 69.3%，整板功耗 2.19–2.29 W（§V）。限制也很清楚：Softmax、LayerNorm、reshape 等"Other"算子仍留在 CPU 上，在混合 ViT 上它们占了一半以上时间，所以端到端收益被 Amdahl 定律压制（§V-B1）；执行模型仍是逐层（layer-by-layer）的，作者在结论里把"缓解内存瓶颈的系统级优化"列为未来工作。

**全文阅读地图**：背景（§II：标准 ViT / 混合 ViT / 端侧加速器与 SECDA-TFLite）→ 瓶颈（§III：层异构、维度差异、资源受限，Table II 给出 CPU 上 FC/CONV/Other 的耗时占比）→ 核心洞察（§III-A 统一 GEMM；§III-B 双模数据流与 Algorithm 1；§III-C 单趟累加与缓冲深度 $T_K=1024$）→ 硬件实现（§IV：Scheduler、ReadInp/ReadWgt/ReadBias、GEMM Engine、PPU，Table III 给出架构参数）→ 实验（§V：Table IV 模型、Table V 延迟能耗、Figure 3 资源）→ 相关工作（§VI）→ 结论（§VII）。

## 3. 背景知识与技术演进

### 3.1 技术演进：从 CPU 到统一 GEMM 引擎

**第一代：直接在 CPU 上跑**。最原始的做法是把 INT8 量化的 TFLite 模型交给带 NEON SIMD 的 ARM 核执行。当时采用它的原因很朴素——不需要任何硬件开发，模型转换完就能部署。它的计算流程是逐算子顺序执行：每个算子从 DDR 读入全部输入和权重，算完把输出写回 DDR。对于 ViT 这种参数量大的模型，复杂度是 $O(\text{MACs})$ 的计算与 $O(\text{参数量}+\text{激活量})$ 的访存，而 Cortex-A9 这类核的有效算力只有约 1 GMAC/s 量级（【推演】由 Table V 反推：ViT-T 的 FC+CONV 约 1.07 GMAC 用了 0.94 s），所以 ViT-T 要 2.04 s、Swin-T 要 7.67 s（Table V）。

**第二代：面向 FC 主导 ViT 的 FPGA 加速器**。这类工作（论文 §VI 提到的 Auto-ViT-Acc、VAQF、ME-ViT、ViA、ViTA 等）把注意力块里的矩阵乘映射成脉动阵列或向量 MAC，配合混合量化、token 剪枝/合并来减少计算。它们的数据流大多是固定的——典型的是 weight-stationary 或 output-stationary——并在片上放入较大的权重/激活缓冲。这些方案解决了"FC 层算得慢"的问题，但遗留了两个问题：一是只能处理 FC（或某个特定模型）这一种计算模式；二是为容纳大缓冲，往往需要 ZCU102、Alveo U50 等高端 FPGA，功耗 18–39 W（§V-C）。

**规模与架构变化带来的瓶颈**。MobileViT、EfficientViT 这类混合 ViT 专门为端侧设计：用卷积提取局部特征，用轻量 transformer 块提取全局信息（§II-B）。它们的计算图里 CONV 与 FC 并存，而且形状差异极大——EfficientViT 的序列长度从 stem 的 12,000 个 token 跌到后面阶段的 49 个，通道数从 MobileViT 早期的 16 到 EfficientViT 的 1536（§III-B）。CONV 经 im2col 之后变成"又高又瘦"的矩阵：空间维 $N$ 很大而通道维 $M$ 很窄。固定数据流在这种形状上会出现两种浪费：一部分核心没活干（利用率低），以及为对齐 tile 而做的 padding 带来无效搬运。

**第三代：混合 ViT 专用加速器**。Shao et al.（ISCAS 2024）和 M2ViT（TVLSI 2025）分别针对 EfficientViT 设计了专用加速器，但它们运行在 ZCU102 上，逻辑资源是 PYNQ-Z2 的 10 倍以上；Shao et al. 的 DSP 利用率 40.6% 也对应 1000 多个 DSP，接近 PYNQ-Z2 总量的 5 倍（§V-C）。另外 ViTA 的吞吐是由综合结果估算的而非实机运行（§V-C）。

**本文的位置**：FlexViT 选择在"低端 FPGA + 实测端到端"这个约束下做通用性——不追求某个算子的极致效率，而是用一个可重构的 GEMM 引擎覆盖所有 FC/CONV 层，用按层切换的数据流适应形状差异，用小缓冲下的单趟累加避免部分和回写。它属于"以灵活性换通用性、以软硬件分工换简洁性"的一类设计。

### 3.2 关键前置概念

**ViT 块就是四个 GEMM**【推导】。一个标准 transformer 块包含 $Q,K,V$ 投影、输出投影和两层 MLP，它们全是矩阵乘。以 ViT-T（patch 16、输入 $224\times224$、宽度 $D=192$、12 层）为例，$224/16=14$，所以有 $14\times14=196$ 个 patch，加上 1 个 class token 共 197 个 token，即 $N=197$。四组 GEMM 的 $(N, M, K)$ 分别是：QKV 投影 $(197, 576, 192)$、输出投影 $(197, 192, 192)$、MLP 第一层 $(197, 768, 192)$、MLP 第二层 $(197, 192, 768)$。论文 §III-B 正是用 $(N, M, K)$ 三个维度描述每个被卸载的层：$N$ 是输入行数（通常来自空间 patch），$M$ 是输出列数（滤波器或神经元个数），$K$ 是归约维。

**im2col：把卷积展开成矩阵乘**。直观例子（一维）：输入序列 $[1,2,3,4]$，卷积核 $[a,b]$，步长 1，直接卷积得到三个输出 $[a+2b,\ 2a+3b,\ 3a+4b]$。im2col 把每个窗口拉成一列，得到矩阵 $\begin{bmatrix}1&2&3\\2&3&4\end{bmatrix}$（$K=2$ 行，$N=3$ 列），再与核向量 $[a,b]$ 做矩阵乘，结果完全相同。对二维卷积，$N=H_{out}\cdot W_{out}$，$K=C_{in}\cdot k_h\cdot k_w$，$M=C_{out}$。代价是输入被复制了 $k_h\cdot k_w$ 份（3×3 卷积是 9 份）。

**GEMM 分块与"广播 / 切分"**。一个 $N\times M$ 的输出通常被切成 $T_N\times T_M$ 的 tile。每算一个 tile 需要一个 $T_N\times K$ 的输入子块和一个 $T_M\times K$ 的权重子块。当有 $C$ 个并行核心时，有两种分法：让所有核心共用同一个输入子块、各拿不同的权重子块（输入"广播"、权重"切分"），或反过来。前者让输入被复用 $C$ 次，后者让权重被复用 $C$ 次。经典数据流分类（weight-stationary、output-stationary 等）描述的是"哪个操作数在 PE 阵列里保持不动"，而 FlexViT 的双模讲的是"哪个操作数在核心之间广播"，两者正交。

**部分和与归约维切分**。每个输出元素是长度为 $K$ 的点积。如果片上缓冲装不下整个 $T_N\times K$ 的输入子块，就必须把 $K$ 切成几段，分段累加，中间结果（部分和）得先写到某处再读回来继续累加。若写回 DDR，每次额外 pass 每个输出就多 8 B 的往返（写 4 B + 读 4 B），而最终输出本身只有 1 B。

**INT8 量化与重定标**。INT8 矩阵乘的累加值需要乘一个缩放因子并 saturate 到 int8：$y=\mathrm{clip}(\mathrm{round}(S\cdot \mathrm{acc}+b))$。TFLite 里这个缩放用定点乘法加右移实现，$S\approx M\cdot2^{-n}$（§IV-D）；FC 层用 per-tensor 缩放，CONV 层用 per-channel 缩放（§IV-D）。当输入、权重都带零点（zero-point）时，还要减去 $\sum a$、$\sum w$ 相关的修正项——这就是论文里说的"quantization offsets（zero-point correction terms）"（§IV-B）。

**SECDA-TFLite 与 delegate**【原文】。SECDA-TFLite 是基于 SECDA 方法论的 DNN 加速器开发工具包，利用 TFLite 的 delegate 机制把模型的一部分或全部交给自定义硬件执行（§II-C）。它的好处是能在真实模型图与运行时形状上做端到端评测，这对分析混合 ViT 的不规则维度很关键。

**FPGA 的三类资源与"每周期多少次乘加"**【推演】。读这篇论文需要知道 FPGA 为什么要在 DSP、LUT、BRAM 之间做取舍。DSP 是硬化的乘加单元，Zynq-7000 的一个 DSP48E1 每周期可以完成一次 8×8 的乘法（或 25×18 的更大位宽），但数量少（Zynq-7020 共 220 个）；LUT 是通用查找表，数量多（53,200 个），但用 LUT 拼一个 8×8 乘法器大约要消耗上百个 LUT，所以"把一部分乘法放到 LUT"是在用面积换 DSP；BRAM 是片上存储块（每块 36 Kb，共 140 块），容量决定 tile 能开多大、归约维能不能不切分。FlexViT 的选择是：PE 每周期做 $3\times4\times16=192$ 次乘加，其中一半走 DSP、一半走 LUT（源码 `PE.sc.h`），最终 DSP 用了 158 个（71.8%），LUT 用了约 36,900 个（69.3%），BRAM 用了约 118 块（83.9%）。这个分配解释了为什么论文反复强调"在 PYNQ-Z2 的约束下"——换成有 2,760 个 DSP 的 ZCU102，根本不需要这类拆分。

**GEMM 的 padding 利用率**。把维度补齐到 tile 的倍数会让部分计算结果被丢弃。定义核心利用率 $\eta=\dfrac{N M}{\tilde N_{pad}\tilde M_{pad}}$，其中 Input-Broadcast 模式下 $\tilde N_{pad}=T_N\lceil N/T_N\rceil$、$\tilde M_{pad}=C T_M\lceil M/(C T_M)\rceil$，Weight-Broadcast 模式下两者互换。以 ViT-T 的 QKV 层为例：Input-Broadcast 的 $\eta=197\times576/(256\times576)=77\%$，Weight-Broadcast 的 $\eta=197\times576/(384\times576)=51\%$；对 §4 那个 $65{,}536\times32$ 的卷积，Input-Broadcast 的 $\eta=32/192=17\%$，Weight-Broadcast 的 $\eta\approx99.8\%$。利用率与 §6.3 的搬运量公式从两个角度刻画了同一件事：被切分的维度若远小于 $C T$，浪费就大。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| CPU-only（NEON，INT8 TFLite） | 逐算子软件执行 | 零硬件开发，精度即模型精度 | ViT-T 2.04 s、Swin-T 7.67 s（Table V） | 把占大头的 FC/CONV 卸载到 FPGA |
| FC 专用 ViT 加速器（ViTA、ViA、Auto-ViT-Acc 等） | 固定数据流 + 量化/剪枝 | FC 层效率高 | 不支持 CONV；部分工作只报估算值 | 统一 GEMM 引擎，CONV 经 im2col 后同样执行 |
| 混合 ViT 专用加速器（Shao et al.、M2ViT） | 针对单一混合架构定制 | 该架构上效率高 | 依赖 ZCU102 等高端 FPGA；泛化性差 | 以 PYNQ-Z2 为目标， $C=3$ 核、$64\times64$ tile、$T_K=1024$ |
| FlexViT | 统一 GEMM + 双模数据流 + 单趟累加 | 同时支持标准/混合 ViT，实测端到端，开源 | "Other"算子留在 CPU；逐层执行；无各创新的消融实验 | — |

## 4. 问题定义与瓶颈分析

**输入、输出与目标**【原文】。输入是转换为全 INT8 TFLite 格式的 ViT 模型（Table IV：ViT-T 5.7 M 参数、DeiT-T 5.7 M、Swin-T 28 M、MobileViT-S 5.6 M、EfficientViT-b1 9.1 M；输入分辨率 $224\times224$ 或 $256\times256$）。输出是与 CPU 执行一致的推理结果（余弦相似度 > 99%，§V-A）。目标是降低端侧推理的端到端延迟，并维持或改善每次推理的能量；评价指标是资源利用率、端到端延迟、每次推理平均能量（§V-A）。

**约束与假设**。硬约束是 PYNQ-Z2 的 FPGA 资源：Zynq-7020 有 220 个 DSP、140 个 36 Kb BRAM、53,200 个 LUT（【推导】器件公开手册数据；论文只给出利用率百分比）。隐含假设有三条：（1）Softmax、LayerNorm、reshape 等非线性或形状类算子不在 FPGA 上执行，由 CPU 负责（§III-A）；（2）CONV 的 im2col 在 CPU 上完成（§III-A）；（3）被卸载层的归约深度 $K$ 大多不超过 1024（§III-C）。

**根因 vs 表象**。表象是"ViT 在 PYNQ-Z2 上跑得慢"。拆开看，根因有三个，分别对应论文 §III 的三小节：

1. **层异构**（§III-A）：Table II 显示，ViT-T/DeiT-T 有 45.14% 的时间在 FC、CONV 仅 1.22%；MobileViT-S 则是 FC 16.20%、CONV 29.93%；EfficientViT-b1 几乎没有 FC（0.54%），CONV 占 40.29%。一个只擅长 FC 的加速器在 EfficientViT 上几乎派不上用场。
2. **维度差异**（§III-B）：同一模型内部，$N$ 从 12,000 掉到 49，通道从 16 到 1536。CONV 层经 im2col 后是"高而瘦"的矩阵，固定 weight-stationary 数据流在这种形状上要么核心闲置，要么带宽被浪费。
3. **资源受限**（§III-C）：BRAM 有限就意味着不能靠"把所有东西都放片上"来回避部分和问题；如果 tile 的 $K$ 深度超过缓冲，就必须回写 32 位部分和到主存。

**最小定量例子**【推演】。考虑 MobileViT-S 早期的一个 3×3 卷积（输入 16 通道、输出 32 通道、特征图 $256\times256$）：im2col 后 $N=65{,}536$、$K=144$、$M=32$。如果固定使用"输入广播、权重切分"的模式（每个核心每次处理 64 列，3 个核心共 192 列），那么 $M=32$ 只占 192 列中的 1/6，每个 tile 步有 5/6 的权重加载与输出计算是 padding 造成的浪费。用 §6 推导的公式计算，这一层的片外搬运约 53.2 MB；换成"权重广播、输入切分"则只需 14.2 MB，相差 3.7 倍。这个例子说明：数据流不能静态固定，必须按层选择。

**为什么现有方案不能直接解决**。高端 FPGA 方案靠大缓冲掩盖了形状问题（§V-C 指出它们"容纳大得多的片上缓冲，减少了片外流量"）；FC 专用方案则根本不处理 CONV。要在 PYNQ-Z2 上同时覆盖五类模型，必须同时解决"算什么"（统一 GEMM）、"怎么分"（双模数据流）和"放哪里"（单趟累加）三个问题。

## 5. 核心洞察与创新点

FlexViT 有三项创新，下面逐项回答七个问题：观察到什么？为什么可利用？改变了哪一步？收益来自哪种机制？代价是什么？去掉会怎样？属于新思想、组合还是工程贡献？

### 5.1 创新一：FC 与 CONV 统一到一个 GEMM 引擎

- **观察**：CONV 经 im2col 后就是矩阵乘，FC 本来就是矩阵乘（§III-A）。
- **为什么可利用**：两者的算术结构相同，差别只在操作数如何从内存中取出。
- **改变了哪一步**：不再为 CONV 和 FC 分别设计计算单元，而是在自定义 TFLite delegate 拦截到算子时，先在 CPU 上做 im2col，再把两者都交给同一个 GEMM 引擎（Input × Weights + Bias）。
- **收益机制**：不是减少计算或搬运，而是减少硬件种类——一份 DSP/BRAM 被所有层共享，避免为某一类层专门留资源却在其他层闲置。
- **代价**：im2col 让输入膨胀 $k_h\cdot k_w$ 倍，并且这一步在 CPU 上做；论文没有量化这部分开销（【推演】见 §11）。
- **去掉会怎样**【推演】：需要独立的卷积引擎，逻辑与 BRAM 占用上升，在 PYNQ-Z2 上很可能放不下 $C=3$ 个核心。
- **归类**【推导】：这是"已有技术（im2col、GEMM 引擎）的新组合"，本身不是新算术；价值在于把它放进 delegate 并与后面的双模数据流配合。

### 5.2 创新二：按层切换的双模数据流

- **观察**：有的层宽（$M$ 大，如 QKV 投影），有的层高（$N$ 大，如混合模型的早期卷积）（§III-B）。
- **为什么可利用**：GEMM 的两个操作数在 tile 级别对称——把谁广播、把谁切分，只影响缓冲的管理与路由，不影响算术数据通路（§IV-B、§IV-C）。
- **改变了哪一步**：传统加速器在综合时固定一种数据流；FlexViT 让主机驱动在每层启动前选择模式（Algorithm 1），硬件调度器据此改变 tile 的遍历顺序和操作数的广播方式（§IV-A）。
- **收益机制**：提高利用率（减少 padding 浪费的核心周期）和减少搬运（把需要重复读取的操作数换成更小的那个）。
- **代价**：调度器需要动态控制逻辑（LUT 占用的一部分来自此，§V-B2）；主机需要做搬运量估算。
- **去掉会怎样**【推演】：回到固定数据流，在"高而瘦"的 CONV 上搬运量增加数倍（§4 的例子是 3.7 倍）。
- **归类**【推导】：这是本文最有特色的部分，属于"已知的数据流思想 + 运行时选择"的组合创新。

两种模式的具体定义【原文】（§III-B，记号见 Table III）：

- **Input-Broadcast（输入广播、权重切分）**：当 $\tilde M\ge C T_M$，或该调度的估计 DMA 流量更低时使用。外循环沿 $\tilde N$ 以 $T_N$ 为步长前进，一个输入 tile 加载一次并广播给所有核心；内循环沿 $\tilde M$ 以 $C T_M$ 为步长前进，每个核心拿到不同的权重 tile。最大化激活复用，适合 FC 主导的层。
- **Weight-Broadcast（权重广播、输入切分）**：当层太窄以致 Input-Broadcast 无法让所有核心在输出宽度方向忙起来，或该调度流量更低时使用。外循环沿 $\tilde M$ 以 $T_M$ 前进，一个权重 tile 广播给所有核心；内循环沿 $\tilde N$ 以 $C T_N$ 前进，每个核心拿不同的输入 tile。适合空间范围大的 CONV。

### 5.3 创新三："depth-first tiling"——归约维 K 单趟累加

这一项需要先做命名辨析。**【原文】**摘要与 §I 把它描述为"depth-first tiling strategy that completes accumulation in a single pass, eliminating off-chip partial-sum transfers"；§III-C 进一步说明：固定每个核心的执行粒度，把片上输入/权重缓冲的深度定为 $T_K$，使其能装下一个 tile 的完整深度，PE 在本地寄存器里累加完整个点积，因此"从不把 32 位部分和写入主存，只写最终的量化 8 位值"。

**【推导】**从循环变换的角度看，它做的是：**不切分归约维 $K$**。tile 大小为 $T_N\times T_M$，要求 $K\le T_K$，于是 $K$ 循环完整地留在一个输出 tile 的计算内部，累加器 output-stationary 地驻留在寄存器里，直到点积结束才做一次量化输出。这和经典的"depth-first"层间融合（如 LoopTree、LBDF 一类工作，先算完一个 tile 在所有层上的结果再转向下一个 tile）**不是同一件事**：前者说的是单层 GEMM 内部归约维的遍历方式，后者说的是跨层的 tile 遍历顺序。两者是正交的——一个 GEMM 引擎完全可以既做 $K$ 单趟累加，又被嵌在一个跨层 depth-first 的调度里。本系列把 FlexViT 归入"Depth-First 融合"分类，是因为它讨论的"单趟累加消除中间结果回写"与层间融合要解决的问题（中间张量落 DDR）在机制上同源，但读者不应把它误解为跨层融合。

- **观察**：四个模型（ViT、DeiT、Swin、MobileViT）的所有层、EfficientViT 的 44 个骨干层的 $K$ 都不超过 1024，只有 EfficientViT 最后一个分类层 $K=1536$ 超出（§III-C）。
- **为什么可利用**：$64\times1024$ 的 INT8 子块只有 64 KB，三个核心的输入与权重缓冲加起来仍在 PYNQ-Z2 的 BRAM 预算内（Table III、§V-B2）。
- **改变了哪一步**：传统做法会为通用性把 $K$ 切成固定深度并支持部分和回写；FlexViT 把缓冲深度直接定为 1024，使 4/5 的模型完全不需要沿 $K$ 分块。
- **收益机制**：减少搬运（省掉 4 B/输出/pass 的部分和写读）和减少控制复杂度（不需要多 pass 的读写同步）。
- **代价**：缓冲按最大深度分配，BRAM 占用高达 83.9%；对 $K>1024$ 的层仍需回写。
- **去掉会怎样**【推演】：若 $T_K$ 取更小（例如 256），ViT-T 的 MLP 第二层（$K=768$）就要 3 个 pass，每个输出额外 $2\times8=16$ B 的片外往返。
- **归类**【推导】：这是"把 output-stationary 数据流做到极致"的工程贡献，而不是新的分块理论。

### 5.4 新旧方案对照与数据流图

| 维度 | 固定数据流的 FC 专用加速器 | FlexViT |
|---|---|---|
| 支持的算子 | FC（或特定模型的算子） | FC + CONV（im2col 后统一为 GEMM） |
| 数据流 | 综合时固定 | 每层由 Algorithm 1 在 Input-Broadcast / Weight-Broadcast 间选择 |
| 核心间操作数 | 固定广播某一操作数 | 按模式决定广播输入或权重 |
| 归约维处理 | 常切分并支持部分和回写 | $T_K=1024$ 单趟累加，部分和只在寄存器中 |
| 非线性算子 | 视设计而定 | 全部留在 CPU |
| 评测方式 | 部分为估算 | PYNQ-Z2 实测，100 次取平均 |

下面用 ASCII 画出两种模式在一个 $3\times3$ 个 tile 的输出矩阵上的遍历顺序（$C=2$，每个 tile 为 $T_N\times T_M$，一个 tile 步覆盖 $C$ 个 tile）：

```text
Input-Broadcast（输入广播）              Weight-Broadcast（权重广播）
外循环沿 N，内循环沿 M，每次推进 C·T_M 列     外循环沿 M，内循环沿 N，每次推进 C·T_N 行
M:  0   1   2                            M:  0   1   2
N ┌───┬───┬───┐                        N ┌───┬───┬───┐
0 │ 1 │ 1 │ 2 │ ← 行块 0 加载一次输入    0 │ 1 │ 2 │ 3 │ ← 列块 0 加载一次权重
  ├───┼───┼───┤                          ├───┼───┼───┤
0'│ 1 │ 1 │ 2 │   （核心 0/1 分别拿      1 │ 1 │ 2 │ 3 │
  ├───┼───┼───┤     权重块 0,1 然后块 2）  ├───┼───┼───┤
2 │ 3 │ 3 │ 4 │ ← 行块 1 重新加载输入    1'│ 1 │ 2 │ 3 │   （核心 0/1 分别拿
  └───┴───┴───┘                          └───┴───┴───┘     输入块 0,1 然后块 2）
```

图中数字是 tile 步的序号。Input-Broadcast 下每个行块的输入只加载一次，权重被重新读取 $\lceil \tilde N/T_N\rceil$ 次；Weight-Broadcast 相反。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：FlexViT 的三项创新分别回答"算什么"（统一 GEMM）、"怎么分"（双模数据流）、"放哪里"（$K$ 单趟累加）。其中"depth-first tiling"指的是归约维 $K$ 不切分、部分和驻留寄存器，与跨层的 depth-first 层间融合正交。</div>

**图 A（§5）：FlexViT 整体机制——主机侧 delegate 做 im2col / padding / 选模式，FPGA 侧一个 GEMM 引擎三个核心分 tile 计算，部分和不出片**

```mermaid
graph LR
    subgraph HOST[主机 CPU 侧 TFLite delegate]
        RT["TFLite 运行时<br/>INT8 ViT / DeiT / Swin / MobileViT"] --> IMP["拦截 FC / CONV 节点"]
        IMP -->|"CONV"| I2C["im2col（在 CPU 上）<br/>输入变成 N×K 矩阵"]
        IMP -->|"FC"| PAD["padding 对齐到 tile<br/>N~ · M~ · K~"]
        I2C --> PAD
        PAD --> EST["Algorithm 1<br/>EstimateTransferBytes 选 IB 或 WB"]
    end
    subgraph FPGA[FPGA 可编程逻辑 200 MHz]
        SCH["调度器 Scheduler<br/>按模式做双重 tile 循环"]
        SCH --> C0["核心 0<br/>PE 阵列 + PPU"]
        SCH --> C1["核心 1<br/>PE 阵列 + PPU"]
        SCH --> C2["核心 2<br/>PE 阵列 + PPU"]
        C0 --> OBUF["DMA 接收缓冲"]
        C1 --> OBUF
        C2 --> OBUF
    end
    DDR[("DDR<br/>输入 N~×K int8<br/>权重 M~×K int8<br/>bias 与重定标参数<br/>输出 N~×M~ int8")]
    EST -->|"AXI-Stream 参数流<br/>模式 / N~ M~ K~ / bias / tile 尺寸 / 重定标参数"| SCH
    DDR -->|"IB 模式：输入 tile T_N×K 读 1 份广播<br/>权重 C 份 T_M×K 各核心私有"| SCH
    DDR -->|"WB 模式：权重 tile T_M×K 读 1 份广播<br/>输入 C 份 T_N×K 各核心私有"| SCH
    OBUF -->|"每个 tile 步写出 T_N×C·T_M 字节<br/>32 位部分和只在寄存器里"| DDR
    DDR -->|"去掉 padding 的有效输出拷回"| RT
    classDef host fill:#e8f5e9,stroke:#2e7d32,color:#000;
    classDef fpga fill:#e3f2fd,stroke:#1565c0,color:#000;
    classDef mem fill:#ffe0b2,stroke:#ef6c00,color:#000;
    class RT,IMP,I2C,PAD,EST host;
    class SCH,C0,C1,C2,OBUF fpga;
    class DDR mem;
```

看这张图要抓住的一点：CONV 与 FC 在主机侧被统一成同一个 GEMM，FPGA 侧只有**一种**计算引擎；主机在每层开始前用搬运量估计选 IB 还是 WB，DDR 上流动的只有 int8 的输入 tile、权重 tile 和最终输出，32 位部分和从头到尾不出片。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值（本文） | 是否决策变量 |
|---|---|---|---|---|
| $N, M, K$ | GEMM 的行数、列数、归约深度 | 元素个数 | 因层而异 | 否（由模型决定） |
| $\tilde N,\tilde M,\tilde K$ | padding 后的维度 | 元素个数 | 对齐到 tile | 否 |
| $T_N,T_M$ | 每核心的行/列 tile 大小 | 元素个数 | 64, 64（Table III） | 设计时常量 |
| $T_K$ | 片上缓冲的最大归约深度 | 元素个数 | 1024（Table III） | 设计时常量 |
| $C$ | 并行核心数 | 个 | 3（Table III） | 设计时常量 |
| $K_f$ | 核心内沿 $K$ 的 SIMD 宽度 | 个 | 16（Table III） | 设计时常量 |
| $f$ | 时钟频率 | Hz | 200 MHz（§V-A） | 否 |
| $n_{tiles},m_{tiles}$ | 两个方向上的 tile 数 | 个 | $\lceil\tilde N/T_N\rceil$ 等 | 否 |
| $mode$ | 执行模式 | {IB, WB} | 按层选择 | **是**（Algorithm 1） |
| $B_{IB},B_{WB}$ | 两种模式下的片外搬运字节数 | B | 见 §6.3 | 否（用于决策） |
| $F$ | 卸载层的 MAC 总数 | MAC | ViT-T 约 1.07 G | 否 |
| $Q$ | 卸载层的片外读写字节总数 | B | ViT-T 约 32 MB（【推演】） | 否 |

### 6.2 卷积到 GEMM 的维度映射

**它解决什么问题**：确定 im2col 后 GEMM 的三个维度。**出发点**：直接卷积的定义 $y[o,i,j]=\sum_{c}\sum_{u}\sum_{v}x[c,\,s i+u,\,s j+v]\cdot w[o,c,u,v]$。**变换依据**：把 $(c,u,v)$ 合并成一个索引 $k$、把 $(i,j)$ 合并成一个索引 $n$，求和就变成对 $k$ 的点积：

$$N=H_{out}\cdot W_{out},\qquad K=C_{in}\cdot k_h\cdot k_w,\qquad M=C_{out},\qquad H_{out}=\left\lfloor\frac{H_{in}+2p-k_h}{s}\right\rfloor+1 .$$

**每一项的含义**：$N$ 是输出空间位置数，$K$ 是每个输出要"看"的输入元素数，$M$ 是输出通道数。**成立条件**：im2col 矩阵按 $N$ 行 $K$ 列排列，权重按 $M$ 行 $K$ 列排列，与 §III-B 的约定一致。**数值例子**【推演】：ViT-T 的 patch 嵌入是一个 $16\times16$、步长 16、输入 3 通道、输出 192 通道的卷积，$N=14\cdot14=196$，$K=3\cdot16\cdot16=768$，$M=192$，MAC 数 $=196\cdot768\cdot192=28.9$ M。**边界情况**：分组卷积、扩张卷积也能映射，但 $K$ 的含义会变化；论文没有讨论这些变体。

### 6.3 两种数据流的片外搬运量

**它解决什么问题**：为 Algorithm 1 中的 `EstimateTransferBytes` 给出可计算的表达式。**【原文】**Algorithm 1 只写了函数名，论文正文没有给出其定义。**【推导】**下面的公式是依据官方仓库 `accelerator/driver/vit_driver.h` 中的 `EstimateDenseTransferBytes`（对应 Input-Broadcast）与 `EstimateMobileTransferBytes`（对应 Weight-Broadcast）整理并简化的，包含主项，省略了每步几十到几百字节的 bias 与重定标参数。

从定义出发。Input-Broadcast 模式下，外循环有 $n_{tiles}=\lceil\tilde N/T_N\rceil$ 步，每步加载一个 $T_N\times K$ 的输入 tile（1 B/元素）；内循环有 $m_{tiles}=\lceil\tilde M/(C T_M)\rceil$ 步，每步加载 $C$ 个 $T_M\times K$ 的权重 tile 并写出 $T_N\times C T_M$ 的输出：

$$B_{IB}\approx n_{tiles}\cdot T_N K+n_{tiles}\cdot m_{tiles}\cdot\big(C\,T_M K+T_N\cdot C\,T_M\big).$$

Weight-Broadcast 模式把 $N$ 与 $M$ 的角色互换：

$$B_{WB}\approx m'_{tiles}\cdot T_M K+m'_{tiles}\cdot n'_{tiles}\cdot\big(C\,T_N K+C\,T_N\cdot T_M\big),\qquad m'_{tiles}=\lceil\tilde M/T_M\rceil,\ n'_{tiles}=\lceil\tilde N/(C T_N)\rceil.$$

**每一项的物理含义**：第一项是"被广播的操作数"的总读取量——它在每个外循环步只读一次；第二项是"被切分的操作数"的读取量——它在外循环的每一步都要被重新读一遍，共读 $n_{tiles}$（或 $m'_{tiles}$）次；第三项是输出写入量，两种模式相同（忽略 padding 差异）。

**化简**：若 $\tilde N$、$\tilde M$ 都是 $C T$ 的倍数，则 $n_{tiles}=\tilde N/T_N$，$m_{tiles}=\tilde M/(C T_M)$，代入得

$$B_{IB}\approx \tilde N K+\frac{\tilde N}{T_N}\tilde M K+\tilde N\tilde M,\qquad B_{WB}\approx \tilde M K+\frac{\tilde M}{T_M}\tilde N K+\tilde N\tilde M .$$

两式相减，输出项抵消，重复读取项之差为 $\tilde N\tilde M K(1/T_N-1/T_M)$，当 $T_N=T_M$ 时该项也为零，于是

$$B_{IB}-B_{WB}\approx K(\tilde N-\tilde M)\quad (T_N=T_M).\qquad\Rightarrow\quad \text{Input-Broadcast 更省}\iff \tilde N<\tilde M .$$

**结论**【推导】：当两个 tile 尺寸相等时，两种模式的"重复读取量"是一样的（都把切分的操作数读 $1/T$ 遍），差别只在于**被广播的那个操作数本身的总大小**。所以规则是"广播较小的操作数"：行少列宽的层广播输入，行多列窄的层广播权重。padding 不为零时，被切分的维度要向上取整到 $C T$（192），小维度上的浪费会压倒这个规则，所以源码对 CONV 层直接比较两种模式的字节数而不是用启发式。

**手算实例：ViT-T 的 QKV 投影层**【推演，参数来自 ViT-T 公开配置，公式来自源码】。取 $N=197$、$M=576$、$K=192$，$T_N=T_M=64$、$C=3$，FC 层有 bias。

Input-Broadcast：$n_{tiles}=\lceil197/64\rceil=4$（$\tilde N=256$），$m_{tiles}=\lceil576/192\rceil=3$。

| 项 | 计算 | 字节 |
|---|---|---|
| 输入 | $4\times64\times192$ | 49,152 |
| 权重 | $4\times3\times(192\times192)=12\times36{,}864$ | 442,368 |
| 输出 | $12\times(64\times192)=12\times12{,}288$ | 147,456 |
| bias | $12\times(192\times4)$ | 2,304 |
| 权重和、输入和、偏移 | $12\times(192\times4)+12\times(64\times4)+12\times8$ | 9,216 + 3,072 + 96 |
| **合计** | | **653,664 B ≈ 654 KB** |

Weight-Broadcast：$m'_{tiles}=\lceil576/64\rceil=9$，$n'_{tiles}=\lceil197/192\rceil=2$（$\tilde N$ 被填到 384，几乎一半是 padding）。

| 项 | 计算 | 字节 |
|---|---|---|
| 权重 | $9\times(64\times192)$ | 110,592 |
| 输入 | $18\times(192\times192)$ | 663,552 |
| 输出 | $18\times(192\times64)$ | 221,184 |
| bias、和、偏移 | $18\times(256+256+768+8)$ | 23,184 |
| **合计** | | **1,018,512 B ≈ 1.02 MB** |

Input-Broadcast 省 1.56 倍，与 Algorithm 1 对 FC 层的启发式（$\tilde M=576\ge192$）一致。

**对照实例：MobileViT 早期卷积**【推演】。$N=65{,}536$、$M=32$、$K=144$，CONV 层（per-channel 重定标参数）。Input-Broadcast：$n_{tiles}=1024$，$m_{tiles}=\lceil32/192\rceil=1$，输入 $1024\times9{,}216=9{,}437{,}184$ B，每步权重+输出+参数 $=27{,}648+12{,}288+2{,}760=42{,}696$ B，合计 $1024\times42{,}696=43{,}724{,}904$ B，总计 **53.2 MB**。Weight-Broadcast：$m'_{tiles}=1$，$n'_{tiles}=\lceil65{,}536/192\rceil=342$，权重 9,216 B，每步 $27{,}648+12{,}288+1{,}608=41{,}544$ B，合计 $342\times41{,}544=14{,}208{,}048$ B，总计 **14.2 MB**。Weight-Broadcast 省 3.74 倍，因为 Input-Broadcast 要为 32 列加载 192 列的权重。

<div class="fig-f10-b">
<style>
.fig-f10-b{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.fig-f10-b .f10b-title{font-weight:bold;margin-bottom:4px;}
.fig-f10-b .f10b-legend{font-size:12px;color:#444;margin-bottom:10px;}
.fig-f10-b .f10b-legend span{display:inline-block;margin-right:12px;}
.fig-f10-b .f10b-sw{display:inline-block;width:12px;height:12px;border:1px solid #999;vertical-align:-2px;margin-right:3px;border-radius:2px;}
.fig-f10-b .f10b-panels{display:flex;flex-wrap:wrap;gap:14px;}
.fig-f10-b .f10b-panel{flex:1 1 320px;min-width:320px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:10px 12px;overflow-x:auto;}
.fig-f10-b .f10b-h{font-weight:bold;margin-bottom:6px;}
.fig-f10-b .f10b-sub{font-size:12px;color:#555;margin:6px 0 3px;}
.fig-f10-b .f10b-grid{display:inline-grid;gap:3px;}
.fig-f10-b .f10b-cell{height:34px;line-height:34px;text-align:center;font-size:12px;border:1px solid #bbb;border-radius:3px;padding:0 4px;white-space:nowrap;box-sizing:border-box;}
.fig-f10-b .f10b-in{background:#e3f2fd;}
.fig-f10-b .f10b-wt{background:#ffe0b2;}
.fig-f10-b .f10b-out{background:#c8e6c9;}
.fig-f10-b .f10b-pad{background:#eceff1;color:#777;border-style:dashed;}
.fig-f10-b .f10b-hdr{background:#eceff1;color:#555;font-size:11px;}
.fig-f10-b .f10b-grp{border-left:3px solid #ef6c00;}
.fig-f10-b .f10b-traffic{margin-top:8px;font-size:12px;}
.fig-f10-b .f10b-bar{display:flex;align-items:center;margin:2px 0;}
.fig-f10-b .f10b-bar .lbl{width:70px;flex:none;color:#333;}
.fig-f10-b .f10b-bar .trk{flex:1;background:#eceff1;border-radius:3px;height:14px;overflow:hidden;min-width:120px;}
.fig-f10-b .f10b-bar .fil{display:block;height:14px;}
.fig-f10-b .f10b-bar .fil.in{background:#90caf9;}
.fig-f10-b .f10b-bar .fil.wt{background:#ffcc80;}
.fig-f10-b .f10b-bar .fil.out{background:#a5d6a7;}
.fig-f10-b .f10b-bar .fil.par{background:#b0bec5;}
.fig-f10-b .f10b-bar .val{width:150px;flex:none;margin-left:6px;color:#222;}
.fig-f10-b .f10b-total{font-weight:bold;margin-top:4px;font-size:13px;}
.fig-f10-b .f10b-key{margin-top:10px;font-size:13px;}
</style>
<div class="f10b-title">图 B（§6.3）：ViT-T QKV 层（N=197, M=576, K=192）的两种数据流——每一步加载哪些块、片外一共搬多少</div>
<div class="f10b-legend"><span><i class="f10b-sw" style="background:#e3f2fd;"></i>输入 A 的行块（片上缓冲，T_N=64 行 × K=192）</span><span><i class="f10b-sw" style="background:#ffe0b2;"></i>权重 W 的 tile（T_M=64 行 × K=192）</span><span><i class="f10b-sw" style="background:#c8e6c9;"></i>输出 tile 步（写出 T_N×C·T_M）</span><span><i class="f10b-sw" style="background:#eceff1;"></i>padding</span><span>×k = 从 DDR 读取的次数</span></div>
<div class="f10b-panels">
<div class="f10b-panel">
<div class="f10b-h">① Input-Broadcast（输入复用）——Algorithm 1 为 QKV 选中的模式</div>
<div class="f10b-sub">输入 A：N=197 补到 N~=256 → 4 个行块（n_tiles=4），每块只加载 1 次，广播给 3 个核心</div>
<div class="f10b-grid" style="grid-template-columns:repeat(4,118px);">
<div class="f10b-cell f10b-in">A 行块 0 ×1</div>
<div class="f10b-cell f10b-in">A 行块 1 ×1</div>
<div class="f10b-cell f10b-in">A 行块 2 ×1</div>
<div class="f10b-cell f10b-in">A 行块 3 ×1（仅 5 行有效）</div>
</div>
<div class="f10b-sub">权重 W：M=576 → 9 个 tile（T_M=64 行），每个行块都要把它们重读一遍（m_tiles=3，每步 3 核心各拿 1 个）</div>
<div class="f10b-grid" style="grid-template-columns:repeat(9,52px);">
<div class="f10b-cell f10b-wt">W0 ×4</div>
<div class="f10b-cell f10b-wt">W1 ×4</div>
<div class="f10b-cell f10b-wt">W2 ×4</div>
<div class="f10b-cell f10b-wt f10b-grp">W3 ×4</div>
<div class="f10b-cell f10b-wt">W4 ×4</div>
<div class="f10b-cell f10b-wt">W5 ×4</div>
<div class="f10b-cell f10b-wt f10b-grp">W6 ×4</div>
<div class="f10b-cell f10b-wt">W7 ×4</div>
<div class="f10b-cell f10b-wt">W8 ×4</div>
</div>
<div class="f10b-sub">输出 tile 步：外循环沿 N（4 步），内循环沿 M（每步推进 C·T_M=192 列，3 步），共 12 步，每步写出 64×192 B</div>
<div class="f10b-grid" style="grid-template-columns:repeat(3,118px);">
<div class="f10b-cell f10b-out">步 1 · n=0, m=0</div>
<div class="f10b-cell f10b-out">步 2 · n=0, m=192</div>
<div class="f10b-cell f10b-out">步 3 · n=0, m=384</div>
<div class="f10b-cell f10b-out">步 4 · n=64, m=0</div>
<div class="f10b-cell f10b-out">步 5 · n=64, m=192</div>
<div class="f10b-cell f10b-out">步 6 · n=64, m=384</div>
<div class="f10b-cell f10b-out">步 7 · n=128, m=0</div>
<div class="f10b-cell f10b-out">步 8 · n=128, m=192</div>
<div class="f10b-cell f10b-out">步 9 · n=128, m=384</div>
<div class="f10b-cell f10b-out">步 10 · n=192, m=0</div>
<div class="f10b-cell f10b-out">步 11 · n=192, m=192</div>
<div class="f10b-cell f10b-out">步 12 · n=192, m=384</div>
</div>
<div class="f10b-traffic">
<div class="f10b-bar"><span class="lbl">输入</span><span class="trk"><span class="fil in" style="width:7.4%;"></span></span><span class="val">49,152 B（4×64×192）</span></div>
<div class="f10b-bar"><span class="lbl">权重</span><span class="trk"><span class="fil wt" style="width:66.7%;"></span></span><span class="val">442,368 B（12×36,864）</span></div>
<div class="f10b-bar"><span class="lbl">输出</span><span class="trk"><span class="fil out" style="width:22.2%;"></span></span><span class="val">147,456 B（12×12,288）</span></div>
<div class="f10b-bar"><span class="lbl">bias 等</span><span class="trk"><span class="fil par" style="width:2.2%;"></span></span><span class="val">14,688 B（2,304+9,216+3,072+96）</span></div>
<div class="f10b-total">合计 653,664 B ≈ 654 KB</div>
</div>
</div>
<div class="f10b-panel">
<div class="f10b-h">② Weight-Broadcast（权重复用）——同一层如果换模式</div>
<div class="f10b-sub">权重 W：M=576 → 9 个 tile（m'_tiles=9），每个 tile 只加载 1 次，广播给 3 个核心</div>
<div class="f10b-grid" style="grid-template-columns:repeat(9,52px);">
<div class="f10b-cell f10b-wt">W0 ×1</div>
<div class="f10b-cell f10b-wt">W1 ×1</div>
<div class="f10b-cell f10b-wt">W2 ×1</div>
<div class="f10b-cell f10b-wt">W3 ×1</div>
<div class="f10b-cell f10b-wt">W4 ×1</div>
<div class="f10b-cell f10b-wt">W5 ×1</div>
<div class="f10b-cell f10b-wt">W6 ×1</div>
<div class="f10b-cell f10b-wt">W7 ×1</div>
<div class="f10b-cell f10b-wt">W8 ×1</div>
</div>
<div class="f10b-sub">输入 A：N=197 补到 N~=384（几乎一半是 padding）→ 2 个行块（n'_tiles=2，每块 192 行 = 3 个核心 tile），每个列块都要把它们重读一遍</div>
<div class="f10b-grid" style="grid-template-columns:repeat(2,118px);">
<div class="f10b-cell f10b-in">A 行块 0 ×9（3 核心 tile）</div>
<div class="f10b-cell f10b-in">A 行块 1 ×9（仅 5 行有效）</div>
</div>
<div class="f10b-sub">输出 tile 步：外循环沿 M（9 步），内循环沿 N（每步推进 C·T_N=192 行，2 步），共 18 步，每步写出 192×64 B；数字是步序</div>
<div class="f10b-grid" style="grid-template-columns:repeat(9,52px);">
<div class="f10b-cell f10b-hdr">m'=0</div>
<div class="f10b-cell f10b-hdr">m'=64</div>
<div class="f10b-cell f10b-hdr">m'=128</div>
<div class="f10b-cell f10b-hdr">m'=192</div>
<div class="f10b-cell f10b-hdr">m'=256</div>
<div class="f10b-cell f10b-hdr">m'=320</div>
<div class="f10b-cell f10b-hdr">m'=384</div>
<div class="f10b-cell f10b-hdr">m'=448</div>
<div class="f10b-cell f10b-hdr">m'=512</div>
<div class="f10b-cell f10b-out">步 1</div>
<div class="f10b-cell f10b-out">步 3</div>
<div class="f10b-cell f10b-out">步 5</div>
<div class="f10b-cell f10b-out">步 7</div>
<div class="f10b-cell f10b-out">步 9</div>
<div class="f10b-cell f10b-out">步 11</div>
<div class="f10b-cell f10b-out">步 13</div>
<div class="f10b-cell f10b-out">步 15</div>
<div class="f10b-cell f10b-out">步 17</div>
<div class="f10b-cell f10b-out">步 2</div>
<div class="f10b-cell f10b-out">步 4</div>
<div class="f10b-cell f10b-out">步 6</div>
<div class="f10b-cell f10b-out">步 8</div>
<div class="f10b-cell f10b-out">步 10</div>
<div class="f10b-cell f10b-out">步 12</div>
<div class="f10b-cell f10b-out">步 14</div>
<div class="f10b-cell f10b-out">步 16</div>
<div class="f10b-cell f10b-out">步 18</div>
</div>
<div class="f10b-traffic">
<div class="f10b-bar"><span class="lbl">权重</span><span class="trk"><span class="fil wt" style="width:16.7%;"></span></span><span class="val">110,592 B（9×64×192）</span></div>
<div class="f10b-bar"><span class="lbl">输入</span><span class="trk"><span class="fil in" style="width:100%;"></span></span><span class="val">663,552 B（18×192×192）</span></div>
<div class="f10b-bar"><span class="lbl">输出</span><span class="trk"><span class="fil out" style="width:33.3%;"></span></span><span class="val">221,184 B（18×192×64）</span></div>
<div class="f10b-bar"><span class="lbl">bias 等</span><span class="trk"><span class="fil par" style="width:3.5%;"></span></span><span class="val">23,184 B（18×(256+256+768+8)）</span></div>
<div class="f10b-total">合计 1,018,512 B ≈ 1.02 MB（Input-Broadcast 省 1.56 倍）</div>
</div>
</div>
</div>
<div class="f10b-key">看这张图要抓住的一点：两种模式的输出写入量只差 padding，真正的差别在"谁被重复读"——Input-Broadcast 把权重在 4 个行块上重读 4 遍，但 QKV 层的输入（197 行）远小于权重（576 行），所以广播输入更省；形状反过来时结论也反过来：MobileViT 早期卷积只有 M=32 列，Input-Broadcast 要为它加载 192 列的权重，于是 Weight-Broadcast 省 3.74 倍。此外 N=197 在 WB 下要补到 384，近一半输入流量是 padding。</div>
</div>

### 6.4 单趟累加的成立条件与部分和代价

**成立条件**：一个 tile 的输入子块与权重子块都要完整驻留片上，所以 $K\le T_K$。片上缓冲需求为 $C\,T_N T_K+C\,T_M T_K$ 字节（INT8）；取 Table III 的参数得 $3\times64\times1024\times2=393{,}216$ B，约 384 KB。

**超出时的代价**：若 $K>T_K$，需要 $\lceil K/T_K\rceil$ 个 pass，第 2 个 pass 起每个输出要先读回 4 B 的部分和、再写出 4 B，额外搬运 $8(\lceil K/T_K\rceil-1)$ B/输出。以 EfficientViT-b1 的分类层 $K=1536$ 为例：2 个 pass，每个 tile 的部分和 $64\times64\times4=16$ KB，相对于该层 1,000×1536 B ≈ 1.5 MB 的权重，额外量约为 2%——这就是为什么作者只把它作为"唯一需要深度分块的层"一笔带过（§III-C）。

**数值稳定性**：INT8 乘积的绝对值不超过 $128\times128=16{,}384$，$K=1024$ 时累加值不超过 $2^{14}\times2^{10}=2^{24}$，远小于 32 位有符号整数上限 $2^{31}-1$（§IV-C 指出部分和在 32 位寄存器中累加），不会溢出。

### 6.5 重定标公式

**【原文】**§IV-D：PPU 用 32 位整数乘法加右移做定点缩放，$S\approx M\cdot2^{-n}$。**【推导】**其来源是 TFLite 的量化公式：实数缩放因子 $S=S_x S_w/S_y$ 被分解为 $[0.5,1)$ 内的 $M$ 和一个 2 的幂 $2^{-n}$，于是 $\mathrm{round}(S\cdot z)=\mathrm{round}(M\cdot z\cdot 2^{-n})$，用 32 位乘法加移位即可，避免浮点。**零点修正**：若输入零点 $z_a$、权重零点 $z_w$ 非零，$\sum(a-z_a)(w-z_w)=\sum aw-z_a\sum w-z_w\sum a+K z_a z_w$，其中 $\sum w$（每列）与 $\sum a$（每行）可以预先算好随参数流送入——源码驱动里的 `wt_sum`、`in_sum` 正对应这两项。

### 6.6 Amdahl 定律

端到端加速 $S_{e2e}=1/\big((1-f)+f/s\big)$，$f$ 为被卸载部分占原运行时间的比例，$s$ 为其加速比。ViT-T：$f=(0.92+0.02)/2.04=0.461$，$s=2.61$，$S_{e2e}=1/(0.539+0.461/2.61)=1.397$，与 Table V 的 1.40× 一致；MobileViT-S：$f=1.97/4.27=0.461$，$s=1.77$，$S_{e2e}=1.26$，Table V 报 1.25×（差异来自"Other"时间从 2.30 s 变为 2.31 s）。

## 7. 算法执行流程

### 7.1 整体流程

**【原文】+【推导，源码】**一次被卸载层的执行分为五步：

1. **拦截与 im2col**（CPU，delegate）：TFLite 运行时把 FC/CONV 节点交给自定义 delegate；若是 CONV，CPU 先做 im2col，得到 $(N,K)$ 的输入矩阵。
2. **padding 与模式选择**（CPU，`block_add()`）：把维度补齐到 $(\tilde N,\tilde M,\tilde K)$，按 Algorithm 1 选模式。
3. **参数流**：主机通过一条 AXI-Stream 把层类型、模式、$\tilde N,\tilde M,\tilde K$、是否有 bias、tile 尺寸以及（FC 层的）重定标参数写给调度器。
4. **tile 循环**（FPGA，`Scheduler()`）：按模式的双重循环推进；每个 tile 步依次触发输入/权重/bias 读取、PE 计算、PPU 后处理。
5. **输出回写**（CPU）：主机从 DMA 接收缓冲把有效输出拷回 TFLite 张量（去掉 padding）。

### 7.2 Input-Broadcast 模式的伪代码

```text
Input : padded A[N~ × K] (int8), W[M~ × K] (int8), bias[M~], requant params
Const : T_N = T_M = 64, C = 3, K_f = 16, T_K = 1024   (K ≤ T_K)
Output: Y[N~ × M~] (int8)

for n = 0 .. N~ step T_N:                       # 外循环：行块
    load A[n : n+T_N, 0 : K]  -> 输入缓冲（广播给 C 个核心）   # T_N·K 字节
    for m = 0 .. M~ step C·T_M:                  # 内循环：每次 C 个列块
        load W[m+c·T_M : m+(c+1)·T_M, 0 : K] -> 核心私有权重缓冲  # c = 0..C-1
        load bias[m : m+C·T_M], wt_sum, in_sum, offsets          # 几百字节
        for each core c in 0..C-1 (并行):
            for i in 0..T_N-1:                   # 行
                for j in 0..T_M-1 step 4:        # 每次处理 4 列
                    acc[0..3] <- 0               # 32 位寄存器
                    for k in 0..K step K_f:      # 归约维单趟，II = 1
                        acc[q] += Σ_{l<K_f} A[n+i, k+l] · W[m+c·T_M+j+q, k+l]
                    res[c][i][j+q] += acc[q]     # 仍在片上
        PPU: y = requant(res + bias, per-tensor 或 per-channel), 打包成 32 位
        DMA 写出 Y[n : n+T_N, m : m+C·T_M]        # T_N·C·T_M 字节
```

Weight-Broadcast 模式只需把两个循环的角色互换：外循环沿 $M$ 每次加载一个 $T_M\times K$ 的权重 tile 广播给所有核心，内循环沿 $N$ 每次给每个核心一个不同的 $T_N\times K$ 输入 tile。**中间状态**：输入缓冲（$T_N\times K$，广播时为 1 份）、权重缓冲（$C$ 份 $T_M\times K$）、累加寄存器（每核心 $T_N\times T_M$ 个 32 位）。**依赖关系**：第 $m$ 步的输出只依赖当前输入 tile 与当前权重 tile；PPU 处理第 $t$ 个 tile 时，读取单元可以预取第 $t+1$ 个 tile 的数据（§IV-A）。

### 7.3 最小非平凡例子完整手推

**【推演】**为能在纸面上看清每一步，把参数缩小为 $T_N=T_M=2$、$C=2$、$K_f=2$（真实值分别为 64、64、3、16），取一个 $N=3$、$M=6$、$K=3$ 的 GEMM：

$$A=\begin{bmatrix}1&2&3\\4&5&6\\7&8&9\end{bmatrix},\qquad W_{m,\cdot}=[m+1,\ 1,\ 1],\ m=0,\dots,5 .$$

于是 $y[n,m]=a_{n,0}(m+1)+a_{n,1}+a_{n,2}$，真实答案 $y[0,\cdot]=[6,7,8,9,10,11]$，$y[1,\cdot]=[15,19,23,27,31,35]$，$y[2,\cdot]=[24,31,38,45,52,59]$。

**模式选择**：按 Algorithm 1，这是 FC 层，$\tilde M=6\ge C T_M=4$，选 Input-Broadcast。$\tilde N=4$（补一行 0），$n_{tiles}=2$，$m_{tiles}=\lceil6/4\rceil=2$（$\tilde M$ 补到 8）。

**第一个 tile 步**（$n=0$，$m=0$）：输入行块 $\{[1,2,3],[4,5,6]\}$ 加载一次；核心 0 拿权重行 $m=0,1$，核心 1 拿 $m=2,3$。核心 0 的四个累加器按 $K_f=2$ 分两次累加：

| 累加器 | $k=\{0,1\}$ 后 | $k=\{2\}$ 后 | 结果 |
|---|---|---|---|
| $(0,0)$ | $1\cdot1+2\cdot1=3$ | $3+3\cdot1$ | 6 |
| $(0,1)$ | $1\cdot2+2\cdot1=4$ | $4+3$ | 7 |
| $(1,0)$ | $4\cdot1+5\cdot1=9$ | $9+6$ | 15 |
| $(1,1)$ | $4\cdot2+5\cdot1=13$ | $13+6$ | 19 |

核心 1 同理得到 8、9、23、27。部分和始终在寄存器里，没有写回内存。

**第二个 tile 步**（$n=0$，$m=4$）：核心 0 拿 $m=4,5$，得到 10、11、31、35；核心 1 拿 $m=6,7$——这是 padding，权重全 0，四个输出都是 0，**这 4 个结果是无效计算**。输入行块没有被重新加载。

**第三、四个 tile 步**（$n=2$，输入行块 $\{[7,8,9],[0,0,0]\}$）：得到 24、31、38、45 和 52、59，以及 10 个 padding 导致的 0（$n=3$ 的填充列贡献 6 个，$m=6,7$ 的填充行再贡献 4 个；加上第 2 步的 4 个，合计 14 个无效输出，即下文 $32-18$）。

**统计**：有效输出 18 个，实际计算 $4\times2\times2\times2=32$ 个，利用率 56.25%；搬运量：输入 $2\times(2\times3)=12$ B，权重 $4\times(4\times3)=48$ B，输出 $4\times8=32$ B，合计 92 B。

**反事实：如果用 Weight-Broadcast**。$m'_{tiles}=3$（列块 $\{0,1\},\{2,3\},\{4,5\}$），$n'_{tiles}=\lceil3/4\rceil=1$（行块 $\{0,1\}$ 给核心 0，$\{2,3\}$ 给核心 1）。每个列块加载权重 6 B 一次，输入 $4\times3=12$ B，输出 8 B；合计权重 18 B + 输入 36 B + 输出 24 B = **78 B**，计算的 24 个输出中 18 个有效，利用率 75%。

**被淘汰的方案与结论**：这个例子里 Algorithm 1 的 FC 启发式选了 Input-Broadcast，但按字节数算 Weight-Broadcast 更省（78 B 对 92 B）。原因是启发式只看 $\tilde M$ 是否够宽，没有考虑 $M=6$ 要被补到 8 的 padding 浪费。这并不说明启发式错误——在 ViT-T 的真实 FC 层上（§6.3）它选出了正确模式——而是说明：**对小矩阵应直接比较两种模式的估计字节数**，源码把这一判断留给了 CONV 层，FC 层仍走启发式。

<div class="fig-f10-c">
<style>
.fig-f10-c{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.fig-f10-c .f10c-title{font-weight:bold;margin-bottom:4px;}
.fig-f10-c .f10c-legend{font-size:12px;color:#444;margin-bottom:10px;}
.fig-f10-c .f10c-legend span{display:inline-block;margin-right:12px;}
.fig-f10-c .f10c-sw{display:inline-block;width:12px;height:12px;border:1px solid #999;vertical-align:-2px;margin-right:3px;border-radius:2px;}
.fig-f10-c .f10c-sec{font-weight:bold;margin:10px 0 6px;}
.fig-f10-c .f10c-kloop{display:flex;flex-wrap:wrap;gap:10px;align-items:stretch;}
.fig-f10-c .f10c-card{background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;flex:1 1 200px;min-width:200px;}
.fig-f10-c .f10c-card-h{font-weight:bold;font-size:12px;margin-bottom:4px;}
.fig-f10-c .f10c-line{font-size:12px;margin:3px 0;}
.fig-f10-c .f10c-vec{display:inline-grid;grid-template-columns:repeat(3,30px);gap:3px;vertical-align:middle;margin-right:6px;}
.fig-f10-c .f10c-vec i{display:block;width:30px;height:26px;line-height:26px;text-align:center;font-style:normal;font-size:12px;border:1px solid #999;border-radius:3px;}
.fig-f10-c .f10c-vec.a i{background:#e3f2fd;}
.fig-f10-c .f10c-vec.w i{background:#ffe0b2;}
.fig-f10-c .f10c-vec i.on{background:#ffe082;box-shadow:inset 0 0 0 2px #f9a825;}
.fig-f10-c .f10c-vec i.off{opacity:.4;}
.fig-f10-c .f10c-reg{display:inline-block;background:#eceff1;border:1px solid #90a4ae;border-radius:4px;padding:1px 8px;font-weight:bold;}
.fig-f10-c .f10c-reg.hot{background:#ffe082;}
.fig-f10-c .f10c-steps{display:flex;flex-wrap:wrap;gap:10px;margin-top:6px;}
.fig-f10-c .f10c-step{background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;flex:1 1 230px;min-width:230px;}
.fig-f10-c .f10c-step-h{font-weight:bold;font-size:12px;margin-bottom:4px;}
.fig-f10-c .f10c-tag{display:inline-block;padding:0 6px;border-radius:3px;font-size:11px;border:1px solid #999;}
.fig-f10-c .f10c-tag.in{background:#e3f2fd;}
.fig-f10-c .f10c-tag.wt{background:#ffe0b2;}
.fig-f10-c .f10c-tag.res{background:#eceff1;color:#555;}
.fig-f10-c .f10c-ogrid{display:inline-grid;grid-template-columns:repeat(4,46px);gap:3px;margin-top:4px;}
.fig-f10-c .f10c-ogrid i{display:block;height:28px;line-height:28px;text-align:center;font-style:normal;font-size:12px;border:1px solid #999;border-radius:3px;}
.fig-f10-c .f10c-ogrid i.ok{background:#c8e6c9;}
.fig-f10-c .f10c-ogrid i.pad{background:#ef9a9a;color:#5d1010;}
.fig-f10-c .f10c-ogrid i.c1{border-left:3px double #1565c0;}
.fig-f10-c .f10c-ogrid-h{font-size:11px;color:#555;margin-top:4px;}
.fig-f10-c .f10c-accs{display:inline-grid;grid-template-columns:repeat(4,150px);gap:6px;margin-top:4px;}
.fig-f10-c .f10c-acc{background:#fff;border:1px solid #e0e0e0;border-radius:4px;padding:4px 6px;font-size:12px;}
.fig-f10-c .f10c-sum{margin-top:10px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;}
.fig-f10-c .f10c-key{margin-top:10px;font-size:13px;}
</style>
<div class="f10c-title">图 C（§7.3）：Input-Broadcast 单趟累加手推——K 按 K_f=2 分段累加、部分和全程驻留寄存器，4 个 tile 步各自加载什么、算出什么</div>
<div class="f10c-legend"><span><i class="f10c-sw" style="background:#e3f2fd;"></i>本步从 DDR 加载的输入行块</span><span><i class="f10c-sw" style="background:#ffe0b2;"></i>本步加载的权重行</span><span><i class="f10c-sw" style="background:#ffe082;"></i>正在累加的 k 段 / 累加器</span><span><i class="f10c-sw" style="background:#eceff1;"></i>驻留片上、不重新加载</span><span><i class="f10c-sw" style="background:#c8e6c9;"></i>有效输出</span><span><i class="f10c-sw" style="background:#ef9a9a;"></i>padding 导致的无效计算</span></div>
<div class="f10c-sec">① 一个累加器的单趟 K 循环：第 1 步、核心 0、累加器 (0,0) = y[0,0]，a₀=[1,2,3]，w₀=[1,1,1]</div>
<div class="f10c-kloop">
<div class="f10c-card">
<div class="f10c-card-h">k = {0,1}：第一段（K_f=2 个乘加同时做）</div>
<div class="f10c-line"><span class="f10c-vec a"><i class="on">1</i><i class="on">2</i><i class="off">3</i></span>×<span class="f10c-vec w"><i class="on">1</i><i class="on">1</i><i class="off">1</i></span></div>
<div class="f10c-line">acc ← 1·1 + 2·1 = <span class="f10c-reg hot">3</span></div>
<div class="f10c-line">acc 是核心里的 32 位寄存器，不写回内存</div>
</div>
<div class="f10c-card">
<div class="f10c-card-h">k = {2}：第二段，接着累加</div>
<div class="f10c-line"><span class="f10c-vec a"><i class="off">1</i><i class="off">2</i><i class="on">3</i></span>×<span class="f10c-vec w"><i class="off">1</i><i class="off">1</i><i class="on">1</i></span></div>
<div class="f10c-line">acc ← 3 + 3·1 = <span class="f10c-reg hot">6</span></div>
<div class="f10c-line">仍是同一个寄存器，没有中间写读</div>
</div>
<div class="f10c-card">
<div class="f10c-card-h">K=3 ≤ T_K：点积结束</div>
<div class="f10c-line"><span class="f10c-vec a"><i>1</i><i>2</i><i>3</i></span>·<span class="f10c-vec w"><i>1</i><i>1</i><i>1</i></span> = <span class="f10c-reg">6</span></div>
<div class="f10c-line">PPU 加 bias、重定标后写出量化结果 y[0,0] = 6</div>
<div class="f10c-line">从开始到结束，32 位部分和一次也没有落到 DDR</div>
</div>
</div>
<div class="f10c-accs">
<div class="f10c-acc">累加器 (0,0)：k={0,1} 后 3 → k={2} 后 <b>6</b></div>
<div class="f10c-acc">累加器 (0,1)：k={0,1} 后 4 → k={2} 后 <b>7</b></div>
<div class="f10c-acc">累加器 (1,0)：k={0,1} 后 9 → k={2} 后 <b>15</b></div>
<div class="f10c-acc">累加器 (1,1)：k={0,1} 后 13 → k={2} 后 <b>19</b></div>
</div>
<div class="f10c-sec">② 四个 tile 步（N=3, M=6, K=3；T_N=T_M=2，C=2；N~ 补到 4，M~ 补到 8）</div>
<div class="f10c-steps">
<div class="f10c-step">
<div class="f10c-step-h">tile 步 1：n=0, m=0</div>
<div class="f10c-line"><span class="f10c-tag in">加载</span> 输入行块 {0,1}：[1,2,3] / [4,5,6]，广播给 2 个核心</div>
<div class="f10c-line"><span class="f10c-tag wt">核心 0</span> W 行 m=0,1：[1,1,1] / [2,1,1]</div>
<div class="f10c-line"><span class="f10c-tag wt">核心 1</span> W 行 m=2,3：[3,1,1] / [4,1,1]</div>
<div class="f10c-ogrid"><i class="ok">6</i><i class="ok">7</i><i class="ok c1">8</i><i class="ok">9</i><i class="ok">15</i><i class="ok">19</i><i class="ok c1">23</i><i class="ok">27</i></div>
<div class="f10c-ogrid-h">每格 = 一个累加器；左 2 列核心 0，右 2 列核心 1 → 有效 8 / 8</div>
</div>
<div class="f10c-step">
<div class="f10c-step-h">tile 步 2：n=0, m=4</div>
<div class="f10c-line"><span class="f10c-tag res">驻留</span> 输入行块 {0,1} 留在输入缓冲，不重新加载</div>
<div class="f10c-line"><span class="f10c-tag wt">核心 0</span> W 行 m=4,5：[5,1,1] / [6,1,1]</div>
<div class="f10c-line"><span class="f10c-tag wt">核心 1</span> W 行 m=6,7：padding，权重全 0</div>
<div class="f10c-ogrid"><i class="ok">10</i><i class="ok">11</i><i class="pad c1">0</i><i class="pad">0</i><i class="ok">31</i><i class="ok">35</i><i class="pad c1">0</i><i class="pad">0</i></div>
<div class="f10c-ogrid-h">M=6 补到 8：第 2 个核心算的 4 个结果全是无效计算 → 有效 4 / 8</div>
</div>
<div class="f10c-step">
<div class="f10c-step-h">tile 步 3：n=2, m=0</div>
<div class="f10c-line"><span class="f10c-tag in">加载</span> 输入行块 {2,3}：[7,8,9] / [0,0,0]（行 3 是 padding）</div>
<div class="f10c-line"><span class="f10c-tag wt">核心 0</span> W 行 m=0,1</div>
<div class="f10c-line"><span class="f10c-tag wt">核心 1</span> W 行 m=2,3</div>
<div class="f10c-ogrid"><i class="ok">24</i><i class="ok">31</i><i class="ok c1">38</i><i class="ok">45</i><i class="pad">0</i><i class="pad">0</i><i class="pad c1">0</i><i class="pad">0</i></div>
<div class="f10c-ogrid-h">N=3 补到 4：第 2 行是 padding → 有效 4 / 8</div>
</div>
<div class="f10c-step">
<div class="f10c-step-h">tile 步 4：n=2, m=4</div>
<div class="f10c-line"><span class="f10c-tag res">驻留</span> 输入行块 {2,3} 不重新加载</div>
<div class="f10c-line"><span class="f10c-tag wt">核心 0</span> W 行 m=4,5</div>
<div class="f10c-line"><span class="f10c-tag wt">核心 1</span> W 行 m=6,7：padding，权重全 0</div>
<div class="f10c-ogrid"><i class="ok">52</i><i class="ok">59</i><i class="pad c1">0</i><i class="pad">0</i><i class="pad">0</i><i class="pad">0</i><i class="pad c1">0</i><i class="pad">0</i></div>
<div class="f10c-ogrid-h">行 padding 与列 padding 叠在一起 → 有效 2 / 8</div>
</div>
</div>
<div class="f10c-sum"><b>统计（与正文一致）</b>：有效输出 18 个，实际计算 4×2×2×2 = 32 个，利用率 56.25%；片外搬运 = 输入 2×(2×3) = 12 B + 权重 4×(4×3) = 48 B + 输出 4×8 = 32 B，合计 <b>92 B</b>。反事实 Weight-Broadcast：78 B、利用率 75%——Algorithm 1 的 FC 启发式（M~=6 ≥ C·T_M=4）选了 Input-Broadcast，但没有考虑 M=6 要补到 8 的 padding 浪费，所以对小矩阵应直接比较两种模式的估计字节数。</div>
<div class="f10c-key">看这张图要抓住的一点：K 循环在一个 tile 步内部一次走完（k={0,1} → k={2}），acc 从 3 到 6 全程在寄存器里；跨 tile 步时被复用的只有输入行块（第 2、4 步不重载），权重每个 tile 步都要重新加载——这正是 Input-Broadcast"广播输入、切分权重"的含义。</div>
</div>

## 8. 深入工程实现

### 8.1 九维分析

| 维度 | FlexViT 的做法 | 依据 |
|---|---|---|
| 数据布局 | 输入矩阵 $N\times K$、权重 $M\times K$ 均为行主序 INT8，4 个元素打包成 32 位字；权重/输入缓冲按循环分区（cyclic partitioning）交错放到多个 BRAM bank | §IV-B；源码 `PE.sc.h` 中 `rows_packed`/`cols_packed` 按 4 B 读取 |
| 循环结构 | 双重 tile 循环 + 核心内 $i\to j\ (\text{step }4)\to k\ (\text{step }K_f)$ 三重循环，$k$ 循环 II=1；沿 $K$ 不切分 | §IV-C；源码 `PE()` |
| 内存层次 | DDR（模型与 im2col 结果）→ DMA 缓冲 → 片上输入/权重缓冲（深度 $T_K$）→ 累加寄存器（32 位）；部分和不进 BRAM | §III-C、§IV-C |
| 数据搬运 | 4 条独立 AXI-Stream（元数据、输入、权重、bias），32 位 AXI4 burst；读取单元并行触发 | §IV-B |
| 数据复用 | Input-Broadcast 下输入 tile 在一个行块内复用 $m_{tiles}$ 次并广播给 $C$ 个核心；Weight-Broadcast 下权重 tile 复用 $n'_{tiles}$ 次 | §III-B、§IV-B |
| 调度 | 集中式 Scheduler 通过有效信号握手触发各级；PPU 处理 tile $t$ 时读取单元预取 $t+1$ | §IV-A |
| 并行 | $C=3$ 个核心，每核心 SIMD 宽度 $K_f=16$，每次处理 4 列；每周期 $3\times16\times4=192$ 次 INT8 乘加 | 【推导】源码 `PE()` 的循环展开 |
| 编译实现 | SystemC + HLS（`.sc.h`），主机端为 TFLite delegate（`vit_delegate.cc`）与驱动（`vit_driver.h`） | 源码目录 |
| 正确性 | 与 CPU 输出余弦相似度 > 99%；int32 累加不溢出；去 padding 后写回 | §V-A |

### 8.2 两个值得单独说明的硬件细节

**bank 分区为什么能消除冲突**【原文】+【推导】。§IV-B 说输入与权重缓冲采用循环分区（cyclic partitioning），连续元素以轮转方式交错放进不同的物理 bank，这样向量处理单元可以在一个周期内取出连续的数据块。用一个小例子说明：若分成 4 个 bank，第 $i$ 个 32 位字放在 bank $i\bmod 4$。PE 每次要读 4 个连续的字（16 个 INT8，正好是 $K_f=16$ 的一个 SIMD 步），这 4 个字落在 4 个不同的 bank 上，可以并行读出；如果按顺序分区（前 1/4 放 bank 0……），这 4 个字就全在同一个 bank 里，需要 4 个周期。源码 `acc.sc.h` 中 `array_partition variable=cols_packed cyclic factor=4` 正是这一策略的实现。

**PPU 为什么要把 bias 路径拆开**【原文】。PPU 是深度流水化的，延迟 29 个周期、启动间隔 2 个周期，原因是其中有多处读写竞争（§IV-D）。如果按顺序执行"等 PE 算完 → 去内存取 bias 和量化偏移 → 相加 → 重定标 → 写出"，PE 会在每次取 bias 时停下来等内存。FlexViT 把 bias 与量化偏移的计算拆成一条与 PE 并行的数据通路，由 `ReadBias` 单元提前读取（§IV-B、§IV-D），PE 结束时这些数据已经就位。对 FC 层用 per-tensor 缩放、对 CONV 层用 per-channel 缩放的选择由调度器的层控制信号决定，这就是"灵活"二字在后处理部分的体现。

### 8.3 官方源码导读

以下路径均来自 [gicLAB/FlexViT](https://github.com/gicLAB/FlexViT) 仓库 `main` 分支，位于 `src/src/secda_delegates/vit_delegate/v9/`（【推导】本文实际下载阅读了其中的 `scheduler.sc.h`、`PE.sc.h`、`acc_config.sc.h`、`vit_driver.h`）：

| 文件 | 关键内容 | 阅读要点 |
|---|---|---|
| `accelerator/acc_config.sc.h` | `pn_block 64`、`pm_block 64`、`NUM_CORES 3`、`pkF 16`、`max_pk 1024`；`MODE_DENSE 0`（广播输入、切分权重，注释写明用于"fat layers"）、`MODE_MOBILE 1`（广播权重、切分输入，用于"skinny/square layers"） | 这就是 Table III 的硬件常量来源 |
| `accelerator/scheduler.sc.h` → `ACCNAME::Scheduler()` | 从 `din1` 流读入 `layer_t`、`mode`、`pN/pM/pK`、`is_bias`、`no_rows/no_cols`；`if (_mode == MODE_DENSE)` 分支外循环 `n += pn_block`、内循环 `m += pm_block*NUM_CORES`，`else` 分支角色互换；每步依次写 `wgtReadReadyS`、`biasReadReadyS`、`peReadyS`、`ppuReadyS` 并等待完成 | 与 Algorithm 1、§IV-A 的描述一一对应 |
| `accelerator/PE.sc.h` → `ACCNAME::PE()` | `for i < 64` → `for j < 64 step 4` → `for k < pK step 16`（`HLS PIPELINE II=1`）；内层对 3 个核心、16 个 $k$ 展开，各算 4 列；`l < pkF/2` 的乘法用普通 `*`（综合到 LUT），其余用带 `HLS RESOURCE core=Mul` 的 `mul_s8`（DSP）；最后把 16 路部分和做加法树合并 | 解释了论文所说的"混合算术拆分"：按 SIMD 通道把一半乘法放到 LUT、一半放到 DSP |
| `accelerator/driver/vit_driver.h` → `block_add()` | 默认策略 `VIT_MODE_POLICY 2`：先按 `pM >= HW_COLS*HW_CORES` 选 DENSE/MOBILE，若 `layer_t != 0`（CONV）再改为比较 `EstimateDenseTransferBytes` 与 `EstimateMobileTransferBytes`；随后按模式做逐 tile 的 `memcpy`（含 padding）→ `dma_start_send` → `dma_wait_recv` → 输出 `memcpy` | Algorithm 1 的主机侧实现；两个 `Estimate*` 函数即 §6.3 公式的出处 |
| `vit_delegate.cc` | TFLite delegate 注册、节点拦截、im2col 与量化参数准备 | 复现端到端流程的入口 |

**复现思路**【推导】：按仓库 README 把 bitstream 下载到 PYNQ-Z2、加载 INT8 TFLite 模型并注册 delegate，即可在板上得到 Table V 的延迟；主机驱动里的 `prf_start/prf_end` 计时点（`param_copy`、`inp_copy`、`wgt_copy`、`bias_copy`、`out_copy`）可以用来拆解每层时间花在参数拷贝、输入拷贝、权重拷贝还是输出拷贝上。

### 8.4 一个值得注意的实现细节：主机驱动是逐 tile 同步的

**【推导，源码】**在 `block_add()` 的 Input-Broadcast 分支里，每个 tile 步的顺序是：`memcpy` 输入 tile → 启动输入 DMA → `memcpy` 三个核心的权重 tile → 启动权重 DMA → 准备 bias/重定标参数 → 启动参数 DMA 与 bias DMA → 启动接收 DMA → `multi_dma_wait_send()` → `dma_wait_recv()` → 把输出 `memcpy` 回张量。也就是说，主机在收到本 tile 的输出之前不会开始准备下一个 tile 的数据。硬件内部的 PPU 与下一次读取可以重叠（§IV-A），但主机侧的搬运准备与等待是串行的。这一点在 §9 用来解释实测吞吐与峰值之间的差距。

### 8.5 教学用参考实现：搬运量估算器

下面是与源码逻辑等价的简化 Python（【推导】教学实现，省略了 bias 与 per-channel 参数项，便于在编译器代价模型里复用）：

```python
def ceil_div(a, b):
    return -(-a // b)

def transfer_bytes(N, M, K, TN=64, TM=64, C=3):
    """返回 (Input-Broadcast 字节数, Weight-Broadcast 字节数)，仅主项。"""
    n_tiles, m_tiles = ceil_div(N, TN), ceil_div(M, C * TM)
    ib = n_tiles * TN * K + n_tiles * m_tiles * (C * TM * K + TN * C * TM)
    m_tiles2, n_tiles2 = ceil_div(M, TM), ceil_div(N, C * TN)
    wb = m_tiles2 * TM * K + m_tiles2 * n_tiles2 * (C * TN * K + C * TN * TM)
    return ib, wb

assert transfer_bytes(197, 576, 192) == (638_976, 995_328)   # ViT-T QKV，主项
assert transfer_bytes(65536, 32, 144)[0] > 3 * transfer_bytes(65536, 32, 144)[1]
```

## 9. 性能模型与收益来源

### 9.1 计算量与实测有效算力

【推演】ViT-T 被卸载层的 MAC 数：每个 transformer 块 $197\times192\times(576+192+768+768)=197\times192\times2304=87.07$ M，12 层共 1,044.8 M；patch 嵌入 28.9 M；分类头 $192\times1000=0.19$ M；合计 $F\approx1.074$ G MAC。Table V 中 CPU+加速器执行 FC+CONV 用时 $0.35+0.01=0.36$ s，所以有效算力 $P_{effective}=1.074\text{ G}/0.36\approx2.98$ GMAC/s；CPU 基线为 $1.074\text{ G}/0.94\approx1.14$ GMAC/s。

【推导】从源码的 PE 结构看，每周期完成 $3\times4\times16=192$ 次乘加，200 MHz 下峰值 $192\times2\times10^{8}=38.4$ GMAC/s。实测 2.98 GMAC/s 只有峰值的约 7.8%。

### 9.2 搬运量与带宽需求

【推演】用 §6.3 的公式逐层估算 ViT-T：QKV 654 KB、输出投影约 253 KB、MLP 第一层约 864 KB、MLP 第二层约 843 KB，每块约 2.61 MB，12 块 31.3 MB，加 patch 嵌入约 836 KB 与分类头约 310 KB，$Q\approx32$ MB。在 0.36 s 内完成对应 $BW\approx90$ MB/s，远低于 Zynq-7000 的 DDR 可用带宽（【假设】板级有效带宽量级为数百 MB/s 到 1 GB/s，需要在板上实测）。

### 9.3 $T_{compute}/T_{memory}$ 模型及其与实测的差距

按指南的模型：

$$T_{compute}=\frac{F}{P_{effective}}=\frac{1.074\times10^{9}}{38.4\times10^{9}}\approx28\ \text{ms},\qquad T_{memory}=\frac{Q}{BW_{effective}} .$$

取 $BW_{effective}=500$ MB/s（【假设】），$T_{memory}\approx64$ ms。串行估计 $28+64=92$ ms，重叠估计 $\max(28,64)=64$ ms，都远小于实测的 360 ms。**结论**【推演】：FlexViT 在 ViT-T 上既不是算力受限也不是 DDR 带宽受限，而是**延迟受限**——时间花在 tile 级的同步握手上。

把这一点量化：ViT-T 的 tile 步数为 $12\times(4\times3+4+4\times4+4)+4+6=442$（【推演】按 §6.3 的 $n_{tiles}$、$m_{tiles}$ 计算），平均每步 $0.36\text{ s}/442\approx0.81$ ms，折合 200 MHz 下约 16 万个周期。而一个 QKV tile 步的纯计算只需 $64\times16\times(192/16)=12{,}288$ 周期（约 61 µs），权重加载 36,864 B 若按每周期 4 B 也只需约 9,216 周期。也就是说每步大约 90% 的时间不在计算或加载上。源码 §8.4 的同步流程与这个观察一致：主机驱动在每个 tile 步都要完成一轮"准备—发送—等待接收—回拷"。

### 9.4 收益的因果链

- **算子级 2.74×（DeiT-T）**【原文】：CPU 执行 FC+CONV 0.96 s，加速器 0.35 s。即使 PE 利用率不到 8%，3 个核心并行加单趟累加仍比 NEON 核快近 3 倍。
- **端到端 1.40×**【原文】：由 Amdahl 定律决定，$f\approx0.46$、$s\approx2.6$。
- **能量**【原文】：整板功耗 2.19–2.29 W（§V-C）；ViT-T 从 3.53 J 降到 3.31 J（1.07×），EfficientViT-b1 从 2.95 J 升到 3.16 J（0.93×），因为只有约 41% 的运行时间卸载到 FPGA，而 CPU 与 FPGA 同时保持活跃（§V-B1）。
- **双模数据流与单趟累加的收益**：论文没有给出消融数据，无法从 Table V 直接分离这两项各自的贡献（见 §10）。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：实测有效算力约 3 GMAC/s、带宽需求约 90 MB/s，都远低于硬件峰值；FlexViT 的端到端收益主要来自"用并行核心替代 NEON 核"，而 tile 级同步握手是下一步最值得优化的瓶颈。</div>

<div class="fig-f10-d">
<style>
.fig-f10-d{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.fig-f10-d .f10d-title{font-weight:bold;margin-bottom:4px;}
.fig-f10-d .f10d-legend{font-size:12px;color:#444;margin-bottom:10px;}
.fig-f10-d .f10d-legend span{display:inline-block;margin-right:12px;}
.fig-f10-d .f10d-sw{display:inline-block;width:12px;height:12px;border:1px solid #999;vertical-align:-2px;margin-right:3px;border-radius:2px;}
.fig-f10-d .f10d-panels{display:flex;flex-wrap:wrap;gap:14px;}
.fig-f10-d .f10d-panel{flex:1 1 300px;min-width:300px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:10px 12px;}
.fig-f10-d .f10d-h{font-weight:bold;margin-bottom:6px;}
.fig-f10-d .f10d-group{font-size:12px;color:#555;margin-top:8px;font-weight:bold;}
.fig-f10-d .f10d-bar{display:flex;align-items:center;margin:3px 0;}
.fig-f10-d .f10d-bar .lbl{width:170px;flex:none;font-size:12px;}
.fig-f10-d .f10d-bar .trk{flex:1;background:#eceff1;border-radius:3px;height:16px;min-width:100px;}
.fig-f10-d .f10d-bar .fil{height:16px;border-radius:3px;display:block;}
.fig-f10-d .f10d-bar .fil.ib{background:#90caf9;}
.fig-f10-d .f10d-bar .fil.wb{background:#ffcc80;}
.fig-f10-d .f10d-bar .fil.cpu{background:#ef9a9a;}
.fig-f10-d .f10d-bar .fil.acc{background:#a5d6a7;}
.fig-f10-d .f10d-bar .val{margin-left:6px;font-size:12px;white-space:nowrap;}
.fig-f10-d .f10d-note{font-size:12px;color:#555;margin-top:2px;}
.fig-f10-d .f10d-cards{display:flex;flex-wrap:wrap;gap:10px;margin-top:12px;}
.fig-f10-d .f10d-card{flex:1 1 180px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;}
.fig-f10-d .f10d-card b{display:block;font-size:18px;}
.fig-f10-d .f10d-card span{font-size:12px;color:#555;}
.fig-f10-d .f10d-key{margin-top:10px;font-size:13px;}
</style>
<div class="f10d-title">图 D（§9）：双模数据流决定搬运量，而实测的算力 / 带宽利用率都很低——算子级 2.74× 到端到端只剩 1.40×</div>
<div class="f10d-legend"><span><i class="f10d-sw" style="background:#90caf9;"></i>Input-Broadcast</span><span><i class="f10d-sw" style="background:#ffcc80;"></i>Weight-Broadcast</span><span><i class="f10d-sw" style="background:#ef9a9a;"></i>CPU 基线（Cortex-A9 + NEON）</span><span><i class="f10d-sw" style="background:#a5d6a7;"></i>CPU + FPGA 加速器</span><span>① 每组按组内最大值归一化；② 全部按 CPU 端到端 2.04 s 归一化</span></div>
<div class="f10d-panels">
<div class="f10d-panel">
<div class="f10d-h">① 单层片外搬运量（本文按 §6.3 公式估算，非实测）</div>
<div class="f10d-group">ViT-T QKV 层（N=197, M=576, K=192）：行少列宽 → 广播输入</div>
<div class="f10d-bar"><span class="lbl">Input-Broadcast（选中）</span><span class="trk"><span class="fil ib" style="width:64.2%;"></span></span><span class="val">654 KB</span></div>
<div class="f10d-bar"><span class="lbl">Weight-Broadcast</span><span class="trk"><span class="fil wb" style="width:100%;"></span></span><span class="val">1.02 MB</span></div>
<div class="f10d-note">Input-Broadcast 省 1.56 倍；N=197 在 WB 下要补到 384，近一半输入流量是 padding</div>
<div class="f10d-group">MobileViT 早期卷积（N=65,536, M=32, K=144）：行多列窄 → 广播权重</div>
<div class="f10d-bar"><span class="lbl">Input-Broadcast</span><span class="trk"><span class="fil ib" style="width:100%;"></span></span><span class="val">53.2 MB</span></div>
<div class="f10d-bar"><span class="lbl">Weight-Broadcast（选中）</span><span class="trk"><span class="fil wb" style="width:26.7%;"></span></span><span class="val">14.2 MB</span></div>
<div class="f10d-note">Weight-Broadcast 省 3.74 倍；IB 要为 32 列加载 192 列的权重</div>
</div>
<div class="f10d-panel">
<div class="f10d-h">② 延迟（PYNQ-Z2 实测，INT8 TFLite，100 次平均）</div>
<div class="f10d-group">算子级：FC + CONV 的执行时间，DeiT-T</div>
<div class="f10d-bar"><span class="lbl">CPU（NEON）</span><span class="trk"><span class="fil cpu" style="width:47.1%;"></span></span><span class="val">0.96 s</span></div>
<div class="f10d-bar"><span class="lbl">CPU + FPGA</span><span class="trk"><span class="fil acc" style="width:17.2%;"></span></span><span class="val">0.35 s → 2.74×</span></div>
<div class="f10d-group">算子级：FC + CONV 的执行时间，ViT-T</div>
<div class="f10d-bar"><span class="lbl">CPU（NEON）</span><span class="trk"><span class="fil cpu" style="width:46.1%;"></span></span><span class="val">0.94 s</span></div>
<div class="f10d-bar"><span class="lbl">CPU + FPGA</span><span class="trk"><span class="fil acc" style="width:17.6%;"></span></span><span class="val">0.36 s → 2.61×</span></div>
<div class="f10d-group">端到端：ViT-T 整网（含不卸载的 Other 算子）</div>
<div class="f10d-bar"><span class="lbl">CPU（NEON）</span><span class="trk"><span class="fil cpu" style="width:100%;"></span></span><span class="val">2.04 s</span></div>
<div class="f10d-bar"><span class="lbl">CPU + FPGA</span><span class="trk"><span class="fil acc" style="width:71.6%;"></span></span><span class="val">1.46 s → 1.40×</span></div>
<div class="f10d-note">差距由 Amdahl 定律决定：f ≈ 0.46、s ≈ 2.6 → S_e2e ≈ 1.40</div>
</div>
</div>
<div class="f10d-cards">
<div class="f10d-card"><b>2.98 GMAC/s</b><span>实测有效算力，只有峰值 38.4 GMAC/s 的约 7.8%</span></div>
<div class="f10d-card"><b>0.81 ms / tile 步</b><span>ViT-T 共 442 步；一个 QKV tile 步的纯计算只需约 61 µs</span></div>
<div class="f10d-card"><b>≈ 90 MB/s</b><span>卸载层约 32 MB 的带宽需求，远低于 DDR 可用带宽</span></div>
<div class="f10d-card"><b>2.19–2.29 W</b><span>整板功耗；ViT-T 能量 3.53 J → 3.31 J（1.07×）</span></div>
</div>
<div class="f10d-key">看这张图要抓住的一点：左图说明"选对数据流"能把单层搬运量压下 1.5–3.7 倍，右图说明实测瓶颈根本不在搬运也不在算力——有效算力不到峰值的 8%、带宽需求只有约 90 MB/s，时间花在 tile 级同步握手上，所以 2.74× 的算子级加速经 Amdahl 定律稀释后只剩 1.40×。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| CPU 上算子耗时画像（Table II） | Zynq-7000 CPU，SECDA-TFLite 画像工具 | — | ViT-T：FC 45.14% / CONV 1.22% / Other 53.64%；MobileViT-S：16.20 / 29.93 / 53.87；EfficientViT-b1：0.54 / 40.29 / 59.17 | 不同模型的 FC/CONV 比例差异巨大 | 只统计时间占比，不统计各层形状 |
| 延迟与能量（Table V） | PYNQ-Z2，200 MHz，INT8 TFLite，100 次平均 | 同板 Cortex-A9 + NEON | ViT-T 2.04→1.46 s（1.40×），DeiT-T 2.04→1.46 s（1.40×），Swin-T 7.67→5.68 s（1.35×），MobileViT-S 4.27→3.42 s（1.25×），EfficientViT-b1 1.71→1.377 s（1.24×）；能量增益 1.07×、1.09×、1.03×、0.98×、0.93× | 端到端加速与算子级加速（2.61×、2.74×、2.05×、1.77×、2.00×）随卸载比例变化 | 无各创新的消融；无 FPGA 加速器对比实验 |
| 资源利用率（Figure 3、§V-B2） | PYNQ-Z2 | — | BRAM 83.9%、DSP 71.8%、LUT 69.3% | 设计紧贴器件预算 | 4 个核心会超出 BRAM 的说法未给出数据 |
| 与已有工作的比较（§V-C） | 定性比较 | ViTA、Cao et al.、Shao et al.、M2ViT | 功耗 2.19–2.29 W，对比 18.2–39 W | 端侧平台上的实测可行性 | 平台差异太大，无法比吞吐或能效 |

**公平性**【原文】：CPU 基线开启 NEON，100 次取平均；为避免 FPGA 逻辑的静态功耗影响 CPU-only 测量，基线使用只含系统设计的最小 bitstream（§V-A）；加速器执行的是未修改的 INT8 TFLite 模型，精度与软件一致。

**统计口径**。算子级加速比是"CPU 执行 FC+CONV 的时间 / CPU+加速器执行 FC+CONV 的时间"，例如 DeiT-T $(0.93+0.03)/(0.34+0.01)=2.74$；端到端加速比是总时间之比。前者不含"Other"算子，后者含。论文把两者都报了出来，并明确用 Amdahl 定律解释差距，口径是清楚的。需要注意，加速器执行 FC/CONV 的时间包含了 CPU 侧 im2col、驱动拷贝与同步的开销，并非纯硬件时间。

**消融**。论文没有报告"只启用一种数据流"或"$T_K$ 取更小值"的对照实验，所以无法从数据上分离双模数据流与单趟累加各自贡献了多少；§III-C 关于"四个模型完全不需要深度分块"的陈述是对 $K$ 分布的事实描述，不是性能证据。

**实测值、上界与估算值的区分**。为避免把不同性质的数字混在一起，把本文涉及的关键数字分成三类：

| 数字 | 性质 | 来源 |
|---|---|---|
| ViT-T 端到端 2.04 s → 1.46 s，FC+CONV 0.94 s → 0.36 s | 论文实测（100 次平均） | Table V |
| 算子级 2.61×、端到端 1.40× | 论文实测 | Table V |
| 整板功耗 2.19–2.29 W | 论文实测 | §V-C |
| PE 峰值 38.4 GMAC/s（192 MAC/周期 × 200 MHz） | 由源码结构推出的理论上界 | 【推导】`PE.sc.h` |
| 有效算力 2.98 GMAC/s（利用率约 7.8%） | 本文由实测延迟与 MAC 数估算 | 【推演】§9.1 |
| 卸载层搬运量约 32 MB、带宽需求约 90 MB/s | 本文由 §6.3 公式估算 | 【推演】§9.2 |
| 每 tile 步约 0.81 ms | 本文由 tile 步数与实测时间估算 | 【推演】§9.3 |
| Input-Broadcast 比 Weight-Broadcast 省 1.56×（ViT-T QKV）、Weight-Broadcast 省 3.74×（高瘦卷积） | 本文公式计算，未经实测 | 【推演】§6.3 |

## 11. 局限性与反例

1. **"Other"算子主导混合模型**【原文】：Softmax、LayerNorm、reshape 等留在 CPU，MobileViT-S 与 EfficientViT-b1 的"Other"占 53.87% 与 59.17%，端到端只有 1.25× 与 1.24×。作者明确表示只有在某个非线性算子成为所有 ViT 变体的一致瓶颈时才会考虑硬件实现它（§III-A）。
2. **im2col 的额外搬运与 CPU 开销**【推演】：3×3 卷积的输入被放大 9 倍，这份放大后的矩阵由 CPU 写入 DDR、再由加速器读回；对 MobileViT 早期 $256\times256\times16$ 的输入，im2col 结果为 $65{,}536\times144\approx9.4$ MB，而原始输入只有 1 MB。论文没有把这部分计入搬运量，CONV 列的加速比（例如 MobileViT-S 的 CONV 从 1.28 s 到 0.84 s）已经包含了 CPU 侧开销，但读者无法得知 im2col 本身占多少。
3. **逐 tile 同步的主机驱动**【推导】：见 §8.4、§9.3，利用率低的主要来源在系统结构而非 PE。
4. **能量并非总能下降**【原文】：EfficientViT-b1 的能量增加 7%，MobileViT-S 略增 2%。
5. **$K>1024$ 的层**【原文】：EfficientViT-b1 的分类层需要沿深度分块；更大的模型（例如宽度 1024 以上的 MLP）会更频繁地触发部分和回写。
6. **动态形状**：tile 尺寸与缓冲深度固定，运行时只切换模式；若输入分辨率改变，$N$ 变化只会改变 $n_{tiles}$，机制仍成立，但论文只评测了两种分辨率。
7. **精度**：累加用 32 位整数，与 TFLite 参考实现一致，余弦相似度 > 99% 是与 CPU 输出比较而非与 FP 模型比较，所以"精度不变"的准确含义是"与 INT8 软件实现一致"。

**值得验证的反例**。**【假设】**对 $M<192$ 但 $N$ 也不大的"小方阵"层（例如混合模型中 $N=64$、$M=64$、$K=64$ 的 1×1 卷积），Algorithm 1 对 FC 的启发式会选 Input-Broadcast，而 $\tilde M$ 要从 64 补到 192，2/3 的权重加载与输出是浪费的。验证方法：用 §8.5 的估算器扫描 TFLite 模型中所有被卸载层的 $(N,M,K)$，统计"启发式选择"与"字节最优选择"不一致的层及其占总时间的比例；若比例显著，把 FC 层也改为按字节数选择（源码中 `VIT_MODE_POLICY` 改为 1 即可），重新测量端到端延迟。

## 12. 面向端侧 AI 编译器的工程迁移

**适用性判断**。FlexViT 是 FPGA 上单层 GEMM 的加速器，不涉及跨层融合，但它处理的三个问题——算子统一、tile 遍历顺序的选择、归约维是否切分——在端侧 NPU 上同样存在，只是"核心"换成了 Cube 单元、"片上缓冲"换成了 UB/L1。它的同步式主机驱动是要避免的反例，而它的搬运量公式可以直接写进编译器的代价模型。

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| FC/CONV 统一为 GEMM | 整网融合时 Conv 与 MatMul 走不同通路，难以统一分块 | 把 Conv 的 $(N,M,K)$ 显式化，用同一套 tiling 规则处理 | NPU 的 Cube 单元通常直接支持卷积，不需要显式 im2col 与 9 倍展开 | 只在编译器内部用 GEMM 视角做代价估算，不下发 im2col | 融合候选子图数量、DDR 字节 |
| 双模数据流（广播谁、切分谁） | 行级 tile 遍历顺序决定哪个操作数驻留 L1/UB | 公式 $B_{IB}-B_{WB}\approx K(\tilde N-\tilde M)$：广播较小的操作数；小维度要计入 $C T$ 对齐的 padding | 单核 NPU 对应 $C=1$，广播变成"在 L1 中保留哪个操作数的 tile" | 把模式选择实现为循环顺序选择（外层 M 还是外层 N） | L1 命中率、DDR 字节、MatMul 延迟 |
| $T_K$ 单趟累加 | 归约维切分导致部分和落 UB/DDR | 单趟条件 $T_N K+T_M K\le$ 可用缓冲；超出时额外 $8$ B/输出/pass | NPU 有 L0A/L0B/L0C 分层，部分和可留在 L0C 而不必到 DDR | 在 tiling 中把 $K$ 的切分设为"尽量不切"，必须切时用 L0C 累加 | L0C 累加次数、输出写回字节 |
| 运行时按层选择模式 | 静态编译与运行时形状的矛盾 | 对形状差异大的层用解析代价而非固定规则 | NPU 编译器通常在编译期已知形状 | 编译期对每层选模式，动态形状时保留两种 kernel | 编译时间、形状覆盖数 |
| 逐 tile 同步驱动 | 算子内多个 tile 的流水线 | 反例：主机等待每个 tile 的输出会吃掉 90% 的时间 | NPU 由硬件队列驱动，无需主机逐 tile 干预 | 用 double buffer 与事件依赖让 tile $t+1$ 的搬运与 tile $t$ 的计算重叠 | Cube 利用率、端到端延迟 |

**归约维切分与 UB 容量**【推演】。以一块 UB 为 192 KB、单核 Cube 的端侧 NPU 为例，若取 $T_N=T_M=64$，两个操作数各占 $64\times K$ 字节（INT8），$K=1024$ 时合计 128 KB，可以单趟；$K=1536$ 时合计 192 KB 已顶满，再考虑输出和对齐就必须切分 $K$。这与 FlexViT 的 $T_K=1024$ 是同一个算术。更常见的情况是 FP16：字节数翻倍，$T_N=T_M=64$ 时 $K$ 只能到 512；要么减小 $T_N$ 或 $T_M$（降低 Cube 利用率），要么切 $K$（增加 L0C 累加和一次额外的 UB 往返）。这就是端侧 GEMM tiling 中"tile 大小—UB 容量—归约切分"的三角权衡，FlexViT 的贡献是给出了一条清晰的单趟判据。

**与 Depth-First 融合的关系**。在行级 depth-first 融合中，上一层输出的若干行会直接被下一层消费；如果下层的 $K$ 很大（例如 MLP 第二层 $K=768$），行块的 $K$ 深度乘积会更快耗尽 UB，迫使融合在 $K$ 方向切分——这与 FlexViT 的"单趟"目标冲突。可行做法是让行块的 $T_N$ 自适应：$T_N\le(\text{UB}-\text{reserve})/(K_{cur}+K_{next})$，再按行高选择驻留、重读或重算策略。

**多分支 DAG 与 Pareto**【推演】。双模选择只依赖单个 GEMM 的 $(N,M,K)$，扩展到多分支图时，分支汇合点之前的层可以各自独立选模式，但汇合层的输入 tile 必须等所有前驱的对应行块就绪，这会限制行块高度。可以分别求"延迟最优"（让每层处于算力/带宽的 Roofline 平衡点）和"DDR 字节最优"（§6.3 的公式加上融合省下的中间张量）两组方案，并维护 Pareto 前沿；融合断点的候选集合由 UB 容量与分支生命周期共同决定。

**把上述问题写成规划问题**【推演，属于迁移建议而非论文结论】。固定参数：Cube 有效算力 $P$、DDR 有效带宽 $BW$、UB 容量 $U$、DMA 启动与同步成本 $\lambda$。决策变量：每层的循环顺序 $o_l\in\{\text{外层 }N,\text{外层 }M\}$、tile 尺寸 $(T_N,T_M)$、归约切分数 $k_l=\lceil K/T_K\rceil$、融合边界集合。状态：已完成的层与 tile、当前驻留 UB 的行块及其位置、UB 占用、流水线各阶段进度；对融合调度还必须记录每个活跃行块的"已被哪些后继消费"，否则无法判断何时可以释放。约束：依赖合法、$T_N K_{cur}+T_M K_{cur}\le U$（单趟条件）、对齐、精度、资源互斥。目标 A：最小化 $\sum_l\max(F_l/P,\ Q_l/BW)+\lambda\cdot(\text{tile 步数})$；目标 B：最小化 $\sum_l Q_l$。小规模子图可以穷举 $(o_l,T_N,T_M,k_l)$ 的组合建立 oracle，再与编译器的启发式对照；大规模图按层独立决策再加汇合点约束做剪枝。这一框架里 FlexViT 贡献的是 $Q_l$ 的解析式与单趟条件，而 $\lambda$ 一项正是 §9.3 观察到的"每步 0.81 ms"在 NPU 上的对应物——在 NPU 上它通常小一到两个数量级，这就是为什么同一个 GEMM 引擎在 NPU 上不必像 FlexViT 那样担心 tile 同步。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 在目标 NPU 上建立 Baseline：ViT-T 的四组 GEMM（$197\times576\times192$、$197\times192\times192$、$197\times768\times192$、$197\times192\times768$）及一个"高瘦"卷积（$65{,}536\times32\times144$，im2col 后） | 原始编译器的默认 tiling | 延迟、DDR 读写字节、Cube 利用率 | 三次运行延迟偏差 < 5%，字节数可用 Profiling 工具复现 |
| E1 | 单个 GEMM 的两种循环顺序（外层 N / 外层 M）与 $K$ 切/不切 | 固定顺序 + 固定 $K$ 切分 | 延迟、L1 命中率、UB 峰值、L0C 累加次数 | 字节数与 §6.3 公式误差 < 15%，延迟变化方向与公式预测一致 |
| E2 | 一个 ViT-T 块（四个 GEMM + LayerNorm + Softmax） | 逐算子执行 | 块延迟、UB 峰值、流水线断点次数 | 块级加速不低于 E1 中最好结果的 80%，UB 不溢出 |
| E3 | 整网 ViT-T 与 MobileViT-S | 原始编译器方案 | 端到端延迟、精度、DDR 总字节、功耗 | 精度在基线容差内，端到端收益达到业务阈值（阈值由业务确定） |

- **输入与硬件**：E1 的 shape 取 ViT-T 的 QKV 层与 MobileViT 风格的卷积各一；硬件为具备 UB 容量与 Cube 利用率计数器的端侧 NPU 开发板。
- **变量**：循环顺序（2 种）× $K$ 切分（单趟 / 2 趟）× double buffer（开 / 关）。
- **采样方法**：每个配置预热 10 次、采样 100 次取中位数与方差；字节数用 Profiling 工具的 DMA 计数器。
- **预期现象**【假设】：宽层在外层 N 顺序下字节更少；高瘦层在外层 M 顺序下字节减少约 3 倍；double buffer 对小 $K$ 层的收益最大。
- **失败判据与排查**：若字节减少但延迟不降，检查 Cube 利用率是否已饱和（此时应以利用率为目标）；若 UB 溢出，先减小 $T_N$ 再考虑切 $K$。
- **建议模块**【推演】：代价模型中新增 `estimate_gemm_bytes(N, M, K, order)`（§8.5 的函数）；tiling pass 中新增"循环顺序选择"和"单趟优先的 $K$ 切分"两个开关；运行时增加 DMA 字节与 Cube 周期的计数接口。优先级：E1 的循环顺序实验可在一天内完成；$K$ 切分与 UB 规划的联动需要长期改造。

## 14. 论文总结与知识卡片

**一句话思想**：用一个 INT8 GEMM 引擎覆盖 ViT 的全部 FC/CONV 层，按层在"广播输入"与"广播权重"之间切换以适应形状差异，并让归约维 $K$ 不切分、部分和全程驻留寄存器。

**核心问题**：资源受限的边缘 FPGA 如何同时高效支持标准 ViT 与混合 ViT。

**关键公式**：$B_{IB}\approx \tilde N K+\frac{\tilde N}{T_N}\tilde M K+\tilde N\tilde M$；$B_{WB}\approx \tilde M K+\frac{\tilde M}{T_M}\tilde N K+\tilde N\tilde M$；当 $T_N=T_M$ 时 $B_{IB}-B_{WB}\approx K(\tilde N-\tilde M)$；单趟条件 $K\le T_K$。

**核心算法**：Algorithm 1——FC 层按 $\tilde M\ge C T_M$ 选模式，CONV 层比较两种模式的估计 DMA 字节数；硬件按模式执行双重 tile 循环。

**收益机制**：并行核心替代 NEON（算子级 1.77–2.74×）；减少 padding 浪费与重复读取（双模）；消除部分和回写（单趟）。

**局限**："Other"算子留在 CPU；im2col 的额外搬运未计入；主机驱动逐 tile 同步导致 PE 利用率低；缺少消融实验。

**工程迁移价值**：搬运量公式与单趟判据可直接进入 NPU 编译器的代价模型；同步驱动是反面教材。

**下一步实验**：在端侧 NPU 上验证循环顺序对字节数与延迟的影响（E1），再评估 UB 约束下的 $K$ 切分策略（E2）。

**可迁移的设计原则**：

1. **广播较小的操作数**——当两个操作数的 tile 尺寸相同时，重复读取量相同，差别只在被广播者的大小；适用于任意 GEMM 分块，不适用于 $T_N\ne T_M$ 或 padding 占比很高的小矩阵（此时应直接比较字节数）。
2. **归约维尽量不切**——片上缓冲能装下整个 $K$ 深度时，省掉的是每个输出 8 B/pass 的往返和一次同步；不适用于 $K$ 远超缓冲的层，此时应把部分和留在片上累加器而非 DDR。
3. **算子统一换硬件简洁**——当两类算子的算术结构相同时，用一个引擎加软件预处理比两个引擎更省资源；不适用于预处理（如 im2col）带来的搬运成为主要开销的场合。
4. **代价模型要算 padding**——按 $C T$ 对齐的浪费在小维度上可能超过数据流本身的差别；适用于任何有固定 tile 对齐的加速器。
5. **别让主机等每个 tile**——计算与搬运的重叠必须发生在比主机往返更细的粒度上；适用于一切有 DMA 启动延迟的系统。

## 15. 学习效果测试

1. 【概念选择】FlexViT 所说的 "depth-first tiling" 指的是：A. 先算完一个 tile 在所有层上的输出再算下一个 tile；B. 在单个 GEMM 内不切分归约维 $K$，部分和留在寄存器；C. 沿输出深度方向优先遍历输出通道；D. 把权重按深度优先顺序加载。
2. 【概念选择】Input-Broadcast 模式下，下列哪一项被加载一次后供多个核心共用？A. 权重 tile；B. 输入 tile；C. bias；D. 输出 tile。
3. 【概念选择】与固定 weight-stationary 数据流的 FC 专用加速器相比，FlexViT 处理混合 ViT 的关键差别是：A. 使用更高的时钟频率；B. 使用更多的 DSP；C. CONV 经 im2col 后与 FC 共用一个 GEMM 引擎并按层切换数据流；D. 把 Softmax 也放到 FPGA 上。
4. 【公式推导】已知 $T_N=T_M=64$、$C=3$，某层 $N=100$、$M=400$、$K=256$。分别计算 Input-Broadcast 与 Weight-Broadcast 的主项搬运字节数，并判断哪种模式更省。
5. 【公式推导】某层 $K=2048$，片上缓冲深度 $T_K=1024$，输出 tile 为 $64\times64$。计算单层的部分和额外搬运字节数，并与输出本身的字节数比较。
6. 【算法手推】用 §7.3 的矩阵 $A$、$W$，但改用 $C=3$、$T_N=T_M=2$ 的 Input-Broadcast 模式，列出每个 tile 步的输入、权重、输出和有效输出个数。
7. 【算法手推】对 §7.3 的例子，若 Algorithm 1 改为"始终比较字节数"，会选哪种模式？总字节数是多少？哪些输出是 padding 产生的无效结果？
8. 【工程设计】在 UB 为 128 KB、FP16 输入的端侧 NPU 上，要使 $K=768$ 的 GEMM 单趟完成，$T_N+T_M$ 最大是多少？若希望 $T_N=T_M$，tile 边长最大是多少？
9. 【工程设计】你要把"按层选择循环顺序"加入 NPU 编译器的 MatMul tiling pass。请写出代价函数的输入、需要修改的 pass 位置以及验证指标。
10. 【反例分析】某混合模型的分类头是 $N=1$、$M=1000$、$K=1536$ 的 GEMM，片上缓冲深度 $T_K=1024$。FlexViT 的机制在这一层会遇到哪些浪费？效率大约是多少？

## 16. 后续阅读建议

**前置论文**：
- Dosovitskiy et al., *An Image is Worth 16x16 Words*（arXiv:2010.11929）——理解 ViT 的 patch 嵌入与 transformer 块结构，对应本文 §II-A。
- Vaswani et al., *Attention Is All You Need*（NeurIPS 2017）——多头注意力与 MLP 的矩阵乘形态，对应本文 §II-A。
- Haris et al., *SECDA-TFLite*（JPDC 2023）与 *SECDA*（SBAC-PAD 2021）——本文的软硬件协同与 delegate 评测框架，对应 §II-C、§V-A。

**直接相关论文**：
- Mehta & Rastegari, *MobileViT*（ICLR 2022）；Liu et al., *EfficientViT*（CVPR 2023）——两类混合 ViT 的结构，对应 §II-B、§III-B 的形状差异。
- Nag et al., *ViTA*（ISCAS 2023）；Wang et al., *ViA*（TCAD 2022）；Li et al., *Auto-ViT-Acc*（FPL 2022）；Zhang et al., *ME-ViT*（HiPC 2023）——FC 主导 ViT 的 FPGA 加速器，阅读时关注它们的数据流与片上缓冲假设，对应 §VI。
- Shao et al.（ISCAS 2024）；Liang et al., *M2ViT*（TVLSI 2025）——混合 ViT 专用加速器，注意它们的平台（ZCU102）与本文的差异，对应 §V-C。

**后续改进方向**【推演】：把 GEMM 引擎嵌入跨层 depth-first 调度以减少中间张量落 DDR；把非线性的 LayerNorm 用整数量化近似放到 PPU 里；把主机驱动改为多 tile 批量描述加 double buffer。建议先读本文 §III 与 §IV，再读上述加速器的数据流章节，最后回到 §9 的性能模型思考"为什么实测利用率低"。

## 17. 参考资料

1. 原文：[FlexViT: A Flexible FPGA-based Accelerator for Edge Vision Transformers](https://arxiv.org/abs/2606.31938)，arXiv:2606.31938v1，2026-06-30。
2. 代码：[gicLAB/FlexViT](https://github.com/gicLAB/FlexViT)，`src/src/secda_delegates/vit_delegate/v9/`。
3. Haris, Gibson, Cano, Agostini, Kaeli. *SECDA-TFLite: a toolkit for efficient development of FPGA-based DNN accelerators for edge inference*. JPDC 173, 2023.
4. Haris, Gibson, Cano, Agostini, Kaeli. *SECDA: Efficient Hardware/Software Co-Design of FPGA-based DNN Accelerators for Edge Inference*. SBAC-PAD 2021.
5. Dosovitskiy et al. *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*. arXiv:2010.11929.
6. Mehta, Rastegari. *MobileViT: Light-weight, General-purpose and Mobile-friendly Vision Transformer*. ICLR 2022.
7. Liu, Peng, Zheng, Yang, Hu, Yuan. *EfficientViT: Memory Efficient Vision Transformer with Cascaded Group Attention*. CVPR 2023.
8. Nag, Datta, Kundu, Chandrachoodan, Beerel. *ViTA: A Vision Transformer Inference Accelerator for Edge Applications*. ISCAS 2023.
9. Liang, Shi, Wang. *M2-ViT: Accelerating Hybrid Vision Transformers with Two-Level Mixed Quantization*. IEEE TVLSI 33(5), 2025.
10. Amdahl. *Validity of the single processor approach to achieving large scale computing capabilities*. AFIPS 1967.

<!-- 事实核对记录
1. 【原文核对】Table II（FC/CONV/Other 占比）、Table III（T_N=T_M=64、T_K=1024、C=3、K_f=16）、Table V（延迟与能量）均逐项对照 arXiv HTML 版 v1；算子级与端到端加速比已用 Table V 数值复算（2.74×、2.61×、2.05×、1.77×、2.00×；1.40×、1.40×、1.35×、1.25×、1.24×）。
2. 【原文核对】资源利用率 83.9%/71.8%/69.3%、功耗 2.19–2.29 W、时钟 200 MHz、余弦相似度 >99%、100 次平均均来自 §V。
3. 【源码核对】EstimateDenseTransferBytes / EstimateMobileTransferBytes 的公式、Scheduler() 的双重循环、PE() 的 192 MAC/周期结构、VIT_MODE_POLICY=2 的分支逻辑，来自 2026-12-23 下载的仓库 main 分支文件。
4. 【推演标注】ViT-T 的 MAC 数（1.074 G）、搬运量（约 32 MB）、有效算力（2.98 GMAC/s）、tile 步数（442）、每步 0.81 ms 均为本文估算，论文未给出；PYNQ-Z2（Zynq-7020）的 220 DSP / 140 BRAM / 53,200 LUT 为器件公开数据。
5. 【口径说明】论文正文未标注会议，本文不写会议名；GitHub 仓库描述自称被 FPL 2026 接收，但该信息不在论文正文中，仅在此记录。
6. 【不确定】"混合算术拆分"在论文中描述为"点积的 8 位放到 LUT、高 8 位放到 DSP"，而源码中是按 SIMD 通道下标把一半乘法放 LUT、一半放 DSP，两种表述不完全一致，本文按源码表述并标注为推导。
-->
