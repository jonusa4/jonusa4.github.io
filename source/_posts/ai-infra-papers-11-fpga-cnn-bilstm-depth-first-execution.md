---
title: AI Infra 论文精读（11）：可穿戴睡眠分期 CNN-BiLSTM 加速器——FFT 快速卷积与 Depth-First 执行
date: 2026-12-23 14:00:00
categories: [论文精读, Depth-First 融合]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, FPGA, CNN, 端侧, 算子融合]
math: true
mermaid: true
---

> 论文：FPGA Acceleration of CNN-BiLSTM for EEG-Based Sleep Staging Featuring FFT-Based Non-Unit Stride Fast Convolution（Aaron Zhou, Yaqian Xu, Chen Chen, James Yen, Weihang Zheng, Mark Zhao, Mingzhe Sun, Naize Yang, Xilin Liu / University of Toronto；Andrew G. Richardson / University of Pennsylvania；IEEE OJCAS 2026，arXiv 2026-10）· [arXiv:2611.00669](https://arxiv.org/abs/2611.00669) · 代码：论文未给出公开代码链接 · 本文约 1.3 万字，阅读约 35 分钟。覆盖范围：arXiv 全文 v1（§I–§VI、Table I–V、Figure 1–14、Algorithm 1–2、Eq. (1)），该版本没有附录。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | FPGA Acceleration of CNN-BiLSTM for EEG-Based Sleep Staging Featuring FFT-Based Non-Unit Stride Fast Convolution |
| 作者与机构 | Aaron Zhou、Yaqian Xu、Chen Chen、James Yen、Weihang Zheng、Mark Zhao、Mingzhe Sun、Naize Yang、Xilin Liu（Edward S. Rogers Sr. Department of Electrical and Computer Engineering, University of Toronto）；Andrew G. Richardson（Department of Neurosurgery, University of Pennsylvania） |
| 发表时间、会议或期刊 | arXiv v1，2026-10-31（cs.AR）；论文 Table IV 自标期刊为 OJCAS（IEEE Open Journal of Circuits and Systems），版权声明为 2026 |
| 原文与官方代码链接 | [arXiv:2611.00669](https://arxiv.org/abs/2611.00669)；论文未提供代码链接 |
| 研究领域 | 可穿戴生物医学信号处理、FPGA 神经网络加速器、FFT 快速卷积、量化 |
| 研究对象及硬件平台 | 单通道 EEG 睡眠分期 CNN-BiLSTM 模型（长卷积核 1280、步长 12）；Xilinx Zynq-7000 XC7Z020（双核 ARM Cortex-A9 作 MCU + FPGA 逻辑），加速器时钟 10 MHz、权重存储时钟 25 MHz，Vivado/Vitis 2020.2 |
| 阅读难度与前置知识 | 中等偏高。需要：步长卷积的定义、线性卷积与循环卷积的关系、overlap-save 分块卷积、radix-2 FFT 的运算量、定点量化与 2 的幂缩放、LSTM 门结构 |
| 复现条件 | Zynq-7000 开发板 + Vivado 2020.2；模型需自行训练（MASS-SS3 数据集，62 受试者，留两受试者交叉验证）；论文未公开 RTL 或训练脚本 |

**一句话总结**：把步长为 $S$ 的长卷积核分解为 $S$ 个单位步长子卷积，并利用傅里叶变换的线性把子卷积的累加搬到频域完成，每个数据块只需要一次 IFFT，从而让 1280 点、步长 12 的瓶颈层运算量下降 20.5 倍，再配合分块卷积、深度优先执行与引擎复用，在一块低端 FPGA 上以 11 mW 完成睡眠分期推理。

**问题、发现、方案、效果、限制**【原文】：睡眠分期模型（如 DeepSleepNet、TinySleepNet 一类 CNN-RNN 结构）依靠长时间窗的卷积提取睡眠波形，第一层往往是上千点长、带步长的卷积核，这类层占模型一半以上的运算，而现有 CNN 加速器针对小卷积核设计，Winograd 或小点数 FFT 对长核非单位步长并不高效（§I、§II-B）。作者发现两点：（1）步长分解可以把非单位步长卷积写成 $S$ 个单位步长子卷积之和，而傅里叶变换是线性的，所以这 $S$ 个子卷积可以在频域相加，最后只做一次 IFFT，避免了"每个子卷积一次 IFFT"的 $O(SN\log N)$ 后处理（§II-B）；（2）这个频域累加在结构上像一个卷积，因此可以复用卷积引擎做复数乘加，让卷积引擎与 FFT 引擎并发工作（§III-B）。据此他们提出了频域累加的 FFT 快速卷积、overlap-save 分块卷积、深度优先执行、CNN/BiLSTM 统一引擎、2 的幂（PoT）量化与 tanh/sigmoid 共享查找表，并在 Zynq-7000 上实测：瓶颈层运算量降 20.5×，整网运算量降 2.27×，访存降 2.74×，BRAM 降 4.53×，推理 4.162 s，端到端相对常规实现理论下限加速 1.86×，动态功耗 11 mW，精度相对浮点仅降 0.11%。限制在于：FFT 只用在了第一层（用到 Detail 路径会使模型体积增大过多）、8 比特量化精度崩塌、Zynq-7000 只是验证平台而非最终可穿戴目标（§IV-A、§IV-B、§V）。

**全文阅读地图**：背景与模型（§II-A：CNN-BiLSTM 结构、Shape/Detail 双路径）→ 核心算法（§II-B：步长分解 + 频域累加 + 预计算权重与共轭对称 + 成对 IFFT；§II-C：PoT 量化与 FFT 级间位宽策略）→ 硬件（§III-A 系统结构；§III-B 卷积引擎、FFT 引擎、分块卷积与并发调度；§III-C BiLSTM 引擎与 LUT）→ 实验（§IV-A 运算量与访存；§IV-B SQNR 与精度；§IV-C 资源、功耗、延迟与加速因子）→ 讨论（§V：与睡眠分期及通用加速器对比，提出 GOPS/W/DSP）→ 结论（§VI）。

## 3. 背景知识与技术演进

### 3.1 技术演进：从直接卷积到频域累加

**最原始的方案：直接卷积**。一维步长卷积 $y[n]=\sum_{k}x[nS+k]\,w[k]$ 的直接实现每个输出做 $K$ 次乘加。EEG 采样率低（论文用 256 Hz），30 秒一个 epoch 只有 7680 个样本，在 DSP 或 MCU 上逐层算并不困难，所以早期可穿戴睡眠分期多用手工特征加决策树或阈值判决（Table IV 中 Imtiaz et al. 的 24 比特决策树、Kassiri et al. 的滤波加阈值）。当模型转向深度学习、卷积核长到上千点时，第一层的乘加数达到千万级（§4 会算出 8,750 万），直接卷积成了功耗大头。

**第一代改进：Winograd 与小点数 FFT**。面向图像 CNN 的加速器用 Winograd 变换减少乘法，或用 4 点、8 点 FFT 做快速卷积（§II-B、Table I）。这些方法针对 3×3、7×7 这样的小卷积核，在 AlexNet、VGG 上效果很好。它们处理步长的方式是"算出全部输出再丢掉多余的"（Table I 中标注为 "None (discards)"）。

**规模变化带来的瓶颈**。当卷积核长到 1280、步长为 12 时，两条路都不通：Winograd 要把长核切成小块再合并，控制与数据搬运开销随核长恶化；常规 FFT 流水线若按单位步长算出全部 6400 个输出再每 12 个取 1 个，就浪费了 11/12 的频域乘法与 IFFT（§II-B）。已有的步长分解方法（论文引用的 [23]、[24]）把非单位步长卷积拆成 $S$ 个单位步长子卷积，但它们围绕 Winograd 设计、在时域累加；若直接把分解与 FFT 结合，就要对每个子卷积各做一次 IFFT，后处理复杂度变成 $O(SN\log N)$（Table I 第三行）。

**本文的位置**：保留步长分解，但把中间累加移到频域——每个数据块只做一次 IFFT，后处理回到 $O(N\log N)$（Table I 最后一行）；同时把频域累加"像卷积"的结构变成硬件优势，复用卷积引擎。作者称这是首次把大点数 FFT 卷积用于长核层并显式解决非单位步长的低效问题（§II-B）。

### 3.2 关键前置概念

**步长卷积**。直观例子：输入 $x=[1,2,3,4,5,6]$，核 $w=[1,1]$，步长 $S=2$，则输出为 $[x_0+x_1,\ x_2+x_3,\ x_4+x_5]=[3,7,11]$，每两个样本取一个窗口起点。输出长度 $\lfloor (L-K)/S\rfloor+1$。

**用 FFT 做线性卷积**。时域卷积等于频域相乘：$\mathrm{DFT}(a\ast b)=\mathrm{DFT}(a)\cdot\mathrm{DFT}(b)$。但 $N$ 点 DFT 对应的是长度为 $N$ 的**循环**卷积，要让循环卷积的结果等于线性卷积，需要 $N\ge L+K-1$；否则首尾会"绕回"互相污染。$N$ 点 radix-2 FFT 的运算量是 $\frac{N}{2}\log_2N$ 个蝶形运算，每个蝶形含一次复数乘法和两次复数加法。

**overlap-save 分块卷积**。当输入很长时，把输入切成相邻有重叠的块，每块做 $N$ 点循环卷积，只保留未被污染的后半段。重叠量等于核长减一，每块有效输出等于 $N$ 减去核长加一。本文的 "block convolution" 就是在降采样后的信号上做 overlap-save。

**步长分解**。把核 $w$ 按下标模 $S$ 分成 $S$ 组，输入也按同样的相位降采样，则步长卷积等于 $S$ 个单位步长子卷积之和（§6.2 给出推导）。这是一个纯代数恒等式，不改变运算量，改变的是每条子卷积的核长——从 $K$ 变成约 $K/S$。

**PoT 量化**。把浮点缩放因子限制为 2 的幂，于是量化与反量化都变成移位，不需要乘法器（§II-C）。表示范围满足 $\text{range}\approx \text{scale}\times2^{\text{bitwidth}}$。

**LSTM 的门结构**。LSTM 每个时间步要算遗忘门、输入门、单元门、输出门四个仿射变换（都是矩阵乘），再经过 sigmoid 与 tanh 两个非线性；双向 LSTM 对正反两个方向各做一遍。权重在每个时间步复用，状态（隐状态、单元状态）必须保留（§III-C）。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 直接卷积（MCU/DSP/FPGA MAC 阵列） | 每个输出 $K$ 次乘加 | 结构简单、延迟稳定 | 长核层运算量大，8,750 万次乘加 | 只保留给短核层 |
| Winograd / 常规小点数 FFT（Table I 前两行） | 小核变换域乘法；步长靠丢弃多余输出 | 小核上乘法少 | 长核需切块合并；非单位步长浪费 $1-1/S$ 的输出 | 大点数 FFT + 频域累加 |
| 步长分解（Winograd 版）或分解 + FFT、时域累加 | 拆成 $S$ 个单位步长子卷积 | 解决步长浪费 | 每个子卷积一次 IFFT，$O(SN\log N)$ | 频域累加，每块一次 IFFT，$O(N\log N)$ |
| 专用 LSTM 加速器（§III-C 引用的 [37]–[39]） | 独立的循环网络计算单元与 DRAM/BRAM 调度 | LSTM 吞吐高 | 资源与功耗对可穿戴场景过高 | 复用卷积引擎做门运算，LUT 做激活 |
| 本文 | 频域累加 FFT 卷积 + 分块 + 深度优先 + 引擎复用 + PoT 量化 | 4 个 DSP、11 mW、精度损失 0.11% | FFT 只覆盖一层；Zynq-7000 非最终平台；无代码 | — |

## 4. 问题定义与瓶颈分析

**输入、输出与目标**【原文】。输入是 30 秒、256 Hz 采样、0.5–44 Hz 带通滤波的单通道 F4-LER EEG 片段（7680 个样本）；输出是五分类睡眠分期（N1–N3、REM、清醒）。目标是可穿戴、闭环神经调控场景下的实时、低功耗推理，约束是极少的外部存储访问（权重在外部 flash 或片上 SRAM）和很小的硬件资源。

**模型结构与计算热点**【原文】。Shape 路径用 1280 点长核捕捉当前 epoch 的 Delta 波与 K 复合波等低频特征，输出 $128\times5$ 的 $a_{shape}$；Detail 路径用 128 点核处理连续三个 epoch，提取睡眠纺锤波等高频特征，输出 $128\times4$ 的 $a_{detail}$；BiLSTM 在 Detail 特征上建模 epoch 之间的依赖，最后与两路特征拼接后经全连接层分类（§II-A、Fig. 1）。第一层 1280 点、步长 12 的卷积占模型总运算量的一半以上（§I、§II-B）。

**瓶颈的定量刻画**【推演，按论文给出的参数计算】。第一层输入 7680 点、核长 1280、步长 12、输出通道 128：输出长度 $\lfloor(7680-1280)/12\rfloor+1=534$，乘加数 $534\times1280\times128=87{,}490{,}560\approx8{,}750$ 万，与论文 Fig. 10 的"约 87M"一致。如果改用常规 FFT 流水线按单位步长计算，需要得到 $7680-1280+1=6401$ 个输出，再每 12 个取 1 个，频域乘法与 IFFT 的工作量是所需值的 12 倍。

**三个根因**。

1. **长核 × 非单位步长的算法复杂度**：直接卷积的代价正比于 $K$，而步长只减少了输出数，没有减少每个输出的乘加数；常规 FFT 又无法利用步长。
2. **循环网络的串行依赖与权重体积**：BiLSTM 每个时间步都要用全部门权重，若权重放在片外就会反复搬运；非线性激活需要专门的函数单元（§III-C）。
3. **片上存储容量**：长核层的全部权重（$128\times1280\times2$ B 约 330 KB）无法一次放入 BRAM，中间结果也会撑大数据存储器（§III-B、Fig. 13）。

**为什么现有方案不能直接解决**。Table I 对此做了归纳：Winograd 不适合大核；常规 FFT 的复杂度 $O(N\log N)$ 是按"算出全部分辨率输出"计的，非单位步长下大部分输出被丢弃；步长分解加 FFT 的直接组合需要 $S$ 次 IFFT。本文要同时解决"少算"（频域累加）、"少存"（分块与深度优先）、"少搬"（引擎复用、权重就地）三个问题。

## 5. 核心洞察与创新点

### 5.1 创新一：频域累加，每块一次 IFFT

- **观察**：步长分解后的子卷积之和是线性的，而 DFT 也是线性的（§II-B）。
- **为什么可利用**：$\mathrm{IDFT}(\sum_i X_i\cdot W_i)=\sum_i\mathrm{IDFT}(X_i\cdot W_i)$，所以不必对每个子卷积分别做 IFFT 再在时域相加，可以先把频域乘积全部加完，再做一次 IFFT。
- **改变了哪一步**：把"分解 + FFT"方法中的时域累加改为频域累加，IFFT 次数从每块 $S$ 次降为每块 1 次。
- **收益机制**：减少计算——后处理复杂度从 $O(SN\log N)$ 回到 $O(N\log N)$；§6.3 算出在瓶颈层上相当于把 IFFT 的实数乘法从约 275 万降到约 92 万（按本文的计数口径）。
- **代价**：需要在片上保存每个输出通道的频域累加器（$C_{out}\times N$ 个复数）；权重以频域形式存储，体积增大（§5.4）。
- **去掉会怎样**【推演】：每个子卷积一次 IFFT，IFFT 次数乘以 $S=12$，频域法的优势会被抵消大半。
- **归类**【推导】：步长分解是已有技术，频域累加是本文的新贡献，属于"利用线性性做代数重结合"的算法创新。

### 5.2 创新二：分块卷积与深度优先执行

**分块卷积**【原文】：硬件使用固定 $N$ 点 FFT，为适配不同层的大小，采用 overlap-save 策略把长输入切成块，块之间重叠 $(\lceil K/S\rceil-1)$ 个降采样样本、前进 $H=N-(\lceil K/S\rceil-1)$，IFFT 后丢弃前 $\lceil K/S\rceil-1$ 个样本，保留 $N-\lceil K/S\rceil+1$ 个有效输出（§III-B）。作者选择 overlap-save 而非 overlap-add，是为了避免存储并累加重叠区域的额外开销。

**深度优先执行的命名辨析**。【原文】§III-B 说："对标准卷积和非单位步长 FFT 卷积都采用深度优先执行策略……通过深度优先地执行分解算法，把额外的存储开销从 $O(NS)$ 降到 $O(N)$"；同节还说卷积引擎"使用深度优先执行的数据通路来减少片上存储"，并沿通道维划分卷积层，使"每个 PE 任一时刻只需在片上保存至多 1280 个权重"。**【推导】**综合这几处描述，本文的"depth-first"有两层含义，都不是跨层的层间融合：（1）**在分解算法内部沿分解下标深度优先**——按子卷积编号 $i=0,1,\dots,S-1$ 逐个完成"FFT → 与所有输出通道的频域权重相乘 → 累加"的全部步骤，再处理下一个 $i$，这样任一时刻只需保存一份输入频谱 $X_i$（$O(N)$），而不是先把 $S$ 份频谱都算出来存着（$O(NS)$）；（2）**在常规卷积中沿输出通道深度优先**——一个 PE 把一个输出通道的权重流完、算完，再换下一个通道，输入激活在所有通道间共享，权重缓冲只需容纳一个通道的 1280 个权重。这与本系列其他论文中"先算完一个 tile 在所有层上的结果再换 tile"的 depth-first 层间融合是不同的概念，但它解决的是同一个问题：限制任一时刻必须驻留的工作集。

- **收益机制**：减少片内峰值占用——数据存储器的 BRAM 用量降低 4.53 倍（Fig. 13(b)，与分块策略合计）。
- **代价**【推演】：输出通道串行意味着输入激活要被读 $C_{out}$ 遍（从共享的激活存储器读），并行度受 PE 数限制；沿分解下标深度优先则要求 FFT 引擎与卷积引擎按步交替，调度更复杂。
- **归类**【推导】：这是调度层面的工程贡献，核心思想（按生产者—消费者顺序逐项完成以压缩工作集）与层间融合的 depth-first 同源。

### 5.3 创新三：引擎复用与并发调度

- **观察**：频域累加 $\sum_i X_i[k]\,W_{c,i}[k]$ 对固定的频点 $k$ 是沿 $i$ 的点积，把 $i$ 看作输入通道、$c$ 看作输出通道，它就是一个复数域的 $1\times1$ 卷积（§II-B 称其"本身像一个卷积"）；BiLSTM 的门运算是矩阵乘，也能由乘加阵列完成（§III-C）。
- **为什么可利用**：卷积引擎的 PE 本来就是乘加单元，只要支持复数乘法，就能在 FFT 引擎做 IFFT 的同时完成频域累加。
- **改变了哪一步**：传统设计为 FFT 后处理和 BiLSTM 各配专门单元；本文让一个卷积引擎同时承担常规卷积、全连接、复数逐点乘加和 BiLSTM 的门运算。
- **收益机制**：减少硬件冗余（只用了 4 个 DSP、3065 个 LUT，Table V），并通过 Fig. 6 的调度让 IFFT、复数乘加与权重传输并行，缩短关键路径。
- **代价**：控制逻辑更复杂；权重传输一度成为关键路径，作者把权重存储时钟设为加速器时钟的 2.5 倍（25 MHz 对 10 MHz）来缓解（§IV-C）。
- **去掉会怎样**【推演】：需要额外的复数乘法器阵列与 LSTM 单元，DSP 与功耗都会上升，与 11 mW 的目标冲突。

### 5.4 创新四：PoT 量化与 FFT 级间位宽策略

**【原文】**：对激活、权重、偏置使用统一位宽、各自独立的 2 的幂缩放因子；常规卷积输出在 16 比特推理时可增长到 42 比特、8 比特时 26 比特，部分和寄存器分别为 48 比特与 30 比特；FFT 流水线比较两种策略（Table II）——策略 1 保留各级全部比特（17→24 比特逐级增长），策略 2 每级截断回 16 比特，前者理论/仿真 SQNR 为 97.8/98.1 dB、RAM 1.5 KB，后者为 63.1/63.6 dB、1.0 KB；作者选择策略 1，因为多出的 0.5 KB 相对权重存储可忽略，且其量化噪声集中在 FFT 前几级，正好匹配 DIT FFT 第一级无需旋转因子乘法的特点（§II-C）。

- **归类**【推导】：PoT 量化与级间位宽分析来自前人工作（论文引用 [27]–[31]），本文的贡献是把它们组合到 FFT 卷积路径上并选定策略。
- **代价**：16 比特是下限——8 比特 PoT 使精度下降约 12.2%，且无法在 FFT 路径上维持（§IV-B）。

### 5.5 创新五：tanh/sigmoid 共享查找表

**【原文】**Eq. (1)：$\sigma(x)=\frac12\big(1+\tanh(x/2)\big)$，所以算出 $\tanh(x/2)$ 后再移位、加一即可得到 sigmoid，两个函数共用一张 38 项、12 比特的 LUT；LUT 在 $[0,1]$ 区间用 16 个非均匀分布的点以适应 tanh 在零附近较大的导数，并只存正半轴（§III-C、Fig. 8）。

**新旧方案对照与数据流图**：

| 维度 | 分解 + FFT、时域累加 | 本文：频域累加 |
|---|---|---|
| 每块 IFFT 次数 | $S$ | 1 |
| 后处理复杂度 | $O(SN\log N)$ | $O(N\log N)$ |
| 频域累加器 | 不需要（时域累加） | 需要 $C_{out}\times N$ 个复数 |
| 频域乘法可否复用卷积引擎 | 各子卷积独立，复用价值低 | 累加即 $1\times1$ 复数卷积，可与 IFFT 并发 |
| 权重存储 | 可存时域分解核 | 存频域分解核，利用共轭对称只存 $N/2+1$ 点 |

```text
输入块（降采样相位 i=0..S-1，每块 N 点，含 106 点重叠）
   │
   ├─► FFT 引擎：对相位 i 做 N 点 DIT FFT ──► X_i[k]（k = 0..N/2，共轭对称）
   │                                                │
   │                                                ▼
   │        卷积引擎（复数 MAC）：对每个输出通道 c：Y_c[k] += X_i[k]·W_{c,i}[k]
   │                                                │  ← 权重缓冲（频域核，W_{c,i}）
   │                                                ▼
   └─ 下一个相位 i+1（深度优先）              所有 i 完成后：两通道打包 Y_{2c}+jY_{2c+1}
                                                        │
                                                        ▼
                                                 FFT 引擎做 IFFT → 实部/虚部分离
                                                        │
                                                 丢弃前 106 点，保留 150 点有效输出
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：本文的"depth-first"指的是在分解算法内沿子卷积下标、在常规卷积内沿输出通道逐项算完再换下一项，以把工作集压到 $O(N)$ 或"一个通道的权重"；频域累加则是把 IFFT 推迟到所有子卷积求和之后。两者都不是跨层融合。</div>

**图 A（§5）：整体机制——MCU 分块送入，FFT 引擎与卷积引擎按相位深度优先配合，频域累加完再做 IFFT；同一个卷积引擎还兼做常规卷积、全连接和 BiLSTM 的门运算**

```mermaid
graph LR
    subgraph MCU[MCU 调度与数据存储器 BRAM]
        IN["降采样相位输入 x_i<br/>L'=640 样本 / 相位"] --> BLK["overlap-save 分块<br/>重叠 106 / 前进 150 / 共 4 块"]
    end
    subgraph ACC[FPGA 加速器 10 MHz 权重时钟 25 MHz]
        FFT["FFT 引擎<br/>256 点 DIT 单乘法器"] --> CMAC["卷积引擎 复数 MAC<br/>深度优先：先 i=0..11 再逐通道 c"]
        CMAC --> YACC["频域累加器 Y_c[k]<br/>C_out×129 个复数"]
        YACC --> PACK["两个实通道打包<br/>Y_2c + j·Y_2c+1"]
        PACK --> IFFT["FFT 引擎做 IFFT<br/>每块每对通道 1 次"]
        IFFT --> DROP["丢弃前 106 点<br/>保留 150 点有效输出"]
        CMAC --> CONV["常规卷积 / 全连接<br/>按输出通道深度优先"]
        LSTE["BiLSTM 引擎<br/>门矩阵乘交给卷积引擎<br/>LUT 共享 tanh / sigmoid"] --> CMAC
    end
    WM[("权重存储<br/>频域核 W_c,i 只存 129 点<br/>每块 0.77 MB")] -->|"权重流 25 MHz"| CMAC
    BLK -->|"每块每个相位 256 点"| FFT
    DROP --> OUT["第一层输出 y_c<br/>L_out=534"]
    CONV --> OUT2["ReLU / 移位量化 / MaxPool<br/>写回数据存储器"]
    classDef host fill:#e8f5e9,stroke:#2e7d32,color:#000;
    classDef fpga fill:#e3f2fd,stroke:#1565c0,color:#000;
    classDef mem fill:#ffe0b2,stroke:#ef6c00,color:#000;
    class IN,BLK,OUT,OUT2 host;
    class FFT,CMAC,YACC,PACK,IFFT,DROP,CONV,LSTE fpga;
    class WM mem;
```

看这张图要抓住的一点：第一层的每个数据块要走"12 次 FFT → 128 个通道的复数乘加累加 → 64 次 IFFT"这条路，IFFT 被推迟到所有相位累加完之后，所以每块只做 1 轮 IFFT；而常规卷积、全连接和 BiLSTM 门运算都复用同一个卷积引擎，这是 DSP 只用 4 个的原因。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值（瓶颈层） | 是否决策变量 |
|---|---|---|---|---|
| $L$ | 输入长度 | 样本 | 7680 | 否 |
| $K$ | 卷积核长度 | 抽头 | 1280 | 否 |
| $S$ | 步长 | 样本 | 12 | 否 |
| $C_{out}$ | 输出通道数 | 个 | 128 | 否 |
| $L_{out}$ | 输出长度 | 样本 | 534 | 否 |
| $i$ | 分解下标（相位） | 0..$S-1$ | 0..11 | 遍历顺序是决策 |
| $K'$ | 降采样后的子核长度 $\lceil K/S\rceil$ | 抽头 | 107 | 否 |
| $L'$ | 降采样后的输入长度 $\lceil L/S\rceil$ | 样本 | 640 | 否 |
| $N$ | FFT 点数 | 点 | 256 | **是**（§IV-A 选择） |
| $H$ | 每块前进的样本数 | 样本 | 150 | 由 $N,K'$ 决定 |
| $n_{blk}$ | 数据块数 | 块 | 4 | 由 $L',H$ 决定 |
| $b$ | 位宽 | 比特 | 16 | **是**（§IV-B 选择） |
| $scale$ | PoT 缩放因子 | 2 的幂 | 每层/每张量独立 | **是**（训练后标定） |

### 6.2 步长分解的推导

**它解决什么问题**：把一个步长为 $S$ 的卷积改写成 $S$ 个单位步长子卷积之和，使每个子核长度缩小约 $S$ 倍。

**出发点**：步长卷积（互相关形式）$y[n]=\sum_{k=0}^{K-1}x[nS+k]\,w[k]$，$n=0,\dots,L_{out}-1$。

**变换**：把核下标写成 $k=jS+i$，其中 $i\in[0,S)$ 是相位、$j\in[0,\lceil K/S\rceil)$，则

$$y[n]=\sum_{i=0}^{S-1}\sum_{j}x[nS+jS+i]\;w[jS+i]=\sum_{i=0}^{S-1}\sum_{j}\underbrace{x[(n+j)S+i]}_{x_i[n+j]}\;\underbrace{w[jS+i]}_{w_i[j]} .$$

**每一项的含义**：$x_i[m]=x[mS+i]$ 是输入的第 $i$ 个降采样相位，$w_i$ 是核的第 $i$ 个相位。于是

$$y=\sum_{i=0}^{S-1}x_i\star w_i,\qquad (x_i\star w_i)[n]=\sum_{j}x_i[n+j]\,w_i[j],$$

即 $S$ 个单位步长互相关之和（对应论文 Algorithm 1 `Decompose(A, s)` 把 $A[j\cdot s+i]$ 放到第 $i$ 行，Algorithm 2 `Decompose_convolution` 对每行做 `conv_1d` 后逐元素累加）。

**成立条件**：分解是恒等式，对任意 $K$、$S$、$L$ 成立。子核长度不等：$K=1280=12\times106+8$，所以 $i<8$ 的子核长 107、$i\ge8$ 的长 106。**【原文】**较短的子核前面补一个零以便与较长子核的输出对齐（§II-B）。**【推导】**原因是硬件用的是"时间反转核 + FFT 线性卷积"形式：长度为 $K_i$ 的子核做线性卷积时，输出相对互相关结果偏移 $K_i-1$，把短核补到统一长度 $K'$ 后偏移一致，各子卷积才能逐点相加（§7.3 用小例子验证）。注意补零的位置：按本文推导，零应加在**时间反转之后**的子核前面（等价于原域子核的末尾），§8.3 的参考实现按此顺序编写并经直接卷积核对。

**数值核对**：降采样后 $L'=640$，$K'=107$，单位步长子卷积的输出长度 $640-107+1=534$，与直接计算的 $L_{out}$ 一致。

### 6.3 运算量：直接卷积、时域累加与频域累加

**直接卷积**：$C_{direct}=L_{out}\cdot K\cdot C_{out}=534\times1280\times128=87{,}490{,}560$ 次乘加。

**分解 + FFT、时域累加**【推导】：每个数据块、每个相位 $i$：一次输入 FFT（输入与通道无关，所有输出通道共享）、每个输出通道一次频域乘法、每个输出通道一次 IFFT。IFFT 次数为 $S\times C_{out}$（或成对处理减半）。

**频域累加**【推导】：IFFT 推迟到所有相位累加之后，每块每通道只需一次 IFFT。

**$N$ 点 radix-2 FFT 的实数乘法数**【推导】：$\log_2N$ 级、每级 $N/2$ 个蝶形，每个蝶形一次复数乘法（4 次实数乘法）；DIT 第一级旋转因子为 1，不需要乘法，所以实数乘法数为 $4\cdot\frac{N}{2}\cdot(\log_2N-1)$。$N=256$ 时为 $4\times128\times7=3584$。

**手算（按实数乘法计数）**【推演】。论文只给出"约 87M → 约 4M、20.5×"，未说明计数口径；下面按"只计实数乘法、输入 FFT 按相位各做一次、IFFT 利用实输出的成对处理减半"的口径复现：

| 项 | 每块计算 | 每块乘法数 | 4 块合计 |
|---|---|---|---|
| 输入 FFT | $S=12$ 次 256 点 FFT | $12\times3584=43{,}008$ | 172,032 |
| 频域乘法 | $C_{out}\cdot S\cdot(N/2+1)$ 个复数乘法，每个 4 次实数乘法 | $128\times12\times129\times4=794{,}112$ | 3,176,448 |
| IFFT | $C_{out}/2=64$ 次（两实通道打包） | $64\times3584=229{,}376$ | 917,504 |
| **合计** | | **1,066,496** | **4,265,984 ≈ 4.27 M** |

比值 $87{,}490{,}560/4{,}265{,}984=20.5$，与论文一致。数据块数见 §6.4。若按"乘法 + 加法"计数，FFT 蝶形还要加实数加法，比值会降到 10 以下——这说明 **20.5× 是乘法计数口径下的算法量比值**，与实测加速比 7.09×（Table III）不是同一个量。

**对比时域累加**【推演】：若每相位每通道各做一次 IFFT，IFFT 次数为 $12\times64=768$ 次/块，乘法数 $768\times3584=2{,}752{,}512$/块，4 块合计 11.0 M，加上前两项共约 14.4 M，比值只有 6.1×——频域累加把算法收益从 6× 提到了 20×。

**整网收益**【原文】：256 点 FFT 只用于第一层时整网运算量降 2.27×，若也用于 Detail 路径可再降 22% 但模型体积增至 4.5 MB，作者只采用前者（§IV-A）；访存减少约 1.65 亿次、2.74×（Fig. 11、§VI）。

### 6.4 分块参数：重叠 106、前进 150、有效 150

**【原文】**§III-B：重叠 $(\lceil K/S\rceil-1)$、前进 $H=N-(\lceil K/S\rceil-1)$、有效输出 $N-\lceil K/S\rceil+1$。**【推导】**其来源是 overlap-save：在降采样域做单位步长、核长 $K'=107$ 的线性卷积，$N$ 点循环卷积中前 $K'-1$ 个输出被绕回污染，必须丢弃；剩下 $N-K'+1$ 个是有效的线性卷积输出；下一块要补上前一块末尾的 $K'-1$ 个样本作为重叠。代入：

$$K'=\lceil1280/12\rceil=107,\quad\text{重叠}=107-1=106,\quad H=256-106=150,\quad\text{有效}=256-107+1=150 .$$

**块数**【推演】：需要 534 个有效输出，第一块消耗 256 个降采样样本、之后每块新消耗 150 个。$534=150\times3+84$，所以需要 3 个满块加 1 个只产出 84 个有效输出的尾块，共 4 块。第 $b$ 块的窗口是降采样域样本 $[bH,\ bH+N-1]$，相邻窗口重叠 $N-H=106$ 个样本；第 0 块被丢弃的前 106 个输出对应不存在的历史样本。

**权重存储**【推演】：频域核按共轭对称只存 $N/2+1=129$ 个复数，16 比特下每个输出通道每个相位 $129\times2\times2=516$ B，合计 $128\times12\times516=792{,}576$ B≈0.77 MB，而时域核只有 $128\times1280\times2=327{,}680$ B≈0.32 MB；增加约 0.45 MB，与论文"3 MB → 3.5 MB（16.7%）"一致（§IV-A）。

<div class="fig-f11-b">
<style>
.fig-f11-b{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.fig-f11-b .f11b-title{font-weight:bold;margin-bottom:4px;}
.fig-f11-b .f11b-legend{font-size:12px;color:#444;margin-bottom:8px;}
.fig-f11-b .f11b-legend span{display:inline-block;margin-right:12px;}
.fig-f11-b .f11b-sw{display:inline-block;width:12px;height:12px;border:1px solid #999;vertical-align:-2px;margin-right:3px;border-radius:2px;}
.fig-f11-b .f11b-scroll{overflow-x:auto;border:1px solid #e0e0e0;border-radius:6px;background:#fff;padding:8px;}
.fig-f11-b .f11b-canvas{position:relative;width:712px;height:182px;}
.fig-f11-b .f11b-ruler{position:absolute;left:0;top:0;width:640px;height:18px;background:#e3f2fd;border:1px solid #90caf9;box-sizing:border-box;font-size:11px;line-height:16px;text-align:center;color:#222;}
.fig-f11-b .f11b-pad{position:absolute;left:640px;top:0;width:66px;height:18px;background:repeating-linear-gradient(45deg,#eceff1,#eceff1 4px,#cfd8dc 4px,#cfd8dc 8px);border:1px dashed #90a4ae;box-sizing:border-box;}
.fig-f11-b .f11b-tick{position:absolute;top:19px;font-size:10px;color:#555;transform:translateX(-50%);white-space:nowrap;}
.fig-f11-b .f11b-blk{position:absolute;height:26px;font-size:11px;line-height:24px;white-space:nowrap;box-sizing:border-box;border:1px solid #777;}
.fig-f11-b .f11b-blk .d{position:absolute;left:0;top:0;height:24px;background:#ef9a9a;border-right:1px solid #b71c1c;box-sizing:border-box;text-align:center;overflow:hidden;color:#3b0a0a;}
.fig-f11-b .f11b-blk .v{position:absolute;top:0;height:24px;background:#c8e6c9;box-sizing:border-box;text-align:center;overflow:hidden;color:#1b3d1b;}
.fig-f11-b .f11b-blk .p{position:absolute;top:0;height:24px;background:repeating-linear-gradient(45deg,#eceff1,#eceff1 4px,#cfd8dc 4px,#cfd8dc 8px);box-sizing:border-box;text-align:center;overflow:hidden;color:#555;}
.fig-f11-b .f11b-brk{position:absolute;top:34px;font-size:10px;color:#5d1010;white-space:nowrap;text-align:center;}
.fig-f11-b .f11b-flow{margin-top:8px;font-size:12px;color:#333;}
.fig-f11-b .f11b-key{margin-top:10px;font-size:13px;}
</style>
<div class="f11b-title">图 B（§6.4）：分块卷积在降采样域的块布局——重叠 106 / 前进 150 / 有效输出 150，4 块覆盖 L_out=534</div>
<div class="f11b-legend"><span><i class="f11b-sw" style="background:#e3f2fd;"></i>降采样域输入 x_i[m]（L'=640 个样本，每个相位一份）</span><span><i class="f11b-sw" style="background:#ef9a9a;"></i>窗口前 106 点：历史重叠，对应输出被绕回污染、丢弃</span><span><i class="f11b-sw" style="background:#c8e6c9;"></i>本块前进的 150 点：有效输出</span><span><i class="f11b-sw" style="background:#cfd8dc;"></i>零填充</span><span>横轴 1 px = 1 个样本</span></div>
<div class="f11b-scroll">
<div class="f11b-canvas">
<div class="f11b-ruler">降采样域输入 x_i[m]，m = 0 … 639</div>
<div class="f11b-pad"></div>
<div class="f11b-tick" style="left:0;">0</div>
<div class="f11b-tick" style="left:150px;">150</div>
<div class="f11b-tick" style="left:300px;">300</div>
<div class="f11b-tick" style="left:450px;">450</div>
<div class="f11b-tick" style="left:640px;">640 = L'</div>
<div class="f11b-blk" style="left:0;top:40px;width:256px;"><span class="d" style="width:106px;">块 0 · 丢 106</span><span class="v" style="left:106px;width:150px;">有效 150 → y[0..149]</span></div>
<div class="f11b-blk" style="left:150px;top:76px;width:256px;"><span class="d" style="width:106px;">块 1 · 丢 106</span><span class="v" style="left:106px;width:150px;">有效 150 → y[150..299]</span></div>
<div class="f11b-blk" style="left:300px;top:112px;width:256px;"><span class="d" style="width:106px;">块 2 · 丢 106</span><span class="v" style="left:106px;width:150px;">有效 150 → y[300..449]</span></div>
<div class="f11b-blk" style="left:450px;top:148px;width:256px;"><span class="d" style="width:106px;">块 3 · 丢 106</span><span class="v" style="left:106px;width:84px;">有效 84</span><span class="p" style="left:190px;width:66px;">补零</span></div>
</div>
</div>
<div class="f11b-flow">每个窗口宽 N=256，起点 b·150（b=0..3），所以相邻窗口重叠 N−H=106 个样本；块 0 窗口的前 106 点对应"不存在的历史样本"，块 3 的窗口超出 L'=640 的部分补零、对应的输出超出 L_out 不输出（534 = 150×3 + 84）。每块的频域流程：12 个相位各做 1 次 256 点 FFT（输入与通道无关，所有输出通道共享）→ 128 个通道做复数逐点乘加并累加 → 64 次 IFFT（两个实通道打包成复序列）→ 每次 IFFT 得到 2 个通道的 256 点 → 丢弃前 106 点、保留 150 点。</div>
<div class="f11b-key">看这张图要抓住的一点：红色段既是"与上一块重叠的输入"，也是"要丢弃的输出"——overlap-save 用重复读取 106 个样本换取不做 overlap-add 的额外累加；每块只前进 150 个样本却产出 150 个有效输出，所以 4 块正好覆盖 534 个输出。</div>
</div>

### 6.5 PoT 量化的位宽增长

**【原文】**$\text{range}\approx scale\times2^{b}$；卷积输出可增长到 42 比特（16 比特推理）或 26 比特（8 比特推理），部分和寄存器为 48/30 比特（§II-C、§III-B）。**【推导】**42 的来源：16 比特激活 × 16 比特权重 = 32 比特乘积，加上 $\log_2 1280\approx10.3$ 位的累加增长，共约 42.3 位，向上取整为 42（或 43）。8 比特时 $16+10.3=26.3$ 对应 26。FFT 路径每级蝶形使实数幅度至多增长 $1+|W_N^k|\le2$，即每级多 1 位，8 级从 16 位增长到 24 位（Table II 的 17→24）。

### 6.6 sigmoid 与 tanh 的恒等式

**【原文】**Eq. (1)：$\sigma(x)=\frac{1}{1+e^{-x}}=\frac{e^{x/2}}{e^{x/2}+e^{-x/2}}=\frac12\Big(1+\frac{e^{x/2}-e^{-x/2}}{e^{x/2}+e^{-x/2}}\Big)=\frac12\big(1+\tanh(x/2)\big)$。**【推导】**第二步把分子分母同乘 $e^{x/2}$，第三步把 $\frac{a}{a+b}$ 写成 $\frac12\big(1+\frac{a-b}{a+b}\big)$。硬件上先用 $x/2$ 查 tanh 表，再右移一位、加上 0.5（定点下即加上偏移），省去一张独立的 sigmoid 表。

### 6.7 加速因子与能效口径

**【原文】**加速因子 $\mathrm{AF}=\dfrac{\text{常规实现的理想最短延迟}}{\text{实测延迟}}$，常规实现的理想最短延迟指"全部计算用常规卷积、假设没有访存开销"的延迟（§IV-C）；整网 AF 为 1.859。**【推演】**用 Table III 的 BiLSTM 行反推常规峰值吞吐：BiLSTM 为 2.368 M 次运算（§V），$\mathrm{AF}=0.328$、延迟 0.360 s，所以理想最短延迟 $=0.328\times0.360=0.118$ s，峰值 $=2.368\text{ M}/0.118\text{ s}\approx20$ MMAC/s，即 10 MHz 下每周期 2 次乘加。用这个峰值核对其他行：第一层 $87.5\text{ M}/20\text{ M}=4.37$ s，$/0.617$ s $=7.09$ ✓；Other Shape $0.992\times0.535\times20\text{ M}=10.6$ M；Detail 每组 $0.991\times0.823\times20\text{ M}=16.3$ M。

## 7. 算法执行流程

### 7.1 整体流程

**【原文】+【推导】**一次推理按层顺序由 MCU 调度（§III-A）：

1. **预处理（训练后离线）**：把第一层的 1280 点核按 Algorithm 1 分解为 12 个相位，时间反转、短核前补零、补零到 256 点后做 FFT，只保留前 129 个频点作为模型参数（§II-B）。
2. **分块**：MCU 把降采样后的 640 个输入样本按 106/150 的重叠/前进切成 4 块。
3. **每块**：FFT 引擎依次对 12 个相位做 FFT（深度优先），卷积引擎对每个输出通道做复数逐点乘加并累加到该通道的频域累加器；全部相位完成后，两个实输出通道的频谱打包成一个复序列做 IFFT，实部虚部分别是两个通道的时域输出，丢弃前 106 点。
4. **常规卷积层**：卷积引擎按输出通道深度优先执行，偏置先装入部分和寄存器，乘加后经 ReLU、移位量化、MaxPool，再写回数据存储器（§III-B、Fig. 4）。
5. **BiLSTM**：BiLSTM 引擎拼接当前输入与隐状态，把四个门的矩阵乘交给卷积引擎，再用 LUT 做 sigmoid/tanh 并更新单元状态与隐状态（§III-C）。
6. **全连接与拼接**：同样由卷积引擎完成。

### 7.2 频域累加的伪代码

```text
Input : x[0..L-1]（实数，L = 7680），W[c, k]（c < Cout, k < K = 1280），S = 12
Pre   : Wf[c, i, k'] = FFT_256(pad_lead(time_reverse(W[c, i, :]), K'))[k']，k' = 0..N/2（共 129 点）
Const : N = 256, K' = ceil(K/S) = 107, ov = K' - 1 = 106, H = N - ov = 150
Output: y[c, n]（n < Lout = 534）

for i in 0..S-1:  xi[m] = x[m*S + i]                # Algorithm 1：相位降采样，m < L' = 640
for blk in 0..ceil(Lout / H) - 1:                   # 4 块
    base = blk*H                                    # 本块窗口 = 降采样域样本 [base, base+N-1]，与上一块重叠 ov 个样本
    for i in 0..S-1:                                # 深度优先：逐相位完成全部通道
        Xi = FFT_N( xi[base .. base+N-1] )          # 共轭对称，只需 k = 0..N/2
        for c in 0..Cout-1:                         # 卷积引擎复数 MAC
            Y[c, k'] += Xi[k'] * Wf[c, i, k']       # k' = 0..N/2
    for c in 0..Cout/2-1:                           # 成对 IFFT
        z = IFFT_N( Y[2c, :] + j*Y[2c+1, :] )       # 实部 → 通道 2c，虚部 → 通道 2c+1
        y[2c,   blk*H .. +H-1] = real(z)[ov .. N-1] # 丢弃前 106 点，保留 150 点
        y[2c+1, blk*H .. +H-1] = imag(z)[ov .. N-1]
    Y[:, :] = 0
```

**中间状态与开销**：一份输入频谱 $X_i$（$N$ 个复数）、$C_{out}\times(N/2+1)$ 个频域累加器、一份权重流（每通道每相位 129 个复数）。每块计算量为 §6.3 的 1.07 M 次实数乘法；片外访问主要是权重流（每块 0.77 MB，4 块共 3.1 MB，与 §IV-A 的访存分析一致——权重传输因此成了关键路径）。

### 7.3 最小非平凡例子完整手推

**【推演】**取 $x=[1,2,3,4,5,6,7,8,9,10]$（$L=10$），$w=[1,3,2]$（$K=3$），$S=2$，FFT 点数缩小为 $N=4$。直接计算：$L_{out}=\lfloor(10-3)/2\rfloor+1=4$，$y[n]=x[2n]+3x[2n+1]+2x[2n+2]$：

$y[0]=1+6+6=13$，$y[1]=3+12+10=25$，$y[2]=5+18+14=37$，$y[3]=7+24+18=49$。

**第一步：分解**（Algorithm 1）。相位 0：$x_0=[1,3,5,7,9]$，$w_0=[w_0,w_2]=[1,2]$；相位 1：$x_1=[2,4,6,8,10]$，$w_1=[w_1]=[3]$。

**第二步：时间反转与前补零**。$w_0$ 反转为 $[2,1]$；$w_1$ 反转为 $[3]$，长度比 $K'=\lceil3/2\rceil=2$ 短，前面补一个零得 $[0,3]$。

**第三步：分块参数**。$K'=2$，重叠 $=1$，前进 $H=N-1=3$，有效 $=3$；需要 4 个输出，$4=3+1$，所以 2 块。

**第四步：第 0 块**（窗口取降采样域样本 0..3；它被丢弃的 $m=0$ 对应不存在的历史样本）。

相位 0：循环卷积 $c^{(0)}=x_0[0..3]\circledast[2,1,0,0]$，按 $c[m]=\sum_j x[j]\,w[(m-j)\bmod4]$：

| $m$ | 计算 | 结果 | 判定 |
|---|---|---|---|
| 0 | $1\cdot2+7\cdot1$ | 9 | 污染（$7$ 绕回） |
| 1 | $1\cdot1+3\cdot2$ | 7 | 有效 |
| 2 | $3\cdot1+5\cdot2$ | 13 | 有效 |
| 3 | $5\cdot1+7\cdot2$ | 19 | 有效 |

相位 1：$c^{(1)}=x_1[0..3]\circledast[0,3,0,0]$：$c[0]=8\cdot3=24$（污染），$c[1]=2\cdot3=6$，$c[2]=4\cdot3=12$，$c[3]=6\cdot3=18$。

**第五步：累加与丢弃**。逐点相加：$m=0$：$9+24=33$（丢弃）；$m=1$：$7+6=13=y[0]$ ✓；$m=2$：$13+12=25=y[1]$ ✓；$m=3$：$19+18=37=y[2]$ ✓。

**第六步：第 1 块**（降采样域样本 3..6，其中第一个样本 3 是上一块的重叠）：$x_0[3..6]=[7,9,0,0]$，$x_1[3..6]=[8,10,0,0]$。相位 0：$c[1]=7\cdot1+9\cdot2=25$；相位 1：$c[1]=8\cdot3=24$；相加 $49=y[3]$ ✓。$m=2,3$ 的结果用到补零的样本，超出 $L_{out}$，不输出。

**手推结论**：（1）前补零使短核的线性卷积输出与长核对齐在同一个 $m$ 上；（2）被丢弃的永远是每块的前 $K'-1$ 个点；（3）相位之间在频域（这里为简洁直接在"循环卷积结果"域）累加与在时域累加等价。被淘汰的做法是"不分解、直接做 $N$ 点 FFT 再取步长"——在 $N=4$ 下它只能得到 1 个不绕回的输出，而且要算出 4 个输出再丢 3 个。

<div class="fig-f11-c">
<style>
.fig-f11-c{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.fig-f11-c .f11c-title{font-weight:bold;margin-bottom:4px;}
.fig-f11-c .f11c-legend{font-size:12px;color:#444;margin-bottom:8px;}
.fig-f11-c .f11c-legend span{display:inline-block;margin-right:12px;}
.fig-f11-c .f11c-sw{display:inline-block;width:12px;height:12px;border:1px solid #999;vertical-align:-2px;margin-right:3px;border-radius:2px;}
.fig-f11-c .f11c-ref{background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:6px 10px;font-size:12px;margin-bottom:8px;}
.fig-f11-c .f11c-steps{display:flex;flex-wrap:wrap;gap:10px;}
.fig-f11-c .f11c-step{background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;flex:1 1 230px;min-width:230px;}
.fig-f11-c .f11c-step-h{font-weight:bold;font-size:12px;margin-bottom:4px;}
.fig-f11-c .f11c-line{font-size:12px;margin:3px 0;}
.fig-f11-c .f11c-vec{display:inline-grid;gap:3px;vertical-align:middle;margin-right:4px;}
.fig-f11-c .f11c-vec i{display:block;min-width:24px;height:24px;line-height:24px;text-align:center;font-style:normal;font-size:11px;border:1px solid #999;border-radius:3px;background:#eceff1;padding:0 2px;}
.fig-f11-c .f11c-vec i.ph0{background:#e3f2fd;}
.fig-f11-c .f11c-vec i.ph1{background:#ffe0b2;}
.fig-f11-c .f11c-vec i.on{background:#ffe082;box-shadow:inset 0 0 0 2px #f9a825;}
.fig-f11-c .f11c-vec i.bad{background:#ef9a9a;color:#5d1010;}
.fig-f11-c .f11c-vec i.ok{background:#c8e6c9;}
.fig-f11-c .f11c-vec i.zero{background:#eceff1;color:#777;border-style:dashed;}
.fig-f11-c .f11c-vec i.dim{opacity:.5;}
.fig-f11-c .f11c-sum{margin-top:10px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;}
.fig-f11-c .f11c-key{margin-top:10px;font-size:13px;}
</style>
<div class="f11c-title">图 C（§7.3）：最小例子手推——x=[1..10]、w=[1,3,2]、S=2、N=4：分解 → 反转补零 → 分块（重叠 1 / 前进 3 / 有效 3）→ 两相位循环卷积 → 累加并丢弃 → 第 1 块</div>
<div class="f11c-legend"><span><i class="f11c-sw" style="background:#e3f2fd;"></i>相位 0（x 的偶数位置）</span><span><i class="f11c-sw" style="background:#ffe0b2;"></i>相位 1（x 的奇数位置）</span><span><i class="f11c-sw" style="background:#ffe082;"></i>本步新产生的元素</span><span><i class="f11c-sw" style="background:#ef9a9a;"></i>绕回污染 / 被丢弃</span><span><i class="f11c-sw" style="background:#c8e6c9;"></i>与直接卷积一致的有效输出</span><span><i class="f11c-sw" style="background:#eceff1;"></i>补零</span></div>
<div class="f11c-ref"><b>对照答案</b>（直接计算）：L_out=⌊(10−3)/2⌋+1=4，y[n]=x[2n]+3x[2n+1]+2x[2n+2] → y = <span class="f11c-vec" style="grid-template-columns:repeat(4,28px);"><i class="ok">13</i><i class="ok">25</i><i class="ok">37</i><i class="ok">49</i></span> 下面六步必须把它算出来。</div>
<div class="f11c-steps">
<div class="f11c-step">
<div class="f11c-step-h">第 1 步：分解（Algorithm 1）</div>
<div class="f11c-line">x = <span class="f11c-vec" style="grid-template-columns:repeat(10,24px);"><i class="ph0">1</i><i class="ph1">2</i><i class="ph0">3</i><i class="ph1">4</i><i class="ph0">5</i><i class="ph1">6</i><i class="ph0">7</i><i class="ph1">8</i><i class="ph0">9</i><i class="ph1">10</i></span></div>
<div class="f11c-line">相位 0：x₀ = <span class="f11c-vec" style="grid-template-columns:repeat(5,28px);"><i class="ph0">1</i><i class="ph0">3</i><i class="ph0">5</i><i class="ph0">7</i><i class="ph0">9</i></span> w₀ = [w₀,w₂] = <span class="f11c-vec" style="grid-template-columns:repeat(2,28px);"><i class="ph0">1</i><i class="ph0">2</i></span></div>
<div class="f11c-line">相位 1：x₁ = <span class="f11c-vec" style="grid-template-columns:repeat(5,28px);"><i class="ph1">2</i><i class="ph1">4</i><i class="ph1">6</i><i class="ph1">8</i><i class="ph1">10</i></span> w₁ = [w₁] = <span class="f11c-vec" style="grid-template-columns:repeat(1,28px);"><i class="ph1">3</i></span></div>
</div>
<div class="f11c-step">
<div class="f11c-step-h">第 2 步：时间反转 + 前补零到 K'=2</div>
<div class="f11c-line">w₀ = <span class="f11c-vec" style="grid-template-columns:repeat(2,28px);"><i>1</i><i>2</i></span> → 反转 → <span class="f11c-vec" style="grid-template-columns:repeat(2,28px);"><i>2</i><i>1</i></span></div>
<div class="f11c-line">w₁ = <span class="f11c-vec" style="grid-template-columns:repeat(1,28px);"><i>3</i></span> → 反转 → <span class="f11c-vec" style="grid-template-columns:repeat(1,28px);"><i>3</i></span> → 前补零 → <span class="f11c-vec" style="grid-template-columns:repeat(2,28px);"><i class="on">0</i><i>3</i></span></div>
<div class="f11c-line">补零在反转后的<b>前面</b>（即原子核的末尾），使短核与长核的线性卷积输出对齐到同一个 m。</div>
</div>
<div class="f11c-step">
<div class="f11c-step-h">第 3 步：分块参数（N=4）</div>
<div class="f11c-line">K'=⌈3/2⌉=2 → 重叠 = K'−1 = <b>1</b>，前进 H = N−1 = <b>3</b>，有效 = N−K'+1 = <b>3</b></div>
<div class="f11c-line">需要 4 个输出：4 = 3 + 1 → <b>2 块</b>（1 个满块 + 1 个尾块）</div>
<div class="f11c-line">x₀ 补零到 7 点：m = <span class="f11c-vec" style="grid-template-columns:repeat(7,28px);"><i class="ph0">1</i><i class="ph0">3</i><i class="ph0">5</i><i class="on">7</i><i class="ph0">9</i><i class="zero">0</i><i class="zero">0</i></span></div>
<div class="f11c-line">块 0 窗口 m=0..3，块 1 窗口 m=3..6；黄色格 m=3 就是两块重叠的那 1 个样本。</div>
</div>
<div class="f11c-step">
<div class="f11c-step-h">第 4 步：第 0 块（窗口 m=0..3）的两相位循环卷积</div>
<div class="f11c-line">相位 0：[1,3,5,7] ⊛ [2,1,0,0]</div>
<div class="f11c-line"><span class="f11c-vec" style="grid-template-columns:repeat(4,44px);"><i class="bad">m0: 9</i><i>7</i><i>13</i><i>19</i></span></div>
<div class="f11c-line">m=0：1·2 + <span style="background:#ef9a9a;">7·1</span> = 9（7 绕回，污染）</div>
<div class="f11c-line">相位 1：[2,4,6,8] ⊛ [0,3,0,0]</div>
<div class="f11c-line"><span class="f11c-vec" style="grid-template-columns:repeat(4,44px);"><i class="bad">m0: 24</i><i>6</i><i>12</i><i>18</i></span></div>
<div class="f11c-line">m=0：<span style="background:#ef9a9a;">8·3</span> = 24（8 绕回，污染）；m=1..3 分别为 2·3、4·3、6·3</div>
</div>
<div class="f11c-step">
<div class="f11c-step-h">第 5 步：逐点累加，丢弃前 K'−1=1 点</div>
<div class="f11c-line"><span class="f11c-vec" style="grid-template-columns:repeat(4,62px);"><i class="bad">m0: 33 丢</i><i class="ok">13 = y[0]</i><i class="ok">25 = y[1]</i><i class="ok">37 = y[2]</i></span></div>
<div class="f11c-line">m=0：9+24=33（丢弃）；m=1：7+6=13 ✓；m=2：13+12=25 ✓；m=3：19+18=37 ✓</div>
<div class="f11c-line">真实硬件上这一步发生在频域：Y_c[k] = Σ_i X_i[k]·W_{c,i}[k]，全部 i 加完才做一次 IFFT。</div>
</div>
<div class="f11c-step">
<div class="f11c-step-h">第 6 步：第 1 块（窗口 m=3..6，m=3 是重叠）</div>
<div class="f11c-line">x₀[3..6] = <span class="f11c-vec" style="grid-template-columns:repeat(4,28px);"><i class="ph0">7</i><i class="ph0">9</i><i class="zero">0</i><i class="zero">0</i></span> x₁[3..6] = <span class="f11c-vec" style="grid-template-columns:repeat(4,28px);"><i class="ph1">8</i><i class="ph1">10</i><i class="zero">0</i><i class="zero">0</i></span></div>
<div class="f11c-line">相位 0：c[1] = 7·1 + 9·2 = 25；相位 1：c[1] = 8·3 = 24</div>
<div class="f11c-line"><span class="f11c-vec" style="grid-template-columns:repeat(4,62px);"><i class="bad">m0: 丢</i><i class="ok">49 = y[3]</i><i class="zero">超出 L_out</i><i class="zero">超出 L_out</i></span></div>
<div class="f11c-line">m=2,3 用到补零样本，对应输出超出 L_out=4，不输出。</div>
</div>
</div>
<div class="f11c-sum"><b>手推结论</b>：（1）前补零让短核与长核的输出对齐在同一个 m；（2）每块永远丢弃前 K'−1 个点；（3）相位之间在频域累加与时域累加等价。拼起来 y = [13, 25, 37, 49]，与直接卷积一致。被淘汰的做法：不分解、直接做 N=4 点 FFT 再取步长——只能得到 1 个不绕回的输出，而且要算 4 个再丢 3 个。把数字换成真实规模，就是 K'=107、重叠 106、前进 150、有效 150、4 块。</div>
<div class="f11c-key">看这张图要抓住的一点：红色格子永远出现在每块的前 K'−1 个位置（例子中是 1 个，真实层是 106 个），绿色格子随之前进 H 个；两个相位各自做循环卷积后逐点相加，与先把所有相位在频域加完再做一次 IFFT 完全等价——这就是"频域累加、每块一次 IFFT"的由来。</div>
</div>

## 8. 深入工程实现

### 8.1 九维分析

| 维度 | 本文做法 | 依据 |
|---|---|---|
| 数据布局 | 输入按相位交错分解为 $S$ 行（Algorithm 1）；FFT 存储器按比特反转顺序写入、每字 24 比特；频域权重只存前 $N/2+1$ 点的实部与虚部 | §II-B、§III-B、Fig. 5 |
| 循环结构 | 块 → 相位 $i$（深度优先）→ 输出通道 $c$ → 频点 $k'$；常规卷积：输出通道 → 乘加 → ReLU/移位/池化 | §III-B、§7.2 |
| 内存层次 | 外部 flash / 片上 SRAM 存权重 → 权重缓冲（仅卷积引擎可访问）→ 工作存储器存激活；BiLSTM 的全部门权重常驻片上 | §III-A、§III-C |
| 数据搬运 | 权重存储时钟 25 MHz（加速器时钟的 2.5 倍），权重传输与计算重叠；MCU 负责配置寄存器与缓冲区之间的数据搬运 | §IV-C、§III-A |
| 数据复用 | 输入 FFT 的结果被 128 个输出通道共享；BiLSTM 权重在所有时间步复用；FFT 与 IFFT 共用引擎 | §III-B、§III-C |
| 调度 | MCU 逐层调度；FFT 引擎与卷积引擎按 Fig. 6 并发：初始 FFT 后，IFFT、复数乘加与权重传输并行到倒数第二组核 | §III-A、Fig. 6 |
| 并行 | 卷积引擎多 PE 共享激活存储器，PE 数可配置；FFT 引擎单乘法器，每对蝶形 4 个周期 | §III-B |
| 编译实现 | 自定义 RTL（Vivado 2020.2）+ 厂商 AXI/存储控制器 IP；量化缩放因子按训练数据分布离线选取 | §III-A、§IV-B |
| 正确性 | 与浮点模型比较：16 比特 PoT 平均精度降 0.11%；SQNR 评估；tanh/sigmoid 近似误差曲线（Fig. 8） | §IV-B |

### 8.2 三个引擎的要点

**FFT 引擎**【原文】：支持 $N$ 点 DIT 原位 FFT 与 IFFT，IFFT 多一个预处理级（把两个实序列打包并反转顺序后写入比特反转地址）；旋转因子实部虚部各一张 LUT；旋转因子乘法与蝶形融合为一步，每个蝶形 4 次读、4 次写，数据流是访存受限的；单个乘法器每 4 个周期处理一对元素；最后一级之后做移位量化，IFFT 的移位量比 FFT 多 $\log_2N$，以实现 $1/N$ 的缩放（§III-B、Fig. 5）。

**卷积引擎**【原文】：控制器按 MCU 的配置寄存器分配 PE；做卷积时先把偏置装入部分和寄存器并按输入精度缩放，再乘加，之后依次经过 ReLU、移位量化、MaxPool，最后写入数据存储器——ReLU 与池化在写回之前就地完成，减少了访存和占用；同一组 PE 还要处理复数逐点乘法（频域累加）和全连接（§III-B、Fig. 4）。

**BiLSTM 引擎**【原文】：通过 EMIF 控制器配置并复用卷积引擎；内部地址生成器管理隐状态、单元状态与工作存储器的地址；门权重全部常驻片上以避免每个时间步重写；tanh 用 38 项 12 比特非均匀 LUT 做线性插值，插值复用其他 BiLSTM 运算的乘法器；sigmoid 由 Eq. (1) 从 tanh 表推出（§III-C、Fig. 7）。

**【推导】**这三个引擎的分工可以用"谁产生数据、谁消费数据"概括：FFT 引擎是输入频谱的生产者和频域累加结果的消费者，卷积引擎是频谱的消费者和累加器的生产者，两者交替运行形成一条以相位为节拍的流水线；BiLSTM 引擎则把循环网络的门运算"借"给卷积引擎，自己只做非线性与状态更新。

### 8.3 源码与复现

本节不适用（源码部分）：论文没有给出官方代码仓库，也没有开源 RTL 或训练脚本，因此本文无法提供真实的目录、函数名或调用链。上面 §8.1–§8.2 的实现描述全部来自论文 §III 与图 4、5、7。复现需要自行完成：按 Algorithm 1–2 实现分解与频域累加的软件参考，用 PyTorch 训练 CNN-BiLSTM 并做 PoT 量化标定，再用 HLS 或 RTL 搭建三个引擎。

**教学用参考实现：频域累加的软件等价形式**（【推导】用于验证算法正确性，非硬件实现）：

```python
import numpy as np

def strided_conv_fft(x, w, S, N):
    K, Cout = w.shape[1], w.shape[0]
    Kp = -(-K // S)                      # K' = ceil(K/S)
    ov, H = Kp - 1, N - (Kp - 1)         # 重叠、前进
    L = len(x); Lout = (L - K) // S + 1
    Lds = -(-L // S)                     # 降采样后的长度 L'
    y = np.zeros((Cout, -(-Lout // H) * H))
    # 预计算：分解、时间反转、短核前补零、补零到 N 点、FFT
    Wf = np.zeros((Cout, S, N), dtype=complex)
    for c in range(Cout):
        for i in range(S):
            wi = w[c, i::S]              # Algorithm 1：w_i[j] = w[j*S + i]
            wi = np.concatenate([np.zeros(Kp - len(wi)), wi[::-1]])   # 前补零 + 时间反转
            Wf[c, i] = np.fft.fft(wi, N)
    for blk in range(0, -(-Lout // H)):
        base = blk * H                # 窗口 [base, base+N-1]，前 ov 个输出被丢弃
        Y = np.zeros((Cout, N), dtype=complex)
        for i in range(S):               # 深度优先：逐相位
            xi = np.array([x[m * S + i] if 0 <= m * S + i < L else 0
                           for m in range(base, base + N)])
            Xi = np.fft.fft(xi, N)
            for c in range(Cout):
                Y[c] += Xi * Wf[c, i]    # 频域累加
        for c in range(Cout):
            yc = np.fft.ifft(Y[c]).real
            y[c, blk * H:(blk + 1) * H] = yc[ov:]
    return y[:, :Lout]

x = np.arange(1, 11); w = np.array([[1, 3, 2]])
assert np.allclose(strided_conv_fft(x, w, S=2, N=4), [[13, 25, 37, 49]])
```

## 9. 性能模型与收益来源

### 9.1 算力、访存与延迟的实测口径

【原文】Table III（10 MHz 系统时钟、25 MHz 权重时钟）：

| 模块 | 延迟 (s) | AF |
|---|---|---|
| 第一 Shape 卷积层（FFT） | 0.617 | 7.090 |
| 其他 Shape 卷积层（无 FFT） | 0.535 | 0.992 |
| Detail 卷积层（无 FFT） | 0.823*（*模型中有三组，Fig. 1） | 0.991 |
| BiLSTM 层 | 0.360 | 0.328 |
| 全连接层 | 0.127 | 0.135 |
| 其他操作（读写、拼接） | 0.054 | N/A |
| 整网 | 4.162 | 1.859 |

**【推导】**各行直接相加为 2.516 s，与总计 4.162 s 相差 1.646 s；若 Detail 行按脚注"三组"乘 3（$3\times0.823=2.469$ s），总和恰为 4.162 s。因此本文按"Detail 卷积层共 2.469 s"理解，论文正文未明确写出乘 3。

**常规峰值与理想延迟**【推演，§6.7】：常规峰值 20 MMAC/s；第一层理想延迟 4.37 s、实测 0.617 s。**【原文】**实测 7.09× 低于算法上的 20.5×，原因是权重传输占用了 FFT 卷积流水线的关键路径（Fig. 6）；作者没有继续提高权重时钟，因为第一层已不再是总延迟的主导（§IV-C）。

### 9.2 $T_{compute}/T_{memory}$ 视角

以第一层为例：$F_{exec}=4.27$ M 次实数乘法（§6.3），FFT 引擎单乘法器、每对蝶形 4 周期，卷积引擎 2 MAC/周期；$Q\approx3.1$ MB 权重 + 约 0.1 MB 输入输出。按指南模型 $T_{compute}=F/P_{effective}$、$T_{memory}=Q/BW_{effective}$：实测 0.617 s 对应 $P_{effective}\approx6.9$ MOPS（含 FFT 与 MAC 两类运算的混合口径），而权重侧 3.1 MB/0.617 s≈5 MB/s——若权重缓冲的写入带宽接近这个量级，则该层是**搬运受限**的，这与作者"权重传输在关键路径上"的解释一致（【假设】带宽数值需板上测量）。其他卷积层 AF 接近 1，说明常规卷积引擎接近其 20 MMAC/s 的算力上限，属于**算力受限**；BiLSTM 的 AF 只有 0.328，作者归因于受存储传输速率限制（§IV-C），同样是搬运受限。

### 9.3 功耗、能量与能效

**【原文】**：动态功耗 11 mW（实测，含 MCU 数据搬运与配置开销；仿真值 9 mW），由 Xilinx Power Analyzer 扫描频率后选择功耗效率最高的 10 MHz（Fig. 14）；GOPS/W 为 3.64，DSP 功耗效率 0.91 GOPS/W/DSP（4 个 DSP，Table V）；BiLSTM 单独 360 ms 完成 2.368 M 次运算，对应 0.60 GOPS/W。

**【推演】口径核对**：（1）$3.64\text{ GOPS/W}\times11\text{ mW}=40$ MOPS，而 $0.91=3.64/4$；若把 GOPS 中的"ops"按乘加计，40 MOPS 恰等于 4 DSP × 10 MHz，但按 §6.7 反推的常规峰值只有 20 MMAC/s，且 AF 为 1.859——所以 40 MOPS 更可能是"常规等效运算量 / 实测延迟"：$\mathrm{AF}\times$ 实测延迟 = 7.74 s 常规理想延迟，对应约 1.55–1.66 亿次常规等效运算，$/4.162$ s≈37–40 MOPS。换言之，这个能效指标把第一层"省掉的"约 8,300 万次运算也计入了分子。读者横向比较时应注意：本文的"每瓦运算数"是算法加速后的等效值，而非实际执行的运算数（实际执行约 0.67 亿次，对应约 1.5 GOPS/W）。（2）每次推理能量 $11\text{ mW}\times4.162\text{ s}\approx45.8$ mJ；若连续处理 30 s 的 epoch，平均功耗约 1.5 mW。（3）10 MHz 的工作点是在"延迟不敏感"的前提下选的：更低的时钟降低了动态功耗，但每次推理的能量并不随时钟线性下降（静态与 MCU 开销摊在更长的时间上），所以 GOPS/W/DSP 在低频下天然偏高，与 166–300 MHz 的设计（Table V）直接比较并不对等——作者自己也指出绝对 GOPS/W 受平台规模影响，但未讨论频率对分母的影响。

### 9.4 收益的因果链

- **算子级**：频域累加把第一层算法量降 20.5×（乘法口径），实测 7.09×，差额来自权重传输。
- **整网**：第一层省下的运算使整网运算量降 2.27×，但延迟只降了 $4.37-0.617=3.75$ s 中的一部分——整网 AF 1.859 意味着相对常规理想延迟 7.74 s 节省 3.58 s，与第一层的节省量一致；其余层基本处于 AF≈1 或受传输限制。
- **存储**：分块 + 深度优先使数据存储器 BRAM 降 4.53×，整系统 BRAM 占用 38%，仍为各类资源中最高（Fig. 13）。
- **功耗**：FFT 引擎用 1 个乘法器、卷积引擎用少量 DSP，总 DSP 仅 4 个；低时钟 + 引擎复用 → 11 mW。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：频域累加带来的是算法量收益（20.5×），实测只兑现到 7.09×，瓶颈从乘加转到了权重传输；0.91 GOPS/W/DSP 是"常规等效运算量"口径下的数字，比较时要看清分母与分子。</div>

<div class="fig-f11-d">
<style>
.fig-f11-d{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.fig-f11-d .f11d-title{font-weight:bold;margin-bottom:4px;}
.fig-f11-d .f11d-legend{font-size:12px;color:#444;margin-bottom:10px;}
.fig-f11-d .f11d-legend span{display:inline-block;margin-right:12px;}
.fig-f11-d .f11d-sw{display:inline-block;width:12px;height:12px;border:1px solid #999;vertical-align:-2px;margin-right:3px;border-radius:2px;}
.fig-f11-d .f11d-panels{display:flex;flex-wrap:wrap;gap:14px;}
.fig-f11-d .f11d-panel{flex:1 1 300px;min-width:300px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:10px 12px;}
.fig-f11-d .f11d-h{font-weight:bold;margin-bottom:6px;}
.fig-f11-d .f11d-group{font-size:12px;color:#555;margin-top:8px;font-weight:bold;}
.fig-f11-d .f11d-bar{display:flex;align-items:center;margin:3px 0;}
.fig-f11-d .f11d-bar .lbl{width:190px;flex:none;font-size:12px;}
.fig-f11-d .f11d-bar .trk{flex:1;background:#eceff1;border-radius:3px;height:16px;min-width:100px;}
.fig-f11-d .f11d-bar .fil{height:16px;border-radius:3px;display:block;min-width:2px;}
.fig-f11-d .f11d-bar .fil.base{background:#ef9a9a;}
.fig-f11-d .f11d-bar .fil.mid{background:#ffe082;}
.fig-f11-d .f11d-bar .fil.new{background:#a5d6a7;}
.fig-f11-d .f11d-bar .fil.part{background:#90caf9;}
.fig-f11-d .f11d-bar .val{margin-left:6px;font-size:12px;white-space:nowrap;}
.fig-f11-d .f11d-note{font-size:12px;color:#555;margin-top:2px;}
.fig-f11-d .f11d-cards{display:flex;flex-wrap:wrap;gap:10px;margin-top:12px;}
.fig-f11-d .f11d-card{flex:1 1 170px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;}
.fig-f11-d .f11d-card b{display:block;font-size:18px;}
.fig-f11-d .f11d-card span{font-size:12px;color:#555;}
.fig-f11-d .f11d-key{margin-top:10px;font-size:13px;}
</style>
<div class="f11d-title">图 D（§9）：算法量 20.5× vs 实测 7.09×——频域累加把乘法数压到 1/20，但权重传输吃掉了一半以上的收益；整网 AF 1.859，功耗 11 mW</div>
<div class="f11d-legend"><span><i class="f11d-sw" style="background:#ef9a9a;"></i>直接卷积 / 常规实现理想延迟</span><span><i class="f11d-sw" style="background:#ffe082;"></i>分解 + FFT、时域累加</span><span><i class="f11d-sw" style="background:#a5d6a7;"></i>频域累加（本文）/ 实测延迟</span><span><i class="f11d-sw" style="background:#90caf9;"></i>频域累加的三个组成部分</span><span>每组按组内最大值归一化</span></div>
<div class="f11d-panels">
<div class="f11d-panel">
<div class="f11d-h">① 第一层实数乘法数（瓶颈层 L=7680, K=1280, S=12, C_out=128；4 块合计）</div>
<div class="f11d-bar"><span class="lbl">直接卷积 L_out·K·C_out</span><span class="trk"><span class="fil base" style="width:100%;"></span></span><span class="val">87,490,560</span></div>
<div class="f11d-bar"><span class="lbl">分解 + FFT、时域累加</span><span class="trk"><span class="fil mid" style="width:16.5%;"></span></span><span class="val">≈14.4 M → 6.1×</span></div>
<div class="f11d-bar"><span class="lbl">频域累加（本文）</span><span class="trk"><span class="fil new" style="width:4.9%;"></span></span><span class="val">4,265,984 → 20.5×</span></div>
<div class="f11d-group">其中（频域累加的三个组成部分）</div>
<div class="f11d-bar"><span class="lbl">输入 FFT：4 块 × 12 次 256 点</span><span class="trk"><span class="fil part" style="width:0.2%;"></span></span><span class="val">172,032</span></div>
<div class="f11d-bar"><span class="lbl">频域乘法：128×12×129 个复数乘</span><span class="trk"><span class="fil part" style="width:3.6%;"></span></span><span class="val">3,176,448</span></div>
<div class="f11d-bar"><span class="lbl">IFFT：4 块 × 64 次（成对打包）</span><span class="trk"><span class="fil part" style="width:1.0%;"></span></span><span class="val">917,504</span></div>
<div class="f11d-note">IFFT 从时域累加的 768 次/块降到 64 次/块，是 6.1× → 20.5× 的来源</div>
</div>
<div class="f11d-panel">
<div class="f11d-h">② 延迟（10 MHz 系统时钟 / 25 MHz 权重时钟，Table III）</div>
<div class="f11d-group">第一 Shape 卷积层（FFT 路径）</div>
<div class="f11d-bar"><span class="lbl">常规实现理想最短延迟</span><span class="trk"><span class="fil base" style="width:100%;"></span></span><span class="val">4.37 s</span></div>
<div class="f11d-bar"><span class="lbl">实测延迟</span><span class="trk"><span class="fil new" style="width:14.1%;"></span></span><span class="val">0.617 s → AF 7.09×</span></div>
<div class="f11d-note">7.09× 低于算法量比值 20.5×：权重传输占了 FFT 卷积流水线的关键路径</div>
<div class="f11d-group">整网（含 Detail 卷积三组 2.469 s、BiLSTM 0.360 s 等）</div>
<div class="f11d-bar"><span class="lbl">常规实现理想最短延迟</span><span class="trk"><span class="fil base" style="width:100%;"></span></span><span class="val">7.74 s</span></div>
<div class="f11d-bar"><span class="lbl">实测延迟</span><span class="trk"><span class="fil new" style="width:53.8%;"></span></span><span class="val">4.162 s → AF 1.859</span></div>
<div class="f11d-note">第一层只占整网 15%，Detail 卷积层（无 FFT）占 59%</div>
</div>
</div>
<div class="f11d-cards">
<div class="f11d-card"><b>11 mW</b><span>10 MHz 动态功耗（实测，仿真 9 mW），对应 3.64 GOPS/W</span></div>
<div class="f11d-card"><b>0.91 GOPS/W/DSP</b><span>= 3.64 / 4 个 DSP；注意分子是"常规等效运算量"口径</span></div>
<div class="f11d-card"><b>4.53×</b><span>分块 + 深度优先使数据存储器 BRAM 下降；整系统 BRAM 占用 38%</span></div>
<div class="f11d-card"><b>LUT 3065 / DSP 4</b><span>引擎复用（卷积、全连接、频域乘加、BiLSTM 门）换来的小面积</span></div>
<div class="f11d-card"><b>2.74× / 2.27×</b><span>访存减少约 1.65 亿次（2.74×）；整网运算量降 2.27×（FFT 只用于第一层）</span></div>
<div class="f11d-card"><b>≈45.8 mJ</b><span>每次推理能量 11 mW × 4.162 s</span></div>
</div>
<div class="f11d-key">看这张图要抓住的一点：左图的 20.5× 是"只计实数乘法"的算法量比值，右图的 7.09× 才是硬件兑现的部分，差额来自权重流（每块 0.77 MB 频域核）跟不上流水线；而整网 AF 1.859 说明算法收益只覆盖了长核的第一层，占大头的 Detail 卷积与 BiLSTM 仍接近或低于常规速度，所以 11 mW 的低功耗来自低时钟与引擎复用，而不是全面加速。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| FFT 点数扫描（Fig. 9） | 128/256/512 点 DIT FFT | 直接卷积 | 256 或 512 点在第一层降约 20.5× | 长核小步长层适合大点数 FFT | 只对前三层做了分析；短核层因补零无收益 |
| 整网运算量（Fig. 10） | 256 点 FFT | 直接卷积 | 只用于第一层：2.27×；两层：最多 2.93×，短核层成为新瓶颈 | FFT 收益集中在长核层 | "2.93×"对应同时用于 Detail 路径，最终未采用 |
| 模型体积 | 16 比特量化 | 3 MB | 3.5 MB（+16.7%）；加 Detail 为 4.5 MB | 频域权重存储有代价 | 体积按 16 比特计 |
| 访存（Fig. 11） | 片上权重与数据访问次数 | 直接卷积 | 减少约 1.65 亿次（2.74×） | 减少计算也减少了访存 | 只统计片上访问，未区分 flash 与 BRAM |
| SQNR（§IV-B） | 100 个训练样本 | 浮点 | 16 比特：首层 63.0/63.7 dB，BiLSTM 59.6 dB；8 比特：18.2/18.1、22.0 dB；FFT 路径 16 比特 40 dB | 位宽选择有信噪比依据 | SQNR 与任务精度并非线性关系 |
| 分类精度（Fig. 12） | MASS-SS3，62 受试者，留两受试者 31 折 | 浮点 83.8% | 16 比特 PoT 平均降 0.11%；8 比特降约 12.2% | 16 比特 PoT 保持精度 | 单数据集、单模型 |
| 资源（Fig. 13） | Zynq-7020，Vivado 2020.2 | — | BRAM 38%（最高）；深度优先 + 分块使数据存储器 BRAM 降 4.53× | 存储优化有效 | LUT 3065、DSP 4（Table V） |
| 功耗（Fig. 14） | Power Analyzer 扫频 + 万用表实测 | 空闲配置 | 10 MHz 动态功耗 11 mW（仿真 9 mW） | 低频工作点功耗效率最高 | 开发板测量，非最终可穿戴平台 |
| 延迟与 AF（Table III） | 10 MHz / 25 MHz | 常规实现理想延迟 | 整网 4.162 s，AF 1.859；第一层 AF 7.09 | FFT 层显著快于常规下限 | Detail 行需乘 3 才与总计相符 |
| 对比（Table IV、V） | 文献 | 4 个睡眠分期加速器、7 个 FPGA 加速器 | 精度 83.7%；3.64 GOPS/W；0.91 GOPS/W/DSP | 引入新指标便于资源受限场景比较 | 平台、频率、口径差异大 |

**公平性**：精度对比是同一模型浮点训练后再量化，交叉验证按受试者划分，没有数据泄漏；功耗对比说明了其他工作的功耗来源多为仿真且未扣除静态功耗（Table V 脚注），而本文是实测——这是本文的优势。但 GOPS/W/DSP 的对比存在 §9.3 指出的口径问题：低时钟、算法等效运算量、仅 4 个 DSP 的分母，三者共同抬高了该指标。

**消融与证据链**：论文分别给出了算法量（Fig. 9、10）、访存（Fig. 11）、存储（Fig. 13b）与精度（Fig. 12）的证据，但没有给出"频域累加 vs 时域累加"的硬件实测对比，也没有"深度优先 vs 非深度优先"的延迟对比（只有 BRAM 对比）。实测的 7.09× 低于 20.5× 这一事实，作者用 Fig. 6 的调度图解释，但没有给出权重传输时间的测量值。

**【推导】一个值得注意的现象**：按 Table III，Detail 卷积层（三组）合计约 2.47 s，占整网延迟的 59%，而经 FFT 加速的第一层只占 15%。作者不把 FFT 用于 Detail 路径的理由是模型体积（§IV-A），依据是运算量与体积的权衡，而不是延迟。对于以延迟或能量为目标 的读者，这意味着当前设计的延迟大头并没有被算法加速覆盖。

## 11. 局限性与反例

1. **FFT 只对"长核、小有效步长"有效**【原文】：第二层 Shape 卷积有 128 个通道、核长 8、步长 1，展开成一维后等效核长 1024、等效步长 128，分解后只剩 8 点单位步长卷积，256 点 FFT 的输入几乎全是补零，毫无收益（§IV-A）。**可验证的反例**：按 §6.3 的公式把 $K'=8$、$S=128$ 代入，每块有效输出 $N-K'+1=248$，但每个相位都要做一次 FFT，频域乘法数 $C_{out}\cdot S\cdot(N/2+1)$ 随 $S$ 线性增长，必然超过直接卷积的 $L_{out}\cdot K\cdot C_{out}$。验证方法：对模型每一层计算等效 $(K_{eff}, S_{eff})$，用 §6.3 公式估算比值，只对比值大于阈值（例如 2）的层启用 FFT。
2. **权重体积增大**【原文】：频域权重比时域核多约 40%（§6.4），对外部 flash 容量敏感的可穿戴设备是实际成本。
3. **延迟由未加速的层主导**【推导】：见 §10 末段。
4. **8 比特不可用**【原文】：精度下降 12.2%，FFT 路径无法维持 8 比特（§IV-B），所以 16 比特是硬下限，权重与累加器宽度无法进一步压缩。
5. **平台与功耗口径**【原文】：Zynq-7000 是验证平台，作者建议用 IGLOO2/SmartFusion2 等低功耗 FPGA 做最终部署（§V），但未给出这些平台上的实现结果。
6. **LUT 近似的精度边界**【原文】：tanh 表只有 38 项，Fig. 8 显示误差很小，但对输入范围外的饱和区或更大动态范围的需求，需要增加表项（§III-C）。
7. **动态形状与多通道**【原文】：模型固定为单通道、30 s 输入；扩展到多通道 EEG 需要重新分析等效核长与步长（§VI 列为未来工作）。

## 12. 面向端侧 AI 编译器的工程迁移

**适用性判断**。这篇论文的目标硬件是只有 4 个 DSP 的 FPGA，核心收益来自 FFT 这种"非 GEMM"的运算。端侧 NPU 的优势恰恰在 GEMM（Cube 单元），没有蝶形运算单元，所以 **FFT 快速卷积本身不宜直接照搬**：把 DFT 写成矩阵乘来用 Cube 计算，一次 256 点复数 DFT 需要 4 个 $256\times256$ 的实数 GEMM，约 52 万次乘加，是蝶形实现的 50 倍以上，频域法的总乘加数反而会超过直接卷积的 8,750 万（【推演】仅 IFFT 部分 $4\times256^2\times64\times4\approx6700$ 万）。但论文中有四个思想与 NPU 编译器直接相关。

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| overlap-save 分块（重叠 106/前进 150/有效 150） | 行级 tile 中 Kernel > Stride 时的重叠行处理 | 重叠 $=K'-1$、前进 $=N-(K'-1)$、有效 $=$ 前进；丢弃受污染的前缀 | NPU 上"重叠"对应上一 tile 末尾的若干行要重新参与计算 | 把重叠行做成驻留（保留在 UB）、重读（从 DDR 再读）或重算三种策略的代价模型 | 重读字节、UB 占用、延迟 |
| 深度优先（沿分解下标 / 沿输出通道） | 跨算子调度时中间结果的工作集控制 | 逐项完成"生产—消费"再换下一项，把中间存储从 $O(NS)$ 压到 $O(N)$ | NPU 有硬件队列与事件依赖，可用多级流水的 tile 级 depth-first | 用事件依赖表达"第 $i$ 个子结果的消费完成后再释放其缓冲" | UB 峰值、流水线断点 |
| 频域累加（把逆变换推迟到全部求和之后） | 多分支汇合处的累加顺序 | 累加可以在"更便宜的域"里先做完，只做一次昂贵的变换/量化/写回 | NPU 上对应"先在 FP32 累加器里加完再一次性量化写回"，而不是每个分支各量化一次 | 汇合节点改为累加到同一片 FP32 缓冲，最后统一 requant | 写回次数、精度 |
| 引擎复用（卷积引擎做 $1\times1$ 复数卷积与 BiLSTM 门） | 用同一 Cube 路径覆盖 Conv、MatMul、逐点乘 | 把非 GEMM 运算改写成 $1\times1$ 卷积或小 GEMM 以复用 Cube | NPU 的 Cube 本来就统一 Conv/MatMul；逐点乘用 Vector 单元更合适 | 在图优化中把逐点乘法与 MatMul 分派到不同引擎并并发 | Cube/Vector 利用率、并发时间占比 |
| 常规卷积中 ReLU、量化、池化在写回前就地完成 | 算子融合 | 后处理融合进卷积的写回路径 | NPU 上对应 Fixpipe/Vector 的融合 | 把激活与量化融合到 MatMul 出口 | 写回字节、延迟 |
| PoT 量化与级间位宽增长分析 | 长归约维累加的位宽规划 | 累加位宽 $=2b+\log_2K$；多级变换每级最多增 1 位 | NPU 的 FP32 累加器天然覆盖 | 对 INT8 长核卷积核对 $\log_2K$ 是否超出累加精度 | 精度、SQNR |

**长核一维卷积在 NPU 上的实际做法**【推演】。对 AIISP 的一维滤波（例如 15–63 点核）或音频的长核（数百到上千点），NPU 上应把一维卷积按 im2col 展开成 GEMM（$K_{eff}$ 为核长），由 Cube 直接计算；若核长超过 UB 可容纳的 $K$ 深度，就按 FlexViT（本系列第 10 篇）的单趟判据切分归约维并在 FP32 累加器中累加——这与本文"频域累加后再做一次 IFFT"在结构上同构：都是把昂贵的后处理（IFFT / 量化写回）推迟到所有部分和累加完之后。步长可以通过"先按相位抽取输入再卷积"来利用：步长 $S$ 的卷积等价于对 $S$ 个降采样相位分别做单位步长卷积再求和，在 NPU 上这会把一个大 $K$ 的 GEMM 变成 $S$ 个 $K/S$ 的 GEMM，总乘加数不变，但当 $K$ 超过 Cube 单次 $K$ 上限或 UB 深度时，这种拆分可以避免补零浪费。

**融合断点与 Pareto**【推演】。若把"Shape 路径 → 拼接 → 全连接"视为一条直线图，BiLSTM 分支与 Detail 卷积分支构成多分支汇合。按本文的深度优先思想，汇合点之前的各分支可以各自按 tile 推进，但汇合节点要求各分支相同位置的行块同时就绪；此时应选择最小的分支 tile 高度作为公共步长，或对较快分支的结果做驻留。延迟最优方案会让各分支流水线满载，DDR 字节最优方案会把分支输出留在 UB 直到汇合——两者在 UB 容量约束下可能冲突，需要维护 Pareto 前沿，并以"峰值电流"（见第 12 篇）和"UB 峰值"作为额外约束。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 在目标 NPU 上建立 Baseline：一维长核卷积（$L=7680$、$K=1280$、$S=12$、$C_{out}=128$）按 im2col → GEMM 执行 | 编译器默认 tiling | 延迟、DDR 字节、Cube 利用率、精度 | 可重复，与 NumPy 参考结果一致 |
| E1 | 最小算子：步长相位分解（$S$ 个 $K'=107$ 的 GEMM）vs 原始 $K=1280$ 的 GEMM；归约维单趟 vs 切分 | 原始 GEMM | 延迟、UB 峰值、累加位宽 | 两种实现结果逐点一致；UB 峰值与 §6.4 估算误差 < 15% |
| E2 | 多层/分支子图：Shape 路径 + Detail 路径 + 汇合拼接，比较分支 tile 高度与驻留/重读策略 | 逐算子执行 | UB 峰值、DDR 字节、流水线断点 | UB 不溢出，汇合处无死锁，字节下降可解释 |
| E3 | 整网：把 CNN-BiLSTM 或等价长核模型编译到 NPU，与原始编译器方案比较 | 原始方案 | 端到端延迟、精度、功耗 | 精度在基线容差内，收益达到业务阈值 |

- **输入与硬件**：E1 用上述瓶颈层参数；E3 的 BiLSTM 部分需先展开为逐时间步的 MatMul 或改用等价的一维卷积结构。
- **变量**：分解与否、归约维切分、重叠行策略（驻留/重读/重算）、分支 tile 高度。
- **采样方法**：每配置预热 10 次、采样 100 次取中位数；精度用 100 段随机 EEG 对比浮点参考。
- **预期现象**【假设】：相位分解不改变乘加数但降低 UB 峰值；重叠行驻留可减少约 $106/150\approx70\%$ 的输入重读；长核 GEMM 的 Cube 利用率随 $K$ 增大而提高，切分归约维会降低利用率。
- **失败判据与排查**：若分解后延迟明显上升，检查是否因 $S$ 个小 GEMM 的启动开销占主导，应合并为一次 batched GEMM；若精度下降，核对累加位宽是否覆盖 $2b+\log_2K$。
- **建议模块**【推演】：图优化中新增"步长相位分解"与"长核归约切分"两个 lowering 选项；内存规划中新增重叠行的生命周期跟踪；profiling 中增加 UB 峰值与分支等待时间。优先级：E1 一天内可验证；E2–E3 需要与内存规划联动，属长期改造。

## 14. 论文总结与知识卡片

**一句话思想**：非单位步长的长核卷积可以先分解为 $S$ 个单位步长子卷积，再在频域把它们累加完，每个数据块只做一次 IFFT。

**核心问题**：可穿戴睡眠分期模型的 1280 点、步长 12 的卷积层占一半以上运算，现有加速器对它无效。

**关键公式**：$y=\sum_{i=0}^{S-1}x_i\star w_i$；$K'=\lceil K/S\rceil$，重叠 $K'-1$、前进 $N-K'+1$、有效 $N-K'+1$；每块运算 $\approx S\cdot c_{FFT}+C_{out}S(N/2+1)\cdot 4+\frac{C_{out}}2 c_{FFT}$ 次实数乘法，$c_{FFT}=2N(\log_2N-1)$；$\sigma(x)=\frac12(1+\tanh(x/2))$。

**核心算法**：Algorithm 1（相位分解）→ 预计算频域核 → 分块 → 逐相位 FFT 与复数乘加累加 → 成对 IFFT → 丢弃前缀。

**收益机制**：IFFT 次数从每块 $S$ 次降到 1 次（算法量 20.5×）；分块与深度优先压缩工作集（BRAM 4.53×）；引擎复用减少硬件（4 个 DSP、11 mW）。

**局限**：FFT 只覆盖一层；权重体积增大；延迟由未加速的 Detail 层主导；16 比特是下限；平台非最终形态；无代码。

**工程迁移价值**：分块重叠参数、深度优先的工作集思想、"累加后再做一次昂贵后处理"的代数重结合，可直接用于 NPU 的行级 tiling、多分支汇合与 FP32 累加规划；FFT 本身不适合 NPU。

**下一步实验**：在 NPU 上验证步长相位分解与归约维切分对 UB 峰值和延迟的影响（E1）。

**可迁移的设计原则**：

1. **先分解再变换，累加放在便宜的域里**——适用于任何"多个变换域乘积求和"的结构；不适用于子问题数 $S$ 很大而每个子问题很小、补零开销占主导的场合。
2. **分块参数由核长决定，不由输入决定**——重叠 $K'-1$、前进 $N-K'+1$ 对任何 overlap-save 都成立；在行级 tile 上对应"重叠行数 = Kernel − 1"。
3. **深度优先是工作集控制手段，不是融合本身**——逐项完成生产—消费可以把中间存储压到常数；代价是并行度与调度复杂度。
4. **把"像卷积"的运算交给已有的乘加阵列**——频域累加是 $1\times1$ 复数卷积，BiLSTM 门是 GEMM；前提是阵列支持相应数据类型。
5. **能效指标要看分子分母**——GOPS/W/DSP 在低时钟、算法等效运算量下会偏高，横向比较前先统一口径。

## 15. 学习效果测试

1. 【概念选择】本文的 "depth-first execution" 指的是：A. 先算完一个输入块在所有层上的输出；B. 在分解算法内逐个子卷积完成 FFT—乘加—累加，再处理下一个子卷积；C. 沿输出通道优先于输入通道；D. 先算深层网络再算浅层。
2. 【概念选择】频域累加相对"每个子卷积一次 IFFT"的主要收益是：A. 减少输入 FFT 次数；B. 减少频域乘法次数；C. 把每块 IFFT 次数从 $S$ 降到 1；D. 减少权重存储。
3. 【概念选择】常规 FFT 卷积在步长 12 的层上效率低的原因是：A. FFT 点数必须是 12 的倍数；B. 它算出全部单位步长输出，其中 11/12 被丢弃；C. 频域乘法不支持步长；D. IFFT 不能做步长。
4. 【公式推导】某层 $K=640$、$S=8$、$N=128$。求子核长度 $K'$、每块重叠、前进与有效输出数；若输出长度为 300，需要几块？
5. 【公式推导】按 §6.3 的口径，若不做 IFFT 成对处理，第一层每块的 IFFT 乘法数是多少？4 块合计的算法量比值变为多少？
6. 【算法手推】用 §7.3 的 $x$、$w$，改为 $S=3$、$N=8$，写出相位分解结果、时间反转与前补零后的子核，以及第一块每个相位循环卷积的有效输出。
7. 【算法手推】对 §7.3 的例子，若不进行前补零，相位 1 的循环卷积结果会与相位 0 错位几个样本？相加后得到的 $y[0]$ 会是多少？
8. 【工程设计】你要在 NPU 上实现一个 $K=1024$、$S=4$、$C_{out}=64$ 的一维卷积，UB 为 128 KB、FP16。请用相位分解与归约维切分两种方案估算 UB 峰值，并说明各自代价。
9. 【工程设计】多分支汇合点前有两条分支，分支 A 的 tile 高度为 8 行、分支 B 为 16 行。按本文的深度优先思想设计汇合调度，并说明需要记录哪些状态才能正确释放缓冲。
10. 【反例分析】某层等效核长 32、等效步长 256。请论证为什么 FFT 快速卷积在该层不成立，并给出一个判断阈值。

## 16. 后续阅读建议

**前置论文**：
- Oppenheim & Schafer, *Discrete-Time Signal Processing*——overlap-save、DFT 与循环卷积的关系，对应 §II-B、§III-B。
- 先读本文引用的步长分解前作 [23]、[24]（论文 Table I 列为 Winograd 步长分解），理解时域累加的版本。
- DeepSleepNet（Supratak et al., 2017）与 TinySleepNet（Supratak et al., 2020）——本文模型所属的 CNN-RNN 睡眠分期家族，对应 §II-A。

**直接相关论文**：
- 本文引用的 FFT 加速器 [14]（TCAD 2019）与 [25]（TCAD 2021）——常规 FFT/Winograd 卷积加速器，关注它们如何处理步长（Table I 标注为丢弃）。
- FFT 量化策略的来源 [31]——Table II 的级间位宽数据出处。
- Table V 中的 CORDIC LSTM 加速器 [39]——无 DSP 的激活函数实现，与本文 LUT 方法对照。

**后续改进方向**【推演】：把 FFT 路径扩展到 Detail 路径并压缩频域权重（例如只存非零相位或降低频域权重位宽）；用更高带宽的权重接口解除关键路径；迁移到低功耗 FPGA 或 ASIC 并给出实测功耗。建议阅读顺序：先读 §II-B 与 Algorithm 1–2 并手推 §7.3，再读 §III-B 的调度图（Fig. 6），最后带着 §9.3 的口径问题回看 Table III 与 Table V。

## 17. 参考资料

1. 原文：[FPGA Acceleration of CNN-BiLSTM for EEG-Based Sleep Staging Featuring FFT-Based Non-Unit Stride Fast Convolution](https://arxiv.org/abs/2611.00669)，arXiv:2611.00669v1，2026-10-31。
2. 论文引用的快速卷积加速器：[14] TCAD 2019、[25] TCAD 2021（题名见原文参考文献，本文未单独核实）。
3. 论文引用的步长分解方法：[23]、[24]（题名见原文参考文献）。
4. 论文引用的 FFT 量化策略：[31]（题名见原文参考文献）。
5. Supratak, Dong, Wu, Guo, Zhang. *DeepSleepNet: A Model for Automatic Sleep Stage Scoring Based on Raw Single-Channel EEG*. IEEE TNSRE 2017.
6. Supratak, Guo, Zhang. *TinySleepNet: An Efficient Deep Learning Model for Sleep Stage Scoring Based on Raw Single-Channel EEG*. EMBC 2020.
7. O'Reilly, Nielsen, Frandsen, Peppard, Mignot, Young. *MASS: An Open-Source Dataset for Sleep Staging*（论文引用为 [2]，MASS-SS3 子集）。

<!-- 事实核对记录
1. 【原文核对】模型参数（256 Hz、30 s、1280 核、步长 12、a_shape 128×5、a_detail 128×4）、Table I、Table II（SQNR 97.8/63.1 dB、RAM 1.5/1.0 KB）、Table III（各层延迟与 AF）、Table IV（精度 83.7%、OJCAS）、Table V（LUT 3065、BRAM 38、DSP 4、10 MHz、11 mW、3.64 GOPS/W、0.91 GOPS/W/DSP）、Fig. 9–14 的数值均对照 arXiv HTML v1。
2. 【原文核对】20.5×、2.27×、2.93×（Fig. 10 题注，对应同时用于 Detail 路径）、模型体积 3→3.5 MB（16.7%）/4.5 MB、访存减少约 165M 与 2.74×（§VI）、BRAM 降低 4.53×（Fig. 13b）、精度 83.8%→降 0.11%、8 比特降 12.2%、BiLSTM 2.368 M 运算/360 ms/0.60 GOPS/W。
3. 【推演标注】输出通道数 128、输出长度 534、直接卷积 87,490,560 次乘加、FFT 路径 4,265,984 次实数乘法（20.5×）、块数 4、频域权重 0.77 MB、常规峰值 20 MMAC/s、能量 45.8 mJ、Detail 层乘 3 的解释均为本文按论文参数复算或反推，论文未直接给出。
4. 【口径说明】论文未说明 20.5× 的计数口径，本文按"只计实数乘法、输入 FFT 每相位一次、IFFT 成对减半"复现到 20.5×；0.91 GOPS/W/DSP 的分子按"常规等效运算量"解释为本文反推（3.64×11 mW = 40 MOPS）。
5. 【不确定】Table III 中 Detail 卷积层 0.823 s 带星号脚注"三组（Fig. 1）"，各行之和 2.516 s 与总计 4.162 s 不符，本文按 ×3 解释；Algorithm 1 在 HTML 版中 if/else 两分支内容相同，疑为渲染丢失，本文按"按下标模 S 分行"的语义描述。
6. 【无论文代码】论文未给出代码链接，§8.3 源码部分标注不适用。
-->
