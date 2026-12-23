---
title: AI Infra 论文精读（20）：INT8 可移植吗？——七类硬件上的量化推理实测
date: 2026-12-23 18:30:00
categories: [论文精读, 量化与实测]
tags: [论文精读, ai-infra-papers, AI-Infra, 实测, NPU, 量化, INT8]
math: true
mermaid: true
---

> 论文：Is INT8 Portable? A Cross-Platform Measurement Study of Quantized Inference on Embedded and Automotive Accelerators（Yuyeong Shin，韩国汽车技术研究院 KATECH；arXiv 2026-09，cs.AR）· [arXiv:2609.16085](https://arxiv.org/abs/2609.16085) · [代码与测量报告](https://github.com/yyshin-katech/embedded-ai-quantization-guide/tree/paper1-v1) · 本文约 1.3 万字，阅读约 33 分钟。覆盖范围：arXiv 全文 v1（正文 §1–§11、参考文献与附录 A 的 claim-to-artifact 映射；未读取代码仓库内容）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | Is INT8 Portable? A Cross-Platform Measurement Study of Quantized Inference on Embedded and Automotive Accelerators |
| 作者与机构 | Yuyeong Shin，Korea Automotive Technology Institute（KATECH），通讯邮箱 yyshin@katech.re.kr【原文，作者栏】 |
| 发表时间、会议或期刊 | arXiv:2609.16085v1，2026-09-14，cs.AR；arXiv.org 永久非独占许可；无会议信息【原文，页眉与页脚】 |
| 原文与官方代码链接 | [arXiv:2609.16085](https://arxiv.org/abs/2609.16085)；[yyshin-katech/embedded-ai-quantization-guide（paper1-v1 分支）](https://github.com/yyshin-katech/embedded-ai-quantization-guide/tree/paper1-v1)：测量脚本与 32 份 HTML 报告，附录 A 把每条编号结论映射到报告与脚本 |
| 研究领域 | 量化推理的跨平台可移植性；嵌入式与车规加速器的实测表征 |
| 研究对象及硬件平台 | 8 个目标、7 类硬件：Raspberry Pi 5（Cortex-A76）、Jetson AGX Orin（Cortex-A78AE、iGPU、2× NVDLA v2）、i.MX8M-Nano（Cortex-A53）、Core i9-10900K、RTX 3080、Qualcomm Hexagon HTP（QCS8550、SA8775P）、DEEPX DX-M1（M.2，PCIe Gen2 ×1）（表 1） |
| 阅读难度与前置知识 | 中等偏低。需要理解对称/非对称量化、QDQ（Quantize–DeQuantize）图格式、INT32 累加与再量化（requantize）；不需要推导训练算法 |
| 复现条件 | 需要上述硬件与 ONNX Runtime、TensorRT、Qualcomm AI Hub、DEEPX 编译器（dx_com 2.4.0）；软件版本在论文中有记录，但每类硬件只有一台样机，绝对数值不可跨节比较（§3.2、§10） |

**一句话总结**：把同一个带 QDQ 尺度的 ONNX 模型固定不变、只更换运行它的硬件，测量延迟比和逐输入预测是否一致，结果发现"INT8 更快、精度损失可控、一次量化到处部署"三条民间假设在嵌入式与车规硬件上全部不成立，而且失效方式与硬件边界无关、只取决于整数 kernel 本身。

**原来有什么问题？** 边缘部署普遍把 INT8 当作默认压缩步骤，基准测试通常只报告一个加速比和一个精度值。**作者发现了什么？** 三条可移植性轴全部断裂：INT8 加速比的正负由 CPU 是否有点积指令决定（有则快 1.83–2.11×，没有则慢 1.65–1.76×）；尺度完全相同的情况下，只有共享同一整数 kernel 的两个目标才逐输入一致（1000/1000），否则落在 958–965/1000 的区间，而 FP32 在所有测量过的目标对上都是 1000/1000；厂商 NPU 会拒绝外部量化的 QDQ 图，一种静默忽略尺度（精度 0.75 → 0.005 但编译、profile、运行都不报错），另一种直接拒编。**提出了什么？** 一种"固定模型产物与尺度、只让整数 kernel/ISA 成为自由变量"的受控测量方法，以及与之配套的发布物。**效果如何？** 除三条主结论外，还发现边缘 NPU 的延迟区间由输出搬运大小而非算力决定，并用固定算力的扫描定位了过渡带（宽度约等于核数）。**有哪些限制？** 每类硬件只有一台样机，延迟多为单次运行，精度多在子集上，ORT 版本无法统一，厂商 NPU 只覆盖 Qualcomm 与 DEEPX。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：这篇论文的方法核心只有一句话——<b>固定 ONNX 文件和量化尺度，只换后端</b>。凡是做不到这一点的比较（例如厂商 NPU 自带量化），作者都降级为"部署观察"而不是"kernel 比较"。</div>

**全文阅读地图**：背景（§2，整数算术推理、点积 ISA、基准测试、并发工作）→ 方法（§3，硬件矩阵、固定产物固定尺度的受控原则）→ 三条主结论（§4 加速比符号、§5 数值不可移植、§6 厂商拥有量化）→ 系统观察（§7 输出大小决定瓶颈区间）→ 支持性表征（§8 Transformer、§9 方法学陷阱）→ 效度威胁（§10）→ 结论（§11）。

## 3. 背景知识与技术演进

### 3.1 技术演进的五个问题

**1. 最原始的方案是什么？为什么当时采用它？** 【原文，§2】早期推理全部用浮点（FP32），因为训练框架、算子库和硬件都原生支持浮点，精度无需额外验证。边缘设备的内存、带宽和功耗预算有限，于是引入了"仅整数算术推理"（integer-arithmetic-only inference）：把权重和激活映射到 INT8，乘积在 INT32 中累加，再重新缩放回 INT8。Jacob 等（2018）把它形式化，Krishnamoorthi（2018）与 Nagel 等（2021）的白皮书把它固化为训练后量化（PTQ）的标准做法。

**2. 传统方案的计算流程、数据流和复杂度是什么？** 【原文，§2、§5】流程是：校准（收集激活范围）→ 为每个张量或每个通道确定尺度 → 生成带 Q/DQ 节点的图或直接生成整数 kernel → 在目标上执行整数矩阵乘 → 在"尾声"（epilogue）里把 INT32 累加结果乘上再量化乘子 $M=(s_a\cdot s_w)/s_{\mathrm{out}}$ 并舍入到 INT8。论文特别指出：Jacob 的流程让 INT32 累加是**精确且与顺序无关**的，实现自由度——也就是不可移植性的来源——全部集中在重新缩放的尾声。计算量方面，INT8 把乘加的位宽降到 8 位、数据搬运量降到 FP32 的四分之一，这是"INT8 更快"民间假设的来源；但论文没有给出理论加速比，而是直接测量。

**3. 当规模扩大或硬件变化时出现什么瓶颈？** 【原文，§1、§4、§6】硬件一变，三件事同时出问题。第一，整数乘加是否"便宜"取决于 CPU 有没有点积指令（ARM dotprod SDOT/UDOT，x86 AVX-512 VNNI）；没有的话，INT8 的加宽与再量化开销无法被更快的内积摊销，INT8 反而变慢。第二，不同硬件上的整数 kernel 对尾声的实现不同，即使尺度完全相同，输出也会在部分输入上翻转。第三，厂商 NPU 更倾向于用自己的量化流程，外部生成的 QDQ 图要么被静默忽略，要么被拒绝编译。

**4. 之前的改进方案解决了什么，又遗留了什么问题？** 【原文，§2】基准测试方面，MLPerf Inference、MLPerf Tiny、MLPerf Mobile 和 AI-Benchmark 提供了跨设备比较的标准流程，但它们按提交、按后端各自量化，从不跨目标固定尺度，也不报告跨目标数值一致性。量化算法方面，SmoothQuant、AWQ、GPTQ、PTQ4ViT 等解决了 Transformer 激活离群值的问题，但那是"如何得到更好的尺度"，不是"同一尺度在不同硬件上是否表现一致"。硬件感知量化方面，MQBench 测量了跨后端的可部署精度差距，Quant-Trim 提出训练时的硬件中立检查点，但都没有在尺度固定的前提下测量逐输入的分歧。与本文最接近的是 Chen 的并发工作：在同一块 GPU 上交换 INT8 GEMM kernel（CUTLASS 与 Triton），把分歧定位到尾声的尺度应用与输出舍入，并证明 2 的幂尺度能恢复跨 kernel 的逐位一致；本文明确不主张发现该机制，而是把它扩展到物理设备边界、视觉与检测模型，并用 FP32 逐位一致作为对照。

**5. 本文处于技术演进的哪个位置？** 【原文，§1 贡献列表】它不提出量化算法，而是一份"测量优先"的研究：提出同产物、同尺度的跨平台方法（§3），给出四条编号结论 C1–C4，并发布脚本与 32 份报告，附录 A 把每条结论映射到产生它的报告。它面向的读者是车规边缘 AI 的工程人员：不可移植的 INT8 数值会破坏安全论证和双计算冗余所依赖的确定性与跨模块一致性。

### 3.2 关键前置概念

**仅整数算术推理与 QDQ。** 定义：实数 $r$ 与整数 $q$ 之间通过尺度 $s$（实数）和零点 $z$（整数）建立映射 $r=s(q-z)$；QDQ 格式在图中显式插入 QuantizeLinear 与 DeQuantizeLinear 节点，把尺度写进模型。直观理解：QDQ 图像一份"带刻度说明的整数菜谱"，任何 runtime 都应按同样的刻度做菜。最小例子：本文的 resnet50_int8_qdq.onnx 内嵌尺度，零点全为零（对称量化），同一个文件既在 CPU EP 上运行，也用来构建 TensorRT 引擎（§3.3）。与本文的关系：QDQ 让"固定尺度"成为可能，是受控实验的前提。

**逐张量与逐通道、对称与非对称。** 【原文，§2】定义：逐张量为整个张量用一个尺度，逐通道为每个输出通道各用一个尺度；对称量化零点为 0，非对称允许零点非零。直观理解：逐通道对卷积权重更精细，因为不同通道的数值范围可能差别很大。最小例子：本文 DETR 实验使用逐通道 QInt8 权重与逐张量 QInt8 激活（§8.1）；NVIDIA 的评估指出对称 INT8 在 CNN 上通常与 FP32 相差约 1% 以内（§2 引用 [6]）。与本文的关系：这些设计轴决定了校准器如何产生尺度，而 §8.3 表明校准器本身就是不可移植的一环。

**点积指令与整数 kernel。** 【原文，§2、§4】定义：ARM SDOT/UDOT（ARMv8.2-A）和 x86 AVX-512 VNNI 是一条指令完成多个 INT8 乘加并累加到 INT32 的指令；gemmlowp、XNNPACK、FBGEMM、MLAS 是利用它们的低精度 GEMM 库，其中 MLAS 是 ONNX Runtime CPU 路径使用的库。直观理解：没有点积指令时，CPU 要先把 INT8 加宽成 INT16/INT32 再做乘加，INT8 的"便宜"就被加宽开销抵消。最小例子：Cortex-A53 没有 dotprod，ResNet-50 从 FP32 的 680.20 ms 变成 INT8 的 1123.02 ms（表 2）。与本文的关系：这是 C1 的直接原因。

**再量化（requantize）尾声。** 定义：整数矩阵乘得到 INT32 累加值后，乘以 $M=s_a s_w/s_{\mathrm{out}}$、加上输出零点、舍入并截断到 INT8 的那一步。直观理解：累加是精确的整数运算，谁算都一样；尾声要处理一个实数乘子和舍入，不同 kernel 有不同的实现方式。与本文的关系：论文把跨 kernel 的输出分歧归因于这一步（引用并发工作）。

**Top-1 一致性与精度的区别。** 【原文，§5】定义：一致性指两个目标对同一批输入给出相同 top-1 预测的输入数；精度指预测与标签相符的比例。直观理解：两个模型可以精度相同却在几十个输入上给出不同的答案，只要翻转相互抵消。最小例子：Jetson iGPU 的 INT8 top-1 为 0.7620，高于 CPU MLAS 的 0.7500，但两者在 39/1000 个输入上预测不同。与本文的关系：这是 C2 只能在逐输入比较中看见、在精度报告中看不见的原因。

**D2H 与瓶颈区间。** 【原文，§7】定义：D2H（device-to-host）指结果从加速器搬回主机；PCIe Gen2 ×1 是 DX-M1 使用的一条链路。直观理解：当模型输出很大时，搬回结果的时间超过计算时间，多核并行也随之失效，因为多个核共享一条链路。与本文的关系：这是 C4 的核心变量。

**NVDLA 与"首选精度"。** 【原文，§2、§8.3】定义：NVDLA 是 NVIDIA 开源的深度学习加速器架构，Jetson AGX Orin 内含两个 NVDLA v2 实例（论文称为 DLA），它是仅支持 INT8 的数据通路。直观理解：一类加速器只擅长一种精度，模型一旦落到它不擅长的结构上就会被切得支离破碎。最小例子：同一组参数让 ResNet-50 顺利卸载到 DLA，却让 DETR 产生 326 个 DLA 层、404 个 GPU 回退层与 16 个 ForeignNodes，耗时 398.64 ms，而同一模型在 iGPU 上用 FP16 只要 13.28 ms。与本文的关系：它说明加速器的"首选精度"本身是模型相关的非可移植属性。

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 浮点推理 | 全程 FP32 | 无量化误差、跨平台逐位一致（在本文配置下） | 内存、带宽、功耗高，部分加速器不支持（DLA 仅 INT8） | 作为对照，验证 INT8 分歧不是浮点归约顺序造成的 |
| 传统 PTQ + 单目标验证 | 校准、量化、在目标上测一个加速比和一个精度 | 流程成熟、工具链齐全 | 不回答跨目标是否一致；精度报告掩盖逐输入翻转 | 固定产物与尺度，逐输入比较多个目标 |
| 跨设备基准（MLPerf 系列等） | 每个提交各自量化，报告吞吐与精度 | 标准化、可比较 | 尺度不固定、不报告跨目标一致性 | 把"尺度固定下的一致性"作为新的测量轴 |
| 硬件感知量化（MQBench、Quant-Trim 等） | 训练或校准时考虑后端 | 缩小可部署精度差距 | 不涉及同一尺度下的 kernel 分歧 | 用受控实验把分歧归因到整数 kernel |
| 外部 QDQ 直接交给厂商 NPU | 一次量化、到处部署 | 若被接受则流程简单 | Qualcomm 静默忽略尺度、精度崩塌；DEEPX 拒编 | 把厂商原生量化作为必需路径并测量两种失败模式 |
| **本文的受控测量** | 同产物、同尺度、只换目标 | 隔离整数 kernel/ISA 这一唯一变量 | 单样机、单次运行、子集评估、版本不可统一 | — |

## 4. 问题定义与瓶颈分析

### 4.1 输入、输出、目标与约束

【原文，§3】**输入**：一个模型产物（例如内嵌 QDQ 尺度的 resnet50_int8_qdq.onnx）、一组目标硬件、固定的输入样本包（分类通常 1000 张）。**输出**：每个目标上的延迟（GPU/加速器路径用事件计时，CPU 路径用墙钟计时，两者不在同一结论中混用；默认 batch 为 1）和逐输入预测。**目标**：回答"INT8 的加速比、数值和可部署性是否随目标变化"，并把变化归因到唯一的自由变量——整数 kernel 或 ISA。**约束**：每类硬件只有一台样机（$n=1$），所以只能对"这台代表性设备"作相对结论，不能对整个 ISA 作总体结论（§10）；多数延迟是单次或 p50，没有置信区间；精度多在子集上。

需要区分三类量：延迟比是评价指标；逐输入一致性是正确性/确定性指标；top-1 或 mAP 是精度指标。三者互相独立：精度不变不代表一致，加速比与两者都无关。

### 4.2 根因与表面现象

【原文，§1、§4–§6】民间假设有三条，论文用三个数字分别给出最小反例：

| 民间假设 | 最小反例【原文】 | 表面现象 | 根因 |
|---|---|---|---|
| INT8 更快 | Cortex-A53 上 ResNet-50 从 680.20 ms 变为 1123.02 ms，慢 1.65×（表 2） | 同一个模型、同一个 runtime，换一块板子结论就反过来 | CPU 没有点积指令，加宽与再量化开销未被摊销（§4） |
| 精度损失小且可控 | Qualcomm HTP 上外部 QDQ 模型 top-1 从 0.75 跌到 0.005，而编译、profile、运行均无报错（§6） | 一个"看起来正常"的模型被部署到设备 | 厂商 NPU 忽略外部尺度，只有原生量化路径才正确 |
| 一次量化到处部署 | 尺度相同的情况下 x86 与 A76 仅在 958/1000 个输入上一致；DEEPX 对外部 QDQ 图直接报错（§5、§6） | 精度报告显示 INT8 与 FP32 几乎无损 | 整数 kernel 的再量化尾声实现不同；厂商编译器拒绝外部 QDQ |

**为什么现有方案不能直接解决。** 【推导】基准测试按提交各自量化，尺度不同就无法判断分歧来自量化器还是 kernel；精度报告是聚合量，翻转相互抵消后看不出来（§5 "Accuracy hides it"）；在厂商 NPU 上，外部 QDQ 根本无法原样运行，所以"固定尺度"的比较在该类硬件上天然不可得，只能作为部署观察。

### 4.3 一个定量例子

【原文，§5】以 CPU ↔ GPU 这一对为例：同一个 resnet50_int8_qdq.onnx 既供 CPU EP 运行，也用来构建 TensorRT 引擎，因此 QDQ 尺度逐位相同，唯一自由变量是 TensorRT 的 INT8 kernel 与 MLAS 的 INT8 kernel。结果两者在 39/1000 个输入上 top-1 不同，而 FP32 在同一对设备上 1000/1000 一致。这个例子把"硬件噪声"和"尺度不匹配"两种解释同时排除，剩下的只能是 kernel 的舍入与累加方式。

## 5. 核心洞察与创新点

### 5.1 四条结论

【原文，§1 贡献列表】C1：INT8 加速比的符号由 CPU 点积 ISA 决定（§4）。C2（头号结论）：INT8 数值在 CPU ↔ CPU 与 CPU ↔ 加速器边界上不可移植，FP32 为逐位一致的对照（§5）。C3：厂商 NPU 拥有量化，自带 QDQ（bring-your-own QDQ，BYO-QDQ）有两种相反的失败模式（§6）。C4：边缘 NPU 的瓶颈区间由输出/搬运大小而非算力决定，固定算力扫描出过渡带，其宽度约等于核数（§7）。

### 5.2 逐项分析

**C1：加速比符号是 ISA 属性。** 作者观察到：决定因素不是 ISA 家族——ARM 的 A53 变慢、A76 与 A78AE 变快——而是是否存在点积/累加指令（§4）。它改变的是"选精度"这一步：过去按模型选 INT8，现在必须按目标核选精度。收益来自避免负优化：同一份二进制在异构 CPU 集群里不能再假设 INT8 是赢面。代价是需要在每种核上重新测量。去掉这一结论（即仍按民间假设行事）的直接后果就是表 2 中 1.65–1.76× 的倒退。

**C2：一致性是"不变量"而非"梯度"。** 【原文，§5】作者观察到一致性呈双峰分布：共享同一整数 kernel 的一对目标 1000/1000 一致（这一对本身跨越两个 SoC、两块板子和两个 ORT 版本 1.23.2 与 1.28.0），不共享的每一对都落在 958–965/1000，与边界是 CPU ↔ CPU 还是 CPU ↔ 加速器无关。这改变了"确定性会随硬件距离逐渐变差"的直觉：它对整数 kernel 是二值的，无法通过选择一个"更近"的第二目标来买回确定性。作者进一步测试了并发工作提出的 2 的幂尺度缓解：把所有 Q/DQ 尺度强制为 2 的幂、重量化权重后，x86 ↔ A76 的一致性反而从 958 降到 869（向上取整）与 919（最近舍入），跨 kernel 的 $|\Delta\mathrm{logit}|$ 增大到 2.35–4.34 倍；平局数量的假设被否定（近似的 .5 平局数基本不变，41 → 36/45）。作者对此的解释是：这两个 MLAS kernel 并不把 $M=2^k$ 特判为共享的精确移位，强制 2 的幂反而粗化了再量化网格。代价与边界：该负结果只在一个模型、两种舍入、一条物理边界上测量。

**C3：厂商拥有量化，两种相反症状。** 【原文，§6】作者观察到同一个外部量化图在两个厂商 NPU 上一个静默失败、一个显式拒绝。它改变的是"量化产物的地位"：在厂商 NPU 上，你验证过的量化不是可移植产物，厂商原生路径才是正确路径，而且更快更省（Qualcomm 原生引擎 748 µs 对外部 QDQ 引擎 1052 µs）。安全含义是相反的：Qualcomm "失败开放"（运行一个坏模型，可能被发布），DEEPX "失败关闭"（拒绝构建，坏东西不会被发布）。

**C4：瓶颈区间由输出大小决定。** 【原文，§7】作者观察到在同一块 PCIe 挂接的 NPU 上，计算量最小的 YOLOv5s 反而比 ResNet-50 慢 26 倍，因为它的输出（5.48 MB）最大。它改变的是"按 TOPS 配置"的做法：对挂在总线后面的加速器，应按数据搬运量来配置和切分。作者用固定算力、只扫输出的合成模型把因果变量分离出来，并给出闭式的配置规则（§6.4、§9）。

**哪些是真正的新发现，哪些是已有技术的组合**：【推导】C1 的机制（点积指令决定 INT8 吞吐）在数据中心 INT8 表征中已有记录（论文引用 [14]），本文的新意是跨设备的"符号翻转"框架及其与精度侧后果的连接；C2 的机制由并发工作定位，本文的新意是物理边界、视觉检测模型和 FP32 对照；C3 的"厂商偏好自己的量化"已有文献指出，本文的新意是两种失败模式的受控记录；C4 是新的部署级观察；2 的幂尺度负结果是对并发工作适用范围的实测界定。

| 对比项 | 民间假设 / 传统做法 | 本文的测量结果 |
|---|---|---|
| 加速比 | INT8 总是更快 | 符号由点积 ISA 决定：+1.83–2.11× 或 −1.65–1.76×（表 2） |
| 数值 | 同一模型在任何目标上给出相同输出 | 共享整数 kernel 才一致；否则 958–965/1000；FP32 1000/1000（表 3） |
| 精度可见性 | 精度报告能反映量化问题 | 翻转净值中性，精度看不出（§5） |
| 部署到厂商 NPU | 外部 QDQ 可直接使用 | 静默忽略（0.75 → 0.005）或拒编；原生路径才正确（§6） |
| 瓶颈判断 | 按 FLOPs/TOPS 评估 NPU | 按输出/搬运大小；过渡带宽度 ≈ 核数（§7） |
| 缓解手段 | 2 的幂尺度可恢复跨 kernel 一致（单 GPU 结论） | 在 x86 ↔ A76 边界上不成立，一致性反而下降（§5） |

**受控比较的数据流（ASCII）**：

```text
            ┌────────────── 同一个 resnet50_int8_qdq.onnx（内嵌尺度，逐位相同）──────────────┐
            │                                  │                                  │
            ▼                                  ▼                                  ▼
   CPU EP (MLAS) × 4                 TensorRT INT8 引擎                  厂商 NPU 编译器
   A76 / A78AE / A53 / x86           Jetson iGPU                         Qualcomm HTP │ DEEPX DX-M1
   ORT 1.28.0 / 1.23.2 / 1.17.1      同一文件构建 → 尺度相同              外部 QDQ 被忽略 │ 外部 QDQ 被拒编
            │                                  │                                  │
            ▼                                  ▼                                  ▼
   逐输入 top-1（固定 1000 张）        逐输入 top-1                        部署观察（尺度未固定，不计入不变量）
            └─────────────── 两两一致性矩阵 ───────────────┘
   FP32 对照：同一批设备、同一 harness → 所有测量过的目标对 1000/1000
   结果：共享 MLAS SDOT kernel 的一对 = 1000/1000；其余 = 958–965/1000
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：C2 的价值在于排除了三种替代解释——不是浮点归约顺序（FP32 对照逐位一致）、不是 ORT 版本（完全一致的一对与不一致的一对都跨版本）、不是尺度不同（GPU 引擎由同一文件构建）。剩下的变量只有整数 kernel。</div>

**图 A（§5）：受控比较的整体机制——同一个内嵌尺度的 ONNX 产物分别交给 CPU 组、加速器组与厂商 NPU 组，再汇总成两两一致性矩阵，并用 FP32 对照排除替代解释**

```mermaid
graph LR
  subgraph ART["固定产物与对照（本文方法的前提）"]
    ONNX[("resnet50_int8_qdq.onnx<br/>QDQ 节点内嵌尺度，零点为 0<br/>所有目标共用同一个文件")]
    FP32["FP32 对照<br/>同一输入包、同一 harness"]
  end
  subgraph CPU["CPU 组：ORT CPU EP（MLAS），固定线程数"]
    A76["Cortex-A76<br/>ORT 1.28.0"]
    A78["Cortex-A78AE<br/>ORT 1.23.2"]
    X86["Core i9<br/>ORT 1.23.2"]
    A53["Cortex-A53<br/>ORT 1.17.1"]
    C1["C1：加速比符号由点积 ISA 决定<br/>A76 1.83× 快、A78AE 2.11× 快<br/>i9 1.76× 慢、A53 1.65× 慢（表 2）"]
  end
  subgraph ACC["加速器组"]
    TRT["TensorRT INT8 引擎<br/>由同一文件构建，尺度逐位相同"]
    IGD["Jetson iGPU"]
    TRT --> IGD
  end
  subgraph NPU["厂商 NPU 组：尺度无法固定，单独归类"]
    QC["Qualcomm Hexagon HTP<br/>外部 QDQ 被静默忽略"]
    DPX["DEEPX DX-M1<br/>外部 QDQ 被拒编"]
  end
  ONNX --> A76
  ONNX --> A78
  ONNX --> X86
  ONNX --> A53
  ONNX --> TRT
  ONNX --> QC
  ONNX --> DPX
  A76 --> MAT["一致性矩阵<br/>每对目标 top-1 相同的输入数<br/>满分 1000"]
  A78 --> MAT
  X86 --> MAT
  A53 --> MAT
  IGD --> MAT
  QC --> OBS["部署观察<br/>不计入 C2 的不变量"]
  DPX --> OBS
  MAT --> C2["C2：共享同一整数 kernel 的一对 1000/1000<br/>其余各对 958–965/1000"]
  FP32 -->|"排除浮点归约顺序与 harness 因素"| C2F["FP32：所有测量过的目标对 1000/1000"]
  C2F -. 对照 .-> C2
  classDef art fill:#fff3e0,stroke:#e65100,color:#000;
  classDef cpu fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef acc fill:#e8f5e9,stroke:#2e7d32,color:#000;
  classDef npu fill:#ffe0b2,stroke:#ef6c00,color:#000;
  classDef res fill:#fafafa,stroke:#616161,color:#000;
  class ONNX,FP32 art
  class A76,A78,X86,A53,C1 cpu
  class TRT,IGD acc
  class QC,DPX npu
  class MAT,OBS,C2,C2F res
```

看这张图要抓住的一点：最左侧的 ONNX 产物从头到尾只有一份、尺度逐位相同，所以蓝色 CPU 组与绿色加速器组之间的任何输出差异只能归因于整数 kernel；而橙色厂商 NPU 组的两家编译器要么忽略、要么拒绝这份尺度，它们只能作为"部署观察"，不能进入不变量比较。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度 / 单位 | 取值范围 | 是否决策变量 |
|---|---|---|---|---|
| $r_a$、$r_w$、$r_{\mathrm{out}}$ | 激活、权重、输出的实数值 | 标量 | 任意实数 | 否 |
| $q_a$、$q_w$、$q_{\mathrm{out}}$ | 对应的 INT8 整数 | 标量 | $[-128,127]$ | 否 |
| $s_a$、$s_w$、$s_{\mathrm{out}}$ | 尺度（实数/整数步长） | 实数 | $(0,\infty)$ | 否（由校准决定） |
| $z_a$、$z_w$、$z_{\mathrm{out}}$ | 零点 | 整数 | $[-128,127]$ | 否 |
| $n$ | 内积长度（ reductions 维度） | 无量纲 | 正整数 | 否 |
| $\mathrm{acc}$ | INT32 累加结果 | 整数 | $[-2^{31},2^{31})$ | 否 |
| $M$ | 再量化乘子 $s_a s_w/s_{\mathrm{out}}$ | 实数 | 通常 $(0,1)$ | 否 |
| $M_0$ | $M$ 的定点近似 | 整数 | $[2^{30},2^{31})$（gemmlowp 风格） | kernel 实现选择 |
| $Q_{\mathrm{out}}$ | 输出张量字节数 | B | — | 否（模型属性） |
| $T_c$ | 单核推理计算时间 | ms | — | 否 |
| $N$ | 核数 | 无量纲 | 正整数 | 否 |
| $b$、$a$ | D2H 线性拟合的斜率与截距 | ms/MB、ms | 2.456、约 0.1【推演】 | 否 |

### 6.2 量化映射与整数点积

**它要解决什么问题？** 说明为什么 INT32 累加是精确的，以及所有实现自由度为什么集中在尾声。**出发点**是仿射量化定义 $r=s\,(q-z)$。于是实数点积

$$r_{\mathrm{out}}=\sum_{i=1}^{n} r_{a,i}\,r_{w,i}=\sum_{i=1}^{n} s_a(q_{a,i}-z_a)\,s_w(q_{w,i}-z_w)=s_a s_w\sum_{i=1}^{n}(q_{a,i}-z_a)(q_{w,i}-z_w).$$

令 $\mathrm{acc}=\sum_i (q_{a,i}-z_a)(q_{w,i}-z_w)$，它是整数，只要 $|\mathrm{acc}|<2^{31}$ 就在 INT32 中精确表示且与求加顺序无关。**每一项的含义**：$s_a s_w$ 是两个尺度之积，把整数累加值还原成实数。**成立条件**：$n\cdot 127\cdot 128<2^{31}$，即 $n<133{,}144$【推导】，常见卷积与全连接的内积长度远小于此。若零点不为零，把括号展开可得三项：

$$\mathrm{acc}=\sum_i q_{a,i}q_{w,i}-z_a\sum_i q_{w,i}-z_w\sum_i q_{a,i}+n\,z_a z_w,$$

其中 $\sum_i q_{w,i}$ 只依赖权重，可以预先计算；$\sum_i q_{a,i}$ 需要在运行时对激活求和。三项都是整数，仍然精确，但多出两次求和的开销，这是对称量化（零点为 0）在实现上更省的原因之一，也是本文 ResNet-50 实验里"零点全为零，$M$ 是唯一分歧项"的前提。

**再量化步骤**：要把 $r_{\mathrm{out}}$ 重新表示为输出尺度 $s_{\mathrm{out}}$、零点 $z_{\mathrm{out}}$ 的 INT8：

$$q_{\mathrm{out}}=\mathrm{clip}\Big(\mathrm{round}\big(M\cdot \mathrm{acc}+z_{\mathrm{out}}\big),\,-128,\,127\Big),\qquad M=\frac{s_a\,s_w}{s_{\mathrm{out}}}.$$

**【原文，§5】**本文的 ResNet-50 QDQ 模型零点全为零，所以 $M$ 是唯一的分歧项。实现自由度有两处：$M$ 是实数，kernel 通常用定点乘子近似（例如 $M\approx M_0\cdot 2^{-31}$）；以及舍入方式（半偶、半远离零、向下取整等）。不同 kernel 在这两处的选择不同，就会在部分输入上得到不同的 $q_{\mathrm{out}}$。

### 6.3 手算：一个 2×2 INT8 GEMM 与 FP32 参考的差异来源【推演】

论文没有给出逐元素的手算例子，下面这组数值是本文设计的，用来把"差异来源"拆开。设定对称量化（零点为 0），$s_a=0.1$，$s_w=0.05$，$s_{\mathrm{out}}=0.2$，于是 $M=0.1\times0.05/0.2=0.025=1/40$。

**实数输入**（故意不落在量化网格上；下文用 $[a, b; c, d]$ 表示两行两列矩阵，分号分隔行）：激活 $A=[0.98, 2.03; 2.96, -4.02]$，权重 $W=[0.05, -0.10; 0.15, 0.20]$。

**第一步：量化输入。** $q=\mathrm{round}(r/s)$：$q_a=[10, 20; 30, -40]$（$0.98/0.1=9.8\to10$，$2.03/0.1=20.3\to20$，$2.96/0.1=29.6\to30$，$-4.02/0.1=-40.2\to-40$）；权重恰在网格上，$q_w=[1, -2; 3, 4]$。

**第二步：整数累加（精确）。**

$$\mathrm{acc}=q_a q_w=[10\cdot1+20\cdot3, 10\cdot(-2)+20\cdot4; 30\cdot1+(-40)\cdot3, 30\cdot(-2)+(-40)\cdot4]=[70, 60; -90, -220].$$

**第三步：还原成实数。** $s_a s_w=0.005$，所以整数路径在没有尾声舍入时给出 $[0.35, 0.30; -0.45, -1.10]$。

**第四步：FP32 参考。** 用实数输入直接相乘：$r_{00}=0.98\cdot0.05+2.03\cdot0.15=0.049+0.3045=0.3535$；$r_{01}=0.98\cdot(-0.10)+2.03\cdot0.20=-0.098+0.406=0.308$；$r_{10}=2.96\cdot0.05+(-4.02)\cdot0.15=0.148-0.603=-0.455$；$r_{11}=2.96\cdot(-0.10)+(-4.02)\cdot0.20=-0.296-0.804=-1.100$。

**差异来源一：输入量化误差。** 第三步与第四步之差为 $[-0.0035, -0.008; +0.005, 0]$，量级约 $10^{-3}$，来自激活被舍入到网格；累加本身没有贡献误差。

**第五步：再量化。** 精确的 $M\cdot\mathrm{acc}=\mathrm{acc}/40=[1.75, 1.5; -2.25, -5.5]$，四个值里有两个恰好落在半格上。

**差异来源二：尾声的舍入与乘子近似。** 考虑两种都"合法"的实现：

- 实现 A（FP32 计算 $M\cdot\mathrm{acc}$，再按半偶舍入）：$q_{\mathrm{out}}=[2, 2; -2, -6]$，反量化 $s_{\mathrm{out}}q_{\mathrm{out}}=[0.4, 0.4; -0.4, -1.2]$，相对 FP32 参考的误差 $[+0.0465, +0.092; +0.055, -0.100]$。
- 实现 B（gemmlowp 风格定点乘子，$M_0=\lfloor M\cdot2^{31}\rfloor=53{,}687{,}091$，$q_{\mathrm{out}}=\lfloor(\mathrm{acc}\cdot M_0+2^{30})/2^{31}\rfloor$）：对 $\mathrm{acc}=60$，$60\cdot53{,}687{,}091=3{,}221{,}225{,}460$，加 $2^{30}$ 得 $4{,}294{,}967{,}284$，比 $2\cdot2^{31}=4{,}294{,}967{,}296$ 小 12，整除结果为 1；对 $\mathrm{acc}=-220$ 得 $-5$；于是 $q_{\mathrm{out}}=[2, 1; -2, -5]$，反量化 $[0.4, 0.2; -0.4, -1.0]$，误差 $[+0.0465, -0.108; +0.055, +0.100]$。

两种实现在四个位置上有两个不同（$2$ 对 $1$，$-6$ 对 $-5$），反量化后的差为 0.2，等于一个输出量化步长；若把 $M_0$ 向上取整为 53,687,092，实现 B 的结果就与实现 A 相同。**这就是 C2 的微观形态**：尺度、输入、累加值完全相同，只是 kernel 对乘子的取整方向不同，输出就在部分元素上不同。在本例中尾声误差（约 0.1）远大于输入量化误差（约 0.008），因为 $s_{\mathrm{out}}=0.2$ 取得较粗；真实网络的输出尺度更小，但机制相同。**边界与数值稳定性**：当 $M\cdot\mathrm{acc}$ 恰为半格时最易受舍入方式影响；$M$ 越小、定点乘子的相对误差越大。需要强调，本例是教学用的定点形式，论文没有读取 MLAS 或 TensorRT 的 kernel 源码，其机制归因依赖并发工作与输入/输出测量（§10）。

<div class="f20-figC">
<style>
.f20-figC{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f20-figC .f20-title{font-weight:bold;font-size:15px;margin-bottom:4px;}
.f20-figC .f20-legend{font-size:12px;margin-bottom:8px;}
.f20-figC .f20-chip{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #bbb;}
.f20-figC .f20-legend .f20-chip:first-child{margin-left:0;}
.f20-figC .f20-set{font-size:12.5px;margin-bottom:8px;}
.f20-figC .f20-set span{display:inline-block;background:#fff;border:1px solid #e0e0e0;border-radius:3px;padding:1px 6px;margin:1px 4px 1px 0;}
.f20-figC .f20-sub{font-weight:bold;font-size:13px;margin:8px 0 4px;}
.f20-figC .f20-wrap{overflow-x:auto;}
.f20-figC .f20-row{display:inline-flex;align-items:flex-start;gap:8px;padding-bottom:4px;}
.f20-figC .f20-stage{display:inline-flex;flex-direction:column;align-items:center;}
.f20-figC .f20-cap{font-size:11.5px;text-align:center;min-height:32px;width:124px;color:#222;}
.f20-figC .f20-g{display:inline-grid;grid-template-columns:repeat(2,58px);gap:3px;}
.f20-figC .f20-c{height:30px;line-height:30px;text-align:center;font-size:12px;border:1px solid #e0e0e0;border-radius:3px;background:#fff;}
.f20-figC .f20-c.f20-half{background:#ffe082;}
.f20-figC .f20-c.f20-diff{background:#ef9a9a;}
.f20-figC .f20-c.f20-same{background:#c8e6c9;}
.f20-figC .f20-c.f20-q{background:#e3f2fd;}
.f20-figC .f20-arrow{align-self:center;color:#555;font-weight:bold;padding-top:24px;}
.f20-figC .f20-detail{font-size:12px;background:#fff;border:1px dashed #bbb;border-radius:4px;padding:6px 8px;margin-top:6px;}
.f20-figC .f20-note{font-size:13px;margin-top:8px;}
</style>
<div class="f20-title">图 C（§6.3）：手推 2×2 INT8 GEMM——INT32 累加值完全相同，只因尾声乘子的取整方向不同，acc = 60 与 acc = −220 两处的输出就不一样</div>
<div class="f20-legend"><span class="f20-chip" style="background:#e3f2fd;"></span>量化后的整数输入　<span class="f20-chip" style="background:#ffe082;"></span>M·acc 恰为半格（最易受舍入影响）　<span class="f20-chip" style="background:#ef9a9a;"></span>两种实现输出不同的位置　<span class="f20-chip" style="background:#c8e6c9;"></span>两种实现输出相同</div>
<div class="f20-set">设定（对称量化，零点为 0）：<span>s_a = 0.1</span><span>s_w = 0.05</span><span>s_out = 0.2</span><span>M = s_a·s_w / s_out = 0.025 = 1/40</span><span>激活 A = [0.98, 2.03; 2.96, −4.02]</span><span>权重 W = [0.05, −0.10; 0.15, 0.20]</span><span>输出步长 s_out = 0.2</span></div>
<div class="f20-sub">第一步 → 第二步 → 第四步 → 第五步：分歧出现之前，两条实现路径完全一致</div>
<div class="f20-wrap">
<div class="f20-row">
<div class="f20-stage"><div class="f20-cap">第一步：q_a = round(A / 0.1)</div><div class="f20-g"><div class="f20-c f20-q">10</div><div class="f20-c f20-q">20</div><div class="f20-c f20-q">30</div><div class="f20-c f20-q">−40</div></div></div>
<div class="f20-arrow">→</div>
<div class="f20-stage"><div class="f20-cap">第一步：q_w（恰在网格上）</div><div class="f20-g"><div class="f20-c f20-q">1</div><div class="f20-c f20-q">−2</div><div class="f20-c f20-q">3</div><div class="f20-c f20-q">4</div></div></div>
<div class="f20-arrow">→</div>
<div class="f20-stage"><div class="f20-cap">第二步：acc = q_a·q_w（INT32，精确、与顺序无关）</div><div class="f20-g"><div class="f20-c">70</div><div class="f20-c">60</div><div class="f20-c">−90</div><div class="f20-c">−220</div></div></div>
<div class="f20-arrow">→</div>
<div class="f20-stage"><div class="f20-cap">第四步：FP32 参考 r（实数输入直接相乘）</div><div class="f20-g"><div class="f20-c">0.3535</div><div class="f20-c">0.308</div><div class="f20-c">−0.455</div><div class="f20-c">−1.100</div></div></div>
<div class="f20-arrow">→</div>
<div class="f20-stage"><div class="f20-cap">第五步：M·acc = acc / 40（两个值恰为半格）</div><div class="f20-g"><div class="f20-c">1.75</div><div class="f20-c f20-half">1.5</div><div class="f20-c">−2.25</div><div class="f20-c f20-half">−5.5</div></div></div>
</div>
</div>
<div class="f20-sub">第五步的两种"合法"实现：同一 acc、同一 M，只是乘子的近似与舍入不同</div>
<div class="f20-wrap">
<div class="f20-row">
<div class="f20-stage"><div class="f20-cap"><b>实现 A</b>：FP32 计算 M·acc，再按半偶舍入 → q_out</div><div class="f20-g"><div class="f20-c f20-same">2</div><div class="f20-c f20-diff">2</div><div class="f20-c f20-same">−2</div><div class="f20-c f20-diff">−6</div></div><div class="f20-cap">反量化 0.2·q_out：[0.4, 0.4; −0.4, −1.2]</div></div>
<div class="f20-arrow">对比</div>
<div class="f20-stage"><div class="f20-cap"><b>实现 B</b>：gemmlowp 风格定点乘子 M₀ = ⌊M·2³¹⌋ = 53,687,091 → q_out</div><div class="f20-g"><div class="f20-c f20-same">2</div><div class="f20-c f20-diff">1</div><div class="f20-c f20-same">−2</div><div class="f20-c f20-diff">−5</div></div><div class="f20-cap">反量化 0.2·q_out：[0.4, 0.2; −0.4, −1.0]</div></div>
<div class="f20-arrow">→</div>
<div class="f20-stage"><div class="f20-cap"><b>差</b>：四个位置中两个不同</div><div class="f20-g"><div class="f20-c f20-same">0</div><div class="f20-c f20-diff">0.2</div><div class="f20-c f20-same">0</div><div class="f20-c f20-diff">0.2</div></div><div class="f20-cap">相差一个输出量化步长 0.2</div></div>
</div>
</div>
<div class="f20-detail">实现 B 在 acc = 60 上的算术：60 × 53,687,091 = 3,221,225,460；加 2³⁰ 得 4,294,967,284，比 2·2³¹ = 4,294,967,296 小 12，整除结果为 1（实现 A 为 2）；对 acc = −220 得 −5（实现 A 为 −6）。若把 M₀ 向上取整为 53,687,092，实现 B 的结果就与实现 A 相同。本例中尾声误差约 0.1，远大于输入量化误差约 0.008，因为 s_out = 0.2 取得较粗；真实网络的输出尺度更小，但机制相同。</div>
<div class="f20-note">看这张图要抓住的一点：第二步的 INT32 累加对两种实现完全相同（70、60、−90、−220），分歧全部发生在"累加之后"的尾声——乘子取整方向不同，就让两个半格位置（1.5 与 −5.5）落到不同一侧，输出元素相差一个量化步长。尺度相同、输入相同、累加值相同，输出仍然不同：这就是 C2 在单个元素上的微观形态。</div>
</div>

**2 的幂尺度为何在这里无效。** 【原文，§5】若所有尺度都是 2 的幂，$M=2^{k_a+k_w-k_{\mathrm{out}}}$ 成为纯移位，理论上任何 kernel 都应得到相同结果。但实测把尺度强制为 2 的幂并重新量化权重后，一致性从 958 降到 869/919；作者的探针报告显示跨 kernel 的 $|\Delta\mathrm{logit}|$ 增大 2.35–4.34 倍，而"更多 .5 平局被不同舍入规则拆分"的假设被否定（近平局数 41 → 36/45）。【推导】一种解释是：这些 MLAS kernel 并没有把 $M=2^k$ 识别为精确移位，于是取整方向不同的乘子仍然分歧，而 2 的幂尺度让量化网格更粗，输入量化误差也更大，两者叠加使一致性下降。

### 6.4 输出大小决定瓶颈区间的模型

**它要解决什么问题？** 解释为什么输出越大、多核加速越弱，并给出"加核何时无用"的闭式阈值。**出发点**：单次推理的时间近似为计算与 D2H 搬运的最大值

$$T_{\text{single}}\approx\max\big(T_c,\;T_{\mathrm{D2H}}(Q_{\mathrm{out}})\big),\qquad T_{\mathrm{D2H}}(Q)=a+b\,Q,$$

【原文，§7】$b=2.456$ ms/MB 是对 DX-M1 所在主机 PCIe Gen2 ×1 链路的线性拟合；【推演】用表 5 的点反推，截距约为 0.1 ms（例如 256,368 B 测得 0.776 ms，拟合 $0.1+2.456\times0.256=0.73$ ms；511,952 B 测得 1.367 ms，拟合 1.36 ms）。**多核情形**：$N$ 个核共享一条链路，若每个核在 $T_c$ 内产生 $Q$ 字节，链路需要在 $T_c$ 内送出 $N\cdot Q$ 字节；一旦 $T_{\mathrm{D2H}}(N Q)>T_c$，吞吐不再随核数增长。令 $a\approx0$，得两个阈值：

$$Q^{\ast}_{N}=\frac{T_c\cdot \mathrm{BW}}{N}\ \text{（多核扩展开始失效）},\qquad Q^{\ast}_{1}=T_c\cdot\mathrm{BW}\ \text{（单次推理变为 D2H 受限）},\qquad \mathrm{BW}=\frac{1}{b}\approx0.407\ \text{GB/s}.$$

**用论文数据算一遍**：$T_c=2.70$ ms，$N=3$。无截距时 $Q^{\ast}_{N}=2.70\times0.407/3=0.366$ MB（约 375 KB），$Q^{\ast}_{1}=1.10$ MB；论文用带截距的拟合给出 326,377 B（≈319–326 KB）与 1,095,949 B（≈1.05–1.10 MB），二者之比 3.36，接近核数 3。【推导】两个阈值之比在 $a=0$ 时精确等于 $N$；截距为正时比值为 $(T_c-a)/(T_c/N-a)$，略大于 $N$（本例 $2.6/0.8=3.25$），与论文测得的 3.36 方向一致。**成立条件**：计算时间与输出大小无关（合成扫描中 1 核推理 p50 的离散度为 4.9%）、链路是唯一瓶颈、各核均匀分担。**边界**：表 5 中 2 MB 的点测得 8.892 ms，而线性拟合给出约 5.0 ms，说明输出远超过渡带后 D2H 代价呈超线性【推演】，闭式规则不应外推到远超 $Q^{\ast}_1$ 的情形；阈值的具体位置依赖链路带宽，但"带宽等于核数"的结构性结论与带宽无关（§10）。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：INT8 的全部数值分歧都发生在"INT32 累加之后"的那一步——乘子 $M$ 的近似与舍入。累加值相同、尺度相同，仅仅乘子取整方向不同，就足以让输出元素相差一个量化步长。</div>

## 7. 算法执行流程

### 7.1 以实验流程替代算法手推

本节不适用（算法部分）：本文是测量研究，没有提出融合、调度或量化算法，没有可手推的状态转移。按指南要求，这里用论文的核心方法——**"固定 ONNX + 固定尺度，只换后端"的受控实验流程**，以及 **BYO-QDQ 在厂商 NPU 上的失败路径**——作为替代，完整手推一遍。流程依据 §3.3、§5、§6 与附录 A 整理【推导】，所有数字为论文实测【原文】。

### 7.2 受控实验流程

```text
输入：FP32 模型、校准集、目标硬件列表、固定输入包（分类 1000 张）
 1. 产物固定：ORT quantize_static 生成 resnet50_int8_qdq.onnx（QDQ 节点内嵌尺度，零点为 0）
 2. FP32 对照：同一输入包在每个目标的 FP32 路径上运行，记录逐输入 top-1 与延迟
 3. CPU 组：同一 ONNX → 各 CPU 的 ORT CPU EP（MLAS）
    A76: ORT 1.28.0 | A78AE: 1.23.2 | x86 i9: 1.23.2 | A53: 1.17.1；固定线程数
 4. 加速器组：同一 ONNX → 构建 TensorRT INT8 引擎 → Jetson iGPU 运行
 5. 厂商 NPU 组：同一 ONNX → Qualcomm AI Hub / DEEPX 编译器（尺度无法固定，单独归类）
 6. 一致性矩阵：对每一对目标统计 top-1 相同的输入数（满分 1000）
 7. 归因：按"整数 kernel 是否相同"给各对分组；检查 FP32 对照是否 1000/1000
 8. 机制探针：把所有 Q/DQ 尺度改为 2 的幂 → 重新量化权重 → 重跑 x86 ↔ A76
 9. 输出：C1（延迟比符号）、C2（一致性双峰）、C3（两种失败模式）
```

**逐步手推（以论文数据为状态）**：

| 步骤 | 操作 | 观测到的状态 | 决策 / 淘汰的解释 |
|---|---|---|---|
| 1 | 生成 QDQ 产物 | 一个 ONNX 文件，尺度内嵌 | 后续所有目标共用这一个文件，排除"量化器不同" |
| 2 | FP32 对照 | 所有测量过的目标对 1000/1000 | 淘汰"浮点归约顺序或 harness 造成分歧"；该结论限定在固定线程数的配置下 |
| 3 | 四个 CPU 运行 INT8 | A76 1.83× 快、A78AE 2.11× 快、i9 1.76× 慢、A53 1.65× 慢（表 2） | C1 成立；A78AE 与 i9 同为 ORT 1.23.2，符号相反，淘汰"版本差异导致符号翻转" |
| 4 | TensorRT 引擎 | 由同一文件构建，尺度逐位相同 | GPU 行可以进入 kernel 比较，而不是部署观察 |
| 5 | 厂商 NPU | Qualcomm 运行但 top-1 0.005；DEEPX 报 GraphStructureError | 尺度未被采用，这两行不计入 C2 的不变量 |
| 6 | 一致性矩阵 | A78AE ↔ A76：1000/1000；A53 ↔ A76：965；A53 ↔ i9：961；A76 ↔ i9：958；iGPU ↔ A78AE：961；DX-M1 ↔ A76：939（表 3） | 双峰出现；CPU ↔ 加速器的 961 落在 CPU ↔ CPU 的 958–965 区间内，淘汰"边界类型决定一致性" |
| 7 | 归因 | 完全一致的一对共享 MLAS SDOT kernel，且跨 ORT 版本；不一致的各对 kernel 不同 | 分歧由整数 kernel 决定；重复 30 次运行逐位一致，淘汰"运行间噪声" |
| 8 | 2 的幂探针 | ceil：958 → 869；nearest：958 → 919；$|\Delta\mathrm{logit}|$ ×2.35–4.34；近平局数 41 → 36/45 | 缓解在本边界不成立；"平局拆分"假设被否定，"网格粗化放大尾声分歧"被支持 |
| 9 | 精度核对 | iGPU INT8 top-1 0.7620，CPU MLAS INT8 0.7500 | 翻转净值中性，精度报告不可见 |

### 7.3 BYO-QDQ 在厂商 NPU 上的失败路径

```text
输入：外部量化的 ResNet-50 ONNX-QDQ（同一份文件）
路径 A（Qualcomm Hexagon HTP，静默）：
  提交 AI Hub → 编译通过 → profile 通过 → 设备运行无报错 → 设备 top-1 = 0.005
  对照：同一 ONNX 在 x86 CPU 上 0.753；HTP 的 FP32/fp16 路径 0.745 → 失败仅限"外部 INT8 尺度被丢弃"
  正确路径：submit_quantize_job（HTP 原生 QDQ）→ top-1 0.735，748 µs（外部 QDQ 引擎 1052 µs）
路径 B（DEEPX DX-M1，显式）：
  提交同一类图 → GraphStructureError: 106 isolated node(s) → InternalError，无引擎产出
  正确路径：提供 FP32 模型，由 DEEPX 编译器执行自己的 PTQ → top-1 0.7660
```

【原文，§6】两条路径的症状相反，规则相同：加速器而不是你的工具链定义数值。Qualcomm 失败开放，坏模型可能被发布；DEEPX 失败关闭，坏东西不会被发布。

<div class="f20-figB">
<style>
.f20-figB{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f20-figB .f20-title{font-weight:bold;font-size:15px;margin-bottom:4px;}
.f20-figB .f20-legend{font-size:12px;margin-bottom:8px;}
.f20-figB .f20-chip{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #bbb;}
.f20-figB .f20-legend .f20-chip:first-child{margin-left:0;}
.f20-figB .f20-sub{font-weight:bold;font-size:13px;margin:6px 0 4px;}
.f20-figB .f20-wrap{overflow-x:auto;}
.f20-figB .f20-row{display:inline-flex;align-items:stretch;gap:6px;}
.f20-figB .f20-box{width:150px;background:#fff;border:1px solid #e0e0e0;border-radius:4px;padding:6px 8px;font-size:12px;}
.f20-figB .f20-box b{display:block;font-size:12.5px;margin-bottom:2px;}
.f20-figB .f20-box.f20-grey{background:#eceff1;}
.f20-figB .f20-box.f20-blue{background:#e3f2fd;border-color:#1565c0;}
.f20-figB .f20-box.f20-orange{background:#ffe0b2;border:2px solid #ef6c00;}
.f20-figB .f20-arrow{align-self:center;color:#555;font-weight:bold;}
.f20-figB .f20-cards{display:flex;flex-wrap:wrap;gap:8px;margin-top:4px;}
.f20-figB .f20-card{flex:1 1 220px;min-width:220px;background:#fff;border:1px solid #e0e0e0;border-top:4px solid #9e9e9e;border-radius:4px;padding:6px 8px;font-size:12px;}
.f20-figB .f20-card.f20-green{border-top-color:#2e7d32;}
.f20-figB .f20-card.f20-red{border-top-color:#c62828;}
.f20-figB .f20-card b{display:block;font-size:12.5px;margin-bottom:3px;}
.f20-figB .f20-chain{display:flex;flex-wrap:wrap;align-items:center;gap:3px;}
.f20-figB .f20-chain span{display:inline-block;padding:1px 6px;border-radius:3px;border:1px solid #e0e0e0;background:#eceff1;font-size:11.5px;}
.f20-figB .f20-chain span.f20-bad{background:#ef9a9a;}
.f20-figB .f20-chain span.f20-good{background:#c8e6c9;}
.f20-figB .f20-chain i{font-style:normal;color:#555;font-weight:bold;}
.f20-figB .f20-tag{display:inline-block;font-size:11px;padding:0 6px;border-radius:3px;margin-left:4px;vertical-align:1px;}
.f20-figB .f20-tag.f20-open{background:#ef9a9a;color:#222;}
.f20-figB .f20-tag.f20-closed{background:#ffe0b2;color:#222;}
.f20-figB .f20-note{font-size:13px;margin-top:8px;}
</style>
<div class="f20-title">图 B（§7.3）：INT8 量化管线中哪一步"精确"、哪一步有"实现自由度"，以及同一份外部 QDQ 图在厂商 NPU 上的两条失败路径</div>
<div class="f20-legend"><span class="f20-chip" style="background:#eceff1;"></span>准备 / 输出　<span class="f20-chip" style="background:#e3f2fd;"></span>精确的整数步骤（谁算都一样）　<span class="f20-chip" style="background:#ffe0b2;"></span>实数乘子与舍入：实现自由度，分歧来源　<span class="f20-chip" style="background:#c8e6c9;"></span>尺度被采纳的正确路径　<span class="f20-chip" style="background:#ef9a9a;"></span>失败路径</div>
<div class="f20-sub">上半：INT8 量化管线（Jacob 流程，零点为 0 时 M 是唯一分歧项）</div>
<div class="f20-wrap">
<div class="f20-row">
<div class="f20-box f20-grey"><b>FP32 模型 + 校准集</b>训练框架导出的浮点模型</div>
<div class="f20-arrow">→</div>
<div class="f20-box f20-grey"><b>校准</b>收集激活范围；为每个张量或每个通道确定尺度 s_a、s_w、s_out</div>
<div class="f20-arrow">→</div>
<div class="f20-box f20-blue"><b>量化 Q</b>q = round(r / s)；写成 QDQ 图，尺度内嵌进 ONNX（本文 ResNet-50 零点全为 0）</div>
<div class="f20-arrow">→</div>
<div class="f20-box f20-blue"><b>INT8 GEMM</b>INT8 × INT8 → INT32 累加 acc；只要 |acc| &lt; 2³¹ 就精确且与求加顺序无关</div>
<div class="f20-arrow">→</div>
<div class="f20-box f20-orange"><b>requantize 尾声</b>q_out = clip(round(M·acc + z_out), −128, 127)，M = s_a·s_w / s_out；M 用定点乘子近似（如 M₀·2⁻³¹），舍入方式各异</div>
<div class="f20-arrow">→</div>
<div class="f20-box f20-grey"><b>输出</b>INT8 q_out（或反量化回实数）</div>
</div>
</div>
<div class="f20-sub">下半：同一份外部量化的 ResNet-50 ONNX-QDQ 交给三类后端</div>
<div class="f20-cards">
<div class="f20-card f20-green"><b>CPU EP（MLAS）/ TensorRT 引擎</b><div class="f20-chain"><span>同一 ONNX 文件</span><i>→</i><span>尺度逐位相同</span><i>→</i><span class="f20-good">可做 kernel 比较</span></div>TensorRT 引擎由同一文件构建；GPU 行进入 C2 的不变量，而不是部署观察。</div>
<div class="f20-card f20-red"><b>路径 A：Qualcomm Hexagon HTP（静默）<span class="f20-tag f20-open">失败开放</span></b><div class="f20-chain"><span>提交 AI Hub</span><i>→</i><span>编译通过</span><i>→</i><span>profile 通过</span><i>→</i><span>设备运行无报错</span><i>→</i><span class="f20-bad">设备 top-1 = 0.005</span></div>对照：同一 ONNX 在 x86 CPU 上 0.753；HTP 的 FP32 / fp16 路径 0.745 → 失败仅限"外部 INT8 尺度被丢弃"。<div class="f20-chain" style="margin-top:4px;"><span>正确路径：submit_quantize_job（HTP 原生 QDQ）</span><i>→</i><span class="f20-good">top-1 0.735，748 µs</span><i>｜</i><span>外部 QDQ 引擎 1052 µs</span></div></div>
<div class="f20-card f20-red"><b>路径 B：DEEPX DX-M1（显式）<span class="f20-tag f20-closed">失败关闭</span></b><div class="f20-chain"><span>提交同一类图</span><i>→</i><span class="f20-bad">GraphStructureError: 106 isolated node(s)</span><i>→</i><span class="f20-bad">InternalError，无引擎产出</span></div>连编译都过不去，坏模型不会被发布。<div class="f20-chain" style="margin-top:4px;"><span>正确路径：提供 FP32 模型，由 DEEPX 编译器执行自己的 PTQ</span><i>→</i><span class="f20-good">top-1 0.7660</span></div></div>
</div>
<div class="f20-note">看这张图要抓住的一点：管线上只有橙色的 requantize 尾声一处实现自由度，CPU 与 GPU 之间的输出分歧都来自这里；而到了厂商 NPU，问题不再是"尾声怎么舍入"，而是你这份尺度根本没被采用——两家厂商分别用"静默跑出 0.005"和"直接拒编"两种相反症状表达同一条规则：加速器而不是你的工具链定义数值。</div>
</div>

### 7.4 C4 的单变量扫描流程

【原文，§7】三个真实模型（表 4）同时在算力和输出上不同，无法描出边界，于是作者构造合成模型：固定的重型卷积主干保持 NPU 算力恒定（1 核推理 p50 = 2.70 ms，12 个点上离散 4.9%），由一个 4 通道瓶颈接 $1\times1$ 扩展头只改变输出张量，输出从 3,920 B 扫到 3,999,968 B（1020×，12 个点）。观测：输出低于约 63 KB 时 3 核扩展停在 2.97–2.99× 的平台；随后单调下降到 1.00×；各核任务占比从 33/33/33 迁移到 98/2/0，与 YOLO26n 的 472/28/2 特征吻合。表 5 给出五个代表点：3,920 B → D2H 0.141 ms、2.98×；256,368 B → 0.776 ms、1.99×；511,952 B → 1.367 ms、1.59×；1,000,384 B → 2.429 ms、1.21×；1,999,984 B → 8.892 ms、1.00×。

## 8. 深入工程实现

本节不适用（源码部分）：本文没有提出新的实现，也没有读取 MLAS、TensorRT 或厂商编译器的 kernel 源码（§10 明确说明机制归因"不是 kernel 内省"）。论文发布的仓库包含脚本与报告，附录 A 列出了与各结论对应的报告名（例如 §4 对应 stage4_arm_cpu_fallback_report.html、stage4_imx8mn_a53_report.html、stage4_jetson_agx_orin_a78ae_report.html；§5 的 2 的幂探针对应 stage5_pot_scales_report.html；§7 对应 stage4_deepx_dxm1_crossover_report.html 与 stage4_deepx_dxm1_transition_report.html；§6 对应 stage4_qualcomm_aihub_report.html 与 stage4_deepx_dxm1_accuracy_report.html）。本文作者未读取该仓库，以下九维表只整理论文正文中可确认的信息。

| 维度 | 论文中的对应物 | 说明 |
|---|---|---|
| 数据布局 | 逐通道 QInt8 权重、逐张量 QInt8 激活（DETR 实验，§8.1）；ResNet-50 QDQ 零点为 0（§5） | 【原文】未讨论 NCHW/NHWC 等空间布局 |
| 循环结构 | 不适用 | 论文未描述 kernel 的循环或分块 |
| 内存层次 | D2H/PCIe 作为第三级瓶颈：NPU 计算、设备内存之外的链路（§7） | 【原文】过渡带两阈值之间为 $N$ 核共享一条链路 |
| 数据搬运 | 输出张量大小决定区间：ResNet-50 4 KB、YOLO26n 2.82 MB、YOLOv5s 5.48 MB（表 4） | 【原文】DETR 在 DX-M1 上每帧回传 23.99 MB 的 FP32 注意力状态（§8.2） |
| 数据复用 | 不适用 | 论文未分析复用 |
| 调度 | 多核任务分配随输出增大从 33/33/33 变为 98/2/0（§7）；DEEPX 编译器自动切分 DETR 图，Transformer 留在主机 FP32（§7、§8.2） | 【原文】Jetson 上 DLA 的 GPU 回退使 DETR 有 326 个 DLA 层、404 个 GPU 回退层与 16 个 ForeignNodes（§8.3） |
| 并行 | 3 核扩展：计算受限平台 2.97–2.99×，D2H 受限 1.00×（§7） | 【原文】核数 $N$ 决定过渡带宽度 |
| 编译实现 | TensorRT 引擎由同一 ONNX 构建；Qualcomm AI Hub 与 DEEPX dx_com 2.4.0 的原生量化路径；DEEPX 的 EMA 校准器与固定 $800\times1066$ 校准输入（表 7） | 【原文】ORT 的 QDQ 量化器不触碰 Softmax 与 LayerNorm（§8.1） |
| 正确性 | 逐输入 top-1 一致性作为确定性指标；FP32 对照；30 次重复逐位一致（§5） | 【原文】另有多个静默失败案例（§9） |

## 9. 性能模型与收益来源

本节适用（部分）：论文的对象是推理性能的跨平台差异，可以用 $T_{\text{compute}}$ 与 $T_{\text{memory}}$ 的关系来读 §7，但论文没有给出 FLOPs 或片内带宽的数据。

**C4 的区间模型。** 按指南的写法，$T_{\text{compute}}=F/P_{\text{effective}}$，$T_{\text{memory}}=Q/BW_{\text{effective}}$。在 DX-M1 上，计算与 D2H 搬运近似串行，因此 $T\approx T_{\text{compute}}+T_{\text{memory}}$ 是上界、$\max(\cdot)$ 是下界；论文表 4 用"$\gg$"标出主导项（ResNet-50：计算 2.77 ms $\gg$ D2H 0.11 ms；YOLO26n：D2H 21.81 ms $\gg$ 计算 9.0 ms），说明在两端可以用最大值近似。表 5 的扫描表明过渡带位于两者相当的区域，此处必须用和而不是最大值。有效带宽按拟合斜率换算约 0.407 GB/s（§6.4），这是 PCIe Gen2 ×1 链路在该主机上的实测值，不是 NPU 的片内带宽。

**多核收益。** 计算受限区间的吞吐扩展接近核数（2.97–2.99×），D2H 受限区间为 1.00×；收益的因果链是"输出变大 → 链路饱和 → 其余核等待 → 有效并行度降到 1"。这与算力无关：YOLOv5s 的计算只有 2.59 ms（三者中最小），却比 ResNet-50 慢 26.3×（41.01 fps 对 1078.93 fps）。

**INT8 在 CPU 上的收益来源（定性）。** 【原文，§4】有点积指令的核用一条指令完成多个 INT8 乘加，内积更快，INT8 更小的数据量也减少了搬运；没有点积指令的核需要加宽与再量化，开销超过收益。论文没有给出分解数据，无法进一步量化。

**第三个区间。** 【原文，§7】DETR 在 DX-M1 上端到端 1036.34 ms（harness 墙钟），分解为主机 CPU Transformer FP32 910.6 ms（占四阶段之和 1015.96 ms 的 87.9%）、D2H 57.28 ms、NPU INT8 41.11 ms（4.0%）、H2D 6.97 ms；runtime 自身的端到端 p50 为 1017.53 ms，与四阶段之和一致，差值约 20 ms 为 harness 开销。这是主机计算受限区间。同一 NPU 在计算受限区间（YOLO26n）相对主机 A76 CPU 有 91.51 fps 对 8.01 fps（11.42×）的吞吐和 29.29× 的主机侧能效优势，但这些优势在输出进入 D2H 受限区间的模型上消失。

**区分实测与估算。** 表 2–表 7 的数字为论文实测；§6.4 的截距 0.1 ms、无截距阈值 375 KB/1.10 MB 与 2 MB 点的超线性判断是本文的估算。

<div class="f20-figD">
<style>
.f20-figD{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f20-figD .f20-title{font-weight:bold;font-size:15px;margin-bottom:4px;}
.f20-figD .f20-legend{font-size:12px;margin-bottom:6px;}
.f20-figD .f20-chip{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #bbb;}
.f20-figD .f20-legend .f20-chip:first-child{margin-left:0;}
.f20-figD .f20-note{font-size:13px;margin-top:6px;}
</style>
<div class="f20-title">图 D（§9）：同一 INT8 模型换硬件后的两条"不可移植轴"——CPU 上的加速比符号，以及目标对之间的逐输入一致性</div>
<div class="f20-legend"><span class="f20-chip" style="background:#a5d6a7;border-color:#2e7d32;"></span>INT8 更快 / 共享同一整数 kernel　<span class="f20-chip" style="background:#ef9a9a;border-color:#c62828;"></span>INT8 更慢　<span class="f20-chip" style="background:#b0bec5;border-color:#546e7a;"></span>不同整数 kernel　<span class="f20-chip" style="background:#90caf9;border-color:#1565c0;"></span>FP32 对照　<span class="f20-chip" style="background:#ffe0b2;border-color:#ef6c00;"></span>尺度未固定（部署观察）　<span style="color:#555;">数字取自表 2 与表 3</span></div>
<svg viewBox="0 0 680 372" style="width:100%;max-width:680px;" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial,'PingFang SC','Microsoft YaHei',sans-serif" font-size="11" fill="#222">
<text x="10" y="16" font-size="13" font-weight="bold">① INT8 相对 FP32 的延迟比（INT8 时间 ÷ FP32 时间；ResNet-50 QDQ，ORT CPU EP，batch 1）</text>
<text x="10" y="40">Cortex-A78AE · ORT 1.23.2 · 有点积指令</text>
<text x="10" y="53" font-size="10" fill="#555">FP32 38.47 ms → INT8 18.22 ms</text>
<rect x="260" y="26" width="81" height="22" fill="#a5d6a7" stroke="#2e7d32"/>
<text x="347" y="41">2.11× 快</text>
<text x="10" y="68">Cortex-A76 · ORT 1.28.0 · 有点积指令</text>
<text x="10" y="81" font-size="10" fill="#555">FP32 144.95 ms → INT8 79.08 ms</text>
<rect x="260" y="54" width="93" height="22" fill="#a5d6a7" stroke="#2e7d32"/>
<text x="359" y="69">1.83× 快</text>
<text x="10" y="96">Core i9 · ORT 1.23.2 · 无点积指令</text>
<text x="10" y="109" font-size="10" fill="#555">FP32 9.28 ms → INT8 16.34 ms</text>
<rect x="260" y="82" width="299" height="22" fill="#ef9a9a" stroke="#c62828"/>
<text x="565" y="97">1.76×（慢）</text>
<text x="10" y="124">Cortex-A53 · ORT 1.17.1 · 无点积指令</text>
<text x="10" y="137" font-size="10" fill="#555">FP32 680.20 ms → INT8 1123.02 ms</text>
<rect x="260" y="110" width="330" height="22" fill="#ef9a9a" stroke="#c62828"/>
<text x="596" y="125">1.65× 慢</text>
<line x1="430" y1="22" x2="430" y2="140" stroke="#616161" stroke-dasharray="4,3"/>
<text x="430" y="150" font-size="10" fill="#555" text-anchor="middle">1.0×（持平）</text>
<line x1="260" y1="142" x2="600" y2="142" stroke="#9e9e9e"/>
<text x="260" y="154" font-size="10" fill="#555" text-anchor="middle">0</text>
<text x="345" y="154" font-size="10" fill="#555" text-anchor="middle">0.5</text>
<text x="515" y="154" font-size="10" fill="#555" text-anchor="middle">1.5</text>
<text x="600" y="154" font-size="10" fill="#555" text-anchor="middle">2.0</text>
<text x="10" y="178" font-size="13" font-weight="bold">② 目标对之间 top-1 预测相同的输入数（满分 1000；横轴从 900 起）</text>
<rect x="457" y="184" width="24" height="160" fill="#ffe082" opacity="0.6"/>
<text x="469" y="182" font-size="10" fill="#555" text-anchor="middle">958–965</text>
<text x="10" y="194">FP32 对照（所有测量过的目标对）</text>
<rect x="260" y="182" width="340" height="16" fill="#90caf9" stroke="#1565c0"/>
<text x="606" y="194">1000/1000</text>
<text x="10" y="218">A78AE ↔ A76（共享 MLAS SDOT kernel）</text>
<rect x="260" y="206" width="340" height="16" fill="#a5d6a7" stroke="#2e7d32"/>
<text x="606" y="218">1000/1000</text>
<text x="10" y="242">A53 ↔ A76</text>
<rect x="260" y="230" width="221" height="16" fill="#b0bec5" stroke="#546e7a"/>
<text x="487" y="242">965/1000</text>
<text x="10" y="266">A53 ↔ i9</text>
<rect x="260" y="254" width="207" height="16" fill="#b0bec5" stroke="#546e7a"/>
<text x="473" y="266">961/1000</text>
<text x="10" y="290">iGPU（TensorRT）↔ A78AE</text>
<rect x="260" y="278" width="207" height="16" fill="#b0bec5" stroke="#546e7a"/>
<text x="473" y="290">961/1000</text>
<text x="10" y="314">A76 ↔ i9</text>
<rect x="260" y="302" width="197" height="16" fill="#b0bec5" stroke="#546e7a"/>
<text x="463" y="314">958/1000</text>
<text x="10" y="338">DX-M1 ↔ A76（尺度未固定，部署观察）</text>
<rect x="260" y="326" width="133" height="16" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="399" y="338">939/1000</text>
<line x1="260" y1="346" x2="600" y2="346" stroke="#9e9e9e"/>
<text x="260" y="360" font-size="10" fill="#555" text-anchor="middle">900</text>
<text x="345" y="360" font-size="10" fill="#555" text-anchor="middle">925</text>
<text x="430" y="360" font-size="10" fill="#555" text-anchor="middle">950</text>
<text x="515" y="360" font-size="10" fill="#555" text-anchor="middle">975</text>
<text x="600" y="360" font-size="10" fill="#555" text-anchor="middle">1000</text>
</svg>
<div class="f20-note">看这张图要抓住的一点：上图里同一个模型、同一个 runtime，换一块 CPU 加速比的符号就反过来（A78AE 与 i9 同为 ORT 1.23.2 却一快一慢），符号由点积指令决定而非 ISA 家族；下图里一致性是二值的——只有共享同一整数 kernel 的一对是 1000/1000，其余各对都落在 958–965 的黄色带内，而 FP32 对照在所有目标对上都是 1000/1000。INT8 加速比只在 4 个 CPU 目标上测量（表 2）。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| C1 加速比符号（表 2、图 1） | ResNet-50 INT8 QDQ，ORT CPU EP（MLAS），batch 1；A76/A78AE/A53/i9 | 同一模型 FP32 | A76 144.95 → 79.08 ms（1.83× 快）；A78AE 38.47 → 18.22 ms（2.11× 快）；i9 9.28 → 16.34 ms（1.76× 慢）；A53 680.20 → 1123.02 ms（1.65× 慢） | 符号由点积 ISA 决定，与 ISA 家族无关 | 单样机、单次运行；ORT 版本不一（但 A78AE 与 i9 同版本仍符号相反） |
| C2 一致性（表 3、图 2） | 同一 ONNX；5 对固定尺度 + 1 对厂商 NPU | FP32 1000/1000 | 共享 MLAS SDOT：1000/1000；不同 kernel 的 4 对：958–965/1000；DX-M1 ↔ A76：939/1000（尺度未固定） | 一致性对整数 kernel 是二值的，与边界类型无关 | 分类 top-1 粒度，logit 级差异被掩盖；仅一对 CPU ↔ 加速器 |
| 2 的幂探针（§5） | x86 ↔ A76，resnet50_int8_qdq.onnx，30 次重复 | 未修改基线 958/1000 | ceil 869、nearest 919；$|\Delta\mathrm{logit}|$ ×2.35–4.34；近平局 41 → 36/45 | 该缓解在物理设备边界上不成立 | 一个模型、两种舍入、一条边界；无 kernel 内省 |
| C3 厂商 NPU（§6） | Qualcomm HTP（QCS8550、SA8775P）；DEEPX DX-M1 | x86 CPU 0.753；HTP FP16 0.745 | Qualcomm：编译/profile/运行无错，top-1 0.005；原生路径 0.735、748 µs 对 1052 µs。DEEPX：GraphStructureError 106 isolated nodes；原生路径 0.7660 | 外部 QDQ 不可部署；原生量化必需且更快 | 只覆盖两家厂商；DEEPX 原生路径的校准配置与 ORT 不同 |
| C4 瓶颈区间（表 4、表 5、图 3） | DX-M1，3 核；三个真实模型 + 12 点合成扫描 | — | ResNet-50 2.19×；YOLO26n 1.00×；YOLOv5s 1.02× 且比 ResNet-50 慢 26.3×；扫描平台 2.97–2.99× 至 1.00×；过渡带 326,377 B – 1,095,949 B（宽 3.36×） | 区间由输出大小决定，带宽约等于核数 | 阈值为线性拟合外推，依赖 Gen2 ×1 链路；合成模型随机权重，仅用于延迟 |
| DETR INT8（表 6、表 7） | RTX 3080 CUDA EP，ORT quantize_static；Jetson 复核；DEEPX dx_com 2.4.0 | FP32 mAP 0.4207 / 0.4377 | ORT 全 INT8 0.2402（−42.9%）；仅主干 0.2653；仅 Transformer 0.2391；排除注意力 matmul 仅 +0.0036；DEEPX 0.4377 → 0.4385（+0.2%） | 损伤分布于全网，与激活处理方式有关；校准器不可移植 | 评估子集不同（5,000 对 500），只能比较列内相对值 |
| DLA（§8.3） | Jetson AGX Orin 2× NVDLA v2 | iGPU FP16 | DLA 仅 INT8（FP16 慢 13.87×）；CNN 能效 51.29 inf/s/W（约 1.55× iGPU）；DETR 398.64 ms 对 iGPU FP16 13.28 ms（30× 慢） | 加速器的"首选精度"是模型相关的非可移植属性 | 单一配置（--useDLACore=0 --allowGPUFallback） |
| 方法学陷阱（§9） | ImageNet 子集与全量；21 层 SQNR | 全量 50k val | 1000 张子集平均高估 9.77 个百分点（+8.41 至 +10.39），翻转 3 个量化增量的符号与 13 个显著性判定中的 5 个；预处理差异 −1.07 pp 约为量化代价 −0.12 pp 的 9 倍；SQNR 与 top-1 增量的 Spearman ρ = −0.030 | 单数字量化结果必须附带评估协议 | 8 个模型配置的平均 |

**三条不可移植轴的汇总（论文核心证据）**：

| 轴 | 现象 | 关键数据【原文】 | 对照 | 结论 | 限制 |
|---|---|---|---|---|---|
| 1. 加速比符号（C1） | 同一模型同一 runtime，INT8 在不同 CPU 上或快或慢 | 2.11× 快（A78AE）对 1.65–1.76× 慢（A53、i9）（表 2） | 同设备 FP32 | 由点积 ISA 决定 | 单样机 |
| 2. 输出一致性（C2） | 尺度相同，预测仍不同 | 共享 kernel 1000/1000；否则 958–965/1000；FP32 1000/1000（表 3） | FP32 逐位一致；版本交叉对照 | 由整数 kernel 决定，与边界类型无关 | top-1 粒度；一对加速器对照 |
| 3. 可部署性（C3） | 外部 QDQ 被忽略或拒编 | Hexagon 0.75 → 0.005 且无报错；DX-M1 拒编（§6） | 原生路径 0.735 / 0.7660 | 厂商拥有量化 | 两家厂商 |

**公平性分析。** 【推导】(1) 受控原则执行得严格：固定产物、固定尺度，并用 FP32 对照排除 harness 因素，用同版本对照排除 ORT 版本因素，这是本文最可靠的部分。(2) 样本量：每类硬件一台、延迟多为单次，作者只主张相对比较，头条结论（1.6–2.1× 的符号翻转、大于 20× 的区间差异）远超运行间噪声，较小的差异只能看方向。(3) 一致性度量用 top-1，会低估 logit 级别的分歧；作者在 2 的幂探针中补充了 $|\Delta\mathrm{logit}|$，但主表没有。(4) 精度比较多处使用子集，而作者自己量化了子集高估（+9.77 pp），所以 DETR 的绝对 mAP 只能列内比较。(5) 厂商 NPU 的对照不完全对称：DEEPX 原生路径使用 EMA 校准与固定 $800\times1066$ 校准输入，ORT 使用 MinMax 与动态形状，表 7 的 37.1 个百分点差异被归因于校准器，但两种差异（校准算法与校准形状）同时变化，无法完全分离。(6) 功耗测量边界不统一（部分使用主机侧功耗边界）。(7) 2 的幂负结果的机制归因依赖输出测量而非 kernel 源码，作者已明确声明。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：三条轴分别对应"性能、数值、部署"，每条都有一个对照把替代解释排除：C1 用同版本对照，C2 用 FP32 对照，C3 用原生路径对照。证据链的薄弱处在于样本量（每类一台）与厂商覆盖面。</div>

## 11. 局限性与反例

【原文与推导混合】**样机与重复次数。** 每类硬件一台，延迟多为单次，所有绝对数值不可跨节比较（§10）。**版本混杂。** 四个 CPU 跑了三个 ORT 版本，虽然有两项对照限制其影响，但残余的版本效应仍可能影响绝对延迟。**度粒度。** top-1 一致性只捕捉预测翻转，不反映 logit 的数值差；两个目标可能在 top-1 上一致而 logit 相差很大。**厂商覆盖。** 只覆盖 Qualcomm 与 DEEPX，TI、Renesas 等车规 NPU 未测（§10）。**链路特定。** 过渡带阈值是 Gen2 ×1 链路上的线性拟合外推，更宽的链路会移动阈值（§10）。**缓解的适用范围。** 2 的幂尺度的负结果只在一个边界上测得，不能推广到其它边界或实现了精确移位的 kernel 对（§10）。

**值得验证的反例一：实现了精确 2 的幂移位的 kernel 对。** 【假设】如果我们的 NPU 编译器与 CPU 参考实现都把 $M=2^k$ 实现为同一种精确移位，那么 2 的幂尺度应该能恢复逐位一致，这与论文的负结果并不矛盾。验证方法：在一个卷积算子上固定尺度为 2 的幂，分别在"浮点乘子 + 半偶舍入"与"定点乘子"两种参考实现和设备 kernel 上运行，统计逐元素一致率；若一致率随 2 的幂尺度上升，说明论文的负结果源于 MLAS 的实现而非 2 的幂尺度本身。

**值得验证的反例二：QDQ 融合位置对输出的影响。** 【假设】在图优化中把 Q/DQ 节点融合进卷积尾声（requantize 位置改变）可能改变舍入次数：分开的 DQ→Q 节点可能先反量化到 FP32 再量化（两次舍入），融合后只舍入一次。验证方法：同一 INT8 模型在"融合 QDQ"与"保留 QDQ 节点"两种编译选项下运行，比较逐元素输出与 golden，记录差异数量与分布。

**值得验证的反例三：输出超线性增长。** 【推演】表 5 中 2 MB 点的 D2H 时间（8.892 ms）比线性拟合（约 5.0 ms）高 1.8×，说明远超过渡带后链路模型不再是线性的。验证方法：把扫描扩展到 4、8、16 MB，拟合分段直线，检查是否存在缓冲区切换或分块传输导致的拐点。

## 12. 面向端侧 AI 编译器的工程迁移

**是否适合迁移。** 【推演】读者的场景是小算力 NPU 上的 CNN/AIISP/ViT 编译器：整网融合、图优化、行级 Tile、DDR 与片内 Buffer、跨算子调度、计算与搬运流水线。本文没有算法可以直接搬入编译器，但它直接影响编译器的三个设计决策：量化尺度由谁产生、再量化放在哪里、以及用什么指标验收精度。此外 C4 对"计算与搬运"的权衡给出了一个部署级的例子：输出搬运可以把一个计算受限的模型变成搬运受限，这与我们在 Tile 设计中权衡 DDR 流量的思路同源。

| 论文机制 / 发现 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 固定产物与尺度、只换后端（§3.3） | NPU 与 CPU 参考实现输出不一致时，难以判断是量化器还是 kernel 的问题 | 用同一份带尺度的模型分别跑 CPU golden 与 NPU，把量化器从变量中移除 | NPU 编译器可能拒绝外部 QDQ（C3），此时先确认编译器是否读取了外部尺度 | 在编译器中保留"读取外部 QDQ 尺度"的调试选项，并记录实际生效的尺度 | CPU 与 NPU 的逐元素/逐输入一致率 |
| 再量化尾声的实现自由度（§5、§6.3） | 卷积/矩阵乘 epilogue 的定点乘子与舍入方式与参考实现不同 | 把 $M$ 的定点近似与舍入模式作为编译器显式参数，而不是 kernel 私有细节 | NPU 的 MAC 累加位宽与移位器实现各不相同 | 在 tiling/kernel 中统一乘子取整规则，并与 golden 生成器共享同一套定义 | 逐元素最大绝对误差、与 golden 的一致率 |
| 厂商拥有量化（C3，§6） | 外部校准的尺度部署到 NPU 后精度崩塌或编译失败 | 把厂商原生校准作为必需路径，外部 QDQ 仅作交叉检查 | 校准器（MinMax 对 EMA）、校准输入形状、逐通道/逐张量粒度因编译器而异 | 记录校准配置；用固定形状、同分布的校准集 | 原生路径与外部路径的精度差；编译是否显式拒绝 |
| 校准器不可移植（§8.3） | 同一量化配方在不同工具链下精度相差数十个点 | "主干量化后没问题"不是可迁移的结论，必须按工具链重新验证 | — | 为每个工具链版本保存校准产物与评估结果 | 相对 FP32 的精度变化 |
| Transformer 激活脆弱（§8.1） | ViT 整网 INT8 精度崩塌，且损伤分布全网 | 优先调整激活粒度/校准方式，而不是排除个别算子 | 后处理 softmax/GELU 的激活分布在 AIISP/ViT 中同样存在 | 为 ViT 的 post-softmax 与 GELU 激活设计校准策略 | mAP/精度相对 FP32 的变化 |
| 输出大小决定区间（C4，§7） | 模型输出大（检测头、BEV 特征）时多核扩展失效 | 按输出搬运量而非 TOPS 评估加速器与切分方案 | 本文是 PCIe 挂接的 M.2 NPU；片内 NPU 的瓶颈在 DDR 与片间 Buffer 而非 PCIe | 把 $Q^\ast_N=T_c\cdot\mathrm{BW}/N$ 中的链路带宽换成 DDR 有效带宽，重新测量过渡带 | 多核扩展比；输出大小扫描下的延迟曲线 |
| 逐输入一致性作为验收指标（§5） | 精度报告掩盖逐输入翻转 | 在精度之外报告跨目标一致率与 logit 级差异 | — | 建立固定输入包与 CPU golden | 一致率、$|\Delta\mathrm{logit}|$ 分布 |
| 加速比符号依赖 ISA（C1） | 回退到 CPU 的子图在无点积指令的核上变慢 | 为回退子图保留 FP16/FP32 路径，按核选精度 | — | 在编译器中按目标核特性选择回退精度 | 回退子图的实测延迟比 |

**关于融合与调度专项分析。** 本节不适用（融合与调度策略部分）：本文没有融合断点、Tile 高度、Buffer 分配或流水线策略。唯一与融合直接相关的是 QDQ 节点的处理方式（§11 反例二），它决定再量化的位置与舍入次数。

**【推演】"厂商 NPU 拥有量化"对编译器精度对齐的含义。** 固定参数：MAC 累加位宽、定点乘子位宽、舍入模式、校准算法；决策变量：尺度来源（外部 QDQ 或原生校准）、再量化位置（卷积尾声内或独立节点）、校准粒度（逐张量或逐通道）；约束：外部 QDQ 可能被忽略或拒绝、INT32 累加不溢出；目标：最小化与参考实现的逐元素差异，同时保持端到端精度。状态必须包含每个张量实际生效的尺度与舍入模式，否则无法判断差异来自量化器还是 kernel。小规模情形（单个卷积）可以穷举"尺度来源 × 再量化位置"四种组合并与 golden 比对，得到 oracle；整网则在逐层一致率的基础上定位到首个差异层。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：同一个 INT8 模型（外部 QDQ）分别在 CPU 参考实现与 NPU 上运行，固定 1000 张输入 | FP32 同一输入包 | 逐输入 top-1 一致率、延迟、编译是否显式接受外部尺度 | 结果可重复；记录实际生效的尺度 |
| E1 | 最小算子：单个卷积，固定尺度，比较 NPU 与 CPU golden 的逐元素输出 | 两种 golden 实现（浮点乘子 + 半偶舍入；定点乘子） | 最大绝对误差、一致率、半格输入的比例 | 差异只出现在 $M\cdot\mathrm{acc}$ 接近半格的元素 |
| E2 | 子图：QDQ 融合进卷积尾声与保留独立节点两种编译选项 | 两种选项互为对照 | 逐元素差异分布、延迟 | 能解释差异来自舍入次数还是乘子近似 |
| E3 | 整网：CNN 与 ViT 各一个，原生校准与外部 QDQ 两条路径 | FP32 整网 | 精度、逐输入一致率、$|\Delta\mathrm{logit}|$、多核扩展比 | 一致率与精度达到业务阈值；差异可归因 |

**E1 的具体设计。** 输入：一个 $1\times1$ 卷积或矩阵乘，形状 $[1,256,56,56]\times[256,256]$（示例），INT8 对称量化，尺度固定。硬件：开发主机 + 目标 NPU。变量：golden 实现的乘子取整方向。采样：构造使 $M\cdot\mathrm{acc}$ 落在半格附近的输入。预期现象：两种 golden 在少数元素上相差 1 个量化步长，NPU 输出与其一相同。失败判据：NPU 与两种 golden 都不一致且差异不能由舍入解释，此时排查累加位宽或尺度读取。下一步：在 E2 中改变再量化位置。

**一天内可验证与长期投入。** 一天内：在 CPU 上复现 §6.3 的手算例子，并用两种 golden 实现验证差异只出现在半格附近；用现有模型对比 CPU 与 NPU 的逐输入一致率。长期：把外部 QDQ 尺度读取、乘子取整规则、校准配置纳入编译器的可记录参数；为 ViT 建立激活校准策略；为检测头等大输出模型建立输出扫描曲线。

## 14. 论文总结与知识卡片

**一句话思想**：固定模型与尺度、只换硬件，就能看出 INT8 的速度、数值和可部署性都不是模型的内在属性，而是目标整数 kernel 与厂商工具链的属性。

**核心问题**：INT8 量化推理能否"一次量化、到处部署"，并在每个目标上更快、精度可控。

**关键公式**：$r=s(q-z)$；$r_{\mathrm{out}}=s_a s_w\,\mathrm{acc}$；$q_{\mathrm{out}}=\mathrm{round}(M\cdot\mathrm{acc}+z_{\mathrm{out}})$，$M=s_a s_w/s_{\mathrm{out}}$；$Q^\ast_N=T_c\cdot\mathrm{BW}/N$，$Q^\ast_1=T_c\cdot\mathrm{BW}$。

**核心方法**：同产物、同尺度的受控比较；FP32 逐位一致对照；按整数 kernel 分组的一致性矩阵；固定算力、只扫输出的合成扫描。

**收益机制**：本文不提供加速，其价值在于避免三类损失——负优化（无点积指令的核）、静默的错误部署（厂商 NPU 忽略尺度）、按 TOPS 误配加速器。

**局限性**：单样机、单次运行、子集评估、版本混杂、两家厂商、链路特定的阈值。

**工程迁移价值与下一步实验**：把再量化的乘子与舍入规则显式化，用逐输入一致率作为验收指标，先做 E0/E1。

**可迁移的设计原则**：
1. **对照先行**：任何跨平台比较都要有一个已知的逐位一致对照（本文用 FP32），否则无法把差异归因到目标。
2. **固定你能固定的**：产物、尺度、输入包、线程数；固定不了的（厂商 NPU 的尺度）就降级为部署观察，不与受控结果混谈。
3. **精度不是一致性**：验收要同时看聚合精度和逐输入/逐元素差异。
4. **按搬运量而非算力配置加速器**：当输出必须跨越共享链路时，多核扩展的上限由输出大小与核数决定。

## 15. 学习效果测试

1. （概念选择）论文发现 INT8 在 Cortex-A53 上比 FP32 慢，主要原因是：A. 内存带宽不足；B. 该核没有点积指令，加宽与再量化开销未被摊销；C. ONNX Runtime 版本太旧；D. 模型太大。
2. （概念选择）C2 把一致性描述为"不变量而非梯度"，含义是：A. 一致性随硬件距离线性下降；B. 只有共享同一整数 kernel 的目标才完全一致；C. 所有目标都一致；D. FP32 也不一致。
3. （概念选择）Qualcomm HTP 与 DEEPX 对外部 QDQ 的行为分别属于：A. 都拒编；B. 都静默忽略；C. 静默忽略与拒编；D. 拒编与静默忽略。
4. （公式推导）设 $s_a=0.02$、$s_w=0.01$、$s_{\mathrm{out}}=0.004$，求 $M$；若 $\mathrm{acc}=-160$，写出精确的 $M\cdot\mathrm{acc}$，并分别给出按半偶舍入与按向下取整得到的 $q_{\mathrm{out}}$（零点为 0）。
5. （公式推导）某 NPU 单核推理 4.0 ms，链路带宽 0.8 GB/s，4 个核共享一条链路。按无截距模型求多核扩展开始失效的输出大小 $Q^\ast_N$ 与单次推理变为 D2H 受限的 $Q^\ast_1$，并说明两者之比。
6. （算法手推）对 $\mathrm{acc}=[70,60,-90,-220]$、$M=1/40$，按 §6.3 实现 B 的公式 $q=\lfloor(\mathrm{acc}\cdot M_0+2^{30})/2^{31}\rfloor$（$M_0=53{,}687{,}091$）逐个计算 $q_{\mathrm{out}}$，并与实现 A 比较。
7. （算法手推）给定四个目标 A、B、C、D，其中 A、B 共享同一整数 kernel，C、D 各自不同。按论文的不变量，写出六对一致性中哪一对应为 1000/1000，其余应在什么区间，并说明 FP32 对照的预期值。
8. （工程设计）为你的 NPU 编译器设计一个"外部 QDQ 尺度是否生效"的检查步骤，说明需要记录哪些量、如何与 CPU golden 比对。
9. （工程设计）某 ViT 检测模型整网 INT8 后精度下降 40%，请按论文 §8 的证据说明为什么"排除注意力 matmul"收效甚微，并给出两个更值得尝试的方向。
10. （反例分析）论文报告 2 的幂尺度在 x86 ↔ A76 边界上降低了一致性。请给出一个该缓解可能有效的条件，并设计实验验证。

## 16. 后续阅读建议

**前置阅读**：Jacob 等，Quantization and training of neural networks for efficient integer-arithmetic-only inference（CVPR 2018，arXiv:1712.05877），本文的量化公式来源；Krishnamoorthi 白皮书（arXiv:1806.08342）与 Nagel 等白皮书（arXiv:2106.08295）；Wu 等，Integer quantization for deep learning inference: Principles and empirical evaluation（arXiv:2004.09602），对称 INT8 与粒度设计轴。以上编号均取自本文参考文献。

**直接相关论文**：Chen，The integer alibi: Localizing cross-kernel divergence in int8-quantized LLM inference（arXiv:2608.13756）及其 companion（arXiv:2609.00363），本文 C2 机制的并发工作；Li 等，MQBench（arXiv:2111.03759）；Dhahri 与 Urban，Quant-Trim in practice（arXiv:2511.15300）；Masoudian 等，What we observe as LLM behavior can be a side-effect of inference backend（arXiv:2608.04714）；Park 等，Deep learning inference in Facebook data centers（arXiv:1811.09886），数据中心 INT8 对点积指令的依赖。

**后续改进方向**：Transformer 量化的 SmoothQuant（arXiv:2211.10438）、AWQ（arXiv:2306.00978）、GPTQ（arXiv:2210.17323）、面向 ViT 的 PTQ4ViT（arXiv:2111.12293）；数据搬运与能效的 Eyeriss 系列与 Sze 等综述（arXiv:1703.09039）；Roofline 模型（Williams 等，2009，本文引用 [38]，未给出链接）；NVDLA 与 FireSim 集成（arXiv:1903.06495）。

**推荐顺序与理由**：先读 Jacob 等建立 $r=s(q-z)$ 与整数累加的直觉；再读本文 §3–§6；然后读 Chen 的并发工作理解尾声分歧的机制与 2 的幂尺度在单 GPU 上为何有效；最后按需要读 MQBench/Quant-Trim 了解硬件感知量化如何缩小可部署精度差距。阅读时重点关注每篇论文是否固定了尺度，以及用什么作为一致性对照。

## 17. 参考资料

- 原文：[Is INT8 Portable? A Cross-Platform Measurement Study of Quantized Inference on Embedded and Automotive Accelerators](https://arxiv.org/abs/2609.16085)，arXiv:2609.16085v1，2026-09-14。
- 代码与报告：[yyshin-katech/embedded-ai-quantization-guide（paper1-v1 分支）](https://github.com/yyshin-katech/embedded-ai-quantization-guide/tree/paper1-v1)。
- 论文引用的工具与硬件资料：[microsoft/onnxruntime（MLAS）](https://github.com/microsoft/onnxruntime)；[google/gemmlowp](https://github.com/google/gemmlowp)；[google/XNNPACK](https://github.com/google/XNNPACK)；[Qualcomm AI Hub](https://app.aihub.qualcomm.com)；[Apple coremltools](https://apple.github.io/coremltools)；[NVDLA](http://nvdla.org)（链接均来自论文参考文献）。

<!-- 事实核对记录
- 覆盖范围：arXiv HTML v1（2609.16085v1，cs.AR，2026-09-14），正文 §1–§11、参考文献、附录 A；未读取代码仓库。
- 已核对：表 1（8 个目标、7 类硬件）、表 2（四个 CPU 的延迟与比值）、表 3（6 对一致性）、§5 的 2 的幂探针数值、§6（Qualcomm 0.75→0.005、0.753、0.745、0.735、748/1052 µs；DEEPX 106 isolated nodes、0.7660）、表 4、表 5、§7 的扫描与过渡带数字、DETR 分解、§8.1–§8.3（表 6、表 7、DLA）、§9 陷阱、§10 效度威胁、附录 A 报告名。
- 论文未给出：kernel 源码级机制、D2H 拟合的截距、每次测量的重复次数（除 2 的幂探针 30 次）、INT8 理论加速比。
- 本文自造并已标注【推演】/【假设】：§6.3 的 2×2 GEMM 手算（含定点乘子实现 B）、§6.4 的截距与无截距阈值、2 MB 点超线性判断、§11 的三个反例、§12 的迁移表与建模思路、§13 的形状示例。
- 注意：论文引用编号 [38] Roofline 未给出链接；§16 中 PTQ4ViT 的 arXiv 编号 2111.12293 取自论文参考文献 [32]。
-->
