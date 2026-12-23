---
title: AI Infra 论文精读（13）：Forge-UGC——面向 NPU 的四阶段图编译器与缓冲区分配
date: 2026-12-23 15:00:00
categories: [论文精读, 端侧编译器与融合策略]
tags: [论文精读, ai-infra-papers, AI-Infra, Compiler, 算子融合, NPU, 端侧, LLM, 性能优化]
math: true
mermaid: true
---

> 论文：FORGE-UGC: FX Optimization & Register-Graph Engine — Universal Graph Compiler（Satyam Kumar、Saurabh Jha，arXiv 2026-04）· [arXiv:2604.16498](https://arxiv.org/abs/2604.16498) · 代码：论文未给出公开仓库链接 · 本文约 16000 汉字，阅读约 60 分钟。覆盖范围：arXiv 全文 v1（含附录 A 与参考文献）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。
> 特别说明：本文依据 arXiv HTML 版转换的纯文本阅读，所有行内与独立公式（式 1–27）在转换中丢失，仅剩编号。文中凡涉及公式具体形式之处，均根据论文文字描述与表格数值反推重建，并明确标注；数值全部取自论文表格，未编造。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | FORGE-UGC: FX Optimization & Register-Graph Engine — Universal Graph Compiler |
| 作者与机构 | Satyam Kumar、Saurabh Jha。两人单位上标均为 1，但 HTML 纯文本未保留机构名称，论文正文也未明确写出所属机构 |
| 发表时间、会议或期刊 | arXiv:2604.16498v1 [cs.AR]，2026-04-14。使用 ICML 模板排版，但论文未声明任何会议或期刊 |
| 原文与官方代码链接 | [arXiv:2604.16498](https://arxiv.org/abs/2604.16498)。论文未给出 FORGE-UGC 的代码仓库；其依赖的后端 Intel NPU Acceleration Library 为 [intel/intel-npu-acceleration-library](https://github.com/intel/intel-npu-acceleration-library) |
| 研究领域 | AI 编译器、端侧 NPU 推理部署、图优化与算子融合、寄存器/缓冲区分配、指令调度 |
| 研究对象及硬件平台 | 六个 Transformer 语言模型（GPT-2 125M、Granite-350M、Qwen2-0.5B、Llama-3.2-1B、LFM2-2.6B、Llama-3.1-8B）编译到 Intel AI Boost NPU（11 TOPS INT8，Core Ultra 9 285HX 平台），运行时通过 NNFactory 分发 |
| 阅读难度与前置知识 | 中等。需要：PyTorch FX 与 `torch.export` 的基本概念；编译器经典优化（死代码消除、公共子表达式消除、常量折叠）；线性扫描寄存器分配（Poletto & Sarkar 1999）；NPU "编译一次、整体分发"的执行模型 |
| 复现条件 | 一台含 AI Boost NPU 的 Intel Core Ultra Windows 机器（论文用 Core Ultra 9 285HX、NPU 驱动 32.0.100.4514、Windows 11 24H2）、intel-npu-acceleration-library、OpenVINO 2024.4、ONNX Runtime 1.19。论文未公开代码，复现需按 Listing 1–9 自行实现全部管线 |

**一句话总结**【原文】：FORGE-UGC 把 PyTorch FX 图当作唯一前端，用六个可独立度量、可组合的小 pass 做图优化，Lowering 到带虚拟寄存器的类型化 IR（NPUIR），再在 IR 上做 liveness 分析、线性扫描缓冲区分配与设备亲和的指令调度，最终生成一条无需图遍历、无运行时分配的扁平指令流交给 NNFactory 分发到 NPU。

**五句话概括**【原文】：（1）原来的问题是 OpenVINO 与 ONNX Runtime 依赖有损的中间导出（TorchScript/ONNX）、编译管线是黑盒、8B 模型编译需要 58–62 秒、没有面向 NPU 的缓冲区管理（§1.3 五个局限）。（2）作者发现 `torch.export` 能在 ATen 算子级捕获含 RoPE、GQA、SwiGLU 的现代模型，且 FX 图是纯 Python 结构，可以在其上直接写可观测的优化 pass（§3.3、§4.2）。（3）于是提出四阶段编译器：捕获 → 六个 pass → NPUIR Lowering → liveness/线性扫描/调度，并引入 FGR、CEI 两个评估指标（§4、§5）。（4）在六个模型上报告编译加速 6.9–9.2 倍、端到端延迟降低 18.2–35.7%、每次推理能耗降低 30.2–40.9%、物理缓冲区减少 30–48%、设备切换减少 42–65%（§7、§8）。（5）局限是只验证了 Intel NPU 一个后端、单 batch、固定序列长度、代价模型未经硬件校准，而且论文内部若干数字口径不一致（详见 §10）。

**全文阅读地图**：

- 背景（§1–§3）：异构计算 → NPU 编译缺口 → 现有框架五个局限 → 与 TVM/MLIR/XLA/IREE/Inductor/QNN 的对比 → 为什么不用 torch.compile 自定义后端、为什么放弃 IREE-Turbine。
- 瓶颈（§4.1–§4.2 符号与前端）：有损导出、tied weights、每算子一次 NPU 往返。
- 核心洞察（§4.3）：六类模式匹配式的图改写，其中 attention 融合是收益最大的单项。
- 算法（§4.4–§4.5）：NPUIR 指令结构、liveness 区间、线性扫描分配、设备亲和拓扑排序。
- 实现（§4.6–§4.7、Listing 1–9）：代价模型与 autotuning、`CompiledNPUExecutor` 的扁平执行循环。
- 实验（§6–§8）：编译时间、节点缩减、数值保真、延迟、能耗、三个新指标、九组消融。
- 局限（§9.5）：单后端、单 batch、网格搜索、未校准代价模型、RAPL 系统能耗。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：这篇论文的价值不在于发明新的编译算法——DCE、CSE、常量折叠、线性扫描、贪心调度全是教科书内容——而在于把它们以可观测、可度量的方式组合成一条面向 NPU 的完整管线，并给出每个 pass 的代价与收益。阅读时应把注意力放在"哪个机制真正减少了什么"以及"数字是否自洽"上。</div>

## 3. 背景知识与技术演进

### 3.1 技术演进五问

**（1）最原始的方案是什么？为什么当时采用它？**【原文 §3.7】最原始的做法是直接调用厂商库：Intel NPU Acceleration Library 提供 `run_matmul()` 做单次矩阵乘，以及 NNFactory 把多个算子组成一张图后编译、整体分发。采用它的原因很简单——NPU 是新硬件，厂商只提供底层接口，开发者按算子逐个调用是最快跑通的方式。但 NNAL 本身"没有图级优化、没有 PyTorch 集成、没有 autotuning、没有缓冲区管理策略，算子覆盖也仅限 matmul 与逐元素操作"。

**（2）传统方案的计算流程、数据流和复杂度？**【原文 §1.2、§3.5、§3.6】传统部署路径是：PyTorch 模型 → 导出为 TorchScript 或 ONNX → 框架内部优化（OpenVINO 的 Model Optimizer 转 IR；ONNX Runtime 的三级优化）→ 硬件插件/Execution Provider → 设备内核。运行时每个算子是一次独立分发，中间张量在 CPU 内存与 NPU 之间来回搬运。论文称这些框架的编译时间随模型深度超线性增长，8B 模型达到 58–62 秒（§1.3 局限 3）。

**（3）规模扩大或硬件变化时出现什么瓶颈？**【原文 §1.3】五个瓶颈：有损导出（TorchScript 处理不了数据依赖控制流，ONNX opset 落后 ATen，Llama-3、Mistral、Qwen2 需要手工拆算子）；无 pass 级可见性（无法知道哪个融合触发、无法做消融）；编译时间超线性；无缓冲区管理（本可一次 NPU 分发的算子被 CPU 操作隔开，造成多余的 CPU–NPU 拷贝）；无 NPU autotuning。

**（4）之前的改进方案解决了什么、遗留了什么？**【原文 §3.1–§3.4】

- TVM、MLIR、XLA、Glow 建立了"前端捕获 → 中端优化 → 后端代码生成"的三段式范式，XLA 的算子融合与布局优化、Glow 的两阶段 Lowering 与内存规划都是本文的直接思想来源。但它们都需要把模型转进各自的 IR。
- IREE 是最接近的对比对象：组合式 pass、多后端、显式缓冲区管理。但 IREE 需要 torch-mlir/StableHLO 转换（重新引入导出缺口）、没有 Intel NPU 后端、缓冲区管理是 MLIR 通用 pass 而非 NPU 专用 liveness 分配、没有 NPU 代价模型。
- torch.compile/Inductor 同样消费 FX 图，但只面向 CPU/GPU；作者还论证了三条不能把它作为自定义后端的原因（§3.2）：后端 API 不允许在捕获与代码生成之间插入自定义 pass；NNFactory 的"先编译、后整体运行"模型与 Inductor 假设内核是可调用 Python 函数不匹配；Inductor 的缓冲区调度器面向 GPU 且不可插拔。
- Qualcomm QNN SDK 证明硬件专用融合有价值，但需要 ONNX/TFLite 导出、无 pass 可见性。
- FlashAttention 证明了"把 QK^T、缩放、mask、softmax、乘 V 融成一个 IO 感知的内核"能把 attention 从访存受限变成计算受限；本文的 `FXAttentionFusionPass` 直接借鉴这一原则，只是目标从 GPU SRAM 换成了 NPU 分发。

**（5）本文处于技术演进的哪个位置？**【推导】它位于"通用三段式编译器"与"厂商底层库"之间：沿用三段式结构，但坚持不离开 Python/FX 生态，用 Python 原生图操作换取迭代速度（§3.3 提到两位作者在不到六个月内完成原型），再在最后一步接到厂商的 NNFactory。它的"通用性"体现在前端与中端与后端解耦，后端只需替换 Phase 3–4 的分发模块。

### 3.2 关键前置概念

**FX 图与 `torch.export`**【原文 §4.2】：PyTorch 的 FX 图把模型表示为 `placeholder`（输入）、`call_function`/`call_method`/`call_module`（算子）、`output`（输出）四类节点的有向无环图。`torch.export.export()` 在 ATen 算子级做符号化追踪，式 (1) 形式化地写成 $G = \text{export}(f_\theta, x_{\text{ex}})$。最小例子：`y = torch.nn.functional.gelu(x @ W)` 会被捕获为 `matmul` 与 `gelu` 两个 `call_function` 节点，而不是一段 Python 字节码。

**Tied weights（共享权重）**【原文 §4.2.1】：GPT-2 的词嵌入矩阵与 LM head 是同一个张量。`torch.export` 会为每个逻辑参数名生成一个独立的 placeholder，所以同一个张量在 placeholder 列表里出现两次。FORGE-UGC 的 `wrap_exported_for_npu()` 遍历所有 `nn.Module`，用 Python 对象身份（`id()`）而不是参数名来匹配（式 2），把别名映射到规范名，保证 NPU 执行时共享同一块物理缓冲区。

**死代码消除（DCE）与公共子表达式消除（CSE）**【原文 §4.3.1–§4.3.2】：DCE 从 `output` 节点反向做可达性遍历，不可达的 `call` 节点全部删除（式 4–5）。CSE 对每个节点计算 $(\text{target}, \text{args}, \text{kwargs})$ 三元组作为哈希键（式 6），键相同的后续节点被替换为对第一个节点的引用并删除。最小例子：`a = ln(x); b = ln(x); y = a + b` → `a = ln(x); y = a + a`。

**常量折叠**【原文 §4.3.3】：本文中的"编译期常量"特指直接出现在 `node.args` 里的 Python 标量。pass 折叠形如 $x + 0$、$x \times 1$ 的恒等运算（式 7），这些运算来自形状计算、RoPE 频率预计算和追踪引入的 dtype 转换链。

**线性扫描寄存器分配**【原文 §4.5.2，Poletto & Sarkar 1999】：把每个虚拟寄存器的生命周期视为数轴上的一个区间 $[s, e]$，按起点排序后从左到右扫描；维护"活跃区间"列表与"空闲物理槽"池；扫描到新区间时先回收所有 $e < s_{\text{new}}$ 的区间占用的槽，再优先复用空闲槽，没有空闲槽才分配新槽。复杂度 $O(N)$，远低于图着色的 $O(N^2)$。

**liveness 区间与设备切换**【原文 §4.5.1、§4.5.3】：区间 $[s_r, e_r]$ 中 $s_r$ 是唯一一条 `output_reg == r` 的指令下标，$e_r$ 是最后一次读取 $r$ 的指令下标（式 14）。设备切换 $D(I)$ 是指令流中相邻两条指令设备不同的次数（式 17）。

**NNFactory 的"编译一次、整体运行"模型**【原文 §3.2】：先用 `NNFactory()` 构图（`parameter`、`matmul`、`eltwise_add`、激活函数），`compile()` 一次，之后每次推理调用 `run()` 作为单次 NPU 分发。这是本文融合 pass 的收益来源：融合后的算子只需一次分发。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 直接调用 NNAL（`run_matmul`/NNFactory） | 按算子逐个调库 | 实现最快、无导出 | 无图优化、无缓冲管理、算子覆盖窄 | 在其上加完整编译器：六 pass、NPUIR、分配、调度 |
| OpenVINO 2024.4 | TorchScript/ONNX → 私有 IR → 硬件插件 | 成熟、NPU 插件完善 | 有损导出、黑盒、无 autotuning、编译慢 | 直接消费 FX 图，pass 级可见，编译快 6.9–8.7 倍（Table 4） |
| ONNX Runtime 1.19 + OpenVINO EP | ONNX → 三级优化 → EP | 生态广 | opset 滞后、EP 选择无代价模型、无寄存器分配 | 同上，并显式管理缓冲区与设备切换 |
| TVM / MLIR / XLA / Glow | 三段式 + 各自 IR | 算法成熟、可自动调优 | 需转 IR；无 Intel NPU 后端 | 借用三段式结构与融合思想，不离开 FX |
| IREE | MLIR 多级 Lowering、多后端 | 组合 pass、显式缓冲区 | 需 torch-mlir；无 Intel NPU 后端；pass 须 C++ | Python 原生 pass；NPU 专用 liveness 分配 |
| torch.compile / Inductor | Dynamo 捕获 → Inductor 后端 | 同为 FX 输入、无导出 | 只面向 CPU/GPU；后端 API 不可插 pass | 独立管线，NNFactory 分发 |
| **FORGE-UGC（本文）** | FX → 六 pass → NPUIR → liveness/线性扫描/调度 → NNFactory | 无导出、pass 可度量、编译快、缓冲区复用 30–48% | 单后端、单 batch、代价模型未校准、数字口径有出入 | — |

## 4. 问题定义与瓶颈分析

### 4.1 输入、输出、目标、约束与假设

【原文 §4】可以把论文的问题形式化如下：

- **输入**：一个 PyTorch `nn.Module` $f_\theta$ 与一个示例输入 $x_{\text{ex}}$（式 1），以及可选的编译配置（融合激进度 $\theta$、布局策略、NPU 精度、fixpoint 轮数，式 19）。
- **输出**：一个 `CompiledNPUExecutor`，内含预调度的 NPUIR 指令流、寄存器到物理缓冲区的映射、常量表与 `dead_after` 映射（§4.5.4，Listing 9）。
- **优化目标**：编译时间最小化（Table 4）；推理延迟最小化（Table 7）；每次推理能耗最小化（Table 9）；以及编译期可代理的目标——图节点数、代价模型分数 $C$、设备切换次数 $D(I)$、物理缓冲区数 $|B|$。
- **硬约束**：数值语义保持（fp16 模型的 max-abs logit 差与 KL 散度须在舍入误差内，Table 6）；NPU 只有 11 TOPS INT8、与 CPU 共享 LPDDR5（Table 2）；NNFactory 的算子覆盖有限；序列长度固定（`to_tensor(input_ids, self.seq_len)`）。
- **假设**：仅推理、单 batch（§9.5 明确承认）、Transformer 结构、静态形状、模型可被 `torch.export` 追踪。

【推导】论文把"延迟、能耗、切换次数、缓冲区数、节点数、代价分数"都当作指标，但它们性质不同：延迟与能耗是最终评价指标；切换次数与缓冲区数是中间量，与延迟的关系依赖硬件常数（论文取每次切换 0.3–0.8 ms，这个常数在 §10 会被证明与其自身数据不一致）；代价模型分数是启发式代理，论文自己也强调它"不应被解读为与墙钟延迟成比例"（§4.6、§7.8.3）。读者必须分清这三层。

### 4.2 根因与表象

【推导】表象是"编译慢、推理慢、能耗高"。论文归因到四个根因：

1. **导出损失**：ONNX/TorchScript 不能表达现代算子，要么手工拆解（图膨胀、算子变多），要么失败。根因是离开了 PyTorch 的 ATen 语义。
2. **每算子一次分发**：在 FX 图里，`Linear → GELU` 是两个节点、两次 NPU 往返，中间张量落地（§4.3.5）；attention 被拆成 `matmul → scale → softmax → matmul` 四到六个节点（式 8），每个节点都是一次分发，中间的分数矩阵与概率矩阵被物化。
3. **无缓冲区规划**：每个中间张量各占一块内存，深模型峰值内存随层数线性增长（§8.3 Table 16 中 Llama-3.1-8B 有 896 个虚拟寄存器）。
4. **自然顺序交错设备**：FX 图按程序顺序排列，CPU 操作（transpose、softmax、add、LayerNorm）与 NPU 操作交错，造成来回切换。

### 4.3 最小反例与定量例子

**最小反例（融合前后）**【原文 §4.3.4、§4.3.5】一个单头 attention 块在 FX 图里至少是：

```text
k_t   = aten.transpose(k, -2, -1)      # CPU
qk    = aten.matmul(q, k_t)            # 一次分发
scale = aten.mul(qk, 0.088)            # CPU
probs = aten.softmax(scale, dim=-1)    # CPU
attn  = aten.matmul(probs, v)          # 一次分发
```

五个节点、至少四次设备切换、三个中间张量（`k_t`、`qk`、`probs`）。融合后是一个 `NPUFusedScaledDotProductAttention` 节点、零个中间张量、一次分发。论文的 Table 15 显示仅此一项改写就让 GPT-2 延迟从 8.18 ms 降到 6.82 ms（16.6%），Llama-3.1-8B 从 88.72 ms 降到 62.48 ms（29.6%）。

**定量例子（切换次数）**【原文 §4.5.3、Table 21】Llama-3.1-8B 有 32 层，自然顺序下每层产生多次 CPU–NPU 往返，总计 264 次切换；贪心设备亲和调度后为 93 次。GPT-2 则从 86 次降到 50 次。

**为什么现有方案不能直接解决**【原文 §1.3、§3.5–§3.6】OpenVINO 不暴露可编程的低层 IR；ONNX Runtime 的内存规划在 EP 内部不可见；两者的融合规则固定、无法针对 NPU 调整激进度；而且都必须先经过有损导出。

## 5. 核心洞察与创新点

### 5.1 创新逐项七问

**创新 1：直接以 `torch.export` 捕获的 FX 图为唯一前端**【原文 §1.5 贡献 1、§4.2】

- 观察到什么：`torch.export` 在 ATen 算子级工作，能原生处理 tied weights、有界动态形状以及 RoPE/GQA/SwiGLU。
- 为什么可利用：ATen 算子集是 PyTorch 的全部语义，不经过中间格式就没有信息损失；FX 图是 Python 对象，可以直接修改。
- 改变了哪一步：去掉了 TorchScript/ONNX 导出这一步。
- 收益机制：减少算子拆解带来的节点数、避免导出失败、编译时间少一个阶段（§9.1 称基线 40–60% 的编译时间花在导出与 IR 转换）。
- 代价：受 `torch.export` 自身限制（数据依赖控制流仍需 `dynamic` 形状约束）；捕获本身占 FORGE-UGC 编译时间的 78.4%（Figure 3）。
- 去掉会怎样：回到基线的老问题——Llama-3 等模型需要手工拆解。

**创新 2：六个可组合、可独立度量的 pass**【原文 §4.3、Table 10】

- 观察：现有框架的优化是黑盒，无法回答"哪个优化贡献了多少"。
- 改变：每个 pass 继承 `FXPassBase`，接口为 `run(gm) -> bool`，在 `run_fx_passes` 中顺序执行并做 fixpoint 迭代（默认 2 轮，式 3）；`CompilationResult` 报告 `fx_nodes_before`、`fx_nodes_after`、`fx_fused_ops`、`fx_attention_fused`。
- 收益：可以逐 pass 计时与计数（Table 10：DCE 7 ms、CSE 9 ms、常量折叠 11 ms、attention 融合 38 ms/−59 节点、算子融合 72 ms/−12 节点、布局优化 25 ms/+1 节点）。
- 代价：fixpoint 迭代与 `gm.recompile()` 带来额外开销，但相对捕获时间可忽略。
- 去除：没有消融能力，Table 14 这类分析无法进行。

**创新 3：基于模式匹配的 attention 融合**【原文 §4.3.4】

- 观察：`torch.export` 追踪出的 attention 是固定形状的链：`QK^T → [scale] → [mask] → softmax → [dropout] → @V`（式 8）。
- 改变：从每个 `aten.matmul` 出发向后走，匹配可选 scale、可选 mask、必需 softmax、可选 dropout、最终 matmul（Listing 5），整体替换为调用 `F.scaled_dot_product_attention` 的单个模块（式 9）。
- 关键细节：**K 转置解包**——QK^T 的第二个参数已经是 $K^\top$，而 SDPA 需要未转置的 $K$，所以 pass 识别 `aten.transpose`/`aten.permute`/`.t()`（维度对为 $\{-2,-1\}$ 或 $\{2,3\}$）并回溯到原 $K$。
- 收益：每个 attention 块消除的节点数由式 (10) 给出，总量随块数线性增长（GPT-2：59 个节点，占全部缩减的 84%）；实测延迟降低 16.6–29.6%（Table 15）；去掉它代价分数恶化 27.6 倍（Table 14）。
- 代价：**要求链上每个节点恰好有一个消费者**（`[nxt] = list(cur.users)` 在分支时会抛异常），因此 `output_attentions=True`、交叉注意力共享 KV、或对分数矩阵有辅助损失的结构都无法匹配（§11 将给出验证方法）。
- 激进度 $\theta$：$\theta = 0$ 关闭，$\theta = 1$ 全部融合；autotuner 搜索此旋钮。

**创新 4：Linear + 激活的 NNFactory 融合**【原文 §4.3.5】

- 改变：匹配 `linear+relu`、`linear+gelu`、`linear+silu`、`mm+add` 四种模式，替换为 `_NPUFusedLinearReLU/GELU/SiLU` 模块；模块内部用 `_run_npu_fused_op` 构建包含 matmul、可选 bias 加法与激活的 NNFactory 图，`compile()` 后按 `op_id` 缓存（Listing 6），NNFactory 失败则回退 CPU。
- 收益：消除中间张量与一次分发；Table 10 显示 GPT-2 减少 12 个节点（恰好每层一个 FFN 的 `linear+gelu`）。
- 代价：首次构建 NNFactory 图有编译开销（按 shape 缓存）；仅限逐元素激活。

**创新 5：带虚拟寄存器的类型化 IR 与线性扫描缓冲区分配**【原文 §4.4、§4.5.1–§4.5.2】

- 改变：每个 FX 节点 Lowering 为一条指令 $(\text{opcode}, \text{vreg}_{\text{in}}, \text{vreg}_{\text{out}}, \text{device}, \text{callable})$（式 13）；参数在编译期冻结为 `_RegRef` 标记；运行时从 `regs` 字典解析。
- 分配：对每个虚拟寄存器算区间 $[s_r, e_r]$，线性扫描映射到 $M \ll N$ 个物理槽（Algorithm 2，Listing 8）；$M/N \approx 0.52$–$0.70$（式 15）。
- 收益：Table 16 物理缓冲区减少 30.8–47.8%；`dead_after` 映射让执行器及时释放，峰值内存有界。
- 代价与局限：**分配只看区间重叠、不看张量字节数**——一个 3 KB 的 LayerNorm 输出和一个 3 MB 的 FFN 输出可能复用同一"槽"。在 Python 执行器里槽只是字典键，无妨；但若照搬到按字节分配的片上 SRAM，必须加尺寸感知（§12）。

**创新 6：设备亲和的指令调度**【原文 §4.5.3】

- 改变：在依赖图上做优先级拓扑排序；每一步在所有依赖已满足的指令中，优先选与上一条已调度指令同设备的；没有才换设备。
- 收益：把 NPU 指令与 CPU 指令聚成极大连续段，$D(I)$ 减少 41.9–64.8%（Table 21）。
- 代价：贪心、无最优性证明；对纯链式依赖无效（§7 手推会展示这一点）。

**创新 7：FGR 与 CEI 指标**【原文 §5.2–§5.3】：详见 §6。

### 5.2 新思想、已有技术组合与工程贡献的区分

| 类别 | 内容 |
|---|---|
| 真正的新思想 | 在 Intel NPU 编译路径上，把 liveness 驱动的缓冲区复用与设备亲和调度作为一等公民，并给出 pass 级度量接口；FGR/CEI 两个面向"编译投资回报"的指标 |
| 已有技术的组合 | DCE/CSE/常量折叠（Muchnick 1997；Click 1995 的 hash-consing）、线性扫描（Poletto & Sarkar 1999）、模式匹配融合（TASO、DNNFusion、FlashAttention 的 IO 感知原则）、设备亲和的列表调度 |
| 工程实现贡献 | tied weights 的身份匹配；`NPUIROp` 的参数冻结与 `__slots__` 结构；NNFactory 图按 shape 缓存与 CPU 回退；扁平执行循环带来的确定性 |

### 5.3 新旧方案数据流对照

```text
旧路径（OpenVINO / ONNX Runtime）
PyTorch ──export──► ONNX/TorchScript ──► 私有 IR ──[黑盒优化]──► 插件/EP ──► 每算子一次分发 ──► NPU/CPU
                      ▲ 有损：RoPE/GQA/SwiGLU 需拆解        ▲ 无 pass 可见性            ▲ 中间张量落地、设备来回切换

新路径（FORGE-UGC）
PyTorch ──torch.export──► FX 图 ──► [DCE│CSE│常量折叠│attention 融合│算子融合│布局]×2 轮 ──► NPUIR(vreg, device)
                                                                        │
                                              liveness → 线性扫描分配 → 设备亲和调度 ──► CompiledNPUExecutor
                                                                        │
                                                              常量表 + regs 字典 + dead_after ──► NNFactory 分发
```

```mermaid
flowchart LR
  subgraph P1[Phase 1 前端捕获]
    A[torch.export.export] --> B[ExportedProgram + FX GraphModule]
    B --> C[wrap_exported_for_npu: tied weight 解析]
  end
  subgraph P2[Phase 2 中端: 六个 pass, 2 轮 fixpoint]
    D[DCE] --> E[CSE] --> F[常量折叠] --> G[Attention 融合] --> H[Linear+激活融合] --> I[布局优化]
  end
  subgraph P3[Phase 3 Lowering]
    J[NPUIR: opcode / vreg_in / vreg_out / device / callable]
  end
  subgraph P4[Phase 4 后端]
    K[Liveness 区间] --> L[Linear-Scan 缓冲区分配] --> M[设备亲和调度] --> N[CompiledNPUExecutor]
  end
  C --> D
  I --> J
  J --> K
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：六项创新里，对延迟贡献最大的是 attention 融合（Table 15，16.6–29.6%），其次是调度（Table 21，4.2–11.2%）；DCE/CSE/常量折叠在 GPT-2 上节点缩减为 0，主要作用是清理大型模型的追踪残留。其余机制的价值在于"可见、可度量、可复现"。</div>

图 A（§5）：编译期产物如何变成运行期的"寄存器字典 + 设备分发"——这是 §5.3 流水线图之外、执行器一侧的数据流。蓝色为编译期/执行器逻辑，橙色为设备侧算子，绿色为运行期内存（物理缓冲区槽位）。

```mermaid
graph LR
  subgraph CT["编译期：Host 一次性完成（GPT-2 上捕获占 773.5 ms，即 78.4%）"]
    FX["torch.export 捕获的 FX 图"] --> PS["六个 Pass × 2 轮 fixpoint：DCE → CSE → 常量折叠 → attention 融合 → 算子融合 → 布局"]
    PS --> IR["Lowering：每个节点一条指令（opcode、vreg_in、vreg_out、device、callable）"]
    IR --> LV["liveness：每个 vreg 的区间 s 到 e，以及 dead_after"]
    LV --> LS["线性扫描分配：N 个 vreg → M 个物理缓冲区，M/N ≈ 0.52–0.70"]
    LS --> SC["设备亲和调度：就绪集合中优先同设备，D(I) 减少 41.9–64.8%"]
  end
  subgraph RT["运行期：CompiledNPUExecutor 每次 execute"]
    EX["regs = dict(constants)，再写入输入寄存器 r0"] --> RD[("regs 字典：M 个物理缓冲区槽位")]
    RD -->|"dev = NPU：_RegRef 解析为张量，按 op_id 取缓存的 NNFactory 图"| NP["NPU：_npu_linear_ / _npu_fused_ / _npu_mm_ / _npu_addmm_"]
    RD -->|"dev = CPU：其余算子走 ATen 回退"| CP["CPU：layer_norm、add 等"]
    NP -->|"写回 vreg_out 对应的槽"| RD
    CP -->|"写回 vreg_out 对应的槽"| RD
    RD --> DL["每条指令结束按 dead_after 弹出已死寄存器"]
  end
  SC -->|"常量表 + reg_to_buf + dead_map + 指令流 π(I)"| EX
  DL -->|"返回输出寄存器 r10"| OUT["numpy 结果"]
  classDef host fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef dev fill:#ffe0b2,stroke:#ef6c00,color:#000;
  classDef mem fill:#c8e6c9,stroke:#2e7d32,color:#000;
  class FX,PS,IR,LV,LS,SC,EX,DL,OUT host;
  class NP,CP dev;
  class RD mem;
```

*看图要点：编译期把"算什么、放哪个槽、什么时候释放"全部冻结成表；运行期只剩"查表 → 分发 → 写槽 → 弹出"四步，没有图遍历与属性查找——这就是执行器消除运行时开销的来源，也是"缓冲区只按个数、不按字节数复用"这一局限的出处（§6.2、§12）。*

## 6. 数学建模与公式推导

> 本节所引公式编号与论文一致。由于 HTML 版丢失了公式体，凡标注【推导】的形式均由论文文字与表格数值反推，并在 §6.4 用论文数据完整验算。

### 6.1 符号表

| 符号 | 含义 | 单位 / 取值 | 是否决策变量 |
|---|---|---|---|
| $G = (V, E)$ | FX 计算图，$V$ 节点集，$E$ 数据依赖边 | — | 否（输入） |
| $N_{\text{before}}, N_{\text{after}}$ | 优化前/后节点数 | 个，如 403 → 333 | 否 |
| $\mathcal{P} = \{p_1, \dots, p_6\}$ | 六个优化 pass | — | 否 |
| $t_p$ | pass $p$ 的执行时间 | ms | 否 |
| $\theta$ | 融合激进度 | $[0, 1]$，Table 17 取 0/0.2/…/1 | **是**（autotuner） |
| $\mathcal{R}$，$r$ | 虚拟寄存器集合 / 单个虚拟寄存器 | 整数 ID | 否 |
| $\mathcal{B}$，$b$ | 物理缓冲区集合 / 单个槽 | 整数 ID，$M = \lvert\mathcal{B}\rvert \ll N = \lvert\mathcal{R}\rvert$ | **是**（分配结果） |
| $\text{Live}(r) = [s_r, e_r]$ | $r$ 的活跃区间 | 指令下标 | 否 |
| $I = (I_0, \dots, I_{n-1})$ | NPUIR 指令流 | — | **是**（顺序） |
| $D(I)$ | 指令流中的设备切换次数 | 次 | 目标（最小化） |
| $C(G; \theta)$ | NPU 代价模型分数 | 无量纲，越低越好 | autotuner 的目标 |
| $T_{\text{base}}, T_{\text{F}}$ | 基线 / FORGE-UGC 的平均推理延迟 | ms | 评价 |
| $t_c$ | 总编译时间 | s | 评价 |
| $S$ | 延迟加速比 $T_{\text{base}} / T_{\text{F}}$ | 无量纲 | 评价 |

### 6.2 活跃区间与缓冲区缩减率（式 14、15）

**要解决的问题**：哪些虚拟寄存器可以共用一块物理缓冲区。

**出发点**【原文 §4.5.1】：对每个 $r$，$s_r$ 是唯一一条 `output_reg == r` 的指令下标，$e_r$ 是最后一次读取 $r$ 的指令下标：

$$\text{Live}(r) = [s_r, e_r], \qquad s_r = \text{idx}\{I_k : I_k.\text{output\_reg} = r\}, \quad e_r = \max \text{idx}\{I_k : r \in I_k.\text{input\_regs}\}$$

两个寄存器**无干扰**的条件是区间不重叠：$e_a < s_b$ 或 $e_b < s_a$。注意论文实现里回收空闲槽用的是严格不等式 `end_t < start`（Listing 8 第 16 行），即在同一指令内"最后一次读 $a$、同时首次写 $b$"被视为有干扰，这是一种保守但安全的处理。

**每一项的含义**：区间越长，说明该张量跨越越多条指令存活，越难复用；输入寄存器 $r_0$ 从程序开始存活到最后一次使用，是所有区间中最长的，它独占一个槽。

**缓冲区缩减率**（式 15）【推导，形式由 Table 16 验证】：

$$\rho_{\text{buf}} = \frac{N - M}{N}, \qquad N = |\mathcal{R}|, \; M = |\mathcal{B}|$$

论文报告 $M/N \approx 0.52$–$0.70$，即 30–48% 的缩减。

### 6.3 设备切换最小化（式 16、17）

**目标**【原文 §4.5.3】：在依赖合法的指令排列 $\pi$ 中找使切换次数最小的排列：

$$\min_{\pi} \; D(\pi(I)), \qquad D(I) = \sum_{k=0}^{n-2} \mathbb{1}\left[\text{dev}(I_k) \neq \text{dev}(I_{k+1})\right]$$

**求解方法**：贪心列表调度——每步从"所有前驱已调度"的就绪集合中优先取与上一条同设备的指令。**没有最优性证明**；它是启发式。

**成立条件与下界**【推导】：若指令依赖图是一条纯链（每条指令只依赖前一条），则任何拓扑序都是原顺序本身，$D(I)$ 不可改变。调度器能改进的前提是存在**独立的分支**，使得不同设备的指令可以互相换位。此外，$D(I)$ 的下界还受设备序列约束：若某 CPU 指令 $c$ 依赖 NPU 指令 $a$，而另一 NPU 指令 $b$ 又依赖 $c$，则 $a \to c \to b$ 的交替不可避免。

### 6.4 代价模型、FGR 与 CEI（式 18、22、23、24）

**代价模型**（式 18）【原文 §4.6 的文字描述】：分数由算子数、权重张量数、线性算子占比、图深度、参数量五项构成，融合开启时乘以"融合奖励"因子；分数越低越适合 NPU。【推演】一个符合该描述的形式是：

$$C(G; \theta) = \left(\alpha\, n_{\text{op}} + \beta\, n_{\text{weight}} + \gamma\, f_{\text{lin}} + \delta\, \text{depth} + \epsilon\, |\Theta|\right) \cdot g(\theta)$$

其中权重 $\alpha,\dots,\epsilon$ 论文未给出。从 Table 17 可以看出 $g(\theta)$ 的影响极大：GPT-2 上 $\theta = 0$ 时 $C = 364.87$，$\theta = 1$ 时 $C = 8.64$，仅融合 24 个算子就让分数下降 42 倍——这说明代价模型对"融合奖励"的敏感度远高于对算子数的敏感度，是一个结构代理而非时间代理。

**FGR（Fusion Gain Ratio，式 22）**【推导】：论文文字定义为"融合对代价模型估计代价 $C$ 的影响，与布局优化和常量折叠解耦"。Table 12 给出 $\theta = 0$ 与 $\theta = 1$ 两个分数及 FGR，对六行数据逐一验证：

$$\text{FGR} = \frac{C(G; \theta = 0)}{C(G; \theta = 1)}$$

$364.87 / 8.64 = 42.23$，$718.42 / 14.82 = 48.48$，$4218.47 / 62.14 = 67.90$，与表中 42.3、48.5、67.9 一致。因此 FGR 是一个**比值**而不是百分比：FGR 为 42.3 意味着分数降到原来的 $1/42$，即下降 97.6%。论文正文"reduce the cost model score by 42–68"的表述容易被误读为百分比。

**CEI（Compilation Efficiency Index，式 23）**【推导】：论文定义为"推理加速比 $S$ 与以秒计的编译时间 $t_c$ 之比"。用 Table 7 与 Table 4 的数据验证 Table 13 的全部 12 个值：

$$\text{CEI} = \frac{S}{t_c}, \qquad S = \frac{T_{\text{base}}}{T_{\text{F}}}$$

GPT-2 对 OpenVINO：$(8.45 / 6.82) / 1.00 = 1.2390$，表中 1.239；对 ONNX Runtime：$(9.13 / 6.82) / 1.00 = 1.3387$，表中 1.339。Llama-3.1-8B 对 OpenVINO：$(91.37 / 62.48) / 6.72 = 1.4624 / 6.72 = 0.2176$，表中 0.218。式 (24) 即对两个基线分别实例化：$\text{CEI}_{\text{OV}}$、$\text{CEI}_{\text{ORT}}$。

**对 CEI 含义的修正**【推演】：论文称 CEI 为 1.0 意味着"一秒累计推理即可收回编译成本"，这在量纲上并不严格——$S$ 是无量纲比值，除以秒后得到的不是"收回成本的时间"。更有意义的收支平衡点是：累计节省的推理时间等于编译时间，$n^\ast (T_{\text{base}} - T_{\text{F}}) \ge t_c$，即

$$n^\ast = \left\lceil \frac{t_c}{T_{\text{base}} - T_{\text{F}}} \right\rceil$$

### 6.5 一组小规模数值完整计算

**数据**（GPT-2 125M，取自 Table 4、5、7、12、13、16、21）：$N_{\text{before}} = 403$，$N_{\text{after}} = 333$；$t_c = 1{,}000$ ms $= 1.00$ s；$T_{\text{F}} = 6.82$ ms，$T_{\text{OV}} = 8.45$ ms，$T_{\text{ORT}} = 9.13$ ms；$C(\theta{=}0) = 364.87$，$C(\theta{=}1) = 8.64$；$N = 333$ 个虚拟寄存器，$M = 218$ 个物理缓冲区；$D_{\text{before}} = 86$，$D_{\text{after}} = 50$。

**逐步计算**：

1. 节点缩减率：$(403 - 333) / 403 = 70 / 403 = 0.1737 \Rightarrow 17.4\%$。
2. FGR：$364.87 / 8.64 = 42.23$。若按"下降百分比"理解，则为 $1 - 8.64 / 364.87 = 97.6\%$。
3. 加速比：$S_{\text{OV}} = 8.45 / 6.82 = 1.2390$；$S_{\text{ORT}} = 9.13 / 6.82 = 1.3387$。
4. CEI：$1.2390 / 1.00 = 1.239$；$1.3387 / 1.00 = 1.339$。
5. 收支平衡推理次数：$n^\ast_{\text{OV}} = 1000\,\text{ms} / (8.45 - 6.82)\,\text{ms} = 1000 / 1.63 \approx 613$ 次；$n^\ast_{\text{ORT}} = 1000 / 2.31 \approx 433$ 次。
6. 缓冲区缩减率：$(333 - 218) / 333 = 115 / 333 = 0.3453 \Rightarrow 34.5\%$；$M / N = 0.655$。
7. 设备切换缩减率：$(86 - 50) / 86 = 36 / 86 = 0.4186 \Rightarrow 41.9\%$。
8. 每个 attention 块平均消除节点数：$59 / 12 \approx 4.9$ 个，与"五节点链（transpose、matmul、scale、softmax、matmul）替换为一个节点"相符【推演】；算子融合 $12 / 12 = 1$ 个/层，对应每层 FFN 的 `linear + gelu`。

**对 Llama-3.1-8B 重复第 2、4、6、7 步**：FGR $= 4218.47 / 62.14 = 67.9$；$\text{CEI}_{\text{OV}} = (91.37 / 62.48) / 6.72 = 0.218$；$\rho_{\text{buf}} = (896 - 468) / 896 = 47.8\%$；$\rho_D = (264 - 93) / 264 = 64.8\%$。四项均与论文表格一致。

**边界情况**【推导】：若 $C(\theta{=}1) \to 0$，FGR $\to \infty$，应改为报告绝对差或对数比值；若 FORGE-UGC 比基线慢，$S < 1$，CEI 仍为正数，指标无法直接反映"变慢"，应同时报告 $S - 1$；CEI 随 $t_c$ 增大单调下降，因此大模型 CEI 天然更低（Table 13 从 1.339 降到 0.233），这并不说明大模型收益小，只说明编译时间增长快于加速比增长。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：FGR 是代价分数的比值而非加速比；CEI 的量纲是"加速比/秒"，其"一秒回本"的解释需要换成收支平衡次数 $n^\ast$ 才有意义。两者都是编译期诊断量，不能替代 Table 7 的实测延迟。</div>

## 7. 算法执行流程

### 7.1 整体流程与模块拆解

```text
输入: model f_θ, example_input x_ex, 配置 (θ, layout, precision, max_rounds)
Phase 1  trace_to_fx(model, x)            → ExportedProgram; fx_nodes_before = |V|
         wrap_exported_for_npu(...)       → tied_map（按张量身份匹配）
Phase 2  for round in 1..max_rounds(默认 2):
             for p in [DCE, CSE, ConstFold, AttnFusion, OpFusion, Layout]:
                 changed = p.run(gm); 记录 t_p, Δnodes; 若整轮无变化则停止
         gm.recompile()                   → fx_nodes_after, fx_fused_ops, fx_attention_fused
Phase 3  for node in topo_order(gm.graph):
             is_npu = 名称含 _npu_linear_/_npu_fused_/_npu_mm_/_npu_addmm_
             opcode = npu.module | cpu.module; 分配 vreg_out; 冻结 args 为 _RegRef
         → 指令流 I, 常量表
Phase 4  (a) liveness: 对每个 r 计算 [s_r, e_r] 与 dead_after
         (b) BufferAllocator.allocate(lifetimes, pinned): 排序→扫描→复用  → reg_to_buf, M
         (c) 调度: 就绪集合中优先同设备                      → π(I), D(π(I))
         (d) CompiledNPUExecutor(ops, constants, dead_map, input_reg, output_reg)
输出: execute(input_ids) → numpy
```

各模块的输入输出、中间状态与开销：

| 模块 | 输入 | 输出 | 中间状态 | 开销（GPT-2，Table 10） |
|---|---|---|---|---|
| Phase 1 捕获 | `nn.Module`、示例输入 | `ExportedProgram` | 追踪栈、提升的参数 | 773.5 ms（Figure 3） |
| DCE | FX 图 | 删除不可达节点 | 反向 BFS 的 `live` 集合 | 7 ms |
| CSE | FX 图 | 合并相同三元组 | `canonical` 字典 | 9 ms |
| 常量折叠 | FX 图 | 标量恒等运算替换为字面量 | 参数扫描 | 11 ms |
| attention 融合 | FX 图 | 替换链为 SDPA 模块 | `chain` 字典、转置解包 | 38 ms，−59 节点 |
| 算子融合 | FX 图 | Linear+激活合并 | NNFactory 缓存 | 72 ms，−12 节点 |
| 布局优化 | FX 图 | 插入/合并 `contiguous` | `NPU_PREFERRED_LAYOUTS` 表 | 25 ms，+1 节点 |
| Phase 3 Lowering | 优化后 FX 图 | NPUIR 指令流、常量表 | 拓扑序、`_RegRef` | 共 8 ms（含 Phase 4） |
| liveness | 指令流 | 区间表、`dead_after` | 读写索引 | 微秒级 |
| 线性扫描 | 区间表 | `reg_to_buf`、$M$ | `active`、`free_pool` | $O(N)$ |
| 调度 | 指令流 + 依赖 | 重排指令流 | 就绪集合 | $O(n \cdot \deg)$ |
| 执行 | `input_ids` | numpy 输出 | `regs` 字典 | 无图遍历、无属性查找 |

### 7.2 最小非平凡例子：一个简化 Transformer 块片段的手推

【推演】以下例子为本文自造，用来完整走一遍四个阶段。它包含 6 类逻辑算子——LayerNorm、Linear（Q/K/V 三投影与后续投影）、Attention、Add（残差）、Linear、GELU——并故意加入三类可优化节点：一个死节点、两个重复的 LayerNorm、一个标量恒等乘法。设隐藏维度 768、单头，序列长度 128。

**Phase 1：`torch.export` 捕获得到的 FX 图**（19 个 `call` 节点，权重 `W*`、`b*`、`w_ln`、`b_ln` 为常量表中的 placeholder，不计入节点数）

```text
n0  x      = placeholder                                   (输入)
n1  xn1    = aten.layer_norm(x, (768,), w_ln, b_ln, 1e-5)  # LayerNorm 第 1 次
n2  q      = aten.linear(xn1, Wq, bq)
n3  xn2    = aten.layer_norm(x, (768,), w_ln, b_ln, 1e-5)  # 重复：CSE 目标
n4  k      = aten.linear(xn2, Wk, bk)
n5  xn3    = aten.layer_norm(x, (768,), w_ln, b_ln, 1e-5)  # 重复：CSE 目标
n6  v      = aten.linear(xn3, Wv, bv)
n7  k_t    = aten.transpose(k, -2, -1)
n8  qk     = aten.matmul(q, k_t)
n9  scale  = aten.mul(0.0883883, 1.0)                      # 标量 ×1：常量折叠目标
n10 scores = aten.mul(qk, scale)
n11 probs  = aten.softmax(scores, dim=-1)
n12 attn   = aten.matmul(probs, v)
n13 proj   = aten.linear(attn, Wo, bo)
n14 res    = aten.add(x, proj)
n15 h1     = aten.linear(res, W1, b1)
n16 act    = aten.gelu(h1)
n17 h2     = aten.linear(act, W2, b2)
n18 out    = aten.add(res, h2)
n19 dbg    = aten.mul(x, 2.0)                              # 调试残留：DCE 目标
```

**Phase 2：六个 pass 逐个执行**

| Pass | 规则（论文出处） | 命中节点 | 动作 | 节点数 |
|---|---|---|---|---|
| 1. DCE（§4.3.1） | 从 `output` 反向可达性遍历 | n19 | 不可达，删除 | 19 → 18 |
| 2. CSE（§4.3.2） | `(target, args, kwargs)` 三元组哈希 | n3、n5（与 n1 相同） | n4 的参数 xn2→xn1，n6 的参数 xn3→xn1；删除 n3、n5 | 18 → 16 |
| 3. 常量折叠（§4.3.3） | 操作数全为 Python 标量 | n9 | 折叠为字面量 0.0883883；n10 变为 `mul(qk, 0.0883883)`；删除 n9 | 16 → 15 |
| 4. attention 融合（§4.3.4） | 从 matmul 向后匹配 [scale]→softmax→matmul，单消费者 | n8 → n10 → n11 → n12，并解包 n7 | 替换 n7、n8、n10、n11、n12 为 `npu_fused_sdpa(q, k, v)` | 15 → 11 |
| 5. 算子融合（§4.3.5） | `linear + relu/gelu/silu`、`mm + add` | n15、n16 | 替换为 `npu_fused_linear_gelu(res, W1, b1)`；n18 是 `add(res, linear 输出)`，不是裸 `mm + add`，不匹配 | 11 → 10 |
| 6. 布局优化（§4.3.6） | NPU 入口非连续则插 `contiguous`；合并连续两次 `contiguous` | 无 | 所有 NPU 输入都是 NPU 线性层输出或连续输入，不插入 | 10 → 10 |

第二轮 fixpoint：DCE 无不可达节点（n2 的 `q` 仍被 SDPA 使用，n4 的 `k` 被解包后仍作为 SDPA 输入），CSE 无重复，折叠无标量链，融合模式已全部替换，布局稳定——整轮无变化，停止。最终 10 个节点，缩减 $9/19 = 47.4\%$；明显高于 GPT-2 的 17.4%，因为这个片段刻意做成了融合密集的结构。

<div class="f13-figb">
<style>
.f13-figb{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:12px;line-height:1.45}
.f13-figb-title{font-weight:bold;font-size:14px;margin-bottom:4px;color:#222}
.f13-figb-lg{font-size:12px;color:#222;margin:4px 0 6px}
.f13-figb-sw{display:inline-block;width:14px;height:14px;vertical-align:-2px;margin:0 4px 0 10px;padding:0;border-radius:2px}
.f13-figb-sub{font-weight:bold;font-size:12px;margin:8px 0 4px;color:#222}
.f13-figb-scroll{overflow-x:auto}
.f13-figb-grid{display:grid;grid-template-columns:repeat(5,minmax(124px,1fr));gap:6px;min-width:660px}
.f13-figb-n{border:2px solid #b0bec5;background:#eceff1;border-radius:4px;padding:4px 6px;color:#222}
.f13-figb-n small{display:block;font-size:11px;color:#333}
.f13-figb-dce{border-color:#c62828;border-style:dashed;background:#ffcdd2;text-decoration:line-through}
.f13-figb-cse{border-color:#f9a825;background:#ffe082}
.f13-figb-cf{border-color:#6a1b9a;border-style:dashed;background:#e1bee7}
.f13-figb-attn{border-color:#1565c0;background:#e3f2fd}
.f13-figb-opf{border-color:#2e7d32;background:#c8e6c9}
.f13-figb-new{border-color:#1565c0;background:#bbdefb}
.f13-figb-newg{border-color:#2e7d32;background:#a5d6a7}
.f13-figb-flow{display:flex;flex-wrap:nowrap;align-items:center;gap:4px;min-width:660px;padding:6px 2px}
.f13-figb-item{border:2px solid #b0bec5;background:#eceff1;border-radius:4px;padding:4px 6px;white-space:nowrap;color:#222}
.f13-figb-grp{border:2px dashed #1565c0;border-radius:6px;padding:4px;display:flex;flex-direction:column;gap:3px;background:#fff}
.f13-figb-ar{color:#444;font-weight:bold;padding:0 2px}
.f13-figb-pass{display:grid;grid-template-columns:repeat(6,minmax(96px,1fr));gap:6px;min-width:660px;margin-top:4px}
.f13-figb-p{border:1px solid #b0bec5;background:#fff;border-radius:4px;padding:4px 6px;text-align:center;color:#222}
.f13-figb-p span{display:block;font-size:14px;font-weight:bold}
.f13-figb-note{font-size:12px;color:#222;margin-top:8px}
</style>
<div class="f13-figb-title">图 B（§7.2）：19 个 call 节点的 Transformer 片段经六个 pass 后的"命运图"——每个节点被哪个 pass 处理</div>
<div class="f13-figb-lg">图例：<span class="f13-figb-sw f13-figb-n" style="margin-left:0"></span>未改动（保留）<span class="f13-figb-sw f13-figb-dce"></span>DCE 删除（不可达）<span class="f13-figb-sw f13-figb-cse"></span>CSE 合并到 n1<span class="f13-figb-sw f13-figb-cf"></span>常量折叠<span class="f13-figb-sw f13-figb-attn"></span>attention 融合吸收（5 个 → 1 个）<span class="f13-figb-sw f13-figb-opf"></span>算子融合（2 个 → 1 个）<span class="f13-figb-sw f13-figb-new"></span>融合后新生成的节点</div>
<div class="f13-figb-sub">Phase 1 捕获的原始图（n1–n19 共 19 个 call 节点；n0 为输入 placeholder，不计入）</div>
<div class="f13-figb-scroll">
<div class="f13-figb-grid">
<div class="f13-figb-n"><b>n0 x</b> · placeholder<small>输入，不计入节点数</small></div>
<div class="f13-figb-n"><b>n1 xn1</b> · layer_norm(x)<small>保留；CSE 的"胜出者"</small></div>
<div class="f13-figb-n"><b>n2 q</b> · linear(xn1, Wq, bq)<small>保留</small></div>
<div class="f13-figb-n f13-figb-cse"><b>n3 xn2</b> · layer_norm(x)<small>CSE：与 n1 三元组相同 → 删除，n4 的参数改为 xn1</small></div>
<div class="f13-figb-n"><b>n4 k</b> · linear(xn2→xn1, Wk, bk)<small>保留</small></div>
<div class="f13-figb-n f13-figb-cse"><b>n5 xn3</b> · layer_norm(x)<small>CSE：与 n1 三元组相同 → 删除，n6 的参数改为 xn1</small></div>
<div class="f13-figb-n"><b>n6 v</b> · linear(xn3→xn1, Wv, bv)<small>保留</small></div>
<div class="f13-figb-n f13-figb-attn"><b>n7 k_t</b> · transpose(k)<small>attention 融合：转置解包后吸收（CPU 操作）</small></div>
<div class="f13-figb-n f13-figb-attn"><b>n8 qk</b> · matmul(q, k_t)<small>attention 融合吸收</small></div>
<div class="f13-figb-n f13-figb-cf"><b>n9 scale</b> · mul(0.0883883, 1.0)<small>常量折叠：操作数全为标量 → 字面量 0.0883883</small></div>
<div class="f13-figb-n f13-figb-attn"><b>n10 scores</b> · mul(qk, scale)<small>折叠后变为 mul(qk, 0.0883883)，再被 attention 融合吸收</small></div>
<div class="f13-figb-n f13-figb-attn"><b>n11 probs</b> · softmax(scores)<small>attention 融合吸收</small></div>
<div class="f13-figb-n f13-figb-attn"><b>n12 attn</b> · matmul(probs, v)<small>attention 融合吸收</small></div>
<div class="f13-figb-n"><b>n13 proj</b> · linear(attn, Wo, bo)<small>保留</small></div>
<div class="f13-figb-n"><b>n14 res</b> · add(x, proj)<small>保留</small></div>
<div class="f13-figb-n f13-figb-opf"><b>n15 h1</b> · linear(res, W1, b1)<small>算子融合：与 n16 合并为 linear+gelu</small></div>
<div class="f13-figb-n f13-figb-opf"><b>n16 act</b> · gelu(h1)<small>算子融合：与 n15 合并</small></div>
<div class="f13-figb-n"><b>n17 h2</b> · linear(act, W2, b2)<small>保留</small></div>
<div class="f13-figb-n"><b>n18 out</b> · add(res, h2)<small>保留；是 add(res, linear 输出) 而非裸 mm+add，不匹配融合</small></div>
<div class="f13-figb-n f13-figb-dce"><b>n19 dbg</b> · mul(x, 2.0)<small>DCE：从 output 反向不可达 → 删除</small></div>
</div>
</div>
<div class="f13-figb-sub">六个 pass 之后（最终 10 个节点；第二轮 fixpoint 无变化，停止）</div>
<div class="f13-figb-scroll">
<div class="f13-figb-flow">
<div class="f13-figb-item">n0 x</div><div class="f13-figb-ar">→</div>
<div class="f13-figb-item">n1 layer_norm</div><div class="f13-figb-ar">→</div>
<div class="f13-figb-grp"><div class="f13-figb-item">n2 q · linear</div><div class="f13-figb-item">n4 k · linear</div><div class="f13-figb-item">n6 v · linear</div></div><div class="f13-figb-ar">→</div>
<div class="f13-figb-item f13-figb-new">★ npu_fused_sdpa(q, k, v)<br><small>替代 n7、n8、n10、n11、n12</small></div><div class="f13-figb-ar">→</div>
<div class="f13-figb-item">n13 proj · linear</div><div class="f13-figb-ar">→</div>
<div class="f13-figb-item">n14 res · add</div><div class="f13-figb-ar">→</div>
<div class="f13-figb-item f13-figb-newg">★ npu_fused_linear_gelu(res, W1, b1)<br><small>替代 n15、n16</small></div><div class="f13-figb-ar">→</div>
<div class="f13-figb-item">n17 h2 · linear</div><div class="f13-figb-ar">→</div>
<div class="f13-figb-item">n18 out · add</div><div class="f13-figb-ar">→</div>
<div class="f13-figb-item">output</div>
</div>
</div>
<div class="f13-figb-sub">逐个 pass 的节点数变化（19 → 10）</div>
<div class="f13-figb-scroll">
<div class="f13-figb-pass">
<div class="f13-figb-p">1 DCE<span>19 → 18</span>删 n19</div>
<div class="f13-figb-p">2 CSE<span>18 → 16</span>删 n3、n5</div>
<div class="f13-figb-p">3 常量折叠<span>16 → 15</span>删 n9</div>
<div class="f13-figb-p">4 attention 融合<span>15 → 11</span>5 个 → 1 个</div>
<div class="f13-figb-p">5 算子融合<span>11 → 10</span>2 个 → 1 个</div>
<div class="f13-figb-p">6 布局优化<span>10 → 10</span>不插入</div>
</div>
</div>
<div class="f13-figb-note">看这张图要抓住的一点：DCE/CSE/常量折叠只各删掉 1–2 个节点，而 attention 融合一次吸收 5 个（含 CPU 侧的 transpose），是节点缩减与后续设备切换减少的主因；布局优化在本例不命中，因为它只在 NPU 入口非连续时才插入 contiguous。</div>
</div>

两个值得注意的细节：（a）`n7 k_t` 本身是 CPU 操作，被 attention 融合的转置解包吸收，这也是融合减少设备切换的一个来源；（b）论文 Table 10 中还有一个名为 "Device Constant" 的步骤（21 ms，+1 节点），它不在六个命名 pass 之列，论文未在正文描述其规则。

**Phase 3：Lowering 到带虚拟寄存器的 NPUIR**

设备路由规则（§4.4）：`call_module` 名称含 `_npu_linear_`、`_npu_fused_`、`_npu_mm_`、`_npu_addmm_` 的走 NPU，其余走 CPU。【推演】线性层与 matmul 需要先被改写为这些命名模块才能进入 NPU，论文未单独描述该改写步骤；LayerNorm、Add、Transpose、Softmax 按"其余走 CPU"处理。

```text
I0: cpu.aten.layer_norm            r1  = layer_norm(r0)             dev=CPU   dead_after: {}
I1: npu.module _npu_linear_q       r2  = linear(r1, Wq, bq)         dev=NPU   dead_after: {}
I2: npu.module _npu_linear_k       r3  = linear(r1, Wk, bk)         dev=NPU   dead_after: {}
I3: npu.module _npu_linear_v       r4  = linear(r1, Wv, bv)         dev=NPU   dead_after: {r1}
I4: npu.module _npu_fused_sdpa     r5  = sdpa(r2, r3, r4)           dev=NPU   dead_after: {r2, r3, r4}
I5: npu.module _npu_linear_o       r6  = linear(r5, Wo, bo)         dev=NPU   dead_after: {r5}
I6: cpu.aten.add                   r7  = add(r0, r6)                dev=CPU   dead_after: {r6}
I7: npu.module _npu_fused_linear_gelu r8 = linear_gelu(r7, W1, b1)  dev=NPU   dead_after: {}
I8: npu.module _npu_linear_2       r9  = linear(r8, W2, b2)         dev=NPU   dead_after: {r8}
I9: cpu.aten.add                   r10 = add(r7, r9)                dev=CPU   dead_after: {r0, r7, r9}  → output_reg = r10
```

参数冻结：每条指令的 `frozen_args` 中，张量引用被替换为 `_RegRef(r)`；`execute(regs)` 时逐个解析（Listing 7）。`r0` 是程序输入寄存器，`r10` 是输出寄存器。

**Phase 4a：liveness 区间**（指令下标 0–9）

| 寄存器 | 写入 | 读取 | 区间 $[s, e]$ | 含义 |
|---|---|---|---|---|
| r0 | 输入 | I0, I6, I9 | [0, 9] | 残差流，贯穿全程 |
| r1 | I0 | I1, I2, I3 | [0, 3] | LayerNorm 输出 |
| r2 | I1 | I4 | [1, 4] | q |
| r3 | I2 | I4 | [2, 4] | k |
| r4 | I3 | I4 | [3, 4] | v |
| r5 | I4 | I5 | [4, 5] | attention 输出 |
| r6 | I5 | I6 | [5, 6] | proj 输出 |
| r7 | I6 | I7, I9 | [6, 9] | 残差和 |
| r8 | I7 | I8 | [7, 8] | GELU 输出 |
| r9 | I8 | I9 | [8, 9] | FFN 输出 |
| r10 | I9 | 输出 | [9, 9] | 结果 |

**Phase 4b：线性扫描分配**（按 Algorithm 2 / Listing 8，严格不等式 `end < start` 才回收）

| 步 | 区间 | 回收（$e < s$） | 空闲池 | 分配 | 活跃列表（end, buf） | 结果 |
|---|---|---|---|---|---|---|
| 1 | r0 [0, 9] | 无 | 空 | 新建 B0 | (9,B0) | r0 → B0 |
| 2 | r1 [0, 3] | 无 | 空 | 新建 B1 | (9,B0),(3,B1) | r1 → B1 |
| 3 | r2 [1, 4] | 无 | 空 | 新建 B2 | (9,B0),(3,B1),(4,B2) | r2 → B2 |
| 4 | r3 [2, 4] | 无 | 空 | 新建 B3 | …,(4,B3) | r3 → B3 |
| 5 | r4 [3, 4] | 无（3<3 为假） | 空 | 新建 B4 | …,(4,B4) | r4 → B4 |
| 6 | r5 [4, 5] | B1（3<4） | [B1] | 复用 B1 | (9,B0),(4,B2),(4,B3),(4,B4),(5,B1) | r5 → B1 |
| 7 | r6 [5, 6] | B2、B3、B4（4<5） | [B2,B3,B4] | 复用 B2 | (9,B0),(5,B1),(6,B2) | r6 → B2 |
| 8 | r7 [6, 9] | B1（5<6） | [B3,B4,B1] | 复用 B3 | (9,B0),(6,B2),(9,B3) | r7 → B3 |
| 9 | r8 [7, 8] | B2（6<7） | [B4,B1,B2] | 复用 B4 | (9,B0),(9,B3),(8,B4) | r8 → B4 |
| 10 | r9 [8, 9] | 无（(8,B4) 的 8<8 为假） | [B1,B2] | 复用 B1 | (9,B0),(9,B3),(8,B4),(9,B1) | r9 → B1 |
| 11 | r10 [9, 9] | B4（8<9） | [B2,B4] | 复用 B2 | (9,B0),(9,B3),(9,B1),(9,B2) | r10 → B2 |

（说明：空闲池的顺序是"先回收的在前"，`pop(0)` 取队首；第 10 步的 B1 来自第 8 步回收 r1/LayerNorm 输出后剩下的槽。）

**结果**：11 个虚拟寄存器映射到 5 个物理缓冲区，$\rho_{\text{buf}} = 6/11 = 54.5\%$。各缓冲区的生命周期：

| 物理缓冲区 | 先后承载的寄存器与区间 | 说明 |
|---|---|---|
| B0 | r0 [0, 9] | 残差流独占，全程存活 |
| B1 | r1 [0, 3] → r5 [4, 5] → r9 [8, 9] | LayerNorm 输出 → attention 输出 → FFN 输出 |
| B2 | r2 [1, 4] → r6 [5, 6] → r10 [9, 9] | q → proj → 最终输出 |
| B3 | r3 [2, 4] → r7 [6, 9] | k → 残差和 |
| B4 | r4 [3, 4] → r8 [7, 8] | v → GELU 输出 |

**下界核对**【推导】：I4 执行瞬间存活的寄存器是 r0、r2、r3、r4，加上刚写入的 r5，共 5 个，因此任何分配都至少需要 5 个缓冲区；线性扫描恰好达到 5 个，本例最优。注意 B1 先后承载的张量尺寸差异很大（768 维 LayerNorm 输出、attention 输出、3072 维 FFN 输出），在按字节管理的片上内存中，这种"只看个数不看大小"的复用并不直接可用（§12 进一步讨论）。

<div class="f13-figc">
<style>
.f13-figc{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:12px;line-height:1.45}
.f13-figc-title{font-weight:bold;font-size:14px;margin-bottom:4px;color:#222}
.f13-figc-lg{font-size:12px;color:#222;margin:4px 0 6px}
.f13-figc-sw{display:inline-block;width:14px;height:14px;vertical-align:-2px;margin:0 4px 0 10px;padding:0;border:1px solid #999;border-radius:2px}
.f13-figc-sub{font-weight:bold;font-size:12px;margin:8px 0 4px;color:#222}
.f13-figc-scroll{overflow-x:auto}
.f13-figc-grid{display:grid;grid-template-columns:210px repeat(10,34px);gap:3px;min-width:580px}
.f13-figc-hd{height:24px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:bold;background:#fff;color:#222}
.f13-figc-lb{height:34px;display:flex;align-items:center;justify-content:flex-end;padding-right:8px;font-size:12px;color:#222}
.f13-figc-c{height:34px;display:flex;align-items:center;justify-content:center;font-size:12px;border:1px solid #cfd8dc;background:#eceff1;color:#222}
.f13-figc-live{background:#e3f2fd}
.f13-figc-w{background:#1565c0;color:#fff;font-weight:bold}
.f13-figc-r{background:#90caf9}
.f13-figc-R{background:#c8e6c9;border-color:#2e7d32;font-weight:bold}
.f13-figc-b{background:#ffe0b2;border-color:#ef6c00}
.f13-figc-steps{display:grid;grid-template-columns:repeat(4,minmax(160px,1fr));gap:6px;min-width:680px}
.f13-figc-s{border:2px solid #78909c;background:#fff;border-radius:4px;padding:4px 6px;color:#222}
.f13-figc-s b{font-size:12px}
.f13-figc-s small{display:block;font-size:11px;color:#333}
.f13-figc-s-reuse{border-color:#2e7d32;background:#c8e6c9}
.f13-figc-s-strict{border-color:#c62828;background:#ffcdd2}
.f13-figc-note{font-size:12px;color:#222;margin-top:8px}
</style>
<div class="f13-figc-title">图 C（§7.2 Phase 4a/4b）：11 个虚拟寄存器的 liveness 区间（横条）与线性扫描分配出的 5 个物理缓冲区（下半）</div>
<div class="f13-figc-lg">图例：<span class="f13-figc-sw f13-figc-w" style="margin-left:0"></span>W = 写入（区间起点 s）<span class="f13-figc-sw f13-figc-live"></span>存活中<span class="f13-figc-sw f13-figc-r"></span>r = 中间读取<span class="f13-figc-sw f13-figc-R"></span>R = 最后一次读取（区间终点 e）<span class="f13-figc-sw f13-figc-b"></span>物理缓冲区被占用（格内为所承载的 vreg）<span class="f13-figc-sw f13-figc-c"></span>空/不存活</div>
<div class="f13-figc-sub">Phase 4a：liveness 区间（列为指令下标 I0–I9）</div>
<div class="f13-figc-scroll">
<div class="f13-figc-grid">
<div class="f13-figc-hd"></div><div class="f13-figc-hd">I0</div><div class="f13-figc-hd">I1</div><div class="f13-figc-hd">I2</div><div class="f13-figc-hd">I3</div><div class="f13-figc-hd">I4</div><div class="f13-figc-hd">I5</div><div class="f13-figc-hd">I6</div><div class="f13-figc-hd">I7</div><div class="f13-figc-hd">I8</div><div class="f13-figc-hd">I9</div>
<div class="f13-figc-lb">r0 输入 · [0, 9] 残差流</div><div class="f13-figc-c f13-figc-r">r</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-r">r</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-R">R</div>
<div class="f13-figc-lb">r1 LN 输出 · [0, 3]</div><div class="f13-figc-c f13-figc-w">W</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-R">R</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div>
<div class="f13-figc-lb">r2 q · [1, 4]</div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-w">W</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-R">R</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div>
<div class="f13-figc-lb">r3 k · [2, 4]</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-w">W</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-R">R</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div>
<div class="f13-figc-lb">r4 v · [3, 4]</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-w">W</div><div class="f13-figc-c f13-figc-R">R</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div>
<div class="f13-figc-lb">r5 attn 输出 · [4, 5]</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-w">W</div><div class="f13-figc-c f13-figc-R">R</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div>
<div class="f13-figc-lb">r6 proj 输出 · [5, 6]</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-w">W</div><div class="f13-figc-c f13-figc-R">R</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div>
<div class="f13-figc-lb">r7 残差和 · [6, 9]</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-w">W</div><div class="f13-figc-c f13-figc-r">r</div><div class="f13-figc-c f13-figc-live">·</div><div class="f13-figc-c f13-figc-R">R</div>
<div class="f13-figc-lb">r8 GELU 输出 · [7, 8]</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-w">W</div><div class="f13-figc-c f13-figc-R">R</div><div class="f13-figc-c"></div>
<div class="f13-figc-lb">r9 FFN 输出 · [8, 9]</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-w">W</div><div class="f13-figc-c f13-figc-R">R</div>
<div class="f13-figc-lb">r10 输出 · [9, 9]</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-w">W</div>
</div>
</div>
<div class="f13-figc-sub">Phase 4b：5 个物理缓冲区各自在哪个指令区间承载哪个 vreg（同一列最多 5 格同时被占，I4 处恰好满员）</div>
<div class="f13-figc-scroll">
<div class="f13-figc-grid">
<div class="f13-figc-hd"></div><div class="f13-figc-hd">I0</div><div class="f13-figc-hd">I1</div><div class="f13-figc-hd">I2</div><div class="f13-figc-hd">I3</div><div class="f13-figc-hd">I4</div><div class="f13-figc-hd">I5</div><div class="f13-figc-hd">I6</div><div class="f13-figc-hd">I7</div><div class="f13-figc-hd">I8</div><div class="f13-figc-hd">I9</div>
<div class="f13-figc-lb">B0 · r0 独占（全程）</div><div class="f13-figc-c f13-figc-b">r0</div><div class="f13-figc-c f13-figc-b">r0</div><div class="f13-figc-c f13-figc-b">r0</div><div class="f13-figc-c f13-figc-b">r0</div><div class="f13-figc-c f13-figc-b">r0</div><div class="f13-figc-c f13-figc-b">r0</div><div class="f13-figc-c f13-figc-b">r0</div><div class="f13-figc-c f13-figc-b">r0</div><div class="f13-figc-c f13-figc-b">r0</div><div class="f13-figc-c f13-figc-b">r0</div>
<div class="f13-figc-lb">B1 · r1 → r5 → r9</div><div class="f13-figc-c f13-figc-b">r1</div><div class="f13-figc-c f13-figc-b">r1</div><div class="f13-figc-c f13-figc-b">r1</div><div class="f13-figc-c f13-figc-b">r1</div><div class="f13-figc-c f13-figc-b">r5</div><div class="f13-figc-c f13-figc-b">r5</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-b">r9</div><div class="f13-figc-c f13-figc-b">r9</div>
<div class="f13-figc-lb">B2 · r2 → r6 → r10</div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-b">r2</div><div class="f13-figc-c f13-figc-b">r2</div><div class="f13-figc-c f13-figc-b">r2</div><div class="f13-figc-c f13-figc-b">r2</div><div class="f13-figc-c f13-figc-b">r6</div><div class="f13-figc-c f13-figc-b">r6</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-b">r10</div>
<div class="f13-figc-lb">B3 · r3 → r7</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-b">r3</div><div class="f13-figc-c f13-figc-b">r3</div><div class="f13-figc-c f13-figc-b">r3</div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-b">r7</div><div class="f13-figc-c f13-figc-b">r7</div><div class="f13-figc-c f13-figc-b">r7</div><div class="f13-figc-c f13-figc-b">r7</div>
<div class="f13-figc-lb">B4 · r4 → r8</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-b">r4</div><div class="f13-figc-c f13-figc-b">r4</div><div class="f13-figc-c"></div><div class="f13-figc-c"></div><div class="f13-figc-c f13-figc-b">r8</div><div class="f13-figc-c f13-figc-b">r8</div><div class="f13-figc-c"></div>
</div>
</div>
<div class="f13-figc-sub">Phase 4b：线性扫描的 11 步（按区间起点排序；只有 e &lt; s 的严格不等式才回收空闲槽）</div>
<div class="f13-figc-scroll">
<div class="f13-figc-steps">
<div class="f13-figc-s"><b>步 1 · r0 [0, 9]</b><small>回收：无 · 空闲池空</small><small>→ 新建 B0</small></div>
<div class="f13-figc-s"><b>步 2 · r1 [0, 3]</b><small>回收：无 · 空闲池空</small><small>→ 新建 B1</small></div>
<div class="f13-figc-s"><b>步 3 · r2 [1, 4]</b><small>回收：无 · 空闲池空</small><small>→ 新建 B2</small></div>
<div class="f13-figc-s"><b>步 4 · r3 [2, 4]</b><small>回收：无 · 空闲池空</small><small>→ 新建 B3</small></div>
<div class="f13-figc-s f13-figc-s-strict"><b>步 5 · r4 [3, 4]</b><small>回收：无（r1 的 3 &lt; 3 为假）</small><small>→ 新建 B4（保守不复用）</small></div>
<div class="f13-figc-s f13-figc-s-reuse"><b>步 6 · r5 [4, 5]</b><small>回收：B1（3 &lt; 4）· 池 [B1]</small><small>→ 复用 B1</small></div>
<div class="f13-figc-s f13-figc-s-reuse"><b>步 7 · r6 [5, 6]</b><small>回收：B2、B3、B4（4 &lt; 5）</small><small>→ 复用队首 B2</small></div>
<div class="f13-figc-s f13-figc-s-reuse"><b>步 8 · r7 [6, 9]</b><small>回收：B1（5 &lt; 6）· 池 [B3, B4, B1]</small><small>→ 复用队首 B3</small></div>
<div class="f13-figc-s f13-figc-s-reuse"><b>步 9 · r8 [7, 8]</b><small>回收：B2（6 &lt; 7）· 池 [B4, B1, B2]</small><small>→ 复用队首 B4</small></div>
<div class="f13-figc-s f13-figc-s-strict"><b>步 10 · r9 [8, 9]</b><small>回收：无（r8 的 8 &lt; 8 为假，B4 不可用）· 池 [B1, B2]</small><small>→ 复用队首 B1</small></div>
<div class="f13-figc-s f13-figc-s-reuse"><b>步 11 · r10 [9, 9]</b><small>回收：B4（8 &lt; 9）· 池 [B2, B4]</small><small>→ 复用队首 B2</small></div>
</div>
</div>
<div class="f13-figc-note">看这张图要抓住的一点：I4 这一刻 r0、r2、r3、r4 与刚写入的 r5 同时存活，任何分配都至少需要 5 个缓冲区——线性扫描恰好达到这个下界（11 → 5，ρ = 6/11 = 54.5%）。但 B1 先后装过 768 维的 LayerNorm 输出、attention 输出和 3072 维的 FFN 输出，"只看个数不看字节数"的复用在片上 SRAM 上不能直接照搬。</div>
</div>

**Phase 4c：设备亲和调度**

自然顺序的设备序列为 `C N N N N N C N N C`，切换 4 次（I0→I1、I5→I6、I6→I7、I8→I9）。依赖关系上，I1–I3 依赖 I0，I4 依赖 I1–I3，I5 依赖 I4，I6 依赖 I0 与 I5，I7 依赖 I6，I8 依赖 I7，I9 依赖 I7 与 I8——除 I1–I3 可互换外是一条链。因此 4 次切换是下界，调度器无法再改进。【推导】对比融合前（Phase 2 第 3 步之后）的 15 节点图：设备序列 `C N N N C N C C N N C N C N C`，切换 10 次。也就是说，本例中切换次数从 10 降到 4 靠的是融合（吸收 transpose、scale、softmax），而不是调度；调度只有在存在独立分支时才有用。若模型还在 I1 与 I2 之间自然顺序下放了一个独立的 CPU 操作（例如 RoPE 的 `aten.arange` 位置计算），序列变成 `C N C N N N C N N C`，切换 6 次；贪心调度会把这个 CPU 操作推迟到 NPU 段之后，恢复到 4 次——这才是 Table 21 中调度器发挥作用的典型场景。

**Phase 4d：执行**（Listing 9）：`regs = dict(constants)`；`regs[r0] = to_tensor(input_ids)`；按序执行 I0–I9，每条指令结束后按 `dead_after` 弹出寄存器；返回 `regs[r10]`。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：手推展示了三件事——（1）六个 pass 各自命中哪类节点，attention 融合一次吸收五个节点；（2）线性扫描在同一指令"读旧写新"时因严格不等式不复用，是保守但正确的；（3）设备切换的减少主要来自融合，调度器只在有独立分支时才能进一步压缩。</div>

## 8. 深入工程实现

> 论文没有公开代码仓库，本节所有函数名、类名与行号均来自论文正文 Listing 1–9；未读取任何官方源码。标注【建议】的内容是本文给出的实现建议，不是论文内容。

### 8.1 九维工程分析

| 维度 | 论文实现（出处） | 评注 |
|---|---|---|
| **数据布局** | Intel AI Boost NPU 在连续或 channels-last（NHWC）张量上效率最高；`FXLayoutOptimizationPass` 查静态表 `NPU_PREFERRED_LAYOUTS`，在检测到非连续张量处插入显式 `.contiguous()` 或 `.contiguous(memory_format=torch.channels_last)`（式 12，§4.3.6）；只在"嵌入层之后、第一个 NPU 算子之前"等最少位置插入；合并连续两次 `contiguous()` | 面向 Transformer 时布局问题主要是 transpose/permute 留下的非连续；Table 14 显示去掉布局优化反而使代价分数从 8.64 降到 8.62——代价模型看不见布局收益，只看见多了一个节点 |
| **循环结构** | 没有 tile 级循环；计算全部交给 NNFactory 已编译的 matmul/激活内核 | 本文不涉及循环分块、行级 Tile；对 CNN/AIISP 场景需要补充（§12） |
| **内存层次** | 两级：主机共享 LPDDR5（72.7 GB）与 NPU 内部缓冲；权重进入常量表，中间张量进入 `regs` 字典 | 物理缓冲区是逻辑槽位，不是字节地址；没有片上 SRAM 容量约束建模 |
| **数据搬运** | 每次 CPU↔NPU 切换视为一次搬运，论文估计 0.3–0.8 ms/次（§4.5.3） | 这个常数与实测延迟不自洽（§10.3）；片上集成 NPU 的切换代价更接近驱动提交的几十微秒量级【假设】 |
| **数据复用** | 线性扫描缓冲区复用，30–48% 缩减（Table 16）；tied weights 共享同一物理缓冲区（§4.2.1） | 复用基于区间重叠，不考虑尺寸；对带宽型复用（同一数据被多个算子读取）没有专门处理 |
| **调度** | 依赖图上的贪心设备亲和拓扑排序（§4.5.3）；执行顺序编译期固定 | 无最优性证明；对链式依赖无效 |
| **并行** | 无显式并行；NNFactory 图内部并行由库处理 | 多 stream、DMA 与计算重叠均未涉及 |
| **编译实现** | Python 原生 FX pass，`FXPassBase.run(gm) -> bool`，fixpoint 2 轮；`NPUIROp` 用 `__slots__` 存 10 个字段；autotuner 网格搜索，代价模型评估，不跑硬件，每模型 < 200 ms（§4.7） | 捕获占编译时间 78.4%，FORGE-UGC 自身仅 216 ms（Figure 3）；pass 复杂度与层数线性相关而与参数量无关（Table 11：Granite-350M 与 Qwen2-0.5B 同为 24 层，耗时 382/396 ms） |
| **正确性** | 图 pass 在 fp16 下语义保持（Table 6 的 PPL 前后一致）；8B 模型的 int8 权重量化在 NNFactory 分发层引入小误差；CSE 只合并 `(target, args, kwargs)` 完全相同的节点；attention 融合要求单消费者 | 风险点：按名称子串路由设备（`'_npu_linear_' in str(node.target)`）很脆弱；`suppress_errors=True` 会掩盖追踪期警告 |

### 8.2 关键数据结构与调用链（论文 Listing 1–9）

```text
调用链
compile(model, x)
 ├─ trace_to_fx(model, x)                      Listing 1   → (graph_module, ExportedProgram)
 ├─ wrap_exported_for_npu(...)                 Listing 2   → tied_map（张量身份匹配）
 ├─ run_fx_passes(gm, passes, rounds=2)        式 (3)
 │    ├─ FXDCEPass.run(gm)                     Listing 3   反向 BFS → erase_node
 │    ├─ FXCSEPass.run(gm) + _fx_node_key      Listing 4   hash-consing → replace_all_uses_with
 │    ├─ FXConstantFoldingPass.run(gm)         式 (7)      标量恒等折叠
 │    ├─ FXAttentionFusionPass._match_attention_pattern / _unwrap_transpose   Listing 5
 │    ├─ FXOperatorFusionPass → _run_npu_fused_op(x, w, b, act, op_id)         Listing 6   NNFactory 构图、compile、缓存
 │    └─ FXLayoutOptimizationPass.run(gm)      式 (12)
 ├─ NPUIRLowering._lower_node(node)            Listing 7   → NPUIROp(op_id, opcode, output_reg, input_regs, device, op_type, target, frozen_args, frozen_kwargs, _name)
 ├─ LivenessAnalyzer → lifetimes, dead_after   式 (14)
 ├─ BufferAllocator.allocate(lifetimes, pinned) Listing 8 / Algorithm 2 → (reg_to_buf, next_buf)
 ├─ InstructionScheduler → π(I)               式 (16)(17)
 └─ CompiledNPUExecutor(ops, constants, dead_map, input_reg, output_reg)   Listing 9
      execute(input_ids): regs = dict(constants); regs[input_reg] = ...; for op in ops: result = op.execute(regs); regs[op.output_reg] = result; pop dead; return regs[output_reg]
```

### 8.3 教学级参考实现（Python，【建议】）

以下实现严格对照 Listing 8 与式 (14)，可直接用 §7.2 的例子验证结果（11 → 5）：

```python
def liveness(ops):
    """ops: list of dict(output_reg, input_regs). 返回 {reg: (start, end)} 与 dead_after."""
    life, dead_after = {}, {}
    for idx, op in enumerate(ops):
        r_out = op["output_reg"]
        if r_out >= 0 and r_out not in life:
            life[r_out] = [idx, idx]            # 首次写
        for r in op["input_regs"]:
            if r in life:
                life[r][1] = idx                # 最后一次读
                dead_after.setdefault(idx, []).append(r)
    return {r: tuple(v) for r, v in life.items()}, dead_after

def linear_scan_allocate(lifetimes, pinned=frozenset()):
    """lifetimes: {reg: (start, end)}. 严格按 Listing 8：end < start 才回收。"""
    order = sorted(lifetimes, key=lambda r: lifetimes[r][0])
    reg_to_buf, free_bufs, active = {}, [], []
    next_buf = 0
    for reg in order:
        start, end = lifetimes[reg]
        alive, freed = [], []
        for end_t, buf in active:
            (freed if end_t < start else alive).append((end_t, buf))
        active = alive
        free_bufs.extend(b for _, b in freed)
        if reg in pinned or not free_bufs:
            buf = next_buf; next_buf += 1
        else:
            buf = free_bufs.pop(0)
        reg_to_buf[reg] = buf
        active.append((end, buf))
    return reg_to_buf, next_buf
```

生产级实现与教学实现的差别：【建议】生产级需要（1）尺寸感知——按字节大小分桶后在桶内线性扫描，或采用 first-fit 的尺寸感知变体；（2）`pinned` 集合用于权重与输入等全程存活者；（3）对多输出指令（如 `split`）的支持——论文的 `NPUIROp` 只有一个 `output_reg`；（4）把 `dead_after` 的释放从 Python 字典操作换成真正的内存池释放，否则"缓冲区"只是引用计数。

### 8.4 如何阅读与复现

【建议】复现顺序：（1）先只做 Phase 1，用 `torch.export.export(model, (x,))` 导出一个 GPT-2 块，打印 FX 图，确认 attention 链的形状；（2）实现 DCE、CSE、常量折叠并统计节点变化，与 Table 10 的"0 个"对照——小模型上这三个 pass 本就几乎无命中；（3）实现 `_match_attention_pattern`，用 `node.users` 检查单消费者；（4）安装 `intel-npu-acceleration-library`，用 `NNFactory` 复现 Listing 6 的 `matmul + eltwise_add + gelu`；（5）最后做 liveness、线性扫描与调度，用 §7.2 的表逐行核对。论文未给出复现脚本，Table 25 的原始数据只能用于对照量级。

## 9. 性能模型与收益来源

### 9.1 理想模型与成立条件

沿用指南的两个基本式：

$$T_{\text{compute}} = \frac{F}{P_{\text{effective}}}, \qquad T_{\text{memory}} = \frac{Q}{BW_{\text{effective}}}$$

$F$ 是一次前向的浮点运算数，$P_{\text{effective}}$ 是 NPU 的有效算力；$Q$ 是必须从 DDR 读取或写入的字节数，$BW_{\text{effective}}$ 是有效带宽。完全串行时 $T \approx T_{\text{compute}} + T_{\text{memory}}$；理想充分重叠时 $T \approx \max(\cdot)$。真实执行还要加上每次分发的驱动提交与同步、依赖等待、共享带宽争用。这两个式子给出的是**下界**，不能当作实测延迟。

### 9.2 用 Roofline 核对论文延迟量级【推演】

**假设**（论文未给出这些细节，全部为本文设定）：Table 7 的延迟对应一次 128 token 的完整前向（论文描述为"从输入张量到输出 logits"）；$F \approx 2 \cdot N_{\text{param}} \cdot T$；Intel AI Boost NPU 标称 11 TOPS INT8，fp16 吞吐按不超过一半（5.5 TFLOPS）估计；共享 LPDDR5 有效带宽取 60 GB/s；权重每次前向读一遍（fp16 2 字节/参数，8B 模型为 int8 1 字节/参数）；中间激活相对权重可忽略。

| 模型（Table 3 参数量） | $F$（GFLOP） | $T_{\text{compute}}$@11 TOPS | $T_{\text{compute}}$@5.5 TFLOPS | 权重字节 | $T_{\text{memory}}$@60 GB/s | 实测（Table 7） |
|---|---|---|---|---|---|---|
| GPT-2 125M（124M） | 31.7 | 2.9 ms | 5.8 ms | 248 MB | 4.1 ms | 6.82 ms |
| Llama-3.2-1B（1.0B） | 256 | 23.3 ms | 46.5 ms | 2.0 GB | 33 ms | 18.24 ms |
| LFM2-2.6B（2.6B） | 666 | 60.5 ms | 121 ms | 5.2 GB | 87 ms | 31.56 ms |
| Llama-3.1-8B（8.0B） | 2048 | 186 ms | 372 ms | 8 GB（int8） | 133 ms | 62.48 ms |

【推演】GPT-2 的实测 6.82 ms 落在理想下界（4.1–5.8 ms）之上，是自洽的。但从 1B 模型开始，实测延迟**低于按标称峰值算出的计算下界**：1B 低 22%，2.6B 低 48%，8B 只有下界的三分之一。即便把 fp16 吞吐按 INT8 的满额计算，8B 的 186 ms 下界仍是实测值的三倍。这不是"优化好"能解释的——任何调度都无法让硬件超过峰值。可能的解释有四种，论文均未说明：（a）Table 7 测量的并非完整 128 token 前向，而是单个 token 的解码或仅 NPU 分发部分；（b）相当比例的计算落在 CPU 上（但 24 核 Core Ultra 9 的 fp16 算力远不足以在 62 ms 内完成 2 TFLOP）；（c）工作站中的 RTX PRO 5000 Blackwell 参与了计算（论文未提及）；（d）NPU 的实际 fp16 吞吐远高于"11 TOPS INT8"的标称值。此外，若按 §6.3 所述"128 token 输入 + 64 token 生成"测量，64 步解码每步至少重读 8 GB 权重，仅 DDR 时间就超过 8 s，与 62 ms 相差两个数量级，因此 Table 7 几乎可以肯定**不含**自回归生成。这一节的目的不是否定论文，而是指出：在引用其延迟数字之前，必须先用 E0 实验（§13）确认测量口径。

### 9.3 收益来源的因果链

【原文 + 推导】论文把延迟收益归因于四个机制（§9.1）：attention 融合消除 14.6–21.9% 的节点、算子融合把 linear+激活合成一次分发、调度减少 42–65% 的切换、缓冲区分配降低峰值内存。用消融数据拆分（Table 15、Table 21）：

| 机制 | 消融口径 | 8B 模型 | GPT-2 |
|---|---|---|---|
| attention 融合 | 关闭后延迟从 62.48 升至 88.72 ms | 29.6% | 16.6% |
| 指令调度 | 关闭后切换 93 → 264 | 11.2% | 4.2% |
| 总收益（对 OpenVINO） | 91.37 → 62.48 ms | 31.6% | 19.3% |

两项消融之和（40.8%）超过总收益（31.6%），说明它们的效果**重叠**而非可加：attention 融合吸收了 transpose、scale、softmax 这些 CPU 操作，本身就在减少切换；调度器再处理剩下的独立分支。这与论文"乘法而非加法"的说法一致，但也意味着不能把消融百分比直接累加。

**切换单价的矛盾**【推演】：Table 21 称 8B 模型切换从 264 降到 93，即消除 171 次；按 §4.5.3 的 0.3–0.8 ms/次，应消除 51–137 ms，但该模型端到端延迟只有 62.48 ms，对 OpenVINO 的总改进也只有 28.89 ms。反过来用 Table 21 的"调度贡献 11.2%"推算：若 11.2% 以关闭调度的延迟为基准，则 $T_{\text{wo}} = 62.48 / (1 - 0.112) = 70.4$ ms，节省 7.9 ms，折合每次切换约 46 µs；若以开启调度后的延迟为基准，节省 7.0 ms，折合约 41 µs。两种算法都指向**几十微秒**而非几百微秒。对片上集成、与 CPU 共享内存的 NPU 来说，几十微秒的驱动提交与同步开销也更符合直觉；0.3–0.8 ms 更像 PCIe 独立加速卡的搬运代价。这一常数直接决定了"调度值不值得做"的判断，§12 会据此调整迁移优先级。

**能耗**【原文 §7.7】：$E = P_{\text{mean}} \cdot T$，FORGE-UGC、OpenVINO、ONNX Runtime 的平均功率分别为 10.2、11.8、12.1 W（RAPL 读取"CPU + NPU 子系统"），所以能耗降幅（30.2–40.9%）大于延迟降幅（18.2–35.7%）。用 GPT-2 核对：$10.2\,\text{W} \times 6.82\,\text{ms} = 69.6\,\text{mJ}$，与 Table 9 一致。需要注意功率按框架取常数，忽略了大模型与小模型的功率差异。

**DDR 字节**【推演】：按权重读取一次估算，GPT-2 每次前向约 248 MB，8B 约 8 GB；中间激活在 128 token 下每层仅数 MB，可忽略。因此本文场景的 DDR 流量由权重主导，缓冲区复用（减少的是中间张量的**个数**）对 DDR 字节影响很小，它的意义在峰值内存与分配抖动。这与端侧 Tile 级编译的场景不同——那里激活重读才是 DDR 流量大头（§12）。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：论文的收益链是"融合减少分发与中间张量 → 调度减少切换 → 执行器消除运行时开销"。但用 Roofline 核对发现 1B 以上模型的实测延迟低于标称算力的计算下界，切换单价也与自身数据相差十倍。引用其数字前必须先核实测量口径。</div>

<div class="f13-figd">
<style>
.f13-figd{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:12px;line-height:1.45;overflow-x:auto}
.f13-figd-title{font-weight:bold;font-size:14px;margin-bottom:4px;color:#222}
.f13-figd-lg{font-size:12px;color:#222;margin:4px 0 6px}
.f13-figd-sw{display:inline-block;width:14px;height:14px;vertical-align:-2px;margin:0 4px 0 10px;padding:0;border:1px solid #999;border-radius:2px}
.f13-figd-note{font-size:12px;color:#222;margin-top:6px}
</style>
<div class="f13-figd-title">图 D（§9）：FORGE-UGC 相对基线的收益幅度——百分比类指标（左）与编译加速比（右），数字取 §10.3 复核后的口径</div>
<div class="f13-figd-lg">图例：<span class="f13-figd-sw" style="margin-left:0;background:#90caf9;border-color:#1565c0"></span>相对基线的降幅区间（六/四个模型的最小–最大）<span class="f13-figd-sw" style="background:#a5d6a7;border-color:#2e7d32"></span>编译加速比区间（倍）<span class="f13-figd-sw" style="background:#ffe082;border-color:#f9a825"></span>摘要/正文常用的概括区间</div>
<svg viewBox="0 0 680 300" style="width:100%;max-width:680px" xmlns="http://www.w3.org/2000/svg">
<rect x="0" y="0" width="680" height="300" fill="#ffffff" stroke="#e0e0e0"/>
<text x="150" y="18" font-size="13" font-weight="bold" fill="#222">相对基线的降幅（%）</text>
<text x="470" y="18" font-size="13" font-weight="bold" fill="#222">编译加速比（×）</text>
<line x1="190" y1="26" x2="190" y2="186" stroke="#e0e0e0"/><line x1="230" y1="26" x2="230" y2="186" stroke="#e0e0e0"/><line x1="270" y1="26" x2="270" y2="186" stroke="#e0e0e0"/><line x1="310" y1="26" x2="310" y2="186" stroke="#e0e0e0"/><line x1="350" y1="26" x2="350" y2="186" stroke="#e0e0e0"/><line x1="390" y1="26" x2="390" y2="186" stroke="#e0e0e0"/><line x1="430" y1="26" x2="430" y2="186" stroke="#e0e0e0"/>
<line x1="150" y1="186" x2="440" y2="186" stroke="#555"/>
<text x="150" y="202" font-size="11" fill="#222" text-anchor="middle">0</text><text x="190" y="202" font-size="11" fill="#222" text-anchor="middle">10</text><text x="230" y="202" font-size="11" fill="#222" text-anchor="middle">20</text><text x="270" y="202" font-size="11" fill="#222" text-anchor="middle">30</text><text x="310" y="202" font-size="11" fill="#222" text-anchor="middle">40</text><text x="350" y="202" font-size="11" fill="#222" text-anchor="middle">50</text><text x="390" y="202" font-size="11" fill="#222" text-anchor="middle">60</text><text x="430" y="202" font-size="11" fill="#222" text-anchor="middle">70%</text>
<text x="146" y="50" font-size="11" fill="#222" text-anchor="end">延迟降幅 · 对 OpenVINO（Table 7 复算）</text>
<rect x="227.2" y="38" width="49.2" height="18" fill="#90caf9" stroke="#1565c0"/><circle cx="227.2" cy="47" r="3" fill="#1565c0"/><circle cx="276.4" cy="47" r="3" fill="#1565c0"/>
<text x="284" y="51" font-size="11" font-weight="bold" fill="#222">19.3–31.6%</text>
<text x="152" y="68" font-size="10" fill="#444">GPT-2 19.3% → 8B 31.6%（§9.3 消融表）</text>
<text x="146" y="88" font-size="11" fill="#222" text-anchor="end">延迟降幅 · 对 ONNX Runtime（Table 7 复算）</text>
<rect x="251.2" y="76" width="43.2" height="18" fill="#90caf9" stroke="#1565c0"/><circle cx="251.2" cy="85" r="3" fill="#1565c0"/><circle cx="294.4" cy="85" r="3" fill="#1565c0"/>
<text x="302" y="89" font-size="11" font-weight="bold" fill="#222">25.3–36.1%</text>
<text x="152" y="106" font-size="10" fill="#444">GPT-2 25.3% → 8B 36.1%</text>
<text x="146" y="126" font-size="11" fill="#222" text-anchor="end">物理缓冲区缩减（Table 16，M/N ≈ 0.52–0.70）</text>
<rect x="273.2" y="114" width="68" height="18" fill="#90caf9" stroke="#1565c0"/><circle cx="273.2" cy="123" r="3" fill="#1565c0"/><circle cx="341.2" cy="123" r="3" fill="#1565c0"/>
<text x="349" y="127" font-size="11" font-weight="bold" fill="#222">30.8–47.8%</text>
<text x="152" y="144" font-size="10" fill="#444">GPT-2 34.5%（333→218）· 8B 47.8%（896→468）</text>
<text x="146" y="164" font-size="11" fill="#222" text-anchor="end">NPU–CPU 设备切换缩减（Table 21 复算）</text>
<rect x="317.6" y="152" width="91.6" height="18" fill="#90caf9" stroke="#1565c0"/><circle cx="317.6" cy="161" r="3" fill="#1565c0"/><circle cx="409.2" cy="161" r="3" fill="#1565c0"/>
<text x="417" y="165" font-size="11" font-weight="bold" fill="#222">41.9–64.8%</text>
<text x="152" y="182" font-size="10" fill="#444">GPT-2 41.9%（86→50）· 8B 64.8%（264→93）</text>
<line x1="510" y1="26" x2="510" y2="186" stroke="#e0e0e0"/><line x1="550" y1="26" x2="550" y2="186" stroke="#e0e0e0"/><line x1="590" y1="26" x2="590" y2="186" stroke="#e0e0e0"/><line x1="630" y1="26" x2="630" y2="186" stroke="#e0e0e0"/>
<line x1="470" y1="186" x2="675" y2="186" stroke="#555"/>
<text x="470" y="202" font-size="11" fill="#222" text-anchor="middle">0</text><text x="510" y="202" font-size="11" fill="#222" text-anchor="middle">2</text><text x="550" y="202" font-size="11" fill="#222" text-anchor="middle">4</text><text x="590" y="202" font-size="11" fill="#222" text-anchor="middle">6</text><text x="630" y="202" font-size="11" fill="#222" text-anchor="middle">8</text><text x="672" y="202" font-size="11" fill="#222" text-anchor="middle">10×</text>
<text x="466" y="50" font-size="11" fill="#222" text-anchor="end">编译加速 · 对 OpenVINO</text>
<rect x="603.8" y="38" width="40.2" height="18" fill="#a5d6a7" stroke="#2e7d32"/><circle cx="603.8" cy="47" r="3" fill="#2e7d32"/><circle cx="644" cy="47" r="3" fill="#2e7d32"/>
<text x="598" y="51" font-size="11" font-weight="bold" fill="#222" text-anchor="end">6.69–8.70×</text>
<text x="472" y="68" font-size="10" fill="#444">Table 4 复算（论文报 6.9–8.7×）</text>
<text x="466" y="88" font-size="11" fill="#222" text-anchor="end">编译加速 · 对 ONNX Runtime</text>
<rect x="611.6" y="76" width="43.4" height="18" fill="#a5d6a7" stroke="#2e7d32"/><circle cx="611.6" cy="85" r="3" fill="#2e7d32"/><circle cx="655" cy="85" r="3" fill="#2e7d32"/>
<text x="606" y="89" font-size="11" font-weight="bold" fill="#222" text-anchor="end">7.08–9.25×</text>
<text x="472" y="106" font-size="10" fill="#444">Table 4 复算（论文报 7.3–9.2×）</text>
<text x="472" y="126" font-size="10" fill="#444">FORGE 编译时间 1.00–6.72 s；其中 78.4% 是 torch.export 捕获</text>
<text x="472" y="144" font-size="10" fill="#444">编译时间均值降 86.7%、延迟均值降 26.1%（Table 20）</text>
<text x="472" y="164" font-size="10" fill="#444">能耗降 30.2–40.9%（Table 9，功率 10.2 vs 11.8 / 12.1 W）</text>
<text x="10" y="226" font-size="11" fill="#222">• 幅度最大的两项——缓冲区缩减（30.8–47.8%）与切换缩减（41.9–64.8%）——并不等于延迟收益：缓冲区复用减少的是中间张量个数而非 DDR 字节，切换减少对延迟的实测贡献只有 4.2–11.2%（Table 21）。</text>
<text x="10" y="244" font-size="11" fill="#222">• 延迟收益的主体来自 attention 融合（16.6–29.6%）与算子融合；两项消融之和（8B：29.6% + 11.2%）超过总收益 31.6%，说明效果重叠、不可相加（§9.3）。</text>
<text x="10" y="262" font-size="11" fill="#222">• 编译加速 6.69–8.70× 之外仍有一个瓶颈：FORGE 的编译时间里 78.4% 是 torch.export 捕获（GPT-2：773.5 ms），六个 pass + Lowering 合计只有 216 ms，继续提速只能靠更快的捕获（Figure 3）。</text>
<text x="10" y="280" font-size="11" fill="#222">• 引用前先核实口径：≥1B 模型的实测延迟低于标称算力的计算下界（§9.2），切换单价按数据反推约 41–46 µs/次而非 0.3–0.8 ms（§9.3）。</text>
</svg>
<div class="f13-figd-note">看这张图要抓住的一点：把“幅度”与“收益”分开读——编译加速是实打实的省导出/IR 转换，延迟收益主要来自融合，而缓冲区与切换的大幅缩减更多体现在峰值内存与分发次数上。</div>
</div>

## 10. 实验结果与证据

### 10.1 实验总表

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 编译时间（Table 4、Figure 2） | Core Ultra 9 285HX + AI Boost，Windows 11 | OpenVINO 2024.4（NPU 插件，LATENCY 提示）；ONNX Runtime 1.19 + OpenVINO EP | FORGE 1.00–6.72 s；OV 6.93–58.43 s；ORT 7.27–62.15 s；报告加速 6.9–8.7×/7.3–9.2× | 直接消费 FX 图省去导出与 IR 转换 | 78.4% 时间在 `torch.export`；OV 的模型先经 ONNX 再转 IR，对 OV 不利（它也支持 TorchScript 路径）；ORT 用 OpenVINO EP，与 OV 本质是同一后端 |
| 编译阶段分解（Figure 3） | GPT-2 | — | 捕获 773.5 ms（78.4%）；六 pass 208 ms（21.1%）；Lowering+分配+调度 8 ms（0.8%） | FORGE 自身仅 216 ms | 继续提速只能靠更快的捕获 |
| 节点缩减（Table 5、Figure 4） | 六个模型 | 优化前 | 403→333（17.4%）… 1068→834（21.9%） | attention 融合贡献最大 | 三处口径不一（§10.3） |
| 数值保真（Table 6） | WikiText-103 验证集 217,646 token；1000 条序列 | 编译前 | PPL 前后完全一致（29.41/16.22/14.87/9.76/7.52/6.24） | pass 语义保持 | max-abs 与 KL 的具体数值在 HTML 中丢失，论文正文只说"低于"某阈值；PPL 只保留两位小数 |
| 延迟 WikiText-103（Table 7） | 50 次迭代，10 次预热，batch 1，128 token | 同上 | FORGE 6.82–62.48 ms；对 OV 降 19.3–31.6%，对 ORT 降 25.3–36.1%（本文复算） | 延迟最低且随模型增大优势扩大 | 测量口径存疑（§9.2）；基线精度设置为"各自默认" |
| 延迟 GLUE（Table 8） | SST-2 + MNLI，128 token 补齐 | 同上 | FORGE 5.94–54.50 ms；报告降 18.2–35.3% | 与任务无关 | 同上 |
| 能耗（Table 9） | RAPL | 同上 | 69.6–637.3 mJ；对 OV 降 30.2–40.9% | 功率与时间同时下降 | 功率按框架取常数；NPU 单独功耗未分离（§9.5 承认） |
| pass 耗时（Table 10、11） | GPT-2 及六个模型 | — | 六 pass 208 ms；attention 融合 38 ms/−59；算子融合 72 ms/−12 | pass 耗时随层数线性 | 出现未命名的 "Device Constant" 步骤 |
| FGR（Table 12） | 代价模型 | θ=0 | 42.3–67.9 | 融合大幅降低代价分数 | 非延迟，不能当加速比 |
| CEI（Table 13） | — | OV / ORT | 1.239–0.218 / 1.339–0.233 | 编译投资回报随模型增大下降 | 量纲解释不严格（§6.4） |
| pass 消融（Table 14） | GPT-2 代价分数 | 全 pass 8.64 | 去 attention 融合 238.34（27.6×）；去算子融合 8.84；去布局 8.62 | attention 融合最关键 | 只看代价分数；去布局反而更好 |
| attention 融合跨模型（Table 15） | 实测延迟 | 关闭融合 | 16.6–29.6% | 收益随深度增长 | — |
| 缓冲区分配（Table 16） | — | 每寄存器一缓冲 | 333→218 … 896→468（30.8–47.8%） | 深模型复用更多 | 只计个数 |
| 融合激进度（Table 17） | GPT-2 | θ 扫描 | 分数 364.87→8.64 单调下降；融合算子 0→24 | NPU 上激进融合总有益 | 仅代价分数 |
| autotuning（Table 18） | — | 默认配置 | 分数改善 4.2–8.7%，+200 ms | 大模型收益更大 | 无实测延迟 |
| 方差（Table 19、Table 25） | GPT-2 | — | CV ≤ 2.34% | 可复现 | 10 次 vs 3 次口径不一 |
| 汇总（Table 20） | — | 最佳基线 | 延迟降 26.1%（均值）；编译时间降 86.7% | 全面改善 | — |
| 调度消融（Table 21） | — | 自然顺序 | 切换 86→50 … 264→93（41.9–64.8%）；延迟 4.2–11.2% | 调度有效 | 单价假设与数据矛盾（§9.3） |
| P99/P50（Table 22） | — | — | FORGE 1.20–1.21；基线 1.27–1.29 | 尾部更紧 | 与 §7.5 "6–15%" 的说法矛盾 |
| 能力对比（Table 23） | — | 七个框架 | 定性表 | 唯一同时具备五项能力 | 作者自评 |
| 跨数据集（Table 24） | — | — | 两数据集改进的均值差 < 0.6 个百分点 | 与任务无关 | — |
| 延迟随参数量线性拟合（式 25–27） | — | — | 单位参数代价低 30–35% | 趋势 | 仅六个点 |

### 10.2 公平性与口径分析

【推导】（1）**基线选择**：ONNX Runtime 使用 OpenVINO Execution Provider，与 OpenVINO 共享同一 NPU 后端；两者 latency 差异主要来自运行时开销而非内核。因此"相对两个基线"实质上是"相对同一后端的两种封装"。（2）**导出路径**：OpenVINO 被配置为"先导出 ONNX 再转 IR"，而 OpenVINO 也支持 TorchScript 路径；编译时间对比包含了这部分对基线不利的设置。（3）**精度**：基线用"各自默认精度"，8B 模型同样走 int8 量化，但量化方案不同（NNFactory 对称 int8 vs 基线内部流程），延迟对比并不在完全相同的数值条件下。（4）**测量口径**：§9.2 的 Roofline 核对表明 ≥1B 模型的延迟低于算力下界，这是最需要澄清的问题。（5）**消融**：Table 14、17、18 只报告代价分数，不报告实测延迟；Table 15、21 报告实测但二者重叠。（6）**端到端 vs 局部**：所有延迟均为端到端，没有单独的算子级数字，无法判断 NPU 内核本身的效率。

### 10.3 论文自身数据的不一致【原文 + 推导】

| 项目 | 位置与说法 | 复算 / 实际 | 说明 |
|---|---|---|---|
| 节点缩减率 | 摘要与 Figure 4：GPT-2 17.4%；§1.5 贡献 2：14.2–21.8%；§9.1：14.6–21.9%；§10 结论：14.2–21.9% | Table 5 六行：17.4、18.7、18.9、16.7、21.9、20.3，即 **16.7–21.9%** | 14.2 与 14.6 都不对应 Table 5 的任何一行；14.6 是 GPT-2 上 attention 融合单项的比例（Figure 4） |
| GPT-2 最终节点数 | Table 5：333；Figure 4：403→344→332；Table 10：−59−12+1+1 = −69，即 334 | — | 三处分别为 332、333、334 |
| 设备切换缩减 | §1.5、§8.8 标题、§9.1、§10：42–65%；§4.5.3：40–65%；Table 16 "Trans." 列：42.1–64.8% | Table 21：$(86-50)/86 = 41.9\%$，$(264-93)/264 = 64.8\%$，即 **41.9–64.8%** | 四舍五入与表格不一致 |
| 编译加速比 | Table 4：对 OV 6.9–8.7×，对 ORT 7.3–9.2× | 由 Table 4 数值复算：$11240/1680 = 6.69$，$11890/1680 = 7.08$，$62150/6720 = 9.25$，即 **6.69–8.70× / 7.08–9.25×** | 下界与上界都与表格不符 |
| 延迟降幅 | 摘要、Table 7、§10：18.2–35.7%；§7.5："19.3%（GPT-2）到 35.7%（8B）" | Table 7 复算：对 ORT 为 25.3%（GPT-2）到 36.1%（8B），对 OV 为 19.3% 到 31.6% | 18.2% 无法从 Table 7 或 Table 8 复算得到；Table 20 自己给出的是 19.3–31.6%（对最佳基线） |
| P99 尾部 | §7.5："P99 比 P50 高 6–15%" | Table 22 与 §4.5.4、§8.9：P99/P50 = 1.20，即高 20% | 同一论文两种说法 |
| 切换单价 | §4.5.3、§8.8：0.3–0.8 ms/次；8B 消除 50–130 ms | 8B 总延迟 62.48 ms；总改进 28.89 ms；调度贡献 11.2% ≈ 7–8 ms；折合 41–46 µs/次 | 单价与自身数据相差约十倍（§9.3） |
| 重复次数 | §6.5、Table 25：3 次独立运行 | Table 19：10 次独立运行 | 协议描述不一致 |
| FGR 含义 | §7.8.3："分数降低 42–68" | FGR 是比值，实际降幅 97.6–98.5% | 表述易误读为百分比 |
| Listing 数量 | §4.7："六个 listing" | 实际 Listing 1–9 共九个 | 笔误 |
| 延迟 vs 算力 | Table 7 | ≥1B 模型低于 11 TOPS 的计算下界（§9.2）【推演】 | 需核实口径 |

### 10.4 实测值、上界与估算值的区分

【推导】论文报告的实测值：Table 4、7、8、9、10、11、15、16、19、21、22、25。论文的启发式代理值（不是上界也不是实测）：代价分数（Table 12、14、17、18）、FGR。本文自行估算的值：§9.2 的 Roofline 下界、§9.3 的切换单价、§6.4 的收支平衡次数——全部标注【推演】并写明假设。

## 11. 局限性与反例

### 11.1 论文自述的局限【原文 §9.5】

单后端（Intel AI Boost）；单 batch；autotuning 为网格搜索；NPUIR 只支持固定 opcode 集合；FGR 基于未校准的代价模型；能耗依赖系统级 RAPL；8B 模型的 int8 量化误差缺少精度-准确度权衡控制。未来工作：Triton 内核编译、自演化编译器。

### 11.2 本文补充的局限【推导】

1. **融合的单消费者约束**：`[nxt] = list(cur.users)` 要求链上每个节点恰好一个使用者。交叉注意力中编码器的 K/V 被多个解码层共享、`output_attentions=True`、对 attention 分数加辅助损失，都会让匹配失败；论文未讨论失败后的回退策略（除了"不融合"）。
2. **按名称子串路由设备**：`'_npu_linear_' in str(node.target)` 这种规则把语义决策绑定在命名约定上，重命名即失效。
3. **缓冲区只计个数**：对片上 SRAM 无字节级约束；对端侧 NPU 需要尺寸感知。
4. **固定序列长度与单输出指令**：`to_tensor(input_ids, self.seq_len)` 与单一 `output_reg` 使动态形状、多输出算子（如 `split`）无法直接表达。
5. **代价模型看不见布局**：Table 14 中去掉布局优化分数反而更低，以该分数为目标的 autotuner 可能学会关闭布局优化。
6. **调度对链式依赖无效**：§7.2 已展示；Transformer 块内部大多是链式结构，调度的收益依赖 RoPE、mask 等独立 CPU 分支的存在。
7. **数值保真证据不完整**：HTML 版丢失了 max-abs 与 KL 的具体阈值与数值，PPL 只到两位小数。

### 11.3 可验证的反例

**反例 A：分支的 attention 子图**【推演】构造一个 `forward` 同时返回 `probs`（attention 概率）与 `attn_output` 的模块，用 `torch.export` 导出后在 `FXAttentionFusionPass` 上运行。预期：`softmax` 节点有两个使用者，`list(cur.users)` 抛出 `ValueError`，匹配返回 `None`，节点数与 Table 5 相比少减约 5 个/块，延迟回落到 Table 15 "w/o Fusion" 附近。验证方法：统计 `fx_attention_fused` 是否为 0，并对比 Figure 4 形式的逐 pass 节点曲线。

**反例 B：GQA 的 `repeat_kv`**【推演】Llama-3.2-1B 与 Qwen2-0.5B 使用 GQA，标准实现中 K/V 在线性层之后要经过 `repeat_kv`（`expand` + `reshape`）才能与 Q 做矩阵乘；这意味着 QK^T 的第二个参数不是 `transpose(K)` 而是 `transpose(repeat_kv(K))`，`_unwrap_transpose` 的模式不匹配。论文 Table 15 显示这些模型确实获得了 23.6%/19.7% 的收益，说明作者有某种处理方式，但正文没有描述。验证方法：打印这两个模型融合后的 FX 图，检查 `expand`/`reshape` 节点是否被吸收，或是否改写了 `_unwrap_transpose`。

**反例 C：片上 SRAM 下的线性扫描**【推演】把 §7.2 的分配结果映射到按字节分配的 2 MB 片上内存：B1 先后承载 768 维、768 维与 3072 维三种张量，若按最大尺寸预留则浪费，按最小尺寸预留则溢出。验证方法：用尺寸感知的分配器（§12）重算同一例子，比较峰值字节。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：论文最薄弱的环节不是算法，而是证据链：延迟低于算力下界、切换单价与数据矛盾、多处百分比口径不一、保真阈值缺失。接受其设计思想、但对其数字保持审慎，是合理的阅读姿态。</div>

## 12. 面向端侧 AI 编译器的工程迁移

### 12.1 是否适合迁移【推演】

本文的场景是"主机共享内存 + 整图分发到 NPU"的 Transformer 推理，读者场景是"小算力 NPU、CNN/AIISP/ViT、行级 Tile、片上 Buffer、计算与搬运流水线"。两者差异很大：本文没有 Tile、没有片上容量约束、没有 DMA 重叠。但以下思想是可迁移的：（1）pass 级度量接口；（2）虚拟寄存器 + liveness 区间的缓冲区复用框架；（3）"同引擎优先"的贪心调度思想；（4）融合减少分发与中间物化的因果分析。需要放弃或重做的：按个数分配、0.3–0.8 ms 的切换单价、以节点数为主的代价模型。

### 12.2 迁移对照表

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 直接 FX 捕获（§4.2） | 模型经 ONNX → 厂商工具链多次转换，算子丢失 | 在 ATen 级捕获，避免二次导出；tied weight 身份匹配 | 端侧编译器多以 ONNX 为入口 | 保留 ONNX 入口，增加 FX 入口并映射到内部 IR | 导出失败率、捕获时间、节点数 |
| 六 pass + pass 级度量（§4.3、Table 10） | 融合/切分规则分散、回归难定位 | 每 pass 报告耗时与 Δ节点，fixpoint 迭代 | 端侧还有 Tile 切分、内存规划等 pass | 把 Tile/内存 pass 纳入同一 `run(gm) -> bool` 接口并增加 ΔDDR 字节 | 每 pass 耗时、Δ节点、ΔDDR 字节 |
| attention 模式匹配融合（§4.3.4） | ViT 的 attention 被拆成 5–7 个算子，片上来回 | 单消费者链匹配、转置解包、替换为单内核 | 端侧需在 Tile 级实现分块 softmax（在线归一化） | 用行块级 streaming softmax 实现 SDPA 内核；处理 GQA 的 `repeat_kv` | 子图延迟、片上峰值、数值误差 |
| Linear + 激活融合（§4.3.5） | 逐算子调度开销 | 一次构图一次分发 | 端侧为一个融合内核 | 扩展到 Conv+BN+ReLU（CNN/AIISP）、Linear+GELU（ViT） | 内核数、调度次数、延迟 |
| 虚拟寄存器 + liveness + 线性扫描（§4.5） | 片上 Buffer 峰值高、DDR 临时张量多 | 区间复用、`dead_after` 及时释放、$O(N)$ | 片上 SRAM 按字节分配、有对齐；Tile 循环内区间跨迭代 | 尺寸感知的分桶线性扫描；区间按 Tile 迭代索引定义；权重 pinned | 峰值片上字节、DDR 读写字节、分配耗时 |
| 设备亲和调度（§4.5.3） | AI 核/向量核/DMA 引擎来回切换、流水线空泡 | 就绪集合中优先同引擎 | 端侧切换是引擎切换与同步，代价几十微秒量级【假设】，无 PCIe 搬运 | 把"设备"泛化为"引擎"；与 double buffer 配合，让 DMA 预取与计算重叠 | 引擎切换次数、流水线利用率、P99 |
| 代价模型 + autotuning（§4.6–§4.7） | Tile/融合配置靠经验 | 无需硬件的快速评估 | 端侧可用 roofline（MAC 数、DDR 字节、片上容量）校准 | 用实测校准权重；避免只看节点数（Table 14 布局反例） | 预测误差、调优耗时 |
| FGR / CEI（§5） | 编译时间与收益的权衡难量化 | 编译投资回报的度量思路 | 端侧还需考虑 DDR 字节 | 增加"每秒编译时间换来的 DDR 字节缩减"；用收支平衡次数替代 CEI 的一秒解释 | 收支平衡推理次数 |

### 12.3 融合与调度专项分析【推演】

**从直线网络到多分支 DAG。** 本文的 liveness 与调度都在一条指令流上进行，依赖图基本是链加少量扇出（Q/K/V）。端侧网络（AIISP 的多尺度分支、ViT 的双分支、CNN 的 FPN）依赖图是真正的 DAG：一个张量被多个分支读取时，它的区间覆盖所有消费者的最后读取，期间不能被复用；两个分支的中间结果在汇合点前同时存活，峰值由"最大反链"决定。线性扫描仍然适用（它本就处理任意区间集合），但需要用引用计数或 `dead_after` 的多消费者版本确定最后一次读取。

**融合断点的选择。** 本文的融合是"模式匹配到就融合"。端侧的融合断点还要考虑：（1）片上容量——融合后的内核需要同时容纳输入行块与输出行块，超出容量就必须断开；（2）并行度——把向量核算子融进 AI 核内核可能失去多核并行；（3）重算 vs 驻留——见下一条。建议把融合断点作为搜索变量（与 Tile 高度、驻留策略一起），而不是固定规则。

**Kernel > Stride 时的行块策略。** 设行块高 $S$、卷积核高 $H_k$（$H_k > S$ 时相邻输出行块需要的输入行有重叠）。以 $H_k = 3$、$S = 4$ 为例，输出行块 $t$（行 $4t \dots 4t{+}3$）需要输入行 $4t{-}1 \dots 4t{+}4$，与行块 $t{-}1$ 重叠 2 行（$4t{-}1$、$4t$）。四种策略：（a）**重读**——每块重读 2 行，DDR 多读 $2/6 = 33\%$；（b）**驻留**——把上一块末尾 2 行留在片上，这 2 行的生命周期跨越两个 Tile 迭代，相当于一个深度为 1 的 ring buffer；（c）**重算**——重新计算上游的这 2 行，节省 DDR 但多耗算力；（d）**混合**——对算力便宜的上游算子重算、对昂贵的驻留。用 liveness 语言描述：驻留行块的区间是 $[t{-}1, t]$（Tile 迭代索引），比普通中间张量的 $[t, t]$ 长，线性扫描会自动给它单独的槽位；ring buffer 深度 $= \lceil (H_k - 1)/S \rceil$ 个行块。

**Tile 高度、Buffer、Ring Buffer、Double Buffer 与流水线的联动。** 这些量互相约束：Tile 越大，片上峰值越高但调度次数越少；double buffer 要求每块输入两个槽位（一个在算、一个在搬运），所以输入缓冲区的区间实际上是"生产于 DMA 阶段、消费于计算阶段"的两段式；ring buffer 深度决定驻留行块数。建议的建模方式：固定参数（$P_{\text{eff}}$、$BW_{\text{eff}}$、片上容量、DMA 启动与同步成本）；决策变量（Tile 高度、融合边界、驻留策略、缓冲分配、引擎顺序）；状态（已完成的 Tile、活跃张量/行块及其位置、资源占用、流水线进度）；约束（依赖合法、片上容量、对齐、数值精度、引擎互斥）；目标 A 端到端延迟、目标 B DDR 总读写字节。历史信息中必须保留的是：每个活跃行块的"剩余消费者数"与"所在位置（片上/DDR）"，否则状态转移会错误地释放或重复搬运。

**延迟最优与 DDR 最优的分离。** 两者常常冲突：融合减少中间写回（利于 B）但可能迫使输入重读（不利于 B）或降低并行度（不利于 A）；驻留利于 A 与 B 但占用片上容量，迫使 Tile 变小（不利于 A）。建议维护 Pareto 前沿而不是单点最优：小规模 DAG 用穷举建立 oracle；较大 DAG 用 frontier DP（状态为"已调度任务集合的边界 + 活跃张量集合 + 资源占用"）、分支限界或 beam search，并明确记录剪枝带来的最优性损失。若目标是峰值带宽而非总搬运量，需要把字节按时间窗建模，而非累加。

### 12.4 对本文机制的取舍建议【推演】

| 优先级 | 机制 | 理由 |
|---|---|---|
| 高 | pass 级度量接口、liveness 区间 + 尺寸感知线性扫描 | 实现成本低、对片上峰值与 DDR 字节直接有效、可度量 |
| 高 | 融合减少分发与中间物化的因果分析框架 | 端侧每次分发与每次中间写回的代价都远高于主机场景 |
| 中 | 同引擎优先的贪心调度 + DMA/计算重叠 | 收益依赖独立分支的存在，需先用 E1 验证 |
| 低 | 按节点数的代价模型 | 端侧应以 roofline（MAC、字节、容量）为基线校准 |

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：可迁移的是"区间复用 + 及时释放 + 同引擎聚集 + pass 可度量"这套框架；不可照搬的是"按个数分配、按节点数估代价、按毫秒计切换"。端侧的核心改造是把 liveness 区间定义到 Tile 迭代粒度，并让分配器感知字节数与对齐。</div>

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：在目标端侧 NPU 上跑一个 ViT 块与一个 CNN 块（含行级 Tile），记录每算子分发次数、引擎切换次数、片上峰值字节、DDR 读写字节、P50/P99 延迟；同时用 roofline 算出计算与访存下界 | 原始编译器输出 | 延迟、字节、峰值、切换次数 | 三次运行可重复；实测延迟不低于 roofline 下界（若低于，先查测量口径） |
| E1 | 最小子图：在一个直线子图（Conv→BN→ReLU→Conv 或 Linear→GELU→Linear）上实现 liveness + 尺寸感知线性扫描，开关对比；在含一个独立 CPU/DMA 操作的子图上实现同引擎优先调度 | 每张量独立缓冲；自然顺序 | 片上峰值字节、缓冲区数、引擎切换次数、分配耗时 | 峰值字节下降且无溢出；切换次数下降；数值逐位一致 |
| E2 | 多分支子图：ViT 块（attention + MLP + 双残差）与 AIISP 多尺度 DAG；扫描 Tile 高度 × 融合断点 × 驻留策略 | 多种合法策略 | 调度耗时、片上峰值、DDR 字节、延迟 | 延迟最优与字节最优方案不同并能画出 Pareto 前沿；小图穷举 oracle 与启发式差距可量化 |
| E3 | 整网：接入完整编译管线，对 3–5 个生产模型编译运行 | 原始编译器方案 | 端到端延迟、P99、DDR 字节、编译时间、数值误差 | 正确性（与参考输出误差在阈值内）且延迟或字节达到业务约束；编译时间增量可接受 |

**各实验细节**：

- **E0**：输入 Shape 例如 ViT 块 `1×128×768`、CNN 块 `1×64×H×W`（$H$ 取 64、128 两档）；硬件为目标端侧 NPU 开发板；变量为是否启用现有优化；采样 50 次取 P50/P99；预期延迟 ≥ roofline 下界；若实测低于下界，排查计时是否只覆盖了部分阶段。
- **E1**：输入 Shape 同上；变量为分配器开关（独立缓冲 / 区间复用 / 尺寸感知区间复用）与调度器开关；采集片上峰值字节与切换次数；预期峰值下降 20% 以上（阈值由 E0 的峰值与片上容量之比确定，不预设）；失败判据：出现缓冲区覆盖导致的数值错误，或峰值未降——前者检查 `dead_after` 是否漏算多消费者，后者检查区间是否因 Tile 迭代跨度过长而无法复用。
- **E2**：输入为完整 ViT 块 `1×128×768` 与 3 分支 AIISP 子图；变量为 Tile 高度 $\{2,4,8\}$、融合断点、驻留/重读/重算；预期延迟最优方案的字节数高于字节最优方案；失败判据：Pareto 前沿退化为单点——说明约束（片上容量）过紧，需调整 Tile。
- **E3**：变量为 E2 选出的 2–3 个策略；预期至少一个策略在延迟或字节上优于基线且编译时间增加不超过业务上限；失败判据：数值超差（优先检查融合后的累加顺序）或 P99 恶化（优先检查调度引入的同步点）。

**建议实现模块与接口**【推演】：`PassBase.run(gm) -> PassReport(time_ms, d_nodes, d_ddr_bytes)`；`LivenessAnalyzer(ops, tile_axis=None)`，当 `tile_axis` 给出时区间以 Tile 迭代为单位；`SizeAwareLinearScan(intervals, sizes, alignment, capacity)`，按尺寸分桶并在桶内线性扫描，容量不足时报错而非静默溢出；`EngineAffinityScheduler(deps, engine_of, dma_overlap=True)`。测试用例：§7.2 的 10 指令例子（期望 5 个缓冲区）、一个双分支 DAG（期望汇合点前峰值等于最大反链）、一个 $H_k > S$ 的卷积（期望 ring buffer 深度为 $\lceil (H_k{-}1)/S \rceil$）。优先级：E1 的分配器一天内可验证；调度与 DMA 重叠需要硬件计时器支持，属于中期投入；E3 需要整网接入，属于长期改造。

## 14. 论文总结与知识卡片

**一句话思想**：把 NPU 编译拆成可度量的六步图改写、带虚拟寄存器的类型化 IR、liveness 驱动的线性扫描复用与设备亲和调度四层，让每一个优化决策的代价与收益都能被看见。

**核心问题**：现有 NPU 部署框架依赖有损导出、优化黑盒、编译慢、无缓冲区与设备切换管理。

**关键公式**：活跃区间 $\text{Live}(r) = [s_r, e_r]$（式 14）；缓冲区缩减率 $\rho_{\text{buf}} = (N - M)/N$（式 15）；切换次数 $D(I) = \sum_k \mathbb{1}[\text{dev}_k \neq \text{dev}_{k+1}]$（式 17）；$\text{FGR} = C(\theta{=}0)/C(\theta{=}1)$；$\text{CEI} = (T_{\text{base}}/T_{\text{F}})/t_c$。

**核心算法**：从 `aten.matmul` 出发的 attention 链匹配（含 K 转置解包）；按起点排序、严格不等式回收、优先复用空闲槽的线性扫描；就绪集合中优先同设备的拓扑排序。

**收益机制**：融合减少分发次数与中间张量物化（实测 16.6–29.6%）；调度减少切换（实测 4.2–11.2%，与融合重叠）；线性扫描减少 30–48% 的缓冲区；扁平执行器消除运行时图遍历与分配抖动（P99/P50 从 1.27 降到 1.20）。

**局限性**：单后端、单 batch、固定形状、单消费者融合约束、按个数分配、代价模型未校准、若干数据口径不一致、延迟数字与算力下界的关系待澄清。

**工程迁移价值**：pass 度量接口与 liveness 复用框架可直接移植到端侧 Tile 级编译器；调度思想需改为引擎亲和并与 DMA 重叠结合。

**下一步实验**：§13 的 E0（roofline 核对）与 E1（尺寸感知分配器）。

**可迁移设计原则**：

1. **先让优化可度量，再让优化更强。** 适用：任何多 pass 编译器；不适用：单 pass、无需调优的极简运行时。
2. **用生命周期而不是用图距离决定复用。** 适用：寄存器、片上 Buffer、DDR 临时张量；不适用：需要数据驻留以利用时间局部性的场景（那里"早释放"反而增加重读）。
3. **减少分发与中间物化，优先于微调单个内核。** 适用：每次分发代价高、中间张量落地的加速器；不适用：分发开销可忽略、内核内部才是瓶颈的场景。
4. **代价模型必须用硬件校准，并用它不敏感的指标做交叉验证。** 适用：任何 autotuner；Table 14 的布局反例说明只看节点数会得出错误结论。
5. **融合与调度分开评估，但要承认它们的重叠。** 适用：消融研究；不适用：需要把收益归因到单项的预算决策。

## 15. 学习效果测试

**概念选择题**

1. FORGE-UGC 不采用 torch.compile 自定义后端的三条理由中，哪一条与 NNFactory 直接相关？A. 后端 API 不能插入 pass；B. NNFactory 要求"先编译、后整体运行"，而 Inductor 假设内核是可调用函数；C. Inductor 的缓冲区调度面向 GPU。
2. 关于 FGR，下列哪项正确？A. 它是实测加速比；B. 它是融合关闭与开启时代价模型分数的比值；C. 它随模型变大而变小。
3. 在线性扫描分配中，论文用严格不等式 `end_t < start` 回收空闲槽，这意味着：A. 同一指令内"最后读 a、首次写 b"时 b 不会复用 a 的槽；B. 所有输入寄存器都被 pinned；C. 分配结果与排序无关。

**公式与数值推导题**

4. 用 Table 4 与 Table 7 的 LFM2-2.6B 数据（编译 3.85 s；延迟 FORGE 31.56 ms、OpenVINO 45.23 ms）计算 $\text{CEI}_{\text{OV}}$ 与收支平衡推理次数 $n^\ast$，并解释两者含义的区别。
5. 已知某模型 512 个虚拟寄存器映射到 320 个物理缓冲区，计算 $\rho_{\text{buf}}$ 与 $M/N$；若另一个模型 $\rho_{\text{buf}} = 45\%$、$N = 720$，求 $M$。

**算法执行题**

6. 对指令流 `I0(CPU): r1 = f(r0)`、`I1(NPU): r2 = g(r1)`、`I2(CPU): r3 = h(r1)`、`I3(NPU): r4 = k(r2, r3)`、`I4(CPU): r5 = m(r4, r0)`，写出所有寄存器的活跃区间，用线性扫描（严格不等式）给出分配结果与物理缓冲区数，并判断调度器能否把切换次数从自然顺序的 4 次降低。
7. 把 §7.2 例子中的 `n19 dbg` 改为被 `n18 out` 消费（即 `out = add(res, h2) + dbg`），重新走 DCE 与 CSE，说明节点数变化与融合结果有何不同。

**工程设计题**

8. 你要在行级 Tile 的卷积编译器中实现缓冲区复用：卷积核高 5、Tile 高 4、采用驻留策略。请给出驻留行块的 ring buffer 深度、它在 liveness 中的区间表示（以 Tile 迭代为单位），以及尺寸感知分配器需要的额外输入。
9. 设计一个端侧版的"设备亲和调度 + DMA 重叠"方案：说明如何把本文的"设备"泛化为"引擎"，就绪集合的优先级如何定义，以及 double buffer 如何影响输入缓冲区的活跃区间。

**反例分析题**

10. 一个 ViT 变体在 attention 中同时输出概率矩阵用于可视化。请预测 `FXAttentionFusionPass` 的行为、对节点缩减与设备切换的影响，并设计一个最小验证实验（包括需要打印的 `CompilationResult` 字段）。

## 16. 后续阅读建议

**前置论文**（按阅读顺序）：

1. Reed et al., *torch.fx: Practical Program Capture and Transformation for Deep Learning in Python*, MLSys 2022 —— 理解 FX 图的数据结构与 `call_function`/`call_module` 节点，是阅读 Listing 3–6 的前提。
2. Ansel et al., *PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation*, ASPLOS 2024 —— 理解 Dynamo/Inductor 与 `torch.export` 的关系，以及论文 §3.2 为何不选 torch.compile 后端。
3. Poletto & Sarkar, *Linear Scan Register Allocation*, TOPLAS 21(5), 1999 —— 论文 Algorithm 2 的原始出处，重点读区间过期与活跃列表的实现。
4. Muchnick, *Advanced Compiler Design and Implementation*, 1997（DCE 章节）与 Click, *Global Code Motion / Global Value Numbering*, PLDI 1995（CSE 的哈希合并思想）。

**直接相关论文**：

5. Dao et al., *FlashAttention*, NeurIPS 2022；Dao, *FlashAttention-2*, ICLR 2024 —— 本文 attention 融合的 IO 感知原则来源；重点读分块 softmax 的在线归一化，这正是端侧 Tile 级实现 SDPA 所需。
6. Lattner et al., *MLIR*, CGO 2021；Chen et al., *TVM*, OSDI 2018 —— 对照本文 §3.3 放弃 MLIR 的理由，理解多级 IR 与三段式范式。
7. Jia et al., *TASO*, SOSP 2019；Li et al., *DNNFusion*, PLDI 2021 —— 图替换与融合规则的自动生成，是本文手工模式匹配的进阶版本。

**后续与并行工作**（以下两篇为论文参考文献所列，本文未独立核实其内容）：

8. Absar et al., *Hexagon-MLIR: an AI compilation stack for Qualcomm's neural processing units*, arXiv:2602.19762 —— 论文 §3.1 的并行工作，含 TCM 感知切分与 double buffering，与读者场景更接近。
9. Kumar & Jha, *Quantifying edge intelligence: inference-time scaling formalisms for heterogeneous computing*, arXiv:2602.06057v2 —— 本文 §2 提到的异构编排器 QEIL，理解作者对"编译器作为系统级编排者"的愿景。

**阅读重点**：对端侧编译器读者，优先读 3、5、8；对 PyTorch 前端感兴趣的读者优先读 1、2。

## 17. 参考资料

- 原文：[arXiv:2604.16498 — FORGE-UGC: FX Optimization & Register-Graph Engine — Universal Graph Compiler](https://arxiv.org/abs/2604.16498)（v1，2026-04-14）
- 后端依赖：[intel/intel-npu-acceleration-library](https://github.com/intel/intel-npu-acceleration-library)（论文引用为 Intel Corporation 2024b）
- Poletto, M., & Sarkar, V. (1999). Linear Scan Register Allocation. *ACM TOPLAS*, 21(5), 895–913.
- Muchnick, S. S. (1997). *Advanced Compiler Design and Implementation*. Morgan Kaufmann.
- Click, C. (1995). Global Code Motion / Global Value Numbering. *PLDI*, 246–257.
- Dao, T., et al. (2022). FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. *NeurIPS*, 16344–16359.
- Dao, T. (2024). FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning. *ICLR*.
- Reed, J., et al. (2022). torch.fx: Practical Program Capture and Transformation for Deep Learning in Python. *MLSys*, 4, 638–651.
- Ansel, J., et al. (2024). PyTorch 2: Faster Machine Learning Through Dynamic Python Bytecode Transformation and Graph Compilation. *ASPLOS*, 929–947.
- Lattner, C., et al. (2021). MLIR: Scaling Compiler Infrastructure for Domain Specific Computation. *CGO*, 2–14.
- Chen, T., et al. (2018). TVM: An Automated End-to-End Optimizing Compiler for Deep Learning. *OSDI*, 578–594.
- Jia, Z., et al. (2019). TASO: Optimizing Deep Learning Computation with Automatic Generation of Graph Substitutions. *SOSP*, 47–62.
- Li, W., et al. (2021). DNNFusion: Accelerating Deep Neural Networks Execution with Advanced Operator Fusion. *PLDI*, 883–898.
- Rotem, N., et al. (2018). Glow: Graph Lowering Compiler Techniques for Neural Networks. arXiv:1805.00907.
- Absar, M. J., et al. (2026). Hexagon-MLIR: an AI compilation stack for Qualcomm's neural processing units. arXiv:2602.19762.
- Kumar, S., & Jha, S. (2026). Quantifying edge intelligence: inference-time scaling formalisms for heterogeneous computing. arXiv:2602.06057v2.
- Merity, S., et al. (2016). Pointer Sentinel Mixture Models. arXiv:1609.07843（WikiText-103）.
- Wang, A., et al. (2019). GLUE: A Multi-Task Benchmark and Analysis Platform for Natural Language Understanding. *ICLR*.
- Intel Corporation. OpenVINO toolkit: [https://docs.openvino.ai](https://docs.openvino.ai)
- Microsoft. ONNX Runtime: [https://onnxruntime.ai](https://onnxruntime.ai)
- Williams, S., Waterman, A., & Patterson, D. (2009). Roofline: An Insightful Visual Performance Model for Multicore Architectures. *Communications of the ACM*, 52(4), 65–76.

<!-- 事实核对记录
1. 覆盖范围：arXiv 2604.16498v1 全文（§1–§10、附录 A、参考文献），通过 HTML 转纯文本分 6 段读完，共 2053 行。
2. 已用论文表格数值复算并一致的项：Table 5 六行节点缩减率；Table 7 对 OV/ORT 的延迟降幅（19.3–31.6% / 25.3–36.1%）；Table 9 能耗 = 功率 × 延迟（GPT-2 与 8B 两行）；Table 10 节点/毫秒比（1.55 与 0.17）；Table 12 FGR = Score(θ=0)/Score(θ=1)（六行全部吻合）；Table 13 CEI = (T_base/T_F)/t_c（十二个值全部吻合）；Table 14 的 238.34/8.64 = 27.6；Table 15 延迟降幅（16.6%、23.6%、29.6%）；Table 16 缓冲区缩减率；Table 21 切换缩减率（41.9%–64.8%）。
3. 论文内部不一致（已在 §10.3 列出）：节点缩减率的四种说法（17.4% GPT-2 / 14.2–21.8% / 16.7–21.9% / 14.6–21.9% / 14.2–21.9%）；GPT-2 最终节点数 332/333/334；切换缩减 40–65% / 42–65% / 41.9–64.8% / 42.1–64.8%；编译加速比复算 6.69–8.70× 与 7.08–9.25×；延迟降幅下界 18.2% 无法复算；P99 "6–15%" vs 1.20；切换单价 0.3–0.8 ms 与总延迟矛盾；3 次 vs 10 次运行；Listing 数量。
4. 公式：HTML 版丢失式 (1)–(27) 的公式体。FGR 与 CEI 的形式由表格反推并验证；式 (18) 代价模型只按文字描述重建，权重未知；式 (10) 的具体形式未知，仅给出 GPT-2 的 59/12 ≈ 4.9 的推算。
5. 不确定事实：作者机构（HTML 未保留）；Table 6 的 max-abs 与 KL 数值/阈值（丢失）；Table 3 中 Llama-3.2-1B 参数量写为 1.0B（实际公开模型为 1.24B，本文按论文值）；Table 23 "Explicit buffer allocation" 行在纯文本中列数不齐，未在正文复述该行；NNFactory 是否提供 SDPA 算子（论文未说明）；Linear/matmul 改写为 _npu_linear_/_npu_mm_ 模块的 pass（论文未描述）。
6. 本文自造内容（均已标注【推演】）：§7.2 的 19 节点例子及其全部推导结果；§9.2 的 roofline 估算及其假设；§9.3 的切换单价反推；§6.4 的收支平衡次数；§12–§13 的全部迁移建议与实验设计。
7. 未运行 hexo 或 git；未修改其他文件。
-->
