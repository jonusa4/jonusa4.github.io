---
title: 端侧编译器论文精读（13）：Forge-UGC——面向 NPU 的四阶段图编译器与缓冲区分配
date: 2026-12-23 15:00:00
categories: [论文精读, 端侧编译器与融合策略]
tags: [论文精读, edge-compiler-papers, Compiler, 算子融合, NPU, 端侧, 性能优化, LLM]
math: true
---

> 论文：FORGE-UGC: FX Optimization & Register-Graph Engine — Universal Graph Compiler（Satyam Kumar, Saurabh Jha，arXiv 2026-04）· [arXiv:2604.16498](https://arxiv.org/abs/2604.16498) · 全文约 20,000 词，本文约 8,500 字，阅读约 22 分钟。本文基于 arXiv 全文 v1 整理，章节号与原文对应。

## 0. 一句话总结 & 为什么读它

一句话：**Forge-UGC 是一个直接吃 PyTorch FX 图（经 `torch.export` 捕获）、面向 Intel AI Boost NPU 的四阶段编译器——前端捕获、六个可独立计时的小 pass、带虚拟寄存器的类型化 IR（NPUIR）、以及基于 liveness 的线性扫描缓冲区分配与设备亲和调度。** 它不生成 kernel，而是把融合后的子图交给 Intel 的 NNFactory 以单个 dispatch 单元执行；它的卖点不在某个算法有多新，而在于把"透明、可组合、可度量"做到了一个 OpenVINO / ONNX Runtime 都没做到的程度：编译比两个基线快 6.9–9.2×，端到端延迟低 18.2–35.7%，每次推理能耗低 30.2–40.9%，同时 max-abs logit 差小于 $2.1\times 10^{-5}$。

为什么读它：

1. 它是本系列里少见的、把**缓冲区分配**（而不是融合）当作一等公民的 NPU 编译器论文。虚拟寄存器 → 物理缓冲区的线性扫描映射，可以直接类比传统编译器的寄存器分配，对写过寄存器分配器的人非常友好。
2. 它提出两个可复用的编译器评价指标：Fusion Gain Ratio（FGR）和 Compilation Efficiency Index（CEI），并且诚实地说 FGR 只是代价模型内部的诊断量，不能当加速比用。
3. 它对"为什么不用 torch.compile 自定义后端"和"为什么放弃 MLIR/IREE 路线"的两段讨论（§3.2、§3.3），对任何要做 NPU 后端选型的团队都是现成的决策记录。

## 1. 背景与问题

### 1.1 NPU 编译的缺口

论文从"异构计算"讲起（§1.1、§1.2）：一条推理流水线可能横跨 NPU（稠密张量）、GPU（灵活并行）和 CPU（控制流），编译器的角色从单设备代码生成器变成系统级编排者。具体到 Intel 的 AI Boost NPU：集成在 Meteor Lake 和 Arrow Lake 中，INT8 吞吐最高 11 TOPS，热设计功耗低于 10 W；但要用好它，编译器必须能（i）不经过有损的中间导出就捕获完整 PyTorch 图，（ii）做注意力融合这类领域特定优化，（iii）通过合理的寄存器/缓冲区分配管理 NPU 受限的缓冲区层级。

### 1.2 现有框架的五条局限

论文对 OpenVINO 和 ONNX Runtime 的批评集中在五点（§1.3）：

| 局限 | 具体表现 |
|---|---|
| 有损导出 | 都要求经 TorchScript 或 ONNX 中转；TorchScript 处理不了数据依赖的控制流，ONNX 导出对没有 opset 对应的算子会失败；Llama-3、Mistral、Qwen2 需要手工拆算子 |
| 无 pass 级可见性 | 看不到哪些融合规则触发了，无法量化每个 pass 的贡献，无法做消融 |
| 编译时间超线性 | 8B 参数模型要 58–62 秒；OpenVINO 的整体式 IR 转换和 ONNX Runtime 的 EP 初始化占了大头 |
| 无原则性缓冲区管理 | 不暴露 liveness 分析、虚拟寄存器抽象或指令调度；本可合并为一次 NPU dispatch 的算子被中间的 CPU 操作隔开，造成多余的 CPU–NPU 拷贝 |
| 无 NPU 自动调优 | OpenVINO 的 PERFORMANCE_HINT 很粗；ONNX Runtime 的 EP 选择是静态规则，没有代价模型反馈 |

### 1.3 论文要回答的问题

能否从零构建一个编译器，同时满足：直接消费 `torch.export` 的 ATen 级图；每个优化 pass 可独立计时、可消融；有显式的虚拟寄存器与物理缓冲区分配；调度器能减少 NPU↔CPU 切换；数值上近乎位精确；并且编译速度比现有框架快一个量级？

## 2. 核心思想

Forge-UGC 的架构可以用一张四阶段的表说清楚（§1.4 图 1）：

| 阶段 | 做什么 | 产物 |
|---|---|---|
| Phase 1 前端 | `torch.export.export()` 在 ATen 算子级做符号追踪；绑定权重（含 tied weight 解析） | `fx.GraphModule` + `ExportedProgram` |
| Phase 2 中端 | 六个可组合 pass：DCE、CSE、常量折叠、注意力融合、算子融合、布局优化；可选自动调优 | 优化后的 FX 图 $G_K$ |
| Phase 3 降低 | 每个 FX 节点变成一条带 opcode、虚拟寄存器、设备放置、预解析 callable 的 NPUIR 指令 | 指令流 $\mathcal{I}$ |
| Phase 4 后端 | liveness 分析 → 线性扫描缓冲区分配 → 设备亲和指令调度 → 生成 `CompiledNPUExecutor` | 可直接执行的扁平指令流 |

整条流水线的硬件无关部分（Phase 1–3）与硬件相关部分（Phase 4 的代码生成与 dispatch）是分开的，这是论文反复强调的"通用图编译器"设计。它的关键机制可以浓缩为一个伪代码：

```text
输入：PyTorch 模型 M，示例输入 x
 1  G0 ← torch.export.export(M, x).graph_module          # Phase 1
 2  Gk ← G0
 3  for pk in [DCE, CSE, ConstFold, AttnFusion, OpFusion, LayoutOpt]:
 4      Gk ← pk(Gk)   # 每个 pass 返回是否修改了图，并记录耗时与节点增量   # Phase 2
 5  for v in topological_order(Gk):                      # Phase 3
 6      dev  ← 'npu' if v 的目标名含 _npu_{linear,fused,mm,addmm}_ else 'cpu'
 7      I.append((opcode(v), vreg_in(v), new_vreg(), dev, callable(v)))
 8  intervals ← {[first_write(r), last_read(r)] for r in vregs}      # Phase 4
 9  buf ← linear_scan(intervals)        # N 个虚拟寄存器 → M 个物理缓冲区，M ≪ N
10  I* ← device_affinity_topo_sort(I)   # 最小化相邻指令的设备切换次数 δ
11  return CompiledNPUExecutor(I*, buf)
```

## 3. 方法拆解

### 3.1 Phase 1：FX 图捕获与 tied weight 解析

Phase 1 调用 `torch.export.export()`（原文式 1）：

$$
G = \texttt{trace\_to\_fx}(M, x_{\text{example}}) \rightarrow \texttt{fx.GraphModule}
$$

与 TorchScript tracing 或 ONNX 导出不同，`torch.export` 在 ATen 算子级做符号追踪，能完整捕获 RoPE、GQA、SwiGLU 等现代算子而不需要拆解。论文的 Listing 1 里有一个细节：设置 `torch._dynamo.config.suppress_errors = True`，让开发中算子的追踪期警告不中断导出。

**Tied weight 解析**（§4.2.1）处理的是 GPT-2 这类 embedding 与 LM head 共享同一权重张量的模型。`torch.export` 会为每个逻辑参数名创建一个独立的 placeholder，于是同一个物理张量在 placeholder 列表里出现两次。Forge-UGC 的 `wrap_exported_for_npu()` 遍历模型层级中的每个 `nn.Module`，用 Python 的 `id()`（张量身份）而不是参数名做匹配（原文式 2）：

$$
\texttt{tied\_map}[n_j] = n_i \quad \text{if} \quad \texttt{id}(W_j) = \texttt{id}(W_i),\; j > i
$$

绑定 placeholder 时，任何在 state dict 里找不到直接对应项的名字都会通过 `tied_map` 解析到规范张量，保证 tied 参数在 NPU 执行期间共享同一块物理缓冲区。

### 3.2 Phase 2：六个 pass

所有 pass 继承自 `FXPassBase`，暴露统一的 `run(gm) -> bool` 接口，原地修改 `gm.graph` 并在结尾调用 `gm.recompile()`。`run_fx_passes` 中有一个不动点循环，默认迭代 2 轮（原文式 3）：

$$
G_k = p_k(G_{k-1}), \quad k = 1, \ldots, K \quad (K = 6)
$$

下面逐个讲规则。

**Pass 1：死代码消除（FXDCEPass）。** 从图的 output 节点做反向可达性遍历，只有通过 `all_input_nodes` 反向可达的节点被标记为活跃，其余全部删除（原文式 4、5）：

$$
V_{\text{live}} = \texttt{backward\_reachable}(V_{\text{output}}, E), \qquad G' = G[V_{\text{live}}]
$$

这一步清掉追踪时引入的调试残留、梯度相关分支和死子表达式。

**Pass 2：公共子表达式消除（FXCSEPass）。** 对 $(target, \text{args}, \text{kwargs})$ 三元组做 hash-consing（原文式 6）。关键细节是 `_fx_node_key` 把参数里的 FX 节点引用转成它们的 `.name` 字符串——这是图内稳定的唯一标识——所以两个节点相等的充要条件是：调用同一算子，且生产者节点相同。后出现的重复节点被 `replace_all_uses_with` 重定向到首次出现的结果，然后删除。

**Pass 3：常量折叠（FXConstantFoldingPass）。** 只折叠参数全是编译期常量（在 FX 语境下即 Python 标量字面量）的节点（原文式 7）。目前覆盖的是 shape 计算、RoPE 频率预计算和追踪引入的 dtype 转换链中出现的恒等算术（$x + 0$、$x \times 1$）。

**Pass 4：注意力融合（FXAttentionFusionPass）。** 这是论文中影响最大的单个优化。`torch.export` 追踪出的标准多头注意力是一条离散的 ATen 算子链（原文式 8）：

$$
Q \cdot K^{T} \rightarrow \texttt{scale} \rightarrow [\texttt{mask}] \rightarrow \texttt{softmax} \rightarrow \cdot V
$$

每个箭头都是一个独立的 FX 节点和一次独立的 NPU dispatch 往返，$N \times N$ 的注意力分数矩阵 $S$ 和概率矩阵 $P$ 会作为中间张量落地。pass 把这整条链替换为一个 `NPUFusedScaledDotProductAttention` 模块，调用 `F.scaled_dot_product_attention`（原文式 9）：

$$
\texttt{SDPA}(Q, K, V) = \texttt{softmax}\!\left(\frac{Q \cdot K^{T}}{\sqrt{d_k}}\right) \cdot V
$$

论文说这是受 FlashAttention 的 IO 感知原则启发，但目标不是 GPU SRAM，而是通过 NNFactory 做 NPU dispatch。模式匹配从每个 `aten.matmul` 节点出发，向前走：可选的 scale、可选的 mask、必需的 softmax、可选的 dropout、最后一个与 V 的 matmul；每个节点必须恰好有一个消费者（有分叉就匹配失败）。一个关键的细节是 **K 转置解包**：QK matmul 的第二个参数已经是 $K^T$，而 SDPA 需要未转置的 $K$ 并在内部转置，所以 pass 要在参数中模式匹配 `aten.transpose`、`aten.permute` 或 `.t()`，把原始 $K$ 恢复出来。每个注意力块减少的节点数（原文式 10）：

$$
\Delta n_{\text{attn}} = n_{QK^T} + n_{\text{scale}} + n_{\text{mask}} + n_{\text{softmax}} + n_{\text{V-mul}} - 1
$$

融合由激进度阈值 $\alpha \in [0, 1]$ 参数化，$\alpha = 0$ 关闭融合，$\alpha = 1$ 融合所有匹配模式。

**Pass 5：算子融合（FXOperatorFusionPass）。** 针对线性投影后紧跟逐点激活的模式，匹配四种：linear+relu、linear+gelu、linear+silu、mm+add（原始矩阵乘后的残差加法）（原文式 11）：

$$
\texttt{Linear}(x) \rightarrow \texttt{ReLU/GELU/SiLU}(y) \mapsto \texttt{NPUFusedLinearAct}(x)
$$

融合模块委托给 `_run_npu_fused_op`，它构建一个包含 matmul 和激活的 NNFactory 计算图，编译一次并按 op_id 缓存。融合后作为单个 NNFactory 图 dispatch 到 NPU，既省掉了线性输出的中间张量，也省掉了激活的那次额外 NPU 往返。

**Pass 6：布局优化（FXLayoutOptimizationPass）。** Intel AI Boost NPU 对连续或 channels-last（NHWC）张量效率最高；经过 transpose 或 permute 的张量不连续，NPU 消费前需要隐式拷贝。pass 查询一张以 ATen 算子名为键的静态表 `NPU_PREFERRED_LAYOUTS`，在检测到非连续张量的输入边界处插入显式 `.contiguous()` 或 `.contiguous(memory_format=torch.channels_last)`（原文式 12）：

$$
x_{\text{NCHW}} \xrightarrow{\texttt{to\_channels\_last}} x_{\text{NHWC}}
$$

一个子 pass 会抵消冗余转换：同一张量上连续两次 `contiguous()` 合并为一次，防止在不动点循环中膨胀图。转换只在最少必要的点插入（embedding 层之后、第一个 NPU dispatch 算子之前）。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：六个 pass 里只有注意力融合和算子融合真正减少节点，DCE/CSE/常量折叠在 GPT-2 上节点增量为 0，布局优化和设备常量插入各增加 1 个节点。论文并没有因此把小 pass 砍掉——它们的价值在于每个 pass 都通过 <code>CompilationResult</code> 结构报告自己的耗时、节点增量和变换细节，让"哪个 pass 在做什么"从黑盒变成可审计的日志。
</div>

### 3.3 Phase 3：降低到 NPUIR

优化后的 FX 图被降低为类型化 IR，每个 FX 节点变成一条带元数据的指令（原文式 13）：

$$
\texttt{NPUIROp} = (\texttt{opcode},\; \texttt{vreg\_in},\; \texttt{vreg\_out},\; \texttt{device},\; \texttt{callable})
$$

- opcode 编码算子类别：`npu.module`（NPU dispatch 的算子）、`cpu.aten.*`（主机侧 ATen 算子）、`cpu.method.*`（张量方法）；
- `vreg_in` / `vreg_out` 是整数虚拟寄存器 ID，抽象地命名输入输出张量；
- device 为 'npu' 或 'cpu'；
- callable 是预解析好的 Python 函数或模块实例。

**设备路由规则简单且确定**（§4.4）：任何名字包含 `_npu_linear_`、`_npu_fused_`、`_npu_mm_` 或 `_npu_addmm_` 的 `call_module` 节点路由到 NPU，其他所有节点（ATen 函数、张量方法、shape 操作）在 CPU 上运行。这种二分类意味着调度器在接触任何硬件之前，就能看到每条指令的设备归属。

参数在降低时冻结：`node.args` 中的每个 FX 节点引用被替换为携带生产指令虚拟寄存器 ID 的 `_RegRef` 标记。运行时执行器直接从活跃寄存器文件中解析这些标记，不做任何属性查找或图遍历。降低通过对 FX 图的一次拓扑遍历完成（原文 Algorithm 1）。

### 3.4 Phase 4 之一：liveness 分析

对每个虚拟寄存器 $r_i$，计算其活跃区间 $[s_i, e_i]$，其中 $s_i$ 是第一次写入的指令索引，$e_i$ 是最后一次读取的指令索引（原文式 14）：

$$
s_i = \min_{j:\,\texttt{output\_reg}(\mathcal{I}_j) = r_i} j, \qquad e_i = \max_{j:\, r_i \in \texttt{input\_regs}(\mathcal{I}_j)} j
$$

两个虚拟寄存器如果区间不重叠（$[s_i, e_i] \cap [s_j, e_j] = \emptyset$）就互不干扰，可以共享同一块物理缓冲区。分析器还会生成一张 `dead_after` 映射，列出每条指令之后哪些寄存器最后一次使用结束，执行器用它及时释放寄存器文件条目。

### 3.5 Phase 4 之二：线性扫描缓冲区分配

论文采用经典的线性扫描寄存器分配算法（Poletto & Sarkar, 1999），把 $N$ 个虚拟寄存器映射到 $M$ 个物理缓冲区槽位（$M \ll N$），复杂度 $O(N \log N)$（原文 Algorithm 2）：

```text
算法 2  线性扫描缓冲区分配
输入：活跃区间 {[s_i, e_i]}，i = 1..N
1  按起点 s_i 升序排序区间
2  active ← ∅；free_pool ← {b_1, ..., b_M}
3  for 每个区间 [s_i, e_i] 按排序依次处理 do
4      把 active 中所有 e_j < s_i 的区间移出，其缓冲区归还 free_pool
5      if free_pool ≠ ∅ then r_i ← pop(free_pool)
6      else 分配新缓冲区 b_{M+1}；M ← M + 1
7      把 (r_i, e_i) 加入 active
8  return reg_to_buf, M
```

实现中有一个 `pinned` 集合，其中的寄存器（例如模型权重）不参与复用，始终独占新缓冲区。缓冲区压缩率定义为（原文式 15）：

$$
\rho_{\text{buf}} = 1 - \frac{M}{N}
$$

论文报告 Transformer 模型上 $\rho_{\text{buf}} = 0.30$–$0.48$，即物理缓冲区比虚拟寄存器少 30–48%。

### 3.6 Phase 4 之三：设备亲和指令调度

调度器在尊重数据依赖的前提下重排 NPUIR 指令，最小化设备切换次数（原文式 16、17）：

$$
\mathcal{I}^{*} = \arg\min_{\mathcal{I}' \in \texttt{topo\_valid}(\mathcal{I})} \delta(\mathcal{I}')
$$

$$
\delta(\mathcal{I}') = \sum_{j=1}^{|\mathcal{I}'|-1} \mathbf{1}\left[\texttt{dev}(\mathcal{I}'_j) \neq \texttt{dev}(\mathcal{I}'_{j+1})\right]
$$

实现是一个基于优先级的拓扑排序：每一步，在所有数据依赖已满足的指令中，优先选择与上一条已调度指令**同设备**的指令；没有同设备指令就绪时才回退到任意就绪指令。这个贪心启发式把连续的 NPU 操作和连续的 CPU 操作聚成最大连续段，相比 FX 原始节点顺序把 $\delta$ 降低 40–65%。

论文给出了切换的代价：每次设备切换约 0.3–0.8 ms（主机与 NPU SRAM 之间的 PCIe/MMIO 数据搬运）。在 32 层的 Llama-3.1-8B 上，调度器把切换次数从 264 降到 93，消除了每推理 50–130 ms 的开销，占总延迟改善的 11.2%。

### 3.7 Phase 4 之四：CompiledNPUExecutor

最终产物是一个直接运行扁平指令流的执行器：初始化寄存器文件（预加载常量 + 输入寄存器），在 `torch.no_grad()` 下顺序执行每条指令，把结果写入输出寄存器，并根据 `dead_map` 及时释放不再活跃的寄存器。与 Python FX 图解释器相比，它有三个性质：所有 callable 预解析、无属性查找开销；物理缓冲区槽位由分配器预先指定、无动态内存分配；指令顺序编译期固定、无运行时融合决策。论文认为正是这三点带来了 P99/P50 比例 1.20 的紧凑尾延迟（基线为 1.27–1.28）。

### 3.8 代价模型与自动调优

Forge-UGC 包含一个无需硬件剖析的启发式代价模型（原文式 18）：

$$
\texttt{Score}(G) = w_1 \cdot n_{\text{ops}} + w_2 \cdot n_{\text{weights}} + w_3 \cdot n_{\text{linear}} + w_4 \cdot d_{\text{graph}} + w_5 \cdot s_{\text{params}}
$$

其中 $n_{\text{ops}}$ 是算子数，$n_{\text{weights}}$ 是权重张量数，$n_{\text{linear}}$ 是线性算子占比，$d_{\text{graph}}$ 是图深度，$s_{\text{params}}$ 是参数量。启用融合时，分数会乘以一个融合加成。分数越低表示越适合 NPU 执行。论文特别强调这个分数**不是**延迟的比例估计。

自动调优编译器在配置空间（原文式 19）$\mathcal{C} = \{\alpha, \lambda, \pi, \iota\}$ 上做网格搜索：$\alpha \in \{0.2, 0.4, 0.6, 0.8, 1.0\}$（融合激进度）、$\lambda \in \{\text{auto}, \text{channels-last}, \text{contiguous}\}$（布局策略）、$\pi \in \{\text{fp16}, \text{int8}, \text{mixed}\}$（NPU 精度）、$\iota \in \{1, 2, 3\}$（不动点最大迭代数）。共 $|\mathcal{C}| = 45$ 个候选，每个只用代价模型评估、不上硬件，选择（原文式 20）：

$$
c^{*} = \arg\min_{c \in \mathcal{C}} \texttt{Score}(G_K(c))
$$

整个过程每个模型不到 200 ms。

### 3.9 三个新指标

**逐 pass 执行时间**（原文式 21）：$\tau(p_k) = t_{\text{end}}(p_k) - t_{\text{start}}(p_k)$，用来分离哪些 pass 贡献编译开销、哪些贡献加速。

**Fusion Gain Ratio**（原文式 22）：

$$
\text{FGR} = \frac{\texttt{CostModel}(\alpha = 0)}{\texttt{CostModel}(\alpha = 1.0)}
$$

大于 1 表示融合降低了代价模型的估计成本。论文明确说 FGR 是**代价模型内部的诊断量**：它量化的是融合把启发式分数降低了多少，而不是墙钟延迟。因为代价模型是结构特征的加权和而非校准过的硬件时间，FGR 与实测加速比不成线性关系——实测的融合延迟收益（16.6–29.6%）另见表 15。

**Compilation Efficiency Index**（原文式 23、24）：

$$
\text{CEI}_{\mathcal{B}} = \frac{S_{\mathcal{B}}}{T_{\text{compile}}^{(s)}} = \frac{L_{\mathcal{B}} / L_{\text{FORGE}}}{T_{\text{compile}}^{(s)}},
\qquad \text{CEI}_{\text{OV}} = \frac{L_{\text{OV}} / L_{\text{FORGE}}}{T_{\text{compile}}^{(s)}}, \quad \text{CEI}_{\text{ONNX}} = \frac{L_{\text{ONNX}} / L_{\text{FORGE}}}{T_{\text{compile}}^{(s)}}
$$

即相对基线 $\mathcal{B}$ 的延迟加速比除以编译秒数。CEI 为 1.0 意味着编译器每秒编译时间换来 $1\times$ 的加速比。论文指出 CEI 在迭代开发和 JIT 部署场景最有意义；对于"编译一次、运行百万次"的生产部署，绝对延迟改善才是主指标。

## 4. 实验与结果

### 4.1 实验设置

| 项目 | 配置 |
|---|---|
| 硬件 | Intel Core Ultra 9 285HX；Intel AI Boost NPU（11 TOPS INT8），驱动 32.0.100.4514；NPU 内存为共享 LPDDR5 72.7 GB；128 GB DDR5-5600；Windows 11 24H2 |
| 模型 | GPT-2 125M（768/12 层/MHA）、Granite-350M（1024/24/MHA）、Qwen2-0.5B（1024/24/GQA）、Llama-3.2-1B（2048/16/GQA）、LFM2-2.6B（2560/32/MHA）、Llama-3.1-8B（4096/32/GQA） |
| 精度 | ≤2.6B 的模型 fp16；Llama-3.1-8B 用 NNFactory 内置的对称 int8 权重量化 + fp16 激活（W-int8/A-fp16），权重约 16 GB → 8 GB |
| 数据集 | WikiText-103（128 token 输入，64 token 生成）；GLUE 的 SST-2（872 条 dev）和 MNLI（9832 条 dev），batch 1，128 token |
| 基线 | OpenVINO 2024.4（NPU 插件，PERFORMANCE_HINT: LATENCY，经 ONNX 转 IR）；ONNX Runtime 1.19（OpenVINO EP，opset 17） |
| 协议 | 10 次预热后 50 次推理；报告均值、P50、P90、P99；3 次独立运行取平均；编译时间端到端包含捕获、优化、降低、代码生成 |
| 数值保真度 | WikiText-103 验证集（217,646 token，滑窗 512 步长 256）困惑度；1,000 条随机序列的 max-abs logit 差；输出分布的 KL 散度 |

### 4.2 编译时间

| 模型 | Forge (ms) | OpenVINO (ms) | ONNX RT (ms) |
|---|---|---|---|
| GPT-2 (125M) | 1,000 | 6,930 | 7,271 |
| Granite-350M | 1,420 | 9,840 | 10,320 |
| Qwen2-0.5B | 1,680 | 11,240 | 11,890 |
| Llama-3.2-1B | 2,340 | 18,520 | 19,840 |
| LFM2-2.6B | 3,850 | 32,160 | 34,280 |
| Llama-3.1-8B | 6,720 | 58,430 | 62,150 |
| 加速范围 | — | 6.9–8.7× | 7.3–9.2× |

Forge-UGC 的编译时间随层数近似线性（$T_{\text{compile}} \approx 210 \cdot L$ ms），两个基线则是超线性（$T \propto L^{1.4}$）。更有意思的是阶段分解（§7.2，GPT-2）：FX 捕获占 773.5 ms（78.4%），六个 pass 合计 208 ms（21.1%），降低、分配、调度合计只有 8 ms（0.8%）。也就是说 Forge-UGC 自己的编译贡献只有约 216 ms，其余是 `torch.export` 本身——论文坦言，再想提速就得让图捕获更快。

### 4.3 图节点缩减

| 模型 | 初始节点 | 最终节点 | Δ | % |
|---|---|---|---|---|
| GPT-2 (125M) | 403 | 333 | −70 | −17.4% |
| Granite-350M | 782 | 636 | −146 | −18.7% |
| Qwen2-0.5B | 804 | 652 | −152 | −18.9% |
| Llama-3.2-1B | 562 | 468 | −94 | −16.7% |
| LFM2-2.6B | 1,068 | 834 | −234 | −21.9% |
| Llama-3.1-8B | 1,124 | 896 | −228 | −20.3% |
| 平均 | — | — | — | −18.8% |

在 GPT-2 上，注意力融合单独贡献最大（403 → 344，−14.6%），算子融合其次（344 → 332，−3.5%）。

### 4.4 数值保真度

| 模型 | PPL 前 / 后 | Max-Abs ΔLogit | KL 散度 |
|---|---|---|---|
| GPT-2 (125M) | 29.41 / 29.41 | 6.2e-6 | 1.8e-10 |
| Granite-350M | 16.22 / 16.22 | 8.4e-6 | 3.2e-10 |
| Qwen2-0.5B | 14.87 / 14.87 | 7.1e-6 | 2.7e-10 |
| Llama-3.2-1B | 9.76 / 9.76 | 9.8e-6 | 4.1e-10 |
| LFM2-2.6B | 7.52 / 7.52 | 1.2e-5 | 6.3e-10 |
| Llama-3.1-8B | 6.24 / 6.24 | 2.1e-5 | 8.4e-9 |

fp16 模型的 logit 差都在 $1.2\times 10^{-5}$ 以内，KL 在 $10^{-10}$ 量级；8B 模型略大的差异来自 NNFactory dispatch 层的 int8 权重量化，而非图优化 pass。

### 4.5 端到端延迟与能耗

| 模型 | Forge 均值 (ms) | OpenVINO 均值 (ms) | ONNX RT 均值 (ms) | 相对最佳基线 |
|---|---|---|---|---|
| GPT-2 (125M) | 6.82 | 8.45 | 9.13 | −19.3% |
| Granite-350M | 9.41 | 12.67 | 13.28 | −25.7% |
| Qwen2-0.5B | 11.83 | 15.42 | 16.21 | −23.3% |
| Llama-3.2-1B | 18.24 | 24.81 | 26.37 | −26.5% |
| LFM2-2.6B | 31.56 | 45.23 | 48.14 | −30.2% |
| Llama-3.1-8B | 62.48 | 91.37 | 97.82 | −31.6% |

P99 尾延迟尤其突出：Forge-UGC 的 P99 比 P50 高 6–15%，两个基线是 21–27%；P99/P50 比例 Forge 为 1.20，基线为 1.27–1.28。能耗（通过 Intel RAPL 读系统级功率，$E = \bar{P}_{\text{active}} \times T$）方面，Forge 平均活跃功率约 10.2 W，OpenVINO 约 11.8 W，ONNX Runtime 约 12.1 W；每次推理能耗相对 OpenVINO 降低 30.2–40.9%，相对 ONNX Runtime 降低 37.0–46.2%，平均分别 −36.1% 和 −41.4%。能耗节省比延迟节省多 5–12 个百分点，因为设备切换减少和缓冲区预分配同时降低了平均功率。

**GLUE 上的结果与任务无关性。** 表 8 在 SST-2 + MNLI（batch 1，128 token，仅分类、无自回归生成）上重复了延迟测试：GPT-2 为 5.94 / 7.36 / 7.95 ms（Forge / OV / ONNX），Llama-3.1-8B 为 54.50 / 79.64 / 85.26 ms，均值降幅 18.2–35.3%，与 WikiText-103 的模式一致。表 24 进一步汇总：相对 OpenVINO 的均值改善在 WikiText-103 上为 −26.4%、GLUE 上为 −26.1%；相对 ONNX Runtime 分别为 −30.2% 和 −29.8%。论文把这种跨数据集的一致性（标准差 <0.3%）归因于优化只作用于图结构而不触碰数据内容。

**延迟随参数量的拟合。** §9.4 对六个模型点做了简单线性拟合（论文自己提醒这是跨 $64\times$ 参数量范围的粗略趋势，不是预测模型）：$L_{\text{FORGE}} \approx 0.007 \cdot P + 6$ ms，$L_{\text{OV}} \approx 0.011 \cdot P + 7$ ms，$L_{\text{ONNX}} \approx 0.011 \cdot P + 8$ ms（$P$ 以百万参数计）。Forge-UGC 的每参数成本低约 30–35%，斜率更小意味着模型越大差距越大。

### 4.6 消融与新指标

| 实验 | 关键数据 |
|---|---|
| pass 级消融（GPT-2，代价模型分数） | 全部 pass 8.64；去掉注意力融合 → 238.34（+2,658%，即 27.6×）；去掉算子融合 → 8.84（+2.3%）；DCE/CSE/常量折叠 → 变化 ≤0.6% |
| 注意力融合的实测延迟收益 | GPT-2 −16.6%，Granite/Qwen −23.6%，Llama-1B −19.7%，LFM2 −28.6%，Llama-8B −29.6% |
| 缓冲区分配 | GPT-2 333 → 218（−34.5%）；Llama-8B 896 → 468（−47.8%） |
| 设备切换 | GPT-2 86 → 50（−41.9%）；Llama-8B 264 → 93（−64.8%）；对应延迟 −4.2% 到 −11.2% |
| 融合激进度 α | 0 → 1.0：代价分数 364.87 → 8.64，节点 403 → 333，融合算子 0 → 24，单调改善 |
| 自动调优 | 代价分数再降 4.2%（GPT-2）到 8.7%（Llama-8B），开销 <200 ms |
| FGR | 42.3（GPT-2）到 67.9（Llama-8B），平均 53.6 |
| CEI | GPT-2：CEI$_{\text{OV}}$ 1.239、CEI$_{\text{ONNX}}$ 1.339；Llama-8B：0.218 / 0.233 |
| 复现性 | 10 次独立运行，编译时间 CV 1.84%，推理延迟 CV 2.05%，节点缩减 CV 0% |

**逐 pass 耗时与随层数的扩展。** 表 10 在 GPT-2 上的逐 pass 计时很能说明问题：DCE 7 ms、CSE 9 ms、常量折叠 11 ms、设备常量插入 21 ms、注意力融合 38 ms、算子融合 72 ms、布局优化 25 ms，合计 208 ms。算子融合是最贵的 pass（占总优化时间 34.6%），但只减了 12 个节点；注意力融合只用 38 ms 却减了 59 个节点，按"每毫秒消除的节点数"算是 1.55 对 0.17，效率相差 9.1×。表 11 进一步显示优化时间随 Transformer 层数近似线性：12 层的 GPT-2 为 208 ms，32 层的 Llama-3.1-8B 为 572 ms（层数 2.67×，时间 2.75×）；层数相同但参数量差 43% 的 Granite-350M 与 Qwen2-0.5B 分别是 382 ms 和 396 ms，说明 pass 的代价由图拓扑（正比于层数）而非张量维度决定，因为 pass 只操作图结构、不做张量级计算。

### 4.7 实验设置的局限

单后端：只在 Intel AI Boost 上验证，Hexagon、XDNA、ANE 都只是"计划中"。单 batch：当前原型只做 batch 1 推理。网格搜索：自动调优是 45 个点的网格，没有贝叶斯优化或学习型代价模型。代价模型未校准：FGR 的 42–68× 与实测 16–30% 延迟收益差距很大，论文自己也说这是启发式的。8B 模型的数值差异混入了 int8 量化，不是纯粹的 pass 保真度测试。能耗测量是系统级 RAPL 读数，无法精确区分 CPU 与 NPU 各自的贡献。此外，论文多处数据表之间存在小幅不一致（例如节点缩减范围在贡献列表中写 14.2–21.8%，表 5 的实际范围是 16.7–21.9%，结论又写 14.2–21.9%），阅读时以表格为准。

## 5. 对端侧编译器 / Depth-First 融合的启示

### 5.1 把缓冲区分配当作编译器的显式阶段

很多端侧编译器把内存规划藏在后端代码生成里，开发者看不到中间张量是怎么复用的。Forge-UGC 的做法——先用 liveness 分析算出每个中间张量的活跃区间，再用线性扫描把它们映射到物理槽位，并报告压缩率 $\rho_{\text{buf}}$——是一个可以直接搬到 Ascend 图编译器里的模式。Ascend 的 UB/L1 容量约束比 Intel AI Boost 的共享内存更紧，线性扫描的"active 列表 + free pool"结构正好可以加一条约束：活跃区间重叠的缓冲区总大小不得超过 UB 容量，超出就强制 spill 到 GM。论文的 `pinned` 集合（权重不参与复用）也值得借鉴：在 Ascend 上常驻 L1 的权重应该 pinned，只复用激活缓冲区。

### 5.2 设备亲和调度：减少 Host–Device 切换的贪心规则

在 NPU 之外还有 CPU 回退算子（embedding 查表、最后的 layer norm 等）的场景里，Forge-UGC 的"优先选同设备的就绪指令"贪心规则非常实用。在 Kirin / Ascend 这类 Host 侧调度开销不可忽视的平台上，把连续的 Device 算子聚成一段、把 CPU 算子聚成另一段，可以减少 Host–Device 同步次数。前提是编译器对每个算子的设备归属有确定性的判断（论文用命名约定，更稳妥的做法是用算子支持列表），而且算子之间没有必须交叉的数据依赖。

### 5.3 融合 pass 的可审计性：每个 pass 都要报告"做了什么"

论文的 `CompilationResult` 结构（`fx_nodes_before`、`fx_nodes_after`、`fx_fused_ops`、`fx_attention_fused`）和逐 pass 计时，是本系列里值得直接照搬的工程实践。对本系列关注的 Depth-First 融合来说，一个融合 pass 至少应该能回答：它匹配了哪些模式、每个模式触发了几次、融合后中间张量减少了多少字节、pass 本身花了多少毫秒。没有这些日志，融合 pass 的回归排查只能靠对比最终延迟。

### 5.4 注意力融合的模式匹配细节

K 转置解包是论文里最实用的一个工程细节：$QK^T$ 的第二个参数在 FX 图里往往是 `aten.transpose` 或 `.t()` 的结果，融合到 SDPA 时必须把它剥掉。任何在自己的 IR 上做注意力模式匹配的编译器都会遇到同样的问题。另一个值得注意的约束是"每个节点必须恰有一个消费者"——这是保守但安全的匹配条件，有分叉的注意力子图直接放弃融合。

### 5.5 对"融合越激进越好"的再审视

论文的消融（表 17）显示在 NPU 上 $\alpha = 1.0$ 单调最优，并解释为 NNFactory 把整个融合子图作为单次调用 dispatch，消除了逐算子开销。这个结论在 Forge-UGC 的场景里成立，因为它的"融合"其实是把子图交给 NNFactory 一次 dispatch，而不是生成一个真正的大 kernel。但在生成单一大 kernel 的编译器（例如 Depth-First 融合生成的 mega-kernel）里，更激进的融合意味着更大的片上缓冲需求、更长的单 kernel 执行时间，以及——正如上一篇（12）所讨论的——更高的瞬时电流。所以" $\alpha = 1.0$ 最优"这个结论不能直接迁移，需要结合目标硬件的 dispatch 模型来判断。

### 5.6 两个指标怎么用、怎么不用

FGR 的教训是：代价模型内部的分数比不能当加速比宣传。如果你要在自己的编译器里定义类似的融合收益指标，要么把它明确标注为"诊断量"，要么用实测延迟替换代价模型分子分母。CEI 则适合在需要频繁重编译的场景（模型调试、超参搜索、端侧原型）下比较编译器；在端侧产品的"编译一次、部署百万台"模式下，它的意义有限，应该看绝对延迟和 P99。

### 5.7 确定性执行与尾延迟：和功耗突发问题的另一个交集

Forge-UGC 的执行器有三个"确定性"：指令顺序编译期固定、缓冲区预分配、callable 预解析。论文把这归为 P99/P50 比例 1.20 的来源。从本系列上一篇（12）的角度看，确定性还有另一层价值：当每次推理的指令流和调度都相同时，电流波形也是可复现的，PAPR 这类峰值指标的测量才有稳定的统计基础；反过来，如果运行时有动态融合决策和动态内存分配（论文认为 OpenVINO 和 ONNX Runtime 正是如此），每次推理的电流尖峰位置都可能漂移，给低电量场景的稳定性验证带来麻烦。这是"确定性调度"在延迟之外的一个不太被提起的好处。

## 6. 局限与开放问题

**"通用"尚未兑现。** 论文的标题和摘要都在讲通用图编译器，但实验只有 Intel 一个后端。Phase 2 的 pass 和 Phase 3 的 NPUIR 确实与硬件无关，但 NPUIR 的设备路由靠的是模块命名约定，这本身就是一个与 Phase 2 的命名强耦合的设计，换后端时需要重新定义。

**与基线的比较不完全对等。** 两个基线都要先导出 ONNX，Forge-UGC 直接从 FX 图开始；论文承认 78% 的编译时间来自 `torch.export`，所以 6.9–9.2× 的编译加速中有一部分来自"少走一步导出"而非 pass 设计本身。推理延迟方面，基线用的是 OpenVINO EP 跑 ONNX Runtime，与 OpenVINO 直跑的差异不大，但两个基线都依赖同一套 OpenVINO NPU 插件，可能存在共同的优化空间未被挖掘。

**代价模型过于粗糙。** 式 (18) 是五个结构特征的加权和，权重如何确定论文未说明；FGR 42–68× 与实测 16–30% 的差距说明它对延迟的预测能力有限。自动调优也只在这个粗糙模型上做网格搜索，调优后的配置在真实硬件上是否最优，论文没有单独验证。

**单 batch、固定 opcode 集合。** 原型不支持 batch 推理；NPUIR 的 opcode 集合固定，自定义算子注册尚未支持。

**开放问题。** 论文在 §10 提到两个正在测试的扩展：Triton kernel 编译集成（受 Hexagon-MLIR 启发）和基于运行时遥测的"自演化"编译器模块。前者决定 Forge-UGC 能否从"子图 dispatch 编排器"进化为真正的 kernel 级编译器；后者能否在不同的部署目标之间迁移调优结果，是值得关注的点。

## 7. 面试与工作中怎么讲这篇

**Q：Forge-UGC 的融合和 TVM / FlashAttention 式的融合有什么本质区别？**

A：它不生成 kernel。注意力融合是把 $QK^T \to$ scale $\to$ mask $\to$ softmax $\to \cdot V$ 这条 ATen 算子链替换成一次 `scaled_dot_product_attention` 调用，算子融合是把 Linear + 激活打包成一个 NNFactory 图，两者都是把多个算子合并成**一次 NPU dispatch**，由 Intel 的 NNFactory 在下面执行。所以它的融合收益主要来自减少 dispatch 往返和中间张量，而不是 kernel 内部的 IO 复用。

**Q：线性扫描缓冲区分配在这里解决什么问题？压缩率是多少？**

A：把 $N$ 个虚拟寄存器（中间张量）映射到 $M$ 个物理缓冲区，$M \ll N$，$O(N \log N)$。按起点排序区间，维护 active 列表和 free pool，区间结束就归还缓冲区。Transformer 模型上压缩率 $\rho_{\text{buf}} = 1 - M/N$ 为 30–48%，Llama-3.1-8B 上 896 → 468。

**Q：FGR 是 42–68×，为什么实测延迟只快了 16–30%？**

A：FGR 是代价模型分数的比值（$\alpha = 0$ 的分数除以 $\alpha = 1$ 的分数），而代价模型是结构特征的启发式加权和，没有校准到墙钟时间。论文自己反复强调 FGR 是诊断量，不是加速比。

**Q：它为什么不用 torch.compile 的自定义后端机制？**

A：三个原因：自定义后端 API 不提供在 Dynamo 捕获和代码生成之间插入自定义 pass 的钩子；Intel NNFactory 要求"先编译再运行"的模型，与 torch.compile 假设 kernel 是可调用的 Python/Triton 函数不匹配；Inductor 的缓冲区调度器面向 GPU，不是可插拔组件。

**Q：如果要把这套方法移植到 Ascend，最难的一步是什么？**

A：Phase 4。Phase 2 的 pass 和 Phase 3 的 IR 可以复用，但设备路由规则、缓冲区的容量约束（UB/L1 比共享内存紧得多）和 dispatch 接口都要重写；而且 Ascend 上融合通常意味着生成单个大 kernel，不像 NNFactory 那样把子图当一个 dispatch 单元，所以"融合越激进越好"的结论需要重新验证。

## 8. 参考资料

- 原文：[FORGE-UGC: FX Optimization & Register-Graph Engine — Universal Graph Compiler](https://arxiv.org/abs/2604.16498)（arXiv:2604.16498v1，2026-04）
- 线性扫描寄存器分配：Poletto & Sarkar, "Linear Scan Register Allocation", TOPLAS 1999
- 注意力融合的灵感来源：FlashAttention（[arXiv:2205.14135](https://arxiv.org/abs/2205.14135)）、FlashAttention-2（[arXiv:2307.08691](https://arxiv.org/abs/2307.08691)）
- 图替换相关工作：TASO（[arXiv:1902.03846](https://arxiv.org/abs/1902.03846)）
- 对比的编译器基础设施：TVM（[arXiv:1802.04799](https://arxiv.org/abs/1802.04799)）、MLIR（[arXiv:2002.11054](https://arxiv.org/abs/2002.11054)）、torch.compile / Inductor（[arXiv:2305.05330](https://arxiv.org/abs/2305.05330)）、IREE（[iree.dev](https://iree.dev)）
- 同期工作：Hexagon-MLIR（arXiv:2602.19762，论文引用为 Absar et al., 2026）
- 底层 NPU 接口：Intel NPU Acceleration Library（NNAL）的 `run_matmul()` 与 NNFactory

<!-- 事实核对记录
1. 编译快 6.9–9.2×、延迟低 18.2–35.7%、能耗低 30.2–40.9%、logit 差 <2.1e-5、KL <8.4e-9：来自摘要、§1.5 与 §7 各表；
2. 表 4 编译时间、表 5 节点缩减、表 6 数值保真度、表 7 延迟、表 9 能耗、表 10–22 消融与新指标的全部数值：逐项来自 §7、§8 对应表格；
3. 阶段分解 773.5 ms / 208 ms / 8 ms 与 78.4% / 21.1% / 0.8%：来自 §7.2 图 3 说明；
4. 设备切换每次 0.3–0.8 ms、Llama-3.1-8B 切换 264 → 93、占总延迟改善 11.2%：来自 §4.5.3 与 §8.8；
5. 硬件配置、模型规格、精度策略、数据集、基线版本、评测协议：来自 §6.1–6.5；
6. 作者机构：arXiv HTML 版仅显示上标"1"，未抓到机构名称，本文未标注；§4.7 中提到的表格间小幅不一致（节点缩减范围）为论文原文本身的差异；
7. §5 中关于 Ascend UB/L1 容量约束、pinned 权重、dispatch 模型差异的讨论为本文作者推演，非论文原文。
-->
