---
title: AI Infra 论文精读（15）：动流静图——移动 NPU 静态编译图上的 KV Cache 复用
date: 2026-12-23 16:00:00
categories: [论文精读, LLM on NPU]
tags: [论文精读, ai-infra-papers, AI-Infra, LLM, NPU, 端侧, KV-Cache, Prefill, 推理, 性能优化]
math: true
mermaid: true
---

> 论文：Dynamic Flow, Static Graph: KV Cache Reuse for Efficient LLM Serving on Mobile NPUs（Zhengxiang Huang, Shengheng Chen, Chaoyue Niu 等，上海交通大学 & 阿里巴巴集团，EuroSys '27）· [arXiv:2609.34727](https://arxiv.org/abs/2609.34727) · 代码：论文未给出官方代码链接 · 本文约 16000 字，阅读约 65 分钟。覆盖范围：arXiv 全文（含附录 A–G、算法 1–4、式 1–9）。
> 标注约定：**【原文】**= 论文明确写出的内容（附节/式/图表号）；**【推导】**= 本文明示的推导或解释；**【推演】**= 本文作者的工程推演；**【假设】**= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | Dynamic Flow, Static Graph: KV Cache Reuse for Efficient LLM Serving on Mobile NPUs |
| 作者与机构 | Zhengxiang Huang、Shengheng Chen、Chaoyue Niu（通讯作者）、Yujie Sun、Zhaode Wang、Zeyu Zhao、Chengfei Lv、Fan Wu、Guihai Chen；上海交通大学、阿里巴巴集团 **【原文】** |
| 发表时间、会议或期刊 | EuroSys '27（22nd European Conference on Computer Systems，2027 年 4 月 19–23 日，摩洛哥拉巴特），DOI 10.1145/3842654.3848526；arXiv 2609.34727 **【原文】** |
| 原文与官方代码链接 | [arXiv:2609.34727](https://arxiv.org/abs/2609.34727)；论文正文与附录均未给出官方代码仓库 **【原文】** |
| 研究领域 | 端侧 LLM 推理系统；跨请求 KV Cache 复用（前缀 + 非前缀）；移动 NPU 上的静态图执行 |
| 研究对象及硬件平台 | ExecuTorch + Qualcomm QNN HTP 后端；Hexagon NPU V75 / V79 / V81（分别对应 Snapdragon 8 Gen 3 / 8 Elite / 8 Elite Gen 5，即 Meizu 21、Xiaomi 15 Pro、Honor Magic 8，Table 2）**【原文】** |
| 阅读难度与前置知识 | 中高。需要：Transformer prefill 与 KV cache、RoPE 位置编码、选择性重算（CacheBlend）、INT8/INT4 量化与 Hadamard 旋转（SpinQuant）、动态规划、移动 SoC 存储层级（TCM / LPDDR / Flash） |
| 复现条件 | 一台带 Hexagon NPU 的 Android 手机 + ExecuTorch HTP 后端；需自行实现静态选择性重算图（含 chunk-pad-mask、scatter-gather、FP16 偏差计算）、多静态图 DP 调度器、SQLite 元数据 + 外部文件的 KV 存储与预取/驱逐策略。无公开代码，复现成本高 |

**一句话总结**：把云端"按需选 token 重算"的动态非前缀 KV 复用算法，改造成一组**预先编译好的静态 NPU 图**（chunk-pad-mask 吸收形状动态性、FP16 偏差计算吸收数值动态性、DP 合并 chunk 吸收复用模式动态性），再用**分层 KV 存储与二维流水**把搬运藏到计算后面。

- **原来有什么问题**：端侧长上下文 prompt 的 TTFT 随长度近线性增长，2k token 就到数秒；相同长度下移动 NPU 比云端 GPU 慢 2–5 倍（§1，Figure 1）。云端 KV 复用方案（vLLM/SGLang 前缀缓存、CacheBlend 非前缀重算）依赖可编程 GPU 和充裕带宽，无法直接搬到静态图 NPU。
- **作者发现了什么**：非前缀选择性重算有 5 种动态性（§2.1，Figure 4），其中 4 种可以用固定形状 + 掩码 + scatter-gather 在图内消化；第 5 种（复用模式动态性）本质上是"用哪张静态图、每次塞多少 token"的调度问题。此外，新 token 总是被重算，因此可以安全地"搭车"到选择性重算图里（§4.2）。
- **提出了什么**：图内机制（chunk-pad-mask、强制末 token、scatter-gather、FP16 偏差 + $1/\sqrt{D_{head}}$ 缩放）、按负载分布最小化期望延迟的静态图尺寸配置（式 2、3）、多静态图 DP 合并调度（式 4，附录 B 算法 1–3）、树–哈希–语义混合的闪存 KV 库、代价感知预取/驱逐（式 6–9）、chunk × shard 二维 IO–CPU–NPU 流水（§6）。
- **效果如何**：相对 ExecuTorch 无复用，prefill 加速 1.5×–5.4×；相对前缀缓存 1.3×–2.5×；TTFT 降低 40%–60%，精度损失 ≤ 4%；能耗降低 52%–77%（Xiaomi 15 Pro，Qwen3-4B，Table 3）**【原文 §7】**。
- **有哪些限制**：消融只在单一配置上做（Qwen3-1.7B / LoCoMo / Xiaomi 15 Pro）；局部性模型的权重与函数形式未给出；多张静态图之间的切换开销未讨论；仅在 Qualcomm HTP 上实测；$r$ 固定为 0.25，未报告对 $r$ 的敏感性。

**全文阅读地图**：背景（§2：三类 token、CacheBlend 流程、移动 NPU 与存储层级）→ 瓶颈（§3：动态性 vs 静态性；56 MB 的 KV 与 200 ms 的闪存加载）→ 核心洞察（§4.1：chunk-pad-mask 与期望延迟最优尺寸；§4.2：新 token 可搭车 → DP）→ 算法（式 4，附录 B）→ 实现（§5 分层存储、附录 C/D 的 LCS 与 SQLite 组织、§6 二维流水）→ 实验（§7：三工作负载 × 四模型 × 三手机）→ 局限（见本文 §11）。

## 3. 背景知识与技术演进

### 3.1 技术演进：从"每次全算"到"静态图上的选择性重算"

**【原文】** 部分依据 §2.1、§8；**【推导】** 部分是本文对演进脉络的归纳。

1. **最原始的方案：每个请求全量 prefill。** 为什么？因为简单且无损：KV cache 只在单个请求的 decode 阶段内复用，请求结束即丢弃。计算量 $O(n \cdot d^2)$（$n$ 为 prompt 长度），数据流是逐层逐 token 写 KV、再读 KV 做注意力。当应用开始"把历史对话、检索到的文档、技能描述都塞进 prompt"时，同一份上下文被反复计算，TTFT 随 $n$ 线性上升（Figure 1(a)）。

2. **第一次改进：前缀缓存（prefix caching）。** vLLM 的 PagedAttention（Kwon et al., 2023）把 KV 分页管理，SGLang 的 RadixAttention（Zheng et al., 2024）用基数树组织跨请求共享的前缀，ChunkAttention（Ye et al., 2024）进一步做前缀感知的 KV 块共享。由于前缀的 KV 不依赖后续 token，这种复用是**无损**的 **【原文 §2.1】**。遗留问题：只对"位于 prompt 开头的连续公共前缀"有效。

3. **第二次改进：非前缀复用。** Prompt Cache（Gim et al., 2024）直接复用非前缀 chunk 的 KV，但由于丢失了位置依赖和跨 chunk 注意力，精度显著下降 **【原文 §2.1】**。CacheBlend（Yao et al., 2025）走了折中路线：在前几层比较"缓存 KV"和"全量重算 KV"，选出偏差最大的 top-$K$ 个 token 在后续层重算，其余直接复用；由于 KV 偏差跨层强相关，前几层的选择对后面仍然有效。计算量降到全量的 $r$ 倍（$r$ 为重算比例）**【原文 §2.1】**。遗留问题：这是为 GPU 上的 batch 推理设计的，整个流程充满了 GPU 喜欢而 NPU 讨厌的动态性。

4. **并行的存储侧演进：云端 KV 存储系统。** Mooncake（Qin et al., 2025）以 KV 为中心、用本地存储换重算；RAGCache（Jin et al., 2025）用知识树组织检索增强的 KV；LMCache（Liu et al., 2025a）提供统一的 KV 缓存层；InfiniGen（Lee et al., 2024）只预取"必要"的 KV。它们都假设 GPU 侧带宽为 TB/s 级、DRAM 为数百 GB 到 TB 级 **【原文 Table 1】**。

5. **端侧引擎的现状。** ExecuTorch、MLC-LLM、llama.cpp、MediaPipe、mllm（Xu et al., 2025）、PowerInfer 2（Xue et al., 2024）等工作集中在高效 GEMM 核、异构调度、量化、稀疏性上；**它们对跨请求 KV 复用、运行时分层 KV 管理和无损非前缀复用几乎没有支持** **【原文 §1、§8】**。

6. **本文的位置。** 它是第一个在移动 NPU 上实现前缀 + 非前缀 KV 复用的系统：不是发明新的复用算法（算法沿用 CacheBlend），而是**把动态算法编译到静态执行模型上**，并补齐端侧缺失的存储层级与流水调度 **【原文 §1】**。

### 3.2 关键前置概念

**KV cache 与 prefill/TTFT。** Transformer 对第 $i$ 个 token 计算每层的 Key/Value 张量并缓存；prefill 阶段处理整个 prompt，首 token 延迟即 TTFT。最小例子：$d_{head}=128$、28 层、8 个 KV 头、INT8 量化，则每 token 的 KV 为 $2\times28\times8\times128=57{,}344$ 字节 ≈ 56 KB——这正是论文给出的 Qwen3-1.7B 数值 **【原文 §3.2】**；【推导】该数值与上述结构反推一致（具体头数以模型配置为准）。

**三类 token。** 前缀可复用 token（位于与历史 prompt 相同的开头）、非前缀可复用 token（chunk 内容相同但位置不同）、新 token **【原文 §2.1，Figure 3】**。

**RoPE 重旋转（rerotation）。** 非前缀 chunk 的 KV 是在"旧位置"下算出来的；放到新 prompt 的新位置时，K 张量需要按位置差重旋转。端侧量化流程还要额外做 SpinQuant 的 Hadamard 变换反变换与反量化/再量化 **【原文 §6.1】**。

**静态图与 AOT 编译。** 移动 NPU 的矩阵单元按固定形状的 tile 流水处理张量（Qualcomm 称 HMX tile），图构建、优化、编译只能离线完成；Qualcomm HTP、MediaTek APU、Apple ANE 都是这个模式 **【原文 §2.2】**。一个直接的后果：**一张静态图跑一次的耗时几乎与有效 token 数无关**——塞 1 个 token 和塞满付出的代价一样，这是本文 DP 调度器要利用的核心事实。

**端侧存储层级。** Cache/TCM 2–8 MB；CPU LPDDR 8–16 GB、约 60 GB/s；Flash 128 GB–1 TB、约 500 MB/s。对比云端：HBM 1–3 TB/s、CPU DRAM 50–300 GB/s、分布式存储 0.5–2 GB/s **【原文 Table 1】**。注意云端"最慢"的分布式存储仍比手机闪存快 1–4 倍。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 全量 prefill（ExecuTorch 原始实现） | 每请求独立计算全部 KV | 无损、实现简单 | 重复上下文反复计算，TTFT 随长度线性增长 | 跨请求复用 KV，只重算偏差大的 token |
| 前缀缓存（vLLM / SGLang / ChunkAttention） | 基数树匹配相同前缀直接复用 | 无损；前缀命中时几乎零开销 | 只覆盖开头连续前缀；端侧内存小导致频繁驱逐 | 保留前缀树，并增加非前缀复用 |
| Prompt Cache 直接非前缀复用 | 内容相同的 chunk 直接拿 KV | 复用空间大、计算最少 | 丢失位置依赖与跨 chunk 注意力，精度下降约 30%（§7.2） | 选择性重算 top-$K$ 偏差 token |
| CacheBlend（云端） | 前几层比偏差、重算 top-$K$ | 精度损失小、计算降到 $r$ 倍 | 依赖 GPU 动态执行与 TB/s 带宽 | 把算法映射到静态图 + 分层存储 + 流水 |
| 云端 KV 存储系统（Mooncake / RAGCache / LMCache） | 分布式、多级 KV 池 | 容量大、带宽高 | 不适配手机带宽与容量 | 树–哈希–语义混合闪存库 + 代价感知预取/驱逐 |
| 端侧引擎（mllm / PowerInfer 2 / MNN） | 高效 kernel、异构、稀疏 | 单请求性能好 | 无跨请求 KV 复用 | 在其上增加复用层与调度器 |

## 4. 问题定义与瓶颈分析

### 4.1 输入、输出、目标、约束与假设

**【原文】** 综合 §2–§3；**【推导】** 为本文整理。

- **输入**：一个 token 序列，在运行时被划分为有序的段 $P_j=(s_j,e_j,p_j)$，$p_j\in\{0,1,2\}$ 分别表示前缀可复用、非前缀可复用、新 token（附录 B）。段可以任意交错（动态性 ⑤）。
- **输出**：一组静态图调用序列（选择性重算图 SR 或 prefill 图 P，每次调用的 token 区间），以及重算后写回的 KV cache；目标是最小化总延迟 $T[L-1]$。
- **硬约束**：所有图调用必须匹配预编译的固定形状 $L_S$ 或 $L_P$；SR 图每次调用中被强制重算的新 token 数 $\Delta$ 必须满足 $\Delta\le\lfloor q\cdot r\rfloor$（$q$ 为剩余容量，$r$ 为最小重算比例）；末 token 必须被选中；KV 的加载、重旋转、存储必须与 NPU 执行正确同步。
- **评价指标**：平均 TTFT（ms）、任务精度、prefill 平均功率与能耗（Android BatteryManager）**【原文 §7.1】**。注意三者不是一回事：TTFT 是延迟，功率是瞬时速率，能耗 = 功率 × 时间；论文报告功率基本持平（6.34 W vs 6.68 W）而能耗随延迟同步下降 **【原文 §7.2】**。
- **假设**：单用户、batch size = 1；代表性负载的长度分布 $\mathrm{freq}(n)$ 可离线采集；同一请求内 token 顺序不变；KV 用 INT8（SpinQuant）存储，权重大体 INT4，激活 UINT16 **【原文 附录 A】**。

### 4.2 根因与表象

**表象**：端侧 TTFT 高。直接原因是 prefill 计算量大，但深层原因有两层：

**根因一（计算侧）：算法是动态的，硬件是静态的。** §2.1 列出 5 种动态性 **【原文 Figure 4(a)】**：① 输入形状动态；② 重算 token 子集动态；③ 数值范围动态——$\Delta KV[i]=\|KV_{\text{layer }0}[i]-\widehat{KV}_{\text{layer }0}[i]\|_F^2$（式 1）的取值从 0 到 2000，且不同 prompt 分布差异很大（Figure 4(b)），静态 INT8/INT16 量化会上溢或下溢；④ 末 token 必须被选中；⑤ 复用模式动态。§3.1 把它们对应到具体冲突：形状动态 ↔ 固定张量尺寸，流程动态 ↔ 固定算子图，数值动态 ↔ 固定量化参数，模式动态 ↔ 固定调用策略 **【原文 §3.1】**。

**根因二（存储侧）：KV 大，带宽小，容量紧。** 一个 1024 token 的 prompt 对应 56 MB 的 KV；在 Xiaomi 15 Pro 上从闪存加载并映射进内存池约 200 ms **【原文 §3.2】**。【推导】这相当于有效带宽约 $56\,\text{MB}/0.2\,\text{s}\approx 280$ MB/s，仅是 Table 1 标称 500 MB/s 的一半多——"映射进内存池"本身就有开销。如果这段加载不能藏到计算后面，它足以吃掉复用带来的收益。

### 4.3 最小反例：为什么"直接搬云端方案"不成立

**【推演】** 假设云端 CacheBlend 原样搬到 HTP：GPU 上可以用一个 kernel 对变长 token 做 top-$K$，但 NPU 图的形状在编译期就固定。一种朴素做法是"按 token 类型逐个调用图"：非前缀 token 走 SR 图，新 token 走 prefill 图。设 SR 图容量 8、prefill 图容量 2、每 token 延迟 SR 0.625 ms、prefill 1.5 ms（比例与论文 Figure 7(b) 的 2–3 倍一致）。考虑 6 个非前缀 token 接 3 个新 token：朴素方案是 SR 调用 1 次（6 个有效 token，浪费 2 个槽位）+ prefill 调用 2 次，共 $5+3+3=11$ ms；而把 1 个新 token 搭进 SR 图、剩下 2 个新 token 用 1 次 prefill，只需 $5+3=8$ ms，省 27%。这就是 §4.2 DP 要系统性解决的问题，本文 §7 会完整手推。

另一个反例是数值方面的：**【原文】** 把偏差计算直接量化到 INT8/UINT16 会显著掉精度（§4.1），所以必须在图里保留 FP16 片段并加 $1/\sqrt{D_{head}}$ 缩放防溢出。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：本文要解决的不是"要不要复用"，而是"复用算法如何在固定形状、固定量化参数、固定调用模式的硬件上跑得比全量 prefill 更快"，同时让 56 MB 量级的 KV 搬运不出现在关键路径上。</div>

## 5. 核心洞察与创新点

### 5.1 创新一：chunk-pad-mask + 强制末 token + scatter-gather（图内）

- **观察到什么**：选择性重算的 5 种动态性里，①②④ 都只影响"哪些 token 参与计算"，而不改变算子的种类和连接方式 **【原文 §4.1】**。
- **为什么可利用**：固定形状图可以处理"变长"输入，只要多出来的槽位被掩码排除；top-$K$ 的"选谁"是数据相关的，但"做 top-$K$"这个算子本身是静态的。
- **改变了哪一步**：把非前缀 token 切成 $L_S$ 大小的片，不足则补齐（pad）；在偏差计算前加有效掩码，补齐位不参与 top-$K$；用掩码保证末 token 必被选中（Figure 6 绿色箭头）；top-$K$ 之后用 scatter-gather 把重算的 KV 写回被复用的 KV cache 对应位置 **【原文 §4.1，Figure 6】**。
- **收益来源与代价**：收益是把"重算比例 $r$"的计算量真正落到 NPU 上；代价是补齐带来的浪费（由 §5.2 的尺寸优化和 §5.3 的 DP 合并共同压缩）和 gather/scatter 的额外访存。
- **去掉会怎样**：没有掩码，补齐位可能被选进 top-$K$，既浪费重算槽位又可能把无效值写回 KV；没有强制末 token，最后一步的 logits 无从产生，decode 无法启动。

### 5.2 创新二：按负载分布最小化期望延迟的静态图尺寸（式 2、3）

- **观察到什么**：静态图的每 token 延迟在小输入时很高，随输入增大急剧下降，最后缓慢收敛；超过拐点后继续增大图尺寸不再提升硬件利用率，只会增加补齐开销（Figure 7(a)）**【原文 §4.1】**。
- **改变了哪一步**：不再凭经验定图尺寸，而是在 32 的倍数（HMX tile 对齐）中选期望延迟最小者；优化结果是 $L_P=128$、$L_S=512$，SR 图处理非前缀 token 的延迟比 prefill 图低 2–3 倍 **【原文 Figure 7(b)、§7.1】**。
- **去掉会怎样**：消融中禁用图尺寸优化使延迟增加 48% **【原文 §7.4】**。详细推导与手算见本文 §6。

### 5.3 创新三：新 token 可以"搭车"SR 图 → DP 合并 chunk（式 4）

- **观察到什么**：新 token 无论走哪张图都会被完整计算；在 SR 图里它们被强制选中。因此把新 token 塞进未填满的 SR 图调用，不会改变任何 token 的计算语义 **【原文 §4.2】**。
- **为什么可利用**：静态图调用的延迟与填充率无关，浪费的槽位是"免费"的。
- **改变了哪一步**：从"按 token 类型决定调用"变成"在每一步比较两种结尾 chunk 的代价，取全局最优"；约束是 SR 调用中新 token 占用 $\lceil\Delta/r\rceil$ 个容量单位。
- **收益与代价**：Figure 8 的例子中 prefill 调用从 4 次减到 2 次、延迟降约 25% **【原文 Figure 8】**；消融中禁用合并算法延迟增加 23% **【原文 §7.4】**。代价是 $O(L)$ 的 DP 计算（相对 NPU 执行可忽略）。详细手推见 §7。

### 5.4 创新四：树–哈希–语义混合的闪存 KV 库 + 代价感知预取/驱逐

- **观察到什么**：前缀树只能回答"有没有相同前缀"；非前缀复用需要"内容相同的 chunk"（哈希可答）和"内容相近的子串"（需要语义索引 + LCS）；而驱逐前缀链中间的 chunk 会让后代全部退化为非前缀复用（Figure 10、Figure 20）**【原文 §5.2、§5.3、附录 F】**。
- **改变了哪一步**：SQLite 只存元数据（chunk key、prompt 哈希、局部性统计、文件路径），KV 张量作为独立文件放在文件系统上（Figure 19）**【原文 附录 D】**；驱逐代价由"自身重算代价 + 级联代价"组成（式 8、9）；预取/驱逐按局部性得分 $R(c)$ 与代价 $C(c)$ 的乘积排序 **【原文 附录 G】**。
- **去掉会怎样**：换成朴素的 SQLite BLOB 存储，匹配开销高一个数量级、总延迟近乎翻倍；禁用驱逐策略使非前缀命中率降至约三分之一、延迟增加 60% **【原文 §7.4】**。

### 5.5 创新五：chunk × shard 二维流水（§6）

- **观察到什么**：移动 NPU 按模型分片（shard）执行，prompt 又按 chunk 处理；KV 加载是 IO 密集、重旋转是访存密集、NPU 执行是计算密集，三者可以用不同的硬件单元并行 **【原文 §6.1】**。
- **改变了哪一步**：CPU 在 NPU 跑 Chunk 0 的若干 shard 时，准备 Chunk 0 后续 shard 和 Chunk 1 的 KV；新产生的 KV 先标脏、由后台线程在 IO 总线空闲时批量落盘 **【原文 §6.1、§6.2】**。
- **收益**：分片级并行使前缀 chunk 和首个非前缀 chunk 的不可重叠加载延迟减少 4 倍（Figure 12）；禁用流水后延迟变为 1.5 倍，禁用异步存储后延迟近乎翻倍 **【原文 §7.4】**。

### 5.6 新旧方案对照与数据流

| 维度 | 云端 CacheBlend 类方案 | 本文方案 |
|---|---|---|
| 执行模型 | GPU 动态 kernel，变长 shape | 两类预编译静态图（SR $L_S$、P $L_P$） |
| token 选择 | 运行时动态 top-$K$ | 图内 FP16 偏差 + 掩码 top-$K$ + scatter-gather |
| 数值精度 | FP16/BF16 全程 | 偏差与比较 FP16，KV INT8（SpinQuant），激活多为 UINT16 |
| 复用模式 | 一个大 kernel 处理整段 | DP 决定每个结尾 chunk 用哪张图、塞多少 token |
| KV 存取 | HBM / CPU DRAM / 远端存储 | TCM / 共享缓冲 / CPU 内存池 / 闪存 四级 |
| 搬运隐藏 | 带宽充裕，基本不需要 | chunk × shard 二维流水 + 异步落盘 |

```text
              闪存 KV 库 (SQLite 元数据 + 文件)          CPU 内存池 (~1e2 MB)
   前缀树 / 64bit 哈希 / 语义索引 ──预取──▶ 哈希表索引的 KV chunk
          │ 异步加载 (IO 线程)                        │
          ▼                                           ▼
   ┌────────────── CPU：重旋转 (RoPE + Hadamard 反变换/再量化) ──────────────┐
   │                              │ 写入 CPU–NPU 共享缓冲 (~1e1 MB)              │
   ▼                              ▼                                              │
 NPU：DMA 到 TCM ──▶ SR 图 / P 图按 shard 逐个执行 ──▶ 新 KV 标脏 ────────────┘
          (chunk c 的 shard s)            (chunk c 的 shard s+1, c+1 由 CPU 并行准备)
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：五项创新分别对应五种动态性和一条带宽约束：图内机制吸收 ①②③④，DP 吸收 ⑤，分层存储与流水吸收"KV 大、带宽小"。它们互为条件——没有尺寸优化和合并，图利用率低；没有流水，重旋转和闪存加载会重新出现在关键路径上。</div>

图 A（§5）：KV 从闪存到 NPU 的四级存储与并行的三条硬件线——橙色的存储层次、蓝色的 CPU 侧准备、绿色的 NPU 静态图执行；边上标出搬运的是什么、多大。

```mermaid
graph TD
  subgraph ST["闪存 KV 库：SQLite 只存元数据，KV 张量是独立文件"]
    TR["前缀树 / 64 bit 哈希 / 语义索引 + LCS：回答有没有可复用的 chunk"]
    KV["KV chunk 文件（Qwen3-1.7B INT8 约 56 KB/token）"]
    TR --> KV
  end
  subgraph CPUS["CPU 侧：与 NPU 执行并行准备后续 chunk 的 KV"]
    POOL["CPU 内存池（约 10² MB）：哈希表索引的 KV chunk，代价感知预取/驱逐"]
    RR["重旋转：RoPE + Hadamard 反变换 / 再量化（访存密集，放在 CPU）"]
    SB["CPU–NPU 共享缓冲（约 10¹ MB）"]
    POOL --> RR
    RR -->|"重旋转后的 KV 写入"| SB
  end
  KV -->|"IO 线程异步加载，有效约 280 MB/s：1024 token ≈ 56 MB ≈ 200 ms"| POOL
  subgraph NPUS["移动 NPU：只运行预编译的静态图，按 shard 逐个执行"]
    DP["Host 侧 DP（算法 1）：为每个结尾 chunk 选 SR 图或 P 图，决定塞多少新 token"]
    SR["SR 图：一次吃 L_S = 512 个 token 槽，重算 K = ⌊r·L_S⌋ 个"]
    P["P 图（prefill）：一次吃 L_P = 128 个 token 槽"]
    DP --> SR
    DP --> P
    SR --> DIRTY["新 KV 标脏，后台线程在 IO 总线空闲时批量落盘"]
    P --> DIRTY
  end
  SB -->|"DMA 搬到 TCM（2–8 MB），chunk × shard 二维流水"| SR
  SB --> P
  DIRTY -->|"异步写回，藏到 decode 阶段"| KV
  classDef store fill:#ffe0b2,stroke:#ef6c00,color:#000;
  classDef cpu fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef npu fill:#c8e6c9,stroke:#2e7d32,color:#000;
  class TR,KV,POOL,SB store;
  class RR cpu;
  class DP,SR,P,DIRTY npu;
```

*看图要点：NPU 只认两张固定形状的图，一切"动态"都被推到两侧——左侧用前缀树/哈希/语义索引决定复用谁，右侧用 DP 决定每张图吃哪些 token；中间的三级存储与流水负责把 56 MB 量级的搬运从关键路径上抹掉（§9.3）。*

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值范围 | 决策变量？ |
|---|---|---|---|---|
| $n$ | 一次请求中需要某类图处理的 token 数 | 个 | $[1, N]$ | 否（随机量，分布 $\mathrm{freq}(n)$） |
| $\mathrm{freq}(n)$ | 长度为 $n$ 的出现频率 | 无量纲 | $\sum_n \mathrm{freq}(n)=1$ | 否（离线统计） |
| $L_P,\ L_S$ | prefill 图 / SR 图的固定输入长度 | token | 32 的倍数 | **是**（离线） |
| $\mathrm{Latency}_P(L_P),\ \mathrm{Latency}_S(L_S)$ | 单次调用延迟 | ms | 实测 | 否（实测函数） |
| $G$ | 图类型，$G\in\{P,S\}$ | — | — | — |
| $P_j=(s_j,e_j,p_j)$ | 第 $j$ 段的起止与类型 | 索引 | $p_j\in\{0,1,2\}$ | 否（匹配阶段决定） |
| $L$ | 序列总长 $=e_{m-1}+1$ | token | — | 否 |
| $T[i]$ | 处理到位置 $i$ 的最小延迟 | ms | — | 否（DP 状态） |
| $t_s,\ t_p$ | SR 图 / prefill 图每次调用延迟 | ms | 常数 | 否 |
| $r$ | 最小重算比例 | 无量纲 | $(0,1]$，论文取 0.25 | 否（配置） |
| $l_s(i),\ l_p(i)$ | 以 $i$ 结尾可塞进一次 SR / P 调用的最长合法后缀 | token | $\le L_S$ / $\le L_P$ | 否（由 $P,i$ 决定） |
| $q$ | 剩余容量 | 容量单位 | $[0,L_S]$ | 否 |
| $\Delta KV[i]$ | 第 $i$ 个 token 的 KV 偏差 | 无量纲 | 0–2000（Figure 4(b)） | 否 |
| $D_{head}$ | 注意力头维度 | — | 模型常数 | 否 |
| $R(c_i),\ R_s,R_t,R_m$ | chunk 局部性得分及空间/时间/语义分量 | 无量纲 | 归一化后 | 否 |
| $w_s,w_t,w_m$ | 局部性权重 | 无量纲 | 论文未给出 | **未说明** |
| $C_{\mathrm{cpu}},\ C_{\mathrm{flash}},\ C_{\mathrm{cascade}}$ | 驱逐代价 | ms | — | 否 |
| $T_{\mathrm{load}}(c_i)$ | chunk 从闪存加载到内存的延迟 | ms | 实测 | 否 |

### 6.2 式 1：KV 偏差

$$\Delta KV[i]=\left\|KV_{\text{layer }0}[i]-\widehat{KV}_{\text{layer }0}[i]\right\|_F^{2}$$

- **解决什么问题**：决定第 $i$ 个非前缀 token 要不要重算。
- **从哪出发**：Frobenius 范数平方 = 对应元素差的平方和；$KV_{\text{layer }0}[i]$ 是本请求第 0 层真实算出的 K/V 向量，$\widehat{KV}_{\text{layer }0}[i]$ 是缓存中拿来的旧 K/V。
- **每一项含义**：偏差越大，说明该 token 在新上下文下"变了很多"，必须重算；偏差小则可复用。
- **成立条件**：偏差跨层强相关（CacheBlend 的经验观察）**【原文 §2.1】**；比较必须在足够精度下进行。
- **数值例子**：**【推演】** 设某 token 的 K 与 V 各 128 维，每维差 0.1，则 $\Delta KV=2\times128\times0.01=2.56$；若每维差 2.8，则 $\Delta KV\approx 2000$，这正是论文给出的量程上限 **【原文 §2.1】**。
- **边界与数值稳定**：量程跨越三个数量级且分布随 prompt 变化，所以静态 INT8 不可行；论文用 FP16 并乘 $1/\sqrt{D_{head}}$ 把中间张量压回 FP16 可表示范围 **【原文 §4.1】**。【推导】FP16 最大 65504，$\Delta KV$ 本身不会溢出，溢出风险来自求和前的中间量与后续乘法，缩放因子是保守防护。

### 6.3 式 2、3：按负载分布选择静态图尺寸

**第一步，它要解决什么问题。** 给定一类静态图，尺寸 $L$ 定多大，才能让"处理任意长度输入"的期望延迟最小？

**第二步，出发点。** 静态图一次调用耗时是常数 $\mathrm{Latency}(L)$，与填了多少有效 token 无关；长度为 $n$ 的输入需要 $\lceil n/L\rceil$ 次调用。

**第三步，推导。** 由上述两个事实直接得到式 2：

$$\mathrm{Latency}_P(n)=\left\lceil\frac{n}{L_P}\right\rceil\cdot\mathrm{Latency}_P(L_P),\qquad \mathrm{Latency}_S(n)=\left\lceil\frac{n}{L_S}\right\rceil\cdot\mathrm{Latency}_S(L_S)$$

对 $n$ 按负载分布取期望，得到式 3：

$$\mathbb{E}(\mathrm{Latency}_G)=\sum_{n=1}^{N}\mathrm{freq}(n)\cdot\mathrm{Latency}_G(n),\qquad G\in\{P,S\}$$

**第四步，每一项的含义。** $\lceil n/L\rceil$ 是"调用次数"，包含补齐浪费；$\mathrm{Latency}(L)$ 随 $L$ 单调增但每 token 成本递减（Figure 7(a)）；$\mathrm{freq}(n)$ 把"典型长度"信息引入。两项的拉扯是：$L$ 小 → 每次便宜但调用多、利用率低；$L$ 大 → 每次贵但调用少、补齐多。

**第五步，成立条件。** (a) 单次调用延迟只依赖 $L$，不依赖填充率（静态图成立）；(b) 负载分布 $\mathrm{freq}$ 稳定且离线可得；(c) 调用之间无额外切换开销（本文 §11 指出这一点论文未说明）；(d) 候选 $L$ 限定为 32 的倍数。

**第六步，小规模数值手算（【推演】，数值为自造）。** 设单次调用延迟可用线性模型 $\mathrm{Latency}(L)=a+bL$ 近似，取 $a=20$ ms（固定启动开销）、$b=0.4$ ms/token。候选 $L\in\{32,64,128,256,512\}$：

| $L$ | $\mathrm{Latency}(L)$ | 每 token 延迟 |
|---|---|---|
| 32 | $20+12.8=32.8$ | 1.025 |
| 64 | $20+25.6=45.6$ | 0.713 |
| 128 | $20+51.2=71.2$ | 0.556 |
| 256 | $20+102.4=122.4$ | 0.478 |
| 512 | $20+204.8=224.8$ | 0.439 |

假设 prefill 图处理的"新 token 数"分布为：

| $n$ | 48 | 96 | 160 | 300 | 480 |
|---|---|---|---|---|---|
| $\mathrm{freq}(n)$ | 0.25 | 0.20 | 0.20 | 0.20 | 0.15 |

逐项计算 $\lceil n/L\rceil\cdot\mathrm{Latency}(L)$，再按频率加权：

| $L$ | $n=48$ | $n=96$ | $n=160$ | $n=300$ | $n=480$ | $\mathbb{E}[\mathrm{Latency}]$ |
|---|---|---|---|---|---|---|
| 32 | $2\times32.8=65.6\to16.40$ | $3\times32.8=98.4\to19.68$ | $5\times32.8=164\to32.80$ | $10\times32.8=328\to65.60$ | $15\times32.8=492\to73.80$ | **208.28** |
| 64 | $1\times45.6\to11.40$ | $2\times45.6=91.2\to18.24$ | $3\times45.6=136.8\to27.36$ | $5\times45.6=228\to45.60$ | $8\times45.6=364.8\to54.72$ | **157.32** |
| 128 | $1\times71.2\to17.80$ | $1\times71.2\to14.24$ | $2\times71.2=142.4\to28.48$ | $3\times71.2=213.6\to42.72$ | $4\times71.2=284.8\to42.72$ | **145.96** |
| 256 | $1\times122.4\to30.60$ | $1\to24.48$ | $1\to24.48$ | $2\times122.4=244.8\to48.96$ | $2\times244.8\to36.72$ | **165.24** |
| 512 | $1\times224.8\to56.20$ | $1\to44.96$ | $1\to44.96$ | $1\to44.96$ | $1\to33.72$ | **224.80** |

（箭头右侧为乘以频率后的贡献，单位 ms。）最优为 $L_P^*=128$，期望延迟 145.96 ms。校验：$L=64$ 列 $11.40+18.24+27.36+45.60+54.72=157.32$；$L=128$ 列 $17.80+14.24+28.48+42.72+42.72=145.96$。

对 SR 图做同样的事：取 $b=0.15$ ms/token（SR 每 token 更便宜），非前缀长度分布 $n\in\{256,512,768\}$、频率 $\{0.3,0.4,0.3\}$，候选 $\{128,256,512\}$，$\mathrm{Latency}_S(128)=39.2$、$(256)=58.4$、$(512)=96.8$ ms：

| $L_S$ | $n=256$ | $n=512$ | $n=768$ | 期望 |
|---|---|---|---|---|
| 128 | $2\times39.2\times0.3=23.52$ | $4\times39.2\times0.4=62.72$ | $6\times39.2\times0.3=70.56$ | 156.80 |
| 256 | $58.4\times0.3=17.52$ | $2\times58.4\times0.4=46.72$ | $3\times58.4\times0.3=52.56$ | **116.80** |
| 512 | $96.8\times0.3=29.04$ | $96.8\times0.4=38.72$ | $2\times96.8\times0.3=58.08$ | 125.84 |

这组假想分布下 $L_S^*=256$，而论文实测最优为 512。差异来源 **【推导】**：线性模型下每 token 延迟单调下降，最优点完全由 $\lceil\cdot\rceil$ 的阶梯效应决定；真实硬件的每 token 延迟在 512 附近才饱和（Figure 7(a) 的拐点），分布也更偏向长 chunk，于是拐点即最优点。这正说明图尺寸必须**按实测延迟曲线 + 目标负载分布**配置，不能照搬。

**第七步，边界与特殊情况。** (i) 若 $\mathrm{freq}$ 集中在某个 $n_0$，最优 $L$ 倾向取 $\ge n_0$ 的最小 32 倍数（一次调用且少补齐）；(ii) 若负载双峰（很短的系统回复与很长的文档），单一 $L$ 必然妥协——这是单静态图的固有局限，论文用"两类图 + DP"缓解而非消除；(iii) $n$ 恰为 $L$ 的倍数时无补齐；(iv) $N$ 很大时求和项多，但 $\mathrm{freq}$ 稀疏，计算量可忽略。

### 6.4 式 6–9：局部性与驱逐代价（概要）

**【原文】** 式 6：$R(c_i)=w_sR_s(c_i)+w_tR_t(c_i)+w_mR_m(c_i)$，空间（同文档/同前缀树）、时间（LRU+LFU 组合）、语义（共现查找表）三项加权；预取只用空间与语义项，避免污染内存 **【原文 附录 E】**。式 7：CPU 内存池中前缀 chunk 的驱逐代价是其闪存重载延迟 $T_{\mathrm{load}}$，非前缀 chunk 因可被流水隐藏取 0。式 8：$C_{\mathrm{cascade}}=\sum_{c_j\in\mathrm{Des}(c_i)}f(c_j)\cdot\mathrm{Latency}_S(|c_i|)$，即每个后代 chunk 以"前缀命中频率因子"加权、退化为非前缀后多付的 SR 图开销。式 9：$C_{\mathrm{flash}}(c_i)=\mathrm{Latency}_P(|c_i|)+C_{\mathrm{cascade}}(c_i)$。附录 G：按 $R(c)\cdot C(c)$ 排序，高局部性高代价者保留。

**小数值例子（【推演】）**：某 chunk 长 512 token，$t_p=90$ ms（128 token 一次），则 $\mathrm{Latency}_P(512)=4\times90=360$ ms；SR 图处理 512 token 约 $360/2.5=144$ ms。若它有 2 个后代、每个 $f=0.5$，则 $C_{\mathrm{cascade}}=2\times0.5\times144=144$ ms，$C_{\mathrm{flash}}=504$ ms；叶子 chunk 的 $C_{\mathrm{flash}}=360$ ms。在局部性相同的情况下，前缀链中段的 chunk 更应保留。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：式 2、3 的本质是"固定调用成本 × 阶梯状调用次数"对负载分布取期望；式 6–9 的本质是"保留一个 chunk 的价值 = 它将来被用的概率 × 丢掉它的恢复代价"，其中恢复代价要计入前缀链断裂的级联效应。</div>

## 7. 算法执行流程

### 7.1 整体流程

一次请求的处理分为五步 **【原文 §4–§6，附录 B】**：

1. **匹配与分段**：用前缀树找前缀命中；用 64 位哈希找完全相同的非前缀 chunk；用语义索引 + 后缀自动机 LCS（附录 C，算法 4）找子 chunk 级复用。输出有序段列表 $P_j=(s_j,e_j,p_j)$。
2. **图尺寸与参数**：离线按式 3 确定 $L_P,L_S$；运行时读入 $t_s,t_p,r$。
3. **DP 调度（算法 1）**：对每个位置 $i$ 计算两种候选结尾 chunk 的最长合法后缀 $l_s(i),l_p(i)$（算法 3、2），取代价更小者，记录决策。
4. **回溯生成调用序列**：从 $L-1$ 沿 $\mathrm{dec}[\cdot]$ 反向收集 (起点, 图类型)。
5. **执行与流水**：按序列调用 SR/P 图；CPU 并行做 KV 加载与重旋转；新 KV 标脏异步落盘。

每个 SR 调用的张量形状：输入 KV 片 $[L_S, n_{kv}, 2, D_{head}]$（INT8）、有效掩码 $[L_S]$、偏差 $[L_S]$（FP16）、选中索引 $[K]$，$K=\lfloor rL_S\rfloor$ 且为 32 的倍数；输出为写回后的 KV 片。每个 prefill 调用：输入 token id $[L_P]$ 与位置，输出 KV $[L_P,\dots]$ 与（若含末 token）logits。

### 7.2 模块拆解与伪代码

**算法 1（DP 主循环，【原文】附录 B）**：

```text
输入: 段列表 P_j=(s_j,e_j,p_j); SR 容量 L_s, 延迟 t_s; prefill 容量 L_p, 延迟 t_p; 比例 r
输出: T[L-1] 与决策表 dec
1  L ← e_{m-1}+1
2  T[i]←+∞, dec[i]←∅  (i=0..L-1)
3  for i←0 to L-1:
4      if i 在前缀复用区: T[i]←0; continue
5      l_s ← ComputeSRLength(P,i,L_s,r)        # 算法 3
6      l_p ← ComputePrefillLength(P,i,L_p)     # 算法 2
7      v_s ← T[i-l_s]+t_s   (i-l_s<0 时 T 取 0)
8      v_p ← T[i-l_p]+t_p   (i-l_p<0 时 T 取 0)
9      if v_s<v_p: T[i]←v_s; dec[i]←(i-l_s, SR)
10     else:       T[i]←v_p; dec[i]←(i-l_p, P)
11 return T[L-1], dec
```

**算法 2（prefill 最长后缀）**：从 $i$ 向前扫描，每段取 $\Delta=\min(q,\ a)$（$q$ 剩余容量，$a$ 当前段可用后缀长），直到 $q=0$ 或碰到前缀复用段。前缀段不能进 prefill 图——它们的 KV 已有，重算既浪费也无效。

**算法 3（SR 最长后缀）**：同样向前扫描，但新 token 段（$p_j=2$）每吸收 $\Delta$ 个就消耗 $\lceil\Delta/r\rceil$ 个容量单位，且 $\Delta\le\lfloor qr\rfloor$；非前缀段每个 token 消耗 1 个单位。

```text
ComputeSRLength(P,i,L_s,r):
1  定位 j 使 i∈[s_j,e_j]; q←L_s; ℓ←0; x←i
2  while q>0 and 段 j 不是前缀复用段:
3      a ← x-s_j+1
4      if p_j==2:  Δ←min(⌊q·r⌋, a); if Δ==0 break
5                  ℓ←ℓ+Δ; q←q-⌈Δ/r⌉
6      else:       Δ←min(q,a); ℓ←ℓ+Δ; q←q-Δ
7      x←x-Δ; if x<s_j: j←j-1
8  return ℓ
```

### 7.3 DP 的正确性要素

- **状态为何足够**：$T[i]$ 只依赖"处理到哪"。未来候选chunk的合法性由 $i$ 与静态段列表决定（$l_s(i),l_p(i)$ 是 $i$ 的函数），未来调用的代价是常数 $t_s,t_p$，与更早的历史无关。注意力因果性只要求 chunk 按序执行，DP 天然满足。**【推导】** 需要补充的历史只有一项：前缀复用区的边界（决定 $T=0$ 的起点），它已编码在段列表里。
- **初始条件**：前缀复用区内 $T[i]=0$；其余 $T[i]=+\infty$。
- **终止条件**：$T[L-1]$。
- **状态转移**：式 4（= 附录 B 式 5）：$T[i]=\min\{T[i-l_s(i)]+t_s,\ T[i-l_p(i)]+t_p\}$。
- **最优子结构（【推导】）**：设最优调度以 chunk $[i-\ell+1,i]$ 结尾，其代价 = 前 $i-\ell$ 个 token 的某调度代价 + 该 chunk 的固定代价。若前缀部分不是最优（$>T[i-\ell]$），用最优替换后总代价更小，矛盾。故 $T[i]$ 等于两类结尾 chunk 中的最小者。注意：这一最优性是在"每类只考虑最长合法后缀"这一候选族内成立的；论文未讨论更短的 SR 后缀是否可能更优（见 §11）。
- **回溯**：$\mathrm{dec}[i]=(\text{起点},\text{类型})$；从 $L-1$ 跳到起点−1 继续直到落入前缀区。
- **复杂度**：状态 $O(L)$；每个状态调用算法 2、3 各一次，每次扫描至多跨 $m$ 段、每段 $O(1)$（用 $\min$ 一次算出 $\Delta$），故时间 $O(L\cdot m)$、空间 $O(L)$。【推演】用前缀和可把段内可用长度 $a$ 的计算与段定位做到 $O(1)$，整体 $O(L+m)$。对 4k–32k 的上下文，这是微秒到毫秒级，相对秒级的 NPU 执行可忽略。
- **平局处理**：算法 1 用严格小于判断，平局时选 prefill。下面的例子会看到平局出现以及为何不影响最优值。

### 7.4 最小非平凡例子：3 段请求完整手推

**【推演】** 参数：$L_s=8$，$L_p=2$，$r=0.5$，$t_s=5$ ms，$t_p=3$ ms（每 token：SR 0.625 ms，prefill 1.5 ms，比值 2.4，与论文 2–3 倍一致）。token 布局：

| 段 | 区间 | 类型 | token 数 |
|---|---|---|---|
| $P_0$ | 0–3 | 前缀复用 | 4 |
| $P_1$ | 4–9 | 非前缀复用 | 6 |
| $P_2$ | 10–12 | 新 token | 3 |

$L=13$。$T[0..3]=0$。

<div class="f15-figb">
<style>
.f15-figb{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:12px;line-height:1.45}
.f15-figb-title{font-weight:bold;font-size:14px;margin-bottom:4px;color:#222}
.f15-figb-lg{font-size:12px;color:#222;margin:4px 0 6px}
.f15-figb-sw{display:inline-block;width:14px;height:14px;vertical-align:-2px;margin:0 4px 0 8px;padding:0;border:1px solid #777;border-radius:2px}
.f15-figb-sub{font-weight:bold;font-size:12px;margin:8px 0 4px;color:#222}
.f15-figb-scroll{overflow-x:auto}
.f15-figb-row{display:flex;align-items:center;gap:6px;margin:3px 0;min-width:520px}
.f15-figb-lab{width:70px;text-align:right;font-size:11px;color:#222}
.f15-figb-bar{height:16px;border:1px solid #90a4ae;background:#eceff1;border-radius:2px;min-width:14px}
.f15-figb-bar.hl{background:#c8e6c9;border-color:#2e7d32}
.f15-figb-bar.toy{background:#ffe082;border-color:#f9a825}
.f15-figb-val{font-size:11px;color:#222;white-space:nowrap}
.f15-figb-grid{display:grid;grid-template-columns:70px repeat(13,34px);gap:3px;min-width:560px;margin:4px 0}
.f15-figc-hd,.f15-figb-hd{height:22px;display:flex;align-items:center;justify-content:center;font-size:11px;font-weight:bold;color:#222;background:#fff}
.f15-figb-lbl{display:flex;align-items:center;justify-content:flex-end;padding-right:6px;font-size:11px;color:#222}
.f15-figb-c{height:34px;display:flex;align-items:center;justify-content:center;font-size:12px;border:1px solid #90a4ae;background:#eceff1;color:#222}
.f15-figb-pre{background:#c8e6c9;border-color:#2e7d32}
.f15-figb-non{background:#e3f2fd;border-color:#1565c0}
.f15-figb-new{background:#ffe082;border-color:#f9a825}
.f15-figb-pad{background:#eceff1;border-color:#90a4ae;color:#777}
.f15-figb-rc{border:2px solid #c62828}
.f15-figb-call{display:flex;gap:3px;align-items:stretch}
.f15-figb-box{border:2px solid #1565c0;border-radius:4px;padding:3px;background:#fff}
.f15-figb-box.p{border-color:#2e7d32}
.f15-figb-box.n{border-color:#90a4ae;background:#fafafa}
.f15-figb-box .t{font-size:10px;text-align:center;color:#222;margin-bottom:2px}
.f15-figb-in{display:flex;gap:2px}
.f15-figb-in span{display:flex;align-items:center;justify-content:center;width:30px;height:26px;font-size:10px;border:1px solid #90a4ae;border-radius:2px;background:#eceff1;color:#222}
.f15-figb-note{font-size:12px;color:#222;margin-top:8px}
</style>
<div class="f15-figb-title">图 B（§6.3 / §7.4）：两类静态图的候选尺寸，以及一次 13 token 请求的分段——KV 复用发生在哪些 token 上</div>
<div class="f15-figb-lg">图例：<span class="f15-figb-sw f15-figb-pre" style="margin-left:0"></span>前缀复用段（KV 直接加载）<span class="f15-figb-sw f15-figb-non"></span>非前缀段（可复用，偏差大者重算）<span class="f15-figb-sw f15-figb-new"></span>新 token 段（必须计算）<span class="f15-figb-sw f15-figb-pad"></span>补齐槽位（pad）<span class="f15-figb-sw" style="background:#fff;border:2px solid #c62828"></span>被 top-K 选中重算的槽</div>
<div class="f15-figb-sub">① 静态图的候选尺寸（§6.3 手算，线性模型 Latency(L) = 20 + 0.4·L ms【推演】；条长 ∝ L）</div>
<div class="f15-figb-scroll">
<div class="f15-figb-row"><div class="f15-figb-lab"><b>P 图</b></div><div class="f15-figb-val" style="width:150px"><b>候选 L_P ∈ {32, 64, 128, 256, 512}</b></div><div class="f15-figb-val" style="width:110px">单次调用延迟</div><div class="f15-figb-val">每 token 延迟 · 期望延迟（按假想分布）</div></div>
<div class="f15-figb-row"><div class="f15-figb-lab">L = 32</div><div class="f15-figb-bar" style="width:14px"></div><div class="f15-figb-val" style="width:100px">32.8 ms</div><div class="f15-figb-val">1.025 ms/token · 期望 208.28 ms</div></div>
<div class="f15-figb-row"><div class="f15-figb-lab">L = 64</div><div class="f15-figb-bar" style="width:22px"></div><div class="f15-figb-val" style="width:100px">45.6 ms</div><div class="f15-figb-val">0.713 ms/token · 期望 157.32 ms</div></div>
<div class="f15-figb-row"><div class="f15-figb-lab">L = 128</div><div class="f15-figb-bar hl" style="width:45px"></div><div class="f15-figb-val" style="width:100px"><b>71.2 ms</b></div><div class="f15-figb-val"><b>0.556 ms/token · 期望 145.96 ms（手算最优，与论文实测 L_P = 128 一致）</b></div></div>
<div class="f15-figb-row"><div class="f15-figb-lab">L = 256</div><div class="f15-figb-bar" style="width:90px"></div><div class="f15-figb-val" style="width:100px">122.4 ms</div><div class="f15-figb-val">0.478 ms/token · 期望 165.24 ms</div></div>
<div class="f15-figb-row"><div class="f15-figb-lab">L = 512</div><div class="f15-figb-bar" style="width:179px"></div><div class="f15-figb-val" style="width:100px">224.8 ms</div><div class="f15-figb-val">0.439 ms/token · 期望 224.80 ms</div></div>
<div class="f15-figb-row"><div class="f15-figb-lab"><b>SR 图</b></div><div class="f15-figb-val" style="width:150px"><b>候选 L_S ∈ {128, 256, 512}</b></div><div class="f15-figb-val" style="width:110px">单次调用延迟</div><div class="f15-figb-val">期望延迟（假想分布 n ∈ {256, 512, 768}）</div></div>
<div class="f15-figb-row"><div class="f15-figb-lab">L = 128</div><div class="f15-figb-bar" style="width:45px"></div><div class="f15-figb-val" style="width:100px">39.2 ms</div><div class="f15-figb-val">期望 156.80 ms</div></div>
<div class="f15-figb-row"><div class="f15-figb-lab">L = 256</div><div class="f15-figb-bar toy" style="width:90px"></div><div class="f15-figb-val" style="width:100px">58.4 ms</div><div class="f15-figb-val">期望 116.80 ms（假想分布下的手算最优）</div></div>
<div class="f15-figb-row"><div class="f15-figb-lab">L = 512</div><div class="f15-figb-bar hl" style="width:179px"></div><div class="f15-figb-val" style="width:100px"><b>96.8 ms</b></div><div class="f15-figb-val"><b>期望 125.84 ms · 论文实测最优 L_S = 512（真实硬件每 token 延迟在 512 附近才饱和）</b></div></div>
</div>
<div class="f15-figb-sub">② 请求分段（§7.4 手推参数：L_s = 8，L_p = 2，r = 0.5，t_s = 5 ms，t_p = 3 ms；L = 13，T[0..3] = 0）</div>
<div class="f15-figb-scroll">
<div class="f15-figb-grid">
<div class="f15-figb-hd"></div><div class="f15-figb-hd">0</div><div class="f15-figb-hd">1</div><div class="f15-figb-hd">2</div><div class="f15-figb-hd">3</div><div class="f15-figb-hd">4</div><div class="f15-figb-hd">5</div><div class="f15-figb-hd">6</div><div class="f15-figb-hd">7</div><div class="f15-figb-hd">8</div><div class="f15-figb-hd">9</div><div class="f15-figb-hd">10</div><div class="f15-figb-hd">11</div><div class="f15-figb-hd">12</div>
<div class="f15-figb-lbl">所在段</div><div class="f15-figb-c f15-figb-pre">P₀</div><div class="f15-figb-c f15-figb-pre">P₀</div><div class="f15-figb-c f15-figb-pre">P₀</div><div class="f15-figb-c f15-figb-pre">P₀</div><div class="f15-figb-c f15-figb-non">P₁</div><div class="f15-figb-c f15-figb-non">P₁</div><div class="f15-figb-c f15-figb-non">P₁</div><div class="f15-figb-c f15-figb-non">P₁</div><div class="f15-figb-c f15-figb-non">P₁</div><div class="f15-figb-c f15-figb-non">P₁</div><div class="f15-figb-c f15-figb-new">P₂</div><div class="f15-figb-c f15-figb-new">P₂</div><div class="f15-figb-c f15-figb-new">P₂</div>
<div class="f15-figb-lbl">KV 来源</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">复用</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">复用</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">复用</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">复用</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">复用或<br>重算</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">复用或<br>重算</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">复用或<br>重算</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">复用或<br>重算</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">复用或<br>重算</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">复用或<br>重算</div><div class="f15-figb-c f15-figb-new" style="font-size:10px">计算</div><div class="f15-figb-c f15-figb-new" style="font-size:10px">计算</div><div class="f15-figb-c f15-figb-new" style="font-size:10px">计算</div>
<div class="f15-figb-lbl">DP 调度 8 ms</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">不调图</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">不调图</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">不调图</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">不调图</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR [4,10]</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR</div><div class="f15-figb-c f15-figb-new" style="font-size:10px">SR 搭车</div><div class="f15-figb-c f15-figb-new" style="font-size:10px;border-color:#2e7d32">P [11,12]</div><div class="f15-figb-c f15-figb-new" style="font-size:10px;border-color:#2e7d32">P</div>
<div class="f15-figb-lbl">朴素 11 ms</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">不调图</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">不调图</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">不调图</div><div class="f15-figb-c f15-figb-pre" style="font-size:10px">不调图</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR [4,9]</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR</div><div class="f15-figb-c f15-figb-non" style="font-size:10px">SR</div><div class="f15-figb-c f15-figb-new" style="font-size:10px">P [10,11]</div><div class="f15-figb-c f15-figb-new" style="font-size:10px">P</div><div class="f15-figb-c f15-figb-new" style="font-size:10px">P [12]</div>
</div>
</div>
<div class="f15-figb-sub">③ 两次图调用的槽位填充（DP 方案；槽位里的数字是 token 下标，pad 为补齐）</div>
<div class="f15-figb-scroll">
<div class="f15-figb-call" style="min-width:520px">
<div class="f15-figb-box"><div class="t"><b>SR 图调用</b> · chunk [4,10] · L_s = 8 槽 · 5 ms</div><div class="f15-figb-in"><span class="f15-figb-non f15-figb-rc">4</span><span class="f15-figb-non f15-figb-rc">5</span><span class="f15-figb-non f15-figb-rc">6</span><span class="f15-figb-non f15-figb-rc">7</span><span class="f15-figb-non f15-figb-rc">8</span><span class="f15-figb-non f15-figb-rc">9</span><span class="f15-figb-new f15-figb-rc">10</span><span class="f15-figb-pad">pad</span></div><div class="t">K = ⌊0.5·8⌋ = 4 个重算槽：新 token 10 强制选中，另 3 槽给偏差最大的非前缀 token；其余 3 个非前缀 token 直接复用 KV（实际系统 L_S = 512、r = 0.25 → K = 128）</div></div>
<div style="color:#555;font-size:12px;padding:0 4px">→</div>
<div class="f15-figb-box p"><div class="t"><b>P 图调用</b> · chunk [11,12] · L_p = 2 槽 · 3 ms</div><div class="f15-figb-in"><span class="f15-figb-new">11 新</span><span class="f15-figb-new">12 新·末 token</span></div><div class="t">含末 token 12，产生 logits，decode 得以启动</div></div>
<div style="color:#555;font-size:12px;padding:0 4px">→</div>
<div class="f15-figb-box n"><div class="t"><b>朴素方案</b>（按类型调用）</div><div class="f15-figb-in"><span class="f15-figb-non">4</span><span class="f15-figb-non">5</span><span class="f15-figb-non">6</span><span class="f15-figb-non">7</span><span class="f15-figb-non">8</span><span class="f15-figb-non">9</span><span class="f15-figb-pad">pad</span><span class="f15-figb-pad">pad</span></div><div class="f15-figb-in" style="margin-top:2px"><span class="f15-figb-new">10</span><span class="f15-figb-new">11</span><span style="visibility:hidden">x</span><span class="f15-figb-new">12</span><span class="f15-figb-pad">pad</span></div><div class="t">SR [4,9] 5 ms + P [10,11] 3 ms + P [12] 3 ms = 11 ms，三次调用</div></div>
</div>
</div>
<div class="f15-figb-note">看这张图要抓住的一点：前缀段的 KV 根本不经过 NPU，非前缀段只有 K/L_s 的槽位真正重算，新 token 既算 KV 又顺便把未填满的 SR 槽位用掉——三类 token 的"动态"被吸收进两张固定形状的图里，图本身的形状只按负载分布离线定一次。</div>
</div>

**第一步：两种最长后缀。**

| $i$ | 所在段 | $l_s(i)$ | $l_s$ 的构成（新 token 消耗 $\lceil\Delta/r\rceil$） | $l_p(i)$ |
|---|---|---|---|---|
| 4 | $P_1$ | 1 | 1 个非前缀 | 1 |
| 5 | $P_1$ | 2 | 2 个非前缀 | 2 |
| 6 | $P_1$ | 3 | 3 个非前缀 | 2 |
| 7 | $P_1$ | 4 | 4 个非前缀 | 2 |
| 8 | $P_1$ | 5 | 5 个非前缀 | 2 |
| 9 | $P_1$ | 6 | 6 个非前缀（剩 2 容量，但前面是前缀区，停） | 2 |
| 10 | $P_2$ | 7 | 1 个新 token 消耗 $\lceil1/0.5\rceil=2$，再吸收 6 个非前缀，共 8 | 2（1 新 + 1 非前缀） |
| 11 | $P_2$ | 6 | 2 个新 token 消耗 4，再吸收 4 个非前缀 | 2 |
| 12 | $P_2$ | 5 | 3 个新 token 消耗 6，再吸收 2 个非前缀 | 2 |

注意 $i=9$：SR 图还剩 2 个容量，但往前就是前缀区，不能吸收，所以 $l_s=6<8$——这正是"未填满的 SR 调用"。

**第二步：逐位置计算候选与决策。**

| $i$ | 候选 SR：$T[i-l_s]+5$ | 候选 P：$T[i-l_p]+3$ | 被淘汰 | $T[i]$ | $\mathrm{dec}[i]$ |
|---|---|---|---|---|---|
| 4 | $T[3]+5=5$ | $T[3]+3=3$ | SR（5>3） | 3 | (3, P) |
| 5 | $T[3]+5=5$ | $T[3]+3=3$ | SR | 3 | (3, P) |
| 6 | $T[3]+5=5$ | $T[4]+3=6$ | P（6>5） | 5 | (3, SR) |
| 7 | $T[3]+5=5$ | $T[5]+3=6$ | P | 5 | (3, SR) |
| 8 | $T[3]+5=5$ | $T[6]+3=8$ | P | 5 | (3, SR) |
| 9 | $T[3]+5=5$ | $T[7]+3=8$ | P | 5 | (3, SR) |
| 10 | $T[3]+5=5$ | $T[8]+3=8$ | P | 5 | (3, SR) |
| 11 | $T[5]+5=8$ | $T[9]+3=8$ | 平局→按算法 1 选 P | 8 | (9, P) |
| 12 | $T[7]+5=10$ | $T[10]+3=8$ | SR（10>8） | 8 | (10, P) |

**逐步解读。**

- $i=4,5$：只有 1–2 个非前缀 token，SR 图和 prefill 图都要跑一次完整的调用，而 prefill 更便宜（3 < 5），于是 DP **把这几个非前缀 token 交给 prefill 图全算**。这不是错误：静态图的调用代价与填充无关，尾部的少量 token 用小图更划算。这是"按类型调用"的朴素方案做不到的决策。
- $i=6$ 到 $9$：从 3 个 token 起 SR 图开始占优，$T$ 稳定在 5。
- $i=10$：SR 候选 $[4,10]$ 一次吞下 6 个非前缀 + 1 个新 token，容量 $6+2=8$ 刚好填满，代价仍是 5 ms——新 token **免费搭车**。prefill 候选 $[9,10]$ 则要在 $T[8]=5$ 之上再花 3。
- $i=11$：两条路都是 8。SR 路 $[6,11]$（4 非前缀 + 2 新，容量 $4+4=8$）要求起点在 6，前缀部分 $T[5]=3$；prefill 路 $[10,11]$ 接在 $T[9]=5$ 之后。平局按算法 1 选 prefill。即便选 SR，$T[11]$ 也是 8，而 $i=12$ 的最优路径不经过 $T[11]$，所以平局不影响最终结果。
- $i=12$：SR 候选 $[8,12]$ 需 $T[7]+5=10$；prefill 候选 $[11,12]$ 接在 $T[10]=5$ 之后只要 8。prefill 胜出。

**第三步：回溯。** $12\to\mathrm{dec}[12]=(10,\mathrm P)$：chunk $[11,12]$ 用 prefill；跳到 $10\to\mathrm{dec}[10]=(3,\mathrm{SR})$：chunk $[4,10]$ 用 SR；跳到 $3$：前缀区，结束。

**最终调度**：

| 调用 | 区间 | 有效 token | 说明 |
|---|---|---|---|
| （复用） | 0–3 | 4 | 前缀 KV 直接加载，无图调用 |
| SR | 4–10 | 7（6 非前缀 + 1 新）+ 1 补齐 | $K=\lfloor0.5\times8\rfloor=4$：新 token 10 强制重算，另 3 个槽位给偏差最大的非前缀 token；其余 3 个非前缀 token 复用 |
| P | 11–12 | 2 | 含末 token 12，产生 logits |

总延迟 $5+3=8$ ms。

**与朴素方案对比**：按类型调用是 SR $[4,9]$（6 个有效 token，浪费 2 槽）5 ms + P $[10,11]$ 3 ms + P $[12]$ 3 ms = **11 ms**，三次调用。DP 方案少一次 prefill 调用，省 3 ms（27%），与论文 Figure 8 "prefill 调用 4→2、延迟降约 25%"的量级一致 **【原文 §4.2】**。

<div class="f15-figc">
<style>
.f15-figc{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:12px;line-height:1.45}
.f15-figc-title{font-weight:bold;font-size:14px;margin-bottom:4px;color:#222}
.f15-figc-lg{font-size:12px;color:#222;margin:4px 0 6px}
.f15-figc-sw{display:inline-block;width:14px;height:14px;vertical-align:-2px;margin:0 4px 0 8px;padding:0;border:1px solid #777;border-radius:2px}
.f15-figc-scroll{overflow-x:auto}
.f15-figc-grid{display:grid;grid-template-columns:130px repeat(13,44px);gap:3px;min-width:730px}
.f15-figc-hd{height:24px;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:bold;background:#fff;color:#222}
.f15-figc-lb{height:30px;display:flex;align-items:center;justify-content:flex-end;padding-right:8px;font-size:11px;color:#222}
.f15-figc-c{height:30px;display:flex;align-items:center;justify-content:center;font-size:12px;border:1px solid #90a4ae;background:#eceff1;color:#222}
.f15-figc-pre{background:#c8e6c9;border-color:#2e7d32}
.f15-figc-non{background:#e3f2fd;border-color:#1565c0}
.f15-figc-new{background:#ffe082;border-color:#f9a825}
.f15-figc-win{background:#c8e6c9;border-color:#2e7d32;font-weight:bold}
.f15-figc-lose{background:#ffcdd2;border-color:#c62828;color:#777;text-decoration:line-through}
.f15-figc-tie{background:#ffe082;border-color:#f9a825}
.f15-figc-path{background:#a5d6a7;border:3px solid #2e7d32;font-weight:bold}
.f15-figc-res{display:flex;flex-wrap:wrap;gap:6px;align-items:stretch;margin-top:8px}
.f15-figc-box{border:2px solid #1565c0;border-radius:6px;padding:6px 8px;background:#fff;color:#222;font-size:12px;min-width:150px}
.f15-figc-box b{font-size:12px}
.f15-figc-box small{display:block;font-size:11px;color:#333}
.f15-figc-box.dp{border-color:#2e7d32;background:#f1f8e9}
.f15-figc-box.na{border-color:#90a4ae;background:#fafafa}
.f15-figc-ar{display:flex;align-items:center;color:#555;font-size:14px}
.f15-figc-note{font-size:12px;color:#222;margin-top:8px}
</style>
<div class="f15-figc-title">图 C（§7.4）：DP 状态表逐位置填充——两种候选、被淘汰者、T[i] 与决策，以及最后的回溯路径</div>
<div class="f15-figc-lg">图例：<span class="f15-figc-sw f15-figc-win" style="margin-left:0"></span>胜出的候选（写入 T[i]）<span class="f15-figc-sw f15-figc-lose"></span>被淘汰的候选<span class="f15-figc-sw f15-figc-tie"></span>平局（算法 1 用严格小于，平局选 prefill）<span class="f15-figc-sw f15-figc-path"></span>回溯经过的位置<i>　单位：ms；"—"表示位于前缀复用区，T[i] = 0，不参与决策</i></div>
<div class="f15-figc-scroll">
<div class="f15-figc-grid">
<div class="f15-figc-hd">位置 i →</div><div class="f15-figc-hd">0</div><div class="f15-figc-hd">1</div><div class="f15-figc-hd">2</div><div class="f15-figc-hd">3</div><div class="f15-figc-hd">4</div><div class="f15-figc-hd">5</div><div class="f15-figc-hd">6</div><div class="f15-figc-hd">7</div><div class="f15-figc-hd">8</div><div class="f15-figc-hd">9</div><div class="f15-figc-hd">10</div><div class="f15-figc-hd">11</div><div class="f15-figc-hd">12</div>
<div class="f15-figc-lb">所在段</div><div class="f15-figc-c f15-figc-pre">P₀ 前缀</div><div class="f15-figc-c f15-figc-pre">P₀</div><div class="f15-figc-c f15-figc-pre">P₀</div><div class="f15-figc-c f15-figc-pre">P₀</div><div class="f15-figc-c f15-figc-non">P₁ 非前缀</div><div class="f15-figc-c f15-figc-non">P₁</div><div class="f15-figc-c f15-figc-non">P₁</div><div class="f15-figc-c f15-figc-non">P₁</div><div class="f15-figc-c f15-figc-non">P₁</div><div class="f15-figc-c f15-figc-non">P₁</div><div class="f15-figc-c f15-figc-new">P₂ 新</div><div class="f15-figc-c f15-figc-new">P₂</div><div class="f15-figc-c f15-figc-new">P₂</div>
<div class="f15-figc-lb">l_s(i) 最长 SR 后缀</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">1</div><div class="f15-figc-c">2</div><div class="f15-figc-c">3</div><div class="f15-figc-c">4</div><div class="f15-figc-c">5</div><div class="f15-figc-c">6</div><div class="f15-figc-c">7</div><div class="f15-figc-c">6</div><div class="f15-figc-c">5</div>
<div class="f15-figc-lb">l_p(i) 最长 P 后缀</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">1</div><div class="f15-figc-c">2</div><div class="f15-figc-c">2</div><div class="f15-figc-c">2</div><div class="f15-figc-c">2</div><div class="f15-figc-c">2</div><div class="f15-figc-c">2</div><div class="f15-figc-c">2</div><div class="f15-figc-c">2</div>
<div class="f15-figc-lb">候选 SR：T[i−l_s]+5</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c f15-figc-lose">T[3]+5=5</div><div class="f15-figc-c f15-figc-lose">T[3]+5=5</div><div class="f15-figc-c f15-figc-win">T[3]+5=5</div><div class="f15-figc-c f15-figc-win">T[3]+5=5</div><div class="f15-figc-c f15-figc-win">T[3]+5=5</div><div class="f15-figc-c f15-figc-win">T[3]+5=5</div><div class="f15-figc-c f15-figc-win">T[3]+5=5</div><div class="f15-figc-c f15-figc-tie">T[5]+5=8</div><div class="f15-figc-c f15-figc-lose">T[7]+5=10</div>
<div class="f15-figc-lb">候选 P：T[i−l_p]+3</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c f15-figc-win">T[3]+3=3</div><div class="f15-figc-c f15-figc-win">T[3]+3=3</div><div class="f15-figc-c f15-figc-lose">T[4]+3=6</div><div class="f15-figc-c f15-figc-lose">T[5]+3=6</div><div class="f15-figc-c f15-figc-lose">T[6]+3=8</div><div class="f15-figc-c f15-figc-lose">T[7]+3=8</div><div class="f15-figc-c f15-figc-lose">T[8]+3=8</div><div class="f15-figc-c f15-figc-tie">T[9]+3=8</div><div class="f15-figc-c f15-figc-win">T[10]+3=8</div>
<div class="f15-figc-lb">被淘汰 / 说明</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c" style="font-size:10px">淘汰 SR<br>1–2 个 token 用小图更划算</div><div class="f15-figc-c" style="font-size:10px">淘汰 SR</div><div class="f15-figc-c" style="font-size:10px">淘汰 P<br>3 个起 SR 占优</div><div class="f15-figc-c" style="font-size:10px">淘汰 P</div><div class="f15-figc-c" style="font-size:10px">淘汰 P</div><div class="f15-figc-c" style="font-size:10px">淘汰 P</div><div class="f15-figc-c" style="font-size:10px">淘汰 P<br>新 token 10 免费搭车</div><div class="f15-figc-c f15-figc-tie" style="font-size:10px">平局 → 选 P</div><div class="f15-figc-c" style="font-size:10px">淘汰 SR</div>
<div class="f15-figc-lb">T[i]（ms）</div><div class="f15-figc-c f15-figc-pre">0</div><div class="f15-figc-c f15-figc-pre">0</div><div class="f15-figc-c f15-figc-pre">0</div><div class="f15-figc-c f15-figc-pre">0</div><div class="f15-figc-c">3</div><div class="f15-figc-c">3</div><div class="f15-figc-c">5</div><div class="f15-figc-c">5</div><div class="f15-figc-c">5</div><div class="f15-figc-c">5</div><div class="f15-figc-c">5</div><div class="f15-figc-c">8</div><div class="f15-figc-c f15-figc-win">8</div>
<div class="f15-figc-lb">dec[i] =（起点, 图）</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c">—</div><div class="f15-figc-c f15-figc-path">终点跳到 3</div><div class="f15-figc-c">(3, P)</div><div class="f15-figc-c">(3, P)</div><div class="f15-figc-c">(3, SR)</div><div class="f15-figc-c">(3, SR)</div><div class="f15-figc-c">(3, SR)</div><div class="f15-figc-c">(3, SR)</div><div class="f15-figc-c f15-figc-path">12 跳到 10<br>(3, SR)</div><div class="f15-figc-c">(9, P)</div><div class="f15-figc-c f15-figc-path">从 12 回溯<br>(10, P)</div>
</div>
</div>
<div class="f15-figc-res">
<div class="f15-figc-box dp"><b>回溯结果（DP 方案）</b><small>12 → dec[12] = (10, P)：chunk [11,12] 用 P 图，3 ms</small><small>10 → dec[10] = (3, SR)：chunk [4,10] 用 SR 图，5 ms（6 非前缀 + 1 新 + 1 pad）</small><small>3 ∈ 前缀区：chunk [0,3] 的 KV 直接加载，0 ms</small><small><b>总延迟 T[12] = 5 + 3 = 8 ms，两次图调用</b></small></div>
<div class="f15-figc-ar">对比</div>
<div class="f15-figc-box na"><b>朴素方案（按 token 类型调用）</b><small>SR [4,9]：6 个有效 token + 2 个浪费槽，5 ms</small><small>P [10,11]：3 ms</small><small>P [12]：3 ms</small><small><b>总延迟 5 + 3 + 3 = 11 ms，三次调用</b></small></div>
<div class="f15-figc-ar">→</div>
<div class="f15-figc-box" style="border-color:#2e7d32"><b>少一次 prefill 调用，省 3 ms（27%）</b><small>与论文 Figure 8 "prefill 调用 4 → 2、延迟降约 25%"同量级【原文 §4.2】</small><small>收益来源：静态图调用代价与填充率无关 + 新 token 在任何图里都被完整计算</small></div>
</div>
<div class="f15-figc-note">看这张图要抓住的一点：i = 4、5 处 DP 把少量非前缀 token 交给更便宜的 prefill 图；i = 10 处 SR 图一次吞下 6 个非前缀 + 1 个新 token（容量 6 + ⌈1/0.5⌉ = 8 刚好填满）；i = 11 的平局不影响终点——最优路径根本不经过 T[11]。</div>
</div>

**若 $r$ 更小会怎样（【推演】）**：$r=0.25$ 时 SR 图一次最多吸收 $\lfloor8\times0.25\rfloor=2$ 个新 token，且每个消耗 4 个容量单位；本例 $i=10$ 仍可吸收 1 个新 token（消耗 4，再加 4 个非前缀），结果不变；但 $i=12$ 的 SR 候选只能吸收 2 个新 token，搭车空间收窄。这说明 $r$ 同时约束精度（重算比例）和合并自由度。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：DP 的价值来自两个事实——静态图调用代价与填充无关，以及新 token 在任何图里都被完整计算。前者让"少量尾部 token 走小图"和"新 token 填满大图"都成为合法且可能更优的选择，后者让填满不改变语义。</div>

## 8. 深入工程实现

论文没有公开源码，以下"论文事实"列依据正文与附录，"建议实现"列为 **【推演】**。

| 维度 | 论文事实【原文】 | 建议实现【推演】 |
|---|---|---|
| 数据布局 | KV INT8（SpinQuant Hadamard 旋转），权重 INT4、激活多为 UINT16，偏差与 top-$K$ 为 FP16（附录 A，Figure 18）；SQLite 存元数据，KV 张量为独立文件（附录 D，Figure 19） | KV chunk 按 $[L_S, n_{kv}, 2, D_{head}]$ 连续存放，对齐到 DMA 粒度；共享缓冲按"上下文长度 × 每 token 字节"一次性分配，避免运行时重分配 |
| 循环结构 | 外层 chunk × shard 二维；SR 图内：偏差 → 掩码 → top-$K$ → gather 重算 → scatter 写回（Figure 6） | 把 top-$K$ 实现为固定 $K$ 的排序/选择算子，$K$ 为 32 倍数以对齐 HMX tile |
| 内存层次 | TCM 2–8 MB；CPU–NPU 共享缓冲 $10^1$ MB（当前会话 KV）；CPU 内存池 $10^2$ MB（哈希表索引）；闪存 GB 级（§5.1，Table 1） | 内存池用行 ID → 文件偏移的开放哈希表，无树结构；闪存端用前缀树 + 哈希 + 语义索引三套元数据 |
| 数据搬运 | NPU 用 DMA 把共享缓冲中的 KV 搬进 TCM（§5.1）；IO 线程异步闪存→内存；CPU 做重旋转后写入共享缓冲（§6.1） | 加载与重旋转分线程，按 shard 粒度下发；每 shard 的 KV 就绪后发信号量给 NPU 调度器 |
| 数据复用 | 前缀复用（树）、chunk 级非前缀复用（哈希）、子 chunk 复用（语义索引 + LCS）（§5.2） | LCS 用后缀自动机，稀疏转移哈希表，$O(|X|+|Y|)$ 期望时间、$O(|X|)$ 空间（附录 C） |
| 调度 | 算法 1–3 的 DP 决定 chunk 划分与图选择（§4.2） | Python 参考实现如下；生产实现放入请求预处理阶段，输出调用列表给运行时 |
| 并行 | IO（闪存加载）/ CPU（重旋转）/ NPU（执行）三路并行；chunk × shard 二维流水（§6.1） | 每个 shard 一个"就绪"事件；CPU 线程池至少 2 线程（IO 与重旋转分离） |
| 编译实现 | 离线编译 SR 图与 prefill 图各一张；尺寸按式 3 优化；对齐粒度 32（§4.1、§4.3） | 在 ExecuTorch 的 HTP 后端下用 `to_edge_transform` + 固定 shape 导出两张 `.pte`/`.bin`；FP16 子图用混合精度 pass 标注 |
| 正确性 | 有效掩码排除补齐位；末 token 强制选中；FP16 偏差 + $1/\sqrt{D_{head}}$ 缩放；精度损失 ≤ 4%（§7.2） | 单测：全量 prefill 与 SR 输出的 logits 对比；对 $\Delta KV$ 做 FP16 溢出检测；掩码边界（恰好整除、末 token 在首位）专项测试 |

**教学用 DP 参考实现（Python，对应算法 1–3）**：

```python
def compute_prefill_length(segs, i, Lp):
    j = seg_index(segs, i); q, ell, x = Lp, 0, i
    while q > 0 and segs[j][2] != 0:            # 0 = 前缀复用段
        a = x - segs[j][0] + 1
        d = min(q, a); ell += d; q -= d; x -= d
        if x < segs[j][0]: j -= 1
    return ell

def compute_sr_length(segs, i, Ls, r):
    j = seg_index(segs, i); q, ell, x = Ls, 0, i
    while q > 0 and segs[j][2] != 0:
        a = x - segs[j][0] + 1
        if segs[j][2] == 2:                      # 新 token 段
            d = min((q * r).__floor__(), a)
            if d == 0: break
            ell += d; q -= math.ceil(d / r)
        else:                                    # 非前缀段
            d = min(q, a); ell += d; q -= d
        x -= d
        if x < segs[j][0]: j -= 1
    return ell

def chunk_merge(segs, Ls, Lp, ts, tp, r):
    L = segs[-1][1] + 1
    T = [float('inf')] * L; dec = [None] * L
    for i in range(L):
        if in_prefix(segs, i): T[i] = 0; continue
        ls = compute_sr_length(segs, i, Ls, r)
        lp = compute_prefill_length(segs, i, Lp)
        vs = (T[i - ls] if i - ls >= 0 else 0) + ts
        vp = (T[i - lp] if i - lp >= 0 else 0) + tp
        if vs < vp: T[i], dec[i] = vs, (i - ls, 'SR')
        else:       T[i], dec[i] = vp, (i - lp, 'P')
    return T[L - 1], dec
```

生产级实现需要补齐：段列表来自匹配阶段的输出而非手写；`segs[j][2]` 的取值在跨过 $j<0$ 时要终止；对 $L$ 达数万的请求，$T$、`dec` 可用数组而非列表；决策要转换为 (图类型, 起, 止, 有效长度) 的调用描述并交给运行时。

**关于 LCS（附录 C，算法 4）**：对较短的序列建后缀自动机（至多 $2|X|-1$ 个状态），把较长序列流式喂入；转移用稀疏哈希表存 token id → 状态，内存与词表大小无关；期望 $O(|X|+|Y|)$。chunk 上限 512 token，因此状态数 ≤ 1023。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：实现上有三处"反直觉"但关键的细节：SQLite 只存元数据不存 BLOB（否则碎片化使插入/加载延迟到秒级）；重旋转放在 CPU 而不是 NPU（它是访存密集且需 FP 运算，正好与 NPU 的计算密集互补）；SR 图的 $K$ 必须是 32 的倍数以填满 HMX tile。</div>

## 9. 性能模型与收益来源

### 9.1 基础量

- **每 token KV 字节**：Qwen3-1.7B INT8 约 56 KB/token **【原文 §3.2】**；1024 token 即 56 MB。
- **带宽**：闪存 → 内存池有效约 280 MB/s（由 56 MB / 200 ms 反推，**【推导】**）；LPDDR 约 60 GB/s，56 MB 约 0.93 ms **【推演】**；TCM 2–8 MB。
- **计算**：3072 token 全量 prefill 为 2.15–5.93 s（跨模型与设备）**【原文 §7.3】**，即 0.70–1.93 ms/token **【推演】**；SR 图处理非前缀 token 的每 token 延迟比 prefill 低 2–3 倍 **【原文 Figure 7(b)】**，按 2.5 倍取 0.28–0.77 ms/token。

### 9.2 理想模型

$$T_{\text{compute}}=\frac{F}{P_{\text{effective}}},\qquad T_{\text{memory}}=\frac{Q}{BW_{\text{effective}}}$$

$F$ 是实际执行的 MAC 数（只含被重算的 token），$Q$ 是搬运字节数（KV 加载 + 重旋转读写 + 落盘）。

- **完全串行**：$T\approx T_{\text{load}}+T_{\text{rerot}}+T_{\text{compute}}$。
- **理想重叠**：$T\approx\max(T_{\text{load}},T_{\text{rerot}},T_{\text{compute}})+$ 流水启动/排空。
- **二维流水的填充项**：设有 $S$ 个 shard、$C$ 个 chunk，每个 (chunk, shard) 的加载、重旋转、计算时间为 $\ell,\rho,\gamma$，共 $SC$ 个单元。理想流水总时间 $\approx(\ell+\rho+\gamma)+(SC-1)\cdot\max(\ell,\rho,\gamma)$。若 $\gamma$ 最大，则非计算部分只剩首单元的 $\ell+\rho$；论文报告全系统下 NPU 执行占 TTFT 的 95% 以上 **【原文 §7.4】**，与 $\ell,\rho\ll\gamma$ 的推断一致。真实执行还要加 DMA 启动、同步、共享 DDR 争用、闪存映射开销，因此**不能把理想下界当实测值**。

### 9.3 一个场景的串行与重叠对比（【推演】，取高端机上 Qwen3-1.7B 的 0.7 ms/token）

设 1024 个非前缀 token，$r=0.25$，SR 图每 token 0.28 ms：

| 项目 | 无复用 | 复用，串行，KV 在闪存 | 复用，串行，KV 在内存池 | 复用，理想重叠，KV 在闪存 |
|---|---|---|---|---|
| 闪存加载 | 0 | 200 ms | ≈0 | 被隐藏 |
| 内存 → 共享缓冲 | 0 | ≈1 ms | ≈1 ms | 被隐藏 |
| 重旋转（仅 K，28 MB，读写 56 MB，CPU 有效 10 GB/s） | 0 | ≈5.6 ms | ≈5.6 ms | 被隐藏 |
| NPU 计算 | $1024\times0.7=717$ ms | $1024\times0.28=287$ ms | 287 ms | 287 ms + 首单元填充 |
| 合计 | 717 ms | ≈494 ms | ≈294 ms | ≈290–300 ms |
| 相对无复用 | — | −31% | −59% | −58% 至 −60% |

这张表解释了三件事：为什么 CPU 内存池不可少（消融中去掉它延迟 +20%）；为什么闪存加载必须被流水隐藏（否则 200 ms 直接吃掉近三分之一的收益）；为什么论文的 TTFT 降低落在 40%–60%。

### 9.4 收益因果链

1. **计算量**：非前缀 token 的计算从 $n$ 降到 $r\cdot n$（加上末 token），SR 图一次处理 $L_S=512$ 个 token 而 prefill 图一次只有 128，调用次数减少带来更好的 HMX 利用率。
2. **补齐浪费**：式 3 的尺寸优化把每 token 延迟压到拐点附近；DP 合并把尾部的浪费槽位用新 token 填满或把少量尾部 token 改派给小图。
3. **搬运**：分层存储让热 KV 尽量命中内存池；代价感知驱逐避免前缀链断裂带来的额外 SR 开销；二维流水把剩余的加载与重旋转藏到计算后面；异步落盘把写闪存藏到 decode 阶段。
4. **能耗**：功率基本不变（6.34 W vs 6.68 W），延迟降低直接转化为能耗降低——HotpotQA 24.76→11.89 J（−52.0%），LoCoMo 32.61→10.75 J（−67.0%），SkillsBench 18.02→4.13 J（−77.1%）**【原文 Table 3】**。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：复用的净收益 = 省下的计算 − 暴露在关键路径上的搬运。本文所有存储侧设计（内存池、预取、驱逐、二维流水、异步落盘）都在做同一件事：把第二项压到接近零，使实际延迟逼近 $\max(T_{\text{compute}},T_{\text{memory}})$ 而不是二者之和。</div>

<div class="f15-figd">
<style>
.f15-figd{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:16px 0;color:#222;font-size:12px;line-height:1.45;overflow-x:auto}
.f15-figd-title{font-weight:bold;font-size:14px;margin-bottom:4px;color:#222}
.f15-figd-lg{font-size:12px;color:#222;margin:4px 0 6px}
.f15-figd-sw{display:inline-block;width:14px;height:14px;vertical-align:-2px;margin:0 4px 0 10px;padding:0;border:1px solid #777;border-radius:2px}
.f15-figd-note{font-size:12px;color:#222;margin-top:6px}
</style>
<div class="f15-figd-title">图 D（§9）：TTFT 的降幅（左，相对无复用 / 原始 ExecuTorch）与加速比（右，相对两种基线）——取 §10.1 Figure 13/14 的数字</div>
<div class="f15-figd-lg">图例：<span class="f15-figd-sw" style="margin-left:0;background:#90caf9;border-color:#1565c0"></span>相对无复用的 TTFT 降幅区间（模型 × 设备的最小–最大）<span class="f15-figd-sw" style="background:#ffe082;border-color:#f9a825"></span>摘要概括区间 40%–60%（Figure 14 设置）<span class="f15-figd-sw" style="background:#a5d6a7;border-color:#2e7d32"></span>加速比区间（×）</div>
<svg viewBox="0 0 680 320" style="width:100%;max-width:680px" xmlns="http://www.w3.org/2000/svg">
<rect x="0" y="0" width="680" height="320" fill="#ffffff" stroke="#e0e0e0"/>
<text x="160" y="18" font-size="12" font-weight="bold" fill="#222">TTFT 相对无复用（原始 ExecuTorch）的降幅（%）</text>
<text x="500" y="18" font-size="12" font-weight="bold" fill="#222">加速比（×）</text>
<rect x="280" y="28" width="60" height="158" fill="#ffe082" fill-opacity="0.45"/>
<text x="283" y="150" font-size="10" fill="#7a5a00">40%–60%</text>
<line x1="220" y1="28" x2="220" y2="186" stroke="#e0e0e0"/><line x1="280" y1="28" x2="280" y2="186" stroke="#e0e0e0"/><line x1="340" y1="28" x2="340" y2="186" stroke="#e0e0e0"/><line x1="400" y1="28" x2="400" y2="186" stroke="#e0e0e0"/><line x1="460" y1="28" x2="460" y2="186" stroke="#e0e0e0"/>
<line x1="160" y1="186" x2="465" y2="186" stroke="#555"/>
<text x="160" y="202" font-size="10" fill="#222" text-anchor="middle">0</text><text x="220" y="202" font-size="10" fill="#222" text-anchor="middle">20</text><text x="280" y="202" font-size="10" fill="#222" text-anchor="middle">40</text><text x="340" y="202" font-size="10" fill="#222" text-anchor="middle">60</text><text x="400" y="202" font-size="10" fill="#222" text-anchor="middle">80</text><text x="460" y="202" font-size="10" fill="#222" text-anchor="middle">100%</text>
<text x="156" y="53" font-size="11" fill="#222" text-anchor="end">HotpotQA（400 条）</text>
<rect x="256" y="40" width="72" height="18" fill="#90caf9" stroke="#1565c0"/><circle cx="256" cy="49" r="3" fill="#1565c0"/><circle cx="328" cy="49" r="3" fill="#1565c0"/>
<text x="334" y="53" font-size="11" font-weight="bold" fill="#222">32–56%</text>
<text x="156" y="91" font-size="11" fill="#222" text-anchor="end">LoCoMo-MC10（74 问）</text>
<rect x="286" y="78" width="69" height="18" fill="#90caf9" stroke="#1565c0"/><circle cx="286" cy="87" r="3" fill="#1565c0"/><circle cx="355" cy="87" r="3" fill="#1565c0"/>
<text x="361" y="91" font-size="11" font-weight="bold" fill="#222">42–65%</text>
<text x="156" y="129" font-size="11" fill="#222" text-anchor="end">SkillsBench（39 任务）</text>
<rect x="364" y="116" width="39" height="18" fill="#90caf9" stroke="#1565c0"/><circle cx="364" cy="125" r="3" fill="#1565c0"/><circle cx="403" cy="125" r="3" fill="#1565c0"/>
<text x="409" y="129" font-size="11" font-weight="bold" fill="#222">68–81%</text>
<text x="156" y="168" font-size="10" fill="#444" text-anchor="end">Figure 14 设置（单机单模型）</text>
<text x="160" y="168" font-size="10" fill="#7a5a00">本文降约 40%–60%，精度降 ≤ 4%</text>
<line x1="534" y1="28" x2="534" y2="186" stroke="#e0e0e0"/><line x1="568" y1="28" x2="568" y2="186" stroke="#e0e0e0"/><line x1="602" y1="28" x2="602" y2="186" stroke="#e0e0e0"/><line x1="636" y1="28" x2="636" y2="186" stroke="#e0e0e0"/>
<line x1="500" y1="186" x2="675" y2="186" stroke="#555"/>
<text x="500" y="202" font-size="10" fill="#222" text-anchor="middle">1</text><text x="534" y="202" font-size="10" fill="#222" text-anchor="middle">2</text><text x="568" y="202" font-size="10" fill="#222" text-anchor="middle">3</text><text x="602" y="202" font-size="10" fill="#222" text-anchor="middle">4</text><text x="636" y="202" font-size="10" fill="#222" text-anchor="middle">5</text><text x="670" y="202" font-size="10" fill="#222" text-anchor="middle">6×</text>
<text x="500" y="40" font-size="10" fill="#222">全部负载：本文 vs 无复用</text>
<rect x="517" y="44" width="132.8" height="16" fill="#a5d6a7" stroke="#2e7d32"/><circle cx="517" cy="52" r="3" fill="#2e7d32"/><circle cx="649.8" cy="52" r="3" fill="#2e7d32"/>
<text x="524" y="56" font-size="10" font-weight="bold" fill="#222">1.5×–5.4×</text>
<text x="500" y="78" font-size="10" fill="#222">全部负载：本文 vs 仅前缀缓存</text>
<rect x="510.2" y="82" width="40.8" height="16" fill="#a5d6a7" stroke="#2e7d32"/><circle cx="510.2" cy="90" r="3" fill="#2e7d32"/><circle cx="551" cy="90" r="3" fill="#2e7d32"/>
<text x="557" y="94" font-size="10" font-weight="bold" fill="#222">1.3×–2.5×</text>
<text x="500" y="116" font-size="10" fill="#222">HotpotQA/LoCoMo：仅前缀缓存 vs 无复用</text>
<rect x="503.4" y="120" width="3.4" height="16" fill="#eceff1" stroke="#607d8b"/>
<text x="512" y="132" font-size="10" font-weight="bold" fill="#222">1.1×–1.2×</text>
<text x="500" y="154" font-size="10" fill="#222">HotpotQA/LoCoMo：本文 vs 无复用</text>
<rect x="517" y="158" width="47.6" height="16" fill="#a5d6a7" stroke="#2e7d32"/><circle cx="517" cy="166" r="3" fill="#2e7d32"/><circle cx="564.6" cy="166" r="3" fill="#2e7d32"/>
<text x="571" y="170" font-size="10" font-weight="bold" fill="#222">1.5×–2.9×</text>
<text x="10" y="228" font-size="11" fill="#222">• Figure 13（3 负载 × 4 模型 × 3 手机；L_S = 512、L_P = 128、r = 0.25）：相对 no reuse 1.5×–5.4×，相对 prefix caching 1.3×–2.5×；左图为相对原始 ExecuTorch 的 TTFT 降幅。</text>
<text x="10" y="246" font-size="11" fill="#222">• Figure 14（Xiaomi 15 Pro、Qwen3-1.7B/4B、HotpotQA + LoCoMo）：本文 TTFT 降约 40%–60%、精度降 ≤ 4%；full reuse 精度降约 30%，且仅比本文快 12%。</text>
<text x="10" y="264" font-size="11" fill="#222">• 口径提醒：SkillsBench 是前缀主导负载，68–81% 中大部分来自预取与流水重叠（prefix caching 在其上也降低 50% 以上）；真正检验非前缀复用的是 HotpotQA / LoCoMo（§10.2）。</text>
<text x="10" y="282" font-size="11" fill="#222">• §9.3 场景推演：1024 个非前缀 token，无复用 717 ms → 复用且 KV 在内存池、理想重叠约 290–300 ms（−58% 至 −60%）；若 KV 在闪存且串行则约 494 ms（−31%）——闪存加载必须被流水隐藏。</text>
<text x="10" y="300" font-size="11" fill="#222">• 能耗随延迟同步下降：HotpotQA 24.76 → 11.89 J（−52.0%），LoCoMo 32.61 → 10.75 J（−67.0%），SkillsBench 18.02 → 4.13 J（−77.1%）（Table 3，功率 6.34 W vs 6.68 W）。</text>
</svg>
<div class="f15-figd-note">看这张图要抓住的一点：“TTFT 降 40%–60%”是在非前缀占相当比例的真实负载上、相对两种基线的概括区间；相对仅前缀缓存的优势（1.3×–2.5×）才是非前缀复用这项核心创新的净贡献，而它的大小取决于负载里有多少“内容相同但不连续前缀”的 chunk。</div>
</div>

## 10. 实验结果与证据

### 10.1 实验总表

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 端到端 TTFT（Figure 13） | 3 工作负载（HotpotQA 400 条、LoCoMo-MC10 74 问、SkillsBench 10 技能 39 任务）× 4 模型（Qwen3-1.7B/4B、Llama3.2-1B/3B-Instruct，主要 INT4）× 3 手机；$L_S=512$、$L_P=128$、$r=0.25$ | no reuse（原始 ExecuTorch）；prefix caching（作者复现的 SGLang Radix-Tree）；full reuse（作者复现的 Prompt Cache，Figure 14 后排除） | 相对 no reuse 1.5×–5.4×；相对 prefix caching 1.3×–2.5×；相对 ExecuTorch 的 TTFT 降幅：HotpotQA 32–56%、LoCoMo 42–65%、SkillsBench 68–81% | 跨负载、模型、设备一致有效 | 文中只给范围，未给方差或分位数；full reuse 未进入后续对比 |
| 质量–延迟权衡（Figure 14） | Xiaomi 15 Pro；Qwen3-1.7B/4B；HotpotQA 与 LoCoMo | no reuse、prefix caching、full reuse | 本文 TTFT 降约 40%–60%，精度降 ≤ 4%；full reuse 精度降约 30%，且仅比本文快 12% | 选择性重算在精度与速度之间取得可行折中；full reuse 的重旋转无法被隐藏 | 单一设备；精度指标为任务准确率，未报告逐样本分布 |
| 能耗（Table 3） | Xiaomi 15 Pro；Qwen3-4B-Instruct-2507；Android BatteryManager | no reuse | 平均功率 6.34 W vs 6.68 W；能耗 HotpotQA 24.76→11.89 J（−52.0%）、LoCoMo 32.61→10.75 J（−67.0%）、SkillsBench 18.02→4.13 J（−77.1%） | 延迟降低直接转化为能耗降低，KV 管理不显著增加功率 | 系统级功率，未单独拆分 NPU/CPU/闪存；单设备单模型 |
| 前缀复用比例敏感性（Figure 15） | 3 设备 × 4 模型；3072 token | 全量 prefill 2.15–5.93 s | 75% 前缀复用降 1.54–4.43 s（67.4–78.3%）；100% 时降 94.1–99.7%，残余 9–215 ms | 连续前缀复用几乎零额外开销 | 合成比例，非真实负载分布 |
| 非前缀复用比例敏感性（Figure 16） | 同上 | 同上 | 100% 非前缀复用降 1.08–3.80 s（44.9–67.9%），残余 0.87–1.99 s | 非前缀复用有效但残余开销高于前缀 | 同上；未变化 $r$ |
| 消融（Figure 17） | Qwen3-1.7B；LoCoMo；Xiaomi 15 Pro | 完整系统 | 去图尺寸优化 +48%；去 chunk 合并 +23%；去 CPU 内存池 +20%；混合闪存结构换为朴素 SQLite BLOB → 匹配开销高一个数量级、总延迟近 2×；去驱逐策略 → 非前缀命中率降至约 1/3、延迟 +60%；去 IO–CPU–NPU 流水 → 1.5×；去异步存储 → 近 2×；整体 1.21–2.33× | 各组件都有贡献；完整系统下 NPU 执行占 TTFT 95% 以上 | **仅一组配置**；逐项移除，未测交互 |

### 10.2 "TTFT 降低 40%–60%"的口径核对

**【原文】** 摘要写的是"相对无复用与仅前缀缓存，TTFT 降低 40%–60%"；§7.2 在 Figure 14 的语境（Xiaomi 15 Pro、Qwen3-1.7B/4B、HotpotQA + LoCoMo）下写"约 40%–60%，精度降 ≤ 4%"；而 Figure 13 三个子图标题给出的是相对原始 ExecuTorch 的 32–56%、42–65%、68–81%。

**【推导】** 三处数字的关系：

1. 40%–60% 是一个**概括区间**，与 Figure 14 的设置吻合；它既不是 Figure 13 的最小值（32%）也不是最大值（81%）。
2. 68–81% 出现在 SkillsBench，这是**前缀主导**的负载——多个任务共享同一技能描述。§7.2 明确说在该负载上"prefix caching 与本文都降低 50% 以上"，本文额外的收益来自预取与流水重叠 **【原文 §7.2】**。因此这部分收益**不能**归功于非前缀复用这一核心创新。
3. 真正检验核心创新的是 HotpotQA 与 LoCoMo：文档 chunk 与对话片段以不同顺序、组合被动态拼进 prompt，前缀缓存只有 1.1×–1.2×，而本文有 1.5×–2.9× **【原文 §7.2】**。【推演】由此反推，本文相对 prefix caching 在这两个负载上约为 $1.5/1.2$ 到 $2.9/1.1$，即 1.25×–2.6×，这才是非前缀复用的"净贡献"。

因此，读摘要时应把"40%–60%"理解为：在非前缀占相当比例的真实负载上，相对两种基线的 TTFT 降幅落在该区间；对前缀主导负载降幅更大但增量主要来自存储与流水。

### 10.3 公平性与统计口径

- **基线实现**：prefix caching 与 full reuse 的 KV 存储后端都由作者在同一 SQLite 栈上实现，保证存储侧公平 **【原文 §7.1】**。这是合理做法，但也意味着 prefix caching 基线没有云端 SGLang 的完整优化（例如其没有本文的预取与二维流水），对比时需注意"prefix caching + 流水"的可能上限未被测量。
- **不与云端系统比较**：论文明确说明 vLLM/SGLang/LMCache/RAGCache 不支持移动硬件，故不直接对比 **【原文 §7.1】**。
- **速度提升口径**：以平均 TTFT 计，跨"所有可用的模型–设备对"报告范围 **【原文 §7.3】**；范围宽度（1.5×–5.4×）本身就说明收益高度依赖负载与硬件。
- **精度**：≤ 4% 是任务准确率变化，$r$ 固定 0.25；没有给出 $r$ 变化时的质量曲线，也没有给出逐任务的置信区间。
- **能耗**：BatteryManager 读到的是整机功率；功率下降 5% 而延迟下降 50% 以上，说明省的是"运行时间"而非"运行功率"。

### 10.4 消融仅一组配置的局限

**【推导】** Figure 17 只在 Qwen3-1.7B / LoCoMo / Xiaomi 15 Pro 上做，这带来四个解释上的限制：

1. **组件贡献不可外推**。chunk 合并贡献 23% 依赖于"非前缀与新 token 交错"的负载形态；在 SkillsBench 这类前缀主导负载上，它的贡献很可能小得多，而去驱逐策略的 60% 也可能与 12 GB 设备上的内存压力更相关。论文没有给出跨负载的消融。
2. **逐项移除不等于边际贡献**。每项都是"从完整系统里去掉一项"，组件之间存在互补（例如去掉流水后，重旋转与加载同时暴露；去掉内存池后闪存加载暴露，而流水本可以隐藏一部分），所以各项百分比不能相加，也不能解释为"加上该项带来多少收益"。
3. **"NPU 执行占 95% 以上"是双刃剑**。它说明搬运已被隐藏，同时也说明存储侧继续优化的上限只剩不到 5%；后续收益要靠降低 NPU 执行本身（更小的 $r$、更大的 $L_S$、更好的 SR 图利用率）。
4. **部分消融设置未说明**。"禁用图尺寸优化"回退到哪个尺寸、"匹配开销高一个数量级"的测量方法，论文均未给出。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：这篇论文的实验广度（3 × 4 × 3）足够，但消融深度不足。可信的结论是"非前缀复用在端侧可行且精度可控"；需要谨慎对待的是"每个组件各贡献多少"以及"在前缀主导负载上相对前缀缓存的优势有多少来自非前缀复用"。</div>

## 11. 局限性与反例

### 11.1 可验证的开放点

以下是论文**未明确说明**、且可以用实验检验的问题，而非凭空的缺陷断言。

1. **局部性模型的权重与函数形式（式 6，附录 E/G）**。$w_s,w_t,w_m$ 的取值、$R_s,R_t,R_m$ 的归一化方式、预取阈值都没有给出。消融中去掉驱逐策略延迟增加 60%，但无法判断这是三项加权的作用，还是仅仅因为"有驱逐策略"本身。**验证方法**：固定其他组件，分别用 LRU、LFU、PGDSF（RAGCache 的前缀感知策略）和式 6 替换，测非前缀命中率与 TTFT；再做 $w$ 的网格扫描看灵敏度。
2. **多张静态图之间的切换开销**。DP 假设每次调用代价恒为 $t_s$ 或 $t_p$，没有计入 SR 图与 prefill 图交替时的上下文切换、图重载或 TCM 重新布局成本。在真实负载中一个请求可能有十余次交替。**验证方法**：微基准测试"连续 $k$ 次 SR"与"SR/P 交替 $k$ 次"的延迟差；若切换开销与 $t_p$ 同量级，式 4 需要加一项切换代价，DP 的最优解会偏向减少交替。
3. **DP 候选族受限**。算法 1 每个位置只比较"最长 SR 后缀"与"最长 prefill 后缀"，更短的 SR 后缀不进入候选。**【推演】** 直觉上更短的 chunk 不会更优（调用代价相同、覆盖 token 更少），但当更短的 SR chunk 能让后续 chunk 对齐到更好的边界时，可能存在反例。**验证方法**：对随机生成的段列表，用穷举所有合法后缀长度的 $O(L\cdot L_S)$ DP 作 oracle，与算法 1 的结果比较；若出现差异，即为反例。
4. **$l_s$ 的扫描顺序依赖**。算法 3 向前扫描时先遇到新 token 段还是先遇到非前缀段，会改变 $\lfloor qr\rfloor$ 中的 $q$，从而影响可吸收的新 token 数。对于"[新][非前缀]"与"[非前缀][新]"两种布局，即使 token 总数相同，$l_s$ 也可能不同。论文没有讨论这种不对称是否合理。
5. **$r$ 的敏感性与质量边界**。$r=0.25$ 是为了对齐 HMX tile（$K$ 为 32 的倍数）同时保精度而定的，但未报告 $r\in\{0.125,0.5\}$ 时的质量与延迟。
6. **仅在 Qualcomm HTP 上实测**。§4.3 论证了 MediaTek APU 与 Apple ANE 的可移植性，但没有测量；ANE 的静态图约束、内存模型与 HTP 差异不小。
7. **内存压力的触发条件**。CPU 内存池的驱逐"在系统内存压力下触发"，但压力阈值、与前台应用的争用情况均未量化；12 GB 与 16 GB 设备的差异也未单独讨论。
8. **$\mathrm{freq}(n)$ 的分布漂移**。式 3 依赖离线采集的长度分布；若上线后负载分布变化（例如检索从 top-6 改为 top-3），最优 $L_S$ 会偏移，而图需要重新编译。

### 11.2 一个可验证的反例：短 chunk + 闪存驻留 + 无重叠

**【推演】** 设一个请求只含一段 100 token 的非前缀 chunk，其 KV 在闪存，且假设加载无法与计算重叠（例如它是请求的第一个 chunk，Figure 12 指出首个非前缀 chunk 的加载延迟只能部分被分片并行缩短）。取 Qwen3-1.7B 在高端机上 prefill 0.7 ms/token、SR 每 token 0.28 ms：

| 方案 | 计算 | 加载 | 合计 |
|---|---|---|---|
| 无复用（prefill 图，1 次 128） | $128\times0.7\approx90$ ms | 0 | 90 ms |
| 非前缀复用（SR 图，1 次 512，仅 100 有效） | $512\times0.28\approx143$ ms | $100\times56\,\text{KB}/280\,\text{MB/s}\approx20$ ms | 163 ms |

此时复用比不复用慢 1.8 倍。算法 1 能避免这一损失——在 $i$ 位于该 chunk 末尾时，prefill 候选 $t_p$ 小于 SR 候选 $t_s$，DP 会把整段交给 prefill 图——但结果是**复用毫无收益，只付出了匹配与加载成本**。更一般地，非前缀复用的净收益约为 $n\cdot(0.7-0.28)-n\cdot0.2=0.22n$ ms（$n$ 为非前缀 token 数，且 SR 图填满），而一旦 SR 图填充率低于约 40%（有效 token 少于 200 左右），单次 SR 调用的代价就会超过等量的 prefill 调用。

**如何验证**：在真实设备上构造非前缀 chunk 长度为 64、128、256、512、1024 的请求，分别测"无复用 / DP 调度 / 强制 SR"三种模式的 TTFT，并记录 DP 实际选择的图类型序列。预期现象是短 chunk 下 DP 几乎全选 prefill，收益接近零；若强制 SR 则 TTFT 高于无复用。这一结果将给出非前缀复用的最小有效 chunk 长度，是工程落地必须知道的边界。

### 11.3 其他局限

- **精度风险**：≤ 4% 的精度下降在文档问答上可接受，但对代码生成、数学推理等对上下文精确敏感的任务是否仍可接受，论文未测。
- **实现复杂度**：系统包含两张静态图、DP 调度、四级存储、三套索引、LCS 匹配、二维流水与异步落盘，任何一处同步错误都会导致 KV 错位；论文没有讨论调试与一致性校验方法。
- **动态 shape 的残余问题**：请求总长超过 SR 图与 prefill 图能覆盖的范围时仍需多次调用，补齐浪费只能被 DP 压缩而不能消除；多峰分布下单一 $L$ 必然妥协（见 §6.3 第七步）。
- **多分支与依赖**：本文只处理单序列线性注意力；若模型有分支（如 MoE 路由）或多汇合结构，"chunk × shard"的二维流水假设需要重新推导。

## 12. 面向端侧 AI 编译器的工程迁移

### 12.1 是否适合迁移

**【推演】** 先说结论：这篇论文**值得迁移的是"抽象"而不是"实现"**。KV 复用、RoPE 重旋转、LCS 匹配、SQLite 存储这些是 LLM 特有的；但以下四个抽象对任何运行在静态图 NPU 上的编译器都有用：

1. **"动态逻辑流 → 少量静态图 + 运行时延迟最优选择"**：这是比"形状分桶"更一般的框架，分桶只是其中"每桶一张图、按形状硬匹配"的特例；本文证明选择器可以是一个带容量约束的 DP。
2. **"补齐 + 有效掩码 + 强制输出"**：把变长输入塞进固定 shape 的同时保证边界语义正确——这与 AIISP 中行数不整除 tile 的处理同构。
3. **"按负载分布最小化期望延迟来定图尺寸"**：tile 高度、分块大小、bucket 边界都可以用式 3 的方法而不是经验值来定。
4. **"驱逐代价 = 自身恢复代价 + 依赖级联代价"**：这是中间 tensor 放置（片内 Buffer 还是 DDR）问题的通用建模方式。

而以下内容**不宜照搬**：把 CPU 拉进来做重旋转（CNN/AIISP 场景中 CPU 往往是瓶颈而非空闲资源）；GB 级闪存 KV 库（CNN 的中间 tensor 生命周期在一次推理内结束，不需要跨请求持久化）；以 token 为粒度的调度（端侧编译器的粒度是 tile/行块）。

### 12.2 迁移对照表

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 多静态图 + DP 选择（式 4，算法 1） | ViT 序列长度、AIISP 输入分辨率、CNN 动态 batch 导致的动态 shape | 用延迟表 + 容量约束的 DP 在预编译图集合中选择，而不是硬匹配 | 小算力 NPU 单次调用更短，图切换开销占比更高 | 延迟表必须包含切换开销；候选图数量受 flash 与编译时间限制 | 端到端延迟、补齐浪费率、切换次数 |
| chunk-pad-mask + 强制末 token | 行级 tile 不整除图像高度；融合后边界行需要特殊处理 | padding + 有效行掩码 + 输出边界强制写回 | 片内 Buffer 以 KB–MB 计，掩码本身也占 Buffer | 掩码生成融合进首算子；掩码位图按 tile 行压缩 | 边界行正确性、TCM 峰值 |
| 期望延迟最优尺寸（式 2、3） | tile 高度、bucket 边界、分块大小的选取 | 用负载分布对"固定调用成本 × 阶梯次数"取期望 | 融合后每 tile 延迟曲线不同于单算子 | 对融合后 kernel 重测延迟曲线；对齐粒度改为硬件 tile 行数 | 每 token / 每行延迟、调用次数 |
| 新 token 搭车 SR 图 | 融合断点：边界上的小算子能否"顺带"由相邻大 kernel 处理 | 容量有富余时吸收相邻工作，零边际成本 | 寄存器与片内 Buffer 约束比模型容量约束更紧 | 把"富余容量"建模为寄存器/Buffer 余量，用 $\lceil\Delta/r\rceil$ 类约束限制吸收量 | 融合覆盖率、kernel 数 |
| 分层 KV 管理 + 级联代价驱逐（式 7–9） | 中间 tensor 放在 TCM 还是 DDR；何时溢出、何时重算 | 驱逐代价 = 重算代价 + 被依赖者的级联代价；按"复用概率 × 代价"排序 | 端侧片内 Buffer 比 56 MB 的共享缓冲小两到三个数量级 | 把"前缀链"换成 DAG 依赖图，$\mathrm{Des}(c_i)$ 换成后继集合 | DDR 读写字节、峰值片内占用、重算次数 |
| chunk × shard 二维流水（§6.1） | 计算/DMA 双缓冲；多核或分支并行时的搬运隐藏 | 流水维度可以从 1 扩展到 2（分片 × 分块） | DMA 通道数、同步原语、Cache 一致性与手机 SoC 不同 | Ring Buffer + 每 shard/每核的就绪事件 | 流水效率（计算时间 / 总时间） |

### 12.3 融合与调度专项分析

**【推演】** 以下是把本文思想落到 CNN/AIISP/ViT 整网融合编译器时的具体问题与建议。

**直线网络 → 多分支、多汇合 DAG。** 本文的 DP 状态只有一维（位置 $i$），因为 token 序列是线性的。融合编译器的对象是 DAG：直线段可以沿用"每步两种候选（融合进当前 kernel / 开新 kernel）"的 DP；遇到分支时状态必须扩展为"各分支已完成到哪、各活跃 tensor 的存储位置"，即 frontier DP。分支共享的输入 tensor 需要引用计数：最后一个消费者完成前不能释放或覆盖其片内 Buffer；多个分支同时需要同一 Buffer 时的互斥要进入约束。

**融合断点如何选择。** 本文的启发是：断点不必落在"类型边界"上。对应到融合中，算子 A（类似 SR 图）容量有富余时，可以吸收边界上的小算子 B（类似新 token），只要不违反寄存器/Buffer 约束。具体做法是给每个候选融合 kernel 一个"容量"（寄存器余量、片内 Buffer 余量、循环展开余量）和一个"吸收代价"（每吸收一个元素消耗的容量），然后用算法 3 的形式计算最长可吸收后缀。

**Kernel > Stride 时的重叠行策略。** 行级 tile 中，若卷积核高度大于步长（如 $5\times5$ 核、步长 2），相邻 tile 有重叠行。四种策略——驻留（重叠行留在片内）、重读（从 DDR 再读一次）、重算（从更上游重算）、混合——的取舍与本文的"重算 vs 重载"代价模型（式 7–9）同构：驻留占片内容量（对应本文的内存池容量），重读花 DDR 带宽（对应闪存重载 $T_{\mathrm{load}}$），重算花算力（对应 $\mathrm{Latency}_P$）。可以套用"复用概率 × 恢复代价"的排序决定哪些重叠行优先驻留。

**Tile 高度、Buffer、Ring Buffer、Double Buffer 与流水线的联动。** 本文的二维流水有两个前提：每个 (chunk, shard) 单元的计算时间 $\gamma$ 大于准备时间 $\ell+\rho$，且每个单元有独立的就绪事件。映射到行级 tile：tile 高度 $H$ 决定 $\gamma$ 与 $\ell$ 的比例（$H$ 越大，计算与搬运的比值越接近算术强度），Double Buffer 决定能隐藏多少 $\ell$，Ring Buffer 的槽数决定能在第二维（多个 shard 或多个分支）上同时准备多少个单元。三者要联合选择：先按式 3 的方法定 $H$，再按 $\ell/\gamma$ 决定槽数。若 $\ell>\gamma$，增加槽数无济于事——这是本文 Figure 12 分片级并行的真正含义：分片使每个单元的 $\ell$ 缩小 4 倍，而不是增加槽数。

**分支共享数据的生命周期与同步。** 本文用"共享缓冲 + 信号量"处理 CPU 到 NPU 的 KV 交接；编译器中对应的是分支汇合点的同步：汇合算子必须等所有前驱的 tile 就绪，这会在流水线中引入气泡。可以用本文 DP 的思路，把"汇合前各分支的 tile 顺序"作为决策变量，最小化气泡总长。

**延迟最优与 DDR 搬运量最优的 Pareto。** 这两个目标经常冲突：更大的 tile 减少搬运但增加补齐浪费与片内压力；更多重算减少搬运但增加延迟。建议同时维护两条目标线，对小规模 DAG 用穷举得到 Pareto 前沿，再检查启发式是否逼近。

### 12.4 建模思路（【推演】，非论文结论）

- **固定参数**：硬件有效算力 $P_{\text{eff}}$（按融合后 kernel 实测）、DDR 有效带宽 $BW_{\text{eff}}$、片内容量 $M$、DMA 启动与同步成本、图/核切换成本。
- **决策变量**：融合边界、tile 高度与行块划分、每个中间 tensor 的放置（片内 / DDR / 重算）、双缓冲槽数、分支 tile 的调度顺序。
- **状态**：已完成算子集合、活跃 tensor 及其行块范围与存储位置、片内占用、各流水级进度。**必须保留的历史**：每个活跃 tensor 的剩余消费者数（否则无法决定能否释放）、每个已放置 tensor 的行块是否已写回 DDR（否则无法决定重载还是重算）、当前流水级中正在搬运的单元（否则会重复发起 DMA）。
- **约束**：依赖合法、片内容量、对齐、精度、资源互斥（DMA 通道、Buffer 槽）。
- **目标 A**：最小化端到端延迟，用 $\max(T_{\text{compute}},T_{\text{memory}})$ 加流水填充项近似；**目标 B**：最小化 DDR 总读写字节。若关心的是瞬时带宽峰值而非总量，需要带时间轴的带宽模型。
- **求解**：小 DAG 穷举建 oracle；中等规模用 frontier DP；大规模用分解、剪枝或 Beam Search，并明确记录启发式与 oracle 的差距。本文的算法 1 是这一框架在"线性序列 + 两类固定容量核"下的特例，其最优性只在"最长后缀"候选族内成立——迁移时应先验证候选族是否足够。

## 13. 最小可行实验与落地路线

**【推演】** 以下路线针对"把多静态图 DP 选择、padding + 掩码、二维流水引入一个端侧静态图编译器"这一目标；阈值一律由 E0 的实测基线确定，不预设数值。

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：在目标 NPU 上测 ViT（如 patch 序列长度 196/256/576）或 AIISP（多种分辨率）的现有静态图方案；单独测每张图的调用延迟曲线与两图交替的切换开销 | 原始编译器输出 | 每 shape 延迟、切换开销、DDR 字节、片内峰值 | 三次重复的延迟变异系数在业务可接受范围内；延迟曲线呈"每 token 延迟递减并饱和"形态 |
| E1 | 最小子图：在单个融合 kernel 上实现 padding + 有效行掩码 + 边界强制写回，输入长度在 $\{1..\text{tile}\}$ 变化 | 无掩码的直接补齐（输出可能错）与"每 shape 一张图" | 边界行正确性、补齐浪费率（无效行 / 总行）、片内掩码开销 | 边界行逐元素正确；浪费率等于理论值 $1-\text{有效}/\text{tile}$ |
| E2 | 多 shape 子图：预编译 2–3 张不同 tile/长度的静态图，用算法 1 的 DP 为随机长度序列选择调用序列 | 硬匹配（最小可容纳的图）、穷举 oracle | DP 结果与 oracle 的最优值差距、切换次数、延迟 | DP 值 ≤ 硬匹配；DP 值等于 oracle 或差距可解释（候选族限制） |
| E3 | 整网：把 DP 选择、二维（分片 × 分块）流水与异步写回接入完整网络，跑真实负载分布 | 原始编译器方案 | 端到端延迟、DDR 字节、流水效率、精度 | 精度与 Baseline 一致；延迟不劣于 Baseline 且收益随负载长度分布的变化与式 3 预测方向一致 |

**E1 的输入与变量**：输入 shape 为 $[1, C, H, W]$ 的 feature map 行块，tile 高度取硬件支持的最小行数到 2 倍；变量是有效行数从 1 到 tile 高度遍历。**预期现象**：无效行被掩码后不参与输出，延迟与有效行数无关（静态图特性）。**失败判据**：某些边界行输出为补齐值，说明掩码没有传到写回算子；或掩码导致片内占用超出预期，需要改为按行块压缩的位图。**排查路径**：先验证单算子的掩码，再验证融合后是否被后续算子的广播消除。

**E2 的输入与变量**：随机生成长度序列（从 E0 采集的负载分布采样），候选图 2–3 张；变量是 DP 是否启用"搭车"规则（若场景中有可吸收的边界工作）。**预期现象**：DP 相对硬匹配的收益随长度分布偏离图尺寸的程度增大。**失败判据**：DP 劣于硬匹配，说明延迟表不准或切换开销未计入。**排查路径**：打印决策序列，与硬匹配逐调用对比延迟；重测切换开销并加入 $t_s,t_p$。

**E3 的输入与变量**：整网、真实分辨率/长度分布；变量为分片数与缓冲槽数。**预期现象**：流水效率随分片数增加而提高，直到同步开销占主导。**失败判据**：端到端延迟反而上升，通常是同步过细或 Buffer 不足导致频繁回退到串行。**排查路径**：用时间线工具看 NPU 空闲区间落在哪些单元。

**建议模块与接口**：`GraphSetProfile`（每张图的延迟表与容量）、`LatencyOracle`（式 3 的期望延迟计算）、`ScheduleDP`（算法 1–3，输入段列表，输出调用列表）、`Pipeline2D`（分片 × 分块的缓冲与事件管理）、`MaskedPad`（padding + 掩码融合算子）。**优先级**：E0、E1 一天内可验证；E2 需要两到三天接入 DP 与 oracle；E3 是长期改造，依赖编译器的流水基础设施。

## 14. 论文总结与知识卡片

**可独立阅读的技术笔记**

- **一句话思想**：把动态的选择性 KV 重算编译成少量静态 NPU 图，用负载感知的尺寸配置与 DP 合并调度逼近图利用率上限，再用分层存储与二维流水把 KV 搬运移出关键路径。
- **核心问题**：移动 NPU 只能跑固定形状的预编译图，而跨请求 KV 复用（尤其非前缀复用）在形状、选择、数值、输出、模式五个维度都是动态的；同时端侧带宽与容量比云端小一到两个数量级。
- **关键公式**：式 2、3——静态图尺寸按 $\sum_n \mathrm{freq}(n)\lceil n/L\rceil\mathrm{Latency}(L)$ 最小化；式 4——$T[i]=\min\{T[i-l_s(i)]+t_s,\ T[i-l_p(i)]+t_p\}$，其中新 token 吸收 $\Delta$ 个消耗 $\lceil\Delta/r\rceil$ 容量；式 8、9——闪存驱逐代价 = 自身重算代价 + 后代退化为非前缀的级联代价。
- **核心算法**：算法 1（DP 合并）+ 算法 2/3（两类最长合法后缀）+ 回溯；$O(L\cdot m)$ 时间、$O(L)$ 空间。
- **收益机制**：计算量从 $n$ 降到约 $rn$；静态图调用次数与补齐浪费被尺寸优化与 DP 压缩；KV 加载与重旋转被 chunk × shard 流水隐藏；闪存写被异步化到 decode 阶段。
- **局限性**：消融单配置；局部性模型参数未公开；图切换开销未建模；DP 候选族受限；仅 HTP 实测；$r$ 固定。
- **工程迁移价值**：为任何静态图加速器提供了"动态逻辑 → 多静态图 + 延迟最优选择"的通用范式，以及"补齐 + 掩码 + 强制边界"和"代价感知放置"两个可复用构件。
- **下一步实验**：E0 测延迟曲线与切换开销；E1 验证 padding + 掩码；E2 用 oracle 检验 DP；E3 整网流水。

**可迁移的设计原则**

1. **先找"静态图代价与填充无关"这一事实能换来什么。** 适用：任何 AOT 编译、固定 shape 的加速器。不适用：延迟与有效元素数强相关的动态执行设备（GPU 上这个事实弱得多，DP 的收益会缩小）。
2. **把"哪种图"和"塞多少"一起决策，而不是按类型硬匹配。** 适用：存在多张预编译图且输入有结构性分段（复用/新、分支/汇合、重叠/非重叠）。不适用：只有一张图，或分段本身不可改变顺序。
3. **用负载分布而不是经验值定尺寸。** 适用：负载可采样且分布稳定。不适用：分布漂移快或双峰严重——此时应考虑增加候选图数量或在线重配置。
4. **搬运隐藏要按"最细可独立准备的单元"来组织流水。** 本文的分片就是把准备单元变小 4 倍。适用：有多个硬件单元可并行。不适用：单元之间有强依赖无法提前准备，或同步开销与单元时间同量级。
5. **驱逐/放置的代价要包含依赖级联。** 适用：中间结果之间存在"丢一个、坏一串"的依赖。不适用：所有中间结果相互独立，此时按重算代价排序即可。

## 15. 学习效果测试

**概念选择题**

1. 本文把 CacheBlend 搬到移动 NPU 时，下列哪种动态性**不是**靠图内机制（chunk-pad-mask、FP16 偏差、scatter-gather）解决的？A. 输入形状动态；B. 重算 token 子集动态；C. 复用模式动态；D. 数值范围动态。
2. 关于静态图尺寸的选择，下列哪项最符合论文的做法？A. 越大越好以提升利用率；B. 越小越好以减少补齐；C. 在对齐粒度的候选中最小化按负载分布加权的期望延迟；D. 固定取硬件支持的最大值。
3. 为什么新 token 可以被合并进选择性重算图？A. 新 token 的 KV 偏差小；B. 新 token 在任何图中都会被完整计算，合并不改变语义；C. 新 token 不需要 KV；D. 新 token 会改变 top-$K$ 的结果。

**公式与数值推导题**

4. 设 $\mathrm{Latency}(L)=10+0.5L$ ms，候选 $L\in\{32,64\}$，负载 $n$ 以概率 0.5 取 32、以 0.5 取 96。分别计算两种 $L$ 的期望延迟并指出最优。
5. 在 §7.4 的例子中，若 $r$ 从 0.5 改为 0.25，重新计算 $i=12$ 处的 $l_s(12)$，并说明 DP 的最终调度是否改变。

**算法执行题**

6. 段列表为：前缀 0–5、非前缀 6–11（6 个）、新 12–14（3 个），$L_s=8$、$L_p=2$、$r=0.5$、$t_s=5$、$t_p=3$。按算法 1 逐位置写出 $T[i]$ 与 $\mathrm{dec}[i]$，并回溯出调用序列。
7. 对上题的调度，画出 IO–CPU–NPU 三列的时间线，标出哪些 KV 加载可以被隐藏、哪些不能（提示：第一个 chunk）。

**工程设计题**

8. 你在为一个只能跑静态图的 NPU 编译 ViT，输入 patch 序列长度在 100–800 之间波动。请设计候选图集合与选择算法，并说明如何用式 3 确定各图尺寸、如何评估切换开销是否需要进入 DP。
9. 在一个 CNN + AIISP 的融合编译器中，某中间 tensor 可驻留片内、可写回 DDR 后重读、也可从上游重算。请借用式 7–9 的思路设计一个驱逐代价函数，并说明需要记录哪些历史信息。
10. **反例分析**：某端侧 LLM 应用的 prompt 中非前缀 chunk 平均只有 60 个 token，且 KV 大部分驻留闪存、首个 chunk 无法与计算重叠。请定量说明本文方案相对无复用是否仍有收益，DP 会如何选择，以及你会向业务方提出什么建议。

## 16. 后续阅读建议

以下论文均为本文参考文献中实际出现的条目；本次撰写未逐一核实其链接，故只给标题与出处，不给 URL。

**前置阅读（理解本文的前提）**

1. *Efficient Memory Management for Large Language Model Serving with PagedAttention*（Kwon et al., SOSP 2023，vLLM）——理解 KV cache 的分页管理与"前缀共享"的来源。
2. *SGLang: Efficient Execution of Structured Language Model Programs*（Zheng et al., 2024）——本文 prefix caching 基线复现的对象（RadixAttention），重点读其基数树的匹配与驱逐。
3. *ChunkAttention: Efficient Self-Attention with Prefix-Aware KV Cache and Two-Phase Partition*（Ye et al., 2024）——前缀感知的 KV 块共享与重旋转思想，是本文 §6.1 重旋转的直接来源之一。

**直接相关（本文算法与对比的基础）**

4. *Prompt Cache: Modular Attention Reuse for Low-Latency Inference*（Gim et al., 2024）——直接复用非前缀 KV 的方案，本文的 full reuse 基线；重点看它为什么有精度损失。
5. *CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion*（Yao et al., 2025）——本文计算侧算法的源头；重点读 KV 偏差跨层相关的观察与 top-$K$ 选择，再对照本文看哪些部分为了静态图被改造。
6. *SpinQuant: LLM Quantization with Learned Rotations*（Liu et al., 2025b）——本文 KV INT8 量化与 Hadamard 变换的来源；理解为什么重旋转要附带反变换/再量化。

**端侧 LLM 与 NPU 执行模型**

7. *mllm: A Fast LLM Inference Engine for Mobile NPU*（Xu et al., 2025）——本文多次引用的"移动 NPU 上多 shard 执行 LLM"的来源，也是二维流水的硬件依据。
8. *PowerInfer-2: Fast Large Language Model Inference on a Smartphone*（Xue et al., 2024）——端侧稀疏权重加载，对比本文"复用 KV"与它"减少权重读取"两种不同的省法。
9. ExecuTorch（PyTorch 官方仓库，github.com/pytorch/executorch）——本文基线引擎与 HTP 后端的宿主，复现时的起点。
10. *Scaling LLM Test-Time Compute with Mobile NPU on Smartphones*（Hao et al., 2026）——本文在 §4.1 引用它作为 Qualcomm HMX tile 利用率策略的依据，在 §8 将其归入 NPU flash attention 与混合精度 GEMM 优化；用于理解 $L$ 取 32 倍数与 $K$ 对齐的原因。

**后续改进方向（【推演】）**

- 把图切换开销纳入式 4，研究"减少交替"的 DP 变体。
- 对算法 1 的候选族做穷举 oracle 验证，必要时扩展为"所有合法后缀长度"。
- 在 Apple ANE / MediaTek APU 上复现 §4.3 的可移植性论证。
- 探索 $r$ 的自适应选择：按 chunk 长度与质量要求动态决定 $K$。

**推荐阅读顺序**：1 → 4 → 5 → 2 → 3 → 6 → 7 → 本文 §4–§6 → 8–10 按需。

## 17. 参考资料

- 原文：Huang, Z., Chen, S., Niu, C., Sun, Y., Wang, Z., Zhao, Z., Lv, C., Wu, F., Chen, G. *Dynamic Flow, Static Graph: KV Cache Reuse for Efficient LLM Serving on Mobile NPUs.* EuroSys '27. [arXiv:2609.34727](https://arxiv.org/abs/2609.34727)。DOI: 10.1145/3842654.3848526。
- 代码：论文未给出官方代码仓库。
- 基线引擎：ExecuTorch，[github.com/pytorch/executorch](https://github.com/pytorch/executorch)（论文 §7.1 与参考文献所列）。
- 评测集：SkillsBench，[github.com/benchflow-ai/skillsbench](https://github.com/benchflow-ai/skillsbench)（论文参考文献脚注所列）；HotpotQA（Yang et al., 2018）；LoCoMo（Maharana et al., 2024）及其派生集 LoCoMo-MC10。
- 本文引用的关键前作（标题与作者按论文参考文献，链接未在本次核实）：Kwon et al. 2023（PagedAttention）；Zheng et al. 2024（SGLang）；Ye et al. 2024（ChunkAttention）；Gim et al. 2024（Prompt Cache）；Yao et al. 2025（CacheBlend）；Liu et al. 2025b（SpinQuant）；Jin et al. 2025（RAGCache）；Qin et al. 2025（Mooncake）；Liu et al. 2025a（LMCache）；Lee et al. 2024（InfiniGen）；Xu et al. 2025（mllm）；Xue et al. 2024（PowerInfer-2）；Wang et al. 2024 / Lv et al. 2022（MNN）；Hao et al. 2026（Scaling LLM test-time compute with mobile NPU on smartphones）。

<!-- 事实核对记录
1. 作者、机构、会议、DOI：取自 arXiv HTML 页眉（第 175–223 行），与任务描述一致。
2. 代码链接：全文 grep "github" 仅命中 SkillsBench 数据集脚注与 ExecuTorch 参考文献条目，论文自身未给出代码仓库，文中如实标注。
3. 式 1–9、算法 1–4、图 1–20、表 1–3 的编号与内容：均取自正文与附录原文；式 4 与附录 B 式 5 为同一转移方程，文中已说明。
4. 数字：56 KB/token、56 MB/1024 token、200 ms、2–5×、1.5×–5.4×、1.3×–2.5×、40%–60%、≤4%、约 30%、12%、32–56% / 42–65% / 68–81%、2.15–5.93 s、67.4–78.3%、94.1–99.7%、9–215 ms、44.9–67.9%、0.87–1.99 s、消融各项百分比、能耗表数值、6.34 W / 6.68 W、L_S=512、L_P=128、r=0.25、功率与设备规格：均为论文原文数值。
5. 56 KB/token 与模型结构的对应关系为反推（【推导】），具体 KV 头数未在论文中给出。
6. §6.3 手算的所有延迟值与分布、§6.4 的 t_p=90 ms、§7.4 的全部参数、§9.3 的 0.7 / 0.28 ms/token 与 10 GB/s、§11.2 的反例数值：均为自造的【推演】数值，算术已逐步核对；其中 0.7–1.93 ms/token 由论文 2.15–5.93 s / 3072 token 反推。
7. "40%–60%" 与 Figure 13 各子图范围的关系为本文分析（§10.2），论文未明确解释两者差异。
8. §11.1 列出的开放点均为"论文未说明"的事项，未断言为缺陷；验证方法为本文建议。
9. §12–§13 全部为【推演】的迁移建议，不是论文结论。
10. 参考文献的 arXiv 编号与链接未在本次核实，§16/§17 仅给标题与作者；仅保留论文页眉给出的 arXiv 链接与论文中出现的两个 GitHub 链接。
11. 不适用章节：无。论文含公式（§6 已手算）与算法（§7 已手推），有系统实现细节（§8 以论文事实 + 标注的建议实现填充，因无源码未给真实路径），有实测数据（§10）。
-->
