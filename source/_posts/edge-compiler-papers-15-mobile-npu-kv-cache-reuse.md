---
title: 端侧编译器论文精读（15）：动流静图——移动 NPU 静态编译图上的 KV Cache 复用
date: 2026-12-23 16:00:00
categories: [论文精读, LLM on NPU]
tags: [论文精读, edge-compiler-papers, LLM, NPU, 端侧, KV-Cache, Prefill, 推理, 性能优化]
math: true
---

> 论文：Dynamic Flow, Static Graph: KV Cache Reuse for Efficient LLM Serving on Mobile NPUs（Zhengxiang Huang et al.，上海交通大学 & 阿里巴巴集团，EuroSys 2027 / arXiv 2026-09）· [arXiv:2609.34727](https://arxiv.org/abs/2609.34727) · 全文约 1.3 万词（正文 9 节 + 附录 A–G），阅读约 60 分钟。本文基于 arXiv 全文 v1 整理，章节号与原文对应。

## 0. 一句话总结 & 为什么读它

这篇论文回答的是一个此前没人在手机上做成的问题：**云端那套"前缀缓存 + 非前缀选择性重计算"的 KV cache 复用，怎么搬到必须静态编译、内存和带宽都卡得很死的移动 NPU 上？** 作者（上海交大牛超悦组，与阿里合作）的答案是"算存协同设计"：计算侧把 CacheBlend 式的动态选择性重计算用 chunk-and-pad、有效掩码、强制选中末 token、scatter-gather 塞进一张**预编译的静态图**，再用动态规划在多张静态图之间做 chunk 合并；存储侧做 NPU 缓冲区 → CPU 内存池 → Flash 的三级 KV 管理，Flash 上用"前缀树 + 哈希 + 语义索引"的混合结构，配成本感知的预取与驱逐；最后用 IO–CPU–NPU 二维流水把搬数据的延迟藏到 NPU 计算后面。

结果：在三款骁龙手机（Hexagon V75/V79/V81）、四个模型（Qwen3-1.7B/4B、Llama3.2-1B/3B）和三类负载上，相对 ExecuTorch 无复用 TTFT 降低 40–60%（1.5×–5.4× 加速），相对仅前缀缓存 1.3×–2.5×，精度损失 ≤ 4%，prefill 能耗降低 52–77%。

为什么值得端侧编译器开发者读：它给了一张**"动态算法 → 静态图"的翻译模板**——论文把 CacheBlend 的 5 种动态性逐一对应到 NPU 的 4 类静态约束，再逐条给出图层面的解法（§3.1、§4.1）；这套分析框架和那张"按负载长度分布选图尺寸"的公式，几乎可以原样搬到昇腾 / 麒麟的 OM 静态图流程里。对做 Kirin / Ascend 图编译器的人来说，这是一篇少见的、把"静态图约束"当成一等公民来设计的系统论文。

## 1. 背景与问题

### 1.1 负载：长上下文 + 重复上下文，手机上代价更高

论文的出发点是一个应用层事实：本地优先（local-first）的 LLM 服务——长对话助手、反复检索同一批文档的问答、每个任务都要加载共享技能描述的智能体——其 prompt 里**系统提示、检索到的文档块、技能说明会跨请求反复出现**。云端服务同样有这种冗余，但手机上更痛：图 1(a) 在 Xiaomi 15 Pro 上用 ExecuTorch 跑 Qwen3-1.7B，同一 prompt 长度下移动 NPU 比云端 GPU 慢 2–5×，prompt 超过 2k token 后 TTFT（time-to-first-token，首 token 延迟）达到秒级并近似线性增长。

### 1.2 前人怎么做

**云端 KV 复用**已经相当成熟。前缀复用（prefix caching）利用"前缀的 KV 状态不依赖后续 token"这一性质做无损复用，vLLM 的 PagedAttention、SGLang 的 Radix 树、ChunkAttention 的前缀感知分区都是代表。非前缀复用更灵活但有损：Prompt Cache 直接复用非前缀块，无法恢复真实的位置依赖和跨块注意力，精度掉得厉害；CacheBlend 则在 RAG 场景下只重算 KV 偏差最大的一小部分 token（重算比例 $r$），其余复用，是"精确但受限的前缀复用"和"昂贵的全量重算"之间的折中。系统层面还有 Mooncake 的 KV 中心架构、RAGCache 的知识树、LMCache 的统一 KV 层、Strata 的分层上下文缓存、InfiniGen 的关键 KV 预取。图 1(b) 在 RTX 5090 上显示，命中时前缀缓存与非前缀复用可以给批处理请求带来 2×–3× 的延迟削减。

**端侧 LLM 推理**则集中在单请求效率上：ExecuTorch、MLC-LLM、llama.cpp、MediaPipe 各自有 NPU / GPU 后端与量化方案；学术侧有 mllm 的 NPU GEMM 核、HeteroLLM 的 GPU–NPU 协同、T-MAC / T-MAN 的查表低比特核、PowerInfer-2 / LLM in a flash 的激活稀疏权重卸载、NPU flash attention 与混合精度 GEMM 等。论文的判断是：这些工作**基本不提供跨请求的持久 KV 复用，也没有运行时分层 KV 管理，更不支持保质量的非前缀复用**。

### 1.3 为什么云端方案搬不过来

论文把原因归为两条结构性的差异，而不是"手机慢一点"这种量的问题。

**计算侧：静态图 vs 动态流。** 云端 GPU 有可编程的张量核心和 SIMT 并行，天然容纳动态 shape 和不规则图；移动 NPU 则围绕**固定 shape 的矩阵 tile 单元**构建，跑的是离线预编译、算子 shape 和流程全部静态确定的图，图构建 / 优化 / 编译的开销只有离线做才可接受。这不是某一家的事——论文点名 Qualcomm HTP、MediaTek APU、Apple ANE 都是这种偏好，而且在他们评测的三代 Hexagon 上都成立。此外移动 NPU 在整数 GEMM（如 $W_{\mathrm{INT4}}A_{\mathrm{UINT16}}$）上效率最高，偏好离线标定的静态量化，而选择性重计算里的"比较再选择"阶段恰恰是数值分布高度依赖输入、难以离线标定的。

**存储侧：带宽墙与容量墙。** 论文表 1 把端云内存层级放在一起对比：

| 平台 | 内存层级 | 容量 | 带宽 | 互联 |
|---|---|---|---|---|
| 端侧 | Cache / TCM | 2–8 MB | – | – |
| 端侧 | CPU LPDDR | 8–16 GB | ~60 GB/s | 片上总线 |
| 端侧 | Flash | 128 GB–1 TB | ~500 MB/s | I/O 总线 |
| 云端 | GPU Cache | ~100 MB | – | – |
| 云端 | GPU HBM | 24–640 GB | 1–3 TB/s | NVLink |
| 云端 | CPU DRAM | 0.5–10 TB | 50–300 GB/s | PCIe |
| 云端 | 分布式存储 | 10–1000 TB | 0.5–2 GB/s | RDMA |

（来源：论文 §2.2 表 1。）端侧 Flash 比云端分布式存储还慢一个量级，LPDDR 带宽比 HBM 低一到两个量级。论文 §3.2 给了一个具体数字：Qwen3-1.7B 的 8-bit KV cache 每 token 约 56 KB，1024 token 的 prompt 就是 56 MB；在 Xiaomi 15 Pro 上从 Flash 加载并映射进内存池约需 200 ms——如果藏不住，NPU 的执行优势就被吃掉了。

### 1.4 CacheBlend 的 5 种动态性

要理解后面的解法，得先把问题拆开。论文 §2.1 把 CacheBlend 式选择性重计算的计算图归纳出 **5 种动态性**（图 4(a)）：

1. **输入 shape 动态**：不同请求 prompt 长度差异很大；
2. **重计算选择动态**：哪些 token 要重算由 KV 偏差决定，运行时才知道；
3. **数值范围动态**：第 0 层第 $i$ 个 token 的偏差按原文公式 (1) 计算

$$\Delta KV[i]=\left\|KV_{\mathrm{layer}\,0}[i]-\widehat{KV}_{\mathrm{layer}\,0}[i]\right\|_{F}^{2}$$

其取值从 0 跨到 2000，且不同 prompt 的分布差异很大（图 4(b) 热力图），静态量化到 8/16-bit 整数容易上溢或下溢；
4. **末 token 输出动态**：最后一个 prompt token 必须被选中重算，才能产生后续自回归解码所需的 logits；
5. **复用模式动态**：前缀可复用、非前缀可复用、新 token 在一个 prompt 内任意交错，长度不定。

论文 §3.1 把这 5 条逐一翻译成与 NPU 的冲突：① 对应静态图里**张量尺寸固定**；②④ 对应**算子图固定**（哪些 token 走重算路径不能变）；③ 对应**量化参数静态**；⑤ 对应**图的调用方式静态**。这张对照表是全文的骨架——后面 §4 的每个机制都能对应到其中一行。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：云端 KV 复用的算法本身（前缀树、Top-K 选择性重算）并没有什么手机上不能跑的；真正的障碍是这些算法默认"运行时可以随意改变 shape、分支和调用次数"。论文的贡献不是发明新算法，而是把 CacheBlend 的每一种"运行时才知道"的信息，要么用填充和掩码在固定 shape 内表达，要么推迟到图外的调度器去决定。</div>

## 2. 核心思想

一句话：**把"哪些 token 重算"这个动态决策留在图外，把"给定要重算的 token 集合，如何执行重算"固化成一张静态图；再用一个动态规划调度器决定每个 chunk 该调用哪张图。**

系统的整体结构如论文图 2 所示，可以按数据流分成四段：

```text
输入 prompt
   │
   ▼
[匹配] Flash KV DB ──(前缀树 / 64-bit 哈希 / 语义索引 + LCS)──▶ 每段 token 标记为
                                                                   prefix / non-prefix / new
   │
   ▼
[调度] Inter-graph DP（公式 4）：决定每个尾部 chunk 用"选择性重算图 S"还是"完整 prefill 图 P"
   │
   ▼
[加载] Flash → CPU KV 内存池 →（预取/驱逐，成本感知）→ CPU–NPU 共享缓冲区
   │        └── CPU 侧 RoPE rerotation（含 SpinQuant Hadamard 反量化/再量化）
   ▼
[执行] NPU 静态图 S（L_S=512）或 P（L_P=128）；IO–CPU–NPU 二维流水
   │
   ▼
[存储] 新产出的 KV 先留在 CPU 池标脏，异步批量落盘
```

计算侧最核心的两个公式都来自 §4.1。第一张公式 (2) 说：用一张输入尺寸为 $L$ 的静态图处理 $n$ 个 token，延迟就是"调用次数 × 单次延迟"：

$$\mathrm{Latency}_{P}(n)=\left\lceil\frac{n}{L_{P}}\right\rceil\cdot\mathrm{Latency}_{P}(L_{P}),\qquad \mathrm{Latency}_{S}(n)=\left\lceil\frac{n}{L_{S}}\right\rceil\cdot\mathrm{Latency}_{S}(L_{S})$$

第二张公式 (3) 说：图尺寸 $L$ 的选择是一个**按负载长度分布加权求期望**的优化问题：

$$\mathbb{E}(\mathrm{Latency}_{G})=\sum_{n=1}^{N}\mathrm{freq}(n)\cdot\mathrm{Latency}_{G}(n),\quad G\in\{P,S\}$$

其中 $\mathrm{freq}(n)$ 是从代表性负载里统计出的长度频率。这两张公式极其朴素，但它们正是"静态图 + 动态输入"这对矛盾的标准解法：**你不可能为每个 $n$ 编译一张图，那就选一个让期望延迟最小的 $L$，多出来的用 padding 填。** 图外的调度则由公式 (4) 给出：

$$T[i]=\min\bigl\{T[i-l_{s}(i)]+t_{s},\;T[i-l_{p}(i)]+t_{p}\bigr\}$$

$T[i]$ 是处理到位置 $i$ 的最小延迟，$t_s$、$t_p$ 是两张图的单次调用延迟，$l_s(i)$、$l_p(i)$ 分别是"以 $i$ 结尾、能被一次 S 图 / P 图吃掉的最长后缀"。这两张公式就是全文的"2 分钟版本"。

## 3. 方法拆解

### 3.1 图内设计：一张静态的 KV 重算图（§4.1）

论文图 6 展示了第 0 层的 NPU 静态 KV 重算图。它把 §1.4 的 5 种动态性逐条处理：

**输入 shape（①）→ chunk + pad + mask。** 非前缀 token 被切成固定长度 $L_S$ 的切片，不整除的部分补齐。在计算 KV 偏差之前先施加一个**有效掩码（valid mask）**，把补齐位置的 token 排除在 Top-K 选择之外，避免无效 token 被误选进重算。

**末 token 必选（④）→ 掩码强制。** 同一个掩码还保证最后一个 token 无论落在最后一个 chunk 的什么位置都被选中（图 6 中的绿色箭头），从而正确产出 logits。论文把这个组合称为 chunk-pad-mask。

**选择动态（②）→ scatter-gather。** Top-K 选出高偏差 token 后，图中用 scatter-gather 把这些 token 重算出的 KV 收集起来，再散射回被复用的 KV cache，替换对应条目。哪些位置被替换完全由 gather/scatter 的索引张量决定，而索引张量是**输入**，不是图结构——图本身不变。

**数值范围（③）→ 混合精度。** 偏差计算和 Top-K 比较全部用 FP16 执行，而不是像其他中间激活那样量化到 INT8/UINT16；并额外乘一个 $\frac{1}{\sqrt{D_{head}}}$ 的缩放因子压低中间偏差张量，防止 FP16 溢出。附录 A 进一步说明了整张图的量化方案：沿用 ExecuTorch 的 $W_{\mathrm{INT4}}A_{\mathrm{UINT16}}KV_{\mathrm{INT8}}$，KV 用 SpinQuant 做 8-bit 量化（对 KV 分布做 Hadamard 变换抑制离群值），大部分中间激活走 UINT16，只有"精度关键"的偏差计算与 Top-K 保留 FP16。

**图尺寸怎么选（§4.1 "Latency-Optimized Graph Size Configuration"）。** 按公式 (2)(3)，图尺寸被限制为 32 的倍数（对齐 Qualcomm HMX GEMM tile），然后在候选集里选期望延迟最小者。论文图 7(a) 给出的规律很典型：per-token 延迟在小输入时很高（硬件利用率差），随输入增大急剧下降，最后缓慢收敛；最优点就在拐点处——再增大输入尺寸不会再提高利用率，只会增加 padding 开销。图 7(b) 则显示延迟随输入长度呈阶梯状上升（每跨过一个 $L$ 的整数倍就多一次调用）。最终选出的配置是 $L_S=512$、$L_P=128$，重算比例 $r=0.25$（论文说这是为了让中间张量 shape 保持 32 的倍数，同时兼顾 HMX tile 利用率与生成质量）。在这个配置下，处理同样多的非前缀可复用 token，选择性重算（$L_S=512$）的延迟比普通 prefill（$L_P=128$）低 2–3×。

值得注意 $L_S \gg L_P$：选择性重算图每次只真正计算 $r=25\%$ 的 token，所以它"名义上"能吃下更多输入而实际计算量不大，这是两张图尺寸悬殊的原因。

### 3.2 图间设计：用动态规划合并 chunk（§4.2、附录 B）

有了两张静态图，接下来要决定每个 token 走哪张图。默认策略是按类型分：前缀 token 不调用图，非前缀 token 走 S 图，新 token 走 P 图。问题是三种 token 交错出现时，这种朴素策略会产生大量**没填满的图调用**，padding 白白浪费算力。

论文的关键观察是：**新 token 也可以安全地由 S 图处理**——因为新 token 没有 cache，本来就会被全选重算，S 图对它们而言退化为普通 prefill。于是可以把新 token "合并"进相邻的、没填满的 S 图调用里。但合并有约束：S 图的容量是 $L_S$，且必须保证至少 $r$ 比例的 token 是真正需要重算的非前缀 token，否则就不如直接调 P 图。

这就是公式 (4)/(5) 的 DP：对以 $i$ 结尾的最后一个 chunk，要么用 S 图、要么用 P 图，取延迟更小者。$l_p(i)$ 很简单——P 图在容量 $L_P$ 内尽量往后塞，直到预算用完或碰到前缀复用区。$l_s(i)$ 稍复杂：从 $i$ 向前扫描，遇到非前缀复用段（$p_j=1$）时其 token 直接消耗重算容量；遇到新 token 段（$p_j=2$）时，若剩余容量为 $q$，最多吸收 $\lfloor qr\rfloor$ 个新 token，且每吸收 $\Delta$ 个新 token 要扣掉 $\lceil\Delta/r\rceil$ 的容量。附录 B 给出了完整伪代码（算法 1–3），核心部分如下：

```text
算法 1  Dynamic Programming Chunk Merge（论文附录 B）
输入: 段列表 P_j=(s_j, e_j, p_j)；S 图容量 L_s 与延迟 t_s；P 图容量 L_p 与延迟 t_p；最小重算比 r
输出: 最小延迟 T[L-1] 及每个 chunk 的决策

for i = 0 .. L-1:
    if i 在前缀复用区: T[i] ← 0; continue
    l_s ← ComputeSRLength(P, i, L_s, r)     # 以 i 结尾、能塞进一次 S 调用的最长后缀
    l_p ← ComputePrefillLength(P, i, L_p)   # 以 i 结尾、能塞进一次 P 调用的最长后缀
    v_s ← T[i-l_s] + t_s                    # i-l_s<0 时 T 取 0
    v_p ← T[i-l_p] + t_p
    if v_s < v_p: T[i] ← v_s; dec[i] ← (i-l_s, SR)
    else:         T[i] ← v_p; dec[i] ← (i-l_p, P)
return T[L-1], dec

算法 3  ComputeSRLength(P, i, L_s, r)（节选）
q ← L_s; ℓ ← 0; x ← i
while q > 0 and 当前段不是前缀复用段:
    a ← x - s_j + 1                        # 当前段可用后缀长度
    if p_j == 2 (新 token):                 # 只能吸收有界数量的新 token
        Δ ← min(⌊q·r⌋, a); if Δ == 0: break
        ℓ ← ℓ + Δ; q ← q - ⌈Δ/r⌉
    else (非前缀复用):                      # 直接消耗重算容量
        Δ ← min(q, a); ℓ ← ℓ + Δ; q ← q - Δ
    x ← x - Δ; if x < s_j: j ← j-1
return ℓ
```

论文图 8 的玩具例子：S 图一次最多 4 个 token、P 图最多 2 个、$r=50\%$，则编号 12、15、20 的新 token 可以合并进相邻的 S 调用，P 图调用次数从 4 次降到 2 次，延迟约降 25%。

这个 DP 的价值在于它**全局**决定每个尾部 chunk 走哪张图，而不是局部贪心；并且它只依赖"预编译图的容量和实测延迟"两个数，换后端只需重新标定。

### 3.3 设计的可移植性（§4.3）

作者明确说这套计算侧设计不绑定 Qualcomm HTP：只要加速器暴露"提前编译、固定 shape 张量"的静态图（如 MediaTek APU、Apple ANE），chunk-pad-mask 和 scatter-gather 都能用标准张量算子表达；DP 调度器只依赖图容量与延迟。移植到新后端需要重标定 $L_P$、$L_S$ 和对齐粒度，是"集成 + profiling"而非"重新设计"。不过论文的实验只在 Hexagon 上做（见 §6）。

### 3.4 分层 KV 存储：三级结构（§5）

论文图 9 的存储系统由三部分组成，对应 §2.2 的端侧内存层级：

| 层级 | 结构 | 典型容量 | 作用（来源：§5.1、§5.2） |
|---|---|---|---|
| NPU KV 管理器 | CPU–NPU 共享缓冲区上的定长（=上下文长度）KV 缓冲区 | $10^1$ MB 量级 | 当前会话的 KV；NPU 用 DMA 搬进 TCM 供矩阵单元消费；管理器控制 CPU/NPU 共享与更新 |
| CPU KV 内存池 | 以数据库行 ID 为索引的轻量哈希表 | $10^2$ MB 量级 | 存新产出或从 Flash 预取的 KV chunk；新请求先查这里再查 Flash；内存紧张（如其他 App 争抢）时触发驱逐 |
| Flash KV DB | 前缀树 + 64-bit 哈希 + 语义索引的混合结构，基于 SQLite | GB 量级 | 持久化；可按用户/系统请求在存储压力下动态驱逐 |

**为什么内存池不是树。** 云端系统（SGLang、RAGCache）在内存里维护整棵前缀树；论文为了省内存，内存池只存 KV chunk 本体并用行 ID 索引，树结构留在 Flash 上。

**Flash 上的混合结构（§5.2）。** 前缀树沿用 SGLang / RAGCache 的做法支持前缀复用与层级组织；但树结构无法高效支持非前缀复用，于是补充两类索引：（a）每个缓存 chunk 关联一个紧凑的 **64-bit 哈希**，用于快速查找完全相同的 chunk；（b）为了**子 chunk 级**复用，再维护轻量**语义索引**——基于提取关键词的稀疏嵌入和截断的稠密嵌入向量（稠密嵌入只在 RAG 场景使用，因为那里嵌入本来就已算好并存储）。语义索引负责快速定位"可能包含可复用子序列"的候选 chunk，然后用**线性时间的最长公共子串（LCS）**在候选中确定真正的可复用子 chunk。

**LCS 怎么做到线性（附录 C）。** 两个 token 序列各不超过 512 个 token（数据库 chunk 上限），但词表可达 $10^6$。论文在较短序列 $X$ 上建**后缀自动机**，再把较长的 $Y$ 流式喂进去；转移表按 token-id 到状态的映射**稀疏存储**，内存与全局词表大小无关。自动机最多 $2|X|-1$ 个状态、$O(|X|)$ 条转移，哈希表转移期望 $O(1)$，总耗时期望 $O(|X|+|Y|)$；换成有序稀疏数组或平衡树则最坏 $O((|X|+|Y|)\log d_{\max})$，由于 $|X|,|Y|\le 512$，$\log d_{\max}\le 9$，实际仍近似线性。

**为什么不让 SQLite 直接存 BLOB（附录 D）。** 把大 KV 张量直接作为 SQLite BLOB 存放，在频繁插入、驱逐、更新下会产生严重的内/外部碎片，空闲页零散分布后 SQLite 难以为大 BLOB 分配连续区；而且 SQLite 页管理本身就建在文件系统之上，等于多叠了一层存储管理。论文实测全交给 SQLite 时插入和加载延迟都会升到秒级。因此本文的做法是：**SQLite 只存元数据**（chunk key、prompt 哈希、局部性统计、文件路径），KV 张量序列化为文件系统上的独立文件；删除一个 chunk 只需删元数据条目和对应文件，不触发页重排。

### 3.5 预取与驱逐：局部性 × 恢复成本（§5.3、附录 E–G）

**异步预取。** 在 I/O 空闲期，把预测复用概率高的前缀可复用 chunk 从 Flash 提前加载进内存池，优先处理"可能参与未来前缀复用"或"与最近访问 chunk 强相关"的 chunk，避免无谓的内存污染。

**成本感知驱逐。** 驱逐决策同时看两件事：这个 chunk 将来有多可能被复用（局部性），以及丢了它之后要花多少代价恢复（成本）。论文把两者都建了模型。

局部性模型（附录 E，公式 (6)）：

$$R(c_{i})=w_{s}R_{s}(c_{i})+w_{t}R_{t}(c_{i})+w_{m}R_{m}(c_{i})$$

其中 $R_s$ 是**空间局部性**（是否与最近复用的 chunk 属于同一棵前缀/非前缀树或同一篇文档——最近访问过的文档和历史更可能被再次访问），$R_t$ 是**时间局部性**（LRU 与 LFU 信号的轻量组合），$R_m$ 是**语义局部性**（用轻量的共访问查找表建模 chunk 间的相关性，例如"短信相关技能"与"网站登录技能"因验证码处理而经常一起出现）。论文指出 LRU/LFU 只抓时间局部性，RAGCache 的 PGDSF 主要面向前缀复用，都无法建模非前缀复用及其重算成本。驱逐策略用全部三个维度，预取只用空间与语义两维。

成本模型（附录 F）分两层。CPU 内存池里的 chunk 被驱逐后，代价是从 Flash 重新加载的延迟；但对非前缀 chunk 这个代价接近零，因为其加载延迟基本能被计算重叠掉（§6.1）：

$$C_{\mathrm{cpu}}(c_{i})=T_{\mathrm{load}}(c_{i})\ \text{若}\ c_{i}\in\mathcal{P};\qquad C_{\mathrm{cpu}}(c_{i})=0\ \text{若}\ c_{i}\in\mathcal{N}$$

Flash 上的 chunk 被驱逐后，代价则包含两项：一是该 chunk 自身的重算成本 $\mathrm{Latency}_{P}(|c_i|)$（按 §4.1 的模型估算完整 prefill 延迟）；二是**级联成本**——若被驱逐的 chunk 在一条前缀路径上，它的所有后代 chunk 都会失去"作为前缀一部分"的资格，退化成非前缀复用，需要额外付出选择性重算的开销：

$$C_{\mathrm{cascade}}=\sum_{c_{j}\in\mathrm{Des}(c_{i})}f(c_{j})\cdot \mathrm{Latency}_{S}(|c_{i}|),\qquad C_{\mathrm{flash}}(c_{i})=\mathrm{Latency}_{P}(|c_{i}|)+C_{\mathrm{cascade}}(c_{i})$$

论文图 20 的例子：chunk 6、7 原本可以作为前缀链 4-5-6-7 的一部分被无损复用，但驱逐 chunk 5 会打断链条，让 6、7 变成纯非前缀 chunk；相反驱逐 chunk 2 对 chunk 3 没有额外代价，因为 3 本来就是非前缀复用的。

最终的驱逐策略（附录 G.2）按 $R(c)\cdot C(c)$ 排序：**局部性高且恢复代价高的 chunk 优先保留**在高层，其余降级或删除。预取（G.1）则把 $R(c)\ge$ 阈值的 chunk 在空闲期异步搬入内存，主要针对前缀可复用 chunk。

### 3.6 二维流水：让搬数据不出现在关键路径（§6）

**加载侧（§6.1）。** KV 准备阶段有两件 CPU 适合做的事：从存储读取（I/O 密集）和 **RoPE rerotation**（内存密集）。非前缀复用的 K 张量是在旧 prompt 的位置上算的，必须按新 prompt 中的位置重新旋转；在量化工作流里还夹着 SpinQuant Hadamard 变换的反量化与再量化。论文把这些全部交给 CPU 异步执行，与计算密集的 NPU 执行重叠（图 11(a)）。

更进一步是 **chunk–shard 二维流水**（图 11(b)）：移动 NPU 把 LLM 切成多个模型 shard 执行，prompt 又按 chunk 处理，于是有两个流水维度——NPU 跑 chunk 0 的各 shard 时，CPU 同时为 chunk 0 后续 shard 和 chunk 1 准备 KV。图 12（Qwen3-1.7B @ Xiaomi 15 Pro）显示，引入 shard 级并行后，前缀 chunk 和第一个非前缀 chunk 的不可重叠加载延迟降低 4×。

**存储侧（§6.2）。** 同步把 KV 从内存池序列化到 Flash 会带来用户可见的卡顿。论文采用**惰性异步持久化**：新生成的 KV chunk 先留在 CPU 内存池并标记为脏条目，真正的序列化由后台线程在 I/O 总线空闲时执行（例如与解码阶段重叠），写操作尽可能批量以减少 Flash 写放大和元数据开销。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：这篇论文的存储设计与云端 KV 系统最大的区别在于"<b>把恢复成本写进驱逐公式</b>"。云端 HBM 带宽充裕，LRU/LFU 够用；端侧 Flash 只有 ~500 MB/s，丢错一个 chunk 的代价可能是几百毫秒的重加载或一次完整 prefill。公式 (7)–(9) 本质上是在说：非前缀 chunk 可以随便丢（加载能被藏住），前缀链上的 chunk 要慎重（丢了会连累后代）。这个"成本不对称"是端侧特有的。</div>

## 4. 实验与结果

### 4.1 实验设置（§7.1）

| 项目 | 配置 |
|---|---|
| 负载 | 文档问答：HotpotQA 随机抽 400 条 easy 级问题，上下文按 1024 字符切块建库，用 Qwen3-Embedding-0.6B 的 L2 距离检索 top-6；长对话问答：LoCoMo-MC10（源自 LoCoMo），取 2 个超长对话会话共 74 条单跳 QA，检索 top-6 对话块；智能体技能：从 SkillsBench 构建，10 个共享技能 + 39 条任务指令 |
| 设备 | Meizu 21（Snapdragon 8 Gen 3，12 GB + 256 GB，Hexagon V75，中端）；Xiaomi 15 Pro（8 Elite，16 GB + 512 GB，V79）；Honor Magic 8（8 Elite Gen 5，12 GB + 512 GB，V81） |
| 模型 | Qwen3-1.7B、Qwen3-4B、Llama3.2-1B-Instruct、Llama3.2-3B-Instruct，主要量化为 INT4 |
| 引擎 / 后端 | ExecuTorch + Qualcomm HTP（QNN） |
| 基线 | **no reuse**：原版 ExecuTorch；**prefix caching**：复现 SGLang Radix 树前缀复用；**full reuse**：复现 Prompt Cache 的前缀 + 非前缀全量直接复用。后两者的 KV 存储后端均由作者基于 SQLite 实现，以保证同一存储栈下公平比较 |
| 指标 | 平均 TTFT；文档问答 / 长对话的生成准确率；Android BatteryManager 测得的平均功率与 prefill 能耗 |
| 关键配置 | $L_S=512$，$L_P=128$，重算比例 $r=0.25$ |

### 4.2 端到端：TTFT、质量与能耗（§7.2）

**质量–延迟折中（图 14，Qwen3-1.7B/4B @ Xiaomi 15 Pro，HotpotQA 与 LoCoMo）。** 本系统相对 no reuse 与 prefix caching 把工作点大幅推向"低 TTFT + 高准确率"的左上角，TTFT 降低约 40–60%，准确率下降 ≤ 4%。prefix caching 虽然无损，但只能利用连续前缀，延迟改善有限。full reuse 的 TTFT 略低于本系统，但因直接复用非前缀 KV 而无选择性重算，准确率下降约 30%；而且它只比本系统快 12%——因为其 rerotation 开销无法通过流水有效隐藏，暴露在关键路径上。基于此论文在后续评估中排除了 full reuse。

**跨任务 / 模型 / 设备（图 13）。** 各配置下本系统 TTFT 均最低：相对 no reuse 加速 1.5×–5.4×，相对 prefix caching 1.3×–2.5×。图 13 三个子图标题给出的"相对原版 ExecuTorch"的 TTFT 降幅区间分别为：HotpotQA 32–56%、LoCoMo 42–65%、SkillsBench 68–81%。

两类负载的表现差异很有信息量。**技能负载**以 prefix 复用为主（多个任务共享同一技能描述和工具说明），prefix caching 与本系统都能降 TTFT 50% 以上，本系统的额外收益来自预取优化与算存流水。**文档问答与长对话**则有大量非前缀复用：检索到的文档块或对话历史以不同顺序、不同组合动态拼进 prompt，连续前缀很难命中；加上手机内存有限导致 Radix 树频繁驱逐、无法缓存所有组合，prefix caching 在这两类负载上只有 1.1×–1.2× 的收益，而本系统凭非前缀复用拿到 1.5×–2.9×。

**能耗（表 3，Xiaomi 15 Pro，Qwen3-4B-Instruct-2507）。** 本系统平均功率 6.34 W，no reuse 6.68 W——KV 管理的额外操作没有明显抬高功率，因此延迟降低直接转化为能耗降低：

| Prefill 能耗 (J) | HotpotQA | LoCoMo | SkillsBench |
|---|---|---|---|
| No Reuse | 24.76 | 32.61 | 18.02 |
| Ours | 11.89 | 10.75 | 4.13 |
| 变化 | −52.0% | −67.0% | −77.1% |

### 4.3 敏感性分析（§7.3）

**前缀复用比（图 15）。** 3072 token 时，全量 prefill 在不同模型 / 设备组合下耗时 2.15–5.93 s；75% 前缀复用减少 1.54–4.43 s（降幅 67.4–78.3%）；复用比达 100% 时降幅 94.1–99.7%，残余 prefill 延迟仅 9–215 ms。结论：可复用 KV 构成连续前缀时，本系统几乎零额外开销；命中率越高收益越大，prompt 越长收益越明显。

**非前缀复用比（图 16）。** 同样 3072 token，100% 非前缀复用减少 1.08–3.80 s（相对 no reuse 降幅 44.9–67.9%），残余延迟 0.87–1.99 s——这是非前缀复用与选择性重算本身的代价。残余明显高于前缀复用，但仍远低于全量 prefill，说明省下的模型计算大于复用管理的额外开销。

### 4.4 消融（§7.4，图 17）

配置：Qwen3-1.7B、LoCoMo、Xiaomi 15 Pro。作者把端到端延迟拆成五部分：前缀/非前缀匹配、驱逐与存储、KV 加载、KV rerotation、NPU 执行。**完整系统下 NPU 执行占 TTFT 的 95% 以上**，即复用引入的开销基本被隐藏和摊销。逐个关闭组件后：

| 关闭的组件 | 后果（来源：§7.4） |
|---|---|
| 图尺寸优化 | 图利用率下降，总延迟 +48% |
| chunk 合并算法 | 总延迟 +23% |
| CPU 内存池 | 从 Flash 加载 KV 变慢，延迟 +约 20% |
| Flash 混合结构 → 朴素 SQLite BLOB | 匹配开销升一个数量级，总延迟近 2× |
| 驱逐策略 | 非前缀可复用 chunk 命中率降约 3×，延迟 +60% |
| IO–CPU–NPU 流水 | 加载与 rerotation 无法重叠，延迟 1.5× |
| 异步 KV 存储 | 同步 Flash 序列化暴露在关键路径，延迟近 2× |

论文总结：关闭任一组件使 TTFT 增加 1.21–2.33×。

### 4.5 实验设置的局限

- **只有 Qualcomm Hexagon。** 三款设备都是骁龙平台，§4.3 声称的可移植性（APU、ANE）没有实测。
- **基线是作者自己复现的。** prefix caching 与 full reuse 都由作者在 SQLite 上实现，逻辑上对应 SGLang Radix 树与 Prompt Cache，但与原系统在细节上必然不同；论文也说明因云端系统不支持移动硬件而不直接对比。
- **$r=0.25$ 固定。** 重算比例没有随负载或精度要求自适应，不同 $r$ 下的质量–延迟曲线未给出。
- **能耗只在一款设备、一个模型上测。**
- **精度评估只覆盖文档问答和长对话**，技能负载未报告准确率。

## 5. 对端侧编译器 / Depth-First 融合的启示

这篇论文虽然面向 Qualcomm HTP，但它的核心问题——**动态算法如何在 ATC 式的静态编译图上落地**——正是昇腾 / 麒麟端侧编译器每天面对的问题。下面给出我认为可以直接搬的东西。

**（1）把"动态性 → 静态约束"对照表做进编译器的 KV 复用 pass 里。** 论文 §3.1 的那张表（shape 动态 ↔ 张量尺寸固定，选择/末 token 动态 ↔ 算子图固定，数值范围动态 ↔ 量化参数静态，复用模式动态 ↔ 调用方式静态）本身就是一份 checklist。在昇腾 OM 流程里引入 KV 复用时，可以按这张表逐行检查：哪些动态性用"固定 shape + mask + gather/scatter 索引张量"吸收（①②④），哪些用混合精度吸收（③），哪些必须留给运行时调度器（⑤）。具体到算子：Top-K 选择后用 `Gather`/`Scatter` 类算子做 KV 替换，索引作为输入张量传入，图结构保持不变——这要求编译器把这类索引张量标记为"运行时可变输入"而非编译期常量。

**（2）多静态图 + DP 调度器是零算法改动的可复用组件。** 公式 (4) 的 DP 只需要每个预编译图的"容量"和"实测单次延迟"，这两者在 OM 模型上都可以离线 profiling 得到。做法是：为 prefill 编译若干个尺寸（如 128/256/512 的 token 桶），为选择性重算图另编译一组，然后按论文附录 B 的算法 1–3 在运行时为每个 chunk 选图。这和现有 OM 推理框架里"按 batch 分桶选模型"的思路同构，区别只是从"按长度选一张"变成"按 DP 在多张图间做全局调度"。前提条件：运行时要支持多个 OM 模型实例常驻，且切换图的调度开销可忽略（论文未报告切换开销，在昇腾上需实测）。

**（3）图尺寸按负载分布选，对齐粒度按硬件 tile 换。** 公式 (3) 的 $\mathrm{freq}(n)$ 需要从目标应用的 prompt 长度分布里统计；对齐粒度论文取 32（HMX tile），在昇腾 / 麒麟上应替换为目标芯片 Cube 单元的对齐要求重新标定 $L_P$、$L_S$。这个标定是"一次 profiling"的工作量，作者在 §4.3 也把它列为移植的主要成本。

**（4）KV 复用的存储层要按"恢复成本不对称"来设计驱逐。** 公式 (7)–(9) 对昇腾 / 麒麟端侧同样适用：Kirin 平台上 CPU 与 NPU 共享 DDR，Flash 带宽同样有限。可以复用的经验是：非前缀 chunk 的加载延迟若能被计算重叠，就把它当作"零成本驱逐"，把内存预算让给前缀链上的 chunk；被驱逐的前缀 chunk 要计入级联代价。这比直接搬 LRU 更适合端侧。

**（5）RoPE rerotation 与 Hadamard 变换放 CPU，与 NPU 执行做 shard 级流水。** 论文 §6.1 的分工逻辑是"内存密集的交给 CPU，计算密集的留给 NPU"。昇腾 / 麒麟端侧是 CPU+NPU 异构，这一分工可以直接借用；shard 级二维流水（NPU 跑当前 shard 时 CPU 准备下一 shard 的 KV）要求模型按 shard 切分并在运行时协调，这在已有的分段式 OM 推理框架里是可以实现的。

**（6）精度敏感的子图保留 FP16，并用缩放因子防溢出。** KV 偏差这种跨 0–2000 的中间量，在昇腾上同样不适合静态 INT8 量化；混合精度图（主 GEMM 走低比特，比较/选择子图走 FP16）是现成能力，关键是编译器要允许**同一张图内不同子图用不同精度**，并在偏差累加后插入 $1/\sqrt{D_{head}}$ 缩放。

**与 Depth-First 融合的关系。** 这篇论文不涉及层融合，但它处理的是同一类矛盾的另一面：DF 融合解决"多层之间中间结果不出片"，本文解决"多次请求之间 KV 不出设备"。两者在端侧编译器里可以是串联的两个 pass——前者管单次请求的计算效率，后者管跨请求的复用效率。

## 6. 局限与开放问题

1. **平台单一。** 实验全部在 Qualcomm Hexagon 上；MediaTek APU、Apple ANE 的可移植性只是论证，没有数据。
2. **重算比例固定。** $r=0.25$ 是为兼顾 HMX tile 利用率和质量选的常数，缺少按负载自适应或按质量目标调节的机制；不同 $r$ 下的质量–延迟曲线未给出。
3. **语义索引的覆盖面。** 语义索引依赖关键词稀疏嵌入和（仅 RAG 的）稠密嵌入，LCS 又是在 token-id 层面做精确匹配，对同义改写、语序变化的复用无能为力。
4. **局部性模型的权重未公开。** 公式 (6) 的 $w_s,w_t,w_m$ 如何确定、共访问表如何维护，论文未详细说明。
5. **持久化 KV 的隐私与一致性。** Flash 上的 KV 是用户对话内容的函数，跨会话持久化带来的隐私风险、以及模型版本更新后旧 KV 失效的问题，论文未讨论。
6. **切换开销未报告。** 多静态图之间切换、以及 DP 本身在运行时的开销没有单独量化（被归入"NPU 执行 > 95%"的结论里）。
7. **与投机解码、多会话并发等机制的交互未评估。**

## 7. 面试与工作中怎么讲这篇

**Q：为什么不能直接把 vLLM / SGLang 的前缀缓存搬到手机上？**

A：前缀缓存本身（Radix 树匹配）在手机上能跑，论文的 prefix caching 基线就是复现 SGLang 的树结构。真正的差距有两点：一是手机内存只有 8–16 GB 且要与其他 App 共享，Radix 树频繁驱逐，文档问答这类非前缀复用为主的负载只有 1.1×–1.2× 收益；二是云端系统默认运行时能动态改变 shape 和调用次数，而 NPU 跑的是静态图，非前缀复用所需的 Top-K 选择、scatter-gather 都必须先"翻译"成固定 shape 图才能执行。

**Q：选择性重算图为什么比 prefill 图大那么多（$L_S=512$ vs $L_P=128$）？**

A：因为 S 图每次只真正计算 $r=25\%$ 的输入 token，其余位置的 KV 直接复用，所以同样的计算预算下它能"名义上"接受 4 倍于 P 图的输入。$L_S$ 与 $L_P$ 都是按公式 (3) 用负载长度分布加权、限定为 32 的倍数后搜出来的期望延迟最优点；论文图 7 显示两者都落在 per-token 延迟曲线的拐点上。

**Q：图间 DP 调度器为什么能把新 token 合并进重算图？会不会损害精度？**

A：新 token 没有缓存，本来就要全量计算；在 S 图里它们会被 Top-K 全部选中（因为没有可复用的 KV 或者偏差最大），所以 S 图对它们等价于 prefill，精度不受影响。DP 的约束是保持至少 $r$ 比例的容量给真正需要重算的非前缀 token（算法 3 中的 $\lfloor qr\rfloor$），否则就不如调 P 图。

**Q：消融里最贵的是哪个组件？**

A：按论文图 17，关闭图尺寸优化延迟 +48%，关闭驱逐策略 +60%，关闭异步存储或把 Flash 混合结构换回 SQLite BLOB 都接近 2×，关闭 IO–CPU–NPU 流水是 1.5×。没有单一"银弹"——这正是作者强调"算存协同"的原因：计算侧的图优化和存储侧的分层管理必须配合，单独优化任一侧都会被另一侧的瓶颈抵消。

**Q：如果让你在昇腾 / 麒麟上复现这套方案，最先要验证什么？**

A：三件事：（a）目标芯片的 tile 对齐粒度和 prefill / 选择性重算两种图在不同尺寸下的实测延迟，用来重标定 $L_P$、$L_S$；（b）运行时能否让多个 OM 模型常驻并在 DP 决策下快速切换，切换开销是否可忽略；（c）CPU–NPU 共享内存与 Flash 带宽下，KV 加载和 rerotation 能否被 shard 级流水藏住——这三点分别对应论文的 §4.1、§4.2、§6。

## 8. 参考资料

- 原文：[arXiv:2609.34727](https://arxiv.org/abs/2609.34727)（EuroSys '27，DOI 10.1145/3842654.3848526）
- 非前缀选择性重算：CacheBlend（Yao et al., EuroSys 2025）；Prompt Cache（Gim et al., MLSys 2024）
- 前缀复用与 KV 系统：vLLM / PagedAttention（Kwon et al., SOSP 2023）；SGLang（Zheng et al., NeurIPS 2024）；ChunkAttention（Ye et al., ACL 2024）；RAGCache（Jin et al., TOCS 2025）；LMCache（Liu et al., 2025）；Mooncake（Qin et al., ACM TOS）；Strata（Xie et al., OSDI 2026）；InfiniGen（Lee et al., OSDI 2024）
- 端侧 LLM 推理：ExecuTorch（[github.com/pytorch/executorch](https://github.com/pytorch/executorch)）；mllm（Xu et al., ASPLOS 2025）；HeteroLLM（Chen et al., SOSP 2025）；NPU flash attention / 混合精度 GEMM（Hao et al., EuroSys 2026）；T-MAC（Wei et al., EuroSys 2025）；T-MAN（Wei et al., 2025）；PowerInfer-2（Xue et al., 2024）；LLM in a flash（Alizadeh et al., ACL 2024）
- 量化：SpinQuant（Liu et al., ICLR 2025）；SmoothQuant（Xiao et al., ICML 2023）
- 数据集与工具：HotpotQA（Yang et al., EMNLP 2018）；LoCoMo（Maharana et al., ACL 2024）；SkillsBench（[github.com/benchflow-ai/skillsbench](https://github.com/benchflow-ai/skillsbench)）；Qwen3-Embedding（Zhang et al., 2025）；SQLite（Gaffney et al., VLDB 2022）

<!-- 事实核对记录
1. TTFT 降低 40–60%、1.5×–5.4×、1.3×–2.5×、精度损失 ≤4%、full reuse 约 30% 质量下降且仅快 12%：来自 §7.2 与摘要；
2. 设备型号、SoC、内存、Hexagon 版本：§7.1 表 2；模型与量化：§7.1 "Models"；基线定义：§7.1 "Baselines"；配置 L_S=512、L_P=128、r=0.25：§7.1 "Key Configurations"；
3. 能耗数字与功率 6.34 W / 6.68 W：§7.2 表 3；图 13 子标题的 32–56% / 42–65% / 68–81%：§7.2 图 13 说明；
4. 敏感性分析数字（2.15–5.93 s、67.4–78.3%、94.1–99.7%、9–215 ms、1.08–3.80 s、44.9–67.9%、0.87–1.99 s）：§7.3；
5. 消融数字（>95%、+48%、+23%、+20%、10×、近 2×、3×、+60%、1.5×、1.21–2.33×）：§7.4 与图 17 说明；
6. KV 大小 56 KB/token、56 MB、200 ms：§3.2；表 1 内存层级参数：§2.2 表 1；
7. 公式 (1)–(9) 与算法 1–4 均按原文编号引用；玩具例子（4/2/50%、4→2 次、约 25%）：§4.2 图 8；
8. LCS 后缀自动机复杂度与 512 token 上限：附录 C；SQLite BLOB 秒级延迟：附录 D；局部性/成本模型：附录 E、F、G；
9. 选择性重算比普通 prefill 延迟低 2–3× 与 shard 级并行降低加载延迟 4× 分别来自 §4.1 图 7 说明与 §6.1 图 12 说明；
10. 不确定项：§4.3 的可移植性声明无实验支撑；局部性模型权重、图切换开销论文未说明，已在 §6 标注。
-->
