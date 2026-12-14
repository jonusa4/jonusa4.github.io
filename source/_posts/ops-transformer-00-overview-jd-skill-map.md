---
title: ops-transformer 算子精读（00）：从岗位 JD 到算子技能地图——系列总览
date: 2026-12-14 16:00:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, 算子开发, 岗位准备, 系列]
math: false
mermaid: true
---

> 这是《ops-transformer 算子精读》系列的入口。整个系列基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`）的源码，每篇精读一个或一组典型算子。本篇回答两个问题：**NPU 算子开发岗到底要求什么**，以及**这些要求分别对应仓库里的哪些算子、系列里的哪篇文章**。

## 0. 这个系列想解决什么问题

翻开任意一份"昇腾算子开发 / AI Kernel 工程师 / NPU 软件开发"的岗位描述，高频出现的词高度重合：Ascend C、Tiling、Cube / Vector、FlashAttention、KV Cache、MoE、量化、HCCL、msprof、精度对齐。面试时被问得最多的也是这几类问题："FlashAttention 的 online softmax 怎么实现的""MoE 的 token 怎么路由到专家""decode 阶段 attention 的瓶颈在哪""tiling 怎么切才能打满 Cube"。

这些问题的答案，几乎都能在 ops-transformer 仓库里找到**工业级的生产实现**。本系列的做法是：每篇文章精读一个算子的真实源码，用**一组具体的 shape** 从 Tiling 算到 Kernel 数据流，把"岗位要求里的关键词"落成"能讲清楚的实现细节"。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>怎么读这个系列</b>：时间紧就先读 01 → 02 → 03 建立 Vector / Cube / 两者协同三条主线，再按目标岗位选 04–07（推理 / MoE 方向）或 08–10（MoE / 通信方向）；第 11 篇是调试调优方法论，做实验前必读。
</div>

## 1. 岗位 JD 技能矩阵：要求 → 算子 → 文章

下面这张表把主流 NPU / 昇腾算子开发岗位描述里的常见要求归纳为 12 项，每项标注它在 ops-transformer 里最对应的算子，以及本系列里讲透它的文章。表里的"岗位原话"是对公开 JD 的归纳，不是某一家公司的原文。

<div style="overflow-x:auto;margin:10px 0;">
<table style="border-collapse:collapse;width:100%;font-size:0.95em;">
<thead>
<tr style="background:#e3f2fd;">
<th style="border:1px solid #90caf9;padding:6px 10px;text-align:left;">岗位要求（归纳）</th>
<th style="border:1px solid #90caf9;padding:6px 10px;text-align:left;">真正要掌握的技术点</th>
<th style="border:1px solid #90caf9;padding:6px 10px;text-align:left;">仓库中的对应算子</th>
<th style="border:1px solid #90caf9;padding:6px 10px;text-align:left;">系列文章</th>
</tr>
</thead>
<tbody>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">熟悉 Ascend C 编程模型、Tiling 机制、Host/Device 分工</td><td style="border:1px solid #bbdefb;padding:6px 10px;">TilingData / TilingKey 契约、多核切分、UB 分块、DataCopy / DataCopyPad</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><code>rotary_position_embedding</code></td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-01-rotary-position-embedding/">01 RoPE</a></td></tr>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">熟悉 MatMul / GEMM 在 NPU 上的分块优化（L1 / L0、baseM/N/K）</td><td style="border:1px solid #bbdefb;padding:6px 10px;">Cube 的多级缓冲、多核如何分 M/N、尾块处理、Cube 与 Vector 的衔接</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><code>ffn</code>、<code>grouped_matmul</code></td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-02-ffn/">02 FFN</a>、<a href="https://jonusa4.github.io/2026/12/14/ops-transformer-05-grouped-matmul/">05 GroupedMatMul</a></td></tr>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">熟悉 Transformer 结构，理解注意力机制与 GQA / MQA</td><td style="border:1px solid #bbdefb;padding:6px 10px;">QK^T → softmax → PV 的分块、N1/N2 的关系、layout（BNSD/BSND/SBND/TND）</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><code>flash_attention_score</code></td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-03-flash-attention-score/">03 FlashAttention</a></td></tr>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">理解 FlashAttention 的 online softmax 与显存优化</td><td style="border:1px solid #bbdefb;padding:6px 10px;">running max / running sum 的递推、为什么省掉 S×S 的中间矩阵</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><code>flash_attention_score</code>、<code>ring_attention_update</code></td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-03-flash-attention-score/">03 FlashAttention</a></td></tr>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">熟悉大模型推理：KV Cache、PagedAttention、prefill / decode</td><td style="border:1px solid #bbdefb;padding:6px 10px;">分页 KV 存储、blockTable 索引、decode 时 S_q=1 的 tiling 特点</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><code>fused_infer_attention_score</code>、<code>gather_pa_kv_cache</code></td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-06-fused-infer-attention-kv-cache/">06 推理注意力</a></td></tr>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">了解 MLA、稀疏注意力等前沿注意力变体（DeepSeek 等）</td><td style="border:1px solid #bbdefb;padding:6px 10px;">KV 低秩压缩、nope / rope 分离、indexer 选 top-k 后只算被选中的 KV</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><code>mla_preprocess</code>、<code>sparse_flash_attention</code>、<code>lightning_indexer</code></td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-07-mla-sparse-attention/">07 MLA 与稀疏注意力</a></td></tr>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">熟悉 MoE 架构：门控、路由、专家并行（EP）</td><td style="border:1px solid #bbdefb;padding:6px 10px;">sigmoid / softmax 门控、renorm、分组 TopK、token 按专家重排</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><code>moe_gating_top_k_softmax_v2</code>、<code>moe_init_routing_v2</code></td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-04-moe-gating-routing/">04 MoE 门控与路由</a></td></tr>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">掌握分组矩阵乘（Grouped GEMM）及负载均衡</td><td style="border:1px solid #bbdefb;padding:6px 10px;">各组 M 不等时的多核分配、group_list / offset 语义、尾块</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><code>grouped_matmul</code></td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-05-grouped-matmul/">05 GroupedMatMul</a></td></tr>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">理解 MoE 中 token 的 permute / unpermute 与结果合并</td><td style="border:1px solid #bbdefb;padding:6px 10px;">argsort 排序、按索引散射 / 聚集在 NPU 上的实现、加权求和</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><code>moe_token_permute</code>、<code>moe_token_unpermute</code>、<code>moe_finalize_routing_v2</code></td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-08-moe-permute-unpermute-finalize/">08 MoE 重排与合并</a></td></tr>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">熟悉量化：INT8 / FP8、per-token / per-channel、量化与计算的融合</td><td style="border:1px solid #bbdefb;padding:6px 10px;">scale 的广播、dequant 时机、SwiGLU 与 quant 的融合</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><code>grouped_matmul_swiglu_quant</code>、<code>moe_init_routing_quant_v2</code></td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-09-moe-quant-swiglu/">09 MoE 量化与 SwiGLU</a></td></tr>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">熟悉集合通信（HCCL：AllReduce / AllGather / AllToAll）与通信-计算融合</td><td style="border:1px solid #bbdefb;padding:6px 10px;">通信与 MatMul 的重叠、TP / EP 场景下的数据流</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><code>matmul_all_reduce</code>、<code>all_gather_matmul</code>、<code>moe_distribute_dispatch</code></td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-10-matmul-all-reduce-comm-fusion/">10 通信-计算融合</a></td></tr>
<tr><td style="border:1px solid #bbdefb;padding:6px 10px;">掌握算子调试调优：msprof、DumpTensor、精度比对、CANN Simulator</td><td style="border:1px solid #bbdefb;padding:6px 10px;">定位性能瓶颈（搬运 / 计算 / 同步）、精度误差分析方法</td><td style="border:1px solid #bbdefb;padding:6px 10px;">仓库文档 <code>docs/zh/debug/</code> 及各算子 UT</td><td style="border:1px solid #bbdefb;padding:6px 10px;"><a href="https://jonusa4.github.io/2026/12/14/ops-transformer-11-debug-prof-methodology/">11 调试调优方法论</a></td></tr>
</tbody>
</table>
</div>

把这 12 项按出现频率和考察深度排一下，可以分成三层：

<div style="display:flex;gap:8px;flex-wrap:wrap;margin:10px 0;">
  <div style="flex:1;min-width:200px;background:#ffebee;border-radius:6px;padding:10px 12px;">
    <b style="color:#c62828;">第一层：必须能讲清原理</b><br>
    FlashAttention / online softmax、KV Cache 与 prefill-decode、MoE 路由、MatMul 分块
  </div>
  <div style="flex:1;min-width:200px;background:#fff8e1;border-radius:6px;padding:10px 12px;">
    <b style="color:#ef6c00;">第二层：必须能读懂实现</b><br>
    TilingData / TilingKey 契约、Cube-Vector 数据流、UB 容量规划、Grouped GEMM
  </div>
  <div style="flex:1;min-width:200px;background:#e8f5e9;border-radius:6px;padding:10px 12px;">
    <b style="color:#2e7d32;">第三层：加分项</b><br>
    MLA / 稀疏注意力、量化融合、通信-计算重叠、系统性调优方法
  </div>
</div>

## 2. 算子在模型里的位置：一张图看懂整个仓库

ops-transformer 的 101 个算子并不是孤立的，它们分别对应 Transformer 块和 MoE 层里的某一段计算。下图把本系列涉及的算子放回模型结构中——读每一篇时，先在这里找到它的位置。

```mermaid
flowchart TD
    subgraph TOKEN["输入 token 序列"]
        X["x: [tokens, hidden]"]
    end

    subgraph ATTN["Transformer 注意力块"]
        QKV["QKV 投影: MatMul"]
        ROPE["旋转位置编码<br/>rotary_position_embedding"]
        FA["注意力计算<br/>flash_attention_score / fused_infer_attention_score"]
        MLA["MLA 预处理与稀疏注意力<br/>mla_preprocess / sparse_flash_attention"]
        O["输出投影: MatMul"]
    end

    subgraph MOE["MoE 层"]
        GATE["门控网络<br/>moe_gating_top_k_softmax_v2"]
        ROUTE["路由<br/>moe_init_routing_v2"]
        PERM["token 重排<br/>moe_token_permute"]
        GMM["专家计算<br/>grouped_matmul"]
        QUANT["量化 + SwiGLU<br/>grouped_matmul_swiglu_quant"]
        UNPERM["结果合并<br/>moe_token_unpermute / moe_finalize_routing_v2"]
    end

    subgraph DENSE["稠密 FFN 层"]
        FFN["ffn"]
    end

    subgraph COMM["多卡通信融合"]
        AR["matmul_all_reduce<br/>all_gather_matmul"]
        EP["moe_distribute_dispatch / combine"]
    end

    X --> QKV --> ROPE --> FA --> O
    FA -.-> MLA
    O --> GATE --> ROUTE --> PERM --> GMM --> UNPERM
    GMM -.-> QUANT
    O -.-> FFN
    O -.-> AR
    ROUTE -.-> EP
```

三条阅读主线：

| 主线 | 文章 | 贯穿的技术概念 |
|---|---|---|
| **注意力主线** | 01 → 03 → 06 → 07 | Vector 基础 → Cube/Vector 协同 → KV Cache 与 decode → MLA / 稀疏 |
| **MoE 主线** | 04 → 05 → 08 → 09 | 门控路由 → 分组矩阵乘 → 重排合并 → 量化融合 |
| **工程能力主线** | 02 → 10 → 11 | 单个 MatMul 的 tiling → 通信-计算重叠 → 调试调优方法论 |

## 3. 贯穿系列的具体例子：一组 shape 走到底

每一篇都会定义自己的一组具体 shape，并把 Tiling、数据流、UB 占用用这组数字算一遍。为了让前后文章能对照，系列里的例子尽量取自同一个"小模型"配置：

<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin:8px 0;">
  <span style="background:#e3f2fd;padding:4px 10px;border-radius:4px;">序列长度 S = 1024</span>
  <span style="background:#e8f5e9;padding:4px 10px;border-radius:4px;">注意力头数 N2 = 32</span>
  <span style="background:#e8f5e9;padding:4px 10px;border-radius:4px;">KV 头数 N1 = 8（GQA）</span>
  <span style="background:#fff3e0;padding:4px 10px;border-radius:4px;">head_dim D = 128</span>
  <span style="background:#fff3e0;padding:4px 10px;border-radius:4px;">hidden = 4096</span>
  <span style="background:#fce4ec;padding:4px 10px;border-radius:4px;">专家数 = 8，topk = 2</span>
</div>

各篇文章在这组配置上的具体取值和要算出来的量：

| 文章 | 例子 shape | 文中会算出的数字 |
|---|---|---|
| 01 RoPE | B=1, N=32, S=1024, D=128 | 32 个核各分 32 行 S；UB 分 8 块，每块能放多少行 |
| 02 FFN | tokens=1024, hidden=1024, intermediate=4096 | 两个 MatMul 的 M/N/K，多核如何分，L1 / L0 占用 |
| 03 FlashAttention | B=1, N2=32, S=1024, D=128, N1=8 | QK^T 与 PV 的 M/N/K，每核外层循环次数，softmax 中间量 |
| 04 MoE 路由 | tokens=1024, 专家=8, topk=2 | expanded_x = [2048, 4096]，每专家平均 256 token |
| 05 GroupedMatMul | 8 组，M 从 96 到 160 不等，K=4096, N=11008 | 每组切块数、尾块、多核分配 |
| 06 推理注意力 | decode: S_q=1, S_kv=1024, block=128 | 8 个 KV block，每步读取的 KV 字节数 |
| 07 MLA | kv_lora_rank=512, qk_rope_head_dim=64 | 压缩后 KV Cache 相对 MHA 的节省比例 |
| 08 重排合并 | 同 04 | 每 token 被 2 个专家处理，合并时的加权求和 |
| 09 MoE 量化 | 同 05 + INT8 | scale 的 shape、dequant 的位置 |
| 10 通信融合 | EP=8 卡, tokens=1024 | 通信数据量与 MatMul 计算量的重叠关系 |
| 11 调试调优 | 以上任一 | 用 msprof 看到的搬运 / 计算 / 同步耗时占比 |

## 4. 每篇文章的固定结构

为了让 12 篇文章可以对照着读，每篇都按同一个骨架展开——这个骨架融合了 Ascend C 算子"详细设计文档"的章节结构（概述 → 架构视图 → 实现方案 → 性能 → 风险）和博客的可读性：

```mermaid
flowchart LR
    S0["0. 岗位视角<br/>为什么讲这个算子"] --> S1["1. 算子是什么<br/>数学 + 具体 shape 例子"]
    S1 --> S2["2. 工程结构<br/>目录 / 调用链路 / TilingData 契约"]
    S2 --> S3["3. Host 侧 Tiling<br/>用 shape 算出核数与分块"]
    S3 --> S4["4. Device 侧 Kernel<br/>用 shape 走一遍数据流"]
    S4 --> S5["5. 性能设计<br/>并行 / 流水 / Cube-Vector"]
    S5 --> S6["6. 调用与测试"] --> S7["7. 面试怎么讲"] --> S8["8. 参考"]
```

其中 §3 和 §4 是每篇的核心：Host 侧会用例子 shape 把"启动多少核、每核处理多少数据、UB 分几块、每块多大"算成具体数字；Device 侧会顺着这些数字走一遍单个核的执行，包括搬了多少字节、循环几次、UB 占了多少 KB。

## 5. 系列索引

| # | 文章 | 一句话 | 对应岗位关键词 |
|---|---|---|---|
| 00 | 本文 | 岗位 JD → 算子技能地图 | — |
| 01 | [RotaryPositionEmbedding：从 RoPE 看 Ascend C 算子的工程结构](https://jonusa4.github.io/2026/12/14/ops-transformer-01-rotary-position-embedding/) | 系列的入门篇：Vector 算子、Tiling 契约、双缓冲 | Ascend C、Tiling、DataCopyPad |
| 02 | [FFN：从 Vector 走向 Cube 的第一个 MatMul 算子](https://jonusa4.github.io/2026/12/14/ops-transformer-02-ffn/) | MatMul 的分块与多级缓冲 | MatMul、Cube、L1/L0 |
| 03 | [FlashAttention：online softmax 与 Cube/Vector 协同](https://jonusa4.github.io/2026/12/14/ops-transformer-03-flash-attention-score/) | 面试出现频率最高的一篇 | FlashAttention、GQA、online softmax |
| 04 | [MoE 门控与路由：TopK、renorm 与 token 重排](https://jonusa4.github.io/2026/12/14/ops-transformer-04-moe-gating-routing/) | token 如何被分配到专家 | MoE、TopK、路由 |
| 05 | [GroupedMatMul：MoE 专家计算的分组矩阵乘](https://jonusa4.github.io/2026/12/14/ops-transformer-05-grouped-matmul/) | 各组 M 不等时的负载均衡 | Grouped GEMM、EP |
| 06 | [推理注意力与 KV Cache：prefill / decode 与分页存储](https://jonusa4.github.io/2026/12/14/ops-transformer-06-fused-infer-attention-kv-cache/) | decode 为什么是访存瓶颈 | KV Cache、PagedAttention |
| 07 | [MLA 与稀疏注意力：DeepSeek 的 KV 压缩与 top-k 选择](https://jonusa4.github.io/2026/12/14/ops-transformer-07-mla-sparse-attention/) | 前沿注意力变体的工程实现 | MLA、Sparse Attention |
| 08 | [MoE 重排与合并：permute、unpermute 与 finalize](https://jonusa4.github.io/2026/12/14/ops-transformer-08-moe-permute-unpermute-finalize/) | 排序 / 散射 / 聚集的 NPU 实现 | MoE、EP |
| 09 | [MoE 量化与 SwiGLU：INT8 下的分组矩阵乘融合](https://jonusa4.github.io/2026/12/14/ops-transformer-09-moe-quant-swiglu/) | 量化与计算的融合 | 量化、INT8、SwiGLU |
| 10 | [通信-计算融合：matmul_all_reduce 的重叠设计](https://jonusa4.github.io/2026/12/14/ops-transformer-10-matmul-all-reduce-comm-fusion/) | HCCL 与 Cube 如何并行 | HCCL、AllReduce、TP |
| 11 | [调试调优方法论：msprof、DumpTensor 与精度对齐](https://jonusa4.github.io/2026/12/14/ops-transformer-11-debug-prof-methodology/) | 做实验前必读 | msprof、精度比对、Simulator |

## 6. 动手环境

系列里所有代码片段都来自仓库分支 `9.0.0`，配套 CANN 9.0.0。想跑 UT 或示例可以按仓库的 [QUICKSTART](https://gitcode.com/cann/ops-transformer/blob/9.0.0/QUICKSTART.md) 操作；没有 NPU 时可以用 [CANN Simulator](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/debug/cann_sim.md) 在 CPU 上做功能验证，性能数据则需要真实设备。

<div style="border-left:4px solid #f57c00;background:#fff8e1;padding:8px 12px;margin:10px 0;">
<b>说明</b>：本系列是对开源实现的阅读笔记，所有 Tiling 数字都是按源码算法用例子 shape 推算的"设计值"，不是实测性能数据；实测请在目标设备上用 msprof 验证（见第 11 篇）。
</div>

## 7. 参考资料

- 仓库：[gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) · [算子列表](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/op_list.md) · [算子开发指南](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/develop/aicore_develop_guide.md) · [调试调优](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/debug/op_debug_prof.md)
- Ascend C 文档：[《Ascend C 算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)

<!-- 事实核对记录
1. 算子目录存在性：ffn/ffn、attention/flash_attention_score、attention/fused_infer_attention_score、attention/mla_preprocess、attention/sparse_flash_attention、attention/lightning_indexer、moe/moe_gating_top_k_softmax_v2、moe/moe_init_routing_v2、moe/moe_token_permute、moe/moe_token_unpermute、moe/moe_finalize_routing_v2、gmm/grouped_matmul、gmm/grouped_matmul_swiglu_quant、mc2/matmul_all_reduce、mc2/all_gather_matmul、mc2/moe_distribute_dispatch、posembedding/rotary_position_embedding —— 均在 docs/zh/op_list.md 中登记（101 个算子）。
2. 算子总数 101 及分类计数（attention 28 / moe 26 / mc2 22 / posembedding 9 / gmm 6 / ffn 5）—— 由 docs/zh/op_list.md 统计。
3. 调试文档路径 docs/zh/debug/op_debug_prof.md、docs/zh/debug/cann_sim.md —— 仓库中存在。
4. 岗位要求归纳为本文作者对公开 JD 的综合，不对应任一具体公司原文；表中"对应算子"列只表示该算子覆盖该技能点，不表示仓库中仅此一个算子。
5. 各篇 shape 例子以各篇正文为准（如第 02 篇 FFN 用 tokens=1024/hidden=1024/intermediate=4096）。
-->
