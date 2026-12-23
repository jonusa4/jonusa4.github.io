---
title: AI Infra 论文精读（00）：综述与分类——从 Depth-First 层融合到 LLM on NPU 的 21 篇论文
date: 2026-12-23 23:30:00
categories: [论文精读]
tags: [论文精读, ai-infra-papers, AI-Infra, Depth-First, 算子融合, 端侧, NPU, 系列]
math: true
mermaid: true
---

> 本篇是"AI Infra 论文精读"系列（21 篇精读 + 本篇综述）的索引与使用说明。检索时间：2026-12-23；来源：arXiv API（按提交日期倒序）。每篇精读都基于 arXiv 全文整理，可从 §2 分类表直接跳转。

## 1. 本系列怎么读

每篇精读都按同一份《AI Infra 技术论文精读指南》撰写，围绕「为什么 → 是什么 → 怎么做 → 为什么有效 → 如何验证 → 如何迁移」组织，章节固定为 §2–§17：

| 章节 | 回答的问题 | 读者最该盯住的产出 |
|---|---|---|
| §2 基本信息 & 一分钟总结 | 这篇论文解决什么问题、效果如何 | 信息表 + 阅读地图 |
| §3 背景与技术演进 | 为什么会在此时出现这篇论文 | 五条演进脉络 + 方案对照表 |
| §4 问题定义与瓶颈 | 根因是什么，现有方案为何不够 | 最小反例 / 定量例子 |
| §5 核心洞察与创新点 | 每个创新改变了传统方案的哪一步 | 新旧方案对照表 + 数据流图 |
| §6 数学建模与公式推导 | 公式每一项的工程含义 | 符号表 + **一组小规模数值完整手算** |
| §7 算法执行流程 | 算法每一步的状态与决策 | 伪代码 + **一个最小非平凡例子完整手推** |
| §8 深入工程实现 | 数据布局 / 循环 / 内存层次 / 搬运 / 复用 / 调度 / 并行 / 编译 / 正确性 | 九维分析表 |
| §9 性能模型与收益来源 | 收益的因果链 | $T_{\text{compute}}$ / $T_{\text{memory}}$ 理想模型及其成立条件 |
| §10 实验与证据 | 数据是否公平、口径是否一致 | 六列实验表 |
| §11 局限性与反例 | 什么时候不成立 | **至少一个可验证的反例** |
| §12 面向端侧 AI 编译器的工程迁移 | 能否搬到小算力 NPU / 行级 Tile / 跨算子调度 | 六列迁移表 + 融合/调度专项建模（标注为推演） |
| §13 最小可行实验与落地路线 | 怎么由简到难验证 | E0–E3 实验表 |
| §14 知识卡片 | 能否独立复述 | 可迁移设计原则 3–5 条 |
| §15 学习效果测试 | 是否真的理解 | **10 道题，只给题不给答案** |
| §16–§17 后续阅读与参考资料 | 接下来读什么 | 阅读顺序与理由 |

**标注约定**：每篇精读用四种标签区分信息来源——**【原文】**论文明确写出（附节 / 式 / 图表号）；**【推导】**本文明示的推导与解释；**【推演】**作者的工程推演；**【假设】**待验证假设。看到【推演】【假设】请当作讨论起点，而非结论。

**§15 测试题的用法**：题目按 3 概念选择 + 2 公式推导 + 2 算法手推 + 2 工程设计 + 1 反例分析出题，博客里不公布答案。建议先做题再回看 §6 / §7；需要讨论答案时，欢迎在对应文章下留言。

## 2. 先说清楚一件事："depth-first fusion"到底是什么

在 arXiv 上搜 `"depth-first fusion"` 这个精确短语，结果是 **0 条**。学术界不用这个词，标准叫法如下：

| 术语 | 出处 | 含义 |
|---|---|---|
| **Fused-layer CNN / Fused-layer dataflow** | Alwani, Chen, Ferdman, Milder, *Fused-Layer CNN Accelerators*, MICRO 2016（[DOI 10.1109/MICRO.2016.7783725](https://doi.org/10.1109/MICRO.2016.7783725)） | 把相邻多个层融合成一个执行单元，中间激活留在片上 buffer |
| **Depth-First (DF) scheduling / layer fusion** | 同上及其后续（ACCO 等） | 相对"逐层（layer-first / breadth-first）"而言，按输出像素（光栅顺序）**纵深**穿过所有融合层，而不是先算完整一层再算下一层 |
| **Line-Buffer Depth-First (LBDF)** | Mills et al. 2024（本系列 03） | DF 的一种具体实现：层间只保留若干**行缓冲**（line buffer），按行滚动前进 |
| **Branch Requirement Reduction (BRR)** | 同上 | 另一类融合：减少分支网络（ResNet 的 skip）对 buffer 的"同时驻留"要求 |

一句话概括其机制：**传统做法是第 $i$ 层算完整个特征图写回 DRAM，第 $i{+}1$ 层再读进来；DF 融合让第 $i{+}1$ 层在第 $i$ 层刚产出足够的几行时就开始计算，中间结果只在片上行缓冲里"过一遍手"，不再往返 DRAM。** 它省的是带宽和能耗，代价是：（1）融合组受片上 buffer 容量约束；（2）层间滑窗重叠会导致**重计算**（recomputation）；（3）融合组越大，调度越复杂。这个方向近十年的演进，基本都在"buffer 容量 ↔ 重计算 ↔ DRAM 访问"三角里找更好的点。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：如果你在自己的编译器里看到的 <code>depth_first_fusion</code> 是某个 pass 的名字（比如融合时对计算图做 DFS 遍历决定融合组），那它和 DF 层融合是两回事——前者是"怎么找融合组"，后者是"融合组内怎么调度执行"。两者可以叠加，但不能混为一谈。</div>

## 3. 检索方法与取舍

检索用了四组 arXiv 关键词：(a) `depth-first` ∩ `fusion` ∩ (`compiler` | `on-device`)；(b) `layer fusion` / `fused-layer` ∩ (`accelerator` | `edge` | `NPU`)；(c) (`on-device` | `edge` | `mobile`) ∩ `compiler` ∩ (`NPU` | `language model`)；(d) `depth-first` ∩ (`CNN` | `convolution`) ∩ (`scheduling` | `accelerator`)。去重后剔除 CV / NLP 里把 "fused layers" 当网络结构说的论文，剩下三类：直接讲 DF / fused-layer 融合的 11 篇（主线）；端侧编译器里"融合策略"得失的 3 篇；2026 年最大热点 LLM on NPU 的 5 篇，加 2 篇量化 / 实测研究。

**局限**：Semantic Scholar、DuckDuckGo、Bing 在检索当天均被限流，覆盖面只有 arXiv 摘要；Alwani 等 MICRO'16 原文未在线核验，相关描述来自后续论文的转述。

## 4. 分类总表

先看一张谱系图，了解 21 篇论文之间"谁继承谁、谁在对照谁"。实线箭头表示直接的技术继承或对比关系（依据各篇精读的 §3 / §16），虚线表示"思想迁移"。四条颜色带对应下面四个小节。

```mermaid
graph LR
  ALW["Alwani et al.<br/>Fused-Layer CNN<br/>MICRO 2016（奠基）"]
  subgraph DF ["Depth-First 融合（01–11）"]
    LT["01 LoopTree<br/>设计空间建模"]
    SOMA["02 SoMa<br/>DRAM 时序调度"]
    GE["03 Graph Explanation<br/>融合组拆分"]
    ACCO["04 ACCO<br/>ST-CNN DF 调度"]
    FAD["05 FADiff<br/>可微联合搜索"]
    PIM["06 PIMfused<br/>近存 PIM"]
    HVT["07 Hybrid ViT<br/>层间融合"]
    ISSCC["08 ISSCC'25<br/>融合调度器芯片"]
    TT["09 Tiny Transformer<br/>MHSA DFT"]
    FV["10 FlexViT<br/>K 单趟累加"]
    BI["11 CNN-BiLSTM<br/>算法内 DF"]
  end
  subgraph CMP ["端侧编译器与融合策略（12–14）"]
    PB["12 功耗突发<br/>融合的反面证据"]
    FUGC["13 Forge-UGC<br/>图编译器"]
    DVM["14 DVM<br/>字节码 VM"]
  end
  subgraph LLM ["LLM on NPU（15–19）"]
    KV["15 KV Cache 复用"]
    DP["16 DroidPrefill"]
    ORI["17 Orion / ANE"]
    QD["18 QUAD / LoRA"]
    EA["19 EngineAgent"]
  end
  subgraph MEAS ["量化与实测（20–21）"]
    INT8["20 INT8 可移植性"]
    WENC["21 权重编码与放置"]
  end
  ALW --> LT
  ALW --> GE
  LT --> SOMA
  LT --> PIM
  LT --> FAD
  GE -.-> FAD
  ALW --> ACCO
  ALW --> HVT
  HVT --> ISSCC
  LT -.-> TT
  SOMA -.-> PB
  DVM -.-> KV
  ORI -.-> QD
  ORI -.-> WENC
  INT8 -.-> WENC
  FUGC -.-> EA
  classDef root fill:#fff3e0,stroke:#e65100,color:#000
  classDef df fill:#e3f2fd,stroke:#1565c0,color:#000
  classDef cmp fill:#ffe0b2,stroke:#ef6c00,color:#000
  classDef llm fill:#e8f5e9,stroke:#2e7d32,color:#000
  classDef meas fill:#f3e5f5,stroke:#6a1b9a,color:#000
  class ALW root
  class LT,SOMA,GE,ACCO,FAD,PIM,HVT,ISSCC,TT,FV,BI df
  class PB,FUGC,DVM cmp
  class KV,DP,ORI,QD,EA llm
  class INT8,WENC meas
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>怎么看这张图</b>：左上角 Alwani 2016 是所有蓝色节点的共同祖先；蓝色带内部，LoopTree 把"设计空间"打开后，SoMa（时序）、FADiff（可微搜索）、PIMfused（新硬件）各沿一个方向延伸。虚线跨带箭头是本系列最值得关注的"思想迁移"：SoMa 的时序思想被 12 篇用作融合代价的反证，DVM 的运行时编译启发 15 篇的静态图复用，Orion 的 LoRA-as-input 直接对照 18 篇，20 与 21 篇互相印证"厂商 NPU 拥有量化与放置"。</div>

### 4.1 Depth-First 融合（11 篇）

| # | 论文 | 会议/年份 | 一句话 | 精读 |
|---|---|---|---|---|
| 01 | LoopTree: Exploring the Fused-layer Dataflow Accelerator Design Space | TCAS-AI 2024 | 把 tiling / 数据保留 / 重计算三维度放进统一设计空间并建模 | {% post_link ai-infra-papers-01-looptree-fused-layer-design-space "01 LoopTree" %} |
| 02 | SoMa: DRAM Communication Scheduling Space for DNN Accelerators | HPCA 2025 | 多层融合后，预取/写回**时序**成为新空间；已落地为商用加速器编译器 | {% post_link ai-infra-papers-02-soma-dram-communication-scheduling "02 SoMa" %} |
| 03 | Applying Graph Explanation to Operator Fusion | 2024 (DAC'23 WIP) | 用图解释定位"谁让 LBDF/BRR 融合组失效"，再递归拆分 | {% post_link ai-infra-papers-03-graph-explanation-operator-fusion "03 Graph Explanation" %} |
| 04 | ACCO: Automated Causal CNN Scheduling Optimizer | ICCD 2023 | 时空 CNN 的 DF 调度 + 硬件代价模型联合搜索 | {% post_link ai-infra-papers-04-acco-depth-first-scheduling-st-cnn "04 ACCO" %} |
| 05 | FADiff: Fusion-Aware Differentiable Optimization | ASPDAC 2027 | 可微代价模型同时搜索层内映射与层间融合 | {% post_link ai-infra-papers-05-fadiff-fusion-aware-differentiable-scheduling "05 FADiff" %} |
| 06 | PIMfused: Near-Bank DRAM-PIM with Fused-layer Dataflow | 2025 | 用 fused-layer 打破 near-bank PIM 的跨 bank 依赖 | {% post_link ai-infra-papers-06-pimfused-fused-layer-pim "06 PIMfused" %} |
| 07 | Enabling Efficient Hardware Acceleration of Hybrid ViT at the Edge | 2025 | 层内循环重排 + 跨 inverted bottleneck 的层融合，28nm | {% post_link ai-infra-papers-07-hybrid-vit-edge-accelerator-layer-fusion "07 Hybrid ViT 加速器" %} |
| 08 | 28nm CNN-Transformer accelerator w/ layer-fusion scheduler | ISSCC 2025 | 语义分割芯片里的 layer-fusion scheduler 与级联剪枝 | {% post_link ai-infra-papers-08-isscc25-cnn-transformer-layer-fusion-scheduler "08 ISSCC'25 芯片" %} |
| 09 | Optimizing the Deployment of Tiny Transformers on MCUs | 2024 | **MHSA 的 Depth-First Tiling**，内存峰值降 6.19× | {% post_link ai-infra-papers-09-tiny-transformers-mcu-depth-first-tiling "09 Tiny Transformer on MCU" %} |
| 10 | FlexViT: Flexible FPGA Accelerator for Edge ViT | 2026 | depth-first tiling 单趟累加，消除片外 partial sum | {% post_link ai-infra-papers-10-flexvit-depth-first-tiling-fpga "10 FlexViT" %} |
| 11 | FPGA Acceleration of CNN-BiLSTM for Sleep Staging | OJCAS 2026 | FFT 快速卷积 + depth-first execution 的可穿戴加速器 | {% post_link ai-infra-papers-11-fpga-cnn-bilstm-depth-first-execution "11 CNN-BiLSTM on FPGA" %} |

<div style="border-left:4px solid #e53935;background:#fff5f5;padding:8px 12px;margin:10px 0;"><b>辨析：09–11 篇里的 "depth-first" 不是同一种东西</b>。精读时发现，这三篇虽然都用了 depth-first 一词，但机制与经典 LBDF 不同：<b>09</b> 是注意力块<b>内部</b>跨算子（QK<sup>T</sup> → softmax → AV）的分块融合，K/V 整头常驻是其硬下限；<b>10</b> 的 depth-first tiling 实质是把归约维 K <b>单趟累加完</b>、不写回片外 partial sum，仍是逐层执行，与 LBDF 正交；<b>11</b> 是算法内沿分解下标 i 的深度优先 + epilogue 就地融合。真正继承 Alwani 脉络的跨层融合是 01–08。读论文时碰到 depth-first，先问一句"<b>沿哪个维度深、跨不跨层</b>"。</div>

### 4.2 端侧编译器与融合策略（3 篇）

| # | 论文 | 时间 | 一句话 | 精读 |
|---|---|---|---|---|
| 12 | Mitigating Compiler Fusion-Induced Power Bursts in Mobile NPU Inference | 2026-07 | **融合不是越多越好**：超级层引发峰值电流，低电量下触发 DVFS | {% post_link ai-infra-papers-12-mobile-npu-fusion-power-bursts "12 融合引发的功耗突发" %} |
| 13 | Forge-UGC: FX optimization and register-graph engine | 2026-04 | Intel NPU 上的四阶段图编译器，liveness + linear-scan 缓冲区分配 | {% post_link ai-infra-papers-13-forge-ugc-npu-graph-compiler "13 Forge-UGC" %} |
| 14 | DVM: A Bytecode Virtual Machine Approach for Dynamic Tensor Computation | 2026-03 | 字节码 VM 让运行时编译重新可行；静态图符号推导融合 + 动态图运行时融合 | {% post_link ai-infra-papers-14-dvm-bytecode-vm-dynamic-tensor "14 DVM" %} |

### 4.3 LLM on NPU（5 篇）

| # | 论文 | 时间 | 一句话 | 精读 |
|---|---|---|---|---|
| 15 | Dynamic Flow, Static Graph: KV Cache Reuse on Mobile NPUs | EuroSys 2027 | 把选择性 KV 重计算映射到静态 NPU 图，TTFT 降 40–60% | {% post_link ai-infra-papers-15-mobile-npu-kv-cache-reuse "15 动流静图" %} |
| 16 | Building Fully On-Device GUI Agents with Mobile NPUs (DroidPrefill) | 2026-11 | 以 prefill 为中心重构 GUI agent 推理，单步延迟降 85% | {% post_link ai-infra-papers-16-droidprefill-gui-agent-mobile-npu "16 DroidPrefill" %} |
| 17 | Orion: Characterizing and Programming Apple's Neural Engine | 2026-03 | 绕过 CoreML 直接编程 ANE；20 条约束；权重 patch 免重编译 | {% post_link ai-infra-papers-17-orion-apple-neural-engine "17 Orion" %} |
| 18 | QUAD: multi-LoRA one-for-all Generative Vision Models on edge | 2026-03 | LoRA 权重作为运行时输入，切换任务不重编译 | {% post_link ai-infra-papers-18-quad-multi-lora-edge-npu "18 QUAD" %} |
| 19 | EngineAgent: Agentizing On-Device LLM Inference Engines | 2026-11 | Agent 自动完成端侧引擎的模型适配，成功率 75% vs 33% | {% post_link ai-infra-papers-19-engineagent-on-device-llm-enablement "19 EngineAgent" %} |

### 4.4 量化与实测（2 篇）

| # | 论文 | 时间 | 一句话 | 精读 |
|---|---|---|---|---|
| 20 | Is INT8 Portable? Cross-Platform Study on Embedded/Automotive Accelerators | 2026-09 | "一次量化、处处部署"不成立；厂商 NPU 拥有量化 | {% post_link ai-infra-papers-20-is-int8-portable-cross-platform "20 INT8 可移植吗" %} |
| 21 | How Weight Encoding Affects LM Placement and Performance on the ANE | 2026-08 | 权重编码会改变 Core ML 的后端放置（CPU vs ANE） | {% post_link ai-infra-papers-21-weight-encoding-ane-placement "21 权重编码与 ANE 放置" %} |

## 5. 三条阅读路线

**路线 A：搞懂 depth-first 融合是什么、怎么用（约 3 小时）**
01 LoopTree（§6 手算建立"三角权衡"直觉）→ 03 Graph Explanation（§7 手推融合组怎么拆）→ 12 功耗突发（融合的代价）→ 02 SoMa（融合之后的下一层优化）。

**路线 B：做端侧 NPU 图编译器 / tiling 的工程师**
13 Forge-UGC（§7 手推 liveness + linear-scan）→ 14 DVM（动态 shape 与运行时编译）→ 15 动流静图（§7 DP 手推）→ 05 FADiff（融合决策的自动搜索）→ 07 / 09 / 10（Transformer 算子上的 depth-first tiling）→ 每篇的 §12 / §13 直接对应工作场景。

**路线 C：关注 LLM 落到手机 NPU 的系统性约束**
17 Orion（闭源 NPU 的硬约束清单）→ 15 → 16 → 18（免重编译的三种思路：patch 权重、静态图重计算、LoRA-as-input）→ 19 → 20 / 21（量化与后端放置的实测坑）。

## 6. 横向观察：四条趋势

1. **DF 融合从"手工规则"走向"可搜索、可微分的空间"。** LoopTree 把设计空间形式化并建模，SoMa 把 DRAM 通信时序纳入空间，FADiff 用可微代价模型 + CP-SAT 预枚举做联合搜索。对编译器作者的含义：融合组的划分可以不再写死 pattern，而是作为 tiling 搜索的一个维度。
2. **DF 融合的对象从 CNN 滑窗扩展到注意力与 PIM，但"depth-first"一词开始分化。** 06 用 fused-layer 打破 PIM 的跨 bank 依赖，是经典跨层思路的直接延伸；09 / 10 / 11 则把 depth-first 用在注意力块内分块、归约维单趟累加、算法内下标遍走上——它们解决的核心矛盾（片上容量 ↔ 中间结果驻留）与 LBDF 同源，但并不跨层。端侧 LLM 的 attention / FFN 能否做真正的跨层 depth-first 融合，仍是开放问题。
3. **融合的副作用开始被量化。** 12 用实测说明超级层会引发峰值电流并压缩 DVFS 余量；13 用 liveness 分析压低融合后的 buffer 峰值。融合 pass 的代价模型里，除了"省多少 DRAM 访问"，还应加入"峰值功耗/电流"和"buffer 峰值"两个维度。
4. **2026 年端侧编译器的重心已转向 LLM on NPU。** 反复出现的四个主题：静态图 vs 动态性（15、16、19）、KV cache 管理（15）、prefill 调度（16）、免重编译（17 的权重 patch、18 的 LoRA-as-input）。这些约束在闭源 NPU 上更尖锐——20 的实测表明厂商编译器甚至"拥有"量化参数。

## 7. 术语速查

| 术语 | 解释 |
|---|---|
| Layer-first / breadth-first | 逐层执行：算完整层再算下一层，中间激活落 DRAM |
| Depth-first / fused-layer | 融合层组内按输出像素纵深执行，中间激活留片上 |
| Line buffer | DF 融合中为下一层保留的若干行输入，容量随卷积核尺寸与层数增长 |
| Raster order | 光栅顺序：按行、按列逐像素推进 |
| Recomputation | 因滑窗重叠，上一层像素被多次重算；用算力换 buffer |
| LBDF / BRR | 见 §2 表 |
| $T_{\text{compute}}=F/P_{\text{effective}}$，$T_{\text{memory}}=Q/BW_{\text{effective}}$ | 各篇 §9 使用的理想模型：串行近似相加，理想重叠近似取最大值，不可当实测延迟 |
| 【原文】/【推导】/【推演】/【假设】 | 本系列的信息来源标注，见 §1 |
| DVFS | 动态电压频率调节；12 篇中由峰值电流引发的电压跌落触发 |
| ANE / MIL | Apple Neural Engine 及其 IR（MIL）；17、21 篇 |
| LoRA-as-input | 把 LoRA 权重当运行时张量而非编译期常量；18 篇 |

## 8. 参考资料

- 检索入口：[arXiv API](https://export.arxiv.org/api/query) · [arXiv cs.AR](https://arxiv.org/list/cs.AR/recent) · [arXiv cs.LG](https://arxiv.org/list/cs.LG/recent)
- 奠基工作：Alwani, Chen, Ferdman, Milder, *Fused-Layer CNN Accelerators*, MICRO 2016（[DOI 10.1109/MICRO.2016.7783725](https://doi.org/10.1109/MICRO.2016.7783725)）
- 本系列各篇精读见 §4 分类表；姊妹系列：{% post_link ops-transformer-00-overview-jd-skill-map "ops-transformer 算子精读（00）：岗位视角的技能地图" %}

<!-- 事实核对记录
1. arXiv API 精确短语 "depth-first fusion" 查询结果 totalResults=0（2026-12-23 03:46 UTC）。
2. LBDF / BRR 术语来自 arXiv 2501.00636 摘要原文。
3. 21 篇论文的标题、会议、摘要数字均来自 2026-12-23 抓取的 arXiv API 返回（摘要字段）；各篇的全文核对见对应精读文末的核对记录。
4. Alwani 等 MICRO'16 原文未在线核验，描述来自后续论文转述与背景知识；其 DOI 已通过 Crossref API（query.title=Fused-Layer CNN Accelerators）核实。
-->
