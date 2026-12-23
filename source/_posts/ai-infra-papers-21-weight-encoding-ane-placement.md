---
title: AI Infra 论文精读（21）：权重编码方式会改变模型落在哪个设备——Apple Neural Engine 上的放置与性能
date: 2026-12-23 19:00:00
categories: [论文精读, 量化与实测]
tags: [论文精读, ai-infra-papers, AI-Infra, 实测, NPU, ANE, 量化, 推理]
math: true
mermaid: true
---

> 论文：How Weight Encoding Affects Language Model Placement and Performance on the Apple Neural Engine（Shahir M A，独立研究者；arXiv 2026-08 v1 / 2026-09 v2，cs.LG）· [arXiv:2608.22110](https://arxiv.org/abs/2608.22110) · 代码：论文提到复现产物目录 `results/2026-09-10_paper_v2_release/` 与 `paper/v2/README.md`，但正文未给出仓库 URL · 本文约 1.25 万字，阅读约 32 分钟。覆盖范围：arXiv 全文 v2（正文 §1–§10、附录 A 与参考文献；未读取复现产物）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | How Weight Encoding Affects Language Model Placement and Performance on the Apple Neural Engine |
| 作者与机构 | Shahir M A，Independent researcher（shahir@thesmartlanguage.com）【原文，作者栏】 |
| 发表时间、会议或期刊 | arXiv:2608.22110，v1 为 2026-08，v2 为 2026-09-23（cs.LG，文档日期 2026-09-24），CC BY 4.0；无会议信息 |
| 原文与官方代码链接 | [arXiv:2608.22110](https://arxiv.org/abs/2608.22110)；复现产物在论文中只有目录名，没有可点击的仓库链接（§9） |
| 研究领域 | 端侧 LLM 部署；权重压缩与加速器放置（placement）的交互；硬件计数器测量方法 |
| 研究对象及硬件平台 | 两个卷积占主导的小型语言模型家族（q25、q50，基于 Transformers 中的 LFM2 实现），三种权重编码（稠密 fp16、对称 int8、二比特查找表三值）；Apple M1（主实验）与 M3（8 GB MacBook Air，能量测量） |
| 阅读难度与前置知识 | 中等。需要了解 Core ML 的计算单元设置、编译器 compute plan、权重量化与调色板化（palettization）、硬件计数器的基本概念 |
| 复现条件 | 重建表格与图不需要模型权重或 ANE 硬件；重跑推理需要单独保留的检查点与记录的 Apple 软件栈（macOS 26.1、coremltools 9.0、PyTorch 2.10.0、Transformers 4.57.6）（§9） |

**一句话总结**：在 Apple 公开的 Core ML 部署路径上，把同一个架构的语言模型从稠密 fp16 改为 int8 或二比特三值编码，会让编译器把模型从 CPU 放到神经引擎（ANE）上执行，于是"压缩后更快"主要来自换了后端而不是同一后端上少搬了数据；论文用编译器设备计划、内存控制器计数器和计算单元排除对照三条证据把这个判断坐实，并在 v2 中撤回了 v1 的两处错误解释。

**原来有什么问题？** 权重压缩通常只用模型大小和推理延迟来评价，但延迟变化可能混合了两种效应：同一加速器上数据搬运减少，或者执行后端本身改变。在 Core ML 上，允许使用 ANE 的请求同时允许 CPU 回退，所以"转换成功、预测正确"并不能证明模型在 ANE 上运行（§1）。**作者发现了什么？** 在 M1 上，较小的 fp16 导出（q25-fp16）没有任何 ANE 首选算子、没有 ANE 流量、允许与禁止 ANE 的延迟几乎相同，即它在 CPU 上运行；而它的 int8 与三值版本有 324/335 个 ANE 首选算子、产生可观的 ANE 流量，允许 ANE 时更快，禁止 ANE 时流量归零。较大的 fp16 导出（q50-fp16）也使用 ANE，说明"稠密编码"本身不是决定因素。**提出了什么？** 一套测量方法：编译器 device plan、同步的内存控制器字节计数、计算单元排除对照与空闲门控，再加上显式的混合宽度权重清单和匹配的中间精度对照。**效果如何？** q25-int8 相对 q25-fp16 把预热前向延迟从 1.454 ms 降到 0.770 ms（约 1.9×）；M3 上的能量测量支持同样的方向。**有哪些限制？** 只有一个 M1 会话、五个独立训练的检查点、固定的单 token 输入、没有 KV cache；计数器是系统级的；M3 每格只跑一次。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：这篇文章的核心不是"压缩让模型更快"，而是<b>压缩改变了模型在哪个硬件上运行</b>。任何只报告加速比的压缩比较，都必须同时测量后端选择、延迟和流量。</div>

**全文阅读地图**：问题（§1，延迟变化混淆两种效应）→ 相关工作与范围（§2）→ 方法（§3，导出与设备计划、计算单元控制、计数器、匹配精度对照）→ 放置结果（§4，M1 与 M3）→ 流量与混合宽度核算（§5）→ 精度资格对照（§6）→ 设计流程（§7）→ 对 v1 的修正（§8）→ 局限（§9）→ 结论（§10）→ 早期计时（附录 A）。

## 3. 背景知识与技术演进

### 3.1 技术演进的五个问题

**1. 最原始的方案是什么？为什么当时采用它？** 【原文，§1】评估权重压缩最直接的办法是比较模型文件大小和推理延迟。这在小规模、单一后端的场景下足够用，因为延迟变化基本就是数据搬运变化。

**2. 传统方案的计算流程、数据流和复杂度是什么？** 【原文，§3.2、§3.3】传统流程是：训练模型 → 以 fp16 计算精度导出为 Core ML 格式（可能对线性层权重做 int8 编码或调色板化）→ 编译得到 compute plan → 以 CPU_AND_NE 运行。数据流上，模型权重从内存流入计算单元，激活在算子之间传递；复杂度取决于编译器如何切分图、如何选择每个算子的设备。问题在于，这条流程默认"允许 ANE"等于"使用 ANE"，而 Core ML 的 CPU_AND_NE 设置同时允许 CPU 回退。

**3. 当规模扩大或硬件变化时出现什么瓶颈？** 【原文，§1】一旦后端可以随模型变化，"压缩后更快"就有了两种解释，单靠延迟无法区分。编译器的设备计划描述的是意图而不是执行；系统级硬件计数器记录的是活动而不能识别是哪个模型造成的。要建立两者的关系，需要编译器信息加上带排除对照与空闲控制的运行时测量。

**4. 之前的改进方案解决了什么，又遗留了什么问题？** 【原文，§2】Bryngelson 的专著研究了 ANE 架构、编译器行为、压缩与语言模型执行，并记录了 ANE 的 fp16 激活约束（论文引用其表 17.1）与一条在流式传输前把 int8 展开为稠密 fp16 的 M1 路径（第 7 章）；ANEForge、Orion 与混合专家研究探索了直接在 Apple 神经硬件上编程与执行；Apple 自己的部署文章讨论了面向 ANE 的布局与算子选择，Core ML 优化指南推荐使用调色板化；ANEMLL 提供了转换与部署流水线；社区参考资料讨论了如何判断模型是否使用 ANE。nn-Meter 用设计的微基准检测运行时 kernel，Talaria 提供交互式的成本评估。遗留问题是：没有人在公开的 Core ML 路径上，把"权重编码"当作实验变量，并用受控遥测把放置差异归因。

**5. 本文处于技术演进的哪个位置？** 【原文，§2】它刻意收窄范围，只研究公开的 Core ML 部署路径，把编码作为实验变量，用设备计划与受控遥测对照；它的遥测贡献是对特定字节通道的受控使用，包括通道组与单位的校验和负对照。

### 3.2 关键前置概念

**ANE 与 Core ML 的计算单元设置。** 【原文，§3.3】定义：Apple Neural Engine 是 Apple 芯片上的神经加速器；Core ML 允许在加载模型时指定计算单元，本文使用三种：CPU_ONLY（只用 CPU）、CPU_AND_NE（允许 ANE，也允许 CPU 回退）、CPU_AND_GPU（允许 GPU，排除 ANE）。直观理解：这是三个"允许集合"，编译器与运行时在允许集合里为每个算子选设备。最小例子：同一个编译后的 q25-int8 模型在三种设置下延迟分别为 1.419、0.770、8.631 ms（表 3）。与本文的关系：计算单元设置既是实验变量，也是排除对照。

**Compute plan、ANE 资格与 ANE 首选。** 【原文，§3.2】定义：编译后记录的完整计算计划；若某算子的支持设备集合包含 ANE，则它是 ANE 资格的（eligible）；若编译器为它选择了 ANE，则它是 ANE 首选的（preferred）。首选算子计数只包括已分配的算子，排除未分配的常量重建节点。直观理解："资格"是"可以"，"首选"是"编译器打算"；两者都不等于"运行时确实在 ANE 上执行"。最小例子：q25-fp16 为 0/331，q25-int8 为 324/335（表 3）。与本文的关系：设备计划是三条证据中的第一条。

**调色板化与二比特三值编码。** 【原文，§3.2】定义：把权重取值限制到一个很小的集合（调色板），每个权重只存储指向调色板的索引；三值权重只有三个取值，二比特索引足以表示。本文的三值表示使用二比特索引指向"缩放后的权重值"调色板，并在调色板化之前把权重舍入到精确的离散网格，以免浮点训练残留制造额外的不同条目。直观理解：它像一本只有四个词的字典，每个位置只记"第几个词"。与本文的关系：这是三种编码中压缩率最高的一种，q25 的账面权重从 55.886 MB 降到 10.699 MB。

**混合宽度权重清单。** 【原文，§5】定义：把量化部分的权重按其实际位宽计字节，未量化部分仍按 fp16 计两个字节的清单。直观理解：一个"部分量化"的模型不能简单按总参数量乘以一个位宽来算大小。最小例子：q25 有 27.943M 参数，其中 25.821M 被量化，剩余 2.122M 保持 fp16。与本文的关系：它是与实测流量比较的基准。

**内存控制器计数器与空闲门控。** 【原文，§3.4】定义：通过 macOS IOReport 读取 AMC Stats 组中的 ANE RD 与 ANE WR 字节计数器；一次测量由快照 $A$、$N$ 次预测、快照 $B$ 组成，按预测数归一化；测量前后要求连续三个一秒样本的读写流量为零（空闲门控），最多尝试十五次。直观理解：它是"只看这一段时间内与 ANE 活动相关的内存读写总量"的仪表，而空闲门控保证仪表读数不是别的进程造成的。与本文的关系：这是三条证据中的第二条。

**匹配的中间精度对照。** 【原文，§3.5、§6】定义：构造算术序列、尺度和 epsilon 都相同、只有中间精度不同（fp16 或 fp32）的 RMSNorm 与加法程序，输入输出均为 fp16。直观理解：它把"算术写法"与"中间数据类型"两个因素拆开。与本文的关系：v1 把归一化层的资格差异归因于算术写法，v2 用这个对照证明真正的原因是中间精度（§8）。

**卷积占主导的语言模型与分组查询注意力。** 【原文，§3.1】定义：本文的两个模型家族基于 Transformers 中的 LFM2 实现，每层由短卷积（宽 3）与前馈层组成，只在最后接一层分组查询注意力（GQA，多个查询头共享少量键/值头，本文为 2 个 KV 头），输入嵌入与输出投影绑定。直观理解：这类架构把大部分乘加放在卷积里，而卷积正是 ANE 这类加速器擅长的算子，所以它们是检验"放置"的合适载体。最小例子：q25 有 9 层卷积、隐藏宽 512、前馈宽 1536、8 个查询头；q50 有 11 层卷积、隐藏宽 640、前馈宽 1920、10 个查询头。与本文的关系：家族名大致对应非嵌入参数量，表 2 报告的是总参数量（27.943M 与 51.155M）。

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 按文件大小与延迟评价压缩 | 比较压缩前后的体积与推理时间 | 简单、通用 | 混淆"少搬数据"与"换后端"两种效应 | 同时测量设备计划、延迟与 ANE 流量 |
| 只看编译器设备计划 | 读取 compute plan 判断放置 | 直接、无需运行 | 描述意图而非执行；允许回退时尤其不可靠 | 用计数器与排除对照验证计划 |
| 只看系统级计数器 | 读取硬件计数器判断加速器活动 | 反映真实活动 | 无法识别是哪个模型、哪次访问造成的 | 用空闲门控、同步窗口与计算单元排除对照 |
| 直接在 ANE 上编程（ANEForge、Orion 等） | 绕过 Core ML 自行调度 | 控制力强 | 编译路径与代际不同，难以与公开路径比较 | 只研究公开 Core ML 路径 |
| 社区"是否使用 ANE"的判断方法 | 经验性检查 | 快速 | 缺少负对照与单位校验 | 通道组与单位校验、空闲门控、三设置对照 |
| **本文的联合测量** | 编码作为变量；计划 + 字节 + 排除对照 + 精度对照 | 可归因、可复现 | 单会话、固定输入、无 KV cache | — |

## 4. 问题定义与瓶颈分析

### 4.1 输入、输出、目标与约束

【原文，§3】**输入**：同一架构、不同权重编码的编译后 Core ML 模型（q25 的 fp16/int8/三值，q50 的 fp16/三值），固定的 $[1,1]$ 整数 token 输入。**输出**：每个模型的 ANE 首选算子数、三种计算单元设置下的延迟、CPU_AND_NE 下每次预测的 ANE 读写字节、以及输出与 PyTorch 参考的一致性。**目标**：判断压缩与稠密导出是否使用同一后端，以及延迟与内存流量的关系。**约束**：编码组使用分别训练的权重，不是对同一组学习值的重新编码；工作负载是固定的单 token 前向，没有持久 KV cache 与自回归反馈；CPU_AND_NE 允许 CPU 回退。

需要区分三类量：设备计划是"意图"，延迟是"结果"，字节流量是"活动"；三者不能互相替代。

### 4.2 根因与表面现象

【原文，§1、§4、§6】表面现象是"压缩后的模型更快"。可能的根因有两个：同一后端上搬运减少，或后端改变。在本文的测量栈上，对 q25 而言后者占主导：fp16 导出的 CPU_ONLY 与 CPU_AND_NE 延迟分别为 1.454 与 1.458 ms，几乎相同，且 ANE 流量为零；int8 导出在允许 ANE 时为 0.770 ms，禁止 ANE 时为 1.419 ms。

**为什么放置会随编码变化。** 【原文，§4、§6】作者给出了一个有依据但未完全证实的解释：编译器的代价模型在计算、传输与启动开销之间权衡（§4）；匹配精度对照显示，中间精度为 fp32 的 RMSNorm 与加法算子完全失去 ANE 资格（0/8 与 0/3），而 fp16 中间精度的版本有资格（7/7 与 2/2），这与 Bryngelson 记录的 ANE fp16 激活约束一致。v1 曾把这一差异归因于归一化的算术写法，v2 撤回了该解释（§8）。但"为什么 q50 的 fp16 导出能上 ANE 而 q25 的不能"仍未解决；作者只说编译器代价模型是合理的解释，推导交叉点需要经过验证的图切分成本与传输核算。

**为什么现有方案不能直接解决。** 【推导】只看设备计划会把"首选"误当作"执行"（q25-int8 有 11 个已分配算子不是 ANE 首选，且允许回退）；只看计数器会把其它进程的活动算进来（论文最初的完整捕获就有残余的空闲与 CPU-only 流量，因此在 headline_isolated 下重做）；只看延迟则无法区分两种效应。

### 4.3 一个定量例子

【原文，表 3】把 q25 的三种编码放在一起：fp16 在 CPU_ONLY 下 1.454 ms，int8 在 CPU_ONLY 下 1.419 ms，三值在 CPU_ONLY 下 1.508 ms。也就是说，在同一后端（CPU）上，压缩几乎没有带来收益，三值甚至略慢；而允许 ANE 后 int8 与三值分别降到 0.770 与 0.638 ms。如果只报告"fp16 1.454 ms 对 int8 0.770 ms，加速 1.9×"，就会把后端切换的收益误记在压缩头上。

## 5. 核心洞察与创新点

### 5.1 主要发现

【原文，摘要、§4–§8】(1) 编码相关的放置：q25-fp16 在 CPU 上执行，其 int8 与三值版本呈现 ANE 活动。(2) 稠密编码本身不决定放置：q50-fp16 有 380/387 个 ANE 首选算子并产生 ANE 流量。(3) 流量与显式混合宽度清单的比值在 0.947–1.041 之间（四个有流量的格子）。(4) 中间精度为 fp32 会剥夺所测算子的 ANE 资格。(5) v2 撤回 v1 的两处解释：归一化资格差异归因于算术写法，以及"名义权重宽度的 0.77 倍"常数。

### 5.2 逐项分析

**发现一：三条独立证据指向同一结论。** 作者观察到设备计划、延迟对比与计算单元空对照可以互相印证。它改变的是"如何证明模型在哪个设备上运行"这一步：从看转换结果或单一指标，变成看三条证据是否一致。收益是可归因：对每个量化模型，排除 ANE 后字节信号消失，说明信号确实依赖 ANE 的允许。代价是测量协议复杂（同步窗口、空闲门控、三种设置）。去掉任一证据都会留下漏洞：没有计划不知道编译器意图，没有字节不知道是否有 ANE 内存活动，没有排除对照无法排除其它进程的干扰。

**发现二：稠密编码不是决定因素。** q50-fp16 的存在是一个天然的对照：它说明放置差异取决于"部署的模型与编码"，而不是"稠密权重被一律排除"。这把问题从"fp16 能否上 ANE"改写为"编译器在什么条件下把模型放到 ANE"。

**发现三：流量与账面清单的比值接近 1，但不能推断每个权重只读一次。** 【原文，§5】四个有流量格子的中位比值为 0.947–1.041，但总流量包含可能的激活与运行时开销，接近清单只是会计上的可比性，不证明访问模式。int8 q25 每个总参数流过 1.019 字节，而有流量的 fp16 q50 为 2.009 字节，这与压缩部署带来带宽收益的方向一致，但两个模型大小不同。

**发现四：中间精度的资格效应。** 【原文，§6】匹配对照把"算术写法"固定，只改中间精度，结果 fp32 中间精度的算子完全失去 ANE 资格，而 80 项数值检查全部通过。它改变的是对图优化的理解：任何插入 fp32 中间量的 pass 都可能无意中把算子从 ANE 推回 CPU。

**发现五：对 v1 的修正。** 【原文，§8】v1 报告了一个"名义权重宽度的 0.77 倍"常数，v2 指出该字节计算使用了过期的数值和不完整的混合宽度核算，且旧日志缺乏足够的逐通道来源信息，无法唯一地追溯修正；v2 用同步测量取代了旧的字节数值。此外，首选算子比例现在排除未分配的重建节点。这一修正本身是阅读时的一个提醒：压缩比较中的"字节数"必须能追溯到通道、单位与时间窗口。

**哪些是真正的新发现，哪些是已有技术的组合**：【推导】编译器设备计划、硬件计数器与计算单元设置都是现有工具，匹配精度对照是经典的实验设计；新意在于把它们组合成一套能归因的协议，并用它揭示"编码改变放置"这一在公开 Core ML 路径上未被系统测量的现象；对 ANE fp16 约束的验证是对已有记载的支持，不是新发现。

| 对比项 | v1 的解释【原文，§8】 | v2 的结论【原文】 |
|---|---|---|
| 归一化层资格差异 | 归因于算术写法（formulation） | 归因于中间精度 dtype；算术写法被对照固定 |
| 权重字节 | 名义宽度的常数 0.77 倍 | 撤回；用显式混合宽度清单与同步窗口测量取代 |
| 首选算子比例 | 包含未分配的重建节点 | 只计已分配算子 |
| 字节日志 | 聚合日志 | 缺乏逐通道来源，不做追溯修正，重新测量 |

**三条证据的数据流（ASCII）**：

```text
           ┌──────────────── 同一个编译后的模型 ────────────────┐
           │                                                      │
  证据 1：compute plan                                  证据 2：同步字节窗口
  ANE 资格 / ANE 首选（已分配算子）                      空闲门控 → 快照 A → N 次预测 → 快照 B
           │                                            bytes/pred = (ΔRD + ΔWR) / N
           ▼                                                      │
  证据 3：计算单元对照                                           ▼
  CPU_ONLY / CPU_AND_NE / CPU_AND_GPU 三种设置的延迟     与混合宽度清单 W_accounted 比较
           │                                                      │
           └────────────── 三者一致才判定后端 ────────────────────┘
   q25-fp16 ：0/331 首选 | 流量 0 | CPU 与 CPU+ANE 延迟 1.454 ≈ 1.458  → CPU 执行
   q25-int8 ：324/335 首选 | 28.463 MB/次 | 1.419 → 0.770 ms，排除 ANE 后流量为 0 → ANE 执行
   q50-fp16 ：380/387 首选 | 102.795 MB/次 | 2.787 → 2.079 ms → ANE 执行（稠密也能上 ANE）
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：论文的方法论价值在于把"模型在哪个设备上运行"变成一个可检验的命题：计划给出意图，字节给出活动，排除对照给出归因；v2 对 v1 的修正则说明字节核算必须能逐通道追溯。</div>

**图 A（§5）：判定"模型到底在哪个设备上运行"的整体机制——编译器 compute plan、同步字节窗口、计算单元排除对照三条证据汇合后才下结论**

```mermaid
graph TD
  subgraph FLOW["测量流程：对每个编译后的 Core ML 模型执行一次"]
    EXP["导出：fp16 计算精度，int32 token 输入<br/>权重编码：稠密 fp16 / 对称 int8 / 二比特调色板三值"] --> CP["编译得到 compute plan"]
    CP --> E1["证据 1：compute plan<br/>按算子统计 ANE 资格数与 ANE 首选数<br/>只计已分配算子"]
    CP --> W["启动三个 worker<br/>CPU_ONLY / CPU_AND_NE / CPU_AND_GPU"]
    W --> PRE["每个 worker：加载 → 20 次预热<br/>与 PyTorch 参考比较 logits（cosine ≥ 0.999）"]
    PRE --> GATE["空闲门控：连续三个 1 s 样本 RD + WR = 0"]
    GATE --> E2["证据 2：同步字节窗口<br/>快照 A → N 次预测 → 快照 B<br/>bytes/pred = (ΔRD + ΔWR) / N"]
    E2 --> E3["证据 3：计算单元排除对照<br/>三种设置下的延迟<br/>排除 ANE 后字节信号是否为 0"]
    E2 --> R["与账面清单比较<br/>R = (bytes/pred) / W_accounted"]
  end
  subgraph VERD["判定：三条证据一致才下结论"]
    J{"三条证据是否指向同一后端"}
    J --> R1["q25-fp16：0/331 首选，流量 0，1.454 ≈ 1.458 ms<br/>→ CPU 执行"]
    J --> R2["q25-int8：324/335 首选，28.463 MB/次，1.419 → 0.770 ms<br/>→ ANE 执行"]
    J --> R3["q50-fp16：380/387 首选，102.795 MB/次，2.787 → 2.079 ms<br/>→ ANE 执行（稠密也能上 ANE）"]
  end
  E1 --> J
  E2 --> J
  E3 --> J
  classDef io fill:#fff3e0,stroke:#e65100,color:#000;
  classDef ev fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef judge fill:#ffe082,stroke:#f9a825,color:#000;
  classDef res fill:#e8f5e9,stroke:#2e7d32,color:#000;
  class EXP,CP,W,PRE,GATE io
  class E1,E2,E3,R ev
  class J judge
  class R1,R2,R3 res
```

看这张图要抓住的一点：橙色的测量流程对每个编译后的模型都走同一条路，蓝色三条证据缺一不可——计划说明编译器的意图，字节说明 ANE 上是否真有内存活动，排除对照说明这个信号是否依赖 ANE 的允许；只有三条都指向同一个后端（黄色判定），才给出绿色的结论。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 单位 | 取值范围 | 是否决策变量 |
|---|---|---|---|---|
| $P$ | 检查点总参数量 | 个 | 27.943M / 51.155M | 否 |
| $Q$ | 分配到量化权重部分的参数量 | 个 | 25.821M / 48.497M | 否 |
| $b$ | 量化部分的索引或标量位宽 | bit | 16（fp16 不量化时不用）、8、2 | 编码选择 |
| $W_{\mathrm{accounted}}$ | 账面权重清单 | B（十进制 MB） | 表 2 | 否 |
| $D$ | 一个同步窗口内的 ANE 读写总字节 | B | 表 5 | 否 |
| $N$ | 窗口内完成的预测数 | 次 | 1000 或 250 | 否 |
| $R$ | 流量与清单之比 $D/(N\,W_{\mathrm{accounted}})$ | 无量纲 | 0.947–1.041 | 否 |
| $BW$ | 采样器区间内的有效带宽 | GB/s | 17.31–48.00 | 否 |
| $c$ | 每个量化权重的解码代价（指令数或周期） | — | 编码相关 | 【推演】 |

### 6.2 三种编码的权重字节数

**它要解决什么问题？** 给"压缩后搬多少字节"一个显式的基准，避免用过期或不完整的数字。**出发点**：量化部分每个参数占 $b/8$ 字节，未量化部分每个参数仍占 2 字节（fp16），于是【原文，§5】

$$W_{\mathrm{accounted}}=Q\,b/8+2\,(P-Q).$$

**每一项的含义**：$Qb/8$ 是量化权重的存储，$2(P-Q)$ 是保持 fp16 的权重（例如嵌入等未量化的部分；论文未具体说明这 2.122M 参数的组成）。**成立条件**：fp16 占 2 字节、MB 为十进制；该清单**不含**调色板元数据、打包开销、中间激活与未知的运行时分配，因此论文称之为"账面权重字节"而不是"精确的部署占用"。**边界**：fp16 不量化时 $Q=0$，$W=2P$；全量化时 $P=Q$，$W=Pb/8$。

**用 q25 手算一遍**（$P=27.943$M，$Q=25.821$M，$P-Q=2.122$M）：

```text
fp16   ：Q = 0       → W = 2 × 27.943            = 55.886 MB
int8   ：b = 8       → W = 25.821 × 1 + 2 × 2.122 = 25.821 + 4.244 = 30.065 MB
三值   ：b = 2       → W = 25.821 × 0.25 + 4.244  = 6.455 + 4.244 = 10.699 MB
```

三个数与表 2 完全一致。q50 同理：fp16 $2\times51.155=102.31$ MB，三值 $48.497\times0.25+2\times2.658=12.124+5.316=17.44$ MB（表 2 记为 102.311 与 17.442，差异来自参数量取三位小数）。注意 int8 相对 fp16 只减少 46%，而不是理想中的 50% 以上，因为未量化部分不变；三值相对 fp16 减少 81%，但 2.122M 的 fp16 部分使每个总参数的账面字节为 $10.699/27.943=0.383$，高于纯二比特的 0.25。

<div class="f21-figB">
<style>
.f21-figB{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f21-figB .f21-title{font-weight:bold;font-size:15px;margin-bottom:4px;}
.f21-figB .f21-legend{font-size:12px;margin-bottom:8px;}
.f21-figB .f21-chip{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #bbb;}
.f21-figB .f21-legend .f21-chip:first-child{margin-left:0;}
.f21-figB .f21-sub{font-weight:bold;font-size:13px;margin:6px 0 4px;}
.f21-figB .f21-wrap{overflow-x:auto;margin-bottom:6px;}
.f21-figB .f21-enc{display:inline-grid;grid-template-columns:130px 300px 110px 120px 170px;gap:6px;align-items:center;}
.f21-figB .f21-lab{font-size:12px;font-weight:bold;}
.f21-figB .f21-lab small{display:block;font-weight:normal;color:#555;}
.f21-figB .f21-bytes{display:flex;gap:2px;align-items:center;}
.f21-figB .f21-b{width:34px;height:34px;line-height:34px;text-align:center;font-size:11px;border:1px solid #90caf9;background:#e3f2fd;border-radius:3px;}
.f21-figB .f21-b.f21-t{width:68px;font-size:10.5px;background:#e3f2fd;}
.f21-figB .f21-gap{width:6px;}
.f21-figB .f21-fp{width:34px;height:34px;line-height:34px;text-align:center;font-size:10px;border:1px solid #bdbdbd;background:#eceff1;border-radius:3px;}
.f21-figB .f21-total{font-size:12px;}
.f21-figB .f21-total b{display:block;font-size:13px;}
.f21-figB .f21-barbg{height:14px;background:#eceff1;border:1px solid #e0e0e0;border-radius:3px;overflow:hidden;}
.f21-figB .f21-bar{height:100%;background:#90caf9;border-right:1px solid #1565c0;}
.f21-figB .f21-lut{display:flex;align-items:center;gap:8px;font-size:12px;background:#fff;border:1px dashed #bbb;border-radius:4px;padding:6px 8px;margin:4px 0 8px;flex-wrap:wrap;}
.f21-figB .f21-lut .f21-b{width:30px;}
.f21-figB .f21-arrow{color:#555;font-weight:bold;}
.f21-figB .f21-tree{display:inline-grid;grid-template-columns:170px 200px 140px 230px 190px;gap:3px;min-width:900px;}
.f21-figB .f21-c{height:34px;line-height:34px;padding:0 6px;font-size:12px;border:1px solid #e0e0e0;border-radius:3px;background:#fff;white-space:nowrap;}
.f21-figB .f21-c.f21-h{background:#fff;font-weight:bold;}
.f21-figB .f21-c.f21-cpu{background:#eceff1;font-weight:bold;}
.f21-figB .f21-c.f21-ane{background:#c8e6c9;font-weight:bold;}
.f21-figB .f21-c.f21-key{background:#ffe082;}
.f21-figB .f21-note{font-size:13px;margin-top:8px;}
.f21-figB .f21-small{font-size:12px;color:#555;margin-top:4px;}
</style>
<div class="f21-title">图 B（§6.2）：三种权重编码的"物理样子"——量化部分每个参数占 16 / 8 / 2 bit，未量化部分始终是 fp16；以及编译器 compute plan 观测到的放置结果</div>
<div class="f21-legend"><span class="f21-chip" style="background:#e3f2fd;"></span>量化部分 Q = 25.821M 参数的存储（每格 1 字节）　<span class="f21-chip" style="background:#eceff1;"></span>未量化部分 P − Q = 2.122M 参数（fp16，2 字节/参数，三种编码相同；示意，不按比例）　<span class="f21-chip" style="background:#90caf9;"></span>账面权重字节 W_accounted 的相对大小</div>
<div class="f21-sub">上半：q25 家族在三种编码下，4 个权重的存储布局与账面权重字节</div>
<div class="f21-wrap">
<div class="f21-enc">
<div class="f21-lab">fp16<small>b = 16，不量化（Q = 0）</small></div>
<div class="f21-bytes"><div class="f21-b">w0</div><div class="f21-b">·</div><div class="f21-gap"></div><div class="f21-b">w1</div><div class="f21-b">·</div><div class="f21-gap"></div><div class="f21-b">w2</div><div class="f21-b">·</div><div class="f21-gap"></div><div class="f21-b">w3</div><div class="f21-b">·</div></div>
<div class="f21-lab" style="font-weight:normal;font-size:12px;">2 × 27.943M</div>
<div class="f21-total"><b>55.886 MB</b>基准</div>
<div class="f21-barbg"><div class="f21-bar" style="width:100%;"></div></div>
<div class="f21-lab">对称 int8<small>b = 8</small></div>
<div class="f21-bytes"><div class="f21-b">w0</div><div class="f21-gap"></div><div class="f21-b">w1</div><div class="f21-gap"></div><div class="f21-b">w2</div><div class="f21-gap"></div><div class="f21-b">w3</div><div class="f21-gap"></div><div class="f21-fp">fp16</div><div class="f21-fp">fp16</div></div>
<div class="f21-lab" style="font-weight:normal;font-size:12px;">25.821M × 1 + 2 × 2.122M</div>
<div class="f21-total"><b>30.065 MB</b>−46%</div>
<div class="f21-barbg"><div class="f21-bar" style="width:54%;"></div></div>
<div class="f21-lab">二比特调色板三值<small>b = 2</small></div>
<div class="f21-bytes"><div class="f21-b f21-t">w3 w2 w1 w0</div><div class="f21-gap"></div><div class="f21-fp">fp16</div><div class="f21-fp">fp16</div></div>
<div class="f21-lab" style="font-weight:normal;font-size:12px;">25.821M × 0.25 + 2 × 2.122M</div>
<div class="f21-total"><b>10.699 MB</b>−81%</div>
<div class="f21-barbg"><div class="f21-bar" style="width:19%;"></div></div>
</div>
</div>
<div class="f21-lut">三值编码的解码：<div class="f21-b">00</div><div class="f21-b">01</div><div class="f21-b">10</div><div class="f21-b">11</div><span class="f21-arrow">→</span>二比特索引指向"缩放后的权重值"调色板；三值权重只有三个取值，二比特索引足以表示，调色板化之前先把权重舍入到精确的离散网格<span class="f21-arrow">→</span><div class="f21-b" style="background:#c8e6c9;">值 1</div><div class="f21-b" style="background:#c8e6c9;">值 2</div><div class="f21-b" style="background:#c8e6c9;">值 3</div>再送入 fp16 计算</div>
<div class="f21-sub">下半：编译器 compute plan 观测到的放置（M1，CPU_AND_NE 下同步窗口测得的字节，三种设置的延迟）</div>
<div class="f21-wrap">
<div class="f21-tree">
<div class="f21-c f21-h">编译后的模型</div>
<div class="f21-c f21-h">ANE 首选算子数（只计已分配算子）</div>
<div class="f21-c f21-h">CPU_AND_NE 字节</div>
<div class="f21-c f21-h">延迟：CPU_ONLY → CPU+ANE（ms）</div>
<div class="f21-c f21-h">判定</div>
<div class="f21-c">q25-fp16（稠密，小模型）</div>
<div class="f21-c f21-key">0 / 331 首选</div>
<div class="f21-c f21-key">0.000 MB/次</div>
<div class="f21-c f21-key">1.454 → 1.458（几乎无差）</div>
<div class="f21-c f21-cpu">CPU 执行</div>
<div class="f21-c">q25-int8（对称）</div>
<div class="f21-c f21-key">324 / 335 首选</div>
<div class="f21-c f21-key">28.463 MB/次</div>
<div class="f21-c f21-key">1.419 → 0.770（允许 ANE 更快）</div>
<div class="f21-c f21-ane">ANE 执行</div>
<div class="f21-c">q25-三值（二比特）</div>
<div class="f21-c f21-key">324 / 335 首选</div>
<div class="f21-c f21-key">11.134 MB/次</div>
<div class="f21-c f21-key">1.508 → 0.638（允许 ANE 更快）</div>
<div class="f21-c f21-ane">ANE 执行</div>
<div class="f21-c">q50-fp16（稠密，较大模型）</div>
<div class="f21-c f21-key">380 / 387 首选</div>
<div class="f21-c f21-key">102.795 MB/次</div>
<div class="f21-c f21-key">2.787 → 2.079（允许 ANE 更快）</div>
<div class="f21-c f21-ane">ANE 执行（稠密也能上 ANE）</div>
</div>
</div>
<div class="f21-small">说明：SDK 不提供算子不可用原因的字段（论文记录为 null），因此下半的"树"是把观测到的计划、字节与延迟并列起来的结果表，不是对编译器内部规则的还原。</div>
<div class="f21-note">看这张图要抓住的一点：三种编码的差别只在量化部分 Q 的位宽（16 / 8 / 2 bit），未量化的 2.122M 参数始终是 fp16，所以 int8 只省 46%、三值只省 81%；而 compute plan 对小模型的 fp16 版本给出 0/331 的 ANE 首选、对同一模型的压缩版本给出 324/335——放置随编码改变，这才是后文 1.9× 加速的真正来源。</div>
</div>

**每次预测的流量。** 【原文，§3.4】对窗口 $A\to B$：

$$\text{bytes per prediction}=\frac{(\mathrm{RD}_{B}-\mathrm{RD}_{A})+(\mathrm{WR}_{B}-\mathrm{WR}_{A})}{N},$$

只对 ANE RD 与 ANE WR 两个通道的增量求和，DCS 通道单独保留。**用表 5 核对比值**：q25-int8 每次预测 28.463 MB，$R=28.463/30.065=0.947$；q25-三值 11.134 MB，$R=11.134/10.699=1.041$；q50-fp16 102.795 MB，$R=1.005$；q50-三值 17.931 MB，$R=1.028$。每个总参数的流量：int8 q25 为 $28.463/27.943=1.019$ 字节，fp16 q50 为 $102.795/51.155=2.009$ 字节。

**【推演】单 token 解码的搬运字节与行级 Tile 的关系。** 本文的工作负载是固定的单 token 前向，没有 KV cache，也没有激活复用的余地，因此每个权重在每个前向中只需读取一次，权重侧的 DDR 读取量近似等于账面清单 $W_{\mathrm{accounted}}$，这与表 5 中比值接近 1 的结果相容（但论文明确说这不证明访问模式）。若换成批量 $B$ 个 token 或多行 Tile 的场景，权重读取次数取决于 Tile 的划分方式：对矩阵乘 $Y=XW$，若按输出的行方向切块、每块高 $T_r$，且 $W$ 能整块驻留片内，则 $W$ 的每列只从 DDR 读一次；若 $W$ 不能驻留而需要按列分块，则 $W$ 的每列块要被读 $\lceil B/T_r\rceil$ 次。以 q25-int8 为例，$W=30.065$ MB；若某层权重需要被重读 4 次，该层的搬运量就是账面的 4 倍，压缩编码的收益也会被放大 4 倍。这说明压缩的收益必须结合 Tile 与驻留策略来评估，不能只看编码本身。

### 6.3 解码开销模型【推演】

论文没有给出解码开销的公式，但它测得的有效带宽随编码变化，这需要一个模型来解释。设每个前向的时间近似为

$$T\approx\max\Big(\frac{W_{\mathrm{accounted}}}{BW_{\text{link}}},\;\frac{Q}{R_{\mathrm{dec}}(b)},\;\frac{F}{P_{\mathrm{compute}}}\Big),$$

其中 $R_{\mathrm{dec}}(b)$ 是每秒能完成解码的权重数，$F$ 是前向的浮点运算量。三种编码的解码代价 $c(b)$ 不同：fp16 无需解码；int8 需要一次整数到浮点的转换和一次尺度乘法（若按通道缩放，尺度乘法可以折叠到输出上）；二比特索引需要移位与掩码提取字段、查表取出 fp16 值，再送入计算。**用表 3 与表 5 反推**：按每次预测的字节除以延迟，q25-int8 为 $28.463/0.770=36.96$ GB/s，q25-三值为 $11.134/0.638=17.45$ GB/s，q50-fp16 为 $102.795/2.079=49.44$ GB/s，q50-三值为 $17.931/0.909=19.73$ GB/s（论文用含握手开销的采样器区间报告 36.25、17.31、48.00、19.62 GB/s）。压缩率越高，每字节的等效吞吐越低：三值版本搬运的字节只有 int8 的 39%，延迟却只低 17%（0.638 对 0.770 ms）。【假设】这与解码开销模型一致——更窄的索引需要更多的位操作才能变成可计算的 fp16 值——但论文没有测量解码本身，也没有定位后端的展开步骤（§5），所以这只是一个与数据相容的解释。

**关于 int8 的展开路径。** 【原文，§5】Bryngelson 描述了一条在流式传输前把 int8 展开为稠密 fp16 的 M1 路径；若该路径在本文的部署中生效，量化部分的流量应接近每参数 2 字节而不是 1 字节。本文测得 int8 q25 每个总参数 1.019 字节，作者认为这与压缩部署的带宽收益相容，但明确说总流量与导出的 constexpr_* 重建节点都不能定位展开步骤发生在哪里。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：账面清单 $W_{\mathrm{accounted}}=Qb/8+2(P-Q)$ 解释了为什么 int8 只省 46%、三值只省 81%——未量化的 fp16 部分不动；而有效带宽随编码变窄而下降，说明延迟并不按字节数等比例改善。</div>

## 7. 算法执行流程

### 7.1 以实验流程替代算法手推

本节不适用（算法部分）：本文是测量研究，没有提出编译、调度或量化算法，没有可手推的状态转移。按指南要求，这里用论文判定执行后端的实验流程——**编译器 device plan + 内存控制器测量 + 计算单元排除对照**——作为替代，完整手推一遍。流程依据 §3.2–§3.4 与 §7 整理【推导】，数字为论文实测【原文】。

### 7.2 判定后端的实验流程

```text
输入：同一架构的多种编码检查点；固定 [1,1] token 输入；PyTorch 参考输出
 1. 导出：fp16 计算精度，int32 token 输入；压缩权重先舍入到离散网格；fp16 / 对称 int8 / 二比特调色板
 2. 编译并记录 compute plan：按算子统计 ANE 资格数与 ANE 首选数（只计已分配算子）
 3. 对每个编译模型启动三个 worker：CPU_ONLY、CPU_AND_NE、CPU_AND_GPU（交替模型反转顺序，顺序执行）
 4. 每个 worker：加载 → 20 次预热 → 与 PyTorch 参考比较 logits（有限值且 cosine ≥ 0.999）
 5. 空闲门控：连续三个 1 s 样本 RD+WR = 0（最多 15 次尝试）
 6. 同步窗口：快照 A → worker 完成 N 次预测 → 快照 B；bytes/pred = (ΔRD + ΔWR)/N
    CPU_AND_NE：10 个窗口 × 1000 次；两种排除设置：3 个窗口 × 250 次
 7. 计算单元空对照：若排除 ANE 后字节信号为 0，则信号依赖 ANE 的允许
 8. 判定：计划（首选数）+ 字节（是否为 0）+ 延迟（允许/禁止 ANE 的差）三者一致 → 后端结论
 9. 与账面清单比较：R = (bytes/pred) / W_accounted
```

**逐步手推（q25 家族与 q50-fp16）**：

| 步骤 | q25-fp16 | q25-int8 | q25-三值 | q50-fp16 |
|---|---|---|---|---|
| 2 计划 | 0/331 首选 | 324/335 首选 | 324/335 首选 | 380/387 首选 |
| 4 一致性 | 通过（最小 cosine 0.99997361 为全部模型的最小值） | 通过 | 通过 | 通过 |
| 6 字节（CPU_AND_NE） | 0.000 MB/次 | 28.463 MB/次 | 11.134 MB/次 | 102.795 MB/次 |
| 3 延迟 CPU_ONLY / CPU+ANE / CPU+GPU（ms） | 1.454 / 1.458 / 3.256 | 1.419 / 0.770 / 8.631 | 1.508 / 0.638 / 16.255 | 2.787 / 2.079 / 5.071 |
| 7 排除对照 | 无信号可排除 | 排除后为 0 | 排除后为 0 | 排除后为 0 |
| 8 判定 | 计划无首选 + 字节为 0 + 延迟无差 → **CPU 执行** | 计划有首选 + 字节非零 + 允许 ANE 更快 → **ANE 执行** | 同左 → **ANE 执行** | 稠密但有首选 + 字节非零 + 允许 ANE 更快 → **ANE 执行** |
| 9 比值 $R$ | 不适用（放置空值） | 0.947 | 1.041 | 1.005 |

<div class="f21-figC">
<style>
.f21-figC{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f21-figC .f21-title{font-weight:bold;font-size:15px;margin-bottom:4px;}
.f21-figC .f21-legend{font-size:12px;margin-bottom:8px;}
.f21-figC .f21-chip{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #bbb;}
.f21-figC .f21-legend .f21-chip:first-child{margin-left:0;}
.f21-figC .f21-wrap{overflow-x:auto;}
.f21-figC .f21-t{display:inline-grid;grid-template-columns:150px repeat(4,172px);gap:3px;min-width:850px;}
.f21-figC .f21-c{min-height:34px;padding:4px 6px;font-size:12px;border:1px solid #e0e0e0;border-radius:3px;background:#fff;}
.f21-figC .f21-c.f21-h{background:#fff;font-weight:bold;font-size:12.5px;}
.f21-figC .f21-c.f21-s{grid-column:2 / span 4;background:#eceff1;}
.f21-figC .f21-c.f21-l{font-weight:bold;background:#fff;}
.f21-figC .f21-c.f21-key{background:#ffe082;}
.f21-figC .f21-c.f21-ok{background:#c8e6c9;}
.f21-figC .f21-c.f21-cpu{background:#eceff1;font-weight:bold;}
.f21-figC .f21-c.f21-ane{background:#c8e6c9;font-weight:bold;}
.f21-figC .f21-chips{display:flex;flex-wrap:wrap;gap:4px;margin-top:6px;}
.f21-figC .f21-chipx{display:inline-block;padding:1px 6px;border-radius:3px;font-size:11.5px;border:1px solid #e0e0e0;background:#ef9a9a;}
.f21-figC .f21-sub{font-weight:bold;font-size:13px;margin:8px 0 3px;}
.f21-figC .f21-note{font-size:13px;margin-top:8px;}
</style>
<div class="f21-title">图 C（§7.2）：手推判定后端的实验流程——从 compute plan 到同步字节窗口、计算单元排除对照，四条证据链逐步走到各自的结论</div>
<div class="f21-legend"><span class="f21-chip" style="background:#ffe082;"></span>决定结论的关键观测　<span class="f21-chip" style="background:#eceff1;"></span>流程步骤 / CPU 执行　<span class="f21-chip" style="background:#c8e6c9;"></span>通过 / ANE 执行　<span class="f21-chip" style="background:#ef9a9a;"></span>被淘汰的解释</div>
<div class="f21-wrap">
<div class="f21-t">
<div class="f21-c f21-h">步骤</div>
<div class="f21-c f21-h">q25-fp16</div>
<div class="f21-c f21-h">q25-int8</div>
<div class="f21-c f21-h">q25-三值</div>
<div class="f21-c f21-h">q50-fp16</div>
<div class="f21-c f21-l">1 导出</div>
<div class="f21-c f21-s">同一架构的检查点：fp16 计算精度、int32 token 输入；压缩权重先舍入到离散网格，再写成 fp16 / 对称 int8 / 二比特调色板</div>
<div class="f21-c f21-l">2 编译并记录 compute plan</div>
<div class="f21-c f21-key">0 / 331 首选</div>
<div class="f21-c f21-key">324 / 335 首选</div>
<div class="f21-c f21-key">324 / 335 首选</div>
<div class="f21-c f21-key">380 / 387 首选</div>
<div class="f21-c f21-l">3 启动三个 worker</div>
<div class="f21-c f21-s">CPU_ONLY / CPU_AND_NE / CPU_AND_GPU；交替模型反转执行顺序，顺序执行</div>
<div class="f21-c f21-l">4 预热与一致性</div>
<div class="f21-c f21-ok">通过</div>
<div class="f21-c f21-ok">通过</div>
<div class="f21-c f21-ok">通过</div>
<div class="f21-c f21-ok">通过（全部模型的最小 cosine 0.99997361）</div>
<div class="f21-c f21-l">5 空闲门控</div>
<div class="f21-c f21-s">连续三个 1 s 样本 RD + WR = 0 才开始测量（最多 15 次尝试）</div>
<div class="f21-c f21-l">6 同步字节窗口（CPU_AND_NE，10 个窗口 × 1000 次）</div>
<div class="f21-c f21-key">0.000 MB/次</div>
<div class="f21-c f21-key">28.463 MB/次</div>
<div class="f21-c f21-key">11.134 MB/次</div>
<div class="f21-c f21-key">102.795 MB/次</div>
<div class="f21-c f21-l">7 计算单元空对照（3 个窗口 × 250 次）</div>
<div class="f21-c f21-key">无信号可排除</div>
<div class="f21-c f21-ok">排除 ANE 后为 0</div>
<div class="f21-c f21-ok">排除 ANE 后为 0</div>
<div class="f21-c f21-ok">排除 ANE 后为 0</div>
<div class="f21-c f21-l">延迟：CPU_ONLY / CPU+ANE / CPU+GPU（ms）</div>
<div class="f21-c f21-key">1.454 / 1.458 / 3.256</div>
<div class="f21-c f21-key">1.419 / 0.770 / 8.631</div>
<div class="f21-c f21-key">1.508 / 0.638 / 16.255</div>
<div class="f21-c f21-key">2.787 / 2.079 / 5.071</div>
<div class="f21-c f21-l">8 判定（计划 + 字节 + 延迟）</div>
<div class="f21-c f21-cpu">CPU 执行：无首选 + 字节为 0 + 允许 ANE 延迟无差</div>
<div class="f21-c f21-ane">ANE 执行：有首选 + 字节非零 + 允许 ANE 更快</div>
<div class="f21-c f21-ane">ANE 执行：有首选 + 字节非零 + 允许 ANE 更快</div>
<div class="f21-c f21-ane">ANE 执行：稠密但有首选 + 字节非零 + 允许 ANE 更快</div>
<div class="f21-c f21-l">9 比值 R = (bytes/pred) / W_accounted</div>
<div class="f21-c">不适用（放置空值）</div>
<div class="f21-c">0.947</div>
<div class="f21-c">1.041</div>
<div class="f21-c">1.005</div>
</div>
</div>
<div class="f21-sub">被淘汰的解释（与正文"被淘汰的解释"一一对应）</div>
<div class="f21-chips"><span class="f21-chipx">(a) "fp16 一律不能上 ANE"——被 q50-fp16（380/387 首选）淘汰</span><span class="f21-chipx">(b) "压缩在同一后端上省时间"——被 CPU_ONLY 延迟 1.454 / 1.419 / 1.508 ms 淘汰</span><span class="f21-chipx">(c) "字节信号来自其它进程"——被 30 个 CPU/GPU 排除窗口全部为零与空闲门控淘汰（118 个空闲样本中 28 个非零样本保留）</span><span class="f21-chipx">(d) "v1 的 0.77 倍常数"——被 §8 撤回</span></div>
<div class="f21-note">看这张图要抓住的一点：对 q25-fp16，计划（0/331）、字节（0.000 MB/次）、延迟（1.454 ≈ 1.458 ms）三条证据都指向 CPU；对另外三个模型三条都指向 ANE。再看"延迟"行的 CPU_ONLY 列——压缩在 CPU 上几乎不省时间（1.454 对 1.419 对 1.508 ms），所以压缩版本更快是因为编码改变了放置、换到了 ANE，而不是在同一后端上少搬了字节。</div>
</div>

**被淘汰的解释。** (a) "fp16 一律不能上 ANE"：被 q50-fp16 淘汰。(b) "压缩在同一后端上省时间"：被 CPU_ONLY 下的延迟淘汰（1.454 对 1.419 对 1.508 ms）。(c) "字节信号来自其它进程"：被 30 个 CPU/GPU 排除窗口全部为零与空闲门控淘汰，但作者保留了 118 个空闲样本中的 28 个非零样本以示诚实。(d) "v1 的 0.77 倍常数"：被 §8 撤回。

**跨芯片复核。** 【原文，§4.1】M3 没有 M1 的 AMC 字节通道，改读 Energy Model/ANE 通道（毫焦）：q25-fp16 为 0 mJ、1.125 ms；q25-int8 为 2200 mJ、0.645 ms；int8 在 CPU+ANE 下 2148 mJ、0.640 ms，CPU only 下 0 mJ、1.130 ms，CPU+GPU 下 0 mJ、3.760 ms。每格只跑一次，且没有同步的预测数与采样时长，所以只证明加速器活动，不支持每次预测的能量比较。

## 8. 深入工程实现

本节不适用（源码部分）：论文没有给出仓库 URL，本文作者未读取复现产物；论文提到的目录 `results/2026-09-10_paper_v2_release/` 与 `paper/v2/README.md` 只作为名称记录。以下九维表只整理论文正文中可确认的信息。

| 维度 | 论文中的对应物 | 说明 |
|---|---|---|
| 数据布局 | 卷积占主导的 LFM2 风格架构（短卷积 + 最后一层 GQA）；q25 为 9 层卷积、隐藏 512、FF 1536、8 个查询头；q50 为 11 层卷积、隐藏 640、FF 1920、10 个查询头；均为 2 个 KV 头、卷积宽 3、输入嵌入与输出投影绑定（§3.1）；输入 $[1,1]$ int32 token，fp16 计算（§3.2） | 【原文】二比特索引指向"缩放后的权重值"调色板 |
| 循环结构 | 不适用 | 论文未描述 kernel 循环 |
| 内存层次 | ANE 相关的内存在系统内存一侧，通过 AMC 计数器读取；无片内 Buffer 的描述（§3.4） | 【原文】计数器不识别物理存储格式或单次权重访问 |
| 数据搬运 | 每次预测的 ANE RD+WR 字节与账面清单比较；比值 0.947–1.041（表 5） | 【原文】包含可能的激活与运行时传输 |
| 数据复用 | 不适用：关闭持久 KV cache，固定输入重复前向，无跨调用复用（§3.3） | 【原文】自回归生成需要单独评估 |
| 调度 | 三种计算单元设置下的算子设备由编译器与运行时决定；worker 顺序执行，交替模型反转设备顺序（§3.3） | 【原文】CPU_AND_NE 允许 CPU 回退 |
| 并行 | 不适用 | 论文未分析算子级并行 |
| 编译实现 | Core ML 转换、compute plan 的资格/首选分类；匹配精度对照中禁用可能把 fp32 中间量悄悄降精度的转换 pass（§3.5） | 【原文】SDK 不提供不可用原因字段，记录为 null |
| 正确性 | logits 与 PyTorch 参考的 cosine ≥ 0.999（最小 0.99997361）；匹配对照以 float64 为参考，最大绝对误差 ≤ 0.02、相对 L2 ≤ 0.01，80 项检查全部通过（§3.3、§3.5、§6） | 【原文】导出日志保留兼容性警告与检查点、包、输入的哈希 |

## 9. 性能模型与收益来源

本节适用（部分）：论文报告了字节流量与延迟，可以代入 $T_{\text{compute}}=F/P_{\text{effective}}$ 与 $T_{\text{memory}}=Q/BW_{\text{effective}}$ 的框架，但没有给出 FLOPs 或算力数据。

**收益的分解。** 【原文，表 3】摘要中的 1.9× 是 q25-fp16 的 CPU 延迟 1.454 ms 与 q25-int8 的 CPU+ANE 延迟 0.770 ms 之比，精确值为 1.89。把它拆成两步：同一后端（CPU）上的编码变化 $1.454/1.419=1.02$；同一编码（int8）下的后端变化 $1.419/0.770=1.84$。两者相乘 $1.02\times1.84\approx1.89$。也就是说，几乎全部收益来自后端切换。q50 家族类似：fp16 从 CPU 到 ANE 为 $2.787/2.079=1.34$，三值从 CPU 到 ANE 为 $2.757/0.909=3.03$；而 CPU 上 fp16 与三值几乎相同（2.787 对 2.757 ms）。

**理想模型与实测。** 若把表 5 的字节除以论文报告的带宽，int8 q25 的理想搬运时间为 $30.065/36.25=0.83$ ms，三值为 $10.699/17.31=0.62$ ms，与实测延迟 0.770 与 0.638 ms 接近；但这里的带宽本身是由同一次测量的字节与时间算出的，所以这个比较是循环的，不能证明模型是访存受限的。真正有信息量的是**带宽随编码变化**这一事实：fp16 约 48 GB/s、int8 约 36 GB/s、三值约 17–20 GB/s，它说明"字节数"不是决定延迟的唯一变量，解码与计算开销随编码变化（§6.3）。按指南的说法，串行时 $T\approx T_{\text{compute}}+T_{\text{memory}}$ 是上界、理想重叠时 $\max(\cdot)$ 是下界，本文的数据不足以区分两者。

**GPU 路径的反向变化。** 【原文，表 3】CPU_AND_GPU 下延迟随压缩显著变差：q25-fp16 3.256 ms，int8 8.631 ms，三值 16.255 ms；q50-fp16 5.071 ms，三值 19.667 ms。【假设】GPU 路径上缺少对压缩权重的高效解码，或需要额外的重建步骤，论文没有分析这一点。这是一个值得注意的工程事实：同一份压缩产物在不同后端上的相对优劣可以完全相反。

**区分实测与估算。** 表 3–表 5 为论文实测；1.9× 的分解、按每次预测计算的 GB/s、理想搬运时间与解码开销模型是本文的推导与假设。

<div class="f21-figD">
<style>
.f21-figD{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f21-figD .f21-title{font-weight:bold;font-size:15px;margin-bottom:4px;}
.f21-figD .f21-legend{font-size:12px;margin-bottom:6px;}
.f21-figD .f21-chip{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #bbb;}
.f21-figD .f21-legend .f21-chip:first-child{margin-left:0;}
.f21-figD .f21-note{font-size:13px;margin-top:6px;}
</style>
<div class="f21-title">图 D（§9）：q25 家族的两把尺子——延迟（1.9× 的分解）与账面权重字节数（三种编码）</div>
<div class="f21-legend"><span class="f21-chip" style="background:#90caf9;border-color:#1565c0;"></span>fp16（稠密）· CPU 执行　<span class="f21-chip" style="background:#b0bec5;border-color:#546e7a;"></span>int8 · CPU 执行　<span class="f21-chip" style="background:#a5d6a7;border-color:#2e7d32;"></span>int8 · ANE 执行　<span class="f21-chip" style="background:#ffe0b2;border-color:#ef6c00;"></span>二比特三值　<span style="color:#555;">数字取自表 3 与表 2（M1，单 token 前向）</span></div>
<svg viewBox="0 0 680 330" style="width:100%;max-width:680px;" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial,'PingFang SC','Microsoft YaHei',sans-serif" font-size="11" fill="#222">
<text x="10" y="16" font-size="13" font-weight="bold">① 延迟（ms）：摘要中的 1.9× = q25-fp16 在 CPU 上的延迟 ÷ q25-int8 在 CPU+ANE 上的延迟</text>
<text x="10" y="42">q25-fp16 · CPU_ONLY</text>
<text x="10" y="55" font-size="10" fill="#555">1.9× 的分子（1.454 ms）</text>
<rect x="260" y="28" width="309" height="22" fill="#90caf9" stroke="#1565c0"/>
<text x="575" y="43">1.454 ms</text>
<text x="10" y="72">q25-int8 · CPU_ONLY</text>
<text x="10" y="85" font-size="10" fill="#555">同一后端，只换编码</text>
<rect x="260" y="58" width="302" height="22" fill="#b0bec5" stroke="#546e7a"/>
<text x="568" y="73">1.419 ms</text>
<text x="10" y="102">q25-int8 · CPU_AND_NE</text>
<text x="10" y="115" font-size="10" fill="#555">同一编码，换后端 → ANE 执行（1.9× 的分母）</text>
<rect x="260" y="88" width="164" height="22" fill="#a5d6a7" stroke="#2e7d32"/>
<text x="430" y="103">0.770 ms</text>
<line x1="260" y1="116" x2="600" y2="116" stroke="#9e9e9e"/>
<text x="260" y="128" font-size="10" fill="#555" text-anchor="middle">0</text>
<text x="345" y="128" font-size="10" fill="#555" text-anchor="middle">0.4</text>
<text x="430" y="128" font-size="10" fill="#555" text-anchor="middle">0.8</text>
<text x="515" y="128" font-size="10" fill="#555" text-anchor="middle">1.2</text>
<text x="600" y="128" font-size="10" fill="#555" text-anchor="middle">1.6 ms</text>
<text x="10" y="148" font-size="11" fill="#222">分解：1.454 / 1.419 = 1.02（编码变化，同一 CPU 后端）　×　1.419 / 0.770 = 1.84（后端变化，同一 int8 编码）</text>
<text x="10" y="162" font-size="11" fill="#222">两者相乘 ≈ 1.89，即摘要的约 1.9×——几乎全部收益来自后端切换，而不是编码本身。</text>
<text x="10" y="192" font-size="13" font-weight="bold">② 账面权重字节 W_accounted（十进制 MB）：量化部分按 b/8 字节计，未量化的 2.122M 参数保持 fp16</text>
<text x="10" y="218">q25-fp16</text>
<text x="10" y="231" font-size="10" fill="#555">2 × 27.943M</text>
<rect x="260" y="204" width="317" height="22" fill="#90caf9" stroke="#1565c0"/>
<text x="583" y="219">55.886 MB（基准）</text>
<text x="10" y="248">q25-int8</text>
<text x="10" y="261" font-size="10" fill="#555">25.821M × 1 + 2 × 2.122M</text>
<rect x="260" y="234" width="170" height="22" fill="#b0bec5" stroke="#546e7a"/>
<text x="436" y="249">30.065 MB（比 fp16 少 46%）</text>
<text x="10" y="278">q25-三值</text>
<text x="10" y="291" font-size="10" fill="#555">25.821M × 0.25 + 2 × 2.122M</text>
<rect x="260" y="264" width="61" height="22" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="327" y="279">10.699 MB（比 fp16 少 81%）</text>
<line x1="260" y1="292" x2="600" y2="292" stroke="#9e9e9e"/>
<text x="260" y="304" font-size="10" fill="#555" text-anchor="middle">0</text>
<text x="345" y="304" font-size="10" fill="#555" text-anchor="middle">15</text>
<text x="430" y="304" font-size="10" fill="#555" text-anchor="middle">30</text>
<text x="515" y="304" font-size="10" fill="#555" text-anchor="middle">45</text>
<text x="600" y="304" font-size="10" fill="#555" text-anchor="middle">60 MB</text>
<text x="10" y="322" font-size="11" fill="#222">对照：同一 CPU 后端上的延迟几乎不随字节变化（1.454 / 1.419 / 1.508 ms，三值版反而略慢）。</text>
</svg>
<div class="f21-note">看这张图要抓住的一点：字节从 55.886 MB 降到 30.065 MB（少 46%）在 CPU 上只换来 1.454 → 1.419 ms（1.02×）；真正的 1.9× 来自 int8 版本被编译器放到了 ANE 上（1.419 → 0.770 ms，1.84×）。"压缩后更快"主要是换了后端，而不是在同一后端上少搬了字节。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 放置与延迟（表 3，图 1） | M1，macOS 26.1，coremltools 9.0；CPU_ONLY / CPU_AND_NE / CPU_AND_GPU；10 × 1000 次与 3 × 250 次窗口 | 同家族的 fp16 导出 | q25-fp16 0/331 首选，1.454 / 1.458 / 3.256 ms；q25-int8 324/335，1.419 / 0.770 / 8.631 ms；q25-三值 324/335，1.508 / 0.638 / 16.255 ms；q50-fp16 380/387，2.787 / 2.079 / 5.071 ms；q50-三值 380/391，2.757 / 0.909 / 19.667 ms | 编码改变放置；稠密编码本身不决定放置 | 单会话；固定输入；允许回退；计划不等于执行 |
| 排除对照与空闲门控（§4） | 80 个窗口、57,500 次预测 | — | 30 个 CPU/GPU 排除窗口全部为 0；每个被接受的空闲门控的最后三个样本为 0；118 个等待样本中 28 个非零并保留 | 字节信号依赖 ANE 的允许；测量区间安静 | 不能排除只在测量窗口内活动的其它进程 |
| M3 能量（表 4） | 8 GB M3 MacBook Air，macOS 26.5.2，coremltools 9.0，2026-07-30，每格一次 | fp16 导出 | q25-fp16 0 mJ、1.125 ms；q25-int8 2200 mJ、0.645 ms；int8 CPU+ANE 2148 mJ、0.640 ms；CPU only 0 mJ、1.130 ms；CPU+GPU 0 mJ、3.760 ms | 第二块芯片上同方向的放置效应 | 无同步计数，不支持每次预测的能量比较 |
| 流量核算（表 5，图 2） | CPU_AND_NE 窗口；账面清单 $W_{\mathrm{accounted}}$ | 账面清单 | int8 28.463 MB/次（$R=0.947$，36.25 GB/s）；三值 11.134（1.041，17.31）；q50-fp16 102.795（1.005，48.00）；q50-三值 17.931（1.028，19.62）；每参数 1.019 对 2.009 字节 | 流量与显式清单可比；压缩部署与带宽收益相容 | 不证明每个权重只读一次；不定位展开步骤 |
| 匹配精度对照（表 6） | RMSNorm 与加法，fp16/fp32 中间量，$[1,2048]$ 输入，CPU_ONLY 与 CPU_AND_NE | fp16 中间量 | rmsnorm：7/7 对 0/8 资格；add：2/2 对 0/3；最大绝对误差 ≤ 0.002362，相对 L2 ≤ 0.000530；80 项检查通过 | fp32 中间量剥夺 ANE 资格 | 微型图仍可能首选 CPU；SDK 无原因字段 |
| 对 v1 的修正（§8） | — | v1 | 撤回"算术写法"归因与"0.77 倍名义宽度"常数；首选比例排除未分配节点 | v2 的解释取代 v1 | 旧字节日志无法追溯修正 |
| 早期导出计时（附录 A，表 7） | 12 个导出的 best-of-loop 计时 | — | q25-int8 包 28.2 MB，CPU+ANE 0.765 ms 对 CPU 1.350 ms；q25-fp16 56.0 MB，1.346 对 1.349 ms 等 | 方向与主实验一致 | 不与主实验合并；复现强度较弱 |

**公平性与口径分析。** 【推导】(0) 统计口径：每个报告延迟是"窗口中位数的中位数"，窗口范围只描述本次会话内的变化，不是跨会话的置信区间；表 3 的标题特别注明"请求的计算单元允许回退"。(1) 编码组使用分别训练的权重（表 1），因此比较的是"部署产物"而不是"同一组学习值的重新编码"；这更贴近实际部署，但精度与数值差异中混有训练随机性，论文用 cosine ≥ 0.999 的输出一致性来限制这一影响。(2) 延迟是窗口中位数的中位数，反映预热后的单 token 前向，不是生成吞吐；没有 KV cache，所以权重读取在每次前向中占很大比例，这放大了编码对流量与延迟的影响，长序列或带状态的生成可能给出不同图景。(3) 1.9× 的口径是跨后端的比较（§9），若在同一后端上比较，收益只有 1.02×。(4) 流量比值接近 1 是会计上的可比性，论文没有据此声称访问模式。(5) M3 每格一次、无同步计数，只是方向性证据。(6) 设备计划的首选数不是运行时间或算术量的比例（§3.2），q25-int8 有 11 个已分配算子不在 ANE 上，允许回退意味着部分算子可能在 CPU 上执行。(7) v2 的修正增强了可信度，但也说明 v1 的测量存在来源不清的问题，读者应以 v2 的同步测量为准。(8) 论文没有报告 M1 上 q25-int8 在 CPU_ONLY 下的字节（CPU_ONLY 不产生 ANE 流量），也没有 CPU 侧的内存流量计数，所以无法直接比较"CPU 执行 fp16"与"ANE 执行 int8"各自搬了多少字节。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：证据链是"计划 → 字节 → 排除对照"三者一致，再用 M3 能量做跨芯片复核；1.9× 的收益中约 1.84× 来自后端切换，压缩本身在 CPU 上只贡献约 1.02×。</div>

## 11. 局限性与反例

【原文与推导混合】**范围。** 一个 M1 会话、五个检查点、固定序列长度为 1 的输入；不覆盖长上下文、有状态生成、冷启动与持续热负载（§9）。**归因。** 计划描述编译器选择，计数器是系统级活动；排除对照与空闲门控加强了归因，但不能排除只在测量窗口内活动的其它进程；计数器不识别物理存储格式与单次权重访问（§9）。**放置原因未完全解释。** 为什么 q50-fp16 能上 ANE 而 q25-fp16 不能，只有"编译器代价模型"这一合理推测（§4）。**编码组的独立性。** 分别训练的权重使编码比较带有训练随机性。**M3 证据较弱。** 每格一次，没有同步计数。

**值得验证的反例一：更大的模型反而回退到 CPU。** 【假设】如果编译器的代价模型在某个尺寸上发生反转（例如压缩后的图触发了更多 CPU 回退算子），那么"压缩改变放置"的方向可能相反。验证方法：在同一架构上扫参数量与编码，记录首选算子比例与字节信号，观察是否存在放置随尺寸变化的交叉点；这正是论文 §4 说需要"经过验证的图切分成本与传输核算"才能推导的交叉点。

**值得验证的反例二：图优化 pass 插入 fp32 中间量。** 【原文，§6 + 假设】匹配对照已证明 fp32 中间量会剥夺资格。若某个为了数值稳定而在归一化后插入 fp32 cast 的 pass 看似无害，却可能把整段子图推回 CPU。验证方法：对同一模型开/关该 pass，比较 ANE 资格数与 CPU_AND_NE 延迟；论文在对照中禁用了可能把 fp32 悄悄降精度的转换 pass，说明相反方向的 pass 也存在。

**值得验证的反例三：带 KV cache 的自回归生成。** 【假设】一旦启用 KV cache，激活与状态读写在每次前向中的占比上升，权重字节的相对份额下降，压缩对流量的影响可能减弱；同时 ANE 上对状态更新的支持情况可能改变放置。验证方法：在相同模型上开启持久 KV cache，重复三种编码的测量。

## 12. 面向端侧 AI 编译器的工程迁移

**是否适合迁移。** 【推演】读者的场景是小算力 NPU 上的 CNN/AIISP/ViT 编译器：整网融合、图优化、行级 Tile、DDR 与片内 Buffer、跨算子调度、计算与搬运流水线。本文没有可搬入编译器的算法，但它直接影响两个设计决策：编译器如何根据权重编码与算子 dtype 选择后端与放置，以及我们如何验收"模型确实在 NPU 上运行、并且流量符合预期"。它与第 20 篇的"厂商 NPU 拥有量化"互为补充：第 20 篇说明厂商工具链决定数值（尺度来源、再量化位置），本篇说明厂商编译器决定放置（哪些算子、哪种编码能上加速器），两者都要求把后端选择、延迟与流量放在一起测量。

| 论文机制 / 发现 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 编码改变放置（§4） | 量化后的图在 NPU 上的覆盖范围与 fp16 不同，可能出现"量化后反而回退 CPU"或相反的情况 | 把权重编码当作放置的输入变量，而不是只当作压缩手段 | ANE 允许 CPU 回退；我们的 NPU 编译器同样有算子级回退 | 为每种编码记录 NPU 资格数、首选数与实际执行证据 | 首选算子比例、回退算子数、端到端延迟 |
| 三条证据判定后端（§3.2–§3.4） | 只看编译日志或只看计时无法确认子图确实在 NPU 上运行 | 编译器计划 + 硬件计数器 + 计算单元排除对照三者一致 | 端侧 NPU 的计数器可能是 DMA 字节、AIC 利用率等，需要校验通道与单位 | 为设备推理加上"禁止 NPU"的对照配置，并采集 DDR 读写计数 | 允许/禁止 NPU 时的计数差与延迟差 |
| 中间精度资格效应（§6） | 图优化 pass 插入的 fp32 中间量可能让算子失去 NPU 资格 | 用匹配精度对照区分"算术写法"与"dtype"两个因素 | 不同 NPU 对 dtype 的支持矩阵不同 | 为关键算子建立 dtype 资格表，并在 pass 中检查中间 dtype | 资格数变化、延迟变化、数值误差 |
| 混合宽度清单 $W_{\mathrm{accounted}}$（§5） | 部分量化的模型其 DDR 流量预算难以估计 | 量化部分按实际位宽、未量化部分按 fp16 计字节 | 片上还有 Tile 级复用与 Buffer，不能直接等同于 DDR 流量 | 把清单与 Tile 级的权重读取次数相乘，估计 DDR 字节 | 估计字节与实测 DMA 字节的比值 |
| 解码开销随编码变化（§6.3，【推演】） | 更窄的量化并不等比例地降低延迟 | 在性能模型中加入与编码相关的解码速率 $R_{\mathrm{dec}}(b)$ | NPU 的解压单元或向量单元的处理方式不同 | 为 int8/int4 测量权重解码吞吐 | 每编码的有效 GB/s、每权重延迟 |
| GPU 路径随压缩变慢（表 3） | 回退到 GPU/CPU 的子图在压缩模型上可能更慢 | 为回退路径单独测量，而不是假设回退无害 | — | 在编译器中按编码选择回退路径的精度 | 回退子图延迟比 |
| 对 v1 的修正（§8） | 字节与比例口径不一致导致错误结论 | 所有字节数追溯到通道、单位、时间窗口 | — | 在测量脚本中记录通道来源与单位校验 | 可追溯的测量记录 |

**关于融合与调度专项分析。** 本节不适用（融合与调度策略部分）：本文没有融合断点、Tile 高度、Buffer 分配或流水线策略。与融合相关的只有一点：编译器的图切分与算子设备选择（§4 提到的代价模型）决定了哪些子图落在 ANE，而我们的编译器在做整网融合时也面临"融合后的算子是否仍具备 NPU 资格"的同类问题。

**【推演】编码相关的后端选择建模。** 固定参数：每种后端对每种 dtype 的资格矩阵、每种编码的解码速率、各后端的带宽与算力、启动与传输开销；决策变量：权重编码、算子设备分配、融合边界；约束：算子资格、数值误差上限、片内 Buffer；目标：最小化端到端延迟（目标 A）与最小化 DDR 读写字节（目标 B）。状态必须包含每个算子的实际执行设备与每种编码的实际字节数，否则无法把延迟差异归因。小规模图可以穷举"编码 × 设备分配"并与计数器对照得到 oracle；整网则用资格表剪枝，并对回退子图单独核算。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：同一个 fp16 模型在"允许 NPU"与"禁止 NPU"两种配置下运行，采集硬件计数器与延迟 | CPU 执行 | 计数差、延迟差、回退算子数 | 两种配置的差异可重复，并能指出哪些算子回退 |
| E1 | 最小子图：一个卷积或矩阵乘分别以 fp16 与 int8 编码导出，检查 NPU 资格与首选 | fp16 编码 | 资格数、首选数、计数、延迟 | 编码改变资格或延迟时能用计数器证实 |
| E2 | 中间精度对照：对归一化或 softmax 后的子图分别保留 fp16 与插入 fp32 中间量 | fp16 中间量 | 资格数变化、数值误差、延迟 | 能复现"fp32 中间量使算子失去资格"或证明本平台不受影响 |
| E3 | 整网：CNN/AIISP/ViT 各一个模型，三种编码，允许/禁止 NPU | fp16 + 允许 NPU | 延迟、DDR 字节、输出一致性、回退比例 | 延迟与字节的差异可归因到后端选择或解码开销 |

**E1 的具体设计。** 输入：单个 $1\times1$ 卷积或线性层（示例形状 $[1,2048]\times[2048,2048]$），fp16 与 int8 两种导出。硬件：开发主机 + 目标 NPU 设备。变量：编码、是否允许 NPU。采样：每个配置 10 个窗口。预期现象：int8 导出的首选数与 fp16 不同，允许 NPU 时计数器有信号、禁止时为零。失败判据：编码变化不影响任何指标，说明本编译器的放置与编码无关（此时应转向 E2 的 dtype 对照）。下一步排查：检查编译日志中的回退原因。

**一天内可验证与长期投入。** 一天内：用现有模型做 E0，确认"禁止 NPU"的对照配置可用并采集到计数差；用 §6.2 的公式为现有量化模型算出账面清单并与文件大小对照。长期：为算子建立 dtype 资格表；为编码相关的解码速率建立测量；把放置证据（计划、计数、排除对照）纳入版本回归。

## 14. 论文总结与知识卡片

**一句话思想**：权重编码不仅改变模型大小，还可能改变执行后端；压缩的加速比必须拆成"同一后端上的搬运收益"与"后端切换的收益"两部分来读。

**核心问题**：在同一部署栈上，稠密与压缩导出是否使用同一后端，延迟与内存流量的关系是什么。

**关键公式**：$W_{\mathrm{accounted}}=Qb/8+2(P-Q)$；$\text{bytes per prediction}=[(\mathrm{RD}_B-\mathrm{RD}_A)+(\mathrm{WR}_B-\mathrm{WR}_A)]/N$；【推演】$T\approx\max(W/BW,\;Q/R_{\mathrm{dec}}(b),\;F/P)$。

**核心方法**：编译器设备计划的资格/首选分类；同步字节窗口与空闲门控；三种计算单元设置的排除对照；混合宽度清单；匹配中间精度对照。

**收益机制**：本文不提供加速，其价值在于避免把后端切换的收益误记为压缩收益，并提供可复用的后端判定协议。

**局限性**：单会话、固定输入、无 KV cache、计数器系统级、放置原因未完全解释、M3 证据较弱。

**工程迁移价值与下一步实验**：把编码与 dtype 纳入后端选择的输入，用"计划 + 计数 + 排除对照"验收放置；先做 E0/E1。

**可迁移的设计原则**：
1. **先确认在哪运行，再比较快慢**：任何跨编码、跨精度的延迟比较都要先证明后端一致，否则收益归因错误。
2. **意图、活动、归因三者缺一不可**：编译器计划给意图，计数器给活动，排除对照给归因。
3. **字节核算要能追溯**：通道、单位、时间窗口和混合宽度清单缺一不可，v1 的 0.77 倍常数就是反例。
4. **dtype 是放置的一部分**：中间精度不只是数值问题，它会改变算子的设备资格。

## 15. 学习效果测试

1. （概念选择）论文判定 q25-fp16 在 CPU 上执行的主要依据是：A. 文件较大；B. 0/331 个 ANE 首选算子、ANE 流量为零且允许/禁止 ANE 延迟几乎相同；C. fp16 不支持 ANE；D. 转换时有警告。
2. （概念选择）q50-fp16 也产生 ANE 流量，这一结果说明：A. 压缩是上 ANE 的必要条件；B. 稠密编码本身不决定放置；C. fp16 比 int8 更快；D. 计划不可信。
3. （概念选择）v2 撤回的两项 v1 解释是：A. 1.9× 加速与 M3 结果；B. 归一化资格差异归因于算术写法，以及 0.77 倍名义宽度常数；C. 三条证据协议与混合宽度清单；D. 空闲门控与排除对照。
4. （公式推导）某模型 $P=12.0$M、$Q=10.5$M，分别计算 fp16、int8、二比特三种编码的 $W_{\mathrm{accounted}}$，并求 int8 相对 fp16 节省的百分比。
5. （公式推导）某模型在 CPU_AND_NE 下测得每次预测 44.0 MB，其账面清单为 42.0 MB，求比值 $R$；若延迟为 1.0 ms，按每次预测计算有效带宽。
6. （算法手推）给定某模型的首选算子为 200/210，CPU_ONLY 与 CPU_AND_NE 延迟为 3.0 与 1.5 ms，CPU_AND_NE 字节为 50 MB/次，CPU_AND_GPU 排除窗口字节为 0。请按三条证据写出判定过程与结论。
7. （算法手推）对 q25 家族，已知 fp16 的 CPU_ONLY 延迟 1.454 ms、int8 的 CPU_ONLY 与 CPU_AND_NE 延迟 1.419 与 0.770 ms，请把 1.9× 分解为"同后端编码变化"与"同编码后端变化"两个因子。
8. （工程设计）为你的 NPU 编译器设计一个"模型是否在 NPU 上执行"的回归检查，说明需要采集哪些计数器、如何设置排除对照与空闲门控。
9. （工程设计）某 ViT 在量化后整网延迟反而变长，请按本文与第 20 篇的思路列出三个可能的原因及对应的验证实验。
10. （反例分析）某团队在启用 KV cache 后发现 int8 与 fp16 的延迟差异缩小。请解释为什么这与本文的结论不矛盾，并设计实验确认原因。

## 16. 后续阅读建议

**前置阅读**：Bryngelson，Apple Neural Engine: Architecture, Programming, and Performance（arXiv:2606.22283），本文引用其 fp16 激活约束（表 17.1）与 int8 展开路径（第 7 章）；Apple Machine Learning Research，Deploying transformers on the Apple Neural Engine（2022）与 Deploying attention-based vision transformers to Apple Neural Engine（2024），布局与算子选择；Apple Core ML tools 的模型优化概览（论文引用 [Apple, 2026]，链接见论文参考文献）。

**直接相关论文**：Bryngelson，ANEForge（arXiv:2606.17090）；Kumaresan 的 Orion 工作（arXiv:2603.06728）；Benazir 与 Lin，Efficient Mixture-of-Experts LLM Inference with Apple Silicon NPUs（arXiv:2604.18788）；Amini 等，LFM2 Technical Report（arXiv:2511.23404），本文模型的架构来源；Ma 等，BitNet b1.58（arXiv:2402.17764），三值权重的动机；Ainslie 等，GQA（arXiv:2305.13245）；Su 等，RoFormer（arXiv:2104.09864）；Zhang 与 Sennrich，Root Mean Square Layer Normalization（arXiv:1910.07467）。

**方法学相关**：Zhang 等，nn-Meter（论文引用 [Zhang et al., 2021]，链接为 microsoft/nn-Meter），用微基准检测运行时 kernel；Hohman 等，Talaria（arXiv:2404.03085），交互式成本评估；Qin 等，MobileNetV4（arXiv:2404.10518）；Kodavanti 等，EdgeDiT（arXiv:2603.28405）。

**推荐顺序与理由**：先读本文 §3–§5 理解三条证据协议；再读 Bryngelson 的专著相关章节，了解 ANE 的 fp16 约束与 int8 展开路径，以理解"放置为什么随编码变化"的可能机制；然后读本系列第 20 篇，对照"厂商拥有量化"与"厂商编译器决定放置"两个视角；最后读 ANEMLL 与社区参考资料，了解实际部署流水线中如何判断模型是否使用 ANE。

## 17. 参考资料

- 原文：[How Weight Encoding Affects Language Model Placement and Performance on the Apple Neural Engine](https://arxiv.org/abs/2608.22110)，arXiv:2608.22110v2，2026-09-23。
- 论文引用的工具与社区资料：[ANEMLL](https://github.com/anemll/anemll)；[hollance/neural-engine（是否使用 ANE 的判断）](https://github.com/hollance/neural-engine/blob/master/docs/is-model-using-ane.md)；[smpanaro/more-ane-transformers](https://github.com/smpanaro/more-ane-transformers)；[microsoft/nn-Meter](https://github.com/microsoft/nn-Meter)；[Apple Core ML 模型优化概览](https://apple.github.io/coremltools/docs-guides/source/opt-overview.html)；[Deploying transformers on the Apple Neural Engine](https://machinelearning.apple.com/research/neural-engine-transformers)；[Deploying attention-based vision transformers to Apple Neural Engine](https://machinelearning.apple.com/research/vision-transformers)（链接均来自论文参考文献）。

<!-- 事实核对记录
- 覆盖范围：arXiv HTML v2（2608.22110v2，cs.LG，2026-09-23），正文 §1–§10、附录 A（表 7）、参考文献；未读取复现产物；论文正文未给出复现仓库 URL。
- 已核对：表 1（三类对照）、§3.1（架构与训练配置）、表 2（参数量与账面清单，本文按 W=Qb/8+2(P−Q) 重算一致）、§3.2（导出细节与软件版本）、§3.3（三种设置、预热、窗口、cosine）、§3.4（计数器、空闲门控、headline 与 headline_isolated）、表 3、§4 的 80 窗口/57,500 次/30 窗口/118 与 28 样本、表 4、§5 公式与每参数字节数、表 5、表 6、§7 流程、§8 修正、§9 局限、表 7。
- 论文未给出：复现仓库 URL、未量化 2.122M 参数的组成、放置差异的确切原因、解码开销测量、CPU 侧流量计数、FLOPs。
- 本文自造并已标注【推演】/【假设】：§6.3 解码开销模型与按每次预测计算的 GB/s、§9 的 1.9× 分解与理想搬运时间、§11 的三个反例、§12 的迁移表与建模思路、§13 的形状示例。
- 注意：1.9× 为 q25-fp16 的 CPU 延迟（1.454 ms）与 q25-int8 的 CPU+ANE 延迟（0.770 ms）之比，精确值 1.89；q25-int8 自身的 CPU 延迟为 1.419 ms。
-->
