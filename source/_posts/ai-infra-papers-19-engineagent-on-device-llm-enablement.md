---
title: AI Infra 论文精读（19）：EngineAgent——用 Agent 自动完成端侧 LLM 引擎的模型适配
date: 2026-12-23 18:00:00
categories: [论文精读, LLM on NPU]
tags: [论文精读, ai-infra-papers, AI-Infra, LLM, NPU, 端侧, Compiler, 推理]
math: true
mermaid: true
---

> 论文：EngineAgent: Agentizing On-Device LLM Inference Engines with Inference Stack Hierarchy Awareness and Hardware Abilities（Zhengxiang Huang、Yujie Sun、Shengheng Chen、Zhaode Wang、Chaoyue Niu（通讯作者）、Zeyu Zhao、Chengfei Lv、Fan Wu、Guihai Chen；上海交通大学 & 阿里巴巴集团；arXiv 2026-11，cs.OS）· [arXiv:2611.14356](https://arxiv.org/abs/2611.14356) · 代码：论文未给出公开仓库链接 · 本文约 1.5 万字，阅读约 38 分钟。覆盖范围：arXiv 全文 v1（HTML 版正文 §1–§7 及参考文献；该版本没有附录）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | EngineAgent: Agentizing On-Device LLM Inference Engines with Inference Stack Hierarchy Awareness and Hardware Abilities |
| 作者与机构 | Zhengxiang Huang、Yujie Sun、Shengheng Chen、Chaoyue Niu（通讯）、Zeyu Zhao、Fan Wu、Guihai Chen（上海交通大学）；Zhaode Wang、Chengfei Lv（阿里巴巴集团）【原文，作者栏】 |
| 发表时间、会议或期刊 | arXiv:2611.14356v1，2026-11-10，cs.OS；HTML 页面上 Conference 与 DOI 字段为空，即尚无会议信息【原文，页眉】 |
| 原文与官方代码链接 | [arXiv:2611.14356](https://arxiv.org/abs/2611.14356)；论文正文与参考文献中均未给出 EngineAgent 自身的代码仓库 |
| 研究领域 | 端侧 LLM 推理引擎的模型适配（model enablement）自动化；面向系统的 Coding Agent |
| 研究对象及硬件平台 | 四个引擎–后端对：MNN–CPU、llama.cpp–Vulkan、MLC-LLM–OpenCL、ExecuTorch–QNN；覆盖手机 CPU、GPU、NPU |
| 阅读难度与前置知识 | 中等。需要了解推理引擎"导出 + 运行时"两阶段结构、计算图 IR、算子注册与后端分发的概念；不需要高深数学 |
| 复现条件 | 需要一部可通过 ADB 调试的 Android 手机、四个引擎的快照、三个目标模型权重、DeepSeek-V4-Flash / GPT-5.6 Sol 的 API；论文没有公开 prompt、索引结构文件或评测脚本，完全复现的难度很高【推导】 |

**一句话总结**：把"让端侧推理引擎支持一个新模型"看作一个跨抽象层的软件工程任务，事先用 Agent 为引擎建好**九层抽象层级索引**和**经真机验证过的构建–调试技能**，新模型到来后由 builder、debugger、auditor 三个 Agent 在索引引导下逐层修改、逐层验收，最后以真机运行的 logit 与 PyTorch 参考结果对齐作为成功标准。

**原来有什么问题？** 端侧 LLM 引擎夹在快速演化的模型架构和碎片化的移动硬件之间，每支持一个新模型都要同时改转换器、建图、算子和硬件后端，例如在 MNN 中支持 Qwen3.5-2B 改动了 42 个文件、超过 4.2K 行（§1）。**作者发现了什么？** 现有 Coding Agent 的失败集中在两类：只改了局部代码而漏掉跨层依赖（例如加了算子定义却没实现硬件 kernel），以及在主机侧取得进展后无法完成真机验证（§3.1，18 个动机实验里只有 1 个成功）。**提出了什么？** EngineAgent：模型无关的层级索引 + 硬件感知的验证调试技能 + 模型相关的 builder–debugger–auditor 主循环（§4）。**效果如何？** 12 个任务上端到端成功 9/12（75%），最强基线 Codex 为 4/12（33.3%），同时平均耗时和 API 成本更低（表 3）。**有哪些限制？** 样本只有 12 个任务且每任务似乎只跑一次，logit 一致性的容差没有给出，成功只要求正确性而不要求性能，预先构建的索引与技能依赖引擎已有可用模型。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：这篇论文的价值不在于某个算子或调度算法，而在于把"引擎适配"这个模糊的工程活动拆成了<b>可索引的层级</b>和<b>可预验证的流程</b>，从而让 Agent 的探索从"在整个仓库里找"变成"在某一层里找"。</div>

**全文阅读地图**：背景（§1–§2，两阶段三层级引擎结构与维护者的工作流）→ 瓶颈（§3.1，Agent 失败的两类模式）→ 核心洞察（§3.2，需要层级感知的理解和硬件感知的调试）→ 算法（§4.2 索引构建、§4.3 技能构建、§4.4 主循环）→ 实验（§5，12 任务基准、分阶段成功率、成本与消融）→ 局限（§7 结论之外由本文补充）。

## 3. 背景知识与技术演进

### 3.1 技术演进的五个问题

**1. 最原始的方案是什么？为什么当时采用它？** 【原文，§1、§2.2】最初是维护者手工适配：读懂新模型的结构，判断它对应引擎的哪一层、哪个模块，修改导出路径与运行时，适配算子或 kernel，再在目标后端上验证。在模型架构更新慢、引擎数量少的时候，这种方式成本可控，而且维护者对引擎的层级有完整的心智模型。

**2. 传统方案的计算流程、数据流和复杂度是什么？** 【原文，§2.1】端侧 LLM 引擎（MNN、ExecuTorch、llama.cpp、MLC-LLM）共享一个两阶段结构：离线的主机侧**导出阶段**（converter / compiler）和在线的设备侧**执行阶段**（runtime）。两个阶段又都经过三个抽象层级：输入级（chat 模板和分词器）、图级（计算图及其 IR）、算子级（后端 kernel 与硬件映射）。导出阶段自顶向下：输入级导出 chat 模板和多模态分词器并打包；图级把 PyTorch 层映射到引擎原生 IR 节点，并做量化、权重打包、布局重排、算子融合；算子级把每个 IR 节点 lower 并链接到后端算子库里的硬件 kernel。执行阶段加载产物、做输入预处理和分词，然后逐节点遍历图并分发到算子实现。某些引擎–硬件对把准备推迟到运行时的 JIT 编译（如 MNN 面向移动 GPU 的 OpenCL 后端），但 JIT 流程与离线流程逐层对应。适配工作量大致与"新特性数 × 需要改动的层数 × 后端数"成正比：CPU 后端可以直接用 C/C++ 或汇编实现新算子，Vulkan GPU 需要专门的 compute shader、SPIR-V 编译和后端分发逻辑，NPU 则需要图重写、加速器特定的 lowering 和厂商编译（§1）。

**3. 当规模扩大或硬件变化时出现什么瓶颈？** 【原文，§1，表 1】模型侧，轻量级模型世代间隔缩短到数周甚至数月：Gemma 3 到 Gemma 3n 约 4 个月，MiniCPM-V 4.0 到 4.5 只有 24 天；并且每一代都引入新模块——Qwen3.5 引入与常规注意力交错的 GatedDeltaNet 线性注意力，Gemma4 引入滑动窗口/全局混合注意力、proportional RoPE（p-RoPE）、统一的 key/value、共享 KV cache 和 Per-Layer Embeddings，MiniCPM-V 4.6 引入带窗口注意力的 vit_merger、ViT 内部早期压缩和混合 4×/16× 视觉 token 压缩。硬件侧，ARM CPU、移动 GPU、Qualcomm Hexagon NPU、MediaTek APU、Apple Neural Engine 在编程语言、张量布局、编译流程和运行时语义上差异很大。结果就是表 1 所示：4 个引擎里有 2 个不支持 Gemma4-E2B-it，3 个不支持 MiniCPM-V 4.6；即使支持也常常只覆盖部分后端或模态（如仅 CPU 或仅文本），首次适配最长可在模型发布后 30 天（ExecuTorch 支持 Qwen3.5-2B 的 CPU 文本路径）。

**4. 之前的改进方案解决了什么，又遗留了什么问题？** 【原文，§2.3、§6】有三类改进。第一类是通用端到端 Coding Agent（CodeAgent、SWE-Agent、OpenHands、OpenCode、Codex），它们提供仓库导航、代码修改、执行与迭代反馈的完整流程，但把仓库当作文件、函数、符号和 AST 依赖的集合。第二类是代码分析工具与 Agent（CodeGraph、LocAgent、CodePlan、AutoCodeRover），改进了仓库表示、修改定位和编辑计划，但知识仍围绕代码结构组织，没有显式建模这些实体对应引擎的哪一层。第三类是调试 Agent（AgenTracer、AgentDebug），能归因失败并给出修复建议，但主要面向 Agent 轨迹或主机侧程序反馈。遗留问题正是本文的两个挑战：跨层的修改范围无法从代码结构推断；主机–设备、跨语言、跨编译的验证路径不稳定。作者在 §3.1 的动机实验里给出了量化证据：6 个 Agent × 3 个引擎–后端对，共 18 个用例，只有 1 个（OpenCode 在 MNN–CPU 上）端到端成功，而 MNN–CPU 恰好是 lowering 和编译链路最简单的一对。

**5. 本文处于技术演进的哪个位置？** 【原文，§1 贡献列表】本文第一个把"端侧 LLM 引擎的模型适配"定义为一个独立的、跨层的软件工程任务，并给出两个关键挑战的刻画；在设计上，它站在"通用 Coding Agent + 代码图"的肩膀上，补上了两块缺失的知识：引擎层级语义，以及经过验证的主机–设备工作流。

### 3.2 关键前置概念

**端侧 LLM 推理引擎的两阶段三层级结构。** 定义：导出阶段把训练框架模型变成引擎产物，执行阶段在设备上加载并运行该产物；两者都经过输入级、图级、算子级。直观理解：导出阶段像"把一本书翻译成方言并排版"，执行阶段像"照着排好版的书朗读"，两个阶段看到的章节结构是一样的。最小例子：一个新的 chat 模板标记 `<|im_start|>` 属于输入级；一个新的视觉张量形状约定属于图级；一个新的 FusedLinearAttention 算子属于算子级，需要 lower 到 CPUFusedLinearAttention 及其 ARM64 NEON 实现（§2.2，图 3(a)）。与本文的关系：这个共享结构是九层层级定义的来源，也是索引能够跨引擎泛化的原因。

**模型适配（model enablement）。** 定义：让一个此前不支持的模型在指定引擎–后端对上正确运行的全过程，包括理解引擎、把新特性映射到各层修改、以及在主机–设备之间反复"构建–验证–调试"（§2.2）。它与"算子开发"的区别在于范围：算子开发通常只涉及算子级，而模型适配可能同时涉及 chat 模板、张量契约、模块映射、权重共享和 kernel。

**CodeGraph。** 【原文，§4.2，图 5】定义：一种与语言无关的规范图，节点是文件和符号，边是带类型的静态关系（import、call、reference、instantiation）。直观理解：它回答"谁调用谁"，但不回答"这个函数在引擎里承担什么职责"。最小例子：MNN 的 CodeGraph 里，算子包装层的 `Attention` 与 lower 后的 `Fuse attention` 之间有一条边，但这条边只说明它们有静态关系，不说明二者属于同一抽象层的上下游。与本文的关系：CodeGraph 是 EngineAgent 索引的底座，本文在其上做"语义提升"（semantic lifting）。

**层与层实例化（layer instantiation）。** 【原文，§4.2】定义：本文把三个层级细分为九层 L1–L9；同一层在不同模态或不同后端下有一份或多份实现，称为层实例化。直观理解：层是"职责"，实例化是"这份职责在不同硬件上的具体做法"。最小例子：MNN 的 L8 在执行阶段分为 CPU、Vulkan、OpenCL、QNN 四个实例化子图（图 7）。与本文的关系：builder 按实例化决定改哪条代码路径，auditor 按实例化选择单元测试。

**builder / debugger / auditor 三角色。** 【原文，§4.1、§4.4】builder 负责实现，debugger 在失败或阻塞时提供诊断证据和恢复建议，auditor 作为红队独立检查实现的完整性与正确性。直观理解：这是"施工方—检修方—监理方"的分工，其中监理方必须能执行检查而不是只读代码。

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 维护者手工适配（§2.2） | 人工把新特性映射到各层并迭代验证 | 心智模型完整、可处理任意复杂情况 | 高度依赖专家，耗时可达 30 天（表 1） | 把层级知识和验证流程沉淀为可复用的 Agent 基础设施 |
| 通用 Coding Agent（SWE-Agent、OpenHands、OpenCode、Codex） | 仓库导航 + 修改 + 执行反馈 | 通用、无需领域知识 | 代码结构中心的认知，漏跨层修改；主机中心的验证（§3.1） | 提供层级索引与硬件感知技能 |
| 代码分析类 Agent（CodeGraph、LocAgent、CodePlan、AutoCodeRover） | 用图或计划改进定位 | 主机侧多模态成功率有提升（表 4，2/12→4/12） | 不建模引擎抽象层，设备侧仍为 1/12 | 把代码图按引擎层级重组为语义子图 |
| 调试 Agent（AgenTracer、AgentDebug） | 失败归因与修复建议 | 改善失败分析 | 面向 Agent 轨迹或主机侧反馈 | 用已支持模型预先验证主机–设备调试流程 |
| **EngineAgent（本文）** | 层级索引 + 硬件感知技能 + 多 Agent 主循环 | 9/12 成功，时间与成本更低（表 3） | 12 任务、单次运行、容差未公开、不检查性能 | — |

## 4. 问题定义与瓶颈分析

### 4.1 输入、输出、目标与约束

【原文，§5.1、§5.2】**输入**：一个引擎仓库快照、目标模型检查点、后端配置和验证脚本；对 EngineAgent 而言还有预先构建的层级索引与技能。**输出**：修改后的引擎，使其通过三项检查——主机编译通过、设备上无错误执行完成、输出 logit 与主机侧 PyTorch 参考一致。**目标**：最大化端到端成功率，同时缩短平均墙钟时间、降低模型 API 成本。**硬约束**：Agent 不能访问未来提交，也不能搜索快照之后的实现；每次运行上限 5 小时，超时按 5 小时计时。**假设**：目标模型在快照之前未被支持（若是已支持的，则回退到支持提交之前的那次提交），引擎在快照上至少有一个已支持的模型可用于预验证技能。

需要区分三类量：优化目标是成功率；编译、执行、logit 对齐是硬约束（不满足即失败）；时间和费用是评价指标。论文没有把推理延迟或吞吐列为验收条件，所以"成功"只代表正确性，不代表性能（详见 §11）。

### 4.2 根因与表面现象

【原文，§3.1，表 2】现有 Agent 的失败表面上有三种：缺失实现（Missing implementation，发生在规划或实现阶段）、过早接受（Premature acceptance，发生在验证阶段）、后端失败（Backend failure，发生在后端集成阶段）。作者归纳出两个反复出现的模式，也就是两个根因：

**根因一：把代码结构当作引擎层级。** Agent 会沿着局部依赖找到"看起来相关"的代码并修改它，但一个新特性需要的完整修改范围往往跨越语义上耦合、结构上相距很远的层。论文给出的实例：CodePlan 在 MNN–CPU 上修改了模型相关配置路径，却漏掉了依赖它的视觉与运行时实现；SWE-Agent 修改了模型组件，却没有把改动传播到导出路径和执行路径（表 2）。§1 用一句话点出了这类问题的最小反例："添加了算子定义，却没有实现它的硬件 kernel"。

**【推演】这个反例为什么在代码图上很难被发现**：算子注册通常是通过字符串名或注册宏完成的，算子包装层（L8）里的 `REGISTER_OP("Foo", ...)` 与 kernel 层（L9）里的 `FooKernel::forward` 之间往往没有直接的调用边，只有运行时通过名字查找产生的间接依赖。CodeGraph 的 import、call、reference、instantiation 这四类静态关系（§4.2）对这种"名字耦合"是不敏感的，于是 L8 的修改在代码图上看起来是自洽的，而缺失的 L9 实现不会被任何一条边提示。

**根因二：验证路径本身不稳定。** 在启用一个尚未支持的模型时，Agent 既要解决模型适配问题，又要摸索不确定的构建、部署和验证流程，两者叠加使失败难以归因（§3.2，Insight 2）。论文的实例：OpenCode 和 OpenHands 在 llama.cpp–Vulkan 上完成了主机侧适配，却没能建立完整的 Vulkan 执行流程；Codex 在 MNN–CPU 上构建未完成就停止，跳过了设备验证（表 2）。

**【推导】为什么不能用"主机侧多跑几轮单测"来替代真机验证**：表 4 显示，给 OpenCode 加上 CodeGraph 和 AgenTracer 之后，主机侧多模态成功率从 2/12 提升到 4/12，但设备侧仍为 1/12。这说明主机侧理解的增强并不能转化为设备侧成功，瓶颈不在"看懂代码"，而在"把二进制部署到手机并拿回可信的运行结果"这一段。

### 4.3 一个定量例子

【原文，§5.4】ExecuTorch–QNN 上启用 MiniCPM-V 4.6 的案例说明了迭代成本的影响：所有基线都在导出阶段失败，它们反复修改和调试图与算子导出路径，但最终超时，原因是"每一轮迭代都要承受离线 QNN 准备的高延迟"。EngineAgent 则借助层级索引直接定位到 Python 导出器中需要为新引入的 window-attention vit_merger 修改的位置，两次尝试内完成导出。这个例子说明：当单轮验证代价很高时，"少走弯路"（缩小搜索范围）比"走得快"（更快的模型）更重要，这也是层级索引的主要收益来源。

## 5. 核心洞察与创新点

### 5.1 两条洞察与三项设计

【原文，§3.2、§4】Insight 1：模型适配 Agent 需要层级感知的引擎理解；Insight 2：需要硬件感知的调试能力，而且验证流程应当**在模型到来之前**用已支持的模型预先构建并验证。对应三项设计：模型无关的层级感知引擎索引（§4.2）、可复用的构建–验证–调试技能（§4.3）、模型相关的 builder–debugger–auditor 主循环（§4.4）。图 4 把整体流程概括为两个阶段：先做引擎相关的知识构建，再做模型相关的适配与验证。

### 5.2 逐项分析

**创新一：九层层级索引。** 【原文，§4.2】作者观察到，引擎的层级角色无法从代码结构看出，但可以被显式定义。具体做法是把三个层级细分为九层：输入级的 L1 chat 模板与分词、L2 多模态预处理；图级的 L3 模型配置、L4 I/O 张量契约、L5 模块映射、L6 权重共享与 KV 共享；算子级的 L7 注意力与 KV cache、L8 算子包装、L9 算子 kernel。离线导出阶段包含 L1–L8，执行阶段包含 L1–L9（多出的 L9 是硬件特定 kernel）。模型相关层 L3/L4 区分文本骨干与多模态实例化，后端相关层（离线 L7–L8 与运行时 L7–L9）按 CPU、Vulkan、OpenCL、QNN 分别实例化。构建时，索引 Agent 先把原始 CodeGraph 切成导出与执行两个子图，再逐层构建子图：依据预定义的层级知识和仓库证据选择代表性代码实体作为种子，沿 CodeGraph 关系扩展并纳入有额外证据支持的实体；语义归属与静态关系检查分开进行；构建后自审，并由一个只读的 auditor 验证子图的完整性与依据（grounding）。它改变的是传统流程中"定位修改范围"这一步：从"按文件/符号的局部依赖"变为"按层职责和跨层依赖"。收益来自减少无效探索：消融中去掉索引后，平均探索轮数从 42 增加到 271，成功率从 9/12 降到 3/12（§5.6，图 12）。代价是每个引擎快照需要 0.66–1.25 美元的一次性构建成本（表 5）。如果去掉这一创新，Agent 回到"局部依赖驱动的修改"，缺失实现和图级失败重新出现。

**创新二：预先验证的硬件感知技能。** 【原文，§4.3】作者观察到，构建、部署、测试和调试流程虽然因引擎和后端而异，但**与具体模型无关**，因此可以用已支持的模型提前打通。具体包括三类产物：构建技能（把散落在文档、构建脚本和仓库说明中的信息整理成两条可执行工作流——模型转换/导出，以及运行器的构建与部署，并用真实设备导出并运行一个已支持模型来验证）；按层和实例化组织的单元测试（导出阶段按 L1–L8 顺序、执行阶段按 L1–L9 顺序，围绕每层可观察的输入/输出契约构建，形成一条渐进验证链，使失败能被定位到最早违反契约的那一层，而不是只在端到端运行时才被观察到）；few-shot 调试技能（把成功的诊断过程、特征性失败症状和对应的恢复动作按抽象层和后端记录下来）。它改变的是"验证"这一步：从"每次适配时现摸一条验证路径"变为"使用一条已验证的路径"。收益来自减少构建与调试失败：消融中去掉技能后，编译/调试失败从 11 次增加到 83 次，成功率降到 5/12（§5.6）。代价是每个引擎 1.83–2.68 美元的构建成本（表 5），以及引擎变更时需要有选择地重新验证。

**创新三：builder–debugger–auditor 主循环与规则验证器。** 【原文，§4.4】builder 先把新模型与预构建阶段得到的已支持模型集合做差异分析，找出最相近的参考模型，把架构差异映射到层级索引上得到逐层修改计划，然后按层顺序实现；每层完成后取回该层的层级知识、构建技能、单元测试和 few-shot 调试技能进行自验证。auditor 在每层完成后执行对应的预构建单元测试，失败时返回最早失败的层和设备侧证据；全部通过后进行覆盖导出、部署和设备执行的端到端验证。debugger 在失败或阻塞时介入，根据当前层、后端、执行日志和验证结果检索调试技能，必要时复现工作流，给出针对性的诊断证据。最后由一个**基于规则的非 Agent 验证器**把输出 logit 与主机侧 PyTorch 参考比较，偏差超过预设数值容差则拒绝。这个设计的核心不是多 Agent 本身（生成者–审查者是已有模式），而是把"验收"做成了可执行检查，并由独立角色执行，直接针对"过早接受"这类失败。

**哪些是真正的新思想，哪些是组合与工程贡献**：【推导】九层层级本身是对 §2.1 共享结构的细化，属于领域建模贡献；在 CodeGraph 上做语义提升属于已有组件的组合；"用已支持模型预先验证调试流程，从而把不确定的验证路径与模型适配解耦"是本文最值得迁移的新思想；builder–auditor 分工和基于规则的最终验证属于工程实现贡献。

| 对比项 | 传统 Coding Agent 流程 | EngineAgent 流程 |
|---|---|---|
| 知识来源 | 文件、符号、AST/依赖关系（§2.3） | 九层层级索引 + 跨层依赖（§4.2） |
| 修改范围的确定 | 沿局部代码依赖扩展 | 差异分析 → 映射到层 → 逐层计划（§4.4） |
| 验证路径 | 适配过程中现摸 | 事先用已支持模型验证（§4.3） |
| 验收 | 自我判断，易过早停止（表 2） | 独立 auditor 执行预构建测试 + 真机端到端 + 规则验证器 |
| 失败归因 | 端到端反复试错 | 渐进验证链定位到最早违约层 + few-shot 调试技能 |

**数据流（ASCII）**：

```text
                 阶段 A：预构建（每个引擎快照一次，模型无关）
  引擎快照 ──CodeGraph──▶ 九层索引 (导出 L1–L8 / 执行 L1–L9 / 实例化) ──▶ 只读 auditor 验证
  已支持模型 ──▶ 构建技能(导出、编译部署) ──▶ 逐层单元测试 ──▶ few-shot 调试技能
                                    │
                                    ▼
                 阶段 B：主循环（每个新模型一次）
  新模型 ──差异分析(参考模型)──▶ 逐层修改计划
       ┌──────────────────────────────────────────────────────────┐
       │  for 每一层 Lk:  builder 实现 → 自验证 → auditor 执行单测   │
       │                 失败 ──▶ debugger 诊断 ──▶ builder 修复 ─┐  │
       │                 ◀───────────────────────────────────────┘  │
       └──────────────────────────────────────────────────────────┘
       ──▶ 真机端到端验证(导出→部署→执行) ──通过──▶ 规则验证器：logit 与 PyTorch 参考比较
              │失败                                   （偏差在容差内才接受）
              ▼                                             │拒绝
          debugger 诊断 ──▶ builder 修复 ──▶ 重新端到端验证 ◀─┘
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：两项预先构建的产物解决的是两个不同的问题——索引解决"改哪里才完整"，技能解决"怎么验证才可信"；消融表明二者互补，缺任何一个成功率都会从 9/12 下降（§5.6）。</div>

**图 A（§5）：EngineAgent 两阶段整体机制——阶段 A 用引擎快照和已支持模型预先构建"索引 + 技能"，阶段 B 对每个新模型做差异分析、逐层实现、逐层审查与真机验证**

```mermaid
graph TD
  subgraph PA["阶段 A：预构建（模型无关，每个引擎快照执行一次）"]
    CG["引擎快照<br/>CodeGraph"] --> IX["索引构建 Agent<br/>切分导出 / 执行两个子图<br/>种子 → 沿 CodeGraph 扩展 → 自审"]
    IX --> RA["只读索引 auditor<br/>验证子图完整性与依据"]
    RA --> IDX["九层层级索引<br/>导出 L1–L8 / 执行 L1–L9<br/>按 CPU、Vulkan、OpenCL、QNN 实例化"]
    SM["已支持模型 + 真机"] --> SK["技能构建 Agent"]
    SK --> BS["构建技能<br/>导出工作流、构建与部署工作流"]
    SK --> UT["逐层单元测试<br/>导出 L1–L8 / 执行 L1–L9"]
    SK --> DS["few-shot 调试技能<br/>症状 → 恢复动作，按层与后端"]
  end
  subgraph PB["阶段 B：主循环（每个新模型执行一次）"]
    NM["新模型"] --> DA["差异分析<br/>对照最相近的已支持模型"]
    DA --> PL["逐层修改计划<br/>差异映射到层与实例化"]
    PL --> B["builder<br/>按层顺序实现 + 自验证"]
    B --> AU["auditor<br/>每层执行预构建单元测试"]
    AU -->|"某层失败：最早失败层 + 设备侧证据"| DG["debugger<br/>检索调试技能，给出诊断证据"]
    DG -->|"恢复建议"| B
    AU -->|"全部层通过"| E2E["真机端到端验证<br/>导出 → 部署 → 执行"]
    E2E -->|"失败"| DG
    E2E -->|"通过"| RV["规则验证器（非 Agent）<br/>设备 logit 与 PyTorch 参考比较"]
    RV -->|"偏差超过容差：拒绝"| DG
    RV -->|"偏差在容差内：接受"| OK["适配完成"]
  end
  IDX -. 索引 .-> DA
  BS -. 构建技能 .-> B
  UT -. 单元测试 .-> AU
  DS -. 调试技能 .-> DG
  classDef pre fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef loop fill:#ffe0b2,stroke:#ef6c00,color:#000;
  classDef check fill:#e8f5e9,stroke:#2e7d32,color:#000;
  class CG,IX,RA,IDX,SM,SK,BS,UT,DS pre
  class NM,DA,PL,B,DG loop
  class AU,E2E,RV,OK check
```

看这张图要抓住的一点：蓝色阶段 A 的三件产物（索引、单元测试、调试技能）都是模型无关、可以提前用已支持模型验证好的；橙色阶段 B 对每个新模型只做"差异 → 逐层实现 → 审查"，审查发生在每一层而不是只在最后，最终由绿色的非 Agent 规则验证器按数值容差拍板。

## 6. 数学建模与公式推导

【原文】论文没有给出任何显式公式，系统也不是优化问题。为了把表 3、表 4 的数字读透，本节建立一个"成功率 × 时间 × 成本"的评价模型，并把 75% 与 33.3% 在 12 个任务上的差异算成可比较的量。以下内容全部属于【推演】，不是论文结论。

### 6.1 符号表

| 符号 | 含义 | 取值 | 是否决策变量 |
|---|---|---|---|
| $n$ | 基准任务数 | 12 | 否 |
| $S_i$ | 第 $i$ 个任务是否端到端成功 | 0/1 | 否（随机） |
| $p$ | 单任务成功概率 | $[0,1]$ | 否（系统属性的度量） |
| $S$ | 成功任务数 $=\sum_i S_i$ | 0–12 | 否 |
| $\tau$ | 单次运行时间上限 | 5 h | 否 |
| $T$ | 每任务平均墙钟时间（超时记为 $\tau$） | 表 3 | 否 |
| $C$ | 每任务平均 API 成本 | 表 3 | 否 |
| $C_{\text{pre}}$ | 每个引擎的预构建成本（索引 + 技能） | 表 5 | 否 |
| $C_{\text{upd}}$ | 每次提交的增量更新成本 | 表 6 | 否 |
| $T_{\text{succ}}$、$C_{\text{succ}}$ | 平均每获得一个成功适配所需的时间与费用 | 待算 | 否 |

### 6.2 评价模型：每成功一次要花多久、多少钱

**它要解决什么问题？** 成功率、时间和费用是三个独立指标，直接比较会让"成功少但跑得快"的系统看起来不差。我们希望有一个把三者合并的量。

**出发点。** 假设各任务独立、同一系统在每个任务上的成功概率相同为 $p$，一次尝试耗时 $T$、费用 $C$。为了获得一次成功而反复尝试时，尝试次数 $K$ 服从参数为 $p$ 的几何分布：

$$\mathbb{E}[K]=\frac{1}{p},\qquad T_{\text{succ}}=\frac{T}{p},\qquad C_{\text{succ}}=\frac{C}{p}.$$

**每一项的含义。** $T/p$ 是"平均每个成功任务摊到的墙钟时间"，$C/p$ 是"平均每个成功任务摊到的 API 费用"。**成立条件**：各次尝试独立、成功概率不变、每次尝试的时间与费用近似恒定。**边界**：$p=0$ 时两者发散，即无论多少资源都得不到成功；$p=1$ 时退化为 $T$ 与 $C$。

**把预构建成本摊进去。** EngineAgent 的表 3 费用不包含预构建，公平起见需要摊销。四个引擎的预构建费用之和（表 5）：

$$C_{\text{pre,total}}=(1.04+1.83)+(0.66+2.27)+(0.77+2.40)+(1.25+2.68)=2.87+2.93+3.17+3.93=12.90\ \text{美元}.$$

【假设】若两次模型发布之间每个引擎经历 5 次需要更新的提交，按表 6 的平均每次更新 0.0077 + 0.0646 = 0.0723 美元计算，更新费用为 $4\times 5\times 0.0723=1.45$ 美元。若这批预构建产物服务的 12 个任务产出 9 个成功，则每个成功摊到 $(12.90+1.45)/9=1.59$ 美元。

**用表 3 的数值完整算一遍**：

| 系统 | $p$ | $T$（h） | $C$（美元） | $T/p$（h） | $C/p$（美元） |
|---|---|---|---|---|---|
| EngineAgent（DeepSeek-V4-Flash） | 9/12 = 0.75 | 3.82 | 1.53 | 5.09 | 2.04 |
| EngineAgent（GPT-5.6 Sol） | 0.75 | 4.16 | 11.29 | 5.55 | 15.05 |
| Codex（GPT-5.6 Sol） | 4/12 = 0.333 | 4.82 | 14.90 | 14.46 | 44.70 |
| OpenCode（DeepSeek-V4-Flash） | 1/12 = 0.083 | 4.78 | 2.28 | 57.36 | 27.36 |
| CodeGraph+OpenCode+AgenTracer | 0.083 | 4.91 | 2.44 | 58.92 | 29.28 |
| SWE-Agent | 0 | 4.85 | 2.11 | $\infty$ | $\infty$ |

计算示例：EngineAgent（DeepSeek）$3.82/0.75=5.09$ h，$1.53/0.75=2.04$ 美元；Codex $4.82/0.3333=14.46$ h，$14.90/0.3333=44.70$ 美元。把预构建摊销加到 EngineAgent（DeepSeek）上，每个成功的费用约为 $2.04+1.59=3.63$ 美元，仍远低于 Codex 的 44.70 美元。也就是说，在这个模型下，EngineAgent 每成功一次比最强基线节省约 9.4 小时和约 41 美元。

**对时间口径的说明。** 由于超时按 5 小时计时，基线 4.78–4.91 小时的平均值说明它们的大部分运行都撞到了上限；因此 $T/p$ 中的 $T$ 对低成功率系统是被上限截断后的值，真实的"直到成功所需时间"会比表中数字更长。

### 6.3 分阶段视角：成功率从哪里流失

表 4 把流程切成导出、主机文本、主机多模态、设备文本、设备多模态五个阶段。把端到端成功近似看作"导出成功"与"导出成功后设备侧也成功"两个事件的乘积（多模态模型要求多模态阶段通过）：

$$p_{\text{e2e}}=p_{\text{export}}\cdot p_{\text{device}\mid\text{export}}.$$

用表 4 的数字核对：EngineAgent $p_{\text{export}}=10/12$，$p_{\text{device}\mid\text{export}}=9/10=0.9$，乘积 $0.75=9/12$；Codex 为 $6/12\times 4/6=0.333=4/12$；OpenCode 为 $4/12\times 1/4=0.083=1/12$。可见 Codex 在导出阶段只落后 4 个任务（6 对 10），但在"导出成功后能否在设备上跑通"这一条件概率上差距更大（0.667 对 0.9）；OpenCode 的条件概率只有 0.25。这与 §4.2 的判断一致：基线的主要流失发生在主机到设备的过渡处。

### 6.4 12 个任务能说明什么

【推演】若把 $S$ 视为二项分布，$\mathbb{E}[S]=np$，$\operatorname{Var}(S)=np(1-p)$：EngineAgent 的 $\mathbb{E}[S]=9$，标准差 1.5；Codex 的 $\mathbb{E}[S]=4$，标准差 1.63。12 个任务全部成功的概率分别为 $0.75^{12}=0.032$ 与 $(1/3)^{12}=1.9\times10^{-6}$。但反过来，小样本也限制了结论的统计强度：9/12 的 95% Wilson 区间约为 $[0.47,0.91]$，4/12 约为 $[0.14,0.61]$，两者有重叠；对这两组计数做 Fisher 精确检验，单侧 $p$ 值约为 0.05。论文报告两种不同底层模型（DeepSeek-V4-Flash 与 GPT-5.6 Sol）都得到 9/12，且分阶段数字完全相同，这提供了一定的重复证据，但每个配置只运行一次、未报告方差，仍是阅读时需要保留的态度。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：按"每成功一次的代价"折算，75% 对 33.3% 的差距在时间上约为 2.8 倍（14.46 h 对 5.09 h），在费用上约为 22 倍（含预构建摊销）；但 12 个单次运行任务的统计强度有限。</div>

## 7. 算法执行流程

### 7.1 整体流程与模块拆解

【原文，§4.1–§4.4】整体流程分两个阶段。阶段 A（预构建，模型无关，每个引擎快照执行一次）：从 CodeGraph 构建九层索引；用已支持模型验证构建工作流；按层和实例化构建单元测试与 few-shot 调试技能。阶段 B（主循环，每个新模型执行一次）：差异分析、逐层实现与审查、端到端验证、规则验证。

模块与输入输出：

| 模块 | 输入 | 输出 | 依赖与中间状态 |
|---|---|---|---|
| 索引构建 Agent | 引擎 CodeGraph、九层定义 | 嵌套图索引（阶段 → 层 → 实例化 → 实体） | 依赖 CodeGraph 的静态关系；中间状态为种子集合与扩展后的子图 |
| 只读索引 auditor | 嵌套图索引、仓库证据 | 通过/不通过及缺口 | 依赖索引与仓库；无副作用 |
| 技能构建 Agent | 构建脚本与文档、已支持模型、真机 | 构建技能、逐层单元测试、few-shot 调试技能 | 依赖真机可用；中间状态为已验证的导出与运行工作流 |
| builder | 新模型、参考模型、索引、技能 | 逐层修改 | 依赖差异分析结果；状态为"已完成层集合" |
| debugger | 当前层、后端、日志、验证结果、调试技能 | 诊断证据与恢复建议 | 依赖设备侧日志；可复现工作流 |
| auditor | 各层实现、单元测试、设备 | 各层检查结果、端到端结论 | 依赖预构建单元测试与真机 |
| 规则验证器 | 设备 logit、PyTorch 参考 | 接受/拒绝 | 非 Agent，确定性 |

伪代码（【推导】依据 §4.4 的文字整理）：

```text
# 阶段 A：预构建
index = build_index(CodeGraph(engine_snapshot), layers = L1..L9)   # 切分阶段 → 逐层种子 → 扩展
index = self_review(index); require read_only_auditor(index).pass
build_skills = validate_workflows(export, build_and_deploy, using = supported_model, on = device)
unit_tests   = build_tests(index)        # 导出 L1–L8，执行 L1–L9，按实例化分别构建
debug_skills = summarize(symmetric_failures, recovery_actions, per layer & backend)

# 阶段 B：主循环
diff = difference_analysis(new_model, supported_models)
plan = map_to_layers(diff, index)        # {Lk: [修改项], instantiation: text/mm, CPU/Vulkan/...}
done = []
for Lk in plan.order:                    # 通常自顶向下
    builder.implement(Lk, index[Lk], build_skills, debug_skills)
    builder.self_validate(Lk, unit_tests[Lk])
    repeat:
        res = auditor.check(Lk, unit_tests[Lk])          # 返回最早失败层 + 设备侧证据
        if res.pass: break
        advice = debugger.diagnose(Lk = res.earliest_fail, backend, logs, debug_skills)
        builder.fix(advice)
    done.append(Lk)
repeat:
    res = auditor.end_to_end(export, deploy, exec)       # 真机
    if res.pass: break
    advice = debugger.diagnose(res, debug_skills); builder.fix(advice)
return rule_verifier.logit_compare(device_logits, torch_reference, tolerance)
```

<div class="f19-figB">
<style>
.f19-figB{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f19-figB .f19-title{font-weight:bold;font-size:15px;margin-bottom:4px;}
.f19-figB .f19-legend{font-size:12px;margin-bottom:8px;}
.f19-figB .f19-chip{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #bbb;}
.f19-figB .f19-legend .f19-chip:first-child{margin-left:0;}
.f19-figB .f19-wrap{overflow-x:auto;margin-bottom:10px;}
.f19-figB .f19-grid{display:inline-grid;grid-template-columns:44px 168px 60px 70px 70px 320px;gap:3px;}
.f19-figB .f19-cell{height:34px;line-height:34px;padding:0 6px;font-size:12px;background:#eceff1;border:1px solid #e0e0e0;border-radius:3px;white-space:nowrap;}
.f19-figB .f19-h{background:#fff;font-weight:bold;}
.f19-figB .f19-lv{font-weight:bold;background:#fff;}
.f19-figB .f19-exp{background:#e3f2fd;text-align:center;}
.f19-figB .f19-exe{background:#c8e6c9;text-align:center;}
.f19-figB .f19-inst{background:#ffe0b2;}
.f19-figB .f19-none{color:#9e9e9e;text-align:center;}
.f19-figB .f19-flow{display:flex;flex-wrap:wrap;gap:6px;align-items:stretch;}
.f19-figB .f19-card{flex:1 1 160px;min-width:160px;background:#fff;border:1px solid #e0e0e0;border-top:4px solid #1565c0;border-radius:4px;padding:6px 8px;font-size:12px;}
.f19-figB .f19-card.f19-b{border-top-color:#ef6c00;}
.f19-figB .f19-card.f19-d{border-top-color:#2e7d32;}
.f19-figB .f19-card b{display:block;font-size:13px;margin-bottom:2px;}
.f19-figB .f19-arrow{align-self:center;color:#555;font-weight:bold;padding:0 2px;}
.f19-figB .f19-note{font-size:13px;margin-top:8px;}
</style>
<div class="f19-title">图 B（§7.1）：九层层级索引的"物理样子"——导出 / 执行两个阶段 × 输入级 / 图级 / 算子级 × 模型 / 后端实例化，以及消费这张索引的四个组件</div>
<div class="f19-legend"><span class="f19-chip" style="background:#e3f2fd;"></span>导出阶段包含该层　<span class="f19-chip" style="background:#c8e6c9;"></span>执行阶段包含该层　<span class="f19-chip" style="background:#ffe0b2;"></span>按实例化分别构建子图　<span class="f19-chip" style="background:#eceff1;"></span>不包含 / 不区分实例化</div>
<div class="f19-wrap">
<div class="f19-grid">
<div class="f19-cell f19-h">层</div>
<div class="f19-cell f19-h">名称</div>
<div class="f19-cell f19-h">层级</div>
<div class="f19-cell f19-h">导出阶段</div>
<div class="f19-cell f19-h">执行阶段</div>
<div class="f19-cell f19-h">实例化维度</div>
<div class="f19-cell f19-h">L1</div>
<div class="f19-cell">chat 模板与分词</div>
<div class="f19-cell f19-lv">输入级</div>
<div class="f19-cell f19-exp">包含</div>
<div class="f19-cell f19-exe">包含</div>
<div class="f19-cell f19-none">—</div>
<div class="f19-cell f19-h">L2</div>
<div class="f19-cell">多模态预处理</div>
<div class="f19-cell f19-lv">输入级</div>
<div class="f19-cell f19-exp">包含</div>
<div class="f19-cell f19-exe">包含</div>
<div class="f19-cell f19-none">—</div>
<div class="f19-cell f19-h">L3</div>
<div class="f19-cell">模型配置</div>
<div class="f19-cell f19-lv">图级</div>
<div class="f19-cell f19-exp">包含</div>
<div class="f19-cell f19-exe">包含</div>
<div class="f19-cell f19-inst">模型相关层：区分文本骨干 / 多模态实例化</div>
<div class="f19-cell f19-h">L4</div>
<div class="f19-cell">I/O 张量契约</div>
<div class="f19-cell f19-lv">图级</div>
<div class="f19-cell f19-exp">包含</div>
<div class="f19-cell f19-exe">包含</div>
<div class="f19-cell f19-inst">模型相关层：区分文本骨干 / 多模态实例化</div>
<div class="f19-cell f19-h">L5</div>
<div class="f19-cell">模块映射</div>
<div class="f19-cell f19-lv">图级</div>
<div class="f19-cell f19-exp">包含</div>
<div class="f19-cell f19-exe">包含</div>
<div class="f19-cell f19-none">—</div>
<div class="f19-cell f19-h">L6</div>
<div class="f19-cell">权重共享与 KV 共享</div>
<div class="f19-cell f19-lv">图级</div>
<div class="f19-cell f19-exp">包含</div>
<div class="f19-cell f19-exe">包含</div>
<div class="f19-cell f19-none">—</div>
<div class="f19-cell f19-h">L7</div>
<div class="f19-cell">注意力与 KV cache</div>
<div class="f19-cell f19-lv">算子级</div>
<div class="f19-cell f19-exp">包含</div>
<div class="f19-cell f19-exe">包含</div>
<div class="f19-cell f19-inst">CPU / Vulkan / OpenCL / QNN（后端相关层）</div>
<div class="f19-cell f19-h">L8</div>
<div class="f19-cell">算子包装</div>
<div class="f19-cell f19-lv">算子级</div>
<div class="f19-cell f19-exp">包含</div>
<div class="f19-cell f19-exe">包含</div>
<div class="f19-cell f19-inst">CPU / Vulkan / OpenCL / QNN（后端相关层）</div>
<div class="f19-cell f19-h">L9</div>
<div class="f19-cell">算子 kernel（硬件特定）</div>
<div class="f19-cell f19-lv">算子级</div>
<div class="f19-cell f19-none">不包含</div>
<div class="f19-cell f19-exe">包含</div>
<div class="f19-cell f19-inst">CPU / Vulkan / OpenCL / QNN（仅运行时，硬件特定 kernel）</div>
</div>
</div>
<div class="f19-flow">
<div class="f19-card"><b>① 索引构建 Agent → 只读索引 auditor（阶段 A）</b>输入引擎 CodeGraph 与九层定义；先切成导出 / 执行两个子图，逐层选种子、沿 CodeGraph 关系扩展、自审；输出上面这张"阶段 → 层 → 实例化 → 实体"的嵌套图索引，由只读 auditor 验证完整性与依据。</div>
<div class="f19-arrow">→</div>
<div class="f19-card f19-b"><b>② builder（阶段 B）</b>把新模型与最相近的已支持模型做差异分析，映射到索引得到逐层修改计划；按 L3 → … → L9 的顺序实现，每层完成后取回该层的层级知识、构建技能、单元测试与调试技能做自验证；状态是"已完成层集合"。</div>
<div class="f19-arrow">→</div>
<div class="f19-card f19-b"><b>③ auditor</b>每层完成后执行该层预构建的单元测试，失败时返回最早失败的层 + 设备侧证据；全部层通过后做覆盖导出、部署、设备执行的端到端验证。</div>
<div class="f19-arrow">→</div>
<div class="f19-card f19-d"><b>④ 设备验证 + 规则验证器</b>真机导出 → 交叉编译 → 部署 → 执行，取回 logit；非 Agent 的确定性验证器把设备 logit 与 PyTorch 参考比较，偏差超过预设数值容差就拒绝。</div>
</div>
<div class="f19-note">看这张图要抓住的一点：同一张九层表被两种方式切分——按阶段（导出 / 执行）和按实例化（模型 / 后端）；builder 的修改计划、auditor 的单元测试和真机验证都按"层"对齐，所以失败能被定位到最早违约的那一层，而不是只在端到端运行时才暴露。</div>
</div>

### 7.2 最小非平凡例子：把一个 RoPE 变体接入引擎

【推演】以下例子是本文设计的，用来展示主循环的每一步；论文里的真实案例（Qwen3.5-2B 的 Linear Attention 接入 llama.cpp–Vulkan，MiniCPM-V 4.6 的 vit_merger 接入 ExecuTorch–QNN）只描述了结论，没有逐步记录。数值均已核算。

**问题设定。** 目标模型 X 使用 GPT-J 式的**交错 RoPE**（interleaved：相邻两维 $(q_{2i},q_{2i+1})$ 作为一对旋转），而引擎快照只支持 GPT-NeoX 式的**半分 RoPE**（half-split：$(q_i, q_{i+d/2})$ 作为一对）。参考模型是最相近的已支持模型 Qwen 式模型（半分 RoPE）。目标后端假设为 CPU 与 QNN 两个实例化。两者在位置 0 的输出相同，在位置 $m>0$ 不同。以 $d=4$、base $=10000$、$q=[1,2,3,4]$、$m=1$ 为例，$\theta_0=1$，$\theta_1=10000^{-2/4}=0.01$：

```text
交错：o0 = q0·cos1 − q1·sin1 = 0.5403 − 1.6829 = −1.1426    o1 = q1·cos1 + q0·sin1 = 1.0806 + 0.8415 = 1.9221
      o2 = q2·cos0.01 − q3·sin0.01 = 2.9999 − 0.0400 = 2.9599   o3 = q3·cos0.01 + q2·sin0.01 = 3.9998 + 0.0300 = 4.0298
半分：o0 = q0·cos1 − q2·sin1 = 0.5403 − 2.5244 = −1.9841    o2 = q2·cos1 + q0·sin1 = 1.6209 + 0.8415 = 2.4624
      o1 = q1·cos0.01 − q3·sin0.01 = 1.9999 − 0.0400 = 1.9599   o3 = q3·cos0.01 + q1·sin0.01 = 3.9998 + 0.0200 = 4.0198
```

同一个输入，两种旋转得到 $[-1.1426,1.9221,2.9599,4.0298]$ 与 $[-1.9841,1.9599,2.4624,4.0198]$，差异明显；而 $m=0$ 时 $\cos 0=1,\sin 0=0$，两者都原样输出 $[1,2,3,4]$。这个"位置 0 一致、位置大于 0 不一致"的特征后面会用来做诊断。

**第 0 步：阶段 A 的产物（已存在）。** 索引里 L7–L9 按 CPU 与 QNN 分别实例化；每层有单元测试；调试技能里有一条 few-shot："首个 token logit 一致、后续 token 偏离 → 检查与位置相关的层（L7）"。

**第 1 步：差异分析与映射。** builder 读到模型 X 的配置里有交错 RoPE 的标记，参考模型没有。把差异映射到索引：

| 层 | 需要改什么 | 为什么属于这一层 |
|---|---|---|
| L3 模型配置 | 导出侧与运行时侧的配置解析增加 RoPE 模式字段 | 新的模型级配置项 |
| L4 I/O 张量契约 | cos/sin 缓存的形状与 dtype 约定（交错模式下按相邻对组织） | 位置编码张量的契约变了 |
| L5 模块映射 | 导出器把 RoPE 模块映射为带模式的 IR 节点 | PyTorch 模块到 IR 的映射规则 |
| L6 权重共享与 KV 共享 | 共享的 cos/sin 缓存按新模式计算 | 缓存跨层共享，布局必须一致 |
| L7 注意力与 KV cache | 运行时融合注意力 kernel 内嵌的旋转步骤 | 引擎把旋转融合在注意力里执行 |
| L8 算子包装 | 算子模式属性注册、形状推导、支持的 dtype | 算子的对外契约 |
| L9 算子 kernel | CPU 实例化：NEON 实现交错配对；QNN 实例化：假设不支持自定义融合 kernel，则退回在 L5 分解为支持的乘加算子 | 硬件特定实现 |

**候选决策与淘汰。** 方案 A：新增一个独立的旋转算子放在注意力之前，不改融合 kernel。优点是 L7 不动；缺点是引擎的既有设计把旋转融合进注意力（L7），独立算子会在性能上退化，并且仍然要改 L8、L9。方案 B：给既有融合注意力增加模式参数，L7 与 L9 同步修改。选择方案 B（CPU 实例化），QNN 实例化因假设不支持自定义融合 kernel 而采用方案 A 的分解路线。这个"同一特性在不同后端落在不同层"的决定，正是层实例化子图的作用。

**第 2 步：逐层实现与审查。** builder 按 L3 → L4 → L5 → L6 → L7 → L8 → L9 的顺序实现。每层完成后自验证，再交给 auditor 执行预构建单元测试：

| 步骤 | 层 | builder 的动作 | auditor 检查 | 状态 |
|---|---|---|---|---|
| 2a | L3 | 配置解析增加字段 | 解析模型 X 配置，字段被读出 | 通过 |
| 2b | L4 | 缓存形状推导 | 形状推导单元测试 | 通过 |
| 2c | L5 | 导出器映射为带模式属性的节点 | 导出一个 2 层小模型，图中出现 N 个带正确属性的旋转节点 | 通过 |
| 2d | L6 | 共享缓存按新模式计算 | 缓存数值与参考实现比较 | 通过 |
| 2e | L7 | 融合注意力增加模式参数并传递 | 该层单元测试只检查参数传递 | 通过 |
| 2f | L8 | 注册模式属性、dtype | 算子注册测试 | 通过 |
| 2g | L9（CPU） | 独立旋转 kernel 的 NEON 实现 | kernel 与 numpy 参考逐元素比较，误差 $<10^{-5}$ | 通过 |
| 2h | L9（QNN） | 在 L5 分解为乘加算子 | 分解后的子图数值比较 | 通过 |

**第 3 步：端到端验证与第一次失败。** auditor 执行导出、交叉编译、ADB 部署、真机运行，取回 logit 与 PyTorch 参考比较。结果：**第一个生成 token 的 logit 一致（最大绝对误差约 $2\times10^{-3}$），第二个 token 起明显偏离（约 0.8）**。auditor 拒绝。

**第 4 步：debugger 诊断。** 所有层的单元测试都通过，说明失败出在"层与层的组合"上，而不是单层契约。debugger 检索调试技能，命中"首 token 一致、后续偏离 → 检查位置相关层"的 few-shot；对照 7.2 开头的数值，位置 0 两种旋转相同、位置大于 0 不同，与症状吻合。于是定位到 L7：builder 在 2g 修改的是 L9 的**独立**旋转 kernel，但 CPU 运行时实际走的是 L7 的融合注意力路径，其内嵌旋转仍是半分模式——这正是 §1 所说的"加了算子定义却没实现硬件 kernel"的同类错误，只不过漏掉的是另一条执行路径。候选修复：在融合 kernel 中加入模式分支（改动小、与既有设计一致），或者强制走独立旋转算子（改动更小但性能退化）。选择前者。

**第 5 步：修复、重验与通过。** builder 修改 L7 融合 kernel 的旋转步骤，auditor 重新执行 L7、L9 的单元测试与端到端验证，logit 全部落在容差内；规则验证器接受。最终改动范围：L3、L4、L5、L6、L7、L8、L9（CPU 实例化）以及 L5 的 QNN 分解路径。若没有层级索引，builder 很可能在 2g 之后就认为"旋转 kernel 已经支持交错模式"而停止——这与表 2 中"修改了模型组件但漏掉导出–运行时传播"的失败模式相同。

<div class="f19-figC">
<style>
.f19-figC{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f19-figC .f19-title{font-weight:bold;font-size:15px;margin-bottom:4px;}
.f19-figC .f19-legend{font-size:12px;margin-bottom:8px;}
.f19-figC .f19-chip{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #bbb;}
.f19-figC .f19-legend .f19-chip:first-child{margin-left:0;}
.f19-figC .f19-sub{font-weight:bold;font-size:13px;margin:6px 0 4px;}
.f19-figC .f19-wrap{overflow-x:auto;margin-bottom:8px;}
.f19-figC .f19-num{display:inline-grid;grid-template-columns:110px repeat(4,92px) 110px;gap:3px;}
.f19-figC .f19-nc{height:30px;line-height:30px;padding:0 6px;font-size:12px;border:1px solid #e0e0e0;border-radius:3px;background:#fff;text-align:center;}
.f19-figC .f19-nc.f19-lab{text-align:left;font-weight:bold;}
.f19-figC .f19-nc.f19-same{background:#c8e6c9;}
.f19-figC .f19-nc.f19-diff{background:#ef9a9a;}
.f19-figC .f19-steps{display:flex;flex-direction:column;gap:6px;}
.f19-figC .f19-step{display:flex;gap:10px;align-items:flex-start;background:#fff;border:1px solid #e0e0e0;border-left:6px solid #c8e6c9;border-radius:4px;padding:6px 10px;font-size:12.5px;}
.f19-figC .f19-step.f19-fail{border-left-color:#ef9a9a;}
.f19-figC .f19-step.f19-active{border-left-color:#ffe082;}
.f19-figC .f19-badge{flex:0 0 84px;font-weight:bold;font-size:12px;}
.f19-figC .f19-body{flex:1;min-width:0;}
.f19-figC .f19-chips{display:flex;flex-wrap:wrap;gap:4px;margin-top:4px;}
.f19-figC .f19-chipx{display:inline-block;padding:1px 6px;border-radius:3px;font-size:11.5px;border:1px solid #e0e0e0;background:#eceff1;}
.f19-figC .f19-chipx.f19-ok{background:#c8e6c9;}
.f19-figC .f19-chipx.f19-no{background:#ef9a9a;}
.f19-figC .f19-chipx.f19-yes{background:#ffe082;}
.f19-figC .f19-note{font-size:13px;margin-top:8px;}
</style>
<div class="f19-title">图 C（§7.2）：手推交错 RoPE 接入引擎——阶段 A 的索引与技能 → builder 跨层修改 → auditor 逐层检查 → 设备侧验证 → debugger 诊断与迭代</div>
<div class="f19-legend">状态：<span class="f19-chip" style="background:#c8e6c9;"></span>已完 / 通过　<span class="f19-chip" style="background:#ffe082;"></span>当前活跃的决策（黄 = 采用，红 = 淘汰）　<span class="f19-chip" style="background:#ef9a9a;"></span>失败 / 被淘汰　<span class="f19-chip" style="background:#eceff1;"></span>待办</div>
<div class="f19-sub">两种旋转对同一输入的输出（q = [1, 2, 3, 4]，d = 4，base = 10000，θ₀ = 1，θ₁ = 0.01）</div>
<div class="f19-wrap">
<div class="f19-num">
<div class="f19-nc f19-lab">位置 m = 0</div>
<div class="f19-nc f19-same">交错 o0 = 1</div>
<div class="f19-nc f19-same">o1 = 2</div>
<div class="f19-nc f19-same">o2 = 3</div>
<div class="f19-nc f19-same">o3 = 4</div>
<div class="f19-nc f19-same">半分同为 [1, 2, 3, 4]：位置 0 两者一致</div>
<div class="f19-nc f19-lab">位置 m = 1（交错）</div>
<div class="f19-nc f19-diff">o0 = −1.1426</div>
<div class="f19-nc f19-diff">o1 = 1.9221</div>
<div class="f19-nc f19-diff">o2 = 2.9599</div>
<div class="f19-nc f19-diff">o3 = 4.0298</div>
<div class="f19-nc f19-diff">相邻两维 (q2i, q2i+1) 成对旋转</div>
<div class="f19-nc f19-lab">位置 m = 1（半分）</div>
<div class="f19-nc f19-diff">o0 = −1.9841</div>
<div class="f19-nc f19-diff">o1 = 1.9599</div>
<div class="f19-nc f19-diff">o2 = 2.4624</div>
<div class="f19-nc f19-diff">o3 = 4.0198</div>
<div class="f19-nc f19-diff">(qi, qi+d/2) 成对旋转：四个位置都不同</div>
</div>
</div>
<div class="f19-sub">主循环逐步状态（目标模型 X = 交错 RoPE；参考模型 = 半分 RoPE；后端 = CPU 与 QNN 两个实例化）</div>
<div class="f19-steps">
<div class="f19-step"><div class="f19-badge">第 0 步·已完</div><div class="f19-body"><b>阶段 A 的产物（已存在）。</b>索引里 L7–L9 按 CPU 与 QNN 分别实例化；每层有单元测试；调试技能里有一条 few-shot："首个 token logit 一致、后续 token 偏离 → 检查与位置相关的层（L7）"。</div></div>
<div class="f19-step"><div class="f19-badge">第 1 步·已完</div><div class="f19-body"><b>差异分析与映射：</b>模型 X 的配置带交错 RoPE 标记，参考模型没有，差异映射到索引得到七层修改计划。<div class="f19-chips"><span class="f19-chipx f19-ok">L3 配置解析增加 RoPE 模式字段</span><span class="f19-chipx f19-ok">L4 cos/sin 缓存形状与 dtype 契约</span><span class="f19-chipx f19-ok">L5 导出器映射为带模式的 IR 节点</span><span class="f19-chipx f19-ok">L6 共享缓存按新模式计算</span><span class="f19-chipx f19-ok">L7 融合注意力 kernel 内嵌旋转</span><span class="f19-chipx f19-ok">L8 算子模式属性、形状、dtype 注册</span><span class="f19-chipx f19-ok">L9 CPU：NEON 交错配对 / QNN：退回 L5 分解</span></div><div class="f19-chips"><span class="f19-chipx f19-yes">方案 B（采用，CPU）：给既有融合注意力加模式参数，L7 与 L9 同步修改</span><span class="f19-chipx f19-no">方案 A（淘汰，CPU）：新增独立旋转算子、不改融合 kernel——引擎把旋转融合在注意力里，独立算子性能退化，且仍要改 L8、L9</span><span class="f19-chipx f19-yes">方案 A 的分解路线（采用，QNN）：假设不支持自定义融合 kernel，在 L5 分解为支持的乘加算子</span></div></div></div>
<div class="f19-step"><div class="f19-badge">第 2 步·已完</div><div class="f19-body"><b>逐层实现与审查（builder 自验证 → auditor 执行预构建单元测试）：</b>八个子步骤全部通过。<div class="f19-chips"><span class="f19-chipx f19-ok">2a L3 配置字段被读出</span><span class="f19-chipx f19-ok">2b L4 形状推导单测</span><span class="f19-chipx f19-ok">2c L5 导出 2 层小模型，出现 N 个带正确属性的旋转节点</span><span class="f19-chipx f19-ok">2d L6 缓存数值与参考实现比较</span><span class="f19-chipx f19-ok">2e L7 单测只检查参数传递</span><span class="f19-chipx f19-ok">2f L8 算子注册测试</span><span class="f19-chipx f19-ok">2g L9（CPU）独立旋转 kernel 的 NEON 实现，与 numpy 参考误差 &lt; 10⁻⁵</span><span class="f19-chipx f19-ok">2h L9（QNN）在 L5 分解为乘加算子，子图数值比较</span></div></div></div>
<div class="f19-step f19-fail"><div class="f19-badge">第 3 步·失败</div><div class="f19-body"><b>端到端验证与第一次失败：</b>auditor 执行导出、交叉编译、ADB 部署、真机运行，取回 logit 与 PyTorch 参考比较——第一个生成 token 的 logit 一致（最大绝对误差约 2×10⁻³），第二个 token 起明显偏离（约 0.8）。<span class="f19-chipx f19-no">auditor 拒绝</span></div></div>
<div class="f19-step f19-active"><div class="f19-badge">第 4 步·活跃</div><div class="f19-body"><b>debugger 诊断：</b>所有层的单元测试都通过，说明失败出在"层与层的组合"而非单层契约。检索调试技能，命中"首 token 一致、后续偏离 → 检查位置相关层"的 few-shot；对照上图，位置 0 两种旋转相同、位置大于 0 不同，与症状吻合。定位到 L7：builder 在 2g 修改的是 L9 的<b>独立</b>旋转 kernel，但 CPU 运行时实际走的是 L7 融合注意力路径，其内嵌旋转仍是半分模式。<div class="f19-chips"><span class="f19-chipx f19-yes">候选修复（采用）：在融合 kernel 中加入模式分支——改动小、与既有设计一致</span><span class="f19-chipx f19-no">候选修复（淘汰）：强制走独立旋转算子——改动更小但性能退化</span></div></div></div>
<div class="f19-step"><div class="f19-badge">第 5 步·已完</div><div class="f19-body"><b>修复、重验与通过：</b>builder 修改 L7 融合 kernel 的旋转步骤；auditor 重新执行 L7、L9 的单元测试与端到端验证，logit 全部落在容差内；规则验证器接受。最终改动范围：L3、L4、L5、L6、L7、L8、L9（CPU 实例化）以及 L5 的 QNN 分解路径。</div></div>
</div>
<div class="f19-note">看这张图要抓住的一点：第 2 步八个子步骤全绿，端到端却在第 3 步失败——单元测试只验证单层契约，漏掉的是"实际执行走的是 L7 融合路径"这一跨层事实；而"首个 token 一致、后续偏离"的症状正对应 m = 0 相同、m &gt; 0 不同，让 debugger 把搜索范围从整个仓库缩到 L7 一层。</div>
</div>

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：主循环的关键不是"多几个 Agent"，而是审查发生在每一层而不是只在最后，并且失败时返回的是"最早违约的层 + 设备侧证据"，这让 debugger 的搜索范围从整个仓库缩到一层。</div>

## 8. 深入工程实现

本节不适用（部分）：论文没有公开源码，也没有给出索引文件格式、prompt 或技能的具体数据结构，因此"真实的目录、关键函数、调用链"无法提供；下面的九维表只描述论文文字中可确认的设计，并给出明确标注的建议实现。

| 维度 | 论文中的对应物 | 说明 |
|---|---|---|
| 数据布局 | 索引的嵌套图结构：阶段 → 层 → 实例化 → 代码实体；层间以跨层依赖边相连（§4.2，图 6、图 7） | 【原文】索引是 CodeGraph 上的语义子图视图，不是新的存储格式 |
| 循环结构 | 主循环按层顺序实现（§4.4）；单元测试按 L1–L8 / L1–L9 顺序构成渐进验证链（§4.3） | 【原文】顺序为自顶向下；没有给出层的拓扑排序细节 |
| 内存层次 | 不适用 | 论文不涉及片内内存；索引中 L5 执行层包含"内存管理"实体（§4.2）只是被索引的对象 |
| 数据搬运 | 主机 → 设备：二进制与模型产物经 ADB 部署；设备 → 主机：日志、输出、运行时产物回收（§2.2） | 【原文】构建技能把这一流程固化为两条工作流（§4.3） |
| 数据复用 | 索引与技能跨模型复用；提交到来时只重查受影响子图及其直接依赖邻域（§4.2、§4.3） | 【原文】平均每次更新费用为索引 0.0077 美元、技能 0.0646 美元（表 6） |
| 调度 | builder、debugger、auditor 的协作顺序；失败时返回最早失败层（§4.4） | 【原文】三者由预构建产物实例化 |
| 并行 | 论文未描述 Agent 间的并行执行 | 【假设】从文字看是顺序执行 |
| 编译实现 | 构建技能覆盖模型导出与运行器交叉编译两条工作流，并用已支持模型在真机上验证（§4.3） | 【原文】具体命令未公开 |
| 正确性 | 逐层单元测试 + 真机端到端 + 规则验证器的 logit 比较（§4.4、§5.1） | 【原文】容差数值未给出 |

【推演】如果要自己实现一个最小的索引结构，可以用一张嵌套字典加三类边（属于、跨层依赖、实例化于）来表达，下面是教学用的参考实现，不是论文源码：

```python
from dataclasses import dataclass, field

@dataclass
class Entity:
    path: str            # 文件路径
    symbol: str          # 函数 / 类 / 宏名
    layer: str           # "L1".."L9"
    instantiation: tuple # ("export"|"exec", "text"|"mm", "cpu"|"vulkan"|"qnn"|...)

@dataclass
class HierarchyIndex:
    entities: dict = field(default_factory=dict)            # id -> Entity
    cross_layer: list = field(default_factory=list)         # [(id_a, id_b, reason)]
    def layer_view(self, stage, layer, inst=None):
        return [e for e in self.entities.values()
                if e.layer == layer and e.instantiation[0] == stage
                and (inst is None or inst in e.instantiation)]

def plan_layers(diff, index):            # diff: {layer: [修改项]}
    return sorted(diff.items(), key=lambda kv: int(kv[0][1:]))  # L1 -> L9
```

这个结构的要点是：`layer_view` 让 builder 只在某一层的实体里检索，`cross_layer` 让 auditor 能检查"改了 L8 的实体之后，与它有跨层依赖的 L9 实体是否也被处理"。

## 9. 性能模型与收益来源

本节不适用（部分）：论文的对象是软件工程流程，不涉及 FLOPs、DDR 字节数、片内峰值或带宽，$T_{\text{compute}}/T_{\text{memory}}$ 模型在这里没有对应物。取而代之，本节给出一个任务墙钟时间的符号模型（【推演】），用来解释表 3 与 §5.4 中时间和迭代次数的关系。

设一个任务的墙钟时间为

$$T_{\text{task}}=T_{\text{diff}}+\sum_{k}\left(t_{\text{edit},k}+t_{\text{unit},k}\right)+N_{\text{e2e}}\cdot\left(t_{\text{build}}+t_{\text{deploy}}+t_{\text{exec}}+t_{\text{verify}}\right)+T_{\text{debug}},$$

其中 $T_{\text{diff}}$ 是差异分析时间，$t_{\text{edit},k}$ 与 $t_{\text{unit},k}$ 是第 $k$ 层的编辑与单元测试时间，$N_{\text{e2e}}$ 是端到端验证（含导出、交叉编译、部署、执行、比对）的轮数，$T_{\text{debug}}$ 是调试轮次的额外时间。模型成立的条件是各轮耗时近似恒定、串行执行。

**收益的因果链。** 层级索引减少的是 $T_{\text{diff}}$ 之后的探索时间与 $N_{\text{e2e}}$：探索轮数从 271 降到 42（§5.6）意味着 builder 和 debugger 的检索范围变小；在 ExecuTorch–QNN 上，$t_{\text{build}}$ 包含高延迟的离线 QNN 准备（§5.4），所以 $N_{\text{e2e}}$ 从"反复直到超时"降到"两次导出尝试"就决定了任务能否在 5 小时内完成。硬件感知技能减少的是 $T_{\text{debug}}$ 和失败后重新构建的次数：编译/调试失败从 83 次降到 11 次（§5.6）。

**【假设】一组与表 3 相符的示例数值**：若 EngineAgent（DeepSeek）平均修改 7 层，每层编辑 15 分钟、单元测试 5 分钟，合计约 2.3 小时；端到端验证 3 轮，每轮（构建 15 分钟 + 部署 2 分钟 + 执行与比对 8 分钟）约 25 分钟，合计 1.25 小时；加上差异分析与调度开销约 0.25 小时，总计约 3.8 小时，与表 3 的 3.82 小时一致。这组数值只是为了说明各项的量级，论文没有给出分解数据。对基线而言，由于大多数任务超时，$T_{\text{task}}$ 几乎恒等于上限 5 小时，所以表 3 中基线的时间差异（4.78–4.91 小时）主要反映成功与提前失败的任务比例，而不是效率差异。

**预构建的时间成本论文未报告**，只报告了费用（表 5：索引平均 0.93 美元、技能平均 2.30 美元）；技能构建需要在真机上导出并运行已支持模型，可以推测其时间成本高于索引构建，但这是【假设】。

<div class="f19-figD">
<style>
.f19-figD{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f19-figD .f19-title{font-weight:bold;font-size:15px;margin-bottom:4px;}
.f19-figD .f19-legend{font-size:12px;margin-bottom:6px;}
.f19-figD .f19-chip{display:inline-block;width:12px;height:12px;border-radius:2px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #bbb;}
.f19-figD .f19-legend .f19-chip:first-child{margin-left:0;}
.f19-figD .f19-note{font-size:13px;margin-top:6px;}
</style>
<div class="f19-title">图 D（§9）：按"每成功一次的代价"折算——EngineAgent（DeepSeek-V4-Flash）与最强基线 Codex（GPT-5.6 Sol）的对比</div>
<div class="f19-legend"><span class="f19-chip" style="background:#90caf9;border-color:#1565c0;"></span>EngineAgent：9/12 成功　<span class="f19-chip" style="background:#ef9a9a;border-color:#c62828;"></span>Codex：4/12 成功　<span style="color:#555;">数值取自 §6.2 评价模型（T/p、C/p 由表 3 的 p、T、C 算出）</span></div>
<svg viewBox="0 0 680 300" style="width:100%;max-width:680px;" xmlns="http://www.w3.org/2000/svg" font-family="Helvetica,Arial,'PingFang SC','Microsoft YaHei',sans-serif" font-size="12" fill="#222">
<text x="10" y="18" font-size="13" font-weight="bold">① 端到端成功率 p（12 个任务，单次运行上限 5 h）</text>
<text x="10" y="42" font-weight="bold">EngineAgent</text>
<text x="10" y="56" font-size="10" fill="#555">DeepSeek-V4-Flash</text>
<rect x="160" y="28" width="315" height="20" fill="#90caf9" stroke="#1565c0"/>
<text x="481" y="42">75%（9/12）</text>
<text x="10" y="70" font-weight="bold">Codex</text>
<text x="10" y="84" font-size="10" fill="#555">GPT-5.6 Sol</text>
<rect x="160" y="56" width="140" height="20" fill="#ef9a9a" stroke="#c62828"/>
<text x="306" y="70">33.3%（4/12）</text>
<line x1="160" y1="24" x2="160" y2="84" stroke="#9e9e9e"/>
<line x1="580" y1="24" x2="580" y2="84" stroke="#e0e0e0"/>
<text x="160" y="96" font-size="10" fill="#555" text-anchor="middle">0</text>
<text x="265" y="96" font-size="10" fill="#555" text-anchor="middle">25%</text>
<text x="370" y="96" font-size="10" fill="#555" text-anchor="middle">50%</text>
<text x="475" y="96" font-size="10" fill="#555" text-anchor="middle">75%</text>
<text x="580" y="96" font-size="10" fill="#555" text-anchor="middle">100%</text>
<text x="10" y="118" font-size="13" font-weight="bold">② 每成功一次的墙钟时间 T/p（小时）</text>
<text x="10" y="142" font-weight="bold">EngineAgent</text>
<text x="10" y="156" font-size="10" fill="#555">3.82 h ÷ 0.75</text>
<rect x="160" y="128" width="134" height="20" fill="#90caf9" stroke="#1565c0"/>
<text x="300" y="142">5.09 h</text>
<text x="10" y="170" font-weight="bold">Codex</text>
<text x="10" y="184" font-size="10" fill="#555">4.82 h ÷ 0.333</text>
<rect x="160" y="156" width="380" height="20" fill="#ef9a9a" stroke="#c62828"/>
<text x="546" y="170">14.46 h</text>
<line x1="160" y1="124" x2="160" y2="184" stroke="#9e9e9e"/>
<line x1="580" y1="124" x2="580" y2="184" stroke="#e0e0e0"/>
<text x="160" y="196" font-size="10" fill="#555" text-anchor="middle">0</text>
<text x="265" y="196" font-size="10" fill="#555" text-anchor="middle">4</text>
<text x="370" y="196" font-size="10" fill="#555" text-anchor="middle">8</text>
<text x="475" y="196" font-size="10" fill="#555" text-anchor="middle">12</text>
<text x="580" y="196" font-size="10" fill="#555" text-anchor="middle">16 h</text>
<text x="10" y="218" font-size="13" font-weight="bold">③ 每成功一次的 API 费用 C/p（美元，未含预构建摊销）</text>
<text x="10" y="242" font-weight="bold">EngineAgent</text>
<text x="10" y="256" font-size="10" fill="#555">1.53 美元 ÷ 0.75</text>
<rect x="160" y="228" width="18" height="20" fill="#90caf9" stroke="#1565c0"/>
<text x="184" y="242">2.04 美元</text>
<text x="10" y="270" font-weight="bold">Codex</text>
<text x="10" y="284" font-size="10" fill="#555">14.90 美元 ÷ 0.333</text>
<rect x="160" y="256" width="391" height="20" fill="#ef9a9a" stroke="#c62828"/>
<text x="557" y="270">44.70 美元</text>
<line x1="160" y1="224" x2="160" y2="284" stroke="#9e9e9e"/>
<line x1="580" y1="224" x2="580" y2="284" stroke="#e0e0e0"/>
<text x="160" y="296" font-size="10" fill="#555" text-anchor="middle">0</text>
<text x="265" y="296" font-size="10" fill="#555" text-anchor="middle">12</text>
<text x="370" y="296" font-size="10" fill="#555" text-anchor="middle">24</text>
<text x="475" y="296" font-size="10" fill="#555" text-anchor="middle">36</text>
<text x="580" y="296" font-size="10" fill="#555" text-anchor="middle">48 美元</text>
</svg>
<div class="f19-note">看这张图要抓住的一点：成功率 75% 对 33.3%，按 1/p 折算后，每成功一次的时间是 5.09 h 对 14.46 h（约 2.8 倍）、费用是 2.04 对 44.70 美元（约 22 倍）；基线的平均任务时间 4.82 h 已贴近 5 h 上限，其真实的"直到成功"代价只会更长。即使把预构建摊销加到 EngineAgent 头上（约 3.63 美元每成功一次），结论不变。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 端到端成功率（表 3） | 12 任务 = 3 模型（Qwen3.5-2B、Gemma4-E2B-it、MiniCPM-V 4.6）× 4 引擎–后端对；每次上限 5 h | SWE-Agent、OpenCode、CodeGraph+OpenCode+AgenTracer（DeepSeek-V4-Flash）；Codex（GPT-5.6 Sol） | EngineAgent 9/12（两种模型均是）；Codex 4/12；OpenCode 与组合基线各 1/12；SWE-Agent 0/12。时间 3.82 h / 4.16 h 对 4.78–4.91 h / 4.82 h；费用 1.53 / 11.29 美元对 2.11–2.44 / 14.90 美元 | 层级索引与硬件技能使成功率、时间、费用同时改善 | 每配置似为单次运行；无方差；12 任务规模小 |
| 分阶段成功率（表 4） | 同上 | 同上 | EngineAgent：导出 10/12、主机文本 10/12、主机多模态 10/12、设备文本 9/12、设备多模态 9/12；Codex：6/6/4/6/4；OpenCode：4/4/2/1/1；组合基线：4/4/4/1/1 | 基线主要在主机到设备的过渡处流失；仅增强仓库理解不足以提升设备侧成功 | 阶段间的任务集合未逐任务列出 |
| 失败分类（图 9） | 12 任务 | 同上 | SWE-Agent 与 OpenCode 各缺失 3 处实现并有 5 次图级失败；Codex 在四类中失败 8 例；EngineAgent 消除缺失实现与部署/验证失败，硬件 kernel 失败降为 1/12，剩余 3 例失败为 2 例图级、1 例硬件 kernel | 索引恢复完整修改范围，技能保障部署与验证 | 分类由作者判定，标准未公开 |
| 案例研究（§5.4，图 10、图 11） | Qwen3.5-2B → llama.cpp–Vulkan；MiniCPM-V 4.6 → ExecuTorch–QNN | 四个基线 | Vulkan：EngineAgent 为 Linear Attention kernel 直接构建单元测试并在设备上迭代调试，约 4.5 小时完成；QNN：两次尝试完成导出，基线全部在导出阶段超时 | 单元测试 + 设备调试能定位 kernel 级错误；索引能减少高代价迭代 | 单一案例 |
| 预构建与更新成本（表 5、表 6） | MNN f41d4638、llama.cpp e06088da、MLC-LLM 84050697、ExecuTorch b7781552；MNN 连续 5 次提交 | — | 索引 0.66–1.25 美元、技能 1.83–2.68 美元；每次更新 0.0077 与 0.0646 美元，为初始成本的 0.7% 与 3.5%，合计约 2.5% | 预构建产物可低成本维护 | 只在 MNN 上测了更新 |
| 消融（§5.6，图 12） | EngineAgent 去掉某一组件 | 完整系统 9/12 | 去索引：3/12，探索轮数 42 → 271；去技能：5/12，编译/调试失败 11 → 83 | 两个组件互补 | 未报告消融运行的时间与费用 |

**公平性分析。** 【推导】(1) 基线与 EngineAgent 使用相同的底层模型（DeepSeek-V4-Flash 对应开源 Agent 框架，GPT-5.6 Sol 对应 Codex），这把"框架的贡献"与"模型能力的贡献"分离开来，是本文实验设计的一个优点。(2) 作者为 Codex 开启了目标模式，并为其他基线附加了持续运行触发器，在评估器尚未接受且未超时时恢复 Agent，这缓解了基线"过早终止"的问题，使比较更公平；但恢复提示本身不能替代 auditor 的可执行检查。(3) 时间口径：超时按 5 小时计，基线的平均时间接近上限，所以"EngineAgent 更快"在很大程度上是"基线大多没做完"的另一种表述；更可比的量是 §6 的每成功一次时间。(4) 费用口径：EngineAgent 的 1.53 与 11.29 美元不含预构建，按 §6 摊销后 DeepSeek 配置约 3.63 美元每成功一次，结论不变。(5) 成功判定三条件——主机编译、设备执行、logit 一致——中，前两条是明确的，第三条只说明"只允许归因于硬件差异的可忽略数值漂移"和"预设的数值容差"（§4.4、§5.1），**容差的具体数值、比较的是哪些 token 的 logit、多个测试用例的聚合方式均未给出**，这使外部复现验收标准变得困难。(6) 两个不同底层模型得到完全相同的 9/12 与分阶段计数，可能是框架主导的体现，也可能暗示剩余 3 个失败来自任务本身的难度（2 例图级、1 例硬件 kernel）。(7) 消融只报告了成功率和两个计数指标，没有报告时间与费用。

**区分实测值、上界与估算。** 表 3–表 6 与图 9、图 12 的数字为论文报告的实测值；§6 的每成功代价、Wilson 区间和 §9 的时间分解是本文的估算，不是论文数据。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：证据链是"分阶段表 → 失败分类 → 消融"三者互相印证：基线卡在设备侧（表 4），失败类型是缺失实现与后端失败（图 9），去掉索引或技能会重现对应失败（图 12）。最薄弱的一环是验收容差未公开。</div>

## 11. 局限性与反例

【原文与推导混合】**规模与统计强度。** 12 个任务、每个配置一次运行，§6.4 的区间显示 75% 与 33.3% 的差异在 12 个样本下仍有一定不确定性。**验收标准。** logit 一致的容差未给出；成功不含性能要求，一个正确但很慢的 kernel 也会被判为成功，这与表 1 中维护者"适配"的隐含要求不同。**对已有支持模型的依赖。** 技能构建需要用已支持的模型在真机上验证工作流（§4.3），对于一个全新引擎或全新后端，没有"已支持模型"可用，这一步无法完成。**索引质量。** 九层层级由 prompt 定义、由 Agent 做语义提升，论文只报告了构建费用和只读 auditor 的存在，没有报告索引的准确率或召回率。**更新策略。** 增量更新只在 MNN 上评估（表 6），"累积漂移过多时重建"的触发阈值未说明。**剩余失败。** 2 例图级、1 例硬件 kernel 失败（§5.3）说明层级索引并不能覆盖所有图级语义。

**值得验证的反例一：参考模型距离过远。** 【假设】builder 的差异分析依赖"最相似的参考模型"（§4.4）。如果新模型与所有已支持模型的架构差异极大（例如完全没有注意力层、以状态空间模型为核心的架构），差异几乎覆盖每一层，逐层计划退化为"重写大部分引擎"，索引带来的搜索优势会被实现难度本身淹没。验证方法：在引擎快照上选择一个与现有模型族差异最大的公开模型，记录差异分析输出的层覆盖率与最终成功率，并与参考模型相近的任务对比。

**值得验证的反例二：JIT 后端的阶段边界模糊。** 【假设】论文提到 MNN 的 OpenCL 后端把部分准备推迟到运行时 JIT（§2.1），并称其"逐层对应"离线流程。但如果某个后端的 JIT 会在运行时重写图结构，那么"导出阶段 L5 的修改"与"执行阶段 L5 的修改"之间的边界会随运行时状态变化，预构建的单元测试可能无法覆盖运行时才生成的代码路径。验证方法：对 MLC-LLM–OpenCL 的成功任务统计修改落在哪些层和实例化，并检查是否存在只能在设备上复现的失败。

**值得验证的反例三：验证器本身的容差与硬件差异。** 【假设】不同后端的浮点累积顺序不同，logit 漂移的大小也不同；若容差是按某一后端设定的，可能对另一后端过严或过松。验证方法：对同一模型在四个引擎–后端对上运行已接受的实现，收集 logit 最大绝对误差与相对误差的分布，检查是否存在接近容差边界的用例。

## 12. 面向端侧 AI 编译器的工程迁移

**是否适合迁移。** 【推演】本文的读者场景是小算力 NPU 上的 CNN/AIISP/ViT 编译器：整网融合、图优化、行级 Tile、DDR 与片内 Buffer 规划、跨算子调度和计算–搬运流水线。这篇论文不提供任何算子、融合或调度算法，这些硬件侧问题都不能从它这里得到答案；但它处理的问题——"让一个新模型（或新算子）穿过转换器、图优化、算子注册、tiling、kernel 和运行时分发等多个层次，并在真机上被正确验证"——与算子库适配的工作流高度同构。因此可迁移的是**工作流**：层级化的修改范围定位、预先验证的构建–部署–比对链路、逐层验收与独立的精度比对。

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 九层层级索引（§4.2） | 新算子接入时容易漏改：算子原型注册、形状/dtype 推导、tiling 策略、kernel 实现、编译器图模式匹配、运行时分发分属不同目录 | 把"代码结构图"按编译器职责重组为语义子图，并显式记录跨层依赖 | 论文的九层面向 LLM 引擎；我们的层级应对应编译器流水线：模型转换 → 图优化/融合 pass → 算子注册与推导 → tiling → kernel → 部署与运行时 | 用编译器的 pass 顺序和注册点重定义层级，按芯片架构代际（而非 CPU/Vulkan/QNN）定义实例化 | 索引覆盖率：人工标注的"某算子必须修改的文件集合"中被索引召回的比例 |
| 层实例化（§4.2，图 7） | 同一算子在不同 NPU 架构上有不同 kernel 分支与条件编译 | 同一职责按硬件分别建子图 | 后端键从 CPU/Vulkan/OpenCL/QNN 换为架构代际或 SoC 版本 | 实例化键绑定到架构查询接口 | 各分支被单独测试的比例 |
| 预验证构建技能（§4.3） | 每次适配都重新摸索"转换 → 编译 → 部署到设备 → 推理 → 回传输出"的脚本 | 用已支持算子/模型先打通并固化链路 | 部署工具链不同（ADB 换为设备连接与 HAP 推送工具） | 把两条工作流具体化为模型转换命令与设备部署推理脚本 | 一次打通成功率、重放耗时 |
| 逐层单元测试与渐进验证链（§4.3） | 精度问题只在整网推理时才暴露，难以判断是推导、tiling 还是 kernel 的问题 | 让失败定位到最早违反契约的层 | 算子库已有主机侧单元测试与设备侧系统测试两级 | 为每一层（推导、tiling、kernel）分别建测试，按 tiling 分支扩展 | 定位层与真实根因层的一致率 |
| few-shot 调试技能（§4.3） | 运行时错误码、tiling 错误、精度超差的排查经验散落在个人手中 | 把症状、诊断步骤、恢复动作按层与后端沉淀 | 错误来源是运行时日志与精度比对，而非 Vulkan/QNN 日志 | 按错误码与误差形态建立症状库 | 首次诊断命中率、平均调试轮数 |
| builder–auditor 与规则验证器（§4.4） | 生成代码的 Agent 自我判断"已完成" | 独立审查 + 确定性的精度比对 | 比对对象是算子输出与 golden，而不是 logit | 以 aclnn 接口调用结果与参考实现做逐元素比对，容差由业务定义 | 比对通过率、误接受率 |

**关于融合与调度专项分析。** 本节不适用：本文不是融合或调度类论文，没有融合断点、Tile 高度、Buffer 分配或流水线策略可分析。唯一相关之处是，论文把"模块映射"（L5）、"注意力与 KV cache"（L7）和"算子包装"（L8）分层，恰对应编译器中"融合 pass 在图级决定、kernel 在算子级实现"的分工；若把索引思路用于我们的编译器，融合 pass 对应的层与 kernel 层之间需要显式的跨层依赖边，否则 Agent 会重演"改了融合模式却没改 kernel"的错误。

**【推演】把主循环建成一个"何时做昂贵验证"的调度问题。** 固定参数：每层编辑与单元测试的时间、端到端验证（编译、部署、整网推理）的时间与费用；决策变量：层的实现顺序、每层之后是否触发端到端验证、调试时检索哪一层；状态：已完成层集合、各层单元测试结果、最近一次端到端验证的失败层；约束：层间依赖合法、真机可用；目标：最小化期望墙钟时间。小规模情形（少于十个修改点）可以穷举验证策略得到最优解，实际中使用"每层必做单元测试、每若干层或全部完成后做一次端到端验证"的启发式即可；论文采用的正是后者的极端形式（每层单元测试 + 全部通过后端到端），其最优性没有证明。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：让一个通用 Coding Agent（不提供索引与技能）在我们的算子库上注册一个简单的新激活算子 | 现有人工流程（记录维护者的步骤与耗时） | 是否改全所有注册点、探索轮数、是否完成设备验证、总耗时 | 流程可重复；得到"缺失修改点"的清单 |
| E1 | 最小机制：只为算子库构建层级索引（不建技能），重复 E0 的任务 | E0 | 索引覆盖率、缺失修改点数量、探索轮数 | 缺失修改点显著减少，且索引覆盖率可度量 |
| E2 | 多层任务：接入一个 RoPE 变体（涉及推导、tiling、kernel、UT），加入预验证构建技能与逐层单元测试 | 仅索引（E1） | 各层单元测试通过情况、端到端验证轮数、调试轮数 | 端到端验证轮数低于 E1，失败能定位到层 |
| E3 | 整网：在设备上启用一个包含新算子的 ViT 或 LLM 子图，与参考实现做输出比对 | 原有编译器适配流程 | 端到端正确性（比对误差）、总耗时、API 费用 | 误差在业务容差内，且耗时低于人工基线 |

**E1 的具体设计。** 输入：算子库仓库快照、算子规格（形状范围、dtype、约束）。硬件：开发主机 + 一台目标 NPU 设备。变量：有无索引。采样：同一任务重复 3 次以观察方差。预期现象：有索引时 Agent 修改的文件集合更接近人工清单。失败判据：索引覆盖率低于人工清单的 80%（阈值为示例，需由业务确定），或探索轮数没有下降。下一步排查：检查索引中跨层依赖边是否遗漏了注册宏与 kernel 之间的名字耦合。

**一天内可验证的假设与长期改造。** 一天内：在单个算子库上手工标注一个算子的修改点集合，并检验索引能否覆盖它们；用已支持算子打通"编译 → 部署 → 推理 → 回传 → 比对"脚本。长期：把索引与技能接入 Agent 工作流，建立按架构代际的实例化，并把精度比对容差与 UT/ST 规范对齐。建议模块：索引构建（输入仓库图，输出嵌套图）、技能库（构建脚本、逐层测试、症状库）、审查器（执行测试并返回最早失败层）、比对器（确定性）。优先级：先做 E0/E1，因为索引覆盖率可以在不接触真机的情况下度量。

## 14. 论文总结与知识卡片

**一句话思想**：把引擎的层级知识和经过真机验证的工作流提前沉淀为模型无关的产物，新模型到来后由实现者、调试者和审查者按层推进并以设备侧结果验收。

**核心问题**：端侧 LLM 引擎的模型适配是跨层、跨主机–设备的工程任务，现有 Coding Agent 因缺少层级语义和稳定的验证路径而几乎无法完成。

**关键公式**：论文无显式公式；本文的评价模型 $T_{\text{succ}}=T/p$、$C_{\text{succ}}=C/p$ 与分阶段关系 $p_{\text{e2e}}=p_{\text{export}}\cdot p_{\text{device}\mid\text{export}}$ 用于解读实验。

**核心算法**：阶段 A 构建（CodeGraph → 九层索引；已支持模型 → 构建技能、逐层单元测试、few-shot 调试技能）；阶段 B 主循环（差异分析 → 逐层实现 → 逐层审查 → 端到端验证 → 规则比对）。

**收益机制**：缩小搜索范围（探索轮数 271 → 42）、减少无效构建与调试（失败 83 → 11）、避免过早接受（独立审查与确定性比对）。

**局限性**：小样本单次运行、容差未公开、不检查性能、依赖已支持模型、索引准确率未报告。

**工程迁移价值与下一步实验**：把层级索引与预验证链路用于端侧算子库的新算子接入流程；下一步先做 E0/E1，用人工标注的修改点清单度量索引覆盖率。

**可迁移的设计原则**：
1. **先分层，再定位**：当修改范围跨越多个职责层时，用显式的层级模型而不是代码邻接来确定范围；适用于有清晰分层结构的系统，不适用于层级本身模糊或运行时重写结构的系统。
2. **验证流程要用已知-good 的样本预先打通**：当验证路径本身可能失效时，先解决验证，再解决问题本身；前提是存在一个已知可用的样本。
3. **验收必须可执行且独立**：审查者应执行检查而不是阅读代码，最终判定应尽量交给确定性规则；容差等参数要显式记录，否则结果不可复现。
4. **按增量维护知识**：变更到来时只重查受影响的子图及其邻域；需要警惕累积漂移，并设定重建条件。

## 15. 学习效果测试

1. （概念选择）EngineAgent 把端侧引擎划分为九层的主要目的是：A. 减少代码量；B. 让 Agent 能按职责定位完整的修改范围；C. 替代 CodeGraph；D. 提高推理性能。
2. （概念选择）关于"硬件感知技能"的构建时机，下列哪项与论文一致：A. 在新模型到来时构建；B. 在引擎发布前由维护者手写；C. 在模型到来之前用已支持的模型在真机上验证构建；D. 由规则验证器自动生成。
3. （概念选择）表 4 中给 OpenCode 加上 CodeGraph 与 AgenTracer 后，设备侧成功率仍为 1/12，最能说明：A. 代码图无用；B. 仅增强仓库理解不足以完成设备侧验证；C. 底层模型能力不足；D. 任务本身不可完成。
4. （公式推导）某系统在 12 个任务上成功 3 个，平均耗时 4.9 小时、平均费用 3 美元；另一系统成功 9 个，平均耗时 4 小时、平均费用 12 美元。按 $T/p$ 与 $C/p$ 计算，哪个系统每成功一次更省时间，哪个更省钱？
5. （公式推导）若 $p_{\text{export}}=0.9$、$p_{\text{device}\mid\text{export}}=0.5$，端到端成功率是多少？若要把端到端成功率提高到 0.72，在导出成功率不变的前提下条件概率需要达到多少？
6. （算法手推）在 7.2 的 RoPE 例子中，若 $q=[2,0,0,4]$、$m=2$、$d=4$、base $=10000$，请分别写出交错与半分两种旋转对前两维的输出表达式，并判断二者在位置 0 是否一致。
7. （算法手推）假设差异分析给出的修改项为 {L3: 配置字段, L5: 导出映射, L8: 算子注册, L9: kernel}，而 auditor 在 L8 的单元测试失败并返回"L8 最早失败"。请写出主循环此时的状态（已完成层、当前层、下一个动作），并说明 debugger 会利用哪些输入。
8. （工程设计）要把九层层级改造成面向某个 NPU 算子库的层级，请列出你会定义的层与实例化键，并说明如何度量索引覆盖率。
9. （工程设计）设计一条"预先验证的构建–部署–比对"工作流，使得新算子适配时失败可以被定位到"推导 / tiling / kernel / 部署"中的某一层，说明每层的契约是什么。
10. （反例分析）某个后端在运行时通过 JIT 重写图结构，这对九层索引中的"导出阶段 L5"与"执行阶段 L5"的划分有什么影响？请给出一个验证该影响的实验设计。

## 16. 后续阅读建议

**前置阅读**：了解端侧引擎的两阶段结构，可读 MNN-LLM（Wang et al., 2024，MMAsia '24 Workshops）与 Walle 系统（Lv et al., 2022，OSDI '22），论文在 §2.1 与 §5.1 引用它们作为 MNN 的来源；llama.cpp 与 ExecuTorch 的仓库分别是 [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) 与 [pytorch/executorch](https://github.com/pytorch/executorch)（链接来自论文参考文献）。重点看 converter/exporter 与 runtime 的目录划分，以便对照本文的九层。

**直接相关论文**：通用 Coding Agent 方面有 SWE-Agent（Yang et al., 2024）、OpenHands（Wang et al., 2025b，ICLR '25）与 Agentless（Xia et al., 2025，FSE）；仓库理解方面有 CodePlan（Bairi et al., 2024，FSE）、LocAgent（Chen et al., 2025，ACL 2025）、CodeGraph（McHenry, 2026，[代码](https://github.com/colbymchenry/codegraph)）与 RepoGraph（Ouyang et al., 2025b，ICLR 2025）；调试方面有 AgenTracer（Zhang et al., 2026）与 AgentDebug（Zhu et al., 2025）。这些论文的标题均取自本文参考文献，未逐一核实链接，建议按标题检索。

**后续改进与扩展方向**：移动端部署 Agent 方面有 AgentDeploy（Shen et al., 2026，MobiSys Workshop '26）；算子级 Agent 有 KernelBench（Ouyang et al., 2025a，ICML '25）、GEAK（Wang et al., 2025a，[arXiv:2507.23194](https://arxiv.org/abs/2507.23194)）、KernelAgent（Cheng et al., 2026）与 MobileKernelBench 中的 MoKA（Zou et al., 2026）；自动张量编译有 TVM（Chen et al., 2018，OSDI '18）、Ansor（Zheng et al., 2020）、Roller（Zhu et al., 2022）与 Welder（Shi et al., 2023，OSDI '23）。

**推荐顺序与理由**：先读 §2.1 与 MNN-LLM 的架构描述建立"两阶段三层级"的直观；再读 SWE-Agent 与 CodePlan 理解基线的"代码结构中心"的做法；然后读本文 §3–§4；最后按兴趣读 KernelBench/GEAK，比较"算子级 Agent"与本文"引擎级 Agent"在验证方式上的差别（前者多用数值比对，后者还要求跨层完整性）。

## 17. 参考资料

- 原文：[EngineAgent: Agentizing On-Device LLM Inference Engines with Inference Stack Hierarchy Awareness and Hardware Abilities](https://arxiv.org/abs/2611.14356)，arXiv:2611.14356v1，2026-11-10。
- 论文引用的引擎与工具：[ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)；[pytorch/executorch](https://github.com/pytorch/executorch)；[colbymchenry/codegraph](https://github.com/colbymchenry/codegraph)；[anomalyco/opencode](https://github.com/anomalyco/opencode)。
- 论文引用的带编号文献：DeepSeek-V4（arXiv:2606.19348）；GPT-5 system card（arXiv:2601.03267）；Gemma 3 technical report（arXiv:2503.19786）；GEAK（arXiv:2507.23194）。

<!-- 事实核对记录
- 覆盖范围：arXiv HTML v1（2611.14356v1，cs.OS，2026-11-10），正文 §1–§7、参考文献；无附录、无代码链接；Conference/DOI 字段为空。
- 已核对：表 1（适配日期与后端覆盖）、§1（MNN 42 文件/4.2K 行，ExecuTorch 20 文件/1K 行；18 用例 1 成功）、表 2（失败类别）、§4.2（九层定义、L1–L8/L1–L9、实例化）、§4.3（三类技能）、§4.4（三角色与规则验证器）、表 3、表 4、图 9 文字描述、§5.4 两个案例、表 5、表 6（0.7%/3.5%/2.5%）、§5.6（3/12、271、5/12、83）。
- 论文未给出：logit 容差数值、索引准确率、每任务运行次数、消融的时间与费用、预构建时间、EngineAgent 代码。
- 本文自造并已标注【推演】/【假设】：§6 评价模型与全部折算数值（Wilson 区间、Fisher 单侧 p）、§7.2 RoPE 例子及其数值、§9 时间分解示例、§12 的编译器层级映射、§13 的阈值示例。
- 注意：论文正文中有若干内部交叉引用编号与实际章节不一致（如 §4.1 写作"index (§5)"，实际索引设计在 §4.2），本文按实际章节号引用。
-->
