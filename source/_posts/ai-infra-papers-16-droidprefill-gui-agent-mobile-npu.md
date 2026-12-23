---
title: AI Infra 论文精读（16）：DroidPrefill——以 Prefill 为中心重构手机 NPU 上的 GUI Agent 推理
date: 2026-12-23 16:30:00
categories: [论文精读, LLM on NPU]
tags: [论文精读, ai-infra-papers, AI-Infra, LLM, NPU, 端侧, Prefill, 推理, 性能优化]
math: true
mermaid: true
---

> 论文：Building Fully On-Device GUI Agents with Mobile NPUs（Zhe Dong、Guanyu Cai、Jiliang Wang / 清华大学，Yuchen Jiang / 北京理工大学，arXiv 2026-11）· [arXiv:2611.20772](https://arxiv.org/abs/2611.20772) · 代码：论文未给出公开代码链接 · 本文约 13000 字，阅读约 50 分钟。覆盖范围：arXiv 全文 v1（正文 §1–§7、图 1–7、表 1–2；该版本无附录）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | Building Fully On-Device GUI Agents with Mobile NPUs |
| 作者与机构 | Zhe Dong、Guanyu Cai、Jiliang Wang（清华大学）；Yuchen Jiang（北京理工大学）【原文，作者栏】 |
| 发表时间、会议或期刊 | arXiv:2611.20772v1 [cs.AR]，2026-11-16；HTML 版未标注会议或期刊 |
| 原文与官方代码链接 | [arXiv:2611.20772](https://arxiv.org/abs/2611.20772)；论文未给出代码仓库 |
| 研究领域 | 端侧 LLM 推理、手机 GUI Agent、移动 NPU 系统设计 |
| 研究对象及硬件平台 | 完全端侧的 Android GUI Agent 推理流水线；小米 17 手机（Snapdragon 8 Elite Gen 5），两条运行时：GenieX QAIRT（W4A16，QNN HTP 后端）与 GenieX llama.cpp（Q4_0 GGUF，配置到 Hexagon NPU）【原文，§4.1.1】 |
| 阅读难度与前置知识 | 中等。需要：Transformer 的 prefill/decode 两阶段、KV cache、约束解码、Android 无障碍树（accessibility tree）的基本概念 |
| 复现条件 | 高。需要同款或同代高通手机与 GenieX 运行时、Qwen3-4B-Instruct-2507 的 W4A16/Q4_0 模型、AndroidWorld 基准；论文未公开代码，候选编译与账本规则需自行实现 |

**一句话总结**：GUI Agent 推理天然是"长输入、短输出"的负载，而手机 NPU 的 prefill 吞吐是 decode 吞吐的 80 倍以上，因此 DroidPrefill 把"选下一个动作"改写成在 prefill 结束位置对一组单 token 候选标签做 argmax，并用置信度门控（SPAD）把常见决策直接派发、把困难决策交给短小的结构化续写（SDR）。

**原来有什么问题？** 传统 GUI Agent（如 AndroidWorld 的 T3A/M3A）让模型自由生成思维链和动作，每个交互步要解码几百个 token，而手机 NPU 上 decode 只有每秒十几到二十个 token；同时请求长度在 5K–20K token 之间剧烈波动，与 NPU 部署所需的静态编译上下文档位（context profile）冲突【原文，§2.2–§2.3】。**作者发现了什么？** 第一，QAIRT/W4A16 在 128-token 工作点上 prefill 1,473 tok/s、decode 17.9 tok/s，比值 $\rho\approx82.3$；第二，原始 T3A 请求平均 11.4K（动作）/20.7K（摘要）token，只有 1.8%/25.8%/59.3% 能装进 4K/8K/16K 档位【原文，§2.2–§2.3、图 2、图 3】。**提出了什么？** 语义候选编译（把 UI 状态变成有接地的有限候选集，每个候选一个 token 标签）、高效上下文管理（候选接地的 UI 压缩、有界状态账本、静态前缀优先的缓存友好组装）、以 prefill 为中心的推理（在 prefill 边界读标签 logits，SPAD 快路径 + SDR 回退 + Select-then-Fill）【原文，§3】。**效果如何？** 在 AndroidWorld 上，与自回归 T3A+ 相比，llama.cpp/Q4_0 路径下单步推理延迟 34.8 s → 5.2 s（降低 85.0%），Easy 任务成功率 13.1% → 37.7%（提升 24.6 个百分点）【原文，表 1、§4.2】。**有哪些限制？** 增益集中在 Easy 任务，Medium+Hard 成功率最高只有 7.3%；SPAD 依赖手工标定的阈值和合格操作集合；只在高通 NPU 上评估；真机验证只是代表性任务而非基准规模【原文，§4.2、§5】。

**全文阅读地图**：§2 Motivation 先用实测建立两个失配（prefill–decode 失配、静态–动态失配）并推出两条设计原则；§3 Design 依次给出候选编译、上下文管理和以 prefill 为中心的推理；§4 Implementation and Evaluation 在 AndroidWorld 上做端到端对比、逐项消融、SPAD 策略分析和真机验证；§5 列出局限；§6 Related Work 把本文放在"移动 GUI Agent"与"端侧 LLM 推理"两条脉络的交汇处。读这篇论文的关键是抓住一条因果链：**标签是单 token → 选动作等价于 prefill 边界的一次受限 argmax → 解码 token 数从 318.6 降到 26.7 → 延迟下降**。

## 3. 背景知识与技术演进

### 3.1 技术演进脉络

**第一代：云端大模型驱动的 GUI Agent。** AppAgent、AutoGLM、Mobile-Agent 等把屏幕截图或 UI 结构连同任务说明发给云端多模态大模型，模型自由输出思维链和动作【原文，§6.1 引用 Liu et al. 2024、Zhang et al. 2025、Qin et al. 2025】。当时这样做的原因很简单：只有足够大的模型才能可靠地理解任意 App 界面，而手机本地算力无法承载。其流程是"观察 → 拼 prompt → 云端生成 → 执行 → 用模型总结历史"，复杂度随任务步数 $T$ 线性增长，且每步都包含一次完整的 prefill 和一段长解码。

**第二代：压缩输入与简化动作空间。** 为了降低延迟和成本，AndroidWorld 的 T3A/M3A 把无障碍树序列化为文本并使用简化动作空间；AndroidLab 提出 XML 压缩器；V-Droid 把动作空间离散化，用生成式验证器打分选动作【原文，§4.1.4、§6.1】。这些工作解决了"输入太长、动作格式太自由"的问题，但模型仍然以自回归方式逐 token 生成，decode 仍占主导。

**第三代：把 LLM 推理搬上手机 NPU。** LLM.NPU、ShadowNPU 研究 NPU 中心的异构调度与系统–算法协同设计；PowerInfer-2、LLM in a flash 解决手机上的内存压力；Cai 等人的测量工作系统刻画了移动 LLM 运行时的效率瓶颈；MobileQuant 研究移动友好的量化【原文，§6.2】。这些工作让 4B 级模型在手机 NPU 上跑起来，但它们优化的是"给定的请求"，没有改变 Agent 负载本身的形态。

**本文的位置。** DroidPrefill 不改模型、不做压缩算法创新，而是**重塑负载**：让 Agent 的每一步决策尽量落在 NPU 擅长的 prefill 阶段，把动态变化的上下文压进一个小的静态档位。它是第一个（作者称"据我们所知"）在商用手机 NPU上系统研究移动 GUI Agent 推理的工作【原文，§1 贡献列表】。

**为什么是现在？**【推演】三个条件在 2025–2026 年同时成熟：其一，4B 级指令模型（如 Qwen3-4B-Instruct-2507）开始在简化的 GUI 决策上具备可用的指令跟随能力，使"训练自由"的 Agent 架构成为可能；其二，手机厂商的运行时（如高通 GenieX 的 QAIRT 与 llama.cpp 路径）开始通过静态编译档位支持 LLM，让"档位"成为一个必须在部署时决定的参数；其三，移动 LLM 运行时的测量工作（Cai et al. 2026）把 prefill/decode 的不对称量化出来，为"以 prefill 为中心"提供了数据依据。三者缺一，本文的方案要么没有模型可用，要么没有硬件约束可利用，要么没有动机。

### 3.2 关键前置概念

**Prefill 与 Decode。** 定义：prefill 阶段一次性处理整个 prompt 并生成 KV cache，所有 token 同时可用，高度并行；decode 阶段每次生成一个 token，每个 token 依赖前一个。直观理解：prefill 像批量处理一堆订单，decode 像一条每次只做一个的流水线。最小例子：在 QAIRT/W4A16 上处理 128 个输入 token 需要 $128/1473\approx0.087$ s，而生成 128 个 token 需要 $128/17.9\approx7.15$ s，相差 82 倍【推导，数值来自 §2.2】。

**上下文档位（Context Profile）。** 定义：部署时固定最大上下文容量 $C_{\max}$ 的编译配置；实际请求长度 $C_{\mathrm{req},t}$ 可以变化但不得超过 $C_{\max}$【原文，§2.3、式 4】。直观理解：像提前划定座位数的剧场，座位太多浪费，太少就有人进不来。最小例子：4K 档位下，98.2% 的原始 T3A 请求装不下【推导，$100\%-1.8\%$，数值来自 §2.3】。

**KV cache 与前缀复用。** 定义：prefill 把每层每个 token 的 Key/Value 缓存下来，decode 时直接复用；若两次请求的前缀逐字节相同，前缀的 KV 可以复用而不必重新计算。它与本文的关系：DroidPrefill 把任务不变的静态内容放在 prompt 最前面，并保持字节级一致，就是为了利用这一点【原文，§3.3 "Cache-friendly assembly"、式 8】。

**闭集动作空间与接地（Grounding）。** 定义：把"下一步能做什么"限定为当前界面上可执行操作的有限集合，每个操作绑定到具体的无障碍节点编号。V-Droid、T3A 都用了类似思想【原文，§3.2】。本文把它变成了 prefill 推理的接口：候选既是上下文的一部分，也是输出标签的来源。

**Prefill 边界的 logits。** 定义：prefill 结束后，最后一个位置上的输出经过 LM head 得到词表上的 logits，它就是"如果现在开始 decode，第一个 token 的打分"。它与本文的关系：本文不执行 decode，直接在词表 logits 中取出候选标签对应位置的分数做 argmax【原文，式 9–10】。

**自投机派发（Self-Speculative Dispatch）。** 本文的 SPAD 与经典的投机解码（草稿模型 + 验证模型 + 拒绝采样）不同：它把 prefill 边界的"第一眼"判断当作草稿，用置信度门控决定是否直接执行；接受后后台继续生成只用于一致性检查和遥测，**不会撤销已执行的动作**【原文，§3.4】。LayerSkip 的自投机解码、CALM 的置信自适应计算是相关但不相同的思路【原文，§6.2 引用】。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 云端 GUI Agent（AppAgent、AutoGLM 等） | 大模型自由生成 CoT + 动作 | 模型能力强，格式灵活 | 网络延迟、隐私、依赖连接 | 全部计算留在手机 |
| T3A+（AndroidWorld T3A + AndroidLab XML 压缩） | 文本 UI + 自回归生成动作 | 可端侧部署，输入已压缩 | 仍解码 318.6 token/步；请求均值 11.4K–20.7K token，装不进小档位 | 候选标签单 token；预算内组装到 1,830 token |
| M3A+ | 截图 + 结构化 UI 多模态输入 | 信息更丰富 | 视觉编码开销大，端侧分辨率受限 | 本文也做了混合版本，但发现视觉输入不稳定地提升成功率 |
| V-Droid-offline | 离散动作空间 + 验证器打分 | 候选式选择，解码少 | 原版依赖云端做记忆更新与动作补全；离线版需 8B 验证器 + 4B 辅助模型 | 用同一 4B 模型，账本确定性更新，无需额外摘要调用 |
| 纯截图模型（GUI-Owl 等） | 直接从图像预测动作 | 不依赖无障碍树 | 端侧只能用 512×512 输入，接地精度受损 | 以无障碍树为主，视觉留作可选 |

## 4. 问题定义与瓶颈分析

### 4.1 形式化问题

**输入**：用户任务 $q$、当前 UI 观察 $s_t$（无障碍层级、元素状态、可操作元素元数据，可选截图）、交互状态 $h_t$ 或有界账本 $L_t$。**输出**：下一个可执行动作 $a_t=\pi_\theta(q,s_t,h_t)$【原文，式 1】。**目标**：最小化每步推理关键路径延迟（从模型侧开始处理到动作可执行为止）【原文，§4.1.3】。**硬约束**：请求长度不超过编译档位 $C_{\mathrm{req},t}\le C_{\max}$【原文，式 4】；所有计算在手机本地完成，无远程模型【原文，§3.1】。**评价指标**：任务成功率、每步输入/输出 token、每步推理延迟【原文，§4.1.3】。

**假设**：（i）当前 UI 支持的操作可以由无障碍树枚举；（ii）对合格操作类型，prefill 边界的标签 logits 足够可靠；（iii）运行在 greedy 解码语义下（argmax 即模型的首 token 输出）。这些假设在 §11 逐一检验。

### 4.2 根因与表象

**表象**：T3A+ 在 QAIRT/W4A16 下每步 24.2 s，其中解码 318.6 个 token【原文，表 1】。

**根因一：相位加权成本被 decode 主导。** 按恒定吞吐近似（§6 详述），318.6 个 decode token 折合 $318.6\times82.3\approx26{,}217$ 个 prefill 等效 token，而输入本身只有 4,023 个。也就是说，T3A+ 每步约 87% 的模型时间花在 decode 上【推导】。

**根因二：请求长度分布与静态档位错配。** 原始 T3A 动作请求均值 11.4K token、摘要请求均值 20.7K token，而 NPU 编译档位只有 4K/8K/16K；更大的档位又反过来降低 prefill 与 decode 吞吐【原文，§2.3、图 3、图 4】。

### 4.3 最小反例：为什么"减少总 token 数"是错误目标

【推演】设某方案 A 每步输入 4,023 token、输出 318.6 token（即 T3A+），总 token 4,341.6；方案 B 每步输入 8,000 token、输出 30 token，总 token 8,030，是 A 的 1.85 倍。按 §2.2 的 QAIRT 吞吐计算：

$$T_A=\frac{4023}{1473}+\frac{318.6}{17.9}\approx2.73+17.80=20.53\ \mathrm{s},\qquad T_B=\frac{8000}{1473}+\frac{30}{17.9}\approx5.43+1.68=7.11\ \mathrm{s}.$$

B 的总 token 更多，却快 2.9 倍。结论：在 $\rho$ 很大的硬件上，目标函数必须是**相位加权成本** $C_{\mathrm{req}}+\rho\cdot N_{\mathrm{decode}}$，而不是 $C_{\mathrm{req}}+N_{\mathrm{decode}}$【推导，原文 §2.2 的表述是 "minimizing total token count alone is not the right objective"】。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：DroidPrefill 的两个失配都不是"模型太慢"，而是"负载形态与硬件执行特性不匹配"——一个体现在 token 所属的相位（decode 太多），一个体现在 token 数量的方差（动态请求撞上静态档位）。</div>

## 5. 核心洞察与创新点

### 5.1 创新一：语义候选编译（Semantic Candidate Compilation）

**观察到什么？** GUI 每一步最终只需要从很小的动作空间里选一个动作【原文，§1】。**为什么可利用？** 如果动作能被枚举并绑定到具体节点，模型就不必生成坐标或节点编号，只需在有限集合里做选择；而"选择"恰好是 prefill 边界 logits 能免费提供的信号。**改变了哪一步？** 把传统流水线中"模型生成操作类型 + 目标 + 参数"这一步，替换为"系统编译候选 → 模型选标签"。候选 $c_i=(k_i,g_i,d_i,\sigma_i)$ 分别是操作类型、内部接地、面向模型的语义描述和可选值槽【原文，式 5–6】。**收益来源**：减少解码计算（去掉接地与参数生成），同时消除接地失败这一类错误。**代价**：候选生成依赖无障碍树的完整性；候选集合可能漏掉必要动作，所以还要加入 OpenApp、Back、Home、Wait、方向 Swipe、Complete、Speak 等全局或终止操作【原文，§3.2】。**去掉会怎样？** 退化为 V-Droid 式的离散动作空间但没有单 token 标签，无法在 prefill 边界读出决策。

**关键设计：每个候选一个 token。** 候选经过滤后从"经分词器验证的词表"中获得紧凑标签（A、B、C、D……），"每个标签在部署的分词器下由一个 token 表示，并映射到当前交互步唯一的执行器载荷"【原文，§3.2】。候选描述保留会改变动作效果的状态信息，例如写成 "Tap [Wi-Fi switch; currently on; tapping turns it off]" 而不是 "Tap [Wi-Fi]"【原文，§3.2】。

### 5.2 创新二：高效上下文管理（Efficient Context Management）

**观察到什么？** 直接序列化无障碍层级包含大量与决策无关的信息（空容器、重复子节点、绝对坐标、框架元数据），而 T3A 风格的 Agent 每步还要额外调用一次模型做历史摘要【原文，§3.3、§3.3.1、§3.3.2】。**改变了哪一步？** 从"先拼完整 prompt 再截断"改为"先在任务说明、UI 证据、任务状态、候选描述和结构化输出之间分配预算，再序列化"【原文，§3.3、式 7】。具体包括：（i）候选接地的 UI 压缩（CGUC）：只保留区分候选所需的证据，被动标签挂到最近的可操作祖先上；（ii）有界状态账本（BSL）：从转移 $(s_{t-1},a_{t-1},s_t)$ 确定性更新，记录当前 Activity、最近操作、观察到的 UI 变化、已达子目标、重复无效动作，在固定条目预算内合并或删除；（iii）缓存友好组装：静态内容（系统指令、动作协议、输出契约、任务说明、固定示例）字节级不变地放在前面，动态内容（前台 Activity、压缩 UI、账本、候选、选择查询）放在后面【原文，式 8】。**收益来源**：减少 prefill token（4,023 → 1,830，降 54.5%）、去掉每步一次摘要调用、为前缀 KV 复用创造条件。**代价**：压缩与账本规则可能丢失信息；账本在超长任务中仍可能丢失状态【原文，§5】。

### 5.3 创新三：以 Prefill 为中心的推理（Prefill-Centric Inference）

**观察到什么？** 候选语义已经在 prefill 中被处理，那么"选哪个"可以直接从边界 logits 读出。**改变了哪一步？** 把"解码出动作"变成"读 logits + 门控"：（i）在请求末尾放置候选表并以 "Decision:" 结束，prefill 后读取每个合法标签的 logit $z_{t,i}=f_\theta(x_t)[\ell_i]$，取 $\hat c_t=\arg\max_i z_{t,i}$，此时不提交任何 token【原文，式 9–10】；（ii）SPAD：当置信度裕度 $m_t\ge\tau$ 且操作类型合格时直接执行【原文，式 11、式 13–14】；（iii）SDR：不合格时屏蔽首位置的候选标签，从同一 KV cache 续写 "Pending=…; Evidence=…; Action=<标签>" 的紧凑格式【原文，§3.4】；（iv）Select-then-Fill：只有 Type、Speak 这类带值槽的操作才额外生成文本，且填充阶段不能改变已选的操作和目标【原文，式 12】。**收益来源**：解码 token 从 318.6 降到 26.7（降 91.6%）【原文，§4.2】；SPAD 让 24.7% 的决策在 0.9 s 内就绪，而走 SDR 的决策需要 5.8 s【原文，§4.4】。**代价**：阈值与合格集合需要手工标定；接受后后台仍继续生成，节省的是延迟而不是算力或能耗【原文，§3.4】。

**哪些是真正的新思想？** 【推演】本文的"新"主要在于三件事的组合方式：闭集候选（已有，V-Droid/T3A）+ 单 token 标签（工程技巧）+ 在 prefill 边界读取并用置信度门控派发（新组合）。它本质上等价于"把一个生成任务改写成带约束解码的分类任务，并复用分类头的首步输出"。工程贡献在于把这一思路在商用手机的两种运行时上完整跑通并做了消融。

### 5.4 新旧方案对照与数据流

| 维度 | 传统 T3A+ | DroidPrefill |
|---|---|---|
| 动作空间 | 开放生成（操作 + 目标 + 参数） | 闭集候选，单 token 标签 |
| 模型输出 | CoT + 动作 JSON，均值 318.6 token/步 | 边界 logits；仅困难决策续写，均值 26.7 token/步 |
| 历史管理 | 每步额外一次模型摘要调用 | 确定性账本，无模型调用 |
| UI 表示 | AndroidLab XML 压缩 | 候选接地的 UI 压缩 |
| 输入长度 | 4,023 token/步 | 1,830 token/步 |
| 延迟（QAIRT/W4A16） | 24.2 s/步 | 4.6 s/步 |

【推导，据 §3.1 与图 5 整理】两代流水线的数据流对照：

```text
 T3A+（每个交互步）                          DroidPrefill（每个交互步）
 ───────────────────────                     ─────────────────────────────────────────────
 任务 q + 压缩 XML + 历史                    任务 q + 无障碍树 + 账本 L_t
        │                                            │ ① 候选编译  C_t = F(q, L_t, G(s_t))
        ▼                                            ▼
 一次 Prefill（4,023 token）                   ② 预算内组装 x_t = [静态前缀 ; 动态后缀]
        │                                       候选表置于末尾，以 "Decision:" 结束
        ▼                                            │
 自由解码 CoT + 动作（318.6 token）              ③ 一次 Prefill → 读标签 logits z_{t,i}
        │                                            │
        ▼                                       m_t ≥ 0.6 且操作合格？
 执行动作                                       ┌────┴─────┐
        │                                      是│          │否
        ▼                                        ▼          ▼
 模型摘要历史（再一次调用）                  ④a SPAD 派发   ④b 屏蔽标签 → SDR 续写
                                                 │          │
                                                 └────┬─────┘
                                                      ▼
                                   ⑤ 候选带值槽 σ≠∅ → Select-then-Fill 生成 v_t
                                                      ▼
                                   ⑥ 校验候选仍有效 → 执行 → 确定性更新 L_{t+1}
```

**图 A（§5）：DroidPrefill 每个交互步的机制总图——候选编译 → 预算内组装 → 一次 prefill 读 logits → SPAD / SDR 分流 → Select-then-Fill → 执行并更新账本**

```mermaid
graph TD
  subgraph CPU["主机 / CPU 侧（每个交互步）"]
    OBS["observe_ui()：无障碍树 s_t"] --> COMP["① 候选编译<br/>C_t = F(q, L_t, G(s_t))<br/>每个候选绑定 1 个 token 标签"]
    LED["有界状态账本 L_t<br/>确定性更新，不调用模型"] --> COMP
    COMP --> ASM["② 预算内组装 x_t<br/>静态前缀（字节级不变）+ 动态后缀<br/>候选表置于末尾，以 Decision: 结尾"]
  end
  subgraph NPU["NPU（QAIRT W4A16：prefill 1,473 tok/s，decode 17.9 tok/s）"]
    ASM --> PF["③ 一次 Prefill<br/>时间 ≈ C_req / P_prefill<br/>不提交任何 token"]
    PF --> LG["读候选标签 logits z_t,i<br/>取前两名，m_t = z(1) − z(2)"]
    LG --> GATE{"m_t ≥ τ = 0.6<br/>且操作类型合格？"}
  end
  subgraph ACT["执行路径"]
    GATE -->|"是：24.7% 的决策"| SPAD["④a SPAD 立即派发<br/>关键路径 0 个 decode token，约 0.9 s"]
    GATE -->|"否"| SDR["④b SDR 续写<br/>屏蔽首位置标签，从同一 KV cache 续写<br/>Pending=…，Evidence=…，Action=X，约 5.8 s"]
    SPAD --> FILL["⑤ Select-then-Fill<br/>仅带值槽的操作（Type、Speak）额外生成 v_t"]
    SDR --> FILL
    FILL --> EXE["⑥ 校验候选仍有效 → 执行<br/>→ 确定性更新账本"]
  end
  EXE --> OBS
  EXE --> LED
  classDef cpu fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef npu fill:#ffe082,stroke:#f9a825,color:#000;
  classDef act fill:#c8e6c9,stroke:#2e7d32,color:#000;
  classDef dec fill:#ef9a9a,stroke:#c62828,color:#000;
  class OBS,COMP,LED,ASM cpu;
  class PF,LG,SDR npu;
  class SPAD,FILL,EXE act;
  class GATE dec;
```

看这张图要抓住的一点：模型只在 NPU 上做"一次 prefill + 读标签 logits"，动作选择在边界处完成；只有裕度或类型不合格时才进入 decode（SDR），而候选编译与账本更新全在 CPU 侧、不调用模型。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值范围 | 是否决策变量 |
|---|---|---|---|---|
| $T$ | 一个任务的交互步数 | 步 | 正整数 | 否 |
| $C_{\mathrm{req},t}$ | 第 $t$ 步请求的 token 数 | token | $\le C_{\max}$ | 是（由组装策略决定） |
| $C_{\max}$ | 编译档位容量 | token | 4K/8K/16K | 部署时固定 |
| $N_{\mathrm{decode},t}$ | 第 $t$ 步关键路径上的解码 token 数 | token | $\ge0$ | 是（由 SPAD 门控决定） |
| $P_{\mathrm{prefill}},P_{\mathrm{decode}}$ | prefill/decode 吞吐 | token/s | 正实数 | 否（硬件/运行时给定） |
| $\rho$ | 相位比 $P_{\mathrm{prefill}}/P_{\mathrm{decode}}$ | 无量纲 | 实测 82.3 或 45.8 | 否 |
| $z_{t,i}$ | 候选 $i$ 的标签 logit | 无量纲 | 实数 | 否（模型输出） |
| $m_t$ | 前两名 logit 裕度 | 无量纲 | $\ge0$ | 否 |
| $\tau$ | SPAD 裕度阈值 | 无量纲 | 0.6 | 是（策略超参） |
| $R_{\mathrm{dec}},R_{\mathrm{tpl}}$ | 续写预留、模板与运行时开销预留 | token | 正整数 | 是（部署配置） |

### 6.2 式 2 与式 3：延迟模型与相位比

**要解决什么问题？** 把"decode 很贵"这一直觉变成可比较的量。**出发点**：一个任务的模型时间等于各步 prefill 时间加解码时间之和【原文，式 2】：

$$T_{\mathrm{model}}\approx\sum_{t=1}^{T}\left(T_{\mathrm{prefill},t}+N_{\mathrm{decode},t}\cdot t_{\mathrm{decode}}\right).$$

**变换依据**：恒定吞吐近似，即 $T_{\mathrm{prefill},t}\approx C_{\mathrm{req},t}/P_{\mathrm{prefill}}$，$t_{\mathrm{decode}}\approx1/P_{\mathrm{decode}}$。代入并除以 $1/P_{\mathrm{prefill}}$：

$$T_{\mathrm{model}}\approx\frac{1}{P_{\mathrm{prefill}}}\sum_{t=1}^{T}\left(C_{\mathrm{req},t}+\rho\,N_{\mathrm{decode},t}\right),\qquad \rho=\frac{P_{\mathrm{prefill}}}{P_{\mathrm{decode}}}$$

【推导】。**每一项的含义**：括号内是"prefill 等效 token 数"，$\rho N_{\mathrm{decode}}$ 表示 $N$ 个 decode token 相当于 $\rho N$ 个输入 token 的延迟。**成立条件**：吞吐不随上下文长度显著变化；忽略 prefill 与 decode 之间的切换开销；decode 逐 token 串行。**边界**：原文的 $\rho$ 是在 128-token 工作点测得，而 §2.3 与图 4 表明更大的 KV 占用会降低吞吐，所以对 2K–5K 的请求，这个模型给出的是**乐观下界**。

**手算（一）：传统自回归与 prefill 中心两条路径的单步延迟。** 使用表 1 中 A11y-only、QAIRT/W4A16 的数据【原文，表 1】与 §2.2 的吞吐：

| 项目 | T3A+ | DroidPrefill-A11y |
|---|---|---|
| 输入 $C_{\mathrm{req}}$ | 4,023.0 | 1,830.4 |
| 输出 $N_{\mathrm{decode}}$ | 318.6 | 26.7 |
| $T_{\mathrm{prefill}}=C/1473$ | $2.731$ s | $1.243$ s |
| $T_{\mathrm{decode}}=N/17.9$ | $17.799$ s | $1.492$ s |
| 模型估计合计 | $20.53$ s | $2.73$ s |
| 实测（表 1） | $24.2$ s | $4.6$ s |
| 未解释部分 | $3.67$ s（15.2%） | $1.87$ s（40.5%） |
| decode 占模型估计的比例 | $86.7\%$ | $54.5\%$ |

【推导】逐项计算：$4023.0/1473=2.731$；$318.6/17.9=17.799$；$1830.4/1473=1.243$；$26.7/17.9=1.492$。模型估计的加速比为 $20.53/2.73=7.5\times$，实测加速比为 $24.2/4.6=5.3\times$（原文报 5.2×）。

对 llama.cpp/Q4_0 路径同样计算：T3A+ 为 $4917.4/897.7=5.478$ s 加 $249.4/19.6=12.724$ s，合计 $18.20$ s，实测 $34.8$ s；DroidPrefill 为 $1833.4/897.7=2.042$ s 加 $33.0/19.6=1.684$ s，合计 $3.73$ s，实测 $5.2$ s【推导】。

**解读**：（i）传统路径的 decode 占比接近 87%，这是"以 prefill 为中心"能奏效的根本原因；（ii）即使 DroidPrefill 把解码压到 26.7 个 token，decode 仍占模型估计的一半以上，说明在 $\rho\approx80$ 的硬件上，decode 的边际成本极高；（iii）实测与估计的差距在 T3A+ 的 llama.cpp 路径上最大（18.2 s 对 34.8 s），与原文"KV 占用接近容量时吞吐下降"的观察一致【原文，§2.3】。

<div class="f16-figB">
<style>
.f16-figB{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f16-figB .f16-title{font-weight:bold;color:#222;margin-bottom:4px;}
.f16-figB .f16-legend{font-size:12px;color:#444;margin-bottom:6px;}
.f16-figB .f16-sw{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #999;}
.f16-figB .f16-note{font-size:12px;color:#333;margin-top:6px;}
.f16-figB svg text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,"PingFang SC","Microsoft YaHei",sans-serif;fill:#222;}
</style>
<div class="f16-title">图 B（§6.2）：传统自回归路径 vs prefill 中心路径的单步模型时间线（QAIRT/W4A16，恒定吞吐估计，一条泳道 = 一个交互步的模型关键路径）</div>
<div class="f16-legend"><span class="f16-sw" style="background:#e3f2fd;border-color:#1565c0;"></span>Prefill（1,473 tok/s）<span class="f16-sw" style="background:#ffe0b2;border-color:#ef6c00;"></span>Decode（17.9 tok/s）<span class="f16-sw" style="background:#fff;border:1px dashed #999;"></span>实测中未被模型解释的运行时开销<span class="f16-sw" style="background:#fff;"></span>横轴：秒（同一比例尺）</div>
<svg viewBox="0 0 720 250" style="width:100%;max-width:680px;" xmlns="http://www.w3.org/2000/svg">
<line x1="130" y1="215" x2="700" y2="215" stroke="#999" stroke-width="1"/>
<line x1="130" y1="212" x2="130" y2="218" stroke="#999"/><text x="130" y="232" font-size="11" text-anchor="middle">0</text>
<line x1="245" y1="212" x2="245" y2="218" stroke="#999"/><text x="245" y="232" font-size="11" text-anchor="middle">5</text>
<line x1="360" y1="212" x2="360" y2="218" stroke="#999"/><text x="360" y="232" font-size="11" text-anchor="middle">10</text>
<line x1="475" y1="212" x2="475" y2="218" stroke="#999"/><text x="475" y="232" font-size="11" text-anchor="middle">15</text>
<line x1="590" y1="212" x2="590" y2="218" stroke="#999"/><text x="590" y="232" font-size="11" text-anchor="middle">20 s</text>
<text x="0" y="50" font-size="13" font-weight="bold">T3A+</text>
<text x="0" y="66" font-size="11" fill="#555">输入 4,023 tok</text>
<text x="0" y="80" font-size="11" fill="#555">输出 318.6 tok</text>
<rect x="130" y="40" width="62.8" height="30" fill="#e3f2fd" stroke="#1565c0"/>
<text x="161" y="60" font-size="11" text-anchor="middle">2.731</text>
<rect x="192.8" y="40" width="409.4" height="30" fill="#ffe0b2" stroke="#ef6c00"/>
<text x="397" y="60" font-size="12" text-anchor="middle">decode 17.799 s（318.6 tok ÷ 17.9 tok/s）</text>
<rect x="602.2" y="40" width="84.4" height="30" fill="none" stroke="#999" stroke-dasharray="4,3"/>
<text x="130" y="34" font-size="11" fill="#1565c0">prefill 2.731 s（4,023 ÷ 1,473）</text>
<text x="687" y="34" font-size="11" fill="#777" text-anchor="end">未解释 3.67 s</text>
<text x="130" y="86" font-size="11" fill="#333">模型估计合计 20.53 s · 实测 24.2 s · decode 占模型估计 86.7%</text>
<text x="0" y="135" font-size="13" font-weight="bold">DroidPrefill</text>
<text x="0" y="149" font-size="11" fill="#555">A11y-only</text>
<text x="0" y="163" font-size="11" fill="#555">输入 1,830.4 tok</text>
<text x="0" y="177" font-size="11" fill="#555">输出 26.7 tok</text>
<rect x="130" y="125" width="28.6" height="30" fill="#e3f2fd" stroke="#1565c0"/>
<rect x="158.6" y="125" width="34.3" height="30" fill="#ffe0b2" stroke="#ef6c00"/>
<rect x="192.9" y="125" width="42.9" height="30" fill="none" stroke="#999" stroke-dasharray="4,3"/>
<text x="130" y="119" font-size="11" fill="#1565c0">prefill 1.243 s</text>
<text x="158.6" y="171" font-size="11" fill="#ef6c00">decode 1.492 s</text>
<text x="242" y="145" font-size="11" fill="#777">← 未解释 1.87 s</text>
<text x="242" y="160" font-size="11" fill="#333">模型估计合计 2.73 s · 实测 4.6 s</text>
<text x="130" y="196" font-size="11" fill="#333">decode 占模型估计 54.5%；即使只解码 26.7 个 token，decode 仍占模型时间一半以上</text>
</svg>
<div class="f16-note">看这张图要抓住的一点：相位比 ρ = 1,473 / 17.9 = 82.3，1 个 decode token 的时间约等于 82 个 prefill token。T3A+ 的 318.6 个输出 token 把 86.7% 的模型时间压在 decode 上；DroidPrefill 靠"边界读 logits + 有界续写"把 decode 压到 26.7 个 token，模型估计从 20.53 s 降到 2.73 s（实测 24.2 s → 4.6 s）。</div>
</div>

### 6.3 式 4 与式 7：静态档位下的预算约束

**要解决什么问题？** 保证动态请求总能装进静态编译的档位。**公式**【原文，式 7】：

$$T_\theta(x_t)+R_{\mathrm{dec}}+R_{\mathrm{tpl}}\le C_{\max}.$$

**每一项含义**：$T_\theta(\cdot)$ 是部署分词器的 token 计数；$R_{\mathrm{dec}}$ 为结构化续写预留；$R_{\mathrm{tpl}}$ 为聊天模板与运行时开销预留；带参数的动作若被选中，使用单独的、同样有界的填充请求。**成立条件**：分词器与运行时一致；动态部分的各个子项（Activity、压缩 UI、账本、候选、查询）有各自的上界，压缩器能在总量超预算时继续裁剪。论文未给出 $R_{\mathrm{dec}}$、$R_{\mathrm{tpl}}$ 的具体数值，也未说明超预算时的裁剪顺序【原文未明确说明】。

**手算（二）**【推演，数值自造】：取 $C_{\max}=4096$，$R_{\mathrm{dec}}=64$，$R_{\mathrm{tpl}}=32$，则 $x_t$ 可用 $4{,}000$ token。设静态前缀 $600$（系统指令 $200$ + 动作协议 $150$ + 输出契约 $80$ + 任务说明 $70$ + 固定示例 $100$），动态后缀 $1{,}200$（Activity $20$ + 压缩 UI $800$ + 账本 $180$ + 候选表 $180$ + 查询 $20$），合计 $1{,}800$，剩余 $2{,}200$。若某一步 UI 特别复杂，压缩 UI 涨到 $3{,}000$，总量 $3{,}600$ 仍在预算内；若涨到 $3{,}700$，总量 $4{,}300$ 超出 $300$，需要按预设优先级裁剪（例如先合并账本中重复的无效动作条目，再压缩非候选引用的被动标签）。

### 6.4 式 5、式 6：候选编译

$$\mathcal{C}_t=F\!\left(q,L_t,G(s_t)\right),\qquad c_i=(k_i,g_i,d_i,\sigma_i)$$

【原文，式 5–6】。$G(s_t)$ 抽取当前 UI 支持的操作，$F$ 依据任务 $q$ 与账本 $L_t$ 做过滤。**含义**：这是一个确定性的、不调用模型的编译过程；前台 Activity 与账本状态用于抑制冗余或过期的操作（例如重新打开当前应用、重复执行没有引起 UI 变化的动作）【原文，§3.2】。

### 6.5 式 9 与式 10：为什么"候选标签 = 1 token"使选动作等价于 prefill 边界 argmax

**要解决什么问题？** 证明"不执行 decode 就能得到动作选择"在数学上是严格的，而不是近似。

**推导**【推导】。设请求 $x_t$ 以 "Decision:" 结尾，prefill 后最后一个位置的隐藏状态为 $h_L$，LM head 给出词表 logits $z=f_\theta(x_t)\in\mathbb{R}^{|V|}$，下一个 token 的分布为 $p(v\mid x_t)=\mathrm{softmax}(z)_v$。若采用 greedy 解码，模型的第一个输出 token 是 $y_1=\arg\max_{v\in V}z_v$。若进一步把解码约束在候选标签集合 $\{\ell_i\}$ 上（对非标签位置做 logits 屏蔽），则

$$y_1=\arg\max_{i:\,c_i\in\mathcal{C}_t}z_{\ell_i}=\arg\max_{c_i\in\mathcal{C}_t}z_{t,i}=\hat c_t,$$

这正是式 10。因此，**在 prefill 边界取候选标签的 argmax，与"屏蔽所有非标签 token 后执行一步 greedy decode"的输出完全相同**，但省掉了那一步 decode 的执行（在 QAIRT 上约 $1/17.9=56$ ms）以及后续所有 token。

**成立条件与边界**：（i）标签必须是单 token，否则第一个 token 只能区分标签前缀，式 10 需要扩展为逐 token 的束搜索；（ii）必须是 greedy 语义，若用温度采样，argmax 不等于采样结果；（iii）prompt 必须让模型"知道"现在该输出标签，本文通过候选表置于末尾并以 "Decision:" 结束来实现；（iv）模型对标签的偏好要有意义，这依赖于描述 $d_i$ 的质量与模型的指令跟随能力——论文在推理格式上做了训练自由的设置，因此这一条只能靠实验保证。

**推论**：候选数量受单 token 标签数量限制【推演】。论文未说明候选上限，若以单个大写字母为标签，上限是字母表大小量级；对可操作元素很多的界面，过滤规则 $F$ 必须更激进，否则会漏掉正确动作。

### 6.6 式 11、13、14：SPAD 的裕度判定

**公式**【原文，式 13–14】：$m_t=z_{t,(1)}-z_{t,(2)}$，当 $\mathrm{Eligible}(\hat c_t,s_t,L_t)=\mathrm{TRUE}$ 且 $m_t\ge\tau$ 时派发，评估中 $\tau=0.6$。

**每一项含义**：$z_{t,(1)},z_{t,(2)}$ 是得分最高的两个候选。**为什么用 logit 差而不是概率？**【推导】logit 差直接对应两个候选的概率比：$p_{(1)}/p_{(2)}=\exp(m_t)$。$\tau=0.6$ 意味着只要求第一名是第二名的 $e^{0.6}\approx1.82$ 倍。这是一个**相对**置信度，不要求第一名本身的概率很高。**成立条件**：logit 尺度在不同模型和量化格式下可比——这正是 §10 中 W4A16 与 Q4_0 成功率相差 14.7 个百分点所暴露的风险。

**手算（三）**【推演，logit 数值自造，候选取原文 §3.4 的示例】。候选：A. Tap [Internet; Networks available]；B. Press Back；C. Swipe down；D. Complete the task。

- 情形甲：$z=[3.1,\,2.3,\,0.4,\,-1.0]$。$m=3.1-2.3=0.8\ge0.6$，第一名是 Tap（合格类型）。$\mathrm{softmax}$：$e^{3.1}=22.20$，$e^{2.3}=9.97$，$e^{0.4}=1.49$，$e^{-1.0}=0.37$，和为 $34.03$，概率 $[0.652,\,0.293,\,0.044,\,0.011]$。第一名的概率只有 65%，但相对第二名已是 2.2 倍，SPAD 接受。
- 情形乙：$z=[2.4,\,0.3,\,2.1,\,-0.5]$。$m=2.4-2.1=0.3<0.6$，拒绝，进入 SDR。概率：$e^{2.4}=11.02$，$e^{0.3}=1.35$，$e^{2.1}=8.17$，$e^{-0.5}=0.61$，和为 $21.15$，概率 $[0.521,\,0.064,\,0.386,\,0.029]$。
- 情形丙：$z=[-0.5,\,0.2,\,-1.0,\,2.5]$。$m=2.5-0.2=2.3\ge0.6$，但第一名是 Complete，不属于合格类型（"没有 Complete、破坏性或返回答案的操作进入快路径"【原文，§4.4】），拒绝，进入 SDR。

### 6.7 式 12：Select-then-Fill

$$a_t=\begin{cases}\Phi(\hat c_t),&\sigma(\hat c_t)=\varnothing,\\[2pt]\Phi(\hat c_t,v_t),&\sigma(\hat c_t)\ne\varnothing,\end{cases}\qquad v_t=f^{\mathrm{fill}}_\theta(q,s_t,L_t,\hat c_t)$$

【原文，式 12】。$\Phi$ 把候选与可选值绑定成 Android 可执行动作。**含义**：值生成是一个独立的、有界的请求，使用同一模型但不能改变操作与目标。**收益**：Tap、Back、Home、Swipe、Wait、Complete 都不需要任何自由生成【原文，§3.4】。

### 6.8 加候选描述是否一定划算？

【推演】候选表会让 prompt 增加 $\Delta C$ 个 token，但节省 $\Delta N$ 个 decode token。划算的条件是 $\Delta C<\rho\,\Delta N$。在 QAIRT 上，$\Delta C=800$ 个 token 只要换来 $\Delta N\ge10$ 个 decode token 就回本（$10\times82.3=823>800$）。实测中 DroidPrefill 的输入比 T3A+ 少，说明候选描述的增量被 UI 压缩与账本吸收了【原文，表 1】。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：式 10 不是"近似 decode"，而是在"单 token 标签 + greedy + 屏蔽非标签 token"三个条件下，与第一步 decode 完全等价；SPAD 的 $\tau=0.6$ 只要求第一名的概率是第二名的 1.82 倍，是相对置信度而非绝对置信度。</div>

## 7. 算法执行流程

### 7.1 整体流程与模块拆解

【原文，§3.1–§3.4；流程图见 §5.4】

| 步骤 | 输入 | 输出 | 关键操作 | 依赖 | 开销 |
|---|---|---|---|---|---|
| ① 候选编译 | $q,L_t,s_t$ | $\mathcal{C}_t=\{c_i\}$，单 token 标签 | 枚举可见且启用的可点击/长按/可编辑/可滚动元素，被动文本并入可操作祖先，去重，加入全局操作，按账本过滤 | 无障碍树解析 | CPU 侧，论文未量化 |
| ② 预算内组装 | $\mathcal{C}_t,q,L_t$，压缩后的 UI | $x_t=[x^{\mathrm{static}};x^{\mathrm{dynamic}}_t]$ | 按式 7 分配预算，静态前缀字节级不变 | 分词器 | CPU 侧 |
| ③ Prefill + 读 logits | $x_t$ | $z_{t,i}$，KV cache | 一次 prefill；取标签位置 logits；取前两名 | NPU | $C_{\mathrm{req}}/P_{\mathrm{prefill}}$ |
| ④a SPAD 派发 | $\hat c_t$，$m_t\ge\tau$，合格 | 动作可执行 | 立即执行；后台续写用于记录 | 执行器 | 关键路径 $0$ 个 decode token |
| ④b SDR | KV cache | "Pending=…;Evidence=…;Action=X" | 屏蔽首位置标签后续写；在 "Action=" 后读标签 | NPU decode | 约 30 token |
| ⑤ 填充 | $\hat c_t,\sigma\ne\varnothing$ | 文本值 $v_t$ | 独立有界请求 | NPU | 与值长度成正比 |
| ⑥ 校验与更新 | $a_t,s_{t+1}$ | $L_{t+1}$ | 验证候选仍有效、值已具备；执行；确定性更新账本 | 执行器 | CPU 侧 |

**伪代码**【推导，据 §3 整理】：

```text
for each interaction step t:
    s_t  <- observe_ui()                               # 无障碍树（可选截图）
    C_t  <- compile_candidates(q, L_t, G(s_t))         # 式 5；每个 c_i 分配单 token 标签 l_i
    x_t  <- assemble_budgeted(q, s_t, L_t, C_t, C_max) # 式 7、式 8；静态前缀在前
    assert len_tok(x_t) + R_dec + R_tpl <= C_max
    kv, z_full <- prefill_only(x_t)                    # 不提交任何 token
    for i in 1..|C_t|: z[i] <- z_full[label_id(l_i)]   # 式 9
    (i1, i2) <- top2(z); m <- z[i1] - z[i2]            # 式 13
    if eligible(C_t[i1], s_t, L_t) and m >= tau:       # 式 14
        choice <- i1; dispatch_now(choice)             # 后台可继续解码做一致性记录
    else:
        mask_label_tokens_at_first_position()
        text <- continue_decode(kv, stop_at="Action=") # SDR
        choice <- argmax_i kv.logits_after("Action=")[label_id(l_i)]
    if slot(C_t[choice]) != EMPTY:
        v <- fill(q, s_t, L_t, C_t[choice])            # 式 12，独立有界请求
    if not still_valid(C_t[choice]): goto recompile
    execute(bind(C_t[choice], v))                      # 式 12 的 Φ
    s_{t+1} <- observe_ui(); L_{t+1} <- update(L_t, s_t, a_t, s_{t+1})
```

**图 B′（§7.1）：一个交互步内主机 / CPU、NPU 运行时与执行器之间的时序——SPAD 与 SDR 的分叉点在"读完 logits 之后"**

```mermaid
sequenceDiagram
  participant C as 主机 / CPU
  participant N as NPU 运行时
  participant E as 执行器
  C->>C: ① 候选编译 C_t，每个候选 1 个 token 标签
  C->>C: ② 预算内组装 x_t，静态前缀在前
  C->>N: prefill_only(x_t)，不提交任何 token
  N-->>C: KV 句柄 + 末位置 logits
  C->>C: 读标签 logits z_t,i，取前两名得 m_t
  alt m_t ≥ 0.6 且操作类型合格：SPAD 快路径
    C->>E: 立即执行候选动作
    N-->>N: 后台继续解码做一致性记录，不计入关键路径
  else 裕度不足或类型不合格：SDR
    C->>N: continue_decode，屏蔽首位置标签，停于 Action=
    N-->>C: Pending=…，Evidence=…，Action=X
    C->>C: 在 Action= 后重读标签 logits
  end
  opt 候选带值槽（Type、Speak）
    C->>N: fill：独立有界请求，生成 v_t
    N-->>C: 文本值 v_t
  end
  C->>E: 校验候选仍有效，执行 Φ(候选, v_t)
  E-->>C: 新观察 s_t+1
  C->>C: 确定性更新账本 L_t+1
```

**为什么 SDR 要屏蔽首位置的候选标签？**【推导】如果允许模型在续写的第一个位置就输出标签，那么 greedy 解码的第一步仍然会输出 $\hat c_t$（与 6.5 节同理），SDR 就退化成"再读一次同样的 logits"。屏蔽之后，模型必须先生成 "Pending=" 等内容，这些 token 进入 KV cache 后改变了上下文，"Action=" 之后读出的标签才有可能不同于第一眼判断。

### 7.2 最小非平凡例子：三步完整手推

【推演，以下 logit、token 数、界面内容均为自造，结构仿照原文图 6】任务 $q$："把 7:30 的闹钟关掉"。阈值 $\tau=0.6$，合格类型 = {OpenApp, Wait, Type, Tap}。

**第 1 步**。$s_1$：时钟主界面，有"添加闹钟"按钮和一条"7:30 闹钟，已开启"。$L_1=\{$Activity: Clock；最近: [OpenApp Clock]；子目标: []$\}$。

- ① 候选：A. Tap [Add alarm]；B. Tap [7:30 alarm; currently enabled]；C. Press Back；D. Complete the task。
- ② 组装：静态 $600$ + 动态 $1{,}200$ = $1{,}800$ token $\le4{,}000$。
- ③ Prefill（$1{,}800/1473=1.22$ s），读得 $z=[-0.5,\,3.4,\,0.2,\,-2.0]$。
- ④ $m=3.4-0.2=3.2\ge0.6$，第一名 Tap 合格 → **SPAD 派发** $a_1=$ Tap(节点 #17)。关键路径解码 0 token，用时约 $1.22$ s。
- ⑥ 观察到闹钟详情页；$L_2=\{$最近: [OpenApp Clock, Tap 7:30 alarm]；UI 变化: 详情页；子目标: [打开闹钟详情 ✓]$\}$。

**第 2 步**。$s_2$：详情页有"删除"、"保存"按钮和一个"已开启"的开关。

- ① 候选：A. Tap [Delete]；B. Tap [Save]；C. Tap [7:30 alarm switch; currently on; tapping turns it off]；D. Press Back。
- ③ $z=[2.4,\,0.3,\,2.1,\,-0.5]$，$m=0.3<0.6$ → **拒绝**。注意这里删掉闹钟与关闭闹钟在语义上都"完成任务"，是真正需要斟酌的决策。
- ④b SDR：屏蔽标签，续写 "Pending=Turn off the 7:30 alarm; Evidence=switch currently on, tapping turns it off; Action="，共 31 个 token（$31/17.9=1.73$ s）。在 "Action=" 后读得 $z'=[0.9,\,0.1,\,3.0,\,-1.2]$ → 选 C。决策从"删除"翻转为"关闭开关"。
- ⑤ 开关无值槽，跳过填充。⑥ 执行，$L_3$ 记录"已关闭 7:30 闹钟"。
- 本步关键路径 $1{,}820/1473+31/17.9=1.24+1.73=2.97$ s。

**第 3 步**。$s_3$：回到列表，"7:30 闹钟，已关闭"。

- ① 候选：A. Tap [Add alarm]；B. Tap [7:30 alarm; currently disabled]；C. Press Back；D. Complete the task。
- ③ $z=[-1.0,\,-0.5,\,0.3,\,2.5]$，$m=2.5-0.3=2.2\ge0.6$，但第一名 Complete **不合格** → SDR："Pending=none; Evidence=7:30 alarm disabled; Action=D"（12 个 token，$0.67$ s）→ 执行 Complete。
- 本步 $1{,}780/1473+12/17.9=1.21+0.67=1.88$ s。

**第 4 步（填充分支，简述）**。若任务改为"搜索牛奶"，某步候选含 "C. Type [Search box]"，$\sigma\ne\varnothing$。$z$ 使 C 以 $m=1.1$ 居首且 Type 合格 → 派发"操作 + 目标"；⑤ 发起独立填充请求生成 $v=$"milk"；⑥ 校验搜索框仍在后执行 Type(#42, "milk")。

**三步汇总**【推演】：按恒定吞吐模型，三步平均 $(1.22+2.97+1.88)/3=2.02$ s，其中 1 步走快路径、2 步走 SDR（含 1 步因类型不合格被拒）。对照原文的总体统计：24.7% 走快路径、快路径 0.9 s、SDR 5.8 s，加权 $0.247\times0.9+0.753\times5.8=4.59$ s，与表 2 的 4.4 s 接近【推导】。

<div class="f16-figC">
<style>
.f16-figC{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f16-figC .f16-title{font-weight:bold;color:#222;margin-bottom:4px;}
.f16-figC .f16-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f16-figC .f16-sw{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #999;}
.f16-figC .f16-gate{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:10px;font-size:12px;color:#222;}
.f16-figC .f16-gate span{display:inline-block;padding:4px 8px;border:1px solid #bbb;border-radius:4px;background:#eceff1;color:#222;}
.f16-figC .f16-gate span.y{background:#ffe082;border-color:#f9a825;}
.f16-figC .f16-gate span.g{background:#c8e6c9;border-color:#2e7d32;}
.f16-figC .f16-gate span.r{background:#ef9a9a;border-color:#c62828;}
.f16-figC .f16-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:10px;}
.f16-figC .f16-card{border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;background:#fff;}
.f16-figC .f16-card h4{margin:0 0 6px;font-size:13px;color:#222;}
.f16-figC table{border-collapse:collapse;width:100%;font-size:12px;margin-bottom:4px;}
.f16-figC th,.f16-figC td{border:1px solid #ddd;padding:2px 6px;text-align:left;color:#222;vertical-align:top;}
.f16-figC th{background:#eceff1;font-weight:normal;}
.f16-figC td.top{background:#ffe082;}
.f16-figC td.chosen{background:#c8e6c9;}
.f16-figC td.rej{background:#ef9a9a;}
.f16-figC .f16-time{font-size:12px;color:#333;margin-top:4px;border-top:1px dashed #ccc;padding-top:4px;}
.f16-figC .f16-note{font-size:12px;color:#333;margin-top:8px;}
</style>
<div class="f16-title">图 C（§7.2）：三步手推的逐步卡片——τ = 0.6 下的 SPAD 接受 / SDR 回退判定与 Select-then-Fill 分支</div>
<div class="f16-legend"><span class="f16-sw" style="background:#ffe082;border-color:#f9a825;"></span>prefill 边界 logits 的第一名<span class="f16-sw" style="background:#c8e6c9;border-color:#2e7d32;"></span>最终执行的动作<span class="f16-sw" style="background:#ef9a9a;border-color:#c62828;"></span>被裕度或类型规则拒绝<span class="f16-sw" style="background:#eceff1;border-color:#999;"></span>其他候选</div>
<div class="f16-gate"><span>③ 一次 prefill，不提交 token</span>→<span>读 A–D 标签 logits z</span>→<span>取前两名 m = z(1) − z(2)</span>→<span class="y">m ≥ 0.6？</span>→<span class="y">操作类型 ∈ {OpenApp, Wait, Type, Tap}？</span>→<span class="g">都满足：④a SPAD，关键路径 0 个 decode token</span><span class="r">任一不满足：④b SDR，屏蔽标签后续写，在 Action= 后重读</span>→<span>⑤ 候选带值槽 → Select-then-Fill</span></div>
<div class="f16-cards">
<div class="f16-card"><h4>第 1 步 · s1 = 时钟主界面（"添加闹钟"按钮 + "7:30 闹钟，已开启"）</h4>
<table><tr><th>候选</th><th>z</th><th>状态</th></tr>
<tr><td>A. Tap [Add alarm]</td><td>−0.5</td><td></td></tr>
<tr><td>B. Tap [7:30 alarm; currently enabled]</td><td class="top">3.4</td><td class="top">第一名，Tap 合格</td></tr>
<tr><td>C. Press Back</td><td>0.2</td><td>第二名</td></tr>
<tr><td>D. Complete the task</td><td>−2.0</td><td></td></tr>
<tr><td colspan="3">m = 3.4 − 0.2 = 3.2 ≥ 0.6，第一名合格 → ④a SPAD 派发</td></tr>
<tr><td colspan="3" class="chosen">执行 Tap(节点 #17)；⑥ 观察到闹钟详情页，账本记"打开闹钟详情 ✓"</td></tr></table>
<div class="f16-time">② 组装 600 + 1,200 = 1,800 token · ③ prefill 1,800 / 1,473 = 1.22 s · 关键路径解码 0 token · 本步 ≈ 1.22 s</div></div>
<div class="f16-card"><h4>第 2 步 · s2 = 详情页（"删除""保存"按钮 + "已开启"开关）</h4>
<table><tr><th>候选</th><th>z（边界）</th><th>z′（Action= 后）</th><th>状态</th></tr>
<tr><td>A. Tap [Delete]</td><td class="top">2.4</td><td>0.9</td><td class="rej">裕度不足，拒绝</td></tr>
<tr><td>B. Tap [Save]</td><td>0.3</td><td>0.1</td><td></td></tr>
<tr><td>C. Tap [7:30 alarm switch; currently on; tapping turns it off]</td><td>2.1</td><td class="chosen">3.0</td><td class="chosen">SDR 选中</td></tr>
<tr><td>D. Press Back</td><td>−0.5</td><td>−1.2</td><td></td></tr>
<tr><td colspan="4">m = 2.4 − 2.1 = 0.3 &lt; 0.6 → ④b SDR：续写 "Pending=Turn off the 7:30 alarm; Evidence=switch currently on, tapping turns it off; Action="，31 token；决策由"删除"翻转为"关闭开关"</td></tr>
<tr><td colspan="4" class="chosen">开关无值槽，跳过 ⑤；执行 Tap 开关；账本记"已关闭 7:30 闹钟"</td></tr></table>
<div class="f16-time">③ prefill 1,820 / 1,473 = 1.24 s · SDR 31 / 17.9 = 1.73 s · 本步关键路径 1.24 + 1.73 = 2.97 s</div></div>
<div class="f16-card"><h4>第 3 步 · s3 = 回到列表（"7:30 闹钟，已关闭"）</h4>
<table><tr><th>候选</th><th>z（边界）</th><th>状态</th></tr>
<tr><td>A. Tap [Add alarm]</td><td>−1.0</td><td></td></tr>
<tr><td>B. Tap [7:30 alarm; currently disabled]</td><td>−0.5</td><td></td></tr>
<tr><td>C. Press Back</td><td>0.3</td><td>第二名</td></tr>
<tr><td>D. Complete the task</td><td class="top">2.5</td><td class="rej">第一名，但 Complete 不合格</td></tr>
<tr><td colspan="3">m = 2.5 − 0.3 = 2.2 ≥ 0.6，但类型不合格 → ④b SDR："Pending=none; Evidence=7:30 alarm disabled; Action=D"，12 token</td></tr>
<tr><td colspan="3" class="chosen">在 Action= 后读到 D → 执行 Complete</td></tr></table>
<div class="f16-time">③ prefill 1,780 / 1,473 = 1.21 s · SDR 12 / 17.9 = 0.67 s · 本步 1.21 + 0.67 = 1.88 s</div></div>
<div class="f16-card"><h4>第 4 步（填充分支，简述）· 任务改为"搜索牛奶"</h4>
<table><tr><th>候选</th><th>状态</th></tr>
<tr><td>C. Type [Search box]（σ ≠ ∅）</td><td class="top">z 使 C 以 m = 1.1 居首，Type 合格</td></tr>
<tr><td colspan="2">m = 1.1 ≥ 0.6 且类型合格 → ④a SPAD 派发"操作 + 目标"</td></tr>
<tr><td colspan="2" class="chosen">⑤ 独立有界填充请求生成 v = "milk"（不能改变已选操作与目标）→ ⑥ 校验搜索框仍在 → Type(#42, "milk")</td></tr></table>
<div class="f16-time">Tap、Back、Home、Swipe、Wait、Complete 无值槽，不需要这一步；只有 Type、Speak 这类带值槽的操作才额外生成文本</div></div>
</div>
<div class="f16-note">看这张图要抓住的一点：三步平均 (1.22 + 2.97 + 1.88) / 3 = 2.02 s——1 步走 SPAD 快路径、2 步走 SDR（其中 1 步不是输在裕度，而是输在"Complete 不属于合格类型"）。SPAD 的覆盖率取决于合格类型集合与 τ，而不是模型置信度本身。</div>
</div>

## 8. 深入工程实现

论文没有公开代码，以下九维表中"论文说明"一列只包含原文明确写出的内容，"待确认/建议"一列是本文的标注建议，不代表论文实现。

| 维度 | 论文说明 | 待确认 / 建议【推演】 |
|---|---|---|
| 数据布局 | 请求 = 字节级不变的静态前缀 + 动态后缀（式 8）；候选表靠近末尾，以 "Decision:" 结束；模型侧为 QAIRT 预编译 W4A16 包与 Q4_0 GGUF | 权重/KV 的物理布局由 GenieX 运行时决定，论文未说明；标签 token id 需在部署时用分词器验证 |
| 循环结构 | 外层为交互步循环；内层 decode 仅在 SDR 与填充时发生 | SDR 的停止条件、最大 token 数论文未给出 |
| 内存层次 | 编译档位 $C_{\max}$ 决定 KV cache 预留、静态张量形状与缓冲分配（§2.3）；视觉档位固定 512×512（§4.2） | 档位越大吞吐越低，但具体 KV 占用数字仅在图 4 中 |
| 数据搬运 | 基准评测中每步由主机把原始 UI 观察传给手机、回收动作（§4.1.1）；真机验证全部本地 | 无障碍树序列化与传输开销论文未量化 |
| 数据复用 | 静态前缀 KV 在运行时支持时可复用（§3.3） | 是否实际开启前缀复用、命中率多少，论文未报告 |
| 调度 | SPAD 接受后立即执行动作，同一续写可在后台进行（§3.4）；NPU 跑模型，CPU/GPU 留给应用逻辑与渲染（§1） | 后台续写与下一步 prefill 之间是否存在 NPU 争用，论文未说明 |
| 并行 | prefill 高度并行，decode 串行（§2.2）；设计目标是把更多可并行工作暴露给 prefill | — |
| 编译实现 | QAIRT：预编译 W4A16 包，QNN HTP 后端；llama.cpp：Q4_0 GGUF 配置到 Hexagon NPU（§4.1.1）；上下文档位与视觉档位静态编译（§2.3、§4.2） | 需要"只 prefill、返回末位置 logits、保留 KV 句柄供续写"的运行时接口 |
| 正确性 | 模型从不生成接地 $g_i$，由执行器维护绑定（§3.2）；标签经分词器验证；执行前校验候选仍有效、值已具备（§3.4） | 候选漏选、界面在推理期间变化等情况的回退策略，论文未详细说明 |

**关于源码**：论文未提供官方仓库，因此本节不给出任何文件路径或函数名。若要自行实现，建议的最小接口为：`prefill_only(tokens) -> (kv_handle, last_logits)`、`read_label_logits(last_logits, label_ids)`、`continue_decode(kv_handle, first_pos_mask, stop_cond)`、`fill(q, s, L, c)`。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：这套设计对运行时的要求其实很少——"prefill 后拿末位置 logits"和"在同一 KV 上带屏蔽续写"两个接口；难点主要在候选编译与预算裁剪的规则工程，而不是模型侧。</div>

## 9. 性能模型与收益来源

### 9.1 计算与访存的量级

【推演，以下均为按 4B 参数量做的量级估算，论文未给出】记模型非嵌入参数约 $N\approx4\times10^9$。

**Decode 是访存受限的**：每个 decode token 要读一遍全部权重。W4A16 下权重约 $4\times10^9\times0.5\,\mathrm{B}\approx2.0$ GB，Q4_0（每 32 个权重 18 字节）约 $2.25$ GB。按实测吞吐反推有效带宽：QAIRT $2.0\times17.9\approx36$ GB/s，llama.cpp $2.25\times19.6\approx44$ GB/s。这与手机 LPDDR 的带宽同一量级，说明 decode 已经接近访存墙，继续提速的空间有限。

**Prefill 是计算受限的**：每个权重被 $C_{\mathrm{req}}$ 个 token 复用，算术强度约为 $C_{\mathrm{req}}$ MAC/字节。$1473$ tok/s 对应约 $2\times4\times10^9\times1473\approx1.2\times10^{13}$ FLOP/s，即十几 TFLOPS 的有效算力。

** Roofline 视角下的 $\rho$**：$\rho$ 的上限由"算力/带宽比"与"每权重字节数"共同决定。对同一块芯片，prefill 把算力吃满，decode 把带宽吃满，两者的吞吐比自然很大；这正是 §2.2 中"NPU 的优势主要集中在 prefill 阶段"【原文】的物理原因。

### 9.2 理想模型与实测的差距

理想模型 $T\approx C/P_{\mathrm{prefill}}+N/P_{\mathrm{decode}}$ 与实测的差距（§6.2 手算）在 15%–48% 之间，来源包括：（i）吞吐是在 128-token 工作点测得，长上下文下 attention 开销与 KV 带宽压力增加；（ii）prefill 与 decode 之间的图切换、采样与运行时开销；（iii）T3A+ 的摘要调用可能使用不同的请求长度。按指南的 $T_{\mathrm{compute}}$/$T_{\mathrm{memory}}$ 框架，这里的 prefill 更接近 $T_{\mathrm{compute}}$、decode 更接近 $T_{\mathrm{memory}}$，二者在时间上串行，所以总时间近似为二者之和而非最大值。

### 9.3 收益因果链

| 机制 | 直接效果 | 对延迟的贡献（QAIRT/W4A16） |
|---|---|---|
| 候选接地压缩 + 账本 | 输入 4,023 → 1,830 token | prefill 时间 $2.73\to1.24$ s，省 $1.49$ s【推导】 |
| 单 token 标签 + 边界读出 + SDR 有界格式 | 解码 318.6 → 26.7 token | decode 时间 $17.80\to1.49$ s，省 $16.31$ s【推导】 |
| SPAD | 24.7% 的决策跳过 SDR | 消融中 5.6 → 4.4 s/步，降 21.2%【原文，表 2、§4.4】 |

**端到端收益与局部收益的区别**：SPAD 对被派发决策的局部收益是 84.9%（5.8 → 0.9 s），但对整体平均只有 21.2%，因为覆盖率只有 24.7%【原文，§4.4】。

**SPAD 的期望延迟模型**【推导】：设覆盖率为 $\phi$，快路径决策的就绪时间为 $T_{\mathrm{fast}}$，续写决策的时间为 $T_{\mathrm{SDR}}$，则每步平均关键路径为 $\mathbb{E}[T]=\phi\,T_{\mathrm{fast}}+(1-\phi)\,T_{\mathrm{SDR}}$。代入原文数据 $\phi=0.247$、$T_{\mathrm{fast}}=0.9$ s、$T_{\mathrm{SDR}}=5.8$ s，得 $0.222+4.367=4.59$ s，与表 2 的 4.4 s 相符（差异来自平均值与加权值的不完全对应）。若要把平均延迟压到 3 s 以下，在 $T_{\mathrm{SDR}}$ 不变的前提下需要 $\phi\ge(5.8-3.0)/(5.8-0.9)=57\%$，远高于当前的 24.7%——这说明 SPAD 的下一步瓶颈是**覆盖率**（合格类型与阈值的扩展），而不是快路径本身的速度。

<div class="f16-figD">
<style>
.f16-figD{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f16-figD .f16-title{font-weight:bold;color:#222;margin-bottom:4px;}
.f16-figD .f16-legend{font-size:12px;color:#444;margin-bottom:6px;}
.f16-figD .f16-sw{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #999;}
.f16-figD .f16-note{font-size:12px;color:#333;margin-top:6px;}
.f16-figD svg text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,"PingFang SC","Microsoft YaHei",sans-serif;fill:#222;}
</style>
<div class="f16-title">图 D（§9）：DroidPrefill 相对 T3A+ 的单步延迟与 AndroidWorld Easy 成功率（两种运行时，同一 Qwen3-4B 检查点）</div>
<div class="f16-legend"><span class="f16-sw" style="background:#eceff1;border-color:#90a4ae;"></span>基线 T3A+（AndroidLab XML 压缩）<span class="f16-sw" style="background:#c8e6c9;border-color:#2e7d32;"></span>DroidPrefill-A11y<span class="f16-sw" style="background:#fff;border:1px solid #fff;"></span>条上数值为正文表 1 数据</div>
<svg viewBox="0 0 720 262" style="width:100%;max-width:680px;" xmlns="http://www.w3.org/2000/svg">
<text x="0" y="16" font-size="12" font-weight="bold">单步延迟（秒 / 步，模型关键路径，越短越好）</text>
<text x="0" y="39" font-size="11">QAIRT/W4A16 · T3A+</text>
<rect x="170" y="26" width="314.6" height="18" fill="#eceff1" stroke="#90a4ae"/>
<text x="490" y="39" font-size="12" font-weight="bold">24.2 s</text>
<text x="0" y="61" font-size="11">QAIRT/W4A16 · DroidPrefill</text>
<rect x="170" y="48" width="59.8" height="18" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="236" y="61" font-size="12" font-weight="bold">4.6 s</text>
<text x="640" y="61" font-size="12" font-weight="bold" fill="#c62828">−81.0%</text>
<text x="0" y="89" font-size="11">llama.cpp/Q4_0 · T3A+</text>
<rect x="170" y="76" width="452.4" height="18" fill="#eceff1" stroke="#90a4ae"/>
<text x="628" y="89" font-size="12" font-weight="bold">34.8 s</text>
<text x="0" y="111" font-size="11">llama.cpp/Q4_0 · DroidPrefill</text>
<rect x="170" y="98" width="67.6" height="18" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="244" y="111" font-size="12" font-weight="bold">5.2 s</text>
<text x="640" y="111" font-size="12" font-weight="bold" fill="#c62828">−85.0%</text>
<text x="0" y="146" font-size="12" font-weight="bold">AndroidWorld Easy 成功率（%，越高越好）</text>
<text x="0" y="169" font-size="11">QAIRT/W4A16 · T3A+</text>
<rect x="170" y="156" width="117.7" height="18" fill="#eceff1" stroke="#90a4ae"/>
<text x="294" y="169" font-size="12" font-weight="bold">10.7%</text>
<text x="0" y="191" font-size="11">QAIRT/W4A16 · DroidPrefill</text>
<rect x="170" y="178" width="253" height="18" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="429" y="191" font-size="12" font-weight="bold">23.0%</text>
<text x="640" y="191" font-size="12" font-weight="bold" fill="#c62828">+12.3 pp</text>
<text x="0" y="219" font-size="11">llama.cpp/Q4_0 · T3A+</text>
<rect x="170" y="206" width="144.1" height="18" fill="#eceff1" stroke="#90a4ae"/>
<text x="320" y="219" font-size="12" font-weight="bold">13.1%</text>
<text x="0" y="241" font-size="11">llama.cpp/Q4_0 · DroidPrefill</text>
<rect x="170" y="228" width="414.7" height="18" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="590" y="241" font-size="12" font-weight="bold">37.7%</text>
<text x="640" y="241" font-size="12" font-weight="bold" fill="#c62828">+24.6 pp</text>
</svg>
<div class="f16-note">看这张图要抓住的一点：头条数字 85.0% 来自 llama.cpp/Q4_0 下 (34.8 − 5.2) / 34.8，24.6 个百分点来自 Easy 成功率 37.7 − 13.1；QAIRT/W4A16 下对应为 81.0% 与 12.3 个百分点。口径：延迟只计模型关键路径（SPAD 派发后的后台续写不计入），成功率只在 Easy split 上有明显增益，Medium+Hard 上 DroidPrefill 仍 ≤ 7.3%。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| Prefill–decode 吞吐（图 2） | 小米 17 / Snapdragon 8 Elite Gen 5；Qwen3-4B-Instruct-2507；128-token 工作点 | 手机 CPU/GPU 后端 | QAIRT/W4A16：1,473 vs 17.9 tok/s（82.3×）；llama.cpp/Q4_0：897.7 vs 19.6 tok/s（45.8×） | NPU 的优势集中在 prefill | 仅在 128 token 处测量；图形中的 CPU/GPU 数值未在正文给出 |
| 请求长度研究（图 3） | AndroidWorld 轨迹重建，361 个决策状态 + 244 次摘要调用；Qwen 分词器 | 原始 T3A、M3A 请求 | T3A 动作/摘要均值 11.4K/20.7K token，4K/8K/16K 覆盖率 1.8%/25.8%/59.3%；M3A 5.7K/7.6K，覆盖率 8.8%/79.5%/100.0% | 常规请求长且方差大，小档位装不下 | DroidPrefill 自身请求的分布未在正文给出数字 |
| 档位扩展（图 4） | QAIRT 4K/8K/16K 档位；llama.cpp 运行时上限 | 同一请求长度、不同 $C_{\max}$ | 更大档位在 $C_{\mathrm{req}}$ 不变时 prefill/decode 吞吐更低 | 大档位不是免费的 | 具体吞吐数值仅在图中 |
| 端到端 AndroidWorld（表 1） | 11 组配置：A11y-only / 截图 / A11y+截图 | T3A+、M3A+、V-Droid-offline、纯截图模型 | A11y-only、llama.cpp/Q4_0：T3A+ 13.1/5.5（Easy/Med+Hard）、34.8 s → DroidPrefill 37.7/7.3、5.2 s；QAIRT/W4A16：10.7/0.0、24.2 s → 23.0/3.6、4.6 s | 延迟最多降 85.0%，Easy 成功率最多升 24.6 pp | Medium+Hard 成功率 ≤7.3%；增益集中在 Easy |
| 消融（表 2） | AndroidWorld Easy split；逐项移除 | 完整 DroidPrefill：37.7%、1,800.4/22.2 token、4.4 s | w/o SPAD：37.7%、5.6 s；w/o SDR（改自由 CoT）：21.3%、213.7 token、24.1 s；w/o CGUC：31.1%、2,659.7 token、6.4 s；w/o BSL：21.3%、5.1 s | SDR 格式对延迟影响最大；BSL 对成功率影响最大；SPAD 不改变成功率 | 表 2 未注明运行时与量化；与表 1 的 DroidPrefill 行数值不一致 |
| SPAD 分析（图 7） | $\tau=0.6$；合格类型 OpenApp/Wait/Type/Tap | 轨迹保持回放 | 一致率：OpenApp 100.0%、Wait 97.2%、Type 93.3%、Tap 84.7%；覆盖率 24.7%；被覆盖决策 95.5% 与 SDR 一致；快路径 0.9 s vs 5.8 s | 快路径能缩短关键路径且不改变成功轨迹 | 回放而非真实重跑；不一致只出现在本已失败的轨迹中 |
| 真机验证（§4.5） | 小米 17，RealMobile 代表性任务，全流程本地 | 无 | 平均端到端单步延迟 5.0 s（含交互开销） | 端侧全流程可行 | 非基准规模，不报告成功率 |

### 10.1 头条数字的核对

- **85.0%**：$(34.8-5.2)/34.8=85.06\%$，对应 llama.cpp/Q4_0 下 T3A+ 与 DroidPrefill-A11y 的对比【推导，核对通过】。QAIRT/W4A16 下 $(24.2-4.6)/24.2=80.99\%$，原文写 80.8%，差异应来自未舍入的原始值。
- **24.6%**：Easy 成功率 $37.7-13.1=24.6$ 个百分点，同样来自 llama.cpp/Q4_0【推导，核对通过】。原文表述为 "24.6% improvement"，严格说是百分点。QAIRT/W4A16 下为 $23.0-10.7=12.3$ 个百分点。
- **84.9% 与 21.2%**：$(5.8-0.9)/5.8=84.5\%$，$(5.6-4.4)/5.6=21.4\%$，与原文略有出入，均属舍入范围。

### 10.2 公平性与口径

**公平之处**：T3A+ 与 DroidPrefill 在每个运行时下使用同一个 Qwen3-4B-Instruct-2507 检查点，且都未经任务微调【原文，§4.1.2、§4.2】；T3A+ 还被加上了 AndroidLab XML 压缩器，是被加强而非被削弱的基线【原文，§4.1.4】。效率指标把摘要、工作记忆更新、值填充等辅助调用全部计入【原文，§4.1.3】。

**需要注意的口径**：（i）延迟只计模型关键路径，SPAD 派发后在后台继续的计算不计入【原文，§4.1.3】，所以"延迟降低"不等于"算力或能耗降低"；（ii）V-Droid-offline 使用 Llama-3.1-8B 做验证器、Qwen3-4B 做辅助，模型规模与本文不同，不是同模型对比【原文，表 1 脚注】；（iii）截图输入被固定在 512×512，视觉模型的接地能力受到分辨率限制【原文，§4.2】。

### 10.3 消融能否证明每项创新的贡献？

- SPAD：关闭后成功率不变、延迟 4.4 → 5.6 s，证明其贡献纯粹在延迟【原文，表 2】。
- SDR：替换为自由 CoT 后输出从 22.2 涨到 213.7 token、成功率降到 21.3%。但这个替换同时改变了**格式**与**长度**，无法区分"结构化格式的价值"和"更短输出的价值"【推导】。
- CGUC：换成通用 XML 压缩后输入增加 859 token、成功率降到 31.1%，支持"按候选保留证据"的价值。
- BSL：换成普通动作历史后输入长度几乎不变（1,771 vs 1,800），成功率却降到 21.3%，说明账本的收益来自信息内容而非 token 数【原文，§4.3】。

### 10.4 需要读者自行核对的不一致

1. **表 1 与表 2 的 DroidPrefill 数值不同**：表 1 llama.cpp/Q4_0 为 1,833.4 输入、33.0 输出、5.2 s；表 2 完整版为 1,800.4、22.2、4.4 s。表 2 的成功率 37.7% 与 llama.cpp/Q4_0 一致，但未注明运行时；表 1 的 5.2 s 更接近表 2 的 "w/o SPAD"（5.6 s、32.4 token）。【推演】表 1 可能使用了较窄的 SPAD 策略或未启用 SPAD，§4.4 所说的 "expanded policy" 暗示存在多个策略版本；论文未明确说明。
2. **快路径 0.9 s 低于平均 prefill 时间**：按 1,800 token 与 1,473 tok/s 计算，仅 prefill 就需 1.22 s。【推演】可能是快路径步骤的 prompt 偏短（OpenApp、Wait 多出现在任务初期），或静态前缀 KV 被复用；论文未解释。
3. **SPAD 节省的 token 数**：关闭 SPAD 与开启 SPAD 的平均输出相差 $32.4-22.2=10.2$ token/步；按 24.7% 的覆盖率折算，每个被派发决策需节省约 41 个 token，高于 32.4 的平均值。可能是合格类型步骤的 SDR 本来就更长，或两组数字来自不同运行【推演】。
4. **W4A16 与 Q4_0 相差 14.7 个百分点**：同一 DroidPrefill-A11y 的 Easy 成功率在两种部署下为 23.0% 与 37.7%。原文明确表示"比较同时改变了推理运行时和量化格式，当前结果没有把激活量化隔离为唯一原因"，并将其视为系统级的运行时/量化效应【原文，§4.2】。本文照录这一口径，不做归因。

## 11. 局限性与反例

**论文自述的局限**【原文，§5】：依赖紧凑的量化模型与有界上下文，限制语义推理与长程规划；主要依赖无障碍树，对自绘界面可能不完整；SPAD 阈值与合格规则手工标定，账本在超长任务中可能丢信息；只评估了高通 NPU，真机验证只是代表性任务。

**【推演】补充的失效场景与可验证反例**：

1. **"Tap" 类型的破坏性目标**。合格性按操作类型判定，Tap 合格；但 "Tap [Delete]" 与 "Tap [Cancel]" 的语义后果天差地别。原文说"没有破坏性操作进入快路径"，但未说明"破坏性"是按类型还是按目标语义判定。**验证方法**：构造 50 个 top-2 候选为"破坏性 Tap / 保守 Tap"且裕度 $\ge0.6$ 的界面状态，统计 SPAD 派发为破坏性动作的比例；若显著高于 SDR 路径，说明合格集合需要引入目标语义。
2. **候选数量超过单 token 标签数**。**验证方法**：统计 AndroidWorld 中每步可操作元素数量的分布，统计超过标签上限的步骤比例与被过滤掉的"正确动作"比例。
3. **$\rho$ 较小的硬件**。在手机 CPU/GPU 上 prefill 吞吐低得多（图 2），$\rho$ 下降后，SDR 的节省变小。**验证方法**：在 $\rho\in\{5,20,80\}$ 的三种配置上重跑表 2，观察 SPAD 的延迟收益是否随 $\rho$ 线性缩放。
4. **回放偏差**。SPAD 的一致率来自"轨迹保持回放"，而真实派发会改变后续轨迹。**验证方法**：真实重跑并对比成功率与不一致率。
5. **界面在推理期间变化**。论文在执行前校验候选仍有效，但校验失败后的重试策略未说明。**验证方法**：在 prefill 期间注入界面刷新，统计重试次数与延迟。
6. **后台续写的资源占用**。后台 SDR 继续占用 NPU，可能与下一步 prefill 争用。**验证方法**：同时记录 NPU 占用率与端到端能耗。

## 12. 面向端侧 AI 编译器的工程迁移

**是否适合迁移？** 本文的场景（LLM、Agent）与读者的日常场景（小算力 NPU、CNN/AIISP/ViT、整网融合、行级 Tile、跨算子调度）相距较远，但它揭示的两条原则——"把工作从串行相位挪到并行相位"与"在静态 shape 预算下先分配再序列化"——是硬件无关的；"prefill 边界读 logits + 门控派发"则要求端侧 LLM 运行时提供两个很小的接口。下面逐项分析。

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 候选标签单 token、边界 argmax | 端侧 LLM 做分类/意图识别时仍逐 token 解码 | 把生成改写为受限 argmax，复用 LM head 的一次输出 | 小算力 NPU 的 decode 更慢，$\rho$ 只会更大 | 运行时提供"只 prefill + 返回末位置 logits"；把"按索引取 logits + argmax"融进 LM head 图，避免整张词表 logits 写回 DDR | 边界读出与一步 greedy decode 的一致率（应为 100%）；LM head 输出字节；单步延迟 |
| 式 7 的预算约束 | ViT/CNN 输入尺寸可变 vs 静态编译图 | 在序列化前按子项分配固定预算，超限时按优先级裁剪 | CNN 的"token"是像素/行，裁剪对应 resize 或分桶 | 分桶 + padding + mask；为每个子项设定上界 | 桶占用率、padding 浪费比、各桶延迟 |
| 静态前缀优先 + KV 复用 | 多次请求共享不变前缀 | 不变内容逐字节不变地放在前面 | 片内 Buffer 容量有限，前缀 KV 可能需要留在 DDR | 前缀 KV 常驻或按需搬入；区分"可复用段"与"必须重算段" | 前缀命中率、节省的 prefill token、KV 搬运字节 |
| SPAD 快慢路径 | 级联网络中的早退/置信门控（如 AIISP 轻量级统计决定是否启用重模块） | 用相对置信度（top-2 裕度）门控，并保留结构化回退 | CNN 的置信度来自分类头，标定方式不同 | 为每类操作标定阈值；破坏性操作排除在快路径外 | 覆盖率–一致率曲线、端到端延迟、质量回退 |
| 确定性账本替代模型摘要 | 用规则/直方图统计替代一个 NN 子模块 | 能用确定性逻辑完成的就不调用模型 | — | 把状态更新实现为 CPU 侧的纯函数 | 模型调用次数、成功率变化 |
| 候选编译：模型只出分数、接地留在执行器 | 检测/识别网络的输出解码 | 模型输出闭集分数，后处理与绑定在图外 | — | 图内只保留打分，NMS/解码放到 CPU 或融合到末端 | 图输出大小、后处理耗时 |
| prefill 图与 decode 图分离 | 同一模型两种相位需要不同 Tile 策略 | 按相位分别编译，以 KV 句柄交接 | 小算力 NPU 的片内 Buffer 决定 Tile 上限 | prefill 图用大 Tile 吃算力，decode 图用权重驻留吃带宽 | 两相各自的吞吐、切换开销 |

**融合与调度专项分析**【推演】：本文的分支（SPAD/SDR）是主机侧对标量的运行时判断，不在 NPU 图内；对编译器而言，它对应一个"图输出 → 主机比较 → 选择下一张图"的断点。断点前的 prefill 图有一个与行级 Tile 直接相关的优化：LM head 只需对**最后一行**隐藏状态计算（$1\times d$ 乘 $d\times|V|$），其余 $C-1$ 行的 LM head 计算可以整体裁掉。以 1,830 行、$d=2560$、$|V|\approx1.5\times10^5$ 估算，全量 LM head 约 $7.1\times10^{13}$ MAC，是整个模型主体（约 $6.6\times10^{12}$ MAC）的十倍以上，所以"只算末行"不是锦上添花，而是必需【推演，量级估算】。进一步把"按候选索引取 logits"融合进 LM head 的末行 kernel，可以把输出从约 600 KB 的整行 logits 缩到几十个标量，省掉一次 DDR 写回与读回。

**多分支与共享数据的生命周期**【推演】：从编译器视角看，一步交互会经过最多三张图——prefill 图、SDR 的 decode 图、填充请求的图——并由主机侧在断点处做两次分支判断（是否派发、是否需要填充）。这带来一个与"分支共享数据的生命周期、引用计数"直接相关的问题：第 $t$ 步的 KV cache 同时被两类读者使用——SPAD 派发后在后台继续的续写（仅用于记录），以及可能的 SDR 续写；而第 $t+1$ 步的 prefill 在动作执行完毕后就会开始。若后台续写尚未结束，运行时要么让它与下一步 prefill 争用 NPU，要么为下一步分配第二块 KV 缓冲（双缓冲），这会把 KV 的峰值占用翻倍并挤占静态档位本就紧张的内存预算。本文没有报告这一取舍【原文未明确说明】；在端侧实现时，建议为 KV 句柄加引用计数，并把"后台续写"的优先级降到下一步 prefill 之下，必要时直接取消后台续写。

**建模思路**【推演】：若把 SPAD 决策形式化，固定参数为 $P_{\mathrm{prefill}}$、$P_{\mathrm{decode}}$、$\tau$、合格集合；决策变量为每步"派发或续写"；状态为 $(L_t,s_t,z_t)$；约束为 $T_\theta(x_t)+R_{\mathrm{dec}}+R_{\mathrm{tpl}}\le C_{\max}$ 与候选合法性；目标 A 为期望延迟最小，目标 B 为成功率不低于基线。本文用的是**单步短视策略**（阈值 + 类型过滤），没有考虑当前决策对未来轨迹的影响；由于派发会改变后续状态，严格求解需要把未来轨迹纳入状态，这在实际中不可行，所以原文选择用回放经验性地验证"不改变成功轨迹"【推导】。至于指南中针对融合调度的 frontier DP / Pareto 建模，与本文核心机制没有直接对应，本节不强行套用。

**端侧 Agent 框架借用"以 prefill 为中心"的工程条件**【推演】：（1）任务能被归约为闭集决策，且接地信息可以由执行器持有；（2）运行时支持"只 prefill 并返回 logits"与"在同一 KV 上带屏蔽续写"；（3）prompt 能做到静态前缀字节级不变、动态后缀有上界，以适配静态编译档位；（4）硬件的 $\rho$ 足够大，否则把工作挪到 prefill 的收益有限；（5）阈值与合格集合要按"模型 × 量化格式"分别标定——本文 14.7 个百分点的差异说明量化会改变决策分布；（6）延迟与算力口径分开报告，后台续写的能耗要单独度量。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 在目标 NPU 板上测目标 LLM 在 128/512/1K/2K/4K prompt 下的 prefill/decode 吞吐，得到 $\rho(C)$；记录现有"生成式"决策流水线的单步延迟 | 厂商参考数据 | tok/s、$\rho$、s/步、DDR 带宽 | 三次重复偏差 <5% |
| E1 | 最小机制：对 200 个决策状态，比较"prefill 边界受限 argmax"与"屏蔽后一步 greedy decode"的输出；比较 LM head 全量 vs 末行 vs 末行 + 索引融合三种实现的 logits 与耗时 | 一步 decode | 一致率、logits 最大绝对误差、输出字节、延迟 | 一致率 100%；融合后 logits 与参考逐元素相等 |
| E2 | 多分支：接入 SPAD/SDR 分支，扫 $\tau\in\{0.2,0.4,0.6,0.8,1.0\}$ 与三组合格集合，在 2 个模型 × 2 种量化格式上重复 | 全部走 SDR | 覆盖率、一致率、s/步、成功率代理指标 | 得到覆盖率–一致率曲线；不同量化下阈值漂移可量化 |
| E3 | 整网：在真实 Agent 闭环（或任一闭集决策 + 回退生成的业务）中端到端对比 | 自由生成基线 | 端到端延迟、成功率、NPU 占用、能耗（含后台续写） | 延迟下降达到业务阈值且成功率置信区间覆盖基线 |

- **E0 细节**：输入 Shape 为 4 组 prompt 长度 × 固定 32 个 decode token；变量仅 prompt 长度；预期 $\rho$ 随长度略降。失败判据：decode 吞吐随 KV 占用下降超过 30%——下一步排查 KV 布局与带宽。
- **E1 细节**：输入为 200 条以 "Decision:" 结尾的真实 prompt；预期完全一致。失败判据：任何不一致——排查分词器、标签 token id、采样温度设置。
- **E2 细节**：预期覆盖率随 $\tau$ 下降而上升、一致率下降；若某种量化格式下曲线整体左移，说明需要按格式重标定。失败判据：最大覆盖率达到 50% 时一致率低于 90%——回到候选描述质量与标签设计。
- **E3 细节**：采样不少于 3 个随机种子的完整任务集；预期端到端延迟下降与 E2 预测一致。失败判据：成功率显著下降——检查被派发的破坏性动作。

**模块与接口**【推演】：`PrefillOnly`、`ReadLabelLogits`、`SpadDecide(z, eligible, τ)`、`ContinueDecode(kv, first_pos_mask, stop)`、`FillRequest`、`BudgetPacker`。优先级：P0 为边界读出及其正确性等价测试、KV 续写接口；P1 为阈值标定工具；P2 为预算打包器与前缀 KV 复用。一天内可验证的假设是 E1 的等价性；需要长期投入的是运行时接口与图融合改造。

## 14. 论文总结与知识卡片

**一句话思想**：在 decode 比 prefill 贵 80 倍的硬件上，让 Agent 的每一步决策尽量停留在 prefill 边界，只把真正困难的决策交给有界的解码。

**核心问题**：GUI Agent 的"长输入、短输出"负载与手机 NPU 的"prefill 快、decode 慢、上下文档位静态"之间的两个失配。

**关键公式**：相位加权成本 $C_{\mathrm{req}}+\rho N_{\mathrm{decode}}$（式 2–3）；预算约束 $T_\theta(x_t)+R_{\mathrm{dec}}+R_{\mathrm{tpl}}\le C_{\max}$（式 7）；边界选择 $\hat c_t=\arg\max_i f_\theta(x_t)[\ell_i]$（式 9–10）；派发条件 $m_t\ge\tau\wedge\mathrm{Eligible}$（式 11、13–14）。

**核心算法**：候选编译 → 预算内组装 → 一次 prefill → 读标签 logits → SPAD 派发或 SDR 续写 → 按需填充 → 确定性更新账本。

**收益机制**：解码 token 318.6 → 26.7；输入 4,023 → 1,830；24.7% 的决策跳过续写。

**局限性**：增益集中在 Easy 任务；阈值与合格集合手工标定；量化格式间成功率差异未归因；只在高通平台评估；后台续写不省算力。

**工程迁移价值**：为端侧 LLM 运行时定义了两个小接口；为静态 shape 部署提供了"先分配再序列化"的范式；为 LM head 的末行计算与索引融合提供了明确动机。

**下一步实验**：E1 的等价性测试与 LM head 末行融合；E2 的阈值–量化交互。

**可迁移设计原则**：
1. **先量相位比，再设计负载**。适用：硬件存在明显不对称相位（prefill/decode、计算/搬运、串行/并行）。不适用：两相成本接近时，挪动工作量的收益有限。
2. **把开放生成收敛为"闭集打分 + 外部接地"**。适用：动作或输出空间可枚举、接地可由系统维护。不适用：需要创造性或开放文本输出的任务。
3. **快路径必须配结构化回退，且回退要真正"多想"**。适用：有可靠的置信度信号。本文通过屏蔽首位置标签保证 SDR 不是重复第一眼判断；若回退与快路径读取同一信号，门控就失去意义。
4. **静态预算下先分配、再序列化，不变内容放前面**。适用：静态编译、固定 shape 的端侧部署。不适用：运行时可动态扩容的后端。
5. **延迟口径与算力口径分开报告**。早派发缩短的是关键路径，不是总计算量；评估能耗与吞吐时必须把后台计算算回来。

## 15. 学习效果测试

**概念选择题**
1. 在 $\rho\approx82$ 的手机 NPU 上，以下哪种改造最能降低单步延迟？A. 把 prompt 缩短 500 token；B. 把输出解码减少 10 token；C. 把模型换成参数量减半的版本但解码长度不变；D. 把上下文档位从 4K 换成 16K。
2. SPAD 与经典投机解码的根本区别是什么？A. SPAD 使用更小的草稿模型；B. SPAD 不在执行后撤销动作；C. SPAD 需要两个模型；D. SPAD 只适用于多模态模型。
3. 为什么 DroidPrefill 要把候选表放在请求末尾并以 "Decision:" 结束？A. 为了节省 token；B. 为了让模型在最后一个位置的 next-token 分布直接对应候选标签；C. 为了兼容 llama.cpp；D. 为了方便前缀缓存。

**公式与数值推导题**
4. 某 NPU 上 $P_{\mathrm{prefill}}=900$ tok/s、$P_{\mathrm{decode}}=18$ tok/s。方案甲输入 6,000 token、输出 200 token；方案乙输入 9,000 token、输出 20 token。分别用恒定吞吐模型计算两者延迟，并求使乙更快的最大输入长度。
5. 四个候选的 logits 为 $[1.8,\,1.1,\,-0.2,\,0.5]$，$\tau=0.6$。计算裕度、各候选的 softmax 概率、第一名与第二名的概率比，并判断是否派发（假设第一名类型合格）。

**算法执行题**
6. 某步候选 A. Type [Search]、B. Press Back、C. Tap [Filter]，logits $[2.0,\,1.6,\,0.3]$，Type 与 Tap 合格、Back 不合格。写出 SPAD 判定、后续步骤以及关键路径上的解码 token 数。
7. 承上题，若把 SDR 的"屏蔽首位置标签"去掉，在 greedy 解码下 SDR 的第一个输出 token 会是什么？这对 SDR 的意义有什么影响？

**工程设计题**
8. 你要在一块小算力 NPU 上为 0.5B 模型实现"prefill 边界读标签 logits"。请设计运行时接口，并说明如何把"按索引取 logits + argmax"融合到 LM head 以减少 DDR 写回。
9. 某端侧 ViT 任务的输入分辨率随场景变化，而编译图只支持固定 shape。借鉴式 7 的思路设计一个"预算打包器"，说明分桶、padding 与裁剪优先级如何确定，以及用哪些指标验证。

**反例分析题**
10. 一个界面有两个候选："Tap [Delete all]" 与 "Tap [Cancel]"，logits 分别为 2.9 与 2.1。说明此时 SPAD 会如何决策、为什么可能有风险，并设计一个实验来量化这类风险。

## 16. 后续阅读建议

**前置论文**：
- AndroidWorld: A Dynamic Benchmarking Environment for Autonomous Agents（Rawles et al., ICLR）——本文的基准与 T3A/M3A 基线的来源，重点读 T3A 的动作空间与提示词结构。
- Fast on-device LLM inference with NPUs（Xu et al., ASPLOS）——理解 NPU 上 LLM 推理的异构执行与静态档位的来源。
- Is your NPU ready for LLMs? Dissecting the hidden efficiency bottlenecks in mobile LLM inference（Cai et al., arXiv:2607.05475）——本文多处引用的移动 LLM 运行时测量。

**直接相关论文**：
- V-Droid: Advancing Mobile GUI Agent through Generative Verifiers（Dai et al., MobiCom）——离散动作空间 + 验证器，对比本文的"边界 logits + 派发"。
- LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding（Elhoushi et al., ACL）——理解"自投机"一词的来源与差异。
- Agent-X: Full Pipeline Acceleration of On-Device AI Agents（Chung et al.）——前缀缓存感知的提示词重构，与本文"静态前缀优先"互补。
- AgentProg（Tian et al., MobiSys）——长程 GUI 任务的历史管理，与本文账本对比。

**后续改进方向**【推演】：候选感知与 SPAD 感知的后训练（校准第一眼置信度）、学习式风险感知派发、分层或检索式记忆、按目标语义而非仅按类型判定合格性。

**阅读顺序**：AndroidWorld → Cai et al. 测量 → 本文 → V-Droid → Agent-X。前两篇建立负载与硬件的两端，本文是连接二者的桥梁。

## 17. 参考资料

- 原文：[arXiv:2611.20772](https://arxiv.org/abs/2611.20772)
- Rawles et al. AndroidWorld: A Dynamic Benchmarking Environment for Autonomous Agents. ICLR.
- Dai et al. V-Droid: Advancing Mobile GUI Agent through Generative Verifiers. MobiCom.
- Xu et al. Fast on-device LLM inference with NPUs. ASPLOS.
- Cai et al. Is your NPU ready for LLMs? Dissecting the hidden efficiency bottlenecks in mobile LLM inference. [arXiv:2607.05475](https://arxiv.org/abs/2607.05475)
- Yin et al. ShadowNPU: System and Algorithm Co-design for NPU-centric On-device LLM Inference. MobiSys.
- Elhoushi et al. LayerSkip: Enabling Early Exit Inference and Self-Speculative Decoding. ACL.
- Schuster et al. Confident Adaptive Language Modeling. NeurIPS.
- Leviathan et al. Fast Inference from Transformers via Speculative Decoding. ICML.
- Tan et al. MobileQuant: Mobile-friendly Quantization for On-device Language Models. Findings of EMNLP.
- Chung et al. Agent-X: Full Pipeline Acceleration of On-Device AI Agents.
- Zhang et al. Does Chain-of-Thought Reasoning Help Mobile GUI Agents? An Empirical Study. Findings of ACL.
- Yang et al. Qwen3 Technical Report. [arXiv:2505.09388](https://arxiv.org/abs/2505.09388)
- Bai et al. Qwen3-VL Technical Report. arXiv:2511.21631.

<!-- 事实核对记录：覆盖 arXiv:2611.20772v1 HTML 全文（2026-12-23 抓取），无附录、无代码链接。核对项：85.0% = (34.8−5.2)/34.8；24.6 pp = 37.7−13.1；80.8%（原文）/ 81.0%（按表 1 计算）；84.9%（原文）/ 84.5%（计算）；21.2%（原文）/ 21.4%（计算）。表 1 与表 2 的 DroidPrefill 行数值不一致、表 2 运行时未注明、快路径 0.9 s 低于平均 prefill 时间、W4A16/Q4_0 的 14.7 pp 差异论文未归因——均已在正文标注。§6–§7 手算数值中标注【推演】者为自造。Qwen3-4B 参数量、词表大小、权重字节数为量级估算，论文未给出。 -->
