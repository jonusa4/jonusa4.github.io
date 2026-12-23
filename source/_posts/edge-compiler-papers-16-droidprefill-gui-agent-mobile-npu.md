---
title: 端侧编译器论文精读（16）：DroidPrefill——以 Prefill 为中心重构手机 NPU 上的 GUI Agent 推理
date: 2026-12-23 16:30:00
categories: [论文精读, LLM on NPU]
tags: [论文精读, edge-compiler-papers, LLM, NPU, 端侧, Prefill, 推理, 性能优化]
math: true
---

> 论文：Building Fully On-Device GUI Agents with Mobile NPUs（Zhe Dong et al.，清华大学 & 北京理工大学，arXiv 2026-11）· [arXiv:2611.20772](https://arxiv.org/abs/2611.20772) · 全文约 9300 词（7 节，无附录），阅读约 40 分钟。本文基于 arXiv 全文 v1 整理，章节号与原文对应。

## 0. 一句话总结 & 为什么读它

GUI 智能体（在手机上替用户点按、输入、滑动完成任务的 LLM 智能体）是典型的"**长输入、短输出**"负载：每一步要读任务说明、整棵 UI 树、交互历史，却只需产出一个动作。而手机 NPU 恰好是"**prefill 快、decode 慢**"的硬件——论文在 Xiaomi 17 上量到 Qwen3-4B 的 QAIRT/W4A16 路径 prefill 吞吐 1,473 token/s、decode 只有 17.9 token/s，相差 82.3×。传统 GUI 智能体却把大把时间花在自回归生成思维链和自由格式的动作上，等于拿 NPU 最慢的能力干最多的活。

DroidPrefill 的解法是把决策搬到 **prefill 边界**：先把当前 UI 编译成一组有内部 ID 绑定的候选动作，每个候选的标签恰好是一个 token；把任务、压缩后的 UI、有界状态账本和候选列表装进一个固定编译的 context profile 做 prefill；然后直接读各候选标签位置的 next-token logits——置信度够高（margin ≥ τ 且动作类型在白名单内）就立即执行（Self-Speculative Action Dispatch，SPAD），不够则从同一份 KV cache 继续一段格式固定的短解码（Structured Decision Refinement，SDR）；只有 Type / Speak 这类需要文本参数的动作才额外生成值（Select-then-Fill）。结果：在 AndroidWorld 上，与同一模型（Qwen3-4B-Instruct-2507）、同一运行时的自回归 T3A+ 基线相比，llama.cpp/Q4_0 路径单步延迟 34.8 s → 5.2 s（−85.0%），Easy 任务成功率 13.1% → 37.7%（+24.6 个百分点）。

为什么端侧编译器开发者要读：它用实测数据揭示了两条静态图 NPU 的"硬约束"——**context profile 一旦编译就固定，选大了吞吐反而下降**（§2.3 图 4），以及 **prefill 与 decode 吞吐相差近两个数量级**——然后把整个应用层的工作负载重新塑形去迎合这两条约束。对做昇腾 / 麒麟 OM 编译器的人来说，这是一篇"编译器约束如何反向定义应用架构"的案例研究。

## 1. 背景与问题

### 1.1 GUI 智能体的推理负载（§2.1）

一个移动 GUI 智能体反复把"用户任务 + 当前 UI 状态 + 交互历史"映射为下一个可执行动作。论文把它写成：

$$a_{t}=\pi_{\theta}(q,s_{t},h_{t})$$

其中 $q$ 是任务，$s_t$ 是当前观测（可包含无障碍树 accessibility hierarchy、UI XML、可见文本、可操作元素元数据，可选截图），$h_t$ 是历史或压缩的任务状态。每执行一个动作，App 状态变化，产生新观测，于是新的推理请求。

关键的不对称在于：$q$ 通常不变，$s_t$ 每步都变且可能很大，$h_t$ 随任务推进增长——**输入很长且动态**；而输出通常只是一个动作加上（必要时）一个文本参数——**输出很短**。传统 GUI 智能体却让模型自回归生成一段推理轨迹再输出动作，这种云端范式照搬到手机上就很不匹配。

### 1.2 失配一：Prefill–Decode 吞吐鸿沟（§2.2）

Transformer 推理分两阶段。prefill 并行处理全部 prompt token 并建立 KV cache；decode 每次生成一个 token，每个都依赖前一个。论文图 2 在手机上测了 Qwen3-4B-Instruct-2507 在两种运行时下的表现：

| 运行时（128-token 工作点） | Prefill 吞吐 (token/s) | Decode 吞吐 (token/s) | 比值 |
|---|---|---|---|
| QAIRT / W4A16（QNN HTP，NPU） | 1,473 | 17.9 | 82.3× |
| llama.cpp / Q4_0（Hexagon NPU） | 897.7 | 19.6 | 45.8× |

（来源：§2.2 图 2。）两个观察：第一，NPU 路径的相位失配最大，手机 CPU/GPU 的 prefill 吞吐低得多；第二，**NPU 的优势几乎全部集中在 prefill**——各后端的 decode 吞吐都在一个较窄的范围内，prefill 吞吐却差异巨大。这意味着把一个 decode 密集的智能体从 CPU/GPU 挪到 NPU，并不能充分利用加速器；必须让流水线把更多可并行的工作交给 prefill，并减少关键路径上的串行生成。

论文引用的一项实证研究（Zhang et al., 2026）还指出，带推理能力的模型对移动 GUI 智能体只有边际且不一致的改善，某些配置下甚至降低性能——也就是说，**无条件的思维链（CoT）是一笔没有收益保证的巨大推理开销**。

把一个 $T$ 步任务的推理延迟写成：

$$T_{\mathrm{model}}\approx\sum_{t=1}^{T}\left(T_{\mathrm{prefill},t}+N_{\mathrm{decode},t}\cdot t_{\mathrm{decode}}\right)$$

再定义 prefill/decode 吞吐比 $\rho = P_{\mathrm{prefill}}/P_{\mathrm{decode}}$。在恒定吞吐近似下，**一个 decode token 的延迟约等于 prefill $\rho$ 个输入 token 的延迟**。QAIRT 路径上 $\rho\approx 82.3$——省掉一个 decode token，就抵得上多输入 82 个 token。论文由此得出一个反直觉的结论：在手机 NPU 上，"最小化总 token 数"不是正确目标，应当最小化的是**按相位加权的推理成本**。

### 1.3 失配二：静态 context profile vs 动态请求长度（§2.3）

移动 NPU 部署通常要**提前（ahead-of-time）编译**，并把最大上下文容量 $C_{\max}$ 固定下来——论文称之为 **context profile**。他们评测了 4K、8K、16K 三种 profile。实际请求长度 $C_{\mathrm{req},t}$ 可以逐步变化，但必须满足：

$$C_{\mathrm{req},t}\leq C_{\max},\quad C_{\max}\ \text{固定},\quad C_{\mathrm{req},t}\ \text{可变}$$

与运行时可配置的 CPU/GPU 后端不同，部署时必须在看到具体 UI 状态之前就决定 $C_{\max}$。

论文从 AndroidWorld 轨迹重建了匹配的 prompt（覆盖 361 个决策状态和 244 次步间摘要调用，统一用 Qwen 分词器），统计结果：

| 请求类型 | 平均长度 | 4K profile 覆盖率 | 8K | 16K |
|---|---|---|---|---|
| T3A 动作 / 摘要请求 | 11.4K / 20.7K token | 1.8% | 25.8% | 59.3% |
| M3A 动作 / 摘要请求 | 5.7K / 7.6K token | 8.8% | 79.5% | 100.0% |

（来源：§2.3 图 3。）传统 GUI 智能体的请求既长又变化剧烈：小 profile 会拒绝或截掉大量请求，大 profile 才能覆盖长尾。但 $C_{\max}$ 变大不是免费的——图 4 显示，QAIRT/W4A16 的 8K、16K 配置即使在实际请求长度 $C_{\mathrm{req}}$ 相同时，prefill 和 decode 吞吐都更低；llama.cpp/Q4_0 的容量惩罚弱一些，但吞吐仍随 KV cache 占用接近容量而下降。原因在于编译容量会改变 KV cache 预留、静态张量 shape、缓冲区分配、内存压力和图调度。

于是出现一个根本的部署折中：**$C_{\max}$ 要足够大以容纳动态请求，但不必要的大 profile 会降低 NPU 效率。**

### 1.4 设计原则（§2.4）

由此得出两条原则：**Prefill 友好**——暴露一个紧凑的动作空间，其语义决策可以在 prefill 边界提取，可执行动作表示为带紧凑标签的有根据（grounded）候选，让 prefill logits 廉价地提供下一动作的信号；**上下文守预算**——任务指令、UI 证据、交互状态、候选动作和输出空间都在目标编译 context profile 内被显式管理。

## 2. 核心思想

一句话：**把"生成动作"改成"在候选标签上做分类"，分类所需的 logits 在 prefill 结束时就有了；再用确定性的上下文压缩把每一步的请求塞进一个小而固定的编译 profile。**

图 5 的架构可以按一步交互的数据流写成：

```text
当前 UI 状态 s_t ──▶ 语义候选编译 ──▶ C_t = {A. Tap[...]  B. Tap[...]  C. Press Back  D. Complete}
                        (G(s_t) 抽取可执行操作，F 按 q 与账本 L_t 过滤；每个标签 = 1 个 token)
                                   │
任务 q ──▶ 静态前缀 x^static(q) ◀──┤
账本 L_t ──▶ 动态后缀 x^dynamic_t ──┘   (Eq.7: 分词长度 + 解码预留 + 模板开销 ≤ C_max)
                                   │
                                   ▼
                         单次 prefill（NPU 静态图）
                                   │
                    读取各候选标签位置的 logits z_{t,i} = f_θ(x_t)[ℓ_i]
                                   │
                 ┌─────────────────┴──────────────────┐
        margin m_t ≥ τ 且动作在白名单内            否则
        ──▶ SPAD：立即执行 argmax 候选          ──▶ SDR：从同一份 KV cache 继续
             (后台可继续解码做一致性检查)              "Pending=…; Evidence=…; Action=<标签>"
                 │                                        │
                 └──────────────┬─────────────────────────┘
                                ▼
                候选带值槽 σ ≠ ∅（Type / Speak）？ ──是──▶ Select-then-Fill 生成文本值
                                │ 否
                                ▼
                          绑定内部 ID，执行动作 a_t；观测 s_{t+1}；确定性更新账本
```

两个关键公式都在 §3.4。prefill 后读标签 logits（公式 (9)）并取最大者（公式 (10)）：

$$z_{t,i}=f_{\theta}(x_{t})[\ell_{i}],\qquad \hat{c}_{t}=\arg\max_{c_{i}\in\mathcal{C}_{t}}z_{t,i}$$

注意此时**没有任何候选 token 被真正提交**——这些 logits 只是_prefill 上下文直接给出的早期动作偏好"。SPAD 的派发条件（公式 (11)，§4.4 公式 (13)(14)）：

$$m_{t}=z_{t,(1)}-z_{t,(2)},\qquad m_{t}\geq\tau\ \land\ \mathrm{Eligible}(\hat{c}_{t},s_{t},L_{t})=\mathrm{TRUE}$$

即最高与次高候选的 logit 差足够大，且动作类型在允许走快路径的集合里（$\tau=0.6$）。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：DroidPrefill 之所以能在 prefill 边界做决策，是因为它把动作空间设计成了"<b>每个候选恰好一个 token</b>"。这样一来，"生成动作"这一步 decode 在数学上就等价于"对候选标签位置的 logits 做 argmax"——而 prefill 本来就会算出最后一个位置的完整 logits。模型没有变、权重没有变，变的是<b>输出的编码方式</b>，让 NPU 高吞吐的那一半能力承担了原本由低吞吐一半承担的工作。</div>

## 3. 方法拆解

### 3.1 语义候选编译（§3.2）

传统 GUI 智能体给模型一个开放式动作空间，模型要联合生成操作类型、目标、定位和可选参数。此前的工作（AndroidWorld 的 T3A、V-Droid 等）已经用过离散或紧凑的动作空间来简化定位；DroidPrefill 把"有根据的候选"同时用作**上下文构建**和**prefill 推理**的共享接口。

候选集由下式生成：

$$\mathcal{C}_{t}=F\!\left(q,\,L_{t},\,G(s_{t})\right)$$

$G(s_t)$ 抽取当前 UI 状态支持的操作，$F$ 按任务 $q$ 和任务状态账本 $L_t$ 做任务与状态相关的过滤。每个候选是四元组：

$$c_{i}=\left(k_{i},\,g_{i},\,d_{i},\,\sigma_{i}\right)$$

$k_i$ 是操作类型，$g_i$ 是内部定位（绑定到无障碍节点 ID），$d_i$ 是面向模型的语义描述，$\sigma_i$ 是可选的值槽。**模型从不直接生成 $g_i$**，执行器内部维护这个绑定——这就把"定位"问题从生成任务里彻底剥离了。

**生成与过滤规则。** 只为可见且启用、支持相应交互的元素生成操作：可点击、可长按、可编辑、可滚动的元素分别产生对应的定位操作。被动文本并入其可操作祖先的描述；指向同一可执行目标和同一操作的候选去重。描述在状态会影响动作效果时保留状态信息，例如一个有状态的开关会写成"A. Tap [Wi-Fi switch; currently on; tapping turns it off]"而不是简单的"Tap [Wi-Fi]"。编译器还纳入适用的全局与终止操作——OpenApp、Back、Home、Wait、方向性 Swipe、Complete、Speak——并由前台 Activity 与账本状态抑制冗余或过期操作（如重新打开当前应用、重复执行一个没有引起 UI 变化的动作）。

**参数化操作与紧凑标签。** 参数化操作保留未解析的值槽：Type 指定可编辑目标但留空文本值，Speak 表示终止性回答、内容在选择后才生成。过滤后的候选从一个经分词器验证的词表里拿到紧凑标签，例如：

```text
A. Tap [Add alarm]
B. Tap [7:30 alarm; currently disabled]
C. Press Back
D. Complete the task
```

每个标签在部署所用分词器下恰好是**一个 token**，并映射到当前步恰好一个内部执行器载荷。于是候选的语义在 prefill 阶段被处理，而动作选择只需在一个极小的词表空间上进行。

### 3.2 高效上下文管理（§3.3）

给定编译容量 $C_{\max}$，DroidPrefill 的目标不是"尽量缩短 prompt"，而是**在预算内保住决策关键信息**。它不是先拼完整 prompt 再截断，而是在序列化之前就把预算显式分配给任务指令、UI 证据、任务状态、候选描述和结构化输出：

$$T_{\theta}(x_{t})+R_{\mathrm{dec}}+R_{\mathrm{tpl}}\leq C_{\max}$$

$T_\theta(\cdot)$ 是分词器，$R_{\mathrm{dec}}$ 为 SDR 预留的解码容量，$R_{\mathrm{tpl}}$ 是聊天模板与运行时开销。被选中的参数化动作若需填值，用单独的、另有界的 fill 请求。

**候选锚定的 UI 压缩（Candidate-Grounded UI Compression，CGUC）。** 直接序列化无障碍树包含大量对下一动作决策无用的信息：空容器、重复子孙、绝对坐标、框架特有元数据。CGUC 以当前候选集为参照：被候选目标引用的节点是**强制证据**；压缩器保留可执行元素、其决策相关状态、以及区分竞争操作所需的邻近标签；被动标签挂到最近的可操作祖先而非独立暴露；执行器使用的元素 ID 在内部保留，保证候选描述与可执行动作定位一致；与动作选择无关的冗余结构和属性一律去掉。

**有界状态账本（Bounded State Ledger，BSL）。** 完整的交互转录随任务无限增长，T3A 风格的智能体通常每步后再调一次模型做摘要——多一次推理请求，且摘要误差会传播到后续决策。DroidPrefill 改为维护一个有界账本 $L_t$，从观测到的转移 $(s_{t-1},a_{t-1},s_t)$ **确定性地**更新：记录当前 Activity、最近执行的操作、观察到的 UI 变化、已达成的子目标、重复的无效动作；冗余或过期条目在固定条目预算内合并或删除。整个过程在本地智能体运行时完成，不需要任何模型调用。

**缓存友好的组装。** 请求序列化成"静态前缀 + 动态后缀"：

$$x_{t}=\left[x^{\mathrm{static}}(q)\,;\,x^{\mathrm{dynamic}}_{t}\right]$$

静态前缀含系统指令、动作协议、输出契约、任务指令和固定示例；动态后缀含前台 Activity、压缩后的 UI、状态账本、候选和选择查询。确定性的格式化保证静态部分在各步之间**逐字节相同**，在运行时支持时可复用其 KV 状态。

### 3.3 Prefill 中心推理（§3.4）

**读 logits。** DroidPrefill 把候选列表放在请求末尾，并以一个专用的决策边界结束：

```text
Candidate operations: A. Tap [Internet; Networks available] B. Press Back C. Swipe down D. Complete the task
Decision:
```

prefill $x_t$ 后，运行时读取与每个合法标签对应的 next-token logit，即公式 (9)，取 argmax 得到首选候选（公式 (10)）。

**SPAD：置信即派发。** 派发条件见公式 (11)。满足时直接执行 $\hat c_t$，不等任何额外解码。论文强调，对于被 SPAD 接受的决策，动作立即执行，而同一份继续解码可以在后台进行以做一致性检查与遥测——"当前实现降低的是推理延迟，并不依赖停止继续解码来声称降低了模型计算量"。这是一个诚实的说明：关键路径变短了，但后台 token 仍在生成。

**SDR：不确定才多想一步。** 未通过 SPAD 时，DroidPrefill 不会立即执行排名第一的候选，而是进入短的结构化决策精炼：目的是在提交最终动作前给模型额外计算，让它重新考虑待办子目标、检视当前 UI 中的相关证据、消解候选间的歧义。运行时在**第一个继续位置屏蔽候选标签**，然后从原始 prefill 产生的 KV cache 继续自回归解码。与开放式 CoT 不同，SDR 采用紧凑格式且仅在 prefill 决策不够置信时调用：

```text
Pending=<unfinished subgoal>; Evidence=<evidence from the current state>; Action=<candidate label>
```

这一结构沿三个维度约束精炼：**有条件**（直接了当的决策不付额外自回归成本）、**有界输出**（不是开放式推理轨迹）、**决策仍锚定候选集**（不重新打开动作空间，执行器也无需解释任意模型生成的动作）。

**Select-then-Fill。** 多数 GUI 操作在选定操作与目标后就完全确定（Tap、Back、Home、Swipe、Wait、Complete），只有 Type、Speak 这类参数化操作需要文本值。DroidPrefill 把操作选择与值生成分开：

$$\begin{aligned}a_{t}&=\Phi(\hat{c}_{t}), && \sigma(\hat{c}_{t})=\varnothing\\ a_{t}&=\Phi(\hat{c}_{t},v_{t}), && \sigma(\hat{c}_{t})\neq\varnothing\end{aligned}\qquad v_{t}=f_{\theta}^{\mathrm{fill}}(q,s_{t},L_{t},\hat{c}_{t})$$

$\Phi$ 把候选与可选值绑定成 Android 可执行动作；fill 阶段用同一模型，但**不能改变已选的操作或目标**。执行前系统校验候选仍有效、所需值已具备；执行后观测新状态、确定性更新账本，进入下一步。

## 4. 实验与结果

### 4.1 实验设置（§4.1）

| 项目 | 配置 |
|---|---|
| 评测方式 | "分离式"设置：Android 模拟器与基准控制器跑在宿主 PC 上（便于任务初始化、状态重置、动作注入、成功判定）；每步把原始 UI 观测传给手机，收回手机选出的动作 |
| 手机 | Xiaomi 17，Snapdragon 8 Elite Gen 5；UI 解析、候选编译、上下文管理、账本维护、模型推理、动作选择、值填充与校验全部在手机上 |
| 运行时 | GenieX QAIRT（预编译 W4A16 bundle，QNN HTP 后端）；GenieX llama.cpp（Q4_0 GGUF，配置到 Hexagon NPU） |
| 模型 | 文本配置：Qwen3-4B-Instruct-2507；视觉配置：Qwen3-VL-4B-Instruct。主评测用公开发布的权重，**不做任务特定微调** |
| 基准 | AndroidWorld 完整基准，沿用官方 Easy / Medium / Hard 标签 |
| 基线 | T3A+（AndroidWorld 文本智能体 + AndroidLab 式 XML 压缩）；M3A+（多模态版 + 同样压缩）；Screenshot-only（Qwen3-VL-4B、MAI-UI-2B、GUI-Owl-1.5-4B，GGUF 本地运行）；V-Droid-offline（保留其发布模型做验证器，工作记忆更新与动作补全换成本地 Qwen3-4B） |
| 指标 | 任务成功率；效率按交互步微平均：把一个任务内所有模型调用的输入 / 输出 token 求和再除以步数（含摘要、记忆更新、填值等辅助调用）；推理延迟沿模型关键路径测，SPAD 接受后后台继续的计算不计入 |

### 4.2 端到端结果（§4.2，表 1）

| 观测 | 方法 | 运行时 / 量化 | Easy SR | Med+Hard SR | 输入 tok/步 | 输出 tok/步 | 延迟 (s/步) |
|---|---|---|---|---|---|---|---|
| A11y only | T3A+ | QAIRT / W4A16 | 10.7 | 0.0 | 4023.0 | 318.6 | 24.2 |
| A11y only | V-Droid-offline | QAIRT / W4A16 | 11.5 | 0.0 | 31583.8† | 47.1 | 10.6 |
| A11y only | **DroidPrefill-A11y** | QAIRT / W4A16 | **23.0** | 3.6 | 1830.4 | 26.7 | **4.6** |
| A11y only | T3A+ | llama.cpp / Q4_0 | 13.1 | 5.5 | 4917.4 | 249.4 | 34.8 |
| A11y only | V-Droid-offline | llama.cpp / Q4_0 | 26.2 | 3.6 | 41956.9† | 45.4 | 13.3 |
| A11y only | **DroidPrefill-A11y** | llama.cpp / Q4_0 | **37.7** | 7.3 | 1833.4 | 33.0 | **5.2** |
| A11y + 截图 | M3A+ | QAIRT / W4A16 | 14.8 | 0.0 | 4118.4 | 111.7 | 19.7 |
| A11y + 截图 | **DroidPrefill-Hybrid** | QAIRT / W4A16 | **23.0** | 1.8 | 2313.1 | 32.3 | **15.0** |
| A11y + 截图 | M3A+ | llama.cpp / Q4_0 | 24.6 | 3.6 | 5248.2 | 106.9 | 65.9 |
| A11y + 截图 | **DroidPrefill-Hybrid** | llama.cpp / Q4_0 | **31.1** | 5.5 | 2310.3 | 39.3 | **37.5** |

（† V-Droid 因跨调用复用大段缓存前缀，每步实际只预取约 3,370.3 token。Screenshot-only 三行：Qwen3-VL-4B 14.8/7.3、MAI-UI-2B 8.2/0.0、GUI-Owl-1.5-4B 16.3/3.6，延迟 16.1 / 13.3 / 18.6 s。来源：§4.2 表 1。）

**任务效果。** A11y-only QAIRT 下 Easy 成功率 10.7% → 23.0%；llama.cpp 下 13.1% → 37.7%，后者即论文摘要的 +24.6%，是所有部署中最大增益。提升集中在 Easy 任务，Medium / Hard 上有限——作者的解读是：DroidPrefill 主要消除了**推理与接口相关的失败模式**，对于底层模型有能力完成的任务有效；更难的任务仍受紧凑模型的语义推理与长程规划能力上限约束。

**推理效率。** QAIRT/W4A16 下，每步输入从 4,023.0 降到 1,830.4 token（−54.5%），输出从 318.6 降到 26.7 token（−91.6%），延迟 24.2 s → 4.6 s（−80.8%，5.2×）。llama.cpp/Q4_0 下 34.8 s → 5.2 s（−85.0%）。输出 token 的大幅下降是关键——它直接对应 §2.2 里最贵的那部分计算。

**运行时与量化效应。** 同一个 DroidPrefill-A11y 在 QAIRT/W4A16 下 Easy 23.0%，在 llama.cpp/Q4_0 下 37.7%。作者提到 W4A16 的激活量化可能是原因之一（已有测量表明 W4A16 提升 NPU 效率但引入模型相关的质量下降），但由于比较同时改变了运行时和量化格式，**论文明确不作因果归因**，只视为系统级的运行时 / 量化效应。

**视觉输入没有稳定收益。** AndroidWorld 提供 1080×2400 截图，但在手机上直接处理这种分辨率极其昂贵——全分辨率或接近全分辨率的视觉编码需要 80 s 以上，缩到 512×512 则只需几秒。主评测因此固定 512×512（这也与静态编译的视觉 profile 一致，后者限制了视觉 token 预算与输入 shape）。但激进下采样会丢掉对定位重要的细节：224×512 经常产生畸形坐标，448×1024 则大幅增加延迟却不能可靠恢复定位。再加上截图与 A11y 结合也没有稳定优于单一模态——视觉编码器开销和额外视觉 token 对紧凑模型而言可能超过多模态带来的收益。

### 4.3 消融（§4.3，表 2，AndroidWorld Easy split）

| 变体 | SR (%) | 输入 tok/步 | 输出 tok/步 | 延迟 (s/步) |
|---|---|---|---|---|
| DroidPrefill | 37.7 | 1800.4 | 22.2 | 4.4 |
| w/o SPAD | 37.7 | 1789.0 | 32.4 | 5.6 |
| w/o SDR（换成自由 CoT） | 21.3 | 1340.5 | 213.7 | 24.1 |
| w/o CGUC（换成 AndroidLab 式 XML 压缩） | 31.1 | 2659.7 | 30.2 | 6.4 |
| w/o BSL（换成普通动作历史） | 21.3 | 1771.1 | 30.4 | 5.1 |

- **SPAD**：关闭后成功率不变（37.7%），延迟 4.4 → 5.6 s，输出 22.2 → 32.4 token——它只缩短关键路径，不改变任务效果。
- **SDR**：换成自由 CoT 后输出暴涨到 213.7 token/步，延迟 24.1 s，成功率反而降到 21.3%——**不受约束的推理在 NPU 上代价巨大且对 GUI 决策无益**。
- **CGUC**：换成通用 XML 压缩后输入 1,800 → 2,660 token，延迟 6.4 s，成功率 31.1%——候选锚定的压缩在同样预算下保留了更紧凑、更相关的 UI。
- **BSL**：换成普通动作历史后输入长度几乎不变（1,771 vs 1,800），但成功率掉到 21.3%——账本的收益**不在于省 token，而在于转移与状态感知的表示保留了追踪任务进度所需的信息**。

### 4.4 SPAD 分析（§4.4，图 7）

SPAD 用"动作感知的资格集合 + 最高两个候选分数的 margin"。各操作类型的首次决策与结构化决策的一致率差异很大：OpenApp 100.0%、Wait 97.2%、Type 93.3%、Tap 84.7%；论文只让这些操作进快路径，其余不合格。Type 走快路径时只派发操作与目标的选择，文本值仍在后续 fill 阶段生成。

在 $\tau=0.6$ 的工作点，扩展后的策略把 **24.7%** 的决策送进快路径；其中 **95.5%** 与结构化决策一致，所有不一致都发生在**本来就已失败**的轨迹里，成功轨迹中的动作全部不变——因此轨迹保持回放下成功率仍为 37.7%。没有任何 Complete、破坏性或返回答案的操作进入快路径。

快路径决策平均 **0.9 s** 即可执行，走 SDR 的决策需 5.8 s，对被派发的决策而言关键路径缩短 84.9%。回放到全部步上，平均输出从 32.4 降到 22.2 token/步，延迟从 5.6 降到 4.4 s/步（−21.2%）。

### 4.5 真机端到端验证（§4.5）

为验证分离式设置之外的可行性，作者把完整流水线部署到一台实体手机上跑 RealMobile（Xiaomi-GUI-0）的代表性任务，UI 观测、解析、候选编译、上下文构建、NPU 推理、动作选择、值填充与交互执行全部在同一设备上。平均端到端单步延迟 **5.0 s**（含模型推理与真机交互开销）。作者把这一实验定位为可行性验证，而非基准规模的准确率评测。

### 4.6 实验设置的局限

- 基准跑在宿主 PC 的模拟器上，手机只负责智能体逻辑；真机验证只有代表性任务、没有成功率数据。
- 只评测了 Qualcomm Snapdragon 8 Elite Gen 5 一款手机、两种运行时。
- 提升集中在 Easy 任务；Medium / Hard 的绝对成功率很低（最高 7.3%）。
- W4A16 与 Q4_0 的成功率差异未做因果隔离。
- SPAD 的阈值 $\tau$ 与资格集合是**人工标定**的；SPAD 接受后后台解码仍在进行，论文只主张延迟收益。
- 输入 token 的统计里包含辅助调用，但 DroidPrefill 的 fill 请求与 T3A+ 的摘要请求在"是否计入延迟"上可能有细微差别（论文说延迟按关键路径计）。

## 5. 对端侧编译器 / Depth-First 融合的启示

DroidPrefill 是一篇系统论文，但它对编译器的启发在于：**当编译器把 $C_{\max}$ 和 prefill/decode 的性能特征暴露给上层后，上层可以反过来重塑负载。** 对昇腾 / 麒麟的 OM 编译器与运行时，我认为有这些可操作的点。

**（1）把"context profile 的代价"量化并暴露给应用。** 论文图 4 的结论——8K/16K profile 在同样实际长度下吞吐更低——在昇腾 / 麒麟上同样成立（OM 模型的 max seq len 固定后 KV cache 预留与 shape 都随之确定）。编译器应当在 profiling 阶段输出"各 context 桶下的 prefill / decode 吞吐曲线"，让应用层像 DroidPrefill 那样有意识地选择小 profile 并用上下文管理去适配，而不是无脑按最大可能长度编译。具体做法：ATC 转换时产出多个 seq-len 桶的 OM 模型，运行时按请求长度选桶，并把"本桶容量"作为约束交给应用。

**（2）让 prefill 图直接输出"指定位置的 logits"，把分类式解码交给运行时。** DroidPrefill 的核心技巧是 prefill 结束时最后一个位置的 logits 已经可用，argmax 限制在候选标签集合上就等价于一次 decode。昇腾 / 麒麟的 prefill 图通常已经输出末位置 logits，运行时只需要：（a）允许调用方传入一个"合法 token 集合"做受限 argmax；（b）把 margin（top-1 减 top-2）作为返回值。这是一个纯运行时特性，不需要改图，但能解锁一类"prefill 即决策"的应用。

**（3）静态前缀逐字节一致 + 前缀 KV 复用。** 公式 (8) 的静态/动态分段要求运行时支持前缀 KV cache 复用——这正好是本系列第 15 篇的主题。昇腾 / 麒麟静态图下实现前缀 KV 复用的前提是：prefill 图能接受"外部传入的 KV cache 前缀"作为输入，且 KV 布局在不同请求间稳定。编译器需要把 KV cache 从"图的内部状态"改为"显式输入 / 输出张量"，这和 FlashAttention 类算子在昇腾上暴露 KV 作为输入的做法一致。

**（4）为 agent 类负载保留权重-only 量化路径。** 论文观察到 W4A16 与 Q4_0 下同一智能体成功率相差 14.7 个百分点（虽然未做因果归因）。SPAD 依赖候选标签 logits 的 margin，激活量化可能直接影响这个 margin 的可靠性。编译器在为 agent 场景出包时，应同时提供 W4A16 与权重-only 的 INT4 路径，并让应用层能按任务在两者间切换。

**（5）视觉 profile 的分辨率–延迟曲线要提前给出。** 论文的 512×512 是在 80 s（全分辨率）与畸形坐标（224×512）之间妥协的结果。对带视觉编码器的多模态端侧模型，编译器应支持多分辨率桶并给出各桶的延迟，让应用层按 grounding 需求选，而不是被一个静态视觉 profile 锁死。

**（6）decode 图的最小序列维度与 fill 请求。** Select-then-Fill 的 fill 请求是一次短 decode（只生成一个值），对运行时的要求是"从已有 KV cache 继续解码一个小段"——这在动态 shape 运行时是自然操作，在静态图下需要专门的 decode 图并接受 KV cache 作为输入（与第 17 篇 Orion 的"最小序列维度 16"是同一类问题）。

**与 Depth-First 融合的关系。** 本文不涉及层融合，但 §2.2 的吞吐比值 $\rho\approx 82$ 给出了一个有用的量：在端侧 NPU 上，**减少一个 decode token 的价值相当于减少约 82 个 prefill token**。这一比值可以指导编译器决定在 prefill 图上做多激进的融合（prefill 吞吐每提升一点都乘以大量 token），以及在 decode 图上是否值得为减少一次 dispatch 做更深的融合。

## 6. 局限与开放问题

1. **模型能力上限。** 提升集中在 Easy 任务；Medium / Hard 成功率最高 7.3%，DroidPrefill 改变的是模型的使用方式，不是模型本身。
2. **依赖无障碍树。** A11y 表示对视觉丰富或自定义渲染的界面可能不完整；论文建议未来在结构化信息不足时才调用视觉编码器。
3. **SPAD 的人工标定。** 阈值 $\tau$ 与资格集合靠经验设定，缺乏学习的风险感知派发；有界账本在超长任务中仍可能丢信息。
4. **平台与规模。** 只在 Qualcomm 一款 SoC 上评测；真机验证是代表性任务而非基准规模；持续能耗与热条件未评估。
5. **后台解码未停止。** SPAD 缩短了关键路径但未减少总计算量；若运行时能在动作确认后真正终止继续解码，才能省算力。
6. **候选编译的正确性。** $F$ 与 $G$ 的过滤规则若漏掉正确动作，模型再强也选不到；论文未报告因候选缺失导致的失败比例。

## 7. 面试与工作中怎么讲这篇

**Q：DroidPrefill 为什么能把"生成动作"变成"prefill 边界的分类"？**

A：两个条件缺一不可。第一，动作被编译成了候选集，每个候选的标签在部署分词器下恰好是一个 token，所以"选动作"等价于"在候选标签位置做 argmax"，而 prefill 本来就会算出最后一个位置的 logits。第二，候选的内部 ID 由执行器维护，模型只负责在语义描述中选，不负责生成坐标或节点 ID。两者合在一起，decode 的第一步就被 prefill 吸收了。

**Q：那为什么还需要 SPAD 和 SDR？直接取 argmax 不行吗？**

A：prefill 给出的 logits 只是"早期偏好"，不确定时直接执行会出错。SPAD 用 top-1 与 top-2 的 margin 加动作类型白名单筛出可靠决策（$\tau=0.6$ 下 24.7% 的决策走快路径，95.5% 与结构化决策一致，不一致的都在本已失败的轨迹里）；其余决策从同一份 KV cache 继续一段格式固定的短解码（"Pending=…; Evidence=…; Action=…"），既有额外思考又不开开放式 CoT。消融显示换成自由 CoT 后输出从 22 涨到 214 token/步，成功率反降。

**Q：85.0% 的延迟降低是在什么条件下测的？**

A：Xiaomi 17（Snapdragon 8 Elite Gen 5），GenieX llama.cpp 运行时、Q4_0 量化、Qwen3-4B-Instruct-2507、AndroidWorld 完整基准、A11y-only 观测。基线 T3A+ 用同一模型同一运行时，加了 AndroidLab 式 XML 压缩。延迟按模型关键路径计，SPAD 接受后后台继续的解码不计入。QAIRT/W4A16 路径下降幅是 80.8%（24.2 → 4.6 s）。

**Q：有界状态账本的输入长度几乎没变，为什么成功率差这么多？**

A：消融里 w/o BSL 的输入是 1,771 对 1,800 token，但成功率从 37.7% 掉到 21.3%。作者的解释是账本的收益不在省 token，而在于它从 $(s_{t-1},a_{t-1},s_t)$ 确定性记录了已达成的子目标、观察到的 UI 变化和重复无效动作——这些是追踪任务进度所需、而普通动作历史不表达的信息。这个例子提醒我们：上下文管理的目标是"保住决策关键信息"，不是"压缩率"。

**Q：这对 NPU 编译器意味着什么？**

A：三件事。context profile 不是越大越好，编译器应给出各桶的性能曲线让应用选小桶；prefill 图的末位置 logits 应作为一等输出暴露，并支持受限 argmax 与 margin；前缀 KV 复用需要 KV cache 从图的内部状态变成显式张量 I/O。

## 8. 参考资料

- 原文：[arXiv:2611.20772](https://arxiv.org/abs/2611.20772)
- 基准与基线：AndroidWorld / T3A / M3A（Rawles et al., ICLR 2025）；AndroidLab XML 压缩（Xu et al., ACL 2025）；V-Droid（Dai et al., MobiCom 2026）；MAI-UI（Zhou et al., 2025）；Mobile-Agent-v3.5 / GUI-Owl（Xu et al., 2026）；Xiaomi-GUI-0 / RealMobile（Cao et al., 2026）
- 端侧 LLM 推理：LLM.NPU（Xu et al., ASPLOS 2025）；ShadowNPU（Yin et al., MobiSys 2026）；移动 LLM 运行时效率测量（Cai et al., 2026）；MobileQuant（Tan et al., EMNLP Findings 2024）；PowerInfer-2（Xue et al., 2024）；LLM in a flash（Alizadeh et al., ACL 2024）；端侧 LLMaaS 上下文管理（Yin et al., SenSys 2026）；Agent-X（Chung et al., MobiSys 2026）
- 推理与 CoT：CoT 对移动 GUI 智能体的实证研究（Zhang et al., ACL Findings 2026）；投机解码（Leviathan et al., ICML 2023）；LayerSkip（Elhoushi et al., ACL 2024）；CALM（Schuster et al., NeurIPS 2022）
- 模型：Qwen3 技术报告（Yang et al., 2025）；Qwen3-VL 技术报告（Bai et al., 2025）

<!-- 事实核对记录
1. 85.0%、80.8%、5.2×、24.6 个百分点、54.5%、91.6%：§4.2 "Inference efficiency" 与 "Task effectiveness"；摘要中的"up to 85.0% / 24.6%"对应 llama.cpp/Q4_0 列；
2. 表 1 全部数字：§4.2 表 1；V-Droid 实际预取 3,370.3 token：表 1 脚注 †；
3. 图 2 吞吐数字（1,473 / 17.9 / 82.3×；897.7 / 19.6 / 45.8×）：§2.2；公式 (1)–(4)：§2.1–§2.3；
4. 图 3 的 prompt 统计（361 决策状态、244 摘要调用、11.4K / 20.7K / 5.7K / 7.6K、覆盖率）：§2.3；
5. 公式 (5)–(12)：§3.2–§3.4；候选示例文本、SDR 格式："Decision:" 边界示例：§3.2、§3.4；
6. 硬件 Xiaomi 17 / Snapdragon 8 Elite Gen 5、GenieX 两种运行时、模型：§4.1.1–4.1.2；基线定义：§4.1.4；指标口径：§4.1.3；
7. 视觉分辨率（1080×2400、>80 s、512×512、224×512、448×1024）：§4.2 "Observation modality"；
8. 表 2 消融数字：§4.3；SPAD 数字（τ=0.6、一致率、24.7%、95.5%、0.9 s / 5.8 s、84.9%、21.2%）：§4.4；
9. 真机 5.0 s：§4.5；
10. 不确定项：消融表 2 的运行时未在表注中明示（正文以 llama.cpp/Q4_0 的 37.7% 为基准，推断为该路径）；W4A16 与 Q4_0 的差异论文明确未作因果归因；SPAD 后台解码是否可终止论文未说明。
-->
