---
title: 端侧编译器论文精读（17）：Orion——绕过 CoreML 直接编程 Apple Neural Engine
date: 2026-12-23 17:00:00
categories: [论文精读, LLM on NPU]
tags: [论文精读, edge-compiler-papers, LLM, NPU, 端侧, ANE, 推理, 性能优化]
math: true
---

> 论文：Orion: Characterizing and Programming Apple's Neural Engine for LLM Training and Inference（Ramchandran Kumaresan，作者单位仅标注开源仓库地址、未列机构，arXiv 2026-03）· [arXiv:2603.06728](https://arxiv.org/abs/2603.06728) · 全文约 7800 词（11 节，无附录），阅读约 35 分钟。本文基于 arXiv 全文 v1 整理，章节号与原文对应。

## 0. 一句话总结 & 为什么读它

Apple Neural Engine（ANE）装在超过 20 亿台设备上，M4 一代标称 38 TOPS（INT8）、16 核，但对 LLM 来说它一直是一块"暗加速器"：唯一的公开接口 CoreML 是个黑盒调度器，开发者无法强制走 ANE、无法查看 ANE 程序、无法算梯度；ANE 的原生指令集（由 Model Intermediate Language，MIL 编译而来）没有文档，编译与求值 API 藏在私有框架 `AppleNeuralEngine.framework` 里。Orion 在 maderix 逆向出私有 API 调用序列、ANEgpt 做出 110M 模型训练核的基础上，给出了**第一个把"直接 ANE 执行 + 编译流水线 + 可断点续训的稳定多步训练"合在一个原生运行时里的开源系统**：用 `dlopen()` 加载 `_ANEClient` / `_ANECompiler` 等私有类绕过 CoreML；整理出 20 条 ANE 编程约束（其中 14 条为开发中新发现）；一个 27 算子的图 IR 经 5 个优化 pass 降到 ANE 原生 MIL；IOSurface 零拷贝张量 I/O、程序缓存和增量编译。

最有趣的贡献是**增量编译（delta compilation）**：ANE 把权重在编译期"烤"进程序，朴素训练每步都要全量重编译 60 个带权核（约 4.2 s，占单步 83.9%）。Orion 发现只要卸载程序、改写磁盘上的权重文件、再重新加载，就能完全绕过 `ANECCompile()`——因为程序身份由 MIL 文本和权重字典的 key 决定，与权重数值无关。单步重编译从 4,200 ms 降到 494 ms（8.5×），整步从 5,108 ms 降到 1,345 ms（3.8×），1000 步训练从约 85 分钟缩到 22.4 分钟。此外还有 LoRA adapter-as-input：把低秩矩阵 $A$、$B$ 当 IOSurface 输入而不是烤进程序，适配器热切换零重编译。

为什么端侧编译器开发者要读：它是一份**闭源 NPU 的"约束目录"**，而且每条约束都带症状和解法——这对昇腾 / 麒麟这种"合法 IR 但硬件静默拒绝"的场景极有参考价值；它对"权重固化"这一约束的分析与绕过，直接对应昇腾 OM 模型把权重打包进 `.om` 的设计。

## 1. 背景与问题

### 1.1 ANE 硬件与软件栈（§1、§2.1）

ANE 自 A11 Bionic（2017）起存在于每一颗 Apple Silicon 中。论文表 1 总结了 M4 Max 一代的特性（主要来自 maderix 的测量，Orion 独立确认）：

| 属性 | 数值 |
|---|---|
| 代际 | H16 |
| Neural Engine 核数 | 16 |
| 标称峰值（INT8，Apple 规格） | 38 TOPS |
| 实测峰值（fp16） | ~19 TFLOPS |
| 片上 SRAM | 32 MB |
| 求值队列深度 | 127 |
| 派发开销（XPC + IOKit） | ~0.095 ms |
| 空闲功耗 | 零（硬电源门控） |

一个重要的"祛魅"：Apple 标称 38 TOPS INT8，但 ANE 在计算前会把 INT8 反量化成 fp16，实测峰值约 19 TFLOPS fp16——INT8 只省带宽，不省计算周期。此外工作集超过 32 MB SRAM 后性能下降约 30%（被迫溢出到 DRAM）。

ANE 采用**编译–派发模型**：程序用 MIL 表达，由 `_ANECompiler` 编译成 E5 微码，再经 `_ANEClient` 求值。所有张量 I/O 走 IOSurface 共享内存，固定 `[1, C, 1, S]` 布局（fp16），实现 CPU 与 ANE 之间的零拷贝。**关键约束：权重在编译期固化**——权重张量嵌入编译后的程序，编译后不可修改。朴素地看，训练中每次更新权重都得全量重编译；但论文 §5 证明可以利用 `_ANEModel` 的卸载/重载接口绕过编译器。

### 1.2 私有 API 模型（§2.2）

Orion 通过 `dlopen()` 和 `objc_getClass()` 在运行时从 `/System/Library/PrivateFrameworks/AppleNeuralEngine.framework` 加载私有类：

| 类 | 角色 |
|---|---|
| `_ANEClient` | 到 ANE 守护进程的单例连接 |
| `_ANECompiler` | MIL → E5 微码编译 |
| `_ANEInMemoryModel` | 内存中的模型（不经过文件系统） |
| `_ANEInMemoryModelDescriptor` | 接受 MIL + 权重 blob |
| `_ANEModel` | 持有编译后程序的句柄 |
| `_ANERequest` | 求值请求规格 |
| `_ANEIOSurfaceObject` | 张量 I/O 的 IOSurface 封装 |

### 1.3 前人工作（§2.3）

三个项目构成了 Orion 的基础：

- **maderix**：做出基础性突破——逆向出私有 API 调用序列（编译 → 加载 → 求值），演示了从 C 直接派发 ANE，并给出第一份 M4 ANE 的实证特性：戳破 38 TOPS 神话；发现 32 MB SRAM 性能悬崖（超出后掉 30%）；测得 XPC + IOKit 派发开销约 0.095 ms；发现 1×1 卷积比等价 matmul 吞吐高 3×；深图（16–64 算子）可达 94% ANE 利用率而单算子只有约 30%；发现每进程约 119 次编译的上限。
- **ANEgpt**：把 maderix 的 API 扩展到 Transformer 训练，实现了 110M 参数模型的前向与反向。但它**在续训后的第一步就 NaN 发散**，用 Python 做编排，用字符串拼接生成 MIL，没有编译器或优化流水线。
- **hollance/neural-engine**：通过 CoreML 层面的实验记录 ANE 特性，确立了对 `[B, C, 1, S]` 布局和 1×1 卷积的偏好。

Orion 使用 maderix 的 API 序列和硬件特性、ANEgpt 的训练核结构、hollance 的布局洞见，在此之上的贡献是：（a）带图 IR、优化 pass 和验证过代码生成的编译器；（b）可断点续训的稳定多步训练（修了三个致 NaN 的 bug）；（c）14 条新发现的 MIL IR 与内存约束；（d）完整的 Objective-C 运行时（Python 只用于一次性权重转换）。

### 1.4 论文要回答的问题

归根结底是两个问题：**闭源 NPU 的未文档化约束到底有多少、是什么样？** 以及 **在"权重编译期固化"的硬件上，训练和适配器切换是否可行、代价多大？**

## 2. 核心思想

一句话：**把 ANE 当作一台"编译一次、权重可换"的固定功能机——图的身份由 MIL 文本定义，权重只是附属文件；所有不能进 ANE 的操作（采样、优化器、损失、大词表分类器反向、嵌入查表）明确交给 CPU。**

Orion 的五层结构（论文图 1）：

```text
┌─────────────────────────────────────────────────────────────┐
│ CLI 应用：infer / train / bench                              │
├─────────────────────────────────────────────────────────────┤
│ 模型层：配置、分词器（原生 BPE / SentencePiece）、权重加载     │
├─────────────────────────────────────────────────────────────┤
│ 编译器：27 算子图 IR → 5 个优化 pass → MIL 代码生成            │
│   DCE → 恒等消除 → 类型转换融合 → SRAM 标注 → ANE 约束校验     │
├─────────────────────────────────────────────────────────────┤
│ 运行时：IOSurface 零拷贝 I/O · 程序缓存（复合键）· 增量编译     │
├─────────────────────────────────────────────────────────────┤
│ 私有 API：_ANEClient / _ANECompiler / _ANEModel … → E5 微码  │
└─────────────────────────────────────────────────────────────┘
```

增量编译的核心洞察在 §5.1：编译后的程序由 `_ANEModel` 对象管理，后者暴露 `unloadWithQoS:` 与 `loadWithQoS:`。卸载后，其背后的权重文件（BLOBFILE）可以在磁盘上被修改；重新加载会拾取新权重而**不调用 `ANECCompile()`**——E5 微码和 MIL 文本都没变，只有权重数据被刷新。更关键的是，当 MIL 文本和权重字典的 key 相同时，ANE 会分配同一个 `hexStringIdentifier`（三个 SHA-256 哈希的复合），程序内部身份在重载间得以保持。

$$\text{单步时间}=\underbrace{908\ \mathrm{ms}}_{\text{计算}}+\underbrace{4200\ \mathrm{ms}}_{\text{全量重编译 (v1.0)}}\ \longrightarrow\ \underbrace{849\ \mathrm{ms}}_{\text{计算}}+\underbrace{494\ \mathrm{ms}}_{\text{增量重载 (v2.0)}}$$

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>："权重固化"看起来是硬件限制，实际上是<b>编译产物的组织方式</b>：ANE 把权重嵌进程序，但程序的身份哈希只看 MIL 文本和权重字典的 key，不看权重数值。Orion 的增量编译正是利用了"身份"与"数据"的分离——保留身份、替换数据。这个观察对任何把权重打包进模型文件的静态图编译器（包括昇腾 OM）都有直接的对应物。</div>

## 3. 方法拆解

### 3.1 ANE 约束目录：20 条（§3，表 3）

论文把这 20 条按来源标注：P = 前人（maderix / hollance）通过硬件级基准和 API 探索首次记录；O = Orion 开发中发现（161 个工程任务、18 个会话，主要来自 MIL 编译失败、求值错误和静默数值损坏）。前人约束均已在 M4 Max 上独立确认。

| # | 约束 | 症状 | 解法 | 来源 |
|---|---|---|---|---|
| 1 | ANE 编译器拒绝 MIL 的 `concat` 算子 | 编译失败 | 拆成多个程序 | O |
| 2 | 多输出缓冲区必须尺寸一致 | 求值时报 0x1d | 把输出填充到最大尺寸 | O |
| 3 | 多输出 surface 按字母序排列 | 静默错误数据 | 按排序后的名字命名输出 | O |
| 4 | 求值所需 IOSurface 最小约 49 KB | 求值时报 0x1d | 把序列维填充到 ≥16 | O |
| 5 | 每进程约 119 次编译上限 | 静默失败 / 崩溃 | `exec()` 重启进程 | P |
| 6 | SDPA 的因果掩码被静默忽略 | 注意力结果错误 | 手动做因果掩码 | P∗ |
| 7 | 权重在编译期固化 | 权重陈旧 | 更新后重编译 | P |
| 8 | BLOBFILE 偏移是 uint64 的 64 字节（而非 128） | 权重变成垃圾 | 在 MIL 引用里写正确偏移 | O |
| 9 | MIL 文本必须是 `NSData*` 而非 `NSString*` | 立即崩溃 | 编码为 UTF-8 数据 | O |
| 10 | `gelu` 不是合法 MIL 激活 | 编译失败 | 用 tanh 近似 | O |
| 11 | 权重字典必须是 `@{}` 而非 nil | 立即崩溃 | 传空字典 | O |
| 12 | matmul 的 transpose 标志需要命名常量 | MIL 被拒 | 发出 const 节点 | O |
| 13 | conv 不支持 bias= 参数 | MIL 被拒 | 拆成独立的 add 操作 | O |
| 14 | 输出变量必须引用（优化后）存活节点 | 程序无效 | DCE 之后更新引用 | O |
| 15 | `exec()` 重启开销约 50 ms | 延迟代价 | 每进程批处理多步 | P |
| 16 | 32K 通道的卷积被拒绝 | 编译失败 | CPU 回退或分块 | O |
| 17 | 1×1 conv 比 matmul 快 3× | 性能差距 | 优先用 conv 表述 | P |
| 18 | 多输入 surface 必须分配尺寸一致 | 求值时报 0x1d | 所有输入按最大尺寸分配 | O |
| 19 | 多输入 surface 按字母序排列 | 静默错误数据 | 按排序后的名字命名输入 | O |
| 20 | ANE 把扁平缓冲读作打包的 `[1,C,1,S]` | 静默错误数据 | 从缓冲区起始地址写入打包数据 | O |

（P∗ 表示由 maderix / ANEgpt 代码库确认。来源：§3 表 3。）

论文正文说"其中六条（#5、7、15、17 以及部分 #6）来自前人"，但表中标 P 的只有 #5、#6、#7、#15、#17 五条；无论按哪种口径，新发现均为 14 条。论文把 20 条分成四类：

**MIL IR 限制（#1、6、10、12、13、16）。** ANE 编译器只接受 MIL 的一个子集，若干在 CoreML MIL 规范里合法的操作会被静默拒绝或给出错误结果。最关键的是 `concat`（#1）直接导致编译失败，所有多张量操作必须分解为多个程序。`gelu`（#10）必须替换成 tanh 近似：

$$\mathrm{GELU}(x)\approx 0.5x\left(1+\tanh\left[\sqrt{2/\pi}\,(x+0.044715x^{3})\right]\right)$$

**内存与 I/O 约束（#2、3、4、8、9、11、18、19、20）。** 多输出程序要求所有输出缓冲区字节数相同（#2），且输出按 MIL 变量名字母序排列（#3）。对称地，多输入程序要求所有输入 IOSurface 分配尺寸相同（#18），输入也按 MIL 参数名字母序绑定（#19）。当输入 surface 被过度分配（填充到统一尺寸）时，ANE 会从字节 0 开始把扁平缓冲读作打包的 `[1,C,1,S]` 数据，忽略 surface 的名义维度（#20）。IOSurface 最小约 49 KB（#4）——这意味着形如 `[1, 768, 1, 1]`（fp16 下 3,072 字节）的单 token 张量必须填充到至少 `[1, 768, 1, 16]`（24,576 字节）。BLOBFILE 权重格式的偏移是从 chunk 头起 64 字节（#8），而非从文件起始——这个未文档化的细节一旦写错就会静默损坏权重。#18–20 是在实现 LoRA（§6）时发现的：不同 shape 的适配器矩阵要作为多个 IOSurface 输入传给同一个程序。

**编译限制（#5、7、14、15）。** 编译器维护内部状态，每进程约 119 次编译后后续编译静默失败（#5）。由于权重编译期固化（#7），训练每步都要重编译带权核。Orion v1.0 用 `exec()` 重启应对：每步结束后进程以更新过的检查点状态重新执行自身，重置编译计数器，代价约 50 ms（#15）。v2.0 用增量编译（§3.4）彻底消除这一约束——通过重载带新权重文件的现有程序对象绕过 `ANECCompile()`。#14 则是编译器自身的事：经过 DCE 后输出变量的引用必须更新到仍存活的节点，否则程序无效。

**性能特性（#16、17）。** ANE 的卷积引擎对 1×1 卷积的吞吐约为等价 matmul 的 3×（#17，maderix 首测，hollance 也指出过）。但通道数极大的卷积（例如词表投影的 32,000 通道）会被拒绝（#16，新发现），分类器层只能回退 CPU。

### 3.2 编译器流水线（§4.1）

图 IR 支持 27 个算子（表 4）并维护所有边的显式 shape：

| 类别 | 算子 |
|---|---|
| 数据 | input, const, identity |
| 线性 | conv1x1, matmul |
| 逐元素 | add, sub, mul, neg |
| 激活 | relu, tanh, sigmoid |
| 数学 | exp, pow, sqrt, rsqrt |
| 归约 | reduce_sum, reduce_mean, reduce_max |
| 形状 | reshape, transpose, split, pad, slice |
| 其他 | cast, softmax, concat_banned |

五个优化 pass 在**不动点循环**中运行（最多 20 轮）：

1. **死代码消除（DCE）**：从输出反向遍历标记可达节点，删除不可达节点；
2. **恒等消除**：删除无操作的 cast（同类型）、reshape（同 shape）和恒等 transpose；
3. **类型转换融合**：消除混合精度模式里产生的往返 cast（如 fp16 → fp32 → fp16）；
4. **SRAM 标注**：估算工作集相对 32 MB 片上 SRAM 预算的大小，超出时发出警告（性能下降约 30%）；
5. **ANE 约束校验**：检查被禁算子（concat）、最小张量尺寸、权重字典要求、输出变量存活性。

优化之后，MIL 代码生成器输出带 BLOBFILE 权重引用的文本格式 MIL 程序。编译器包含 13 个经验证的前端：GPT-2 推理 5 个（prefill 注意力、prefill FFN、decode 投影、decode FFN、最终 LayerNorm）和 Stories110M 训练 8 个（前向注意力、前向 FFN、FFN 反向、SDPA 反向两部分、QKV 反向、分类器前向、词表 softmax）。13 个前端都通过自动化 diff 工具验证与手写 MIL 结构等价。

### 3.3 运行时（§4.2、§4.3）

**程序缓存。** 编译后的程序以复合键缓存：（模型名、层索引、序列长度、权重版本）。命中则跳过每程序约 11 ms 的编译开销。

**IOSurface I/O。** 所有张量数据驻留在 IOSurface 内存中，CPU 地址空间与 ANE 零拷贝共享；运行时负责 CPU 原生 `[seq, d_model]` 与 ANE 原生 `[1, d_model, 1, seq]` 之间的转置。

**CPU / ANE 分工（表 5）。** 并非所有操作都能或应该在 ANE 上跑：

| 操作 | 设备 | 原因 |
|---|---|---|
| Transformer 前向 / 反向（dx） | ANE | 计算密集的卷积 |
| token 采样 | CPU | 串行、带分支逻辑 |
| Adam 优化器 | CPU | 权重在 ANE 上不可变 |
| $\nabla W$ 累加 | CPU | 通过 GCD 并行的 cblas_sgemm |
| NLL 损失及梯度 | CPU | gather 不在 MIL 中 |
| 分类器反向 | CPU | 32K 通道被拒绝 |
| 嵌入查表 | CPU | 表索引 |

### 3.4 增量编译（§5）

v1.0 的全量重编译路径每个训练步要为 60 个带权核创建新的 `_ANEInMemoryModelDescriptor`、调用 `ANECCompile()`、加载新的模型身份——约 70 ms/核，总计约 4,200 ms，占单步 83.9%；再叠加每进程 119 次编译上限，每步都得 `exec()` 重启。v2.0 的重载路径：

```text
算法 1  Delta compilation（weight reload）
输入: 编译后的程序 P，模型句柄 M，新权重字典 W'
1: M.unloadWithQoS(21)                        ▷ 从 ANE 卸载
2: for each W' 中的权重文件路径 p do
3:     把 W'[p] 写入 M.tmpDir/p               ▷ 更新 BLOBFILE
4: end for
5: M.loadWithQoS(21)                          ▷ 用新权重重载
```

这取代了完整的编译路径：不创建 `_ANEInMemoryModelDescriptor`，不解析 MIL，不调用 `ANECCompile()`。实现（`orion_program_reload_weights`，位于 `core/ane_runtime.m`）处理临时目录在新旧程序状态之间的所有权转移。一个关键的工程细节：新旧程序共享同一个 `hexStringIdentifier`（MIL 文本未变），因此共享磁盘上同一个临时目录；旧程序对该目录的所有权必须在释放前转移，否则 `orion_release_program` 析构函数会删掉共享目录，导致新程序下次重载失败。

### 3.5 LoRA adapter-as-input（§6）

对于线性层 $Y=XW_{\text{base}}$，LoRA 融合后的计算为：

$$Y=XW_{\text{base}}+\alpha\cdot(XA)B$$

$W_{\text{base}}\in\mathbb{R}^{d\times d}$ 作为 BLOBFILE 权重被烤进程序，而 $A\in\mathbb{R}^{d\times r}$、$B\in\mathbb{R}^{r\times d}$（秩 $r\ll d$）是 IOSurface 输入。编译器提供两个 LoRA 前端：`orion_frontend_lora_linear`（单个带 LoRA 融合的线性层）和 `orion_frontend_lora_attention`（Q、K、V、O 四个投影都带 LoRA 的完整注意力块，8 个适配器矩阵作为 IOSurface 输入）。实现过程中暴露了三条新约束（#18–20）：所有输入 IOSurface 必须分配到最大尺寸；输入按参数名字母序绑定到 MIL 参数而非函数签名顺序；适配器数据必须从缓冲区起始地址写入。

一旦基础程序用 LoRA 融合前端编译完成，切换到另一个适配器只需改变 IOSurface 输入数据——**零重编译、零程序缓存失效**。`OrionLoRAAdapter` 结构体持有所有适配器矩阵预分配的 IOSurface 张量，通过 `orion_lora_load()` 从 BLOBFILE 格式文件加载。

### 3.6 数值稳定性：三个致 NaN 的 bug（§7）

上游 ANEgpt 在续训后的第一步就 100% NaN 发散。Orion 定位并修复了三个相互作用的 bug：

- **Bug 1：续训时程序陈旧。** 程序在检查点权重加载之前就已编译，前向用的是陈旧权重，反向却期望与新权重一致的梯度，一步之内发散。修复：**延迟编译**——程序在检查点加载之后才编译，每个进程用正确的权重恰好编译一次。
- **Bug 2：fp16 溢出级联。** ANE 原生 fp16（动态范围 ±65,504），大的中间激活溢出成 ±∞，经 softmax 和交叉熵传播后产生 NaN。修复：在 softmax 和 layer norm 之前把激活钳位到 $[-65504, +65504]$：

$$\hat{x}_{i}=\mathrm{clamp}(x_{i},-65504,+65504)$$

- **Bug 3：BLOBFILE 权重损坏。** 检查点张量布局与 MIL 权重字典格式不匹配时，BLOBFILE 写入器产生损坏数据——权重加载不报错但内容是垃圾。修复：**梯度消毒**（写 BLOBFILE 前把 NaN → 0、±∞ → ±65504），外加加载后检查 NaN/Inf 的校验 pass。

### 3.7 推理与训练流水线（§4.4、§4.5）

**GPT-2 124M 推理**采用分桶 prefill + 自回归 decode：prompt 在 CPU 上分词、嵌入后，经 12 层 Transformer 的 prefill 程序（序列长度桶 32、64、128、256、512、1024）在 ANE 上处理并填充 KV cache；后续每个 token 走完整模型，序列维最小为 16（满足约束 #4）；logits 回 CPU 做 temperature / top-p 采样。首次调用含 ANE 编译（24 个程序约 1,015 ms），之后用缓存程序。

**Stories110M 训练**（TinyStories）在启动时一次性编译 72 个 ANE 程序（60 个带权 + 12 个静态 SDPA 反向核，每层 6 个），这是整个训练过程中唯一的编译。每步：ANE 执行前向（fwdAttn：RMSNorm → QKV → SDPA → $W_o$；fwdFFN：RMSNorm → SwiGLU）→ CPU 算 NLL 损失与梯度 → ANE 执行反向 dx（ffnBwd、sdpaBwd1、sdpaBwd2、qkvBwd）→ CPU 用 cblas_sgemm + GCD 算 $\nabla W$ → CPU 做 Adam 更新 → 增量重载 60 个带权程序（约 494 ms）。无重编译、无进程重启。

## 4. 实验与结果

所有实验在 Mac Studio（M4 Max：16 ANE 核、40 GPU 核、16 CPU 核、64 GB 统一内存，macOS 15）上进行。

### 4.1 GPT-2 124M 推理（§8.1，表 9）

| 配置 | 吞吐 | 延迟 (p50) |
|---|---|---|
| CPU decode（cblas_sgemm） | 283 tok/s | 3.48 ms/tok |
| ANE 完整前向（decode） | 170 tok/s | 5.76 ms/tok |
| ANE prefill（首次调用，含编译） | 12 tok/s | – |
| ANE prefill（缓存后） | 165 tok/s | – |

ANE 路径与 CPU fp32 基线的 top-1 argmax 100% 一致（12 层最大 logit 误差 0.073）。对提示"The meaning of life is,"，两个后端贪婪生成的 64 个 token 完全相同。**值得注意的反转：CPU decode 比 ANE decode 快**——每次 ANE 派发约 2.3 ms 的 IOSurface 往返开销在长序列 prefill 中被摊薄，但在单 token decode 中占主导。

### 4.2 Stories110M 训练：v1.0 vs v2.0（§5.3 表 6、§8.2 表 10）

| 指标 | v1.0（全量重编译 + `exec()` 重启） | v2.0（增量重载） | 加速 |
|---|---|---|---|
| 计算时间 | 908 ms/步 | 849 ms/步 | ~1× |
| 重编译 / 重载时间 | 4,200 ms/步 | 494 ms/步 | 8.5× |
| 单步总时间 | 5,108 ms/步 | 1,345 ms/步 | 3.8× |
| 重编译占比 | 83.9% | 36.8% | −47.1 pp |
| 吞吐 | 0.612 TFLOPS | 0.656 TFLOPS | – |
| 1000 步耗时 | ~85 min | 22.4 min | 3.8× |
| NaN 次数 | 0 / 1000 | 0 / 1000 | – |
| 进程模型 | 每步一个进程 | 单进程 | – |

（学习率 $3\times10^{-4}$ 固定，grad_accum=4。）8.5× 的重编译加速来自避开了三件昂贵的事：创建新的 `_ANEInMemoryModelDescriptor`（约 3 ms/核的 MIL 解析）、调用 `ANECCompile()`（约 30–80 ms/核）、加载新模型身份（约 30 ms/核）；增量重载用一次卸载–写入–重载循环（约 8 ms/核，论文图 2 给出约 9 ms/核）替代。剩余的 494 ms 主要由 BLOBFILE 写盘的磁盘 I/O 构成（约 8 ms × 60 核）。

### 4.3 稳定性压力测试（§7.5，表 7、8）

5 条独立的续训链，每链 5 步、每步在新的进程里执行（`exec()` 重启），以完整走一遍"检查点–加载–编译–训练–保存"循环（学习率 $10^{-5}$）：

| 指标 | 数值 |
|---|---|
| 测试的续训链 | 5 |
| 每链步数 | 5（每步新进程） |
| 总训练步 | 25 |
| NaN / Inf 出现 | 0 / 25 |
| 损失单调下降 | 5 / 5 链 |
| 第 1 步损失（均值 ± 标准差） | 13.975 ± 0.003 |
| 第 5 步损失 | 13.913 ± 0.007 |
| 步时间 | 913 ± 30 ms |
| 吞吐 | 0.612 TFLOPS |
| `exec()` 重启成功率 | 25 / 25 |

作者明确说明：这**不构成收敛到有用语言模型的证据**——110M 模型需要数千步——但它确立了 Orion 训练循环在机械上是稳定的：编译–前向–反向–更新–检查点–重启的循环在任意续训边界上都能产生正确、可复现的数值结果。

### 4.4 核级与算子级基准（§8.3、§8.4）

| 操作 | CPU | ANE | 加速 |
|---|---|---|---|
| 分类器前向（embed × x） | 10.77 ms | 1.06 ms | 10.2× |
| Softmax（vocab=32,000） | 81.11 ms | 2.40 ms | 33.8× |
| RMSNorm 反向 | 0.18 ms | 0.21 ms | ~1× |

### 4.5 框架定位（§8.5，表 12）

| 框架 | 硬件 | 训练 | 直接 ANE | 编译器 | 权重更新 |
|---|---|---|---|---|---|
| MLX | GPU | 是 | 否 | 是 | 内存中 |
| llama.cpp | CPU + GPU | 否 | 否 | 否 | 不适用 |
| MLC-LLM | GPU | 否 | 否 | 是 | 不适用 |
| CoreML | CPU / GPU / ANE | 否 | 否 | 是 | 重编译 |
| Orion | ANE | 是 | 是 | 是 | 增量重载 |

### 4.6 实验设置的局限

- **只在 M4 Max 上验证**；其他 Apple Silicon 的 ANE 配置可能不同。
- **ANE 的绝对吞吐并不占优。** CPU decode 283 tok/s 高于 ANE 170 tok/s；论文 §9 也承认在 M4 Max 上 GPU（MLX / Metal）的 LLM 推理绝对吞吐高于 ANE。ANE 的优势在于零空闲功耗、独占硅片（GPU / CPU 完全释放）、以及特定算子（大词表 softmax 33.8×）。
- **训练吞吐 0.6–0.66 TFLOPS**，相对约 19 TFLOPS 的实测峰值利用率很低（论文未强调这一点）。
- 增量重载仍占单步 36.8%。
- 训练只验证稳定性，未评估下游任务；未支持量化（INT8 / INT4）；无学习率调度（warmup / decay）。
- LoRA 的推理集成只做到编译器前端和适配器加载器，尚未接入完整的 Stories110M 推理流水线。
- 依赖私有 API，随时可能变更。

## 5. 对端侧编译器 / Depth-First 融合的启示

这一节按任务要求重点讨论"权重固化"约束的一般性影响，以及与昇腾 OM 模型的相似之处。

**（1）"权重编译期固化"是静态图编译器的普遍选择，不是 ANE 独有。** 昇腾的 ATC 把原始框架模型转成 OM 离线模型时，权重同样被序列化进 `.om` 文件；运行时加载 OM 后，权重在 device 内存中是只读的。这与 ANE 把权重嵌进 BLOBFILE 同构：两者都换来了"编译期可以针对具体权重做常量折叠、布局预排、精度标定"的好处，也都付出了"权重一变就得重新走编译器"的代价。Orion 的启发在于：**这个代价的大小取决于编译产物有没有把"程序身份"和"权重数据"分开。** ANE 的 `hexStringIdentifier` 只看 MIL 文本和权重字典 key，所以 Orion 能做到"不重编译、只换数据"。对 OM 而言，值得检查的是：加载一个 OM 的开销中，有多少是解析图结构、有多少是搬运权重；如果运行时提供"图结构不变、只替换权重段"的加载路径（例如按权重名更新 device 上的权重内存），就能实现与 Orion 对等的增量更新。据公开资料，CANN 为多模型共享权重提供了权重地址设置类的接口，但具体到"同一 OM 原地换权重"的能力与限制，应以官方文档和实测为准——这是我认为最值得在昇腾 / 麒麟上复现的实验。

**（2）固化约束反向决定了"什么计算能进编译图"。** Orion 的表 5 把 Adam 更新和 $\nabla W$ 累加放在 CPU，理由写得很直白："权重在 ANE 上不可变"。昇腾上的训练走的是另一条路径（图模式下梯度计算和权重更新由框架直接在 device 内存完成，不经过 OM 推理加载），所以这个矛盾在训练侧不突出；但在**推理侧**它会以另外的形式出现：LoRA、多租户权重切换、在线学习的适配器更新，这些场景在 OM 流水线里都要求"重转 OM 或重加载 OM"。Orion 的答案是第（3）条。

**（3）adapter-as-input 是 LoRA 在固化权重编译器上的通用解法。** 把 $A$、$B$ 矩阵作为运行时输入张量、base 权重固化，一个 OM 可以服务任意适配器，代价是多两次小矩阵乘和一次逐元素加。这与昇腾社区里"LoRA 融合进权重再转 OM"（每个适配器一个 OM）的做法相比，省掉了适配器数量 × 转换时间的编译开销，更适合端侧多任务切换。实现时要注意 Orion 踩过的三条坑（#18–20）：多输入张量若有尺寸一致性或绑定顺序的硬件约束，编译器需要在 MIL / OM 生成阶段就把输入按名字排序并统一分配尺寸。

**（4）编译次数上限与编译开销是端侧部署的真实约束，需要"程序缓存 + 增量编译"两层防御。** ANE 每进程约 119 次编译上限、每程序约 11 ms 编译开销，Orion 的应对是复合键缓存（模型名、层索引、序列长度、权重版本）和增量重载。昇腾侧对应的开销是 OM 加载与 `aclmdl` 初始化；在需要多 seq-len 桶、多层的场景下（如本系列第 15 篇的多静态图调度），同样应当按复合键缓存已加载的模型句柄，避免重复加载。

**（5）"约束目录 + 校验 pass"是闭源 NPU 编译器的标准工程形态。** Orion 的 20 条约束里，超过一半的症状是**静默错误数据**而非报错（#3、#6、#8、#19、#20）——合法 IR、编译通过、结果错误。昇腾有公开的算子支持列表和精度比对工具，但"合法图被静默回退到 CPU"或"特定 shape 下精度异常"的情况同样存在。Orion 把约束检查做成了编译器的第 5 个 pass（禁用算子、最小张量尺寸、权重字典、输出存活性），并在 SRAM 标注 pass 里对 32 MB 预算超限发出警告。昇腾 / 麒麟编译器可以把"已知会导致静默回退或精度问题的 pattern"同样做成一个校验 pass，把散落在文档和经验里的约束代码化。

**（6）fp16 溢出与梯度消毒在昇腾训练里同样是必修课。** Orion 的 ±65504 钳位和 NaN→0 消毒是最朴素的做法；昇腾混合精度训练里通常用动态 loss scale 解决溢出，但在端侧 fp16 原生设备上（如 ANE、部分麒麟 NPU），对 softmax / layernorm 前的激活做钳位仍是常见的兜底。

**（7）零拷贝共享内存是端侧异构的基本功。** IOSurface 让 CPU 与 ANE 共享同一块物理内存，代价是每次派发约 2.3 ms 的往返（在单 token decode 中反而使 ANE 慢于 CPU）。昇腾 / 麒麟的 Host–Device 内存关系不同（部分平台支持共享内存，部分需要显式拷贝），但结论相通：**派发开销决定了"小算子该不该上 NPU"**，这也是 Depth-First 融合在端侧的动机之一——把多个小算子融成一个深度图，把派发次数压下去（maderix 测得 16–64 算子的深图利用率 94%，单算子只有约 30%，正是同一道理）。

## 6. 局限与开放问题

1. **性能不占优。** ANE decode 170 tok/s 低于 CPU 283 tok/s；训练吞吐 0.6 TFLOPS 级别；论文自己承认 GPU 在 M4 Max 上 LLM 吞吐更高。ANE 的价值定位是"零空闲功耗 + 不抢 GPU/CPU"，而非峰值性能。
2. **增量重载的 494 ms 仍占 36.8%。** 作者指出剩余部分是磁盘 I/O，若 ANE 的 IOSurface 模型格式允许内存内打补丁，可以进一步压缩——这是一个开放问题。
3. **v2.0 的损失曲线比 v1.0 收敛得更浅**（论文图 7：v1.0 1000 步 12.3 → 6.2，v2.0 12.3 → 9.6；§7.4 另一处写作 12.3 → 8.9，两处数字不一致）。作者的解释是单进程数据加载器与逐步重启看到的样本顺序不同，训练循环本身同样稳定；但这意味着 3.8× 的加速是"相同步数的机械加速"，不是"更快收敛"。
4. **私有 API 的脆弱性。** `AppleNeuralEngine.framework` 随时可能变化；Orion 的全部建立在逆向之上。
5. **功能缺口。** 无量化、无学习率调度、LoRA 未接入完整推理流水线、只在 M4 Max 验证。
6. **约束目录的来源不均。** 14 条新约束主要来自 GPT-2 / Stories110M 两类模型和 LoRA 实现，对其他结构（如 GQA、MoE）是否充分未知。
7. **论文正文与表格对"前人约束"数量的口径不一致**（正文称六条、表格标 P 的五条），不影响"14 条新发现"的结论。

## 7. 面试与工作中怎么讲这篇

**Q：ANE 把权重烤进程序，Orion 怎么做到不重编译就更新权重？**

A：利用了 `_ANEModel` 的 `unloadWithQoS:` / `loadWithQoS:` 接口。程序卸载后，它背后的 BLOBFILE 权重文件可以在磁盘上改写；重新加载时 ANE 直接读新文件，不经过 `ANECCompile()`。能这么做的前提是程序的身份哈希（`hexStringIdentifier`，三个 SHA-256 的复合）只由 MIL 文本和权重字典的 key 决定，权重数值不参与——所以"身份不变、数据变"是合法操作。一个坑是新旧程序共享同一个临时目录，所有权必须转移，否则析构函数会删掉目录。

**Q：既然 CPU decode 更快，为什么还要用 ANE？**

A：论文给出三个理由：零空闲功耗（ANE 不用时硬电源门控，适合常驻推理）；独占硅片（GPU 和 CPU 完全留给其他工作）；特定算子优势（32K 词表 softmax 比 CPU 快 33.8×，分类器前向快 10.2×）。decode 慢是因为每次派发约 2.3 ms 的 IOSurface 往返，在单 token 场景无法摊薄；prefill 缓存后 165 tok/s，与 decode 持平。这提醒我们端侧 NPU 的收益取决于"每次派发能摊多少计算"，与 Depth-First 融合的动机一致。

**Q：20 条约束里哪些最容易踩？**

A：静默出错的那几条：多输入 / 多输出 surface 按字母序绑定（#3、#19），写错顺序不报错但数据错位；SDPA 因果掩码被忽略（#6），注意力结果错但不崩；BLOBFILE 偏移 64 字节（#8），权重变垃圾；过度分配的 surface 被当作打包数据从字节 0 读（#20）。此外 49 KB 最小 IOSurface（#4）迫使单 token decode 的序列维至少填到 16，`concat` 被禁（#1）迫使多张量操作拆程序。

**Q：这篇论文对昇腾 / 麒麟编译器最大的借鉴是什么？**

A：两点。一是把"权重固化"当作可设计的产物结构而非硬件宿命：检查 OM 加载流程能否做到"图结构不变、只换权重段"，并据此设计 LoRA 的 adapter-as-input 路径，避免每个适配器一个 OM。二是把未文档化约束做成编译器的校验 pass：Orion 把 20 条约束代码化为第 5 个 pass，昇腾 / 麒麟也可以把"静默回退 CPU""特定 shape 精度异常"等经验规则代码化，而不是靠文档和口口相传。

**Q：3.8× 的训练加速是怎么算出来的？是模型收敛更快吗？**

A：不是。计算时间几乎没变（908 → 849 ms），加速完全来自把每步 4,200 ms 的全量重编译换成 494 ms 的增量重载，单步从 5,108 ms 降到 1,345 ms，1000 步从约 85 分钟降到 22.4 分钟。v2.0 的损失曲线反而比 v1.0 收敛浅（作者归因于样本顺序不同），所以这是"相同步数下的机械加速"。

## 8. 参考资料

- 原文：[arXiv:2603.06728](https://arxiv.org/abs/2603.06728)（CC BY 4.0）
- 开源仓库：[github.com/mechramc/Orion](https://github.com/mechramc/Orion)（MIT 许可）
- 直接 ANE 编程基础：maderix / ANEC（[github.com/maderix/ANEC](https://github.com/maderix/ANEC)）；Inside the M4 Apple Neural Engine 系列博客（maderix Substack）；ANEgpt（[github.com/anegpt/anegpt](https://github.com/anegpt/anegpt)）；hollance/neural-engine（[github.com/hollance/neural-engine](https://github.com/hollance/neural-engine)）
- Apple 工具链：[Core ML 文档](https://developer.apple.com/documentation/coreml)；MLX（[github.com/ml-explore/mlx](https://github.com/ml-explore/mlx)）
- 其他框架：llama.cpp（[github.com/ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp)）；MLC-LLM（Chen et al., 2023）；TVM（Chen et al., OSDI 2018）
- 算法与数据：LoRA（Hu et al., ICLR 2022）；FlashAttention（Dao et al., NeurIPS 2022）；TinyStories（Eldan & Li, 2023）
- NPU 特性研究：Xu et al., MobiSys 2023（移动 NPU 推理特性）；NPU-bench（Park et al., IISWC 2024）；端侧 LLM 训练综述（Shao et al., 2024）

<!-- 事实核对记录
1. 20 条约束表：§3 表 3 逐条翻译，来源列 P / O / P∗ 按原文；"六条来自前人（#5、7、15、17 及部分 #6）"：§3 正文；161 个任务、18 个会话：§3；
2. 表 1 硬件参数（H16、16 核、38 TOPS、~19 TFLOPS、32 MB、127、~0.095 ms、零空闲功耗、超 SRAM 掉 30%）：§2.1 表 1 及脚注；
3. 表 2 私有类：§2.2；maderix 六项发现（含 16–64 算子 94% vs 单算子约 30%）：§2.3；
4. 27 算子表、5 个 pass、不动点最多 20 轮、13 个前端清单：§4.1 表 4 及正文；程序缓存复合键与 ~11 ms：§4.2；表 5 分工：§4.3；
5. 推理流水线（桶 32…1024、序列维最小 16、24 程序 ~1015 ms）：§4.4；训练流水线（72 程序 = 60 + 12）：§4.5；
6. 增量编译：70 vs 9 ms/核（图 2）、~8 ms/核（§5.3 正文）、三项开销 3 / 30–80 / 30 ms：§5；算法 1：§5.2；表 6 数字：§5.3；
7. LoRA 公式 (1)、两个前端、#18–20：§6；
8. 三个 bug 与 clamp 公式 (2)：§7.1–7.3；表 7、8：§7.5；
9. 表 9、10、11、12：§8.1、§8.2、§8.4、§8.5；2.3 ms IOSurface 往返、0.073 最大 logit 误差、64 token 一致：§8.1；
10. 不确定项：（a）正文"六条前人约束"与表格 5 条 P 标记口径不一致；（b）v2.0 1000 步终值 §7.4 写 8.9、图 7 说明写 9.6；（c）单 token 派发开销表 1 为 ~0.095 ms、图 10 说明为 ~0.03 ms；（d）#8 表格描述"uint64(64) 而非 128"与正文"从 chunk 头起 64 字节"措辞略有差异；（e）作者机构未标注；（f）§5 中关于昇腾 OM 与 CANN 权重接口的描述为作者背景知识，未经论文或官方文档在本轮核验。
-->
