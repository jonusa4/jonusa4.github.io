---
title: AI Infra 论文精读（17）：Orion——绕过 CoreML 直接编程 Apple Neural Engine
date: 2026-12-23 17:00:00
categories: [论文精读, LLM on NPU]
tags: [论文精读, ai-infra-papers, AI-Infra, LLM, NPU, 端侧, ANE, 推理, 性能优化, Compiler]
math: true
mermaid: true
---

> 论文：Orion: Characterizing and Programming Apple's Neural Engine for LLM Training and Inference（Ramchand Kumaresan；arXiv HTML 作者栏未标注机构，仅给出代码仓库链接；arXiv 2026-03）· [arXiv:2603.06728](https://arxiv.org/abs/2603.06728) · [代码（MIT）](https://github.com/mechramc/Orion) · 本文约 12500 字，阅读约 50 分钟。覆盖范围：arXiv 全文 v1（正文 §1–§11、表 1–12、图 1–10；该版本无附录）；另外核对了代码仓库目录树，以及 `core/ane_runtime.m`、`compiler/pipeline.c`、`core/lora_adapter.m` 中的关键函数（只做了定向检索，未通读源码）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | Orion: Characterizing and Programming Apple's Neural Engine for LLM Training and Inference |
| 作者与机构 | Ramchand Kumaresan；HTML 版未标注机构【原文，作者栏】 |
| 发表时间、会议或期刊 | arXiv:2603.06728v1 [cs.LG]，2026-03-06；CC BY 4.0；未标注会议或期刊 |
| 原文与官方代码链接 | [arXiv:2603.06728](https://arxiv.org/abs/2603.06728)；[github.com/mechramc/Orion](https://github.com/mechramc/Orion)（Objective-C 运行时，MIT 许可） |
| 研究领域 | NPU 逆向工程与特征刻画、端侧 LLM 推理与训练、面向私有 NPU 的编译器 |
| 研究对象及硬件平台 | Apple Neural Engine（ANE，M4 Max 的 H16 代，16 核）；GPT-2 124M 推理与 Stories110M 在 TinyStories 上的训练 |
| 阅读难度与前置知识 | 中等偏高。需要：编译器 IR 与 pass 的概念、fp16 数值范围、IOSurface 共享内存、LoRA 的基本公式；不要求事先了解 ANE |
| 复现条件 | 中。需要 Apple Silicon（论文仅在 M4 Max 验证）、macOS 15；代码与模型转换脚本公开；但依赖 Apple 私有 API，随时可能失效 |

**一句话总结**：Orion 绕过 CoreML，直接用 Apple 私有的 `_ANECompiler`/`_ANEClient` 把自研编译器生成的 MIL 程序跑在 ANE 上，并用"卸载 → 改写权重文件 → 重载"的增量编译绕开了"权重在编译期固化"这一阻碍训练的根本约束。

**原来有什么问题？** CoreML 是 ANE 唯一的公开入口，但它是黑盒调度器，开发者无法强制 ANE 执行、无法查看 ANE 程序、无法做梯度计算，端侧训练无从谈起【原文，§1】。**作者发现了什么？** 在把 LLM 跑上 ANE 的过程中，作者整理出 20 条约束（其中自称 14 条为新发现），涵盖 MIL IR 限制、内存与 I/O 约束、编译限制和性能特征【原文，§3、表 3】。**提出了什么？** 一个 27 种操作的图 IR 经优化 pass 降到 ANE 原生 MIL 的编译器、一个管理 IOSurface 零拷贝 I/O 与程序缓存的运行时、增量编译（delta compilation）以及 LoRA 适配器即输入（adapter-as-input）【原文，§4–§6】。**效果如何？** 训练每步的重编译开销从 4,200 ms 降到 494 ms（8.5×），整步从 5,108 ms 降到 1,345 ms（3.8×），1,000 步从约 85 分钟降到 22.4 分钟且无 NaN；GPT-2 124M 在 ANE 上解码 170 tok/s【原文，表 6、表 9】。**有哪些限制？** ANE 解码反而慢于 CPU（283 tok/s）；依赖私有 API；只在 M4 Max 验证；LoRA 尚未接入完整的推理流水线；不支持量化与学习率调度【原文，§8.1、§9】。

**全文阅读地图**：§2 背景给出 ANE 的"编译后派发"模型和私有 API 表 → §3 用一张 20 条约束的表刻画 ANE → §4 系统设计（编译器、运行时、CPU/ANE 分工、推理与训练流水线）→ §5 增量编译（核心贡献）→ §6 LoRA 适配器即输入 → §7 三个导致 NaN 的 bug → §8 评测 → §9 讨论。读这篇论文的关键是把"权重固化"当作一条贯穿全文的主线：它既是训练的瓶颈（§5），也是 LoRA 设计的动机（§6），还是与"权重即输入"方案对比的基准（§12）。

## 3. 背景知识与技术演进

### 3.1 技术演进脉络

**第一代：通过 CoreML 间接使用 ANE。** Apple 自 A11（2017）起在每颗芯片里放一颗 ANE，M4 代标称 38 TOPS（INT8）；CoreML 可以把算子调度到 ANE，但是否调度、如何调度由它运行时决定【原文，§1】。开发者当时接受这个黑盒，是因为没有别的入口。其流程是"转 CoreML 模型 → CoreML 运行时决定设备 → 执行"，不可控也不可训练。

**第二代：社区逆向与特征刻画。** Hollemans 通过 CoreML 层面的实验总结出 ANE 偏好 1×1 卷积与 [B, C, 1, S] 布局；maderix 项目逆向出私有 API 的调用顺序（编译 → 加载 → 评估），从 C 直接派发 ANE，并给出第一批硬件测量：INT8 在计算前被反量化为 fp16，实际峰值约 19 TFLOPS；32 MB SRAM 超出后性能下降约 30%；派发开销约 0.095 ms；1×1 卷积比等价 matmul 快 3 倍；16–64 个算子的深图达到 94% 利用率而单算子只有约 30%；每个进程约 119 次编译的上限【原文，§1、§2.3】。这些工作解决了"能不能直接用"的问题，但没有完整的 LLM 系统。

**第三代：在 ANE 上做 Transformer 训练。** ANEgpt 把 maderix 的 API 扩展到 110M 参数模型的前向与反向，但恢复训练后第一步就 NaN 发散，用 Python 做编排、用字符串拼接生成 MIL，没有编译器【原文，§2.3】。

**本文的位置。** Orion 把三者拼成一个完整的原生系统：用 maderix 的 API 调用顺序与硬件特征、ANEgpt 的训练 kernel 结构、Hollemans 的布局经验，再加上自己的编译器、增量编译和三个 NaN 修复【原文，§2.3】。它声称是首个把"直接 ANE 执行 + 编译器流水线 + 可恢复的稳定多步训练"合在一个运行时里的开源系统。

**关于"38 TOPS"的一个澄清**【原文，表 1 脚注】：Apple 标称 M4 代 ANE 为 38 TOPS（INT8），但 maderix 的测量表明 ANE 会先把 INT8 反量化成 fp16 再计算，实测 fp16 峰值约 19 TFLOPS；也就是说 INT8 在 ANE 上只节省访存带宽，不节省计算周期。对关心量化的读者，这是一个重要提醒：**标称的 INT8 算力不一定对应可用的计算吞吐**，必须以实测为准。

### 3.2 关键前置概念

**ANE 的"编译后派发"模型。** 定义：程序用 Apple 的 Model Intermediate Language（MIL）表达，由 `_ANECompiler` 编译成 E5 微码，再经 `_ANEClient` 评估；所有张量 I/O 走 IOSurface 共享内存，布局固定为 [1, C, 1, S] 的 fp16【原文，§2.1】。直观理解：ANE 像一台只认"预制菜"的机器——菜谱（MIL）和食材（权重）必须先一起做成预制包（编译后的程序），上桌（评估）时只能加热，不能换料。最小例子：一个 [1, 768, 1, 16] 的张量占 $768\times16\times2=24{,}576$ 字节。

**权重编译期固化。** 定义：权重张量被嵌进编译后的程序，编译后不可修改【原文，§2.1】。它是本文所有困难的源头：训练每一步都要更新权重，于是朴素做法是每步重编译。增量编译的发现是：程序对象有 `unloadWithQoS:`/`loadWithQoS:` 两个方法，卸载后磁盘上的权重文件（BLOBFILE）可以改写，重载时不经过 `ANECCompile()`【原文，§5.1】。

**IOSurface。** 定义：macOS/iOS 的跨进程共享内存对象，CPU 与 ANE 都能映射同一块物理内存，实现零拷贝【原文，§4.2】。与本文的关系：它既是 I/O 通道，也是一组约束的来源——最小尺寸、多输入/输出必须等大且按字母序绑定。

**hexStringIdentifier。** 定义：ANE 为程序分配的身份标识，由三个 SHA-256 哈希组合而成；当 MIL 文本与权重字典的键不变时，重载前后标识相同【原文，§5.1】。它是增量编译能"复用同一个程序对象"的关键。

**LoRA。** 定义：冻结基座 $W_{\mathrm{base}}$，用低秩矩阵 $A\in\mathbb{R}^{d\times r}$、$B\in\mathbb{R}^{r\times d}$ 做增量，$Y=XW_{\mathrm{base}}+\alpha(XA)B$【原文，式 1】。与本文的关系：既然权重会固化，那就把会变的部分（适配器）变成输入。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| CoreML | 公开框架，运行时自选 CPU/GPU/ANE | 稳定、官方支持 | 不能强制 ANE、不能看程序、不能训练 | 绕过 CoreML，直接调私有 API |
| MLX / llama.cpp / MLC-LLM | 用 GPU 或 CPU 跑 LLM | 吞吐更高（MLX 在 M4 Max 上高于 ANE） | 完全不用 ANE | 把 ANE 作为独立硅片利用起来 |
| maderix | 逆向私有 API，硬件级基准 | 首次直接访问 ANE | 没有 LLM 运行时与编译器 | 在其上构建编译器、运行时与训练 |
| ANEgpt | 在 ANE 上做 110M 模型前后向 | 首次 ANE 训练 kernel | 恢复训练即 NaN；Python 编排；无编译器 | 修三个 NaN bug；Objective-C 运行时；图 IR 编译器 |
| Orion v1.0 | 每步全量重编译 + `exec()` 重启 | 能跑 | 重编译占每步 83.9% | v2.0 增量编译 |

## 4. 问题定义与瓶颈分析

### 4.1 形式化问题

**输入**：Transformer 模型的计算图与权重；对推理是 token 序列，对训练是 TinyStories 的样本。**输出**：推理的下一 token 分布；训练的更新后权重。**目标**：在 ANE 上稳定、可复现地完成 LLM 推理与多步训练，并尽量提高 ANE 的有效利用率。**硬约束**：表 3 的 20 条 ANE 约束（见 §8.2）；每进程约 119 次编译；fp16 动态范围 $\pm65{,}504$。**评价指标**：解码/预填充吞吐、每步训练时间、NaN 次数、与 CPU 基线的 argmax 一致率【原文，§8】。

### 4.2 根因与表象

**表象一**：ANEgpt 恢复训练后第二步即 NaN。**根因**：三个相互作用的 bug——程序在加载检查点权重之前编译（前后向权重不一致）、fp16 溢出级联、BLOBFILE 写入损坏【原文，§7】。

**表象二**：v1.0 训练每步 5.1 s，其中 4.2 s 在重编译。**根因**：权重固化（约束 #7）加上每进程编译上限（约束 #5），使每步必须重编译 60 个带权 kernel 并重启进程【原文，§5】。

**表象三**：ANE 解码 170 tok/s 低于 CPU 的 283 tok/s。**根因**：单 token 解码时每个程序的派发与 IOSurface 往返开销无法被摊薄【原文，§8.1、图 6】。

### 4.3 最小定量例子：为什么权重固化对训练是致命的

【推导，数值来自原文 §5】一个 110M 模型有 60 个带权 kernel。若每个 kernel 的编译需要约 70 ms，而真正的计算只有约 0.9 s，那么每步：

$$T_{\mathrm{step}}^{\mathrm{v1}}=908+60\times70=908+4{,}200=5{,}108\ \mathrm{ms},$$

编译占 $4{,}200/5{,}108=82.2\%$（原文报 83.9%，见 §10 的口径讨论）。更进一步，每进程约 119 次编译的上限意味着每步 60 次编译只能撑一步（两步需 120 次），所以 v1.0 每步都要 `exec()` 重启【推导】。训练 1,000 步需要 1,000 次重启。这不是"慢一点"的问题，而是训练范式与硬件模型根本冲突。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：ANE 的所有困难都可以追溯到"编译后派发 + 权重固化"这一个模型。Orion 的两招——增量编译与适配器即输入——分别对应"权重必须变"和"权重可以不变、变的是输入"两种情形。</div>

## 5. 核心洞察与创新点

### 5.1 创新一：ANE 约束目录

**观察到什么？** 在 18 个会话、161 项工程任务中，反复遇到 MIL 编译失败、评估报错和静默数值损坏【原文，§3】。**为什么可利用？** 这些失败大多是确定性的，只要在编译器里显式检查，就能把运行期崩溃变成编译期报错。**改变了哪一步？** 把"写 MIL → 试跑 → 看报错"变成"图 IR → 约束校验 pass → MIL"。**收益**：13 个前端全部通过自动 diff 工具验证与手写 MIL 结构等价【原文，§4.1】。**代价**：约束来自逆向，未来系统版本可能改变。**去掉会怎样？** 退回 ANEgpt 的字符串拼接方式，错误只能在运行期暴露。

### 5.2 创新二：增量编译

**观察到什么？** `_ANEModel` 对象有 `unloadWithQoS:` 与 `loadWithQoS:`；卸载后可以改磁盘上的 BLOBFILE；MIL 文本与权重字典的键不变时，`hexStringIdentifier` 不变【原文，§5.1】。**为什么可利用？** 编译器输出的微码与 MIL 都没变，只有权重字节需要刷新，所以根本不需要再调用编译器。**改变了哪一步？** 把"新建描述符 → 编译 → 加载新身份"三步换成"卸载 → 写文件 → 重载"。**收益**：每 kernel 约 70 ms → 约 8–9 ms；彻底消除 119 次编译上限；单进程运行【原文，§5.3、表 6】。**代价**：仍有约 494 ms 的磁盘 I/O；必须正确移交临时目录的所有权，否则旧程序析构时会删掉共享目录【原文，§5.3】。**去掉会怎样？** 回到 v1.0 的每步重启。

### 5.3 创新三：LoRA 适配器即输入

**观察到什么？** 权重固化使得换一个适配器就要重编译。**改变了哪一步？** 把 $A$、$B$ 从"编译期常量"改为"运行时 IOSurface 输入"，基座 $W_{\mathrm{base}}$ 仍然固化【原文，§6.1】。**收益**：换适配器只需换输入数据，零重编译、零缓存失效【原文，§6.3】。**代价**：暴露出三条新约束（#18–20：多输入等大、按字母序绑定、从字节 0 紧凑读取）；论文承认 LoRA 目前只接入了编译器前端与加载器，尚未接入完整的推理流水线【原文，§9】。

### 5.4 创新四：三个 NaN bug 的修复

（i）延迟编译：先加载检查点再编译；（ii）激活钳位：softmax 与 LayerNorm 前钳位到 $[-65504,+65504]$；（iii）梯度 sanitization：写 BLOBFILE 前 NaN → 0、$\pm\infty\to\pm65504$，并在加载后做一次 NaN/Inf 校验【原文，§7.1–§7.3】。这些是工程正确性贡献，不是新算法，但没有它们训练根本跑不起来。

**哪些是真正的新思想？**【推演】增量编译是本文最有价值的发现：它揭示了一条一般性原理——**程序身份与数据分离**。只要运行时用"代码 + 键"而不是"代码 + 数据字节"来识别程序，权重就可以绕过编译器更新。LoRA 即输入是已有思路（把常量变输入）在 ANE 约束下的具体实现；编译器与 NaN 修复是扎实的工程贡献。

### 5.5 新旧方案数据流对照

```text
 v1.0：每步全量重编译                              v2.0：增量编译
 ──────────────────────────────────                ──────────────────────────────────
 Adam 更新 → 新权重 W'                              Adam 更新 → 新权重 W'
      │                                                  │
      ▼                                                  ▼
 为 60 个 kernel 各自：                             为 60 个 kernel 各自：
   新建 _ANEInMemoryModelDescriptor（~3 ms）          M.unloadWithQoS(21)
   ANECCompile()（30–80 ms）                          写 W' 到 M.tmpDir 下的 BLOBFILE
   加载新模型身份（~30 ms）                           M.loadWithQoS(21)
      │                                                  │
      ▼                                                  ▼
 编译计数 +60；逼近 119 上限 → exec() 重启（~50 ms）  hexStringIdentifier 不变，无编译
      │                                                  │
      ▼                                                  ▼
 前向/反向 ~908 ms                                 前向/反向 ~849 ms
 ──────────────────────────────────                ──────────────────────────────────
 每步 5,108 ms；1 步/进程                           每步 1,345 ms；单进程
```

【推导，据 §5 与图 2 整理】

**图 A（§5）：Orion 的分层结构——13 个前端 → 图 IR → 优化 pass → MIL → _ANECompiler → E5 微码；运行时经 IOSurface 零拷贝派发，程序缓存命中则跳过编译，训练每步用增量重载刷新权重**

```mermaid
graph TD
  subgraph OFF["编译期（启动时，一次性）"]
    FE["13 个已验证前端<br/>GPT-2 推理 5 个 · Stories110M 训练 8 个"] --> IR["图 IR：27 种操作，带显式张量形状"]
    IR --> PASS["优化 pass（定点循环，最多 20 次）<br/>DCE · 恒等消除 · cast 融合"]
    PASS --> PASS2["SRAM 标注（32 MB 片上预算）<br/>ANE 约束校验（20 条）"]
    PASS2 --> MIL["MIL 代码生成<br/>文本 MIL + BLOBFILE 权重引用"]
    MIL --> ANEC["_ANECompiler：MIL → E5 微码"]
  end
  subgraph RT["运行时（Objective-C，私有 API 经 dlopen 加载）"]
    CACHE[("程序缓存<br/>键 = 模型名 + 层号 + 序列长度 + 权重版本")] --> HIT{"命中？"}
    HIT -->|"是"| LOAD["跳过编译，直接加载"]
    HIT -->|"否"| ANEC
    ANEC --> LOAD
    LOAD --> PROG["程序对象 P_k<br/>模型句柄 M_k + tmpDir（目录名即 hexStringIdentifier）"]
    PROG --> EVAL["_ANEClient 评估：把 E5 微码派发到 ANE"]
    IO["IOSurface 共享内存（零拷贝）<br/>CPU 侧 [seq, d_model] → 运行时转置为 [1, C, 1, S] fp16"] --> EVAL
    EVAL --> OUT["输出 IOSurface<br/>多输出必须等大、按字母序命名"]
  end
  subgraph ANE["Apple Neural Engine（M4 Max，16 个 ANE 核）"]
    CORE["E5 微码在 ANE 上执行<br/>权重已固化在程序中"]
  end
  EVAL --> CORE
  subgraph UPD["增量编译（训练每步，对 60 个带权 kernel 各做一次）"]
    UL["M_k.unloadWithQoS(21)"] --> WR["把新权重写入 tmpDir_k 下的 BLOBFILE<br/>偏移量从 64 字节块头起算"]
    WR --> LD["M_k.loadWithQoS(21)<br/>不调 ANECCompile，hexStringIdentifier 不变"]
  end
  PROG --> UL
  LD --> PROG
  classDef c fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef r fill:#ffe082,stroke:#f9a825,color:#000;
  classDef a fill:#c8e6c9,stroke:#2e7d32,color:#000;
  classDef u fill:#ef9a9a,stroke:#c62828,color:#000;
  class FE,IR,PASS,PASS2,MIL,ANEC c;
  class CACHE,HIT,LOAD,PROG,EVAL,IO,OUT r;
  class CORE a;
  class UL,WR,LD u;
```

看这张图要抓住的一点：ANE 只认"编译后派发"——程序（MIL + 固化权重）必须先经 `_ANECompiler` 做成 E5 微码，运行时只能经 IOSurface 喂数据。Orion 的两处"绕开编译器"分别落在图中的两个红框与黄框：程序缓存让推理首调之后的调用不再编译，增量重载让训练每步只改磁盘上的 BLOBFILE 而不重新编译。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 单位 | 取值 | 是否决策变量 |
|---|---|---|---|---|
| $N_{\mathrm{wb}}$ | 带权 kernel 数 | 个 | 60 | 否（由模型与切分决定） |
| $t_{\mathrm{desc}}$ | 新建描述符 + MIL 解析 | ms/kernel | 约 3 | 否 |
| $t_{\mathrm{cc}}$ | `ANECCompile()` | ms/kernel | 30–80 | 否 |
| $t_{\mathrm{id}}$ | 加载新模型身份 | ms/kernel | 约 30 | 否 |
| $t_{\mathrm{rl}}$ | 卸载 + 写文件 + 重载 | ms/kernel | 约 8–9 | 否 |
| $T_{\mathrm{cmp}}$ | 前向 + 反向计算时间 | ms/step | 908（v1.0）/ 849（v2.0） | 否 |
| $T_{\mathrm{step}}$ | 每步总时间 | ms/step | 由上两项决定 | 否 |
| $L_{\max}$ | 每进程编译上限 | 次 | 约 119 | 否 |
| $t_{\mathrm{exec}}$ | `exec()` 重启开销 | ms | 约 50 | 否 |
| $W_{\mathrm{base}},A,B,\alpha$ | LoRA 的基座、低秩矩阵、缩放 | — | $A\in\mathbb{R}^{d\times r}$，$B\in\mathbb{R}^{r\times d}$ | 否 |

### 6.2 权重固化的开销模型

**要解决什么问题？** 量化"每步重编译"对训练的影响，并给出增量编译的收益上界。**出发点**【原文，§5、§5.3】：全量编译每个 kernel 要做三件事，增量编译只做一件事。

$$T_{\mathrm{step}}^{\mathrm{v1}}=T_{\mathrm{cmp}}+N_{\mathrm{wb}}\,(t_{\mathrm{desc}}+t_{\mathrm{cc}}+t_{\mathrm{id}}),\qquad T_{\mathrm{step}}^{\mathrm{v2}}=T_{\mathrm{cmp}}+N_{\mathrm{wb}}\,t_{\mathrm{rl}}$$

**每一项含义**：$t_{\mathrm{desc}}$ 是创建 `_ANEInMemoryModelDescriptor` 与解析 MIL；$t_{\mathrm{cc}}$ 是真正的编译；$t_{\mathrm{id}}$ 是把新身份加载进 ANE；$t_{\mathrm{rl}}$ 是一次卸载–写–重载循环。**增量编译的收益**：

$$\Delta T=N_{\mathrm{wb}}\,(t_{\mathrm{desc}}+t_{\mathrm{cc}}+t_{\mathrm{id}}-t_{\mathrm{rl}}).$$

**成立条件**：MIL 文本与权重字典的键在更新前后完全一致（否则 `hexStringIdentifier` 改变，不再是"同一个程序"）；权重写入是原子的或至少在重载前完成；临时目录的所有权被正确移交。

**手算（一）：单 kernel 与单步**【推导】。取 $t_{\mathrm{desc}}=3$，$t_{\mathrm{cc}}=37$（取 30–80 的低端附近以匹配实测），$t_{\mathrm{id}}=30$：$t_{\mathrm{compile}}=70$ ms，与 $4{,}200/60=70$ ms 一致。取 $t_{\mathrm{rl}}=8.23$ ms（$494/60$）。于是 $\Delta T=60\times(70-8.23)=60\times61.77=3{,}706$ ms，正好等于 $4{,}200-494$。重编译加速比 $70/8.23=8.5\times$，与原文一致。

**手算（二）：1,000 步训练的总时间差异**【推导】。

| 项目 | v1.0 | v2.0 | 差异 |
|---|---|---|---|
| 每步计算 | 908 ms | 849 ms | −59 ms |
| 每步重编译/重载 | 4,200 ms | 494 ms | −3,706 ms |
| 每步总计 | 5,108 ms | 1,343 ms（原文表 6 为 1,345，舍入） | −3,765 ms |
| 1,000 步总计 | $5{,}108$ s $=85.1$ min | $1{,}343$ s $=22.4$ min | −62.7 min |
| 整步加速比 | — | $5{,}108/1{,}343=3.80\times$ | — |
| 重编译占比 | $4{,}200/5{,}108=82.2\%$ | $494/1{,}343=36.8\%$ | −45.4 pp |

逐项验证：$1{,}000\times5{,}108\ \mathrm{ms}=5{,}108\ \mathrm{s}$，除以 60 得 $85.1$ min，与原文"约 85 min"一致；$1{,}000\times1{,}345\ \mathrm{ms}=1{,}345\ \mathrm{s}=22.4$ min，与原文一致。

**边界与剩余空间**【推演】：增量编译后仍有 494 ms 花在磁盘 I/O 上。若将来能做到内存内修补权重（原文 §9 提到的方向），把 $t_{\mathrm{rl}}$ 降到约 1 ms，则每步约 $849+60=909$ ms，1,000 步约 15.2 min，相对 v1.0 为 $5.6\times$。也就是说 v2.0 距离"编译开销消失"的极限还有约 7 分钟的空间。

### 6.3 编译上限与进程重启

**模型**【推导】：每进程最多编译 $L_{\max}\approx119$ 次；v1.0 每步编译 $N_{\mathrm{wb}}=60$ 次，所以每 $k=\lfloor L_{\max}/N_{\mathrm{wb}}\rfloor=\lfloor119/60\rfloor=1$ 步必须重启一次。1,000 步需要 1,000 次重启，共 $1{,}000\times50\ \mathrm{ms}=50$ s。注意 $908+4{,}200=5{,}108$ 恰好等于表 6 的每步总时间，说明这 50 ms 的重启开销**没有**计入每步时间；计入后 v1.0 的 1,000 步约为 $85.1+0.83=85.9$ min。v2.0 不再有编译，上限约束自然消失。

### 6.4 LoRA 融合式与开销

**公式**【原文，式 1】：$Y=XW_{\mathrm{base}}+\alpha\cdot(XA)B$，$W_{\mathrm{base}}\in\mathbb{R}^{d\times d}$ 固化为 BLOBFILE 权重，$A\in\mathbb{R}^{d\times r}$、$B\in\mathbb{R}^{r\times d}$ 为 IOSurface 输入。

**手算（三）**【推演，数值自造】：取 $d=768$，$r=8$，序列长度 $S=16$（满足约束 #4 的最小序列维）。

- 基座：$XW_{\mathrm{base}}$ 的乘加数为 $S\cdot d\cdot d=16\times768\times768=9{,}437{,}184$。
- $XA$：$16\times768\times8=98{,}304$ 次乘加；$(XA)B$：$16\times8\times768=98{,}304$ 次乘加；合计 $196{,}608$，占基座的 $196{,}608/9{,}437{,}184=2.1\%$。
- 适配器字节：$A$ 为 $768\times8\times2=12{,}288$ B，$B$ 为 $8\times768\times2=12{,}288$ B。注意力块的 LoRA 前端有 8 个适配器矩阵（Q、K、V、O 各一对），共 $196{,}608$ B。
- 约束 #18 要求同一程序的所有输入 IOSurface 分配大小相同；若块内最大输入是 $X$（$16\times768\times2=24{,}576$ B），则 8 个适配器都要按 24,576 B 分配，适配器实际数据只占一半；约束 #20 要求从缓冲区起始处紧凑写入。

<div class="f17-figB">
<style>
.f17-figB{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f17-figB .f17-title{font-weight:bold;color:#222;margin-bottom:4px;}
.f17-figB .f17-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f17-figB .f17-sw{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #999;}
.f17-figB .f17-sub{font-weight:bold;font-size:12px;color:#222;margin:10px 0 4px;}
.f17-figB .f17-flow{display:flex;flex-wrap:wrap;gap:6px;align-items:stretch;}
.f17-figB .f17-box{border:1px solid #999;border-radius:4px;padding:5px 8px;font-size:12px;background:#eceff1;color:#222;flex:1 1 130px;min-width:130px;}
.f17-figB .f17-box b{display:block;font-size:12px;}
.f17-figB .f17-box.cpu{background:#e3f2fd;border-color:#1565c0;}
.f17-figB .f17-box.ane{background:#c8e6c9;border-color:#2e7d32;}
.f17-figB .f17-box.io{background:#ffe082;border-color:#f9a825;}
.f17-figB .f17-arrow{align-self:center;color:#555;font-size:14px;flex:none;}
.f17-figB .f17-wrap{overflow-x:auto;}
.f17-figB .f17-grid{display:inline-grid;grid-template-columns:64px repeat(16,34px);gap:3px;margin:4px 0;}
.f17-figB .f17-cell{height:34px;font-size:12px;line-height:34px;text-align:center;border:1px solid #bbb;background:#eceff1;color:#333;}
.f17-figB .f17-cell.h{background:#fff;border:none;color:#222;font-weight:bold;}
.f17-figB .f17-cell.lab{background:#fff;border:1px solid #fff;text-align:right;padding-right:4px;color:#222;}
.f17-figB .f17-cell.real{background:#ffe082;border-color:#f9a825;font-weight:bold;}
.f17-figB .f17-bar{display:flex;align-items:center;gap:8px;font-size:12px;margin:3px 0;}
.f17-figB .f17-bar .lab{width:250px;flex:none;color:#222;}
.f17-figB .f17-track{position:relative;width:260px;height:18px;background:#eceff1;border:1px solid #999;flex:none;}
.f17-figB .f17-fill{position:absolute;left:0;top:0;height:100%;background:#ffe0b2;border-right:1px solid #ef6c00;}
.f17-figB .f17-note{font-size:12px;color:#333;margin-top:8px;}
</style>
<div class="f17-title">图 B（§6.4 / §7.3）：IOSurface 零拷贝数据流，以及一个 [1, 768, 1, 16] 输入面的物理样子（解码 1 个 token）</div>
<div class="f17-legend"><span class="f17-sw" style="background:#e3f2fd;border-color:#1565c0;"></span>CPU 侧数据与转置<span class="f17-sw" style="background:#ffe082;border-color:#f9a825;"></span>IOSurface 共享内存（真实数据 / 输入输出面）<span class="f17-sw" style="background:#c8e6c9;border-color:#2e7d32;"></span>ANE 上执行的程序<span class="f17-sw" style="background:#eceff1;border-color:#999;"></span>为满足约束而填充的字节</div>
<div class="f17-sub">① 零拷贝数据流：CPU 与 ANE 映射同一块物理内存，"传递"只是让 ANE 从这块内存读取</div>
<div class="f17-flow">
<div class="f17-box cpu"><b>CPU 侧激活</b>[seq, d_model] fp16，解码 1 个 token 时为 [1, 768]</div>
<div class="f17-arrow">→</div>
<div class="f17-box"><b>运行时转置</b>core/iosurface_tensor.m：[seq, d_model] → [1, d_model, 1, seq]</div>
<div class="f17-arrow">→</div>
<div class="f17-box io"><b>输入 IOSurface</b>[1, C, 1, S] fp16，等大分配、按字母序绑定；LoRA 的 A、B 也从这里进入</div>
<div class="f17-arrow">→</div>
<div class="f17-box ane"><b>ANE 程序（E5 微码）</b>基座 W_base 固化在程序中；解码时 12 层各跑注意力与 FFN 两个程序，共 24 个</div>
<div class="f17-arrow">→</div>
<div class="f17-box io"><b>输出 IOSurface</b>多输出必须等大、按字母序命名；logits 回到 CPU 做采样</div>
</div>
<div class="f17-sub">② 输入面 [1, 768, 1, 16]：真实数据只占第一列，其余 15 列是填充（每格 = 一个通道的一个 fp16 值）</div>
<div class="f17-wrap">
<div class="f17-grid">
<div class="f17-cell h lab">C ＼ S</div><div class="f17-cell h">0</div><div class="f17-cell h">1</div><div class="f17-cell h">2</div><div class="f17-cell h">3</div><div class="f17-cell h">4</div><div class="f17-cell h">5</div><div class="f17-cell h">6</div><div class="f17-cell h">7</div><div class="f17-cell h">8</div><div class="f17-cell h">9</div><div class="f17-cell h">10</div><div class="f17-cell h">11</div><div class="f17-cell h">12</div><div class="f17-cell h">13</div><div class="f17-cell h">14</div><div class="f17-cell h">15</div>
<div class="f17-cell h lab">c = 0</div><div class="f17-cell real">x</div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div>
<div class="f17-cell h lab">c = 1</div><div class="f17-cell real">x</div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div>
<div class="f17-cell h lab">⋮</div><div class="f17-cell" style="grid-column:2 / span 16;">⋮（共 768 行通道，每行 16 个 fp16，即 32 字节）</div>
<div class="f17-cell h lab">c = 767</div><div class="f17-cell real">x</div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div><div class="f17-cell"></div>
</div>
</div>
<div class="f17-note" style="margin-top:2px;">总字节 768 × 16 × 2 = 24,576 B。约束 #4 要求评估用的 IOSurface 不能太小（序列维填充到 ≥ 16），约束 #20 要求 ANE 从缓冲区字节 0 开始按紧凑的 [1, C, 1, S] 读取——所以运行时必须按 ANE 的通道优先顺序写入，而不是 CPU 习惯的 [S, C] 顺序，否则不报错但数据错位。</div>
<div class="f17-sub">③ 约束 #18：同一程序的多个输入面必须等大分配——小张量只用到一半</div>
<div class="f17-bars">
<div class="f17-bar"><span class="lab">输入 X：16 × 768 × 2 = 24,576 B</span><span class="f17-track"><span class="f17-fill" style="width:100%;"></span></span><span>实际数据 24,576 B（100%）</span></div>
<div class="f17-bar"><span class="lab">LoRA A：数据 768 × 8 × 2 = 12,288 B</span><span class="f17-track"><span class="f17-fill" style="width:50%;"></span></span><span>按 24,576 B 分配，数据占一半</span></div>
<div class="f17-bar"><span class="lab">LoRA B：数据 8 × 768 × 2 = 12,288 B</span><span class="f17-track"><span class="f17-fill" style="width:50%;"></span></span><span>按 24,576 B 分配，数据占一半</span></div>
</div>
<div class="f17-note">看这张图要抓住的一点：IOSurface 零拷贝让"把 LoRA 的 A、B 当输入"几乎没有搬运成本，但代价是一组沉默的约束——填充到 ≥ 16 的序列维、多输入等大、按字母序绑定、从字节 0 紧凑读取；注意力块的 8 个适配器矩阵（Q、K、V、O 各一对）共 196,608 B，而额外的计算只有基座的约 2.1%。</div>
</div>

### 6.5 fp16 钳位

**公式**【原文，式 2】：$\hat x_i=\mathrm{clamp}(x_i,-65504,+65504)$。**含义**：fp16 最大有限值为 65,504，超出即变为 $\pm\infty$，经 softmax 与交叉熵传播为 NaN；钳位只影响本就异常的激活。**边界**【推演】：若正常激活本身接近 65,504，钳位会引入偏差；对 LayerNorm 前的输入而言，这通常意味着上游已经溢出，钳位只是把 NaN 变成"大数"，根因仍需排查。

### 6.6 适配器即输入与增量重载：切换成本的量级对比

【推演】两条路径解决的是同一类问题——"权重变了但不想重编译"——但成本相差几个数量级。

- **增量重载**：每个带权 kernel 约 8.23 ms，主要是磁盘写入；切换一次完整模型（60 个 kernel）约 494 ms。
- **适配器即输入**：以 §6.4 的例子为例，一层注意力块的 8 个适配器共约 196,608 B，按约束 #18 统一分配后仍是同一量级。由于 IOSurface 是零拷贝共享内存，"传递"只是让 ANE 从这块内存读取，不涉及磁盘；额外的计算只有基座的约 2.1%。切换一次适配器所需的时间量级是一次评估调用的派发开销（毫秒级以下），而不是数百毫秒。

因此二者适用于不同场景：**训练**中每步都要更新全部权重，只能走增量重载；**多任务推理**中基座不变、只有低秩部分变化，适配器即输入几乎免费。代价是后者要求适配器足够低秩、数量受输入约束限制，并且编译器要额外处理等大分配与字母序绑定。论文没有给出两种路径的直接对比数据【原文未明确说明】，以上为本文按公式与约束所做的估算。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：增量编译把每个带权 kernel 的更新成本从"描述符 + 编译 + 身份"三项（约 70 ms）压成"卸载–写–重载"一项（约 8 ms）；它成立的前提是程序身份只由代码与键决定，与权重字节无关。</div>

## 7. 算法执行流程

### 7.1 一次"卸载 → 改写 BLOBFILE → 重载"的完整手推

【原文，算法 1；源码 `core/ane_runtime.m` 的 `orion_program_reload_weights`，本文已核对该函数的存在与调用顺序】设训练进入第 $t$ 步的权重更新阶段，带权 kernel 共 60 个，编号 $k=1,\dots,60$，每个 kernel 对应一个程序对象 $P_k$，持有模型句柄 $M_k$ 与临时目录 `tmpDir_k`（目录名即 `hexStringIdentifier`，内含 `model.mil` 与 `weights/` 子目录）【源码核对】。

**第 0 步：Adam 更新（CPU）。** 优化器在 CPU 上算出新权重 $W'$；梯度已做 sanitization（NaN → 0，$\pm\infty\to\pm65504$）。

**第 1 步：对 $k=1$，卸载。** 调用 `M_1.unloadWithQoS(21)`，把程序从 ANE 移除；`loaded` 标志置假。

**第 2 步：改写权重文件。** 遍历 $W'$ 中的每个路径 $p$：去掉 `@model_path/` 前缀得到相对路径，把数据写到 `tmpDir_1/p`（源码用 `writeToFile:atomically:NO`，即直接覆盖）。文件格式遵循约束 #8：偏移量从块头起算 64 字节，而不是从文件起始算 128 字节；写错会得到"垃圾权重"而不报错。

**第 3 步：重载。** 调用 `M_1.loadWithQoS(21)`。此时不创建新的描述符、不解析 MIL、不调用 `ANECCompile()`；由于 MIL 文本与权重字典的键都没变，ANE 仍然认它是同一个程序。

**第 4 步：对 $k=2,\dots,60$ 重复第 1–3 步。** 每个 kernel 约 8.23 ms，60 个合计约 494 ms。

**第 5 步：所有权移交（只在创建新程序对象的路径上出现）。** 若实现不是复用旧对象而是以旧程序为"捐赠者"（donor）创建新程序，两者共享同一个 `tmpDir`；源码在 `donor->tmpDir` 上先 `CFRelease` 再置空，并注释"Steal tmpDir ownership from donor so release won't delete the shared dir"。否则旧程序析构时 `orion_release_program` 会删掉共享目录，新程序下次重载即失败【原文，§5.3；源码核对】。

**第 6 步：继续下一步训练。** 单进程，无 `exec()` 重启，编译计数不变。

**状态变化汇总**【推导】：ANE 上驻留的程序数在卸载瞬间减 1、重载后恢复；磁盘上 60 组 BLOBFILE 被覆盖；`hexStringIdentifier` 全部不变；编译计数保持启动时的 72（60 带权 + 12 静态）。被淘汰的方案：v1.0 的"新建描述符 + 编译 + 新身份"（每 kernel 约 70 ms）与"每步 `exec()` 重启"（约 50 ms 且丢失所有缓存）。

**图 B′（§7.1）：增量编译在一个带权 kernel 上的时序——卸载、改写 BLOBFILE、重载，三步都不经过 `_ANECompiler`**

```mermaid
sequenceDiagram
  participant CPU as CPU（Objective-C 运行时）
  participant D as 磁盘 tmpDir_k（目录名 = hexStringIdentifier）
  participant ANE as ANE（驻留程序 P_k）
  CPU->>CPU: Adam 更新得到新权重 W′，梯度已做 sanitization
  loop 对 k = 1 到 60 逐个执行，每个约 8.23 ms
    CPU->>ANE: M_k.unloadWithQoS(21)，程序移出 ANE，loaded 置假
    CPU->>D: 把 W′ 写到 tmpDir_k 下的 BLOBFILE，偏移从 64 字节块头起算
    CPU->>ANE: M_k.loadWithQoS(21)，不新建描述符，不调 ANECCompile
    ANE-->>CPU: MIL 与权重字典的键未变，hexStringIdentifier 不变，认作同一程序
  end
  Note over CPU,ANE: 60 个 kernel 合计约 494 ms，编译计数保持 72，无 exec() 重启
  CPU->>CPU: 继续下一步训练
```

<div class="f17-figC">
<style>
.f17-figC{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f17-figC .f17-title{font-weight:bold;color:#222;margin-bottom:4px;}
.f17-figC .f17-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f17-figC .f17-sw{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #999;}
.f17-figC .f17-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;}
.f17-figC .f17-card{border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;background:#fff;}
.f17-figC .f17-card b{display:block;font-size:13px;color:#222;margin-bottom:4px;}
.f17-figC .f17-card span{font-size:12px;color:#222;}
.f17-figC .f17-card.k0{background:#e3f2fd;border-color:#1565c0;}
.f17-figC .f17-card.k1,.f17-figC .f17-card.k3{background:#ffe082;border-color:#f9a825;}
.f17-figC .f17-card.k2{background:#ef9a9a;border-color:#c62828;}
.f17-figC .f17-card.k4{background:#eceff1;}
.f17-figC .f17-card.k5{background:#c8e6c9;border-color:#2e7d32;}
.f17-figC .f17-card.k6{background:#fff;}
.f17-figC .f17-sub{font-weight:bold;font-size:12px;color:#222;margin:10px 0 4px;}
.f17-figC .f17-bar{display:flex;align-items:center;gap:8px;font-size:12px;margin:3px 0;}
.f17-figC .f17-bar .lab{width:170px;flex:none;color:#222;}
.f17-figC .f17-track{display:flex;width:440px;max-width:100%;height:22px;border:1px solid #999;background:#fff;flex:none;}
.f17-figC .f17-seg{height:100%;font-size:11px;line-height:22px;text-align:center;color:#222;overflow:hidden;white-space:nowrap;}
.f17-figC .f17-seg.c{background:#e3f2fd;border-right:1px solid #1565c0;}
.f17-figC .f17-seg.r{background:#ef9a9a;border-right:1px solid #c62828;}
.f17-figC .f17-seg.g{background:#c8e6c9;border-right:1px solid #2e7d32;}
.f17-figC .f17-state{display:flex;flex-wrap:wrap;gap:6px;margin-top:4px;}
.f17-figC .f17-state span{display:inline-block;padding:3px 8px;border:1px solid #bbb;border-radius:4px;font-size:12px;background:#fff;color:#222;}
.f17-figC .f17-state span.same{background:#e3f2fd;border-color:#1565c0;}
.f17-figC .f17-state span.chg{background:#ffe082;border-color:#f9a825;}
.f17-figC .f17-state span.out{background:#ef9a9a;border-color:#c62828;}
.f17-figC .f17-note{font-size:12px;color:#333;margin-top:8px;}
</style>
<div class="f17-title">图 C（§7.1）：训练第 t 步权重更新的逐步卡片——"卸载 → 改写 BLOBFILE → 重载"与每 kernel 耗时对比</div>
<div class="f17-legend"><span class="f17-sw" style="background:#e3f2fd;border-color:#1565c0;"></span>CPU 侧准备<span class="f17-sw" style="background:#ffe082;border-color:#f9a825;"></span>卸载 / 重载（ANE 程序对象）<span class="f17-sw" style="background:#ef9a9a;border-color:#c62828;"></span>磁盘写入（BLOBFILE）<span class="f17-sw" style="background:#c8e6c9;border-color:#2e7d32;"></span>继续训练<span class="f17-sw" style="background:#eceff1;border-color:#999;"></span>所有权移交（仅新建程序对象时）</div>
<div class="f17-cards">
<div class="f17-card k0"><b>第 0 步 · Adam 更新（CPU）</b><span>用 cblas_sgemm 算 ∇W，CPU 做 Adam 得到 W′；梯度已 sanitization：NaN → 0，±∞ → ±65504。带权 kernel 共 60 个。</span></div>
<div class="f17-card k1"><b>第 1 步 · 卸载（k = 1）</b><span>M_1.unloadWithQoS(21)：程序移出 ANE，loaded 标志置假；ANE 上驻留的程序数瞬间减 1。</span></div>
<div class="f17-card k2"><b>第 2 步 · 改写权重文件</b><span>遍历 W′ 的每个路径 p，去掉 @model_path/ 前缀，writeToFile:atomically:NO 直接覆盖 tmpDir_1/p；偏移量从 64 字节块头起算（约束 #8，写错得到"垃圾权重"而不报错）。</span></div>
<div class="f17-card k3"><b>第 3 步 · 重载（k = 1）</b><span>M_1.loadWithQoS(21)：不创建新描述符、不解析 MIL、不调 ANECCompile()；MIL 文本与权重字典的键未变，ANE 仍认它是同一个程序。</span></div>
<div class="f17-card k1"><b>第 4 步 · 对 k = 2 … 60 重复第 1–3 步</b><span>每个 kernel 约 8.23 ms，60 个合计约 494 ms。</span></div>
<div class="f17-card k4"><b>第 5 步 · 所有权移交（只在新建程序对象的路径上）</b><span>以旧程序为捐赠者创建新程序时两者共享 tmpDir；源码在 donor->tmpDir 上先 CFRelease 再置空，否则旧程序析构时会删掉共享目录，下次重载即失败。</span></div>
<div class="f17-card k5"><b>第 6 步 · 继续下一步训练</b><span>单进程，无 exec() 重启；编译计数保持启动时的 72（60 带权 + 12 静态）。</span></div>
</div>
<div class="f17-sub">每个带权 kernel 的更新耗时（ms）：v1.0 三项之和约 70 ms，v2.0 一项约 8.23 ms（同一比例尺）</div>
<div class="f17-bar"><span class="lab">v1.0：新建描述符 + 编译 + 加载新身份</span><span class="f17-track"><span class="f17-seg c" style="width:4.3%;">3</span><span class="f17-seg r" style="width:52.8%;">37 ANECCompile()</span><span class="f17-seg c" style="width:42.9%;">30</span></span><span>≈ 70 ms</span></div>
<div class="f17-bar"><span class="lab">v2.0：卸载 → 写文件 → 重载</span><span class="f17-track"><span class="f17-seg g" style="width:11.8%;">8.23</span></span><span>≈ 8.23 ms（8.5×）</span></div>
<div class="f17-bar"><span class="lab">60 个 kernel 合计</span><span class="f17-track"><span class="f17-seg r" style="width:100%;">v1.0 约 4,200 ms</span></span><span>v2.0 约 494 ms</span></div>
<div class="f17-sub">一次重载前后的状态</div>
<div class="f17-state"><span class="same">不变：hexStringIdentifier（目录名）</span><span class="same">不变：MIL 文本、E5 微码</span><span class="same">不变：编译计数 72</span><span class="chg">变化：60 组 BLOBFILE 的权重字节</span><span class="chg">变化：ANE 驻留程序数（卸载瞬间 −1，重载后恢复）</span><span class="out">被淘汰：每 kernel 新建描述符 + 编译 + 新身份（约 70 ms）</span><span class="out">被淘汰：每步 exec() 重启（约 50 ms，且丢失所有缓存）</span></div>
<div class="f17-note">看这张图要抓住的一点：增量编译没有改任何计算，它只是把"权重更新"从编译器的三项（描述符、编译、身份）换成运行时的三步（卸载、写文件、重载）；成立的前提是程序身份只由 MIL 文本与权重字典的键决定，与权重字节无关。</div>
</div>

### 7.2 推理流水线与训练流水线

**推理（GPT-2 124M）**【原文，§4.4】：（i）预填充——CPU 分词与嵌入，ANE 以 32/64/128/256/512/1024 的序列桶跑 12 层预填充程序并填充 KV cache；（ii）解码——每个 token 经过完整模型，序列维至少为 16（约束 #4）；（iii）采样——logits 回到 CPU 做温度/top-$p$ 采样。首次调用编译 24 个程序约 1,015 ms。

**训练（Stories110M）**【原文，§4.5】：启动时编译 72 个程序（60 带权 + 12 静态 SDPA 反向 kernel）；每步 ANE 跑 `fwdAttn`、`fwdFFN`，CPU 算 NLL 损失，ANE 跑 `ffnBwd`、`sdpaBwd1`、`sdpaBwd2`、`qkvBwd`，CPU 用 `cblas_sgemm` 算 $\nabla W$ 与 Adam，然后增量重载 60 个带权程序（约 494 ms）。

**伪代码**【推导，据 §4.5、§5.2 整理】：

```text
startup:
    load checkpoint W            # 先加载，再编译（修复 bug 1）
    for k in 1..72: P[k] <- compile_and_load(frontend[k], W)
for step in 1..1000:
    for layer: ANE.run(P.fwdAttn[layer]); ANE.run(P.fwdFFN[layer])
    loss, dlogits <- CPU.nll(logits, targets)
    for layer: ANE.run(P.ffnBwd, P.sdpaBwd1, P.sdpaBwd2, P.qkvBwd)
    gW <- CPU.sgemm(...)         # sanitise: NaN->0, inf->+-65504
    W <- CPU.adam(W, gW)
    for k in 1..60:
        P[k].model.unloadWithQoS(21)
        for (path, data) in W'[k]: write(P[k].tmpDir/path, data)   # BLOBFILE, 64B offset
        P[k].model.loadWithQoS(21)       # no ANECCompile(); hexStringIdentifier unchanged
    if step % K == 0: save_checkpoint(W)
```

### 7.3 解码路径上的布局与约束手推

【推演，张量尺寸按约束 #4、#20 与 §4.2 的布局规则推得；论文未给出逐层的张量尺寸】解码一个 token 时，CPU 侧得到形状为 $[1,768]$ 的 fp16 激活。为了满足约束 #4 的最小 IOSurface 与"序列维 ≥16"，运行时把它放进 [1, 768, 1, 16] 的 surface（$768\times16\times2=24{,}576$ 字节），真实数据只占第一列；按约束 #20，ANE 会从缓冲区字节 0 开始把它当作紧凑的 [1,C,1,S] 数据读取，所以运行时必须按 ANE 的 [1, C, 1, S] 顺序写入，而不是按 CPU 习惯的 [S, C] 顺序。接着 12 层各执行注意力与 FFN 两个程序（共 24 个），每个程序的输出若不止一个，必须等大并按字母序命名（#2、#3）；KV cache 由运行时增量更新。最后 logits 回到 CPU 做采样。整个过程里 ANE 实际计算的时间只占每 token 5.88 ms 的一小部分，其余是 24 次派发与 surface 往返——这正是 §9.2 得出"解码受开销支配"的原因。

## 8. 深入工程实现

### 8.1 编译器：图 IR → 优化 pass → MIL

**论文描述的流水线**【原文，§4.1】：图 IR 支持 27 种操作并带有显式的张量形状；五个 pass 在定点循环中运行，最多 20 次迭代：（1）死代码消除 DCE——从输出反向标记可达节点，删除不可达节点；（2）恒等消除——删除同类型 cast、同形状 reshape、恒等转置；（3）cast 融合——消除 fp16 → fp32 → fp16 的往返；（4）SRAM 标注——估算工作集是否超过 32 MB 片上 SRAM 预算，超过则告警（性能下降约 30%）；（5）ANE 约束校验——检查被禁算子（concat）、最小张量尺寸、权重字典要求、输出变量活性。之后由 MIL 代码生成器输出带 BLOBFILE 权重引用的文本 MIL。

**代码核对**【源码核对，`compiler/pipeline.c`，34 行】：仓库中有 7 个 `pass_*.c` 文件；`orion_pipeline_optimize` 的定点循环（`MAX_ITERATIONS 20`）实际运行 `orion_pass_identity`、`orion_pass_cast`、`orion_pass_dce`，而 `orion_pass_conv_bias` 被注释掉，注释写明"ANE MIL 的 conv 不支持 bias=，偏置保留为独立的 add(conv, bias) 节点"——这与约束 #13 一致。循环结束后 `orion_pipeline_ane_passes` 运行 `orion_pass_sram` 与 `orion_pass_uniform_outputs`；ANE 约束校验（`pass_ane_validate`）由调用方单独触发。与论文的"五个 pass"相比，代码多了一个"统一输出尺寸"pass（对应约束 #2），少启用了一个 conv 偏置融合 pass。

**图 IR 的 27 种操作**【原文，表 4】：数据类 input/const/identity；线性类 conv1x1/matmul；逐元素 add/sub/mul/neg；激活 relu/tanh/sigmoid；数学 exp/pow/sqrt/rsqrt；归约 reduce_sum/reduce_mean/reduce_max；形状 reshape/transpose/split/pad/slice；其他 cast/softmax/concat_banned。

**13 个已验证前端**【原文，§4.1】：GPT-2 推理的预填充注意力、预填充 FFN、解码投影、解码 FFN、最终 LayerNorm；Stories110M 训练的前向注意力、前向 FFN、FFN 反向、SDPA 反向第 1/2 部分、QKV 反向、分类器前向、词表 softmax。源码中它们位于 `compiler/frontends/`（`gpt2_prefill.c`、`gpt2_decode.c`、`gpt2_final.c`、`stories_train.c`、`classifier_softmax.c`、`lora.c`）。

**运行时与调用链**【源码核对】：`core/ane_runtime.m` 中的 `orion_release_program`（卸载并释放，删除 `tmpDir`）、`orion_program_reload_weights`（增量编译）；`core/ane_program_cache.m` 以（模型名、层号、序列长度、权重版本）为复合键缓存程序，命中时跳过编译【原文，§4.2】；`core/iosurface_tensor.m` 负责 CPU 的 [seq, d_model] 与 ANE 的 [1, d_model, 1, seq] 之间的转置；`core/lora_adapter.m` 的 `orion_lora_load` 从 BLOBFILE（128 字节头 + fp16）读入 IOSurface，并用统一的序列长度创建各适配器张量（对应约束 #18）。

### 8.2 20 条 ANE 约束逐条列表

【原文，表 3】来源：P = 先前工作（maderix 或 hollance），O = Orion 开发中发现，P∗ = 先前记录并由 maderix/ANEgpt 代码确认。

| # | 约束 | 症状 | 解法 | 来源 | 本文新发现 |
|---|---|---|---|---|---|
| 1 | concat MIL 算子被 ANE 编译器拒绝 | 编译失败 | 拆成多个程序 | O | 是 |
| 2 | 多输出缓冲区必须等大 | 评估时 0x1d 错误 | 把输出填充到最大尺寸 | O | 是 |
| 3 | 多输出 surface 按字母序排列 | 静默数据错误 | 按排序后的名字命名输出 | O | 是 |
| 4 | 评估所需 IOSurface 最小约 49 KB | 评估时 0x1d 错误 | 序列维填充到 ≥16 | O | 是 |
| 5 | 每进程约 119 次编译上限 | 静默失败或崩溃 | `exec()` 重启；v2.0 用增量编译消除 | P | 否 |
| 6 | SDPA 的因果掩码被静默忽略 | 注意力结果错误 | 手工因果掩码 | P∗ | 部分 |
| 7 | 权重在编译期固化 | 权重过时 | 更新后重编译；v2.0 用增量重载 | P | 否 |
| 8 | BLOBFILE 偏移是 uint64 的 64 字节而非 128 | 垃圾权重 | 在 MIL 引用中写正确偏移 | O | 是 |
| 9 | MIL 文本须为 NSData* 而非 NSString* | 立即崩溃 | 编码为 UTF-8 数据 | O | 是 |
| 10 | gelu 不是合法 MIL 激活 | 编译失败 | 用 tanh 近似 | O | 是 |
| 11 | 权重字典必须是 @{} 而非 nil | 立即崩溃 | 传空字典 | O | 是 |
| 12 | matmul 转置标志需要具名常量 | MIL 被拒 | 生成 const 节点 | O | 是 |
| 13 | conv 不支持 bias= 参数 | MIL 被拒 | 拆成独立的 add | O | 是 |
| 14 | 输出变量必须引用（优化后）存活的节点 | 程序无效 | DCE 后更新引用 | O | 是 |
| 15 | `exec()` 重启开销约 50 ms | 延迟成本 | 每进程批量多步 | P | 否 |
| 16 | 32K 通道的卷积被拒绝 | 编译失败 | CPU 回退或分块 | O | 是 |
| 17 | 1×1 卷积比 matmul 快 3 倍 | 性能差距 | 优先用卷积形式 | P | 否 |
| 18 | 多输入 surface 必须等大分配 | 评估时 0x1d 错误 | 所有输入按最大尺寸分配 | O | 是 |
| 19 | 多输入 surface 按字母序绑定 | 静默数据错误 | 按排序后的名字命名输入 | O | 是 |
| 20 | ANE 把平坦缓冲区当作紧凑的 [1,C,1,S] 读取 | 静默数据错误 | 数据从缓冲区起始处写入 | O | 是 |

**论文内部的计数不一致**【原文，§3 与表 3 对照】：正文说"六条（#5、#7、#15、#17 以及部分 #6）由先前工作首次记录"，但括号里只列了 5 条编号；正文与摘要又说"其余 14 条为本文新发现"。按表 3 的来源列统计，标 P 的有 #5、#7、#15、#17 共 4 条，标 P∗ 的有 #6 共 1 条，标 O 的有 15 条。因此"14 条新发现"与表 3 的 15 条 O 不一致，而"六条先前记录"与括号中的 5 条编号也不一致。本文照录表的来源列，不做取舍。

**按类别的组织**【原文，§3】：MIL IR 限制（#1、6、10、12、13、16）；内存与 I/O 约束（#2、3、4、8、9、11、18、19、20）；编译限制（#5、7、14、15）；性能特征（#16、17）。注意 #16 同时出现在"MIL IR 限制"与"性能特征"两个类别中。

### 8.3 如何阅读与复现代码

【源码核对，仅依据仓库目录树】建议的阅读顺序：（1）`compiler/graph.h`、`compiler/graph.c`——图 IR 的节点与边；（2）`compiler/pipeline.c`——pass 的组织方式；（3）`compiler/pass_*.c`——各 pass 的具体规则；（4）`compiler/frontends/`——13 个前端如何用 `core/mil_builder.m` 拼出 MIL；（5）`compiler/codegen.m` 与 `compiler/mil_diff.m`——代码生成与结构等价性检查；（6）`core/ane_runtime.m`——编译、加载、卸载、增量重载与私有 API 调用；（7）`kernels/training/stories_train.m`——训练循环。对应的测试在 `tests/` 下，与本文机制直接相关的有 `test_delta_compile.m`、`test_program_swap.m`、`test_lora.m`、`test_ane_passes.m`、`test_program_cache.m`、`test_train_smoke.m`；`model/convert/hf_to_blobs_gpt2.py` 是论文所说的"一次性权重转换"脚本；`archive/milgen/` 保留了手写 MIL 生成器，可作为对照。构建入口为根目录的 `Makefile`，命令行在 `apps/cli/`。本文没有运行过这些测试，上述路径只保证存在于仓库目录树中。

### 8.4 九维分析表

| 维度 | 论文/源码说明 |
|---|---|
| 数据布局 | ANE 原生布局为 [1, C, 1, S] 的 fp16，CPU 侧为 [seq, d_model]，运行时负责转置【原文，§4.2】；线性层优先表达为 1×1 卷积（约束 #17） |
| 循环结构 | 编译器：最多 20 次迭代的定点循环【原文，§4.1】；训练：每层顺序执行前向/反向程序，再对 60 个 kernel 顺序重载【原文，§4.5、§5.2】 |
| 内存层次 | 32 MB 片上 SRAM，超出后性能降约 30%（SRAM 标注 pass 只告警不改变代码）【原文，§2.1、§4.1】；IOSurface 共享内存零拷贝 |
| 数据搬运 | 每次派发的 IOSurface 往返是解码的主要开销；增量编译每步要写 60 组 BLOBFILE 到磁盘【原文，§5.3、§8.1】 |
| 数据复用 | 程序缓存以（模型名、层号、序列长度、权重版本）为键，命中跳过编译【原文，§4.2】；增量编译复用整个程序对象与微码 |
| 调度 | CPU/ANE 分工见表 5：Transformer 前后向（dx）在 ANE；采样、Adam、$\nabla W$ 累加、NLL 损失、分类器反向、嵌入查表在 CPU【原文，§4.3】 |
| 并行 | $\nabla W$ 用 `cblas_sgemm` 配合 GCD 并行【原文，§4.3、§4.5】；ANE 内部并行由微码决定，论文未说明 |
| 编译实现 | 27 算子图 IR → 优化 pass → 文本 MIL + BLOBFILE 引用 → `_ANECompiler` → E5 微码；私有类经 `dlopen()` 与 `objc_getClass()` 从 `AppleNeuralEngine.framework` 加载【原文，§2.2、§4.1】 |
| 正确性 | 13 个前端与手写 MIL 做自动 diff；ANE 与 CPU 推理对同一提示生成完全相同的 64 个 token，最大 logit 误差 0.073；训练 0 NaN；BLOBFILE 加载后 NaN/Inf 校验【原文，§4.1、§8.1、§7.3】 |

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：这 20 条约束里有一大半的共同点是"出错时不报错，而是给出错误的数据"（#3、#6、#7、#8、#19、#20）。编译器必须主动把这类约束变成检查项，否则只能靠逐层比对数值来发现。</div>

## 9. 性能模型与收益来源

### 9.1 训练：算力去了哪里

【推演，以下为按论文数字做的估算】训练吞吐 0.612（v1.0）/ 0.656（v2.0）TFLOPS 是按**计算时间**而不是整步时间计算的：两者之比 $0.612\times913/849=0.658$ 与 0.656 吻合。相对 ANE 实测峰值约 19 TFLOPS，ANE 利用率只有约 3.5%；若按整步时间计算，v1.0 约 0.11 TFLOPS、v2.0 约 0.42 TFLOPS。利用率低的原因在表 5：$\nabla W$、分类器反向、嵌入、损失、Adam 都在 CPU 上，ANE 只承担前后向的 dx 部分，而且 32K 通道的分类器无法用卷积表达。

**收益的因果链**：增量编译不改任何计算，只改"权重更新"这一步的实现，所以计算时间几乎不变（908 → 849 ms，差异可能是测量噪声），整步加速 $5{,}108/1{,}345=3.8\times$ 完全来自 $4{,}200\to494$ ms【原文，图 8】。

**每步处理了多少 token？**【推演】论文没有直接给出序列长度，但可以从吞吐反推：$0.612\ \mathrm{TFLOPS}\times0.913\ \mathrm{s}\approx5.6\times10^{11}$ FLOP/步。若按前向加反向约 $6\times N_{\mathrm{param}}$ FLOP/token 估算，每步约 $5.6\times10^{11}/(6\times1.1\times10^{8})\approx850$ 个 token；在 grad_accum 为 4 的设置下约合每个微批 212 个 token。这一数字只是量级，用来说明 ANE 利用率的分母——即便 ANE 只负责前后向的 dx 部分，3.5% 的利用率仍表明大量时间花在派发、往返与 CPU 侧算子上。

### 9.2 推理：解码为什么慢于 CPU

**手算（四）**【推导，数值来自表 9 与图 6、图 10】：ANE 解码 170 tok/s，即每 token 5.88 ms；CPU 283 tok/s，即 3.53 ms。GPT-2 124M 每 token 的乘加约 $1.24\times10^8$，对应 ANE 路径的有效算力约 $2\times1.24\times10^8/5.88\times10^{-3}\approx42$ GFLOP/s，远低于 19 TFLOPS，说明解码完全受开销支配而非算力或带宽支配。图 10 给出裸派发开销约 0.03 ms，而解码每 token 约 5.78 ms 的差距被解释为 12 层上的 IOSurface 往返；按 24 个程序（12 层 × 注意力/FFN）平摊，每个程序约 0.24 ms。

**预填充**：首次调用含约 1,015 ms 编译（24 个程序，约 42 ms/程序），之后缓存的预填充吞吐为 165 tok/s【原文，表 9】。这一数字低于解码的 170 tok/s，与"长序列能摊薄派发开销"的论述方向相反；论文未解释（见 §10.3）。

**单个算子的收益**【原文，表 11】：词表 32,000 的 softmax 在 ANE 上 2.40 ms、CPU 81.11 ms（33.8×）；分类器前向 1.06 ms 对 10.77 ms（10.2×）；RMSNorm 反向 0.21 ms 对 0.18 ms（约 1×）。这说明 ANE 对"大宽度、可并行"的算子有优势，对小算子或串行逻辑没有。

**理想模型的适用性**：对 ANE 上的单个程序，$T_{\mathrm{compute}}=F/P_{\mathrm{effective}}$ 与 $T_{\mathrm{memory}}=Q/BW_{\mathrm{effective}}$ 之和再叠加固定的派发与 IOSurface 往返开销，才能解释实测；对解码这种 $F$ 极小的情形，固定开销项占主导，这也是 maderix 发现"16–64 算子的深图利用率 94%、单算子约 30%"的原因【原文，§2.3】。

<div class="f17-figD">
<style>
.f17-figD{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f17-figD .f17-title{font-weight:bold;color:#222;margin-bottom:4px;}
.f17-figD .f17-legend{font-size:12px;color:#444;margin-bottom:6px;}
.f17-figD .f17-sw{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #999;}
.f17-figD .f17-note{font-size:12px;color:#333;margin-top:6px;}
.f17-figD svg text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,"PingFang SC","Microsoft YaHei",sans-serif;fill:#222;}
</style>
<div class="f17-title">图 D（§9）：Stories110M 训练每步时间的构成（v1.0 vs v2.0）与 GPT-2 124M 在 ANE 上的推理吞吐</div>
<div class="f17-legend"><span class="f17-sw" style="background:#e3f2fd;border-color:#1565c0;"></span>前向 + 反向计算<span class="f17-sw" style="background:#ef9a9a;border-color:#c62828;"></span>v1.0 每步重编译（60 个 kernel）<span class="f17-sw" style="background:#ffe082;border-color:#f9a825;"></span>v2.0 增量重载（60 个 kernel）<span class="f17-sw" style="background:#c8e6c9;border-color:#2e7d32;"></span>ANE 吞吐<span class="f17-sw" style="background:#eceff1;border-color:#90a4ae;"></span>CPU 基线</div>
<svg viewBox="0 0 720 240" style="width:100%;max-width:680px;" xmlns="http://www.w3.org/2000/svg">
<text x="0" y="16" font-size="12" font-weight="bold">训练每步时间（ms，越短越好；同一比例尺）</text>
<text x="0" y="42" font-size="11">v1.0：每步全量重编译</text>
<rect x="170" y="28" width="86.3" height="20" fill="#e3f2fd" stroke="#1565c0"/>
<text x="213" y="42" font-size="11" text-anchor="middle">908</text>
<rect x="256.3" y="28" width="399" height="20" fill="#ef9a9a" stroke="#c62828"/>
<text x="455" y="42" font-size="11" text-anchor="middle">每步重编译 4,200 ms</text>
<text x="660" y="42" font-size="12" font-weight="bold">5,108</text>
<text x="0" y="72" font-size="11">v2.0：增量重载</text>
<rect x="170" y="58" width="80.7" height="20" fill="#e3f2fd" stroke="#1565c0"/>
<text x="210" y="72" font-size="11" text-anchor="middle">849</text>
<rect x="250.7" y="58" width="46.9" height="20" fill="#ffe082" stroke="#f9a825"/>
<text x="274" y="72" font-size="11" text-anchor="middle">494</text>
<text x="303" y="72" font-size="12" font-weight="bold">1,345（表 6）</text>
<text x="470" y="72" font-size="12" font-weight="bold" fill="#c62828">重编译 4,200 → 494 ms（8.5×）</text>
<text x="470" y="90" font-size="12" font-weight="bold" fill="#c62828">整步 5,108 / 1,345 = 3.8×</text>
<text x="170" y="104" font-size="11" fill="#333">重编译占每步：v1.0 82.2% → v2.0 36.8%；1,000 步训练约 85 min → 22.4 min（计算时间几乎不变，加速全部来自重编译）</text>
<text x="0" y="134" font-size="12" font-weight="bold">GPT-2 124M 推理吞吐（tok/s，越高越好）</text>
<text x="0" y="156" font-size="11">ANE 解码</text>
<rect x="170" y="142" width="238" height="18" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="414" y="156" font-size="12" font-weight="bold">170 tok/s（5.88 ms / token）</text>
<text x="0" y="184" font-size="11">CPU 解码（cblas_sgemm）</text>
<rect x="170" y="170" width="396.2" height="18" fill="#eceff1" stroke="#90a4ae"/>
<text x="572" y="184" font-size="12" font-weight="bold">283 tok/s（3.53 ms / token）</text>
<text x="0" y="212" font-size="11">ANE 预填充（程序缓存命中后）</text>
<rect x="170" y="198" width="231" height="18" fill="#c8e6c9" stroke="#2e7d32"/>
<text x="407" y="212" font-size="12" font-weight="bold">165 tok/s</text>
<text x="480" y="212" font-size="11" fill="#333">首调 12 tok/s：含约 1,015 ms 编译（24 个程序）</text>
</svg>
<div class="f17-note">看这张图要抓住的一点：v2.0 的整步 3.8× 加速完全来自"重编译 4,200 → 494 ms"，计算时间 908 → 849 ms 几乎不变；而"170+ tok/s"是表 9 的 ANE 解码吞吐，同一张表里 CPU 解码为 283 tok/s——单 token 解码时 24 个程序的派发与 IOSurface 往返无法摊薄，ANE 解码慢于 CPU，预填充缓存后 165 tok/s 也低于解码（论文未解释）。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| GPT-2 124M 推理（表 9、图 6） | Mac Studio M4 Max（16 ANE 核、40 GPU 核、16 CPU 核、64 GB），macOS 15 | CPU 解码（`cblas_sgemm`）283 tok/s、3.48 ms/tok | ANE 解码 170 tok/s、5.76 ms/tok（p50）；ANE 预填充首调 12 tok/s、缓存后 165 tok/s；首调编译约 1,015 ms | ANE 可直接运行 LLM；首调有编译成本 | ANE 解码慢于 CPU；预填充缓存后吞吐低于解码 |
| CPU–ANE 一致性（§8.1） | 提示 "The meaning of life is"，贪心 64 token | CPU fp32 | token 级 100% 一致；最大 logit 误差 0.073（12 层） | 布局、fp16↔fp32 转换、SDPA 分解未引入可观察分歧 | 仅一个提示 |
| 训练 v1.0 vs v2.0（表 6、表 10、图 7–9） | Stories110M，TinyStories，lr $3\times10^{-4}$，grad_accum 4 | v1.0 全量重编译 + `exec()` 重启 | 计算 908 → 849 ms；重编译 4,200 → 494 ms；整步 5,108 → 1,345 ms（3.8×）；1,000 步约 85 → 22.4 min；0 NaN | 增量编译消除了训练的主要瓶颈 | v2.0 损失终值高于 v1.0（9.6 对 6.2） |
| 稳定性压力测试（表 7、表 8） | 5 条独立恢复链，每链 5 步，每步新进程；lr $10^{-5}$ | 无 | 25 步 0 NaN/Inf；5/5 链单调下降；第 1 步损失 13.975±0.003，第 5 步 13.913±0.007；913±30 ms/步；0.612 TFLOPS | 检查点–恢复周期无漂移 | 仅证明机械稳定，不证明收敛 |
| 单算子对比（表 11） | Stories110M 的三个算子 | CPU | softmax 33.8×；分类器前向 10.2×；RMSNorm 反向约 1× | ANE 对特定算子有数量级优势 | 只测了三个算子 |
| 框架对比（表 12） | 定性比较 | MLX、llama.cpp、MLC-LLM、CoreML | Orion 是唯一直接面向 ANE 且支持训练的 | 填补空白 | 不比较绝对性能 |

### 10.1 头条数字核对

- **4,200 → 494 ms、8.5×**：$4{,}200/494=8.50$，核对通过【推导】。
- **整步 3.8×**：$5{,}108/1{,}345=3.80$，核对通过；但 $849+494=1{,}343$，表 6 写 1,345，属舍入。
- **重编译占比**：$4{,}200/5{,}108=82.2\%$，原文写 83.9%；$494/1{,}345=36.7\%$，原文写 36.8%。前者差 1.7 个百分点，无法由表中数字复现【推导】。
- **170+ tok/s**：表 9 的 ANE 解码为 170 tok/s，摘要写"170+"；同一张表里 CPU 为 283 tok/s，论文也在 §8.1 与 §9 承认 ANE 解码更慢【原文】。引用这一数字时应同时注明 CPU 基线。

### 10.2 公平性与口径

v1.0 与 v2.0 使用相同的模型、数据集、学习率与梯度累积，速度比较是公平的。但损失曲线的比较不公平：v1.0 每步一个进程、v2.0 单进程，两者的数据加载器看到的样本顺序不同，原文把 v2.0 曲线"停在哪更高"归因于此，并强调加速"纯粹是机械性的"【原文，图 7 说明】。读者应把 v2.0 的结果理解为"同样步数下更省时间"，而不是"同样时间的更好模型"。

### 10.3 论文内部的不一致与未解释之处

1. **v2.0 损失终值 8.9 对 9.6**：§7.4 写 v2.0 1,000 步"loss: 12.3 → 8.9"，图 7 说明写"loss 12.3 → 9.6"【原文】。两处不一致，本文无法判断哪一个是最终值。
2. **派发开销 0.095 ms 对 0.03 ms**：表 1 与 §1 引用 maderix 的"约 0.095 ms"，图 10 说明写 Orion 自己测得的"约 0.03 ms"【原文】。两者可能测量口径不同（是否含 XPC 往返），论文未说明。
3. **IOSurface 往返"每次派发约 2.3 ms"**：图 6 说明如此表述；但解码每 token 总共只有 5.76 ms，若 24 个程序每个都 2.3 ms 则远超此数，而图 10 把 5.78 ms 归因于"跨 12 层"的往返。三个数字之间无法同时成立【推导】。
4. **缓存命中跳过的编译开销"约 11 ms/程序"**（§4.2）与 §5.3 的分解（描述符约 3 ms + 编译 30–80 ms + 身份约 30 ms，实测约 70 ms/kernel）不一致【原文】；推理首调的 1,015 ms/24 ≈ 42 ms/程序又是第三个数字。
5. **约束计数**：见 §8.2。
6. **"12 个静态 SDPA 反向 kernel，每层 6 个"**：按此说法模型只有 2 层，与 110M 参数模型的规模不符；论文未写明 Stories110M 的层数，60 个带权 kernel 与层数的关系也未说明【原文，§4.5】。
7. **约束 #4 的"约 49 KB"与示例的 24,576 字节**：正文说最小 IOSurface 约 49 KB，紧接着的示例把 [1,768,1,1]（3,072 字节）填充到 [1,768,1,16]（24,576 字节）即满足要求；两个数字的关系未解释【原文，§3】。
8. **分类器前向在 ANE 上**：约束 #16 说 32K 通道卷积被拒、需要 CPU 回退，§4.3 把"分类器反向"放在 CPU；但表 11 显示"分类器前向"在 ANE 上只需 1.06 ms，§4.1 也把"分类器前向"列为已验证前端。前向究竟以卷积还是 matmul、是否分块，论文未说明【原文】。
9. **预填充缓存后 165 tok/s 低于解码 170 tok/s**：与"开销在长序列下被摊薄"的论述方向相反，论文未解释【原文，表 9】。

## 11. 局限性与反例

**论文自述的局限**【原文，§9】：依赖私有 API；增量编译仍占每步 36.8%；只在 M4 Max 验证；训练未评估下游任务；不支持 INT8/INT4 量化；没有学习率调度；LoRA 未接入完整推理流水线。

**【推演】补充的失效场景与可验证反例**：

1. **系统更新改变私有 API**。若 `hexStringIdentifier` 的计算把权重字节也纳入哈希，增量编译就退化为"重载一个新程序"，收益消失。**验证方法**：在升级 macOS 前后各跑一次增量编译，记录重载耗时与标识是否变化。
2. **权重字典的键发生变化**。例如给模型新增一个 LoRA 融合层会改变键集合，此时不能走增量路径。**验证方法**：故意改名一个权重键，观察是否触发重新编译或加载失败。
3. **磁盘写入的原子性**。源码用 `atomically:NO` 直接覆盖文件，若写入中途崩溃，BLOBFILE 可能处于半新半旧状态；训练重启后加载检查点可恢复，但若直接复用临时目录就会读到损坏权重。**验证方法**：在写文件阶段注入中断，检查加载后的 NaN/Inf 校验是否报警。
4. **增量编译对小模型不划算**。当 $N_{\mathrm{wb}}\cdot t_{\mathrm{rl}}$ 大于一次全量编译（例如只有 2 个带权 kernel 且 $t_{\mathrm{cc}}$ 很小）时没有收益；不过增量编译的主要动机之一是绕开 119 次上限，即使更慢也可能必要。**验证方法**：对 $N_{\mathrm{wb}}\in\{2,8,32,60\}$ 分别测量两条路径。
5. **fp16 钳位掩盖溢出**。钳位把 NaN 变成大数，损失曲线看起来平滑，但模型可能已在错误的方向上更新。**验证方法**：统计每步被钳位的元素比例，若持续大于 0 则排查上游缩放。
6. **ANE 解码的适用边界**。对 GPT-2 124M 这类小模型，ANE 解码不如 CPU；只有当模型足够大、每 token 计算量足以摊薄约 5.8 ms 的往返开销时，ANE 才可能在解码上胜出。**验证方法**：对不同参数量的模型测解码吞吐并拟合 $T_{\mathrm{tok}}=a+b\cdot N_{\mathrm{param}}$。

## 12. 面向端侧 AI 编译器的工程迁移

**是否适合迁移？** 读者场景是闭源或半闭源的小算力 NPU、CNN/AIISP/ViT、整网融合与行级 Tile。Orion 的具体做法（私有 API、IOSurface、BLOBFILE）不可直接搬，但它系统暴露的**约束类型**与**应对模式**几乎一一对应到我们的日常问题：片上 SRAM 预算对应片内 Buffer；最小序列维 16 对应最小 Tile 高度；多输出等大与字母序对应融合 kernel 的输出绑定；concat 被禁对应融合断点；深图利用率高对应整网融合的动机；权重固化对应离线模型中的常量折叠。

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| SRAM 标注 pass（32 MB 预算，超出降 30%） | 片内 Buffer 有限的 NPU 上决定融合范围与 Tile | 在编译期估算工作集并与片内预算比较，超限告警或切分 | 预算大小与"超出后的代价"因芯片而异 | 把 pass 的估算改为按 Buffer 实际容量、对齐与 Double Buffer 需求计算 | 片内峰值占用估计误差、实测性能拐点 |
| 1×1 卷积优先与 [1,C,1,S] 布局 | NPU 对特定布局/算子形式有强烈偏好 | 编译器把等价算子改写为硬件偏好的形式并统一布局 | 偏好的形式各不相同 | 针对目标 NPU 建立算子形式–性能表 | 改写前后单算子耗时、整网一致性 |
| 深图利用率高（16–64 算子 94%，单算子约 30%） | 小算子过多导致派发开销主导 | 整网融合以摊薄派发 | 融合受片内 Buffer 与算子兼容性约束 | 按 Buffer 预算选融合断点 | 融合前后派发次数、利用率 |
| concat 被禁、conv 不支持 bias | 某些算子组合无法融合 | 把"禁止组合"写成编译期校验，自动拆分 | 禁止列表因芯片而异 | 维护约束表并在图优化 pass 中检查 | 编译期拦截率、运行期失败率 |
| 多输出等大、按字母序绑定 | 融合 kernel 有多个输出时的内存与绑定顺序 | 编译器自动填充并确定性重命名输出 | 绑定规则不同 | 在代码生成阶段统一处理 | 输出数据正确性 |
| 最小 IOSurface（序列维 ≥16） | 行级 Tile 的最小高度约束 | 对不足最小高度的尾块做填充 | 最小值不同 | Tile 规划器加入最小高度约束 | 尾块填充开销、正确性 |
| 增量编译：程序身份与数据分离 | 离线模型权重固化，微调/更新需重新编译 | 若运行时以"代码 + 键"识别程序，则可绕过编译器更新权重 | 取决于厂商运行时的身份计算方式 | 验证目标平台的程序标识是否依赖权重字节 | 重载耗时、是否触发重编译 |
| LoRA 适配器即输入 | 多任务共享基座、避免重编译 | 把会变的低秩部分改为运行时输入，基座仍固化 | 多输入等大与最小尺寸约束增加 I/O 开销 | 把适配器作为图输入并参数化形状 | 切换延迟、重编译次数、I/O 字节 |
| 约束驱动的 CPU/NPU 分工 | 部分算子无法在 NPU 上表达或更慢 | 按约束与实测收益决定算子落点 | — | 建立算子级收益表 | 端到端延迟、一致性 |

**闭源 NPU"权重固化"约束对编译器设计的一般性影响**【推演】：（1）编译器应把"程序结构"与"权重数据"在产物格式上分离，并保证结构相同、数据不同的两次编译得到相同的标识，这是增量更新的前提；（2）编译器应提供一个开关，把选定的常量提升为输入（即 LoRA 即输入的推广），代价是输入数量、等大分配与最小尺寸带来的 I/O 开销；（3）编译次数或编译时间受限的平台需要程序缓存与编译预算管理，长跑服务不能依赖"随时重编译"；（4）训练场景下，优化器与权重写入应放在编译器之外的数据路径上，编译器只负责一次性的结构编译。**与昇腾 OM 的类比**【推演】：OM 离线模型同样在转换阶段把权重打包进模型文件，这与 ANE 的 BLOBFILE 固化在形式上相似；若业务需要频繁更新权重，通常要么重新转换模型，要么把权重改为输入——后者正是 Orion 的 LoRA 路径。具体到某个版本的 CANN 是否提供不重编译而更新 OM 权重的接口，本文未核实，应以官方文档为准，不作为结论。

**融合与调度专项分析**【推演】：Orion 的 CPU/ANE 分工本质上是一张多分支 DAG 的静态切分——Transformer 前后向在 ANE，损失、优化器、分类器反向在 CPU，数据经 IOSurface 零拷贝交换。它给我们的直接启示有三点。其一，融合断点由"算子可表达性"决定（concat、32K 通道卷积、gather 不在 MIL），而不是只由性能决定；编译器需要一张禁用表并在断点处保证输出命名与尺寸满足绑定规则。其二，行级 Tile 的最小高度（约束 #4 的 16）与片上 SRAM 预算（32 MB）共同决定 Tile 的可行区间，SRAM 标注 pass 应从"告警"升级为"参与 Tile 决策"。其三，分支共享数据的生命周期问题在 Orion 中体现为临时目录的所有权移交——两个程序对象共享同一个目录，必须恰好有一方负责删除；这与我们管理跨算子共享 Buffer 的引用计数是同一类问题。

**把"特征刻画"当作一种方法**【原文，§9 "Implications for other NPUs"】：作者认为表 3 中的多数约束很可能是 ANE 微架构与编译器的产物，而不是 NPU 的本质限制，但"未文档化的限制、静默失败、编译期权重固化"这一模式可能同样存在于其他厂商的 NPU 上，并建议用"通过系统化探测来刻画约束"的方法论研究其他平台。【推演】对我们而言，这意味着面对一颗新的小算力 NPU 时，第一步不是急着写算子，而是像 Orion 的 161 项工程任务那样，用最小程序逐条探测：哪些算子被拒、最小张量尺寸、多输入/输出的绑定规则、程序标识是否依赖权重字节、编译次数上限、派发开销与深图利用率曲线。这些探测结果直接决定编译器的约束表、Tile 规划器的下限与融合断点的选择。

**建模思路**【推演】：若把"每个算子放 CPU 还是 NPU、相邻算子是否融合、Tile 取多高"形式化为决策，固定参数为各算子在两类设备上的耗时、派发开销、片内 Buffer 容量、最小 Tile 高度；状态为（已调度算子集合、活跃张量及其位置、Buffer 占用）；约束为依赖合法、Buffer 不超限、禁止组合不融合、Tile 高度下限；目标 A 为端到端延迟最小，目标 B 为 CPU 与 NPU 之间的搬运字节最小。小图可穷举，大图可用 frontier 方法加剪枝，但需明确剪枝后的最优性边界。Orion 本身没有做这种联合优化，它的分工是手工设定的，这也是一个可改进之处。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 在目标 NPU 上建立基线：测单个 1×1 卷积、单个 matmul、以及 1/4/16/64 算子链的耗时；测派发开销与片上 Buffer 容量拐点 | 厂商参考数据 | 单算子耗时、派发开销、Buffer 超限后的性能降幅 | 三次重复偏差 <5% |
| E1 | 最小机制：实现 SRAM/Buffer 标注 pass 与约束校验 pass，在一个含 concat、小尺寸输出、conv+bias 的子图上验证能全部在编译期拦截 | 无 pass 的基线编译器 | 拦截率、误报率 | 已知违规 100% 被拦截，合法图无误报 |
| E2 | 多分支子图：在含多输出的融合 kernel 上验证"等大填充 + 确定性命名"策略；在不同 Tile 高度（含最小高度以下的尾块）上验证正确性 | 手工绑定 | 正确性、填充开销、尾块耗时 | 输出与参考逐元素一致 |
| E3 | 整网：对目标 ViT/CNN 网络按 Buffer 预算选融合断点，并验证"权重即输入"的开关对切换延迟的影响 | 原始编译器方案 | 端到端延迟、派发次数、片内峰值、重编译次数 | 延迟达标且正确性一致 |

- **E0 细节**：输入 Shape 取推理常用的 $1\times C\times H\times W$ 一档；变量仅算子链长度与工作集大小；预期算子链越长、每次派发摊薄越多。失败判据：深图没有收益——排查算子间是否存在隐式同步。
- **E1 细节**：输入为 10 个手工构造的违规子图与 10 个合法子图；预期全部正确分类。失败判据：出现运行期才暴露的错误——补充约束表。
- **E2 细节**：输入为 2–4 个输出的融合 kernel，输出尺寸各异；预期填充后绑定正确。失败判据：输出错位——检查绑定顺序是否按名称排序。
- **E3 细节**：采样 3 个典型网络；预期融合后派发次数下降一个数量级以上。失败判据：片内峰值超限导致回退——缩小融合范围。

**模块与接口**【推演】：`PassBufferBudget(graph, buffer_bytes)`、`PassConstraintCheck(graph, constraint_table)`、`PassUniformOutputs(graph)`、`PassConstToInput(graph, node_list)`。优先级：P0 为约束校验与输出统一；P1 为 Buffer 预算参与 Tile 决策；P2 为常量提升为输入。一天内可验证的是 E1；需要长期投入的是 E3 的联合调度。

## 14. 论文总结与知识卡片

**一句话思想**：闭源 NPU 的"编译后派发 + 权重固化"不是不可逾越的——只要程序身份与数据分离，就能绕过编译器更新权重；只要把会变的部分变成输入，就能避免重编译。

**核心问题**：如何在不经过 CoreML 的情况下直接在 ANE 上稳定地推理与训练 LLM。

**关键公式**：$T_{\mathrm{step}}=T_{\mathrm{cmp}}+N_{\mathrm{wb}}\,t_{\mathrm{update}}$，其中全量编译 $t_{\mathrm{update}}=t_{\mathrm{desc}}+t_{\mathrm{cc}}+t_{\mathrm{id}}\approx70$ ms，增量重载 $t_{\mathrm{update}}=t_{\mathrm{rl}}\approx8$ ms；LoRA $Y=XW_{\mathrm{base}}+\alpha(XA)B$（式 1）；钳位 $\hat x=\mathrm{clamp}(x,\pm65504)$（式 2）。

**核心算法**：卸载 → 改写 BLOBFILE → 重载（算法 1）。

**收益机制**：每步重编译 4,200 → 494 ms，整步 3.8×；消除 119 次编译上限与进程重启。

**局限性**：ANE 解码慢于 CPU；私有 API；仅 M4 Max；增量编译仍占 36.8%；LoRA 未端到端；论文内部多处数字不一致。

**工程迁移价值**：一张可直接对照的约束清单（禁止算子、最小尺寸、多输出绑定、片上预算、派发开销），以及"程序身份与数据分离"这一设计原则。

**下一步实验**：E1 约束校验 pass；验证目标平台的程序标识是否依赖权重字节。

**可迁移设计原则**：
1. **把运行期静默错误变成编译期检查**。适用：硬件存在大量"不报错但给错数据"的行为。不适用：行为本身未被记录的新平台——此时先做特征刻画。
2. **程序身份与数据分离**。适用：需要频繁更新权重的编译型加速器。不适用：运行时把数据字节纳入程序标识的平台。
3. **会变的量做成输入，不变的量留给编译器**。适用：变化部分远小于不变部分（如低秩适配器）。不适用：输入数量或尺寸约束使 I/O 开销超过重编译节省时。
4. **用深图摊薄派发开销，但以片上预算为界**。适用：派发开销相对计算不可忽略的小算力 NPU。不适用：单个算子已超出片上预算、必须切分的情形。
5. **加速比要和基线一起报**。Orion 的 170 tok/s 只有与 CPU 的 283 tok/s 并列才有意义。

## 15. 学习效果测试

**概念选择题**
1. 增量编译之所以可行，关键在于什么？A. ANE 支持运行时修改权重；B. 程序身份由 MIL 文本与权重字典的键决定，与权重字节无关；C. `ANECCompile()` 被并行化；D. BLOBFILE 被缓存到 SRAM。
2. 以下哪条约束会在不报错的情况下产生错误数据？A. #1 concat 被拒；B. #9 MIL 须为 NSData*；C. #19 多输入按字母序绑定；D. #11 权重字典不能为 nil。
3. 为什么 Orion 把 Adam 与 $\nabla W$ 放在 CPU 上？A. CPU 的 sgemm 更快；B. ANE 上权重不可变且部分算子不可表达；C. 为了节省 IOSurface；D. 为了利用 GCD。

**公式与数值推导题**
4. 若某模型有 24 个带权 kernel，$t_{\mathrm{desc}}=3$ ms、$t_{\mathrm{cc}}=50$ ms、$t_{\mathrm{id}}=30$ ms、$t_{\mathrm{rl}}=9$ ms，计算每步节省的时间；若每步计算 600 ms，整步加速比是多少？
5. 对 $d=512$、$r=4$、$S=16$，计算 LoRA 分支相对基座的乘加比例，以及一对适配器的 fp16 字节数。

**算法执行题**
6. 写出 `orion_program_reload_weights` 对一个 kernel 的三步操作及各自的失败后果。
7. 若新旧程序共享同一临时目录而未做所有权移交，下一次重载会发生什么？说明原因。

**工程设计题**
8. 你要为一个闭源 NPU 的编译器增加"权重即输入"开关。说明需要修改图 IR 的哪些部分、输入绑定要满足哪些约束、如何评估其开销。
9. 设计一个片上 Buffer 预算 pass：输入是什么、如何估算工作集、超限时给出什么建议、如何验证估算准确性。

**反例分析题**
10. 某平台的程序标识把权重字节的哈希也纳入计算。在此平台上增量编译会发生什么？请提出两种替代方案并说明各自的代价。

## 16. 后续阅读建议

**前置论文与资料**：
- Hu et al. LoRA: Low-Rank Adaptation of Large Language Models（ICLR）——式 1 的来源。
- Eldan & Li. TinyStories（arXiv:2305.07759）——训练数据集。
- Hollemans. Everything we know about the Apple Neural Engine（hollance/neural-engine）——布局与算子偏好的早期总结。
- maderix. Inside the M4 Apple Neural Engine（两篇 Substack 文章）与 maderix/ANE 仓库——私有 API 调用顺序与硬件测量。

**直接相关论文**：
- Xu et al. Characterizing and Optimizing AI Inference on Mobile NPUs（MobiSys）——Android 侧 NPU 的类似"未文档化约束"。
- Park et al. NPU-bench（IISWC）——系统化 NPU 基准方法。
- Shao et al. On-device Training of Large Language Models: A Survey（arXiv:2407.15390）——端侧训练现状。
- Dao et al. FlashAttention（NeurIPS）——对比 GPU 上可自定义 kernel 与 ANE 上固定指令集的差别。

**后续改进方向**【推演】：内存内权重修补；把 LoRA 接入完整推理流水线并量化 I/O 开销；学习率调度与下游任务评估；在其他 Apple Silicon 与其他厂商 NPU 上复现约束清单。

**阅读顺序**：Hollemans → maderix → 本文 → LoRA → NPU-bench。先建立对 ANE 的直觉，再读本文的约束与增量编译，最后把方法迁移到其他平台。

## 17. 参考资料

- 原文：[arXiv:2603.06728](https://arxiv.org/abs/2603.06728)
- 代码：[github.com/mechramc/Orion](https://github.com/mechramc/Orion)（MIT）；本文核对了 `compiler/pipeline.c`、`core/ane_runtime.m`、`core/lora_adapter.m` 的关键函数
- Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR.
- Eldan & Li. TinyStories. [arXiv:2305.07759](https://arxiv.org/abs/2305.07759)
- Hollemans. Everything we know about the Apple Neural Engine. [github.com/hollance/neural-engine](https://github.com/hollance/neural-engine)
- maderix. Apple Neural Engine: Low-level Access and Benchmarking Tools. [github.com/maderix/ANE](https://github.com/maderix/ANE)
- Dao et al. FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness. NeurIPS.
- Chen et al. TVM: An Automated End-to-End Optimizing Compiler for Deep Learning. OSDI.
- Chen et al. MLC-LLM: Universal LLM Deployment Engine with ML Compilation. arXiv:2312.04527.
- Shao et al. On-device Training of Large Language Models: A Survey. [arXiv:2407.15390](https://arxiv.org/abs/2407.15390)
- Park et al. NPU-bench: A Comprehensive Benchmark Suite for Neural Processing Units. IISWC.
- Xu et al. Characterizing and Optimizing AI Inference on Mobile NPUs. MobiSys.

<!-- 事实核对记录：覆盖 arXiv:2603.06728v1 HTML 全文（2026-12-23 抓取），无附录。源码核对限于目录树与三个文件的定向检索，未通读。核对项：4,200/494 = 8.50；5,108/1,345 = 3.80；4,200/5,108 = 82.2%（原文 83.9%）；494/1,345 = 36.7%（原文 36.8%）；v2.0 损失终值 8.9（§7.4）对 9.6（图 7）；派发开销 0.095 ms（表 1）对 0.03 ms（图 10）；IOSurface 往返 2.3 ms/次（图 6）与每 token 5.76 ms 不相容；缓存命中编译开销 11 ms（§4.2）对 70 ms/kernel（§5.3）；约束来源计数：表 3 标 O 的有 15 条，正文称 14 条新发现、6 条先前记录但只列出 5 个编号；"12 个静态 SDPA 反向 kernel，每层 6 个"暗示 2 层；约束 #4 的 49 KB 与示例 24,576 字节关系未说明；约束 #16 与表 11 分类器前向在 ANE 上的表述待确认；预填充缓存后 165 tok/s 低于解码 170 tok/s 未解释。§6 手算中的 t_cc = 37 ms 为拟合实测 70 ms 所取，标注为推导。 -->
