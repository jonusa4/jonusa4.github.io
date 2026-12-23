---
title: AI Infra 论文精读（18）：QUAD——把 LoRA 权重当作运行时输入，一个模型服务多任务
date: 2026-12-23 17:30:00
categories: [论文精读, LLM on NPU]
tags: [论文精读, ai-infra-papers, AI-Infra, LLM, NPU, 端侧, LoRA, 量化, 推理]
math: true
mermaid: true
---

> 论文：Quantization with Unified Adaptive Distillation to enable multi-LoRA based one-for-all Generative Vision Models on edge（Sowmya Vajrala、Aakash Parmar（共同一作）、Prasanna R、Sravanth Kodavanti、Manjunath Arveti、Srinivas Soumitri Miriyala、Ashok Senapati / Samsung Research Institute Bangalore，arXiv 2026-03）· [arXiv:2603.29535](https://arxiv.org/abs/2603.29535) · 代码：论文未给出公开代码链接 · 本文约 12400 字，阅读约 50 分钟。覆盖范围：arXiv 全文 v1（正文 §1–§6、式 1–8、图 1–7、表 1–5；该版本无附录）。HTML 版未标注会议或期刊，本文不写会议信息。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | Quantization with Unified Adaptive Distillation to enable multi-LoRA based one-for-all Generative Vision Models on edge |
| 作者与机构 | Sowmya Vajrala*、Aakash Parmar*、Prasanna R、Sravanth Kodavanti、Manjunath Arveti、Srinivas Soumitri Miriyala、Ashok Senapati（*同等贡献）；Samsung Research Institute Bangalore，印度【原文，作者栏】 |
| 发表时间、会议或期刊 | arXiv:2603.29535v1 [cs.CV]，2026-03-31；CC BY 4.0；未标注会议或期刊 |
| 原文与官方代码链接 | [arXiv:2603.29535](https://arxiv.org/abs/2603.29535)；论文未给出代码仓库 |
| 研究领域 | 端侧生成式视觉模型部署、LoRA 多任务适配、量化感知训练、移动 NPU 运行时 |
| 研究对象及硬件平台 | 以 Stable Diffusion 1.5 结构为基础的潜在扩散模型（基础模型 1.1B 与 0.7B 两种规模）；手机与平板 NPU：Qualcomm 与 LSI（Exynos）版本的 Galaxy S25、MediaTek 的 Galaxy Tab S11【原文，表 2、表 3、§4】 |
| 阅读难度与前置知识 | 中等。需要：LoRA 的基本公式、仿射量化的 scale/zero-point 概念、潜在扩散模型的编码器–U-Net–解码器结构、ONNX 与厂商工具链的基本流程 |
| 复现条件 | 中偏高。论文没有公开代码；QUAD 的知识蒸馏微调需要全精度教师模型、QuantSim 工具与各任务的 LoRA；部署部分依赖厂商 NPU 工具链与特定机型 |

**一句话总结**：QUAD 把每个任务的 LoRA 矩阵从"编译进模型的常量"改成"运行时绑定的输入张量"，让多个生成任务共享同一份编译好的基础模型图；为了让这些独立训练的 LoRA 能塞进同一组固定的量化参数，再用"选最敏感的 LoRA 定锚 + 知识蒸馏微调"把它们对齐到一套共享的量化配置。

**原来有什么问题？** 手机上的生成式 AI 功能（对象移除、提示引导的风格变换等）各自用一个 LoRA 适配同一个基础模型，而现有部署流程为每个"LoRA + 基础模型"组合编译一个二进制，导致存储冗余、切换任务要重新加载整张图【原文，摘要、§1】。**作者发现了什么？** 各 LoRA 独立量化后得到的 scale 与 zero-point 不同，与 NPU 要求"固定量化参数的静态图"冲突，这是无法共享一张图的根本原因【原文，§1、§3.3】。**提出了什么？** 三个互相配合的部分：（i）把 LoRA 当输入的图改写（式 3）；（ii）QUAD 量化感知蒸馏，使所有 LoRA 与基座共享量化参数（式 4–8）；（iii）含图运行时、LoRA 加载器与调度器的轻量推理栈【原文，§3.2–§3.4】。**效果如何？** 在两种规模的基础模型、三类芯片上完成部署；论文称内存最多降 6×、延迟最多改善 4×；对象移除任务的量化模型与服务器全精度模型相比 FID 5.5287、SSIM 0.94、PSNR 33.04【原文，摘要、表 1–3】。**有哪些限制？** "6×"是 10 个 LoRA 的外推而非实测，"4×"在正文中找不到对应数据，正文只给出双任务"节省约 1.5 秒"；没有公开代码；消融只在两个任务上做【原文，§4，详见 §10】。

**全文阅读地图**：§1 用图 1 说明"每个 LoRA 编一个二进制"的问题 → §2 相关工作 → §3.1 定义 LVM 与多 LoRA 适配（式 1–2）→ §3.2 把 LoRA 改成输入并只编译一次（式 3）→ §3.3 QUAD：共享量化参数、敏感度评分 QSS（式 8）、蒸馏微调（式 4–7）→ §3.4 编译部署与运行时 → §4 在三类芯片上的精度与端侧 KPI → §5 混合精度消融。这篇论文篇幅短、公式少，但它的价值在于把"权重固化"这一编译约束与"量化参数固化"这一更强的约束放在同一个框架里解决。

## 3. 背景知识与技术演进

### 3.1 技术演进脉络

**第一代：每个任务一个模型。** 早期手机上的图像编辑功能各自训练、各自部署一个小模型。当时这样做是因为任务少、模型小，直接部署最简单。代价是每增加一个功能就多一份存储与一套部署流程。

**第二代：LoRA 参数高效适配。** LoRA 冻结基座，只训练低秩增量 $W+\alpha AB$，让"一个基座 + 多个适配器"成为可能【原文，§2 引用 Hu et al.】。在云端，推理框架可以在加载时把 LoRA 合并进权重，或者为每个适配器保留一份合并后的权重。其流程是"训练 LoRA → 合并 → 部署"，复杂度随任务数线性增长，但云端不在意。

**第三代：把扩散模型搬上手机。** MobileDiffusion 等工作降低扩散推理成本；QLoRA、QA-LoRA 让量化下的微调更省内存【原文，§2】。这些工作解决了"单个模型能否在手机上跑"的问题，但默认图是静态的、适配器是固定的。

**瓶颈出现在多任务。** 当一个应用需要多个 LoRA 时，移动端部署流程通常为每个"LoRA + 基座"组合编译一个二进制并附带一份基座副本【原文，摘要】。若各 LoRA 独立量化，量化参数又各不相同，连"一张图换权重"都做不到。

**为什么移动端的二进制会带一份基座副本？**【推演】与服务器框架不同，手机 NPU 的部署单元是"编译产物 + 权重文件"：权重在转换阶段被写进厂商格式并绑定到图中的常量节点，运行时按文件加载。把 LoRA 合并进 $W$ 再编译，产物的权重文件自然包含完整的 $W+\alpha AB$；每合并一个 LoRA 就得到一份新的权重文件。服务器上的多 LoRA 服务可以把基座放在显存里、按请求切换或叠加适配器，是因为它们的图是动态框架（如 PyTorch）在运行时解释执行的；移动端的静态编译图没有这种"改常量"的能力，这正是本文要把 LoRA 挪到输入侧的原因。

**本文的位置。** QUAD 处在"参数高效适配"与"端侧静态编译"的交汇点：它不训练新的基座，也不发明新的量化格式，而是改写图的接口（LoRA 变输入）并改造训练流程（蒸馏对齐量化参数），使多任务共享一张编译图成为可能。

### 3.2 关键前置概念

**潜在扩散模型（LDM）。** 定义：由编码器 $E$、去噪 U-Net $U$ 和解码器 $D$ 组成，在潜在空间中对加噪的编码 $z_t=E(x)+\epsilon_t$ 去噪，再解码为 $\hat x=D(U(z_t,c))$，$c$ 是文本或图像条件【原文，式 1】。直观理解：先压缩再处理，分辨率低了，计算量随之下降。LoRA 适配器插在 U-Net 的 Transformer 与卷积块中【原文，§3.1】。

**LoRA。** 定义：对线性层 $W\in\mathbb{R}^{d_{out}\times d_{in}}$ 学习 $A\in\mathbb{R}^{d_{out}\times r}$、$B\in\mathbb{R}^{r\times d_{in}}$，$W_{\mathrm{LoRA}}=W+\alpha AB$，$r\ll\min(d_{out},d_{in})$【原文，式 2】。最小例子：$d_{out}=d_{in}=768$、$r=8$ 时，增量的参数量是 $2\times768\times8=12{,}288$，仅为 $W$ 的 $589{,}824$ 个参数的约 2.1%。

**仿射量化。** 定义：用 scale $s$ 与 zero-point $z$ 把实数张量映射到整数网格【原文，式 4–7】。直观理解：用一把固定刻度的尺子去量所有权重。它与本文的关系：NPU 上的量化节点在编译时就固定了 $(s,z)$，所以运行时换进来的 LoRA 必须能用同一把尺子量。

**静态图与权重固化。** 定义：编译后的图把常量（权重、量化参数）固定下来，运行时只能改输入。本文把 LoRA 从"常量"挪到"输入"，正是对这一约束的直接回应。

**量化感知蒸馏。** 定义：用全精度模型做教师、带模拟量化的学生模型做输出重建，使学生在量化后仍逼近教师【原文，§3.3】。本文用它把 LoRA 的分布"拉"到共享的量化参数下。

**QuantSim（量化模拟）。** 定义：在浮点模型中插入"量化–反量化"伪节点，用给定的 $(s,z)$ 模拟硬件上的 INT8/INT16 计算，但梯度仍可回传【原文，§3.3 提到 "quantization simulation (QuantSim) model"】。直观理解：先在训练框架里"预演"量化带来的舍入，再据此调整参数。最小例子：权重 0.3 在 $s=0.005906$ 下被模拟为 $0.3024$，反向传播时梯度穿过伪节点（通常按直通估计处理）。它与本文的关系：QUAD 的蒸馏就是在 QuantSim 中把锚 LoRA 的编码强加给其他 LoRA。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 每任务一个模型 | 各自训练、各自部署 | 简单 | 存储与维护成本随任务线性增长 | 多任务共享一个基座 |
| 合并 LoRA 后各自编译 | 推理前把 $\alpha AB$ 合入 $W$ | 图最简单、无额外算子 | 每个任务一份基座副本；切换要重新加载整图 | LoRA 变输入，只编译一次 |
| 云端多 LoRA 服务（合并或热切换权重） | 运行时改权重或复制权重 | 灵活 | 依赖可变的权重内存，不适合静态编译的 NPU | 在静态图内用输入槽实现切换 |
| QLoRA / QA-LoRA | 量化下的参数高效微调 | 微调省内存 | 面向训练，不解决多 LoRA 共享一张图 | 把量化参数共享作为训练目标 |
| MobileDiffusion | 降低扩散模型推理成本 | 手机可跑 | 默认单任务静态图 | 在其之上解决多任务 |

## 4. 问题定义与瓶颈分析

### 4.1 形式化问题

**输入**：预训练扩散基座（$E$、$U$、$D$）与一组任务 LoRA $\{(A_i,B_i)\}$；部署目标为移动 NPU。**输出**：单一编译产物与运行时切换机制。**目标**（原文三条）【原文，§1】：（i）多个 LoRA 共享量化参数；（ii）运行时注入 LoRA，不产生多个任务二进制与多张图；（iii）低比特下保持生成质量。**硬约束**：NPU 的量化算子要求固定的 scale/zero-point；图的输入形状在编译时固定。**评价指标**：与服务器 FP32 输出相比的 FID、LPIPS、SSIM、PSNR、余弦相似度等；端侧的 ROM、峰值 RAM、各阶段耗时与端到端延迟【原文，§4】。

**假设**：（i）各任务的 LoRA 可以在不大损精度的前提下微调到共享量化参数；（ii）所有 LoRA 使用相同的秩 $r$ 与插入位置，这样输入槽的形状才一致；（iii）基座在量化后仍可作为共同底座。论文没有明说（ii），但从"占位输入"的设计可以推出。

### 4.2 根因与表象

**表象**：多任务部署时 ROM 膨胀、切换任务慢。**根因一**：LoRA 被当作编译期常量。**根因二**：各 LoRA 独立量化后的参数不同，即使把 LoRA 改成输入，固定的量化节点也无法正确处理来自另一个任务的张量【原文，§1、§3.3】。

**表象**：把激活降到 INT8 时质量骤降（W8A8 的 FID 599.07 对 W8A16 的 12.23）【原文，表 4】。**根因**【推演】：扩散 U-Net 的激活动态范围随时间步变化很大，INT8 激活难以覆盖；论文只报告了现象，未分析原因。

### 4.3 最小定量例子：为什么"独立量化"阻止共享图

【推演】设基座的某个线性层在任务 1 与任务 2 下分别有 LoRA 矩阵 $A_1,B_1$ 与 $A_2,B_2$。图里为 $A$、$B$ 留了两个输入槽，槽后面跟着固定的量化节点。若 $|A_1|$ 的最大值为 0.3 而 $|A_2|$ 的最大值为 0.03，按式 4 的对称 INT8 量化，二者的 scale 分别约为 $0.3/127$ 与 $0.03/127$，相差 10 倍。用任务 1 的 scale 去量任务 2 的 $A_2$，最大值只映射到约 12.7 个量化级，大部分信息被舍入抹掉；用任务 2 的 scale 去量 $A_1$，则会溢出后被截断。这就是论文所说的"每个 LoRA 需要不同的量化参数，与单一静态图不兼容"。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：LoRA 变输入解决的是"图的复制"，QUAD 解决的是"量化参数的分裂"。两者缺一不可：没有前者，图有多个；没有后者，一张图装不下多个适配器。</div>

## 5. 核心洞察与创新点

### 5.1 创新一：LoRA 作为输入的单图多任务

**观察到什么？** 基座在所有任务中不变，变的只是低秩部分。**为什么可利用？** 静态图虽然不能改常量，但可以改输入。**改变了哪一步？** 把"合并 $\alpha AB$ 到 $W$ 再编译"改为"为每个 LoRA 层暴露 $A$、$B$ 两个输入节点，编译一次，运行时按任务绑定"【原文，§3.2】。**收益来源**：减少存储（一份基座）、减少切换开销（不重载基座）、提高可维护性（LoRA 可 OTA 更新）。**代价**：每层多两次矩阵乘法；输入槽的数量等于 LoRA 层数的两倍；适配器必须与槽的形状和量化参数匹配。**去掉会怎样？** 退回每任务一份二进制。

### 5.2 创新二：QUAD——共享量化参数的蒸馏对齐

**观察到什么？** LoRA 之间彼此独立训练，分布各异。**改变了哪一步？** 在量化之前插入一步"选锚 + 蒸馏"：用 QSS（式 8）找出最敏感的 LoRA，以它的量化参数为固定参数，把其余 LoRA 在 QuantSim 中蒸馏到这套参数下；若所有 LoRA 同等敏感，则退回到按合并后的权重分布计算全局参数【原文，§3.3】。**收益**：一张图一套参数。**代价**：需要对每个非锚 LoRA 做一次蒸馏微调；共享的 scale 若由大幅度张量决定，会让小幅度的 LoRA 损失分辨率（§6 手算将展示这一点）。

### 5.3 创新三：部署栈

**内容**：ONNX 导出 → 厂商 IR 转换（线性层映射为卷积、多头注意力拆成独立头、卷积加激活静态融合、加入 LoRA 占位输入、插入量化节点）→ 图优化（scale 折叠、常量折叠、死代码消除）→ 运行时（图运行时、LoRA 加载器、调度器）【原文，§3.4】。这是工程集成贡献，单项技术都是已有的，组合起来服务于"单图多任务"。

**哪些是真正的新思想？**【推演】"LoRA 即输入"在服务端多 LoRA 系统中已有先例（Punica、S-LoRA 等把适配器与请求绑定），本文的新意在于把它放到**静态编译 + 固定量化参数**的移动 NPU 约束下，并用量化感知蒸馏解决适配器与固定参数的兼容问题。QSS 选锚是一个简单而实用的启发式。

### 5.4 新旧方案数据流对照

```text
 传统：每个任务一个二进制                        QUAD：一张图服务多任务
 ────────────────────────────────                ──────────────────────────────────────────
 任务 1：合并 W+αA₁B₁ → 编译图 G₁（含基座副本）    基座 W（冻结，编译一次）+ 每层两个输入槽 A、B
 任务 2：合并 W+αA₂B₂ → 编译图 G₂（含基座副本）         │
      │                                              ▼
      ▼                                        y = Wx + α·A(Bx)        （式 3）
 切换任务：卸载 G₁，从存储加载 G₂，重新初始化            │
      │                                        量化节点使用 QUAD 得到的共享 (s, z)
      ▼                                              │
 ROM ≈ N ×（基座 + LoRA）                       运行时：LoRA 加载器把 Aᵢ、Bᵢ 缓冲绑定到输入槽
                                                 │
                                                 ▼
                                           ROM ≈ 基座 + N × LoRA；切换 = 重新绑定
```

【推导，据 §3.2 与图 1、图 2 整理】

**图 A（§5）：QUAD 的整体机制——离线"图改写 → 敏感度分析 → 选锚 → 蒸馏 → 导出编译"，运行时"加载 LoRA 缓冲 → 逐槽绑定 → 执行同一张图"**

```mermaid
graph TD
  subgraph OFF["离线流程（一次性）"]
    BASE["基座 W（冻结，1.1B）+ 各任务 LoRA A_i、B_i"] --> RW["① 图改写<br/>每个 LoRA 层把常量 A_i、B_i 换成输入节点<br/>y = Wx + α·A(Bx)，共 2K 个输入槽"]
    RW --> QSS["② 敏感度分析<br/>对每个 LoRA 做量化扰动，算输出散度 QSS（式 8）"]
    QSS --> ANCHOR{"③ 选锚：QSS 最大者？"}
    ANCHOR -->|"是：取最敏感的 LoRA"| SHARED["共享量化参数 (s, z)<br/>= 锚 LoRA 的编码"]
    ANCHOR -->|"同等敏感"| SHARED2["按合并后的权重分布计算<br/>（Unified-LoRA 回退）"]
    SHARED --> DIST["④ 蒸馏微调非锚 LoRA<br/>QuantSim 中用锚编码量化，教师为全精度模型<br/>只更新 A_i、B_i"]
    SHARED2 --> DIST
    DIST --> EXP["⑤ ONNX 导出 → 厂商 IR 转换<br/>线性→卷积 · 多头注意力拆头 · 卷积+激活融合<br/>加入 LoRA 占位输入 · 插入量化节点"]
    EXP --> OPT["⑥ 图优化<br/>scale 折叠 · 常量折叠 · 死代码消除"]
    OPT --> BIN["⑦ 厂商工具链编译<br/>一个 NPU 可执行产物 + 各任务 LoRA 文件"]
  end
  subgraph RT["运行时（手机 NPU）"]
    LOAD["LoRA 加载器：把任务 i 的 A_i、B_i 读入 RAM 缓冲<br/>支持缓存与后台预加载"] --> BIND["按槽名绑定到 2K 个输入槽<br/>只是指针与形状校验"]
    BIND --> RUN["执行同一张图<br/>基座常驻，无重编译、无基座重载"]
  end
  BIN --> LOAD
  BIND -.->|"切换任务 = 重新绑定"| LOAD
  classDef off fill:#e3f2fd,stroke:#1565c0,color:#000;
  classDef q fill:#ffe082,stroke:#f9a825,color:#000;
  classDef rt fill:#c8e6c9,stroke:#2e7d32,color:#000;
  classDef dec fill:#ef9a9a,stroke:#c62828,color:#000;
  class BASE,RW,QSS,EXP,OPT,BIN off;
  class SHARED,SHARED2,DIST q;
  class LOAD,BIND,RUN rt;
  class ANCHOR dec;
```

看这张图要抓住的一点：编译产物只有一份（蓝框 + 绿框里的"同一张图"），所有任务相关的信息都在两个地方——黄框的共享量化参数 $(s,z)$ 和运行时绑定到输入槽的 $A_i,B_i$。QUAD（选锚 + 蒸馏）存在的唯一理由，是让不同任务的 LoRA 能在同一套固定量化参数下工作。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 维度/单位 | 取值范围 | 是否决策变量 |
|---|---|---|---|---|
| $W$ | 基座线性层权重 | $d_{out}\times d_{in}$，实数 | 冻结 | 否 |
| $A_i,B_i$ | 任务 $i$ 的 LoRA 矩阵 | $d_{out}\times r$，$r\times d_{in}$ | 实数 | 是（蒸馏微调的对象） |
| $\alpha$ | LoRA 缩放 | 标量 | — | 否 |
| $r$ | 秩 | 正整数 | 远小于 $d$ | 是（编译时固定） |
| $s,z$ | 量化 scale 与 zero-point | 实数 / 整数 | 由式 4–5 决定 | 是（锚 LoRA 的参数被选为共享值） |
| $q_{\max},q_{\min}$ | 量化整数上下界 | 整数 | INT8 为 127/−128 | 否 |
| $Q(\cdot)$ | 量化–反量化算子 | — | — | 否 |
| $QSS_i$ | 任务 $i$ 的量化敏感度得分 | 无量纲 | 越小越不敏感 | 否（用于选锚） |

### 6.2 式 2 与式 3：合并与不合并

**合并形式**【原文，式 2】：$W_{\mathrm{LoRA}}=W+\alpha AB$。**输入形式**【原文，式 3】：$y=Wx+\alpha A(Bx)$。**二者在实数域等价**，差别在于计算顺序：合并后是一次矩阵乘，不合并是三次（$Wx$、$Bx$、$A(\cdot)$）。计算量【推导】：合并为 $d_{out}\,d_{in}$ 次乘加；不合并为 $d_{out}\,d_{in}+r\,d_{in}+r\,d_{out}$，增量为 $(r/d_{out}+r/d_{in})$ 的比例，$r=8$、$d=768$ 时约 2.1%。**在量化域二者不再等价**，这正是本节要推导的误差。

### 6.3 量化下的误差分解

**目标**：比较"先合并再量化"与"分别量化再在图中相加"的误差。**出发点**【推导】：记量化–反量化算子为 $Q(T)=s\cdot\mathrm{clip}(\mathrm{round}(T/s)+z,\cdot)-s\,z$（常规写法，见 6.5 节关于原文式 6 的注释）。分别量化时，图计算的是 $Q(W)x+\alpha\,Q(A)\,(Q(B)\,x)$，其权重域误差为

$$E_{\mathrm{sep}}=\big\|Q(W)+\alpha\,Q(A)\,Q(B)-(W+\alpha AB)\big\|.$$

把 $Q(W)=W+\Delta W$、$Q(A)=A+\Delta A$、$Q(B)=B+\Delta B$ 代入并展开：

$$Q(W)+\alpha Q(A)Q(B)-(W+\alpha AB)=\Delta W+\alpha\,\Delta A\,B+\alpha\,A\,\Delta B+\alpha\,\Delta A\,\Delta B.$$

**每一项的含义**：$\Delta W$ 是基座自身的量化误差，两种方案都有；$\alpha\Delta A\,B$ 与 $\alpha A\Delta B$ 是 LoRA 矩阵的量化误差经另一个因子放大后的一次项；$\alpha\Delta A\Delta B$ 是二次项，量级为两份舍入误差之积，通常可忽略。**与合并方案的比较**：合并方案的误差只有 $\|Q(W+\alpha AB)-(W+\alpha AB)\|$，即把合并后的权重当作一个张量量化，不存在 LoRA 误差被放大的问题。**结论**：分别量化必然引入额外的一次项，误差大小取决于 $\Delta A$、$\Delta B$，而它们又由共享 scale 决定——这就是 QUAD 要用蒸馏把 $A$、$B$ 的分布"对齐"到共享参数的原因。

### 6.4 手算：$B@A$ 合并与直接量化的误差

【推演，数值自造；采用逐张量对称 INT8 量化与四舍五入】取 $d_{out}=d_{in}=2$，$r=1$，$\alpha=1$：

$$W=[\,0.50, -0.25; 0.10, 0.75\,],\quad A=[\,0.20; -0.30\,],\quad B=[\,0.40, 0.60\,],$$

其中方括号内以分号分隔各行，$W$ 是 $2\times2$ 矩阵，$A$ 是 $2\times1$ 列向量，$B$ 是 $1\times2$ 行向量。

**第一步：合并。** $AB=[\,0.20\times0.40, 0.20\times0.60; -0.30\times0.40, -0.30\times0.60\,]=[\,0.08, 0.12; -0.12, -0.18\,]$，于是 $W'=W+AB=[\,0.58, -0.13; -0.02, 0.57\,]$。

**第二步：方案甲，合并后直接量化。** $\max|W'|=0.58$，$s'=0.58/127=0.004567$。量化：$0.58/s'=127$，$-0.13/s'=-28.47\to-28$，$-0.02/s'=-4.38\to-4$，$0.57/s'=124.81\to125$。反量化：$0.5800$、$-0.1279$、$-0.0183$、$0.5709$。误差：$0$、$+0.0021$、$+0.0017$、$+0.0009$；最大绝对误差 $0.0021$。

**第三步：方案乙，分别量化（各自 scale）。** $s_W=0.75/127=0.005906$，$Q(W)=[\,0.5020, -0.2480; 0.1004, 0.7500\,]$；$s_A=0.30/127=0.002362$，$Q(A)=[\,0.2008; -0.3000\,]$；$s_B=0.60/127=0.004724$，$Q(B)=[\,0.4016, 0.6000\,]$。于是 $Q(A)Q(B)=[\,0.0806, 0.1205; -0.1205, -0.1800\,]$，重构的 $W'$ 为 $[\,0.5826, -0.1276; -0.0201, 0.5700\,]$；误差 $+0.0026$、$+0.0024$、$-0.0001$、$0$；最大绝对误差 $0.0026$。

**第四步：方案丙，共享 scale（QUAD 的设定）。** $W$、$A$、$B$ 共用一个 scale，取三者最大绝对值 $0.75$，$s=0.005906$。$Q(W)$ 同上；$Q(A)=[\,0.2008; -0.3012\,]$（$-0.30/s=-50.8\to-51$）；$Q(B)=[\,0.4016, 0.6024\,]$（$0.60/s=101.6\to102$）。$Q(A)Q(B)=[\,0.0806, 0.1210; -0.1210, -0.1814\,]$，重构的 $W'$ 为 $[\,0.5826, -0.1271; -0.0206, 0.5686\,]$；误差 $+0.0026$、$+0.0029$、$-0.0006$、$-0.0014$；最大绝对误差 $0.0029$。

**第五步：换到输出域看。** 取 $x=[1,\,1]^{\mathsf T}$，真实输出 $W'x=[0.45,\,0.55]^{\mathsf T}$。方案甲输出 $[0.4521,\,0.5526]$，误差 $[0.0021,\,0.0026]$；方案乙 $[0.4550,\,0.5499]$，误差 $[0.0050,\,-0.0001]$；方案丙 $[0.4555,\,0.5480]$，误差 $[0.0055,\,-0.0020]$。

**解读**：（i）合并后直接量化的误差最小，因为它只需对一个张量做一次舍入；（ii）分别量化时，$A$ 或 $B$ 的舍入误差会被另一个因子放大后再叠加，误差约为合并方案的 1.2–2.4 倍；（iii）共享 scale 让小幅度的 $A$、$B$ 只能用到量化范围的一部分（本例中 $B$ 的 0.60 本可独占 127 级，共享后只占 102 级），误差进一步上升。这个例子说明了 QUAD 的必要性——共享参数必然带来额外误差，需要蒸馏把它压回去；也暗示了一个论文未做的替代方案：$W$、$A$、$B$ 各自保留 scale，但**同一槽位跨任务共享**（见 §11）。

**补充：方案丁，"按槽位共享"的对照**【推演】。若只要求 $A$、$B$ 跨任务共享参数、但不与 $W$ 共享，则 $A$、$B$ 的 scale 取二者最大绝对值 $0.60/127=0.004724$，$W$ 仍用 $0.005906$。此时 $Q(A)=[\,0.1985; -0.3024\,]$，$Q(B)$ 同方案乙，$Q(A)Q(B)=[\,0.0797, 0.1191; -0.1214, -0.1814\,]$，重构的 $W'$ 为 $[\,0.5817, -0.1290; -0.0210, 0.5686\,]$，误差 $+0.0017$、$+0.0010$、$-0.0010$、$-0.0014$，最大绝对误差 $0.0017$，反而低于方案乙与方案丙。这个结果依赖具体的数值（本例中几处舍入误差恰好相互抵消），不能作为一般结论；它只说明"与基座共享 scale"并非唯一选择，论文没有报告这一变体的对照。

<div class="f18-figC">
<style>
.f18-figC{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f18-figC .f18-title{font-weight:bold;color:#222;margin-bottom:4px;}
.f18-figC .f18-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f18-figC .f18-sw{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #999;}
.f18-figC .f18-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:8px;}
.f18-figC .f18-card{border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;background:#fff;}
.f18-figC .f18-card b{display:block;font-size:13px;color:#222;margin-bottom:4px;}
.f18-figC .f18-card .f18-f{font-size:12px;color:#222;margin-bottom:4px;}
.f18-figC .f18-card .f18-r{font-size:12px;color:#333;margin-top:4px;}
.f18-figC .f18-grid{display:inline-grid;grid-template-columns:repeat(2,110px);gap:3px;}
.f18-figC .f18-cell{height:44px;font-size:11px;line-height:1.3;text-align:center;border:1px solid #bbb;background:#eceff1;color:#222;padding-top:3px;}
.f18-figC .f18-cell b{display:block;font-size:12px;margin:0;}
.f18-figC .f18-cell.e0{background:#c8e6c9;border-color:#2e7d32;}
.f18-figC .f18-cell.e1{background:#fff9c4;border-color:#f9a825;}
.f18-figC .f18-cell.e2{background:#ffe082;border-color:#f9a825;}
.f18-figC .f18-cell.e3{background:#ef9a9a;border-color:#c62828;}
.f18-figC .f18-card.best{border-color:#2e7d32;background:#f1f8f1;}
.f18-figC .f18-sub{font-weight:bold;font-size:12px;color:#222;margin:10px 0 4px;}
.f18-figC .f18-bar{display:flex;align-items:center;gap:8px;font-size:12px;margin:3px 0;}
.f18-figC .f18-bar .lab{width:300px;flex:none;color:#222;}
.f18-figC .f18-track{position:relative;width:200px;height:16px;background:#eceff1;border:1px solid #999;flex:none;}
.f18-figC .f18-fill{position:absolute;left:0;top:0;height:100%;background:#ffe0b2;border-right:1px solid #ef6c00;}
.f18-figC .f18-fill.shared{background:#ef9a9a;border-right-color:#c62828;}
.f18-figC .f18-note{font-size:12px;color:#333;margin-top:8px;}
.f18-figC .f18-out{font-size:12px;color:#222;margin-top:4px;}
.f18-figC .f18-out span{display:inline-block;padding:2px 6px;border:1px solid #bbb;border-radius:3px;margin:2px 4px 2px 0;background:#fff;}
</style>
<div class="f18-title">图 C（§6.4）：B@A 合并与直接量化的误差手推——同一个 W′ 在三种量化方案下的重构值与逐元素误差（逐张量对称 INT8，四舍五入）</div>
<div class="f18-legend">每格上行为重构后的权重值，下行为误差（重构 − 真值）。<span class="f18-sw" style="background:#c8e6c9;border-color:#2e7d32;"></span>误差 = 0<span class="f18-sw" style="background:#fff9c4;border-color:#f9a825;"></span>&lt; 0.002<span class="f18-sw" style="background:#ffe082;border-color:#f9a825;"></span>0.002 – 0.0025<span class="f18-sw" style="background:#ef9a9a;border-color:#c62828;"></span>≥ 0.0025</div>
<div class="f18-cards">
<div class="f18-card"><b>第 1 步 · 合并（真值）</b>
<div class="f18-f">A = [0.20; −0.30]，B = [0.40, 0.60]，r = 1，α = 1</div>
<div class="f18-f">AB = [0.08, 0.12; −0.12, −0.18]</div>
<div class="f18-f">W′ = W + AB，W = [0.50, −0.25; 0.10, 0.75]</div>
<div class="f18-grid"><div class="f18-cell"><b>0.58</b>真值</div><div class="f18-cell"><b>−0.13</b>真值</div><div class="f18-cell"><b>−0.02</b>真值</div><div class="f18-cell"><b>0.57</b>真值</div></div>
<div class="f18-r">后续三种方案都要把这四个数还原出来</div></div>
<div class="f18-card best"><b>方案甲 · 合并后直接量化</b>
<div class="f18-f">max abs(W′) = 0.58 → s′ = 0.58 / 127 = 0.004567</div>
<div class="f18-f">整数：[127, −28; −4, 125]</div>
<div class="f18-grid"><div class="f18-cell e0"><b>0.5800</b>0</div><div class="f18-cell e2"><b>−0.1279</b>+0.0021</div><div class="f18-cell e1"><b>−0.0183</b>+0.0017</div><div class="f18-cell e1"><b>0.5709</b>+0.0009</div></div>
<div class="f18-r">最大绝对误差 0.0021（一次舍入）</div></div>
<div class="f18-card"><b>方案乙 · 分别量化，各自 scale</b>
<div class="f18-f">s_W = 0.75 / 127 = 0.005906；s_A = 0.30 / 127 = 0.002362；s_B = 0.60 / 127 = 0.004724</div>
<div class="f18-f">Q(A)Q(B) = [0.0806, 0.1205; −0.1205, −0.1800]，加到 Q(W) 上</div>
<div class="f18-grid"><div class="f18-cell e3"><b>0.5826</b>+0.0026</div><div class="f18-cell e2"><b>−0.1276</b>+0.0024</div><div class="f18-cell e1"><b>−0.0201</b>−0.0001</div><div class="f18-cell e0"><b>0.5700</b>0</div></div>
<div class="f18-r">最大绝对误差 0.0026：ΔA·B 与 A·ΔB 两个一次项叠加</div></div>
<div class="f18-card"><b>方案丙 · 共享 scale（QUAD 的设定）</b>
<div class="f18-f">W、A、B 共用 s = 0.75 / 127 = 0.005906</div>
<div class="f18-f">Q(A) = [0.2008; −0.3012]（−51 级）；Q(B) = [0.4016, 0.6024]（102 级）</div>
<div class="f18-f">Q(A)Q(B) = [0.0806, 0.1210; −0.1210, −0.1814]</div>
<div class="f18-grid"><div class="f18-cell e3"><b>0.5826</b>+0.0026</div><div class="f18-cell e3"><b>−0.1271</b>+0.0029</div><div class="f18-cell e1"><b>−0.0206</b>−0.0006</div><div class="f18-cell e1"><b>0.5686</b>−0.0014</div></div>
<div class="f18-r">最大绝对误差 0.0029：小幅度张量只能用到量化范围的一部分</div></div>
</div>
<div class="f18-sub">第 5 步 · 换到输出域看：x = [1, 1]ᵀ，真实输出 W′x = [0.45, 0.55]</div>
<div class="f18-out"><span>方案甲 → [0.4521, 0.5526]，误差 [0.0021, 0.0026]</span><span>方案乙 → [0.4550, 0.5499]，误差 [0.0050, −0.0001]</span><span>方案丙 → [0.4555, 0.5480]，误差 [0.0055, −0.0020]</span></div>
<div class="f18-sub">共享 scale 让 A、B 用到的量化级数变少（INT8 满量程 127 级）</div>
<div class="f18-bar"><span class="lab">方案乙 · A 的 0.30 独占 scale</span><span class="f18-track"><span class="f18-fill" style="width:100%;"></span></span><span>127 级</span></div>
<div class="f18-bar"><span class="lab">方案丙 · A 与 W 共享 scale（max 0.75）</span><span class="f18-track"><span class="f18-fill shared" style="width:40%;"></span></span><span>51 级</span></div>
<div class="f18-bar"><span class="lab">方案乙 · B 的 0.60 独占 scale</span><span class="f18-track"><span class="f18-fill" style="width:100%;"></span></span><span>127 级</span></div>
<div class="f18-bar"><span class="lab">方案丙 · B 与 W 共享 scale（max 0.75）</span><span class="f18-track"><span class="f18-fill shared" style="width:80%;"></span></span><span>102 级</span></div>
<div class="f18-note">看这张图要抓住的一点：合并后量化只付一次舍入代价（最大误差 0.0021）；把 LoRA 拆成输入分别量化，要额外支付"LoRA 舍入误差 × 另一因子"的一次项（0.0026）；再与基座共享 scale 后，B 的 0.60 本可独占 127 级、共享后只占 102 级，误差升到 0.0029。这就是 QUAD 必须用蒸馏把非锚 LoRA "压回"锚编码的原因——误差约为合并方案的 1.2–2.4 倍。</div>
</div>

### 6.5 关于原文式 4–7 的注释

【原文，照录】$s=(T_{\max}-T_{\min})/(q_{\max}-q_{\min})$（式 4）；$z=\lfloor(T_{\min}/s)-q_{\min}\rfloor$（式 5）；$\hat T=\mathrm{clip}(\lfloor(T-z)/s\rfloor,q_{\min},q_{\max})$（式 6）；$T\sim s\cdot\hat T+z$（式 7）。

【推导】常规的仿射量化写法是 $\hat T=\mathrm{clip}(\mathrm{round}(T/s)+z,\,q_{\min},\,q_{\max})$，反量化为 $T\approx s\,(\hat T-z)$。与原文相比有三处不同：（i）式 6 把 $z$ 从实数 $T$ 中减去再除以 $s$，而常规写法是在量化后的整数上加 $z$；（ii）式 6 用向下取整而不是四舍五入，向下取整会引入系统性偏置；（iii）式 7 把 $z$ 直接加在 $s\hat T$ 上，而 $z$ 是整数域的偏移，常规写法应先减再乘 $s$。按式 5 的定义，对称 INT8 下 $T_{\min}=-T_{\max}$、$s=T_{\max}/127$ 时 $z=\lfloor-127\rfloor+128=1$，若按式 6、式 7 字面计算，量化与反量化并不互逆。本文推测原意是常规写法，§6.4 的手算采用常规写法；实际实现以厂商工具链为准。

### 6.6 式 8：量化敏感度得分与选锚

**公式**【原文，式 8】：$QSS=\mathbb{E}_x\,[D(f(x;w)\,\|\,f(x;\tilde w))]$，$D$ 为某种散度（例如 Jensen–Shannon），$w$ 与 $\tilde w$ 分别为 LoRA 与其量化版本。**含义**：QSS 越大，量化造成的输出偏移越大。**选锚规则**：取 QSS 最大的 LoRA 的量化参数作为固定参数【原文，§3.3】。**为什么选最敏感的？**【推导】最敏感的 LoRA 对 scale 的选择最挑剔，用它的参数作为共享值能保证它本身不受损；其余 LoRA 的参数原本更"宽松"，被拉到锚的参数下后损失有望通过蒸馏弥补。**边界**：若锚的动态范围远大于其他 LoRA，其他 LoRA 的分辨率会显著下降（§6.4 的方案丙）；论文的回退策略是当所有 LoRA 同等敏感时改用合并分布的全局参数。

### 6.7 蒸馏损失

【原文未明确说明】论文没有给出损失公式，只说明"全精度网络做教师、量化模型做学生，最小化教师与学生输出之间的重建损失，并与原 LVM 训练目标相结合"【原文，§3.3】。按此描述可写为【推导】：

$$\mathcal L=\mathcal L_{\mathrm{LVM}}(x;\theta_{\mathrm{student}})+\lambda\,\mathbb E_x\big[\big\|f_{\mathrm{FP}}(x;W,A_i,B_i)-f_{\mathrm{QuantSim}}(x;Q(W),\tilde A_i,\tilde B_i)\big\|\big],$$

其中 $\theta_{\mathrm{student}}$ 只包含被微调的 LoRA 参数 $\tilde A_i,\tilde B_i$，$Q(\cdot)$ 使用来自锚 LoRA 的 PTQ 编码，$\lambda$ 与范数形式论文未给出。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：合并后量化只付一次舍入代价；把 LoRA 拆成输入分别量化，要额外支付"LoRA 舍入误差 × 另一因子"的一次项。共享 scale 会放大这项代价，所以需要蒸馏来补偿。</div>

## 7. 算法执行流程

### 7.1 离线流程：从独立 LoRA 到可共享的编译产物

| 步骤 | 输入 | 输出 | 关键操作 | 开销 |
|---|---|---|---|---|
| ① 图改写 | 训练好的基座与各任务 LoRA | 带 LoRA 输入槽的模型 | 每个 LoRA 层把常量 $A_i,B_i$ 替换为输入节点，计算改为式 3 | 一次性 |
| ② 敏感度分析 | 各 LoRA、校准数据 | 每个任务的 QSS | 对每个 LoRA 做量化扰动，测输出散度（式 8） | 与 LoRA 数量成正比 |
| ③ 选锚 | QSS 表 | 共享的 $(s,z)$ | 取 QSS 最大者；若同等敏感则用合并分布 | 可忽略 |
| ④ 蒸馏微调 | 非锚 LoRA、教师 | 对齐后的 LoRA | QuantSim 中用锚的编码量化，最小化 §6.7 的损失 | 每个非锚 LoRA 一次微调 |
| ⑤ 导出与转换 | 改写后的模型 | 厂商 IR | ONNX 导出；线性→卷积；多头注意力拆头；卷积+激活融合；加入 LoRA 占位输入；插入量化节点【原文，§3.4】 | 一次性 |
| ⑥ 图优化 | 厂商 IR | 优化后的 IR | scale 折叠、常量折叠、死代码消除（例如删除回退 LoRA 路径）【原文，§3.4】 | 一次性 |
| ⑦ 编译部署 | IR | NPU 可执行产物 | 厂商工具链编译；随包附带各任务的 LoRA 文件 | 一次性 |

**伪代码**【推导，据 §3.2–§3.4 整理】：

```text
# offline
model = rewrite_lora_as_inputs(base, lora_layers, rank=r)      # y = Wx + alpha*A(Bx)
qss = {i: E_x D(f(x; A_i,B_i) || f(x; Q(A_i),Q(B_i))) for i in tasks}   # Eq.8
anchor = argmax(qss)  (or unified params over merged distribution if tied)
s_shared, z_shared = encoding_of(anchor)
for i in tasks, i != anchor:
    A_i, B_i = distill(student=QuantSim(model, i, s_shared, z_shared), teacher=FP(model, i))
onnx = export(model); ir = vendor_convert(onnx, lora_placeholders, s_shared, z_shared)
ir = scale_fold(const_fold(dce(ir))); binary = vendor_compile(ir)

# runtime
runtime.load(binary); loader.preload(lora_files)               # RAM buffers
def switch(task):
    for slot in lora_slots: runtime.bind_input(slot, loader.buffer(task, slot))
    # no recompilation, no reloading of the base model
```

### 7.2 图改写细节：哪些权重变成输入，形状如何参数化

【推导，据式 3 与 §3.4】以 U-Net 中一个被 LoRA 增强的线性层为例，改写前后的图如下：

```text
 改写前（每个任务一张图）                         改写后（所有任务一张图）
 ──────────────────────────────                 ────────────────────────────────────────
 常量 W ──┐                                     输入 x ──────────────────────────────┐
 常量 Aᵢ ─┤                                     输入 B_slot（shape [r, d_in]）──┐     │
 常量 Bᵢ ─┤                                     输入 A_slot（shape [d_out, r]）│     │
          ▼                                     │                           ▼     │
   W' = W + α·AᵢBᵢ（常量折叠）                   │                      Bx     │
          │                                     │                           │     │
 输入 x ──► matmul ──► y                         │                     matmul(A, Bx) │
                                                  │                           │     │
                                                  └──────────────► scale α ──►(+) ◄─┘ matmul(W, x)
                                                                                        │
                                                                                        ▼
                                                                                        y
```

- **变为输入的张量**：每个 LoRA 层的 $A$ 与 $B$，共 $2K$ 个输入（$K$ 为 LoRA 层数）；基座 $W$ 与缩放 $\alpha$ 仍是常量。
- **形状参数化**：$A$ 的形状为 $[d_{out},r]$，$B$ 为 $[r,d_{in}]$，$d_{out}$、$d_{in}$ 由层决定，$r$ 在编译时固定为所有任务共用的秩。因此换入的 LoRA 必须与槽位一一对应、秩相同；不同秩的 LoRA 无法共用这张图。
- **量化节点的位置**：每个 LoRA 输入槽之后紧跟反量化/量化节点，其 $(s,z)$ 来自 QUAD；scale 折叠会把可合并的 scale 并入相邻层的权重或偏置【原文，§3.4】。
- **运行时绑定**：LoRA 文件以缓冲形式驻留 RAM，通过轻量 API 绑定到模型输入【原文，§3.2、§3.4】。

<div class="f18-figB">
<style>
.f18-figB{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f18-figB .f18-title{font-weight:bold;color:#222;margin-bottom:4px;}
.f18-figB .f18-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f18-figB .f18-sw{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #999;}
.f18-figB .f18-cols{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px;}
.f18-figB .f18-col{border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;background:#fff;}
.f18-figB .f18-colh{font-weight:bold;font-size:12px;color:#222;margin-bottom:6px;}
.f18-figB .f18-node{border:1px solid #999;border-radius:4px;padding:4px 8px;font-size:12px;background:#eceff1;color:#222;margin:3px 0;}
.f18-figB .f18-node.const{background:#e3f2fd;border-color:#1565c0;}
.f18-figB .f18-node.input{background:#ffe082;border-color:#f9a825;font-weight:bold;}
.f18-figB .f18-node.q{background:#fff;border:1px dashed #c62828;color:#c62828;}
.f18-figB .f18-node.op{background:#c8e6c9;border-color:#2e7d32;}
.f18-figB .f18-node.out{background:#c8e6c9;border-color:#2e7d32;font-weight:bold;}
.f18-figB .f18-varrow{font-size:12px;color:#555;text-align:center;margin:1px 0;}
.f18-figB .f18-row2{display:grid;grid-template-columns:1fr 1.2fr;gap:8px;}
.f18-figB .f18-path{border:1px dashed #bbb;border-radius:4px;padding:4px;}
.f18-figB .f18-side{font-size:12px;color:#333;margin-top:6px;border-top:1px dashed #ccc;padding-top:5px;}
.f18-figB .f18-note{font-size:12px;color:#333;margin-top:8px;}
</style>
<div class="f18-title">图 B（§7.2）：LoRA-as-runtime-input 的图改写——一个 LoRA 层在改写前（左）与改写后（右）的节点、常量与输入槽</div>
<div class="f18-legend"><span class="f18-sw" style="background:#e3f2fd;border-color:#1565c0;"></span>编译进图的常量<span class="f18-sw" style="background:#ffe082;border-color:#f9a825;"></span>运行时输入槽（LoRA 缓冲绑定到这里）<span class="f18-sw" style="background:#fff;border:1px dashed #c62828;"></span>量化节点（s, z 来自 QUAD）<span class="f18-sw" style="background:#c8e6c9;border-color:#2e7d32;"></span>算子 / 输出<span class="f18-sw" style="background:#eceff1;border-color:#999;"></span>普通输入</div>
<div class="f18-cols">
<div class="f18-col">
<div class="f18-colh">改写前：每个任务一张图（i = 1, 2, …），LoRA 被折叠进常量</div>
<div class="f18-node const">常量 W · shape [d_out, d_in]（基座副本）</div>
<div class="f18-node const">常量 A_i · shape [d_out, r]</div>
<div class="f18-node const">常量 B_i · shape [r, d_in]</div>
<div class="f18-varrow">↓ 编译期常量折叠</div>
<div class="f18-node const">W′ = W + α·A_iB_i · 常量 [d_out, d_in]</div>
<div class="f18-node">输入 x · [d_in]</div>
<div class="f18-varrow">↓ 一次 matmul</div>
<div class="f18-node op">matmul(W′, x)</div>
<div class="f18-varrow">↓</div>
<div class="f18-node out">y · [d_out]</div>
<div class="f18-side">切换任务 = 换一张图 G_i（内含整份基座副本）：卸载当前图、从存储加载新图、重新初始化；ROM ≈ N ×（基座 + LoRA）</div>
</div>
<div class="f18-col">
<div class="f18-colh">改写后：所有任务一张图，W 与 α 仍是常量，A、B 变成输入</div>
<div class="f18-row2">
<div class="f18-path">
<div class="f18-node input">输入 x · [d_in]</div>
<div class="f18-varrow">↓</div>
<div class="f18-node const">常量 W · [d_out, d_in]</div>
<div class="f18-varrow">↓ matmul</div>
<div class="f18-node op">Wx · [d_out]</div>
</div>
<div class="f18-path">
<div class="f18-node input">输入 B_slot · [r, d_in]</div>
<div class="f18-node q">反量化 / 量化节点 · (s, z) 来自 QUAD</div>
<div class="f18-varrow">↓ Bx = B·x · [r]</div>
<div class="f18-node input">输入 A_slot · [d_out, r]</div>
<div class="f18-node q">反量化 / 量化节点 · (s, z) 来自 QUAD</div>
<div class="f18-varrow">↓ A·(Bx) · [d_out]，再 × α（常量）</div>
<div class="f18-node op">α·A(Bx) · [d_out]</div>
</div>
</div>
<div class="f18-varrow">↓ 两路相加 (+)</div>
<div class="f18-node out">y = Wx + α·A(Bx) · [d_out]</div>
<div class="f18-side">形状参数化：d_out、d_in 由所在层决定，r 在编译时对所有任务固定；每个 LoRA 层 2 个输入槽，全图共 2K 个。切换任务 = 把任务 j 的 A_j、B_j 缓冲重新绑定到同一组槽，只做指针与形状校验，不重编译、不重载基座；秩不同的 LoRA 无法绑定到这张图。</div>
</div>
</div>
<div class="f18-note">看这张图要抓住的一点：改写非常机械——删掉"常量折叠"这一步，把 A、B 从常量区搬到输入区，并紧跟一组固定的量化节点；代价是每层多两次矩阵乘（r = 8、d = 768 时约多 2.1% 乘加），换来的是"换任务不换图"。</div>
</div>

### 7.3 最小非平凡例子：一次任务切换的完整手推

【推演，流程据 §3.2、§3.4；设备数据取自表 2 的 Qualcomm GS25 列】设手机上只有一张编译好的图（基座 1.1B，共享 FM ROM 1,375 MB），当前正在运行"提示引导图像变换"（LoRA ROM 119 MB），用户切换到"对象移除"（LoRA ROM 119 MB）。

**第 1 步：应用发起切换。** 调度器收到请求，判断目标任务的 LoRA 缓冲是否已在 RAM。若已预加载，直接进入第 3 步；否则进入第 2 步。

**第 2 步：LoRA 加载器读取文件。** 从 ROM 读入对象移除任务的全部 $A$、$B$ 张量（119 MB），写入 RAM 缓冲。论文提到该栈支持"LoRA 缓存与后台预加载"【原文，§3.4】，所以这一步通常被隐藏在上一个任务执行期间。

**第 3 步：逐槽绑定。** 对图中 $2K$ 个 LoRA 输入槽，按槽名把对象移除任务的对应张量绑定上去。绑定只是指针与形状校验，不触发图的重编译或基座的重载。

**第 4 步：设置任务条件。** 对象移除需要掩码与原图作为条件，采样器为 ED、步数 4（提示引导任务为 OLSS、8 步）【原文，表 2】。这些是普通输入，不属于 LoRA。

**第 5 步：执行同一张图。** VAE 编码 458 ms、U-Net 每步 249 ms、VAE 解码 836 ms，端到端 3,723 ms【原文，表 2】。基座始终驻留，ROM 占用保持 1,375 MB 共享 FM + 119 MB LoRA。

**对照传统方案**：需要卸载当前任务的整张图（基座 + 合并 LoRA，约 1.5 GB），从存储加载另一张图并重新初始化。论文称这一差额在双任务下约为 1.5 秒【原文，§4】。

**状态变化汇总**【推导】：不变的量——编译产物、基座权重、量化节点参数、图的输入输出槽定义；变化的量——$2K$ 个输入槽的绑定、条件输入、采样器与步数；被淘汰的方案——每任务一张图（ROM 随任务数线性增长、切换需重载）。

**图 E′（§7.3）：一次任务切换的时序——从"提示引导图像变换"切到"对象移除"，全程只动输入槽的绑定**

```mermaid
sequenceDiagram
  participant APP as 应用
  participant SCH as 调度器
  participant LDR as LoRA 加载器
  participant RT as 图运行时（同一张编译好的图）
  APP->>SCH: 请求切换到"对象移除"
  SCH->>SCH: 目标任务的 LoRA 缓冲已在 RAM？
  alt 已预加载（后台预加载把读取隐藏在上一个任务执行期间）
    SCH->>RT: 直接进入绑定
  else 未预加载
    SCH->>LDR: 从 ROM 读入该任务全部 A、B 张量（119 MB）到 RAM 缓冲
    LDR-->>SCH: 缓冲就绪
  end
  SCH->>RT: 对 2K 个 LoRA 输入槽逐个 bind_input(slot, buffer)
  Note over RT: 只做指针与形状校验，不重编译，不重载基座
  APP->>RT: 设置任务条件：掩码 + 原图，采样器 ED，4 步
  RT->>RT: 执行同一张图：VAE 编码 458 ms · U-Net 每步 249 ms · VAE 解码 836 ms
  RT-->>APP: 端到端 3,723 ms
```

<div class="f18-figE">
<style>
.f18-figE{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f18-figE .f18-title{font-weight:bold;color:#222;margin-bottom:4px;}
.f18-figE .f18-legend{font-size:12px;color:#444;margin-bottom:8px;}
.f18-figE .f18-sw{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #999;}
.f18-figE .f18-cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;}
.f18-figE .f18-card{border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;background:#fff;}
.f18-figE .f18-card b{display:block;font-size:13px;color:#222;margin-bottom:4px;}
.f18-figE .f18-card span{font-size:12px;color:#222;}
.f18-figE .f18-card.k1{background:#e3f2fd;border-color:#1565c0;}
.f18-figE .f18-card.k2{background:#ffe082;border-color:#f9a825;}
.f18-figE .f18-card.k3{background:#ffe082;border-color:#f9a825;}
.f18-figE .f18-card.k4{background:#eceff1;}
.f18-figE .f18-card.k5{background:#c8e6c9;border-color:#2e7d32;}
.f18-figE .f18-card.old{background:#ef9a9a;border-color:#c62828;}
.f18-figE .f18-sub{font-weight:bold;font-size:12px;color:#222;margin:10px 0 4px;}
.f18-figE .f18-state{display:flex;flex-wrap:wrap;gap:6px;margin-top:4px;}
.f18-figE .f18-state span{display:inline-block;padding:3px 8px;border:1px solid #bbb;border-radius:4px;font-size:12px;background:#fff;color:#222;}
.f18-figE .f18-state span.same{background:#e3f2fd;border-color:#1565c0;}
.f18-figE .f18-state span.chg{background:#ffe082;border-color:#f9a825;}
.f18-figE .f18-state span.out{background:#ef9a9a;border-color:#c62828;}
.f18-figE .f18-note{font-size:12px;color:#333;margin-top:8px;}
</style>
<div class="f18-title">图 E（§7.3）：一次任务切换的逐步卡片——"提示引导图像变换" → "对象移除"（Qualcomm GS25，1.1B 基座）</div>
<div class="f18-legend"><span class="f18-sw" style="background:#e3f2fd;border-color:#1565c0;"></span>调度器判断<span class="f18-sw" style="background:#ffe082;border-color:#f9a825;"></span>LoRA 加载与槽位绑定（唯一与任务有关的操作）<span class="f18-sw" style="background:#c8e6c9;border-color:#2e7d32;"></span>执行同一张图<span class="f18-sw" style="background:#ef9a9a;border-color:#c62828;"></span>被淘汰的传统做法</div>
<div class="f18-cards">
<div class="f18-card k1"><b>第 1 步 · 应用发起切换</b><span>调度器收到"切换到对象移除"的请求，先判断目标任务的 LoRA 缓冲是否已在 RAM：已预加载则直接跳到第 3 步，否则进入第 2 步。</span></div>
<div class="f18-card k2"><b>第 2 步 · LoRA 加载器读取文件</b><span>从 ROM 读入对象移除任务的全部 A、B 张量（119 MB），写入 RAM 缓冲。论文提到该栈支持 LoRA 缓存与后台预加载，所以这一步通常被隐藏在上一个任务执行期间。</span></div>
<div class="f18-card k3"><b>第 3 步 · 逐槽绑定</b><span>对图中 2K 个 LoRA 输入槽，按槽名把对象移除任务的对应张量绑定上去。绑定只是指针与形状校验，不触发图的重编译，也不重载基座。</span></div>
<div class="f18-card k4"><b>第 4 步 · 设置任务条件</b><span>对象移除需要掩码与原图作为条件，采样器为 ED、步数 4（提示引导任务为 OLSS、8 步）。这些是普通输入，不属于 LoRA。</span></div>
<div class="f18-card k5"><b>第 5 步 · 执行同一张图</b><span>VAE 编码 458 ms、U-Net 每步 249 ms、VAE 解码 836 ms，端到端 3,723 ms。基座始终驻留：ROM 保持 1,375 MB 共享 FM + 119 MB LoRA。</span></div>
<div class="f18-card old"><b>对照 · 传统"每任务一张图"</b><span>需要卸载当前任务的整张图（基座 + 合并 LoRA，约 1.5 GB），从存储加载另一张图并重新初始化。论文称这一差额在双任务下约为 1.5 秒。</span></div>
</div>
<div class="f18-sub">切换前后的状态</div>
<div class="f18-state"><span class="same">不变：编译产物与基座权重</span><span class="same">不变：量化节点参数 (s, z)</span><span class="same">不变：图的输入 / 输出槽定义</span><span class="chg">变化：2K 个输入槽的绑定</span><span class="chg">变化：条件输入、采样器与步数</span><span class="out">被淘汰：每任务一张图（ROM 随任务数线性增长，切换需重载）</span></div>
<div class="f18-note">看这张图要抓住的一点：切换的全部"任务相关"工作只有第 2、3 步——搬运 119 MB 的 LoRA 并改 2K 次绑定；基座 1,375 MB 从头到尾不动。这正是单图多任务相对"每任务一张图"省时间与省 ROM 的来源。</div>
</div>

### 7.4 离线 QUAD 流程手推：两个 LoRA 的选锚与蒸馏

【推演，QSS 数值与损失数值自造；流程据 §3.3；任务与表 1 的设置一致】设只有两个任务：任务 1 为提示引导图像变换，任务 2 为对象移除。

- **敏感度分析**：对每个任务，在 QuantSim 中用其自身的 PTQ 编码量化 LoRA，与全精度输出比较散度，得到 $QSS_1=0.41$、$QSS_2=0.17$（数值自造）。任务 1 更敏感，被选为锚；共享编码 $(s,z)$ 取任务 1 的 LoRA 编码。论文的实验描述与此一致：提示引导图像变换任务依据 QSS 得分被视为主任务，对象移除 LoRA 的量化编码用 QUAD 策略进行微调【原文，§4】。
- **若两者同等敏感**：按合并后的权重分布计算全局编码（论文称为 Unified-LoRA 回退）【原文，§3.3】。
- **蒸馏任务 2 的 LoRA**：构建"基座 + 任务 2 LoRA"的 QuantSim 学生，其中 LoRA 的量化节点改用任务 1 的编码；教师是同结构的 FP32 模型。固定基座，只更新任务 2 的 $A_2,B_2$，最小化 §6.7 的损失。迭代若干轮后，$A_2,B_2$ 的分布已适应锚编码，量化后的输出逼近教师。
- **结果检查**：对象移除任务在设备上相对服务器 FP32 的 FID 为 5.5287、SSIM 0.94【原文，表 1】。论文没有给出蒸馏前（直接套用锚编码）的对照值，因此无法从论文数据判断蒸馏贡献了多少。

**被淘汰的方案**：对任务 2 单独保留一套编码——这会让图里出现两组量化节点，需要两张图，与"单图多任务"的目标冲突。

## 8. 深入工程实现

论文没有公开代码，以下九维表只包含原文明确写出的内容；"待确认"列为本文的标注建议，不代表论文实现。

| 维度 | 论文说明 | 待确认【推演】 |
|---|---|---|
| 数据布局 | 线性层映射为卷积；多头注意力拆成独立头【原文，§3.4】 | LoRA 张量在 RAM 中的布局（$[d_{out},r]$ 还是转置）与卷积权重的对应关系未说明 |
| 循环结构 | 扩散采样循环（OLSS/LCM/ED，8 或 4 步），每步执行同一张 U-Net 图【原文，表 2】 | LoRA 绑定是在采样循环外一次完成还是每步重复，未说明 |
| 内存层次 | 共享 FM ROM 1,125–1,375 MB（1.1B）或 844 MB（0.7B）；LoRA ROM 31–134 MB；峰值 RAM 1.2–2.3 GB【原文，表 2、表 3】 | 片上 Buffer 的占用与 LoRA 张量是否需要搬到片内未说明 |
| 数据搬运 | LoRA 以缓冲形式流式加载并绑定到输入【原文，§3.2】 | 切换时的搬运字节与带宽未量化 |
| 数据复用 | 单一基座在所有任务间复用；调度器优化线程与内存复用【原文，§3.4】 | 是否支持多个 LoRA 同时生效（多任务叠加）未说明 |
| 调度 | 运行时含图运行时、LoRA 加载器、调度器三部分；支持 LoRA 缓存与后台预加载【原文，§3.4】 | 预加载与前台推理的资源争用策略未说明 |
| 并行 | 多头注意力拆为独立头以引入固有并行性【原文，§3.4】 | CPU/NPU 分工未说明 |
| 编译实现 | ONNX → 厂商 IR；静态融合卷积+激活；LoRA 占位输入；插入量化节点；scale 折叠、常量折叠、死代码消除【原文，§3.4】 | 哪些厂商工具链、哪些算子被融合，未说明 |
| 正确性 | 与服务器 FP32 输出比对：对象移除 FID 5.5287、LPIPS 0.12、SSIM 0.94、PSNR 33.04；提示引导 $sim_d$ 0.9428、$sim_{image}$ 0.881【原文，表 1】 | 数值一致性测试（逐层比对）未报告 |

**关于源码**：论文未提供官方仓库，本节不给出任何文件路径。若自行实现，建议的最小接口为：`rewrite_lora_as_inputs(graph, slots)`、`qss_score(lora, calib_data)`、`distill_to_encoding(lora, s, z, teacher)`、`bind_input(slot, buffer)`、`switch_task(task_id)`。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：LoRA 变输入的图改写非常机械——每个 LoRA 层两个占位输入、三次矩阵乘、一组固定量化节点；真正需要设计的是离线的"选锚 + 蒸馏"和运行时的"预加载 + 绑定"。</div>

## 9. 性能模型与收益来源

### 9.1 存储模型

【推导】设基座编译后占 $M_{\mathrm{FM}}$，每个 LoRA 占 $M_{\mathrm{LoRA}}$，任务数为 $N$。传统方案 $M_{\mathrm{trad}}\approx N\,(M_{\mathrm{FM}}+M_{\mathrm{LoRA}})$；本文方案 $M_{\mathrm{ours}}\approx M_{\mathrm{FM}}+N\,M_{\mathrm{LoRA}}$。加速比（存储）$=\frac{N\,(M_{\mathrm{FM}}+M_{\mathrm{LoRA}})}{M_{\mathrm{FM}}+N\,M_{\mathrm{LoRA}}}$。当 $M_{\mathrm{FM}}\gg M_{\mathrm{LoRA}}$ 时趋近 $N$；当 $N$ 小时远小于 $N$。代入论文的外推参数 $M_{\mathrm{FM}}=1.4$ GB、$M_{\mathrm{LoRA}}=0.12$ GB、$N=10$：$M_{\mathrm{trad}}=15.2$ GB，$M_{\mathrm{ours}}=2.6$ GB，比值 $5.8\times$，即论文所说的"约 6×"【原文，§4】。若 $N=2$：$M_{\mathrm{trad}}=3.04$ GB，$M_{\mathrm{ours}}=1.64$ GB，只有 $1.85\times$。**这说明 6× 是任务数外推的结果，不是实测。**

### 9.2 延迟模型

【推导】传统方案的切换延迟 $T_{\mathrm{switch}}^{\mathrm{trad}}\approx$ 卸载当前图 + 从存储读取 $M_{\mathrm{FM}}+M_{\mathrm{LoRA}}$ + 重新初始化；本文方案 $T_{\mathrm{switch}}^{\mathrm{ours}}\approx$ 读取 $M_{\mathrm{LoRA}}$（若未预加载）+ $2K$ 次绑定。按表 2 的数据，基座约 1.4 GB、LoRA 约 0.12 GB，读取量相差约 12 倍。论文给出的实测差额是双任务下约 1.5 秒【原文，§4】，但没有给出两种方案的绝对切换时间，也没有给出对应的端到端延迟表。

**单次推理的额外开销**：每个 LoRA 层多两次矩阵乘（$Bx$ 与 $A(\cdot)$），按 §6.2 约增加 2.1% 的乘加（$r=8$、$d=768$）；另有 $2K$ 次输入绑定。论文没有单独报告这一开销【原文未明确说明】。

**LoRA 有多大？**【推演】表 2 中提示引导任务的 LoRA ROM 为 119 MB（Qualcomm）。按论文所述 LoRA 权重以 INT16 存储，这相当于约 6,000 万个参数，约为 1.1B 基座的 5%；即便如此，它仍只有基座的约 9%，这正是"切换时只搬运 LoRA"能省时间的原因。论文没有给出秩 $r$ 与被适配的层数，无法进一步核对这一数字。

**LoRA 分支带来的计算增量**【推演】：若 LoRA 参数量约为基座的 5%，按 §6.2 的分析，每个带 LoRA 的线性层多出的乘加约为基座的 2%–5%（取决于秩与层宽），U-Net 每步的耗时相应增加同样的比例。以 Qualcomm GS25 上每步 250 ms 估算，增量约在 5–13 ms 之间。论文没有单独拆出这一项，但这个量级说明"不合并"的代价很小，远小于切换任务时重载基座的代价。

**切换时的 DDR 搬运**【推演】：按 119 MB 与 1.4 GB 估算，传统方案的切换搬运量约为本文方案的 12 倍。若只看顺序读取，在数十 GB/s 的手机内存带宽下二者都不需要 1.5 秒，因此论文报告的 1.5 秒节省中，大部分很可能来自图重新初始化与运行时重载，而不是单纯的带宽；这一点需要实测拆分。

### 9.3 端侧 KPI 的结构

【原文，表 2、表 3】以 Qualcomm GS25 的提示引导任务为例：VAE 编码 449 ms、U-Net 250 ms、VAE 解码 839 ms、端到端 8,826 ms。【推导】若 U-Net 的 250 ms 是每步耗时，8 步共 2,000 ms，加上 VAE 的 1,288 ms，合计约 3.3 s，与端到端 8.8 s 相差约 5.5 s；LSI 与 MediaTek 上这一差距更大（分别约 7.9 s 与 9.9 s）。论文没有说明端到端时间的构成（文本编码器、图像前处理、调度、CPU 与 NPU 之间的传输等），因此无法用 $T_{\mathrm{compute}}+T_{\mathrm{memory}}$ 的理想模型复现实测值；本节只做结构分析，不把组件之和当作端到端延迟。

<div class="f18-figD">
<style>
.f18-figD{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.f18-figD .f18-title{font-weight:bold;color:#222;margin-bottom:4px;}
.f18-figD .f18-legend{font-size:12px;color:#444;margin-bottom:6px;}
.f18-figD .f18-sw{display:inline-block;width:12px;height:12px;vertical-align:-2px;margin:0 4px 0 10px;border:1px solid #999;}
.f18-figD .f18-note{font-size:12px;color:#333;margin-top:6px;}
.f18-figD svg text{font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Helvetica Neue",Arial,"PingFang SC","Microsoft YaHei",sans-serif;fill:#222;}
</style>
<div class="f18-title">图 D（§9）：ROM 占用模型（按任务数 N 外推）与双任务切换时的读取量——传统"每任务一张图" vs QUAD"单图多任务"</div>
<div class="f18-legend"><span class="f18-sw" style="background:#ef9a9a;border-color:#c62828;"></span>传统方案重复存放的基座副本<span class="f18-sw" style="background:#e3f2fd;border-color:#1565c0;"></span>共享的基座（1.4 GB）<span class="f18-sw" style="background:#ffe082;border-color:#f9a825;"></span>LoRA（每个 0.12 GB）</div>
<svg viewBox="0 0 720 262" style="width:100%;max-width:680px;" xmlns="http://www.w3.org/2000/svg">
<text x="0" y="16" font-size="12" font-weight="bold">ROM 占用（GB，越小越好）：N ×（基座 + LoRA） vs 基座 + N × LoRA</text>
<text x="0" y="42" font-size="11">N = 10 任务 · 传统（外推）</text>
<rect x="170" y="28" width="448" height="20" fill="#ef9a9a" stroke="#c62828"/>
<text x="394" y="42" font-size="11" text-anchor="middle">10 份基座副本 14.0 GB</text>
<rect x="618" y="28" width="38.4" height="20" fill="#ffe082" stroke="#f9a825"/>
<text x="637" y="42" font-size="10" text-anchor="middle">1.2</text>
<text x="661" y="42" font-size="12" font-weight="bold">15.2 GB</text>
<text x="0" y="70" font-size="11">N = 10 任务 · 单图多任务（外推）</text>
<rect x="170" y="56" width="44.8" height="20" fill="#e3f2fd" stroke="#1565c0"/>
<text x="192" y="70" font-size="10" text-anchor="middle">1.4</text>
<rect x="214.8" y="56" width="38.4" height="20" fill="#ffe082" stroke="#f9a825"/>
<text x="234" y="70" font-size="10" text-anchor="middle">1.2</text>
<text x="258" y="70" font-size="12" font-weight="bold">2.6 GB</text>
<text x="330" y="70" font-size="12" font-weight="bold" fill="#c62828">5.8×（论文称"约 6×"）</text>
<text x="0" y="108" font-size="11">N = 2 任务 · 传统</text>
<rect x="170" y="94" width="89.6" height="20" fill="#ef9a9a" stroke="#c62828"/>
<text x="214" y="108" font-size="10" text-anchor="middle">2 份基座 2.8</text>
<rect x="259.6" y="94" width="7.7" height="20" fill="#ffe082" stroke="#f9a825"/>
<text x="272" y="108" font-size="12" font-weight="bold">3.04 GB</text>
<text x="0" y="136" font-size="11">N = 2 任务 · 单图多任务</text>
<rect x="170" y="122" width="44.8" height="20" fill="#e3f2fd" stroke="#1565c0"/>
<text x="192" y="136" font-size="10" text-anchor="middle">1.4</text>
<rect x="214.8" y="122" width="7.7" height="20" fill="#ffe082" stroke="#f9a825"/>
<text x="227" y="136" font-size="12" font-weight="bold">1.64 GB</text>
<text x="330" y="136" font-size="12" font-weight="bold" fill="#c62828">1.85×（任务数少时收益远小于 6×）</text>
<text x="0" y="172" font-size="12" font-weight="bold">双任务切换时要从存储读取的数据量（GB，1.1B 基座）</text>
<text x="0" y="198" font-size="11">传统：卸载整张图，再读入基座 + LoRA</text>
<rect x="170" y="184" width="420" height="18" fill="#ef9a9a" stroke="#c62828"/>
<text x="380" y="197" font-size="11" text-anchor="middle">基座 1.4 GB</text>
<rect x="590" y="184" width="36" height="18" fill="#ffe082" stroke="#f9a825"/>
<text x="631" y="197" font-size="12" font-weight="bold">约 1.5 GB</text>
<text x="0" y="226" font-size="11">单图多任务：只读入目标任务的 LoRA</text>
<rect x="170" y="212" width="36" height="18" fill="#ffe082" stroke="#f9a825"/>
<text x="211" y="226" font-size="12" font-weight="bold">0.12 GB（119 MB）</text>
<text x="330" y="226" font-size="12" font-weight="bold" fill="#c62828">读取量相差约 12 倍</text>
<text x="170" y="250" font-size="11" fill="#333">论文实测：双任务下切换节省约 1.5 秒；未给出两种方案的绝对切换时间</text>
</svg>
<div class="f18-note">看这张图要抓住的一点："内存最多降 6×"是 N = 10 的外推值（15.2 / 2.6 = 5.8），来自 1.4 GB 基座 + 10 个 0.12 GB LoRA 的存储模型，实测只部署了 2 个与 4 个任务、没有分开编译的对照内存数据；N = 2 时只有 1.85×。延迟方面正文唯一的对照是双任务切换节省约 1.5 秒，摘要的"4×"无法从正文数据复现。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| 量化精度（表 1、图 6、图 7） | 量化模型部署于设备（图 7 为 GS25）；FP32 于 x86 服务器 | 服务器 FP32 模型 | 提示引导：$sim_d$ 0.9428、$sim_{image}$ 0.881、结构损失 0.045、自定义 CLIP 分数 0.008；对象移除：FID 5.5287、LPIPS 0.12、SSIM 0.94、PSNR 33.04 | 量化与共享参数后仍保持较高视觉质量 | 未给出量化前 LoRA 在设备上的对照；样本数未说明 |
| 端侧 KPI，双任务 1.1B（表 2） | Qualcomm GS25、LSI GS25、MediaTek Tab S11；提示引导 OLSS 8 步，对象移除 LCM/ED 4 步 | 无（仅报告本方案） | 端到端：Qualcomm 8,826/3,723 ms，LSI 12,456/4,217 ms，MediaTek 15,682/5,528 ms；共享 FM ROM 1,375/1,125/1,177 MB；LoRA ROM 119–134 MB；峰值 RAM 1,229–1,873 MB | 方案可在三类芯片上部署 | 无传统方案的对照列 |
| 端侧 KPI，四任务 0.7B（表 3） | OLSS 8 步；文生图、草图生图、贴纸生成、人像工作室 | 无 | 端到端 1,052–1,874 ms；共享 FM ROM 844 MB；LoRA ROM 77 MB；峰值 RAM 2,019–2,348 MB | 一个基座服务四个任务 | 未说明设备型号 |
| 激活位宽消融（表 4） | GS25；提示引导；U-Net 激活按比例降至 INT8 | W8A16（0:100） | FID 从 12.23（0:100）升至 14.28（80:20）、26.62（90:10）、599.07（100:0）；PSNR 32.71 → 5.44 | W8A16 优于 W8A8 | 非单调（40:60 的 FID 13.05 高于 60:40 的 12.80）；仅一个任务 |
| 混合精度 KPI（表 5） | Tab S11；对象移除 | 0:100 | 初始化 1,156 → 1,097 ms，执行 469 → 405 ms，LoRA ROM 181 → 138 MB；FID 25.88 → 27.11 | 位宽降低换来 KPI 改善但精度下降 | 仅到 30:70；FID 与表 1 的 5.53 相差很大 |

### 10.1 头条数字核对

- **"内存最多降 6×"**【原文，摘要、§4、§6】：来自"1.4 GB 模型 + 10 个 120 MB LoRA，分开编译需 15 GB，本方法 2.6 GB"的外推【推导核对：$15.2/2.6=5.8$】。实测只有 2 个与 4 个任务的部署，没有分开编译的对照内存数据。**引用时应注明这是 10 个 LoRA 的推算值。**
- **"延迟改善最多 4×"**【原文，摘要、§1】：正文唯一的延迟对照是"即使只有 2 个用例，相比每图切换方案节省约 1.5 秒"【原文，§4】。论文没有给出任一方案的绝对切换延迟或端到端对照，4× 无法从正文数据复现。按表 2 的端到端 3.7–15.7 s 计算，1.5 秒只相当于 1.1–1.7 倍；若 4× 指的是切换或初始化时间，论文未说明。【假设】4× 可能来自未列出的某组切换时间测量。
- **"减少 ROM 1.5 倍"**【原文，§5】：把 LoRA 权重从 INT16 改为 INT8 理论上应减半；1.5 倍与直觉不符，可能因为 LoRA ROM 中包含其他内容。论文未解释。

### 10.2 公平性与口径

- **精度对照的基线是服务器 FP32**，不是"设备上独立量化的 LoRA"。因此表 1 证明的是"QUAD 之后质量仍接近 FP32"，不能证明"共享量化参数比独立量化参数更好"；后者的对照在论文中缺失【推导】。
- **端侧 KPI 没有传统方案对照列**，表 2、表 3 只报告本方案的绝对值。
- **同一 LoRA 在不同芯片上的 ROM 不同**（提示引导 119/134/31 MB，对象移除 119/104/87 MB），论文未解释，可能是文件格式或量化配置差异【原文，表 2】。
- **消融只在提示引导（表 4）与对象移除（表 5）两个任务上做**，且两表的 FID 口径不同：表 1 的对象移除 FID 为 5.53，表 5 在 Tab S11 上为 25.88。
- **精度指标是图像质量指标而非任务成功率**【推导】：FID、LPIPS、SSIM、PSNR 衡量的是与 FP32 输出的接近程度，不能直接说明"对象是否被正确移除"这类任务层面的成败；论文没有报告任务级指标。

### 10.3 论文内部的不一致与未解释之处

1. 图 3 的标题与图 1 完全相同（"编译与部署的简化示意图及问题定义"），而正文把图 3 作为蒸馏流程的插图【原文，图 1、图 3 说明、§3.3】。
2. 摘要的"4× 延迟改善"与正文的"节省 1.5 秒"之间缺少可核对的数据（见 10.1）。
3. 表 5 对象移除在 0:100 下的 FID 25.88 与表 1 的 5.53 相差近 5 倍；论文未说明两者是否为同一设备、同一数据集或同一评测方式。
4. 式 6、式 7 与常规仿射量化写法不一致（见 §6.5）。
5. 共享量化参数的粒度——是按层位置共享还是全局一组——论文只说"跨所有 LoRA 权重与基座权重矩阵"【原文，§3.3】，未明确。
6. 端到端延迟与各组件之和的差距（§9.3）未解释。
7. 表 4 的 FID 在 60:40 处低于 40:60，消融曲线非单调，论文未讨论。

## 11. 局限性与反例

**论文未设局限性章节**；以下为【推演】的失效场景与可验证反例。

1. **秩不同或插入位置不同的 LoRA 无法共用一张图。** 输入槽的形状在编译时固定。**验证方法**：训练一个 $r=4$ 的 LoRA 尝试绑定到 $r=8$ 的槽，预期绑定失败；解决方案是为不同秩编译不同图或把低秩张量零填充后绑定。
2. **锚的动态范围远大于其他 LoRA。** 共享 scale 会让其他 LoRA 只用到少量量化级（§6.4 方案丙）。**验证方法**：统计各 LoRA 的 $|A|,|B|$ 最大值之比；若超过 10 倍，比较共享与"按槽位共享"两种方案的 QSS。
3. **"按槽位共享"可能已经足够。** 【推演】图里固定的是每个槽位的量化节点，因此必要的条件是同一槽位跨任务共享参数，而不是 $W$ 与 $A$、$B$ 之间共享。论文选择了后者，但没有与前者对比。**验证方法**：实现"每槽位一组 $(s,z)$、跨任务共享"的变体，比较精度与是否仍需蒸馏。
4. **多任务叠加。** 若用户想同时应用两个 LoRA（风格 + 内容），当前设计每个槽位只能绑定一个张量。**验证方法**：在图中为每个槽位增加可加的第二组输入，测精度与开销。
5. **W8A8 下的激活量化崩溃。** 表 4 显示全 INT8 激活的 FID 达 599。**验证方法**：按时间步分层校准激活的 scale，观察 FID 是否恢复。
6. **LoRA 文件的 OTA 更新。** 新 LoRA 必须用相同的锚参数与秩重新蒸馏，否则无法绑定。**验证方法**：用不同锚训练的 LoRA 直接绑定，测输出偏差。
7. **OTA 带来的版本耦合**【推演】。论文把"支持新 LoRA 的 OTA 下发"列为优点【原文，§1】，但这要求设备上的锚编码与云端训练新 LoRA 时使用的锚编码完全一致；一旦基座或锚 LoRA 更新，所有已下发的 LoRA 都可能需要重新蒸馏。**验证方法**：在设备与云端使用不同版本的锚编码，比较绑定后的精度。

## 12. 面向端侧 AI 编译器的工程迁移

**是否适合迁移？** 读者场景中的 ViT/CNN 多任务头、AIISP 的多场景适配，与本文"一个基座 + 多个低秩增量"的结构高度相似；而本文的核心约束——静态编译图 + 固定量化参数——正是我们每天面对的约束。可以直接借鉴的是图改写与运行时绑定的模式，需要重新设计的是量化参数的共享策略与片内 Buffer 的管理。以 AIISP 为例：夜景、人像、文档等场景若各自训练一套小模型，ROM 随场景数增长；若改为"共享去噪骨干 + 场景低秩增量即输入"，就可以用同一张编译图服务所有场景，切换成本只是一次输入绑定【推演】。

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| LoRA 作为图输入（式 3） | 多任务共享骨干，避免多份编译产物 | 把会变的低秩增量做成输入槽，骨干只编译一次 | 小算力 NPU 的输入数量与形状约束更严 | 每个增量层两个占位输入；秩在编译时固定 | 编译产物数量、ROM、切换延迟 |
| 共享量化参数（QUAD） | 量化图的量化节点参数固定，运行时张量必须匹配 | 用敏感度选锚 + 蒸馏把所有运行时张量对齐到同一组参数 | 量化位宽与粒度因芯片而异 | 在量化感知训练中加入锚参数约束 | 量化后精度、QSS |
| 敏感度评分 QSS（式 8） | 决定哪一组量化参数作为基准 | 以量化前后输出散度衡量敏感度 | — | 对每个候选参数集计算 QSS | QSS 排序与最终精度的相关性 |
| scale 折叠与常量折叠 | 减少运行时算子 | 把可合并的 scale 并入相邻权重 | — | 编译器已有类似 pass，需覆盖 LoRA 分支 | 算子数、延迟 |
| LoRA 加载器与后台预加载 | 任务切换时的搬运开销 | 小张量预加载 + 指针绑定 | DDR 带宽与 RAM 预算不同 | 双缓冲 LoRA 张量；按任务预测预加载 | 切换延迟、峰值 RAM |
| 线性→卷积、多头拆分、卷积+激活融合 | 让静态图适配 NPU 偏好的算子形式 | 转换阶段做算子形式改写与融合 | 偏好形式因芯片而异 | 针对目标 NPU 调整转换规则 | 单算子耗时、整网一致性 |

**与 Orion 的 LoRA 适配器即输入对比**【推演，Orion 部分见本系列第 17 篇】：

| 维度 | Orion（Apple ANE） | QUAD（Qualcomm/Exynos/MediaTek NPU） |
|---|---|---|
| 共同点 | 适配器 $A$、$B$ 作为运行时输入；基座冻结且只编译一次；切换零重编译 | 同左 |
| 基座精度 | fp16，无量化参数问题 | INT8/INT16，必须共享量化参数 |
| 适配器来源 | 现成 LoRA，无需重新训练 | 需经 QSS 选锚与蒸馏微调 |
| 输入约束 | 多输入等大、按字母序绑定、最小 IOSurface 尺寸 | 固定形状输入槽 + 固定量化节点 |
| 切换成本 | 论文未量化（量级为一次派发） | 双任务下相对每图切换节省约 1.5 秒 |
| 训练时的权重更新 | 增量编译（卸载–改写–重载，约 494 ms/步） | 不涉及 |

两篇论文从不同方向逼近同一个接口：Orion 说明即使硬件把权重固化，也能通过"程序身份与数据分离"绕过；QUAD 说明当权重还被量化参数固定时，需要在训练侧把数据对齐到固定的参数。对端侧 NPU 的免重编译接口设计，二者合起来给出四个要点【推演】：（1）**槽位与形状在编译时确定**——运行时可变的只有槽位内容，秩、数量、插入位置必须在编译前定下；（2）**量化参数随槽位固定**——换入的张量要么与槽位参数兼容（QUAD 的做法），要么以更高精度（INT16/fp16）进入再在图内量化（Orion 的做法），前者省带宽、后者省训练；（3）**绑定 API 必须轻量**——只做指针与元数据校验，不触发图重建， ideally 支持在上一任务执行期间后台预载（双缓冲）；（4）**片内 Buffer 的视角**——LoRA 张量在执行时与基座权重一样被读入片内，对行级 Tile 的调度没有额外影响；真正的影响在 DDR：每次切换只需搬运 LoRA 的大小（约 120 MB 对约 1.4 GB 的基座），这是 1.5 秒节省的来源。

**融合与调度专项分析**【推演】：在图结构上，LoRA 变输入把每个线性层从一个节点变成"两个输入 → 两次小矩阵乘 → 缩放 → 相加"的四节点子图，并与基座矩阵乘并行分支后汇合。这给融合与调度带来三个具体问题。其一，融合断点：$Bx$ 与 $A(\cdot)$ 是两个连续的小矩阵乘，中间结果 $Bx$ 只有 $r$ 维，适合融合成一个 kernel；而 $Wx$ 与 LoRA 分支的汇合点是一个逐元素相加，若两分支的 Tile 划分一致，可把相加融进基座矩阵乘的 epilogue。其二，多分支共享数据：两分支共享输入 $x$，其生命周期必须覆盖两个分支的读取，引用计数要在第二个分支的最后一个 Tile 读完后才释放；若 $x$ 驻留片内，两个分支的 Tile 顺序应尽量对齐以避免重读。其三，量化节点与 scale 折叠：LoRA 分支的反量化 scale 可以折进 $A$ 或 $\alpha$，使分支输出直接以基座输出的量化格式产生，省掉一次显式 requantize。

**建模思路**【推演】：若把"哪些层带 LoRA 槽、秩取多少、是否预加载"作为决策变量，固定参数为基座 ROM、每槽位 LoRA 大小、绑定开销、精度随秩下降的经验曲线；约束为任务精度不低于阈值、峰值 RAM 不超限、槽位形状一致；目标 A 为切换延迟最小，目标 B 为 ROM 最小。小规模可穷举；更大规模可用 Pareto 前沿呈现"精度–ROM–切换延迟"的权衡。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 建立 Baseline：对 $N=2$ 个任务分别编译"基座 + 合并 LoRA"，测 ROM、峰值 RAM、切换时间、端到端延迟与精度 | 原始部署流程 | ROM、RAM、切换延迟、E2E、精度 | 可重复 |
| E1 | 最小机制：单个 ViT/CNN 块做 LoRA 变输入，在 FP32 与 INT8 下与合并权重的参考实现逐元素比对；测多出的两次矩阵乘的耗时 | 合并权重 | 最大绝对误差、相对误差、单块延迟 | FP32 下误差在浮点容差内；INT8 下误差可解释 |
| E2 | 多任务子图：2–3 个任务共享一个块，比较"全局共享参数（QUAD）"与"按槽位共享参数"两种策略，分别在有/无蒸馏下测精度 | 独立量化 | QSS、量化后精度、蒸馏耗时 | 共享参数方案精度不低于独立量化的 95% |
| E3 | 整网：一个基座 + $N$ 个任务在目标板上部署，测切换延迟、ROM、峰值 RAM、DDR 搬运量与精度 | 每任务一张图 | 切换延迟、ROM、RAM、E2E、精度 | ROM 与切换延迟达到业务阈值且精度达标 |

- **E0 细节**：输入 Shape 取推理常用尺寸；变量仅任务数；预期 ROM 随任务数线性增长。失败判据：切换时间与 ROM 不相关——排查是否有缓存干扰。
- **E1 细节**：取 $r\in\{4,8,16\}$ 三档；预期误差随 $r$ 增大而增大（LoRA 项变大）。失败判据：FP32 下出现超出容差的误差——检查矩阵乘顺序与累加精度。
- **E2 细节**：对每个任务用同一校准集计算 QSS；预期锚任务的 QSS 最大。失败判据：按槽位共享明显优于全局共享——说明应改用按槽位策略并减少蒸馏。
- **E3 细节**：采样 3 种任务顺序；预期切换延迟与 LoRA 大小成正比。失败判据：峰值 RAM 超限——减少预加载的 LoRA 数量。

**模块与接口**【推演】：`RewriteLoRAAsInputs(graph, slots)`、`QSS(lora, calib)`、`DistillToEncoding(lora, encoding, teacher)`、`BindInput(slot, buffer)`、`SwitchTask(id)`、`PreloadLoRA(id)`。优先级：P0 为图改写与数值等价测试；P1 为槽位绑定与切换；P2 为共享量化参数与蒸馏。一天内可验证的是 E1；需要长期投入的是 E3 的多任务部署与蒸馏流水线。

## 14. 论文总结与知识卡片

**一句话思想**：把会变的低秩增量做成图的输入槽，把不会变的基座编译一次；再用蒸馏让所有增量都能被同一组量化参数量化。

**核心问题**：移动 NPU 上多 LoRA 任务共享一张静态量化图。

**关键公式**：$y=Wx+\alpha A(Bx)$（式 3）；$s=(T_{\max}-T_{\min})/(q_{\max}-q_{\min})$（式 4）；$QSS=\mathbb E_x[D(f(x;w)\|f(x;\tilde w))]$（式 8）；误差分解 $Q(W)+\alpha Q(A)Q(B)-(W+\alpha AB)=\Delta W+\alpha\Delta A\,B+\alpha A\Delta B+\alpha\Delta A\Delta B$（本文推导）。

**核心算法**：QSS 选锚 → QuantSim 蒸馏 → 导出转换 → 运行时绑定切换。

**收益机制**：ROM 从 $N(M_{\mathrm{FM}}+M_{\mathrm{LoRA}})$ 降到 $M_{\mathrm{FM}}+N\,M_{\mathrm{LoRA}}$；切换只搬运 LoRA。

**局限性**：6× 为外推、4× 无正文数据；缺独立量化对照；秩与插入位置必须统一；蒸馏成本随任务数增长；无代码。

**工程迁移价值**：为"多任务共享骨干"提供了静态图下的接口范式；提醒我们量化参数与形状一样是编译期常量。

**下一步实验**：E1 数值等价；E2 的"按槽位共享"变体。

**可迁移设计原则**：
1. **把变化的部分移到输入侧，把不变的部分留给编译器**。适用：变化部分远小于不变部分且形状可预先固定。不适用：变化部分形状不定或数量不定。
2. **量化参数也是编译期常量**。适用：任何在运行时换入张量的量化图；换入的张量必须与槽位参数兼容或走高精度通道。不适用：无量化节点的浮点图。
3. **共享参数要选最挑剔的那一个做基准**。适用：多个张量必须共用一组参数且各自敏感度不同。不适用：各张量动态范围相差过大——此时应改为按槽位共享。
4. **报告外推值时标明条件**。6× 只在 10 个 LoRA 下成立；工程评估应按实际任务数计算。
5. **精度对照要包含"不做对齐"的基线**。只与 FP32 比较无法说明对齐策略本身的贡献。

## 15. 学习效果测试

**概念选择题**
1. 为什么仅把 LoRA 改成输入还不足以共享一张图？A. 输入数量会超过上限；B. 各 LoRA 的量化参数不同，而图中的量化节点参数固定；C. LoRA 的秩不同；D. 基座太大。
2. QUAD 选择哪一个 LoRA 的量化参数作为共享参数？A. QSS 最小的；B. QSS 最大的；C. 参数量最大的；D. 随机选取。
3. 下列哪种做法与"合并 $\alpha AB$ 到 $W$ 再编译"在实数域等价？A. $y=Wx+\alpha A(Bx)$；B. $y=Wx+\alpha AB$；C. $y=(W+\alpha B A)x$；D. $y=\alpha(Wx+A(Bx))$。

**公式与数值推导题**
4. 取 $W=[\,1.0, 0; 0, -1.0\,]$，$A=[\,0.1; 0.1\,]$，$B=[\,0.5, -0.5\,]$，$\alpha=1$。分别计算合并后直接量化（对称 INT8）与分别量化（各自 scale）的权重域最大绝对误差。
5. 基座 800 MB、每个 LoRA 60 MB，分别计算 $N=3$ 与 $N=12$ 时传统方案与本文方案的 ROM 以及二者的比值。

**算法执行题**
6. 写出从"提示引导"切换到"对象移除"时运行时的五个步骤，并指出哪些量不变、哪些量变化。
7. 对一个 $d_{out}=d_{in}=512$、$r=8$ 的线性层，写出 LoRA 变输入后新增的输入张量形状与新增的乘加次数。

**工程设计题**
8. 设计一个"按槽位共享量化参数"的变体：槽位的 $(s,z)$ 如何确定、是否仍需蒸馏、如何验证其相对全局共享的优劣。
9. 在行级 Tile 的 ViT 骨干上加入 LoRA 输入分支，说明两分支如何共享输入 $x$ 的片内驻留，以及相加如何融进基座矩阵乘的 epilogue。

**反例分析题**
10. 某任务的 LoRA 动态范围是锚 LoRA 的 20 倍。说明按 QUAD 全局共享参数会发生什么，并提出两种改进方案及其代价。

## 16. 后续阅读建议

**前置论文**：
- Hu et al. LoRA: Low-Rank Adaptation of Large Language Models（ICLR）——式 2 的来源。
- Rombach et al. High-Resolution Image Synthesis with Latent Diffusion Models（CVPR）——式 1 的模型结构。
- Zhang et al. Adding Conditional Control to Text-to-Image Diffusion Models（ICCV）——条件化与任务适配的常见方式。

**直接相关论文**：
- Dettmers et al. QLoRA（NeurIPS）与 Xu et al. QA-LoRA（arXiv:2309.14717）——量化与低秩适配结合的两种思路。
- Zhao et al. MobileDiffusion（ECCV）——移动端扩散模型的推理成本优化。
- Zheng. Diffusion Models on the Edge（arXiv:2504.15298）——边缘部署的挑战综述。
- 本系列第 17 篇（Orion）——fp16 下"适配器即输入"的另一实现，可与本篇对照。

**后续改进方向**【推演】：按槽位共享量化参数的对照实验；多 LoRA 叠加；分层激活校准以恢复 W8A8；公开代码与独立量化基线。

**阅读顺序**：LoRA → 潜在扩散 → 本文 → QLoRA/QA-LoRA → Orion。先理解 LoRA 与扩散结构，再看本文如何把它们塞进静态量化图，最后用量化微调与 ANE 的工作补全两侧。

## 17. 参考资料

- 原文：[arXiv:2603.29535](https://arxiv.org/abs/2603.29535)
- Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR.
- Rombach et al. High-Resolution Image Synthesis with Latent Diffusion Models. CVPR.
- Zhang, Rao, Agrawala. Adding Conditional Control to Text-to-Image Diffusion Models. ICCV.
- Saharia et al. Palette: Image-to-Image Diffusion Models. ACM SIGGRAPH.
- Dettmers et al. QLoRA: Efficient Finetuning of Quantized LLMs. NeurIPS.
- Xu et al. QA-LoRA: Quantization-Aware Low-Rank Adaptation of Large Language Models. [arXiv:2309.14717](https://arxiv.org/abs/2309.14717)
- Zhao et al. MobileDiffusion: Instant Text-to-Image Generation on Mobile Devices. ECCV.
- Zheng. Diffusion Models on the Edge: Challenges, Optimizations, and Applications. [arXiv:2504.15298](https://arxiv.org/abs/2504.15298)
- Mao et al. A Survey on LoRA of Large Language Models. Frontiers of Computer Science.

<!-- 事实核对记录：覆盖 arXiv:2603.29535v1 HTML 全文（2026-12-23 抓取），无附录、无代码链接、未标注会议。核对项："6×" = (10×1.52)/(1.4+10×0.12) = 5.8，为 10 个 LoRA 外推；"4× 延迟"在正文无对应数据，正文仅有双任务"节省约 1.5 秒"；表 1 对象移除 FID 5.5287 与表 5 的 25.884 不一致；图 3 标题与图 1 重复；式 6/7 与常规仿射量化写法不一致；端到端延迟与组件之和的差距未解释。§6.4 手算数值为自造并标注【推演】，采用四舍五入的常规量化写法。 -->
