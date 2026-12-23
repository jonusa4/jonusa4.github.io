---
title: AI Infra 论文精读（12）：融合不是越多越好——移动 NPU 上编译器融合引发的功耗突发与 DVFS 余量
date: 2026-12-23 14:30:00
categories: [论文精读, 端侧编译器与融合策略]
tags: [论文精读, ai-infra-papers, AI-Infra, Compiler, 算子融合, NPU, 功耗, 端侧, 实测]
math: true
mermaid: true
---

> 论文：Mitigating Compiler Fusion-Induced Power Bursts in Mobile NPU Inference as the Battery Depletes（Ryoga Yuzawa / Sony，UC Berkeley 访问研究者；Masayoshi Tomizuka / UC Berkeley，arXiv 2026-07）· [arXiv:2607.16555](https://arxiv.org/abs/2607.16555) · 代码：论文未给出公开代码链接 · 本文约 1.3 万字，阅读约 35 分钟。覆盖范围：arXiv 全文 v1（§1–§6、Eq. (1)–(5)、Algorithm 1、Fig. 1–6、Table 1–4、附录 A 的 Table A1–A3）。
> 标注约定：【原文】= 论文明确写出的内容（附节/式/图表号）；【推导】= 本文明示的推导或解释；【推演】= 本文作者的工程推演；【假设】= 待验证假设。

## 2. 论文基本信息与一分钟总结

| 项目 | 内容 |
|---|---|
| 论文标题 | Mitigating Compiler Fusion-Induced Power Bursts in Mobile NPU Inference as the Battery Depletes |
| 作者与机构 | Ryoga Yuzawa（Sony；University of California, Berkeley 访问研究者）；Masayoshi Tomizuka（UC Berkeley） |
| 发表时间、会议或期刊 | arXiv v1，2026-07-17（cs.AR）；论文未标注会议或期刊 |
| 原文与官方代码链接 | [arXiv:2607.16555](https://arxiv.org/abs/2607.16555)；论文未提供代码链接 |
| 研究领域 | 移动端 NPU 编译、电源完整性（PDN）、DVFS、算子融合的副作用 |
| 研究对象及硬件平台 | 商用智能手机 Sony Xperia 1 VI（Snapdragon 8 Gen 3，Qualcomm Hexagon Tensor Processor NPU，QNN HTP 后端）；模型 MobileNetV4-hybrid-large 与 Hiera-Tiny，输入 224–1024 |
| 阅读难度与前置知识 | 中等。需要：算子融合与 superlayer 的概念、PDN 的电阻压降与 $L\,\mathrm{d}I/\mathrm{d}t$、DVFS 与低压保护、线性回归的口径 |
| 复现条件 | 一台 Snapdragon 8 Gen 3 手机 + 可编程电源（RIGOL DP832A）+ 功率分析仪（Joulescope JS220）+ ADB 日志同步；QNN 工具链；模型来自 timm |

**一句话总结**：NPU 编译器把连续算子融合成巨大的 superlayer 换取吞吐，却把计算和访存压缩到极短的时间窗里形成峰值电流突发；在电池电压随电量下降的末端，这些突发把硬件 DVFS 的触发电压抬高，使延迟提前失控——本文用实测证明这一点，并在调用厂商编译器之前按"峰值电流热图"插入 Q–DQ 势垒，选择性地阻止最危险的合并。

**问题、发现、方案、效果、限制**【原文】：移动设备的相机与感知负载依赖 NPU 实时推理，而编译器为了延迟把连续算子融合成 monolithic superlayer（§1）。作者在一台商用手机上同步测量电流、电压与延迟，发现更激进融合的模型虽然平均功率更低，峰值电流却更尖锐，"efficient"不等于"stable"（§1）；峰值电流越高的模型，硬件 DVFS 越早触发，探索性线性拟合给出 147 mV/A 的斜率（§5.1、Fig. 4）。他们提出的 PAPR-based splitting 在调用厂商编译器前，在编译可行的边界上按局部峰值电流排序、贪心插入至多 $K$ 个 Q–DQ 势垒（Algorithm 1）。在 Snapdragon 8 Gen 3 上，MobileNetV4（768×768）的峰值电流从 3.12 A 降到 1.94 A，延迟只增加 3.76%，据此推算 DVFS 余量改善约 173 mV（摘要、Eq. (5)）。限制是：单平台、两个骨干网络；需要离线测量每个模型—分辨率—编译器配置的电流波形；回归没有置信区间；在很少融合的 CPU/GPU 后端上方法基本无效（§5.7）。

**全文阅读地图**：背景（§1：融合与电流突发；§2：编译侧只看吞吐、硬件侧只看电压）→ 模型（§3.1：PDN 瞬态模型与"电压无感融合"如何制造风险；§3.2：PAPR 指标、编译可行边界集、贪心选择 Algorithm 1、Q–DQ 势垒）→ 实验设置（§4：测量环境、电压扫描协议、软件保护与硬件保护、模型与指标）→ 结果（§5.1 峰值电流与 DVFS 触发电压的关系；§5.2 MobileNetV4 的定性例子；§5.3 Table 1–2 主结果与精度；§5.4 边界打分敏感性；§5.5 电压余量与 Fig. 6；§5.6 与频率封顶的对比；§5.7 局限）→ 结论（§6）→ 附录 A（边界集合与算子级位置）。

## 3. 背景知识与技术演进

### 3.1 技术演进：从"融合越多越快"到"融合要看电流"

**最原始的方案：逐算子执行**。早期 DNN 运行时逐个算子调度，每个算子的输出写回内存再由下一个算子读出。它简单、可控，每个算子的电流峰值只取决于自身；代价是中间张量反复落内存，延迟和能耗都高。

**第一代改进：编译器融合**。NPU 编译器（如 Qualcomm HTP）把 Conv→BN→Act 这类模式融合成一个 kernel，消除中间缓冲，连续的同分辨率、同算子模式的块还会被调度成一个大融合 kernel（§5.2）。这解决了中间张量的问题，使 NPU 的算力得以饱和，是当前移动端推理延迟的基石。它的隐含假设是：融合在"逻辑域"里总是更优——减少搬运、提高并行度、缩短关键路径。

**新瓶颈：物理域的电流突发**。当多个块被合并成一个 superlayer，计算与访存在一个很短的窗口内集中发生，电源分配网络（PDN）上出现很大的瞬时电流。电池电量低时开路电压本身就很低（Fig. 2），留给电压跌落的余量变小，突发引起的跌落容易越过硬件保护阈值，触发 DVFS 甚至接近关机的行为（§3.1、§4.2.2）。已有的硬件侧手段——DVFS、热节流、功率封顶——都是"事后"或"全局"的：它们不区分是哪一个融合块造成的峰值，统一降频会把整次推理都拖慢（§2.2、Table 4）。编译侧的手段——Korch 的算子分裂（operator fission）——分裂的目的是找更快的编排，而不是降低电流密度（§2.1）。NAS 里的峰值功率约束（MONAS）只把峰值建模成一个标量，而不是时域波形（§2.1）。

**本文的位置**：在"编译决策"与"物理测量"之间建立反馈：用测得的电流波形找出造成 PAPR 热点的融合边界，在编译前插势垒阻止这些合并，其余融合保持不变。作者强调方法与编译器优化、外部节流正交且可叠加（§2.3）。

### 3.2 关键前置概念

**superlayer（超级层）**。编译器把一张子图合并成一个在 NPU 上连续执行的单元。直观例子：Conv→BN→ReLU 三个算子原本要写两次中间结果，融合后一个 kernel 内完成；若后面紧跟另一个同形状的 Conv→BN→ReLU 块，编译器可能把两个块也合并，中间结果只留在片上。

**电源分配网络（PDN）与电压跌落**。从电池到芯片内部的供电路径可以近似为串联电阻 $R$ 和电感 $L$。负载电流 $I(t)$ 流过时，电阻上产生 $R I$ 的压降，电流变化时电感产生 $L\,\mathrm{d}I/\mathrm{d}t$ 的压降（§3.1、Eq. (1)）。小例子：$R=50\ \mathrm{m\Omega}$，电流从 2 A 跳到 3 A，电阻压降从 100 mV 变为 150 mV；若这一跳变在 10 µs 内完成、$L=100\ \mathrm{pH}$，电感压降为 $100\ \mathrm{pH}\times10^{5}\ \mathrm{A/s}=10\ \mathrm{mV}$。大核、宽激活的 superlayer 同时拉高 $I$ 和 $\mathrm{d}I/\mathrm{d}t$。

**DVFS 与低压保护**。动态电压频率调整通过降频降压省电或降温；当供电电压瞬间低于硬件阈值时，芯片会以 DVFS 或接近停机的方式自我保护（§4.2.2）。这和 OS 根据电量（约 5%）统一实施的软件保护不同：软件保护与模型无关，硬件保护直接由瞬时电流触发（§4.2.1–4.2.2）。

**PAPR（峰均功率比）**。通信里常用 $\max/\text{平均}$ 描述信号的峰值；本文定义 $\mathrm{PAPR}(t)=I(t)/\bar I$（Eq. (3)）作为逐时刻指标，并用 $\mathrm{PAPR}_{\max}$ 报告峰值（Table 1）。由于单次推理内轨压近似恒定，电流 PAPR 与功率 PAPR 成正比（§3.2）。

**Q–DQ 势垒**。Quantize–Dequantize 算子对把张量量化到低精度再还原。厂商编译器会把 Identity、Reshape 这类无算术意义的节点合并掉，使势垒失效，所以作者用 Q–DQ 作为编译器"无法折叠"的边界（§3.2）。

**两个脉冲的叠加：为什么切开能降峰值**【推演】。把一个 superlayer 的电流粗略看成两部分的叠加：计算段的电流脉冲 $A$（例如 Cube 满载 2.0 A、持续 3 ms）和访存段的脉冲 $B$（DMA 1.0 A、持续 3 ms）。融合 kernel 让 $B$ 与 $A$ 在时间上完全重叠以掩盖延迟，于是峰值是 $2.0+1.0=3.0$ A；若在边界处插入落地，$B$ 的一部分被推到 $A$ 之外，峰值变成 $\max(2.0,\ 1.0)=2.0$ A，代价是多出一段本可以被掩盖的时间。这个例子说明三件事：（1）峰值来自"同时"而不是"总量"；（2）削峰的代价与被掩盖的那部分时间成正比，所以落地字节越小、kernel 启动越便宜，代价越小；（3）如果 $A$ 本身就很宽（例如一个无法再切的大矩阵乘），切开边界对它的峰值无能为力——这正是 Table 1 中 Hiera-Tiny@384 峰值几乎不变的一种可能解释（【假设】其注意力块 token 数大、单个 kernel 的电流本身较高，切分边界无法降低它的峰值；论文只报告了该配置 PAPR 低、分裂无收益，没有给出原因）。

### 3.3 方案对照表

| 方案 | 核心思想 | 优势 | 局限 | 本文如何改进 |
|---|---|---|---|---|
| 逐算子执行 | 每个算子独立调度 | 峰值可控、易调试 | 中间张量落内存，延迟与能耗高 | 保留融合，只切开危险边界 |
| 编译器最大化融合 | 消除中间缓冲、饱和算力 | 延迟最低 | 峰值电流尖锐，低电量时触发 DVFS | 在编译前按 PAPR 热点插势垒 |
| DVFS / 频率封顶（sustained 模式） | 降低工作频率与电压 | 绝对峰值下降，能耗也下降 | 整次推理统一变慢（+18.9%） | 只对危险 superlayer 付费（+3.76%） |
| 电路级裕量管理（Razor、主动 guardband） | 减少保守电压裕量 | 提高能效 | 需要电路设计，商用 SoC 不可改 | 纯软件、权重不变 |
| SparseDroop（§2.2 引用 [19]） | 硬件错峰调度 + 结构化剪枝降低 $L\,\mathrm{d}I/\mathrm{d}t$ | 针对性降低 di/dt | 需要专用硬件与重训练 | 黑盒编译器 + 图重写，无需重训练 |
| 本文 | 测量引导的 PAPR 贪心分裂 | 峰值 −37.8%、延迟 +3.76%、精度 −0.31 pp 以内 | 需逐配置离线测量；单平台验证 | — |

## 4. 问题定义与瓶颈分析

**输入、输出与目标**【原文】。输入是一个已导出的算子图（如 ONNX）、目标设备、输入分辨率，以及一次离线测得的电流波形 $I(t)$ 与各层执行区间；输出是一个重写后的图——在选定的边界插入 Q–DQ 势垒，再交给厂商编译器。目标是降低推理期间的峰值电流，使硬件 DVFS 的触发电压下移，同时把延迟与精度代价控制在可接受范围；评价指标是延迟、最大电流、平均功率、每次推理能量（§4.4）。

**约束与假设**。（1）编译器是黑盒，只能通过图的变化间接影响其融合决策；（2）势垒只能插在"编译可行"的边上（Eq. (4)）；（3）势垒数量不超过预算 $K$；（4）轨压在一次推理内近似恒定，使电流 PAPR 可代替功率 PAPR（§3.2）。

**根因 vs 表象**。表象是"低电量时推理延迟骤增"。论文把因果链拆成四段【原文 + 推导】：

1. 编译器为吞吐最大化，把多个同模式块融合成一个 superlayer（§5.2）；
2. superlayer 把计算与访存集中在短窗口内，产生高 $|I(t)|$ 与大的局部功率突发；宽激活与通道扩张进一步放大同时发生的访存与乘加（§3.1）；
3. 电流经 PDN 产生 $\Delta V\approx RI+L\,\mathrm{d}I/\mathrm{d}t$ 的跌落，端电压 $V_{\mathrm{term}}=V_{\mathrm{src}}-\Delta V$（Eq. (1)(2)）；
4. 低电量时 $V_{\mathrm{src}}$ 很小，$V_{\mathrm{term}}$ 更容易跌破硬件阈值，于是 DVFS 提前触发（§3.1、§4.2.2）。

根因在第 1 段——编译器对物理后果"电压无感"。现有的软件保护（按电量统一降频）和频率封顶都在第 4 段之后补救，无法定位到具体融合块。

**最小定量例子**【原文】。MobileNetV4（768×768）原始版本的峰值电流 3.12 A，强制分裂后 1.94 A（Table 1）；Fig. 5 显示由连续 UIR 块融合成的大 superlayer 产生了约 2.6 的 PAPR 峰，超过阈值 $\gamma=2.0$。

**为什么现有方案不能直接解决**。DVFS 与频率封顶不改变波形形状：sustained 模式把 PAPR$_{\max}$ 从 2.60 只降到 2.12，而分裂把它降到 1.64（§5.6）。编译器没有电流模型，也不会为了电压稳定牺牲吞吐。测量类工作（di/dt stressmark）只表征最坏情况，不反馈到编译。

## 5. 核心洞察与创新点

### 5.1 创新一：把"融合引发的峰值电流"作为一个可测量的部署问题

- **观察**：更融合、更高效的模型峰值电流更尖锐；峰值越高的模型 DVFS 越早触发（§1、§5.1）。
- **为什么可利用**：峰值电流可以被外部仪器同步测得，并与各层执行区间对齐（Fig. 5）。
- **改变了哪一步**：在"模型 → 编译器 → 部署"的流程里加入一步离线的电流画像。
- **收益**：让编译决策第一次有了物理层的反馈信号。
- **代价**：每个模型—分辨率—编译器配置都要重新测量（§5.7）。
- **归类**【推导】：这是测量与问题定义层面的贡献，本身不产生加速，但定义了新的优化目标。

### 5.2 创新二：PAPR 引导的贪心分裂（Algorithm 1）

- **观察**：并非所有边界都值得切开；Table 1 显示 PAPR$_{\max}<2.0$ 的配置强制分裂几乎不降峰值却增加 25–36% 延迟（§5.3）。
- **为什么可利用**：危险来自少数几个最大的 superlayer，只需切开它们。
- **改变了哪一步**：在调用厂商编译器之前重写图，用 Q–DQ 对阻止特定合并。
- **收益机制**：减少同时发生的计算与访存（峰值电流），代价是中间张量重新落地带来的少量延迟（+3.76%）。
- **去掉会怎样**【原文】：随机或等间隔选边界只能把峰值降到 2.51–2.65 A，而不是 1.94 A（Table 3）。
- **归类**【推导】：贪心选择与预算约束是标准技术；新意在于用实测 PAPR 热点作为打分依据，以及用 Q–DQ 对付会折叠 Identity 的黑盒编译器。

### 5.3 创新三：与频率封顶的对比和可叠加性

**为什么热点引导优于等间隔**【推导】。Table 3 中等间隔切分只把峰值降到 2.51 A，比 PAPR 引导的 1.94 A 高 29%。原因在于两种策略对"热点"的位置假设不同：等间隔把执行时间均分为 $K+1$ 段，隐含假设电流峰值在时间上均匀分布；而 MobileNetV4 的峰值来自一段特定的 512 通道 UIR 序列（Fig. 5 中带红色斜线的 Conv2D 区域），它可能完整地落在等间隔的某一段之内，切了四刀却没有一刀落在它的两侧。PAPR 引导先用 $T_b\cap S\neq\emptyset$ 筛出与热点相交的边，再按局部峰值排序，保证前几刀都落在热点附近。这也解释了为什么 Algorithm 1 要先筛候选再排序，而不是直接对全部可行边排序。

【原文】Table 4：频率封顶（sustained）把峰值降 26.6%，但延迟增加 18.9%；本文方法在 burst 模式下把峰值降 37.8%、延迟只增 3.8%；两者叠加可降 52.2%。这明确了方法的定位：它不是省电手段（能量反而 +2.6%），而是在保持延迟的前提下重塑电流波形。

**新旧方案对照与数据流图**：

| 维度 | 电压无感的融合 | PAPR 引导的分裂 |
|---|---|---|
| 融合决策依据 | 图结构与算子模式 | 图结构 + 实测电流热点 |
| 中间张量 | 全部留在片上 | 选定边界处落地（Q–DQ） |
| 峰值电流 | 由最大 superlayer 决定 | 由切分后最大的子块决定 |
| 延迟 | 最低 | +2%–14%（视配置） |
| 精度 | 基线 | Top-1 最多 −0.31 pp（Table 2） |

```text
原始图：  conv ─► uir ─► uir ─► uir ─► mqa ─► uir ─► uir ─► uir ─► ... ─► head
           └──────────────── HTP 融合成一个 superlayer ────────────────┘
                                    │ 执行区间 4–10 ms，I_peak = 3.0 A（PAPR ≈ 2.6）

重写图：  conv ─► uir ─► uir ─► uir ─► mqa ─► uir ─► uir ─► uir ─► ... ─► head
                           │Q-DQ│            │Q-DQ│
           └── 超级层 A ──┘    └─ 超级层 B ─┘    └── 超级层 C ──┘
                 每个子块的执行区间更短，计算与访存不再全部重叠，I_peak 下降
```

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：融合的收益在逻辑域（少搬运、高吞吐），代价在物理域（电流突发）。本文把物理域的测量反馈给编译前的图重写，只切开造成 PAPR 热点的少数边界。</div>

**图 A（§5）：整体机制——离线电流画像 → 编译可行集探测 → PAPR 引导的贪心分裂，把实测物理反馈送回编译前的图重写**

```mermaid
graph LR
    subgraph P1[阶段 1 离线电流画像 每个配置一次]
        M0["原始模型<br/>厂商编译器默认尽量融合"] --> RUN1["在目标设备上运行<br/>外部仪器同步测 I(t) 与各层区间"]
        RUN1 --> PAPR["PAPR(t) = I(t) / Ī<br/>热点集合 S：PAPR ≥ γ = 2.0"]
    end
    subgraph P2[阶段 2 编译可行集探测]
        EDGE["对每条边 b ∈ E<br/>暂时插入 Q–DQ 对"] --> COMP1["导出 → 厂商编译器<br/>→ NPU 试运行"]
        COMP1 --> F["可行边集合 F<br/>编译失败的边被剔除"]
    end
    subgraph P3[阶段 3 贪心选择与部署]
        CAND["候选 C = 与热点相交的可行边<br/>T_b ∩ S ≠ ∅，按局部峰值 s(b) 降序"] --> GREEDY["贪心加入至多 K = 4 条<br/>每加一条做一次联合编译检查"]
        GREEDY --> BST["势垒集合 B*<br/>MNV4@768：索引 22, 25, 28, 31"]
        BST --> REW["按 B* 重写图<br/>用 Q–DQ 阻止特定合并"] --> DEPLOY["正式编译部署<br/>burst 模式，不做在线搜索"]
    end
    PAPR -->|"热点时刻 S"| CAND
    F -->|"可行边"| CAND
    DEPLOY --> RESULT["最大 superlayer 被切成子块<br/>计算与访存不再全部重叠<br/>I_peak 3.12 A → 1.94 A，延迟 19.95 → 20.70 ms"]
    classDef prof fill:#ffe0b2,stroke:#ef6c00,color:#000;
    classDef probe fill:#e8f5e9,stroke:#2e7d32,color:#000;
    classDef algo fill:#e3f2fd,stroke:#1565c0,color:#000;
    classDef res fill:#f3e5f5,stroke:#6a1b9a,color:#000;
    class M0,RUN1,PAPR prof;
    class EDGE,COMP1,F probe;
    class CAND,GREEDY,BST,REW,DEPLOY algo;
    class RESULT res;
```

看这张图要抓住的一点：这套方法不改编译器内部，也不在线搜索——它把"哪一段电流最高"这个只有测出来才知道的事实，变成"在哪几条边插 Q–DQ"这个编译器能理解的指令；两个输入（热点 S、可行集 F）取交集后才排序，保证了前几刀都落在热点附近且每一步都编译得过去。

## 6. 数学建模与公式推导

### 6.1 符号表

| 符号 | 含义 | 单位 | 取值（MNV4@768） | 是否决策变量 |
|---|---|---|---|---|
| $I(t)$ | PMIC 输入轨的瞬时电流 | A | 峰值 3.12 A（原始）/ 1.94 A（分裂） | 否（被决策影响） |
| $\bar I$ | 一次推理内的平均电流 | A | 约 1.2 A（【推演】由 $I_{\max}/\mathrm{PAPR}_{\max}$） | 否 |
| $\mathrm{PAPR}(t)$ | $I(t)/\bar I$ | 无量纲 | 峰值 2.60 / 1.64 | 否 |
| $\gamma$ | PAPR 热点阈值 | 无量纲 | 2.0 | **是**（部署门限） |
| $E$，$F$ | 全部边、编译可行的边集合 | — | — | 否（离线探测） |
| $T_b=[t_s^i,t_e^j]$ | 边 $b=(i,j)$ 的区间（生产者开始到消费者结束） | ms | 由 profiling 得到 | 否 |
| $s(b)$ | 边的得分 $\max_{t\in T_b}I(t)$ | A | — | 否 |
| $K$ | 势垒预算 | 个 | 4 | **是** |
| $B^*$ | 选定的边界集合 | — | Table A1：索引 22, 25, 28, 31 | **是**（Algorithm 1 输出） |
| $R$，$L$ | PDN 等效电阻、电感 | Ω、H | 论文未给数值 | 否 |
| $V_{\mathrm{src}}$ | 电池开路电压 | V | 随电量变化（Fig. 2） | 否 |
| $V_{\mathrm{term}}$ | SoC 端电压 | V | — | 否 |
| $V_{\mathrm{th}}$ | 硬件保护阈值 | V | 论文未给数值 | 否 |
| $k$ | DVFS 触发电压对峰值电流的斜率 | mV/A | 147（探索性拟合） | 否 |

### 6.2 因果链模型：峰值电流 → 电压跌落 → DVFS 触发电压

**它解决什么问题**：把"峰值电流高"与"低电量时提前降频"之间的链条写成可计算的形式。

**出发点（Eq. (1)、(2)）**【原文】：PDN 建模为串联 $R$、$L$，端电压为 $V_{\mathrm{term}}(t)=V_{\mathrm{src}}(t)-R\,I(t)-L\,\frac{\mathrm{d}I(t)}{\mathrm{d}t}$。

**第一步：触发条件**【推导】。硬件保护在 $V_{\mathrm{term}}<V_{\mathrm{th}}$ 时介入。对一个峰值为 $I_{\max}$ 的电流脉冲，最危险时刻的跌落记为 $\Delta V_{\max}$，于是触发的临界条件是 $V_{\mathrm{src}}^{*}=V_{\mathrm{th}}+\Delta V_{\max}$：只有当电池电压高于 $V_{\mathrm{src}}^{*}$ 时，这次推理才不会触发保护。

**第二步：把跌落写成峰值电流的函数**【推导】。把电阻项与电感项合并为对峰值电流的有效灵敏度 $k$：$\Delta V_{\max}\approx k\,I_{\max}$。$k$ 包含 $R$ 的贡献和 $L\cdot\mathrm{d}I/\mathrm{d}t$ 中与脉冲幅度成比例的部分。于是

$$V_{\mathrm{src}}^{*}(I_{\max})=V_{\mathrm{th}}+k\,I_{\max},\qquad \frac{\mathrm{d}V_{\mathrm{src}}^{*}}{\mathrm{d}I_{\max}}=k .$$

**第三步：用实测确定 $k$**【原文】。Fig. 4 对不同模型（峰值电流各异）做电压扫描，记录 DVFS 触发电压，探索性线性拟合的斜率为 0.147 V/A，即 $k\approx147\ \mathrm{mV/A}$。作者明确说明这是关联而非孤立的因果估计，模型间差异与 kernel 差异是混杂因素（§5.1）。

**第四步：手算 3.12 A → 1.94 A**【原文 + 推导】。电流降幅 $3.12-1.94=1.18$ A，即 $1.18/3.12=37.8\%$。由 Eq. (5)：

$$\Delta V_{\mathrm{DVFS}}=1.18\ \mathrm{A}\times147\ \mathrm{mV/A}=173.2\ \mathrm{mV}\approx173\ \mathrm{mV}.$$

这就是摘要中的"173 mV"。它是**推算值**：由两个实测电流值乘以一个探索性拟合斜率得到，不是直接测得的电压差。论文直接测到的证据是 Fig. 6：原始版本在约 3.45 V 开始出现 DVFS 引起的延迟上升，分裂版本稳定到接近关机阈值（约 3.28 V），相差约 170 mV，与 173 mV 一致。

**第五步：反推阈值并自洽检验**【推演】。若用 $V_{\mathrm{src}}^{*}=V_{\mathrm{th}}+k I_{\max}$ 同时拟合 Fig. 6 的两个点：$3.45=V_{\mathrm{th}}+0.147\times3.12$ 得 $V_{\mathrm{th}}\approx2.99$ V；代入 $I_{\max}=1.94$：$2.99+0.147\times1.94=3.28$ V，与 Fig. 6 的 3.28 V 吻合。所以一个 $V_{\mathrm{th}}\approx3.0$ V、$k=147\ \mathrm{mV/A}$ 的集总模型可以复现 Fig. 6；但 $V_{\mathrm{th}}$ 的数值论文没有给出，这里是反推。

**成立条件与边界**。（1）$k$ 为常数假设跌落与峰值电流成正比，忽略了脉冲形状对 $L\,\mathrm{d}I/\mathrm{d}t$ 的影响——上升沿更陡的脉冲 $k$ 更大；（2）$V_{\mathrm{src}}$ 随电量的变化（Fig. 2）只在低电量陡峭区才使 173 mV 显著；（3）回归只报告了斜率与样本数（每箱 5 个测量），没有置信区间（§5.7）；（4）作者明确不主张 147 mV/A 可迁移到其他设备（§5.5）。

<svg class="f12-b-svg" viewBox="0 0 680 345" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-width:680px;background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;">
<style>
.f12-b-svg text{font-size:11px;fill:#222;}
.f12-b-svg text.t{font-size:12px;font-weight:bold;}
.f12-b-svg text.s{font-size:10px;fill:#555;}
.f12-b-svg text.red{fill:#c62828;}
.f12-b-svg text.grn{fill:#2e7d32;}
</style>
<text x="12" y="17" class="t">图 B（§6.2）：电流突发 → 端电压跌落 → DVFS 触发——全融合（实线）与分裂后（虚线）的 I(t) 与 V_term(t) 上下对齐（示意，非按比例）</text>
<rect x="12" y="27" width="18" height="4" fill="#c62828"/><text x="34" y="33">原始（全融合）I(t)，峰值 3.12 A</text>
<rect x="212" y="27" width="18" height="4" fill="#2e7d32"/><text x="234" y="33">分裂后 I(t)，峰值 1.94 A</text>
<rect x="380" y="27" width="18" height="4" fill="#ef9a9a"/><text x="402" y="33">原始 V_term(t)</text>
<rect x="490" y="27" width="18" height="4" fill="#a5d6a7"/><text x="512" y="33">分裂 V_term(t)</text>
<text x="12" y="62" class="s">I(t) / A</text>
<line x1="60" y1="46" x2="60" y2="158" stroke="#555" stroke-width="1"/>
<line x1="60" y1="158" x2="660" y2="158" stroke="#555" stroke-width="1"/>
<text x="54" y="55" text-anchor="end" class="s">3.12</text>
<text x="54" y="95" text-anchor="end" class="s">1.94</text>
<text x="54" y="120" text-anchor="end" class="s">1.20</text>
<text x="54" y="161" text-anchor="end" class="s">0</text>
<line x1="60" y1="117" x2="660" y2="117" stroke="#90a4ae" stroke-width="1" stroke-dasharray="3,3"/>
<text x="664" y="120" class="s">Ī</text>
<text x="60" y="172" text-anchor="middle" class="s">0</text>
<text x="172" y="172" text-anchor="middle" class="s">4 ms</text>
<text x="340" y="172" text-anchor="middle" class="s">10 ms</text>
<text x="620" y="172" text-anchor="middle" class="s">20 ms</text>
<text x="240" y="44">最大 superlayer（UIR 序列）的电流突发：I_peak = 3.12 A，PAPR_max = 2.60</text>
<polyline points="60,117 172,117 176,76 300,76 312,52 326,52 334,76 340,117 618,117" fill="none" stroke="#c62828" stroke-width="2"/>
<polyline points="60,117 172,117 175,92 215,92 218,117 226,117 229,92 269,92 272,117 280,117 283,92 323,92 326,117 334,117 337,92 377,92 380,117 640,117" fill="none" stroke="#2e7d32" stroke-width="2" stroke-dasharray="5,3"/>
<text x="392" y="88" class="grn">分裂后：4 个子块，峰值 1.94 A（PAPR_max 1.64），子块间出现低电流间隙</text>
<text x="12" y="198" class="s">V_term(t) = V_src − R·I − L·dI/dt</text>
<line x1="60" y1="186" x2="60" y2="290" stroke="#555" stroke-width="1"/>
<text x="54" y="208" text-anchor="end" class="s">V_src</text>
<line x1="60" y1="205" x2="660" y2="205" stroke="#555" stroke-width="1" stroke-dasharray="2,2"/>
<text x="54" y="253" text-anchor="end" class="s">V_th</text>
<line x1="60" y1="250" x2="660" y2="250" stroke="#b71c1c" stroke-width="1" stroke-dasharray="6,3"/>
<polyline points="60,205 172,205 176,227 300,227 318,267 336,227 340,205 618,205" fill="none" stroke="#ef9a9a" stroke-width="2"/>
<polyline points="60,205 172,205 176,223 377,223 381,205 640,205" fill="none" stroke="#a5d6a7" stroke-width="2" stroke-dasharray="5,3"/>
<circle cx="318" cy="267" r="4" fill="#c62828"/>
<text x="328" y="284" class="red">原始：V_term 跌破 V_th → 触发 DVFS（降频）</text>
<circle cx="300" cy="223" r="4" fill="#2e7d32"/>
<text x="392" y="240" class="grn">分裂：始终高于 V_th，不触发</text>
<line x1="380" y1="223" x2="540" y2="223" stroke="#a5d6a7" stroke-width="1" stroke-dasharray="2,2"/>
<line x1="340" y1="267" x2="540" y2="267" stroke="#ef9a9a" stroke-width="1" stroke-dasharray="2,2"/>
<line x1="540" y1="223" x2="540" y2="267" stroke="#222" stroke-width="1"/>
<line x1="535" y1="223" x2="545" y2="223" stroke="#222" stroke-width="1"/>
<line x1="535" y1="267" x2="545" y2="267" stroke="#222" stroke-width="1"/>
<text x="548" y="240">ΔV_DVFS ≈ 173 mV</text>
<text x="548" y="254" class="s">= 1.18 A × 147 mV/A</text>
<text x="60" y="306" class="s">只有低电量、V_src 落在约 3.45 V（原始版开始降频）与约 3.28 V（分裂版仍稳定）之间时，这条链才会显现</text>
</svg>

看这张图要抓住的一点：电流尖峰与电压凹陷是同一时刻的两幅画面——融合让计算与访存同时发生，尖峰更高、电感项 L·dI/dt 更陡，端电压就被按到 V_th 之下；分裂不改变每个 kernel 的电流，只是让它们错开，所以平均电流几乎不变（1.20 A 对 1.18 A），峰值却从 3.12 A 降到 1.94 A，换算成 DVFS 余量就是 173 mV。

### 6.3 PAPR 指标与 Table 1 的自洽检验

**【原文】**$\mathrm{PAPR}(t)=I(t)/\bar I$（Eq. (3)）；Table 1 报告 $\mathrm{PAPR}_{\max}$、平均功率 $P$ 与 $I_{\max}$。**【推导】**三者应满足 $I_{\max}=\mathrm{PAPR}_{\max}\cdot\bar I$ 与 $P=V\bar I$，其中 $V$ 是测量时的轨压。用 MNV4@768 原始行检验：$\bar I=3.12/2.60=1.20$ A，$V=4.44/1.20=3.70$ V；分裂行：$\bar I=1.94/1.64=1.18$ A，$V=4.39/1.18=3.71$ V。两行推出的电压一致，说明 Table 1 的列是自洽的，测量时轨压约 3.7 V。能量 $=$ 延迟 × 平均功率：$19.95\ \mathrm{ms}\times4.44\ \mathrm{W}=88.58$ mJ ✓；$20.70\times4.39=90.87$ mJ ✓。

### 6.4 分裂的代价模型

**【原文】**延迟 19.95 → 20.70 ms（+3.76%），能量 88.58 → 90.87 mJ（+2.6%）。**【推导】**每个势垒引入一次中间张量的落地（写出 + 读回）和一次 kernel 边界的启动/同步。把 0.75 ms 的增量平均到 4 个势垒上，每个约 0.19 ms（【假设】假设代价均匀分布；论文未按势垒拆分）。落地字节取决于切割处的张量形状：MobileNetV4-hybrid-large 中 512 通道的 UIR 块（Table A2 索引 23–33）位于网络末段，若特征图为 $24\times24$（输入 768、总步长 32，【推演】按网络结构估算），INT8 下一个张量约 $24\times24\times512\approx0.29$ MB，写加读约 0.59 MB，4 个势垒约 2.4 MB；以几十 GB/s 的片内带宽计，纯搬运时间在 0.1 ms 量级，低于 0.19 ms，说明剩余部分是 kernel 切分与同步的固定开销。这一估算说明：**分裂的代价主要是"边界"而不是"字节"**，所以选对边界比少切几刀更重要。

### 6.5 为什么频率封顶不能替代分裂

**【推导】**频率封顶把每个 kernel 的电流都按比例压低，所以平均功率与峰值同时下降（Table 4：4.44 → 3.35 W，3.12 → 2.29 A），但延迟按同样比例上升（+18.9%）。分裂不改变单个 kernel 的频率，只是让最危险的计算与访存不再同时发生，所以平均功率几乎不变（4.44 → 4.39 W）、延迟只增 3.76%，而峰值下降更多（−37.8%）。两者的 $\mathrm{PAPR}_{\max}$ 变化印证了这一点：封顶只把 2.60 降到 2.12，分裂降到 1.64（§5.6）。

### 6.6 六组配置的收益与门限

**【原文】**Table 1 的全部数据如下（Original → Forced split，括号内为比值）：

| 配置 | 延迟 (ms) | 峰值电流 (A) | 平均功率 (W) | PAPR$_{\max}$ | 能量 (mJ) |
|---|---|---|---|---|---|
| MNV4@224 | 2.04 → 2.56 (1.25×) | 1.99 → 1.54 (0.77×) | 4.69 → 4.44 | 1.57 → 1.28 | 9.57 → 11.36 (1.19×) |
| MNV4@512 | 6.18 → 7.07 (1.14×) | 3.06 → 1.85 (0.60×) | 4.65 → 4.60 | 2.43 → 1.49 | 28.73 → 32.52 (1.13×) |
| MNV4@768 | 19.95 → 20.70 (1.04×) | 3.12 → 1.94 (0.62×) | 4.44 → 4.39 | 2.60 → 1.64 | 88.58 → 90.87 (1.03×) |
| MNV4@1024 | 47.63 → 48.42 (1.02×) | 3.04 → 2.51 (0.83×) | 4.32 → 4.38 | 2.60 → 2.12 | 205.76 → 212.08 (1.03×) |
| Hiera@224 | 6.29 → 8.54 (1.36×) | 1.74 → 1.36 (0.78×) | 4.22 → 3.10 | 1.53 → 1.62 | 26.54 → 26.47 (1.00×) |
| Hiera@384 | 26.33 → 32.90 (1.25×) | 2.07 → 2.06 (0.99×) | 4.60 → 3.98 | 1.66 → 1.91 | 121.12 → 130.94 (1.08×) |

**【推导】三点观察**。（1）**门限的依据**：PAPR$_{\max}\ge2.0$ 的三行峰值下降 17–40%，延迟增加 2–14%；低于 2.0 的三行峰值只下降 0–23% 但延迟增加 25–36%，其中 Hiera@384 的峰值几乎没有变化。门限 $\gamma=2.0$ 就是这两组的分界。（2）**PAPR 并非总是下降**：Hiera 的两行在分裂后 PAPR$_{\max}$ 反而上升（1.53 → 1.62，1.66 → 1.91）——因为平均功率大幅下降（4.22 → 3.10 W）而峰值下降得少，比值上升；这说明 PAPR 是相对指标，单独看它可能误判，必须与绝对峰值一起读。（3）**分辨率的影响**：MNV4 从 224 到 768，峰值的绝对降幅随分辨率增大（0.45 → 1.18 A），但 1024 时只有 0.53 A；作者解释为不同分辨率改变了编译器的 kernel 选择与访存模式（§5.7），因此每个分辨率都要单独画像。

## 7. 算法执行流程

### 7.1 整体流程

**【原文】+【推导】**部署分三个阶段：

1. **离线画像（每个配置一次）**：在目标设备上运行原始模型，同步记录 $I(t)$ 与各层执行区间 $[t_s^i,t_e^i]$，得到 PAPR 曲线（Fig. 5 上图）。
2. **编译可行集探测**：对图中每条边 $b\in E$ 暂时插入 Q–DQ 对，导出、调用厂商编译器、在 NPU 上试运行，记录成功的边构成 $F$（Eq. (4)）。这一步必须穷举，因为有些看起来可插入的边在融合区域内部会导致编译失败（§3.2）。
3. **贪心选择与部署**：Algorithm 1 找出与 PAPR 热点相交的可行边，按局部峰值电流降序贪心加入至多 $K$ 条，每加一条就做一次联合编译检查；返回 $B^*$，按 $B^*$ 重写图后正式编译部署。部署形态不做在线搜索（§3.2）。

### 7.2 Algorithm 1 的伪代码

```text
Input : I(t)；各层区间 {[t_s^i, t_e^i]}；可行边集 F；阈值 γ；预算 K
Output: 势垒集合 B*
1  S ← { t | I(t)/Ī ≥ γ }                          # PAPR 热点时刻
2  if S = ∅ : return ∅
3  C ← { b ∈ F | T_b ∩ S ≠ ∅ },  T_b = [t_s^i, t_e^j]   # 与热点相交的可行边
4  按 s(b) = max_{t∈T_b} I(t) 降序排序 C
5  B* ← ∅
6  for b in C（降序）:
7      if |B*| < K 且 JointCompileFeasible(B* ∪ {b}) :  # 导出 + 编译 + 运行
8          B* ← B* ∪ {b}
9  return B*
```

**每一步的输入输出**：步骤 1 把电流波形变成时刻集合；步骤 3 把时刻集合映射到边；步骤 4 给边打分；步骤 6–8 在预算内贪心并跳过联合不可行的边。**中间状态**：$B^*$、每次联合检查的编译产物。**开销**：离线阶段 $|E|$ 次编译与运行，加上贪心阶段至多 $|C|$ 次联合编译。

### 7.3 最小非平凡例子完整手推

**【推演】**设一个小图有 6 个节点 $N_0\dots N_5$、5 条边 $b_k=(N_k,N_{k+1})$，$k=0,\dots,4$。探测得到 $F=\{b_1,b_2,b_3\}$（$b_0$、$b_4$ 在融合模式内部，不可插入）。各层执行区间（ms）与逐毫秒电流（A）如下：

| 节点 | 区间 | 电流（按 1 ms 槽） |
|---|---|---|
| $N_0$ | [0, 2] | 0.6 |
| $N_1$ | [2, 4] | 0.6 |
| $N_2$ | [4, 7] | 槽 4–5：2.0；槽 6：2.4 |
| $N_3$ | [7, 11] | 槽 7–8：2.4；槽 9–10：3.0 |
| $N_4$ | [11, 14] | 2.2 |
| $N_5$ | [14, 16] | 0.8 |

**第一步：平均电流与热点**。$\bar I=(4\times0.6+2\times2.0+3\times2.4+2\times3.0+3\times2.2+2\times0.8)/16=27.8/16=1.74$ A。取 $\gamma=1.3$（小图的阈值仅为演示），热点条件 $I\ge1.3\times1.74=2.26$ A，所以 $S=\{$槽 6, 7, 8, 9, 10$\}$。

**第二步：候选边与得分**。$T_{b_1}=[2,7]$ 含槽 6 → $s=2.4$；$T_{b_2}=[4,11]$ 含槽 6–10 → $s=3.0$；$T_{b_3}=[7,14]$ 含槽 7–10 → $s=3.0$。三条边都是候选。

**第三步：排序**。$b_2$ 与 $b_3$ 同分，本文按"区间起点早者优先"打破平局（【假设】论文未规定平局规则）：顺序为 $b_2,b_3,b_1$。

**第四步：贪心与联合检查**，取 $K=2$。加入 $b_2$：单独插入可编译 → $B^*=\{b_2\}$。尝试 $b_3$：联合插入 $\{b_2,b_3\}$ 会使 $N_3$ 成为孤立的单算子子图，【假设】该后端拒绝编译这样的子图，联合检查失败，跳过。尝试 $b_1$：$\{b_2,b_1\}$ 联合可编译 → $B^*=\{b_1,b_2\}$，达到预算，停止。

**第五步：结果**。原始图被编译器融合为一个 superlayer；重写后被切成 $\{N_0,N_1\}$、$\{N_2\}$、$\{N_3,N_4,N_5\}$ 三段。被淘汰的方案是"等间隔切分"——它会在 $b_1$ 与 $b_3$ 或 $b_0$ 与 $b_2$ 处切，前者留下 $N_2$、$N_3$ 相邻的高电流块，后者 $b_0$ 根本不可编译。

**第六步：对电流波形的影响（假设性推演）**。势垒使 $N_2$ 的写出与 $N_3$ 的计算不再重叠、$N_3$ 的预取不再与 $N_2$ 的计算重叠，【假设】槽 9–10 的 3.0 A 降到 2.4 A，槽 6–8 的 2.4 A 降到 2.0 A；每次落地增加 0.4 ms 的低电流间隙。峰值从 3.0 A 降到约 2.4 A（−20%），延迟从 16 ms 增至 16.8 ms（+5%）。这一步的数值是演示用的假设，真实设备的波形变化需按 §4 的方法测量。

**映射到论文的真实例子**【原文】：MobileNetV4 中 512 通道的 UIR 块序列（Table A2 索引 23–33）被融合为一个大 superlayer，产生约 2.6 的 PAPR 峰；Algorithm 1 在索引 22、25、28、31 处插入 4 个势垒，把这段序列切成每段两个 UIR 块的四个子块（Table A1、Fig. 5）。

<div class="fig-f12-c">
<style>
.fig-f12-c{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.fig-f12-c .f12c-title{font-weight:bold;margin-bottom:4px;}
.fig-f12-c .f12c-legend{font-size:12px;color:#444;margin-bottom:8px;}
.fig-f12-c .f12c-legend span{display:inline-block;margin-right:12px;}
.fig-f12-c .f12c-sw{display:inline-block;width:12px;height:12px;border:1px solid #999;vertical-align:-2px;margin-right:3px;border-radius:2px;}
.fig-f12-c .f12c-steps{display:flex;flex-wrap:wrap;gap:10px;}
.fig-f12-c .f12c-step{background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;flex:1 1 230px;min-width:230px;overflow-x:auto;}
.fig-f12-c .f12c-step-h{font-weight:bold;font-size:12px;margin-bottom:4px;}
.fig-f12-c .f12c-line{font-size:12px;margin:3px 0;}
.fig-f12-c .f12c-slots{display:inline-grid;grid-template-columns:repeat(16,30px);gap:2px;margin:3px 0;}
.fig-f12-c .f12c-slots i{display:block;height:26px;line-height:26px;text-align:center;font-style:normal;font-size:10px;border:1px solid #999;border-radius:3px;background:#eceff1;}
.fig-f12-c .f12c-slots i.hot{background:#ef9a9a;color:#5d1010;}
.fig-f12-c .f12c-slots i.hot2{background:#e57373;color:#fff;}
.fig-f12-c .f12c-slots i.warm{background:#fff9c4;}
.fig-f12-c .f12c-slots i.gap{background:#fafafa;border-style:dashed;color:#777;font-size:9px;line-height:12px;padding-top:1px;}
.fig-f12-c .f12c-slots i.idx{height:14px;line-height:14px;background:#fff;border:none;color:#555;font-size:9px;}
.fig-f12-c .f12c-nodes{display:inline-grid;grid-template-columns:44px 50px 44px 50px 44px 50px 44px 50px 44px 50px 44px;gap:2px;align-items:center;margin:4px 0;}
.fig-f12-c .f12c-nodes .n{display:block;height:28px;line-height:28px;text-align:center;font-size:11px;border:1px solid #777;border-radius:4px;background:#e3f2fd;}
.fig-f12-c .f12c-nodes .e{display:block;height:32px;line-height:14px;text-align:center;font-size:10px;border:1px dashed #999;border-radius:3px;background:#eceff1;color:#777;padding-top:2px;box-sizing:border-box;}
.fig-f12-c .f12c-nodes .e.cand{background:#ffe082;color:#222;border-style:solid;border-color:#f9a825;}
.fig-f12-c .f12c-nodes .e.sel{background:#c8e6c9;color:#1b3d1b;border-style:solid;border-color:#2e7d32;}
.fig-f12-c .f12c-nodes .e.bar{background:#c62828;color:#fff;border-style:solid;border-color:#b71c1c;font-weight:bold;}
.fig-f12-c .f12c-nodes .g1{box-shadow:inset 0 0 0 2px #1565c0;}
.fig-f12-c .f12c-nodes .g2{box-shadow:inset 0 0 0 2px #6a1b9a;}
.fig-f12-c .f12c-nodes .g3{box-shadow:inset 0 0 0 2px #ef6c00;}
.fig-f12-c .f12c-ord{display:inline-grid;grid-template-columns:repeat(3,110px);gap:4px;margin:3px 0;}
.fig-f12-c .f12c-ord i{display:block;height:26px;line-height:26px;text-align:center;font-style:normal;font-size:11px;border:1px solid #999;border-radius:3px;background:#ffe082;}
.fig-f12-c .f12c-greedy{display:inline-grid;grid-template-columns:repeat(3,112px);gap:4px;margin:3px 0;}
.fig-f12-c .f12c-greedy i{display:block;min-height:40px;text-align:center;font-style:normal;font-size:11px;border:1px solid #999;border-radius:3px;background:#fff;padding:4px 2px;line-height:1.3;}
.fig-f12-c .f12c-greedy i.ok{background:#c8e6c9;}
.fig-f12-c .f12c-greedy i.no{background:#ef9a9a;color:#5d1010;}
.fig-f12-c .f12c-sum{margin-top:10px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;}
.fig-f12-c .f12c-key{margin-top:10px;font-size:13px;}
</style>
<div class="f12c-title">图 C（§7.3）：6 节点小图上的 PAPR 贪心选择——热点 → 候选边打分 → 排序 → 预算内贪心 + 联合编译检查 → 切分结果与波形变化</div>
<div class="f12c-legend"><span><i class="f12c-sw" style="background:#ef9a9a;"></i>PAPR 热点时刻（I ≥ γ·Ī）</span><span><i class="f12c-sw" style="background:#e57373;"></i>最高电流 3.0 A</span><span><i class="f12c-sw" style="background:#fff9c4;"></i>接近门限但未入选</span><span><i class="f12c-sw" style="background:#ffe082;"></i>候选边</span><span><i class="f12c-sw" style="background:#c8e6c9;"></i>选入 B*</span><span><i class="f12c-sw" style="background:#c62828;"></i>最终势垒</span><span><i class="f12c-sw" style="background:#eceff1;"></i>不可插入 / 待办</span></div>
<div class="f12c-steps">
<div class="f12c-step">
<div class="f12c-step-h">第 1 步：平均电流与热点集合 S</div>
<div class="f12c-line">Ī = (4×0.6 + 2×2.0 + 3×2.4 + 2×3.0 + 3×2.2 + 2×0.8)/16 = 27.8/16 = <b>1.74 A</b></div>
<div class="f12c-line">γ = 1.3（小图演示）→ 热点门限 1.3×1.74 = <b>2.26 A</b></div>
<div class="f12c-slots"><i class="idx">0</i><i class="idx">1</i><i class="idx">2</i><i class="idx">3</i><i class="idx">4</i><i class="idx">5</i><i class="idx">6</i><i class="idx">7</i><i class="idx">8</i><i class="idx">9</i><i class="idx">10</i><i class="idx">11</i><i class="idx">12</i><i class="idx">13</i><i class="idx">14</i><i class="idx">15</i><i>0.6</i><i>0.6</i><i>0.6</i><i>0.6</i><i class="warm">2.0</i><i class="warm">2.0</i><i class="hot">2.4</i><i class="hot">2.4</i><i class="hot">2.4</i><i class="hot2">3.0</i><i class="hot2">3.0</i><i class="warm">2.2</i><i class="warm">2.2</i><i class="warm">2.2</i><i>0.8</i><i>0.8</i></div>
<div class="f12c-line">S = {槽 6, 7, 8, 9, 10}；槽 4–5 的 2.0 A 与槽 11–13 的 2.2 A 低于门限，不算热点。</div>
</div>
<div class="f12c-step">
<div class="f12c-step-h">第 2 步：候选边与得分 s(b) = max I(t)</div>
<div class="f12c-line">可行集 F = {b₁, b₂, b₃}（b₀、b₄ 在融合模式内部，不可插入）</div>
<div class="f12c-nodes"><span class="n">N₀</span><span class="e">b₀ ✗</span><span class="n">N₁</span><span class="e cand">b₁<br/>2.4</span><span class="n">N₂</span><span class="e cand">b₂<br/>3.0</span><span class="n">N₃</span><span class="e cand">b₃<br/>3.0</span><span class="n">N₄</span><span class="e">b₄ ✗</span><span class="n">N₅</span></div>
<div class="f12c-line">T_b₁ = [2, 7] ∋ 槽 6 → s = 2.4；T_b₂ = [4, 11] ∋ 槽 6–10 → s = 3.0；T_b₃ = [7, 14] ∋ 槽 7–10 → s = 3.0</div>
</div>
<div class="f12c-step">
<div class="f12c-step-h">第 3 步：按得分降序排序</div>
<div class="f12c-ord"><i>① b₂：3.0</i><i>② b₃：3.0</i><i>③ b₁：2.4</i></div>
<div class="f12c-line">b₂ 与 b₃ 同分，按"区间起点早者优先"打破平局（[假设] 论文未规定平局规则）：b₂ 起点 4 早于 b₃ 起点 7。</div>
<div class="f12c-line">先筛"与热点相交"再排序，而不是对全部可行边排序——这样前几刀一定落在热点附近。</div>
</div>
<div class="f12c-step">
<div class="f12c-step-h">第 4 步：预算 K = 2 内贪心，每步做联合编译检查</div>
<div class="f12c-greedy"><i class="ok">试 b₂<br/>单独可编译 ✓<br/>B* = {b₂}</i><i class="no">试 b₃<br/>{b₂,b₃} 使 N₃ 成为孤立的单算子子图<br/>联合编译失败 ✗ 跳过</i><i class="ok">试 b₁<br/>{b₂,b₁} 联合可编译 ✓<br/>B* = {b₁, b₂}，达到 K 停止</i></div>
<div class="f12c-line">被跳过的 b₃ 不会被别的边替代——预算 2 已用完，算法返回 B* = {b₁, b₂}。</div>
</div>
<div class="f12c-step">
<div class="f12c-step-h">第 5 步：切分结果（一个 superlayer → 三段）</div>
<div class="f12c-nodes"><span class="n g1">N₀</span><span class="e" style="visibility:hidden;">·</span><span class="n g1">N₁</span><span class="e bar">‖ b₁</span><span class="n g2">N₂</span><span class="e bar">‖ b₂</span><span class="n g3">N₃</span><span class="e" style="visibility:hidden;">·</span><span class="n g3">N₄</span><span class="e" style="visibility:hidden;">·</span><span class="n g3">N₅</span></div>
<div class="f12c-line">{N₀, N₁} ｜ {N₂} ｜ {N₃, N₄, N₅}：最高电流的 N₂ 与 N₃ 被势垒 b₂ 隔开。</div>
<div class="f12c-line">被淘汰的等间隔切分：在 b₁、b₃ 处切会留下相邻的 N₂、N₃ 两个高电流块；在 b₀、b₂ 处切则 b₀ 根本不可编译。</div>
</div>
<div class="f12c-step">
<div class="f12c-step-h">第 6 步：对电流波形的影响（假设性推演）</div>
<div class="f12c-line">切分前（16 ms）：</div>
<div class="f12c-slots" style="grid-template-columns:repeat(16,30px);"><i>0.6</i><i>0.6</i><i>0.6</i><i>0.6</i><i>2.0</i><i>2.0</i><i>2.4</i><i>2.4</i><i>2.4</i><i class="hot2">3.0</i><i class="hot2">3.0</i><i>2.2</i><i>2.2</i><i>2.2</i><i>0.8</i><i>0.8</i></div>
<div class="f12c-line">切分后（16.8 ms，两次落地各加 0.4 ms 低电流间隙）：</div>
<div class="f12c-slots" style="grid-template-columns:repeat(18,30px);"><i>0.6</i><i>0.6</i><i>0.6</i><i>0.6</i><i class="gap">间隙<br/>0.4</i><i>2.0</i><i>2.0</i><i>2.0</i><i class="gap">间隙<br/>0.4</i><i>2.0</i><i>2.0</i><i>2.4</i><i>2.4</i><i>2.2</i><i>2.2</i><i>2.2</i><i>0.8</i><i>0.8</i></div>
<div class="f12c-line">槽 9–10 的 3.0 A → 2.4 A，槽 6–8 的 2.4 A → 2.0 A；峰值 3.0 → 约 2.4 A（−20%），延迟 16 → 16.8 ms（+5%）。这些数值是演示用的假设，真实波形需实测。</div>
</div>
</div>
<div class="f12c-sum"><b>映射到论文的真实例子</b>：MobileNetV4 中 512 通道的 UIR 块序列（Table A2 索引 23–33）被融合成一个 superlayer，产生约 2.6 的 PAPR 峰；Algorithm 1 在索引 22、25、28、31 处插入 4 个势垒（K=4），把这段序列切成每段两个 UIR 块的四个子块，分裂后 PAPR_max 降到 1.64、低于门限 γ=2.0。</div>
<div class="f12c-key">看这张图要抓住的一点：算法只有三件事——用电流阈值圈出热点时刻（第 1 步）、只保留区间与热点相交且编译可行的边（第 2 步）、按局部峰值从高到低切并在每一步确认整图仍能编译（第 4 步）。得分最高的 b₃ 因为会让 N₃ 孤立而被跳过，这正是"联合编译检查"存在的理由。</div>
</div>

## 8. 深入工程实现

本文的"实现"是一个黑盒编译器之外的图重写流程，没有自己的 kernel、tiling 或数据通路。下表按指南的九个维度逐项说明适用性；不适用的维度保留并说明原因。

| 维度 | 适用性 | 说明 |
|---|---|---|
| 数据布局 | 部分适用 | 【原文】权重与激活布局完全由厂商编译器决定，方法不改布局；Q–DQ 对意味着被切开的张量要以量化格式落地一次（§3.2） |
| 循环结构 | 不适用 | 论文不涉及 kernel 内循环，循环由黑盒编译器生成 |
| 内存层次 | 部分适用 | 【推导】势垒强制中间张量从片上回到内存（DDR 或系统缓存），这是 +3.76% 延迟的来源；论文没有测量落地字节 |
| 数据搬运 | 部分适用 | 【原文】分裂用"多一次落地"换"少一次同时突发"；【推导】见 §6.4 的字节估算 |
| 数据复用 | 部分适用 | 【原文】被切开处失去生产者—消费者的片上复用，其余融合保留 |
| 调度 | 适用 | 【原文】重写发生在编译之前；执行区间来自 profiling（Fig. 5），贪心顺序由局部峰值电流决定（Algorithm 1） |
| 并行 | 不适用 | 论文不改变 NPU 内部并行度 |
| 编译实现 | 适用（核心） | 【原文】目标编译器为 Qualcomm HTP（QNN 后端）；Identity/Reshape 会被合并，故用 Q–DQ 对作势垒；可行集 $F$ 需穷举探测；联合编译检查在贪心中逐次执行；部署形态无在线搜索（§3.2、Algorithm 1） |
| 正确性 | 适用 | 【原文】Table 2：MobileNetV4-hybrid-large（timm，ImageNet-1k，448×448）Top-1 84.25% → 最低 83.94%（$K=1$，−0.31 pp），$K=4$ 时 −0.19 pp；Top-5 变化不超过 0.11 pp |

**源码部分**：本节不适用（源码导读）——论文未给出官方代码，无法提供目录、函数名或调用链。上面的流程描述全部来自 §3.2 与 Algorithm 1。

**教学用参考实现：贪心选择**（【推导】仅复现 Algorithm 1 的选择逻辑，编译可行性需要真实的厂商编译器）：

```python
def papr_greedy_split(I, intervals, F, gamma, K, joint_ok=None):
    """I: 逐槽电流；intervals[i] = (t_s_i, t_e_i)；F: 可行边列表 [(i, j)]；
    joint_ok(S) -> bool 由真实编译器提供，默认全部通过。"""
    import numpy as np
    I = np.asarray(I, dtype=float); Ibar = I.mean()
    S = {t for t in range(len(I)) if I[t] / Ibar >= gamma}
    if not S:
        return []
    C = []
    for (i, j) in F:
        ts, te = intervals[i][0], intervals[j][1]
        T = range(ts, te)
        if any(t in S for t in T):
            C.append((max(I[t] for t in T), ts, (i, j)))
    C.sort(key=lambda x: (-x[0], x[1]))            # 得分降序，同分按起点
    joint_ok = joint_ok or (lambda S: True)
    B = []
    for score, _, b in C:
        if len(B) < K and joint_ok(set(B) | {b}):
            B.append(b)
    return B

I = [0.6]*4 + [2.0]*2 + [2.4] + [2.4]*2 + [3.0]*2 + [2.2]*3 + [0.8]*2
intervals = [(0, 2), (2, 4), (4, 7), (7, 11), (11, 14), (14, 16)]
F = [(1, 2), (2, 3), (3, 4)]
B = papr_greedy_split(I, intervals, F, gamma=1.3, K=2,
                      joint_ok=lambda S: S != {(2, 3), (3, 4)})
assert B == [(2, 3), (1, 2)], B
```

## 9. 性能模型与收益来源

本文是测量研究，没有 FLOPs、DDR 字节数或片内峰值的报告，因此无法按 $T_{compute}=F/P$、$T_{memory}=Q/BW$ 建立完整的成本模型；下面只给出能够从论文数据推出的部分，并明确标注估算。

**延迟与能量的收支**【原文 Table 4，MNV4@768】：

| 方案 | NPU 模式 | 延迟 (ms) | 峰值电流 (A) | 平均功率 (W) | 能量 (mJ) |
|---|---|---|---|---|---|
| 基线 | burst | 19.95 | 3.12 | 4.44 | 88.58 |
| 基线 | sustained（频率封顶） | 23.73（+18.9%） | 2.29（−26.6%） | 3.35 | 79.50（−10.3%） |
| 本文 | burst | 20.70（+3.8%） | 1.94（−37.8%） | 4.39 | 90.87（+2.6%） |
| 本文 | sustained | 25.04（+25.5%） | 1.49（−52.2%） | 3.20 | 80.13（−9.5%） |

**【推导】读法**：（1）本文方法在 burst 模式下几乎不改变平均功率，只改变了波形的峰值，所以能量随延迟同比增加；（2）频率封顶降低了平均功率，能量反而下降 10.3%，但延迟增加 18.9%——它是一个更"省电"的方案，而本文方法是一个更"保延迟"的方案；（3）四个点互不支配：本文 burst 比基线 sustained 峰值更低、延迟更短，但能量更高。这是一个典型的三目标（延迟、峰值、能量）Pareto 权衡，而不是单一指标上的改进。

**收益的因果链**：分裂 → 最大 superlayer 被切成子块 → 计算与访存不再全部同时发生 → $I_{\max}$ 下降 37.8% → 由 $k\approx147$ mV/A，DVFS 触发电压下移约 173 mV（推算）→ 在低电量区（Fig. 2 的陡峭段）把可用电压范围向关机阈值方向拓宽。

**代价的因果链**：分裂 → 切割处中间张量落地 + kernel 边界增加 → 延迟 +3.76%，能量 +2.6%；Q–DQ 的再量化带来最多 −0.31 pp 的精度变化。

**适用范围**【原文 Table 1】：PAPR$_{\max}\ge2.0$ 的三个配置（MNV4@512/768/1024）峰值下降 17–40%，延迟增加 2–14%；PAPR$_{\max}<2.0$ 的三个配置（MNV4@224、Hiera-Tiny@224/384）峰值降幅只有 0–23%，延迟却增加 25–36%——原始峰值本来就低，势垒的开销超过了削峰的收益。因此作者把 $\gamma=2.0$ 作为部署门限。

**电流来自哪里——为什么不能用 Roofline 代替电流模型**【推演】。指南给出的 $T_{compute}=F/P$、$T_{memory}=Q/BW$ 可以估计一个 kernel 是算力受限还是带宽受限，但电流峰值并不由其中之一单独决定：算力受限的 kernel 主要是 Cube 阵列的动态功耗，带宽受限的 kernel 主要是 DDR 控制器与 PHY 的功耗，两者叠加时的电流还取决于它们在时间上是否重叠。融合恰恰改变了"是否重叠"。所以一个延迟相同的融合方案与分裂方案，峰值电流可以相差近一倍（3.12 A 对 1.94 A，延迟只差 3.76%）。要在编译器里预测 $I_{\max}$，至少需要三类信息：每个引擎在满载时的电流（可按 $P=\alpha C V^2 f$ 估算或实测）、调度后各引擎的重叠时长、以及 PDN 对该重叠波形的响应（本文的 $k$）。论文用测量代替了前两类信息，这也是它必须逐配置画像的根本原因。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;"><b>要点</b>：本文方法用 +3.76% 延迟、+2.6% 能量换取 −37.8% 峰值电流；频率封顶用 +18.9% 延迟换取 −26.6% 峰值和 −10.3% 能量。两者是 Pareto 前沿上的不同点，可以叠加。</div>

<div class="fig-f12-d">
<style>
.fig-f12-d{background:#fafafa;border:1px solid #e0e0e0;border-radius:6px;padding:12px 14px;margin:14px 0;color:#222;font-size:13px;line-height:1.5;}
.fig-f12-d .f12d-title{font-weight:bold;margin-bottom:4px;}
.fig-f12-d .f12d-legend{font-size:12px;color:#444;margin-bottom:10px;}
.fig-f12-d .f12d-legend span{display:inline-block;margin-right:12px;}
.fig-f12-d .f12d-sw{display:inline-block;width:12px;height:12px;border:1px solid #999;vertical-align:-2px;margin-right:3px;border-radius:2px;}
.fig-f12-d .f12d-panels{display:flex;flex-wrap:wrap;gap:14px;}
.fig-f12-d .f12d-panel{flex:1 1 300px;min-width:300px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:10px 12px;}
.fig-f12-d .f12d-h{font-weight:bold;margin-bottom:6px;}
.fig-f12-d .f12d-group{font-size:12px;color:#555;margin-top:8px;font-weight:bold;}
.fig-f12-d .f12d-bar{display:flex;align-items:center;margin:3px 0;}
.fig-f12-d .f12d-bar .lbl{width:170px;flex:none;font-size:12px;}
.fig-f12-d .f12d-bar .trk{flex:1;background:#eceff1;border-radius:3px;height:16px;min-width:100px;}
.fig-f12-d .f12d-bar .fil{height:16px;border-radius:3px;display:block;min-width:2px;}
.fig-f12-d .f12d-bar .fil.base{background:#ef9a9a;}
.fig-f12-d .f12d-bar .fil.cap{background:#ffe082;}
.fig-f12-d .f12d-bar .fil.ours{background:#a5d6a7;}
.fig-f12-d .f12d-bar .fil.both{background:#ce93d8;}
.fig-f12-d .f12d-bar .val{margin-left:6px;font-size:12px;white-space:nowrap;}
.fig-f12-d .f12d-note{font-size:12px;color:#555;margin-top:2px;}
.fig-f12-d .f12d-cards{display:flex;flex-wrap:wrap;gap:10px;margin-top:12px;}
.fig-f12-d .f12d-card{flex:1 1 170px;background:#fff;border:1px solid #e0e0e0;border-radius:6px;padding:8px 10px;}
.fig-f12-d .f12d-card b{display:block;font-size:18px;}
.fig-f12-d .f12d-card span{font-size:12px;color:#555;}
.fig-f12-d .f12d-key{margin-top:10px;font-size:13px;}
</style>
<div class="f12d-title">图 D（§9）：峰值电流 3.12 A → 1.94 A 只花 +3.76% 延迟——与频率封顶的 Pareto 对比、边界选择的对照，以及换算出的 173 mV DVFS 余量</div>
<div class="f12d-legend"><span><i class="f12d-sw" style="background:#ef9a9a;"></i>基线（原始图，burst）</span><span><i class="f12d-sw" style="background:#ffe082;"></i>基线 + 频率封顶（sustained）</span><span><i class="f12d-sw" style="background:#a5d6a7;"></i>本文分裂（burst）</span><span><i class="f12d-sw" style="background:#ce93d8;"></i>本文分裂 + 频率封顶</span><span>每组按组内最大值归一化；MNV4@768</span></div>
<div class="f12d-panels">
<div class="f12d-panel">
<div class="f12d-h">① Table 4：四个工作点的延迟 / 峰值电流 / 能量</div>
<div class="f12d-group">延迟（ms）</div>
<div class="f12d-bar"><span class="lbl">基线 burst</span><span class="trk"><span class="fil base" style="width:79.7%;"></span></span><span class="val">19.95</span></div>
<div class="f12d-bar"><span class="lbl">基线 sustained</span><span class="trk"><span class="fil cap" style="width:94.8%;"></span></span><span class="val">23.73（+18.9%）</span></div>
<div class="f12d-bar"><span class="lbl">本文 burst</span><span class="trk"><span class="fil ours" style="width:82.7%;"></span></span><span class="val">20.70（+3.8%）</span></div>
<div class="f12d-bar"><span class="lbl">本文 sustained</span><span class="trk"><span class="fil both" style="width:100%;"></span></span><span class="val">25.04（+25.5%）</span></div>
<div class="f12d-group">峰值电流（A）</div>
<div class="f12d-bar"><span class="lbl">基线 burst</span><span class="trk"><span class="fil base" style="width:100%;"></span></span><span class="val">3.12</span></div>
<div class="f12d-bar"><span class="lbl">基线 sustained</span><span class="trk"><span class="fil cap" style="width:73.4%;"></span></span><span class="val">2.29（−26.6%）</span></div>
<div class="f12d-bar"><span class="lbl">本文 burst</span><span class="trk"><span class="fil ours" style="width:62.2%;"></span></span><span class="val">1.94（−37.8%）</span></div>
<div class="f12d-bar"><span class="lbl">本文 sustained</span><span class="trk"><span class="fil both" style="width:47.8%;"></span></span><span class="val">1.49（−52.2%）</span></div>
<div class="f12d-group">能量（mJ）</div>
<div class="f12d-bar"><span class="lbl">基线 burst</span><span class="trk"><span class="fil base" style="width:97.5%;"></span></span><span class="val">88.58</span></div>
<div class="f12d-bar"><span class="lbl">基线 sustained</span><span class="trk"><span class="fil cap" style="width:87.5%;"></span></span><span class="val">79.50（−10.3%）</span></div>
<div class="f12d-bar"><span class="lbl">本文 burst</span><span class="trk"><span class="fil ours" style="width:100%;"></span></span><span class="val">90.87（+2.6%）</span></div>
<div class="f12d-bar"><span class="lbl">本文 sustained</span><span class="trk"><span class="fil both" style="width:88.2%;"></span></span><span class="val">80.13（−9.5%）</span></div>
</div>
<div class="f12d-panel">
<div class="f12d-h">② Table 3：同样 K=4，边界怎么选（MNV4@768，burst）</div>
<div class="f12d-group">峰值电流（A）</div>
<div class="f12d-bar"><span class="lbl">原始（不切）</span><span class="trk"><span class="fil base" style="width:100%;"></span></span><span class="val">3.12</span></div>
<div class="f12d-bar"><span class="lbl">随机选边（3 个种子）</span><span class="trk"><span class="fil cap" style="width:84.9%;"></span></span><span class="val">2.65（2.50–2.74）</span></div>
<div class="f12d-bar"><span class="lbl">等间隔选边</span><span class="trk"><span class="fil cap" style="width:80.4%;"></span></span><span class="val">2.51</span></div>
<div class="f12d-bar"><span class="lbl">PAPR 引导（本文）</span><span class="trk"><span class="fil ours" style="width:62.2%;"></span></span><span class="val">1.94</span></div>
<div class="f12d-group">延迟（ms）</div>
<div class="f12d-bar"><span class="lbl">随机选边</span><span class="trk"><span class="fil cap" style="width:98.6%;"></span></span><span class="val">20.88</span></div>
<div class="f12d-bar"><span class="lbl">等间隔选边</span><span class="trk"><span class="fil cap" style="width:100%;"></span></span><span class="val">21.17</span></div>
<div class="f12d-bar"><span class="lbl">PAPR 引导（本文）</span><span class="trk"><span class="fil ours" style="width:97.8%;"></span></span><span class="val">20.70</span></div>
<div class="f12d-note">等间隔把时间均分，可能一刀都没落在热点两侧；PAPR 引导先筛相交边再排序，峰值比等间隔低 29%，延迟反而更短。</div>
</div>
</div>
<div class="f12d-cards">
<div class="f12d-card"><b>3.12 → 1.94 A</b><span>峰值电流 −37.8%（MNV4@768，K=4 势垒）；PAPR_max 2.60 → 1.64</span></div>
<div class="f12d-card"><b>+3.76%</b><span>延迟 19.95 → 20.70 ms；能量 88.58 → 90.87 mJ（+2.6%），平均功率 4.44 → 4.39 W 几乎不变</span></div>
<div class="f12d-card"><b>≈173 mV</b><span>DVFS 余量（推算）= 1.18 A × 147 mV/A；Fig. 6 实测约 170 mV（3.45 V → 3.28 V）</span></div>
<div class="f12d-card"><b>147 mV/A</b><span>斜率 k 的探索性拟合（Fig. 4）；关联而非因果，作者不主张可迁移到其他设备</span></div>
<div class="f12d-card"><b>γ = 2.0</b><span>部署门限：PAPR_max ≥ 2.0 的配置峰值降 17–40%、延迟 +2–14%；低于 2.0 的配置延迟反而 +25–36%</span></div>
<div class="f12d-card"><b>−0.31 pp</b><span>Top-1 最大变化（K=1）；K=4 时为 −0.19 pp，变化来自 Q–DQ 的量化噪声</span></div>
</div>
<div class="f12d-key">看这张图要抓住的一点：四个工作点互不支配——本文 burst 比基线 sustained 峰值更低、延迟更短，但能量更高；频率封顶是"省电"方案，分裂是"保延迟"方案，两者可以叠加到 1.49 A。而 Table 3 说明收益不来自"切了几刀"，而来自"切在哪里"：同样 4 刀，等间隔只能到 2.51 A。</div>
</div>

## 10. 实验结果与证据

| 实验 | 硬件与配置 | Baseline | 指标与结果 | 支持的结论 | 限制 |
|---|---|---|---|---|---|
| DVFS 触发电压 vs 峰值电流（Fig. 4） | Xperia 1 VI，外部供电按约 10 mV 步进扫描，每箱 5 次测量 | 不同峰值电流的模型 | 探索性拟合斜率 0.147 V/A；约 3.22 V 处为关机主导区 | 峰值电流越高，DVFS 越早触发 | 关联而非因果；无置信区间；模型与 kernel 差异混杂 |
| PAPR 热图与层区间（Fig. 5） | MNV4@768，$\gamma=2.0$，$K=4$ | 原始融合 | 融合 UIR 序列产生约 2.6 的 PAPR 峰；分裂后低于 $\gamma$ | 热点与融合块对应 | 单模型、单分辨率 |
| 主结果（Table 1） | 两个模型、六个分辩率，强制分裂（无门限） | 原始图 | MNV4@768：延迟 19.95→20.70 ms，峰值 3.12→1.94 A，PAPR$_{\max}$ 2.60→1.64，能量 88.58→90.87 mJ；@512 峰值 −40% 但延迟 +14%；低 PAPR 配置无收益 | 收益集中在 PAPR$_{\max}\ge2.0$ 的配置 | 强制分裂含低 PAPR 的反例，不是部署策略的输出 |
| 精度（Table 2） | MNV4-hybrid-large，448×448 | $K=0$：84.25% | $K=1$：83.94%（−0.31 pp）；$K=4$：84.06%（−0.19 pp） | Q–DQ 势垒对精度影响小 | 单模型；未报告 Q–DQ 的量化参数 |
| 边界打分（Table 3） | MNV4@768，$K=4$ | 等间隔、随机（3 个种子） | PAPR：1.94 A / 20.70 ms；等间隔：2.51 A / 21.17 ms；随机：2.65 A（2.50–2.74）/ 20.88 ms | 热点引导的边界选择是必要的 | 只有 3 个随机种子 |
| 电压扫描（Fig. 6） | MNV4@768，每点 100 次推理平均 | 原始版本 | 原始约 3.45 V 起延迟上升；分裂版稳定到约 3.28 V | 分裂把 DVFS 触发电压下移 | 单模型；阈值口径与 Fig. 4 略有差异 |
| 与频率封顶对比（Table 4） | MNV4@768 | burst / sustained | 见 §9 表 | 方法与封顶正交、可叠加 | 未测两者叠加时的延迟/能量 Pareto 全貌 |

**口径核对一：3.76%**【推导】。$20.70/19.95-1=3.76\%$；Table 4 四舍五入为 +3.8%，Table 1 写作 1.04×，摘要与结论用 3.76%，三处一致。峰值降幅 $1-1.94/3.12=37.8\%$，§5.3 写作 38%，也一致。

**口径核对二：173 mV 是推算值**【原文 + 推导】。Eq. (5) 把实测电流降幅 1.18 A 乘以拟合斜率 147 mV/A 得到 173 mV；作者在 §5.7 称 147 mV/A 与 173 mV 都是"探索性估计而非校准的迁移定律"。Fig. 6 的直接测量给出约 170 mV（3.45 → 3.28 V），与推算相符，但这是同一模型、同一设备的内部对比。

**口径核对三：Fig. 4 与 Fig. 6 的阈值差异**【推导】。Fig. 4 的题注把"关机主导区"标在 $V_{\mathrm{LVC}}\approx3.22$ V，正文也称推理在约 3.22 V 时因 OS 关机而不可持续（§5.5）；Fig. 6 的题注则写"接近关机阈值（约 3.28 V）"。两个数字相差约 60 mV，论文没有解释差异来源——可能是"低压关机（LVC）区间"与"延迟开始剧增的位置"两种定义不同。读者引用"关机阈值"时应注明出自哪张图。

**公平性**。作者为隔离 NPU 负载压低了 CPU 与 DRAM 频率、消除了后台进程并扣除空闲功率（§4.1）；在模型间插入等待以拉平平均功率，使峰值差异不被平均负载混淆（§4.2）；电压扫描在 25 °C 下进行并留出冷却时间。这些做法是严谨的。不足之处：（1）强制分裂的 Table 1 包含了低 PAPR 的配置，读者应把 @224 与 Hiera-Tiny 的行理解为"为什么需要门限"的反例，而不是方法的效果；（2）与频率封顶的比较只在一个模型、一个分辨率上进行；（3）没有报告 Q–DQ 势垒引入的量化参数与落地字节，使 §6.4 的代价拆分只能估算；（4）单设备、单编译器版本。

**精度是否受损**：Table 2 显示 Top-1 最多下降 0.31 pp，且 $K$ 增大后反而回升（−0.19 pp @ $K=4$），说明变化主要来自插入位置的量化噪声而非势垒数量。

**证据强度与还缺什么**【推导】。这篇论文的证据链是"关联（Fig. 4）→ 机制（Fig. 5 的热点与融合块对应）→ 干预（Table 1 的切分前后对比）→ 对照（Table 3 的边界选择、Table 4 的频率封顶）→ 直接观测（Fig. 6 的电压扫描）"，结构完整。要让它成为可迁移的结论，还缺四类证据：（1）斜率 $k$ 的置信区间与跨设备重复；（2）逐势垒的延迟与字节拆分，用来验证 §6.4 的代价模型；（3）更多模型家族，特别是没有 UIR 这种长同构序列的模型；（4）与"编译器内部直接禁止融合"的对照，以分离 Q–DQ 量化噪声与切分本身的影响。读者在自己的平台上复现时，应把这四项作为实验设计的要求。

## 11. 局限性与反例

1. **只在"大 superlayer"上有效**【原文】：融合很少时没有可切的危险块，方法收益有限；CPU/GPU 后端通常不做激进融合，superlayer 本身难以形成（§5.7）。
2. **门限以下强行分裂是反例**【原文 Table 1】：Hiera-Tiny@224 的 PAPR$_{\max}=1.53$，强制分裂后峰值只从 1.74 A 变为 1.36 A 但延迟 +36%，@384 的峰值几乎不变（2.07 → 2.06 A）而延迟 +25%。验证方法：部署前先测 PAPR$_{\max}$，低于门限不切。
3. **需要逐配置的离线测量与编译探测**【原文】：每条边都要试编译一次，每个模型—分辨率—编译器版本都要重新画像；作者把"从算子图特征静态预测峰值功率、免测量"列为未来工作（§6）。
4. **回归的统计强度不足**【原文】：没有置信区间与假设检验，147 mV/A 与 173 mV 都是探索性估计（§5.7）。
5. **能量不是收益**【推导】：burst 模式下能量 +2.6%；若部署目标是延长续航而非稳定帧率，频率封顶更合适（−10.3% 能量）。
6. **Q–DQ 不是零成本势垒**【原文】：理想的等价算子更好，但会被 HTP 折叠；Q–DQ 引入了量化噪声（§3.2）。
7. **$k$ 的常数假设**【推导】：斜率把脉冲形状的影响折叠进去，上升沿更陡的 superlayer 实际跌落更大；跨设备必须重新拟合（§5.5）。
8. **动态形状与多分支**【推导】：边界集合 $B^*$ 是对一个"模型—分辨率—编译器"配置离线求得的；Table A1 虽然显示 MobileNetV4 在四个分辨率下选中了相同的索引，但 Table 1 显示各分辨率的 PAPR 与收益差异很大，所以"位置相同"不代表"门限相同"。对运行动态形状（例如相机预览与拍照两种分辨率）的应用，需要为每个形状各备一份产物，或按最大 PAPR 的形状保守处理。多分支图的难点在于峰值可能来自多条分支的叠加而不是单个 superlayer，此时切开某条分支未必降低叠加峰值。

**值得验证的反例**【假设】：对一个已经按 depth-first 跨层融合（为省 DDR 而把多层合并成行级流水）的端侧 NPU 图，融合的目的是省搬运，其电流突发来自连续的 Cube 满载 + DMA 满载。如果按本文方法在层间插入势垒，会同时失去融合省下的 DDR 带宽。验证方法：在目标 NPU 上分别测量"融合图"与"势垒图"的 $I(t)$、DDR 字节与延迟，画出（延迟、DDR 字节、峰值电流）三维散点，看势垒图是否落在 Pareto 前沿上；若融合图的峰值电流不超过 DVFS 安全线，则不应切分。

## 12. 面向端侧 AI 编译器的工程迁移

**适用性判断**。本文的平台是 Qualcomm HTP，但其核心信息对任何做激进融合的端侧 NPU 编译器都成立：融合决策应把峰值电流作为第三个目标，与延迟、DDR 字节并列。端侧 NPU（带 UB、Cube/Vector 引擎、DVFS）与 HTP 的差异在于：我们有编译器内部信息（tiling、融合组、DMA 调度），不必完全依赖黑盒探测，可以把"电流形状"直接纳入融合与调度的代价模型。

| 论文机制 | 对应业务问题 | 可复用思想 | 硬件差异 | 所需改造 | 验证指标 |
|---|---|---|---|---|---|
| 峰值电流 → DVFS 触发电压的因果链（Eq. (1)(2)、Fig. 4） | 低电量时端侧推理延迟抖动 | 用电压扫描 + 电流同步测量建立本平台的 $k$（mV/A）与安全峰值 | 端侧 SoC 的 PDN 参数不同，$k$ 必须重新拟合 | 在开发板上用外部电源做一次电压扫描，标定 $k$ 与 $V_{\mathrm{th}}$ | 每模型峰值电流、DVFS 触发电压 |
| PAPR 热点 = 电流峰值与层区间对齐（Fig. 5） | 找出哪个融合组造成突发 | 把 profiling 的逐层时间戳与电流波形对齐 | NPU profiling 可给出逐 kernel 起止时间，对齐更精确 | 在 profiling 工具中导出 kernel 时间戳并与时序电流做互相关 | 热点定位误差（ms） |
| Q–DQ 势垒阻止合并（§3.2） | 黑盒编译器下的强制切分 | 用编译器无法折叠的算子做边界 | 自研编译器可直接加"禁止融合"标注，不需要 Q–DQ，也避免量化噪声 | 图 IR 增加 `no_fuse` 边属性，融合 pass 读取 | 精度变化（应为 0）、编译成功率 |
| 编译可行边集 $F$ 的穷举探测（Eq. (4)） | 切分位置受编译器约束 | 先筛可行集再贪心 | 自研编译器可静态判定可行性，省去试编译 | 在融合 pass 中暴露"可切边界"查询 | 探测时间 |
| 贪心 + 预算 $K$ + 联合编译检查（Algorithm 1） | 限制延迟开销 | 按局部峰值降序切，代价到预算即停 | 自研编译器可用真实延迟代价替代固定预算 | 代价模型中加"切分代价"项（落地字节 + kernel 启动） | 延迟增量、峰值降幅 |
| 与频率封顶正交可叠加（Table 4） | 多级功耗管理 | 先用编译器重塑波形，再用 DVFS 兜底 | 端侧 NPU 的 DVFS 策略由 SoC 厂商决定 | 在 runtime 把"峰值预测"交给 DVFS 策略 | 叠加后的峰值与延迟 |
| 门限 $\gamma$ 与"低 PAPR 不切"（§5.3） | 避免无收益的切分 | 收益与 PAPR$_{\max}$ 强相关 | 平台不同门限不同 | 把 PAPR$_{\max}$ 作为是否启用的开关 | 无收益切分的比例 |

**融合 pass 的代价模型加入"峰值电流"维度**【推演】。设候选融合方案 $x$ 的三个度量：延迟 $T(x)$、DDR 字节 $D(x)$、峰值电流 $I_{\max}(x)$。传统融合 pass 最小化 $T$ 或 $D$；depth-first 跨层融合正是通过让一个 tile 连续流过多个层来最小化 $D$，这天然拉长了连续高负载的时长。加入峰值维度后有三种处理方式：

1. **约束式**：$\min T(x)$ s.t. $I_{\max}(x)\le I_{\mathrm{safe}}$，$I_{\mathrm{safe}}=(V_{\mathrm{src,min}}-V_{\mathrm{th}})/k$ 由平台标定给出。$I_{\max}(x)$ 可用"融合组内同时活跃的引擎数 × 单引擎电流"做一阶估计，再用实测校正。
2. **惩罚式**：$\min\ T(x)+\lambda_D D(x)+\lambda_I\max(0,I_{\max}(x)-I_{\mathrm{safe}})$，$\lambda_I$ 很大时退化为约束式。
3. **Pareto 式**：对每个候选融合边界保留（延迟、字节、峰值）三个值，维护非支配集，由运行时按电量选择——电量充足时选字节最优的 depth-first 方案，电量低时切换到峰值最优的方案。

**与 Depth-First 融合的冲突**【推演】。Depth-First 融合省 DDR 的机制是"中间行块留在 UB、下一层立刻消费"，所以计算是连续的，DMA 与 Cube 同时满载，电流波形是"平台状"；本文的方法则要在这种连续计算中插入落地与边界，直接抵消融合省下的搬运。两者的冲突本质是：**省搬运要求连续，稳电压要求间歇**。可行的折中：（1）**不切断融合，只削平波形**——在行级流水内调整 DMA 与计算的相位，让 DMA 的突发与 Cube 的突发错开（例如把下一 tile 的预取分两次、与计算段交错），这降低的是 $L\,\mathrm{d}I/\mathrm{d}t$ 项而非 $R I$ 项，可能在不增加字节的情况下降低瞬时跌落；（2）**用 Vector 算子做"软间歇"**——在融合组内安排一个低电流的 Vector 段（量化、激活）作为天然间隙，优先让融合边界落在这些位置；（3）**按电量切换方案**——维护"融合图"与"势垒图"两份编译产物，运行时根据 $V_{\mathrm{src}}$ 余量选择，这正是 Pareto 式的落地形式。

**多分支 DAG 上的推广**【推演】。多分支汇合点的峰值电流来自多条分支同时活跃；与直线图不同，这里的"切分"可以是**错峰**而非"切断"：把两条分支的执行在时间上错开半拍，使它们的 DMA 突发不重叠。这需要编译器在分支调度时有"电流预算"的概念——同一时刻活跃的高电流引擎不超过配额。

**把问题写成规划形式**【推演，属于迁移建议而非论文结论】。固定参数：各引擎满载电流 $I_{Cube}$、$I_{Vec}$、$I_{DMA}$，平台灵敏度 $k$ 与阈值 $V_{\mathrm{th}}$，安全峰值 $I_{\mathrm{safe}}$，kernel 启动与落地的固定开销 $\lambda_b$，每字节落地代价 $\lambda_d$。决策变量：融合边界集合 $B$（即哪些边禁止融合）、行级 tile 高度、DMA 与计算的相位偏移。状态：当前活跃的引擎集合及其剩余时长、UB 中驻留的行块、流水线各阶段进度、正在叠加的电流估计值 $\hat I(t)$。约束：依赖合法、UB 容量、$B$ 中的边必须是可落地的张量边界、精度（落地一次量化）。目标 A：最小化延迟；目标 B：最小化 DDR 字节；目标 C：$\max_t\hat I(t)\le I_{\mathrm{safe}}$。小规模子图可以穷举 $B$ 与相位组合建立 oracle；大规模图按"直线段 + 汇合点"分解，直线段内用贪心（Algorithm 1 的思路），汇合点用错峰。状态转移正确性要求记录"哪些行块已被哪些后继消费"以及"当前叠加的电流估计"，前者决定能否释放 UB，后者决定能否再启动一个高电流引擎。

## 13. 最小可行实验与落地路线

| 阶段 | 实验内容 | 对照方案 | 采集指标 | 验收条件 |
|---|---|---|---|---|
| E0 | 在目标端侧板卡上建立 Baseline：外部供电 + 电流同步采集 + 电压扫描，标定本平台的 $k$ 与 $V_{\mathrm{th}}$；对 MobileNetV4 类模型记录逐层时间戳 | 原始编译输出 | 峰值电流、PAPR$_{\max}$、延迟、DVFS 触发电压 | 三次重复的峰值偏差 < 5%；触发电压可复现 |
| E1 | 最小子图：Conv→BN→Act→Conv 的融合组 vs 插入禁止融合边；再比较"切断"与"错开 DMA 相位"两种削峰方式 | 完全融合 | 峰值电流、延迟、DDR 字节 | 切断后峰值可测地下降；错峰方式在字节不变时 dI/dt 下降 |
| E2 | 多层子图：UIR 风格的块序列，$K=1\dots4$；比较 PAPR 引导、等间隔、随机三种边界选择 | 等间隔/随机 | 峰值、延迟、精度、Pareto 散点 | PAPR 引导的峰值低于另两者，延迟增量 < 阈值（由业务确定） |
| E3 | 整网：MobileNetV4 或业务模型，在低电量电压下比较融合图 / 势垒图 / 频率封顶 / 叠加 | 原始编译器方案 | 端到端延迟随电压变化、能量、帧率稳定性 | 势垒图稳定延迟的电压下限低于融合图；精度不变 |

- **输入与硬件**：E1 用 $224\times224$ 输入的单个块序列；E3 用 $768\times768$。
- **变量**：势垒数量 $K$、边界选择策略、DMA/Cube 相位、DVFS 模式。
- **采样方法**：每个电压点 100 次推理取平均；每个峰值电流箱 5 次测量；25 °C、充分冷却。
- **预期现象**【假设】：PAPR$_{\max}\ge2$ 的配置切分后峰值下降 20–40%，延迟增加 2–5%；错峰方式对 dI/dt 敏感的平台效果更明显。
- **失败判据与排查**：若切分后峰值不降，检查编译器是否仍把子图调度到同一时间窗（用逐 kernel 时间戳确认）；若延迟激增，检查落地字节是否过大，应把边界移到张量更小的位置。
- **建议模块**【推演】：图 IR 的 `no_fuse` 边属性；融合 pass 的峰值电流估计器（按活跃引擎数）；profiling 的电流—时间戳对齐导出；runtime 的双产物（融合图/势垒图）按电量切换。优先级：E0 的电压扫描与 E1 的切分实验可在一到两天内完成；相位调度与双产物切换属长期改造。

## 14. 论文总结与知识卡片

**一句话思想**：编译器的激进融合把计算压成电流突发，低电量时提前触发 DVFS；用实测 PAPR 热点引导、在编译前插入少量势垒切开最危险的 superlayer，可以用很小的延迟代价换回电压余量。

**核心问题**：融合在逻辑域最优，在物理域可能有害；编译器对电压无感，外部 DVFS 又过于粗粒度。

**关键公式**：$\Delta V(t)\approx R\,I(t)+L\,\mathrm{d}I/\mathrm{d}t$；$V_{\mathrm{term}}=V_{\mathrm{src}}-\Delta V$；$\mathrm{PAPR}(t)=I(t)/\bar I$；$V_{\mathrm{src}}^{*}\approx V_{\mathrm{th}}+k\,I_{\max}$，$k\approx147$ mV/A（探索性）；$\Delta V_{\mathrm{DVFS}}=1.18\ \mathrm{A}\times147\ \mathrm{mV/A}\approx173$ mV（推算）。

**核心算法**：Algorithm 1——热点集合 $S$ → 可行候选 $C$ → 按局部峰值降序贪心 → 联合编译检查 → 至多 $K$ 个 Q–DQ 势垒。

**收益机制**：切开最大 superlayer，使计算与访存不再全部同时发生；峰值 −37.8%，延迟 +3.76%，能量 +2.6%。

**局限**：需逐配置测量；单平台；回归无置信区间；低 PAPR 时无效；能量不是收益；Q–DQ 有量化噪声。

**工程迁移价值**：融合 pass 的代价模型应加入峰值电流维度；自研编译器可用 `no_fuse` 标注替代 Q–DQ；与 depth-first 融合的冲突可用"错峰而非切断"与"按电量切换产物"化解。

**下一步实验**：E0 标定本平台的 $k$；E1 验证切断与错峰两种削峰方式。

**可迁移的设计原则**：

1. **融合的代价模型要有物理维度**——延迟与字节之外加入峰值电流或功率；适用于有 DVFS/低压保护的电池供电设备，不适用于供电充裕的云端或桌面设备。
2. **只切造成热点的那一刀**——用测量定位边界比盲目等间隔切分有效（1.94 A 对 2.51 A）；不适用于没有大 superlayer 的图。
3. **先门限后切分**——PAPR$_{\max}$ 低于平台门限（本文 2.0）时不要切；门限需按平台重新标定。
4. **波形与平均值分开优化**——频率封顶改平均值，分裂改波形，两者正交；选择取决于目标是省电还是稳延迟。
5. **黑盒编译器的接口是图**——当无法改编译器时，用编译器无法折叠的算子表达意图；代价是精度噪声，自研编译器应提供显式标注。

## 15. 学习效果测试

1. 【概念选择】本文所说的"superlayer"是指：A. 网络中参数最多的层；B. 编译器把多个连续算子融合成的一个执行单元；C. 电池的保护电路；D. 一种量化格式。
2. 【概念选择】作者用 Q–DQ 对而不是 Identity 作为势垒，原因是：A. Q–DQ 不占算力；B. 目标编译器会合并 Identity 与 Reshape，使势垒失效；C. Q–DQ 能降低峰值电流；D. Q–DQ 不影响精度。
3. 【概念选择】与频率封顶相比，PAPR 分裂的特点是：A. 平均功率下降更多；B. 延迟增加更多；C. 峰值下降更多而延迟增加更少，但能量略增；D. 能量下降更多。
4. 【公式推导】某平台测得 $k=120$ mV/A，某模型峰值电流 2.80 A，DVFS 触发电压 3.36 V。求隐含的硬件阈值 $V_{\mathrm{th}}$；若把峰值降到 2.20 A，触发电压变为多少？
5. 【公式推导】已知某配置延迟 12.0 ms、平均功率 3.0 W、PAPR$_{\max}=2.4$。求 $\bar I$、$I_{\max}$ 与隐含轨压；若延迟增加 4% 而平均功率不变，能量变化多少？
6. 【算法手推】用 §7.3 的图与电流，但把 $\gamma$ 改为 1.5，重新计算 $S$、候选集 $C$、排序结果与 $K=2$ 时的 $B^*$（联合检查规则不变）。
7. 【算法手推】在 §7.3 中，若 $F=\{b_1,b_3\}$（$b_2$ 不可编译），Algorithm 1 会返回什么？被切出的子图是什么？这对 3.0 A 的热点有何影响？
8. 【工程设计】你要在自研 NPU 编译器的融合 pass 中加入峰值电流约束。请写出代价函数、$I_{\max}(x)$ 的一阶估计方法，以及需要从 profiling 获取的三类数据。
9. 【工程设计】某端侧网络已做 depth-first 跨层融合以节省 DDR，但低电量下峰值电流过高。请设计一个"不切断融合"的削峰方案，并说明它主要降低 $RI$ 项还是 $L\,\mathrm{d}I/\mathrm{d}t$ 项。
10. 【反例分析】某模型的 PAPR$_{\max}=1.4$，团队仍按等间隔插入了 4 个势垒。预测会发生什么，并用 Table 1 的哪一行作为依据？

## 16. 后续阅读建议

**前置论文**：
- 本文引用的 PDN 与电压跌落文献 [7]、[2]（题名见原文参考文献）——理解 $R$、$L$ 两项的物理来源，对应 §3.1。
- Ernst et al., *Razor: A Low-Power Pipeline Based on Circuit-Level Timing Speculation*（IEEE Micro 2003）——电路级如何减少电压裕量，对应 §2.2 的对照。
- 本文引用的 di/dt stressmark 工作 [12]——如何用周期性电流脉冲表征最坏跌落，对应 §2.2。

**直接相关论文**：
- 本文引用的 SparseDroop [19]——硬件错峰调度降低 $L\,\mathrm{d}I/\mathrm{d}t$，与本文的编译器方法对照，对应 §2.2。
- 本文引用的 Korch [11]——为吞吐做算子分裂，与本文"为电流做分裂"目的相反，对应 §2.1。
- 本文引用的 MONAS [10]——NAS 中的标量峰值功率约束，对应 §2.1。
- 本系列第 10、11 篇（FlexViT、CNN-BiLSTM）——讨论了"depth-first"在工作集与存储上的收益；本文补充了它在电流波形上的代价。

**后续改进方向**【推演】：从算子图特征静态预测峰值功率以免除逐配置测量（作者列为未来工作）；在自研编译器中用相位调度削平 dI/dt 而不增加字节；把 DVFS 策略与编译产物的 Pareto 集合联动。建议阅读顺序：先读 §3.1–3.2 与 Algorithm 1 并手推 §7.3，再读 §5.1、§5.5 两张电压图并对照 §10 的口径核对，最后带着 §12 的问题思考自己编译器的融合代价模型。

## 17. 参考资料

1. 原文：[Mitigating Compiler Fusion-Induced Power Bursts in Mobile NPU Inference as the Battery Depletes](https://arxiv.org/abs/2607.16555)，arXiv:2607.16555v1，2026-07-17。
2. 本文引用的编译侧工作：NetAdapt [26]、AMC [8]、FBNet [23]、Once-for-All [1]、HAQ [22]、MONAS [10]、Korch [11]（题名与出处见原文参考文献）。
3. 本文引用的硬件侧工作：Razor [5]、主动 guardband 管理 [14]、di/dt stressmarks [12]、SparseDroop [19]（题名与出处见原文参考文献）。
4. 本文引用的模型：MobileNetV4 [18]、Hiera [21]（题名与出处见原文参考文献）。
5. 本系列相关篇目：第 10 篇 FlexViT、第 11 篇 CNN-BiLSTM 加速器。

<!-- 事实核对记录
1. 【原文核对】Table 1（六组延迟/峰值/平均功率/PAPR/能量）、Table 2（K=0..4 的 Top-1/Top-5）、Table 3（1.94/2.51/2.65 A）、Table 4（四行延迟/峰值/功率/能量及其百分比）、Fig. 4 斜率 0.147 V/A 与 V_LVC≈3.22 V、Fig. 6 的 3.45 V/3.28 V、Eq. (5) 的 173 mV、附录 Table A1（索引 22/25/28/31 与 1/3）均对照 arXiv HTML v1（2026-07-17）。
2. 【口径标注】3.76% 由 20.70/19.95 复算；173 mV 为 Eq. (5) 的推算值（1.18 A × 147 mV/A），非直接测量；Fig. 4 与 Fig. 6 的关机阈值（3.22 V 与 3.28 V）不一致，论文未解释。
3. 【推演标注】隐含轨压约 3.7 V、反推的 V_th≈3.0 V、每势垒约 0.19 ms、落地张量约 0.29 MB（假设特征图 24×24×512）均为本文估算；论文未给出。
4. 【假设标注】§7.3 小图中的平局规则、联合编译失败的原因、分裂后的电流波形均为演示用假设；Algorithm 1 本身未规定平局规则。
5. 【无论文代码】论文未给出代码链接，§8 源码导读标注不适用；§8 的"循环结构""并行"两个维度标注不适用。
6. 【会议信息】论文正文未标注会议或期刊，本文不写。
-->
