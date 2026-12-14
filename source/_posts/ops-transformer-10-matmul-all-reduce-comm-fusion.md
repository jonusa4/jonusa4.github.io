---
title: ops-transformer 算子精读（10）：通信-计算融合——matmul_all_reduce 的重叠设计
date: 2026-12-14 15:00:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, HCCL, AllReduce, 张量并行, 通信计算融合]
math: true
mermaid: true
---

> 基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`）阅读源码整理。所有代码片段均直接摘自仓库，文中的文件路径相对于仓库根目录。本文只讲 A2（`ascend910b`，`__CCE_AICORE__ == 220`）上非量化主路径；量化、权重伪量化、950（`arch35`）与 310P（`arch31`）路径只在表格里概括。

## 0. 为什么讲这个算子（岗位视角）

前面九篇讲的都是"单卡算子"：数据在一张卡的 GM → UB → Cube/Vector 之间流动。从这一篇开始进入 `mc2/` 目录——**矩阵乘和集合通信融合在一起的算子**（MC2 = MatMul + Communication fusion）。`matmul_all_reduce` 是其中最基础、也最能说明"通算融合"思想的一个：它把张量并行（Tensor Parallel，TP）里"先做行并行 MatMul、再对结果做 AllReduce"的两步合成一个算子。

| 岗位 JD 关键词 | 本算子对应的技术点 | 本文对应章节 |
|---|---|---|
| 张量并行 / TP / Megatron 行并行、列并行 | `AllReduce(x1 @ x2)` 的数学对应哪一种切分方式 | §1.2 |
| HCCL 集合通信、通信域 | `group` 属性 = `HcclGetCommName` 返回的通信域名；AllReduce 由 AICPU 侧的 HCCL 执行 | §2.2、§4.3 |
| 通信-计算重叠 / 通算融合 | MatMul 按 M 切成若干轮，每轮算完 `Commit` 一次，通信与下一轮计算重叠 | §4.3、§5 |
| Tiling / 性能模型 | 用矩阵乘耗时模型和通信耗时模型决定切几轮（"公式化 tiling"） | §3.3 |
| Ascend C 混合核编程 | `MIX_AIC_1_2`：1 个 Cube 核 + 2 个 Vector 核一组，`SyncAll<false>()` 做 Cube-Vector 同步 | §4.1、§4.5 |
| 多卡调试 | `HCCL_DETERMINISTIC`、`HCCL_BUFFSIZE`、`debugMode` 等开关 | §5.4 |

一个必须先说清楚的边界：**算子本身对"哪一维是切出来的"一无所知**。接口文档只定义了本卡的 `x1 (m, k)`、`x2 (k, n)`、输出 `(m, n)`，切分方式是上层框架的事。本文 §1.2 会从数学上说明：只有"按 K 切"（行并行）的局部结果求和才有意义，这也是 TP 中 AllReduce 出现的位置。

## 1. 算子是什么

### 1.1 基本信息

| 项目 | 内容（以 `mc2/matmul_all_reduce/README.md` 与 `docs/aclnnMatmulAllReduce.md` 为准） |
|---|---|
| 算子名 / 接口 | `MatmulAllReduce` / `aclnnMatmulAllReduce`（另有 `V2`、`QuantMatmulAllReduce`、`WeightQuantMatmulAllReduce` 等变体） |
| 功能 | 完成 MatMul 计算与 AllReduce 通信融合 |
| 公式（非量化） | `output = AllReduce(x1 @ x2 + bias)`；带残差时为 `AllReduce(x1 @ x2 + bias + x3)` |
| 输入 x1 | MatMul 左矩阵，`(b, s, k)` 或 `(m, k)`，2–3 维，不支持转置；非量化路径 FP16 / BF16 |
| 输入 x2 | MatMul 右矩阵，必须二维 `(k, n)`，k 轴与 x1 相等；支持转置；A2 上支持 ND 和 FRACTAL_NZ |
| 可选输入 | `bias`（一维，长度 n）、`x3`（残差，与输出同 shape）、量化场景的 `dequantScale` / `pertoken_scale` 等 |
| 输出 output | 与 x1 维数相同：`(b, s, n)` 或 `(m, n)` |
| 通信域参数 | `group`（必选属性，通信域名称，由 `HcclGetCommName` 获取）；`reduce_op` 默认 `"sum"`；`comm_turn` 默认 0 |
| 芯片 / 卡数 | Ascend 950PR/950DT 与 Atlas A2 训练/推理系列支持（A3、200I/500 A2 等不支持）；A2：1、2、4、8 卡，950：1、2、4、8、16、32、64 卡；仅支持 HCCS 链路 all mesh 组网 |
| 场景 | 增量（decode）场景不使能 MC2，全量（prefill）场景使能 |

`mc2/` 在仓库里的定位：按 `docs/zh/op_list.md`，它包含 **22 个通信融合算子**，覆盖 AllReduce（`matmul_all_reduce`、`grouped_mat_mul_all_reduce`、`quant_all_reduce`）、AllGather（`all_gather_matmul`）、ReduceScatter（`matmul_reduce_scatter`、`quant_reduce_scatter`）、AllToAll（`matmul_allto_all`、`moe_distribute_dispatch`）以及把两者串起来的 `matmul_all_reduce_add_rms_norm`、`moe_distribute_combine_add_rms_norm` 等。它们共享 `mc2/common/` 下的 tiling 结构、性能模型和 AICPU 通信框架，读懂了 `matmul_all_reduce`，其余的只是"换了集合通信原语 + 换了前后处理"。

### 1.2 数学定义

接口文档给出的非量化公式只有一行：

$$ y = \mathrm{AllReduce}_{\text{sum}}(x_1 \cdot x_2 + b) $$

单看这一行，它就是"本卡做一次矩阵乘，再把结果在通信域内按元素求和"。关键问题是：**什么时候各卡的局部结果相加才是我们想要的？** 把全局矩阵乘 $Y = X W$ 按卡数 $p$ 拆开，有两种方式：

- **按 K 切（行并行，Megatron 的 row-parallel）**：$X$ 沿列切成 $X = [X_0 \mid X_1 \mid \dots \mid X_{p-1}]$，$W$ 沿行切成 $p$ 段 $W_0, W_1, \dots, W_{p-1}$ 上下叠放。第 $r$ 卡算 $Y_r = X_r W_r$，形状都是 $(m, n)$，于是 $Y = \sum_r Y_r$——**各卡局部结果相加 = 完整结果**。这正是 AllReduce 做的事，也是本算子对应的 TP 场景（MLP 的 down-projection、注意力的 out-projection 都是这一类）。
- **按 N 切（列并行，column-parallel）**：$W = [W_0 \mid W_1 \mid \dots]$ 沿列切，每卡算 $Y_r = X W_r$，形状 $(m, n/p)$。各卡结果是完整输出的一段**列**，应当**拼接**而不是求和，对应的通信原语是 AllGather——这就是 §6.4 要概述的 `all_gather_matmul` 一族。

所以文档里"每卡负责 N/8 还是 K/8"的答案是：**`matmul_all_reduce` 对应按 K 切**。每卡的 `x1` 是 $X$ 的一段列 `[m, K/p]`，`x2` 是 $W$ 的一段行 `[K/p, n]`，局部输出是完整的 `[m, n]`。文档没有"分块输入"参数，因为切分由调用方完成；算子只看到本卡的 `(m, k)`、`(k, n)`。

按 K 切时 `bias` 要小心：公式是 $\sum_r (X_r W_r + b)$，如果 8 张卡都传同一个 `b`，结果会加上 8 次。源码里没有看到按 rank 区分 bias 的逻辑（tiling 和 kernel 都是原样把 `biasGM` 交给 MatMul），因此行并行场景下 bias 应只在一个 rank 上传入或在通信之后再加——这是按公式推断的结论，**待确认**。

### 1.3 贯穿全文的 shape 例子

取 TP = 8 卡、tokens（M）= 1024、全局 K = 4096、全局 N = 4096、BF16（2 字节）。按 K 切后每卡：

<div style="display:flex;gap:4px;align-items:center;margin:8px 0;flex-wrap:wrap;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">M = 1024 tokens</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">K/p = 4096/8 = 512 → x1 每卡 [1024, 512]</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">N = 4096 → x2 每卡 [512, 4096]</span>
  <span style="background:#fce4ec;padding:4px 8px;border-radius:4px;">局部输出 y_r = [1024, 4096]</span>
  <span style="background:#f3e5f5;padding:4px 8px;border-radius:4px;">AllReduce 后每卡得到完整 Y = [1024, 4096]</span>
</div>

各张量在本卡上的字节数（BF16）：

| 张量 | shape | 元素数 | 字节数 |
|---|---|---|---|
| x1（激活分片） | [1024, 512] | 524,288 | 1,048,576 B = **1 MB** |
| x2（权重分片） | [512, 4096] | 2,097,152 | 4,194,304 B = **4 MB** |
| bias | [4096] | 4,096 | 8,192 B = 8 KB |
| 局部输出 y_r / 最终输出 Y | [1024, 4096] | 4,194,304 | 8,388,608 B = **8 MB** |

每卡的计算量：$2 \times 1024 \times 512 \times 4096 = 4{,}294{,}967{,}296 \approx 4.29$ GFLOP；8 卡合计 34.4 GFLOP，正好等于 $2MK N$。每卡进入 AllReduce 的数据量是 8 MB（局部输出），这个数字决定了后文所有的分块计算。

权重 W 在 8 张卡上的分片方式（按 K 切，每卡拿连续的 512 行）：

<div style="display:flex;gap:3px;margin:8px 0;">
  <span style="background:#ffcdd2;padding:6px 4px;border-radius:4px;flex:1;text-align:center;">W<sub>0</sub><br>行 0–511<br>rank 0</span> <span style="background:#f8bbd0;padding:6px 4px;border-radius:4px;flex:1;text-align:center;">W<sub>1</sub><br>行 512–1023<br>rank 1</span>
  <span style="background:#e1bee7;padding:6px 4px;border-radius:4px;flex:1;text-align:center;">W<sub>2</sub><br>行 1024–1535<br>rank 2</span> <span style="background:#d1c4e9;padding:6px 4px;border-radius:4px;flex:1;text-align:center;">W<sub>3</sub><br>行 1536–2047<br>rank 3</span>
  <span style="background:#bbdefb;padding:6px 4px;border-radius:4px;flex:1;text-align:center;">W<sub>4</sub><br>行 2048–2559<br>rank 4</span> <span style="background:#b2dfdb;padding:6px 4px;border-radius:4px;flex:1;text-align:center;">W<sub>5</sub><br>行 2560–3071<br>rank 5</span>
  <span style="background:#c8e6c9;padding:6px 4px;border-radius:4px;flex:1;text-align:center;">W<sub>6</sub><br>行 3072–3583<br>rank 6</span> <span style="background:#fff9c4;padding:6px 4px;border-radius:4px;flex:1;text-align:center;">W<sub>7</sub><br>行 3584–4095<br>rank 7</span>
</div>

每个色块是 `[512, 4096]` = 4 MB；每卡还持有同样颜色位置的 $X$ 列分片 `[1024, 512]` = 1 MB。算完各卡得到 8 MB 的局部结果，AllReduce 把 8 份加成 1 份。

## 2. 工程结构

### 2.1 目录结构（只列关键文件）

```text
mc2/matmul_all_reduce/
├── README.md, docs/aclnnMatmulAllReduce.md      # 功能、公式、参数、约束；接口文档（另有 V2 / Quant / WeightQuant 版本）
├── examples/test_aclnn_matmul_all_reduce.cpp    # 多线程多卡调用样例
├── op_host/matmul_all_reduce_def.cpp            # 算子定义：输入输出、属性、按 SoC 注册；同目录还有 infershape
├── op_host/op_tiling/matmul_all_reduce_tiling.cpp          # tiling 入口，按 NpuArch 分发
├── op_host/op_tiling/matmul_all_reduce_tiling_base.h/.cpp  # 公共 tiling 流程（本文重点）
├── op_host/op_tiling/all_reduce_formulaic_tiling.h/.cpp    # "公式化 tiling"：用性能模型决定切几轮
├── op_host/op_tiling/arch32/*, arch35/*, arch31/*           # A2 / 950 / 310P 各自的 tiling 类（量化、伪量化分开）
├── op_kernel/matmul_all_reduce.cpp              # 模板 kernel 入口，按 tiling key 分发
├── op_kernel/matmul_all_reduce_tiling_key.h     # tiling key 的模板化声明（A2/310P）
├── op_kernel/common.h                           # 公共类型、Mc2SyncAll、GmAddrs
├── op_kernel/arch32/matmul_all_reduce_base.h    # ★ HCCL 通信封装：Init / PostProcEachTurn / HcclFinalize
├── op_kernel/arch32/matmul_all_reduce_910_general.h  # ★ A2 非量化实现：逐轮 MatMul + Commit
├── op_kernel/arch32/*quant*.h, arch35/*, arch31/*    # A2 量化/伪量化实现，950、310P 实现
└── tests/ut/                                    # op_host（arch20/32/35）与 op_kernel 两层 UT
```

标 ★ 的两个头文件就是本文精读的"代表性 kernel"，它们加起来不到 280 行，却把通信-计算重叠的全部逻辑写完了。

### 2.2 调用链路

```mermaid
flowchart TD
    A["用户代码 examples/test_aclnn_matmul_all_reduce.cpp 每个 rank 一个线程"] --> B["aclnnMatmulAllReduceGetWorkspaceSize 校验 x1 x2 bias group reduceOp commTurn streamMode"]
    B --> C["Infershape InferShapeForMatmulAllReduce 输出 (b,s,n) 或 (m,n)"]
    C --> D["Tiling 入口 MatmulAllReduceTilingFunc 按 NpuArch 选 TilingRegistryNew 或 TilingRegistryArch"]
    D --> E["MatmulAllReduceTilingBase GetPlatformInfo DoSplitMTiling DoAllReduceTiling GetWorkspaceSize"]
    E --> F["TilingData = Mc2Msg + RCSTiling + TCubeTiling; SetBlockDim aicCoreNum"]
    F --> G["kernel 入口 matmul_all_reduce 模板 按 tiling key 选 MIX_AIC_1_2"]
    G --> H["MatmulAllReduce910General.Process 逐轮 mmOp.Process 后 PostProcEachTurn"]
    H --> I["AIV block 0 通过 Hccl 对象下发 AllReduce Commit Wait 给 AICPU 侧 KFC"]
    I --> J["HCCL 在通信域 group 内执行 AllReduce SUM 结果写回 output"]
```

和纯计算算子相比，多了最后一层：**通信不在 AI Core 上执行**。AI Core 只负责"算完一块、通知一声、最后等一声"，真正的数据搬运由 AICPU 上的 HCCL 任务完成。这就是后面所有"重叠"能够成立的前提——计算和通信跑在两个独立的处理器上。

### 2.3 Host 与 Device 的契约：TilingData + TilingKey

A2 非量化路径的 TilingData 是 `mc2/matmul_all_reduce/op_kernel/arch32/unquant_matmul_all_reduce_tiling_data.h` 里的 `MatmulAllReduce910TilingData`：

```cpp
// mc2/matmul_all_reduce/op_kernel/arch32/unquant_matmul_all_reduce_tiling_data.h
#pragma pack(push, 8)
// 8 means 8 bytes aligned
struct alignas(8) MatmulAllReduce910TilingData{
    Mc2Tiling::Mc2Msg msg;
    Mc2Tiling::RCSTiling param;
    Mc2MatmulV3TilingData tilematmulTiling;
    Mc2MatmulV3TilingData tailmatmulTiling;
};
#pragma pack(pop)
```

四段各有分工：`Mc2Msg` 是给 AICPU 侧通信任务看的"通信说明书"，`RCSTiling` 是 kernel 自己用的分块参数，两个 `Mc2MatmulV3TilingData` 分别是整块和尾块的 MatMul tiling（内部各含一个 `TCubeTiling`）。`Mc2Msg` 定义在 `mc2/common/inc/kernel/mc2_tiling_struct.h`，是与 AICPU 侧共享的结构（注释写明"同 aicpu_hccl_def KFCTilingData"），和重叠设计直接相关的字段：

| 字段 | 含义（摘自源码注释） | 本文例子的值 |
|---|---|---|
| `sendOff` / `sendCnt` | 发送数据地址偏移 / 整块发送个数（一轮） | 见 §3.3 |
| `turnNum` / `tailNum` | 总轮次 / 尾块轮次 | `tileCnt + tailCnt` |
| `reuseMode` | "不复用填 turnNum，内存优化选择复用的内存块个数" | 等于 `tileCnt + tailCnt` |
| `commOrder` | "通信顺序，0 表示通信在前，1 表示通信在后" | 固定为 1 |
| `waitPolicy` / `rspPolicy` | AICPU 侧每轮等待 / 每轮通知的策略 | 固定为 1 |
| `useBufferType` | recvBuf 类型：写 output 还是写 HCCL window | 见 §3.3 |

`RCSTiling` 里则放着 `rankDim`、`rankID`、`tileCnt`、`tailM`、`tailCnt`、`rankM/rankN/rankK`（本卡 m/n/k）、`isAdd`（是否加 x3）、`aicCoreNum`、`biasLen` 等——kernel 用它们决定循环次数和地址步进。

TilingKey 这边，A2 的入口不是手写的 `if (TILING_KEY_IS(...))` 树，而是 `op_kernel/matmul_all_reduce_tiling_key.h` 里的 **模板化声明**（`ASCENDC_TPL_ARGS_DECL` / `ASCENDC_TPL_ARGS_SEL`）：把 `AICORE_TYPE`、`MM_TYPE`、`EMPTY_INPUT`、`INT8_COMM`、`ENABLE_L2_CACHE`、`SHARE_MM`、`MIXND2NZ` 等声明成模板参数，每一组取值就是一条编译分支，同时用 `ASCENDC_TPL_KERNEL_TYPE_SEL` 声明该分支的核类型、`ASCENDC_TPL_TILING_STRUCT_SEL` 声明该分支用哪个 TilingData 结构体。非量化主路径的声明是：

```cpp
// mc2/matmul_all_reduce/op_kernel/matmul_all_reduce_tiling_key.h
    // not empty_tensor not CUBEONLY
    // tiling_key num = 2
    // 256, 0
    ASCENDC_TPL_ARGS_SEL(
        ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2),
        ASCENDC_TPL_UINT_SEL(AICORE_TYPE, ASCENDC_TPL_UI_LIST,
            ASCEND_910B),
        ASCENDC_TPL_UINT_SEL(MM_TYPE, ASCENDC_TPL_UI_LIST, MATMUL_ALLREDUCE_MM_TYPE_FP_MM),
        ASCENDC_TPL_BOOL_SEL(EMPTY_INPUT, MATMUL_ALLREDUCE_EMPTY_INPUT_F),
        ASCENDC_TPL_BOOL_SEL(INT8_COMM, MATMUL_ALLREDUCE_INT8_COMM_F),
        ASCENDC_TPL_BOOL_SEL(ENABLE_L2_CACHE, 0),
        ASCENDC_TPL_BOOL_SEL(SHARE_MM, 0),
        ASCENDC_TPL_UINT_SEL(MIXND2NZ, ASCENDC_TPL_UI_LIST,
            MAT_MUL_V3_MIXND2NZ_FALSE,
            MAT_MUL_V3_MIXND2NZ_TRUE),
        SET_NOT_USE_QUANT_MM_TPL_SEL,
        SET_NOT_USE_WEIGHT_QUANT_MM_TPL_SEL,
        ASCENDC_TPL_TILING_STRUCT_SEL(Mc2Tiling::MatmulAllReduce910TilingData)),
```

读这段的方法：`MIX_AIC_1_2` 表示一个 block 里有 1 个 Cube 核 + 2 个 Vector 核；`MM_TYPE = FP_MM` 是非量化矩阵乘；注释里的 `256, 0` 是这组分支对应的 tiling key（`MIXND2NZ` 为真/假各一个）。对照同文件，`FP_MM_CUBE_ONLY` 分支用 `MIX_AIC_1_0`（只用 Cube，通信后处理交给 AICPU），空 tensor 分支用 `MIX_AIV_1_0`（只用 Vector 做 bias 拷贝）。读懂这张"参数 → key → 核类型 → TilingData"的映射，等于读懂了实现路径的全集。

## 3. Host 侧：Tiling 设计

### 3.1 算子定义（`matmul_all_reduce_def.cpp` 节选）

`op_host/matmul_all_reduce_def.cpp` 用 `OpDef` 登记算子。去掉大段的 dtype 表后，关键只有属性和两处注册：

```cpp
// mc2/matmul_all_reduce/op_host/matmul_all_reduce_def.cpp
        this->Attr("group").AttrType(REQUIRED).String();
        this->Attr("reduce_op").AttrType(OPTIONAL).String("sum");
        this->Attr("is_trans_a").AttrType(OPTIONAL).Bool(false);
        this->Attr("is_trans_b").AttrType(OPTIONAL).Bool(false);
        this->Attr("comm_turn").AttrType(OPTIONAL).Int(0);
        this->Attr("antiquant_group_size").AttrType(OPTIONAL).Int(0);
        this->Attr("group_size").AttrType(OPTIONAL).Int(0);
        this->Attr("y_dtype").AttrType(OPTIONAL).Int(static_cast<int>(ge::DT_UNDEFINED));
        this->Attr("comm_quant_mode").AttrType(OPTIONAL).Int(0);
        // ... 省略 ascend950 的 OpAICoreConfig ...
        this->AICore().AddConfig("ascend950", aicore_config);
        this->MC2().HcclGroup("group");
```

两点值得注意：

- **`this->MC2().HcclGroup("group")`**：这是 MC2 算子特有的注册，告诉框架"`group` 这个属性是 HCCL 通信域名"。框架据此在编译/下发阶段把通信域信息（rank 数、rank id 等）准备好，tiling 里 `args_.rankDim` 的来源就是它。`ascend910b` 的配置块（第 478–687 行）末尾也有同样一行。
- **按 SoC 分别注册**：`ascend950` 的配置通过 `ExtendCfgInfo("opFile.value", "matmul_all_reduce_apt")` 指定独立的 kernel 入口文件；`ascend910b` 不指定 `opFile`，就用与算子同名的 `matmul_all_reduce` 入口。

形状推导（`matmul_all_reduce_infershape.cpp`）很直接：x1 的维数必须是 2 或 3（`kMC2MinShapeSize = 2`、`kMC2MaxShapeSize = 3`），x2 必须是 2 维，x1 不允许转置；`m`、`k` 取 x1 的最后两维，`n` 取 x2 的第 1 维（转置时取第 0 维），输出维数与 x1 一致。

对 §1.3 的例子：x1 是 2 维 `[1024, 512]`，所以 `m = 1024, k = 512`；x2 `[512, 4096]` 不转置，`n = 4096`；输出 `[1024, 4096]`。

### 3.2 Tiling 模板划分表：触发条件 → tiling 类 → 实现

入口 `MatmulAllReduceTilingFunc` 先按 NpuArch 选注册表，再由注册表按优先级询问每个 tiling 类的 `IsCapable()`：

```cpp
// mc2/matmul_all_reduce/op_host/op_tiling/matmul_all_reduce_tiling.cpp
ge::graphStatus MatmulAllReduceTilingFunc(gert::TilingContext* context)
{
    auto platformInfo = context->GetPlatformInfo();
    platform_ascendc::PlatformAscendC ascendcPlatform(platformInfo);
    NpuArch npuArch = ascendcPlatform.GetCurNpuArch();
    if (npuArch == NpuArch::DAV_3510) {
        return TilingRegistryArch::GetInstance().DoTilingImpl(context);
    }
    return TilingRegistryNew::GetInstance().DoTilingImpl(context);
}
```

A2 上各路径与实现类的对应关系（从 `matmul_all_reduce.cpp` 入口和 tiling_key 推得）：

| 触发条件 | MM_TYPE / 核类型 | Host tiling | Device 实现 |
|---|---|---|---|
| x1/x2 为 FP16/BF16，非空 tensor（**本文主路径**） | `FP_MM` / `MIX_AIC_1_2` | `arch32/matmul_all_reduce_tiling_910.*` | `arch32/matmul_all_reduce_910_general.h` |
| 同上，但 x2 为 NZ 格式（`MIXND2NZ` 为真） | `FP_MM` / `MIX_AIC_1_2` | 同上 | `MatmulAllReduceBaseUnAlignedKernel` |
| 非空 tensor 但走"只算 Cube"的粗粒度模式 | `FP_MM_CUBE_ONLY` / `MIX_AIC_1_0` | 同上 | `MatmulAllReduce910General`，`ON_CUBE` |
| k = 0 或 m/n = 0 的空 tensor | `FP_MM` / `MIX_AIV_1_0` | `DoEmptyTensorTiling` | `matmul_all_reduce_empty_tensor_k_general.h` |
| x1/x2 为 INT8 等量化输入 | `QUANT_MATMUL` / `MIX_AIC_1_1` 等 | `arch32/quant_matmul_all_reduce_tiling.*` | `arch32/matmul_all_reduce_quant*.h` |
| x2 为 INT4/INT8 + antiquantScale（权重伪量化） | `WEIGHT_QUANT_MATMUL` | `arch32/weight_quant_matmul_all_reduce_tiling.*` | `arch32/matmul_all_reduce_weight_quant.h` |
| 950（DAV_3510） | `arch35` 系列 | `arch35/matmul_all_reduce_tiling_950.*` | `arch35/*.h` |
| 310P（DAV_2002） | `arch31` 系列 | `arch31/*` | `arch31/*.h` |

### 3.3 用 §1.3 的 shape 算一遍 tiling

公共基类 `MatmulAllReduceTilingBase`（`op_host/op_tiling/matmul_all_reduce_tiling_base.cpp`）把 tiling 分成四步：`GetPlatformInfo` → `DoSplitMTiling` → `DoMatmulTiling` + `DoAllReduceTiling` → `GetWorkspaceSize`。

**第一步，平台信息与核数。** `GetPlatformInfo` 里 `args_.aicCoreNum = ascendcPlatform.GetCoreNumAic()`，block dim 最终就设成这个值（`PostTiling` 里 `context_->SetBlockDim(args_.aicCoreNum)`）。核数是运行时从平台读的，本文以 910B 常见的 24 个 Cube 核为例做演算（实际值以目标 SoC 为准）。同一个函数还会检查 rank 数是否合法：`mc2/common/src/mc2_tiling_utils.cpp` 里的 `SUPPORT_RANK_SIZE_SET` 规定 DAV_2002（310P）支持 {1,2,4}，DAV_2201（A2）支持 {1,2,4,8}，DAV_3510（950）支持 {1,2,4,8,16,32,64}——与 README 的卡数约束一致。

**第二步，沿 M 切轮次（`DoSplitMTiling`）。** 这是通算融合最核心的 tiling：把 M 行切成若干"轮"（turn），每轮算完触发一次通信。切法由"公式化 tiling"决定：

```cpp
// mc2/matmul_all_reduce/op_host/op_tiling/matmul_all_reduce_tiling_base.cpp
void MatmulAllReduceTilingBase::DoSplitMTiling()
{
    auto&& param = MutableRCSTilingData();
    // ... 省略 isNotBatchOne / is128Aligned（判断原始 m 是否 128 对齐）两个标志 ...
    if (args_.enableSplitK || isKZero_ || /* ... 省略部分条件 ... */) {
        tileMValue_ = args_.orgMValue;
        param.tileCnt = 1;
        param.tailCnt = 0;
        param.tailM = 0;
    } else {
        OP_LOGD(opName_, "Start formulaic tiling.");
        CutResult mCutAllreduce = GetTilingResult();
        if (mCutAllreduce.shortTileAtBack || mCutAllreduce.numShortTile == 0) {
            param.tileCnt = mCutAllreduce.numLongTile;
            param.tailM = mCutAllreduce.shortTileLen;
            tileMValue_ = mCutAllreduce.longTileLen;
            // ... 省略尾块处理 ...
```

`GetTilingResult()` 对普通 8 卡走 `MMPlusAllReduce`（`all_reduce_formulaic_tiling.cpp`），它先**估算计算和通信哪个更慢**，再决定长短块的摆放：

```cpp
// mc2/matmul_all_reduce/op_host/op_tiling/all_reduce_formulaic_tiling.cpp
void MMPlusAllReduce::EstimateKernelTime()
{
    SetCommTimeFactor();

    // find total matmul time and tp time
    double totalMatmulTime = matmulPerf_.MatmulTime(clusterInfo_.mValue, 1); // AllReduce先切totalTileCnt, 再切rankDim
    double totalTpTime = commPerf_.CommTime(clusterInfo_.mValue);
    if (totalMatmulTime >= totalTpTime) {
        tilingM_.cutRes.shortTileAtBack = true;
    }
```

计算耗时不少于通信耗时 → "计算受限"，短块放后面（`shortTileAtBack = true`）；反之"通信受限"，走 `ShortAtFrontCommBoundBalancing()`。切分本身受三个硬约束（`mc2/common/inc/tiling/hccl_formulaic_tiling.h`）：轮数上限 `MAX_TILE_CNT = 16`（注释："受限 ffts 队列大小，最多切 16 轮"）、块长按 `BASE_BLOCK_M = 128` 对齐（`tileArgs.mAlignLen = mc2tiling::BASE_BLOCK_M`，注释："切分长度照顾 mm 性能，对齐 baseM"）、最短块不少于 `minTileLen`（初值等于对齐长度）。M 小于两倍最短块时不切（`NoCutTiling()`）。

对本文的 M = 1024，满足 128 对齐的可行切法只有四种。每轮发送量按 `DoAllReduceTiling` 里的公式 `sendOff = M_tile × N × dtypeSize` 计算：

| 轮数 turnNum | 每轮行数 M_tile | 每轮元素数 M_tile × N | 每轮发送字节 sendOff | 重叠效果（定性） |
|---|---|---|---|---|
| 1 | 1024 | 4,194,304 | 8 MB | 无重叠，等价于"算完再通信" |
| 2 | 512 | 2,097,152 | 4 MB | 第 2 块计算与第 1 块通信重叠 |
| 4 | 256 | 1,048,576 | 2 MB | 后 3 块计算与前 3 块通信重叠 |
| 8 | 128 | 524,288 | 1 MB | 重叠更细，但同步次数与 B 矩阵重复读取也更多 |

具体选哪一行由 `EstimateKernelTime` 的耗时模型在 tiling 时决定，结果写进 `Mc2Msg.turnNum` 和 `RCSTiling.tileCnt`，可以从 tiling 日志里读出来（**具体轮数待确认**，本文后续以 4 轮 × 256 行为例演算）。定性地看，本例每卡只有 4.29 GFLOP 的计算，却要搬 8 MB 数据做 AllReduce，大概率落在"通信受限"一侧。

**第三步，填写通信参数（`DoAllReduceTiling`）。** 上面表格里的 `sendOff` 来自这段：

```cpp
// mc2/matmul_all_reduce/op_host/op_tiling/matmul_all_reduce_tiling_base.cpp
void MatmulAllReduceTilingBase::DoAllReduceTiling(bool useHcclApi)
{
    auto&& args = MutableMc2MsgData();
    // ... 省略 debugMode / commType / reduceOp ...
    args.waitPolicy = 1;
    args.rspPolicy = 1;
    args.commOrder = 1; // 0先AiCPU后MM;  1为先MM后AICPU
    args.reuseMode = MutableRCSTilingData().tileCnt + MutableRCSTilingData().tailCnt; // 数据空间被使用
    // ... 省略 debugMode 下 columnNum 的处理 ...
    // AllReduce
    args.sendOff = MutableTCubeTileTilingData().M * args_.orgNValue * args_.outputDtypeSize;
    args.sendCnt = MutableTCubeTileTilingData().M * args_.orgNValue;
    // ... 省略 recvOff / recvCnt / tailSendOff 等字段 ...
    args.turnNum = MutableRCSTilingData().tileCnt + MutableRCSTilingData().tailCnt; // 总轮次
```

`commOrder = 1`（先 MatMul 后 AICPU 通信）、`waitPolicy = rspPolicy = 1`（每轮都等待、每轮都通知）——这三个固定值就是"细粒度逐轮重叠"在通信参数上的体现。代入例子（4 轮 × 256 行）：`sendOff = 256 × 4096 × 2 = 2,097,152 B = 2 MB`，`sendCnt = 1,048,576`，`turnNum = 4`，`reuseMode = 4`。

接下来 `setUseBufferType()` 决定 MatMul 的输出写到哪里：

```cpp
// mc2/matmul_all_reduce/op_host/op_tiling/matmul_all_reduce_tiling_base.cpp
        // win区大小为200M
        uint16_t defaultWindowSize = 200;
        // ... 省略：从环境变量 HCCL_BUFFSIZE 读取并覆盖 defaultWindowSize ...
        // 1024 * 1024表示1M
        const uint64_t maxWindowSize = static_cast<uint64_t>(defaultWindowSize) * 1024UL * 1024UL;
        uint64_t tileSendOff =
            static_cast<uint64_t>(MutableMc2MsgData().sendOff) * MutableRCSTilingData().tileCnt;
        // ... 省略 tailSendOff 与 int8 通信的 pad 处理 ...
        if (UINT64_MAX - tileSendOff < tailSendOff || tileSendOff + tailSendOff >= maxWindowSize) {
            buffer_type = static_cast<uint8_t>(mc2tiling::MC2_BUFFER_TYPE::MC2_BUFFER_TYPE_OUTPUT);
        } else {
            buffer_type = static_cast<uint8_t>(mc2tiling::MC2_BUFFER_TYPE::MC2_BUFFER_TYPE_WINDOW_IN);
        }
```

所有轮次的发送总量 `sendOff × tileCnt + tailSendOff × tailCnt` 不超过 HCCL 窗口（默认 200 MB，可由 `HCCL_BUFFSIZE` 调整）时，选 `MC2_BUFFER_TYPE_WINDOW_IN`——**MatMul 直接把结果写进 HCCL 的接收窗口**，省掉一次"输出 → 通信缓冲区"的 GM 拷贝；超过就退化为写普通输出区 `MC2_BUFFER_TYPE_OUTPUT`。本例总发送量 = 2 MB × 4 = 8 MB，远小于 200 MB，走 `WINDOW_IN`。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：MC2 的 tiling 不只切 MatMul，还要同时决定"切几轮、每轮发多少字节、输出写到哪里"。MatMul 的 M 切分和通信的轮次是<b>同一个数</b>（<code>TCubeTiling.M</code> 既是 MatMul 的单轮 M，也是通信的单轮发送行数），这是通算融合算子和普通 MatMul tiling 最大的区别。
</div>

### 3.4 workspace 大小

```cpp
// mc2/matmul_all_reduce/op_host/op_tiling/matmul_all_reduce_tiling_base.cpp
ge::graphStatus MatmulAllReduceTilingBase::GetWorkspaceSize()
{
    // ... 省略空指针检查 ...
    uint32_t biasLen = 0;
    if (args_.isBias && args_.biasType == matmul_tiling::DataType::DT_BFLOAT16) {
        enableBiasConvert_ = true;
        biasLen = mc2tiling::AlignUp(args_.orgNValue, mc2tiling::SHAPE_ALIGN_SIZE) * sizeof(float);
    }
    MutableRCSTilingData().biasLen = biasLen;
    // ... 省略：gmcFloat（仅 DAV_3510 即 950 上为 rankM*rankN*outputDtypeSize，A2 为 0）
    // ... 省略：mmOutInt32Len（仅 UB 量化场景 isUbQuant_ 非零）...
    uint32_t softSyncSize = mc2tiling::AC_MAX_AIV * 32; // aiv_cnt * 32bytes
    workspaces[0] = libApiWorkSpaceSize_ + biasLen + softSyncSize + mmOutInt32Len + gmcFloat;
```

A2 上 workspace 由四部分组成，代入例子：

| 组成 | 公式 | 本文例子 | 用途 |
|---|---|---|---|
| `libApiWorkSpaceSize_` | `GetLibApiWorkSpaceSize()` | 待确认（平台库返回） | HCCL/AICPU 通信任务的系统 workspace |
| `biasLen` | `AlignUp(N, 256) × 4`，仅 BF16 bias | 4096 × 4 = 16 KB | Vector 核把 BF16 bias 转成 FP32 的临时区（见 §4.3） |
| `softSyncSize` | `AC_MAX_AIV × 32` = 64 × 32 | 2 KB | Cube/Vector 软同步标志区 |
| `mmOutInt32Len` | 仅 UB 量化场景 | 0 | — |
| `gmcFloat` | 仅 950（DAV_3510） | 0 | 950 上存放 MatMul 输出的区域 |

与 RoPE 那种"用户 ws = 0、系统 ws = 16 MB"的写法不同，MC2 的 workspace 是按实际需要算出来的，而且**在 A2 上并不包含 MatMul 输出**——输出走的是 HCCL 窗口（`WINDOW_IN`）或用户给的 output 张量，不是 workspace。

## 4. Device 侧：Kernel 设计

### 4.1 kernel 入口与按 key 分发

入口 `op_kernel/matmul_all_reduce.cpp` 是一个模板函数，模板参数就是 §2.3 那组 tiling key 参数：

```cpp
// mc2/matmul_all_reduce/op_kernel/matmul_all_reduce.cpp
template<int AICORE_TYPE, int MM_TYPE, TPL_PARAMS_COMM, TPL_PARAMS_SHARE_MM, TPL_PARAMS_FP_MM, TPL_PARAMS_QUANT_MM, TPL_PARAMS_WEIGHT_QUANT_MM>
__global__ __aicore__ void matmul_all_reduce(
    GM_ADDR aGM, GM_ADDR bGM, GM_ADDR biasGM, GM_ADDR addGM, GM_ADDR antiquantScaleGM, GM_ADDR antiquantOffsetGM,
    GM_ADDR dequantGM, GM_ADDR pertokenGM, GM_ADDR commQuantScale1GM, GM_ADDR commQuantScale2GM, GM_ADDR cGM,
    GM_ADDR workspaceGM, GM_ADDR tilingGM)
{
    // ... 省略 REGISTER_TILING_DEFAULT / REGISTER_TILING_FOR_TILINGKEY ...
    REGISTER_TILING_FOR_TILINGKEY("(MM_TYPE == MATMUL_ALLREDUCE_MM_TYPE_FP_MM) && \
        (AICORE_TYPE == ASCEND_910B)",
        Mc2Tiling::MatmulAllReduce910TilingData);
    // ... 省略空指针检查 ...
    TPipe tPipe;
#if __CCE_AICORE__ == 220
    if constexpr (MM_TYPE == MATMUL_ALLREDUCE_MM_TYPE_FP_MM || MM_TYPE == MATMUL_ALLREDUCE_MM_TYPE_FP_MM_CUBE_ONLY) {
        fp_matmul_all_reduce<MM_TYPE, PARAMS_COMM, PARAMS_SHARE_MM, PARAMS_FP_MM>(
            aGM, bGM, biasGM, addGM, antiquantScaleGM, antiquantOffsetGM, dequantGM, pertokenGM,
            commQuantScale1GM, commQuantScale2GM, cGM, workspaceGM, tilingGM, tPipe, userWS);
    } // ... 省略 QUANT / WEIGHT_QUANT 分支 ...
```

`REGISTER_TILING_FOR_TILINGKEY` 告诉编译器"这组 key 对应哪个 TilingData 结构体"，`if constexpr` 则在编译期裁掉非本路径的代码。非量化的 `fp_matmul_all_reduce` 再按 `MM_TYPE` 和 `MIXND2NZ` 选实现类：`FP_MM_CUBE_ONLY` 用 `INVOKE_MC2_910_OP_IMPL(Mc2MatmulBaseKernel, Mc2CoreType::ON_CUBE)`；空 tensor 用 `INVOKE_MC2_EMPTY_TENSOR_OP_IMPL()`；本文主路径 `FP_MM` 且 `MIXND2NZ == MAT_MUL_V3_MIXND2NZ_FALSE` 用 `INVOKE_MC2_910_OP_IMPL(Mc2MatmulBaseKernel, Mc2CoreType::ON_CUBE_AND_VECTOR)`（`mc2/matmul_all_reduce/op_kernel/matmul_all_reduce.cpp`）。其中 `Mc2MatmulBaseKernel` 是 `mc2/3rd/mat_mul_v3` 里的通用 MatMul kernel；`INVOKE_MC2_910_OP_IMPL` 宏（定义在 `arch32/matmul_all_reduce_910_general.h`）负责解包 TilingData、按 `transB` 选模板参数、构造 `MC2GmAddrs` 并调用 `op.Init(); op.Process()`。

### 4.2 数据流

8 张卡各自独立地做"本卡 MatMul → 写入 HCCL 窗口 → Commit"，HCCL 在 8 卡之间做 AllReduce：

```mermaid
flowchart LR
    subgraph "rank 0 本卡视角"
        X0["x1_0 1024x512 1 MB"] --> MM0["MatMul 分 4 轮 每轮 256 行"]
        W0["x2_0 512x4096 4 MB"] --> MM0
        MM0 --> Y0["局部结果写入 HCCL 窗口 8 MB"]
    end
    subgraph "rank 1 到 rank 6"
        MM1["同样的 MatMul 得到各自的局部结果"]
    end
    subgraph "rank 7"
        MM7["同样的 MatMul 得到局部结果"]
    end
    Y0 --> AR["AllReduce SUM 通信域 group 共 8 卡 每卡进 8 MB 出 8 MB"]
    MM1 --> AR
    MM7 --> AR
    AR --> OUT["每卡 output 1024x4096 等于 8 份局部结果之和"]
```

从单卡 kernel 的角度看，数据流是：GM 上的 x1/x2 → Cube → **直接写 HCCL 窗口（GM）** → AICPU 侧 HCCL 读写窗口与对端 → 写回 output。中间没有经过 UB 的"输出缓冲"，Vector 核只在有 x3 或 BF16 bias 时参与。

### 4.3 核心计算步骤（每步附真实代码）

**步骤 ①：初始化 HCCL 对象并一次性登记 AllReduce 任务。** `arch32/matmul_all_reduce_base.h`：

```cpp
// mc2/matmul_all_reduce/op_kernel/arch32/matmul_all_reduce_base.h
    __aicore__ inline void Init()
    {
        hccl_.Init(GetHcclContext<0>());

        __gm__ HcclCombinOpParam* context = (__gm__ HcclCombinOpParam*)(GetHcclContext<0>());
        OOMInit(context);

        if (msgInTiling_->useBufferType == MC2_BUFFER_TYPE::MC2_BUFFER_TYPE_WINDOW_IN &&
            context->config.determinism != 1) {
            addrs_->cGM = hccl_.GetWindowsInAddr(hccl_.GetRankId());
        }
        // ... 省略 addFlag / tailFlag / tileInfo 偏移计算 ...
        if (notifyFlag_) {
            tileInfo_.hcclHandleId = hccl_.AllReduce(
                addrs_->cGM, addrs_->outputGM, tileInfo_.cOffset, HCCL_DATA_TYPE, AscendC::HCCL_REDUCE_SUM,
                paramInTiling_->tileCnt);
            // ... 省略尾块的 AllReduce 登记 ...
        }
    }
```

三个要点：`Hccl<HCCL_SERVER_TYPE_AICPU> hccl_`——通信的服务端在 AICPU；`useBufferType == WINDOW_IN` 时把输出地址 `cGM` 改成 `GetWindowsInAddr(rankId)`（MatMul 直接写进窗口；开确定性计算时 `determinism == 1` 不走这条路）；`hccl_.AllReduce(...)` 的最后一个参数是 `tileCnt`——**一次登记，声明"这个 AllReduce 将分 tileCnt 次 Commit"**，返回的 `hcclHandleId` 是后面每轮 Commit 的凭据。`notifyFlag_` 在构造函数里被设为 `g_coreType == AscendC::AIV && GetBlockIdx() == 0`，即只有第 0 组的 Vector 核负责和 AICPU 对话。

**步骤 ②：逐轮 MatMul，每轮结束后触发通信。** `arch32/matmul_all_reduce_910_general.h`：

```cpp
// mc2/matmul_all_reduce/op_kernel/arch32/matmul_all_reduce_910_general.h
    __aicore__ inline void InnerProcess(bool tailFlag, uint32_t tileCnt, const MC2TileInfo& tileInfo)
    {
        const Mc2MatmulV3TilingData* tiling =
            (tailFlag ? &mc2TilingData_->tailmatmulTiling : &mc2TilingData_->tilematmulTiling);

        mmType mmOp;
        for (uint32_t i = 0U; i < tileCnt; ++i) {
            if (block_idx < tiling->matmulTiling.usedCoreNum) {
                if (this->addFlag_ || i == 0U) {
                    this->tPipe_->Reset();
                    mmOp.Init(
                        this->addrs_->aGM, this->addrs_->bGM, this->addrs_->cGM, this->addrs_->biasGM, nullptr,
                        this->addrs_->workspaceGM, tiling, this->tPipe_);
                } else {
                    mmOp.UpdateGlobalTensor(
                        this->addrs_->aGM, this->addrs_->bGM, this->addrs_->cGM, this->addrs_->biasGM, nullptr,
                        this->addrs_->workspaceGM);
                }
                mmOp.Process();
            }
            this->PostProcEachTurn(tileInfo.hcclHandleId, tileInfo.aAddrOffset, tileInfo.cAddrOffset);
        }
    }
```

整个"重叠"就在这 20 行里：循环体先是 `mmOp.Process()` 算第 i 轮（只有 `block_idx < usedCoreNum` 的 Cube 核真正计算），然后 **立刻** 调 `PostProcEachTurn`——它不等通信完成，只是通知 AICPU"第 i 轮的数据好了"，然后循环进入第 i+1 轮。第 1 轮用 `Init` 完整初始化 MatMul 对象，之后各轮用 `UpdateGlobalTensor` 换地址即可。

**步骤 ③：每轮的后处理——推进地址、全核同步、Commit。**

```cpp
// mc2/matmul_all_reduce/op_kernel/arch32/matmul_all_reduce_base.h
    __aicore__ inline void PostProcEachTurn(AscendC::HcclHandle handleId, uint64_t aOffset, uint64_t cOffset)
    {
        if (addFlag_ && addrs_->cGM != addrs_->addGM) {
            Mc2SyncAll<coreType>();
            Matmul_All_Reduce_Add_X3<yType>(
                addrs_->cGM, addrs_->addGM, cOffset / sizeof(yType), paramInTiling_->addX3UbCnt, tPipe_);
            addrs_->addGM += cOffset;
        }

        addrs_->aGM += aOffset;
        addrs_->cGM += cOffset;

        Mc2SyncAll<coreType>();
        if (notifyFlag_) {
            hccl_.Commit(handleId);
        }
    }
```

如果带残差 x3（`addFlag_`），先同步再由 Vector 核把 x3 加到本轮输出上；然后把 x1 和输出的地址各推进一块（`aAddrOffset = M × Ka × sizeof(xType)`，`cAddrOffset = M × N × sizeof(yType)`，在 `Init` 里算好）；**`Mc2SyncAll` 确保所有参与计算的核都写完了本轮结果**，最后由 `notifyFlag_` 为真的那个 Vector 核 `Commit`。`Mc2SyncAll` 在 `op_kernel/common.h`：

```cpp
// mc2/matmul_all_reduce/op_kernel/common.h
template <Mc2CoreType type>
__aicore__ inline void Mc2SyncAll()
{
    if constexpr (type == Mc2CoreType::ON_CUBE_AND_VECTOR) {
        SyncAll<false>();
    } else if constexpr (type == Mc2CoreType::ON_VECTOR) {
        SyncAll();
    } else {
        PipeBarrier<PIPE_ALL>();
        CrossCoreSetFlag<0x0, PIPE_FIX>(3);
        WaitFlagDevLocal(3);
    }
}
```

主路径走 `SyncAll<false>()`：同步当前 kernel 里所有的 Cube 核和 Vector 核。这就是通信域内除 HCCL 本身之外的**本地同步点**——每轮一次。

**步骤 ④：收尾。**

```cpp
// mc2/matmul_all_reduce/op_kernel/arch32/matmul_all_reduce_base.h
    __aicore__ inline void HcclFinalize()
    {
        if (notifyFlag_) {
            hccl_.Wait(tileInfo_.hcclHandleId);
            if (tailFlag_) {
                hccl_.Wait(tailInfo_.hcclHandleId);
            }
        }

        Mc2SyncAll<coreType>();
        if (notifyFlag_) {
            hccl_.Finalize();
        }
    }
```

`Wait` 阻塞到所有已 Commit 的 AllReduce 真正完成，再做一次全核同步，`Finalize` 收尾。这也是整个算子在通信域内的全局同步点：任何一张卡没算完，其他卡的 AllReduce 都结束不了。

**BF16 bias 的特殊处理。** `Process()` 开头对 BF16 输入会先调 `PreProcForBiasOnVector()`：在 AIV 0 上用整块 UB 把 BF16 bias `Cast` 成 FP32（`CastBFtoFloatOnAiv0`），存到 workspace，再把 `biasGM` 指向它、`workspaceGM` 往后挪 `biasLen` 字节。这解释了 §3.4 里 `biasLen` 的来源。

### 4.4 用 §1.3 的 shape 走一遍单卡的执行

以 4 轮 × 256 行、24 个 Cube 核、`MIX_AIC_1_2`（24 个 AIC + 48 个 AIV，共 24 个 block）为例，rank 0 上一次完整调用的过程：

| 阶段 | 谁在做 | 做什么 | 数据量（本例） |
|---|---|---|---|
| Init | 全部 72 个核 | `hccl_.Init`；`cGM` 指向窗口；AIV 0 登记 `AllReduce(cGM, output, cOffset, BF16, SUM, 4)` | `cOffset = 256 × 4096 = 1,048,576` 个元素 |
| 轮 0 | 24 个 Cube 核 | `mmOp.Init` + `Process`：算 x1 第 0–255 行 × x2 | 读 x1 256 KB + x2 4 MB，写窗口 2 MB |
| 轮 0 后 | 72 个核 → AIV 0 | `SyncAll<false>()`，AIV 0 `Commit` | AICPU 开始 AllReduce 第 0 块（2 MB） |
| 轮 1 | 24 个 Cube 核 | `UpdateGlobalTensor`（aGM +256 KB，cGM +2 MB）+ `Process` | 与第 0 块通信重叠 |
| 轮 1 后 | 同上 | 同步 + Commit | AICPU 处理第 1 块 |
| 轮 2、轮 3 | 同上 | 同上 | 同上 |
| Finalize | AIV 0 → 全部 | `Wait(handle)`；`SyncAll<false>()`；`Finalize` | 第 3 块通信无法再被计算覆盖 |

每轮 Cube 侧的搬入搬出：x1 读 `256 × 512 × 2 = 256 KB`，x2 每轮都要重新读一遍完整的 `512 × 4096 × 2 = 4 MB`（`UpdateGlobalTensor` 不改 `bGM`），输出写 2 MB。4 轮合计 x2 读 16 MB——这是"切轮次"带来的额外代价，实际有多少被 L2 缓存吸收**待确认**。同步次数：4 次轮末 `SyncAll` + 1 次收尾 = 5 次，每次覆盖 72 个核。

### 4.5 内存管理与 UB 容量验证

MC2 主路径的 UB 使用和普通 MatMul 完全一样——由 `Mc2MatmulBaseKernel` 的 MatMul tiling（L1/L0/UB）决定，本文不展开；通信部分**不占 UB**。本例涉及的内存汇总：

| 内存区域 | 大小（本例） | 来源 | 用途 |
|---|---|---|---|
| MatMul 的 L1/L0C/UB | 由 `MultiCoreMatmulTiling::GetTiling` 决定（`SetBufferSpace(512 * 1024, -1, -1)`） | `DoMatmulTiling` | 单轮 MatMul 的 A/B/C 分块 |
| HCCL 窗口（GM） | 8 MB（`sendOff × tileCnt`），上限 200 MB | `setUseBufferType`，`WINDOW_IN` | MatMul 输出直接落在这里，HCCL 从这里读 |
| workspace（GM） | `libApiWorkSpaceSize + 16 KB + 2 KB` | `GetWorkspaceSize` | 通信任务系统区、BF16→FP32 bias、软同步标志 |

注意 `WINDOW_IN` 模式下 output 张量只在最后由 HCCL 写一次，MatMul 从头到尾不碰它；这也意味着**窗口大小决定了能否走零拷贝路径**，超大 M 会退化为 `OUTPUT` 模式多一次 GM 搬运。

## 5. 性能设计：通信-计算重叠

### 5.1 为什么要融合

不融合时，TP 行并行层的执行序列是：MatMul kernel 把 8 MB 局部结果写到 output → HCCL AllReduce kernel 从 output 读 8 MB、跨卡求和、再写 8 MB。计算和通信在同一个 stream 上**串行**，总时间 ≈ T_mm + T_comm，而且数据在 GM 上多走一个来回。融合后：

1. MatMul 的输出**直接写进通信窗口**，省掉"输出 → 通信缓冲"的拷贝；
2. MatMul 按 M 切成 turnNum 轮，**每轮算完就 Commit**，AICPU 上的 HCCL 立刻开始搬运这一轮，而 AI Core 同时在算下一轮；
3. 只有最后一轮的通信无法被覆盖，所以总时间 ≈ max(T_mm, T_comm) + 一轮的较短者，而不是两者之和。

### 5.2 时间线重叠示意

以 4 轮为例（每格代表"算一块"或"通信一块"的时间，实际比例取决于硬件和 HCCL 算法，本图只表达先后与重叠关系）：

<table style="border-collapse:collapse;margin:10px 0;font-size:14px;text-align:center;">
  <tr style="background:#f5f5f5;">
    <th style="border:1px solid #ccc;padding:6px 10px;">处理器</th>
    <th style="border:1px solid #ccc;padding:6px 10px;">t0</th>
    <th style="border:1px solid #ccc;padding:6px 10px;">t1</th>
    <th style="border:1px solid #ccc;padding:6px 10px;">t2</th>
    <th style="border:1px solid #ccc;padding:6px 10px;">t3</th>
    <th style="border:1px solid #ccc;padding:6px 10px;">t4</th>
  </tr>
  <tr>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#fafafa;">AI Core 计算</td>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#bbdefb;">MatMul 第 0 块<br>256 行 → 2 MB</td>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#bbdefb;">MatMul 第 1 块<br>256 行 → 2 MB</td>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#bbdefb;">MatMul 第 2 块<br>256 行 → 2 MB</td>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#bbdefb;">MatMul 第 3 块<br>256 行 → 2 MB</td>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#ffe0b2;">Wait 等待通信</td>
  </tr>
  <tr>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#fafafa;">AICPU + HCCL</td>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#eeeeee;color:#888;">空闲</td>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#c8e6c9;">AllReduce 第 0 块 2 MB</td>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#c8e6c9;">AllReduce 第 1 块 2 MB</td>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#c8e6c9;">AllReduce 第 2 块 2 MB</td>
    <td style="border:1px solid #ccc;padding:6px 10px;background:#a5d6a7;">AllReduce 第 3 块 2 MB</td>
  </tr>
</table>

不融合的版本相当于把第一行四格填满后再把第二行四格接在后面——8 格串行；融合后是 5 格。轮数越多，尾部那一格相对越小，但每轮多一次 72 核的 `SyncAll` 和一次 4 MB 的 x2 重读，所以 tiling 用性能模型在两者之间取平衡，并把轮数上限钉在 16。

同一张图用 mermaid 表达 Commit 的触发关系：

```mermaid
flowchart LR
    subgraph "AI Core 计算 Cube + Vector"
        C0["MatMul 第 0 块"] --> C1["MatMul 第 1 块"] --> C2["MatMul 第 2 块"] --> C3["MatMul 第 3 块"] --> CW["Wait 通信完成"]
    end
    subgraph "AICPU KFC + HCCL"
        S0["空闲"] --> R0["AllReduce 第 0 块 2 MB"] --> R1["AllReduce 第 1 块 2 MB"] --> R2["AllReduce 第 2 块 2 MB"] --> R3["AllReduce 第 3 块 2 MB"]
    end
    C0 -. "SyncAll 后 Commit" .-> R0
    C1 -. "SyncAll 后 Commit" .-> R1
    C2 -. "SyncAll 后 Commit" .-> R2
    C3 -. "SyncAll 后 Commit" .-> R3
    R3 --> CW
```

把这张图和 §4.3 的代码对照：每个"Commit"对应 `PostProcEachTurn` 末尾的 `hccl_.Commit(handleId)`，而两个 Commit 之间的 MatMul 就是下一轮的 `mmOp.Process()`；AI Core 从不在轮末等待通信，只在最后的 `HcclFinalize` 里 `Wait` 一次。

### 5.3 通信域内的同步点

把一次调用里所有的同步列出来，调试 hang 问题时可以逐个排查：

| 同步点 | 位置 | 参与者 | 作用 |
|---|---|---|---|
| `SyncAll<false>()` × (turnNum + 1) | `PostProcEachTurn` 每轮一次，`HcclFinalize` 收尾一次 | 本卡全部 Cube + Vector 核 | 轮末保证本轮输出已全部写入窗口再 Commit；收尾让所有核一起退出 |
| `hccl_.Wait(handle)` | `HcclFinalize` | 本卡 AIV 0 ↔ 本卡 AICPU | 等待本卡所有已 Commit 的通信完成 |
| HCCL AllReduce 本身 | AICPU 侧 | 通信域内全部 rank | 隐式集合同步：慢的卡决定整体结束时间 |

前三个是**卡内**同步，最后一个是**跨卡**同步。任何一张卡的 tiling 结果不同（例如轮数不同）都会让 Commit 次数对不上，HCCL 就会挂住——这也是 README 要求"一个模型中的通算融合 MC2 算子仅支持相同通信域"的原因之一。

### 5.4 相关开关

- `HCCL_DETERMINISTIC`：文档说明 A2 默认非确定性实现，设为 true 开启确定性；kernel 里 `context->config.determinism == 1` 时不再走 `WINDOW_IN` 零拷贝路径（`Init` 里的判断）。`HCCL_BUFFSIZE`：通信窗口大小（MB），默认 200，决定 `WINDOW_IN` 还是 `OUTPUT` 模式。
- `debugMode`（`mc2tiling::Mc2TilingUtils::GetDebugMode()` 读取环境变量）：`MC2_DEBUG_ONLY_AICPU = 4` 表示只跑 AICPU 通信不跑计算，用于单独计时通信；`Mc2Msg.debugMode` 还定义了 1 只跑 Cube、2 只跑 Vector、8 KFC 等待通信结束、16 统计各阶段耗时等模式。

<div style="border-left:4px solid #f57c00;background:#fff8e1;padding:8px 12px;margin:10px 0;">
<b>注意</b>：本文对计算时间与通信时间的比较只是定性判断。源码里的耗时模型（<code>matmulPerf_.MatmulTime</code> / <code>commPerf_.CommTime</code>，常量如 <code>ALLREDUCE_COMMTIME_FACTOR = 2.0517</code>、<code>cubeUtil_ = 0.8</code>）是经验拟合，真实的重叠比例请用 msprof 在目标硬件上测量。
</div>

## 6. 调用与测试

### 6.1 aclnn 两段式接口

第一段 `aclnnMatmulAllReduceGetWorkspaceSize(x1, x2, bias, group, reduceOp, commTurn, streamMode, output, &workspaceSize, &executor)`，第二段 `aclnnMatmulAllReduce(workspace, workspaceSize, executor, stream)`（见 `mc2/matmul_all_reduce/docs/aclnnMatmulAllReduce.md`）。相比普通算子多了 `group`（通信域名）、`reduceOp`（只支持 `"sum"`）、`commTurn`（只支持 0）、`streamMode`（只支持枚举值 1）。错误码方面，x1/x2/output 空指针返回 161001，dtype、`reduceOp`/`streamMode`、shape 不合法返回 161002。

### 6.2 示例走读

`examples/test_aclnn_matmul_all_reduce.cpp` 和接口文档里的样例一致：`main` 里 `HcclCommInitAll(ndev, devices, comms)` 建立 `ndev = 2` 张卡的通信域，然后**每个 rank 一个 `std::thread`**，各自 `aclrtSetDevice` / `aclrtCreateContext` / `aclrtCreateStream`，在线程里：

```cpp
// mc2/matmul_all_reduce/docs/aclnnMatmulAllReduce.md（调用示例）
        char hcom_name[128];
        ret = HcclGetCommName(args.hcclComm, hcom_name);           // 通信域名 = group 属性
        // ... 省略 tensor 创建 ...
        std::vector<int64_t> x1Shape = {32, 64};
        std::vector<int64_t> x2Shape = {64, 128};
        std::vector<int64_t> biasShape = {128};
        std::vector<int64_t> outShape = {32, 128};
        // ... 省略 host→device 拷贝 ...
        int64_t commTurn = 0;
        int64_t streamMode = 1;
        ret = aclnnMatmulAllReduceGetWorkspaceSize(x1, x2, bias, hcom_name, "sum", commTurn, streamMode,
                                                out, &workspaceSize, &executor);
        // ... 省略 workspace 申请 ...
        ret = aclnnMatmulAllReduce(workspaceAddr, workspaceSize, executor, args.stream);
        ret = aclrtSynchronizeStreamWithTimeout(args.stream, 10000);
```

样例的 shape 是 `x1 [32, 64] × x2 [64, 128]`——这就是一个 2 卡的行并行小例子：每卡 K = 64 是全局 K = 128 的一半，局部输出 `[32, 128]`，AllReduce 后得到完整的 `X @ W`。

### 6.3 UT 的组织方式

| 目录 | 内容 |
|---|---|
| `tests/ut/op_host/test_matmul_all_reduce_{shape,dtype}_infershape.cpp` + `.csv` | shape / dtype 推导的表驱动用例（dtype 含 INT8 → BF16/FP16 的规则） |
| `tests/ut/op_host/arch20/`、`arch32/`、`arch35/` | 按架构组织的 tiling 用例 |
| `tests/ut/op_kernel/test_matmul_all_reduce.cpp` + `matmul_all_reduce_data/` | kernel 用例与 golden 数据；`rac_server_stub.h` 是 AICPU 通信服务的桩，让 kernel 可以在无真实 HCCL 的环境下跑 |

和 RoPE 一样是"host 用例离线跑、kernel 用例配 golden"的组织方式，多出来的是通信服务的桩。

### 6.4 概述：`all_gather_matmul`——先聚合再算

同目录的 `mc2/all_gather_matmul`（约 2.2k 行）是另一种融合方向。README 的公式：

$$ y = (\mathrm{AllGather}(x_1)) \cdot x_2 + b $$

输入 `x1 (m, k)`、`x2 (k, n)`，输出 `(m × rank_size, n)`；属性多了 `rank_size`（通信域卡数）和 `is_gather_out`。A2 支持 2/4/8 卡（all mesh），A3 支持 2–32 卡（double ring）。

两者的差别在 TP 场景里的位置：

| | `matmul_all_reduce` | `all_gather_matmul` |
|---|---|---|
| 顺序 | **先算再聚合**：本卡 MatMul → 对结果 AllReduce | **先聚合再算**：对 x1 AllGather → 用聚合后的完整 x1 做 MatMul |
| 对应的 TP 切分 | 行并行（按 K 切）的输出侧 | 输入按序列/M 切开时的聚合侧，每卡随后要为所有 rank 的 token 算一遍 |
| 通信的数据 | MatMul 的**输出**（本例 8 MB） | MatMul 的**输入** x1（每卡 1 MB × 8 = 8 MB 聚合后） |
| 重叠方式 | 每轮算完 Commit，计算与下一轮通信重叠 | 先算本卡分片 `MatmulKernelLocal()`，同时 AICPU 做 AllGather；之后逐片 `hccl_.Wait(handleId)` 再算远端分片（`all_gather_matmul_full_mesh.h`） |
| 通信域参数 | `group` | `group` + `rank_size` |

`all_gather_matmul_full_mesh.h` 里的 `InnerProcess` 把这个顺序写得很清楚——本卡数据不等通信，远端数据到一片算一片：

```cpp
// mc2/all_gather_matmul/op_kernel/all_gather_matmul_full_mesh.h
    if ASCEND_IS_AIC {
        auto &&cfg = this->tilingData_->param;
        // 计算本卡数据
        this->MatmulKernelLocal();

        // 获取远端数据计算
        MatmulKernelGather(this->gatherGM_, this->cGM_, this->tilingData_->tileTiling, this->tilingData_->tileL2Tiling,
            handleId_, cfg.tileCnt);
```

`MatmulKernelGather` 内部的 `MatmulKernelCompute` 则是"逐片 `hccl_.Wait(handleId)`，到一片算一片"（同文件 `for (uint32_t i = 0; i < tileCnt; i++) { hccl_.Wait(handleId); ... }`）。两者共享同一套 AICPU 通信框架（`Hccl<HCCL_SERVER_TYPE_AICPU>`、`Mc2Msg`、逐轮 Commit/Wait），区别只在"通信的数据是输入还是输出"，以及由此决定的"先通信还是先计算"。

## 7. 面试与工作中怎么讲这个算子

**Q1：TP 里的 Linear 层什么时候用 AllReduce，什么时候用 AllGather？`matmul_all_reduce` 对应哪种？**

按 K 切（行并行）时每卡算出完整 `[m, n]` 的一部分和，需要 AllReduce 求和，对应 `matmul_all_reduce`（Megatron 的 row-parallel：MLP down-proj、attention out-proj）。按 N 切（列并行）时每卡得到输出的一段列，需要 AllGather 拼接；而当输入 token 也按卡切开时，列并行层之前要先把 x1 聚合起来，这就是 `all_gather_matmul`（先聚合再算）。接口文档只定义本卡的 `(m,k)`、`(k,n)`、`(m,n)`，切分是调用方的职责。

**Q2：通信和计算是怎么重叠的？靠什么同步？**

AI Core 只负责算：MatMul 按 M 切成 `tileCnt` 轮，每轮 `mmOp.Process()` 之后做一次 `SyncAll<false>()`（本卡全部 Cube + Vector 核），再由第 0 组的 Vector 核 `hccl_.Commit(handleId)` 通知 AICPU；AICPU 上的 HCCL 收到 Commit 就开始搬这一轮的数据，AI Core 则立即算下一轮。`AllReduce` 任务在 `Init` 里只登记一次（最后一个参数是 `tileCnt`），所有轮次结束后 `Wait` + `Finalize`。跨卡的同步由 HCCL 的 AllReduce 本身隐式完成。

**Q3：为什么 MatMul 输出可以直接被 HCCL 读到？**

tiling 的 `setUseBufferType()` 在总发送量不超过 HCCL 窗口（默认 200 MB，`HCCL_BUFFSIZE` 可调）时选 `MC2_BUFFER_TYPE_WINDOW_IN`；kernel 的 `Init` 把输出地址改成 `hccl_.GetWindowsInAddr(rankId())`，MatMul 的 C 矩阵直接写进窗口，省掉一次 GM 拷贝。超过窗口就退化为写 `OUTPUT`，多一次搬运；开确定性计算时也不走窗口。

**Q4：轮数是怎么定的？越多越好吗？**

不是。轮数由"公式化 tiling"用矩阵乘耗时模型和 AllReduce 耗时模型估算：计算不慢于通信就"短块后置"，否则"短块前置"；硬约束是最多 16 轮（`MAX_TILE_CNT`，受 ffts 队列限制）、块长 128 对齐（`BASE_BLOCK_M`）、最短块不小于对齐长度。每多一轮就多一次全核 `SyncAll`，而且 x2 每轮都要重新读一遍（本例 4 MB/轮），所以要平衡。

**Q5：调试时通信 hang 了，先看什么？**

先确认所有 rank 的 tiling 结果一致（轮数、每轮字节数）——Commit 次数对不上 HCCL 就会挂；再看 `WINDOW_IN`/`OUTPUT` 模式是否因窗口大小不同而分叉；必要时用 `debugMode`（只跑 AICPU / 只跑 Cube / 统计各阶段耗时）把计算和通信拆开单独计时。

## 8. 参考资料

- 仓库与文档：[gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) · [算子列表](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/op_list.md) · [算子开发指南](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/develop/aicore_develop_guide.md)
- 本算子：[README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/mc2/matmul_all_reduce/README.md) · [aclnnMatmulAllReduce 接口文档](https://gitcode.com/cann/ops-transformer/blob/9.0.0/mc2/matmul_all_reduce/docs/aclnnMatmulAllReduce.md) · [all_gather_matmul README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/mc2/all_gather_matmul/README.md)
- HCCL：[《HCCL API (C)》](https://hiascend.com/document/redirect/CannCommunityHcclCppApi)（`HcclGetCommName`、`HcclCommInitAll` 等接口的含义以官方文档为准，本文未展开）
- 下一篇（第 11 篇）会讲如何用 msprof 看 `matmul_all_reduce` 的通信/计算重叠：在 timeline 里找到 AI Core 的 MatMul 任务和 AICPU 的 HCCL 任务，对照本文 §5.2 检查第 i 轮 MatMul 是否真的与第 i−1 轮 AllReduce 在时间上重叠，以及 `SyncAll` 和最后一轮的 Wait 各占多少。

<!-- 事实核对记录：以下断言均在仓库 /home/z00802863/ops-transformer（分支 9.0.0，commit a138580d）中用 grep 回查确认
1. 通信域参数与属性：`this->Attr("group").AttrType(REQUIRED).String();`、`this->Attr("reduce_op").AttrType(OPTIONAL).String("sum");`、`this->Attr("comm_turn").AttrType(OPTIONAL).Int(0);` —— mc2/matmul_all_reduce/op_host/matmul_all_reduce_def.cpp:454-458；`this->MC2().HcclGroup("group");` —— 同文件 :476、:687；接口签名 `aclnnMatmulAllReduceGetWorkspaceSize(... group, reduceOp, commTurn, streamMode ...)` —— mc2/matmul_all_reduce/docs/aclnnMatmulAllReduce.md:32-42。
2. shape 约束：x1 维数 2–3、x2 维数 2、x1 不可转置、输出 (b,s,n)/(m,n) —— mc2/matmul_all_reduce/op_host/matmul_all_reduce_infershape.cpp:25-26（kMC2MinShapeSize=2, kMC2MaxShapeSize=3）、:65、:73、:80-82、:129-137；README "输入x1可为二维或者三维，其shape为(b, s, k)或者(m, k)" —— mc2/matmul_all_reduce/README.md:273-274。
3. TilingData 结构：`struct alignas(8) MatmulAllReduce910TilingData{ Mc2Tiling::Mc2Msg msg; Mc2Tiling::RCSTiling param; Mc2MatmulV3TilingData tilematmulTiling; Mc2MatmulV3TilingData tailmatmulTiling; };` —— mc2/matmul_all_reduce/op_kernel/arch32/unquant_matmul_all_reduce_tiling_data.h:53-58；Mc2Msg 字段 sendOff/sendCnt/turnNum/reuseMode/commOrder/waitPolicy/rspPolicy/stepSize/useBufferType —— mc2/common/inc/kernel/mc2_tiling_struct.h:53-103。
4. Tiling 关键公式：`args.sendOff = MutableTCubeTileTilingData().M * args_.orgNValue * args_.outputDtypeSize;`（:141）、`args.commOrder = 1; // 0先AiCPU后MM;  1为先MM后AICPU`（:131）、`args.turnNum = ... tileCnt + ... tailCnt;`（:155）—— mc2/matmul_all_reduce/op_host/op_tiling/matmul_all_reduce_tiling_base.cpp；窗口判定 `MC2_BUFFER_TYPE_WINDOW_IN` 与 200 MB 默认值 —— 同文件 :201-238。
5. 切轮次约束：`constexpr uint64_t MAX_TILE_CNT = 16;`（注释"受限ffts队列大小，最多切16轮" :131）、`tileArgs.mAlignLen = mc2tiling::BASE_BLOCK_M;` —— mc2/common/inc/tiling/hccl_formulaic_tiling.h:38, 56, 131；`constexpr uint32_t BASE_BLOCK_M = 128;` —— mc2/common/inc/tiling/matmul_formulaic_tiling.h:37；计算/通信耗时比较 `if (totalMatmulTime >= totalTpTime) { tilingM_.cutRes.shortTileAtBack = true; }` —— mc2/matmul_all_reduce/op_host/op_tiling/all_reduce_formulaic_tiling.cpp:50-54。
6. Kernel 侧 HCCL 调用：`Hccl<HCCL_SERVER_TYPE_AICPU> hccl_;`（:145）、`hccl_.AllReduce(addrs_->cGM, addrs_->outputGM, tileInfo_.cOffset, HCCL_DATA_TYPE, AscendC::HCCL_REDUCE_SUM, paramInTiling_->tileCnt);`（:76-78）、`addrs_->cGM = hccl_.GetWindowsInAddr(hccl_.GetRankId());`（:58）、`hccl_.Commit(handleId);`（:119）、`hccl_.Wait(tileInfo_.hcclHandleId);`（:126）、`hccl_.Finalize();`（:134）—— mc2/matmul_all_reduce/op_kernel/arch32/matmul_all_reduce_base.h；逐轮循环 `mmOp.Process(); ... this->PostProcEachTurn(...)` —— mc2/matmul_all_reduce/op_kernel/arch32/matmul_all_reduce_910_general.h:78-93。
7. 核类型与同步：`ASCENDC_TPL_KERNEL_TYPE_SEL(ASCENDC_TPL_MIX_AIC_1_2)` 配 FP_MM 非空分支 —— mc2/matmul_all_reduce/op_kernel/matmul_all_reduce_tiling_key.h:528-544；`Mc2SyncAll<ON_CUBE_AND_VECTOR>` → `SyncAll<false>();` —— mc2/matmul_all_reduce/op_kernel/common.h:334-346；`notifyFlag_ = (g_coreType == AscendC::AIV && GetBlockIdx() == 0);` —— matmul_all_reduce_base.h:43。
8. workspace：`workspaces[0] = libApiWorkSpaceSize_ + biasLen + softSyncSize + mmOutInt32Len + gmcFloat;`、`softSyncSize = mc2tiling::AC_MAX_AIV * 32`、`biasLen = AlignUp(orgNValue, SHAPE_ALIGN_SIZE) * sizeof(float)` —— matmul_all_reduce_tiling_base.cpp:489-514；`AC_MAX_AIV = 64`、`SHAPE_ALIGN_SIZE = 256` —— mc2/common/inc/tiling/matmul_formulaic_tiling.h:26, 32。
9. 卡数约束：`SUPPORT_RANK_SIZE_SET = {DAV_2002:{1,2,4}, DAV_2201:{1,2,4,8}, DAV_3510:{1,2,4,8,16,32,64}}` —— mc2/common/src/mc2_tiling_utils.cpp:231-237；README "支持1、2、4、8卡 / 1、2、4、8、16、32、64卡" —— mc2/matmul_all_reduce/README.md:292-293。
10. all_gather_matmul：公式 `y=AllGather(x1)@x2+bias`（README :17）、`rank_size` 属性（:113-115）、输出 `(m*rank_size, n)`（:138）、A2 2/4/8 卡（:142）、A3 2–32 卡 double ring（:145）；kernel `MatmulKernelLocal();` 后 `MatmulKernelGather(...)`，逐片 `hccl_.Wait(handleId);` —— mc2/all_gather_matmul/op_kernel/all_gather_matmul_full_mesh.h:100-107, 140-143。11. mc2 算子数：`grep -c 'mc2/' docs/zh/op_list.md` = 22。
待确认项：本例实际选用的轮数（取决于运行时耗时模型）；A2 的 Cube 核数（`GetCoreNumAic()` 运行时读取，文中 24 为示例值）；`libApiWorkSpaceSize_` 的具体数值；x2 多轮重读被 L2 吸收的比例；行并行场景下 bias 的 rank 级处理（源码未见，按公式推断）。
-->
