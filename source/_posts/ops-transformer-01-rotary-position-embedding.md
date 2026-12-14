---
title: ops-transformer 算子学习笔记（一）：从 RotaryPositionEmbedding 看 Ascend C 算子的工程结构
date: 2026-12-14 10:30:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, RoPE, 昇腾]
math: true
mermaid: true
---

> 基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`，2026-09-29）阅读源码整理。所有代码片段均直接摘自仓库，文中的文件路径相对于仓库根目录。

## 0. 写在前面

`ops-transformer` 是 CANN 算子库里的 **transformer 类大模型进阶算子库**——注意它不是基础算子库（Add/Relu/MatMul 那些在 CANN 包里），而是面向 LLM 场景的融合算子：FlashAttention 系列、MoE 路由系列、通信-计算融合系列等。这类算子有一个共同特点：**一个算子 = 一段模型结构的融合**，比如 `rotary_position_embedding`（下文简称 RoPE）就是把「切半 → 取负 → 拼接 → 乘 cos/sin → 相加」这五步融合成一个 kernel。

为什么选 RoPE 作为第一个精读的算子：

1. **概念上足够简单**：RoPE 的数学只有旋转矩阵，不需要先理解 online softmax 或者 MoE 路由；
2. **工程上足够完整**：它是一个"麻雀虽小五脏俱全"的算子——host 侧的算子定义、形状推导、tiling 模板注册，device 侧的双缓冲流水、`DataCopyPad` 非对齐搬运、向量 repeat 控制，全都有；
3. **有多条实现路径可以对比学习**：同一个算子内部就有 `half` / `interleave` 两种向量实现，A3 上还有一条把旋转改写成矩阵乘、走 Cube 的 `rotate_matrix` 实现（由可选输入 `rotate` 触发），Ascend 950 则使用独立的 `arch35` 实现——是一个很好的"同一问题多种硬件映射"的样本。

阅读前建议先了解 Ascend C 的基本概念（AI Core、UB、Vector 指令、Tiling 是什么），可以看仓库自带的 [算子开发指南](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/develop/aicore_develop_guide.md)。本文不会重复这些概念，而是聚焦"它们在一个真实算子里是怎么用的"。

## 1. ops-transformer 仓库全景

### 1.1 六大类、101 个算子

按 `docs/zh/op_list.md` 统计（9.0.0 分支）：

| 类别 | 数量 | 代表算子 | 一句话 |
|---|---|---|---|
| `attention/` | 28 | `flash_attention_score`、`fused_infer_attention_score`、`incre_flash_attention`、`prompt_flash_attention`、`sparse_flash_attention`、`lightning_indexer` | 训练/推理各种场景的注意力计算 |
| `moe/` | 26 | `moe_gating_top_k_softmax`、`moe_init_routing`、`moe_token_permute`、`moe_finalize_routing` | MoE 的门控、路由、token 重排、合并 |
| `mc2/` | 22 | `matmul_all_reduce`、`all_gather_matmul`、`moe_distribute_dispatch`、`moe_distribute_combine` | 矩阵乘与集合通信融合（AllReduce / AllGather / AllToAll 等） |
| `posembedding/` | 9 | `rotary_position_embedding`、`apply_rotary_pos_emb`、`rope_with_sin_cos_cache`、`qkv_rms_norm_rope_cache` | 旋转位置编码及其与 RMSNorm/量化/写 KV cache 的融合 |
| `gmm/` | 6 | `grouped_matmul`、`grouped_matmul_swiglu_quant` | 分组矩阵乘（MoE 专家计算的核心） |
| `ffn/` | 5 | `ffn`、`swin_transformer_ln_qkv` | FFN 及 Swin Transformer 专用融合 |

一个值得注意的点：**几乎每个算子都有 `_grad` / `_v2` / `_v3` / `_quant` / `_with_ep` 等变体**，这是算子库演进的常态——新需求（支持量化、支持 EP、支持新硬件）往往以新变体的形式加入，而不是修改老算子，以保证已部署模型的兼容性。

### 1.2 一个算子的标准目录结构

每个算子目录承载该算子的全部交付件。以 RoPE 为例：

```text
posembedding/rotary_position_embedding/
├── op_host/                       # Host 侧（跑在 CPU 上的部分）
│   ├── rotary_position_embedding_def.cpp         # 算子定义：输入/输出/属性/支持的 dtype
│   ├── rotary_position_embedding_infershape.cpp  # 形状推导
│   ├── rotary_position_embedding_tiling.h/.cpp   # Tiling 入口 + TilingData 结构体 + 模板注册
│   ├── rope_rotate_half_tiling.cpp                # half 模式的 tiling 实现
│   ├── rope_interleaved_tiling.cpp                # interleave 模式的 tiling 实现
│   ├── rope_rotate_matrix_tiling.cpp              # rotate_matrix 实现（A3，Cube）的 tiling
│   ├── rope_regbase_tiling_*.cpp                   # Ascend 950（regbase）的 4 组 tiling 实现
│   ├── op_api/aclnn_rotary_position_embedding.cpp/.h  # aclnn 用户接口（两段式）
│   └── config/<soc>/..._binary.json, ..._simplified_key.ini  # 各芯片的二进制/tiling key 配置
├── op_kernel/                     # Device 侧（跑在 AI Core 上的 kernel）
│   ├── rotary_position_embedding.cpp              # kernel 入口，按 tiling key 分发
│   ├── rotate_half_base.h / rotate_half.h         # half 模式实现（fp32）
│   ├── rotate_half_bf16.h                          # half 模式实现（fp16/bf16 升精度）
│   ├── rotate_interleaved_*.h                      # interleave 模式，按 S/BS/BSN 切分 + pad 变体
│   ├── rotate_matrix.h                             # rotate_matrix 实现：旋转改写为矩阵乘，A3 上走 Cube
│   └── arch35/...                                  # Ascend 950 专属实现（由 *_apt 入口使用）
├── op_graph/                      # 图模式调用的 proto
├── framework/                     # ONNX 插件
├── examples/test_aclnn_rotary_position_embedding.cpp  # 端到端调用示例
├── tests/ut/                      # 单元测试（op_host / op_api / op_kernel 三层）
├── docs/aclnnRotaryPositionEmbedding.md             # 接口文档
└── README.md
```

### 1.3 调用链路

把一个算子跑起来，数据和控制流经过下面这些环节。建议在读源码时把这张图放在旁边：

```text
用户代码 (examples/*.cpp)
  │  aclnnRotaryPositionEmbeddingGetWorkspaceSize(x, cos, sin, mode, out, &ws, &exec)
  ▼
op_api  ──►  读取 shape/dtype，做基础检查，调用框架的 GetWorkspaceSize
  │
  │  （框架内部触发）
  ▼
op_host  ──►  Infershape（推导输出 shape）
  │       └► Tiling（选择实现路径、切分数据、生成 TilingData）  ◄── 本文重点
  ▼
框架：SetBlockDim(n) 启动 n 个 AI Core，TilingData 随 kernel 参数下发
  │
  ▼
op_kernel ──►  GET_TILING_DATA 解包 → TILING_KEY_IS(key) 分发 → 类.Init().Process()  ◄── 本文重点
  │
  ▼
AI Core 执行：GM → UB → 向量指令计算 → GM
```

同一张图用 mermaid 画一遍，方便对照后文的章节号：

```mermaid
flowchart TD
    U["用户代码 examples/test_aclnn_rotary_position_embedding.cpp"]
    A["aclnn 两段式接口 GetWorkspaceSize + Run
op_host/op_api/aclnn_rotary_position_embedding.cpp"]
    subgraph HOST["op_host  CPU 侧"]
        I["Infershape 推导输出 shape
rotary_position_embedding_infershape.cpp"]
        T["Tiling 选择实现路径 切分数据 生成 TilingData
rope_rotate_half_tiling.cpp"]
    end
    F["框架 SetBlockDim 启动 n 个 AI Core 并随 kernel 参数下发 TilingData"]
    subgraph DEV["op_kernel  AI Core 侧"]
        G["GET_TILING_DATA 解包 TilingData
rotary_position_embedding.cpp"]
        K["TILING_KEY_IS 按 tiling key 分发到 Init / Process"]
    end
    X["AI Core 执行 GM → UB → 向量指令计算 → GM"]
    U --> A
    A --> I
    I --> T
    T --> F
    F --> G
    G --> K
    K --> X
```

**核心认知**：Host 侧和 Device 侧是两段独立编译的代码，它们之间唯一的契约是 `TilingData` 这个结构体（host 填、device 读）和 `tiling key`（host 设置、device 分支）。读懂一个 Ascend C 算子，本质上就是读懂"TilingData 的每个字段在 host 怎么算、在 device 怎么用"。

### 1.4 贯穿全文的 shape 例子

为了让后面 Tiling、UB 分块、Kernel 数据流的每一节都能算出具体数字，这里先固定一组输入，全文反复使用（取训练注意力场景的典型值）：

| 张量 | shape | 说明 |
|---|---|---|
| x | `[1, 32, 1024, 128]` | B=1, N=32（注意力头数）, S=1024（序列长度）, D=128（head_dim），dtype = fp16 |
| cos / sin | `[1, 1, 1024, 128]` | 所有 batch 和 head 共享同一份位置编码，dtype = fp16 |
| y | `[1, 32, 1024, 128]` | 与 x 同 shape、同 dtype |

<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:8px 0;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">B = 1</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">N = 32</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">S = 1024 → 切给各核（后文假设 32 个核，每核 32 行）</span>
  <span style="background:#fce4ec;padding:4px 8px;border-radius:4px;">D = 128 → 一次搬入 UB，每行 256 B</span>
</div>
<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:8px 0;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">x [1, 32, 1024, 128] = 8 MB</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">cos [1, 1, 1024, 128] = 256 KB</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">sin [1, 1, 1024, 128] = 256 KB</span>
  <span style="background:#fce4ec;padding:4px 8px;border-radius:4px;">y [1, 32, 1024, 128] = 8 MB</span>
</div>

各张量的字节数（fp16 每个元素 2 B）：

- x：1 × 32 × 1024 × 128 = **4,194,304 个元素**，× 2 B = 8,388,608 B = **8 MB**
- cos：1 × 1 × 1024 × 128 = 131,072 个元素，× 2 B = 262,144 B = **256 KB**；sin 同样 256 KB
- y：与 x 同 shape，**8 MB**

一个核的 UB 只有 192 KB（见 3.3.5），连 256 KB 的 cos 都装不下，所以 x、cos、sin 都必须按 S 维切成小块搬进 UB——这就是后文 `storeSLines` 要解决的问题。另外注意，这个例子里 B = 1，x 和 cos 的第一维相等，按 3.3.3 节 `ChooseTilingMode()` 的判定顺序，它会被归到 **R_B1SD** 布局而不是 BNSD（详见 3.3.4 的算例）；两种布局切分 S 维的方式完全一样，所以后文的算术对两者都适用。

## 2. 背景：RoPE 在算什么

### 2.1 数学

RoPE（Rotary Position Embedding，[Su et al. 2021](https://arxiv.org/abs/2104.09864)）的思路是：**不把位置信息加到 token 向量上，而是把 token 向量按其位置 m 旋转一个角度**，这样两个 token 做点积时结果只依赖相对位置。

把 head_dim=D 的向量看成 D/2 个二维平面，第 i 对分量 $(x_{2i}, x_{2i+1})$ 按角度 $m\theta_i$ 旋转：

$$ y_{2i}   = x_{2i}\cos(m\theta_i) - x_{2i+1}\sin(m\theta_i) $$

$$ y_{2i+1} = x_{2i+1}\cos(m\theta_i) + x_{2i}\sin(m\theta_i) $$

写成向量形式（$\odot$ 是逐元素乘）：

$$ y = x \odot \cos + \mathrm{rotate}(x) \odot \sin $$

其中 `rotate(x)` 的定义决定了"哪两个维度配成一对"，这也就是本算子 `mode` 属性的由来：

| mode | 名称 | 配对方式 | rotate(x) | 对应模型实现 |
|---|---|---|---|---|
| 0 | half | 前半 D/2 和后半 D/2 配对 | `cat(-x[D/2:], x[:D/2])` | LLaMA / Qwen / Mistral（HF 的 `rotate_half`） |
| 1 | interleave | 相邻两维配对 | 偶数位、奇数位交错后同 half | GPT-J / RoFormer 原始实现 |
| 2 | quarter | 四等分配对（仅 950） | `cat(-x2, x1, -x4, x3)` | — |
| 3 | interleave-half | 先交错再 half（仅 950） | 见 README | DeepSeek 变体 |

`cos` / `sin` 是预先按位置算好的张量，shape 与 x 相同或可广播（比如 `[1, 1, S, D]`，所有 batch 和 head 共享）。算子本身不计算三角函数，只做"乘加"。

### 2.2 手算一遍（half 模式）

取 D=2，位置 m 的 cos=0.8、sin=0.6（3-4-5 三角形，数字好算），输入 x = [1, 2]：

- x1 = [1]，x2 = [2]
- rotate(x) = cat(-x2, x1) = [-2, 1]
- y = [1, 2]·[0.8, 0.8] + [-2, 1]·[0.6, 0.6] = [0.8, 1.6] + [-1.2, 0.6] = **[-0.4, 2.2]**

用旋转矩阵验证：第一行 $0.8 \times 1 - 0.6 \times 2 = 0.8 - 1.2 = -0.4$，第二行 $0.6 \times 1 + 0.8 \times 2 = 0.6 + 1.6 = 2.2$，与上面一致 ✓

记住这个例子，第 5 节讲 kernel 的实现技巧时会回来对照。

## 3. Host 侧精读

### 3.1 算子定义：`rotary_position_embedding_def.cpp`

这个文件用 `OpDef` 的链式 API 向框架"登记"算子的静态信息：

```cpp
class RotaryPositionEmbedding : public OpDef {
public:
    explicit RotaryPositionEmbedding(const char *name) : OpDef(name)
    {
        this->Input("x").ParamType(REQUIRED)
            .DataType({ge::DT_FLOAT16, ge::DT_FLOAT, ge::DT_BF16})
            .Format({ge::FORMAT_ND, ge::FORMAT_ND, ge::FORMAT_ND})
            .AutoContiguous();
        this->Input("cos").ParamType(REQUIRED) /* ... 同上 ... */;
        this->Input("sin").ParamType(REQUIRED) /* ... 同上 ... */;
        this->Input("rotate").ParamType(OPTIONAL) /* ... rotate_matrix 模式用 ... */;
        this->Output("y").ParamType(REQUIRED) /* ... 同上 ... */;
        this->Attr("mode").AttrType(OPTIONAL).Int(0);          // 默认 half 模式
        // ... 按 SoC 注册配置 ...
    }
};
OP_ADD(RotaryPositionEmbedding);
```

几个值得注意的细节：

- **`.AutoContiguous()`**：告诉框架"如果用户传进来的 tensor 在内存上不连续，框架帮我先转成连续的"。这让 kernel 可以假设输入是稠密 ND 排布，省掉大量 stride 处理。
- **按 SoC 分别注册**：文件后半段对 `ascend910b`/`ascend910_93`（A2/A3）、`ascend950`、`kirinx90`/`kirin9030`/`ascend310p` 分别调用 `AddConfig`，其中 `ExtendCfgInfo("opFile.value", ...)` 指定该 SoC 编译哪个 kernel 入口文件——950 用的是独立的 `rotary_position_embedding_apt`（配套 `arch35/` 下的实现），其他 SoC 用 `rotary_position_embedding`。麒麟/310P 的配置还额外去掉了 BF16 支持。**这是"一份 host 代码服务多种硬件"的做法。**
- `OP_ADD(RotaryPositionEmbedding)` 是注册宏，算子名必须和目录名、kernel 函数名一致。

### 3.2 形状推导：`rotary_position_embedding_infershape.cpp`

逻辑很直白：输出 y 的 shape 等于 x 的 shape，dtype 等于 x 的 dtype。

```cpp
static ge::graphStatus InferShapeForRotaryPositionEmbedding(gert::InferShapeContext *context)
{
    const gert::Shape *xShape = context->GetInputShape(INPUT_X_INDEX);
    // ...
    gert::Shape *yShape = context->GetOutputShape(OUTPUT_Y_INDEX);
    // yShape <- xShape（略去日志和空指针检查）
}
static graphStatus InferDataTypeForRotaryPositionEmbedding(gert::InferDataTypeContext *context)
{
    context->SetOutputDataType(OUTPUT_Y_INDEX, context->GetInputDataType(INPUT_X_INDEX));
}
```

### 3.3 Tiling：Host 侧最核心的逻辑

Tiling 要回答的问题是：**"这个 kernel 要启动几个核？每个核处理哪一块数据？每次搬多少进 UB？"** 对 RoPE 来说，还要先回答"用哪条实现路径"。

#### 3.3.1 模板注册表：三种模式各占一个 tiling 类

`rotary_position_embedding_tiling.cpp` 的核心只有几行：

```cpp
ge::graphStatus Tiling4RotaryPositionEmbedding(gert::TilingContext *context)
{
    return Ops::Transformer::OpTiling::TilingRegistry::GetInstance().DoTilingImpl(context);
}

REGISTER_OPS_TILING_TEMPLATE(RotaryPositionEmbedding, RopeRotateMatrixTilingClass, 49999);
REGISTER_OPS_TILING_TEMPLATE(RotaryPositionEmbedding, RopeRotateHalfTilingClass,    50000);
REGISTER_OPS_TILING_TEMPLATE(RotaryPositionEmbedding, RopeInterLeavedTilingClass,   60000);

IMPL_OP_OPTILING(RotaryPositionEmbedding)
    .Tiling(Tiling4RotaryPositionEmbedding)
    .TilingParse<RotaryPositionEmbeddingCompileInfo>(TilingPrepareForRotaryPositionEmbedding);
```

这是 ops-transformer 里通用的 **Tiling 模板注册表模式**：每个 tiling 类实现 `IsCapable()`（我能不能处理这个输入）和 `DoOpTiling()`（怎么切分），注册时带一个优先级数字。运行时 `DoTilingImpl` 按优先级依次询问，第一个说"能"的类胜出。

`IsCapable()` 的判断依据不止一个维度。以 half 类为例（`rope_rotate_half_tiling.h`）：

```cpp
bool IsCapable() override
{
    if ((socVersion_ == platform_ascendc::SocVersion::ASCEND910B ||
         socVersion_ == platform_ascendc::SocVersion::ASCEND310P ||
         socVersion_ == platform_ascendc::SocVersion::KIRINX90 ||
         socVersion_ == platform_ascendc::SocVersion::KIRIN9030) && inputMode_ != MODE_ROTATE_INTERLEAVED) {
        return true;
    }
```

也就是说它同时看 **SoC** 和 **`mode` 属性**：在 A2 / 310P / Kirin 上，half 类认领 `mode=0`，interleaved 类认领 `mode=1`；rotate_matrix 类则在 A2/A3 上按"是否传了可选输入 `rotate`"认领（所以它不是靠 `mode` 选择的）。上面只列出了主文件里的 3 个类，另外还有 4 个 `RopeRegBaseTilingClass*`（`AB` / `AAndB` / `ABAAndBA` / `BAB`）在 `rope_regbase_tiling_*.cpp` 里注册，专门服务 Ascend 950。

好处是：**新增一条实现路径 = 新增一个 tiling 类 + 一行注册**，不用改已有代码；而"哪条路径在哪种硬件上生效"完全由 `IsCapable()` 集中表达。

#### 3.3.2 tiling key：把"实现路径"编码成一个整数

host 选好路径后，要通过一个整数告诉 device。half 模式的编码规则（`rope_rotate_half_tiling.cpp`）：

```cpp
const uint64_t TILING_KEY_PREFIX = 1000;
const uint64_t TILING_MODE_WEIGHT = 10;
inline uint64_t GetTilingKey(uint64_t tilingMode, uint64_t tilingDtype)
{
    return TILING_KEY_PREFIX + tilingMode * TILING_MODE_WEIGHT + tilingDtype;
}
```

其中 tilingMode 是布局编码，tilingDtype 是数据类型编码：

| tilingMode | 含义 | 判定条件（x shape vs cos shape） |
|---|---|---|
| 1 `BNSD` | cos/sin 只有 S、D 两维有效，B、N 维广播 | x 的 B、N 维与 cos 不同 |
| 2 `BSND` | 同上，BSND 排布 | x 的 B、D 维与 cos 不同 |
| 3 `SBND` | 同上，SBND 排布 | x 的 S、D 维与 cos 不同 |
| 4 `NO_BROADCAST` | cos/sin 与 x 完全同 shape | 三个维度都相同 |
| 5 `BND` | S=1（decode 场景），cos/sin 只有一行 D | cos 的前三个维度均为 1（shape 为 `[1,1,1,D]`） |
| 6 `R_B1SD` | cos 是 B1SD（N 维广播） | 仅 N 维不同 |

| tilingDtype | 类型 |
|---|---|
| 1 | FP32 |
| 2 | FP16 |
| 3 | BF16 |

于是 **1011 = BNSD + FP32**，**1012 = BNSD + FP16**，**1061 = R_B1SD + FP32**，以此类推。interleave 模式用 2xxx（2000/2010/2020 = 按 S 切 × fp16/bf16/fp32，2100 段按 BS 切，2200 段按 BSN 切，尾数 +1 表示需要 pad 的变体），rotate_matrix 用 3xxx。

这种"高位段区分模式、中间位区分布局、末位区分 dtype"的编码，在 CANN 算子里非常常见，读懂 key 的构成就等于读懂了实现路径的全集。

#### 3.3.3 布局识别：`ChooseTilingMode()`

这个函数通过比较 x 和 cos 的三个前导维度，用一串 `if / else if` 把输入归到上面 6 种布局之一。它的巧妙之处是**不要求用户声明布局，而是从广播关系中反推**：如果 cos 在 B、N 两维是 1 而 S、D 不是，那 x 一定是 BNSD。这也是为什么 README 里 half 模式的 cos/sin 支持 `11SD`、`B1SD`、`BNSD` 等多种 shape——它们都落在这 6 种分类里。

#### 3.3.4 核切分：former / tail 模式

```cpp
/* Split S lines to each core, former core maybe deal one more line than tail core. */
inline void RotateHalfTiling::GetCoreDataTiling()
{
    uint64_t totalS = tilingData_.get_totalSLines();
    if (totalS <= coreNum) {
        formerCoreNum = totalS;  tailCoreNum = 0;  coreNum = totalS;   // 核数多于行数：一核一行，多余的核不启动
    } else {
        formerCoreNum = GetRem(totalS, coreNum);                       // 前 totalS % coreNum 个核
        tailCoreNum   = coreNum - formerCoreNum;                       // 其余的核
    }
    tilingData_.set_formerSLines(GetCeilDiv(totalS, coreNum));        // 前 group 每核 ceil 行
    tilingData_.set_tailSLines(GetDiv(totalS, coreNum));              // 后 group 每核 floor 行
}
```

这是 Ascend C 里最经典的数据切分手法：把 S 维（序列长度 × 需要广播的 B×N，统称"行"）平均分给 `GetCoreNumAiv()` 个向量核。如果不能整除，让前 `totalS % coreNum` 个核多处理一行（former），其余少一行（tail）。**所有 "former*" / "tail*" 字段成对出现**，kernel 里用 `GetBlockIdx() < formerCoreNum` 判断自己是哪一组（见 5.2）。

**用 1.4 节的例子算一遍。** 先确认 `totalSLines` 取的是哪一维。`ChooseTilingMode()`（`rope_rotate_half_tiling.cpp:325-330`）里 BNSD 分支的条件是 `xFirstDim != rFirstDim && xSecondDim != rSecondDim`，命中后 `set_totalSLines(xThirdDim)`——即 **BNSD 布局下 totalSLines 取的是第三维 S**，B、N 两维只记到 `broadcastFirstDim` / `broadcastSecondDim`，留给 kernel 去循环。不过本例 B = 1，x 和 cos 的第一维相等，BNSD 分支不命中；按判定顺序往下走到 `rSecondDim != xSecondDim && rFirstDim == xFirstDim && rThirdDim == xThirdDim`（`:361-366`），命中的是 **R_B1SD** 分支，tiling key = 1000 + 6 × 10 + 2 = **1062**（fp16），它同样 `set_totalSLines(xThirdDim)`。所以不管 B 是 1 还是更大，这个例子的 `totalSLines` 都是 S = 1024 行；顺带一提，3.3.6 节的 `CheckBnsdBlockSkip()` 只对 BNSD 生效（`:462`），本例不会被它拦下。

核数来自 `GetCoreNumAiv()`（`:483`），是运行时从平台读到的 AIV 核数。本文**假设 32 个 AIV 核**（910B 系列的实际值以平台返回为准），代入 `GetCoreDataTiling()`：

- totalS = 1024 > coreNum = 32，走 else 分支：formerCoreNum = 1024 % 32 = **0**，tailCoreNum = 32 − 0 = **32**
- formerSLines = ceil(1024 / 32) = **32** 行，tailSLines = floor(1024 / 32) = **32** 行
- `SetBlockDim(32)`：启动 32 个核，全部是 tail 核，每核 32 行 S。每行 D = 128，所以每核要处理 32 × (B × N × D) = 32 × (1 × 32 × 128) = 131,072 个 fp16 的 x（256 KB），以及 32 × (B × D) = 32 × 128 = 4,096 个 fp16 的 cos 和同样多的 sin（各 8 KB）

1024 恰好被 32 整除，所以 former 组是空的。换一个不能整除的数字就能看到 former / tail 的分工：假设 S = 1000、仍是 32 个核，则 formerCoreNum = 1000 % 32 = 8，tailCoreNum = 32 − 8 = 24，formerSLines = ceil(1000 / 32) = 32，tailSLines = floor(1000 / 32) = 31，校验 8 × 32 + 24 × 31 = 256 + 744 = 1000 ✓——前 8 个核各多做一行，正好把余数消化掉。

<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:8px 0;">
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">核 0 ～ 核 31：各 32 行 × D=128</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">S = 1024 行 = 32 核 × 32 行，余数 0 → 没有 former 核</span>
</div>

#### 3.3.5 UB 分块：一次搬多少

每个核分到的数据通常放不进 UB（Ascend 910B 的 UB 是 192 KB），所以要再切成若干次循环：

```cpp
inline void RotateHalfTiling::GetStoreLines(const uint64_t ubSize, const uint64_t bytePerData, const ge::DataType &dtype)
{
    uint64_t ubNum = dtype == ge::DT_FLOAT ? DOUBLE_BUFFER * UB_NUM      // fp32: 2 × 4 = 8 份
                                            : DOUBLE_BUFFER * UB_NUM_BF16; // fp16/bf16: 2 × 12 = 24 份
    uint64_t splitUbSize = GetDiv(ubSize - UB_RESERVE_SIZE, ubNum);      // 预留 2KB 后均分
    uint64_t storeSLines = GetDiv(splitUbSize, bytePerData * tilingData_.get_dPadLength());
    tilingData_.set_storeSLines(storeSLines);
    // ...
}
```

为什么是 4 份（fp32）或 12 份（fp16/bf16）？因为 UB 里要同时放 x、cos、sin、y 四个缓冲区，再乘双缓冲（ DOUBLE_BUFFER = 2）；fp16/bf16 路径还要额外放升精度后的 fp32 副本（见 5.5），所以份数更多。`storeSLines` 就是"一个 UB 分块能装几行 D_pad"，后面的 `GetUbLoopTiling()` 据此算出每个核要循环 `ubLoop` 次整块 + `ubLast` 行尾块。

**用 1.4 节的例子算一遍（fp16）。** `ubSize` 来自 `GetCoreMemSize(UB)`（`:485`），910B 上为 192 KB = 196,608 B；fp16 下 `ubNum` 以源码常量为准：`DOUBLE_BUFFER × UB_NUM_BF16 = 2 × (3 × 4) = 24` 份（常量定义在 `rope_rotate_half_tiling.cpp:42`、`:45`，算式在 `:275`）。于是：

- 预留后可用：196,608 B − `UB_RESERVE_SIZE` 2,048 B（`:48`）= 194,560 B
- 每份大小 splitUbSize = floor(194,560 / 24) = **8,106 B**（约 7.9 KB）
- 一行 D_pad = 128 个 fp16 占 2 B × 128 = 256 B（D/2 = 64 个 fp16 = 128 B，是 32 B block 的整数倍，所以 `isAligned = 1`、`dPadLength = D = 128`，见 `:388-391`）
- storeSLines = floor(8,106 / 256) = **31 行**；`storeDataLength = storePadDataLength = 31 × 128 = 3,968` 个元素

再接上 3.3.4 的结果：每核 32 行，`GetUbLoopTiling()`（`:228-232`）算出 ubLoop = floor(32 / 31) = **1**，ubLast = 32 % 31 = **1**——每个核搬 1 个 31 行的整块，再搬 1 个 1 行的尾块，尾块的 `ubLastPadDataLength = 1 × 128 = 128` 个元素。

<div style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:8px 0;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">UB 192 KB − 预留 2 KB = 190 KB</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">÷ 24 份 = 每份 8,106 B</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">÷ 256 B/行 = 每份 31 行</span>
  <span style="background:#fce4ec;padding:4px 8px;border-radius:4px;">每核 32 行 = 1 × 31 行 + 1 行</span>
</div>

这 24 份在 device 侧对应什么？fp16 路径的 `RotateHalfBf16<half, float>::Init()`（`op_kernel/rotate_half_bf16.h:76-84`）实际分配的是 4 个双缓冲队列（x / cos / sin / y，各 2 × 3,968 × 2 B）加 4 个单缓冲的 fp32 `TBuf`（xBuf / xNewBuf / cosBuf / sinBuf，各 3,968 × 4 B），合计 8 × 7,936 B + 4 × 15,872 B = 63,488 B + 63,488 B = **126,976 B ≈ 124 KB**，小于 192 KB。对比可见 host 按 24 份预留比 device 的实际用量（相当于 16 份 fp16 大小的缓冲）更保守，`storeSLines` 因此略小于理论最大值，但绝不会把 UB 撑爆。

#### 3.3.6 对齐与一条有趣的"拒绝"规则

`GetAlignedInfo()` 判断 D/2 是否按 32 字节（一个 block）对齐，不对齐时把 D/2 向上取整到 block 边界得到 `halfDPadLength`，kernel 搬运时按 pad 后的长度放、按真实长度算。

`CheckBnsdBlockSkip()` 则是一条**经验性的性能保护**：当输入是 BNSD 布局、且 B×N 相对于 S 很大时，RoPE 融合算子反而比"拆成几个小算子"更慢（因为 cos/sin 需要反复广播）。这时 tiling 直接返回失败并打印日志，提示用户不要用融合算子。代码注释写得很坦诚：

```cpp
 * Check do not use Rope:
 * 1. layout=BNSD
 * 2. if D is aligned: check B * N > 8 * S --> return true
 * 3. if D is unaligned: check 2 * B * N > S / coreNum && D < 80 --> return true
 * **Note: The above judgment conditions are empirical values obtained through testing**
```

#### 3.3.7 收尾：把结果交给框架

```cpp
ge::graphStatus RopeRotateHalfTilingClass::DoOpTiling()
{
    RotateHalfTiling rotateHalfTiling(context_);
    auto tilingRes = rotateHalfTiling.DoRotateHalfTiling();     // 上面所有步骤
    // ...
    context_->SetTilingKey(rotateHalfTiling.tilingKey);          // 告诉 device 走哪条路径
    context_->SetBlockDim(rotateHalfTiling.coreNum);             // 启动多少个核
    rotateHalfTiling.tiling.SaveToBuffer(context_->GetRawTilingData()->GetData(), /* capacity */);
    context_->GetRawTilingData()->SetDataSize(rotateHalfTiling.tiling.GetDataSize());
    size_t *currentWorkspace = context_->GetWorkspaceSizes(1);
    currentWorkspace[0] = 0 + 16 * 1024 * 1024;                  // 用户 ws=0，系统 ws=16MB
    return ge::GRAPH_SUCCESS;
}
```

### 3.4 TilingData：Host 与 Device 之间的契约

`rotary_position_embedding_tiling.h` 用宏定义了 tiling 结构体。half 模式的 `RotateHalfParams` 有 30 多个字段，可以按语义分组理解：

| 分组 | 字段 | 含义 |
|---|---|---|
| 路径 | `tilingMode` | 布局编码 1~6 |
| 规模 | `gmLength`、`totalSLines`、`dLength`、`halfDLength` | 总元素数、总行数、D 维长度 |
| 广播 | `broadcastFirstDim`、`broadcastSecondDim` | 需要广播的维度大小（B、N 或 B×N） |
| 对齐 | `isAligned`、`dPadLength`、`halfDPadLength` | 是否对齐、pad 后的长度 |
| UB 分块 | `storeSLines`、`storeDataLength`、`storePadDataLength` | 一个分块装几行、多少元素 |
| former 核 | `formerCoreNum`、`formerSLines`、`formerUbLoop`、`formerUbLast`、`formerXDataLength`、`formerXCoreOffset`… | 前 group 核的完整描述 |
| tail 核 | `tailCoreNum`、`tailSLines`、`tailUbLoop`、`tailUbLast`、`tailXDataLength`… | 后 group 核的完整描述 |

三个模式的参数结构体再组合成一个总的 `RotaryPositionEmbeddingTilingData`：

```cpp
BEGIN_TILING_DATA_DEF(RotaryPositionEmbeddingTilingData)
    TILING_DATA_FIELD_DEF_STRUCT(RotateMatrixParams, rotateMatrixParams);
    TILING_DATA_FIELD_DEF_STRUCT(RotateHalfParams, rotateHalfParams);
    TILING_DATA_FIELD_DEF_STRUCT(RopeInterleavedParams, ropeInterleavedParams);
END_TILING_DATA_DEF;
REGISTER_TILING_DATA_CLASS(RotaryPositionEmbedding, RotaryPositionEmbeddingTilingData)
```

device 侧 `GET_TILING_DATA(tilingData, tiling)` 解出来的就是这个结构体，然后按 tiling key 取对应子结构体使用。`REGISTER_TILING_DATA_CLASS` 宏会生成 `get_xxx()` / `set_xxx()` 访问器，这就是 host 代码里 `tilingData_.get_dLength()` 的来源。

## 4. Device 侧精读

先看数据在一个核里怎么流动。以 1.4 节的例子（fp16，tiling key 1062）为例，每个核从 TilingData 里拿到 3.3.4 / 3.3.5 算好的参数后，数据流是这样的：

```mermaid
flowchart LR
    subgraph GM["GM 全局内存"]
        X["x [1,32,1024,128] 8 MB"]
        CS["cos / sin [1,1,1024,128] 各 256 KB"]
        Y["y [1,32,1024,128] 8 MB"]
    end
    subgraph UB["UB 本核 192 KB"]
        QX["inQueueX 双缓冲 每块最多 31 行 × 256 B"]
        QC["inQueueCos / inQueueSin 双缓冲 每块最多 31 行 × 256 B"]
        QY["outQueueY 双缓冲 每块最多 31 行 × 256 B"]
        FP["fp32 中间缓冲 xBuf / xNewBuf / cosBuf / sinBuf"]
    end
    subgraph VEC["Vector 向量指令"]
        SC["SinCompute：Muls 把每行前半的 sin 乘 -1"]
        CMP["XNewCopy 前后半交换 → Mul / Mul / Add"]
    end
    X -->|"DataCopy 搬入"| QX
    CS -->|"DataCopy 搬入"| QC
    QC --> SC
    SC --> CMP
    QX --> CMP
    CMP --> QY
    QY -->|"DataCopy 写回"| Y
```

每个核分到的 32 行 S 按 3.3.5 节切成 31 行 + 1 行两个块，每个块走一遍"搬入 → 计算 → 写出"；cos / sin 块在同一块内只搬一次，之后被 N = 32 个 x 块复用（本例 B = 1，所以是 1 × 32 = 32 次）。下面几节按这条链路的顺序拆开看。

### 4.1 kernel 入口：一个函数 + 一棵 if 树

```cpp
extern "C" __global__ __aicore__ void rotary_position_embedding(GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR rotate,
                                                                GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIV_1_0);   // 纯向量核（AIV），不占 Cube
    GET_TILING_DATA(tilingData, tiling);                 // 从 GM 解包 TilingData 到栈上
    GM_ADDR usrWorkspace = AscendC::GetUserWorkspace(workspace);

    if (TILING_KEY_IS(1011)) {           // BNSD + FP32
        RotateHalf<float> rotateHalfOp;
        rotateHalfOp.Init(x, cos, sin, y, tilingData);
        rotateHalfOp.Process();
    } else if (TILING_KEY_IS(1021)) {    // BSND + FP32
        RotateHalf<float> rotateHalfOp;
        rotateHalfOp.Init(x, cos, sin, y, tilingData);
        rotateHalfOp.Process();
    } // ... 1031/1041/1051/1061 同样是 RotateHalf<float>
    else if (TILING_KEY_IS(1012)) {      // BNSD + FP16：用升精度版本，计算类型 float
        RotateHalfBf16<half, float> rotateHalfOp;
        rotateHalfOp.Init(x, cos, sin, y, tilingData);
        rotateHalfOp.Process();
    } // ... 1022~1062 是 <half, float>，1013~1063 是 <bfloat16_t, float>
    // 后面还有 2xxx 的 interleave 分支（InterleavedSplitS/BS/BSN 及 Pad 变体）
    // 以及 3xxx 的 rotate_matrix 分支——它在 #if __CCE_AICORE__ == 220（A3）下编译，
    // 用 KERNEL_TYPE_MIX_AIC_1_2 占用 Cube 做矩阵乘（见 7 节的延伸阅读）
}
```

这是 Ascend C 算子入口的标准形态：

- **函数签名固定**：输入输出都是 `GM_ADDR`（全局内存地址），最后两个固定是 `workspace` 和 `tiling`；
- **`KERNEL_TASK_TYPE_DEFAULT`** 声明核的类型，`MIX_AIV_1_0` 表示只用向量核；
- **`GET_TILING_DATA`** 是编译器识别的宏，把 host 下发的字节流解释成第 3.4 节的结构体；
- **`TILING_KEY_IS(key)`** 也是编译器宏，对每个 key 生成一个独立的编译分支——所以不同 key 的代码可以引用完全不同的头文件、模板参数，互不干扰。

入口函数本身不含逻辑，**只做分发**；真正的实现是 `Init() → Process()` 两步走的类。这是整个仓库统一的写法，读任何算子都可以按这个模式切入。

### 4.2 `RotateHalf<T>`：资源声明与初始化

```cpp
template <typename T>
class RotateHalf : public RotateHalfBase<T, T> {
protected:
    TPipe pipe;                                         // 管线对象，管理 UB 分配和队列同步
    TQue<QuePosition::VECIN,  DOUBLE_BUFFER> inQueueX;  // 输入队列 ×3，双缓冲
    TQue<QuePosition::VECIN,  DOUBLE_BUFFER> inQueueCos;
    TQue<QuePosition::VECIN,  DOUBLE_BUFFER> inQueueSin;
    TQue<QuePosition::VECOUT, DOUBLE_BUFFER> outQueueY; // 输出队列，双缓冲
    GlobalTensor<T> xGm, cosGm, sinGm, yGm;             // 全局内存的"视图"

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR y,
                                const RotaryPositionEmbeddingTilingData &tilingData);
    __aicore__ inline void Process();
};
```

`Init()` 做两件事——**把 GM 地址绑到本核**，**在 UB 里分配队列**：

```cpp
template <typename T>
__aicore__ inline void RotateHalf<T>::Init(GM_ADDR x, GM_ADDR cos, GM_ADDR sin, GM_ADDR y,
                                           const RotaryPositionEmbeddingTilingData &tilingData)
{
    this->BaseMemberInit(tilingData);   // 从 TilingData 读出本核参数（见下）

    xGm.SetGlobalBuffer((__gm__ T *)x + this->xOffset + this->xCoreOffset * this->coreRelativeIdx, this->xAllocLength);
    yGm.SetGlobalBuffer((__gm__ T *)y + this->xOffset + this->xCoreOffset * this->coreRelativeIdx, this->xAllocLength);
    cosGm.SetGlobalBuffer((__gm__ T *)cos + this->rOffset + this->rCoreOffset * this->coreRelativeIdx, this->rAllocLength);
    sinGm.SetGlobalBuffer((__gm__ T *)sin + this->rOffset + this->rCoreOffset * this->coreRelativeIdx, this->rAllocLength);

    pipe.InitBuffer(inQueueX,   DOUBLE_BUFFER, this->storePadDataLength * sizeof(T));
    pipe.InitBuffer(outQueueY,  DOUBLE_BUFFER, this->storePadDataLength * sizeof(T));
    pipe.InitBuffer(inQueueCos, DOUBLE_BUFFER, this->storePadDataLength * sizeof(T));
    pipe.InitBuffer(inQueueSin, DOUBLE_BUFFER, this->storePadDataLength * sizeof(T));
}
```

`xOffset + xCoreOffset * coreRelativeIdx` 就是"本核在全局内存里的起点"：former 核 `xOffset = 0`、tail 核 `xOffset = formerXCoreOffset`（前者处理的总长度），`coreRelativeIdx` 是组内序号。这一行把第 3.3.4 节 host 算的切分方案原样映射到了 device。

`BaseMemberInit()` 里对应的分支，是 former/tail 模式在 device 侧的"另一半"：

```cpp
if (GetBlockIdx() < formerCoreNum) {              // 我是 former 核
    coreRelativeIdx = GetBlockIdx();
    coreSLines = formerSLines;  ubLoop = tiling.formerUbLoop;  ubLast = tiling.formerUbLast;
    xOffset = 0;  rOffset = 0;
} else {                                          // 我是 tail 核
    coreRelativeIdx = GetBlockIdx() - formerCoreNum;
    coreSLines = tailSLines;    ubLoop = tiling.tailUbLoop;    ubLast = tiling.tailUbLast;
    xOffset = tiling.formerXCoreOffset;  rOffset = tiling.formerRCoreOffset;
}
```

### 4.3 `Process()`：按布局选择循环骨架

```cpp
template <typename T>
__aicore__ inline void RotateHalf<T>::Process()
{
    if (this->layout == LAYOUT_BNSD || this->layout == LAYOUT_BSND ||
        this->layout == LAYOUT_SBND || this->layout == LAYOUT_NO_BROADCAST) {
        NormalProcess();        // 绝大多数情况
    } else if (this->layout == LAYOUT_R_B1SD) {
        RB1sdProcess();
    } else if (this->layout == LAYOUT_BND) {
        BndProcess();
    }
}

template <typename T>
__aicore__ inline void RotateHalf<T>::NormalProcess()
{
    for (uint32_t progress = 0; progress < this->ubLoop; progress++) {        // 整块循环 ubLoop 次
        SingleStepProcess(progress, this->storeSLines, this->storeDataLength, this->storePadDataLength);
    }
    if (this->ubLast > 0) {                                                    // 尾块 ubLast 行
        SingleStepProcess(this->ubLoop, this->ubLast, this->ubLastDataLength, this->ubLastPadDataLength);
    }
}
```

`NormalProcess` 就是 3.3.5 节 host 算好的 `ubLoop` / `ubLast` 在 device 上的展开。真正的"一步"是 `SingleStepProcess`：

```cpp
template <typename T>
__aicore__ inline void RotateHalf<T>::SingleStepProcess(uint32_t progress, uint32_t sLines, uint64_t copyLength,
                                                        uint64_t calcLength)
{
    uint64_t rOffset = progress * this->storeDataLength;
    CopyInR(rOffset, sLines, copyLength);                            // ① 搬 cos/sin 进 UB
    LocalTensor<T> cosLocal = inQueueCos.DeQue<T>();
    LocalTensor<T> sinLocal = inQueueSin.DeQue<T>();
    this->SinCompute(sinLocal, sLines);                              // ② 把 sin 的前半取负（核心技巧，见 4.4）

    if (this->layout == LAYOUT_BNSD) {
        uint64_t totalSdSize = this->totalSLines * this->dLength;
        for (uint32_t bnLoop = 0; bnLoop < this->bnSize; bnLoop++) { // ③ 对每个 (b, n)：搬 x → 算 → 搬出
            uint64_t xOffset = progress * this->storeDataLength + bnLoop * totalSdSize;
            CopyInX(xOffset, sLines, copyLength);
            Compute(cosLocal, sinLocal, sLines, calcLength);
            CopyOut(xOffset, sLines, copyLength);
        }
    } // ... BSND / SBND / NO_BROADCAST 分支类似，只是 xOffset 的计算方式不同
    inQueueCos.FreeTensor<T>(cosLocal);                              // ④ 释放 cos/sin
    inQueueSin.FreeTensor<T>(sinLocal);
}
```

这里体现了 **cos/sin 只搬一次、x 搬 B×N 次** 的优化：BNSD 布局下 cos/sin 在 B、N 维是广播的，同一个 S 分块的 cos/sin 对所有 (b, n) 都一样，所以先搬进来、处理好，再在循环里复用。`BndProcess()`（S=1 的 decode 场景）更进一步：cos/sin 只有一行 D，用 `RBroadCast()` 通过向量 `Copy` 的 repeat 机制把它在 UB 里复制成 N 行，之后每个 x 分块都直接用。

### 4.4 核心技巧：把"取负"折叠进 sin

现在回到 2.2 节的手算例子。`Compute()` 和它调用的两个 base 方法是这样的：

```cpp
/* copy x to xNew: x_l --> xNew_r, x_r --> xNew_l */
template <typename OriT, typename CmpT>
__aicore__ inline void RotateHalfBase<OriT, CmpT>::XNewCopy(LocalTensor<CmpT> &x, LocalTensor<CmpT> &xNew, uint16_t sLines)
{
    uint16_t stride = this->halfDPadLength * sizeof(CmpT) / BYTE_OF_BLOCK;
    DataCopyParams copyParams{sLines, stride, stride, stride};
    DataCopy(xNew, x[this->halfDPadLength], copyParams);                  // xNew 左半 ← x 右半
    DataCopy(xNew[this->halfDPadLength], x, copyParams);                  // xNew 右半 ← x 左半
}

/* x = x * cos, xNew = xNew * sin, y = x + xNew */
template <typename OriT, typename CmpT>
__aicore__ inline void RotateHalfBase<OriT, CmpT>::ComputeInner(LocalTensor<CmpT> &x, LocalTensor<CmpT> &xNew,
                                                                LocalTensor<CmpT> &cos, LocalTensor<CmpT> &sin,
                                                                uint32_t calcLength)
{
    Mul(x, x, cos, calcLength);
    Mul(xNew, xNew, sin, calcLength);
    Add(xNew, xNew, x, calcLength);
}

template <typename T>
__aicore__ inline void RotateHalf<T>::Compute(LocalTensor<T> &cos, LocalTensor<T> &sin, uint32_t sLines, uint32_t calcLength)
{
    LocalTensor<T> xLocal = inQueueX.DeQue<T>();
    LocalTensor<T> yLocal = outQueueY.AllocTensor<T>();
    this->XNewCopy(xLocal, yLocal, sLines);       // y ← swap(x)，注意：没有取负！
    this->ComputeInner(xLocal, yLocal, cos, sin, calcLength);
    outQueueY.EnQue(yLocal);
    inQueueX.FreeTensor<T>(xLocal);
}
```

注意 `XNewCopy` 只做了**前后半交换**，得到的是 `[x2, x1]`，而不是公式里的 `[-x2, x1]`。那个负号去哪了？在 `SinCompute()` 里：

```cpp
/* sin_l = -1 * sin_l */
template <typename OriT, typename CmpT>
__aicore__ inline void RotateHalfBase<OriT, CmpT>::SinCompute(LocalTensor<CmpT> &sin, uint32_t sLines)
{
    uint32_t repeatLoop = sLines / REPEAT_MAX;              // REPEAT_MAX = 255，一条指令最多重复 255 次
    uint8_t repeatLast = sLines % REPEAT_MAX;
    UnaryRepeatParams repeatParams{1, 1, repeatStride, repeatStride};   // 每次重复跳到下一行的开头

    for (uint32_t i = 0; i < repeatLoop; i++) {
        repeatOffset = i * REPEAT_MAX * dPadLength;
        for (uint32_t j = 0; j < innerHalfLoop; j++) {      // 内层循环按 256B 一条指令能处理的元素数切
            innerOffset = j * dataEachRepeat + repeatOffset;
            Muls(sin[innerOffset], sin[innerOffset], (CmpT)(-1.0), dataEachRepeat, REPEAT_MAX, repeatParams);
        }
        // ... 处理 256B 对不齐的尾巴（略）
    }
    // ... 处理 255 行对不齐的尾巴（略）
}
```

`Muls(dst, src, scalar, count, repeat, params)` 是"乘标量"向量指令：每次处理 `count` 个连续元素，重复 `repeat` 次，每次重复源和目的地址各前进 `repeatStride` 个 block。这里 `repeatStride = dPadLength × sizeof(T) / 32`，正好是一行 D 的 block 数，而 `count` 只覆盖 D/2——所以**每条指令只对每一行的前半部分乘 -1**，后半部分不动。

把三步代数上合起来（用 2.2 节的数字）：

| 步骤 | 左半（下标 l） | 右半（下标 r） |
|---|---|---|
| 原始 | x_l = [1]，sin_l = [0.6] | x_r = [2]，sin_r = [0.6] |
| ① `SinCompute`：sin_l ← −sin_l | sin_l = [−0.6] | sin_r = [0.6] |
| ② `XNewCopy`：y ← swap(x) | y_l = x_r = [2] | y_r = x_l = [1] |
| ③ `Mul(y, y, sin)` | y_l = 2 × (−0.6) = [−1.2] | y_r = 1 × 0.6 = [0.6] |
| ④ `Mul(x, x, cos)` | x_l = 1 × 0.8 = [0.8] | x_r = 2 × 0.8 = [1.6] |
| ⑤ `Add(y, y, x)` | **y_l = −1.2 + 0.8 = [−0.4]** | **y_r = 0.6 + 1.6 = [2.2]** |

结果 [−0.4, 2.2]，与手算一致。

<div style="border-left:4px solid #43a047;background:#f1f8e9;padding:8px 12px;margin:10px 0;">
<b>关键结论</b>：rotate(x) 需要的负号没有被实现在 x 上，而是在 <code>SinCompute()</code> 里提前折进了 sin 的前半部分——<code>sin_l ← −sin_l</code>。于是每个 x 分块只剩"前后半交换 + Mul / Mul / Add"三步纯向量指令，而那次取负只在每块 sin 上做一次，之后被 B × N 个 x 分块复用（1.4 节的例子里是 1 × 32 = 32 次）。
</div>

**为什么这样做？** 朴素实现是先 swap 得到 `[x2, x1]`，再对每行的前半取负得到 `[-x2, x1]`——这需要对**每个 x 分块**多做一次只作用于前半的 `Muls`。而把负号转移到 sin 上之后，那次 `Muls` 作用在 sin 上，而 **sin 在一个 UB 分块里只处理一次，之后被 B×N 个 x 复用**（见 4.3）。当 cos/sin 在 B、N 维广播时（最常见的推理/训练场景），取负的开销被摊薄了 B×N 倍；同时 x 的计算路径只剩 swap + `Mul`/`Mul`/`Add`，没有任何条件分支。

这是算子开发里非常典型的思路：**利用数学等价性，把代价从"循环内"移到"循环外"**。

### 4.5 搬运：`DataCopy` 与 `DataCopyPad`

`CopyInX` / `CopyOut` 里有一条 `isAligned` 分支，分别使用两种搬运 API：

```cpp
if (this->isAligned == true) {
    // D/2 按 32B 对齐：直接用定长 DataCopy，一条指令搬完连续的若干行
    DataCopy(xLocal, xGm[xStartOffset], copyLength);
} else {
    // D/2 不对齐：GM 里是紧凑排布，UB 里要把左右半区各摆到 32B 对齐的位置，用 DataCopyPad 逐半区搬运
    copyParams.blockCount = (uint16_t)(2 * sLines);   // 每行拆成左右两个半区，共 2×sLines 个块
    copyParams.blockLen   = this->halfDBytes;         // 每块真实长度（字节，可以不是 32 的倍数）
    copyParams.srcStride  = 0;                        // GM 侧半区之间无间隔
    copyParams.dstStride  = 0;                        // 每块在 UB 里自动补齐到 32B，块之间不额外留空
    DataCopyPad(xLocal, xGm[xStartOffset], copyParams, this->noPadParams);
}
```

两者的区别在于**对"块长度"的要求**：

- `DataCopy` 要求每个块的长度是 32 字节的整数倍（硬件按 block 搬），所以只能在 D/2 对齐时用；
- `DataCopyPad` 允许 `blockLen` 是任意字节数，并且会把每个块在 UB 里**自动补齐到 32B 对齐**。把每行的左右半区各作为一个块（`blockCount = 2 × sLines`），半区就自然落在对齐位置上——`halfDPadLength` 描述的正是这个补齐后的长度，后面的 `Muls` / `Mul` 才能按整块发指令。`dstStride` 字段则用于需要额外间隙的场景，比如 BSND / SBND 布局要把左右半区分两次搬入同一行时，用 `dstStride = halfDPadBlocks` 给右半区留位置。

BSND / SBND 布局在 GM 里 D 维不是最内层连续（中间夹着 N 或 B×N），所以即使对齐也要用 `DataCopyPad` 的 `srcStride` 跳过中间的数据——这些都是 host 侧 `CheckStrideSupport()` 里检查 `stride ≤ UINT16_MAX` 的原因（stride 字段是 16 位）。

### 4.6 fp16 / bf16：升精度计算

入口里 fp16/bf16 走的是另一个类 `RotateHalfBf16<OriT, CmpT>`，模板实例化为 `<half, float>` 和 `<bfloat16_t, float>`。`OriT` 是 GM 里的存储类型，`CmpT = float` 是计算类型。它在 `Init()` 里额外分配了四个 fp32 的 `TBuf`，计算前先 `Cast`：

```cpp
LocalTensor<CmpT> cosFp32 = cosBuf.Get<CmpT>();
LocalTensor<CmpT> sinFp32 = sinBuf.Get<CmpT>();
Cast(cosFp32, cosLocal, RoundMode::CAST_NONE, this->dPadLength);
Cast(sinFp32, sinLocal, RoundMode::CAST_NONE, this->dPadLength);
Muls(sinFp32, sinFp32, (CmpT)(-1.0), this->halfDPadLength);
```

后面的 `Mul / Mul / Add` 都在 fp32 上做，最后再 `Cast` 回 `OriT` 写出。这解释了 3.3.5 节里 fp16/bf16 的 UB 要分 24 份而不是 8 份——多出来的 16 份是 fp32 中间结果。代价是 UB 利用率下降，收益是避免 half 精度下乘加的累积误差，这是 CANN 算子里处理低精度输入的标准做法。

## 5. 怎么调用、怎么测

### 5.1 aclnn 两段式接口

CANN 对外统一用 `aclnnXxx` 命名的两段式接口：第一段算 workspace 大小并创建执行器，第二段真正下发。RoPE 的接口（`op_api/aclnn_rotary_position_embedding.h`）：

```cpp
aclnnStatus aclnnRotaryPositionEmbeddingGetWorkspaceSize(
    const aclTensor *x, const aclTensor *cos, const aclTensor *sin, int64_t mode,
    const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);
aclnnStatus aclnnRotaryPositionEmbedding(
    void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
```

`examples/test_aclnn_rotary_position_embedding.cpp` 的调用骨架（省去了初始化和错误检查）：

```cpp
// 1. 初始化
aclInit(nullptr);  aclrtSetDevice(deviceId);  aclrtCreateStream(stream);
// 2. 分配显存、把 host 数据拷上去、创建 aclTensor
std::vector<int64_t> xShape = {1, 1, 1, 128};
int64_t mode = 1;                                            // interleave 模式
aclCreateTensor(shape.data(), shape.size(), dataType, strides.data(), 0, aclFormat::ACL_FORMAT_ND, ...);
// 3. 两段式调用
aclnnRotaryPositionEmbeddingGetWorkspaceSize(x, cos, sin, mode, out, &workspaceSize, &executor);
aclrtMalloc(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
aclnnRotaryPositionEmbedding(workspaceAddr, workspaceSize, executor, stream);
aclrtSynchronizeStream(stream);
// 4. 拷回结果、比对、释放
```

`op_host/op_api/aclnn_rotary_position_embedding.cpp` 里 `GetWorkspaceSize` 的实现会做 dtype/shape 的基础校验，然后调用框架的 `ExecuteOpApi`，由框架触发第 1.3 节的 Infershape 和 Tiling。

### 5.2 三层单元测试

`tests/ut/` 下按 host 侧和 device 侧分开：

| 目录 | 文件 | 测什么 |
|---|---|---|
| `tests/ut/op_host/` | `test_rotary_position_embedding_tiling.cpp` | 给定 shape/dtype，构造 `TilingContext` 跑 tiling，断言 tiling key、block dim、各字段；覆盖 fp32/fp16/bf16、TND 布局、rotate_matrix 的多 batch / 变长 S |
| `tests/ut/op_host/` | `test_rotary_position_embedding_infershape.cpp` | 输出 shape / dtype 推导 |
| `tests/ut/op_host/op_api/` | `test_aclnn_rotary_position_embedding.cpp` | aclnn 接口层 |
| `tests/ut/op_kernel/` | `test_rotary_position_embedding.cpp` | 在真实设备或 Simulator 上跑 kernel，和 golden 比对；用例按 `test_case_mode_1_rotate_{fp32,fp16,bf16}` 命名，另有 `l2_` 前缀的 910B2 端到端用例 |

kernel 测试的 golden 数据由 `tests/ut/op_kernel/rotary_position_embedding_data/gen_data.py` / `gen_data_torch.py` 生成（用 NumPy / PyTorch 按 README 公式算参考值），`gen_tiling.py` 则按用例把 tiling 参数写成本地 UT 需要的二进制。这种"**host 侧用例离线跑、device 侧用例配 golden 数据**"的组织方式在整个仓库通用。

## 6. 从 RoPE 学到的 Ascend C 编程范式

把上面看到的东西抽象一下，这些模式在其他算子里会反复出现：

| 范式 | 在 RoPE 中的体现 |
|---|---|
| **Host / Device 契约 = TilingData + TilingKey** | host `SaveToBuffer`，device `GET_TILING_DATA`；host `SetTilingKey`，device `TILING_KEY_IS` |
| **入口只做分发，实现走 `Init() → Process()`** | `rotary_position_embedding.cpp` 是一棵 if 树，`RotateHalf<T>::Init/Process` 是实现 |
| **Tiling 模板注册表** | `REGISTER_OPS_TILING_TEMPLATE` + 优先级，三种植入路径并存 |
| **Tiling key 分段编码** | 1xxx half / 2xxx interleave / 3xxx matrix；十位布局、个位 dtype |
| **former / tail 核切分** | `GetCoreDataTiling()` 算、`GetBlockIdx() < formerCoreNum` 判 |
| **UB 分块 + 双缓冲队列** | `storeSLines` × `TQue<VECIN/VECOUT, 2>`，`Alloc/EnQue/DeQue/Free` 四步 |
| **循环外预处理** | cos/sin 搬一次、sin 取负一次，被 B×N 次 x 计算复用 |
| **数学等价变换降低指令数** | 负号从 x 挪到 sin，省掉一次 `Muls` 和拆分拷贝 |
| **32B 对齐与 `DataCopyPad`** | `isAligned` 分支；`halfDPadLength` 在 UB 里给半区留间隙 |
| **向量 repeat 控制** | `REPEAT_MAX = 255` 外层循环，`repeatStride` 按 D 行跳转 |
| **低精度升 fp32 计算** | `RotateHalfBf16<OriT, float>`，`Cast` 进 `Cast` 出 |
| **一份 host 服务多种硬件** | `def.cpp` 按 SoC `AddConfig`；950 用独立的 `_apt` 入口 + `arch35` 实现，A3 可选走 Cube 的 rotate_matrix |

## 7. 下一步学习建议

按难度递增，推荐这样的顺序：

1. **补齐 RoPE 的另外两条路径**：先读 `rope_interleaved_tiling.cpp` + `rotate_interleaved_split_s.h`，对比它和 half 模式在"配对方式"上的差异如何影响 tiling（interleave 模式不能像 half 那样用一次 swap 解决，所以多了 pad 变体）；再读 `rotate_matrix.h`，看 A3（910_93）如何把旋转改写成矩阵乘走 Cube——这是"同一算法在不同硬件单元上重新映射"的最佳样本。
2. **读同目录的融合算子**：`apply_rotary_pos_emb`（q、k 两路融合）、`qkv_rms_norm_rope_cache`（RoPE + RMSNorm + 量化 + 写 KV cache 四合一），体会"融合"是怎么一步步堆出来的。
3. **进入 MoE 系列**：从 `moe_gating_top_k_softmax`（sigmoid/softmax + topk）开始，再到 `moe_token_permute` / `moe_init_routing`，这些算子引入了排序、散射等 RoPE 没有的模式。
4. **最后挑战 attention**：`flash_attention_score` 是这个仓库最复杂的算子（online softmax、分块、Cube + Vector 协同），有了前面基础再读会顺很多。

动手方面，本机已经装好 CANN 9.0.0（`/home/developer/Ascend/cann-9.0.0`），仓库源码在 `/home/z00802863/ops-transformer`，可以按 [QUICKSTART](https://gitcode.com/cann/ops-transformer/blob/9.0.0/QUICKSTART.md) 跑一下 `examples/` 或 UT，用 `DumpTensor` 把 UB 里的中间结果 dump 出来和 4.4 节的手算对照，是理解最快的方式。

## 8. 参考资料

- 仓库与文档：[gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) · [算子列表](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/op_list.md) · [算子开发指南](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/develop/aicore_develop_guide.md) · [目录结构说明](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/context/dir_structure.md)
- RoPE 算子：[README](https://gitcode.com/cann/ops-transformer/blob/9.0.0/posembedding/rotary_position_embedding/README.md) · [aclnn 接口文档](https://gitcode.com/cann/ops-transformer/blob/9.0.0/posembedding/rotary_position_embedding/docs/aclnnRotaryPositionEmbedding.md)
- 论文：[RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- Ascend C 文档：[《Ascend C 算子开发》](https://hiascend.com/document/redirect/CannCommunityOpdevAscendC)（重点看"硬件架构与数据处理原理"和"Tiling"相关章节）

<!-- 事实核对记录
本次增补内容（mermaid 图、1.4 节 shape 例子、3.3.4 / 3.3.5 的算例、4 节数据流图）核对过的源码位置。路径相对仓库根目录，分支 9.0.0（commit a138580d）：
1. GetCoreNumAiv / GetCoreMemSize(UB) 的调用：posembedding/rotary_position_embedding/op_host/rope_rotate_half_tiling.cpp:483-485
2. UB_NUM_BF16 = 3 * 4、DOUBLE_BUFFER = 2、UB_RESERVE_SIZE = 2 * 1024：同文件 :42、:45、:48
3. GetStoreLines 中 ubNum = DOUBLE_BUFFER * UB_NUM_BF16、splitUbSize / storeSLines 算式：同文件 :272-281
4. ChooseTilingMode：BNSD 分支条件与 set_totalSLines(xThirdDim) 在 :325-330；R_B1SD 分支在 :361-366（本例 B=1 命中此分支）；TILING_MODE_R_B1SD = 6 在 :56；TILING_DTYPE_FP16 = 2 在 :59
5. GetCoreDataTiling 的 former / tail 算式：同文件 :188-209；GetUbLoopTiling 的 ubLoop / ubLast 在 :228-232；R_B1SD 的 X / cos 长度在 :246-249
6. GetAlignedInfo（D/2 对齐判定、dPadLength 取值）：同文件 :381-398
7. CheckBnsdBlockSkip 只对 TILING_MODE_BNSD 生效：同文件 :460-477
8. fp16 路径 InitBuffer（4 个双缓冲队列 + 4 个单缓冲 fp32 TBuf）：posembedding/rotary_position_embedding/op_kernel/rotate_half_bf16.h:76-84
9. RB1sdProcessBf16 中 cos/sin 每块搬一次、x 按 bnLoop 循环：同文件 :112-131、:224-242
假设值（非源码事实，文中已标注）：AIV 核数 32；UB 192 KB 为 910B 平台 GetCoreMemSize(UB) 的返回值，沿用原文已有说法，未在本次核对中实测。
-->
