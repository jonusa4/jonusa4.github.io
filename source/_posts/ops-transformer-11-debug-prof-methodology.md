---
title: ops-transformer 算子精读（11）：调试调优方法论——Simulator、DumpTensor 与 msprof 的实战框架
date: 2026-12-14 15:30:00
categories: [Ascend, 算子开发]
tags: [Ascend C, CANN, ops-transformer, msprof, 调试, 性能优化, 精度对齐]
math: true
mermaid: true
---

> 基于 [gitcode.com/cann/ops-transformer](https://gitcode.com/cann/ops-transformer) 分支 `9.0.0`（commit `a138580d`）的文档与源码整理。文中文件路径相对于仓库根目录。**本篇的"虚拟实验"部分（§3–§4 的耗时分布、瓶颈判定）是按源码算法做的推演，不是上板实测**；所有推演处均标注"推演"，所有工具名、环境变量、命令、文件路径均来自仓库文档。

## 0. 为什么需要一篇"方法论"（岗位视角）

前十篇我们逐个拆了算子：RoPE 的 Tiling 契约、FFN 的 MatMul 分块、FlashAttention 的 online softmax、MoE 的路由与重排、通信-计算融合的重叠设计。但真到岗位上，读完代码只是起点——**算子开发者的日常是"做实验"**：构造一个输入，跑一遍，看结果对不对；不对就找到哪一步开始不对；对了再看够不够快；不够快就找到时间去哪了；改完再确认没把对的改错。这个循环走得好不好，取决于两件事：**工具用得对不对**，以及**每一步该看什么指标、看到之后怎么判断**。

把 NPU 算子岗 JD 里常见的几个关键词映射到本文：

| JD 关键词 | 对应的技术点 | 本文章节 |
|---|---|---|
| 熟悉 CANN 调试调优工具链 | plog、`aclGetRecentErrMsg`、`printf`、`DumpTensor`、msDebug、msprof、CANN Simulator | §1 |
| 精度对齐 / 精度问题定位 | golden 的来源、比对结果怎么读、误差形态 → 排查方向 | §2 |
| 性能分析与优化 | msprof 输出字段、Simulator 流水泳道、访存/计算/同步瓶颈判定 | §3 |
| Tiling 设计与调优 | 用 `PrintTilingParams` 拿真值，核数 / UB 分块 / baseM·baseN·baseK 三个旋钮 | §4 |
| 回归验证意识 | 改完 tiling 之后必须回跑什么 | §5 |
| 对 transformer 算子的整体理解 | 11 篇算子的典型问题速查表 | §6 |

<div style="border-left:4px solid #f57c00;background:#fff8e1;padding:8px 12px;margin:10px 0;">
<b>阅读提示</b>：本文只引用仓库文档 <code>docs/zh/debug/op_debug_prof.md</code>、<code>docs/zh/debug/cann_sim.md</code> 和源码中能找到的事实。文档没有写的 msprof 指标名，本文不会编造；凡是"应该看到什么"的描述都是基于源码算法的推演，上板时请以实际采集结果为准。
</div>

## 1. 工具链全景：三件工具各管一段

### 1.1 一张表看清分工

算子出问题时，先要回答"该用哪个工具"。仓库文档给出的工具可以按"它回答什么问题"分成三层：

<div style="overflow-x:auto;margin:8px 0;">
<table style="border-collapse:collapse;width:100%;font-size:14px;">
<tr style="background:#e3f2fd;">
<th style="border:1px solid #90caf9;padding:6px 10px;text-align:left;">工具</th>
<th style="border:1px solid #90caf9;padding:6px 10px;text-align:left;">回答什么问题</th>
<th style="border:1px solid #90caf9;padding:6px 10px;text-align:left;">典型入口</th>
<th style="border:1px solid #90caf9;padding:6px 10px;text-align:left;">输出在哪</th>
<th style="border:1px solid #90caf9;padding:6px 10px;text-align:left;">适用芯片 / 限制</th>
</tr>
<tr>
<td style="border:1px solid #bbdefb;padding:6px 10px;">plog + <code>ASCEND_SLOG_PRINT_TO_STDOUT</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">Host 侧（tiling、aclnn 封装）在哪一步失败、报了什么</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;"><code>export ASCEND_SLOG_PRINT_TO_STDOUT=1</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;"><code>$HOME/ascend/log/debug/plog/plog-pid_*.log</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">通用</td>
</tr>
<tr>
<td style="border:1px solid #bbdefb;padding:6px 10px;"><code>aclGetRecentErrMsg()</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">aclnn 接口为什么返回错误</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">在 <code>GetWorkspaceSize</code> 返回非 0 后立刻调用</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">标准输出，形如 <code>AclNN_Parameter_Error(EZ1001)</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">通用</td>
</tr>
<tr>
<td style="border:1px solid #bbdefb;padding:6px 10px;"><code>AscendC::PRINTF</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">kernel 里某个标量（block 长度、循环次数）是多少</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">源码中插入 <code>AscendC::PRINTF("... %llu\n", x)</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">运行日志</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">只支持 Scalar 类型</td>
</tr>
<tr>
<td style="border:1px solid #bbdefb;padding:6px 10px;"><code>DumpTensor</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">UB 里某个 LocalTensor 的中间结果对不对</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;"><code>DumpTensor(zLocal, 0, 128);</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">dump 文件</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">通用；可附自定义信息（如行号）</td>
</tr>
<tr>
<td style="border:1px solid #bbdefb;padding:6px 10px;">msDebug</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">算子卡死、GM/UB 访问越界——需要单步跟</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">见 msDebug 工具文档</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">调试器界面</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">复杂场景使用</td>
</tr>
<tr>
<td style="border:1px solid #bbdefb;padding:6px 10px;"><code>msprof op</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">上板时 kernel 跑了多久、用了几个核、Cube/Vector 指令占比多少</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;"><code>msprof op ./test_aclnn_add_example</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;"><code>OPPROF_*</code> 目录，含 <code>ArithmeticUtilization</code> 文件</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">Atlas A2 / A3 系列</td>
</tr>
<tr>
<td style="border:1px solid #bbdefb;padding:6px 10px;">CANN Simulator（<code>cannsim</code>）</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">没有芯片时，精度对不对、指令流水长什么样</td>
<td style="border:1px solid #bbdefb;padding:6px 10px;"><code>cannsim record ./app -s Ascend950 --gen-report</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;"><code>cannsim_*/cannsim.log</code>、<code>trace_core0.json</code></td>
<td style="border:1px solid #bbdefb;padding:6px 10px;">仅 Ascend 950PR；单卡；仅 AI Core 计算类算子</td>
</tr>
</table>
</div>

下面把几个关键点展开。

### 1.2 Host 侧：plog 与 aclGetRecentErrMsg

算子在 host 侧（tiling、形状推导、aclnn 封装）失败时，不会像 CPU 程序那样直接崩，而是返回错误码并把信息写进日志。文档给了两个入口：

- **plog**：程序执行结束后，host 日志默认在 `$HOME/ascend/log/debug/plog/plog-pid_*.log`（文档正文写的是"$HOME/ascendc/log"下，与路径块中的 `ascend` 不一致，以实际环境为准）。开发时可以打屏：

  ```bash
  export ASCEND_SLOG_PRINT_TO_STDOUT=1   # 1 开启打屏，0 关闭
  ```

- **aclGetRecentErrMsg**：aclnn 两段式接口的第一段 `GetWorkspaceSize` 返回非 `ACL_SUCCESS` 时，紧接着调用 `printf(aclGetRecentErrMsg());` 就能拿到类似 `AclNN_Parameter_Error(EZ1001): Expected a proper Tensor but got null for argument ...` 的信息。

这两个入口是"第一现场"。很多"算子跑不起来"的问题（shape 不支持、dtype 不匹配、tiling 拒绝）在这一步就能定位，根本不用到 kernel 里去找。

### 1.3 Kernel 侧：printf 与 DumpTensor

进入 kernel 之后，文档给的两种手段是一对：

```cpp
// printf：只打标量
blockLength_ = tilingData->totalLength / AscendC::GetBlockNum();
AscendC::PRINTF("Tiling blockLength is %llu\n", blockLength_);

// DumpTensor：导出一个 LocalTensor 的内容，第二个参数是自定义附加信息（比如行号）
AscendC::LocalTensor<T> zLocal = outputQueueZ.DeQue<T>();
DumpTensor(zLocal, 0, 128);
AscendC::DataCopy(outputGMZ[progress * tileLength_], zLocal, tileLength_);
```

`printf` 回答"这个核认为自己的参数是什么"，`DumpTensor` 回答"这一步算出来的数是什么"。前者用来验证 host → device 的 TilingData 契约有没有传错（第 01 篇 §3.4），后者用来验证某条向量指令的语义是否符合预期（§2.5 会用 RoPE 的手算例子演示）。

对于**算子卡死、GM/UB 访问越界**这类"打印不出来"的问题，文档指向 msDebug 单步调试。

### 1.4 CANN Simulator：无设备做功能验证的原理和限制

`docs/zh/debug/cann_sim.md` 对 CANN Simulator 的定义是"面向算子开发场景的 SoC 级芯片仿真工具"，核心价值在于**与板上运行二进制兼容——同一个 kernel 可同时在仿真器和 AI 处理器上执行**。这意味着不需要为仿真改代码，编好的可执行文件直接跑即可。它提供两件事：

- **精度仿真**：输出 **bit 级**精度结果，协助完成算子的精度验证；
- **性能仿真**：输出**指令流水图**，协助定位性能瓶颈。

命令形式是 `cannsim record [options] user_app --user_options`，`-s/--soc_version` 必选，`-g/--gen-report` 可选（启用后仿真完成自动解析并生成报告）：

```bash
cannsim record ./test_aclnn_add_example -s Ascend950 --gen-report
```

结果在 `cannsim_{timestamp}_${user_app}/` 目录，日志是 `cannsim.log`，流水文件是 `trace_core0.json`——在 Chrome 打开 `chrome://tracing` 拖进去即可，W/S 放大缩小、A/D 左右移动。

**限制（同样来自文档，决定了它能替代什么、不能替代什么）**：

| 限制 | 对本系列意味着什么 |
|---|---|
| 仅支持 Ascend 950PR，处于尝鲜版本 | A2/A3（910B/910_93）上的算子不能用它做功能验证，只能上板 |
| 仅支持单卡，代码中只能设 0 卡 | 多卡 EP / TP 场景无法仿真 |
| 仅支持 AI Core 计算类算子，**不支持 MC2 和 HCCL 类型的算子** | 第 10 篇的通信-计算融合算子不能仿真，通信 hang 只能上板查 |
| 推荐 16 核 CPU、32 GB 以上内存 | 仿真速度远慢于真机，适合功能验证而非吞吐测试 |
| 不支持 arm 环境 | 开发机需是 x86 |
| 本工具为开发工具，不建议在生产环境使用 | — |

还有一点容易混淆：RoPE 的 `tests/ut/op_kernel` 用的是 `ICPU_RUN_KF`（来自 `tikicpulib.h`）在 host 侧直接调用 kernel 函数，这与 CANN Simulator 不是一回事——前者是 UT 框架的 CPU 运行方式，后者是 SoC 级仿真并带流水图。

### 1.5 msprof op：上板看搬运 / 计算 / 同步

针对 Atlas A2/A3 系列，`docs/zh/debug/op_debug_prof.md` 给出的采集方式是进入算子可执行文件所在目录执行：

```bash
msprof op ./test_aclnn_add_example
```

结果在 `OPPROF_*` 目录，命令结束时打印：

```text
Op Name: AddExample_a1532827238e1555db7b997c7bce2928_high_performance_1
Op Type: vector
Task Duration(us): 97.861954
Block Dim: 8
Mix Block Dim:
Device Id: 0
Pid: 2776181
Current Freq: 1800
Rated Freq: 1800
```

文档明确解释了两个字段：**Task Duration 是当前算子 Kernel 耗时，Block Dim 是当前算子执行核数**。更细的流水指标在 `OPPROF_*` 下的 `ArithmeticUtilization` 文件，文档对它的描述是"包含了当前各项流水的占比"，对应 msProf 文档中"cube 及 vector 类型指令耗时和占比"章节。

此外还有一条**仿真流水图**路径，用于看算子内部的流水排布：

```bash
export LD_LIBRARY_PATH=${INSTALL_DIR}/tools/simulator/Ascendxxxyy/lib:$LD_LIBRARY_PATH
msprof op simulator --output=$PWD/pipeline_auto --kernel-name "AddExample" ./test_aclnn_add_example
```

产物 `OPPROF_*/simulator/visualize_data.bin` 用 MindStudio Insight 打开查看。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：本文能引用的 msprof 指标名只有文档写出的这几个——<code>Op Type</code>、<code>Task Duration(us)</code>、<code>Block Dim</code>，以及 <code>ArithmeticUtilization</code> 文件中"cube 及 vector 类型指令耗时和占比"。Simulator 流水图能引用的泳道名也只有 <code>VECTOR</code>、<code>SCALAR</code>、<code>Cube</code>、<code>MTE1</code>、<code>MTE2</code>、<code>MTE3</code>、<code>FIXP</code>、<code>FLOWCTRL</code>、<code>ICACHELOAD</code>。后面所有"看什么指标"的讨论都建立在这些名字之上。
</div>

## 2. 方法论一：功能正确性怎么验

### 2.1 整体流程

把 §1 的工具串成一条定位路径：

```mermaid
flowchart TD
    A["现象: 执行失败 / 精度异常 / 性能不达标"] --> B{"哪一类问题"}
    B -->|"执行失败或返回错误码"| C["aclGetRecentErrMsg 看错误信息"]
    C --> D["plog 日志: 看算子在哪一步失败"]
    D -->|"tiling 阶段失败"| E["看 OP_LOGE 与 OP_CHECK_IF 打出的原因"]
    D -->|"kernel 卡死或越界"| F["msDebug 单步调试"]
    B -->|"精度异常"| G["构造输入与 golden 并比对"]
    G --> H{"误差形态"}
    H -->|"全错"| I["tilingMode 或 tilingKey 选错: 查 PrintTilingParams"]
    H -->|"局部错"| J["DumpTensor 导出 UB 中间结果逐步比对"]
    H -->|"尾部错"| K["检查 ubLast 尾块与 pad 长度"]
    H -->|"精度漂移"| L["检查是否升 fp32 计算与 Cast 位置"]
    B -->|"性能不达标"| M["msprof op 采集 Task Duration / Block Dim / ArithmeticUtilization"]
    M --> N["cannsim 看指令流水泳道"]
    N --> O["判定瓶颈类型: 访存 / 计算 / 同步"]
    O --> P["调整 tiling 并回归"]
```

下面按"精度"这条分支讲清楚每一步怎么做。

### 2.2 golden 从哪来：先看清仓库 UT 的真实做法

写这一节之前，我完整读了 RoPE 和 FlashAttentionScore 的 `tests/ut/`，结论可能和直觉相反：

**RoPE 的 kernel UT（`posembedding/rotary_position_embedding/tests/ut/op_kernel/test_rotary_position_embedding.cpp`）不做数值比对。** 它的流程是：用 `system()` 调 Python 生成输入数据 → `ReadFile` 读进 `GmAlloc` 的内存 → `ICPU_RUN_KF` 跑 kernel → `GmFree`。整个文件里没有任何 `Compare`、`EXPECT` 之类的断言。再看数据生成脚本 `rotary_position_embedding_data/gen_data.py`：

```python
def gen_data_and_golden(a, b, c, d, dtype_q):
    data_x = np.random.uniform(-2, 2, [int(a), int(b), int(c), int(d)]).astype(dtype_q)
    data_cos = np.random.uniform(-3, 4, [1, 1, int(c), int(d)]).astype(dtype_q)
    data_sin = np.random.uniform(-4, 5, [1, 1, int(c), int(d)]).astype(dtype_q)
    data_x.tofile("./x.bin")
    data_cos.tofile("./cos.bin")
    data_sin.tofile("./sin.bin")
```

函数名叫 `gen_data_and_golden`，但只写了三个输入，**没有 golden 输出**；`gen_data_torch.py` 同样只保存 x/cos/sin/rotate 四个 `.pt`。所以这一层 UT 的实际作用是"kernel 在 CPU 侧能跑通、不越界、不卡死"的冒烟测试。

**FlashAttentionScore 的 aclnn UT（`attention/flash_attention_score/tests/ut/op_api/test_aclnn_flash_attention_score.cpp`）只测 workspace 推导。** 它用 `OP_API_UT` 框架构造 `TensorDesc`，整个用例唯一的断言是：

```cpp
uint64_t workspaceSize = 0;
aclnnStatus aclRet = ut.TestGetWorkspaceSize(&workspaceSize);
EXPECT_EQ(aclRet, ACL_SUCCESS);
```

也就是说，它验证的是"这组参数能通过 shape/dtype 检查并算出 workspace 大小"，不验证算出来的注意力对不对。

<div style="border-left:4px solid #1e88e5;background:#f5f9ff;padding:8px 12px;margin:10px 0;">
<b>要点</b>：仓库的 <code>tests/ut/</code> 覆盖的是"能跑"和"参数合法"，<b>不等于精度验证</b>。做精度对齐时，必须自己准备 golden——用 NumPy / PyTorch 按 README 的公式算参考值，再用比对脚本和 NPU 输出逐元素比。文档里唯一写明的比对结果格式来自 Ascend C 单算子直调框架在 <code>cannsim.log</code> 里的输出：<code>['case_name', 'wrong_num', 'total_num', 'result', 'task_duration']</code>，例如 <code>[' case001', 0, 65536, 'Success']</code>——<b>wrong_num 为 0 才算通过</b>。
</div>

### 2.3 精度比对：文档有什么、没有什么

- **有**：CANN Simulator 的"bit 级精度结果"；直调框架比对表的 `wrong_num / total_num / result` 三个字段。
- **没有**：仓库文档**没有给出任何误差阈值**（比如相对误差 1e-3 还是 1e-2），也没有写比对用的指标（最大绝对误差、相对误差、余弦相似度等）。

所以本篇不编造阈值。实际项目中的阈值通常取决于 dtype 与算子类型，需要在项目的测试规范里确认——这是一个明确的"待确认"项。

### 2.4 常见误差形态 → 排查方向

下面这张表是**经验推断**（不是文档原文），但每一行的"排查方向"都指向 RoPE 源码里真实存在的字段，所以可以当作操作清单：

| 误差形态 | 典型表现 | 优先怀疑 | 用什么确认 |
|---|---|---|---|
| 全错 | 输出与 golden 完全无关，或大段为 0 | tiling 选错路径：`tilingMode` 识别成别的布局、`tilingKey` 对应的分支不是预期实现 | 开 DEBUG 日志看 `PrintTilingParams` 打出的 `>>> tilingKey:` / `>>> tilingMode:`（§4.1） |
| 局部错（按行/按块） | 前 N 行对、后面错；或某些 (b, n) 对、另一些错 | 核间切分：`formerCoreNum` / `formerSLines` 与 `GetBlockIdx()` 的判定不一致；`xCoreOffset` 算错 | `PRINTF` 打印本核的 `coreRelativeIdx` 与起点偏移，与 host 侧 tiling 日志对照 |
| 尾部错 | 只有最后几行错 | 尾块 `ubLast` 行的长度：`ubLastDataLength`（真实长度）与 `ubLastPadDataLength`（pad 后长度）混用 | `DumpTensor` 导出最后一个 UB 块，看 pad 区是否被当成数据算 |
| 符号 / 配对错 | RoPE 结果像"只旋转了一半"或符号反了 | `isAligned` 分支走错，`halfDPadLength` 定位错；或 `mode` 属性与 cos/sin 布局不匹配 | 用 §2.5 的 D=2 手算例子构造输入，`DumpTensor` 看 `SinCompute` 后的 sin |
| 精度漂移 | 数值接近但末几位不同，fp16 更明显 | 没有升 fp32 计算，或 `Cast` 的位置/舍入模式不对 | 对比 fp32 路径（`RotateHalf<float>`）与 fp16 路径（`RotateHalfBf16<half, float>`）的输出差 |

### 2.5 DumpTensor 怎么用：拿第 01 篇的手算例子当 golden

最有效的 golden 是**自己手算得出的小例子**。第 01 篇 §2.2 算过：D=2，cos=0.8，sin=0.6，x=[1, 2]，half 模式下 y = [−0.4, 2.2]。中间步骤是：

| 步骤 | 代码位置（`op_kernel/rotate_half_base.h`） | 左半 | 右半 |
|---|---|---|---|
| ① `SinCompute`：sin_l ← −sin_l | `Muls(sin[...], sin[...], -1.0, ...)` | sin_l = −0.6 | sin_r = 0.6 |
| ② `XNewCopy`：y ← swap(x) | 两次 `DataCopy` | y_l = x_r = 2 | y_r = x_l = 1 |
| ③ `ComputeInner`：`Mul(y,y,sin)`、`Mul(x,x,cos)`、`Add(y,y,x)` | 三条向量指令 | y_l = 2×(−0.6) + 1×0.8 = **−0.4** | y_r = 1×0.6 + 2×0.8 = **2.2** |

做法：把这三个值手工写进 `x.bin / cos.bin / sin.bin`（而不是用随机数），然后在 `SinCompute` 之后插一行 `DumpTensor(sinLocal, __LINE__, 8);`，在 `ComputeInner` 之后插一行 `DumpTensor(yLocal, __LINE__, 8);`。dump 出来的 sin 应该是 [−0.6, 0.6]，y 应该是 [−0.4, 2.2]。哪一行对不上，问题就在它前面那一步。`__LINE__` 作为第二个参数，正好用上文档说的"支持打印自定义附加信息，比如当前行号"。

这个小例子验证的是**语义**；语义对了，再换成 §3 的大 shape 验证**切分**。

## 3. 方法论二：性能分析怎么看

从这一节开始，全文用同一个 shape 做"虚拟实验"。再次强调：**以下耗时分布是推演，不是实测**。

### 3.1 实验设定：shape 与 tiling 推演

沿用第 01 篇和系列总览里的 RoPE 例子，取 fp16、cos/sin 在 B、N 维广播：

<div style="display:flex;gap:4px;align-items:center;flex-wrap:wrap;margin:8px 0;">
  <span style="background:#e3f2fd;padding:4px 8px;border-radius:4px;">B=1</span>
  <span style="background:#e8f5e9;padding:4px 8px;border-radius:4px;">N=32</span>
  <span style="background:#fff3e0;padding:4px 8px;border-radius:4px;">S=1024 → 切给 C 个核</span>
  <span style="background:#fce4ec;padding:4px 8px;border-radius:4px;">D=128 → 对齐，dPadLength=128</span>
  <span style="background:#f3e5f5;padding:4px 8px;border-radius:4px;">dtype=fp16 → tilingKey 1012</span>
  <span style="background:#e0f2f1;padding:4px 8px;border-radius:4px;">cos/sin = [1, 1, 1024, 128] → BNSD 广播</span>
</div>

按 `posembedding/rotary_position_embedding/op_host/rope_rotate_half_tiling.cpp` 的算法逐项算：

| tiling 项 | 算法（源码） | 本例取值 |
|---|---|---|
| `tilingMode` | cos 的 B、N 维为 1 而 x 的为 1、32 → `TILING_MODE_BNSD`（第 326–330 行） | 1 |
| `tilingDtype` | fp16 → `TILING_DTYPE_FP16` | 2 |
| `tilingKey` | `1000 + tilingMode × 10 + tilingDtype`（第 111–114 行） | **1012** |
| `isAligned` / `dPadLength` | D/2 = 64 个 fp16 = 128 B，是 32 B 的整数倍 | 1 / 128 |
| `totalSLines` | BNSD 下 = S（第 330 行） | 1024 |
| `bnSize` | `broadcastFirstDim × broadcastSecondDim` = B × N | 32 |
| `CheckBnsdBlockSkip` | 对齐时判 `B×N > 8×S`：32 > 8192？否 → 不拦截（第 37、468 行） | 通过 |
| `coreNum` | `GetCoreNumAiv()`（第 483 行） | 记作 **C**；下表按 C=32 演算（系列总览的示例值，实际以 §4.1 日志为准） |
| 核切分 | 1024 > C → `formerCoreNum = 1024 % C`，`formerSLines = ceil(1024/C)`，`tailSLines = floor(1024/C)`（第 193–203 行） | C=32：former 0 核 / tail 32 核，每核 **32 行** |
| `ubNum` | fp16：`DOUBLE_BUFFER × UB_NUM_BF16 = 2 × 12`（第 275 行） | 24 份 |
| `splitUbSize` | `(ubSize − 2 KB) / ubNum`，ubSize 按 910B 的 192 KB 计（第 276 行） | (196608 − 2048) / 24 = **8106 B** |
| `storeSLines` | `splitUbSize / (2 B × 128)`（第 277 行） | 8106 / 256 = **31 行** |
| `ubLoop` / `ubLast` | `32 / 31`、`32 % 31`（第 228–232 行） | **1 个整块 + 1 个 1 行的尾块** |

把 C=32 这一列摊开，每个核的工作是：

| 每核（32 行 S） | 数值 |
|---|---|
| x 数据量 `tailXDataLength` | 32 × (32 × 128) = 131,072 elem = 262,144 B |
| cos/sin 数据量 `tailRDataLength` | 32 × 128 = 4,096 elem = 8,192 B（各一份） |
| UB 整块（31 行） | 搬入 cos 7,936 B + sin 7,936 B，然后对 32 个 (b,n) 各搬入 x 7,936 B、搬出 y 7,936 B |
| UB 尾块（1 行） | cos 256 B + sin 256 B，32 组 x/y 各 256 B |

### 3.2 理论搬运量与计算量（推演）

**搬运量**。`SingleStepProcess` 的结构是"cos/sin 搬一次 → 对每个 (b,n) 搬 x、算、搬出 y"（第 01 篇 §4.3），所以 cos/sin 每个 S 行只从 GM 读一次，被 B×N=32 复用：

| 方向 | 组成 | 字节数 |
|---|---|---|
| GM → UB | cos 262,144 + sin 262,144 + x 8,388,608 | **8,912,896 B ≈ 8.5 MiB** |
| UB → GM | y 8,388,608 | **8,388,608 B = 8 MiB** |
| 合计 | | **17,301,504 B ≈ 16.5 MiB** |

这正好等于"每个输入字节读一次、每个输出字节写一次"的最小必要流量。它是一个很好的基线：**如果实测搬运量明显大于 16.5 MiB，说明有数据被重复搬了。** 最典型的错误是 cos/sin 没有在 UB 里跨 (b,n) 复用而是每组重读——那样 cos/sin 流量会乘 32，总流量变成 8.5 + 31 × 0.5 + 8 ≈ 32 MiB，接近两倍。

**计算量**。fp16 走的是 `RotateHalfBf16<half, float>`（升 fp32 计算）。对 x 的每个元素：`Cast` 入 fp32、`Mul(x, cos)`、`Mul(xNew, sin)`、`Add`、`Cast` 回 fp16，共 5 个向量元素操作；另有一次 UB 内的 `XNewCopy`（swap）。cos/sin 的预处理（两次 `Cast` 加一次对前半的 `Muls`）每个 S 行只做一次：

| 项 | 算式 | 元素操作数 |
|---|---|---|
| x 主路径 | 4,194,304 × 5 | ≈ 21.0 M |
| cos/sin 预处理 | 131,072 × 2 + 65,536 | ≈ 0.33 M（占 1.5%） |
| UB 内 swap 拷贝 | 4,194,304 × 1 | ≈ 4.2 M |
| **算术强度** | 21.3 M 元素操作 / 17.3 MB | **≈ 1.2 元素操作 / 字节** |

每搬 4 字节的 x（2 B 读 + 2 B 写）只对应 5 个向量元素操作——这是一个**典型的访存密集型 kernel**。第 01 篇把"负号挪到 sin 上"称为把代价从循环内移到循环外，从算术强度看，它省下的那次 `Muls` 占比不到 2%，真正的瓶颈从来不在向量指令数上。

### 3.3 msprof / Simulator 里应该看到什么（推演）

有了基线，就可以对 msprof 的输出形成预期：

| msprof 字段（文档列出） | 预期值 / 预期形态（推演） | 偏离时先查什么 |
|---|---|---|
| `Op Type` | `vector`（kernel 声明为 `KERNEL_TYPE_MIX_AIV_1_0`，纯向量核） | 若不是 vector，说明走了 rotate_matrix（Cube）路径，检查 `rotate` 可选输入是否误传 |
| `Block Dim` | = C（tiling 日志里的 `>>> coreNum:`） | 小于预期 → `totalS <= coreNum` 分支被触发（S 太小）或平台核数读错 |
| `Task Duration(us)` | 与每核约 540 KB 的搬运量（278,528 B 入 + 262,144 B 出）成比例 | 明显偏大 → 见 §3.4 |
| `ArithmeticUtilization` | vector 指令占比低，Cube 为 0 | vector 占比很高 → 多余的 `Cast`/`Muls`，或算术强度判断有误 |

Simulator 的流水图（`trace_core*.json`）按文档表 2 的泳道语义，预期形态是：

| 泳道 | 文档定义 | 预期形态（推演） |
|---|---|---|
| `MTE2` | `{DDR/GM, L2} → {L1, L0A/B, UBUF}` | 最长的泳道之一（8.5 MiB 入流量），且与 `MTE3` 大部分重叠（双缓冲） |
| `MTE3` | `UBUF → {DDR/GM, L2, L1}` | 第二长（8 MiB 出流量） |
| `VECTOR` | 向量运算单元 | 短，夹在 MTE 之间，有等待间隙 |
| `Cube` | 矩阵乘运算单元 | 空闲 |
| `ICACHELOAD` | 查看未命中的 ICache | 少量 |
| `FLOWCTRL` | 控制流指令 | 均匀、稀疏；密集则说明 `bnLoop` 内条件分支过多 |

注意一个前提：`cannsim` 只支持 Ascend 950PR，而 950 上 RoPE 走的是独立的 `arch35` / regbase tiling 类，数值与上表不同；但**泳道的语义和"哪条泳道长意味着什么"的判断方法是通用的**。A2/A3 上只能用 `msprof op` 的汇总指标 + `msprof op simulator` 的流水图。

### 3.4 从指标到瓶颈类型：一棵决策树

```mermaid
flowchart TD
    S["msprof op 汇总 或 Simulator 流水图"] --> T{"哪条泳道 / 哪类指令占主导"}
    T -->|"MTE2 / MTE3 搬运泳道占主导"| M["访存瓶颈"]
    T -->|"VECTOR / Cube 计算泳道占主导"| V["计算瓶颈"]
    T -->|"各泳道都短 但大量空隙"| G["同步或控制流瓶颈"]
    M --> M1["核对 Block Dim 是否等于预期核数"]
    M1 -->|"核数偏少"| M2["coreNum 被总行数限制 或 平台核数读取异常"]
    M1 -->|"核数正常"| M3["核对搬运量是否接近理论值"]
    M3 -->|"搬运量约为理论值 2 倍"| M4["cos/sin 未在 UB 复用 逐 bn 重读"]
    M3 -->|"搬运量正常"| M5["加大 UB 分块 减少循环与尾块开销"]
    V --> V1["看 ArithmeticUtilization 中 cube 与 vector 占比"]
    V1 -->|"vector 高"| V2["减少 Cast / Muls 等多余向量指令"]
    V1 -->|"cube 高"| V3["调整 baseM baseN baseK"]
    G --> G1["看 ICACHELOAD 未命中 与 FLOWCTRL 密度"]
    G1 -->|"ICACHE 未命中多"| G2["kernel 分支过多 拆分实现"]
    G1 -->|"FLOWCTRL 密集"| G3["减少循环内条件分支与核间同步"]
```

把它整理成对照表：

<div style="overflow-x:auto;margin:8px 0;">
<table style="border-collapse:collapse;width:100%;font-size:14px;">
<tr style="background:#e8f5e9;">
<th style="border:1px solid #a5d6a7;padding:6px 10px;text-align:left;">观察到的现象</th>
<th style="border:1px solid #a5d6a7;padding:6px 10px;text-align:left;">瓶颈类型</th>
<th style="border:1px solid #a5d6a7;padding:6px 10px;text-align:left;">下一步看什么</th>
<th style="border:1px solid #a5d6a7;padding:6px 10px;text-align:left;">对应的 tiling 旋钮</th>
</tr>
<tr>
<td style="border:1px solid #c8e6c9;padding:6px 10px;"><code>Block Dim</code> 小于预期</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">并行度不足</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">tiling 日志的 <code>coreNum</code>、<code>totalSLines</code>；是否触发了 <code>totalS &lt;= coreNum</code> 分支</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">切分维度（把 B×N 也切到核）</td>
</tr>
<tr>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">MTE2 泳道长，且搬运量 ≈ 理论值 2 倍</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">访存瓶颈（冗余搬运）</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">哪些输入被反复搬入；是否每个 (b,n) 都重读 cos/sin</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">复用策略（循环外预处理）</td>
</tr>
<tr>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">MTE2 / MTE3 长但搬运量正常</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">访存瓶颈（固有）</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">循环次数与尾块占比；双缓冲是否真正重叠</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;"><code>storeSLines</code>（UB 分块）、缓冲份数</td>
</tr>
<tr>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">VECTOR 泳道长，vector 占比高</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">计算瓶颈（向量）</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;"><code>Cast</code> 次数、repeat 循环是否按 255 行切得合理</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">减少指令数（数学等价变换）</td>
</tr>
<tr>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">Cube 占比高</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">计算瓶颈（矩阵乘）</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">MatMul 的 M/N/K 与分块；L1 / L0 占用</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;"><code>baseM</code> / <code>baseN</code> / <code>baseK</code></td>
</tr>
<tr>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">各泳道都短、空隙多，<code>ICACHELOAD</code> 未命中多</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">指令 / 控制流瓶颈</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">kernel 体积；<code>FLOWCTRL</code> 密度</td>
<td style="border:1px solid #c8e6c9;padding:6px 10px;">拆分 tiling key 实现，减少分支</td>
</tr>
</table>
</div>

### 3.5 实测偏差大，说明什么

把 §3.2 的基线当尺子，"偏差"可以分成三种：

1. **`Task Duration` 比预期高很多，但 `Block Dim` 正常、搬运量正常。** 推演中的每核有 1 个 1 行的尾块——这次迭代搬 256 B 却要付一次队列同步和 `FreeTensor` 的代价，效率是整块的 1/31。尾块占比越高，这类"固定开销"越明显。对策在 §4.3。
2. **搬运量比 16.5 MiB 大。** 一定有数据被重复搬。RoPE 里最可能的是 cos/sin；更复杂的算子里还可能是 workspace 的中间结果来回倒。
3. **`Block Dim` 比 tiling 日志的 `coreNum` 小，或 `Task Duration` 随 shape 几乎不随核数变化。** 说明多核没有真正并行起来——要么切分维度选错（所有核挤在同一段数据上），要么核间有隐式同步。

## 4. 方法论三：tiling 怎么调

### 4.1 先拿到 tiling 的"真值"：PrintTilingParams 与 OP_LOGD

调 tiling 的第一步不是改代码，而是**把 host 实际算出来的 tiling 打出来**。ops-transformer 的做法是在 tiling 类里写一个 `PrintTilingParams()`，用 `OP_LOGD` 逐字段打印。RoPE half 模式的版本（`rope_rotate_half_tiling.cpp` 第 144–185 行）按"公共字段 → former 核 → tail 核"三组组织：

```cpp
inline void RotateHalfTiling::PrintTilingParams()
{
    auto nodeName = context->GetNodeName();
    OP_LOGD(nodeName, ">>>>>>>>>>>>>>> Start to print RotateHalf tiling data <<<<<<<<<<<<<<<<");
    OP_LOGD(nodeName, ">>> tilingKey:           %ld", tilingKey);
    OP_LOGD(nodeName, ">>> coreNum:             %ld", coreNum);
    OP_LOGD(nodeName, ">>> tilingMode:          %ld", tilingData_.get_tilingMode());
    OP_LOGD(nodeName, ">>> tilingDtype:         %ld", tilingDtype);
    // ... gmLength / broadcastFirstDim / broadcastSecondDim / dLength / halfDPadLength / isAligned ...
    OP_LOGD(nodeName, ">>> totalSLines:         %ld", tilingData_.get_totalSLines());
    OP_LOGD(nodeName, ">>> storeSLines:         %ld", tilingData_.get_storeSLines());
    OP_LOGD(nodeName, ">>> storePadDataLength:  %ld", tilingData_.get_storePadDataLength());
    OP_LOGD(nodeName, ">>>>>>>>>>>>>>>       former core tiling data      <<<<<<<<<<<<<<<<");
    OP_LOGD(nodeName, ">>> formerCoreNum:             %ld", tilingData_.get_formerCoreNum());
    OP_LOGD(nodeName, ">>> formerSLines:              %ld", tilingData_.get_formerSLines());
    OP_LOGD(nodeName, ">>> formerUbLoop:              %ld", tilingData_.get_formerUbLoop());
    OP_LOGD(nodeName, ">>> formerUbLast:              %ld", tilingData_.get_formerUbLast());
    // ... tail 核同样一组 ...
}
```

它在 `DoRotateHalfTiling()` 的末尾、`SetTilingKey` 之前被调用（第 561 行），所以每次 tiling 都会打印。interleave 模式（`rope_interleaved_tiling.cpp` 第 74–93 行）用的是另一种风格——不封装函数，直接在 `DoOpTiling` 里逐行 `OP_LOGD`，最后再打一行 `[tilingKey]: %ld`。两种风格都可以，关键是**字段名和 `TilingData` 的字段一一对应**，便于和 device 侧 `GET_TILING_DATA` 解出来的值对照。

对走 Cube 的路径，日志里还会出现 MatMul 的分块参数（`rope_rotate_matrix_tiling.cpp` 第 421–426 行）：

```cpp
mm_.SetFixSplit(baseM, baseN, baseK);
if (mm_.GetTiling(tilingData_.matmulTiling) == -1) {
    OP_LOGE(context->GetNodeName(), "RotaryPositionEmbedding Get Tiling Failed!");
    return ge::GRAPH_FAILED;
}
OP_LOGD(context->GetNodeName(), "ROPE_tiling: baseM is %d, baseK is %d, baseN is %d.", baseM, baseK, baseN);
```

这一行就是 §3.4 里"调整 baseM / baseN / baseK"的入手点：先看日志里当前是多大，再结合 `ArithmeticUtilization` 中 Cube 的占比决定往哪个方向调。

<div style="border-left:4px solid #f57c00;background:#fff8e1;padding:8px 12px;margin:10px 0;">
<b>注意</b>：<code>OP_LOGD</code> 是 DEBUG 级别日志。仓库文档只给出了打屏开关 <code>ASCEND_SLOG_PRINT_TO_STDOUT</code> 和 plog 路径，<b>没有说明 DEBUG 级别默认是否落盘、以及如何调整日志级别</b>。如果在 plog 里找不到 <code>&gt;&gt;&gt; coreNum:</code>，应先确认日志级别配置（具体环境变量待查阅《环境变量参考》）。
</div>

### 4.2 三个旋钮

| 旋钮 | 在 RoPE 中的字段 | 影响 | 调整依据（来自 §3.4 的哪一行） |
|---|---|---|---|
| **核数 / 切分维度** | `coreNum`、`totalSLines`、`broadcastFirstDim/SecondDim` | 并行度；每核分到多少行 | `Block Dim` 小于预期 |
| **UB 分块** | `ubNum`（份数）、`storeSLines`、`ubLoop` / `ubLast` | 每次搬多少、循环几次、尾块多大 | MTE 泳道长但搬运量正常；尾块占比高 |
| **Cube 分块**（仅 MatMul 类路径） | `baseM` / `baseN` / `baseK` | Cube 利用率、L1 / L0 占用 | Cube 占比高 |

### 4.3 用示例算一遍"如果调 storeSLines"

§3.1 算出每核 32 行、`storeSLines` = 31，于是 `ubLoop = 1`、`ubLast = 1`。如果想消除那个 1 行的尾块，有两条路：

**路 A：让 `storeSLines` 恰好整除每核行数（32）。** `storeSLines = floor(splitUbSize / 256)`，要得到 32 需要 `splitUbSize ≥ 32 × 256 = 8192 B`，即 `ubNum ≤ floor(194560 / 8192) = 23`。当前是 24 份（2 × 12），意味着要把 fp16 路径的 UB 份数从 12 降到 11.5 以下——实际上 12 份里有 4 份是 fp32 中间结果（第 01 篇 §4.6），要减份数就得复用其中某个 fp32 buffer，**这是用精度路径的复杂度换尾块的消失**。

**路 B：让 `storeSLines` 更小，使尾块相对变大。** 若 `storeSLines` = 16，则 `ubLoop = 2`、`ubLast = 0`，每核恰好两个整块，双缓冲能完全展开。但注意 16 不会从当前公式里自动得到（公式算出的是 31），需要在 `GetStoreLines` 里显式对齐到能整除每核行数的值。代价是每次搬运变小、循环次数变多，固定开销上升。

这两条路说明一个通用事实：**`storeSLines` 不是孤立参数，它由 UB 份数和每份大小反推出来，牵一发动全身**。所以 §4.1 强调先把当前值打出来——不知道现在是 31，就谈不上"调到 32 还是 16"。

至于核数，本例 C=32 时每核恰好 32 行、没有 former/tail 之分。如果实际 `GetCoreNumAiv()` 返回的 C 不能整除 1024，就会出现 `formerCoreNum = 1024 % C` 个多一行 的核和其余少一行 的核——这是 §2.4 "局部错"里核间切分问题的来源，也是性能上"有的核先闲下来"的原因。此时可考虑把 B×N 也纳入切分维度，让总任务数远大于 C，使 former/tail 的差异被摊薄。

### 4.4 迭代循环

```mermaid
flowchart LR
    A["PrintTilingParams 打印当前 tiling"] --> B["按 shape 算理论搬运量与计算量"]
    B --> C["msprof op 采集 Task Duration 与 Block Dim"]
    C --> D{"实测与理论的偏差"}
    D -->|"核数不符"| E["调 coreNum 或切分维度"]
    D -->|"搬运量偏大"| F["调 UB 分块 或 复用策略"]
    D -->|"计算占比高"| G["调 baseM baseN baseK 或减少 Cast"]
    D -->|"符合预期"| H["记录为性能基线"]
    E --> I["回归: UT 三层 + aclnn 调用 + 精度比对"]
    F --> I
    G --> I
    I --> J["再次 msprof 对比 Task Duration"]
    J --> A
```

注意循环里有一条"符合预期 → 记录基线"的出口。调优最忌讳没有基线：每次改动都要有改动前的 `Task Duration`、`Block Dim` 和精度比对结果作参照，否则无法判断改动是否有效、是否引入了精度回退。

## 5. 回归验证：改完之后必须回跑什么

tiling 改动同时影响 host 和 device 两侧的契约，所以回归至少覆盖四层：

| 层 | 做什么 | 依据 |
|---|---|---|
| **op_host UT** | 跑 `tests/ut/op_host/` 的 tiling / infershape 用例，确认 tiling key、block dim、各字段的断言仍成立 | `docs/zh/develop/aicore_develop_guide.md`"算子验证"一节：可通过 UT 验证（如 Tiling）快速验证 |
| **op_kernel UT** | 跑 `tests/ut/op_kernel/` 用例，确认 kernel 在 CPU 侧仍能跑通（冒烟） | §2.2：这一层不做数值比对，所以不能止步于此 |
| **aclnn 调用验证** | 重新 `bash build.sh --pkg --soc=... --ops=...` 打包、安装 `.run`，设置 `LD_LIBRARY_PATH=${ASCEND_HOME_PATH}/opp/vendors/${vendor_name}_transformer/op_api/lib`，跑 `examples/` 里的端到端示例 | 同上文档"编译部署"与"算子验证"两节 |
| **精度比对** | 用 §2 的 golden 重新比对，确认 `wrong_num` 仍为 0；重点看 §2.4 里与本轮改动相关的误差形态（改了切分就看"局部错"，改了 UB 分块就看"尾部错"） | §2.3 |
| **性能对比** | 再跑一次 `msprof op`，与 §4.4 记录的基线对比 `Task Duration` 与 `Block Dim` | §1.5 |

对本篇的 shape（B=1, N=32, S=1024, D=128, fp16），回归时至少还应加两组邻近 shape：一组让 S 不被 C 整除（触发 former/tail 分支），一组让 D 不对齐（触发 `isAligned=0` 的 `DataCopyPad` 路径）。这两条分支是 RoPE 里最容易在改 tiling 时被忽略的。

## 6. 全系列典型问题速查

把前 10 篇和本篇放在一起，每个算子类别最可能遇到的问题与排查方向如下。**"典型问题"一列是基于各篇算子结构的推断，"排查方向"一列指向本文介绍的工具与方法。**

| 篇 | 算子 | 典型问题 | 排查方向 |
|---|---|---|---|
| 01 | RoPE | 布局识别错（`tilingMode` 误判）、D 不对齐走错分支 | `PrintTilingParams` 看 `tilingMode` / `isAligned`；§2.5 的 D=2 手算例子 + `DumpTensor` |
| 02 | FFN | MatMul 分块不合理，L1 / L0 占用超限 | tiling 日志里的 `baseM/baseN/baseK`；`msprof op` 看 `ArithmeticUtilization` 的 cube 占比 |
| 03 | FlashAttention | online softmax 精度（`max`/`sum` 溢出、`exp` 近似）、GQA 广播错、mask 位置错 | 用单 block、小 S 构造 golden；`DumpTensor` 导出单个 KV block 的 `m/l` 与 `exp` 结果逐块比对 |
| 04 | MoE 门控与路由 | TopK 索引越界、renorm 顺序错、排序不稳定 | 小 tokens 数复现；`DumpTensor` 导出专家索引与行偏移；`PRINTF` 打印每核处理的 token 区间 |
| 05 | GroupedMatMul | 各组 M 不等导致负载不均、尾块浪费 | `msprof op` 看各核 `Task Duration` 分布；tiling 日志看每组切块数与尾块 |
| 06 | 推理注意力 / KV Cache | 分页 block 表错位、decode 场景访存瓶颈 | `DumpTensor` 导出 block 表；`msprof op` 看 `Block Dim` 与搬运量是否随 S_kv 线性增长 |
| 07 | MLA / 稀疏注意力 | top-k 索引越界、压缩 KV 的 stride 算错 | 小 `kv_lora_rank` 构造 golden；`DumpTensor` 导出索引与压缩 KV 的首元素 |
| 08 | MoE 重排与合并 | permute / unpermute 对不上、散射聚集冲突 | 与 04 相同：小规模复现 + `DumpTensor` 导出重排前后的 token 序号 |
| 09 | MoE 量化与 SwiGLU | scale 的 shape 不对、dequant 位置错、INT8 溢出饱和 | 精度比对看误差形态（§2.4"精度漂移"与"局部错"）；对比 fp16 与 INT8 路径输出差 |
| 10 | 通信-计算融合 | 通信 hang（rank 间 shape / dtype 不一致）、通信与计算未重叠 | **Simulator 不支持 MC2/HCCL，只能上板**；plog 看 HCCL 报错；`msprof op` 看通信与计算的时间重叠 |
| 11 | 本文 | — | — |

<div style="border-left:4px solid #43a047;background:#f1f8e9;padding:8px 12px;margin:10px 0;">
<b>关键结论</b>：本系列 11 篇里反复出现的调试动作其实只有四个——<b>看 host 日志</b>（plog / <code>aclGetRecentErrMsg</code> / <code>PrintTilingParams</code>）、<b>dump 中间结果</b>（<code>DumpTensor</code> 配手算 golden）、<b>采集性能指标</b>（<code>msprof op</code> / <code>cannsim</code>）、<b>回归</b>（UT 三层 + aclnn + 精度比对）。把它们固化成习惯，比记住任何一个算子的细节更重要。
</div>

## 7. 面试与工作中怎么讲"调试调优"

**Q1：没有昇腾设备，你能对算子做哪些验证？**

要点：区分三种"无设备"手段——`tests/ut/op_host` 的 tiling / infershape 用例完全在 host 侧跑；`tests/ut/op_kernel` 用 `ICPU_RUN_KF` 在 CPU 侧执行 kernel 做冒烟；CANN Simulator 做 SoC 级仿真，给出 bit 级精度结果和指令流水图，但仅支持 950PR、单卡、AI Core 计算类算子，不支持 MC2/HCCL。精度验证要自己准备 golden，仓库 UT 不做数值比对。

**Q2：算子精度不对，你的定位步骤是什么？**

要点：先看误差形态（全错 / 局部错 / 尾部错 / 漂移），再选工具——全错先查 `PrintTilingParams` 的 `tilingKey` / `tilingMode`；局部错查核间切分（`formerCoreNum`、`xCoreOffset`）并用 `PRINTF` 打印本核偏移；尾部错 `DumpTensor` 最后一个 UB 块看 pad 区；漂移查 fp32 升精度与 `Cast` 位置。强调用一个手算的小例子（D=2）做 golden 逐个指令验证语义。

**Q3：拿到一份 msprof 结果，你先看什么？**

要点：先看 `Op Type` 和 `Block Dim` 确认走对了路径、用满了核；再看 `Task Duration` 与按 shape 算出的理论搬运量是否成比例；然后看 `ArithmeticUtilization` 里 cube / vector 的占比。有流水图时看 MTE2 / MTE3 / VECTOR 哪条泳道长、空隙多不多，据此分为访存、计算、同步三类瓶颈，再对应到核数、UB 分块、baseM/baseN/baseK 三个旋钮。

**Q4：改了 tiling 之后怎么确认没有引入新问题？**

要点：四层回归——op_host UT（tiling 字段断言）、op_kernel UT（冒烟）、aclnn 端到端示例（重新打包安装后跑 `examples/`）、golden 精度比对（`wrong_num` 为 0）；再加一轮 `msprof op` 与改动前基线对比。并补跑能触发 former/tail 分支和 `isAligned=0` 分支的邻近 shape。

## 8. 参考资料

- 仓库调试调优文档：[算子调试调优](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/debug/op_debug_prof.md) · [CANN Simulator](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/debug/cann_sim.md)
- 开发与验证流程：[AI Core 算子开发指南](https://gitcode.com/cann/ops-transformer/blob/9.0.0/docs/zh/develop/aicore_develop_guide.md)（"编译部署"、"算子验证"两节）
- 本文引用的源码：[rope_rotate_half_tiling.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/posembedding/rotary_position_embedding/op_host/rope_rotate_half_tiling.cpp) · [rope_rotate_matrix_tiling.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/posembedding/rotary_position_embedding/op_host/rope_rotate_matrix_tiling.cpp) · [rope_interleaved_tiling.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/posembedding/rotary_position_embedding/op_host/rope_interleaved_tiling.cpp) · [test_rotary_position_embedding.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/posembedding/rotary_position_embedding/tests/ut/op_kernel/test_rotary_position_embedding.cpp) · [gen_data.py](https://gitcode.com/cann/ops-transformer/blob/9.0.0/posembedding/rotary_position_embedding/tests/ut/op_kernel/rotary_position_embedding_data/gen_data.py) · [test_aclnn_flash_attention_score.cpp](https://gitcode.com/cann/ops-transformer/blob/9.0.0/attention/flash_attention_score/tests/ut/op_api/test_aclnn_flash_attention_score.cpp)
- 外部工具文档（仓库文档中的链接）：[msProf](https://www.hiascend.com/document/redirect/CannCommunityToolMsprof) · [msDebug](https://www.hiascend.com/document/redirect/CannCommunityToolMsdebug) · [MindStudio Insight](https://www.hiascend.com/document/redirect/MindStudioInsight) · [Ascend C API（printf / DumpTensor）](https://www.hiascend.com/document/redirect/CannCommunityAscendCApi)
- 本系列前篇：[00 总览](https://gitcode.com/cann/ops-transformer) · [01 RoPE](https://gitcode.com/cann/ops-transformer/blob/9.0.0/posembedding/rotary_position_embedding/README.md)（本篇虚拟实验所用 tiling 算法的出处）

<!-- 事实核对记录
以下断言均已在仓库 /home/z00802863/ops-transformer（分支 9.0.0）中用 grep / read 回查：
1. 环境变量 ASCEND_SLOG_PRINT_TO_STDOUT 与 plog 路径 $HOME/ascend/log/debug/plog/plog-pid_*.log —— docs/zh/debug/op_debug_prof.md:12-22
2. msprof op 命令、输出字段 "Task Duration(us)" / "Block Dim"、结果目录 OPPROF_* 与 ArithmeticUtilization 文件 —— docs/zh/debug/op_debug_prof.md:86-105
3. cannsim record / cannsim report 命令、-s Ascend950、--gen-report、trace_core0.json、比对表 ['case_name','wrong_num','total_num','result','task_duration'] —— docs/zh/debug/cann_sim.md:51, 90-102, 145-155, 129-132
4. Simulator 约束：仅 Ascend950PR、单卡、不支持 MC2 和 HCCL 类型算子、bit 级精度结果、与板上运行二进制兼容 —— docs/zh/debug/cann_sim.md:3, 7-9, 22-24
5. RotateHalfTiling::PrintTilingParams 用 OP_LOGD 打印 tilingKey / coreNum / storeSLines / formerUbLoop 等字段，并在 DoRotateHalfTiling 中调用 —— posembedding/rotary_position_embedding/op_host/rope_rotate_half_tiling.cpp:144-185, 561
6. rotate_matrix tiling 的 OP_LOGD "ROPE_tiling: baseM is %d, baseK is %d, baseN is %d." 与 mm_.SetFixSplit(baseM, baseN, baseK) —— posembedding/rotary_position_embedding/op_host/rope_rotate_matrix_tiling.cpp:421-426
7. tiling 常量 UB_NUM=4、UB_NUM_BF16=3*4、DOUBLE_BUFFER=2、UB_RESERVE_SIZE=2*1024、BNSD_ALIGNED_BLOCK_S_SCALE=8、GetTilingKey=1000+mode*10+dtype —— rope_rotate_half_tiling.cpp:37-48, 111-114
8. BNSD 下 totalSLines=xThirdDim、broadcastFirstDim=xFirstDim、broadcastSecondDim=xSecondDim；GetCoreNumAiv() 取核数；GetStoreLines 公式 —— rope_rotate_half_tiling.cpp:326-330, 483, 272-281
9. RoPE kernel UT 无数值比对：gen_data.py 只写 x.bin/cos.bin/sin.bin；测试文件仅 ICPU_RUN_KF 后 GmFree —— posembedding/rotary_position_embedding/tests/ut/op_kernel/rotary_position_embedding_data/gen_data.py:15-21；test_rotary_position_embedding.cpp:76-86
10. FlashAttentionScore aclnn UT 仅断言 EXPECT_EQ(aclRet, ACL_SUCCESS) —— attention/flash_attention_score/tests/ut/op_api/test_aclnn_flash_attention_score.cpp:97-99
11. 开发指南"算子验证"：UT 验证（如 Tiling）、aclnn 调用验证、LD_LIBRARY_PATH 设置 —— docs/zh/develop/aicore_develop_guide.md:444-458
待确认项：(a) 仓库文档未给出任何精度比对阈值；(b) OP_LOGD（DEBUG 级别）是否默认落盘及如何调整日志级别，文档未说明；(c) op_debug_prof.md 正文中 "$HOME/ascendc/log" 与路径块 "$HOME/ascend/log" 不一致；(d) 910B 的 GetCoreNumAiv() 具体数值未在仓库文档中找到，文中以 C 表示并以 C=32 作示例。
-->

