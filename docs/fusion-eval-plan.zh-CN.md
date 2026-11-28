# MimIR 融合评测矩阵：计划

本文是一份计划，描述如何为 MimIR 的算子融合建立一套全面、可复现、兼容 GPU 的评测矩阵。
它回答“评什么、和谁比、怎么测、怎么归因、分几步做”，不包含任何结果。

## 1. 要回答的问题

矩阵的价值在于它能回答的问题，而不在于 case 的数量。

| 编号 | 问题 | 回答它的产物 |
| :--- | :--- | :--- |
| Q1 覆盖 | 哪些融合模式能做、哪些不能，不能的原因是机制缺失、策略拒绝还是合法性检查拦下 | 覆盖表与拒绝原因分类 |
| Q2 决策质量 | 每个融合决策（融合与否、放 band 内还是 root、重算还是 drain）离最优多远 | 相对最优计划的 regret 分布 |
| Q3 代价模型 | `stage_cheap` 与 `fuse_shared` 依据的 `work` 和盒子体积，是否预测实测的流量与指令数 | 预测与实测的校准图 |
| Q4 可移植 | 同一套 SchedTree 与 `Tile` 协议换到 GPU（共享内存和寄存器作为存储层级）后，结论是否仍成立 | CPU 与 GPU 列并排的热力图 |
| Q5 相对位置 | 与 oneDNN、IREE（MLIR tile-and-fuse）、TVM、Triton、cuBLASLt 等相比处在什么位置 | 按模式与规模区间的加速比热力图 |
| Q6 端到端 | 微基准的结论在真实模型中占多少时间 | 端到端时间与按模式的时间占比 |

## 2. 现有资产

- 基准：`bench/pe_alloc`、`bench/pe_conv`、`bench/pe_drain`、`bench/pe_fair`、`bench/pe_fuse`（`gen_chain.py` 已能参数化生成融合链）。
- 正确性：`lit/tensor/pe_*_exec.mim` 配 `*_aux.cpp` 的执行测试，均在 ASan 下运行。
- 机制开关：`-X tensor:pe-fuse=0/1/2`、`pe-drain`、`pe-generic`、`group-cache`、`cpu-*` 分块参数。
- 编译期合法性：`refly.check` 在 PE 时拒绝非法的树，所以强制任意融合计划不会悄悄算错。
- 硬件：AMD EPYC 9655（Zen 5），NVIDIA H200 NVL。
- 工具：`ncu`、`nsys` 可用；本机没有 `perf`；`scripts/perf_ab.sh` 需要 `perf`，需另找一台机器或改用其他计数器。
- 前端：`mimir-frontend` 的 venv 带 torch 2.12（cu130），可导入真实模型，也能提供 Inductor 基线。
- 缺口：oneDNN 只有源码未构建，IREE、TVM 未安装；本分支的 `run_levels` 融合只在 CPU 上，GPU 的多级 tiling 在其他工作树。

## 3. 矩阵的维度

### 3.1 模式

按访问映射的类型分类（参考 DNNFusion），每类对应一种融合难点。

| 编号 | 模式 | 代表 case | 难点 |
| :--- | :--- | :--- | :--- |
| P1 | 逐元素链 | `relu(a·x + b)`，长度 2–8 | 基线，测纯带宽收益 |
| P2 | 广播 | 按列 bias、norm 的统计量回乘 | 生产者不读某个 band 循环，易重复计算 |
| P3 | 逐元素后接归约 | `sum(exp(x))`、`max(x−c)` | 生产者按归约 tile 求值 |
| P4 | 归约后接逐元素 | softmax、layernorm、RMSNorm | 归约结果被两个消费者读，重算还是物化 |
| P5 | contraction 的 prologue 与 epilogue | `relu(A)·B`、`(A·B)+bias` 再 GELU | 与打包和微内核的交互 |
| P6 | contraction 链 | GEMM→GEMM、MLP 两层、`(A·B)ᵀ·D` | 生产者自身需要 `cpu_tree`，盒子跨整个 K |
| P7 | attention | `softmax(QKᵀ)V` | 需要代数修复（online softmax），纯递归 tile 不够 |
| P8 | 窗口与 halo | pad 后接 conv、pooling 链、1D/2D stencil 链 | 相邻 tile 重叠，深度越大重算越多 |
| P9 | 纯数据搬运 | gather、concat、slice、transpose、reshape 后接消费者 | 生产者 `work = 0`，靠 `Tile` 协议接入 |
| P10 | 多消费者 DAG | 残差分支、一个中间量被三处读 | 重算、drain 与物化三选一 |
| P11 | 带步长的消费 | 1×1 步长 2 的下采样、strided slice | drain 的 `scale·i + shift` 反演 |
| P12 | scan 与 SSM | 前缀和、Mamba 的选择性 scan | 跨 tile 的携带状态，现机制不支持，用来标记边界 |

### 3.2 规模区间

中间量的大小决定融合收益，所以按“中间量落在哪一层”分层取点，而不是按绝对尺寸。

| 区间 | CPU（Zen 5 每核） | GPU（H200） |
| :--- | :--- | :--- |
| R1 | 放进 L1（48 KB） | 放进寄存器或一个 SM 的共享内存 |
| R2 | 放进 L2（1 MB） | 放进 L2（50 MB 量级） |
| R3 | 放进 LLC 的一个 CCD 切片（32 MB） | 超出 L2，放在 HBM |
| R4 | 超出 LLC，放在 DRAM | 大批量，带宽受限 |

每个模式在每个区间至少取 3 个点：对齐的、不对齐的（如质数边长）、一个落在区间边界附近。
再为每个模式加一组动态形状点，测运行时 extent 的路径（`dyn`、`Split` 上界、边缘 tile）。

### 3.3 其他维度

| 维度 | 取值 |
| :--- | :--- |
| dtype | f32；bf16、f16；GPU 上加 fp8 |
| 目标 | Zen 5；一台 Intel（AVX-512）；ARM（Graviton 或 Apple）；H200；一张消费级 GPU |
| 缓存状态 | 冷（每次运行前刷 LLC 或 L2）与热 |
| 线程 | 单线程与满核，满核单独成列，避免并行掩盖融合收益 |

### 3.4 消融配置

每个 case 都跑下面这些配置，把收益归因到具体机制。

| 配置 | 含义 |
| :--- | :--- |
| A0 | `pe-fuse=0`，不融合 |
| A1 | 默认策略 |
| A2 | `pe-fuse=2`，凡机制能做就融合 |
| A3 | A1 加 `pe-drain=1` |
| A4 | 关闭 `stage_cheap`，强制按 band stage |
| A5 | 只用 map-reduce 生产者，不用 `Tile` 协议的生产者 |
| A6 | 最优计划（见第 5 节） |

不做全笛卡尔积。
做法是：每个模式与每个规模区间的组合全覆盖，dtype、目标与缓存状态只在每个模式的代表 case 上全展开。

## 4. 指标

| 类别 | 指标 | 测法 |
| :--- | :--- | :--- |
| 时间 | 中位数与 95% 置信区间 | CPU 固定核心与频率，至少 30 次；GPU 锁定时钟，用 CUDA events，丢弃预热 |
| 效率 | roofline 达成率 | 先解析算出 FLOPs 与最少字节数，再除以实测时间；可跨硬件比较 |
| 流量 | DRAM 与 LLC 字节数 | CPU 用 uncore 计数器（本机无 `perf`，需另找机器或用 `likwid`）；GPU 用 `ncu` 的 `dram__bytes` 与 L2 命中率 |
| 编译器内部量 | 物化的中间量字节数、冗余率、拒绝原因码 | 由 `LowerToMem` 与 PE 输出到一份结构化日志，见第 7 节 |
| 编译成本 | PE 时间、代码体积、峰值内存 | 参照 hlo 约 10 秒、vgg16 约 26 秒 |
| 正确性 | 与参考实现的误差 | numpy 或 torch 参考，容差按 dtype；CPU 跑 ASan，GPU 跑 `compute-sanitizer` |

冗余率定义为各 tile 盒子体积之和除以生产者体积，它在编译期可用 `aff_box` 精确算出。
每个点都同时记录预测冗余率和实测指令数增量，作为 Q3 的数据。

## 5. 关键方法：相对最优计划的 regret

对 8 个算子以内的小图，枚举所有合法的融合计划。

- 每条边：融合、不融合，或 drain。
- 每个 `Stage`：放在 band 内或 root。
- 有多个消费者的生产者：每个消费者内重算，或物化一次。

每个计划都编译并实测，取最快者作为最优；策略的 regret 是策略选出的计划相对最优慢多少。

实现上需要一个“计划注入”接口：让外部文件指定每条边的决策，覆盖 `fuse_policy`、`fuse_shared`、`stage_cheap` 的结果。
因为策略本来就是 Mim 函数，注入可以做成一个读 `-X tensor:plan=<file>` 的 annex，C++ 只多一个分支。
`refly.check` 会在编译期拒绝非法计划，所以枚举只需过滤编译失败的那些。

产出三类结论。

1. 按模式和目标分别统计平均 regret 与最差 regret。
2. 代价模型的校准图：预测冗余率与流量对实测值，看 `stage_cheap` 的阈值是否落在拐点。
3. 由数据驱动的策略修改，例如 `fuse_policy` 禁止向 contraction 融合是否仍成立、P8 的 halo 阈值是否合适。

## 6. 基线与公平性

| 目标 | 基线 | 现状 |
| :--- | :--- | :--- |
| CPU | 不融合的 MimIR（A0） | 已有 |
| CPU | oneDNN（post-ops 与 Graph API） | 源码在 `~/workspaces/oneDNN`，需构建 |
| CPU | IREE（MLIR tile-and-fuse） | 需安装 |
| CPU | TVM/Ansor、Halide 自动调度 | 需安装，优先级低 |
| CPU | torch.compile（Inductor 的 C++ 后端） | 前端 venv 已有 torch |
| CPU | 手写参考（OpenBLAS 加手工融合循环） | `bench/pe_fair` 可扩展 |
| GPU | cuBLASLt epilogue、CUTLASS EVT | CUDA 工具链已有 |
| GPU | Triton（经 torch.compile 的 Inductor） | 前端 venv 已有 torch |
| GPU | FlashAttention（仅 P7） | 需安装 |
| GPU | cuDNN 融合图、XLA GPU | 优先级低 |

公平性规则如下。

- 所有系统接收同一个切出的融合区域，输入输出布局相同，不计入布局转换。
- 允许每个基线做自动调优，并记录调优耗时；MimIR 的分块参数同样允许搜索，单独列出“默认参数”与“调优后”两列。
- 线程数、dtype、精度模式（是否允许 fast-math 与 TF32）对齐，并写进结果的元数据。

## 7. 需要在编译器里补的可观测性

现在的信息散在 `-VVV` 日志里，需要变成结构化输出。

- 新增 `-X tensor:fuse-report=<file>`，每次融合决策写一行 JSON：生产者、消费者、模式类别、`work`、`contraction`、`uses`、决策、原因码、`Stage` 位置、预测冗余率、物化字节数。
- 原因码至少包括：策略拒绝（`fuse_policy`、`fuse_shared`）、`Tile` 的 `ok = ff`、无 `_tile` annex、`refly.check` 失败、秩或形状非字面量、`stage_cheap` 改放 root。
- 模式类别由 `Aff` 计算（单射、广播、窗口、重排、数据搬运），在 Mim 里实现，C++ 只负责输出。

这一节的工作同时服务 Q1 与 Q3，应最先完成。

## 8. GPU 兼容的设计

- 规格与后端无关：每个 case 是一份 YAML，包含 `tensor` 层的 Mim 图（或 torch 子图）、形状网格、dtype、参考实现；CPU 与 GPU 只是两个 runner。
- 存储层级参数化：在 SchedTree 中，GPU 的 grid、block、warp 对应 band 划分，共享内存与寄存器对应 `Alloc` 与 `Pack` 的层级；指标统一记录“中间量落在哪一层”，CPU 的 L1、L2 与 GPU 的 SMEM、RF 可以放在同一张表里。
- GPU 专有维度只在 GPU 列出现：occupancy、Tensor Core 或 WGMMA、异步拷贝流水深度、split-K。
- 本分支的 GPU 列先只跑基线；GPU 后端接入同一套 SchedTree 后，再补上 MimIR 自己的数据，空着的格子本身就是要报告的事实。

## 9. 端到端模型

| 模型 | 覆盖的模式 |
| :--- | :--- |
| ResNet-50 | P5、P8、P10、P11（conv、BN、ReLU、残差、1×1 步长 2 下采样） |
| ViT 或 BERT 的一个 block | P3、P4、P5、P10（layernorm、GELU、残差） |
| Llama 的一个 block | P4、P6、P7（RMSNorm、SwiGLU、attention） |
| Mamba 的一个 block | P12（选择性 scan） |

经 `mimir-frontend` 导入，报告端到端时间、每类模式占的时间比例，以及与 torch.compile 和 oneDNN（或 cuDNN）的差距。
各模式在真实模型中的时间占比作为微基准矩阵的权重，避免优化不重要的格子。

## 10. 仓库布局

```text
bench/fusion/
  specs/<pattern>/<case>.yaml     # 图、形状网格、dtype、参考实现
  gen/                            # 每类模式的参数化生成器，扩展 gen_chain.py
  run/cpu.py  run/gpu.py          # 统一 runner：编译、校验、计时、计数器
  plans/enumerate.py              # 小图的计划枚举（第 5 节）
  baselines/<system>/             # 每个基线一个适配器
  results/                        # parquet，一次运行一份，带 commit 与机器指纹
  report/                         # 热力图、regret 分布、校准图、拒绝原因表
```

运行分三档。

- CI 冒烟：每个模式一个小形状，只检查正确性与编译器内部量不回退（冗余率、物化字节数），以 lit 测试接入。
- 每晚：专用机器上跑 CPU 全矩阵与 GPU 基线列。
- 发版或论文：加上 regret 枚举与端到端模型。

## 11. 阶段与验收

| 阶段 | 内容 | 验收标准 |
| :--- | :--- | :--- |
| M1 可观测性 | 第 7 节的 `fuse-report`、原因码、Mim 里的模式分类 | 现有全部 lit 通过；每个 `pe_*_exec` 都产出完整报告；报告的冗余率与手算一致 |
| M2 规格与 CPU runner | YAML 规格、生成器、`run/cpu.py`；迁移 `bench/pe_*` | P1–P11 每类至少一个 case 在 A0–A5 下跑通并校验正确 |
| M3 regret 与校准 | 计划注入接口、`plans/enumerate.py` | P1–P10 的小图完成枚举；产出 regret 分布与校准图；据此提出至少一条策略修改并用数据支持或否定 |
| M4 CPU 基线 | oneDNN、IREE、Inductor 适配器 | 同一融合区域三方对比的热力图 |
| M5 GPU 列 | `run/gpu.py`、cuBLASLt、Triton 基线、`ncu` 计数器 | GPU 列的基线数据完整；MimIR 的 GPU 格子等后端接入后补上 |
| M6 端到端 | 第 9 节的四个模型 | 端到端时间与模式权重 |

M1 到 M3 只依赖本仓库与现有工具，可以立即开始；M4 起需要安装外部系统。

## 12. 风险与待定事项

- 本机没有 `perf`，CPU 计数器数据需要另一台机器，或改用 `likwid` 一类不依赖 `perf` 的工具；需要确认可用的机器。
- PE 编译时间随 case 数线性增长，全矩阵可能需要数小时；regret 枚举的规模必须限制在 8 个算子以内。
- 宿主机共享，测时需要独占核心与锁定频率；做不到时只报告指令数与流量，时间仅作参考。
- GPU 后端何时接入 SchedTree 决定 Q4 能否回答；在那之前，Q4 只能给出基线侧的数据。
- 需要用户决定：基线的优先级（oneDNN 与 IREE 是否必须）、是否把计划注入做成正式的 `-X` 选项、端到端模型的取舍。
