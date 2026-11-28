# PE 内核的性能调优：记录与 HowTo

本文记录 `feat/pe-fuse`（CPU）和 `feat/pe-gpu-mma`（GPU）上的调优过程，说明每一处与部分求值（PE）的关系，最后给出可照做的流程。
数字来自 2026-11-24/25 的单核 EPYC 9655（CPU）和 H200 NVL（GPU），只在同一台机器、交替运行的 A/B 之间可比。

## 1. 分工

- **PE 负责代码生成**：把通用的高阶函数库（`run_levels`、`ring_fold`、`ws_fold`……）对静态参数特化成一个具体内核。
- **调度选择仍需专家或代价模型**：块大小、级数、是否 warp 特化、是否融合、何时 pack，PE 不会替你选。
- **专家工作有一部分变成绑定时间工程**：高阶函数库必须写成"静态的东西在 PE 时确实能被算出来"。这一节的大部分性能问题都属于这一类，与手写 CUDA 的调优技能不同。

## 2. 调优记录

每条按"现象 → 诊断 → 原因 → 修法 → 与 PE 的关系 → 效果"记录。

### C1 小 M 的 GEMM 不 pack B（CPU，ef1bf7840）
- 现象：128×1152×784 只有 169 GFLOP/s，同尺寸 1024 行的 GEMM 有 245。
- 诊断：固定 K、N，只改 M；用 `-X tensor:cpu-pack-b=1/2` 强制开关 pack。
- 原因：pack 一个 B 元素约 1 个周期，M ≤ 128 时它换来的计算只有约 4 个周期。
- 修法：`cpu_tree` 的 `few` 规则：M ≤ 16·mr 不 pack；M ≤ 64·mr 且行跨度不是 4 KB 倍数时也不 pack。
- 与 PE 的关系：属于调度选择，是普通的 Mim 函数，在 PE 时按形状折叠，不进入生成代码。
- 效果：169 → 254 GFLOP/s。

### C2 缓冲区 64 字节对齐（CPU，43c9021be）
- 原因：`malloc` 只保证 16 字节对齐，512 位加载会跨缓存行。
- 修法：ll 后端对 4 KB 以上的常量大小分配改用 `aligned_alloc(64, …)`。
- 与 PE 的关系：无，属于树下面的代码质量。
- 效果：GEMM 快 6–13%。

### C3 排除掉的方向（CPU）
寄存器块尺寸（mr 6–24、nr 16–64）、微内核循环顺序、内嵌广播、stride 1 时补齐宽度的 im2col，都没有效果。
先确认瓶颈，再改结构。

### G1 槽号要作为静态数据传进去（ring 合入，c384ee2a8）
- 现象：改用 `ring_fold` 后 GEMM 慢 6–13%。
- 诊断：`cuobjdump --dump-resource-usage` 显示 `STACK:24`，PTX 里出现 `st.local`。
- 原因：`mbar_ring` 的 `await` 用 `bars#(n % depth)` 取 mbarrier。`n = i·depth + at` 时 PE 化简不出 `at`，于是成了动态下标，`bars` 被放到栈上。
- 修法：`SyncOf` 的 `acquire`/`await` 显式接收槽号 `s: Idx depth`，由 fold 传入；fold 在 PE 时就知道它是常量。
- 与 PE 的关系：典型的绑定时间改进。静态信息不要先编码进动态值、再指望 PE 反推回来，而是沿接口直接传下去。

### G2 循环里不携带常量（c384ee2a8）
- 原因：turns 版本把槽地址 `«depth; P»` 放在 `affine.For` 的循环状态里。LLVM 看到的是 phi，不知道它们是常量。
- 修法：槽地址从闭包里的 `ring` 读。
- 与 PE 的关系：静态数据放在闭包里，不要放进动态循环的状态。

### G3 循环按静态边界拆开（c384ee2a8）
- 原因：ring 线原版在每一步都有运行时守卫（`block < blocks`、`block + ahead < blocks`）。
- 修法：拆成主循环（无守卫）、余数段和尾段。K 是常量时后两段的守卫在 PE 时折叠；K 是动态时守卫留在运行时，语义不变。
- 与 PE 的关系：按静态的循环边界做多变体特化（polyvariant specialization）。

### G4 角色分支不能放在 wgmma 循环里（b5ffe9903）
- 现象：warp 特化版只有非 ws 版本的 60–90%。
- 诊断：`ptxas -v` 报告 `C7518 Potential Performance Loss: wgmma.mma_async instructions are serialized … in divergent path`。
- 修法：`ws_fold` 在循环外按角色只分一次支，生产者和消费者各跑各的循环。
- 与 PE 的关系：分支条件（角色）在运行时才知道，但在整个循环中不变，所以应该提到循环外面去；PE 只负责把两个版本都生成出来。

### G5 寄存器预算和 `setmaxnreg`（b5ffe9903）
- 现象：用一个生产者 warp 时一共 9 个 warp，每线程只能用 168 个寄存器。对照实验：非 ws 版本在 `-X gpu:maxnreg=168` 下也从 0.966 掉到 0.852。
- 修法：生产者用整个 warpgroup，内核以 168 个寄存器启动，生产者 `setmaxnreg.dec 40`，消费者 `.inc 232`。**两条角色路径从入口到写回不能汇合**，否则 ptxas 仍按 168 分配。为此 `ws_fold` 接收 `enter_producer`/`enter_consumer`/`leave` 三个参数。
- 与 PE 的关系：要求高阶函数生成的控制流有特定形状；这只能写在库的结构里，PE 本身不会改变它。

### G6 不携带"上一个槽"（e544a2a7d）
- 现象：ws 版本 `STACK:96`。
- 原因：`late` 分支释放的上一个槽 `s` 作为循环状态被携带，`empties#s` 成了动态下标。
- 修法：由块号推出 `prev = (here − 1) mod depth`。
- 效果：4096²×1024 从 0.55 提到 0.83。

### G7 等待放在步骤末尾（820d90dd8）
- 现象：融合版 4096²×1024 比改写前慢 4.5%，纯 GEMM 不受影响。
- 诊断：两边 SASS 的指令数量完全相同，只有顺序不同，`TRYWAIT` 的位置变了。
- 修法：有前处理时（`ring_fold` 的 `early`），turns 版本在第 k 步末尾就等第 k+1 块，和手写流水的循环边界一致；第 0 块在循环前等待。纯 GEMM 仍在步骤开头等待，提前等待会让它慢 1–2%。
- 效果：72.3 µs，和改写前相同。

### G8 融合的代价模型（4f8cb79ed）
- 现象：前处理融合在大 M、小 N 时快 59–61%，在小 M、大 N 时慢 19–22%。
- 原因：每个 A 块要被 N/BN 个 CTA 各自变换一遍，每个 K 步还多一次块内同步。
- 修法：用实测数据拟合一个代价模型（`-X gpu:prologue`），并要求 `g(0) = 0`。
- 与 PE 的关系：代价模型是普通函数；`g(0) = 0` 在 PE 时检查。

### G9 warp 特化什么时候有用（手写对照）
- 手写 CUDA（`scratchpad/handws/ws.cu`）：块大小相同时，非 persistent 的 ws 和 plain 相差在 ±1% 以内。
- ws 的收益只来自两处：寄存器重分配让更大的块（128×256）成为可能；persistent 下写回和加载重叠。
- 我们的 persistent 版本在 4096³ 上达到 0.975，略高于非 ws 的 0.969；8192³ 起初只有 0.902，原因是 CTA 按行优先遍历块时 L2 复用差，加上分组 swizzle（`group`）后为 0.984。
- 所以 `-X gpu:ws`/`-X gpu:persistent` 默认关闭。

## 3. HowTo

### 3.1 基线
1. 厂商库：cuBLAS（GPU）或 oneDNN/OpenBLAS（CPU），同一台机器、同一种布局。
2. 一个结构对应的手写版本，用来回答"这个结构本身值多少"，例如 ws 和 plain 的对照。
3. 改动之前的构建，用来做 A/B。`.mim` 的 annex ID 是按位置分配的，新旧 `.mim` 和二进制不能混用，要用 `git worktree` 单独编一份旧版。

### 3.2 测量
- GPU：`MimIR-pe-gpu/bench/gpu_simt/tc_bench.py`（GEMM）和 `fuse_bench.py`（融合），通过 CUPTI 只计 kernel 时间。
- CPU：`bench/pe_conv/run_conv.sh`；GEMM 用 `-D` 宏传尺寸，不要用 sed 改，否则可能连 FLOP 公式一起改错。
- 新旧版本交替运行至少两轮。共享机器上 CPU 噪声可达 ±20–40%；GPU 的 kernel 时间通常在 ±1% 以内。

### 3.3 诊断工具
| 目的 | 方法 |
|---|---|
| 选中了哪个计划 | `-VVV` 日志里的 "tile the … with …"；`-VVVV` 打印调度树 |
| 寄存器、溢出、栈 | `ptxas -arch=sm_90a -v kernel_dev.ptx`；`cuobjdump --dump-resource-usage kernel_dev.cubin` |
| wgmma 是否被串行化 | `ptxas -v` 是否有 C7518 警告 |
| 实际用到的寄存器号 | `cuobjdump -sass` 后统计最大的 `R` 编号 |
| 两个版本的差别 | SASS 指令计数（HGMMA、BAR、SYNCS、LDS/STS）；规范化后的操作码序列 diff |
| GPU 计数器 | 这台机器上 ncu 没有权限（ERR_NVGPUCTRPERM），只能靠控制变量的实验 |
| 控制变量的开关 | `-X gpu:bm/bn/wgmma-stages/ws/persistent/maxnreg/sms/prologue`；`-X tensor:cpu-*`、`pe-fuse`、`pe-generic` |

### 3.4 PE 相关的检查清单
1. **栈或本地内存不为 0**：先找对静态数组的动态下标。槽号、相位、轮次这类值应该作为静态参数传入（G1、G6）。
2. **循环状态里有常量**：从闭包读（G2）。
3. **循环里有在静态时就能决定的守卫**：按静态边界把循环拆开（G3）。
4. **只在运行时知道、但在循环中不变的条件**：在循环外分支，生成两个版本（G4）。
5. **硬件指令对控制流形状有要求**（`setmaxnreg`、wgmma 流水）：在高阶函数的结构里保证路径不汇合（G5）。
6. **选择两种实现**：用 `((λ () = a, λ () = b)#c) ()`，而不是 `(a, b)#c`。后者两边都会被求值，PE 会展开两份。
7. **静态值是否真的折叠了**：用 `-VVVV` 或输出的 `.mim` 检查，例如本构建里 F16 的常量折叠是关闭的（`__STDCPP_FLOAT16_T__` 未定义）。
8. **改完后看 SASS**：确认计数和顺序都符合预期，再测时间。

### 3.5 一次调优的顺序
1. 用手写版本或者开关组合，确定性能上限在哪里。
2. 用 3.3 的工具确认瓶颈是调度选择，还是生成代码的质量。
3. 如果是生成代码的质量，按 3.4 找出没有折叠的静态值或形状不对的控制流，修高阶函数库。
4. 如果是调度选择，改策略函数或代价模型，并用实测数据拟合系数，写清楚是在哪台机器上测的。
5. 全量 lit（包括 GPU 执行测试），再做 A/B，确认其他形状没有回退。
