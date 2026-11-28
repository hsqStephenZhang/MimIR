# PyTorch / MLIR / TVM 编译器批评文献全景与遗漏 Invariant 体系调研

本文系统梳理深度学习与张量编译器领域三类一手材料：（1）专攻崩溃、静默错编与语义空洞的 **fuzzing / 翻译验证 / 实证 bug 研究论文**；（2）**PyTorch 2（TorchDynamo / TorchInductor）、MLIR（Linalg / Transform / Bufferization）与 TVM（TensorIR / Relax）** 及外部验证派（Exo / TensorRight / Twill）之间的**互相批评**；（3）汇总三大生态高频遗漏的 **13 类核心不变式（I1–I13）**，并结合本机 `mlir-opt`（LLVM `23.1.5`）、`tvm 0.27.0.post1`、`torch 2.12.0+cpu`（TorchInductor）与 `mim` 的最小实测复现，界定 MimIR `SchedTree` AM + Ghost State 能收口与不能替代的边界。

证据标注约定：
- **【亲读】**：在本机已下载论文原文（`~/workspaces/cpu-tiling-related-work/notes/txt-*`、`~/workspaces/gpu-related-work/notes/txt*`）或本机源码/工具实测中逐字核对。
- **【文献】**：经检索核对过作者、会议/期刊、arXiv/DOI 与核心统计口径的公开论文。

---

## 1. 专门“挑刺”的论文全景（Fuzzing、翻译验证、实证研究与形式化验证）

### 1.1 针对 MLIR 的挑刺论文

| 论文 / 工具 | 会议 / 年份 | 核心方法 | 关键发现与暴露的 MLIR 不变式漏洞 |
| :--- | :--- | :--- | :--- |
| **MLIR-TV**（Bang et al.）【文献】 | CAV 2022 | 仿 Alive2 的 SMT 翻译验证（`tosa` / `linalg` / `tensor`） | 发现 `tosa-to-linalg` 在 $\pm 0.0$ 与 indexing map 上存在语义偏差；发现 `memref.clone` + `buffer-deallocation` 提前释放引发 UB；指出 MLIR 规范对张量越界、动态维失配、读未初始化内存的 UB 界定模糊，直接推动后续 `ub` 方言（`ub.poison` / `ub.freeze`）。 |
| **MLIRSmith**（Wang et al.）【文献】 | ASE 2023 | 语法与类型上下文引导的随机 MLIR 程序生成 | 暴露大量方言 `Operation::verify()` 漏洞、trait 漏检与跨方言类型转换崩溃。 |
| **MLIRod**（Suo et al.）【文献】 | ISSTA 2024 | 基于操作依赖图（ODG）的依赖定向变异 | 突破随机生成难以触及深层优化 pass 的瓶颈，暴露 pattern rewriter 损坏 SSA def-use 链、region 支配关系与 block 终结符破坏等深层 bug。 |
| **SynthFuzz**（Limpanukorn et al.）【文献】 | ICSE 2025 | 面向自定义方言的参数化变异合成 | 针对 MLIR 方言快速演化导致手工 verifier/fuzzer 滞后的结构性弱点，自动合成满足上下文约束的变异规则。 |
| **Ratte**（Yu, Wu, Donaldson）【文献】 | ASPLOS 2025 | 可组合方言参考解释器 + 语义引导 fuzzing | 直指 MLIR 只有语法/verifier 而**缺乏统一可执行形式语义**；在生产 LLVM/MLIR 中挖出 6–8 个未知错编（含 `i1` 1-bit 整数特殊算术规则错编），并推动官方文档澄清多处歧义。 |
| **DESIL**（Suo et al.）【文献】 | OOPSLA 2025 | UB 消除规则 + 降级路径优化 + 差分测试 | 专攻不崩溃的**静默错编**，在 MLIR 中发现 **23 个静默错编 + 19 个崩溃**，高频集中在 `one-shot-bufferize`/`memref` 别名提升、`scf`/`arith` 下标折叠与 `linalg` 布局变换。 |
| **Lean-MLIR**（Bhat et al.）【亲读】 | 2024 | 在 Lean 4 中为带 region 的 SSA IR 建模值语义与局部重写验证 | 指出底层副作用 IR 丢失代数结构导致局部优化难以证明可靠，需在值语义层显式暴露每条重写的数学证明义务。 |

### 1.2 针对 TVM（Relay / TIR / TensorIR / Relax）的挑刺论文

| 论文 / 工具 | 会议 / 年份 | 核心方法 | 关键发现与暴露的 TVM 不变式漏洞 |
| :--- | :--- | :--- | :--- |
| **DL Compiler Bug Study**（Shen et al.）【文献】 | ESEC/FSE 2021 | 实证剖析 TVM / Glow / nGraph 共 **603 个真实 bug** | 近 **20%** 的 bug 直接源于张量类型、形状与 dtype 不变式；高层图优化因隐式语义假设最易发生逻辑断层。 |
| **Verifying Halide TRS**（Newcomb et al.）【文献】 | OOPSLA 2020 | 用程序合成与 SMT 验证 Halide 项重写系统（TVM `arith` 化简器同源） | 揭露手写算术/索引化简规则存在整数边界假设不健全、有符号溢出与规则不终止等隐蔽缺陷。 |
| **Tzer**（Liu et al.）【文献】 | OOPSLA 2022 | 覆盖率引导的 TIR **IR + Pass 联合变异** | 在 TVM 中挖出近 50 个新 bug，集中命中 `StorageRewrite`（生命周期重叠复用）、`LoopPartition`（边界谓词错判）、`Vectorize`（步长/宽度失配）、`NarrowDataType`（窄化位宽错传染）与 `IntSet` 区间分析。 |
| **NNSmith**（Liu et al.）【文献】 | ASPLOS 2023 | 算子规约 + 梯度搜索无 NaN 输入 + 差分测试 | 在 TVM / ORT / TRT / PyTorch 挖出 **72 个新 bug**：**24%（17/72）为静默错编**，根因上 **60%（43/72）在优化变换 pass**、**32%（23/72）在跨框架导出/转换边界**。 |
| **HirGen**（Ma et al.）【文献】 | ISSTA 2023 | 面向高层计算图 IR（Relay）的类型引导生成 | 暴露高层 shape 推断、算子融合与布局传播阶段的多类崩溃与语义偏差。 |

### 1.3 针对 PyTorch（`torch.compile` / TorchDynamo / TorchInductor / Triton）的挑刺论文

| 论文 / 工具 | 会议 / 年份 | 核心方法 | 关键发现与暴露的 PyTorch / Triton 不变式漏洞 |
| :--- | :--- | :--- | :--- |
| **WhiteFox**（Yang et al.）【文献】 | OOPSLA 2024 | 双 LLM 智能体读编译器源码反推优化触发前提（白盒 fuzzing） | 在 PyTorch Inductor 挖出 **60+ 确认/修复 bug**：pattern matcher 融合误替换、混合精度类型提升绕过 eager 校验、`SymInt` 符号 stride 错算导致越界或数值偏差。 |
| **Silent Correctness Bugs in PyTorch Compiler**（Li et al., **AlignGuard**）【文献】 | arXiv `2604.08720` (2026) | 首个聚焦 `torch.compile` 静默错编的实证研究 + LLM 变异 | 统计显示静默输出错占 PyTorch 高优 issue 的 **19.2%**（仅次于崩溃 19.57%）；`AlignGuard` 又挖出 **23 个新静默错编**（全部被官方确认，14 个高优），根因涵盖 guard 漏检、融合依赖错漏、别名/原地修改丢序、浮点归约重排。 |
| **DL Compiler Frontend Bugs**（Yuan et al.）【文献】 | arXiv `2607.25651` (2026) | 实证剖析 TorchDynamo **123 个前端 bug** | 归纳出 7 大根因（执行上下文/作用域 19.5%、对象/容器建模、迭代器失步、类型不一致、副作用错序、**Guard 缺陷**、触发下游错编的算子序列），直指 Python 动态语义与图编译的阻抗失配。 |
| **Twill**（arXiv `2512.18134`）【亲读转引】 & **Triton ConSan**【亲读源码】 | 2025–2026 | SMT 联合求解 SWP + WS 调度；Triton 自带运行时并发检查器 | Twill §6.1 明言尝试让 Triton 降级调度时 *"Triton made many incorrect decisions during code generation, such as in memory allocation, data layout conversions or synchronization placement"*；Triton 不得不自建运行时 `ConcurrencySanitizer`（`ConSan`）查死锁、RAW/WAR 与未提交 commit。 |

### 1.4 从验证根基出发的挑刺论文

- **Exo（PLDI 2022）& Exo 2（ASPLOS 2025）**【亲读】：指出在命令式循环 AST 上重写必须依靠重量级效应分析 + SMT 才能保证别名与内存安全（`Exo` p.7–8），且 Halide/TVM/MLIR 基于模式匹配定位循环在 tiling 后立即失效（`Exo 2` p.6: *"the `for i` loop ceases to exist after tiling"*）。
- **TensorRight（POPL 2025）**【亲读】：针对 XLA-HLO 图重写，指出 TASO 等有界验证器仅在小具体张量上检验且不支持前置条件（`TensorRight` p.3），用 aggregated-axis 在无界 rank/size 下验证了 XLA 代数化简器 121 条规则中的 115 条（同时承认仍不能处理 `reshape`/`bitcast` 等布局敏感算子）。
- **Formal Semantics for Halide（OOPSLA 2022）**【亲读】：证明通用数据相关与非仿射访问下有限 bounds 推断不可判定（p.2），因此即便“调度分离”也隐含一个可能失败的 bounds oracle，并明确称 *"An alternative to bounds inference would be intriguing, but also constitute a novel advance in language design on its own"*（p.7）。

---

## 2. 三大生态的“互相批评”矩阵（基于一手论文原文）

下表仅摘录各阵营论文在动机、设计或 Related Work 中对竞争对手（以及自身旧架构）的明确批评，并标注对应出处。

| 批评方 → 被批评方 | 核心批评点 | 一手原文依据与出处 |
| :--- | :--- | :--- |
| **TVM（Relax）→ MLIR / IREE** | **动态维度沦为无关系 `?`；多方言垂直割裂**：MLIR 方言把动态维标为 unknown，无法跨算子/跨控制流追踪符号形状关系；跨层（图 + TIR + 外部库）协同优化需繁重方言转换。 | 【亲读】`Relax` (ASPLOS '25, p.2 & §6): *"Relay [35] and IREE [27] handles dynamic shapes in computational graphs through 'unknown' annotations and do not track relations between dynamic shapes."* / *"TVM [7]'s Relay [35] and MLIR dialects [27] represent dynamic dimensions as unknown and do not track dynamic shape relations."* |
| **TVM（TensorIR）→ MLIR/Affine & Halide/TE** | **标量循环自底向上难做张量化；调度树+单体 lowering 难扩展**：`MLIR/Affine` 以标量循环体建搜索空间；而 Halide/TE 的“调度树 + lowering 规则”每增一条原语要同时改树结构与 lowering 器。 | 【亲读】`TensorIR` (ASPLOS '23, p.2 & p.6): *"Halide, TVM, Tiramisu, AKG, MLIR/Affine and AMOS take a bottom-up approach that models the search space using loop nests iterators around scalar operation bodies"* / *"Adding new scheduling primitives to these compilers requires changes to both the schedule tree data structure and the corresponding lowering rule"*.（注：后半句也是对 MimIR `SchedTree` 的直接反论证。） |
| **TVM（Relax）→ PyTorch TorchInductor** | **符号形状局限于单 JIT 子图；强绑定 Python 运行时**：Inductor 的符号变量表只在单次追踪子图内有效，回避跨函数符号追踪，难以 AOT 部署到移动端/WebGPU 等受限平台。 | 【亲读】`Relax` (ASPLOS '25, §6): *"The PyTorch compiler stores a global symbolic variable table for traced subgraphs, and is synergistic with its JIT-focused design and avoids cross-function symbolic shape tracking."* |
| **MLIR（Linalg / Composable Codegen）→ Halide & TVM** | **过早标量化与脆弱的 raising**：Halide/TVM 前端落入显式标量索引与串行归约循环，事后 `tensorize` 只是临时性的模式匹配与 raising。 | 【亲读】`Linalg Rationale` §Lessons from Halide and TVM；`Vasilache et al. 2022` p.34: *"TVM provides a tensorize transformation for that purpose, but it remains ad-hoc to use or rely on pattern matching and raising abstractions from lower level indexing and iteration."* |
| **MLIR（Transform Dialect）→ Halide / TVM & 传统 MLIR** | **孤立软件栈 vs IR 元数据脆弱与无契约**：Halide/TVM 各自造独立栈无法复用通用编译器 pass；但传统 MLIR 靠 IR metadata 传递决策极其脆弱，且 C++ 变换大多未声明前后置条件、即使声明也无法静态验证 C++ 实现忠实度。 | 【亲读】`Transform Dialect` (CGO '25, p.2, p.4, p.9): *"this approach is brittle as metadata is not guaranteed to be preserved by transformations"* / *"Most existing MLIR transformations do not declare their pre- and post-conditions explicitly ... we cannot check if the specified pre- and post-conditions are actually accurate specifications for the concrete transformation implementations usually written in C++."* |
| **PyTorch 2（TorchInductor）→ TVM / Hidet / ONNXRT / XLA / MLIR** | **算子覆盖率低、训练缺失、静态图迫使用户改代码**：TVM/Hidet 仅支持推理且大量模型跑不通或减速；XLA/JAX 迫使用户迎合静态图约束；外部 C++ IR 难以无损承载 PyTorch 复杂的 stride/view/别名/原地修改与动态 Python 语义。 | 【亲读】`PyTorch 2` (ASPLOS '24, §2.6, §4.3, Table 3, p.13–15): *"ONNX Runtime, TVM, and Hidet are inference-only and fail to run many models due to missing operator implementations and other issues."*（Table 3 显示 GPU fp16 推理 TVM 仅跑通 40/74 TorchBench、31/45 HF、34/60 TIMM，且几何平均仅 0.10×–0.18×。） |
| **PyTorch 2 自承局限（§5.1–5.3）** | **无动态 rank、无 JIT bailout、`0/1` 特化重编译、unbacked `SymInt` 只能断图**：所有守卫必须前置静态求值；`nonzero`/`.item()` 产生无提示符号整数，遇分支只能 graph break。 | 【亲读】`PyTorch 2` (ASPLOS '24, p.11–12): *"we do not support bailouts"* / *"we instead proactively 0/1 specialize"* / *"It is illegal to perform control flow on these symbolic integers, so we must graph break on these operations."* |
| **外部派（Exo / Elevate / Hidet / Tiramisu）→ 三者共同弱点** | **硬件抽象焊死、调度语义不清、保守规则误杀**：Elevate 批 Halide/TVM 调度 API 缺语义；Hidet 批声明式循环调度难表达双缓冲；Tiramisu 批纯构造规则（无依赖分析）会误杀合法融合。 | 【亲读】`Elevate` (ICFP '20, p.2)；`Hidet` (ASPLOS '23, p.2, p.5)；`Tiramisu` (CGO '19, p.3): *"While this rule avoids illegal fusion, it prevents fusing many legal cases."* |

---

## 3. PyTorch / MLIR / TVM 遗漏的 13 类核心 Invariant 完整谱系

在 [pe-cpu-tiling-abstract-machine.zh-CN.md](pe-cpu-tiling-abstract-machine.zh-CN.md) §3.3 已实证的前 6 类（**I1–I6**）基础上，结合上述文献与真实 GitHub issue，补全为 **13 类核心遗漏不变式（I1–I13）**。

### 3.1 第一组：循环分块、布局、资源与异步调度不变式（I1–I6，摘要回顾）

详细实测输出见 [pe-cpu-tiling-abstract-machine.zh-CN.md §3.3](pe-cpu-tiling-abstract-machine.zh-CN.md#L87-L121)，此处仅列定位：
- **I1. Layout–Split 一致性**：MLIR `23.1.5` 半仿射 `(d0 floordiv 4, d0 mod 4)` 切 `ts=6` 静默越界错编（主干补丁 `validateTilingSemiAffineMaps`）；TVM `transform_layout` 后接不整除 `split` 静默残留除法。
- **I2. 路径敏感动态上界（`size ≤ cap` & `dyn`）**：MLIR `scf.if` 不向类型传播静态上界；TVM 依赖后置 `CompactBufferAllocation` 倒推；PyTorch 靠运行时 guard 与 `0/1` 特化。
- **I3. Staging Typestate & 规约完备性**：TVM `0.27.0` 实测 `reverse_compute_at` 把归约 epilogue 塞进 split-K 循环导致**静默数值错编**（`1.4466464e+08` vs 正确 `1.4217778e+08`）。
- **I4. 片上存储作用域峰值预算 & 空间类型**：MLIR 4 MiB `workgroup` SMEM 静默落成 NVVM；TVM `VerifyGPUCode` 既是扁平 AST 求和（互斥 32+32 KiB 误报超 48 KiB），又把动态 shape 计 0 字节漏报，且 `launch_thread` 外 alloc 会被 `Reset_()` 清零漏报。
- **I5. 异步流水线协议（in-flight / WAR / parity / 活性）**：MLIR `nvgpu` 对 `wait {numGroups=99}` 与无 `arrive` 死锁全静默；TVM `sch.annotate` 推迟至 `InjectSoftwarePipeline` 才用 `ICHECK` 查 DAG 序，不查底层 barrier 协议；Triton 靠运行时 `ConSan` 补救。
- **I6. 并行无竞态 & 规约幺半群合法性**：MLIR `tile_using_forall` 切 K 维只给 warning 且 `rc=0` 生成竞态 `scf.forall`；TVM `parallel` 对 `C[0] = A[vi]` 纯 WAW 竞态静默放行。

### 3.2 第二组：别名、零维、算术、填充、守卫与跨层契约不变式（I7–I13，本次深挖 + 三框架实测）

| 编号与 Invariant | PyTorch（Dynamo / AOTAutograd / Inductor） | MLIR（Linalg / Bufferization / Arith / GPU） | TVM（Relax / TensorIR / TIR） | 典型文献 / Issue / 本机实测证据 |
| :--- | :--- | :--- | :--- | :--- |
| **I7. 别名边界、自重叠视图与原地复用安全（RaW/WAR）** | Eager 在部分重叠原地改写报 `RuntimeError`，但 **Inductor 实测静默绕过检查**；`custom_op` 漏标 `mutates_args` **静默算错**；别名输出布局易冲突。 | `one-shot-bufferize` 依赖全程序后置别名分析，循环/切片场景屡现 RaW 错编；`linalg.generic` 接收别名 `memref` **完全不查**直接降成破坏性循环。 | `StorageRewrite`/Relax 内存规划曾跨别名边界复用导致错码；`PrimFunc` 编译期与运行期均**不查参数指针别名**，`rev_copy(buf, buf)` 静默毁数据。 | PyTorch `#206023`、`#206348`；MLIR `#90019`、`#59442`、`MLIR-TV`；TVM `#20190`；**本机实测 `P1`/`P4`、`MLIR 7a`、`TVM 7a`**。 |
| **I8. 零维/空归约域初始化与未定义内存（`K=0` / `empty`）** | 靠 `0/1` 特化在 `K=0` 触发重编译保住数值正确，但若 guard 失效或手写模板绕过则易除零/未初始化。 | `tensor.empty()` 语义为 undef/poison；`linalg.matmul` 在 `4×0 × 0×4` 上漏 `linalg.fill` 时，bufferization 静默产出**空循环 + 未初始化 `memref.alloc`**。 | `with T.init()` 被降为归约循环内 `if k == 0`，当动态 `K=0` 时循环 0 次直接跳过初始化，**返回垃圾内存**！ | TVM `#19578`；`MLIR-TV`（UB 界定模糊）；**本机实测 `TVM 8a` 现场复现返回 `[999,999,999,999]`、`MLIR 8a` 返回未初始化 `alloc`**。 |
| **I9. 下标算术整除语义（`FloorDiv`/`TruncDiv`）、位宽窄化与特殊位宽（`i1`）** | `ModularIndexing` / `FloorDiv` 在 Python/SymPy 与 C++/Triton 间语义不一致，负数/越界易错码或泄漏未定义符号。 | `arith` `nsw`/`nuw`、`i1` 1-bit 整数特判折叠、索引截断与除零 UB 在 canonicalize/lowering 阶段频发静默错编。 | `NarrowDataType` 把值位宽约束误传染给 buffer 下标致截断越界；`IntSet` 对 `floordiv`/`floormod` 与有符号溢出推导不健全。 | PyTorch `#119883`、`#204916`；TVM `#17411`、`#17219`、`Tzer`、`Halide TRS`；MLIR `Ratte`、`DESIL`。 |
| **I10. 填充值污染（Padding Contamination）与浮点边界（`±0.0` / `NaN` / 混合精度）** | Pattern matcher 融合曾跳过 eager dtype promotion 校验；归约重排改变舍入与 `NaN` 传播行为。 | `tosa-to-linalg` 在 $\pm 0.0$ 上与规约语义偏差；`linalg.pad` 的 `pad_value` 与下游算子单位元解耦，不校验是否污染 `max`/`min`。 | `transform_layout(..., pad_value=0.0)` 作用于负数 `max` 规约时仅插入 `T.assume`，不检查 `pad_value` 是否为归约单位元（一旦消去边界 `T.where` 即污染结果）。 | `WhiteFox` (OOPSLA'24)；`MLIR-TV` (CAV'22)；`AlignGuard` (2026)；**本机实测 `TVM 10a`**。 |
| **I11. 守卫完备性、Pass 顺序耦合与陈旧元信息/悬空句柄** | `dynamic=True` 下仍因相等维统一、`0/1` 特化与 stride 变化高频重编译；unbacked `SymInt` 遇分支直接炸 `UserError` 或断图；漏守卫导致错图复用。 | 传统 IR metadata 不保证被 pass 保留；Transform Dialect 需专门追踪句柄失效，且无法静态证明 C++ 实现满足声明的前后置条件。 | `ThreadSync` 必须排在 `MergeSharedMemory` 之后否则错同步；`CompactBufferAllocation` 会残留指向死 buffer 的 `double_buffer_scope` 悬空注解。 | `PyTorch 2` §5、`Demystifying Frontend Bugs` (2026)；`Transform Dialect` §2.1/§3.3；TVM `#17439`、`#20972`、`#20418`；**本机实测 `P2`/`P3`**。 |
| **I12. 控制流发散下的 Barrier 死锁与跨 Proxy 非对称可见性** | Triton GPU 后端在 `Membar` 与单向 `ProxyFenceInsertion` 上屡现漏同步/死锁，需靠运行时 `ConSan` 事后兜底。 | `gpu.barrier` 放在 thread-dependent `scf.if` 内经 `--convert-gpu-to-nvvm` **`rc=0` 静默落成 `nvvm.barrier`**（必死锁）；无跨 proxy fence 检查。 | `if tx == 0: T.tvm_storage_sync("shared")` 经 `verify_gpu_code` **静默返回 `True`**；复杂 `T.where` 下 `ThreadSync` 历来是死锁高发区。 | `Triton #12339`、`#12170`、`Twill` §6.1、`CUTLASS #3721`、`FA3 #3193`；**本机实测 `MLIR 12a`、`TVM 12a`**。 |
| **I13. 跨层/跨方言契约丢失与 UB 语义漂移** | Python Eager → Dynamo → AOTAutograd → Inductor → Triton/C++ 五层漂移，静默输出错占高优 issue **19.2%**。 | `tensor` → `linalg` → `bufferization` → `memref` → `scf` → `llvm` 缺统一可执行形式语义，上游非 UB 假设在降级中丢失或与 `ub.poison` 错配。 | Relay/Relax ↔ TensorIR ↔ LLVM/CUDA 边界转换 bug 占 `NNSmith` 总发现量的 **32%**，优化 pass 交互占 **60%**。 | `DESIL` (23 静默错编)、`Ratte`、`MLIR-TV`、`NNSmith`、`AlignGuard`、`Demystifying Frontend Bugs`。 |

---

## 4. 本机新增实测探针关键输出摘录（I7–I12）

全部探针脚本保存于本地 scratch 目录（`probe_mlir_ext.py`、`probe_tvm_ext.py`、`probe_pytorch.py`、`probe_pytorch_ext.py`），以下为原样运行输出节选：

### 4.1 PyTorch `2.12.0+cpu`（TorchDynamo + TorchInductor）实测

1. **`P1` 部分重叠原地改写（Eager 拦截 vs Inductor 静默通过）**：对 `x[1:].add_(x[:-1])`（`x = [1, 2, 3, 4, 5]`）：
   ```text
   eager RAISED: RuntimeError unsupported operation: some elements of the input tensor and the written-to tensor refer to a single memory location. Please clone() the tensor before performing the operation.
   inductor: [1.0, 3.0, 5.0, 7.0, 9.0]
   ```
   AOTAutograd 函数化把原地 `add_` 改写为异地 `add` + 拷贝，直接静默擦除了 Eager 的重叠安全检查。
2. **`P4` 未声明修改的 `custom_op`（真实静默错编）**：`@torch.library.custom_op("probe::bad_inc", mutates_args=())` 内部执行 `x.add_(1.0)` 并返回 `x * 2.0`，调用 `y = x + 0.0; z = bad_inc(y); return y + z`：
   ```text
   eager:    [6.0, 9.0, 12.0]
   inductor: [5.0, 8.0, 11.0] match= False
   ```
   PyTorch 不校验 `mutates_args` 注解与算子体的一致性，Inductor 信任空注解并把 `y` 融合回修改前的旧值 `x`。
3. **`P2` 数据相关 unbacked `SymInt`（无法加 guard）**：开启 `capture_dynamic_output_shape_ops=True` 后对 `idx = torch.nonzero(x > 0); if idx.shape[0] > 2:` 全图编译：
   ```text
   RAISED: UserError
     Consider annotating your code using torch._check*(). Could not guard on data-dependent expression u0 > 2 (unhinted: u0 > 2).  (Size-like symbols: u0)
   ```
4. **`P3` `dynamic=True` 下的 `0/1` 特化与 stride 重编译抖动**：对 `lambda x: x * 2.0 + 1.0` 依次输入不同形状/布局：
   ```text
   (4,6) contig         -> recompiled=True  (frames=1)
   (8,10) contig        -> recompiled=False (frames=1)
   (1,10) dim=1         -> recompiled=True  (frames=2)   # 0/1 特化守卫失效
   (0,10) dim=0         -> recompiled=True  (frames=3)   # 0/1 特化守卫失效
   (8,10) stride(1,8)   -> recompiled=True  (frames=4)   # stride 守卫失效
   ```
   此外若首次输入为方阵 `(4, 4)`，连 `(8, 6)` 也会因相等维统一守卫 `s0 == s1` 触发额外重编译。

### 4.2 TVM `0.27.0.post1` 实测

1. **`8a` 动态 `K=0` 矩阵乘返回未初始化垃圾（现场复现 TVM `#19578`）**：
   ```text
   Input C was filled with 999.0; matmul(4x0, 0x4) mathematical result = 0.0
   Actual TVM output C[0]: [999. 999. 999. 999.]
   ```
   因 `with T.init(): C[vi, vj] = 0.0` 嵌在 `for k in range(K)` 内部，当 `K=0` 时循环体执行 0 次，直接暴露未初始化内存。
2. **`7a` 参数别名静默毁数据**：`rev_copy(buf, buf)`（`B[i] = A[7 - i]`）在 `[0..7]` 上无任何告警直接算出 `[7, 6, 5, 4, 4, 5, 6, 7]`。
3. **`12a` 发散分支 barrier 通过 GPU 检查**：`if tx == 0: T.tvm_storage_sync("shared")` 经 `s_tir.analysis.verify_gpu_code` 返回 **`True`**。

### 4.3 MLIR `23.1.5` 实测

1. **`7a` 别名 `linalg.generic` 静默降级**：`ins(%buf) outs(%buf)` 配合反向 map `(7 - d0) -> d0` 经 `--convert-linalg-to-loops` 返回 `rc=0`，直接发射边读边覆写的破坏性循环。
2. **`8a` `K=0` 未初始化 `tensor.empty` 静默通过**：`linalg.matmul` on `tensor<4x0xf32>, tensor<0x4xf32>` 写入 `tensor.empty()`，经 `--one-shot-bufferize --convert-linalg-to-loops` 返回 `rc=0`，生成 `memref.alloc()` + `scf.for %arg4 = %c0 to %c0` 直接返回未初始化堆内存。
3. **`12a` 发散分支 `gpu.barrier` 静默落成必死锁 NVVM**：`scf.if (%tid == 0) { gpu.barrier }` 经 `--convert-gpu-to-nvvm` 返回 `rc=0`，产出 `scf.if %3 { nvvm.barrier }`。

---

## 5. 对 MimIR `SchedTree` AM + Ghost State 的设计反哺与边界划定

将 I1–I13 按“由哪一层负责守住”分类，既能明确 AM + Ghost State 的真正甜区，也能避免过度宣称：

| 防线层级 | 覆盖的不变式 | 具体机制与诚实边界 |
| :--- | :--- | :--- |
| **第一道：AM + Ghost State 正向推演（核心优势）** | **I1、I2、I3、I4、I5、I6、I8、I11**（8 类） | 沿着 `SchedTree` 词法与执行结构单次正向推进 `(size, cap, dyn, unit, prod, fresh/whole, mem_live, async_ring)`，并在 PE 展开期用 `refly.check` 当场拒斥。<br>特别地，**I8（空域初始化）**因输出初始化由 `fresh` 与外层 `fill` 显式控制而不藏在 `k == 0` 里得以自然避免；**I11（pass 顺序/悬空句柄）**因单次 PE 展开不改写已有循环 AST 而彻底消除。 |
| **第二道：MimIR 类型系统 + 线性内存令牌 `mem.M` + 显式代数参数** | **I7、I10、I12**（3 类） | **I7**：内部临时槽位由词法作用域独占分配，显式线程化 `mem.M` 消除隐式副作用重排；但**外部函数入口指针是否别名**仍需 ABI 契约（如 `noalias` 断言），不能靠内部 AM 凭空推断。<br>**I10**：把 `(zero, merge)` 作为一等规约参数，可强制 padding 值与单位元一致；但 IEEE-754 浮点非结合律与 `NaN` 传播仍需显式 fast-math 语义开关。<br>**I12**：结构化线程层级与角色分工（`Par`/warp-specialized roles）可防止在发散线程分支插 barrier，跨 proxy fence 需纳入 GPU AM 协议状态机。 |
| **第三道：必须交由外部验证或前端契约兜底（AM 非万能）** | **I9、I13**（2 类） | **I9**：低层 LLVM/PTX 代码生成阶段的位宽截断与有符号溢出仍需后端翻译验证（如 Alive2 / Lean-MLIR 路线）。<br>**I13**：若从 PyTorch 等动态前端导入，Python 动态语义/guard 捕获阶段的语义漂移仍属于前端导出问题；且对任意参数规模的 GPU 异步协议活性，除具体实例 PE 展开检查外仍需符号级 Lean 证明或 SMT 辅助。 |

---

## 6. 新增参考文献索引（与主文档互补）

1. Seongwon Bang, Seunghyeon Nam, Inwhan Chun, Ho Young Jhoo, and Juneyoung Lee. *SMT-Based Translation Validation for Machine Learning Compiler* (MLIR-TV). **CAV 2022**.
2. Haoyu Wang, Junjie Chen, Chuyue Xie, Shuang Liu, Zan Wang, Qingchao Shen, and Yingquan Zhao. *MLIRSmith: Random Program Generation for Fuzzing MLIR Compiler Infrastructure*. **ASE 2023**.
3. Chenyao Suo, Junjie Chen, Shuang Liu, Jiajun Jiang, Yingquan Zhao, and Jianrong Wang. *Fuzzing MLIR Compiler Infrastructure via Operation Dependency Analysis* (MLIRod). **ISSTA 2024**, pp. 1287–1299. DOI: `10.1145/3650212.3680360`.
4. Pingshi Yu, Nicolas Wu, and Alastair F. Donaldson. *Ratte: Fuzzing for Miscompilations in Multi-Level Compilers Using Composable Semantics*. **ASPLOS 2025**.
5. Chenyao Suo, Jianrong Wang, Yongjia Wang, Jiajun Jiang, Qingchao Shen, and Junjie Chen. *DESIL: Detecting Silent Bugs in MLIR Compiler Infrastructure*. **OOPSLA 2025**, Article 383. arXiv: `2504.01379`, DOI: `10.1145/3763161`.
6. Qingchao Shen, Haoyang Ma, Junjie Chen, Yongqiang Tian, Shing-Chi Cheung, and Xiang Chen. *A Comprehensive Study of Deep Learning Compiler Bugs*. **ESEC/FSE 2021**.
7. Julie L. Newcomb, Andrew Adams, Steven Johnson, Rastislav Bodík, and Shoaib Kamil. *Verifying and Improving Halide's Term Rewriting System with Program Synthesis*. **OOPSLA 2020**.
8. Jiawei Liu, Yuxiang Wei, Sen Yang, Yinlin Deng, and Lingming Zhang. *Coverage-Guided Tensor Compiler Fuzzing with Joint IR-Pass Mutation* (Tzer). **OOPSLA 2022**.
9. Jiawei Liu, Jinkun Lin, Fabian Ruffy, Cheng Tan, Jinyang Li, Aurojit Panda, and Lingming Zhang. *NNSmith: Generating Diverse and Valid Test Cases for Deep Learning Compilers*. **ASPLOS 2023**.
10. Haoyang Ma, Qingchao Shen, Yongqiang Tian, Junjie Chen, and Shing-Chi Cheung. *Fuzzing Deep Learning Compilers with HirGen*. **ISSTA 2023**.
11. Chenyuan Yang, Yinlin Deng, Jiayi Yao, Yuxing Tu, Hanchi Li, and Lingming Zhang. *WhiteFox: White-Box Compiler Fuzzing Empowered by Large Language Models*. **OOPSLA 2024**.
12. Meiziniu Li, Dongze Li, Jianmeng Liu, and Shing-Chi Cheung. *Demystifying the Silence of Correctness Bugs in PyTorch Compiler* (AlignGuard). arXiv: `2604.08720` (2026).
13. Xinyi Yuan, Wei Chen, Jinyi Liu, Pengyu Chen, Jun Wei, Guoquan Wu, Jiaxin Zhu, and Tao Huang. *Demystifying Deep Learning Compiler Frontend Bugs: An LLM-Aided Empirical Study*. arXiv: `2607.25651` (2026).
14. Jai Arora, Sirui Lu, Devansh Jain, Tianfan Xu, Farzin Houshmand, Phitchaya Mangpo Phothilimthana, Mohsen Lesani, Praveen Narayanan, Karthik Srinivasa Murthy, Rastislav Bodik, Amit Sabne, and Charith Mendis. *TensorRight: Automated Verification of Tensor Graph Rewrites*. **POPL 2025**.
15. Yuka Ikarashi et al. *Exocompilation for Productive Programming of Hardware Accelerators* (Exo, **PLDI 2022**) & *Exo 2: Growing a Scheduling Language* (**ASPLOS 2025**).
16. Siddharth Bhat, Alex Keizer, Chris Hughes, Andrés Goens, and Tobias Grosser. *Verifying Peephole Rewriting in SSA Compiler IRs* (Lean-MLIR). **ITP 2024**.
17. Ben Limpanukorn, Jiyuan Wang, Hong Jin Kang, Eric Zitong Zhou, and Miryung Kim. *SynthFuzz: Combining Parameterized Fuzzing with Custom Mutators for MLIR*. **ICSE 2025**.
18. Rupanshu Soi, Rohan Yadav, Fredrik Kjolstad, Alex Aiken, Maryam Mehri Dehnavi, Michael Garland, and Michael Bauer. *Twill* (arXiv: `2512.18134`, 2025) & Triton ConSan (`lib/Dialect/TritonInstrument/Transforms/ConcurrencySanitizer.cpp`).
