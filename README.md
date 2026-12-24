# Triton-CPU：面向 CPU 后端的 Triton 编译器与算子优化工程

本项目是基于 [OpenAI Triton](https://github.com/triton-lang/triton) 与 MLIR（`triton-shared`）构建的 **CPU 后端深度学习算子编译器与性能优化工程**，重点面向 **ARM64 / AArch64（支持 SVE / SME / ArmPL）** 及通用多核 CPU 平台。

项目的核心目标是打破 Triton 算子对 GPU 硬件的强依赖，使原本面向 GPU 编写的 `@triton.jit` 算子（以及 [FlagGems](https://github.com/flagos-ai/FlagGems) 等大规模 PyTorch 算子库）能够经过 MLIR 多层语义重构与中端优化，高效编译并稳定运行在多核 CPU 上。

---

## 核心贡献

- **MLIR 冗余访存消除 Pass 开发**：基于 MLIR C++ 独立设计并实现 `EliminateRedundantMemrefCopy` 与 `EliminateRedundantVectorTransfers` 两个中端优化 Pass（约 1000 行 C++）。通过 `ReinterpretCast`/`SubView` 视图链分析、支配关系检查与 IR 提升（Hoisting），消除 `StructuredToMemref` 阶段多余的 `memref.alloc + copy`；结合 `ViewLikeOpInterface` 做读用户逃逸分析，消除向量化后的冗余 `vector.transfer_read/write`，并解决多类边界/掩码场景下的数值精度问题。
- **SVE 分块调优与运行时排障**：在 SVE Transform Dialect 流水线中调整二级分块策略；排查并修复 CPU C++ Launcher（CPython 扩展 + OpenMP）中 `num_threads` 元数据解析缺陷及 `testing.py` 计时 Hook 误差；建立 3~5 步 Warm-up 标准化评测规范，并构建覆盖 10 类核心算子（GEMM/BMM/Reduce/Cumsum/Transpose 等）的端到端精度与性能回归验证集（`python/tutorials/gems_kernel/`）。
- **优化效果**：在多维度矩阵乘法测评上实现 CPU 端吞吐量净提升 **80~135 GFLOPS**，测试集全部算子与 PyTorch **100% 精度对齐**。

---

## 核心功能

### 1. Triton IR 到 CPU 机器码全链路编译
通过 Triton 插件化后端机制（`triton-shared`），实现端到端的四阶段编译与执行流水线：

```text
Python @triton.jit
   │  [前端优化] 内联 / 常量折叠 / 广播重排 / CSE / LICM
   ▼
Triton IR (TTIR)
   │  [语义重构] 指针与掩码分析 / 恒真掩码折叠 / ArmPL 拦截 / 转 Linalg + Memref
   ▼
TritonShared IR
   │  [中端优化与代码生成]
   │    ├─ 冗余 memref.copy 与 vector.transfer 消除（保障 subview 边界精度）
   │    ├─ ARM SVE / SME Transform Dialect 分块、剥离、向量化与外积融合
   │    ├─ One-Shot Bufferization + LLVM IR 优化（simplifycfg / dse）
   │    └─ llc 生成目标架构机器码（.o）
   ▼
CPU 运行时（OpenMP 多核并行 + SLEEF 向量数学库 + 零拷贝指针传递）
```

### 2. 结构化访存重构与中端冗余访存消除优化
- **结构化/非结构化访存分析**：自动识别 Triton 核函数中的显式指针张量运算与掩码，将其重构为 MLIR `memref` 切片视图和 `linalg` 张量算子，使后续分块、融合与 SIMD 向量化成为可能。
- **冗余内存拷贝消除（`EliminateRedundantMemrefCopy`）**：针对 `StructuredToMemref` 与 Bufferization 阶段产生的冗余 `memref.alloc + copy` 进行视图链追踪、支配关系检查与 IR 提升（Hoisting），严格约束 `subview` 替换规则，在消除多余数据搬运的同时避免越界访问与数值清零问题。
- **冗余向量访存消除（`EliminateRedundantVectorTransfers`）**：基于 `ViewLikeOpInterface` 进行读用户逃逸分析，消除向量化链路中的冗余 `vector.transfer_read` / `vector.transfer_write` 与无效临时缓冲。

### 3. ARM64 硬件特化加速（SVE / SME + ArmPL BLAS）
- **SVE / SME 向量与矩阵加速**：针对 `aarch64` 架构构建基于 MLIR Transform Dialect 的调度流水线，支持运行时 SVE `vscale` 探测、按位宽精确匹配常规及 widening 矩阵乘、循环剥离（Peeling）与 `arm-sme-outer-product-fusion` 外积融合。
- **ArmPL BLAS 自动降级**：检测到系统环境存在 ArmPL（`libarmpl`）时，自动将 `tt.dot` 算子降级为 `cblas_sgemm` / `cblas_dgemm` / `cblas_sgemv` / `cblas_dgemv` 调用，并支持转置折叠、`beta` 原地累加与半精度上转计算。

### 4. 多核 CPU 并行运行时与算子评测生态
- **OpenMP 多核并发调度**：将 Triton 的 3D Grid 扁平化映射至 `#pragma omp parallel for`，支持通过 `num_threads` 元数据与 `OMP_NUM_THREADS` 精确控制并发线程数；直接提取 PyTorch Tensor 的 `data_ptr()` 零拷贝传入内核，并链接 `SLEEF` 提供高性能 SIMD 数学函数。
- **算子库兼容与标准化评测**：
  - 集成 **FlagGems** 算子库（覆盖 170+ PyTorch 兼容算子及 LLM 融合算子）；
  - 提供 `python/tutorials/gems_kernel/` 核心算子验证与压测套件（涵盖 `mm`、`bmm`、`addmm`、`baddbmm`、`sum`、`mean`、`cumsum`、`transpose`、`add`、`sub` 等），配合预热（Warm-up）标准化计时机制，用于精准评估纯计算吞吐（GFLOPS）与 PyTorch 数值精度对齐。

---

## 目录结构

```text
triton-cpu/
├── include/ & lib/               # Triton 核心 C++ 头文件与前端/通用 Dialect 实现
├── python/                       # Triton Python 前端、运行时与评测工具
│   └── tutorials/gems_kernel/    # 核心算子独立精度验证与性能压测脚本
├── triton-shared/                # CPU 后端编译器插件核心
│   ├── backend/                  # CPUBackend 编译流水线 (compiler.py) 与 OpenMP 运行时驱动 (driver.py)
│   ├── lib/Conversion/           # TritonToLinalg / StructuredToMemref / 冗余访存消除 / TritonToArmPL 等 Pass
│   ├── lib/Dialect/              # TritonStructured / TritonTilingExt / TPtr 等自定义 Dialect
│   └── language/cpu/             # CPU 端设备数学库接口 (libdevice / SLEEF)
├── FlagGems/                     # 集成的 Triton 通用算子库与基准测试
└── test/ & unittest/             # MLIR Lit 测试、C++ 单元测试与 Python 功能测试
```

---

## 快速使用

在完成源码编译并配置好 `TRITON_PLUGIN_DIRS`、`TRITON_SHARED_OPT_PATH` 与 `LLVM_BINARY_DIR` 后，只需在 Python 中切换 Triton 活跃驱动为 `CPUDriver` 即可在 CPU 上运行标准 Triton 算子：

```python
import triton
from triton.backends.triton_shared.driver import CPUDriver

triton.runtime.driver.set_active(CPUDriver())
```

### 常用调试与调优环境变量

| 环境变量 | 说明 |
|---|---|
| `OMP_NUM_THREADS` | 控制 CPU 运行时 OpenMP 并行执行线程数 |
| `TRITON_SHARED_FORCE_SVE_PIPELINE=1` | 强制启用 ARM SVE Transform 向量化流水线 |
| `TRITON_SHARED_FORCE_SME_PIPELINE=1` | 强制启用 ARM SME 矩阵扩展流水线 |
| `TRITON_SHARED_DUMP_PATH=<dir>` | 按核函数分目录导出各阶段 MLIR / LLVM IR 便于调试 |
| `TRITON_PRINT_COMPILE_TIME=1` | 打印各编译阶段耗时 |

---

## 致谢与开源协议

本项目基于 [OpenAI Triton](https://github.com/triton-lang/triton)（MIT License）、[microsoft/triton-shared](https://github.com/microsoft/triton-shared)（MIT License）以及 [FlagOS/FlagGems](https://github.com/flagos-ai/FlagGems)（Apache-2.0 License）构建与扩展。
