# PSMT2D-MGOpt

[English](README.md) | 简体中文 | [复现清单 (REPRODUCIBILITY_MANIFEST.md)](REPRODUCIBILITY_MANIFEST.md)

基于非结构三角网格、支持二维起伏地形的大地电磁（MT）反演软件，采用 $C^1$ Powell-Sabin 样条电导率参数化、混合阶 $P_2/P_4$ 有限元正演与完全多重网格嵌套 MG/Opt（FMG-Nested-MG/Opt）反演算法。

## 目录与模块结构

- `psmt2d_fwd/`：C++14 共享库（`libpsmt2d_fwd`），实现混合阶 $P_2/P_4$ 有限元正演、100 点复合子三角形数值积分、TE（全内点）与 TM（仅地下内点）解耦复对称稀疏求解、离散伴随（$J^\top v$）及频率筛选切线性算子（$J v$）。稠密单元矩阵运算使用 Eigen，稀疏线性求解采用可插拔 `ISparseSolverBackend` 后端（原生 `arm64`/Linux 默认 SuiteSparse UMFPACK，可选 MUMPS 或 Intel oneMKL PARDISO，内置 Eigen `SparseLU` 兜底）。
  - `include/psmt2d/psmt2d_c_api.h`：公共 `mt2d_*` C ABI 接口（会话生命周期、内存直传电导率、正演、伴随与 JVP）。
  - `include/psmt2d/sparse_solver_backend.hpp` 与 `src/sparse_solver_*.cpp`：可插拔稀疏直接求解后端（UMFPACK、MUMPS、MKL PARDISO、Eigen `SparseLU`）。
  - `include/psmt2d/fem_basis.hpp`：$P_2/P_4$ 参考单元形函数、一维层状半空间边界场与 Eigen GEMM 封装。
  - `include/psmt2d/solver_session.hpp`：`SolverSession` 会话状态与积分点正演场缓存结构。
  - `src/mesh_and_material.cpp`：内存直传与 SIGQ2/SACC2 物性加载、混合阶 $P_2/P_4$ 自由度编号、主从边约束、CSR 稀疏图与单元矩阵预计算。
  - `src/forward_solve.cpp`：TE/TM 稀疏刚度阵组装、跨频点并行直接求解与测站响应提取。
  - `src/adjoint_tangent.cpp`：1 GB 惰性正演场缓存、仅地下单元离散伴随（$J^\top v$）与频率重要性筛选切线性（$J v$）。
  - `src/c_api.cpp`：薄层 `extern "C"` 桥接接口，直接委托给 `SolverSession`。
- `inv2d/`：C++14 反演核心库与命令行程序（`inv2d`、`inv2d_synth`、`inv2d_imprint`、`inv2d_unit_tests`、`inv2d_regularization_unit`），实现 Powell-Sabin $C^1$ 插值与全域/测区正则化、精确双网格延拓/伴随限制、自动 $\lambda_0$ 标定与嵌套 MG/Opt 高斯-牛顿-CG 优化。
  - `src/nested_mgopt_invert.cpp`：三阶段 FMG-Nested-MG/Opt 主驱动（阶段 1 粗网 FMG 热启动含 1-DOF 背景预对齐与 Rayleigh 商 $\lambda_0$ 标定、阶段 2 细网验真与 $\tau_c$ 校正 V-cycle 并于阶段 2→3 直接复用细网格会话、阶段 3 细网 GNCG 精修，另含默认关闭的可选可行域最小构造 KKT 抛光）。
  - `src/nested_mgopt_utils.cpp` 与 `include/inv2d/nested_mgopt_detail.hpp`：地下子网提取、精确 Powell-Sabin 延拓/伴随限制、无矩阵预条件 GNCG 内层求解器与结果输出。
  - `src/forward.cpp`、`src/forward_session.cpp`、`src/forward_gradients.cpp` 与 `include/inv2d/forward_internal.hpp`：正演库封装、保因子会话 `HP3DataSession` 管理及多参数化梯度接口。
  - `src/invert.cpp`、`src/invert_io.cpp`、`src/invert_policy.cpp`、`src/invert_postfit.cpp` 与 `include/inv2d/invert_detail.hpp`：单网格反演驱动、辅助线性代数与输出读写、正则化冷却/收敛停滞检测策略及约束后处理平滑模块（`inv2d/src/` 中其余实验/扩展参数化源码仅供单网格研究扩展，默认 `nested_mgopt 1` 的 Powell-Sabin GNCG 流程不会调用）。
- `examples/`：论文全部 6 个基准算例（`m1_commemi2d1`、`m2_threeblock`、`m3_dipping`、`m4_continuous`、`m5_topography`、`coprod2`）的输入网格、观测数据、控制文件及统一运行脚本 `run_case.sh`，另含 M4 纯细消融控制文件 `m4_continuous/run_fine_only.ctl`、M5 平地表对照控制文件 `m5_topography/run_flat.ctl` 与内置 COPROD2 参考模型（`coprod2/reference_models/`）。
- `scripts/`：结果自动校验与剖面绘图脚本（`check_run.py`）、按键校验的离线 $L_2$/Huber RMS 与同网格 ROI 评分脚本（`score_common_working_points.py`）、Triangle/Gmsh 通用网格转换脚本（`convert_mesh_to_inv2d.py`）、原生 $C^1$ PS 样条与 P1 基准指标核对脚本（`compute_benchmark_metrics.py`）、二维地形正演核验脚本（含独立 SciPy $P_2$ TE+TM，`verify_topo_accuracy.py`）、M5 地形构建脚本（`build_and_verify_m5_topo.py`）、$P_4$ 积分对齐/PS 正则化/真实 C ABI 伴随内积核验脚本（`verify_quadrature_and_adjoint.py`）、非理想 R1-R4 扰动生成与运行脚本（`run_ood_perturbations.py`）、SimPEG 基准参考脚本（`run_simpeg_benchmarks.py`）、COPROD2 电导后处理脚本（`compute_coprod2_conductance.py`）及 Python 依赖清单（`requirements.txt`）。
- `REPRODUCIBILITY_MANIFEST.md`：完整复现清单，含基准与电子补充材料表 S8 消融命令、内置参考模型校验和、第 5.1 节校验指标、电子补充材料表 S7 网格与扰动配方、SimPEG 基线环境及 COPROD2 单站 EDI 转换样例。

## 环境依赖与平台支持

- **操作系统与 CPU 架构**：POSIX Linux、macOS（原生 `arm64` Apple Silicon 或 `x86_64`）或 Windows WSL2（不支持原生 Windows MSVC，CMake 会显式拒绝）。在 Apple Silicon macOS 上，采用 SuiteSparse UMFPACK 或 MUMPS 的原生 `arm64` 构建无需 Rosetta 2；`x86_64` 构建配合 Intel oneMKL PARDISO 仍支持 Intel Linux/macOS 及 Rosetta 2 环境。
- **内存要求**：$\le 20$ 频点需 $\ge 4\,\mathrm{GiB}$ 内存（M1/M4/M5 峰值 RSS $1.4\text{--}3.1\,\mathrm{GiB}$）；$\ge 25$ 频点宽频剖面建议 $\ge 8\,\mathrm{GiB}$（COPROD2/M2 在 8–12 线程下峰值 RSS $3.6\text{--}6.3\,\mathrm{GiB}$）。
- **C++14 编译器**：GCC >= 7、Clang >= 10 或 AppleClang。
- **CMake**：>= 3.20。
- **Eigen**：仅头文件 >= 3.4（工作站验证 **Eigen 5.0.1**，Linux CI 验证 **3.4.0**，MPL-2.0）。
- **稀疏直接线性求解后端**（通过 `ISparseSolverBackend` 统一抽象；CMake 在 macOS 上自动校验目标架构并防范双份 `libomp.dylib` 冲突）：
  - **SuiteSparse UMFPACK**（`libumfpack`，原生 `arm64` 及无 MKL 的 Linux 环境下默认开源后端；开启 `UMFPACK_STRATEGY_SYMMETRIC` 后在 Apple Silicon 上速度最快）。
  - **Intel oneAPI MKL PARDISO**（`libmkl_rt`，`x86_64` 平台可选，复对称 `mtype = 6`）。
  - **MUMPS**（`libzmumps_seq`，可选复对称 `SYM = 2` 配合 METIS 排序，峰值 RSS 最低）。
  - **Eigen `SparseLU`**：始终可用的纯头文件兜底后端，无需任何外部求解库。
- **Python 3**：
  - 自动结果验收（不带 `--plot` 的 `scripts/check_run.py`）：仅需 Python 3 标准库。
  - 剖面绘图（`scripts/check_run.py --plot`）：`numpy`、`matplotlib`。
  - 非理想扰动生成（`scripts/run_ood_perturbations.py`）、积分/伴随核验（`scripts/verify_quadrature_and_adjoint.py`）与纯数据拟合评分（不带 `--mesh`/`--simpeg-mesh` 的 `scripts/score_common_working_points.py`）：仅需 `numpy`（启用 ROI 粗糙度/RMSE 评分时额外需 `matplotlib`、`scipy`、`discretize`）。
  - COPROD2 电导后处理（`scripts/compute_coprod2_conductance.py`）：执行 `pip install -r scripts/requirements.txt`（`numpy>=2.0`、`scipy>=1.10`、`matplotlib>=3.7`、`discretize>=0.12`）。
  - 可选 SimPEG 参考运行（`scripts/run_simpeg_benchmarks.py`）：额外需 `simpeg>=0.25` 与 `pymatsolver>=0.4`。
  - 可选地形网格重生成与跨求解器精度核实（`scripts/build_and_verify_m5_topo.py`、`scripts/verify_topo_accuracy.py`）：额外需 `triangle`（直接运行仓库内全部 6 套基准算例无需安装）。

## 编译方式

原生 `arm64` macOS（Apple Silicon，零参数自动探测会在已安装 SuiteSparse 时默认选择 UMFPACK，例如 `brew install suite-sparse eigen`）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

原生 `arm64` macOS 或 Linux 配合 MUMPS（`SYM = 2` 低内存后端）：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DMUMPS_ROOT=/path/to/mumps -DPSMT2D_DEFAULT_SOLVER=mumps
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

Linux `x86_64` 或 macOS `x86_64` 配合 Intel oneMKL PARDISO：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMKL_ROOT=/path/to/mkl
# 在 Apple Silicon 上通过 Rosetta 2 编译 x86_64 时，附加：-DCMAKE_OSX_ARCHITECTURES=x86_64
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

## 运行基准算例

通过 `examples/run_case.sh` 默认在严格单核串行模式（`OMP_NUM_THREADS=1`、`MKL_NUM_THREADS=1`、`MKL_THREADING_LAYER=SEQUENTIAL`、`PSMT2D_FREQ_THREADS=1`）下执行以保证基准计时可比性。如需开启跨频点多线程并行（覆盖正演 `phase=23`、伴随回代 `phase=33` 与切线性 JVP 回代 `phase=33`），可传入 `--threads N`（或 `--threads auto`，或设置环境变量 `PSMT2D_FREQ_THREADS=N`）：

```bash
# 严格单核串行基准运行
./examples/run_case.sh m1_commemi2d1

# 验收并归档串行输出后再运行 8 线程并行对比
python3 scripts/check_run.py m1_commemi2d1
mv examples/m1_commemi2d1/out examples/m1_commemi2d1/out_t1

# 跨频点多线程并行运行（v3.2 原生 arm64 UMFPACK，8 线程：M1 端到端 4.18x / 频点核 5.50x；
# M5 地形 4.68x，COPROD2 原始 4.44x，M2 4.46x；12-13 线程达 4.53x-5.41x）
./examples/run_case.sh m1_commemi2d1 --threads 8
python3 scripts/check_run.py m1_commemi2d1
```

内置默认算例一览（`python3 scripts/check_run.py <case>` 校验 `v3.2` 默认配置）：

| 算例 | 说明 | 细 / 粗地下顶点（含空气总顶点数） | 预期最终 RMS | 预期 $\Phi_m$ | 细 / 粗正演次数 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `m1_commemi2d1` | COMMEMI 2D-1 低阻棱柱模型 | 7,053 / 1,385（12,283 / 1,988） | 0.9670 | 63.08 | 8 / 19 |
| `m2_threeblock` | 经典三块体模型 | 8,113 / 1,473（13,358 / 1,622） | 0.7559 | 37.95 | 6 / 17 |
| `m3_dipping` | 倾斜低阻断层模型 | 4,957 / 578（5,177 / 666） | 0.9912 | 646.40 | 44 / 36 |
| `m4_continuous` | 光滑连续梯度介质模型 | 4,957 / 578（5,177 / 666） | 1.0170 | 74.28 | 32 / 22 |
| `m5_topography` | 1.2 km 山脊-河谷二维地形模型 | 4,874 / 586（5,133 / 679） | 0.9901 | 120.11 | 21 / 15 |
| `coprod2` | COPROD2 实测剖面（萨斯喀彻温） | 7,434 / 1,994（8,164 / 2,364） | 1.4407 | 4,029.64 | 37 / 35 |

绘制反演电阻率剖面：

```bash
python3 scripts/check_run.py m1_commemi2d1 --plot examples/m1_commemi2d1/out/section.png
```

设置 `PSMT2D_PROFILE=1` 可向 `stderr` 输出低开销分内核耗时汇总（`io`、`mat`、`asm`、`p11`、`p23`、`adj_back`、`adj_elem`、`jvp_elem`、`jvp_back`）。

## 自定义二维剖面输入模板

若需反演自定义二维 MT 剖面，仅需准备以下三类纯文本文件（完整样例参见 `examples/` 任意算例目录）：

1. **非结构三角网格文件（`fine.mesh` 与 `coarse.mesh`，`# inv2d mesh 1` 格式）**——亦可用 `python3 scripts/convert_mesh_to_inv2d.py` 直接转换 Triangle `.node/.ele` 或 Gmsh `.msh`（v2/v4）网格：
   - 第 1 行：`# inv2d mesh 1`
   - 第 2 行：`<顶点数> <三角形数> <测点数>`
   - 随后 `<顶点数>` 行：`<y_m> <z_m> <rho_ohm_m>`（横向距离 $y$ 单位米；深度 $z$ 向下为正、空气为负；空气顶点填 `1e6` $\Omega\cdot\mathrm{m}$，地下顶点填初始电阻率）
   - 随后 `<三角形数>` 行：`<v0> <v1> <v2> <region_attr>`（0 基顶点索引；`region_attr` 必须严格取 `-1` [空气] 或 `1` [地下]，由 `inv2d/src/meshio.cpp` 强校验）
   - 最后 `<测点数>` 行：各内部地表 MT 测点的 0 基顶点索引（须位于地空分界面上，且测点附近局部展平以保证 TM 法向导数适定）

   ```text
   # inv2d mesh 1
   7 6 1
   -1.0e5 -3.0e4 1.0e6
    1.0e5 -3.0e4 1.0e6
   -1.0e5  0.0e0 1.0e2
    0.0e0  0.0e0 1.0e2
    1.0e5  0.0e0 1.0e2
   -1.0e5  1.0e5 1.0e2
    1.0e5  1.0e5 1.0e2
   0 2 3 -1
   0 3 1 -1
   1 3 4 -1
   2 5 3  1
   5 6 3  1
   3 6 4  1
   3
   ```

2. **ModEM 格式观测数据文件（`obs.dat`）**：
   - 6 行标准 ModEM 文件头后接空格分隔数据行：`<周期_s> <测点ID> <lat> <lon> <y_m> <x_m> <z_m> <分量> <观测值> <标准差>`，分量支持 `RHOXY`、`PHSXY`、`RHOYX`、`PHSYX`（视电阻率单位 $\Omega\cdot\mathrm{m}$，相位单位度，折算至 TE $\in [0^\circ, 180^\circ)$、TM $\in (-180^\circ, 0^\circ]$）。

   ```text
   > Off_Diagonal_Rho_Phase
   > exp(+iwt)
   > ohm-m
   > 0.0
   > 0.0 0.0
   > 4 31
   1.000000e+01 s0 0 0 -4.000000e+03 0 0 RHOXY 3.742190e+01 1.871095e+00
   1.000000e+01 s0 0 0 -4.000000e+03 0 0 PHSXY 4.436912e+01 2.900000e+00
   ```

3. **反演控制文件（`run.ctl`）**：

   ```text
   data obs.dat
   mesh fine.mesh
   coarse_mesh coarse.mesh
   output out
   forward_discretization hp3
   nested_mgopt 1
   adaptive 1
   model smooth
   algorithm gncg       # nested_mgopt 1 实际运行无矩阵 GNCG（保留 lbfgs 兼容别名，亦可省略）
   lambda0 auto
   rms_target 1.0
   max_iter 20          # 可选：含噪实测数据可调大（如 100）
   # regularization_domain survey  # 可选：将模型小度项限定于测区范围（默认 global）
   # huber_delta 1.5    # 可选：启用 Huber IRLS（iteration.txt/mgopt_state.json 记 RMS_eff；rms.txt 记 L2 RMS）
   # lambda_min 1e-5    # 可选：正则化冷却下限（高噪数据可适当提高）
   # side_sigma 0.01    # 可选：外边界 1D 背景电导率，单位 S/m（默认 0.01；背景偏离 100 Ω·m 时建议同步调整）
   # reference prior.mesh  # 可选：与 fine.mesh 顶点匹配的显式先验参考网格
   ```

运行命令（若未设置 `INV2D_MT2D_LIB`，`inv2d` 将自动按可执行文件相对路径定位 `libpsmt2d_fwd`）：

```bash
# Linux 下使用 libpsmt2d_fwd.so，macOS 下使用 libpsmt2d_fwd.dylib
INV2D_MT2D_LIB=/path/to/build/psmt2d_fwd/libpsmt2d_fwd.so \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL \
PSMT2D_FREQ_THREADS=8 \
/path/to/build/inv2d/inv2d run.ctl
```

## 同程序消融开关（电子补充材料表 S8）

以下可选环境变量用于复现电子补充材料表 S8（正文第 5.5 节）的同程序消融对比（默认均关闭）；校验消融结果时向 `scripts/check_run.py` 传入 `--ablation <mode>`：

```bash
# M4 纯细网格单层 GNCG（使用表 S8 同款 max_iter 30 控制文件 run_fine_only.ctl）
PSMT2D_SKIP_COARSE=1 ./examples/run_case.sh m4_continuous --ctl run_fine_only.ctl
python3 scripts/check_run.py m4_continuous --ablation fine_only

# M4 全频点 JVP 对照（全部 20 频点）
PSMT2D_FULL_FREQ=1 ./examples/run_case.sh m4_continuous
python3 scripts/check_run.py m4_continuous --ablation full_freq

# COPROD2 纯细网格单层 GNCG
PSMT2D_SKIP_COARSE=1 ./examples/run_case.sh coprod2
python3 scripts/check_run.py coprod2 --ablation fine_only

# COPROD2 粗网 FMG 直入细网 GNCG（跳过阶段 2 MG/Opt V 循环）
PSMT2D_SKIP_VCYCLE=1 ./examples/run_case.sh coprod2
python3 scripts/check_run.py coprod2 --ablation skip_vcycle

# COPROD2 全频点 JVP 对照（全部 29 频点）
PSMT2D_FULL_FREQ=1 ./examples/run_case.sh coprod2
python3 scripts/check_run.py coprod2 --ablation full_freq
```

## 非理想扰动、SimPEG 对照与数值核验脚本

- **非理想 R1-R4 测试（电子补充材料表 S6-S7）**：
  ```bash
  python3 scripts/run_ood_perturbations.py --out-root /tmp/psmt2d_ood --prepare-only
  python3 scripts/run_ood_perturbations.py --out-root /tmp/psmt2d_ood --cases R2b R3b --threads 8
  ```
- **$P_4$ 积分对齐、PS 正则化与 C ABI 伴随核验（第 5.1 节 / 表 S1）**：
  ```bash
  # 可直接校验内置 COPROD2 非均匀参考模型，或先运行 ./examples/run_case.sh m1_commemi2d1
  python3 scripts/verify_quadrature_and_adjoint.py --mesh examples/coprod2/reference_models/ours_model.mesh
  python3 scripts/verify_quadrature_and_adjoint.py --cases m1_commemi2d1 m4_continuous
  ```
- **SimPEG 基准对照运行（第 5.1 节 / 表 S7）**：
  ```bash
  python3 scripts/run_simpeg_benchmarks.py --verify-meshes
  python3 scripts/run_simpeg_benchmarks.py --case m1_commemi2d1 --out-dir /tmp/simpeg_m1
  ```
- **按键校验离线 RMS 与 ROI 评分（`scripts/score_common_working_points.py`）**：
  ```bash
  python3 scripts/score_common_working_points.py --self-test
  python3 scripts/score_common_working_points.py --obs examples/m1_commemi2d1/obs.dat --pred examples/m1_commemi2d1/out/predicted.dat --strict-order
  ```
- **COPROD2 电导后处理（第 5.4 节 / 表 S10）**：
  ```bash
  python3 scripts/compute_coprod2_conductance.py
  ```

## 已验证的构建与基准环境

- **工作站**：Apple M5 Pro（18 核 ARM64 CPU，48 GB 内存），macOS 27.0.1
- **PSMT2D-MGOpt 二进制（`v3.2`）**：原生 `arm64` Mach-O 可执行文件（AppleClang 21.0.0、CMake 4.0.2、**Eigen 5.0.1**、**SuiteSparse UMFPACK 7.12.2** `UMFPACK_STRATEGY_SYMMETRIC` 并内置 Eigen `SparseLU` 兜底，无需 Rosetta 2 转译；仍兼容可选 MUMPS 与 Intel oneMKL PARDISO 后端）
- **SimPEG 基线与后处理**：原生 `arm64` Python 3.13.12、NumPy 2.4.6、SciPy 1.17.1、Matplotlib 3.10.8、`discretize` 0.12.0、SimPEG 0.25.2、`pymatsolver` 0.4.0（`RobustMumps`）

完整校验和、验收容差与算例来源说明见 [REPRODUCIBILITY_MANIFEST.md](REPRODUCIBILITY_MANIFEST.md)。

## C ABI、并发边界与许可协议

- **C ABI**：`psmt2d_fwd` 导出 14 个 `mt2d_*` 符号（`psmt2d_fwd/include/psmt2d/psmt2d_c_api.h`），具备顶层异常转状态码保护（含跨频点并行工作线程的 `std::exception_ptr` 捕获与主线程重抛），作用于单进程常驻求解器上下文（`inv2d` 在 Linux/macOS 上经 POSIX `dlopen` 加载；单进程内不支持多反演实例并发重入，多进程并发运行时需分别指定独立 `MT2D_OUT_DIR`）。
- **许可协议**：版权归王培杰等（2026）所有，采用 GNU 宽通用公共许可证第 3 版或更高版本（`LGPL-3.0-or-later`，见 `LICENSE` 与 `COPYING`），并附带正式的 **GPL-3.0 第 7 条 Intel oneAPI MKL 链接例外**（`LICENSE_MKL_EXCEPTION` 与 `psmt2d_fwd/LICENSE_MKL_EXCEPTION`），明确允许将本软件与闭源免费分发的 Intel oneAPI MKL（`libmkl_rt`）运行库链接及再分发。
- **联系方式**：严良俊（`yljemlab@163.com`，通讯作者）与王培杰（`wangpj@yangtzeu.edu.cn`，软件维护），油气资源教育部重点实验室（长江大学），武汉 430100。
