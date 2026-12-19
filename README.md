# PSMT2D-MGOpt

English | [简体中文](README_CN.md) | [Reproducibility Manifest](REPRODUCIBILITY_MANIFEST.md)

2D magnetotelluric (MT) inversion with surface topography on unstructured triangular meshes using $C^1$ Powell-Sabin spline conductivity parameterization, mixed-order $P_2/P_4$ finite elements, and full-multigrid nested MG/Opt optimization.

## Repository Layout

- `psmt2d_fwd/`: C++14 shared library (`libpsmt2d_fwd`) implementing mixed-order $P_2/P_4$ FEM forward modeling with 100-point composite sub-triangle quadrature, decoupled TE and earth-only TM complex-symmetric sparse systems, discrete adjoint ($J^\top v$), and frequency-selected tangent ($J v$) operators. Dense element contractions use Eigen; sparse linear solves use pluggable `ISparseSolverBackend` backends (SuiteSparse UMFPACK default on native `arm64`/Linux, optional MUMPS or Intel oneMKL PARDISO, built-in Eigen `SparseLU` fallback).
  - `include/psmt2d/psmt2d_c_api.h`: Public `mt2d_*` C ABI for session lifecycle, in-memory conductivity transfer, forward evaluation, adjoint, and JVP.
  - `include/psmt2d/sparse_solver_backend.hpp` & `src/sparse_solver_*.cpp`: Pluggable direct solver backends (UMFPACK, MUMPS, MKL PARDISO, Eigen `SparseLU`).
  - `include/psmt2d/fem_basis.hpp`: $P_2/P_4$ reference shape functions, 1D layered half-space boundary conditions, and Eigen GEMM wrappers.
  - `include/psmt2d/solver_session.hpp`: `SolverSession` state and quadrature-cache structures.
  - `src/mesh_and_material.cpp`: In-memory & SIGQ2/SACC2 material loading, mixed $P_2/P_4$ DOF numbering, master-slave edge constraints, CSR assembly patterns, and element matrices.
  - `src/forward_solve.cpp`: TE/TM sparse assembly, parallel per-frequency direct solves, and station response extraction.
  - `src/adjoint_tangent.cpp`: Lazy 1 GB forward-field quadrature cache, earth-only discrete adjoint ($J^\top v$), and frequency-selected JVP ($J v$).
  - `src/c_api.cpp`: Thin `extern "C"` bridge delegating to `SolverSession`.
- `inv2d/`: C++14 inversion library and CLI (`inv2d`, `inv2d_synth`, `inv2d_imprint`, `inv2d_unit_tests`, `inv2d_regularization_unit`) implementing Powell-Sabin $C^1$ interpolation and global/survey regularization, exact multilevel prolongation/restriction, automatic $\lambda_0$ scaling, and nested MG/Opt Gauss-Newton-CG optimization.
  - `src/nested_mgopt_invert.cpp`: Three-stage FMG-Nested-MG/Opt driver (Stage 1 coarse FMG warm start with 1-DOF background alignment and Rayleigh $\lambda_0$ calibration, Stage 2 fine-grid verification and $\tau_c$-corrected V-cycles with direct Stage 2→3 fine-session reuse, Stage 3 fine-grid GNCG finish, plus optional feasible minimum-structure KKT polishing disabled by default).
  - `src/nested_mgopt_utils.cpp` & `include/inv2d/nested_mgopt_detail.hpp`: Earth-only mesh extraction, exact Powell-Sabin prolongation/adjoint restriction, matrix-free preconditioned GNCG inner solver, and output writers.
  - `src/forward.cpp`, `src/forward_session.cpp`, `src/forward_gradients.cpp`, & `include/inv2d/forward_internal.hpp`: Forward-solver wrapper, retained-factor `HP3DataSession` lifecycle, and alternative parameterization gradients.
  - `src/invert.cpp`, `src/invert_io.cpp`, `src/invert_policy.cpp`, `src/invert_postfit.cpp`, & `include/inv2d/invert_detail.hpp`: Single-grid inversion driver, I/O and deflation helpers, regularization cooling/stagnation policies, and constrained post-fit refinement. (Additional experimental/legacy parameterization sources in `inv2d/src/` are retained for single-grid research extensions and are unused on the default `nested_mgopt 1` Powell-Sabin GNCG path.)
- `examples/`: Input meshes, observation files, and control files for all six benchmark cases in the manuscript (`m1_commemi2d1`, `m2_threeblock`, `m3_dipping`, `m4_continuous`, `m5_topography`, and `coprod2`), together with `run_case.sh`, `m4_continuous/run_fine_only.ctl`, `m5_topography/run_flat.ctl`, and bundled COPROD2 final models (`coprod2/reference_models/`) for conductance post-processing.
- `scripts/`: Automated verification and section plotting (`check_run.py`), key-validated offline $L_2$/Huber RMS and common-grid ROI scorer (`score_common_working_points.py`), universal Triangle/Gmsh mesh converter (`convert_mesh_to_inv2d.py`), native $C^1$ PS spline vs.\ P1 benchmark metric evaluator (`compute_benchmark_metrics.py`), 2D topography forward checks including independent SciPy $P_2$ TE+TM (`verify_topo_accuracy.py`), M5 topography builder (`build_and_verify_m5_topo.py`), $P_4$ quadrature, PS regularization, and live C ABI adjoint check (`verify_quadrature_and_adjoint.py`), non-ideal R1-R4 perturbation generator/runner (`run_ood_perturbations.py`), SimPEG reference benchmark runner (`run_simpeg_benchmarks.py`), COPROD2 conductance post-processing (`compute_coprod2_conductance.py`), and Python dependency specification (`requirements.txt`).
- `REPRODUCIBILITY_MANIFEST.md`: Full index of benchmark commands, ESM Table S8 ablation verification, bundled reference model checksums, Section 5.1 verification metrics, ESM Table S7 mesh/perturbation recipes, SimPEG baseline environment, and worked COPROD2 EDI conversion check.

## Dependencies & Platform Support

- **Operating System & CPU**: POSIX Linux, macOS (`arm64` Apple Silicon or `x86_64`), or Windows WSL2 (native Windows MSVC is unsupported and rejected by CMake). On Apple Silicon macOS, native `arm64` builds using SuiteSparse UMFPACK or MUMPS run without Rosetta 2; `x86_64` builds with Intel oneMKL PARDISO remain supported on Intel Linux/macOS and under Rosetta 2.
- **Memory**: $\ge 4\,\mathrm{GiB}$ RAM for $\le 20$ frequencies ($1.4\text{--}3.1\,\mathrm{GiB}$ peak RSS on M1/M4/M5); $\ge 8\,\mathrm{GiB}$ recommended for broadband $\ge 25$-frequency profiles ($3.6\text{--}6.3\,\mathrm{GiB}$ peak RSS at 8–12 threads on COPROD2/M2).
- **C++14 compiler**: GCC >= 7, Clang >= 10, or AppleClang.
- **CMake**: >= 3.20.
- **Eigen**: Header-only Eigen >= 3.4 (tested with **Eigen 5.0.1** on workstation and **3.4.0** in Linux CI, MPL-2.0).
- **Sparse Direct Linear Solver Backends** (pluggable via `ISparseSolverBackend`; CMake validates target architecture on macOS and guards against dual `libomp.dylib` conflicts):
  - **SuiteSparse UMFPACK** (`libumfpack`, default open-source backend on native `arm64` / Linux without MKL; fastest on Apple Silicon with `UMFPACK_STRATEGY_SYMMETRIC`).
  - **Intel oneAPI MKL PARDISO** (`libmkl_rt`, optional on `x86_64`; complex-symmetric `mtype = 6`).
  - **MUMPS** (`libzmumps_seq`, optional complex-symmetric `SYM = 2` with METIS; lowest Peak RSS profile).
  - **Eigen `SparseLU`**: Always-available header-only fallback requiring zero external solver libraries.
- **Python 3**:
  - Automated run verification (`scripts/check_run.py` without `--plot`): Python 3 standard library only.
  - Section plotting (`scripts/check_run.py --plot`): `numpy`, `matplotlib`.
  - OOD perturbation generation (`scripts/run_ood_perturbations.py`), quadrature/adjoint verification (`scripts/verify_quadrature_and_adjoint.py`), and data-misfit scoring (`scripts/score_common_working_points.py` without `--mesh`/`--simpeg-mesh`): `numpy` only (add `matplotlib`, `scipy`, `discretize` for optional ROI roughness/RMSE scoring).
  - COPROD2 conductance post-processing (`scripts/compute_coprod2_conductance.py`): `pip install -r scripts/requirements.txt` (`numpy>=2.0`, `scipy>=1.10`, `matplotlib>=3.7`, `discretize>=0.12`).
  - Optional SimPEG reference runs (`scripts/run_simpeg_benchmarks.py`): additionally requires `simpeg>=0.25` and `pymatsolver>=0.4`.
  - Optional topography mesh regeneration / cross-solver audit (`scripts/build_and_verify_m5_topo.py`, `scripts/verify_topo_accuracy.py`): additionally requires `triangle` (not needed to run the bundled benchmarks).

## Building

Native `arm64` macOS (Apple Silicon, zero-flag auto-detection selects SuiteSparse UMFPACK when installed, e.g., `brew install suite-sparse eigen`):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

Native `arm64` macOS or Linux with MUMPS (`SYM = 2` low-memory backend):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DMUMPS_ROOT=/path/to/mumps -DPSMT2D_DEFAULT_SOLVER=mumps
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

Linux `x86_64` or macOS `x86_64` with Intel oneMKL PARDISO:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DMKL_ROOT=/path/to/mkl
# On Apple Silicon targeting x86_64 under Rosetta 2, add: -DCMAKE_OSX_ARCHITECTURES=x86_64
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

## Running the Benchmarks

Each case defaults to strict single-core serial mode (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `MKL_THREADING_LAYER=SEQUENTIAL`, `PSMT2D_FREQ_THREADS=1`) via `examples/run_case.sh` for reproducible benchmark parity. To enable frequency-level multithreading across forward solves (`phase=23`), adjoint back-solves (`phase=33`), and tangent JVP back-solves (`phase=33`), pass `--threads N` (or `--threads auto`, or set `PSMT2D_FREQ_THREADS=N`):

```bash
# Strict single-core serial benchmark
./examples/run_case.sh m1_commemi2d1

# Verify and archive serial output before running 8-thread parallel comparison
python3 scripts/check_run.py m1_commemi2d1
mv examples/m1_commemi2d1/out examples/m1_commemi2d1/out_t1

# Frequency-level parallel run (v3.2 native arm64 UMFPACK, 8 threads: 4.18x wall / 5.50x freq-kernel on M1;
# 4.68x on M5 Topo, 4.44x on COPROD2 orig, 4.46x on M2; 4.53x-5.41x at 12-13 threads)
./examples/run_case.sh m1_commemi2d1 --threads 8
python3 scripts/check_run.py m1_commemi2d1
```

Available default cases (`python3 scripts/check_run.py <case>` verifies `v3.2` default configurations):

| Case | Description | Fine / Coarse Earth Verts (Total Air+Earth) | Expected Final RMS | Expected $\Phi_m$ | Fine / Coarse Fwds |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `m1_commemi2d1` | COMMEMI 2D-1 resistive/conductive blocks | 7,053 / 1,385 (12,283 / 1,988) | 0.9670 | 63.08 | 8 / 19 |
| `m2_threeblock` | Three-block resistivity model | 8,113 / 1,473 (13,358 / 1,622) | 0.7559 | 37.95 | 6 / 17 |
| `m3_dipping` | Dipping conductive fault | 4,957 / 578 (5,177 / 666) | 0.9912 | 646.40 | 44 / 36 |
| `m4_continuous` | Smooth continuous-gradient medium | 4,957 / 578 (5,177 / 666) | 1.0170 | 74.28 | 32 / 22 |
| `m5_topography` | 1.2 km ridge-valley 2D topography | 4,874 / 586 (5,133 / 679) | 0.9901 | 120.11 | 21 / 15 |
| `coprod2` | COPROD2 field MT dataset (Saskatchewan) | 7,434 / 1,994 (8,164 / 2,364) | 1.4407 | 4,029.64 | 37 / 35 |

To plot the recovered resistivity section:

```bash
python3 scripts/check_run.py m1_commemi2d1 --plot examples/m1_commemi2d1/out/section.png
```

Set `PSMT2D_PROFILE=1` to print low-overhead per-stage timing summaries (`io`, `mat`, `asm`, `p11`, `p23`, `adj_back`, `adj_elem`, `jvp_elem`, `jvp_back`) to `stderr`.

## Running on Custom Profiles (Input Templates)

To invert your own 2D MT profile, prepare three plain-ASCII files (see any directory under `examples/` for complete working examples):

1. **Unstructured mesh (`fine.mesh` and `coarse.mesh`, `# inv2d mesh 1` format)** — or convert existing Triangle `.node/.ele` or Gmsh `.msh` v2/v4 meshes automatically via `python3 scripts/convert_mesh_to_inv2d.py`:
   - Line 1: `# inv2d mesh 1`
   - Line 2: `<n_vertices> <n_triangles> <n_stations>`
   - Next `n_vertices` lines: `<y_m> <z_m> <rho_ohm_m>` (profile coordinate $y$ in meters; depth $z$ positive downward in meters, negative in air; air vertices use `1e6` $\Omega\cdot\mathrm{m}$, subsurface vertices carry the starting resistivity)
   - Next `n_triangles` lines: `<v0> <v1> <v2> <region_attr>` (0-based vertex indices; `region_attr` must be strictly `-1` for air or `1` for subsurface earth, enforced by `inv2d/src/meshio.cpp`)
   - Final `n_stations` lines: 0-based vertex index of each interior surface MT station (must lie on the earth-air interface; locally flattened around stations for well-posed TM normal derivatives)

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

2. **ModEM observation file (`obs.dat`)**:
   - Standard 6-line ModEM header (`> Off_Diagonal_Rho_Phase`, `> exp(+iwt)`, `> ohm-m`, rotation, origin, `> <n_components> <n_stations>`) followed by space-separated records: `<period_s> <site_id> <lat> <lon> <y_m> <x_m> <z_m> <comp> <value> <stderr>`, where `<comp>` is `RHOXY`, `PHSXY`, `RHOYX`, or `PHSYX` (apparent resistivity in $\Omega\cdot\mathrm{m}$, phase in degrees, folded into TE $\in [0^\circ, 180^\circ)$, TM $\in (-180^\circ, 0^\circ]$).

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

3. **Control file (`run.ctl`)**:

   ```text
   data obs.dat
   mesh fine.mesh
   coarse_mesh coarse.mesh
   output out
   forward_discretization hp3
   nested_mgopt 1
   adaptive 1
   model smooth
   algorithm gncg       # nested_mgopt 1 executes matrix-free GNCG ('lbfgs' accepted as backward-compatible alias; key may also be omitted)
   lambda0 auto
   rms_target 1.0
   max_iter 20          # optional: increase (e.g., 100) for noisy field profiles
   # regularization_domain survey  # optional: restrict smallness penalty to survey footprint (default: global)
   # huber_delta 1.5    # optional: enable Huber IRLS (iteration.txt/mgopt_state.json log RMS_eff; rms.txt logs L2 RMS)
   # lambda_min 1e-5    # optional: regularization cooling floor (raise for smoother noisy models)
   # side_sigma 0.01    # optional: exterior 1D side-boundary host conductivity in S/m (default 0.01; adjust for non-100 Ohm-m hosts)
   # reference prior.mesh  # optional: explicit reference mesh matching fine.mesh vertices
   ```

Then execute (note `inv2d` automatically locates `libpsmt2d_fwd` relative to the executable if `INV2D_MT2D_LIB` is unset):

```bash
# Use libpsmt2d_fwd.so on Linux or libpsmt2d_fwd.dylib on macOS
INV2D_MT2D_LIB=/path/to/build/psmt2d_fwd/libpsmt2d_fwd.so \
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MKL_THREADING_LAYER=SEQUENTIAL \
PSMT2D_FREQ_THREADS=8 \
/path/to/build/inv2d/inv2d run.ctl
```

## Ablation Toggles (ESM Table S8)

Optional environment variables for reproducing the same-code ablations in Electronic Supplementary Material (ESM) Table S8 (Section 5.5; all disabled by default). Pass `--ablation <mode>` to `scripts/check_run.py` to check ablation outputs against ESM Table S8 tolerances:

```bash
# M4 fine-only GNCG (uses run_fine_only.ctl with max_iter 30 as in ESM Table S8)
PSMT2D_SKIP_COARSE=1 ./examples/run_case.sh m4_continuous --ctl run_fine_only.ctl
python3 scripts/check_run.py m4_continuous --ablation fine_only

# M4 full-frequency JVP control (all 20 frequencies)
PSMT2D_FULL_FREQ=1 ./examples/run_case.sh m4_continuous
python3 scripts/check_run.py m4_continuous --ablation full_freq

# COPROD2 fine-only GNCG
PSMT2D_SKIP_COARSE=1 ./examples/run_case.sh coprod2
python3 scripts/check_run.py coprod2 --ablation fine_only

# COPROD2 coarse FMG -> direct fine GNCG (skip Stage 2 MG/Opt V-cycles)
PSMT2D_SKIP_VCYCLE=1 ./examples/run_case.sh coprod2
python3 scripts/check_run.py coprod2 --ablation skip_vcycle

# COPROD2 full-frequency JVP control (all 29 frequencies)
PSMT2D_FULL_FREQ=1 ./examples/run_case.sh coprod2
python3 scripts/check_run.py coprod2 --ablation full_freq
```

## Non-Ideal Perturbations, SimPEG Reference & Verification Scripts

- **Non-ideal R1-R4 tests (ESM Tables S6-S7)**:
  ```bash
  python3 scripts/run_ood_perturbations.py --out-root /tmp/psmt2d_ood --prepare-only
  python3 scripts/run_ood_perturbations.py --out-root /tmp/psmt2d_ood --cases R2b R3b --threads 8
  ```
- **Quadrature alignment, PS regularization & C ABI adjoint check (Section 5.1 / ESM Table S1)**:
  ```bash
  # Check bundled heterogeneous COPROD2 model directly, or run ./examples/run_case.sh m1_commemi2d1 first
  python3 scripts/verify_quadrature_and_adjoint.py --mesh examples/coprod2/reference_models/ours_model.mesh
  python3 scripts/verify_quadrature_and_adjoint.py --cases m1_commemi2d1 m4_continuous
  ```
- **SimPEG reference benchmarks (Section 5.1 / ESM Table S7)**:
  ```bash
  python3 scripts/run_simpeg_benchmarks.py --verify-meshes
  python3 scripts/run_simpeg_benchmarks.py --case m1_commemi2d1 --out-dir /tmp/simpeg_m1
  ```
- **Key-validated offline RMS & ROI scoring (`scripts/score_common_working_points.py`)**:
  ```bash
  python3 scripts/score_common_working_points.py --self-test
  python3 scripts/score_common_working_points.py --obs examples/m1_commemi2d1/obs.dat --pred examples/m1_commemi2d1/out/predicted.dat --strict-order
  ```
- **COPROD2 conductance post-processing (Section 5.4 / ESM Table S10)**:
  ```bash
  python3 scripts/compute_coprod2_conductance.py
  ```

## Verified Build & Benchmark Environment

- **Workstation**: Apple M5 Pro (18-core ARM64 CPU, 48 GB RAM), macOS 27.0.1
- **PSMT2D-MGOpt binary (`v3.2`)**: Native `arm64` Mach-O executable (AppleClang 21.0.0, CMake 4.0.2, **Eigen 5.0.1**, **SuiteSparse UMFPACK 7.12.2** `UMFPACK_STRATEGY_SYMMETRIC` with built-in Eigen `SparseLU` fallback; zero Rosetta 2 translation required; optional MUMPS and Intel oneMKL PARDISO backends remain supported)
- **SimPEG baseline & post-processing**: Native `arm64` Python 3.13.12, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.10.8, `discretize` 0.12.0, SimPEG 0.25.2, `pymatsolver` 0.4.0 (`RobustMumps`)

See [REPRODUCIBILITY_MANIFEST.md](REPRODUCIBILITY_MANIFEST.md) for full checksums, verification criteria, and benchmark provenance.

## C ABI, Concurrency & License

- **C ABI**: `psmt2d_fwd` exports 14 `mt2d_*` symbols (`psmt2d_fwd/include/psmt2d/psmt2d_c_api.h`) with exception-safe top-level status guards (including cross-thread `std::exception_ptr` capture in frequency-parallel workers) over a single persistent process-wide solver context (loaded by `inv2d` via POSIX `dlopen` on Linux/macOS; non-reentrant across concurrent inversions in one process, and separate processes should use distinct `MT2D_OUT_DIR` directories).
- **License**: Copyright (c) 2026 Peijie Wang et al. GNU Lesser General Public License v3.0 or later (`LGPL-3.0-or-later`, see `LICENSE` and `COPYING`) with an explicit **GPL-3.0 Section 7 Intel oneAPI MKL Linking Exception** (`LICENSE_MKL_EXCEPTION` and `psmt2d_fwd/LICENSE_MKL_EXCEPTION`) permitting linking and redistribution with the closed-source Intel oneAPI MKL (`libmkl_rt`) runtime under Intel's separate runtime license.
- **Contact**: Liangjun Yan (`yljemlab@163.com`; corresponding author) and Peijie Wang (`wangpj@yangtzeu.edu.cn`; software maintenance), Key Laboratory of Exploration Technologies for Oil and Gas Resources (Yangtze University), Ministry of Education, Wuhan 430100, China.
