# PSMT2D

English | [简体中文](README_CN.md) | [Reproducibility Manifest](REPRODUCIBILITY_MANIFEST.md) | [GitHub](https://github.com/EMWPJ/PSMT2D)

2D magnetotelluric (MT) inversion with surface topography on unstructured triangular meshes using $C^1$ Powell-Sabin spline conductivity parameterization, mixed-order $P_2/P_4$ finite elements, and full-multigrid nested MG/Opt optimization.

## Repository Layout

- `psmt2d_fwd/`: C++14 shared library (`libpsmt2d_fwd`) implementing mixed-order $P_2/P_4$ FEM forward modeling with 100-point composite sub-triangle quadrature, decoupled TE and earth-only TM complex-symmetric sparse systems, discrete adjoint ($J^\top v$), and frequency-selected tangent ($J v$) operators. Dense element contractions use Eigen; sparse linear solves use pluggable `ISparseSolverBackend` open-source backends (SuiteSparse UMFPACK default, optional MUMPS, built-in Eigen `SparseLU` fallback).
  - `include/psmt2d/psmt2d_c_api.h`: Public `mt2d_*` C ABI for session lifecycle, in-memory conductivity transfer, forward evaluation, adjoint, and JVP.
  - `include/psmt2d/sparse_solver.hpp` & `src/sparse_solver_*.cpp`: Pluggable direct solver backends (SuiteSparse UMFPACK, MUMPS, Eigen `SparseLU`).
  - `include/psmt2d/fem_basis.hpp`: $P_2/P_4$ reference shape functions, 1D layered half-space boundary conditions, and Eigen GEMM wrappers.
  - `include/psmt2d/solver_session.hpp`: `SolverSession` state and quadrature-cache structures.
  - `src/mesh_and_material.cpp`: In-memory & SIGQ2/SACC2 material loading, mixed $P_2/P_4$ DOF numbering, master-slave edge constraints, CSR assembly patterns, and element matrices.
  - `src/forward_solve.cpp`: TE/TM sparse assembly, parallel per-frequency direct solves, and station response extraction.
  - `src/adjoint_tangent.cpp`: On-demand forward field buffers, earth-only discrete adjoint ($J^\top v$), and frequency-selected JVP ($J v$).
  - `src/c_api.cpp`: Thin `extern "C"` bridge delegating to `SolverSession`.
- `inv2d/`: C++14 inversion library and CLI (`inv2d`, `inv2d_synth`, `inv2d_imprint`, `inv2d_unit_tests`, `inv2d_regularization_unit`) implementing Powell-Sabin $C^1$ interpolation and global/survey regularization, exact multilevel prolongation/restriction, automatic $\lambda_0$ scaling, and nested MG/Opt Gauss-Newton-CG optimization.
  - `src/nested_mgopt_invert.cpp`: Three-stage FMG-Nested-MG/Opt driver (Stage 1 coarse FMG warm start with 1-DOF background alignment and Rayleigh $\lambda_0$ calibration, Stage 2 fine-grid verification and $\tau_c$-corrected V-cycles with direct Stage 2→3 fine-session reuse, Stage 3 fine-grid GNCG finish, plus optional feasible minimum-structure KKT polishing disabled by default).
  - `src/nested_mgopt_utils.cpp` & `include/inv2d/nested_mgopt_detail.hpp`: Earth-only mesh extraction, exact Powell-Sabin prolongation/adjoint restriction, matrix-free preconditioned GNCG inner solver, and output writers.
  - `src/forward.cpp`, `src/forward_session.cpp`, `src/forward_gradients.cpp`, & `include/inv2d/forward_internal.hpp`: Forward-solver wrapper, retained-factor `HP3DataSession` lifecycle, and alternative parameterization gradients.
  - `src/invert.cpp`, `src/invert_io.cpp`, `src/invert_policy.cpp`, `src/invert_postfit.cpp`, & `include/inv2d/invert_detail.hpp`: Single-grid inversion driver, I/O and deflation helpers, regularization cooling/stagnation policies, and constrained post-fit refinement. (Additional experimental/legacy parameterization sources in `inv2d/src/` are retained for single-grid research extensions and are unused on the default `nested_mgopt 1` Powell-Sabin GNCG path.)
- `examples/`: Input meshes, observation files, and control files for all six benchmark cases in the manuscript (`m1_commemi2d1`, `m2_threeblock`, `m3_dipping`, `m4_continuous`, `m5_topography`, and `coprod2`), together with `run_case.sh`, `m4_continuous/run_fine_only.ctl`, `m5_topography/run_flat.ctl`, and bundled COPROD2 final models (`coprod2/reference_models/`) for conductance post-processing.
- `scripts/`: Automated verification and section plotting (`check_run.py`), key-validated offline $L_2$/Huber RMS and common-grid ROI scorer (`score_common_working_points.py`), universal Triangle/Gmsh mesh converter (`convert_mesh_to_inv2d.py`), native $C^1$ PS spline vs.\ P1 benchmark metric evaluator (`compute_benchmark_metrics.py`), 2D topography forward checks including independent SciPy $P_2$ TE+TM (`verify_topo_accuracy.py`), M5 topography builder (`build_and_verify_m5_topo.py`), $P_4$ quadrature, PS regularization, and live C ABI adjoint check (`verify_quadrature_and_adjoint.py`), non-ideal R1-R4 perturbation generator/runner (`run_ood_perturbations.py`), COPROD2 conductance post-processing (`compute_coprod2_conductance.py`), and Python dependency specification (`requirements.txt`).
- `REPRODUCIBILITY_MANIFEST.md`: Full index of benchmark commands, ESM Table S8 ablation verification, bundled reference model checksums, Section 5.1 verification metrics, ESM Table S7 mesh/perturbation recipes, SimPEG baseline environment, and worked COPROD2 EDI conversion check.

## Dependencies & Platform Support

- **Operating System & CPU**: POSIX Linux, macOS (`arm64` Apple Silicon or `x86_64`), or Windows WSL2 (native Windows MSVC is unsupported and rejected by CMake). On Apple Silicon macOS, native `arm64` builds using SuiteSparse UMFPACK or MUMPS run without Rosetta 2.
- **Memory**: $\ge 4\,\mathrm{GiB}$ RAM for $\le 20$ frequencies ($1.4\text{--}3.1\,\mathrm{GiB}$ peak RSS on M1/M4/M5); $\ge 16\,\mathrm{GB}$ recommended for broadband $\ge 25$-frequency, $\ge 8{,}000$-vertex field profiles ($3.6\text{--}6.3\,\mathrm{GiB}$ peak RSS at 8–12 threads on COPROD2/M2).
- **C++14 compiler**: GCC >= 7, Clang >= 10, or AppleClang.
- **CMake**: >= 3.20.
- **Eigen**: Header-only Eigen >= 3.4 (tested with **Eigen 5.0.1** on workstation and **3.4.0** in Linux CI, MPL-2.0).
- **Sparse Direct Linear Solver Backends** (100% open-source, pluggable via `ISparseSolverBackend`; CMake validates target architecture on macOS and guards against dual `libomp.dylib` conflicts):
  - **SuiteSparse UMFPACK** (`libumfpack`, default open-source backend on Linux and macOS with `UMFPACK_STRATEGY_SYMMETRIC`).
  - **MUMPS** (`libzmumps_seq`, optional complex-symmetric `SYM = 2` with METIS; lowest Peak RSS profile).
  - **Eigen `SparseLU`**: Always-available header-only fallback requiring zero external solver libraries.
- **Python 3**:
  - Automated run verification (`scripts/check_run.py` without `--plot`): Python 3 standard library only.
  - Section plotting (`scripts/check_run.py --plot`): `numpy`, `matplotlib`.
  - OOD perturbation generation (`scripts/run_ood_perturbations.py`), quadrature/adjoint verification (`scripts/verify_quadrature_and_adjoint.py`), and data-misfit scoring (`scripts/score_common_working_points.py` without `--mesh`/`--simpeg-mesh`): `numpy` only (add `matplotlib`, `scipy`, `discretize` for optional ROI roughness/RMSE scoring).
  - COPROD2 conductance post-processing (`scripts/compute_coprod2_conductance.py`): `pip install -r scripts/requirements.txt` (`numpy>=2.0`, `scipy>=1.10`, `matplotlib>=3.7`).
  - Optional topography mesh regeneration / cross-solver audit (`scripts/build_and_verify_m5_topo.py`, `scripts/verify_topo_accuracy.py`): additionally requires `triangle` (not needed to run the bundled benchmarks).

## Building

Native Linux or macOS (zero-flag auto-detection selects SuiteSparse UMFPACK when installed, e.g., `apt install libsuitesparse-dev libeigen3-dev` on Ubuntu/Debian or `brew install suite-sparse eigen` on macOS):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

Optional MUMPS (`SYM = 2` low-memory backend):

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DMUMPS_ROOT=/path/to/mumps -DPSMT2D_DEFAULT_SOLVER=mumps
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

## Running the Benchmarks

Each case defaults to strict single-core serial mode (`OMP_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `PSMT2D_FREQ_THREADS=1`) via `examples/run_case.sh` for reproducible benchmark parity. To enable frequency-level multithreading across forward solves (`phase=23`), adjoint back-solves (`phase=33`), and tangent JVP back-solves (`phase=33`), pass `--threads N` (or `--threads auto`, or set `PSMT2D_FREQ_THREADS=N`):

```bash
# Strict single-core serial benchmark
./examples/run_case.sh m1_commemi2d1

# Verify and archive serial output before running 8-thread parallel comparison
python3 scripts/check_run.py m1_commemi2d1
mv examples/m1_commemi2d1/out examples/m1_commemi2d1/out_t1

# Frequency-level parallel run (native arm64 UMFPACK, 12 threads: 4.99x-6.35x wall speedup
# across 9 serial-vs-parallel benchmarks; 6.11x aggregate; bit-for-bit deterministic)
./examples/run_case.sh m1_commemi2d1 --threads 12
python3 scripts/check_run.py m1_commemi2d1
```

Available default cases (`examples/run_case.sh` invokes `examples/<case>/run.ctl` with `mesh auto` automatic $L_0$ meshing, Rivara AMR, and separable pseudo-Huber TV regularization; `python3 scripts/check_run.py <case>` verifies outputs; v0.2.0 `arm64` Workstation B metrics from Main Tables 5--7 are listed below):

| Case | Description | Adaptive Earth Verts | Expected Final RMS | Expected $\Phi_m$ | 1T / 12T Wall (s) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `m1_commemi2d1` | COMMEMI 2D-1 resistive/conductive blocks | 3,033 | 0.9979 | 0.79 | 17.28 / 3.25 |
| `m2_threeblock` | Three-block resistivity model | 5,434 | 0.9917 | 1.05 | 64.23 / 9.37 |
| `m3_dipping` | Dipping conductive fault | 3,577 | 0.9927 | 1.39 | 29.15 / 4.95 |
| `m4_continuous` | Smooth continuous-gradient medium | 2,131 | 1.0109 | 2.17 | 16.42 / 2.98 |
| `m5_topography` | 1.2 km ridge-valley 2D topography | 2,992 | 0.9968 | 0.83 | 28.19 / 5.00 |
| `coprod2` | COPROD2 field MT dataset (Saskatchewan) | 8,520 | 1.0874 | 5.33 | 297.14 / 47.73 |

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

3. **Control file (`run.ctl`)** (default automatic $L_0$ mode uses `mesh auto`; for fixed user meshes, replace `mesh auto` with `mesh fine.mesh` and `coarse_mesh coarse.mesh`):

   ```text
   data obs.dat
   mesh auto
   output out
   forward_discretization hp3
   nested_mgopt 1
   adaptive 1
   model smooth
   algorithm gncg       # nested_mgopt 1 executes matrix-free GNCG ('lbfgs' accepted as backward-compatible alias; key may also be omitted)
   lambda0 auto
   rms_target 1.0
   max_iter 35          # optional: default 35 under nested_mgopt 1 (200 in single-grid mode); increase (e.g., 60-100) for noisy field profiles
   # regularization_domain survey  # optional: restrict smallness penalty to survey footprint (default: global)
   # huber_delta 1.5    # optional: enable Huber IRLS (iteration.txt/mgopt_state.json log RMS_eff; rms.txt logs L2 RMS)
   # lambda_min 1e-5    # optional: regularization cooling floor (raise for smoother noisy models)
   # side_sigma 0.01    # optional: exterior 1D side-boundary host conductivity in S/m (default 0.01; adjust for non-100 Ohm-m hosts)
   # reference prior.mesh  # optional: explicit reference mesh matching fine.mesh vertices
   ```

Then execute from the case directory (note `inv2d` resolves relative paths against the current working directory and automatically locates `libpsmt2d_fwd` relative to the executable if `INV2D_MT2D_LIB` is unset):

```bash
# Use libpsmt2d_fwd.so on Linux or libpsmt2d_fwd.dylib on macOS
INV2D_MT2D_LIB=/path/to/build/psmt2d_fwd/libpsmt2d_fwd.so \
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
PSMT2D_FREQ_THREADS=8 \
/path/to/build/inv2d/inv2d run.ctl
```

## Ablation Toggles (Main Table 6 & ESM Table S8)

Optional environment variables for reproducing the fixed two-grid ablations in Electronic Supplementary Material (ESM) Table S8 (pass `PSMT2D_AMR_V4=0` with the bundled fixed-mesh `.ctl` files so the legacy two-grid driver is invoked instead of `mesh auto` AMR; for v0.2.0 automatic-$L_0$ regularization ablations in Main Table 6, run `examples/<case>/run.ctl` with `PSMT2D_SKIP_VCYCLE=1`, `PSMT2D_AMR_W_RES=1.0`, or `PSMT2D_AMR_GRAD_TAU=0`). Pass `--ablation <mode>` to `scripts/check_run.py` to check ESM Table S8 ablation outputs:

```bash
# M4 fine-only GNCG (fixed fine.mesh, max_iter 30 as in ESM Table S8)
PSMT2D_AMR_V4=0 PSMT2D_SKIP_COARSE=1 ./examples/run_case.sh m4_continuous --ctl run_fine_only.ctl
python3 scripts/check_run.py m4_continuous --ablation fine_only

# M4 full-frequency JVP control (fixed two-grid mesh, all 20 frequencies)
PSMT2D_AMR_V4=0 PSMT2D_FULL_FREQ=1 ./examples/run_case.sh m4_continuous --ctl run_fixed_ablation.ctl
python3 scripts/check_run.py m4_continuous --ablation full_freq

# COPROD2 fine-only GNCG (fixed fine.mesh)
PSMT2D_AMR_V4=0 PSMT2D_SKIP_COARSE=1 ./examples/run_case.sh coprod2 --ctl run_fixed_ablation.ctl
python3 scripts/check_run.py coprod2 --ablation fine_only

# COPROD2 coarse FMG -> direct fine GNCG (fixed two-grid mesh, skip Stage 2 V-cycles)
PSMT2D_AMR_V4=0 PSMT2D_SKIP_VCYCLE=1 ./examples/run_case.sh coprod2 --ctl run_fixed_ablation.ctl
python3 scripts/check_run.py coprod2 --ablation skip_vcycle

# COPROD2 full-frequency JVP control (fixed two-grid mesh, all 29 frequencies)
PSMT2D_AMR_V4=0 PSMT2D_FULL_FREQ=1 ./examples/run_case.sh coprod2 --ctl run_fixed_ablation.ctl
python3 scripts/check_run.py coprod2 --ablation full_freq
```

## Non-Ideal Perturbations & Verification Scripts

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
- **PSMT2D binary**: Native `arm64` Mach-O executable (AppleClang 21.0.0, CMake 4.0.2, **Eigen 5.0.1**, **SuiteSparse UMFPACK 7.12.2** `UMFPACK_STRATEGY_SYMMETRIC` with optional MUMPS and built-in Eigen `SparseLU` fallback; zero Rosetta 2 translation required)
- **SimPEG baseline & post-processing**: Native `arm64` Python 3.13.12, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.10.8, `discretize` 0.12.0, SimPEG 0.25.2, `pymatsolver` 0.4.0 (`RobustMumps`)

See [REPRODUCIBILITY_MANIFEST.md](REPRODUCIBILITY_MANIFEST.md) for full checksums, verification criteria, and benchmark provenance.

## C ABI, Concurrency & License

- **C ABI**: `psmt2d_fwd` exports 17 `mt2d_*` symbols (`psmt2d_fwd/include/psmt2d/psmt2d_c_api.h`) with exception-safe top-level status guards (including cross-thread `std::exception_ptr` capture in frequency-parallel workers) over a single persistent process-wide solver context (loaded by `inv2d` via POSIX `dlopen` on Linux/macOS; non-reentrant across concurrent inversions in one process, and separate processes should use distinct `MT2D_OUT_DIR` directories).
- **License**: Copyright (c) 2026 Peijie Wang et al. Source code under GNU Lesser General Public License v3.0 or later (`LGPL-3.0-or-later`, see `LICENSE` and `COPYING`); synthetic benchmark datasets under Creative Commons Attribution 4.0 International (`CC-BY-4.0`, see `DATA_LICENSE_CC_BY_4.0.txt`).
- **Contact**: Xiaobin Chen (`cxb@pku.edu.cn`; corresponding author, National Institute of Natural Hazards, Ministry of Emergency Management of China, Beijing 100085, China) and Peijie Wang (`wangpj@yangtzeu.edu.cn`; software maintenance, Key Laboratory of Exploration Technologies for Oil and Gas Resources, Yangtze University, Wuhan 430100, China).
