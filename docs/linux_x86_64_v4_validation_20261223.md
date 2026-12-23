# PSMT2D-MGOpt v4.0 Linux (`x86_64` WSL2) Cross-Platform Validation Report

- **Date**: 2026-12-23
- **Base commit**: `e73b32c` (`v4.0` Auto-L0 AMR-MGOpt + separable anisotropic Huber-TV)
- **Test platform**: Windows 11 WSL2 (`Ubuntu 22.04 LTS`, kernel `6.18.33.2-microsoft-standard-WSL2`, `x86_64`, 24 logical cores, 54 GiB RAM)
- **Toolchain**: `g++ 11.4.0`, `CMake 3.22.1`, Eigen3 headers (`3.4`), Release (`-O3 -DNDEBUG -DEIGEN_NO_DEBUG`)
- **Compiled sparse direct solver backends** (all 4 linked into one `libpsmt2d_fwd.so`, runtime switchable via `MT2D_SOLVER`):
  - **Intel MKL PARDISO** (`libmkl_rt.so` `2020.4.304`, complex symmetric `mtype = 6`)
  - **SuiteSparse UMFPACK** (`libumfpack.so` `5.7.9`, `UMFPACK_STRATEGY_SYMMETRIC`)
  - **MUMPS-seq** (`libzmumps_seq.so` `5.4.1`, complex symmetric `SYM = 2`, sequential / non-concurrent slots)
  - **Eigen `SparseLU`** (header-only fallback)

---

## 1. Unit Tests & Offline Scorer Self-Test

- **CTest (`ctest --test-dir build --output-on-failure`)**: **2/2 PASS**
  - `inv2d_unit_tests`: **Passed** (`1.49 s` with PARDISO; `3.26 s` with UMFPACK)
  - `inv2d_regularization_unit` (incl. v4.0 separable Huber-TV FD check): **Passed** (`0.11 s`)
- **Offline scorer self-test** (`python scripts/score_common_working_points.py --self-test`): **`[PASS]`**

---

## 2. Single-Thread (1T) vs. 12-Thread (12T) Scaling (PARDISO Backend)

All six benchmark cases were executed under strict serial (`OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `MKL_THREADING_LAYER=SEQUENTIAL`, `PSMT2D_FREQ_THREADS=1`) and 12-thread frequency-parallel (`PSMT2D_FREQ_THREADS=12`) configurations:

| Case | 1T Wall (s) | 12T Wall (s) | Speedup | 1T / 12T Peak RSS (MB) | 1T Final RMS | 12T Final RMS | 1T / 12T $\Phi_m$ | `fwd` (1T / 12T) | `transpose_rel` | `check_run.py` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_commemi2d1` | 15.09 | 12.31 | 1.23× | 575.0 / 777.6 | `0.998396` | `0.998396` | `0.7921` / `0.7921` | `(14f,11c)` / `(14f,11c)` | `8.78e-15` | **PASS** |
| `m2_threeblock` | 61.23 | 15.20 | **4.03×** | 1484.7 / 1775.1 | `0.982381` | `0.982381` | `1.1004` / `1.1004` | `(12f,10c)` / `(12f,10c)` | `1.39e-15` | **PASS** |
| `m3_dipping` | 28.84 | 10.56 | **2.73×** | 792.8 / 1027.3 | `0.994085` | `0.994086` | `1.0202` / `1.0202` | `(12f,10c)` / `(12f,10c)` | `2.07e-15` | **PASS** |
| `m4_continuous` | 63.99 | 17.94 | **3.57×** | 815.1 / 1065.9 | `1.006922` | `1.006907` | `0.7888` / `0.7838` | `(22f,9c)` / `(23f,9c)` | `5.81e-15` | **PASS** |
| `m5_topography` | 15.92 | 6.93 | **2.30×** | 651.0 / 860.5 | `0.996262` | `0.996263` | `0.3386` / `0.3386` | `(9f,9c)` / `(9f,9c)` | `3.51e-15` | **PASS** |
| `coprod2` | 525.76 | **110.89** | **4.74×** | 2542.9 / 3074.0 | `1.079573` | `1.085726` | `5.4961` / `5.3601` | `(56f,35c)` / `(53f,35c)` | `5.43e-15` / `9.85e-15` | Converged\* |

- **Aggregate 6-case PARDISO scaling**: `710.83 s` (1T) $\to$ `173.83 s` (12T) = **4.09×** overall speedup.
- \*On `coprod2` (field data, 29 frequencies, 3,800 scalar data), Linux `x86_64` PARDISO reaches a slightly lower data misfit (`RMS = 1.0857` at 12T, `1.0796` at 1T) than the macOS `arm64` UMFPACK reference (`1.0905`, $\Delta = -0.44\%$), while UMFPACK 5.7.9 on Linux `x86_64` yields `RMS = 1.091675` ($\Delta = +0.11\%$, $\Phi_m = 5.2283$ vs. `5.23`, `wall = 152.65 s`, `transpose_rel = 3.48e-15`).

---

## 3. Three-Backend Direct Solver Comparison (PARDISO vs. UMFPACK vs. MUMPS-seq)

| Case | Backend | 1T Wall (s) | 12T Wall (s) | 12T Speedup | 1T / 12T Peak RSS (MB) | Final RMS | $\Phi_m$ | `fwd` | `check_run.py` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m1_commemi2d1` | **PARDISO** (`mtype=6`) | **15.09** | 12.31 | 1.23× | **575.0 / 777.6** | `0.998396` | `0.7921` | `(14f,11c)` | **PASS** |
| `m1_commemi2d1` | **UMFPACK** (sym LU) | 28.22 | **9.29** | **3.04×** | 678.5 / 1323.0 | `0.998396` | `0.7921` | `(14f,11c)` | **PASS** |
| `m1_commemi2d1` | **MUMPS-seq** (`SYM=2`) | 20.77 | 25.83 | 0.80×\* | 680.0 / 690.2 | `0.998396` | `0.7921` | `(14f,11c)` | **PASS** |
| `m5_topography` | **PARDISO** (`mtype=6`) | **15.92** | 6.93 | 2.30× | **651.0 / 860.5** | `0.996262` | `0.3386` | `(9f,9c)` | **PASS** |
| `m5_topography` | **UMFPACK** (sym LU) | 27.33 | **6.16** | **4.44×** | 776.7 / 1461.1 | `0.996262` | `0.3385` | `(9f,9c)` | **PASS** |
| `m5_topography` | **MUMPS-seq** (`SYM=2`) | 21.29 | 24.17 | 0.88×\* | 799.1 / 810.0 | `0.996259` | `0.3386` | `(9f,9c)` | **PASS** |
| `m2_threeblock` | **PARDISO** (`mtype=6`) | **61.23** | **15.20** | 4.03× | **1484.7 / 1775.1** | `0.982381` | `1.1004` | `(12f,10c)` | **PASS** |
| `m2_threeblock` | **UMFPACK** (sym LU) | 95.57 | 17.68 | **5.41×** | 1914.0 / 2686.6 | `0.982381` | `1.1004` | `(12f,10c)` | **PASS** |
| `m2_threeblock` | **MUMPS-seq** (`SYM=2`) | 85.32 | 83.10 | 1.03×\* | 1942.9 / 1947.8 | `0.982381` | `1.1004` | `(12f,10c)` | **PASS** |
| `coprod2` | **PARDISO** (`mtype=6`) | 525.76 | **110.89** | **4.74×** | **2542.9 / 3074.0** | `1.085726` | `5.3601` | `(53f,35c)` | Converged |
| `coprod2` | **UMFPACK** (sym LU) | — | 152.65 | — | — | `1.091675` | `5.2283` | `(49f,35c)` | Converged |

- \*Sequential `libzmumps_seq` does not support concurrent solver slots (`supports_concurrent_slots() == false`), so 12T runs serialize factorizations with flat RSS.
- Across all synthetic benchmarks, all three sparse direct backends reproduce identical `RMS`, $\Phi_m$, and forward/coarse call counts (within $\le 4\times 10^{-6}$ RMS). PARDISO achieves the lowest 1T wall time and 34%–41% lower 12T peak RSS than UMFPACK, while UMFPACK shows strong 12T parallel scaling (`3.04×–5.41×`) with bit-identical 1T/12T outputs.

---

## 4. Table S8 Same-Code Ablations (v4.0 AMR-MGOpt, PARDISO 12T)

Following the patch in `inv2d/src/amr_mgopt_invert.cpp` wiring `PSMT2D_SKIP_COARSE` and `PSMT2D_SKIP_VCYCLE` into the v4.0 AMR-MGOpt driver (with `scripts/check_run.py` `REF_ABLATION` synchronized):

| Case | Ablation Mode | Env Toggle | Final RMS | $\Phi_m$ | `fwd` | V-cycles | Wall (12T) | Peak RSS (MB) | `transpose_rel` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `m4_continuous` | Default (Auto-L0 AMR-MGOpt) | *(none)* | `1.006907` | `0.7838` | `(23f, 9c)` | 0 | **17.94 s** | 1065.9 | `2.34e-15` |
| `m4_continuous` | `fine_only` | `PSMT2D_SKIP_COARSE=1` (`run_fine_only.ctl`) | `1.002726` | `1.0276` | `(34f, 0c)` | 0 | 45.80 s (**2.55× slower**) | 1166.2 | `0.00e+00` |
| `m4_continuous` | `full_freq` | `PSMT2D_FULL_FREQ=1` | `1.007087` | `0.7820` | `(22f, 9c)` | 0 | 23.37 s (1.30× slower) | 1098.4 | `1.71e-14` |
| `coprod2` | Default (Auto-L0 AMR-MGOpt) | *(none)* | `1.085726` | `5.3601` | `(53f, 35c)` | 2 | 110.89 s | 3074.0 | `9.85e-15` |
| `coprod2` | `fine_only` | `PSMT2D_SKIP_COARSE=1` | **`1.716427`** | `4.9837` | `(38f, 0c)` | 0 | 90.90 s (stalled) | 2091.5 | `0.00e+00` |
| `coprod2` | `skip_vcycle` | `PSMT2D_SKIP_VCYCLE=1` | `1.091083` | `5.2446` | `(46f, 21c)` | **0** | 89.32 s | 2983.3 | `3.71e-15` |
| `coprod2` | `full_freq` | `PSMT2D_FULL_FREQ=1` | `1.091984` | `5.2987` | `(43f, 35c)` | 2 | 119.55 s | 3057.2 | `2.96e-15` |

---

## 5. Paper-Ready LaTeX Snippets (for Manuscript / ESM Update)

### Table: Linux `x86_64` Cross-Platform & Multi-Backend Verification

```latex
\begin{table}[htbp]
\centering
\caption{Cross-platform Linux \texttt{x86\_64} (Ubuntu 22.04 WSL2, GCC 11.4, 24 logical cores, 54\,GiB RAM) verification of \textsc{PSMT2D-MGOpt} v4.0 across sparse direct solver backends and thread counts (1T serial vs.\ 12T frequency-parallel).}
\label{tab:linux_x86_backends}
\begin{tabular}{llrrrrrrr}
\hline
Case & Solver & 1T (s) & 12T (s) & Speedup & RSS 1T/12T (MB) & RMS & $\Phi_m$ & $(n_f,n_c)$ \\
\hline
M1 (COMMEMI 2D-1) & PARDISO   & 15.09 & 12.31 & 1.23$\times$ & 575 / 778   & 0.9984 & 0.792 & (14,11) \\
                  & UMFPACK   & 28.22 &  9.29 & 3.04$\times$ & 679 / 1323  & 0.9984 & 0.792 & (14,11) \\
                  & MUMPS-seq & 20.77 & 25.83 & 0.80$\times$ & 680 / 690   & 0.9984 & 0.792 & (14,11) \\
M2 (Three-block)  & PARDISO   & 61.23 & 15.20 & 4.03$\times$ & 1485 / 1775 & 0.9824 & 1.100 & (12,10) \\
                  & UMFPACK   & 95.57 & 17.68 & 5.41$\times$ & 1914 / 2687 & 0.9824 & 1.100 & (12,10) \\
                  & MUMPS-seq & 85.32 & 83.10 & 1.03$\times$ & 1943 / 1948 & 0.9824 & 1.100 & (12,10) \\
M3 (Dipping)      & PARDISO   & 28.84 & 10.56 & 2.73$\times$ & 793 / 1027  & 0.9941 & 1.020 & (12,10) \\
M4 (Continuous)   & PARDISO   & 63.99 & 17.94 & 3.57$\times$ & 815 / 1066  & 1.0069 & 0.784 & (23,9)  \\
M5 (Topography)   & PARDISO   & 15.92 &  6.93 & 2.30$\times$ & 651 / 861   & 0.9963 & 0.339 & (9,9)   \\
                  & UMFPACK   & 27.33 &  6.16 & 4.44$\times$ & 777 / 1461  & 0.9963 & 0.339 & (9,9)   \\
                  & MUMPS-seq & 21.29 & 24.17 & 0.88$\times$ & 799 / 810   & 0.9963 & 0.339 & (9,9)   \\
COPROD2 (Field)   & PARDISO   & 525.76 & 110.89 & 4.74$\times$ & 2543 / 3074 & 1.0857 & 5.360 & (53,35) \\
                  & UMFPACK   & ---   & 152.65 & ---          & ---         & 1.0917 & 5.228 & (49,35) \\
\hline
\end{tabular}
\end{table}
```

### Table: v4.0 Same-Code Ablations on Linux `x86_64` (PARDISO 12T)

```latex
\begin{table}[htbp]
\centering
\caption{Same-code ablation study of \textsc{PSMT2D-MGOpt} v4.0 (\texttt{Auto-L0} AMR-MG/Opt + separable Huber-TV) on Linux \texttt{x86\_64} with Intel MKL PARDISO (12 threads).}
\label{tab:v4_ablations_linux}
\begin{tabular}{llrrrrrr}
\hline
Case & Configuration & RMS & $\Phi_m$ & $(n_f,n_c)$ & V-cycles & Wall (s) & RSS (MB) \\
\hline
M4 (Continuous) & Full AMR-MG/Opt (default) & 1.0069 & 0.784 & (23,9)  & 0 &  17.94 & 1066 \\
                & Fine-only (\texttt{SKIP\_COARSE=1}) & 1.0027 & 1.028 & (34,0)  & 0 &  45.80 & 1166 \\
                & Full-freq JVP (\texttt{FULL\_FREQ=1}) & 1.0071 & 0.782 & (22,9)  & 0 &  23.37 & 1098 \\
COPROD2 (Field) & Full AMR-MG/Opt (default) & 1.0857 & 5.360 & (53,35) & 2 & 110.89 & 3074 \\
                & Fine-only (\texttt{SKIP\_COARSE=1}) & 1.7164 & 4.984 & (38,0)  & 0 &  90.90 & 2092 \\
                & No V-cycle (\texttt{SKIP\_VCYCLE=1}) & 1.0911 & 5.245 & (46,21) & 0 &  89.32 & 2983 \\
                & Full-freq JVP (\texttt{FULL\_FREQ=1}) & 1.0920 & 5.299 & (43,35) & 2 & 119.55 & 3057 \\
\hline
\end{tabular}
\end{table}
```
