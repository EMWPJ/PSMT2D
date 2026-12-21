# PSMT2D-MGOpt Reproducibility Manifest

Bilingual guides: [README.md](README.md) (English) | [README_CN.md](README_CN.md) (简体中文)

This archive bundles, runs, and checks all six default C++ benchmark cases (`m1_commemi2d1`, `m2_threeblock`, `m3_dipping`, `m4_continuous`, `m5_topography`, `coprod2`), frequency-level parallel scaling across M1/M2/M5/COPROD2, the ablation toggles (`PSMT2D_SKIP_COARSE=1`, `PSMT2D_SKIP_VCYCLE=1`, `PSMT2D_SKIP_VCYCLE_RESCALE_LAM=1`, `PSMT2D_MGOPT_ZERO_TAU=1`, `PSMT2D_FULL_FREQ=1`, including `examples/m4_continuous/run_fine_only.ctl`), non-ideal R1-R4 perturbation scripts (`scripts/run_ood_perturbations.py`), reference SimPEG benchmark configurations (`scripts/run_simpeg_benchmarks.py`), unified offline $L_2$/Huber RMS and common-grid ROI scoring (`scripts/score_common_working_points.py`), $P_4$ quadrature and Powell-Sabin regularization checks (`scripts/verify_quadrature_and_adjoint.py`), and COPROD2 conductance post-processing against bundled final models (`examples/coprod2/reference_models/`). Sections 3-4 document the Section 5.1 / ESM Table S1 verification metrics, ESM Table S7 mesh and perturbation recipes, SimPEG baseline environment, and single-station COPROD2 EDI conversion check.

## 1. Environment & Build

- **Primary engine (`PSMT2D-MGOpt`)**: C++14 on POSIX Linux/macOS/WSL2 (native `arm64` Apple Silicon or `x86_64`; Windows MSVC unsupported) with CMake >= 3.20, **Eigen >= 3.4** (header-only, MPL-2.0; 5.0.1 workstation / 3.4.0 Linux CI), and pluggable `ISparseSolverBackend` direct linear solvers (**SuiteSparse UMFPACK 7.12.2** default on native `arm64`/Linux with `UMFPACK_STRATEGY_SYMMETRIC`, optional **MUMPS** `SYM=2` or **Intel oneAPI MKL PARDISO** `mtype=6`, and built-in **Eigen `SparseLU`** fallback). Zero Rosetta 2 translation is required on Apple Silicon. CTest (`inv2d_unit_tests` + `inv2d_regularization_unit`) passes 2/2 (separable Huber-TV FD rel. err. `6.88e-10`, optional bounded-$H^2$ FD rel. err. `2.28e-09`, intergrid `P/P^T` `9.99e-15`).
- **Python verification & post-processing (`scripts/requirements.txt`)**:
  - `scripts/check_run.py` (without `--plot`): Python 3 standard library only.
  - `scripts/check_run.py --plot`: `numpy`, `matplotlib`.
  - `scripts/run_ood_perturbations.py`, `scripts/verify_quadrature_and_adjoint.py`: `numpy` only.
  - `scripts/compute_coprod2_conductance.py`: `numpy>=2.0`, `scipy>=1.10`, `matplotlib>=3.7`, `discretize>=0.12` (verified on Python 3.13.12, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.10.8, `discretize` 0.12.0).
- **External baseline (`SimPEG`, documented environment, script & archived models)**: Native `arm64` Python 3.13.12, `SimPEG 0.25.2`, `discretize 0.12.0`, `pymatsolver 0.4.0` configured with `RobustMumps` (runtime fallback to `SolverLU` if MUMPS raises `RuntimeError`; verified `0 SolverLU fallbacks` across all M1--M4, R2, R3b, and COPROD2 benchmarks), single-threaded BLAS/MUMPS; reference driver provided in `scripts/run_simpeg_benchmarks.py`.

```bash
# Configure and build PSMT2D-MGOpt natively (Release; auto-detects SuiteSparse UMFPACK)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build --output-on-failure
```

## 2. Benchmark & Ablation Reproduction Index

Each run writes outputs to `examples/<case>/out/` (including final-batch per-frequency PARDISO snapshots `work_fine/out/f*/2dmt_solver_execution.json` recording `pardiso_executed: true`, `mtype: 6`, `error: 0`). Verify and archive serial `out/` before running `--threads 8`:

```bash
./examples/run_case.sh m1_commemi2d1
python3 scripts/check_run.py m1_commemi2d1
mv examples/m1_commemi2d1/out examples/m1_commemi2d1/out_t1
./examples/run_case.sh m1_commemi2d1 --threads 8
python3 scripts/check_run.py m1_commemi2d1
```

| Manuscript Table / Item | Scope in Archive | Command & Verification | Primary Outputs & Expected Metrics |
|---|---|---|---|
| ESM Tables S4-S5 & S12 (Strong scaling & 17-run validation) | Directly executable & verifiable | `./examples/run_case.sh <case> [--threads 12]` + `python3 scripts/check_run.py <case>` | 9-case 1T$\to$12T scaling: `4.99x-6.35x` (`6.11x` aggregate: `514.58 -> 84.18 s`); M1 `13.18 -> 2.64 s` (`4.99x`), M2 `45.21 -> 7.18 s` (`6.30x`), M3 `16.80 -> 3.18 s` (`5.28x`), M4 `33.18 -> 6.06 s` (`5.48x`), M5 `9.68 -> 1.85 s` (`5.23x`), COPROD2 `316.91 -> 49.94 s` (`6.35x`); bit-for-bit identical RMS, ROI RMSE, roughness, and vertex counts |
| Table 1 (M1-M4 synthetic) | C++ cases directly executable & verifiable; SimPEG reference script in `scripts/run_simpeg_benchmarks.py` | `./examples/run_case.sh <case>` + `python3 scripts/check_run.py <case>` | `m1_commemi2d1` (`13.18 s` 1T / `2.64 s` 12T, `RMS=0.9984`, `Phi_m=0.79`, RMSE `0.273`, rough `102.4`), `m2_threeblock` (`45.21 / 7.18 s`, `0.9824`, `1.10`, RMSE `0.414`, rough `140.5`), `m3_dipping` (`16.80 / 3.18 s`, `0.9941`, `1.02`, RMSE `0.292`, rough `89.7`), `m4_continuous` (`33.18 / 6.06 s`, `1.0073`, `0.78`, RMSE `0.086`, rough `20.2`); `3.89x-8.80x` faster serial and `24.5-50.6%` lower RMSE vs SimPEG |
| Sec. 5.2 / Fig. 6 & ESM Fig. S6 (M5 2D topography) | Directly executable & verifiable (plus flat-surface control `run_flat.ctl`) | `./examples/run_case.sh m5_topography` + `python3 scripts/check_run.py m5_topography` | `m5_topography` (`9.68 s` 1T / `1.85 s` 12T, `RMS=0.9963`, `Phi_m=0.34`, 2,976 earth verts, ROI RMSE `0.119`, rough `33.1`, `-64.3%` RMSE and `-57.9%` roughness vs flat); flat control (`26.09 s` 1T / `4.70 s` 12T, `0.9964`, `0.83`, ROI RMSE `0.334`, rough `78.7`) |
| ESM Tables S6-S7 (Non-ideal R1-R4) | Directly executable via `scripts/run_ood_perturbations.py` (uses `np.random.default_rng(20261203)`) | `python3 scripts/run_ood_perturbations.py --out-root /tmp/psmt2d_ood [--prepare-only] [--cases ...]` | R1a/R1b (`9.09 / 11.75 s` 12T, `0.996 / 0.981`, RMSE `0.440 / 0.444`); R1c/R1d (`3.61 / 2.50 s`, `0.999 / 0.996`, RMSE `0.355 / 0.377`); R2a (`5.29 s`, `1.443`, RMSE `0.428`), R2b (`4.48 s` 12T / `27.78 s` 1T, Huber `1.435` / $L_2$ `3.402`, RMSE `0.457`); R3a (`9.51 s`, `0.995`, RMSE `0.427`); R3b (`4.15 s` 12T / `25.75 s` 1T, `1.997`, RMSE `0.416`); R4 (`6.81 s`, `0.996`, RMSE `0.486`) |
| Table 2 (COPROD2 field) | C++ case directly executable & verifiable; SimPEG reference script & archived models bundled | `./examples/run_case.sh coprod2` + `python3 scripts/check_run.py coprod2` | Automatic `Auto-L0` + `AMR-MG/Opt` (`8,592` adaptive earth verts): `316.91 s` 1T (`1.71x` faster than shallow-refined SimPEG `543.0 s`) / `49.94 s` (`0.83 min`, `6.35x` scaling) 12T, `RMS=1.091`, `Phi_m=5.23`, ROI rough `608.2` |
| ESM Table S8 (Same-code two-grid ablations) | Directly executable via `PSMT2D_AMR_V4=0` (`--ablation` mode + Stage 2 env toggles) | `PSMT2D_AMR_V4=0` with `PSMT2D_SKIP_COARSE=1`, `PSMT2D_SKIP_VCYCLE=1`, `PSMT2D_FULL_FREQ=1`, or `PSMT2D_MGOPT_ZERO_TAU=1` | Verifies individual two-grid FMG, MG/Opt V-cycle, and importance-sampled JVP contributions in ESM Table S8 |
| Unified offline scoring & common-RMS working points | Directly executable via `scripts/score_common_working_points.py` (`--self-test` verified in Linux CI) | `python3 scripts/score_common_working_points.py --self-test` and `python3 scripts/score_common_working_points.py --obs <obs.dat> --pred <predicted.dat> [--mesh <model.mesh> | --simpeg-mesh <mesh.npz> --simpeg-model <model.npy>] --case <case> [--strict-order]` | Enforces 1-to-1 `(site, period, component)` key matching, station-coordinate validation, and duplicate/missing-key rejection (invariant to row reordering unless `--strict-order` is set). Reproduces `wrap_diff_count=0` across M1-M4 & COPROD2, bilinear SimPEG Table-2/3 roughness (`76.7` M3, `13.8` M4, `316.6` COPROD2), and COPROD2 step-15 (`375.6 s`: `RMS=1.9946`, `Phi_m=491.1`, ROI rough `327.7`). First-crossing working points: M1 `34.1 vs 55.7 s` (`1.63x`), M2 `94.0 vs 174.5 s` (`1.86x`), M3 `RMS<=1.04045` `116.0 vs 137.5 s` (`1.19x`), M4 `RMS<=1.137` `39.8 vs 122.7 s` (`3.08x`) and `RMS<=1.080` `68.9 vs 292.0 s` (`4.24x`) |

## 3. Forward, Adjoint & Regularization Checks (Sections 2, 3 & 5.1)

| Check | Metric / Tolerance | Reported Value |
|---|---|---|
| Homogeneous half-space analytical check (M1 mesh) | Relative apparent resistivity / phase error | TE `3.36e-4%` / `2.14e-4°`; TM `1.01e-4%` / `2.29e-4°` |
| M4 smooth-field refined reference mesh (31 stations $\times$ 20 freqs = 620 pairs, 2,480 scalars; domain $y\in[-212,212]\,\mathrm{km}, z\in[-20,220]\,\mathrm{km}$, $\approx 3.0\delta$ at $0.005\,\mathrm{Hz}$) | Same-discretization fine vs. 8,002-vert $P_2/P_4$/100-pt max discrepancy; and combined $P_2$/25-pt vs. $P_2/P_4$/100-pt discrepancy (median / max) | Same-discretization max: `0.412%`, `0.107°`, `0.980%`, `0.098°`; combined cross-discretization: TE `0.054%/1.263%`, `0.033°/1.849°`; TM `0.147%/1.819%`, `0.027°/1.655°` (2 TE and 2 TM phase scalars exceed $1.5^\circ$, both maxima at $f=10\,\mathrm{Hz},\,y=-4\,\mathrm{km}$) |
| 4-subtri 100-pt vs. 6-micro-tri 216-pt quadrature (`scripts/verify_quadrature_and_adjoint.py`, production `hp3_rule` vertex-2 Duffy map) | Top-300 highest-contrast earth $P_4$ element matrices (M1 / M4 / COPROD2 TE & TM relative Frobenius error) | M1 TE med `4.32e-5` (max `1.04e-4`), TM med `8.87e-6` (max `2.91e-5`); M4 TE med `9.55e-6` (max `3.96e-5`), TM med `1.46e-6` (max `1.68e-5`); COPROD2 TE med `2.36e-4` (max `1.37e-3`), TM med `7.48e-5` (max `3.48e-4`) |
| End-to-end discrete Jacobian adjointness $\langle \bm{J}\bm{u}, \bm{v}\rangle$ vs $\langle \bm{u}, \bm{J}^T\bm{v}\rangle$ | Relative inner-product error | `7.04e-14` |
| Fixed-exterior-boundary (`side_sigma=0.01 S/m`) central FD gradient check ($L_2$ / Huber $\delta_H=1.5$ / TM station / COPROD2 1-DOF BG) | Relative error vs central FD | `8.76e-09` / `4.10e-08` / `1.69e-07` / `1.06e-09` |
| Non-affine PS spline regularization on M1 earth mesh vs independent $8\times 8$ per-microtriangle GL quadrature | Relative error ($\Phi_s$ / $\Phi_0$ / total $\Phi_m$) | `6.74e-14` / `1.58e-12` / `1.34e-13` |
| Startup intergrid $\bm{P}/\bm{P}^T$ adjoint self-test (`check_run.py`) | Sec. 3.3 $\epsilon_{\mathrm{adj}} < 10^{-11}$ | `2.53e-16` (M1), $10^{-16}\text{--}10^{-15}$ across all cases |
| 2D topography forward verification (`scripts/verify_topo_accuracy.py`) | Wannamaker et al. (1986) 450-m hill ($f=2\,\mathrm{Hz}$) & escarpment ($z_L=-400\,\mathrm{m}\to z_R=+400\,\mathrm{m}$) vs. independent SciPy $P_2$ air--earth TE+TM FEM; M5 4-level mesh convergence | Wannamaker hill TE med `0.0003%` / `0.001°` (`max 0.069%`, `0.019°`), TM med `0.011%` / `0.001°` (`max 40.7%` at unflattened $30^\circ$ corner, `max 0.008°`); escarpment TE med `0.003%` / TM med `0.017%`; M5 `L2_fine2` ($400\,\mathrm{m}$) vs `L4_ref8` ($100\,\mathrm{m}$) med `0.118%`/`0.005°` (`L3_fine4` $200\,\mathrm{m}$: med `0.037%`/`0.004°`, max `1.06%`/`0.042°`; vs SciPy $P_2$: TE med `<=0.044%` / max `0.076%`, TM med `<=0.49%` / max `2.45%`) |
| 2D topography discrete adjoint & FD gradient (`m5_topography`) | End-to-end $\langle\bm{J}\bm{v},\bm{w}\rangle$ vs $\langle\bm{v},\bm{J}^T\bm{w}\rangle$; central FD ($h=10^{-6}$) at sloped flank / crest / valley / interior | Dot product `6.63e-14`; $\bm{P}/\bm{P}^T$ `5.53e-15`; FD `5.37e-7` / `1.12e-6` / `4.69e-8` / `3.04e-7` |

## 4. COPROD2 Input Mapping, Worked EDI Check & Bundled Conductance Post-Processing

- **Source data**: 35 static-shift-corrected MTNet EDI files (`pcs014c.edi` through `pc5000c.edi`), 29 core frequencies (`0.00055-9.00 Hz`), 3,800 TE+TM scalar data (950 per component after 260 missing entries). Initial uniform half-space: `4.8755 Ohm·m` exact median in `examples/coprod2/{fine,coarse}.mesh` (rounded to `4.9 Ohm·m` in the text and SimPEG reference; 1-DOF pre-alignment shifts the default reference by $\Delta c=+0.137$ to `6.68 Ohm·m`).
- **Profile projection**: WGS84 eastward projection from westernmost station `pcs014` ($y = 0.0\,\mathrm{km}$) to `pc5000` ($y = 406.07\,\mathrm{km}$), mapping EDI $Z_{xy}$ to TE ($\rho_{xy}, \phi_{xy}$) and $Z_{yx}$ to TM ($\rho_{yx}, \phi_{yx}$). Check stations in Fig. 11: `pcs008` ($60.7\,\mathrm{km}$), `pc5014` ($179.0\,\mathrm{km}$), `pc5010` ($238.3\,\mathrm{km}$), `pc5004` ($342.7\,\mathrm{km}$).
- **Error propagation & floor merging**: From field-unit EDI impedance $Z$ ($\mathrm{mV/(km\cdot nT)}$) and variance $\mathrm{var}(Z)$, $\rho_a = (0.2/f)|Z|^2$, $\phi = \arg(Z)$, $\sigma_\rho/\rho = 2\sqrt{\mathrm{var}(Z)}/|Z|$, and $\sigma_\phi = (180^\circ/\pi)\sqrt{\mathrm{var}(Z)}/|Z|$. Per-datum standard error is $\sigma_i = \max(\sigma_{i,\mathrm{EDI}},\, \sigma_{i,\mathrm{floor}})$ with $5.0\%$ apparent resistivity and $1.45^\circ$ phase floors. **Worked dual-mode check (`pcs008` / site `s28`, $y=60.724\,\mathrm{km}$, $f=0.070323\,\mathrm{Hz}$, $T=14.2200\,\mathrm{s}$)**: raw $Z_{xy}=(1.01892, 0.514691)$, $\mathrm{var}=1.35012\times 10^{-5}$ $\to$ $\rho_{xy}=3.7060\,\Omega\cdot\mathrm{m}$ (raw `0.64%`), $\phi_{xy}=26.800^\circ$ (raw `0.184°`) $\to$ floored `obs.dat`: `3.7060 ± 0.1853 Ω·m`, `26.800° ± 1.45°`; raw $Z_{yx}=(-1.07637, -0.504209)$, $\mathrm{var}=1.15067\times 10^{-5}$ $\to$ $\rho_{yx}=4.0180\,\Omega\cdot\mathrm{m}$ (raw `0.57%`), $\phi_{yx}=-154.900^\circ$ (raw `0.164°`) $\to$ floored `obs.dat`: `4.0180 ± 0.2009 Ω·m`, `-154.900° ± 1.45°`. Endpoint and four-station statistics use the common modulo-$180^\circ$ residual scorer (Sec. 2.2; ESM Table S9).
- **Self-contained conductance post-processing (`scripts/compute_coprod2_conductance.py`)**:
  - Bundled archived final models & SHA-256 checksums:
    - `examples/coprod2/reference_models/ours_model.mesh`: `2aaf3ef3e6fb895739ef8d372b0e5803fff74fb4bba6c18a5633b7f842463f3c`
    - `examples/coprod2/reference_models/simpeg_mesh.npz`: `dffe0e5ecaa1bf6e73e5d855e609c1f1cd9e8ea4df6c4b38a739486d0ef217fc`
    - `examples/coprod2/reference_models/simpeg_model.npy`: `3cb9735847550f4f130c5ad01ef9496f228c52d3f32e03aff4a5de2c94c197c6`
    - `examples/coprod2/reference_models/coprod2_conductance_results.json`: `a0472a74b491e5deae6262504721d87f7464089243964fa67131b68f50e1ec3c`
  - One-command reproduction (after `pip install -r scripts/requirements.txt`):
    ```bash
    python3 scripts/compute_coprod2_conductance.py \
      --our-mesh examples/coprod2/reference_models/ours_model.mesh \
      --simpeg-mesh examples/coprod2/reference_models/simpeg_mesh.npz \
      --simpeg-model examples/coprod2/reference_models/simpeg_model.npy
    ```
  - **Contact & ABI/License note**: Liangjun Yan (`yljemlab@163.com`; corresponding author) and Peijie Wang (`wangpj@yangtzeu.edu.cn`; software maintenance); `psmt2d_fwd` exposes 14 `mt2d_*` C ABI symbols over a single persistent solver context (`LGPL-3.0-or-later` with GPL-3.0 Section 7 Intel oneAPI MKL Linking Exception, see `LICENSE`, `COPYING`, and `LICENSE_MKL_EXCEPTION`).
  - Reproduces all Williston Basin/TOBE ($0.5\text{--}3.0\,\mathrm{km}$, $\Delta y=1\,\mathrm{km}$, $\Delta z=50\,\mathrm{m}$) and NACP ($[8,30]$, $[5,35]$, $[8,40]\,\mathrm{km}$, $\Delta y=1\,\mathrm{km}$, $\Delta z=250\,\mathrm{m}$, 111 columns spanning $y\in[130,240]\,\mathrm{km}$ inclusive) conductances reported in Section 5.4 and ESM Table S10: `PSMT2D-MGOpt` masked TOBE median `369.47 S` (`369 S`), mean `479.20 S`; `SimPEG` linear interpolation `2,943.26 -> 524.95 S` (masked median `357.07 S`), cell lookup `6,548.74 -> 571.07 S` (masked median `365.51 S`); NACP `[8,30] km` peaks `21,706.5 S` at `185 km` (mean `2,152.2 S`, trapezoidal lateral integral `238.83 MS·m`) vs. `20,206.7 S` at `184 km` (mean `2,632.3 S`, `292.16 MS·m`).
