#!/usr/bin/env python3
# Copyright (c) 2026 Peijie Wang et al.
# SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
# See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.
"""Generate and optionally run the 9 non-ideal robustness tests (R1a-R1d, R2a-R2b, R3a-R3b, R4)
documented in Section 5.3 and ESM Tables S6-S7 of the PSMT2D manuscript.

All datasets are derived deterministically from the bundled M1 (examples/m1_commemi2d1) and
M2 (examples/m2_threeblock) inputs using numpy.random.default_rng(20261203).

Usage:
  # Generate perturbed inputs for all 9 cases under /tmp/psmt2d_ood (no inversion run)
  python3 scripts/run_ood_perturbations.py --out-root /tmp/psmt2d_ood --prepare-only

  # Generate and execute a specific case (e.g., R2b Huber 1.5 with 8 threads)
  python3 scripts/run_ood_perturbations.py --out-root /tmp/psmt2d_ood --cases R2b --threads 8
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import numpy as np

REPO = pathlib.Path(__file__).resolve().parent.parent
SEED = 20261203

CASES = ("R1a", "R1b", "R1c", "R1d", "R2a", "R2b", "R3a", "R3b", "R4")


def scale_mesh_rho(src: pathlib.Path, dst: pathlib.Path, factor: float) -> None:
    """Scale subsurface vertex resistivities (< 1e5 Ohm*m) by `factor`, preserving air vertices."""
    out = []
    hdr = False
    nv = 0
    v_i = 0
    for line in src.read_text(encoding="utf-8").splitlines(keepends=True):
        s = line.strip()
        if not s or s.startswith("#"):
            out.append(line)
            continue
        if not hdr:
            nv = int(s.split()[0])
            hdr = True
            out.append(line)
            continue
        if v_i < nv:
            p = s.split()
            rho = float(p[2])
            if rho < 1e5:
                rho = max(0.02, min(50000.0, rho * factor))
            p[2] = f"{rho:.12g}"
            out.append(" ".join(p) + "\n")
            v_i += 1
        else:
            out.append(line)
    dst.write_text("".join(out), encoding="utf-8")


def make_outlier_obs(src: pathlib.Path, dst: pathlib.Path, frac: float = 0.05, seed: int = SEED) -> int:
    """Inject 5% non-Gaussian +/- U[10, 15]*sigma outliers onto a noise-free ModEM obs.dat."""
    rng = np.random.default_rng(seed)
    lines = src.read_text(encoding="utf-8").splitlines(keepends=True)
    idx_all = [i for i, l in enumerate(lines) if l.strip() and not l.lstrip().startswith((">", "#"))]
    n_out = max(1, int(round(len(idx_all) * frac)))
    chosen = set(rng.choice(idx_all, size=n_out, replace=False).tolist())
    out = []
    for i, line in enumerate(lines):
        if i in chosen:
            p = line.split()
            comp, val, sig = p[7], float(p[8]), float(p[9])
            sign = 1.0 if rng.random() < 0.5 else -1.0
            mag = float(rng.uniform(10.0, 15.0))
            if comp.startswith("RHO"):
                log_sig = (sig / max(val, 1e-12)) / np.log(10.0)
                p[8] = f"{max(1e-4, val * (10.0 ** (sign * mag * log_sig))):.16e}"
            else:
                p[8] = f"{val + sign * mag * sig:.16e}"
            out.append(" ".join(p) + "\n")
        else:
            out.append(line)
    dst.write_text("".join(out), encoding="utf-8")
    return n_out


def make_scaled_sigma_obs(src: pathlib.Path, dst: pathlib.Path, scale: float = 0.5) -> None:
    """Scale nominal observation error bars by `scale`."""
    out = []
    for line in src.read_text(encoding="utf-8").splitlines(keepends=True):
        s = line.strip()
        if s and not s.startswith((">", "#")):
            p = line.split()
            p[9] = f"{float(p[9]) * scale:.16e}"
            out.append(" ".join(p) + "\n")
        else:
            out.append(line)
    dst.write_text("".join(out), encoding="utf-8")


def make_noise2sigma_obs(src: pathlib.Path, dst: pathlib.Path, seed: int = SEED) -> tuple[float, float]:
    """Add independent N(0, 2^2)*sigma Gaussian noise to a noise-free obs.dat.
    Returns (nominal_draw_rms, solver_residual_rms) where solver_residual_rms matches
    the log-resistivity / relative-error definition used by inv2d and SimPEG (2.0234 on M2)."""
    rng = np.random.default_rng(seed)
    out = []
    sq_draw = 0.0
    sq_solver = 0.0
    n_dat = 0
    for line in src.read_text(encoding="utf-8").splitlines(keepends=True):
        s = line.strip()
        if s and not s.startswith((">", "#")):
            p = line.split()
            comp, val, sig = p[7], float(p[8]), float(p[9])
            eps = float(rng.normal(0.0, 2.0))
            if comp.startswith("RHO"):
                log_sig = (sig / max(val, 1e-12)) / np.log(10.0)
                val_noisy = max(1e-4, val * (10.0 ** (eps * log_sig)))
                p[8] = f"{val_noisy:.16e}"
                # inv2d/SimPEG relative error bar = sig / val_noisy on ln(rho)
                r_solver = (np.log(val_noisy) - np.log(max(val, 1e-12))) / max(sig / val_noisy, 1e-12)
            else:
                val_noisy = val + eps * sig
                p[8] = f"{val_noisy:.16e}"
                r_solver = eps
            sq_draw += eps * eps
            sq_solver += r_solver * r_solver
            n_dat += 1
            out.append(" ".join(p) + "\n")
        else:
            out.append(line)
    dst.write_text("".join(out), encoding="utf-8")
    return float(np.sqrt(sq_draw / max(n_dat, 1))), float(np.sqrt(sq_solver / max(n_dat, 1)))


def make_tm_only_obs(src: pathlib.Path, dst: pathlib.Path) -> int:
    """Mask TE entries (RHOXY, PHSXY), keeping only TM apparent resistivity and phase."""
    out = []
    kept = 0
    for line in src.read_text(encoding="utf-8").splitlines(keepends=True):
        s = line.strip()
        if not s or s.startswith((">", "#")):
            out.append(line)
            continue
        p = line.split()
        if p[7] in ("RHOYX", "PHSYX"):
            out.append(line)
            kept += 1
    dst.write_text("".join(out), encoding="utf-8")
    return kept


def prepare_case(case: str, out_root: pathlib.Path) -> pathlib.Path:
    cdir = out_root / case
    cdir.mkdir(parents=True, exist_ok=True)
    m1_dir = REPO / "examples" / "m1_commemi2d1"
    m2_dir = REPO / "examples" / "m2_threeblock"
    base_dir = m1_dir if case in ("R1c", "R1d") else m2_dir

    fine_mesh = cdir / "fine.mesh"
    coarse_mesh = cdir / "coarse.mesh"
    obs_dat = cdir / "obs.dat"

    extra_ctl = []
    if case in ("R1a", "R1c"):
        scale_mesh_rho(base_dir / "fine.mesh", fine_mesh, 10.0)
        scale_mesh_rho(base_dir / "coarse.mesh", coarse_mesh, 10.0)
        shutil.copy2(base_dir / "obs.dat", obs_dat)
    elif case in ("R1b", "R1d"):
        scale_mesh_rho(base_dir / "fine.mesh", fine_mesh, 0.1)
        scale_mesh_rho(base_dir / "coarse.mesh", coarse_mesh, 0.1)
        shutil.copy2(base_dir / "obs.dat", obs_dat)
    elif case in ("R2a", "R2b"):
        shutil.copy2(m2_dir / "fine.mesh", fine_mesh)
        shutil.copy2(m2_dir / "coarse.mesh", coarse_mesh)
        n_out = make_outlier_obs(m2_dir / "obs.dat", obs_dat, frac=0.05, seed=SEED)
        print(f"[{case}] injected {n_out} outliers (seed={SEED}) -> {obs_dat}")
        if case == "R2b":
            extra_ctl.append("huber_delta 1.5")
    elif case == "R3a":
        shutil.copy2(m2_dir / "fine.mesh", fine_mesh)
        shutil.copy2(m2_dir / "coarse.mesh", coarse_mesh)
        make_scaled_sigma_obs(m2_dir / "obs.dat", obs_dat, scale=0.5)
    elif case == "R3b":
        shutil.copy2(m2_dir / "fine.mesh", fine_mesh)
        shutil.copy2(m2_dir / "coarse.mesh", coarse_mesh)
        draw_rms, true_rms = make_noise2sigma_obs(m2_dir / "obs.dat", obs_dat, seed=SEED)
        print(f"[{case}] injected 2x Gaussian noise (seed={SEED}, solver-metric true RMS={true_rms:.4f}, "
              f"nominal draw RMS={draw_rms:.4f}) -> {obs_dat}")
    elif case == "R4":
        shutil.copy2(m2_dir / "fine.mesh", fine_mesh)
        shutil.copy2(m2_dir / "coarse.mesh", coarse_mesh)
        n_kept = make_tm_only_obs(m2_dir / "obs.dat", obs_dat)
        print(f"[{case}] kept {n_kept} TM-only entries -> {obs_dat}")
    else:
        raise ValueError(f"Unknown case {case}")

    ctl = cdir / "run.ctl"
    ctl_lines = [
        "data obs.dat",
        "mesh fine.mesh",
        "coarse_mesh coarse.mesh",
        "output out",
        "forward_discretization hp3",
        "nested_mgopt 1",
        "adaptive 1",
        "model smooth",
        "algorithm lbfgs",
        "lambda0 auto",
        "rms_target 1.0",
        *extra_ctl,
    ]
    ctl.write_text("\n".join(ctl_lines) + "\n", encoding="utf-8")
    return ctl


def find_fwd_lib(build_dir: pathlib.Path) -> pathlib.Path:
    for ext in ("dylib", "so"):
        cand = build_dir / "psmt2d_fwd" / f"libpsmt2d_fwd.{ext}"
        if cand.exists():
            return cand
    raise FileNotFoundError(f"libpsmt2d_fwd.{{dylib,so}} not found under {build_dir}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Prepare and optionally run ESM Table S6-S7 non-ideal tests.")
    ap.add_argument("--out-root", type=pathlib.Path, required=True, help="Directory to create perturbed case folders")
    ap.add_argument("--cases", nargs="+", choices=CASES, default=list(CASES), help="Cases to prepare/run")
    ap.add_argument("--prepare-only", action="store_true", help="Only write perturbed meshes/obs.dat/run.ctl")
    ap.add_argument("--build-dir", type=pathlib.Path, default=REPO / "build", help="CMake build directory")
    ap.add_argument("--threads", type=int, default=1, help="Frequency-level threads (PSMT2D_FREQ_THREADS)")
    args = ap.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    for case in args.cases:
        ctl = prepare_case(case, args.out_root)
        if args.prepare_only:
            print(f"[{case}] prepared {ctl}")
            continue
        inv2d_bin = args.build_dir / "inv2d" / "inv2d"
        fwd_lib = find_fwd_lib(args.build_dir)
        env = os.environ.copy()
        env.update({
            "INV2D_MT2D_LIB": str(fwd_lib),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_THREADING_LAYER": "SEQUENTIAL",
            "KMP_USE_SHM": "0",
            "PSMT2D_FREQ_THREADS": str(args.threads),
        })
        print(f"[{case}] running {inv2d_bin} {ctl} (threads={args.threads}) ...", flush=True)
        subprocess.run([str(inv2d_bin), str(ctl.name)], cwd=ctl.parent, env=env, check=True)
        st_path = ctl.parent / "out" / "mgopt_state.json"
        if st_path.exists():
            s = json.loads(st_path.read_text(encoding="utf-8"))
            print(f"[{case}] DONE rms={s['final_rms']:.4f} phi_m={s['final_phi_m']:.2f} "
                  f"fwd=({s['fine_fwd']}f,{s['coarse_fwd']}c) wall={s['wall_s']:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
