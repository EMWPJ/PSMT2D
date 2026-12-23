#!/usr/bin/env python3
# Copyright (c) 2026 Peijie Wang et al.
# SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
# See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.
"""Build and verify Model M5 (2D Ridge-and-Valley Topography Benchmark) for PSMT2D.

Topography z_surf(y) (z positive downward, meters):
  - Mountain ridge (hill): peak -800 m (800 m elevation) at y = -4.0 km (sigma = 2.2 km)
  - Deep valley: floor +400 m (-400 m elevation) at y = +4.5 km (sigma = 2.2 km)
  - Smooth cosine/tanh taper to z = 0 for |y| > 15 km so lateral padding is flat
  - Total topographic relief: 1,200 m; max slope ~16 deg

Subsurface true resistivity (background 100 ohm-m):
  - Sub-ridge conductor: 5 ohm-m in y in [-6.5, -1.5] km, z in [1.0, 3.2] km
  - Sub-valley resistor: 1000 ohm-m in y in [2.0, 7.0] km, z in [1.2, 3.5] km
  (smooth 180 m transition half-width so C1 Powell-Sabin splines represent it cleanly)
"""
import json
import os
import pathlib
import subprocess
import sys
import numpy as np
import triangle

ROOT = pathlib.Path(__file__).resolve().parent.parent
M5_DIR = ROOT / "examples/m5_topography"
M5_DIR.mkdir(parents=True, exist_ok=True)

SYNTH_BIN = str(ROOT / "build/inv2d/inv2d_synth")
INV2D_BIN = str(ROOT / "build/inv2d/inv2d")


def _find_fwd_lib() -> str:
    exts = ("dylib", "so") if sys.platform == "darwin" else ("so", "dylib")
    for ext in exts:
        cand = ROOT / "build/psmt2d_fwd" / f"libpsmt2d_fwd.{ext}"
        if cand.exists():
            return str(cand)
    return str(ROOT / "build/psmt2d_fwd" / f"libpsmt2d_fwd.{exts[0]}")


FWD_LIB = _find_fwd_lib()

ENV = os.environ.copy()
ENV["INV2D_MT2D_LIB"] = FWD_LIB
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    ENV[v] = "1"
ENV["KMP_USE_SHM"] = "0"
ENV["MKL_THREADING_LAYER"] = "SEQUENTIAL"

M5_STATIONS = np.linspace(-12000.0, 12000.0, 31)
M5_FREQS = np.geomspace(0.01, 100.0, 20)


def z_topo(y_m):
    """Surface elevation z_surf(y) in meters (z positive downward: ridge < 0, valley > 0)."""
    y = np.asarray(y_m, dtype=float)
    ridge = -800.0 * np.exp(-0.5 * ((y + 4000.0) / 2200.0) ** 2)
    valley = +400.0 * np.exp(-0.5 * ((y - 4500.0) / 2200.0) ** 2)
    taper = 0.5 * (1.0 - np.tanh((np.abs(y) - 14500.0) / 1500.0))
    z = (ridge + valley) * taper
    return np.where(np.abs(y) > 22000.0, 0.0, z)


def eval_m5_truth_log10rho(Y_m, Z_m):
    """True log10(rho) for M5: 100 ohm-m host + 5 ohm-m sub-ridge conductor + 1000 ohm-m sub-valley resistor."""
    y = np.asarray(Y_m, dtype=float) / 1000.0
    z = np.asarray(Z_m, dtype=float) / 1000.0
    w = 0.18  # 180 m smooth transition half-width

    def smooth_box(yc, zc, y0, y1, z0, z1):
        sy = 0.5 * (np.tanh((yc - y0) / w) - np.tanh((yc - y1) / w))
        sz = 0.5 * (np.tanh((zc - z0) / w) - np.tanh((zc - z1) / w))
        return sy * sz

    cond = smooth_box(y, z, -6.5, -1.5, 1.0, 3.2)   # 5 ohm-m -> log10 = 0.699 -> delta = -1.301
    res = smooth_box(y, z, 2.0, 7.0, 1.2, 3.5)      # 1000 ohm-m -> log10 = 3.0 -> delta = +1.0
    return 2.0 + (np.log10(5.0) - 2.0) * cond + (np.log10(1000.0) - 2.0) * res


def write_inv2d_mesh(path, V, T, attr, vrho, stat_idx):
    with open(path, "w") as f:
        f.write("# inv2d mesh 1\n")
        f.write(f"{len(V)} {len(T)} {len(stat_idx)}\n")
        for i in range(len(V)):
            f.write(f"{V[i,0]:.16e} {V[i,1]:.16e} {vrho[i]:.16e}\n")
        for i in range(len(T)):
            f.write(f"{T[i,0]} {T[i,1]} {T[i,2]} {attr[i]}\n")
        for s in stat_idx:
            f.write(f"{s}\n")


def build_m5_mesh(dst_path, roi_area, outer_area, air_area, use_topo=True,
                  is_truth=False, surf_subdiv=1):
    # Surface x-coordinates: padding + stations (optionally subdivided between stations for smooth topo)
    x_left = M5_STATIONS[0] - np.geomspace(1000.0, 200000.0, 11)[::-1]
    x_right = M5_STATIONS[-1] + np.geomspace(1000.0, 200000.0, 11)
    if surf_subdiv > 1:
        core_x = np.linspace(M5_STATIONS[0], M5_STATIONS[-1], (len(M5_STATIONS) - 1) * surf_subdiv + 1)
    else:
        core_x = M5_STATIONS.copy()
    surf_x = np.concatenate([x_left, core_x, x_right])
    surf_z = z_topo(surf_x) if use_topo else np.zeros_like(surf_x)
    n_surf = len(surf_x)

    pts = [[float(surf_x[i]), float(surf_z[i])] for i in range(n_surf)]
    segs = [[i, i + 1] for i in range(n_surf - 1)]
    z_air, z_bot = -25000.0, 220000.0
    i_atl = len(pts); pts.append([float(surf_x[0]), z_air])
    i_atr = len(pts); pts.append([float(surf_x[-1]), z_air])
    i_ebr = len(pts); pts.append([float(surf_x[-1]), z_bot])
    i_ebl = len(pts); pts.append([float(surf_x[0]), z_bot])
    segs += [[0, i_atl], [i_atl, i_atr], [i_atr, n_surf - 1],
             [n_surf - 1, i_ebr], [i_ebr, i_ebl], [i_ebl, 0]]

    # ROI box beneath surface: y in [-16, 16] km, z down to 9 km
    i_rl0 = int(np.argmin(np.abs(surf_x - (-16000.0))))
    i_rr0 = int(np.argmin(np.abs(surf_x - 16000.0)))
    i_rl = len(pts); pts.append([float(surf_x[i_rl0]), 9000.0])
    i_rr = len(pts); pts.append([float(surf_x[i_rr0]), 9000.0])
    segs += [[i_rl0, i_rl], [i_rl, i_rr], [i_rr, i_rr0]]

    regions = [
        [0.0, -12000.0, -1, air_area],
        [0.0, 4500.0, 1, roi_area],
        [0.0, 40000.0, 2, outer_area],
    ]
    res = triangle.triangulate(
        {"vertices": np.array(pts), "segments": np.array(segs), "regions": np.array(regions)},
        "pq28Aa"
    )
    V, T = res["vertices"], res["triangles"]
    A = res["triangle_attributes"].ravel().astype(int)
    attr = np.where(A < 0, -1, 1)

    stat_z = z_topo(M5_STATIONS) if use_topo else np.zeros_like(M5_STATIONS)
    stat_idx = [int(np.argmin((V[:, 0] - M5_STATIONS[k]) ** 2 + (V[:, 1] - stat_z[k]) ** 2))
                for k in range(len(M5_STATIONS))]
    max_stat_err = max(np.hypot(V[stat_idx[k], 0] - M5_STATIONS[k], V[stat_idx[k], 1] - stat_z[k])
                       for k in range(len(M5_STATIONS)))
    assert max_stat_err < 1e-6, f"Station vertex mismatch: {max_stat_err}"

    earth_v = np.zeros(len(V), dtype=bool)
    for ti, tri in enumerate(T):
        if attr[ti] > 0:
            earth_v[tri] = True
    if is_truth:
        vrho = np.where(earth_v, 10.0 ** eval_m5_truth_log10rho(V[:, 0], V[:, 1]), 1e6)
    else:
        vrho = np.where(earth_v, 100.0, 1e6)
    write_inv2d_mesh(dst_path, V, T, attr, vrho, stat_idx)
    n_earth = int(earth_v.sum())
    print(f"[{dst_path.name}] verts={len(V)} tris={len(T)} earth_verts={n_earth}", flush=True)
    return n_earth, len(V), len(T)


def add_gaussian_noise(clean_dat, obs_dat, rho_rel=0.05, phs_deg=1.5, seed=20261206):
    rng = np.random.default_rng(seed)
    out = []
    n_data = 0
    for line in pathlib.Path(clean_dat).read_text().splitlines(keepends=True):
        s = line.strip()
        if not s or s.startswith((">", "#")):
            out.append(line)
            continue
        p = line.split()
        comp, val = p[7], float(p[8])
        if comp.startswith("RHO"):
            sig = max(1e-6, rho_rel * val)
            noisy = max(1e-4, val * np.exp(rng.normal(0.0, rho_rel)))
            p[8] = f"{noisy:.16e}"; p[9] = f"{sig:.16e}"
        else:
            sig = phs_deg
            noisy = val + rng.normal(0.0, sig)
            p[8] = f"{noisy:.16e}"; p[9] = f"{sig:.16e}"
        out.append(" ".join(p) + "\n")
        n_data += 1
    pathlib.Path(obs_dat).write_text("".join(out))
    return n_data


def parse_dat(path):
    d = {}
    for line in pathlib.Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith((">", "#")):
            continue
        p = line.split()
        d[(round(float(p[0]), 8), round(float(p[4]), 2), p[7])] = float(p[8])
    return d


def main():
    # Report exact topographic relief & max slope
    y_dense = np.linspace(-15000.0, 15000.0, 3001)
    z_dense = z_topo(y_dense)
    dz_dy = np.gradient(z_dense, y_dense)
    relief_m = float(z_dense.max() - z_dense.min())
    max_slope_deg = float(np.rad2deg(np.arctan(np.max(np.abs(dz_dy)))))
    print(f"=== M5 Topography: relief={relief_m:.1f} m (z in [{z_dense.min():.1f}, {z_dense.max():.1f}] m), max_slope={max_slope_deg:.2f} deg ===", flush=True)

    # 1. Build meshes
    build_m5_mesh(M5_DIR / "synth_ref.mesh", roi_area=2.8e4, outer_area=2.5e8, air_area=1.5e8, use_topo=True, is_truth=True, surf_subdiv=4)
    build_m5_mesh(M5_DIR / "fine.mesh",      roi_area=5.5e4, outer_area=6.0e8, air_area=2.5e8, use_topo=True, is_truth=False, surf_subdiv=2)
    build_m5_mesh(M5_DIR / "coarse.mesh",    roi_area=6.5e5, outer_area=1.2e9, air_area=5.0e8, use_topo=True, is_truth=False, surf_subdiv=1)

    # Homogeneous topographic half-space meshes for Physics Test A
    build_m5_mesh(M5_DIR / "homog_ref.mesh",  roi_area=2.8e4, outer_area=2.5e8, air_area=1.5e8, use_topo=True, is_truth=False, surf_subdiv=4)
    build_m5_mesh(M5_DIR / "homog_fine.mesh", roi_area=5.5e4, outer_area=6.0e8, air_area=2.5e8, use_topo=True, is_truth=False, surf_subdiv=2)

    # Flat-surface control meshes (for flat-surface assumption comparison)
    build_m5_mesh(M5_DIR / "flat_fine.mesh",   roi_area=5.5e4, outer_area=6.0e8, air_area=2.5e8, use_topo=False, is_truth=False, surf_subdiv=2)
    build_m5_mesh(M5_DIR / "flat_coarse.mesh", roi_area=6.5e5, outer_area=1.2e9, air_area=5.0e8, use_topo=False, is_truth=False, surf_subdiv=1)

    freq_arg = ",".join(f"{f:.8g}" for f in M5_FREQS)

    # 2. Physics Test A: Homogeneous 100 ohm-m topographic half-space
    print("\n=== Physics Test A: Homogeneous 100 ohm-m Topographic Half-Space ===", flush=True)
    subprocess.run([SYNTH_BIN, "--hp3", str(M5_DIR / "homog_ref.mesh"),  str(M5_DIR / "homog_ref.dat"),  freq_arg], env=ENV, check=True)
    subprocess.run([SYNTH_BIN, "--hp3", str(M5_DIR / "homog_fine.mesh"), str(M5_DIR / "homog_fine.dat"), freq_arg], env=ENV, check=True)

    d_ref = parse_dat(M5_DIR / "homog_ref.dat")
    d_fine = parse_dat(M5_DIR / "homog_fine.dat")
    rho_errs, phs_errs = [], []
    for k, vref in d_ref.items():
        vf = d_fine[k]
        if k[2].startswith("RHO"):
            rho_errs.append(abs(vf - vref) / vref)
        else:
            phs_errs.append(abs(vf - vref))
    print(f"Mesh convergence (homog_fine vs homog_ref): max_rel_rho={100*max(rho_errs):.3f}%, med_rel_rho={100*np.median(rho_errs):.4f}%, max_phs={max(phs_errs):.3f} deg, med_phs={np.median(phs_errs):.4f} deg", flush=True)

    # Print topographic distortion at f=10 Hz (T=0.1s) and f=100 Hz (T=0.01s)
    for f_chk in (M5_FREQS[-1], M5_FREQS[-5], M5_FREQS[0]):
        T_chk = round(1.0 / f_chk, 8)
        y_crest = M5_STATIONS[int(np.argmin(np.abs(M5_STATIONS - (-4000.0))))]
        y_valley = M5_STATIONS[int(np.argmin(np.abs(M5_STATIONS - 4800.0)))]
        y_flank = M5_STATIONS[0]
        print(f"  f={f_chk:.3g} Hz | Crest (y={y_crest/1e3:+.1f}km): TM={d_ref[(T_chk, y_crest, 'RHOYX')]:.1f}, TE={d_ref[(T_chk, y_crest, 'RHOXY')]:.1f} | "
              f"Valley (y={y_valley/1e3:+.1f}km): TM={d_ref[(T_chk, y_valley, 'RHOYX')]:.1f}, TE={d_ref[(T_chk, y_valley, 'RHOXY')]:.1f} | "
              f"Flank (y={y_flank/1e3:+.1f}km): TM={d_ref[(T_chk, y_flank, 'RHOYX')]:.1f}, TE={d_ref[(T_chk, y_flank, 'RHOXY')]:.1f}", flush=True)

    # 3. Synthesize M5 noisy observations on independent refined topographic mesh
    print("\n=== Generating M5 Synthetic Data ===", flush=True)
    subprocess.run([SYNTH_BIN, "--hp3", str(M5_DIR / "synth_ref.mesh"), str(M5_DIR / "clean.dat"), freq_arg], env=ENV, check=True)
    n_data = add_gaussian_noise(M5_DIR / "clean.dat", M5_DIR / "obs.dat", rho_rel=0.05, phs_deg=1.5, seed=20261206)
    print(f"Generated obs.dat with {n_data} data points (5% rho_a, 1.5 deg phase)", flush=True)

    # Write control files
    (M5_DIR / "run.ctl").write_text(
        "data obs.dat\nmesh fine.mesh\ncoarse_mesh coarse.mesh\noutput out\n"
        "forward_discretization hp3\nnested_mgopt 1\nadaptive 1\nmodel smooth\n"
        "algorithm lbfgs\nlambda0 auto\nrms_target 1.0\n"
    )
    (M5_DIR / "run_flat.ctl").write_text(
        "data obs.dat\nmesh flat_fine.mesh\ncoarse_mesh flat_coarse.mesh\noutput out_flat\n"
        "forward_discretization hp3\nnested_mgopt 1\nadaptive 1\nmodel smooth\n"
        "algorithm lbfgs\nlambda0 auto\nrms_target 1.0\n"
    )
    print("Wrote run.ctl and run_flat.ctl", flush=True)


if __name__ == "__main__":
    main()
