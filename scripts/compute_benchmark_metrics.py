#!/usr/bin/env python3
# Copyright (c) 2026 Peijie Wang et al.
# SPDX-License-Identifier: LGPL-3.0-or-later
# See LICENSE and COPYING for full terms.
"""Deterministic common-grid post-processing comparing piecewise-linear (P1)
triangle interpolation against native C1 Powell-Sabin quadratic spline
evaluation for Table 2, Table 3, M5, and Table S10 metrics.

Usage:
  python3 scripts/compute_benchmark_metrics.py \
      --mesh examples/coprod2/reference_models/ours_model.mesh \
      --case coprod2
"""
from __future__ import annotations

import argparse
import pathlib
import numpy as np
from matplotlib.tri import Triangulation, LinearTriInterpolator

from verify_quadrature_and_adjoint import (
    read_mesh,
    estimate_vertex_gradients_inv_dist,
    build_edge_split_points,
    ps_eval_on_triangle,
)

REPO = pathlib.Path(__file__).resolve().parent.parent

ROI_SPECS = {
    "m1_commemi2d1": (-4000.0, 4000.0, 241, 50.0, 4000.0, 121),
    "m2_threeblock": (-35000.0, 35000.0, 281, 100.0, 12000.0, 120),
    "m3_dipping": (-13000.0, 13000.0, 261, 100.0, 7000.0, 140),
    "m4_continuous": (-13000.0, 13000.0, 261, 100.0, 7000.0, 140),
    "coprod2": (0.0, 406000.0, 204, 500.0, 45000.0, 90),
}


def eval_ps_grid(verts: np.ndarray, earth_tris: np.ndarray, log_rho: np.ndarray,
                 yy: np.ndarray, zz: np.ndarray) -> np.ndarray:
    """Evaluate the native C1 Powell-Sabin quadratic spline field at (yy, zz)."""
    tri_obj = Triangulation(verts[:, 0], verts[:, 1], earth_tris)
    finder = tri_obj.get_trifinder()
    tids = finder(yy, zz).ravel()
    pts_y = yy.ravel()
    pts_z = zz.ravel()
    out = np.full(len(tids), np.nan, dtype=float)

    g_v = estimate_vertex_gradients_inv_dist(verts, earth_tris, log_rho)
    _, split, _ = build_edge_split_points(verts, earth_tris)

    valid_mask = tids >= 0
    order = np.argsort(tids[valid_mask])
    v_idx = np.flatnonzero(valid_mask)[order]
    v_tids = tids[v_idx]
    uniq_t, starts, counts = np.unique(v_tids, return_index=True, return_counts=True)

    for tid, st, cnt in zip(uniq_t, starts, counts):
        tri = earth_tris[tid]
        xy = verts[tri, :2]
        c_xy = xy.mean(axis=0)
        r_edge = np.zeros((3, 2))
        for k in range(3):
            i, j = int(tri[(k + 1) % 3]), int(tri[(k + 2) % 3])
            key = (i, j) if i < j else (j, i)
            r_edge[k] = split[key]
        sl = v_idx[st:st + cnt]
        qpts = np.column_stack([pts_y[sl], pts_z[sl]])
        out[sl] = ps_eval_on_triangle(qpts, log_rho[tri], g_v[tri], xy, c_xy, r_edge)
    return out.reshape(yy.shape)


def roi_roughness(grid: np.ndarray, dy: float, dz: float) -> float:
    gx = np.diff(grid, axis=1) / dy
    gz = np.diff(grid, axis=0) / dz
    # Cell-centered gradient squared integral matching common-grid benchmark convention
    gx_c = 0.5 * (gx[:-1, :] + gx[1:, :])
    gz_c = 0.5 * (gz[:, :-1] + gz[:, 1:])
    return float(np.nansum((gx_c ** 2 + gz_c ** 2) * (dy * dz)))


def main() -> int:
    ap = argparse.ArgumentParser(description="Compare P1 linear vs native C1 PS spline evaluation on unified ROI grids.")
    ap.add_argument("--mesh", type=pathlib.Path, required=True)
    ap.add_argument("--case", choices=sorted(ROI_SPECS.keys()), required=True)
    args = ap.parse_args()

    verts, tris, _ = read_mesh(args.mesh)
    earth_tris = tris[tris[:, 3] > 0, :3]
    log_rho = np.log10(np.maximum(verts[:, 2], 1e-12))

    y0, y1, ny, z0, z1, nz = ROI_SPECS[args.case]
    ys = np.linspace(y0, y1, ny)
    zs = np.linspace(z0, z1, nz)
    yy, zz = np.meshgrid(ys, zs)
    dy, dz = ys[1] - ys[0], zs[1] - zs[0]

    tri_obj = Triangulation(verts[:, 0], verts[:, 1], earth_tris)
    p1_grid = np.asarray(LinearTriInterpolator(tri_obj, log_rho)(yy, zz), dtype=float)
    ps_grid = eval_ps_grid(verts, earth_tris, log_rho, yy, zz)

    diff = ps_grid - p1_grid
    r_p1 = roi_roughness(p1_grid, dy, dz)
    r_ps = roi_roughness(ps_grid, dy, dz)
    print(f"[{args.case}] {args.mesh.name}:")
    print(f"  |PS - P1| log10(rho): rms={np.sqrt(np.nanmean(diff**2)):.5f}, max={np.nanmax(np.abs(diff)):.5f}")
    print(f"  ROI roughness: P1={r_p1:.3f}, native C1 PS={r_ps:.3f}, rel_diff={(r_ps-r_p1)/r_p1*100:+.2f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
