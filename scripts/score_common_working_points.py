#!/usr/bin/env python3
# Copyright (c) 2026 Peijie Wang et al.
# SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
# See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.
"""Unified offline scorer for PSMT2D and SimPEG benchmark outputs.

Computes under a single consistent convention:
  1. Key-matched (site, period, component) pairing with 1-to-1 bijection,
     duplicate/missing-key rejection, station-coordinate validation, and
     explicit reporting of reordered rows (or rejection with --strict-order).
  2. Unwrapped and modulo-180-degree wrapped L2 RMS plus Huber effective RMS_eff.
  3. Per-component (RHOXY, PHSXY, RHOYX, PHSYX) RMS and signed mean residual.
  4. Optional common-grid ROI log10(rho) RMSE and target-domain roughness
     (sum((d/dy)^2 + (d/dz)^2) * dy * dz via numpy.gradient, matching Table 2:
     piecewise-linear for triangular inv2d meshes, bilinear RegularGridInterpolator
     for SimPEG tensor meshes).

Usage:
  python3 scripts/score_common_working_points.py \
      --obs examples/coprod2/obs.dat \
      --pred examples/coprod2/out/predicted.dat \
      --mesh examples/coprod2/out/model.mesh \
      --case coprod2

  # Run built-in regression test (including swapped-row identity check)
  python3 scripts/score_common_working_points.py --self-test
"""
from __future__ import annotations

import argparse
import json
import pathlib
import tempfile
import numpy as np


def parse_modem(path: pathlib.Path):
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        s = line.strip()
        if not s or s.startswith((">", "#")):
            continue
        p = s.split()
        if len(p) < 10:
            raise ValueError(f"{path}:{lineno}: expected >=10 fields, got {len(p)}")
        rows.append((float(p[0]), p[1], float(p[4]), p[7], float(p[8]), float(p[9]), lineno))
    return rows


def _datum_key(row: tuple) -> tuple[str, float, str]:
    per, site, _x_m, comp = row[0], row[1], row[2], row[3]
    return (site, round(per, 6), comp)


def score_predictions(
    obs_path: pathlib.Path,
    pred_path: pathlib.Path,
    huber_delta: float = 1.5,
    strict_order: bool = False,
    coord_tol_m: float = 1.0,
) -> dict:
    obs = parse_modem(obs_path)
    pred = parse_modem(pred_path)

    obs_map: dict[tuple[str, float, str], tuple[int, tuple]] = {}
    for idx, row in enumerate(obs):
        key = _datum_key(row)
        if key in obs_map:
            raise ValueError(f"Duplicate observation key {key} at {obs_path}:{row[6]}")
        obs_map[key] = (idx, row)

    pred_map: dict[tuple[str, float, str], tuple[int, tuple]] = {}
    for idx, row in enumerate(pred):
        key = _datum_key(row)
        if key in pred_map:
            raise ValueError(f"Duplicate prediction key {key} at {pred_path}:{row[6]}")
        pred_map[key] = (idx, row)

    missing = sorted(set(obs_map) - set(pred_map))
    extra = sorted(set(pred_map) - set(obs_map))
    if missing or extra:
        raise ValueError(
            f"Observation/prediction key mismatch: {len(missing)} missing (e.g. {missing[:3]}), "
            f"{len(extra)} extra (e.g. {extra[:3]})"
        )

    r_un = np.zeros(len(obs))
    r_wr = np.zeros(len(obs))
    comps = []
    wrap_diff = 0
    reordered_rows = 0

    for idx, o in enumerate(obs):
        key = _datum_key(o)
        p_idx, p = pred_map[key]
        if p_idx != idx:
            reordered_rows += 1
            if strict_order:
                raise ValueError(
                    f"Row order mismatch for key {key}: obs index {idx} ({obs_path}:{o[6]}) "
                    f"!= pred index {p_idx} ({pred_path}:{p[6]})"
                )
        if abs(o[2] - p[2]) > coord_tol_m:
            raise ValueError(
                f"Station coordinate mismatch for key {key}: obs x={o[2]} m vs pred x={p[2]} m "
                f"(tolerance {coord_tol_m} m)"
            )
        comp, ov, oe, pv = o[3], o[4], o[5], p[4]
        comps.append(comp)
        if comp.startswith("RHO"):
            sig_ln = oe / max(ov, 1e-12)
            r = (np.log(max(ov, 1e-30)) - np.log(max(pv, 1e-30))) / sig_ln
            r_un[idx] = r
            r_wr[idx] = r
        else:
            d_un = ov - pv
            d_wr = ((ov - pv + 90.0) % 180.0) - 90.0
            if abs(d_wr - d_un) > 1e-6:
                wrap_diff += 1
            r_un[idx] = d_un / oe
            r_wr[idx] = d_wr / oe

    abs_r = np.abs(r_wr)
    huber_loss = np.where(abs_r <= huber_delta, 0.5 * r_wr * r_wr, huber_delta * (abs_r - 0.5 * huber_delta))

    comps_arr = np.array(comps)
    by_comp = {}
    for c in sorted(set(comps)):
        m = comps_arr == c
        by_comp[c] = {
            "rms": round(float(np.sqrt(np.mean(r_wr[m] ** 2))), 6),
            "mean_signed": round(float(np.mean(r_wr[m])), 4),
            "count": int(m.sum()),
        }

    return {
        "n_data": len(obs),
        "reordered_rows": int(reordered_rows),
        "rms_l2_unwrapped": round(float(np.sqrt(np.mean(r_un ** 2))), 6),
        "rms_l2_wrapped180": round(float(np.sqrt(np.mean(r_wr ** 2))), 6),
        "wrap_diff_count": int(wrap_diff),
        f"rms_huber_{huber_delta:g}": round(float(np.sqrt(2.0 * np.mean(huber_loss))), 6),
        "gt_4sigma_count": int(np.sum(abs_r > 4.0)),
        "gt_4sigma_pct": round(float(100.0 * np.mean(abs_r > 4.0)), 2),
        "by_component": by_comp,
    }


def eval_truth(case: str, X: np.ndarray, Z: np.ndarray) -> np.ndarray | None:
    if case == "m1_commemi2d1":
        t = np.full_like(X, np.log10(100.0))
        t[(np.abs(X) <= 500.0) & (Z >= 250.0) & (Z <= 2250.0)] = np.log10(0.5)
        return t
    if case == "m2_threeblock":
        t = np.full_like(X, np.log10(100.0))
        t[(X >= -25000.0) & (X <= -5000.0) & (Z >= 1000.0) & (Z <= 3500.0)] = np.log10(10.0)
        t[(X >= 0.0) & (X <= 15000.0) & (Z >= 0.0) & (Z <= 2000.0)] = np.log10(1000.0)
        t[(X >= -20000.0) & (X <= 20000.0) & (Z >= 5000.0) & (Z <= 8000.0)] = np.log10(1.0)
        return t
    if case == "m3_dipping":
        from matplotlib.path import Path as MplPath

        polys = [
            (np.array([[-10000.0, 500.0], [-2500.0, 500.0], [-2500.0, 1800.0], [-10000.0, 1800.0]]), 10.0),
            (np.array([[5000.0, 800.0], [10500.0, 800.0], [10500.0, 4200.0], [5000.0, 4200.0]]), 1000.0),
            (np.array([[-2000.0, 1000.0], [0.0, 1000.0], [4500.0, 5500.0], [2500.0, 5500.0]]), 2.0),
        ]
        pts = np.column_stack([X.ravel(), Z.ravel()])
        t = np.full(len(pts), np.log10(100.0))
        for poly, rho in polys:
            t[MplPath(poly).contains_points(pts)] = np.log10(rho)
        return t.reshape(X.shape)
    if case == "m4_continuous":
        x = X / 1000.0
        z = np.maximum(0.0, Z / 1000.0)
        z_fold = 1.8 + 0.75 * np.cos(2.0 * np.pi * (x - 2.0) / 16.0)
        bg = 1.65 + 0.45 * np.tanh((z - z_fold) / 0.85)
        dx1, dz1 = (x + 3.0), (z - 3.3)
        c, s = np.cos(np.deg2rad(25.0)), np.sin(np.deg2rad(25.0))
        u1, v1 = c * dx1 + s * dz1, -s * dx1 + c * dz1
        plume = -1.65 * np.exp(-0.5 * ((u1 / 2.2) ** 2 + (v1 / 1.4) ** 2))
        dome = 1.15 * np.exp(-0.5 * (((x - 5.5) / 2.6) ** 2 + ((z - 2.7) / 1.5) ** 2))
        r_far = np.sqrt((x / 18.0) ** 2 + (z / 10.0) ** 2)
        taper = 0.5 * (1.0 - np.tanh((r_far - 1.0) / 0.25))
        return np.clip(2.0 + taper * ((bg - 2.0) + plume + dome), 0.2, 3.3)
    return None


def score_mesh(mesh_path: pathlib.Path, case: str, eval_ps: bool = False) -> dict:
    from matplotlib.tri import Triangulation, LinearTriInterpolator
    from compute_benchmark_metrics import ROI_SPECS, read_mesh, eval_ps_grid

    verts, tris, _ = read_mesh(mesh_path)
    et = tris[tris[:, 3] > 0, :3]
    lr = np.log10(np.maximum(verts[:, 2], 1e-12))
    y0, y1, ny, z0, z1, nz = ROI_SPECS[case]
    ys, zs = np.linspace(y0, y1, ny), np.linspace(z0, z1, nz)
    X, Z = np.meshgrid(ys, zs)
    dy, dz = ys[1] - ys[0], zs[1] - zs[0]
    g_p1 = np.ma.filled(LinearTriInterpolator(Triangulation(verts[:, 0], verts[:, 1], et), lr)(X, Z), np.nan)
    dz_g, dy_g = np.gradient(g_p1, dz, dy)
    out = {"target_roughness_p1": round(float(np.nansum(dy_g ** 2 + dz_g ** 2) * dy * dz), 3)}
    tr = eval_truth(case, X, Z)
    if tr is not None:
        out["roi_rmse_p1"] = round(float(np.sqrt(np.nanmean((g_p1 - tr) ** 2))), 4)
    if eval_ps:
        g_ps = eval_ps_grid(verts, et, lr, X, Z)
        dz_p, dy_p = np.gradient(g_ps, dz, dy)
        out["target_roughness_ps"] = round(float(np.nansum(dy_p ** 2 + dz_p ** 2) * dy * dz), 3)
        if tr is not None:
            out["roi_rmse_ps"] = round(float(np.sqrt(np.nanmean((g_ps - tr) ** 2))), 4)
    return out


def score_simpeg_model(mesh_npz: pathlib.Path, model_npy: pathlib.Path, case: str) -> dict:
    """Evaluate a SimPEG tensor-mesh model via bilinear RegularGridInterpolator (Table 2 convention)."""
    import discretize
    from scipy.interpolate import RegularGridInterpolator
    from compute_benchmark_metrics import ROI_SPECS

    d = np.load(mesh_npz)
    mesh = discretize.TensorMesh([d["hx"], d["hz"]], x0=d["origin"])
    active = d["active"]
    mod = np.load(model_npy)
    y0, y1, ny, z0, z1, nz = ROI_SPECS[case]
    ys, zs = np.linspace(y0, y1, ny), np.linspace(z0, z1, nz)
    X, Z = np.meshgrid(ys, zs)
    dy, dz = ys[1] - ys[0], zs[1] - zs[0]
    nx_c, nz_c = mesh.shape_cells
    full = np.full(mesh.nC, np.nan)
    full[active] = -mod / np.log(10.0)
    grid2d_z = full.reshape((nx_c, nz_c), order="F")[:, ::-1]
    zs_c = -mesh.cell_centers_y[::-1]
    keep = zs_c > 0
    rgi = RegularGridInterpolator((mesh.cell_centers_x, zs_c[keep]), grid2d_z[:, keep],
                                  bounds_error=False, fill_value=np.nan)
    g_bi = rgi(np.column_stack([X.ravel(), Z.ravel()])).reshape(X.shape)
    dz_g, dy_g = np.gradient(g_bi, dz, dy)
    out = {"target_roughness_bilinear": round(float(np.nansum(dy_g ** 2 + dz_g ** 2) * dy * dz), 3)}
    tr = eval_truth(case, X, Z)
    if tr is not None:
        out["roi_rmse_bilinear"] = round(float(np.sqrt(np.nanmean((g_bi - tr) ** 2))), 4)
    return out


def run_self_test() -> None:
    """Regression test verifying key-based matching, swapped-row invariance, and strict-error rejection."""
    header = "> Off_Diagonal_Rho_Phase\n> exp(+iwt)\n> ohm-m\n> 0.0\n> 0.0 0.0\n> 4 2\n"
    obs_lines = [
        "10.0 s0 0 0 -1000.0 0 0 RHOXY 100.0 5.0\n",
        "10.0 s0 0 0 -1000.0 0 0 PHSXY 45.0 1.5\n",
        "10.0 s1 0 0  1000.0 0 0 RHOXY 50.0 2.5\n",
        "10.0 s1 0 0  1000.0 0 0 PHSXY 40.0 1.5\n",
    ]
    pred_lines = [
        "10.0 s0 0 0 -1000.0 0 0 RHOXY 105.0 5.0\n",
        "10.0 s0 0 0 -1000.0 0 0 PHSXY 46.5 1.5\n",
        "10.0 s1 0 0  1000.0 0 0 RHOXY 47.5 2.5\n",
        "10.0 s1 0 0  1000.0 0 0 PHSXY 38.5 1.5\n",
    ]
    with tempfile.TemporaryDirectory(prefix="psmt2d_scorer_test_") as td:
        td = pathlib.Path(td)
        obs_p = td / "obs.dat"
        pred_p = td / "pred.dat"
        swap_p = td / "pred_swapped.dat"
        dup_p = td / "pred_dup.dat"
        coord_p = td / "pred_badcoord.dat"
        obs_p.write_text(header + "".join(obs_lines), encoding="utf-8")
        pred_p.write_text(header + "".join(pred_lines), encoding="utf-8")
        # Swap two RHOXY rows across sites s0 and s1
        swapped = [pred_lines[2], pred_lines[1], pred_lines[0], pred_lines[3]]
        swap_p.write_text(header + "".join(swapped), encoding="utf-8")
        dup_p.write_text(header + "".join([pred_lines[0], pred_lines[0], pred_lines[2], pred_lines[3]]), encoding="utf-8")
        coord_p.write_text(header + "".join([pred_lines[0].replace("-1000.0", "-995.0")] + pred_lines[1:]), encoding="utf-8")

        r_orig = score_predictions(obs_p, pred_p)
        r_swap = score_predictions(obs_p, swap_p)
        assert r_orig["rms_l2_wrapped180"] == r_swap["rms_l2_wrapped180"], (
            f"Swapped rows changed RMS: {r_orig['rms_l2_wrapped180']} vs {r_swap['rms_l2_wrapped180']}"
        )
        assert r_orig["reordered_rows"] == 0 and r_swap["reordered_rows"] == 2

        for label, fn in [
            ("strict_order", lambda: score_predictions(obs_p, swap_p, strict_order=True)),
            ("duplicate_key", lambda: score_predictions(obs_p, dup_p)),
            ("coord_mismatch", lambda: score_predictions(obs_p, coord_p)),
        ]:
            try:
                fn()
            except ValueError:
                pass
            else:
                raise AssertionError(f"Expected ValueError for {label}")
    print("[PASS] score_common_working_points self-test (key matching, swapped-row invariance, strict rejection)")


def main() -> int:
    ap = argparse.ArgumentParser(description="Unified offline L2/Huber RMS and common-grid ROI scorer.")
    ap.add_argument("--self-test", action="store_true", help="Run built-in regression test and exit")
    ap.add_argument("--obs", type=pathlib.Path, default=None, help="Observed ModEM .dat file")
    ap.add_argument("--pred", type=pathlib.Path, default=None, help="Predicted ModEM .dat file")
    ap.add_argument("--mesh", type=pathlib.Path, default=None, help="Optional inv2d output model.mesh")
    ap.add_argument("--simpeg-mesh", type=pathlib.Path, default=None, help="Optional SimPEG mesh.npz")
    ap.add_argument("--simpeg-model", type=pathlib.Path, default=None, help="Optional SimPEG model.npy")
    ap.add_argument("--case", choices=["coprod2", "m1_commemi2d1", "m2_threeblock", "m3_dipping", "m4_continuous"], default=None, help="Benchmark ROI key")
    ap.add_argument("--eval-ps", action="store_true", help="Also evaluate native C1 Powell-Sabin spline field")
    ap.add_argument("--huber-delta", type=float, default=1.5, help="Huber threshold (default: 1.5)")
    ap.add_argument("--strict-order", action="store_true", help="Reject files whose row ordering differs")
    ap.add_argument("--coord-tol-m", type=float, default=1.0, help="Station coordinate tolerance in meters")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        return 0
    if not args.obs or not args.pred:
        ap.error("--obs and --pred are required unless --self-test is passed")

    res: dict = {
        "data_misfit": score_predictions(
            args.obs, args.pred, huber_delta=args.huber_delta,
            strict_order=args.strict_order, coord_tol_m=args.coord_tol_m,
        )
    }
    if args.mesh and args.case:
        res["model_roi"] = score_mesh(args.mesh, args.case, eval_ps=args.eval_ps)
    if args.simpeg_mesh and args.simpeg_model and args.case:
        res["simpeg_roi"] = score_simpeg_model(args.simpeg_mesh, args.simpeg_model, args.case)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
