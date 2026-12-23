#!/usr/bin/env python3
# Copyright (c) 2026 Peijie Wang et al.
# SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
# See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.
"""Verify three core numerical properties referenced in Section 5.1 & ESM Table S1:
  1. 4-subtriangle 100-point composite quadrature vs. 6-micro-triangle-aligned 216-point
     Duffy--Gauss--Legendre quadrature for P4 TE/TM element matrices across the top-K
     highest-contrast earth triangles (aligned strictly with inv2d/src/field.cpp centroid +
     neighbor-centroid edge intersection and inv2d/src/gradient.cpp 1/d-weighted 1-ring LS).
  2. Powell--Sabin unit-shift regularization energy E_unit via `build/inv2d/inv2d_regularization_unit`.
  3. Discrete adjoint dot-product identity <J*v, w> == <v, J^T*w> directly against the
     compiled `libpsmt2d_fwd` C ABI (when a run's `work_fine` or `work_coarse` directory exists)
     and intergrid P/P^T transpose_rel check from `mgopt_state.json`.

Usage:
  # Run on a non-uniform inverted model (after ./examples/run_case.sh <case>)
  python3 scripts/verify_quadrature_and_adjoint.py --cases m1_commemi2d1 m4_continuous

  # Or pass an explicit non-uniform model.mesh (e.g., bundled COPROD2 reference model)
  python3 scripts/verify_quadrature_and_adjoint.py --mesh examples/coprod2/reference_models/ours_model.mesh
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import pathlib
import subprocess
import sys
from collections import defaultdict
import numpy as np
from numpy.polynomial.legendre import leggauss

REPO = pathlib.Path(__file__).resolve().parent.parent


def read_mesh(path: pathlib.Path):
    lines = [l.strip() for l in path.read_text(encoding="utf-8").splitlines()
             if l.strip() and not l.startswith("#")]
    nv, nt, ns = map(int, lines[0].split()[:3])
    verts = np.array([[float(x) for x in lines[1 + i].split()[:3]] for i in range(nv)])
    tris = np.array([[int(x) for x in lines[1 + nv + i].split()[:4]] for i in range(nt)])
    return verts, tris, ns


def duffy_rule(n_1d: int):
    """Duffy--Gauss--Legendre rule on the unit reference triangle (area = 0.5),
    collapsing onto vertex 2 to match production C++ hp3_rule in inv2d/src/forward.cpp.
    """
    xi, wi = leggauss(n_1d)
    pts, wts = [], []
    for i in range(n_1d):
        for j in range(n_1d):
            u = 0.25 * (1.0 + xi[i]) * (1.0 + xi[j])
            v = 0.25 * (1.0 + xi[i]) * (1.0 - xi[j])
            pts.append((u, v, 1.0 - u - v))
            wts.append(0.125 * (1.0 + xi[i]) * wi[i] * wi[j])
    return np.array(pts), np.array(wts)


def p4_basis_and_grad(L0: np.ndarray, L1: np.ndarray, L2: np.ndarray):
    nodes = [(i, j, 4 - i - j) for i in range(5) for j in range(5 - i)]
    phi = np.zeros((len(L0), 15))
    dphi = np.zeros((len(L0), 15, 3))
    Ls = [L0, L1, L2]
    for k, idx in enumerate(nodes):
        facs, dfacs = [], []
        for a in range(3):
            m = idx[a]
            f = np.ones_like(L0)
            df = np.zeros_like(L0)
            for p in range(m):
                term = (4.0 * Ls[a] - p) / (p + 1.0)
                dterm = 4.0 / (p + 1.0)
                df = df * term + f * dterm
                f = f * term
            facs.append(f)
            dfacs.append(df)
        phi[:, k] = facs[0] * facs[1] * facs[2]
        dphi[:, k, 0] = dfacs[0] * facs[1] * facs[2]
        dphi[:, k, 1] = facs[0] * dfacs[1] * facs[2]
        dphi[:, k, 2] = facs[0] * facs[1] * dfacs[2]
    return phi, dphi


def map_subtriangle(sub_bary: np.ndarray, pts: np.ndarray, wts: np.ndarray):
    L = pts @ sub_bary
    area_frac = abs(np.linalg.det(sub_bary))
    return L, wts * area_frac


def estimate_vertex_gradients_inv_dist(verts: np.ndarray, earth_tris: np.ndarray, log_rho: np.ndarray) -> np.ndarray:
    """Match inv2d/src/gradient.cpp: 1/d edge-length-weighted 1-ring least squares."""
    nbrs = defaultdict(set)
    for a, b, c in earth_tris:
        nbrs[a].update((b, c))
        nbrs[b].update((a, c))
        nbrs[c].update((a, b))
    g_v = np.zeros((len(verts), 2))
    for i, js in nbrs.items():
        yi, zi = verts[i, 0], verts[i, 1]
        mi = log_rho[i]
        a00 = a01 = a11 = b0 = b1 = 0.0
        for j in js:
            dy = verts[j, 0] - yi
            dz = verts[j, 1] - zi
            d = float(np.hypot(dy, dz))
            if d <= 1e-15:
                continue
            w = 1.0 / d
            dm = log_rho[j] - mi
            a00 += w * dy * dy
            a01 += w * dy * dz
            a11 += w * dz * dz
            b0 += w * dy * dm
            b1 += w * dz * dm
        det = a00 * a11 - a01 * a01
        if abs(det) > 1e-24 * max(a00 * a11, 1.0):
            g_v[i, 0] = (a11 * b0 - a01 * b1) / det
            g_v[i, 1] = (-a01 * b0 + a00 * b1) / det
    return g_v


def build_edge_split_points(verts: np.ndarray, earth_tris: np.ndarray):
    """Match inv2d/src/field.cpp: centroid + neighbor-centroid intersection strictly in (0, 1)."""
    centers = verts[earth_tris, :2].mean(axis=1)
    edge_tris = defaultdict(list)
    for t_idx, tri in enumerate(earth_tris):
        for e in range(3):
            a, b = int(tri[e]), int(tri[(e + 1) % 3])
            if a > b:
                a, b = b, a
            edge_tris[(a, b)].append(t_idx)
    split = {}
    n_fallback = 0
    for (i, j), tlist in edge_tris.items():
        vi, vj = verts[i, :2], verts[j, :2]
        r = 0.5 * (vi + vj)
        if len(tlist) >= 2:
            g0, g1 = centers[tlist[0]], centers[tlist[1]]
            dg = g1 - g0
            ev = vj - vi
            det = dg[0] * (-ev[1]) - (-ev[0]) * dg[1]
            if abs(det) > 1e-24:
                rhs = vi - g0
                ss = (dg[0] * rhs[1] - rhs[0] * dg[1]) / det
                if 0.0 < ss < 1.0:
                    r = vi + ss * ev
                else:
                    n_fallback += 1
            else:
                n_fallback += 1
        split[(i, j)] = r
    return centers, split, n_fallback


def ps_eval_on_triangle(pts_xy: np.ndarray, m_v: np.ndarray, g_v: np.ndarray,
                        xy: np.ndarray, c_xy: np.ndarray, r_edge: np.ndarray) -> np.ndarray:
    """Evaluate C1 Powell--Sabin quadratic spline on macro-triangle with exact edge split points r_edge[0..2]."""
    # r_edge[k] is the split point on edge opposite vertex k (between (k+1)%3 and (k+2)%3)
    b_vm = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            if i == j:
                continue
            k = 3 - i - j
            b_vm[i, k] = m_v[i] + 0.5 * float(np.dot(g_v[i], r_edge[k] - xy[i]))
    # Edge split-point values using exact barycentric parameter theta along edge
    b_e = np.zeros(3)
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        ev = xy[j] - xy[i]
        theta = float(np.dot(r_edge[k] - xy[i], ev) / max(np.dot(ev, ev), 1e-30))
        b_e[k] = (1.0 - theta) * b_vm[i, k] + theta * b_vm[j, k]
    b_vc = np.array([m_v[i] + 0.5 * float(np.dot(g_v[i], c_xy - xy[i])) for i in range(3)])
    b_ec = np.zeros(3)
    for k in range(3):
        i, j = (k + 1) % 3, (k + 2) % 3
        ev = xy[j] - xy[i]
        theta = float(np.dot(r_edge[k] - xy[i], ev) / max(np.dot(ev, ev), 1e-30))
        b_ec[k] = (1.0 - theta) * b_vc[i] + theta * b_vc[j]
    b_c = float(b_vc.mean())

    micro_defs = [(0, 2), (1, 2), (1, 0), (2, 0), (2, 1), (0, 1)]
    out = np.zeros(len(pts_xy))
    for vi, ei in micro_defs:
        T_xy = np.array([xy[vi], r_edge[ei], c_xy])
        A = np.column_stack([T_xy[0] - T_xy[2], T_xy[1] - T_xy[2]])
        uv = np.linalg.solve(A, (pts_xy - T_xy[2]).T)
        w0, w1 = uv[0], uv[1]
        w2 = 1.0 - w0 - w1
        mask = (w0 >= -1e-10) & (w1 >= -1e-10) & (w2 >= -1e-10)
        if not np.any(mask):
            continue
        u0, u1, u2 = w0[mask], w1[mask], w2[mask]
        out[mask] = (
            m_v[vi] * u0**2 + b_e[ei] * u1**2 + b_c * u2**2
            + 2.0 * b_vm[vi, ei] * u0 * u1 + 2.0 * b_vc[vi] * u0 * u2 + 2.0 * b_ec[ei] * u1 * u2
        )
    return out


def check_quadrature(mesh_path: pathlib.Path, top_k: int = 300) -> dict:
    verts, tris, _ = read_mesh(mesh_path)
    earth_tris = tris[tris[:, 3] > 0][:, :3]
    log_rho = np.log10(np.clip(verts[:, 2], 1e-3, 1e6))
    global_contrast = float(np.ptp(log_rho[earth_tris]))
    if global_contrast < 1e-6:
        raise ValueError(
            f"{mesh_path} has uniform subsurface resistivity (ptp={global_contrast:.2e}). "
            "Run ./examples/run_case.sh <case> first to generate a heterogeneous out/model.mesh, "
            "or pass --mesh <heterogeneous.mesh> (e.g., examples/coprod2/reference_models/ours_model.mesh)."
        )

    g_v = estimate_vertex_gradients_inv_dist(verts, earth_tris, log_rho)
    centers, split, n_fallback = build_edge_split_points(verts, earth_tris)

    contrasts = np.ptp(log_rho[earth_tris], axis=1)
    order = np.argsort(contrasts)[::-1][: min(top_k, len(earth_tris))]

    p5, w5 = duffy_rule(5)
    sub4 = [
        np.array([[1, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5]]),
        np.array([[0.5, 0.5, 0], [0, 1, 0], [0, 0.5, 0.5]]),
        np.array([[0.5, 0, 0.5], [0, 0.5, 0.5], [0, 0, 1]]),
        np.array([[0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]]),
    ]
    L100_list, W100_list = zip(*(map_subtriangle(S, p5, w5) for S in sub4))
    L100 = np.vstack(L100_list)
    W100 = np.concatenate(W100_list)
    phi100, dphi100 = p4_basis_and_grad(L100[:, 0], L100[:, 1], L100[:, 2])

    p6, w6 = duffy_rule(6)
    c_b = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0])

    te_errs, tm_errs = [], []
    for idx in order:
        tri = earth_tris[idx]
        xy = verts[tri, :2]
        c_xy = centers[idx]
        # Exact split points on the 3 macro edges
        r_edge = np.zeros((3, 2))
        r_bary = np.zeros((3, 3))
        J = np.array([[xy[1, 0] - xy[0, 0], xy[2, 0] - xy[0, 0]],
                      [xy[1, 1] - xy[0, 1], xy[2, 1] - xy[0, 1]]])
        detJ = abs(np.linalg.det(J))
        invJ = np.linalg.inv(J)
        invJT = invJ.T
        dL = np.array([[-1.0, -1.0], [1.0, 0.0], [0.0, 1.0]]) @ invJT
        for k in range(3):
            i, j = int(tri[(k + 1) % 3]), int(tri[(k + 2) % 3])
            key = (i, j) if i < j else (j, i)
            r_edge[k] = split[key]
            uv = invJ @ (r_edge[k] - xy[0])
            r_bary[k] = [1.0 - uv[0] - uv[1], uv[0], uv[1]]

        # Exact 6-micro-triangle barycentric map using exact split points r_bary
        sub6 = [
            np.array([[1, 0, 0], r_bary[2], c_b]),
            np.array([[0, 1, 0], r_bary[2], c_b]),
            np.array([[0, 1, 0], r_bary[0], c_b]),
            np.array([[0, 0, 1], r_bary[0], c_b]),
            np.array([[0, 0, 1], r_bary[1], c_b]),
            np.array([[1, 0, 0], r_bary[1], c_b]),
        ]
        L216_list, W216_list = zip(*(map_subtriangle(S, p6, w6) for S in sub6))
        L216 = np.vstack(L216_list)
        W216 = np.concatenate(W216_list)
        phi216, dphi216 = p4_basis_and_grad(L216[:, 0], L216[:, 1], L216[:, 2])

        m100 = ps_eval_on_triangle(L100 @ xy, log_rho[tri], g_v[tri], xy, c_xy, r_edge)
        m216 = ps_eval_on_triangle(L216 @ xy, log_rho[tri], g_v[tri], xy, c_xy, r_edge)
        sig100, sig216 = 10.0 ** (-m100), 10.0 ** (-m216)
        rho100, rho216 = 1.0 / sig100, 1.0 / sig216

        M100 = (phi100.T * (W100 * detJ * sig100)) @ phi100
        M216 = (phi216.T * (W216 * detJ * sig216)) @ phi216
        te_errs.append(float(np.linalg.norm(M100 - M216) / np.linalg.norm(M216)))

        g100 = np.einsum("qia,ab->qib", dphi100, dL)
        g216 = np.einsum("qia,ab->qib", dphi216, dL)
        K100 = np.einsum("q,qib,qjb->ij", W100 * detJ * rho100, g100, g100)
        K216 = np.einsum("q,qib,qjb->ij", W216 * detJ * rho216, g216, g216)
        tm_errs.append(float(np.linalg.norm(K100 - K216) / np.linalg.norm(K216)))

    return {
        "n_tris_checked": len(order),
        "n_fallback_edges": n_fallback,
        "te_median": float(np.median(te_errs)),
        "te_max": float(np.max(te_errs)),
        "tm_median": float(np.median(tm_errs)),
        "tm_max": float(np.max(tm_errs)),
    }


def find_fwd_lib(build_dir: pathlib.Path) -> pathlib.Path | None:
    exts = ("dylib", "so") if sys.platform == "darwin" else ("so", "dylib")
    for ext in exts:
        cand = build_dir / "psmt2d_fwd" / f"libpsmt2d_fwd.{ext}"
        if cand.exists():
            return cand
    return None


def verify_c_abi_adjoint(build_dir: pathlib.Path, work_dir: pathlib.Path | None) -> None:
    """Verify libpsmt2d_fwd C ABI version/solver and (if work_dir exists) exact <Jv, w> == <v, J^T w>."""
    lib_path = find_fwd_lib(build_dir)
    if lib_path is None:
        print(f"[SKIP] libpsmt2d_fwd not found under {build_dir}; skipping C ABI & adjoint dot-product check.")
        return
    lib = ctypes.CDLL(str(lib_path))
    lib.mt2d_hp3_adjoint_version.restype = ctypes.c_int
    lib.mt2d_solver_available.argtypes = [ctypes.c_char_p]
    lib.mt2d_solver_available.restype = ctypes.c_int
    ver = lib.mt2d_hp3_adjoint_version()
    avail = [s.decode() for s in (b"umfpack", b"mumps", b"pardiso", b"eigen") if lib.mt2d_solver_available(s) == 1]
    assert ver == 2 and len(avail) >= 1, f"Unexpected C ABI state: version={ver}, solvers={avail}"
    print(f"[C ABI] {lib_path.name}: adjoint_version={ver}, solvers_available={avail}")

    if work_dir is None or not (work_dir / "mesh.config").exists():
        return

    old_cwd = os.getcwd()
    os.environ["MT2D_OUT_DIR"] = str(work_dir / "out_adj_check")
    (work_dir / "out_adj_check").mkdir(parents=True, exist_ok=True)
    lib.mt2d_set_keep_factors.argtypes = [ctypes.c_int]
    lib.mt2d_set_freq_threads.argtypes = [ctypes.c_int]
    lib.mt2d_set_material_mem.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int,
    ]
    lib.mt2d_set_material_mem.restype = None
    lib.mt2d_run_freqs.argtypes = [ctypes.c_char_p, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
    lib.mt2d_run_freqs.restype = ctypes.c_int
    lib.mt2d_session_info.argtypes = [ctypes.POINTER(ctypes.c_int)] * 4
    lib.mt2d_session_info.restype = ctypes.c_int
    lib.mt2d_session_jv.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
    ]
    lib.mt2d_session_jv.restype = ctypes.c_int
    lib.mt2d_session_jt.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
        ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
    ]
    lib.mt2d_session_jt.restype = ctypes.c_int
    lib.mt2d_session_close.argtypes = []

    mem_refs = None
    if not (work_dir / "mesh.sigma_quad.bin").exists():
        # v4.0 inv2d uses zero-disk-IO in-memory material transfer; supply deterministic
        # 100-point composite sub-triangle quadrature and heterogeneous positive conductivities.
        node_lines = [l.strip() for l in (work_dir / "mesh.node").read_text(encoding="utf-8").splitlines()
                      if l.strip() and not l.strip().startswith("#")]
        ele_lines = [l.strip() for l in (work_dir / "mesh.ele").read_text(encoding="utf-8").splitlines()
                     if l.strip() and not l.strip().startswith("#")]
        nv_m = int(node_lines[0].split()[0])
        ele_hdr = ele_lines[0].split()
        nt_m = int(ele_hdr[0])
        nattr_m = int(ele_hdr[2]) if len(ele_hdr) > 2 else 0
        p5, w5 = duffy_rule(5)
        sub4 = [
            np.array([[1, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5]]),
            np.array([[0.5, 0.5, 0], [0, 1, 0], [0, 0.5, 0.5]]),
            np.array([[0.5, 0, 0.5], [0, 0.5, 0.5], [0, 0, 1]]),
            np.array([[0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]]),
        ]
        L100_list, W100_list = zip(*(map_subtriangle(S, p5, w5) for S in sub4))
        bary_arr = np.ascontiguousarray(np.vstack(L100_list).reshape(-1), dtype=np.float64)
        qw_arr = np.ascontiguousarray(2.0 * np.concatenate(W100_list), dtype=np.float64)
        rng_m = np.random.default_rng(20261223)
        qsig_arr = np.full((nt_m, 100), 1.0e-10, dtype=np.float64)
        for e in range(nt_m):
            parts = ele_lines[1 + e].split()
            attr = int(parts[4]) if (nattr_m > 0 and len(parts) > 4) else 1
            if attr >= 0:
                qsig_arr[e, :] = np.power(10.0, rng_m.uniform(-2.5, -1.0, size=100))
        qsig_arr = np.ascontiguousarray(qsig_arr.reshape(-1), dtype=np.float64)
        stat_sig_arr = np.ascontiguousarray(np.full(nv_m, 0.01, dtype=np.float64))
        mem_refs = (bary_arr, qw_arr, qsig_arr, stat_sig_arr, nt_m, nv_m)

    try:
        os.chdir(work_dir)
        lib.mt2d_set_keep_factors(1)
        lib.mt2d_set_freq_threads(1)
        if mem_refs is not None:
            bary_arr, qw_arr, qsig_arr, stat_sig_arr, nt_m, nv_m = mem_refs
            lib.mt2d_set_material_mem(
                bary_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                qw_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                qsig_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                nt_m, 100,
                stat_sig_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
                nv_m,
            )
        freqs = (ctypes.c_double * 1)(1.0)
        rc = lib.mt2d_run_freqs(b"mesh.config", freqs, 1)
        assert rc == 0, f"mt2d_run_freqs failed with rc={rc}"
        nf, ns, nq, nv = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
        assert lib.mt2d_session_info(ctypes.byref(nf), ctypes.byref(ns), ctypes.byref(nq), ctypes.byref(nv)) == 0

        rng = np.random.default_rng(20261207)
        dq = np.ascontiguousarray(rng.standard_normal(nq.value), dtype=np.float64)
        dv = np.ascontiguousarray(rng.standard_normal(nv.value), dtype=np.float64)
        w = np.ascontiguousarray(rng.standard_normal(6 * ns.value), dtype=np.float64)
        jv_out = np.zeros(6 * ns.value, dtype=np.float64)
        jt_q = np.zeros(nq.value, dtype=np.float64)
        jt_v = np.zeros(nv.value, dtype=np.float64)

        assert lib.mt2d_session_jv(
            0, dq.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), nq.value,
            dv.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), nv.value,
            jv_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ns.value,
        ) == 0
        assert lib.mt2d_session_jt(
            0, w.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ns.value,
            jt_q.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), nq.value,
            jt_v.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), nv.value,
        ) == 0
        lib.mt2d_session_close()
    finally:
        os.chdir(old_cwd)

    lhs = float(np.dot(jv_out, w))
    rhs = float(np.dot(dq, jt_q) + np.dot(dv, jt_v))
    rel = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1e-30)
    print(f"[Adjoint dot-product] <Jv, w>={lhs:.10e}, <v, J^T w>={rhs:.10e}, rel_err={rel:.3e}")
    assert rel < 1e-12, f"Adjoint dot-product error too large: {rel}"


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify P4 quadrature alignment, PS E_unit, and discrete adjoint.")
    ap.add_argument("--cases", nargs="+", default=["m1_commemi2d1", "m4_continuous"],
                    help="Bundled benchmark cases to check (requires out/model.mesh)")
    ap.add_argument("--mesh", type=pathlib.Path, default=None,
                    help="Explicit non-uniform .mesh file to check directly")
    ap.add_argument("--top-k", type=int, default=300, help="Highest-contrast earth triangles to inspect")
    ap.add_argument("--build-dir", type=pathlib.Path, default=REPO / "build", help="CMake build directory")
    ap.add_argument("--work-dir", type=pathlib.Path, default=None,
                    help="Explicit work directory (containing mesh.config) for C ABI <Jv,w>==<v,J^Tw> check")
    ap.add_argument("--max-quad-err", type=float, default=3.0e-3,
                    help="Upper bound assertion on max relative Frobenius quadrature error")
    args = ap.parse_args()

    reg_bin = args.build_dir / "inv2d" / "inv2d_regularization_unit"
    if args.mesh is not None:
        res = check_quadrature(args.mesh, top_k=args.top_k)
        print(f"[{args.mesh.name}] 4-subtri 100-pt vs 6-micro-tri 216-pt ({res['n_tris_checked']} tris, "
              f"fallback_edges={res['n_fallback_edges']}): "
              f"TE med={res['te_median']:.3e} max={res['te_max']:.3e} | "
              f"TM med={res['tm_median']:.3e} max={res['tm_max']:.3e}")
        assert res["n_fallback_edges"] == 0, f"Unexpected PS fallback edges: {res['n_fallback_edges']}"
        assert res["te_max"] < args.max_quad_err and res["tm_max"] < args.max_quad_err, (
            f"Quadrature error exceeded {args.max_quad_err}: TE={res['te_max']:.3e}, TM={res['tm_max']:.3e}"
        )
        verify_c_abi_adjoint(args.build_dir, args.work_dir)
        return 0

    first_work = args.work_dir
    for case in args.cases:
        cdir = REPO / "examples" / case
        model_path = cdir / "out" / "model.mesh"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Heterogeneous model not found at {model_path}. "
                f"Run `./examples/run_case.sh {case}` first, or pass "
                f"`--mesh examples/coprod2/reference_models/ours_model.mesh`."
            )
        res = check_quadrature(model_path, top_k=args.top_k)
        print(f"[{case}] 4-subtri 100-pt vs 6-micro-tri 216-pt ({res['n_tris_checked']} tris, "
              f"fallback_edges={res['n_fallback_edges']}): "
              f"TE med={res['te_median']:.3e} max={res['te_max']:.3e} | "
              f"TM med={res['tm_median']:.3e} max={res['tm_max']:.3e}")
        assert res["n_fallback_edges"] == 0, f"Unexpected PS fallback edges: {res['n_fallback_edges']}"
        assert res["te_max"] < args.max_quad_err and res["tm_max"] < args.max_quad_err, (
            f"Quadrature error exceeded {args.max_quad_err}: TE={res['te_max']:.3e}, TM={res['tm_max']:.3e}"
        )
        if reg_bin.exists() and (cdir / "obs.dat").exists():
            out = subprocess.check_output([str(reg_bin), str(cdir / "fine.mesh"), str(cdir / "obs.dat")], text=True).strip()
            print(f"[{case}] inv2d_regularization_unit E_unit = {out}")
        st_path = cdir / "out" / "mgopt_state.json"
        if st_path.exists():
            st = json.loads(st_path.read_text(encoding="utf-8"))
            print(f"[{case}] intergrid P/P^T transpose_rel = {st['transpose_rel']:.3e}")
            assert st["transpose_rel"] < 1.0e-11, f"Intergrid P/P^T error too large: {st['transpose_rel']}"
        if first_work is None:
            for cand in [cdir / "out" / "work_amr", cdir / "out" / "work_coarse", *sorted((cdir / "out").glob("work_*"))]:
                if (cand / "mesh.config").exists():
                    first_work = cand
                    break
    assert first_work is not None and (first_work / "mesh.config").exists(), (
        "No work directory with mesh.config available for C ABI <Jv,w>==<v,J^Tw> adjoint assertion"
    )
    verify_c_abi_adjoint(args.build_dir, first_work)
    return 0


if __name__ == "__main__":
    sys.exit(main())
