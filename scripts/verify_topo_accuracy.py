#!/usr/bin/env python3
# Copyright (c) 2026 Peijie Wang et al.
# SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
# See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.
"""Verify 2D topography forward-solver accuracy across four tests:
1. Mesh-refinement convergence on M5 homogeneous 100 ohm-m ridge-valley (subdiv 1,2,4,8).
2. Independent SciPy P2 FEM cross-check on M5 homogeneous 100 ohm-m topography (0.01 Hz, 10 Hz).
3. Non-zero lateral elevation escarpment (z_L = -400 m -> z_R = +400 m) checking auto side_dL/side_dR.
4. Wannamaker et al. (1986) 450-m trapezoidal hill (100 ohm-m, f = 2 Hz) cross-check.
"""
import argparse
import os
import pathlib
import subprocess
import sys
import tempfile
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import triangle

ROOT = pathlib.Path(__file__).resolve().parent.parent
SYNTH_BIN = str(ROOT / "build/inv2d/inv2d_synth")


def _find_fwd_lib() -> str:
    exts = ("dylib", "so") if sys.platform == "darwin" else ("so", "dylib")
    for ext in exts:
        cand = ROOT / "build/psmt2d_fwd" / f"libpsmt2d_fwd.{ext}"
        if cand.exists():
            return str(cand)
    return str(ROOT / "build/psmt2d_fwd" / f"libpsmt2d_fwd.{exts[0]}")


FWD_LIB = _find_fwd_lib()
WORK = None

ENV = os.environ.copy()
ENV["INV2D_MT2D_LIB"] = FWD_LIB
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    ENV[v] = "1"
ENV["KMP_USE_SHM"] = "0"
ENV["MKL_THREADING_LAYER"] = "SEQUENTIAL"

MU0 = 4.0e-7 * np.pi


def write_mesh(path, V, T, attr, vrho, stat_idx):
    with open(path, "w") as f:
        f.write("# inv2d mesh 1\n")
        f.write(f"{len(V)} {len(T)} {len(stat_idx)}\n")
        for i in range(len(V)):
            f.write(f"{V[i,0]:.16e} {V[i,1]:.16e} {vrho[i]:.16e}\n")
        for i in range(len(T)):
            f.write(f"{T[i,0]} {T[i,1]} {T[i,2]} {attr[i]}\n")
        for s in stat_idx:
            f.write(f"{s}\n")


def parse_dat(path):
    d = {}
    for line in pathlib.Path(path).read_text().splitlines():
        s = line.strip()
        if not s or s.startswith((">", "#")):
            continue
        p = line.split()
        d[(round(float(p[0]), 8), round(float(p[4]), 2), p[7])] = float(p[8])
    return d


def z_m5(y_m):
    y = np.asarray(y_m, dtype=float)
    ridge = -800.0 * np.exp(-0.5 * ((y + 4000.0) / 2200.0) ** 2)
    valley = +400.0 * np.exp(-0.5 * ((y - 4500.0) / 2200.0) ** 2)
    taper = 0.5 * (1.0 - np.tanh((np.abs(y) - 14500.0) / 1500.0))
    return np.where(np.abs(y) > 22000.0, 0.0, (ridge + valley) * taper)


def z_escarpment(y_m):
    """Smooth step from z_L = -400 m (left plateau) to z_R = +400 m (right plain)."""
    y = np.asarray(y_m, dtype=float)
    return 400.0 * np.tanh(y / 2500.0)


def z_wannamaker_hill(y_m):
    """Wannamaker et al. (1986) 450-m trapezoidal hill (z downward, meters):
    crest [-200, +200] m at z = -450 m, 30-deg slopes to |y| = 200 + 450/tan(30) = 979.42 m.
    """
    ay = np.abs(np.asarray(y_m, dtype=float))
    base = 200.0 + 450.0 / np.tan(np.deg2rad(30.0))  # 979.42286 m
    z = np.zeros_like(ay)
    z = np.where(ay <= 200.0, -450.0, z)
    slope_mask = (ay > 200.0) & (ay < base)
    z = np.where(slope_mask, -450.0 * (base - ay) / (base - 200.0), z)
    return z


def build_topo_mesh(path, stations, z_fn, roi_half, roi_depth, roi_area, outer_area, air_area,
                    surf_subdiv=2, pad_max=200000.0, z_air=-25000.0, z_bot=220000.0, extra_x=None):
    x_left = stations[0] - np.geomspace(max(200.0, (stations[1] - stations[0])), pad_max, 11)[::-1]
    x_right = stations[-1] + np.geomspace(max(200.0, (stations[1] - stations[0])), pad_max, 11)
    core_x = np.linspace(stations[0], stations[-1], (len(stations) - 1) * surf_subdiv + 1)
    if extra_x is not None:
        core_x = np.unique(np.concatenate([core_x, np.asarray(extra_x, dtype=float)]))
    surf_x = np.concatenate([x_left, core_x, x_right])
    surf_z = z_fn(surf_x)
    n_surf = len(surf_x)

    pts = [[float(surf_x[i]), float(surf_z[i])] for i in range(n_surf)]
    segs = [[i, i + 1] for i in range(n_surf - 1)]
    i_atl = len(pts); pts.append([float(surf_x[0]), z_air])
    i_atr = len(pts); pts.append([float(surf_x[-1]), z_air])
    i_ebr = len(pts); pts.append([float(surf_x[-1]), z_bot])
    i_ebl = len(pts); pts.append([float(surf_x[0]), z_bot])
    segs += [[0, i_atl], [i_atl, i_atr], [i_atr, n_surf - 1],
             [n_surf - 1, i_ebr], [i_ebr, i_ebl], [i_ebl, 0]]

    i_rl0 = int(np.argmin(np.abs(surf_x - (-roi_half))))
    i_rr0 = int(np.argmin(np.abs(surf_x - roi_half)))
    i_rl = len(pts); pts.append([float(surf_x[i_rl0]), roi_depth])
    i_rr = len(pts); pts.append([float(surf_x[i_rr0]), roi_depth])
    segs += [[i_rl0, i_rl], [i_rl, i_rr], [i_rr, i_rr0]]

    regions = [
        [0.0, 0.5 * z_air, -1, air_area],
        [0.0, 0.5 * roi_depth, 1, roi_area],
        [0.0, 0.25 * z_bot, 2, outer_area],
    ]
    res = triangle.triangulate({"vertices": np.array(pts), "segments": np.array(segs), "regions": np.array(regions)}, "pq28Aa")
    V, T = res["vertices"], res["triangles"]
    A = res["triangle_attributes"].ravel().astype(int)
    attr = np.where(A < 0, -1, 1)
    stat_z = z_fn(stations)
    stat_idx = [int(np.argmin((V[:, 0] - stations[k]) ** 2 + (V[:, 1] - stat_z[k]) ** 2)) for k in range(len(stations))]
    earth_v = np.zeros(len(V), dtype=bool)
    for ti, tri in enumerate(T):
        if attr[ti] > 0:
            earth_v[tri] = True
    vrho = np.where(earth_v, 100.0, 1e6)
    write_mesh(path, V, T, attr, vrho, stat_idx)
    return V, T, attr, stat_idx


def independent_scipy_p2_tm(V, T, attr, stat_idx, freq, sigma=0.01):
    """Independent pure-SciPy P2 FEM solver for 2D TM mode on arbitrary topography (earth-only).
    Solves -div((1/sigma) grad H_x) - i*omega*mu0 H_x = 0 (exp(-i*omega*t)) with H_x = 1 on
    air-earth interface and 1D halfspace on lateral/bottom boundaries. Computes E_t = (1/sigma) dH_x/dn.
    """
    omega = 2.0 * np.pi * freq
    k_val = np.sqrt(-1j * omega * MU0 * sigma)
    earth_T = T[attr > 0]
    nt = len(earth_T)

    # Identify air-earth interface vertices & edges
    edge_flags = {}
    for ti, tri in enumerate(T):
        bit = 2 if attr[ti] < 0 else 1
        for s in range(3):
            a, b = int(tri[(s + 1) % 3]), int(tri[(s + 2) % 3])
            key = (a, b) if a < b else (b, a)
            edge_flags[key] = edge_flags.get(key, 0) | bit

    # Build P2 nodes on earth triangles
    nv = len(V)
    edge_mid = {}
    coords = list(V)
    elem_dofs = np.zeros((nt, 6), dtype=int)
    for e, tri in enumerate(earth_T):
        elem_dofs[e, :3] = tri
        for s in range(3):
            a, b = int(tri[(s + 1) % 3]), int(tri[(s + 2) % 3])
            key = (a, b) if a < b else (b, a)
            if key not in edge_mid:
                edge_mid[key] = len(coords)
                coords.append(0.5 * (V[a] + V[b]))
            elem_dofs[e, 3 + s] = edge_mid[key]
    coords = np.array(coords)
    ndof = len(coords)

    # Boundary DOFs: air-earth interface (Hx=1) and outer earth boundary (1D halfspace)
    is_iface = np.zeros(ndof, dtype=bool)
    is_outer = np.zeros(ndof, dtype=bool)
    earth_edge_cnt = {}
    for tri in earth_T:
        for s in range(3):
            a, b = int(tri[(s + 1) % 3]), int(tri[(s + 2) % 3])
            key = (a, b) if a < b else (b, a)
            earth_edge_cnt[key] = earth_edge_cnt.get(key, 0) + 1

    min_y, max_y = 1e30, -1e30
    z_dL, z_dR = 0.0, 0.0
    stat_ty = np.zeros(len(stat_idx))
    stat_tz = np.zeros(len(stat_idx))
    v_to_s = {v: i for i, v in enumerate(stat_idx)}
    for (a, b), fl in edge_flags.items():
        if fl == 3:
            is_iface[a] = True; is_iface[b] = True
            if (a, b) in edge_mid:
                is_iface[edge_mid[(a, b)]] = True
            u, v = (a, b) if V[a, 0] <= V[b, 0] else (b, a)
            if V[u, 0] < min_y: min_y = float(V[u, 0]); z_dL = float(V[u, 1])
            if V[v, 0] > max_y: max_y = float(V[v, 0]); z_dR = float(V[v, 1])
            dy, dz = V[v, 0] - V[u, 0], V[v, 1] - V[u, 1]
            if u in v_to_s: stat_ty[v_to_s[u]] += dy; stat_tz[v_to_s[u]] += dz
            if v in v_to_s: stat_ty[v_to_s[v]] += dy; stat_tz[v_to_s[v]] += dz
    for (a, b), cnt in earth_edge_cnt.items():
        if cnt == 1 and edge_flags.get((a, b), 0) != 3:
            is_outer[a] = True; is_outer[b] = True; is_outer[edge_mid[(a, b)]] = True

    # P2 reference quadrature (7-point Dunavant degree 5)
    q_bary = np.array([
        [1/3, 1/3, 1/3],
        [0.059715871789770, 0.470142064105115, 0.470142064105115],
        [0.470142064105115, 0.059715871789770, 0.470142064105115],
        [0.470142064105115, 0.470142064105115, 0.059715871789770],
        [0.797426985353087, 0.101286507323456, 0.101286507323456],
        [0.101286507323456, 0.797426985353087, 0.101286507323456],
        [0.101286507323456, 0.101286507323456, 0.797426985353087],
    ])
    q_w = np.array([0.225, 0.132394152788506, 0.132394152788506, 0.132394152788506,
                    0.125939180544827, 0.125939180544827, 0.125939180544827])

    def p2_eval(L):
        l0, l1, l2 = L
        N = np.array([l0*(2*l0-1), l1*(2*l1-1), l2*(2*l2-1), 4*l1*l2, 4*l2*l0, 4*l0*l1])
        dL = np.array([
            [4*l0-1, 0, 0],
            [0, 4*l1-1, 0],
            [0, 0, 4*l2-1],
            [0, 4*l2, 4*l1],
            [4*l2, 0, 4*l0],
            [4*l1, 4*l0, 0],
        ])
        return N, dL

    ref_M = np.zeros((6, 6))
    ref_G = [np.zeros((6, 6)), np.zeros((6, 6)), np.zeros((6, 6))]
    for q in range(len(q_w)):
        N, dL = p2_eval(q_bary[q])
        ref_M += q_w[q] * np.outer(N, N)
        dx = dL[:, 0] - dL[:, 2]; dy = dL[:, 1] - dL[:, 2]
        ref_G[0] += q_w[q] * np.outer(dx, dx)
        ref_G[1] += q_w[q] * (np.outer(dx, dy) + np.outer(dy, dx))
        ref_G[2] += q_w[q] * np.outer(dy, dy)

    rows, cols, vals = [], [], []
    y0, z0 = V[earth_T[:, 0], 0], V[earth_T[:, 0], 1]
    y1, z1 = V[earth_T[:, 1], 0], V[earth_T[:, 1], 1]
    y2, z2 = V[earth_T[:, 2], 0], V[earth_T[:, 2], 1]
    det = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0)
    area = 0.5 * np.abs(det)
    gl00 = (z1 - z2) / det; gl01 = (y2 - y1) / det
    gl10 = (z2 - z0) / det; gl11 = (y0 - y2) / det
    g00 = gl00**2 + gl01**2
    g01 = gl00*gl10 + gl01*gl11
    g11 = gl10**2 + gl11**2

    for e in range(nt):
        S = area[e] * (g00[e]*ref_G[0] + g01[e]*ref_G[1] + g11[e]*ref_G[2]) / sigma
        M = area[e] * ref_M * (-1j * omega * MU0)
        Ae = S + M
        dofs = elem_dofs[e]
        for i in range(6):
            for j in range(6):
                rows.append(dofs[i]); cols.append(dofs[j]); vals.append(Ae[i, j])

    A = sp.csc_matrix((vals, (rows, cols)), shape=(ndof, ndof))
    u_bc = np.zeros(ndof, dtype=np.complex128)
    fixed = is_iface | is_outer
    x0, x1 = V[:, 0].min(), V[:, 0].max()
    for i in range(ndof):
        if is_iface[i]:
            u_bc[i] = 1.0 + 0.0j
        elif is_outer[i]:
            frac = (coords[i, 0] - x0) / max(1.0, x1 - x0)
            z_d = float(coords[i, 1])
            uL = np.exp(-k_val * max(0.0, z_d - z_dL))
            uR = np.exp(-k_val * max(0.0, z_d - z_dR))
            u_bc[i] = uL + (uR - uL) * frac

    used = np.zeros(ndof, dtype=bool); used[elem_dofs.ravel()] = True; free = used & (~fixed)
    rhs = -(A[free][:, fixed] @ u_bc[fixed])
    u = u_bc.copy()
    u[free] = spla.spsolve(A[free][:, free], rhs)

    # Extract TM apparent resistivity & phase via normal derivative at stations
    rho_tm = np.zeros(len(stat_idx))
    phs_tm = np.zeros(len(stat_idx))
    for s_i, vid in enumerate(stat_idx):
        tn = np.hypot(stat_ty[s_i], stat_tz[s_i])
        ny, nz = (-stat_tz[s_i] / tn, stat_ty[s_i] / tn) if tn > 0 else (0.0, 1.0)
        if nz < 0: ny, nz = -ny, -nz
        asum = 0.0; dh = 0.0j
        for e in range(nt):
            tri = earth_T[e]
            for lv in range(3):
                if tri[lv] == vid:
                    L = np.zeros(3); L[lv] = 1.0
                    _, dL = p2_eval(L)
                    gl = np.array([
                        [(z1[e]-z2[e])/det[e], (y2[e]-y1[e])/det[e]],
                        [(z2[e]-z0[e])/det[e], (y0[e]-y2[e])/det[e]],
                        [(z0[e]-z1[e])/det[e], (y1[e]-y0[e])/det[e]],
                    ])
                    grad = dL @ gl
                    gn = ny * grad[:, 0] + nz * grad[:, 1]
                    dh += area[e] * np.dot(gn, u[elem_dofs[e]])
                    asum += area[e]
        dh /= asum
        et = dh / sigma
        ztm = et / u[vid]
        rho_tm[s_i] = (abs(ztm) ** 2) / (omega * MU0)
        phs_tm[s_i] = (-np.angle(ztm, deg=True)) % 180.0 - 180.0
    return rho_tm, phs_tm


def independent_scipy_p2_te(V, T, attr, stat_idx, freq, sigma=0.01, sigma_air=1e-12):
    """Independent pure-SciPy P2 FEM solver for 2D TE mode on air-earth topography.
    Solves -div(grad E_x) - i*omega*mu0*sigma E_x = 0 (exp(-i*omega*t)) with 1D halfspace
    Dirichlet BC on outer boundary (linear in air, exponential in earth).
    Computes H_t = (1/(i*omega*mu0)) dE_x/dn on underground station stars.
    """
    omega = 2.0 * np.pi * freq
    k_val = np.sqrt(-1j * omega * MU0 * sigma)
    nt = len(T)

    # Identify air-earth interface & outer boundary edges
    edge_flags = {}
    edge_cnt = {}
    for ti, tri in enumerate(T):
        bit = 2 if attr[ti] < 0 else 1
        for s in range(3):
            a, b = int(tri[(s + 1) % 3]), int(tri[(s + 2) % 3])
            key = (a, b) if a < b else (b, a)
            edge_flags[key] = edge_flags.get(key, 0) | bit
            edge_cnt[key] = edge_cnt.get(key, 0) + 1

    edge_mid = {}
    coords = list(V)
    elem_dofs = np.zeros((nt, 6), dtype=int)
    for e, tri in enumerate(T):
        elem_dofs[e, :3] = tri
        for s in range(3):
            a, b = int(tri[(s + 1) % 3]), int(tri[(s + 2) % 3])
            key = (a, b) if a < b else (b, a)
            if key not in edge_mid:
                edge_mid[key] = len(coords)
                coords.append(0.5 * (V[a] + V[b]))
            elem_dofs[e, 3 + s] = edge_mid[key]
    coords = np.array(coords)
    ndof = len(coords)

    min_y, max_y = 1e30, -1e30
    z_dL, z_dR = 0.0, 0.0
    stat_ty = np.zeros(len(stat_idx))
    stat_tz = np.zeros(len(stat_idx))
    v_to_s = {v: i for i, v in enumerate(stat_idx)}
    for (a, b), fl in edge_flags.items():
        if fl == 3:
            u, v = (a, b) if V[a, 0] <= V[b, 0] else (b, a)
            if V[u, 0] < min_y:
                min_y = float(V[u, 0]); z_dL = float(V[u, 1])
            if V[v, 0] > max_y:
                max_y = float(V[v, 0]); z_dR = float(V[v, 1])
            dy, dz = V[v, 0] - V[u, 0], V[v, 1] - V[u, 1]
            if u in v_to_s:
                stat_ty[v_to_s[u]] += dy; stat_tz[v_to_s[u]] += dz
            if v in v_to_s:
                stat_ty[v_to_s[v]] += dy; stat_tz[v_to_s[v]] += dz

    is_outer = np.zeros(ndof, dtype=bool)
    for (a, b), cnt in edge_cnt.items():
        if cnt == 1:
            is_outer[a] = True; is_outer[b] = True; is_outer[edge_mid[(a, b)]] = True

    q_bary = np.array([
        [1/3, 1/3, 1/3],
        [0.059715871789770, 0.470142064105115, 0.470142064105115],
        [0.470142064105115, 0.059715871789770, 0.470142064105115],
        [0.470142064105115, 0.470142064105115, 0.059715871789770],
        [0.797426985353087, 0.101286507323456, 0.101286507323456],
        [0.101286507323456, 0.797426985353087, 0.101286507323456],
        [0.101286507323456, 0.101286507323456, 0.797426985353087],
    ])
    q_w = np.array([0.225, 0.132394152788506, 0.132394152788506, 0.132394152788506,
                    0.125939180544827, 0.125939180544827, 0.125939180544827])

    def p2_eval(L):
        l0, l1, l2 = L
        N = np.array([l0*(2*l0-1), l1*(2*l1-1), l2*(2*l2-1), 4*l1*l2, 4*l2*l0, 4*l0*l1])
        dL = np.array([
            [4*l0-1, 0, 0], [0, 4*l1-1, 0], [0, 0, 4*l2-1],
            [0, 4*l2, 4*l1], [4*l2, 0, 4*l0], [4*l1, 4*l0, 0],
        ])
        return N, dL

    ref_M = np.zeros((6, 6))
    ref_G = [np.zeros((6, 6)), np.zeros((6, 6)), np.zeros((6, 6))]
    for q in range(len(q_w)):
        N, dL = p2_eval(q_bary[q])
        ref_M += q_w[q] * np.outer(N, N)
        dx = dL[:, 0] - dL[:, 2]; dy = dL[:, 1] - dL[:, 2]
        ref_G[0] += q_w[q] * np.outer(dx, dx)
        ref_G[1] += q_w[q] * (np.outer(dx, dy) + np.outer(dy, dx))
        ref_G[2] += q_w[q] * np.outer(dy, dy)

    y0, z0 = V[T[:, 0], 0], V[T[:, 0], 1]
    y1, z1 = V[T[:, 1], 0], V[T[:, 1], 1]
    y2, z2 = V[T[:, 2], 0], V[T[:, 2], 1]
    det = (y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0)
    area = 0.5 * np.abs(det)
    gl00 = (z1 - z2) / det; gl01 = (y2 - y1) / det
    gl10 = (z2 - z0) / det; gl11 = (y0 - y2) / det
    g00 = gl00**2 + gl01**2
    g01 = gl00*gl10 + gl01*gl11
    g11 = gl10**2 + gl11**2

    # Vectorized sparse assembly
    sig_e = np.where(attr > 0, sigma, sigma_air)
    Ae = (area[:, None, None] * (g00[:, None, None] * ref_G[0] + g01[:, None, None] * ref_G[1] + g11[:, None, None] * ref_G[2])
          + (area * sig_e * (-1j * omega * MU0))[:, None, None] * ref_M)
    rr = np.repeat(elem_dofs, 6, axis=1).ravel()
    cc = np.tile(elem_dofs, (1, 6)).ravel()
    A = sp.csc_matrix((Ae.ravel(), (rr, cc)), shape=(ndof, ndof))

    u_bc = np.zeros(ndof, dtype=np.complex128)
    x0, x1 = float(V[:, 0].min()), float(V[:, 0].max())
    for i in np.flatnonzero(is_outer):
        frac = (coords[i, 0] - x0) / max(1.0, x1 - x0)
        z_d = float(coords[i, 1])
        uL = (1.0 + k_val * (z_dL - z_d)) if z_d <= z_dL else np.exp(-k_val * (z_d - z_dL))
        uR = (1.0 + k_val * (z_dR - z_d)) if z_d <= z_dR else np.exp(-k_val * (z_d - z_dR))
        u_bc[i] = uL + (uR - uL) * frac

    free = ~is_outer
    u = u_bc.copy()
    u[free] = spla.spsolve(A[free][:, free], -(A[free][:, is_outer] @ u_bc[is_outer]))

    rho_te = np.zeros(len(stat_idx))
    phs_te = np.zeros(len(stat_idx))
    earth_idx = np.flatnonzero(attr > 0)
    for s_i, vid in enumerate(stat_idx):
        tn = np.hypot(stat_ty[s_i], stat_tz[s_i])
        ny, nz = (-stat_tz[s_i] / tn, stat_ty[s_i] / tn) if tn > 0 else (0.0, 1.0)
        if nz < 0:
            ny, nz = -ny, -nz
        asum = 0.0; de = 0.0j
        for e in earth_idx:
            tri = T[e]
            for lv in range(3):
                if tri[lv] == vid:
                    L = np.zeros(3); L[lv] = 1.0
                    _, dL = p2_eval(L)
                    gl = np.array([
                        [(z1[e]-z2[e])/det[e], (y2[e]-y1[e])/det[e]],
                        [(z2[e]-z0[e])/det[e], (y0[e]-y2[e])/det[e]],
                        [(z0[e]-z1[e])/det[e], (y1[e]-y0[e])/det[e]],
                    ])
                    grad = dL @ gl
                    gn = ny * grad[:, 0] + nz * grad[:, 1]
                    de += area[e] * np.dot(gn, u[elem_dofs[e]])
                    asum += area[e]
        de /= asum
        ht = de / (1j * omega * MU0)
        zte = u[vid] / ht
        rho_te[s_i] = (abs(zte) ** 2) / (omega * MU0)
        phs_te[s_i] = (-np.angle(zte, deg=True)) % 180.0
    return rho_te, phs_te


def main():
    global WORK
    ap = argparse.ArgumentParser(description="Verify 2D topography forward-solver accuracy.")
    ap.add_argument("--work-dir", default=None, help="Scratch directory (default: temporary directory)")
    args = ap.parse_args()
    WORK = pathlib.Path(args.work_dir) if args.work_dir else pathlib.Path(tempfile.mkdtemp(prefix="psmt2d_topo_"))
    WORK.mkdir(parents=True, exist_ok=True)
    # Test 1: M5 homogeneous 100 ohm-m mesh-refinement convergence
    print("[Test 1] M5 homogeneous 100 ohm-m mesh convergence (subdiv=1,2,4,8)", flush=True)
    m5_stats = np.linspace(-12000.0, 12000.0, 31)
    freqs_t1 = [0.01, 1.0, 10.0, 100.0]
    farg = ",".join(f"{f:.8g}" for f in freqs_t1)
    res_levels = {}
    for tag, sd, ra in [("L1_coarse", 1, 6.5e5), ("L2_fine2", 2, 5.5e4), ("L3_fine4", 4, 3.5e4), ("L4_ref8", 8, 1.5e4)]:
        mp = WORK / f"m5_homog_{tag}.mesh"
        dp = WORK / f"m5_homog_{tag}.dat"
        V, T, attr, sidx = build_topo_mesh(mp, m5_stats, z_m5, 16000.0, 9000.0, ra, 2.5e8, 1.5e8, surf_subdiv=sd)
        subprocess.run([SYNTH_BIN, "--hp3", str(mp), str(dp), farg], env=ENV, check=True, stdout=subprocess.DEVNULL)
        res_levels[tag] = (parse_dat(dp), V, T, attr, sidx)
        print(f"  {tag}: verts={len(V)}, tris={len(T)}, crest TM(0.01Hz)={res_levels[tag][0][(100.0, -4000.0, 'RHOYX')]:.2f}, valley TM={res_levels[tag][0][(100.0, 4800.0, 'RHOYX')]:.2f}", flush=True)

    d_ref = res_levels["L4_ref8"][0]
    for tag in ("L1_coarse", "L2_fine2", "L3_fine4"):
        d_cur = res_levels[tag][0]
        r_err = [abs(d_cur[k] - d_ref[k]) / d_ref[k] for k in d_ref if k[2].startswith("RHO")]
        p_err = [abs(d_cur[k] - d_ref[k]) for k in d_ref if k[2].startswith("PHS")]
        print(f"  {tag} vs L4_ref8: med_rho={100*np.median(r_err):.4f}%, max_rho={100*max(r_err):.3f}%, med_phs={np.median(p_err):.4f} deg, max_phs={max(p_err):.3f} deg", flush=True)

    # Test 2: Independent SciPy P2 FEM cross-check on M5 (TE + TM rho_a and phase)
    print("\n[Test 2] Independent SciPy P2 FEM vs PSMT2D on M5 (L3_fine4 mesh, TE + TM)", flush=True)
    d_l3, V3, T3, A3, S3 = res_levels["L3_fine4"]
    for f_chk in (0.01, 10.0):
        T_chk = round(1.0 / f_chk, 8)
        rho_sp_tm, phs_sp_tm = independent_scipy_p2_tm(V3, T3, A3, S3, f_chk, sigma=0.01)
        rho_sp_te, phs_sp_te = independent_scipy_p2_te(V3, T3, A3, S3, f_chk, sigma=0.01)
        rho_ps_tm = np.array([d_l3[(T_chk, round(x, 2), "RHOYX")] for x in m5_stats])
        phs_ps_tm = np.array([d_l3[(T_chk, round(x, 2), "PHSYX")] for x in m5_stats])
        rho_ps_te = np.array([d_l3[(T_chk, round(x, 2), "RHOXY")] for x in m5_stats])
        phs_ps_te = np.array([d_l3[(T_chk, round(x, 2), "PHSXY")] for x in m5_stats])
        rel_tm = np.abs(rho_ps_tm - rho_sp_tm) / rho_sp_tm
        dp_tm = np.abs(phs_ps_tm - phs_sp_tm)
        rel_te = np.abs(rho_ps_te - rho_sp_te) / rho_sp_te
        dp_te = np.abs(phs_ps_te - phs_sp_te)
        print(f"  f={f_chk} Hz TE: med_rho={100*np.median(rel_te):.4f}%, max_rho={100*np.max(rel_te):.3f}%, "
              f"med_phs={np.median(dp_te):.4f} deg, max_phs={np.max(dp_te):.3f} deg", flush=True)
        print(f"  f={f_chk} Hz TM: med_rho={100*np.median(rel_tm):.4f}%, max_rho={100*np.max(rel_tm):.3f}%, "
              f"med_phs={np.median(dp_tm):.4f} deg, max_phs={np.max(dp_tm):.3f} deg | "
              f"crest: {rho_ps_tm[10]:.2f} vs {rho_sp_tm[10]:.2f} | valley: {rho_ps_tm[21]:.2f} vs {rho_sp_tm[21]:.2f}", flush=True)

    # Test 3: Non-zero lateral elevation escarpment (z_L=-400m, z_R=+400m) + independent SciPy TE/TM
    print("\n[Test 3] Escarpment (z_L=-400m -> z_R=+400m, 100 ohm-m) + SciPy TE/TM cross-check", flush=True)
    esc_stats = np.linspace(-15000.0, 15000.0, 31)
    mp_esc = WORK / "escarpment.mesh"
    dp_esc = WORK / "escarpment.dat"
    Ve, Te, Ae, Se = build_topo_mesh(mp_esc, esc_stats, z_escarpment, 18000.0, 10000.0, 4.5e4, 3.0e8, 2.0e8, surf_subdiv=4)
    subprocess.run([SYNTH_BIN, "--hp3", str(mp_esc), str(dp_esc), "0.01,1.0,10.0"], env=ENV, check=True, stdout=subprocess.DEVNULL)
    d_esc = parse_dat(dp_esc)
    for f_chk in (0.01, 1.0, 10.0):
        T_chk = round(1.0 / f_chk, 8)
        print(f"  f={f_chk:4g} Hz | Left plateau (-15km, z=-400m): TE={d_esc[(T_chk, -15000.0, 'RHOXY')]:.2f}/{d_esc[(T_chk, -15000.0, 'PHSXY')]:.2f}deg, TM={d_esc[(T_chk, -15000.0, 'RHOYX')]:.2f}/{d_esc[(T_chk, -15000.0, 'PHSYX')]:.2f}deg", flush=True)
        print(f"             | Right plain  (+15km, z=+400m): TE={d_esc[(T_chk, +15000.0, 'RHOXY')]:.2f}/{d_esc[(T_chk, +15000.0, 'PHSXY')]:.2f}deg, TM={d_esc[(T_chk, +15000.0, 'RHOYX')]:.2f}/{d_esc[(T_chk, +15000.0, 'PHSYX')]:.2f}deg", flush=True)
    rho_sp_ete, phs_sp_ete = independent_scipy_p2_te(Ve, Te, Ae, Se, 1.0, sigma=0.01)
    rho_sp_etm, phs_sp_etm = independent_scipy_p2_tm(Ve, Te, Ae, Se, 1.0, sigma=0.01)
    rho_ps_ete = np.array([d_esc[(1.0, round(x, 2), "RHOXY")] for x in esc_stats])
    phs_ps_ete = np.array([d_esc[(1.0, round(x, 2), "PHSXY")] for x in esc_stats])
    rho_ps_etm = np.array([d_esc[(1.0, round(x, 2), "RHOYX")] for x in esc_stats])
    phs_ps_etm = np.array([d_esc[(1.0, round(x, 2), "PHSYX")] for x in esc_stats])
    print(f"  Escarpment f=1.0 Hz vs SciPy P2: TE med_rho={100*np.median(np.abs(rho_ps_ete-rho_sp_ete)/rho_sp_ete):.4f}% max={100*np.max(np.abs(rho_ps_ete-rho_sp_ete)/rho_sp_ete):.3f}% max_phs={np.max(np.abs(phs_ps_ete-phs_sp_ete)):.3f} deg | "
          f"TM med_rho={100*np.median(np.abs(rho_ps_etm-rho_sp_etm)/rho_sp_etm):.4f}% max={100*np.max(np.abs(rho_ps_etm-rho_sp_etm)/rho_sp_etm):.3f}% max_phs={np.max(np.abs(phs_ps_etm-phs_sp_etm)):.3f} deg", flush=True)

    # Test 4: Wannamaker et al. (1986) 450-m trapezoidal hill (f=2 Hz, TE + TM)
    print("\n[Test 4] Wannamaker et al. (1986) 450-m trapezoidal hill (100 ohm-m, f=2 Hz, TE + TM)", flush=True)
    base_x = 200.0 + 450.0 / np.tan(np.deg2rad(30.0))  # 979.42 m
    w_stats = np.linspace(-2500.0, 2500.0, 51)
    extra_corners = [-base_x, -200.0, 200.0, base_x]
    mp_w = WORK / "wannamaker_hill.mesh"
    dp_w = WORK / "wannamaker_hill.dat"
    Vw, Tw, Aw, Sw = build_topo_mesh(mp_w, w_stats, z_wannamaker_hill, 3500.0, 4000.0, 2500.0, 5e7, 5e7,
                                     surf_subdiv=4, pad_max=80000.0, z_air=-15000.0, z_bot=80000.0, extra_x=extra_corners)
    subprocess.run([SYNTH_BIN, "--hp3", str(mp_w), str(dp_w), "2.0"], env=ENV, check=True, stdout=subprocess.DEVNULL)
    d_w = parse_dat(dp_w)
    rho_sp_w, phs_sp_w = independent_scipy_p2_tm(Vw, Tw, Aw, Sw, 2.0, sigma=0.01)
    rho_sp_wte, phs_sp_wte = independent_scipy_p2_te(Vw, Tw, Aw, Sw, 2.0, sigma=0.01)
    rho_ps_w = np.array([d_w[(0.5, round(x, 2), "RHOYX")] for x in w_stats])
    phs_ps_w = np.array([d_w[(0.5, round(x, 2), "PHSYX")] for x in w_stats])
    rho_te_w = np.array([d_w[(0.5, round(x, 2), "RHOXY")] for x in w_stats])
    phs_te_w = np.array([d_w[(0.5, round(x, 2), "PHSXY")] for x in w_stats])
    rel_w = np.abs(rho_ps_w - rho_sp_w) / rho_sp_w
    dp_w_tm = np.abs(phs_ps_w - phs_sp_w)
    rel_wte = np.abs(rho_te_w - rho_sp_wte) / rho_sp_wte
    dp_w_te = np.abs(phs_te_w - phs_sp_wte)
    print(f"  Wannamaker Hill (f=2 Hz): crest TM={rho_ps_w[25]:.2f} (SciPy {rho_sp_w[25]:.2f}), TE={rho_te_w[25]:.2f} (SciPy {rho_sp_wte[25]:.2f}) | "
          f"mid-slope (y=600m) TM={rho_ps_w[31]:.2f} (SciPy {rho_sp_w[31]:.2f}), TE={rho_te_w[31]:.2f} (SciPy {rho_sp_wte[31]:.2f}) | "
          f"foot (y=1000m) TM={rho_ps_w[35]:.2f} (SciPy {rho_sp_w[35]:.2f}) | "
          f"far (y=2500m) TM={rho_ps_w[50]:.2f}, TE={rho_te_w[50]:.2f}", flush=True)
    print(f"  PSMT2D vs SciPy P2 (51 stations) TE: med_rho={100*np.median(rel_wte):.4f}%, max_rho={100*np.max(rel_wte):.3f}%, med_phs={np.median(dp_w_te):.4f} deg, max_phs={np.max(dp_w_te):.3f} deg", flush=True)
    print(f"  PSMT2D vs SciPy P2 (51 stations) TM: med_rho={100*np.median(rel_w):.4f}%, max_rho={100*np.max(rel_w):.3f}%, med_phs={np.median(dp_w_tm):.4f} deg, max_phs={np.max(dp_w_tm):.3f} deg", flush=True)


if __name__ == "__main__":
    main()
