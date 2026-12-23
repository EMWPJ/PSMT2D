#!/usr/bin/env python3
# Copyright (c) 2026 Peijie Wang et al.
# SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
# See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.
"""Convert Triangle (.node/.ele) or Gmsh (.msh v2/v4) air-earth meshes into
the `# inv2d mesh 1` ASCII format consumed by PSMT2D.

Usage examples:
  # From Triangle output (prefix.node + prefix.ele) + station y-coordinates
  python3 scripts/convert_mesh_to_inv2d.py \
      --triangle path/to/profile \
      --stations-y -5000 -4500 ... 5000 \
      --rho-init 100.0 --air-attr -1 --earth-attr 1 \
      --out fine.mesh

  # From Gmsh ASCII .msh (v2.2 or v4.1) using physical surface tags
  python3 scripts/convert_mesh_to_inv2d.py \
      --gmsh path/to/profile.msh \
      --obs-dat path/to/obs.dat \
      --air-attr 1 --earth-attr 2 \
      --out fine.mesh
"""
from __future__ import annotations

import argparse
import pathlib
from collections import defaultdict
import numpy as np


def read_triangle(prefix: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    node_path = prefix.with_suffix(".node")
    ele_path = prefix.with_suffix(".ele")
    nlines = [l.strip() for l in node_path.read_text(encoding="utf-8").splitlines()
              if l.strip() and not l.strip().startswith("#")]
    nv = int(nlines[0].split()[0])
    idx_map: dict[int, int] = {}
    verts = np.zeros((nv, 2), dtype=float)
    for k in range(nv):
        parts = nlines[1 + k].split()
        idx_map[int(parts[0])] = k
        verts[k, 0] = float(parts[1])
        verts[k, 1] = float(parts[2])

    elines = [l.strip() for l in ele_path.read_text(encoding="utf-8").splitlines()
              if l.strip() and not l.strip().startswith("#")]
    hdr = elines[0].split()
    nt = int(hdr[0])
    nattr = int(hdr[2]) if len(hdr) > 2 else 0
    tris = np.zeros((nt, 3), dtype=int)
    attrs = np.ones(nt, dtype=int)
    for k in range(nt):
        parts = elines[1 + k].split()
        tris[k] = [idx_map[int(parts[1])], idx_map[int(parts[2])], idx_map[int(parts[3])]]
        if nattr > 0:
            attrs[k] = int(round(float(parts[4])))
    return verts, tris, attrs


def read_gmsh(msh_path: pathlib.Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    lines = [l.strip() for l in msh_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    fmt_i = lines.index("$MeshFormat") + 1
    ver = float(lines[fmt_i].split()[0])

    ni = lines.index("$Nodes") + 1
    idx_map: dict[int, int] = {}
    coords: list[tuple[float, float]] = []
    if ver < 4.0:
        nv = int(lines[ni].split()[0])
        for k in range(nv):
            p = lines[ni + 1 + k].split()
            idx_map[int(p[0])] = k
            coords.append((float(p[1]), float(p[2])))
    else:
        hdr = list(map(int, lines[ni].split()))
        nblocks = hdr[0]
        cur = ni + 1
        for _ in range(nblocks):
            bh = list(map(int, lines[cur].split()))
            nb = bh[3]
            cur += 1
            tags = [int(lines[cur + j]) for j in range(nb)]
            cur += nb
            for j, tag in enumerate(tags):
                p = lines[cur + j].split()
                idx_map[tag] = len(coords)
                coords.append((float(p[0]), float(p[1])))
            cur += nb

    ei = lines.index("$Elements") + 1
    tris_list: list[tuple[int, int, int]] = []
    attrs_list: list[int] = []
    if ver < 4.0:
        ne = int(lines[ei].split()[0])
        for k in range(ne):
            p = list(map(int, lines[ei + 1 + k].split()))
            if p[1] != 2:
                continue  # 3-node triangle only
            ntags = p[2]
            phys = p[3] if ntags >= 1 else 1
            v = p[3 + ntags:6 + ntags]
            tris_list.append((idx_map[v[0]], idx_map[v[1]], idx_map[v[2]]))
            attrs_list.append(phys)
    else:
        hdr = list(map(int, lines[ei].split()))
        nblocks = hdr[0]
        cur = ei + 1
        for _ in range(nblocks):
            bh = list(map(int, lines[cur].split()))
            ent_tag, etype, nb = bh[1], bh[2], bh[3]
            cur += 1
            if etype == 2:
                for j in range(nb):
                    p = list(map(int, lines[cur + j].split()))
                    tris_list.append((idx_map[p[1]], idx_map[p[2]], idx_map[p[3]]))
                    attrs_list.append(ent_tag)
            cur += nb

    return np.asarray(coords, dtype=float), np.asarray(tris_list, dtype=int), np.asarray(attrs_list, dtype=int)


def read_obs_station_y(obs_path: pathlib.Path) -> list[float]:
    ys: set[float] = set()
    for line in obs_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or s.startswith(">"):
            continue
        parts = s.split()
        if len(parts) >= 8:
            try:
                ys.add(float(parts[4]))
            except ValueError:
                pass
    return sorted(ys)


def find_interface_vertices(tris: np.ndarray, reg: np.ndarray) -> np.ndarray:
    edge_flags: dict[tuple[int, int], int] = defaultdict(int)
    for (a, b, c), r in zip(tris, reg):
        bit = 1 if r < 0 else 2
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_flags[key] |= bit
    iface: set[int] = set()
    for (u, v), fl in edge_flags.items():
        if fl == 3:
            iface.add(u)
            iface.add(v)
    return np.array(sorted(iface), dtype=int)


def main() -> int:
    ap = argparse.ArgumentParser(description="Convert Triangle or Gmsh 2D air-earth mesh to # inv2d mesh 1 format.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--triangle", type=pathlib.Path, help="Triangle mesh prefix (reads <prefix>.node and <prefix>.ele)")
    src.add_argument("--gmsh", type=pathlib.Path, help="Gmsh ASCII .msh file (v2.2 or v4.1)")
    ap.add_argument("--obs-dat", type=pathlib.Path, default=None, help="ModEM obs.dat file to extract station y-coordinates")
    ap.add_argument("--stations-y", type=float, nargs="+", default=None, help="Explicit station y-coordinates (m)")
    ap.add_argument("--air-attr", type=int, default=-1, help="Input triangle attribute/tag for air region")
    ap.add_argument("--earth-attr", type=int, default=1, help="Input triangle attribute/tag for earth region")
    ap.add_argument("--rho-init", type=float, default=100.0, help="Initial earth half-space resistivity (Ohm*m)")
    ap.add_argument("--rho-air", type=float, default=1.0e6, help="Air vertex resistivity tag (Ohm*m)")
    ap.add_argument("--flip-z", action="store_true", help="Negate input z coordinates (use if input z is positive upward)")
    ap.add_argument("--snap-tol", type=float, default=1.0, help="Max allowed distance (m) when snapping stations to surface vertices")
    ap.add_argument("--out", type=pathlib.Path, required=True, help="Output # inv2d mesh 1 path")
    args = ap.parse_args()

    if args.triangle is not None:
        verts, tris, raw_attr = read_triangle(args.triangle)
    else:
        verts, tris, raw_attr = read_gmsh(args.gmsh)

    if args.flip_z:
        verts[:, 1] = -verts[:, 1]

    reg = np.where(raw_attr == args.air_attr, -1, np.where(raw_attr == args.earth_attr, 1, 0))
    if np.any(reg == 0):
        bad = sorted(set(raw_attr[reg == 0].tolist()))
        raise ValueError(f"Unmapped region attributes {bad}; specify --air-attr and --earth-attr.")

    # Enforce positive triangle orientation and map vertex resistivity
    is_earth_v = np.zeros(len(verts), dtype=bool)
    for k, (a, b, c) in enumerate(tris):
        det = (verts[b, 0] - verts[a, 0]) * (verts[c, 1] - verts[a, 1]) - (verts[c, 0] - verts[a, 0]) * (verts[b, 1] - verts[a, 1])
        if det < 0.0:
            tris[k, 1], tris[k, 2] = c, b
        if reg[k] > 0:
            is_earth_v[[a, b, c]] = True

    iface_v = find_interface_vertices(tris, reg)
    if len(iface_v) == 0:
        raise RuntimeError("No air-earth interface edges found.")

    if args.stations_y is not None:
        sy_list = sorted(args.stations_y)
    elif args.obs_dat is not None:
        sy_list = read_obs_station_y(args.obs_dat)
    else:
        raise ValueError("Provide either --obs-dat or --stations-y.")

    station_ids: list[int] = []
    iface_y = verts[iface_v, 0]
    for sy in sy_list:
        j = int(np.argmin(np.abs(iface_y - sy)))
        err = abs(float(iface_y[j]) - sy)
        if err > args.snap_tol:
            raise ValueError(f"Station y={sy} m is {err:.3f} m from nearest interface vertex (tol={args.snap_tol} m).")
        station_ids.append(int(iface_v[j]))

    if len(set(station_ids)) != len(station_ids):
        raise ValueError("Duplicate interface vertex matched for multiple stations.")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        fh.write("# inv2d mesh 1\n")
        fh.write(f"{len(verts)} {len(tris)} {len(station_ids)}\n")
        for i, (y, z) in enumerate(verts):
            rho = args.rho_init if is_earth_v[i] else args.rho_air
            fh.write(f"{y:.10g} {z:.10g} {rho:.10g}\n")
        for (a, b, c), r in zip(tris, reg):
            fh.write(f"{a} {b} {c} {r}\n")
        for sid in station_ids:
            fh.write(f"{sid}\n")
    print(f"[OK] Wrote {args.out}: {len(verts)} verts ({int(is_earth_v.sum())} earth), {len(tris)} tris, {len(station_ids)} stations")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
