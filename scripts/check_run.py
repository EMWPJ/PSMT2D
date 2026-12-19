#!/usr/bin/env python3
# Copyright (c) 2026 Peijie Wang et al.
# SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
# See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.
import argparse
import json
import pathlib
import sys

REF_DEFAULT = {
    "m1_commemi2d1": {"rms": 0.966959, "phi_m": 63.0794},
    "m2_threeblock": {"rms": 0.755912, "phi_m": 37.9486},
    "m3_dipping":    {"rms": 0.991243, "phi_m": 646.40},
    "m4_continuous": {"rms": 1.016962, "phi_m": 74.2828},
    "m5_topography": {"rms": 0.990073, "phi_m": 120.1071},
    "coprod2":       {"rms": 1.440746, "phi_m": 4029.6423},
}

REF_ABLATION = {
    ("m4_continuous", "fine_only"):  {"rms": 1.0158, "phi_m": 57.35, "rms_tol": 2e-3, "phi_m_tol": 0.6},
    ("m4_continuous", "full_freq"):  {"rms": 1.0168, "phi_m": 72.50, "rms_tol": 2e-3, "phi_m_tol": 0.6},
    ("coprod2", "fine_only"):        {"rms": 1.4366, "phi_m": 4850.3, "rms_tol": 2e-3, "phi_m_tol": 2.0},
    ("coprod2", "skip_vcycle"):      {"rms": 1.4437, "phi_m": 3867.1, "rms_tol": 2e-3, "phi_m_tol": 2.0},
    ("coprod2", "full_freq"):        {"rms": 1.4217, "phi_m": 4474.0, "rms_tol": 2e-3, "phi_m_tol": 2.0},
}


def check_state(case_name: str, out_dir: pathlib.Path, ablation: str = "default") -> dict:
    path = out_dir / "mgopt_state.json"
    if not path.exists():
        raise FileNotFoundError(f"missing {path}")
    s = json.loads(path.read_text(encoding="utf-8"))
    label = f"{case_name}:{ablation}" if ablation != "default" else case_name
    print(f"[{label}] rms={s['final_rms']:.6f}  phi_d={s['final_phi_d']:.2f}  "
          f"phi_m={s['final_phi_m']:.4f}  lam={s['lambda_final']:.4g}  "
          f"fwd=({s['fine_fwd']}f,{s['coarse_fwd']}c)  wall={s['wall_s']:.2f}s")
    if ablation == "default":
        ref = REF_DEFAULT[case_name]
        rms_tol, phi_m_tol = 1e-3, 0.5
    else:
        key = (case_name, ablation)
        if key not in REF_ABLATION:
            raise ValueError(f"no ESM Table S8 ablation reference defined for {key}")
        ref = REF_ABLATION[key]
        rms_tol = ref["rms_tol"]
        phi_m_tol = ref["phi_m_tol"]
    assert abs(s["final_rms"] - ref["rms"]) < rms_tol, f"rms mismatch: {s['final_rms']} vs {ref['rms']}"
    assert abs(s["final_phi_m"] - ref["phi_m"]) < phi_m_tol, f"phi_m mismatch: {s['final_phi_m']} vs {ref['phi_m']}"
    if ablation != "fine_only":
        assert s["transpose_rel"] < 1e-13, f"transpose_rel too large: {s['transpose_rel']}"
    return s


def plot_model(mesh_path: pathlib.Path, out_png: pathlib.Path, title: str) -> None:
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    import numpy as np

    with mesh_path.open("r", encoding="utf-8") as f:
        lines = [l.strip() for l in f if l.strip() and not l.strip().startswith("#")]
    nv, nt = map(int, lines[0].split()[:2])
    pts = np.array([[float(x) for x in lines[1 + i].split()[:3]] for i in range(nv)])
    tris = []
    for t in range(nt):
        parts = lines[1 + nv + t].split()
        attr = int(parts[3]) if len(parts) > 3 else 1
        if attr >= 0:
            tris.append([int(parts[0]), int(parts[1]), int(parts[2])])
    tris = np.asarray(tris, dtype=int)

    y_km = pts[:, 0] * 1e-3
    z_km = pts[:, 1] * 1e-3
    log_rho = np.log10(np.clip(pts[:, 2], 1e-3, 1e6))

    fig, ax = plt.subplots(figsize=(7.2, 4.0), dpi=180)
    tri = mtri.Triangulation(y_km, z_km, tris)
    im = ax.tripcolor(tri, log_rho, shading="gouraud", cmap="RdYlBu", vmin=0.0, vmax=3.0)
    ax.invert_yaxis()
    ax.set_xlabel("Distance (km)")
    ax.set_ylabel("Depth (km)")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=r"$\log_{10}(\rho / \Omega\cdot\mathrm{m})$")
    fig.tight_layout()
    fig.savefig(out_png)


def main() -> int:
    ap = argparse.ArgumentParser(description="Check inversion outputs and optionally plot model.mesh.")
    ap.add_argument("case", choices=sorted(REF_DEFAULT.keys()), help="Benchmark case name")
    ap.add_argument("--ablation", choices=["default", "fine_only", "skip_vcycle", "full_freq"],
                    default="default", help="Configuration to validate (default or ESM Table S8 ablation)")
    ap.add_argument("--out-dir", type=pathlib.Path, default=None, help="Output directory (default: examples/<case>/out)")
    ap.add_argument("--plot", type=pathlib.Path, default=None, help="Optional PNG output path")
    args = ap.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    out_dir = args.out_dir or (root / "examples" / args.case / "out")
    check_state(args.case, out_dir, ablation=args.ablation)
    if args.plot is not None:
        plot_model(out_dir / "model.mesh", args.plot, args.case)
    return 0


if __name__ == "__main__":
    sys.exit(main())
