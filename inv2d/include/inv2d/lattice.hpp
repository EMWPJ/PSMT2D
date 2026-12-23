// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/cutcell.hpp"
#include "inv2d/invert.hpp"
#include <string>
#include <vector>
namespace inv2d {
// Independent rectangular parameter lattice (one log10(rho) per cell, indexed iz * ny + iy).
// y along profile, z downward; exterior uses fixed background resistivity.
struct Lattice {
  double y0 = 0, y1 = 0, z0 = 0, z1 = 0;
  int ny = 0, nz = 0;
  double background_rho = 100;
  std::vector<double> log10_rho;
};
bool lattice_valid(const Lattice& lat, std::string& error);
// Owning cell index at (y, z), or -1 outside; shared edges go to lower index.
int lattice_cell(const Lattice& lat, double y, double z);
// Converts lattice cells to axis-aligned RectBlocks in log10_rho order.
bool lattice_blocks(const Lattice& lat, std::vector<RectBlock>& blocks, std::string& error);
// Cuts a triangle only against lattice cells overlapping its bounding box (ascending iz, iy).
// Exact match to cut_triangle; triangles outside the lattice use background conductivity.
bool cut_lattice_triangle(const Lattice& lat, const RectBlock* blocks, double y0, double z0, double y1, double z1,
                          double y2, double z2, std::vector<CutSample>& samples, std::string& error);
// 2x2 uniform refinement per cell; child cells inherit parent log10(rho).
bool lattice_refine(const Lattice& src, Lattice& dst, std::string& error);
// Loads log10(rho) from a previous lattice file (geometry must match lat).
bool read_lattice_rho(const std::string& path, Lattice& lat, std::string& error);
bool write_lattice(const std::string& path, const Lattice& lat, std::string& error);
// Curvature penalty phi_m = int L^2 (w_y^2 m_yy^2 + w_z^2 m_zz^2) dA.
// L is survey length; second derivatives use cell-center differences (vanish on linear functions).
// Computes gradient dphi_m/dm and optional Hessian diagonal.
void lattice_curvature(const Lattice& lat, const std::vector<double>& m, double length_m, double weight_y,
                       double weight_z, double& phi_m, std::vector<double>& grad, std::vector<double>* diag);
// Entry point when control.lattice == 1 (forward on fine mesh, unknowns on lattice).
int invert_lattice(const Control& control, const std::string& lib_path, InvertStatus& status);
}
