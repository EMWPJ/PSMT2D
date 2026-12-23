// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/hessian.hpp"
#include <array>
#include <vector>
namespace inv2d {
// Opt-in flat rectangular nodal material, bilinear in log10rho. Row-major
// iz*ny+iy, ny=y_nodes.size(). Validate after mutating the public arrays.
struct RectQ1 {
 std::vector<double> y_nodes,z_nodes,log10_rho;
 double bg_log10_rho=2;
 int size()const;
 void validate()const;
 // Four convex weights ordered (lower-left, lower-right, upper-left,
 // upper-right). Internal ties use the lower-index rectangle; both outer
 // endpoints included. Outside/nonfinite point -> false, outputs unchanged.
 // On validated grids lookup is O(log ny + log nz).
 bool local_weights(double y,double z,std::array<int,4>&id,std::array<double,4>&w)const;
 // Outside/nonfinite point -> fixed background; otherwise convex log10rho.
 double value_at(double y,double z)const;
};
// Geometry-only Stieltjes H1, natural boundaries. Dual widths are half the
// adjacent interval widths. Mass=dy_dual*dz_dual/L^2; horizontal edge weight
// dz_dual/hy and vertical dy_dual/hz. No free directional/depth coefficients.
// phi=sum mass*delta^2 + sum edge_weight*(delta_j-delta_i)^2.
// This transverse/mass-lumped graph differs from exact Q1 H1 by a PSD matrix;
// affine gradient energy and constant unit-shift energy are exact. Full affine
// mass energy is lumped (not generally exact). See research control derivation.
// Rejects nonrepresentable geometry/coefficients or loss of positive CSR row
// mass. Output arguments change only on success. Hessian is exactly 2*Kgraph.
void rect_q1_graph_h1_hessian(const RectQ1&,double length,ModelHessian&);
double rect_q1_unit_shift_energy(const RectQ1&,double length);
void rect_q1_graph_h1_evaluate(const RectQ1&,double length,const std::vector<double>&m,
 const std::vector<double>&prior,double&phi,std::vector<double>&gradient,ModelHessian&);
}
