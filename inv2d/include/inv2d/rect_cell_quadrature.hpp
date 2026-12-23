// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
namespace inv2d {
struct ForwardMesh;
struct RectCells;
// Geometry-only SIGQ3 packet. Each parent's normalized weights sum to one.
// bary is interleaved (lambda0,lambda1,lambda2); cell=-1 is background/air.
struct RectCellQuadrature {
  std::vector<uint64_t> offsets;
  std::vector<double> bary, weights, y, z;
  std::vector<int> cell;
  size_t total_points() const { return weights.size(); }
};
// Exact clipping against nonuniform rectangular cells, including their exterior.
// Air uses one Gauss5x5 Duffy rule; each clipped subtriangle uses the same rule.
// Rejects invalid geometry/material grids with std::invalid_argument.
RectCellQuadrature build_rect_cell_quadrature(const ForwardMesh&, const RectCells&);
// Explicit per-parent FEM orders (exactly ntri entries, each 2 or 4), including
// air parents. P2 uses Gauss3x3 per subtriangle: degree-four mass and degree-two
// stiffness are exact. P4 retains Gauss5x5: degree-eight mass and degree-six
// stiffness are exact. The Duffy Jacobian raises the required 1D degree by one.
// This changes integration cost, never clipping geometry or material ownership.
// The two-argument overload above always retains its original Gauss5x5 packet.
RectCellQuadrature build_rect_cell_quadrature(const ForwardMesh&, const RectCells&,
                                            const std::vector<int>& orders);
}
