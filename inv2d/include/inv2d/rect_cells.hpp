// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/hessian.hpp"
#include <vector>

namespace inv2d {
// Independent, positive-down, flat-surface material grid. Row-major iz*ny+iy.
struct RectCells {
  std::vector<double> y_edges, z_edges, log10_rho;
  double background_log10 = 2.0;
  // Call validate() once after mutating public arrays. Lookups are O(log ny + log nz).
  // Internal edges belong to the lower-index cell; both outer endpoints are included.
  // Outside/nonfinite coordinates return -1 (background).
  int cell_at(double y, double z) const;
  int size() const;
  void validate() const;
};
// Split every interval at its midpoint and copy parent material exactly.
RectCells rect_cells_bisect(const RectCells&);
// Flat survey only (ground z=0). Stations must be finite and strictly increasing.
// Bounds describe the underground forward domain; no truth input. Frequencies may
// be unordered. Core depth=min(delta1000(fmin),2*survey_length,domain_depth).
// Vertical widths=min(delta10(fmax)/4+0.1*depth,delta10(fmin)/4), padding grows
// by 0.15*distance. Final sliver (<half next width) merges into its neighbor.
RectCells make_rect_cells(const std::vector<double>& stations,
                         const std::vector<double>& frequencies,
                         double y_min, double y_max, double z_bottom,
                         double background_log10 = 2.0);
// phi = sum area/L^2 * delta^2 + sum(face_length/center_distance)*(delta_j-delta_i)^2.
// Natural (zero-flux) boundaries. delta=m-prior; no user-set directional weights.
// Rejects nonrepresentable coefficients and CSR conditioning that loses positive
// row mass (strict diagonal dominance, with arithmetic roundoff accounted for),
// or whose encoded row mass differs from physical 2*area/L^2 by more than
// sqrt(epsilon_double) relative error. These machine-derived checks add no floor.
// Evaluation sums positive mass and face differences directly, never H*delta.
// Nonfinite outputs reject. Hessian/evaluation output arguments change only on success.
void rect_cells_h1_hessian(const RectCells&, double length, ModelHessian&);
double rect_cells_unit_shift_energy(const RectCells&, double length);
void rect_cells_h1_evaluate(const RectCells&, double length,
                            const std::vector<double>& m, const std::vector<double>& prior,
                            double& phi, std::vector<double>& grad, ModelHessian&);
}
