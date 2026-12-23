// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/hessian.hpp"
#include <vector>
#include <memory>

namespace inv2d {
// Exact SPD regularization Riesz inverse: no diagonal shift or search overrides.
// g is the raw log10-rho covector. Non-nested discretizations can still differ.
class SmoothDualMetric {
 public:
  explicit SmoothDualMetric(const ModelHessian&);
  ~SmoothDualMetric();
  double energy(const std::vector<double>& g) const;
  void solve(const std::vector<double>& rhs, std::vector<double>& out) const;
 private:
  struct Data;
  std::unique_ptr<Data> data_;
};
// Mask the same box-blocked components in total and model covectors.
bool project_box_covectors(const std::vector<double>& rho, double rho_min, double rho_max,
                           std::vector<double>& total, std::vector<double>& model);
class CompactMetric;
// raw columns are unscaled J_w^T z in log10-rho units, from the last probe refresh.
// The current chain is reapplied at every accepted point; no extra data diagonal.
std::unique_ptr<CompactMetric> probe_gn_preconditioner(
    const ModelHessian& h, double lambda, const std::vector<std::vector<double>>& raw_columns,
    const std::vector<double>& chain, double* numerical_floor = nullptr);
int curvature_probe_count(int n_data);
// Estimates from geometric decay whether another optional CG step is worthwhile.
bool cg_progress_within_budget(double relative_residual_squared, double target_relative_residual,
                               int products, int budget);
// Congruence transform Hy = D * Hm * D preserving positive semi-definiteness.
ModelHessian pullback_hessian(const ModelHessian& hessian,
                             const std::vector<double>& dm_dy);
// Single stabilization floor: sqrt(eps_double) * (max(raw) + lambda * maxdiag(Hy)).
// Returns all zeros when total scale vanishes (valid only for zero RHS).
std::vector<double> stabilized_data_diagonal(const std::vector<double>& raw_diag,
                                           const ModelHessian& hy, double lambda);
}
