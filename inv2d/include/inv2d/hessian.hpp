// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/mesh.hpp"
#include <memory>
#include <vector>
namespace inv2d {
// Model Hessian of phi_m with respect to nodal values, accounting for one-ring gradient dependence.
// Symmetric CSR matrix satisfying phi_m = 0.5 * m^T H m.
struct ModelHessian {
  int n = 0;
  std::vector<int> row_ptr;
  std::vector<int> col;
  std::vector<double> value;
};
void build_model_hessian(const Mesh& mesh, double length_m, double weight_y, double weight_z,
                         ModelHessian& out);
// First-order smoothness plus L2 prior deviation for delta = m - m_ref in log10(rho).
// phi = int (delta^2/L^2 + (w_y d_y delta)^2 + (w_z d_z delta)^2) dA.
// Uniform +1 shift costs Area/L^2, matching a 1-decade gradient across survey length L (no depth weighting).
// phi = 0.5 * delta^T H delta, grad = H * delta; for constant reference, gradient term acts on m directly.
void build_smooth_hessian(const Mesh& mesh, double length_m, double weight_y, double weight_z,
                          ModelHessian& out);
// Smooth total variation penalty on nodal log10(rho).
// phi = sum (A/L^2) sqrt(eps^2 + (L w_y dm/dy)^2 + (L w_z dm/dz)^2) with dimensionless eps.
// Exact gradient dphi/dm; frozen 1/sqrt secant Hessian is SPD and satisfies H * m = dphi/dm.
void assemble_total_variation(const Mesh& mesh, const std::vector<double>& m, double length_m, double weight_y,
                              double weight_z, double eps, double& phi, std::vector<double>& grad, ModelHessian& out);
// Minimum gradient support + Tukey biweight prior deviation on nodal log10(rho).
// Dimensionless squared gradient q = (L w_y dm/dy)^2 + (L w_z dm/dz)^2.
// Support term q/(q+1) saturates at survey-scale contrasts without an extra beta parameter.
// Prior deviation uses Tukey biweight on triangle mean Delta = mean(m - m_ref) with cutoff 1.
// Cutoff matches the 1-decade shift scale used to normalize lambda.
// For |Delta| < 1: psi = (1/6)[1 - (1 - Delta^2)^3]; for |Delta| >= 1: psi = 1/6 with zero slope.
// Sub-decade drifts are pulled back toward prior while >1-decade anomalies are unpenalized.
// phi = sum (A/L^2) [q/(q+1) + psi] with exact gradient dphi/dm.
// Secant Hessian freezes ds/dq and uses (1 - Delta^2)^2 (0 for |Delta| >= 1); satisfies H*m = grad when m_ref=0.
// dev_s must be positive (validated only; does not enter phi).
void assemble_gradient_support(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& m_ref,
                               double length_m, double weight_y, double weight_z, double dev_s, double& phi,
                               std::vector<double>& grad, ModelHessian& out);
// Solves (lambda H + gamma I) p = rhs; if gamma_abs < 0, sets gamma = 1e-6 * max_diag(H).
// Inversion passes data-curvature damping gamma; INV2D_GAMMA_REL overrides when set.
void precondition(const ModelHessian& hessian, double lambda, const std::vector<double>& rhs,
                  std::vector<double>& p, double gamma_abs = -1.0);
// Reuses one sparse Cholesky factorization across multiple solves for fixed (lambda, H, D).
class FactoredModelPreconditioner {
public:
  FactoredModelPreconditioner(const ModelHessian& hessian, double lambda, const std::vector<double>& diag);
  ~FactoredModelPreconditioner();
  void solve(const std::vector<double>& rhs, std::vector<double>& out) const;
private:
  struct Factor;
  std::unique_ptr<Factor> factor_;
};
// Solves (lambda H + diag(D)) p = rhs with strictly positive diagonal entries D.
void precondition(const ModelHessian& hessian, double lambda, const std::vector<double>& rhs,
                  std::vector<double>& p, const std::vector<double>& diag);
}
