// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once
#include "inv2d/hessian.hpp"
#include <memory>
namespace inv2d {
// Positive-down survey coordinates; finite, strictly increasing x chain.
struct PSSurveyDomain { std::vector<double> survey_x,survey_z; };
enum class PSGradientPenalty { Squared, SoftL1, Support, SquaredWithCurvature, SoftL1Majorizer, RobustCurvature };
enum class PSCurvatureScale { MeshDiameter, SurveyLength };
// Shares the exact Powell-Sabin basis and one-ring gradient Jacobian with forward modeling.
// Integrates smooth L2 deviation and gradient terms accurately; soft_l1 replaces only the gradient penalty.
// quadrature_order=0 uses adaptive error-controlled quadrature (tol = sqrt(eps_double)).
// Positive orders are for fixed-rule convergence tests; -1 tightens tolerance to eps_double^(2/3).
// Verification hooks only; not exposed as runtime control parameters.
class PSRegularization {
 public:
  PSRegularization(const Mesh&,double length,double weight_y,double weight_z,int quadrature_order=0,
                   const PSSurveyDomain* survey=nullptr,bool build_curvature=false,
                   PSCurvatureScale curvature_scale=PSCurvatureScale::MeshDiameter,
                   bool cache_micro_hessians=false);
  // Energy of a constant +1 log10-rho shift, including survey mass weighting.
  double unit_shift_energy() const;
  ~PSRegularization();
  PSRegularization(const PSRegularization&)=delete;
  PSRegularization& operator=(const PSRegularization&)=delete;
  void smooth_hessian(ModelHessian&) const;
  void roughness_hessian(ModelHessian&) const;
  // H1 + sum_K h_K^2 integral_K ||D^2 delta||_F^2; h_K is the parent diameter.
  // Exact PS microtriangle integral, including mixed derivatives; cached once.
  // This mesh-scale stabilization introduces no geological length or weight.
  void stabilized_hessian(ModelHessian&) const;
  // Sensitivity-weighted SPD Hessian:
  //   sum_K [ alpha_mass * mw_K * mass_K + w_K * (sy_K * smooth_y_K + smooth_z_K + h2_scale * curvature_K) ].
  // Preserves exact zero roughness for constant shifts; requires build_curvature=true if h2_scale>0.
  void weighted_hessian(ModelHessian& out, const std::vector<double>& tri_weights,
                        double alpha_mass = 1.0, double h2_scale = 0.0,
                        const std::vector<double>& mass_weights = {},
                        const std::vector<double>& y_scale = {}) const;
  // Exact C^inf bounded-support H2 curvature stabilizer over a quadratic base Hessian:
  //   phi = 0.5 * d^T H_base d + sum_K E_K / (1 + E_K / cap_K),
  // where E_K = 0.5 * d_K^T (w_K * h2_scale * C_K) d_K,
  // cap_K = max(1, w_K) * tau^2 * (area_K / L^2).
  // Concave in E_K -> exact analytic gradient and exact global PSD quadratic majorizer Hessian.
  void evaluate_bounded_h2(const ModelHessian& base_hessian,
                           const std::vector<double>& tri_weights,
                           double h2_scale, double tau,
                           const std::vector<double>& m,
                           const std::vector<double>& prior,
                           double& phi, std::vector<double>& grad,
                           ModelHessian& hessian, bool with_hessian = true) const;
  // Strictly-convex, scale-invariant separable anisotropic Huber-TV (Charbonnier)
  // edge-preserving gradient regularization with sensitivity weighting, lateral anisotropy,
  // and optional bounded H2 curvature:
  //   phi = 0.5 * d^T H_mass d
  //       + sum_K w_K * [sy_K * 2*e_yK/(sqrt(1+e_yK/cap_gK)+1)
  //                    +        2*e_zK/(sqrt(1+e_zK/cap_gK)+1)] + bounded_H2,
  // where e_yK = 0.5 * d_K^T smooth_y_K d_K, e_zK = 0.5 * d_K^T smooth_z_K d_K,
  // cap_gK = grad_tau^2 * (area_K / L^2). Returns exact analytic gradient and global SPD majorizer.
  void evaluate_edge_preserving(const ModelHessian& mass_hessian,
                                const std::vector<double>& tri_weights,
                                const std::vector<double>& y_scale,
                                double grad_tau, double h2_scale, double h2_tau,
                                const std::vector<double>& m,
                                const std::vector<double>& prior,
                                double& phi, std::vector<double>& grad,
                                ModelHessian& hessian, bool with_hessian = true) const;
  void evaluate(const std::vector<double>& m,const std::vector<double>& prior,bool soft_l1,
                double& phi,std::vector<double>& grad,ModelHessian& hessian,bool with_hessian=true) const;
  // Support returns exact objective/gradient and a PSD tangent quadratic majorizer (not exact Hessian).
  // SoftL1Majorizer preserves convex SoftL1 objective/gradient and returns a lagged-diffusivity majorizer.
  // RobustCurvature adds robust Frobenius curvature penalty using cached micro-triangle Hessians.
  // psi(q) = q/(1+q) with majorizer weight psi'(q) = 1/(1+q)^2 scaled by survey length L.
  void evaluate(const std::vector<double>& m,const std::vector<double>& prior,PSGradientPenalty penalty,
                double& phi,std::vector<double>& grad,ModelHessian& curvature,bool with_curvature=true) const;
 private:
  struct Data;
  std::unique_ptr<Data> data_;
};
}
