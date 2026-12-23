// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include <cstddef>
#include <functional>
#include <vector>
namespace inv2d {
// rodi: preconditioned Polak-Ribiere NLCG with 1D Gauss-Newton line search (Rodi & Mackie 2001).
// modem: Polak-Ribiere NLCG with cubic line search (ModEM NLCG.f90).
// Preconditioner applies C = (lambda*H + gamma*I)^{-1}; initial step prefers directional Newton step.
// lbfgs: strong Wolfe L-BFGS (up to 5 local secant pairs plus pinned initial_pairs).
// Split secant pairs (dg_data, dg_model) reweight on lambda changes without clearing memory.
// Unsplit pairs are discarded on lambda change; Rodi and NLCG reset conjugate directions.
// Initial inverse Hessian H0 = (s^T y / y^T C y) C with C = (lambda*H + gamma*I)^{-1}.
// With empty memory, takes direction -C*g and tries the directional Newton step first.
enum class Algorithm { Rodi, ModemNlcg, ModemLbfgs };
// Caller may update lambda when new_iteration is true; held fixed during line-search trials.
// When with_gradient is false, evaluate phi only (skip adjoint).
// When have_lambda is true, lambda is the regularization weight used for this gradient.
// When grad_data and grad_model match grad length, grad = grad_data + lambda * grad_model.
struct Eval {
  double phi = 0;
  std::vector<double> grad;
  std::vector<double> grad_data;
  std::vector<double> grad_model;
  double lambda = 0;
  bool have_lambda = false;
  bool restart = false;
  bool stop = false;
  // Reference model changed: discard secants and conjugate directions without reweighting.
  bool forget = false;
};
using Objective = std::function<Eval(const std::vector<double>& y, bool new_iteration, bool with_gradient)>;
using Preconditioner = std::function<void(const std::vector<double>& grad, std::vector<double>& out)>;
using ProjectedCorrection = std::function<std::vector<double>(
    const std::vector<double>&, const Eval&, const Preconditioner&)>;
// Denominator p^T H_tilde p in Rodi & Mackie (2001) eq. (30); called only for Algorithm::Rodi.
using Curvature = std::function<double(const std::vector<double>& y, const std::vector<double>& dir)>;
// L-BFGS secant pair (step s, gradient difference dg) from one accepted iteration.
// When split is true, dg = dg_data + lambda * dg_model is recomputed on lambda changes.
// Legacy curvature files have split=false and are dropped if lambda changes.
struct SecantPair {
  std::vector<double> s;
  std::vector<double> dg;
  std::vector<double> dg_data;
  std::vector<double> dg_model;
  double rho = 0;
  double lambda = 0;
  bool split = false;
};
struct ContinuationStep {
  std::vector<double> point;
  double lambda = 0.;
};
struct OptimizeOptions {
  int max_iter = 200;
  // Termination governed by stationarity/failure rather than a synthetic large iteration cap.
  bool unlimited_iterations = false;
  double grad_tol = 0;
  // L-BFGS only: pinned pairs sit at the oldest slot without consuming the 5-pair local budget.
  // On lambda change, split pinned pairs are reweighted and kept; unsplit ones are dropped.
  std::vector<SecantPair> initial_pairs;
  // Continuation resets the iteration safety budget per lambda stage (default: single global budget).
  bool budget_per_objective = false;
  // Number of local L-BFGS secant pairs retained (default 5).
  std::size_t lbfgs_history = 5;
  // When lower < upper, uses box-projected Armijo in log10(rho) and runs adjoint only on accepted steps.
  double lower = 0, upper = 0;
  // First projected step estimates Gauss-Newton curvature along the actual bounded displacement.
  Curvature projected_startup_curvature;
  // After the first step, coarse levels may precondition a local curvature correction with existing secants.
  Preconditioner correction_metric;
  ProjectedCorrection second_step_correction;
  std::function<std::vector<double>(const std::vector<double>&,const Eval&,
      const std::vector<double>&,const std::vector<double>&)> startup_plane;
  // After two steps, solves a correction in the subspace spanned by prior directions and current residual.
  std::function<std::vector<double>(const std::vector<double>&, const Eval&,
                                    const std::vector<double>&, int)> coarse_correction;
  // Every outer iteration after the two startup steps, reuse current secants
  // inside projected CG and give its direction the normal Armijo search.
  std::function<std::vector<double>(const std::vector<double>&, const Eval&,
      const std::vector<double>&, int, const Preconditioner&)> projected_gncg;
  // When both callbacks are supplied, use projected_gncg only at the initial
  // point and use coarse_correction (one trial) from the third step onward.
  bool initial_projected_gncg = false;
  std::function<void(bool)> coarse_correction_outcome;
  std::function<std::vector<double>()> retry_coarse_correction;
  // Returns a nonlinearly verified continuation step to accept and continue the level.
  std::function<ContinuationStep(const std::vector<double>&, const Eval&)> continuation_update;
  // Returns a nonlinearly verified feasible endpoint that completes the level upon acceptance.
  std::function<std::vector<double>(const std::vector<double>&, const Eval&)> terminal_update;
};
struct OptimizeResult {
  std::vector<double> y;
  double phi = 0;
  int iterations = 0;
  bool failed = false;
  std::size_t projected_value_trials = 0;
  std::size_t projected_rejected_trials = 0;
  // Line search failed to find a lower objective before reaching max iterations.
  bool no_descent = false;
  // Active secants at exit (pinned first, then local), reweighted to the final lambda.
  std::vector<SecantPair> pairs;
  bool second_step_corrected = false;
};
// Directional curvature callback used only by Rodi (empty if omitted).
void optimize(Algorithm algorithm, const Objective& objective, const Preconditioner& precondition,
              std::vector<double> y, const OptimizeOptions& options, OptimizeResult& out,
              const Curvature& curvature = Curvature());
}
