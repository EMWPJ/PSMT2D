// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/hp3_certificate.hpp"
#include "inv2d/hessian.hpp"
#include <array>
#include <functional>
#include <string>
#include <vector>
namespace inv2d {
struct ConstrainedEvaluation {
  double model=0, constraint=0;
  // Mathematical property, not a solver tuning option.
  bool exact_quadratic_model=false;
  // Exact mathematical certificate supplied by the oracle, never a tolerance.
  bool known_unconstrained_model_minimum=false;
  std::vector<double> model_gradient, constraint_gradient, data_diagonal;
  // Residual normalized so ||residuals||^2 = 1 + constraint.
  std::vector<double> residuals;
  // U columns already normalized to the constraint GN: U U^T.
  std::vector<std::vector<double>> data_columns;
  ModelHessian curvature;
};
struct ConstrainedRecord {
  int iteration=0, evaluations=0;
  double model=0, constraint=0, multiplier=0, kkt=0, complementarity=0, step=0;
  // Joint solver: fixed-reference H-dual box stationarity and full KKT.
  double stationarity=0, primal=0, dual=0, q_best=0, angle=0;
  // Unprojected fitted H-dual residual and angle (radians), diagnostics only.
  double best_fit_multiplier=0, best_fit_stationarity=0;
  bool accepted=true, multiplier_fresh=false, metrics_available=true;
  double predictor_scale=1;
  std::string multiplier_source;
  std::string status, reason;
  // Separate normalized TE and TM constraints and their KKT multipliers.
  std::array<double,2> mode_constraints{}, mode_multipliers{};
};
struct ConstrainedOptions {
  double lower=-2, upper=5, initial_multiplier=1;
  // Zero means no resource cap. Reaching a positive budget is not convergence.
  int max_iter=0;
  // Optional exact-quadratic R>=accepted-R trial-chain filter.
  bool exact_model_precheck=false;
  // Joint solver only: tangent and actual-point normal QP submissions.
  int max_inner_submissions=0;
};
struct ConstrainedResult {
  std::vector<double> m;
  std::vector<ConstrainedRecord> history;
  bool converged=false;
  int evaluations=0;
  int raw_evaluations=0, normal_evaluations=0, quadratic_precheck_rejections=0, rejected_chains=0;
  int gradient_evaluations=0, jvp_evaluations=0;
  int restoration_gradient_evaluations=0;
  double gradient_reference=0, objective_reference=0;
  std::string reason;
  int inner_submissions=0, data_secant_updates=0, data_secant_skips=0;
};
using ConstrainedObjective=std::function<ConstrainedEvaluation(const std::vector<double>&)>;
struct ConstrainedOracle {
  // Optional resource/cancellation check. May throw; never means convergence.
  // Called inside CPU subproblem/line-search loops as well as before oracles.
  std::function<void()> resource_guard;
  ConstrainedObjective gradient;
  // Optional raw-point JT only; must not refresh accepted probes or secants.
  std::function<std::vector<double>(const std::vector<double>&)> constraint_gradient;
  std::function<double(const std::vector<double>&)> value;
  // Joint mode: derivative of normalized residuals, so gc=2 J^T residuals.
  std::function<std::vector<double>(const std::vector<double>&,const std::vector<double>&)> jvp;
  // Optional absolute-clock cleanup guard for current-point metrics only.
  // If absent, resource_guard also guards diagnostics. Never permits PDE/QP.
  std::function<void()> diagnostic_guard;
};
using ConstrainedAccepted=std::function<void(const std::vector<double>&,const ConstrainedRecord&)>;
ConstrainedResult refine_constrained(const ConstrainedObjective&,const std::vector<double>&,
    const ConstrainedOptions&,const ConstrainedAccepted& accepted=ConstrainedAccepted());
// Fixed exact SPD model Hessian metric; no data curvature probes or BFGS updates.
ConstrainedResult refine_model_metric(const ConstrainedObjective&,const std::vector<double>&,
                                      const ConstrainedOptions&,const ConstrainedAccepted& = {});

struct DualModeEvaluation {
  double model=0;
  // Entries are ||r_k||^2 / budget_k^2 - 1, ordered TE, TM.
  std::array<double,2> constraints{};
  std::vector<double> model_gradient;
  std::array<std::vector<double>,2> constraint_gradients;
  bool differentiable=true;
};
using DualModeObjective=std::function<DualModeEvaluation(const std::vector<double>&,bool)>;
// Initial certification uses from == trial and a zero step and margin.
struct Hp3TrialDecision {
  Hp3Verdict verdict=Hp3Verdict::unresolved;
  bool precision_met=false;
};
using Hp3TrialCertificate=std::function<Hp3TrialDecision(const std::vector<double>& from,
    const std::vector<double>& trial,double alpha,double margin)>;
using Hp3StationarityOracle=std::function<Hp3KktBounds(const std::vector<double>&,
    const DualModeEvaluation&,const std::array<double,2>&)>;
using Hp3DirectionOracle=std::function<Hp3FeasibleDirection(const std::vector<double>&,
    const DualModeEvaluation&)>;
ConstrainedResult refine_dual_mode(const DualModeObjective&,const std::vector<double>&,
    const ModelHessian&,const ConstrainedOptions&,const ConstrainedAccepted& = {},
    const Hp3TrialCertificate& = {},const Hp3StationarityOracle& = {},
    const Hp3DirectionOracle& = {});

struct Hp3PhaseOneEvaluation {
  std::array<Hp3Bounds,2> constraints{{{-1.,std::numeric_limits<double>::infinity()},
                                       {-1.,std::numeric_limits<double>::infinity()}}};
  std::array<std::vector<Hp3Bounds>,2> gradients;
};
using Hp3PhaseOneOracle=std::function<Hp3PhaseOneEvaluation(const std::vector<double>& model,
                                                          bool gradients,bool refine)>;
using Hp3PhaseOneAccepted=std::function<void(const std::vector<double>& model,int step,
                                             const std::array<Hp3Bounds,2>& constraints)>;
struct Hp3PhaseOneResult {
  std::vector<double> model;
  Hp3Bounds excess;
  bool feasible=false;
  int steps=0;
  std::string reason;
};
Hp3PhaseOneResult hp3_find_feasible(const Hp3PhaseOneOracle&,const std::vector<double>& start,
    double lower,double upper,int max_steps,const Hp3PhaseOneAccepted& = {});

// Joint current-point tangent multiplier with data-only PSD secants.
// Unit log10 control step is intersected with the original box.
ConstrainedResult refine_joint_kkt(const ConstrainedOracle&,const std::vector<double>&,
                                  const ConstrainedOptions&,const ConstrainedAccepted& = {});

// Tangent-retaining, value-only normal feasible arc with deferred AD.
ConstrainedResult refine_feasible_arc(const ConstrainedOracle&,const std::vector<double>&,
                                     const ConstrainedOptions&,const ConstrainedAccepted& = {});

}
