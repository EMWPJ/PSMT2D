// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once

// Internal helpers and phase contexts for the single-grid inversion driver
// (invert.cpp, invert_io.cpp, invert_postfit.cpp, invert_policy.cpp).

#include "inv2d/constrained.hpp"
#include "inv2d/control.hpp"
#include "inv2d/datum.hpp"
#include "inv2d/forward.hpp"
#include "inv2d/hessian.hpp"
#include "inv2d/hp3_certificate.hpp"
#include "inv2d/invert.hpp"
#include "inv2d/mesh.hpp"
#include "inv2d/ps_regularization.hpp"
#include "inv2d/survey.hpp"
#include <array>
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace inv2d {
namespace invert_detail {

// Standard stopping-reason strings shared between invert.cpp and invert_io.cpp.
extern const char* kStopRms;
extern const char* kStopIter;
extern const char* kStopModel;
extern const char* kStopDelta;
extern const char* kStopOccam;
extern const char* kStopAdaptiveJoint;
extern const char* kStopAdaptive;
extern const char* kMiss;

// Per-iteration telemetry row written to iteration.txt.
struct LogRow {
  int iter = 0;
  double rms = 0.0, lambda = 0.0, phi_d = 0.0, phi_m = 0.0, dlog = 0.0;
  bool anchor = false;
};

// Running RMS accumulator grouped by station, frequency, or component.
struct Acc {
  double ss = 0.0;
  int n = 0;
  void add(double r);
  double rms() const;
};

// Utility and linear-algebra helpers.
double log_sigma_median(const std::vector<Datum>& data);
bool ensure_dir(const std::string& path);
double rho_stable(double y, double rho_min, double rho_max);
void hessian_times(const ModelHessian& h, const std::vector<double>& x, std::vector<double>& y);
double dot(const std::vector<double>& a, const std::vector<double>& b);
double predicted_component(const Prediction& p, Quantity q);
double datum_value(const std::vector<Prediction>& pred, const Datum& one);
void deflate_linear(const std::vector<double>& y, const std::vector<double>& z, std::vector<double>& m);
bool internal_value(const Prediction& p, Quantity q, double& v);
std::string component_name(const Datum& d);
const char* certificate_label(Hp3Verdict verdict);

// Output writers and failure-status helper.
bool write_rms_file(const std::string& path, const std::vector<Datum>& data,
                    const std::vector<double>& pred, std::string& error);
bool write_iteration_file(const std::string& path, const std::string& algorithm,
                          const std::vector<LogRow>& rows, const std::string& stop,
                          std::string& error);
void fail(InvertStatus& status, int code, const std::string& message);

// Shared state and callbacks passed into run_postfit_refinement().
using ApplyYFn = std::function<void(const std::vector<double>&)>;
using RunDataFn = std::function<int(const std::vector<double>&, bool, std::vector<double>&, double&,
                                    std::vector<Prediction>*, int, std::vector<double>*, bool,
                                    std::vector<std::vector<double>>*, std::vector<double>*,
                                    std::vector<std::vector<double>>*)>;

struct PostfitContext {
  const Control& control;
  InvertStatus& status;
  ForwardMesh& mesh;
  const Mesh& earth;
  const std::vector<int>& full;
  int ne = 0;
  std::vector<Datum>& data;
  std::vector<double>& freqs;
  const std::vector<Datum>& all_data;
  const std::vector<double>& all_freqs;
  const SurveyStatus& survey;
  const ForwardRequest& request;
  const ModelHessian& H;
  const std::vector<double>& prior;
  const std::unique_ptr<PSRegularization>& ps_regularizer;
  bool smooth_model = false;
  bool certified_postfit = false;
  bool dual_mode_postfit = false;
  bool log10_coordinates = false;
  int diag_probes = 0;
  double& lambda;
  double phi_unit = 0.0;
  long double postfit_limit = 0.0L;
  int& code;
  std::string& reason;
  std::string& error;
  bool& adaptive_final_stationary;
  bool& optimality_evaluated;
  std::vector<double>& final_y;
  std::vector<double>& accepted_y;
  bool& have_eval;
  std::vector<Prediction>& accepted_pred;
  std::vector<LogRow>& rows;
  std::size_t& data_evaluation_calls;
  std::size_t& data_with_gradient_calls;
  std::size_t& probe_adjoint_columns;

  // Post-fit result and telemetry fields populated by run_postfit_refinement().
  ConstrainedResult& postfit;
  bool& postfit_executed;
  int& postfit_diagonal_refreshes;
  int& postfit_covariance_columns;
  std::size_t& postfit_forward_calls;
  std::size_t& postfit_adjoint_calls;
  std::size_t& postfit_jvp_calls;
  double& postfit_initial_phi_d;
  double& postfit_initial_phi_m;
  std::array<double, 2>& postfit_modal_rms;
  bool& have_postfit_modal_rms;
  bool& postfit_modes_feasible;
  Hp3Verdict& final_checkpoint_certificate;
  Hp3Verdict& last_trial_certificate;
  int& certificate_attempt;
  bool& phase_one_executed;
  Hp3PhaseOneResult& phase_one;

  // Callbacks into invert_control's coordinate map and forward/adjoint runner.
  ApplyYFn apply_y;
  RunDataFn run_data;
};

// Executes the constrained post-fit minimum-structure refinement stage
// (feasible_arc, structured_filtered, dual_mode_certified, or model_metric).
// Returns 0 on normal completion (check ctx.code for convergence) or 2 on fatal setup error.
int run_postfit_refinement(PostfitContext& ctx);

}  // namespace invert_detail
}  // namespace inv2d
