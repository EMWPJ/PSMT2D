// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once

// Session state shared across the single-grid inversion driver modules:
// invert.cpp, invert_objective.cpp, and invert_coarse.cpp.

#include "inv2d/adaptive.hpp"
#include "inv2d/adaptive_coarse_update.hpp"
#include "inv2d/bounds.hpp"
#include "inv2d/coarse_startup_plane.hpp"
#include "inv2d/compact_metric.hpp"
#include "inv2d/constrained.hpp"
#include "inv2d/control.hpp"
#include "inv2d/current_coarse_step.hpp"
#include "inv2d/curvature.hpp"
#include "inv2d/datum.hpp"
#include "inv2d/forward.hpp"
#include "inv2d/hessian.hpp"
#include "inv2d/imprint.hpp"
#include "inv2d/invert.hpp"
#include "inv2d/invert_detail.hpp"
#include "inv2d/mesh.hpp"
#include "inv2d/optimize.hpp"
#include "inv2d/profiled_coarse_gauss_newton.hpp"
#include "inv2d/projected_gncg.hpp"
#include "inv2d/ps_regularization.hpp"
#include "inv2d/recycled_subspace.hpp"
#include "inv2d/search_metric.hpp"
#include "inv2d/soft_l1.hpp"
#include "inv2d/survey.hpp"
#include <array>
#include <chrono>
#include <cstddef>
#include <fstream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace invert_detail {

struct InvertDataCache {
  std::vector<double> y;
  std::vector<double> dphi_dy;
  std::vector<double> raw_log10_gradient;
  std::vector<Prediction> pred;
  double phi_d = 0.0;
  bool with_gradient = false;
  bool valid = false;
};

struct InvertSessionContext {
  using Clock = std::chrono::steady_clock;

  Control control;
  std::string error;
  ForwardMesh mesh;
  ForwardMesh fine_mesh;
  bool reduced = false;
  std::vector<Datum> data;
  SurveyStatus survey;
  std::vector<int> full;
  int n = 0;
  int ne = 0;
  Mesh earth;
  bool log10_coordinates = false;
  double log_min = 0.0;
  double log_max = 0.0;

  bool total_variation = false;
  bool gradient_support = false;
  bool curvature_stabilized_model = false;
  bool smooth_model = false;
  bool certified_postfit = false;
  bool dual_mode_postfit = false;
  bool regularizer_dual_cooling = false;
  bool soft_l1_model = false;
  bool ps_support_model = false;
  bool nonlinear_ps_model = false;
  PSGradientPenalty ps_penalty = PSGradientPenalty::SoftL1;
  std::vector<double> prior;
  double phi_unit = 0.0;
  double dev_s = 1.0;

  bool ps_model = false;
  std::unique_ptr<PSRegularization> ps_regularizer;
  PSSurveyDomain regularization_survey;
  bool amplitude_test = false;
  bool minimum_structure = false;
  bool direct_discrepancy = false;
  bool guarded = false;
  bool full_gncg = false;
  bool efficient_gncg = false;
  bool iterative_gncg = false;
  bool recycle = false;
  bool profiled_path = false;
  bool current_update = false;
  bool gn_start_krylov = false;
  bool krylov_update = false;
  bool use_regions = false;
  bool use_bands = false;

  ModelHessian H;
  double hmax = 0.0;
  double stationarity_reference_energy = 0.0;
  double stationarity_reference_objective = 0.0;
  std::unique_ptr<SmoothDualMetric> handoff_dual;
  Log10Pull pull;
  ForwardRequest request;
  std::vector<double> freqs;
  Algorithm algorithm = Algorithm::Rodi;

  double lambda = 0.0;
  double adaptive_previous_phi = 0.0;
  bool adaptive_have_previous = false;
  double adaptive_data_reference = -1.0;
  double adaptive_initial_data_g2 = -1.0;
  double adaptive_initial_gradient_energy = -1.0;
  double adaptive_initial_objective_reference = -1.0;
  bool adaptive_final_stationary = false;
  bool optimality_evaluated = false;
  bool initial_data_target_only = false;
  double numeric_data_phi = 0.0;
  std::ofstream optimality;

  bool hybrid_am0 = false;
  double am0_lam = 0.0;
  bool am0_phase = false;
  std::vector<double> m_ref;

  bool have_lambda = false;
  double gamma_abs = -1.0;
  double rms_prev = 0.0;
  double phi_prev = 0.0;
  double rms_at_lambda = 0.0;
  bool have_rms_base = false;
  std::vector<double> rms_since_lambda;
  bool lambda_balanced = true;
  int small_run = 0;
  bool have_model = false;
  std::vector<double> m_prev;
  bool have_occam_best = false;
  double lambda_occam = 0.0;
  double occam_rms = 0.0;
  double occam_phi_d = 0.0;
  double occam_phi_m = 0.0;
  std::vector<double> m_occam;
  std::vector<double> y_occam;
  std::vector<Prediction> pred_occam;
  bool finish_with_occam = false;
  std::vector<double> occam_final_y;
  std::vector<LogRow> rows;
  std::vector<Prediction> accepted_pred;
  std::vector<double> accepted_y;
  std::string reason;
  bool have_eval = false;

  InvertDataCache cache;
  int diag_probes = 0;
  std::vector<double> data_diag;
  std::vector<double> initial_raw_data_diagonal;
  ModelHessian search_hessian;
  std::vector<std::vector<double>> adaptive_raw_probe_columns;
  std::unique_ptr<CompactMetric> adaptive_probe_metric;
  int adaptive_probe_refreshes = 0;
  double adaptive_probe_floor = 0.0;
  std::size_t adaptive_diag_at = 0;
  double adaptive_diag_lambda = -1.0;

  std::size_t data_evaluation_calls = 0;
  std::size_t data_with_gradient_calls = 0;
  std::size_t probe_refresh_calls = 0;
  std::size_t probe_adjoint_columns = 0;
  std::size_t handoff_jvp_calls = 0;
  std::size_t search_jvp_calls = 0;
  std::size_t search_adjoint_calls = 0;
  std::size_t search_budget_early_exits = 0;

  std::unique_ptr<SmoothDualMetric> correction_metric;
  bool fixed_coarse_metric = false;
  std::unique_ptr<ProfiledBackground> background;
  std::vector<double> inverse_background;
  double inverse_background_scale = 0.0;

  std::unique_ptr<RegionalCoarseBasis> regions;
  CoarseAmplitudeProfile amplitude_profile;
  bool structure_active = false;
  bool profile_changed = false;
  std::vector<std::size_t> active_details;

  double coarse_forward_seconds = 0.0;
  double coarse_tangent_seconds = 0.0;
  std::size_t timed_forwards = 0;
  std::size_t timed_tangents = 0;
  double forward_cpu = 0.0;
  double adjoint_cpu = 0.0;
  double joint_cpu = 0.0;
  std::size_t n_forward_cpu = 0;
  std::size_t n_adjoint_cpu = 0;
  std::size_t n_joint_cpu = 0;
  std::size_t gn_cost_stops = 0;
  std::size_t joint_proposals = 0;
  std::size_t joint_accepts = 0;
  std::size_t band_directions = 0;
  std::size_t region_rescues = 0;
  std::size_t joint_retries = 0;
  std::size_t startup_planes = 0;
  std::size_t current_proposals = 0;
  std::size_t current_accepts = 0;
  std::size_t detail_attempts = 0;
  std::size_t detail_offset = 0;
  std::size_t amplitude_profile_checks = 0;
  std::size_t amplitude_profile_forwards = 0;
  std::size_t direct_attempts = 0;
  std::size_t direct_forwards = 0;
  std::size_t direct_tangents = 0;
  std::size_t path_profiles = 0;
  std::size_t path_trials = 0;
  std::size_t path_accepts = 0;
  double next_path_gap = std::numeric_limits<double>::infinity();
  bool path_cooling_ready = false;
  bool direct_accepted = false;
  std::size_t enrichment_frequency_work = 0;
  double revisit_gap = std::numeric_limits<double>::infinity();
  double revisit_lambda = -1.0;
  bool bands_enabled = false;
  bool pending_joint = false;
  std::vector<double> pilot_direction;
  AdaptiveCoarseUpdate pending_update;
  std::size_t spectral_tangents = 0;
  std::size_t spectral_adjoints = 0;
  std::size_t spectral_frequency_products = 0;

  std::unique_ptr<FactoredModelPreconditioner> factored_search_metric;
  double factored_search_lambda = -1.0;
  std::size_t search_metric_factorizations = 0;
  std::size_t search_metric_solves = 0;
  int early_cooling_steps = 0;
  int handoff_projection_steps = 0;
  std::unique_ptr<HP3DataSession> continuation_session;
  std::unique_ptr<RecycledSubspace> recycled;
  std::vector<std::pair<std::size_t, double>> phase_half_periods;

  Clock::time_point inv_t0 = Clock::now();
  Preconditioner preconditioner;
  Objective objective;
  OptimizeResult out;

  // Implemented in invert_objective_data.cpp
  void refresh_hmax();
  void apply_y(const std::vector<double>& yy);
  std::vector<double> continuation_model() const;
  HP3DataSession& retained_session();
  void model_product(const std::vector<double>& direction, std::vector<double>& result) const;
  int run_data(const std::vector<double>& yy, bool with_gradient, std::vector<double>& dphi_dy,
               double& phi_d, std::vector<Prediction>* pred, int nprobe = 0,
               std::vector<double>* node_diag = nullptr, bool keep_factors = false,
               std::vector<std::vector<double>>* node_probes = nullptr,
               std::vector<double>* raw_log10_gradient = nullptr,
               std::vector<std::vector<double>>* raw_node_probes = nullptr);
  void store_raw_probes(const std::vector<std::vector<double>>& raw);
  void evaluate_adaptive_optimality(const std::vector<double>& yy, bool new_iteration,
                                    double phi_d, double phi_m, double gd2, double gm2,
                                    const std::vector<double>& hm,
                                    const std::vector<double>& raw_log10_gradient,
                                    const std::vector<double>& model_chain,
                                    std::vector<std::vector<double>>& raw_node_probes,
                                    bool& actual_probe_refresh, Eval& ev);
  void apply_preconditioner(const std::vector<double>& g, std::vector<double>& p);

  // Implemented in invert_objective.cpp
  Eval evaluate_objective(const std::vector<double>& yy, bool new_iteration, bool with_gradient);

  // Implemented in invert_coarse.cpp & invert_coarse_background.cpp
  double compute_gn_curvature(const std::vector<double>& yy, const std::vector<double>& dir);
  void configure_coarse_background(OptimizeOptions& options);
  bool configure_coarse_options(OptimizeOptions& options, InvertStatus& status);

  // Implemented in invert_handoff_io.cpp
  struct AdaptiveStateReport {
    int code = 0;
    bool accepted_discrepancy_target = false;
    long double discrepancy_tolerance = 0.0L;
    long double postfit_limit = 0.0L;
    const ConstrainedResult* postfit = nullptr;
    int postfit_diagonal_refreshes = 0;
    int postfit_covariance_columns = 0;
    std::size_t postfit_forward_calls = 0;
    std::size_t postfit_adjoint_calls = 0;
    std::size_t postfit_jvp_calls = 0;
    double postfit_initial_phi_d = 0.0;
    double postfit_initial_phi_m = 0.0;
    std::array<double, 2> postfit_modal_rms{};
    bool have_postfit_modal_rms = false;
    bool postfit_modes_feasible = false;
    Hp3Verdict final_checkpoint_certificate = Hp3Verdict::unresolved;
    Hp3Verdict last_trial_certificate = Hp3Verdict::unresolved;
    int certificate_attempt = 0;
    bool phase_one_executed = false;
    const Hp3PhaseOneResult* phase_one = nullptr;
    const OptimizeOptions* options = nullptr;
  };
  bool restore_discrepancy_at_handoff(std::vector<double>& current_y, double limit);
  bool write_adaptive_state_json(const AdaptiveStateReport& report, InvertStatus& status) const;

  // Implemented in invert.cpp
  int run(const std::string& control_path, const std::string& lib_path, InvertStatus& status);
};

}  // namespace invert_detail
}  // namespace inv2d
