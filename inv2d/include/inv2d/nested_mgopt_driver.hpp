// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once

// Internal driver state and phase declarations for the FMG-Nested-MG/Opt
// 2D MT inversion workflow. Implementation is split across:
//   - nested_mgopt_coarse.cpp : evaluation helpers, v3 regularization, Phase 1 coarse FMG
//   - nested_mgopt_vcycle.cpp : Phase 2 fine verification & V-cycles, Phase 3 KKT polish
//   - nested_mgopt_invert.cpp : public invert_nested_mgopt entry point & I/O

#include "inv2d/control.hpp"
#include "inv2d/nested_mgopt_detail.hpp"
#include "inv2d/ps_regularization.hpp"
#include <chrono>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace mgopt_detail {

bool env_flag_enabled(const char* name);

// 95th-percentile positive diagonal entry of a ModelHessian (reflects active
// survey-core stiffness scale while remaining immune to isolated H2 outliers).
double diag_p95_of(const ModelHessian& H);

// Purely geometric median earth edge length incident to station vertices.
double station_surface_edge_length(const ForwardMesh& mesh);

// Per-vertex dual area on an earth mesh: A_i = (1/3) sum_{K ni i} area(K).
Vector earth_dual_areas(const Mesh& earth);

// Converts vertex sensitivity density s_i into bounded dimensionless per-triangle weights.
Vector sensitivity_to_tri_weights(const Mesh& earth, const Vector& s_vert,
                                  double beta, double w_min, double w_max,
                                  double* s_ref_out = nullptr);

// Holds all shared state across the three multiscale stages (plus optional KKT polish):
//   Stage 1: Coarse-grid FMG warm start (1-DOF background alignment, Rayleigh lambda0
//            calibration, coarse GNCG annealing) prolonged to the fine grid.
//   Stage 2: Fine-grid verification and optional two-grid tau_c MG/Opt V-cycles.
//   Stage 3: Fine-grid GNCG finish with adaptive cooling and noise-floor plateau stopping.
//   Optional polish: Feasible minimum-structure KKT polishing (min Phi_m s.t. Phi_d <= target).
struct MgoptDriver {
  const Control& control;
  ForwardMesh& fine_mesh;
  ForwardMesh& coarse_mesh;
  const std::vector<Datum>& data;
  const std::vector<double>& freqs;
  const std::vector<size_t>& freq_index;
  EarthMeshData& fine_e;
  EarthMeshData& coarse_e;
  const Log10Pull& pull_c2f;
  const Log10Pull& pull_f2c;
  const PSRegularization& ps_f;
  const PSRegularization& ps_c;
  ModelHessian& H_f;
  ModelHessian& H_c;
  const ForwardRequest& req_f;
  const ForwardRequest& req_c;

  PSGradientPenalty penalty;
  bool nonquad_model = false;
  double log_min = 0.0;
  double log_max = 0.0;
  double rms_target = 1.0;
  double target_phi_d = 0.0;
  double lambda_min = 1.0e-5;
  double huber_delta = 0.0;
  int max_outer = 20;
  double transpose_rel = 0.0;

  // Mutable optimization state shared across phases.
  Vector m_c;
  Vector m_f;
  double phi_d_f = 0.0;
  double phi_m_f = 0.0;
  double rms_f = 0.0;
  double lambda = 0.0;
  double lambda_init = 0.0;
  Vector g_d_f;
  Vector irls_w_f;
  Vector freq_energy_f;
  std::vector<Prediction> accepted_pred;
  std::vector<MgoptLogRow> log_rows;

  bool use_selected_jvp = true;
  bool use_coarse_mg = true;
  bool hit_noise_floor = false;
  bool hit_lambda_min = false;
  bool skip_coarse_fmg = false;
  bool skip_vcycle = false;
  bool force_full_freq = false;
  // Dimensionless physics-derived v3.2 defaults (zero per-model tuning).
  double skin_coarse_factor = 1.0;
  bool use_band1_lf = true;
  double h2_scale = 3.0e-5;
  double sens_beta = 0.70;
  double sens_wmin = 0.08;
  double sens_wmax = 12.0;
  double mass_alpha = 8.0;
  double bounded_h2_tau = 20.0;
  bool tail_anchored_mass = true;
  double shallow_y_boost = 3.0;
  double shallow_z_scale = 1.2;
  Vector w_tri_f_cached;
  Vector w_tri_c_cached;
  bool sens_initialized = false;
  int global_step = 0;

  size_t fine_fwd = 0, fine_adj = 0, fine_jvp = 0;
  size_t coarse_fwd = 0, coarse_adj = 0, coarse_jvp = 0;
  std::chrono::steady_clock::time_point t0;
  std::string error;

  double elapsed() const;

  void eval_model_term(const PSRegularization& ps, const ModelHessian& H_const,
                       const Vector& m, const Vector& prior,
                       double& phi_m, Vector& grad_m, ModelHessian& H_cur, bool need_H) const;

  double eval_model_energy(const PSRegularization& ps, const ModelHessian& H_const,
                           const Vector& m, const Vector& prior) const;

  static double capped_lm_gamma(double lam, double hmax, double gd2, double phi_d, size_t ne);

  bool estimate_gn_diag_rademacher(HP3DataSession& sess, const Vector& full_m,
                                   const std::vector<int>& full_idx,
                                   const Vector& irls_w, const Vector& data_mask,
                                   int n_probes, Vector& d_out);

  Vector build_prec_diag(HP3DataSession&, const Vector&,
                         const std::vector<int>& full_idx,
                         const Vector&, const Vector&,
                         double lam, double hmax, double gd2, double phi_d);

  bool build_coarse_skin_mask(double rho_bg, double skin_factor, double keep_low_frac,
                              const Vector& base_mask, Vector& out_mask, size_t& n_active,
                              size_t& n_freqs_kept) const;

  bool init_v3_regularization(HP3DataSession& sess, const Vector& factored_full,
                              bool sess_is_fine, double bg_log10);

  int eval_session_data_masked(HP3DataSession& sess, const Vector& full_m, bool with_grad,
                               const Vector& data_mask, double& phi_out, Vector& raw_grad_out,
                               Vector& res_out, Vector& irls_w_out, std::vector<Prediction>& pred_out);

  bool build_inductive_te_mask(Vector& te_mask, size_t& n_te) const;

  int eval_session_data(HP3DataSession& sess, const Vector& full_m, bool with_grad,
                        double& phi_out, Vector& raw_grad_out, Vector& res_out,
                        Vector& irls_w_out, std::vector<Prediction>& pred_out);

  Vector compute_freq_energy(const Vector& residual, const Vector& irls_w) const;

  void accumulate_coarse_counts(const HP3DataSession& s);
  void accumulate_fine_counts(const HP3DataSession& s);

  double align_coarse_background(HP3DataSession& coarse_session, Vector& full_c,
                                 double& pd_c, double& rms_c, Vector& g_dc,
                                 Vector& res_c, Vector& irls_w_c,
                                 std::vector<Prediction>& pred_c);

  double calibrate_initial_lambda(HP3DataSession& coarse_session, const Vector& full_c,
                                  const Vector& g_dc, const Vector& irls_w_c,
                                  const ModelHessian& H_c_init, double lam_fallback);

  bool run_phase1_coarse_fmg();

  std::pair<bool, double> run_fine_step(HP3DataSession& fine_session, bool need_init_eval, int max_cg);

  void run_fine_finish_loop(HP3DataSession& fine_session, bool initial_need_refresh);

  bool solve_mgopt_coarse_subproblem(const Vector& m_c0, const Vector& r_H);

  bool run_phase2_fine_verify_and_vcycles();

  void run_phase3_min_structure_polish();
};

}  // namespace mgopt_detail
}  // namespace inv2d
