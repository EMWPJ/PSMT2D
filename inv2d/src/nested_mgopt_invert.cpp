// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.


#include "inv2d/nested_mgopt.hpp"
#include "inv2d/nested_mgopt_driver.hpp"

#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/ps_regularization.hpp"
#include "inv2d/survey.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace {

using mgopt_detail::EarthMeshData;
using mgopt_detail::MgoptDriver;
using mgopt_detail::MgoptStateSummary;
using mgopt_detail::Vector;
using mgopt_detail::build_coarse_station_p4_orders;
using mgopt_detail::diag_p95_of;
using mgopt_detail::dot;
using mgopt_detail::ensure_dir;
using mgopt_detail::env_flag_enabled;
using mgopt_detail::extract_earth;
using mgopt_detail::internal_value;
using mgopt_detail::prolong_linear_ps;
using mgopt_detail::restrict_linear_ps_transpose;
using mgopt_detail::write_iteration_file;
using mgopt_detail::write_rms_file;
using mgopt_detail::write_state_json;

void fail_status(InvertStatus& status, int code, const std::string& message) {
  status.code = code;
  status.message = message;
  status.stop.clear();
}

}  // namespace

int invert_amr_mgopt(const Control& control, const std::string& lib_path, InvertStatus& status);

int invert_nested_mgopt(const Control& control, const std::string& lib_path, InvertStatus& status) {
  const char* amr_env = std::getenv("PSMT2D_AMR_V4");
  const bool disable_amr = (amr_env && amr_env[0] == '0' && amr_env[1] == '\0');
  const bool explicit_auto = (control.mesh_path == "auto" || control.mesh_path == "AUTO" ||
                              control.coarse_mesh == "auto" || control.coarse_mesh == "AUTO");
  if (!disable_amr || explicit_auto) {
    return invert_amr_mgopt(control, lib_path, status);
  }
  status = InvertStatus();
  if (lib_path.empty()) {
    fail_status(status, 2, "Missing forward library path (INV2D_MT2D_LIB)");
    return 2;
  }

  std::string error;
  ForwardMesh fine_mesh, coarse_mesh;
  if (!read_mesh(control.mesh_path, fine_mesh, error) ||
      !read_mesh(control.coarse_mesh, coarse_mesh, error)) {
    fail_status(status, 1, error.empty() ? "Failed to read input mesh" : error);
    return 1;
  }
  const std::vector<Datum> data = read_modem_list(control.data_path, error);
  if (!error.empty()) {
    fail_status(status, 1, error);
    return 1;
  }

  std::vector<std::pair<double, double>> stations;
  for (int id : fine_mesh.station) {
    if (id < 0 || id >= static_cast<int>(fine_mesh.y.size())) {
      fail_status(status, 1, "Invalid station node index in fine mesh");
      return 1;
    }
    stations.emplace_back(fine_mesh.y[static_cast<size_t>(id)], fine_mesh.z[static_cast<size_t>(id)]);
  }
  std::sort(stations.begin(), stations.end());
  Vector station_x;
  station_x.reserve(stations.size());
  for (const auto& p : stations) station_x.push_back(p.first);
  const SurveyStatus survey = check_survey(data, station_x);
  if (!survey.ok) {
    fail_status(status, 1, survey.reason);
    return 1;
  }

  if (!ensure_dir(control.output_dir) ||
      !ensure_dir(control.output_dir + "/work_fine") ||
      !ensure_dir(control.output_dir + "/work_coarse")) {
    fail_status(status, 2, "Failed to create output directories");
    return 2;
  }

  EarthMeshData fine_e, coarse_e;
  try {
    fine_e = extract_earth(fine_mesh);
    coarse_e = extract_earth(coarse_mesh);
  } catch (const std::exception& ex) {
    fail_status(status, 2, ex.what());
    return 2;
  }
  const size_t ne_f = fine_e.full_idx.size();
  const size_t ne_c = coarse_e.full_idx.size();
  if (ne_f < 3 || ne_c < 3) {
    fail_status(status, 2, "Mesh contains fewer than 3 earth vertices");
    return 2;
  }

  Log10Pull pull_c2f, pull_f2c;
  if (!prepare_log10_pull(coarse_mesh, fine_mesh, pull_c2f, error) ||
      !prepare_log10_pull(fine_mesh, coarse_mesh, pull_f2c, error)) {
    fail_status(status, 2, error.empty() ? "Failed to initialize Powell-Sabin grid transfer" : error);
    return 2;
  }

  // Startup adjoint self-test: verify <P u, v> == <u, P^T v> to machine precision.
  double transpose_rel = 0.0;
  {
    Vector u(ne_c), v(ne_f);
    for (size_t i = 0; i < ne_c; ++i) u[i] = std::sin(0.37 * static_cast<double>(i + 1));
    for (size_t i = 0; i < ne_f; ++i) v[i] = std::cos(0.19 * static_cast<double>(i + 1));
    const double lhs = dot(prolong_linear_ps(pull_c2f, fine_e.remap, ne_f, u), v);
    const double rhs = dot(u, restrict_linear_ps_transpose(pull_c2f, fine_e.full_idx, fine_mesh.y.size(), v));
    transpose_rel = std::abs(lhs - rhs) / std::max(1.0, std::abs(lhs));
    if (transpose_rel > 1e-11) {
      fail_status(status, 2, "MG/Opt prolongation adjointness check failed");
      return 2;
    }
  }

  const Vector fine_init = fine_e.prior;
  const Vector coarse_init = coarse_e.prior;
  if (!control.reference.empty()) {
    ForwardMesh ref_mesh;
    if (!read_mesh(control.reference, ref_mesh, error)) {
      fail_status(status, 2, error.empty() ? "Failed to load reference mesh" : error);
      return 2;
    }
    if (ref_mesh.y.size() != fine_mesh.y.size() || ref_mesh.rho.size() != fine_mesh.rho.size()) {
      fail_status(status, 2, "Reference mesh vertex count does not match fine mesh");
      return 2;
    }
    const double lo_log = std::log10(control.rho_min), hi_log = std::log10(control.rho_max);
    for (size_t i = 0; i < ne_f; ++i) {
      const double rv = ref_mesh.rho[static_cast<size_t>(fine_e.full_idx[i])];
      if (!(rv > 0.0) || !std::isfinite(rv)) {
        fail_status(status, 2, "Reference mesh contains non-positive or non-finite resistivity");
        return 2;
      }
      fine_e.prior[i] = std::max(lo_log, std::min(hi_log, std::log10(rv)));
    }
    coarse_e.prior = prolong_linear_ps(pull_f2c, coarse_e.remap, ne_c, fine_e.prior);
    for (double& v : coarse_e.prior) v = std::max(lo_log, std::min(hi_log, v));
  }

  // Default to the survey-local decaying mass domain (purely station geometry) with
  // mesh-independent SurveyLength H2 curvature stabilization, while respecting an
  // explicit `regularization_domain global` override in run.ctl.
  PSSurveyDomain ps_survey_domain;
  ps_survey_domain.survey_x.reserve(stations.size());
  ps_survey_domain.survey_z.reserve(stations.size());
  for (const auto& p : stations) {
    ps_survey_domain.survey_x.push_back(p.first);
    ps_survey_domain.survey_z.push_back(p.second);
  }
  const bool use_survey_domain =
      !(control.regularization_domain_explicit && control.regularization_domain == "global");
  const PSSurveyDomain* ps_domain_ptr = use_survey_domain ? &ps_survey_domain : nullptr;
  PSRegularization ps_f(fine_e.earth, survey.length_m, control.weight_y, control.weight_z, 0,
                        ps_domain_ptr, true, PSCurvatureScale::SurveyLength);
  PSRegularization ps_c(coarse_e.earth, survey.length_m, control.weight_y, control.weight_z, 0,
                        ps_domain_ptr, true, PSCurvatureScale::SurveyLength);
  ModelHessian H_f, H_c;
  ps_f.smooth_hessian(H_f);
  ps_c.smooth_hessian(H_c);
  fine_e.hmax = diag_p95_of(H_f);
  coarse_e.hmax = diag_p95_of(H_c);

  const std::vector<double> freqs = frequencies_of(data);
  std::vector<size_t> freq_index;
  freq_index.reserve(data.size());
  for (const auto& d : data) {
    const auto it = std::lower_bound(freqs.begin(), freqs.end(), d.freq_hz);
    freq_index.push_back(static_cast<size_t>(it - freqs.begin()));
  }

  ForwardRequest req_f, req_c;
  req_f.lib_path = lib_path;
  req_f.forward_discretization = "hp3";
  req_f.side_sigma = control.side_sigma;
  req_f.work_dir = control.output_dir + "/work_fine";
  req_c.lib_path = lib_path;
  req_c.forward_discretization = "hp3";
  req_c.side_sigma = control.side_sigma;
  req_c.work_dir = control.output_dir + "/work_coarse";
  req_c.element_orders = build_coarse_station_p4_orders(coarse_mesh);

  const PSGradientPenalty penalty =
      control.model == "soft_l1" ? PSGradientPenalty::SoftL1Majorizer
      : (control.model == "ps_support" ? PSGradientPenalty::Support : PSGradientPenalty::Squared);
  const double rms_target = control.rms_target > 0.0 ? control.rms_target : 1.0;

  auto env_double = [](const char* name, double fallback) -> double {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    char* end = nullptr;
    const double parsed = std::strtod(v, &end);
    return (end && end != v && std::isfinite(parsed)) ? parsed : fallback;
  };
  auto env_bool_override = [](const char* name, bool fallback) -> bool {
    const char* v = std::getenv(name);
    if (!v || !*v) return fallback;
    if (v[0] == '0' && v[1] == '\0') return false;
    if (v[0] == '1' && v[1] == '\0') return true;
    return fallback;
  };

  const double bounded_h2_tau = env_double("PSMT2D_H2_TAU", 20.0);
  const double h2_scale = env_double("PSMT2D_H2_SCALE", 3.0e-5);
  const double sens_beta = env_double("PSMT2D_SENS_BETA", 0.70);
  const double sens_wmin = env_double("PSMT2D_SENS_WMIN", 0.08);
  const double sens_wmax = env_double("PSMT2D_SENS_WMAX", 12.0);
  const double mass_alpha = env_double("PSMT2D_MASS_ALPHA", use_survey_domain ? 8.0 : 1.0);
  const bool tail_anchored_mass = env_bool_override("PSMT2D_TAIL_MASS", true);
  const double shallow_y_boost = env_double("PSMT2D_SHALLOW_Y_BOOST", 3.0);
  const double shallow_z_scale = env_double("PSMT2D_SHALLOW_Z_SCALE", 1.2);

  MgoptDriver driver{
      control, fine_mesh, coarse_mesh, data, freqs, freq_index,
      fine_e, coarse_e, pull_c2f, pull_f2c, ps_f, ps_c, H_f, H_c, req_f, req_c,
      penalty,
      (penalty != PSGradientPenalty::Squared) || (bounded_h2_tau > 0.0 && h2_scale > 0.0),
      std::log10(control.rho_min),
      std::log10(control.rho_max),
      rms_target,
      static_cast<double>(data.size()) * rms_target * rms_target,
      control.lambda_min_explicit ? control.lambda_min : 1.0e-5,
      control.huber_delta,
      control.max_iter_explicit ? control.max_iter : 35,
      transpose_rel,
      /*m_c=*/coarse_init,
      /*m_f=*/fine_init,
      /*phi_d_f=*/0.0,
      /*phi_m_f=*/0.0,
      /*rms_f=*/0.0,
      /*lambda=*/control.lambda0,
      /*lambda_init=*/control.lambda0,
      /*g_d_f=*/Vector(ne_f, 0.0),
      /*irls_w_f=*/{},
      /*freq_energy_f=*/Vector(freqs.size(), 1.0),
      /*accepted_pred=*/{},
      /*log_rows=*/{},
      /*use_selected_jvp=*/true,
      /*use_coarse_mg=*/true,
      /*hit_noise_floor=*/false,
      /*hit_lambda_min=*/false,
      /*skip_coarse_fmg=*/env_flag_enabled("PSMT2D_SKIP_COARSE"),
      /*skip_vcycle=*/env_flag_enabled("PSMT2D_SKIP_VCYCLE"),
      /*force_full_freq=*/env_flag_enabled("PSMT2D_FULL_FREQ"),
      /*skin_coarse_factor=*/1.0,
      /*use_band1_lf=*/true,
      /*h2_scale=*/h2_scale,
      /*sens_beta=*/sens_beta,
      /*sens_wmin=*/sens_wmin,
      /*sens_wmax=*/sens_wmax,
      /*mass_alpha=*/mass_alpha,
      /*bounded_h2_tau=*/bounded_h2_tau,
      /*tail_anchored_mass=*/tail_anchored_mass,
      /*shallow_y_boost=*/shallow_y_boost,
      /*shallow_z_scale=*/shallow_z_scale,
      /*w_tri_f_cached=*/{},
      /*w_tri_c_cached=*/{},
      /*sens_initialized=*/false,
      /*global_step=*/0,
      0, 0, 0, 0, 0, 0,
      std::chrono::steady_clock::now(),
      /*error=*/{}
  };

  try {
    if (!driver.run_phase1_coarse_fmg()) {
      fail_status(status, 2, driver.error.empty() ? "Coarse FMG forward evaluation failed" : driver.error);
      return 2;
    }
    if (!driver.run_phase2_fine_verify_and_vcycles()) {
      fail_status(status, 2, driver.error.empty() ? "Fine-grid verification failed" : driver.error);
      return 2;
    }
    driver.run_phase3_min_structure_polish();

    for (size_t i = 0; i < ne_f; ++i) {
      fine_mesh.rho[static_cast<size_t>(fine_e.full_idx[i])] = std::pow(10.0, driver.m_f[i]);
    }

    Vector pred_v(data.size(), 0.0);
    for (size_t i = 0; i < data.size(); ++i) {
      const Prediction* p = match_prediction(driver.accepted_pred, data[i].x_m, data[i].freq_hz);
      if (!p || !internal_value(*p, data[i].q, pred_v[i])) {
        fail_status(status, 2, "Predicted responses do not match observation table");
        return 2;
      }
    }

    const bool converged = (driver.rms_f <= driver.rms_target) || driver.hit_noise_floor;
    const std::string stop_reason =
        (driver.rms_f <= driver.rms_target) ? "target_rms_reached"
        : (driver.hit_noise_floor ? "noise_floor_plateau"
                                  : (driver.hit_lambda_min ? "lambda_min_reached" : "max_iterations_reached"));

    if (!write_mesh(control.output_dir + "/model.mesh", fine_mesh, error) ||
        !write_predicted_list(control.data_path, driver.accepted_pred, control.output_dir + "/predicted.dat", error) ||
        !write_rms_file(control.output_dir + "/rms.txt", data, pred_v, error) ||
        !write_iteration_file(control.output_dir + "/iteration.txt", driver.log_rows, stop_reason, error)) {
      fail_status(status, 2, error.empty() ? "Failed to write inversion outputs" : error);
      return 2;
    }

    MgoptStateSummary summary;
    summary.converged = converged;
    summary.final_rms = driver.rms_f;
    summary.final_phi_d = driver.phi_d_f;
    summary.final_phi_m = driver.phi_m_f;
    summary.lambda_final = driver.lambda;
    summary.transpose_rel = transpose_rel;
    summary.fine_fwd = driver.fine_fwd;
    summary.fine_adj = driver.fine_adj;
    summary.fine_jvp = driver.fine_jvp;
    summary.coarse_fwd = driver.coarse_fwd;
    summary.coarse_adj = driver.coarse_adj;
    summary.coarse_jvp = driver.coarse_jvp;
    summary.handed_off_to_fine = !driver.use_coarse_mg;
    summary.wall_s = driver.elapsed();
    write_state_json(control.output_dir + "/mgopt_state.json", summary);

    status.code = 0;
    status.rms = rms(data, pred_v);
    status.iterations = static_cast<int>(driver.log_rows.size() > 0 ? driver.log_rows.size() - 1 : 0);
    status.stop = stop_reason;
    status.message = stop_reason;
    return 0;
  } catch (const std::exception& ex) {
    fail_status(status, 2, ex.what());
    return 2;
  }
}

}  // namespace inv2d
