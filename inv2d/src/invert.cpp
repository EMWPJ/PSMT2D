// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/invert.hpp"
#include "inv2d/invert_detail.hpp"
#include "inv2d/invert_session_context.hpp"
#include "inv2d/dp1.hpp"
#include "inv2d/imprint.hpp"
#include "inv2d/lattice.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/modem.hpp"
#include "inv2d/nested_mgopt.hpp"
#include "inv2d/phase.hpp"
#include "inv2d/piecewise.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace invert_detail {


int InvertSessionContext::run(const std::string& control_path, const std::string& lib_path,
                              InvertStatus& status) {
  status = InvertStatus();
  if (!read_control(control_path, control, error)) {
    fail(status, 1, error);
    return 1;
  }
  if (control.nested_mgopt) return invert_nested_mgopt(control, lib_path, status);
  if (control.dp1) return invert_dp1(control, lib_path, status);
  if (control.lattice) return invert_lattice(control, lib_path, status);
  if (control.piecewise) return invert_piecewise(control, lib_path, status);
  if (control.levelset) return invert_levelset(control, lib_path, status);
  if (!read_mesh(control.mesh_path, mesh, error)) {
    fail(status, 1, error);
    return 1;
  }
  reduced = !control.forward_mesh.empty();
  if (reduced && !read_mesh(control.forward_mesh, fine_mesh, error)) {
    fail(status, 1, error);
    return 1;
  }
  const ForwardMesh& survey_mesh = reduced ? fine_mesh : mesh;
  data = read_modem_list(control.data_path, error);
  if (!error.empty()) {
    fail(status, 1, error);
    return 1;
  }
  std::vector<double> station_x;
  station_x.reserve(survey_mesh.station.size());
  for (size_t i = 0; i < survey_mesh.station.size(); ++i) {
    const int id = survey_mesh.station[i];
    if (id < 0 || id >= static_cast<int>(survey_mesh.y.size())) {
      fail(status, 1, "invalid station node index");
      return 1;
    }
    station_x.push_back(survey_mesh.y[static_cast<size_t>(id)]);
  }
  survey = check_survey(data, station_x);
  if (!survey.ok) {
    fail(status, 1, survey.reason);
    return 1;
  }
  if (lib_path.empty()) {
    fail(status, 2, "INV2D_MT2D_LIB environment variable not set");
    return 2;
  }
  n = static_cast<int>(mesh.y.size());
  std::vector<int> used(static_cast<size_t>(n), 0), remap(static_cast<size_t>(n), -1);
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) used[static_cast<size_t>(mesh.tri[3 * t + static_cast<size_t>(k)])] = 1;
  }
  for (int i = 0; i < n; ++i) {
    if (!used[static_cast<size_t>(i)]) continue;
    remap[static_cast<size_t>(i)] = static_cast<int>(full.size());
    full.push_back(i);
  }
  ne = static_cast<int>(full.size());
  if (ne < 3) {
    fail(status, 2, "mesh has no earth vertices");
    return 2;
  }
  earth.y.resize(static_cast<size_t>(ne));
  earth.z.resize(static_cast<size_t>(ne));
  for (int i = 0; i < ne; ++i) {
    earth.y[static_cast<size_t>(i)] = mesh.y[static_cast<size_t>(full[static_cast<size_t>(i)])];
    earth.z[static_cast<size_t>(i)] = mesh.z[static_cast<size_t>(full[static_cast<size_t>(i)])];
  }
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      earth.tri.push_back(remap[static_cast<size_t>(mesh.tri[3 * t + static_cast<size_t>(k)])]);
    }
  }
  log10_coordinates = control.discrepancy_continuation;
  log_min = std::log10(control.rho_min); log_max = std::log10(control.rho_max);
  std::vector<double> y(static_cast<size_t>(ne));
  for (int i = 0; i < ne; ++i) {
    const double rho = mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])];
    if (!((control.postfit_only || log10_coordinates) ?
          (rho >= control.rho_min && rho <= control.rho_max) : (rho > control.rho_min && rho < control.rho_max))) {
      fail(status, 2, "initial resistivity out of bounds");
      return 2;
    }
    y[static_cast<size_t>(i)] = log10_coordinates ? std::log10(rho) :
        y_from_rho(rho, control.rho_min, control.rho_max);
  }
  if (!ensure_dir(control.output_dir) || !ensure_dir(control.output_dir + "/work")) {
    fail(status, 2, "failed to create output directory");
    return 2;
  }
  total_variation = control.model == "tv";
  gradient_support = control.model == "mgs";
  curvature_stabilized_model = control.model == "smooth_h2";
  smooth_model = control.model == "smooth" || curvature_stabilized_model;
  certified_postfit = control.postfit_refine && control.postfit_search == "dual_mode_certified";
  dual_mode_postfit = certified_postfit ||
      (control.postfit_refine && control.postfit_search == "dual_mode");
  // A higher-order quadratic must use its Riesz dual for stationarity;
  // keep this separate from requiring stationarity at the data-target handoff.
  regularizer_dual_cooling = control.solve_before_refine || curvature_stabilized_model;
  soft_l1_model = control.model == "soft_l1";
  ps_support_model = control.model == "ps_support";
  nonlinear_ps_model = soft_l1_model || ps_support_model;
  ps_penalty = ps_support_model ? PSGradientPenalty::Support : PSGradientPenalty::SoftL1;
  prior.assign(static_cast<size_t>(ne), 0.0);
  if (gradient_support || smooth_model || nonlinear_ps_model) {
    const ForwardMesh* src = &mesh;
    ForwardMesh reference;
    if (!control.reference.empty()) {
      if (!read_mesh(control.reference, reference, error)) {
        fail(status, 1, error.empty() ? "failed to read prior mesh" : error);
        return 1;
      }
      if (reference.y.size() != mesh.y.size() || reference.rho.size() != mesh.rho.size()) {
        fail(status, 1, "prior and initial meshes have different vertex counts");
        return 1;
      }
      src = &reference;
    }
    for (int i = 0; i < ne; ++i) {
      const double rho = src->rho[static_cast<size_t>(full[static_cast<size_t>(i)])];
      if (!(rho > 0.0)) {
        fail(status, 1, "prior resistivity must be positive");
        return 1;
      }
      prior[static_cast<size_t>(i)] = std::log10(rho);
    }
  }
  if (gradient_support || control.adaptive) {
    if (gradient_support) dev_s = log_sigma_median(data);
    const double inv_l2 = 1.0 / (survey.length_m * survey.length_m);
    const int ntri = static_cast<int>(earth.tri.size() / 3);
    for (int t = 0; t < ntri; ++t) {
      const int id[3] = {earth.tri[static_cast<size_t>(3 * t)], earth.tri[static_cast<size_t>(3 * t + 1)],
                         earth.tri[static_cast<size_t>(3 * t + 2)]};
      const double y0 = earth.y[static_cast<size_t>(id[0])];
      const double z0 = earth.z[static_cast<size_t>(id[0])];
      const double y1 = earth.y[static_cast<size_t>(id[1])];
      const double z1 = earth.z[static_cast<size_t>(id[1])];
      const double y2 = earth.y[static_cast<size_t>(id[2])];
      const double z2 = earth.z[static_cast<size_t>(id[2])];
      phi_unit += 0.5 * std::abs((y1 - y0) * (z2 - z0) - (y2 - y0) * (z1 - z0)) * inv_l2;
    }
    // Uniform +1 shift sits at the cutoff (deviation 1/6), scaled by mesh area rather than data error.
    if (gradient_support) phi_unit *= 1.0 / 6.0;
    std::fprintf(stderr, "%s phi_1 %.15g dev_s %.6g\n", control.adaptive ? "adaptive" : "mgs", phi_unit, dev_s);
    std::fflush(stderr);
  }
  ps_model = control.adaptive && control.regularization_field != "p1";
  amplitude_test = control.coarse_update == "amplitude_profile";
  minimum_structure = control.minimum_structure_finish;
  direct_discrepancy = control.coarse_update == "direct_discrepancy" || minimum_structure;
  guarded = amplitude_test || control.coarse_update == "guarded";
  full_gncg = control.coarse_update == "simpeg_gncg";
  efficient_gncg = control.coarse_update == "simpeg_gncg_efficient";
  iterative_gncg = full_gncg || efficient_gncg || control.coarse_update == "simpeg_gncg_sampled";
  recycle = control.coarse_update == "recycled_subspace";
  profiled_path = control.coarse_update == "profiled_path";
  current_update = control.coarse_update == "current";
  gn_start_krylov = control.coarse_update == "simpeg_start_krylov";
  krylov_update = control.coarse_update == "krylov" || gn_start_krylov;
  use_regions = guarded || control.coarse_update == "regions" || control.coarse_update == "joint";
  use_bands = guarded || control.coarse_update == "bands" || control.coarse_update == "joint";
  if (control.regularization_domain == "survey" || use_regions) {
    std::vector<std::pair<double,double>> points;
    for(int id:survey_mesh.station) points.emplace_back(survey_mesh.y[id],survey_mesh.z[id]);
    std::sort(points.begin(),points.end());
    for(const auto& p:points) {
      regularization_survey.survey_x.push_back(p.first);
      regularization_survey.survey_z.push_back(p.second);
    }
  }
  if (ps_model) {
    ps_regularizer.reset(new PSRegularization(earth,survey.length_m,control.weight_y,control.weight_z,0,
        control.regularization_domain == "survey" ? &regularization_survey : nullptr,curvature_stabilized_model,
        control.regularization_curvature_scale=="survey" ? PSCurvatureScale::SurveyLength : PSCurvatureScale::MeshDiameter));
    if(control.regularization_domain == "survey")phi_unit=ps_regularizer->unit_shift_energy();
  }
  if (smooth_model) {
    if (ps_model) {
      if(curvature_stabilized_model)ps_regularizer->stabilized_hessian(H);
      else ps_regularizer->smooth_hessian(H);
    }
    else build_smooth_hessian(earth, survey.length_m, control.weight_y, control.weight_z, H);
    std::fprintf(stderr, "model %s\n",control.model.c_str());
    std::fflush(stderr);
  } else if (total_variation || gradient_support || nonlinear_ps_model) {
    std::vector<double> m0(static_cast<size_t>(ne));
    for (int i = 0; i < ne; ++i) {
      m0[static_cast<size_t>(i)] = std::log10(mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])]);
    }
    double phi0 = 0.0;
    std::vector<double> g0;
    if (nonlinear_ps_model) {
      if (ps_model) ps_regularizer->evaluate(m0,prior,ps_penalty,phi0,g0,H);
      else assemble_anchored_soft_l1(earth,m0,prior,survey.length_m,control.weight_y,control.weight_z,phi0,g0,H);
      std::fprintf(stderr, "model %s phi %.6g\n",control.model.c_str(),phi0);
    } else if (gradient_support) {
      assemble_gradient_support(earth, m0, prior, survey.length_m, control.weight_y, control.weight_z, dev_s, phi0, g0, H);
      std::fprintf(stderr, "model mgs phi %.6g\n", phi0);
    } else {
      assemble_total_variation(earth, m0, survey.length_m, control.weight_y, control.weight_z, control.tv_eps, phi0, g0,
                               H);
      std::fprintf(stderr, "model tv eps %.6g\n", control.tv_eps);
    }
    std::fflush(stderr);
  } else {
    build_model_hessian(earth, survey.length_m, control.weight_y, control.weight_z, H);
  }
  stationarity_reference_energy = control.stationarity_reference_energy;
  stationarity_reference_objective = control.stationarity_reference_objective;
  if(regularizer_dual_cooling)handoff_dual.reset(new SmoothDualMetric(H));
  refresh_hmax();
  if (H.n != ne) {
    fail(status, 2, "regularization Hessian size mismatch");
    return 2;
  }
  if (reduced) {
    if (!prepare_log10_pull(mesh, fine_mesh, pull, error)) {
      fail(status, 2, error.empty() ? "prolongation failed" : error);
      return 2;
    }
    if (pull.src_full != full) {
      fail(status, 2, "prolongation nodes and unknowns mismatch");
      return 2;
    }
    std::fprintf(stderr, "reduced unknowns %d forward nodes %zu\n", ne, fine_mesh.y.size());
    std::fflush(stderr);
  }
  request.lib_path = lib_path;
  request.forward_discretization = control.forward_discretization;
  request.work_dir = control.output_dir + "/work";
  freqs = frequencies_of(data);
  {
    std::vector<int> mode_te, mode_tm;
    active_modes(data, freqs, mode_te, mode_tm);
    int n_te = 0, n_tm = 0;
    for (size_t i = 0; i < freqs.size(); ++i) {
      n_te += mode_te[i];
      n_tm += mode_tm[i];
    }
    if (n_te < static_cast<int>(freqs.size()) || n_tm < static_cast<int>(freqs.size())) {
      std::fprintf(stderr, "modes te %d/%zu tm %d/%zu\n", n_te, freqs.size(), n_tm, freqs.size());
      std::fflush(stderr);
    }
  }
  if (control.algorithm == "modem") algorithm = Algorithm::ModemNlcg;
  else if (control.algorithm == "lbfgs") algorithm = Algorithm::ModemLbfgs;

  lambda = certified_postfit && control.postfit_only ? 0. : control.lambda0;
  if (control.data_exact) {
    const double eps = std::numeric_limits<float>::epsilon();
    for (const Datum& d : data) {
      const double scaled = eps * std::max(1.0, std::abs(d.value)) / d.sigma;
      numeric_data_phi += scaled * scaled;
    }
    if (!(numeric_data_phi > 0.0) || !std::isfinite(numeric_data_phi)) {
      fail(status, 1, "cannot define finite interface precision reference from data");
      return 1;
    }
  }
  if (control.adaptive) {
    optimality.open(control.output_dir + "/optimality.txt");
    if (!optimality) {
      fail(status, 2, "failed to write optimality log");
      return 2;
    }
    optimality << "# iter lambda phi decrement relative_change stationary action data_decrement\n";
    optimality << std::scientific << std::setprecision(15);
  }
  hybrid_am0 = control.am0 && control.stop_delta;
  am0_lam =
      hybrid_am0 ? (control.am0_lambda > 0.0 ? control.am0_lambda : control.lambda0) : control.lambda0;
  am0_phase = control.am0 && !hybrid_am0;
  m_ref.assign(static_cast<size_t>(ne), 0.0);
  if (control.am0) {
    if (am0_phase) {
      for (int i = 0; i < ne; ++i) {
        m_ref[static_cast<size_t>(i)] = std::log10(mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])]);
      }
      std::fprintf(stderr, "am0 lambda %.6g\n", lambda);
      std::fflush(stderr);
    } else if (hybrid_am0) {
      std::fprintf(stderr, "am0: reducing lambda to %.6g before switching reference model\n", am0_lam);
      std::fflush(stderr);
    }
  }
  lambda_balanced = !gradient_support;
  m_prev.assign(static_cast<size_t>(ne), 0.0);

  if (const char* es = std::getenv("INV2D_DIAG_PROBES")) {
    char* end = nullptr;
    const long n = std::strtol(es, &end, 10);
    if (end != es && end != nullptr && *end == '\0' && n > 0) diag_probes = static_cast<int>(std::min(n, 8L));
  }
  if (control.adaptive) diag_probes = curvature_probe_count(static_cast<int>(data.size()));
  if (diag_probes > 0) {
    std::fprintf(stderr, "diag probes %d every %d accepted steps\n", diag_probes,
                 control.adaptive ? diag_probes : 10);
    std::fflush(stderr);
  }
  // Logical full-survey evaluations, excluding accepted-cache reuse. These are
  // not native per-frequency factorizations or triangular-solve counts.
  fixed_coarse_metric = control.discrepancy_continuation && control.lambda_auto && smooth_model;
  if (control.profiled_coarse_gauss_newton) {
    std::vector<double> column;
    hessian_times(H, std::vector<double>(ne, 1.), column);
    background.reset(new ProfiledBackground(column));
  }
  if (use_regions) {
    regions.reset(new RegionalCoarseBasis(earth,regularization_survey.survey_x,regularization_survey.survey_z));
    // The uniform mode is already eliminated by ProfiledBackground.
    for (size_t i=1;!guarded && i<regions->background_count();++i) {
      auto v=background->center(regions->direction(i));
      std::vector<double> h;
      hessian_times(H,v,h);
      amplitude_profile.add(v,h);
    }
  }
  // Time only work that actually creates a new factorization or applies a
  // cached adjoint. A joint sample is a backup before separate samples exist.
  if (background && !recycle && !current_update && !full_gncg && !retained_session().supports_selected_jvp(error)) {
    fail(status, 2, error);
    return 2;
  }
  inv_t0 = Clock::now();
  preconditioner = [this](const std::vector<double>& g, std::vector<double>& p) {
    apply_preconditioner(g, p);
  };
  objective = [this](const std::vector<double>& yy, bool new_iteration, bool with_gradient) -> Eval {
    return evaluate_objective(yy, new_iteration, with_gradient);
  };
  Curvature gn_curvature = [this](const std::vector<double>& yy, const std::vector<double>& dir) {
    return compute_gn_curvature(yy, dir);
  };
  OptimizeOptions options;
  if (!configure_coarse_options(options, status)) return 2;
  int code = 0;
  std::vector<double> final_y = y;
  // When bandwidth exceeds one decade, MGS inverts the top decade first then all frequencies.
  // Split at f_max / 10; each stage recalibrates lambda and resets its iteration count.
  // Curvature L-BFGS uses all data at once, cooling from lambda=100 on plateau with secant reweighting.
  const std::vector<Datum> all_data = data;
  const std::vector<double> all_freqs = freqs;
  double f_hi = 0;
  for (size_t i = 0; i < all_freqs.size(); ++i) f_hi = std::max(f_hi, all_freqs[i]);
  const double f_cut = f_hi / 10.0;
  bool have_low = false;
  for (size_t i = 0; i < all_freqs.size(); ++i)
    if (all_freqs[i] < f_cut * (1.0 - 1.0e-8)) have_low = true;
  const int nstage = (gradient_support && have_low) ? 2 : 1;
  try {
    for (int stage = 0; stage < nstage && code == 0 && !control.postfit_only; ++stage) {
      if (stage == 0 && nstage > 1) {
        data.clear();
        for (size_t i = 0; i < all_data.size(); ++i) {
          if (all_data[i].freq_hz + 1.0e-8 * std::max(1.0, f_cut) >= f_cut) data.push_back(all_data[i]);
        }
        freqs = frequencies_of(data);
      } else {
        data = all_data;
        freqs = all_freqs;
      }
      if (data.empty()) throw std::runtime_error("no data in this frequency band");
      lambda_balanced = false;
      have_model = false;
      have_rms_base = false;
      rms_since_lambda.clear();
      small_run = 0;
      have_lambda = false;
      cache.valid = false;
      reason.clear();
      gamma_abs = -1.0;
      if (stage > 0) options.initial_pairs.clear();
      double fmin = data[0].freq_hz;
      for (size_t i = 1; i < data.size(); ++i) fmin = std::min(fmin, data[i].freq_hz);
      std::fprintf(stderr, "band stage %d n %zu f >= %.6g\n", stage, data.size(), fmin);
      std::fflush(stderr);
      // First-crossing accepts data discrepancy only. Test it before paying for
      // an adjoint/probe batch, especially after a mesh handoff. Joint/exact
      // certificates and constrained refinement retain their full gradient path.
      bool initial_target = false;
      const bool project_handoff=control.discrepancy_handoff ||
          (control.discrepancy_continuation && !control.lambda_auto);
      if (project_handoff) apply_y(y);
      const long double tau = control.discrepancy_handoff ? 0.L : std::sqrt(std::numeric_limits<float>::epsilon());
      const long double limit = static_cast<long double>(data.size()) * control.rms_target *
          control.rms_target * (1+tau) * (1+tau);
      if (control.adaptive && !control.data_exact && !control.solve_before_refine &&
          (!control.postfit_refine || dual_mode_postfit) && !project_handoff) {
        apply_y(y);
        std::vector<double> unused;
        double phi = 0;
        std::vector<Prediction> pred;
        const int rc = run_data(y, false, unused, phi, &pred);
        if (rc != 0) throw std::runtime_error(error.empty() ? "initial forward solve failed" : error);
        cache.y = y; cache.phi_d = phi; cache.pred = pred;
        cache.with_gradient = false; cache.valid = true;
        const long double strict=static_cast<long double>(data.size())*control.rms_target*control.rms_target;
        initial_target = phi <= (direct_discrepancy ? strict : limit);
        if (minimum_structure && initial_target) {
          // A feasible checkpoint can still contain reducible structure.
          for (int i=0;i<ne && initial_target;++i)
            initial_target = std::log10(mesh.rho[full[i]]) == prior[i];
        }
      }
      if (initial_target) {
        objective(y, true, false);  // records actual model/data values, no fake gradient
        initial_data_target_only = true;
        reason = kStopAdaptive;
        out = OptimizeResult{};
        out.y = y;
        optimality << "# initial data target met; stationarity not evaluated\n";
        optimality.flush();
      } else {
        const bool restored=project_handoff && restore_discrepancy_at_handoff(y,static_cast<double>(limit));
        if (control.discrepancy_handoff) continuation_session.reset();
        if (!restored) optimize(algorithm, objective, preconditioner, y, options, out, gn_curvature);
      }
      y = finish_with_occam ? occam_final_y : out.y;
      final_y = y;
      status.iterations += out.iterations;
      if (out.failed || out.no_descent) {
        code = 2;
        reason = "line search failed to decrease objective";
      } else if (reason.empty()) {
        reason = kStopIter;
      }
    }
  } catch (const std::exception& ex) {
    code = 2;
    reason = ex.what();
    if (!have_eval) {
      fail(status, 2, reason);
      return 2;
    }
    final_y = accepted_y;
    status.iterations = static_cast<int>(rows.size() > 0 ? rows.size() - 1 : 0);
  }
  ConstrainedResult postfit;
  bool postfit_executed=false;
  int postfit_diagonal_refreshes=0;
  int postfit_covariance_columns=0;
  std::size_t postfit_forward_calls=0,postfit_adjoint_calls=0,postfit_jvp_calls=0;
  double postfit_initial_phi_d=0,postfit_initial_phi_m=0;
  std::array<double,2> postfit_modal_rms{};
  bool have_postfit_modal_rms=false,postfit_modes_feasible=false;
  Hp3Verdict final_checkpoint_certificate=Hp3Verdict::unresolved;
  Hp3Verdict last_trial_certificate=Hp3Verdict::unresolved;
  int certificate_attempt=0;
  bool phase_one_executed=false;
  Hp3PhaseOneResult phase_one;
  const long double postfit_tau=std::sqrt(std::numeric_limits<float>::epsilon());
  const long double postfit_limit=static_cast<long double>(data.size())*control.rms_target*control.rms_target*
      (1+postfit_tau)*(1+postfit_tau);
  if (control.postfit_refine && code == 0) {
    invert_detail::PostfitContext pf_ctx{
        control, status, mesh, earth, full, ne, data, freqs, all_data, all_freqs,
        survey, request, H, prior, ps_regularizer, smooth_model, certified_postfit,
        dual_mode_postfit, log10_coordinates, diag_probes, lambda, phi_unit,
        postfit_limit, code, reason, error, adaptive_final_stationary,
        optimality_evaluated, final_y, accepted_y, have_eval, accepted_pred, rows, data_evaluation_calls,
        data_with_gradient_calls, probe_adjoint_columns, postfit, postfit_executed,
        postfit_diagonal_refreshes, postfit_covariance_columns, postfit_forward_calls,
        postfit_adjoint_calls, postfit_jvp_calls, postfit_initial_phi_d,
        postfit_initial_phi_m, postfit_modal_rms, have_postfit_modal_rms,
        postfit_modes_feasible, final_checkpoint_certificate, last_trial_certificate,
        certificate_attempt, phase_one_executed, phase_one,
        [&](const std::vector<double>& yy) { apply_y(yy); },
        [&](const std::vector<double>& yy, bool wg, std::vector<double>& dg, double& pd,
            std::vector<Prediction>* pr, int np, std::vector<double>* nd, bool kf,
            std::vector<std::vector<double>>* npr, std::vector<double>* rlg,
            std::vector<std::vector<double>>* rnp) {
          return run_data(yy, wg, dg, pd, pr, np, nd, kf, npr, rlg, rnp);
        }};
    if (invert_detail::run_postfit_refinement(pf_ctx) != 0) return 2;
  }
  if (!postfit_executed) apply_y(final_y);
  if (reduced) {
    std::vector<char> clipped;
    if (!apply_log10_pull(pull, mesh, fine_mesh, control.rho_min, control.rho_max, clipped, error) ||
        !write_mesh(control.output_dir + "/forward_model.mesh", fine_mesh, error)) {
      fail(status, 2, error.empty() ? "failed to write fine-mesh model" : error);
      return 2;
    }
  }
  if (rows.empty() || accepted_pred.empty()) {
    fail(status, 2, reason.empty() ? "no forward evaluation completed" : reason);
    return 2;
  }
  const double last_rms = rows.back().rms;
  const long double discrepancy_tolerance=(minimum_structure || control.discrepancy_handoff) ? 0.L : std::sqrt(std::numeric_limits<float>::epsilon());
  const long double accepted_phi=static_cast<long double>(data.size())*control.rms_target*control.rms_target*
                                 (1+discrepancy_tolerance)*(1+discrepancy_tolerance);
  const bool accepted_discrepancy_target=control.adaptive && !control.data_exact &&
      (dual_mode_postfit ? have_postfit_modal_rms && postfit_modes_feasible : rows.back().phi_d<=accepted_phi);
  if (code == 0 && !control.data_exact && !(control.adaptive ? accepted_discrepancy_target : last_rms < control.rms_target)) {
    reason += "\n";
    reason += kMiss;
    if (minimum_structure || control.discrepancy_handoff) code = 2;
  }
  std::vector<double> pred_v(data.size(), 0.0);
  for (size_t i = 0; i < data.size(); ++i) {
    const Prediction* p = match_prediction(accepted_pred, data[i].x_m, data[i].freq_hz);
    if (p == nullptr || !internal_value(*p, data[i].q, pred_v[i])) {
      fail(status, 2, "predicted data does not match observations");
      return 2;
    }
  }
  if ((control.algorithm == "lbfgs" &&
       !write_curvature(control.output_dir + "/curvature.txt", earth, out.pairs, error, log10_coordinates)) ||
      !write_mesh(control.output_dir + "/model.mesh", mesh, error) ||
      !write_predicted_list(control.data_path, accepted_pred, control.output_dir + "/predicted.dat", error) ||
      !write_rms_file(control.output_dir + "/rms.txt", data, pred_v, error) ||
      !write_iteration_file(control.output_dir + "/iteration.txt", control.algorithm, rows, reason, error)) {
    fail(status, 2, error.empty() ? "failed to write output" : error);
    return 2;
  }
  status.code = code;
  status.rms = rms(data, pred_v);
  status.stop = reason;
  status.message = reason;
  if (control.adaptive) {
    AdaptiveStateReport report;
    report.code = code;
    report.accepted_discrepancy_target = accepted_discrepancy_target;
    report.discrepancy_tolerance = discrepancy_tolerance;
    report.postfit_limit = postfit_limit;
    report.postfit = &postfit;
    report.postfit_diagonal_refreshes = postfit_diagonal_refreshes;
    report.postfit_covariance_columns = postfit_covariance_columns;
    report.postfit_forward_calls = postfit_forward_calls;
    report.postfit_adjoint_calls = postfit_adjoint_calls;
    report.postfit_jvp_calls = postfit_jvp_calls;
    report.postfit_initial_phi_d = postfit_initial_phi_d;
    report.postfit_initial_phi_m = postfit_initial_phi_m;
    report.postfit_modal_rms = postfit_modal_rms;
    report.have_postfit_modal_rms = have_postfit_modal_rms;
    report.postfit_modes_feasible = postfit_modes_feasible;
    report.final_checkpoint_certificate = final_checkpoint_certificate;
    report.last_trial_certificate = last_trial_certificate;
    report.certificate_attempt = certificate_attempt;
    report.phase_one_executed = phase_one_executed;
    report.phase_one = &phase_one;
    report.options = &options;
    if (!write_adaptive_state_json(report, status)) return 2;
  }
  return code;
}

}  // namespace invert_detail

int invert_control(const std::string& control_path, const std::string& lib_path,
                   InvertStatus& status) {
  invert_detail::InvertSessionContext ctx;
  return ctx.run(control_path, lib_path, status);
}

}  // namespace inv2d
