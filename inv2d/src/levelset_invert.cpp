// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/piecewise.hpp"
#include "inv2d/piecewise_invert_internal.hpp"
#include "inv2d/bounds.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/modem.hpp"
#include "inv2d/optimize.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

namespace inv2d {

int invert_levelset(const Control& control, const std::string& lib_path, InvertStatus& status) {
  using namespace piecewise_detail;
  std::string error;
  if (lib_path.empty()) {
    fail(status, 2, "INV2D_MT2D_LIB environment variable not set");
    return 2;
  }
  ForwardMesh mesh;
  std::vector<Datum> data;
  SurveyStatus survey;
  if (!load_survey(control, mesh, data, survey, status)) return status.code;
  const int nnode = static_cast<int>(mesh.y.size());
  const int nlevel = control.levelset_n;
  const int nphase = 1 << nlevel;
  std::vector<double> phase(static_cast<size_t>(nphase), std::log10(100.0));
  std::vector<double> phi(static_cast<size_t>(nlevel) * static_cast<size_t>(nnode), 0.0);
  if (nphase >= 2) phase[1] = std::log10(10.0);
  if (nphase >= 4) {
    phase[2] = std::log10(300.0);
    phase[3] = std::log10(3.0);
  }
  for (int i = 0; i < nnode; ++i) {
    phi[static_cast<size_t>(i)] = (mesh.z[static_cast<size_t>(i)] - 1000.0) / 1000.0;
    if (nlevel == 2) phi[static_cast<size_t>(nnode + i)] = mesh.y[static_cast<size_t>(i)] / 1000.0;
  }
  if (!control.levelset_init.empty()) {
    int got = 0;
    if (!read_level_table(control.levelset_init, got, phase, nnode, phi, error) || got != nlevel) {
      fail(status, 1, error.empty() ? "initial level set does not match mesh" : error);
      return 1;
    }
  }
  // A vertex exactly on the zero contour flips sign under any tiny negative step,
  // causing discontinuous station conductivity and line-search failure.
  // Nudge vertices with |phi| < 1e-4 off zero (~0.1 m at |grad phi| ~ 1e-3, negligible interface shift).
  for (size_t i = 0; i < phi.size(); ++i) {
    if (std::abs(phi[static_cast<size_t>(i)]) < 1.0e-4)
      phi[static_cast<size_t>(i)] = std::copysign(1.0e-4, phi[static_cast<size_t>(i)] == 0.0 ? 1.0 : phi[static_cast<size_t>(i)]);
  }
  const int nunk = nphase + nlevel * nnode;
  std::vector<double> y(static_cast<size_t>(nunk));
  for (int i = 0; i < nphase; ++i) {
    const double rho = std::pow(10.0, phase[static_cast<size_t>(i)]);
    if (!(rho > control.rho_min && rho < control.rho_max)) {
      fail(status, 2, "initial resistivity out of bounds");
      return 2;
    }
    y[static_cast<size_t>(i)] = y_from_rho(rho, control.rho_min, control.rho_max);
  }
  for (int i = 0; i < nlevel * nnode; ++i) y[static_cast<size_t>(nphase + i)] = phi[static_cast<size_t>(i)];
  std::fprintf(stderr, "levelset n %d  phase %d  node %d  L %.6g\n", nlevel, nphase, nnode, survey.length_m);
  std::fflush(stderr);
  ForwardRequest request;
  request.lib_path = lib_path;
  request.work_dir = control.output_dir + "/work";
  request.geometric_sigma = true;
  request.side_sigma = 0.01;
  request.background_rho = 100;
  request.nlevel = nlevel;
  request.nphase = nphase;
  const std::vector<double> freqs = frequencies_of(data);
  std::vector<double> model_diag(static_cast<size_t>(nlevel * nnode), 0.0);
  std::vector<double> chain(static_cast<size_t>(nunk), 1.0);
  double lambda = control.lambda0;
  double gamma_abs = -1.0;
  bool have_lambda = false, have_model = false, have_rms_base = false, have_eval = false;
  double rms_prev = 0, phi_prev = 0, rms_at_lambda = 0;
  int small_run = 0;
  std::vector<double> m_prev(static_cast<size_t>(nunk), 0.0);
  std::vector<double> rms_since_lambda;
  std::vector<LogRow> rows;
  std::string reason;
  std::vector<Prediction> accepted_pred;
  std::vector<double> accepted_y = y;
  const auto t0 = std::chrono::steady_clock::now();
  struct Cache {
    std::vector<double> y, dlog, dphi, hm;
    std::vector<Prediction> pred;
    double phi_d = 0, phi_m = 0;
    bool with_gradient = false, valid = false;
  } cache;
  auto objective = [&](const std::vector<double>& yy, bool new_iteration, bool with_gradient) {
    const bool reuse = cache.valid && same_y(cache.y, yy) && (cache.with_gradient || !with_gradient);
    std::vector<double> dlog, dlev, hm, known(static_cast<size_t>(nunk));
    std::vector<Prediction> pred;
    double phi_d = 0, phi_m = 0;
    if (!reuse) {
      for (int i = 0; i < nphase; ++i) {
        const double rho = rho_from_y(yy[static_cast<size_t>(i)], control.rho_min, control.rho_max);
        if (!(rho > 0.0) || !std::isfinite(rho)) throw std::runtime_error("resistivity must be positive");
        phase[static_cast<size_t>(i)] = std::log10(rho);
        known[static_cast<size_t>(i)] = phase[static_cast<size_t>(i)];
      }
      for (int i = 0; i < nlevel * nnode; ++i) {
        phi[static_cast<size_t>(i)] = yy[static_cast<size_t>(nphase + i)];
        known[static_cast<size_t>(nphase + i)] = phi[static_cast<size_t>(i)];
        if (!std::isfinite(phi[static_cast<size_t>(i)])) throw std::runtime_error("level-set value is non-finite");
      }
      request.level_phi = phi.data();
      request.phase_log10 = phase.data();
      const int rc =
          piecewise_data_gradient(mesh, data, freqs, request, dlog, &dlev, phi_d, error, &pred, with_gradient);
      if (rc != 0) throw std::runtime_error(error.empty() ? "forward solve failed" : error);
      level_dirichlet(mesh, phi.data(), nnode, nlevel, phi_m, hm, &model_diag);
      cache.y = yy;
      cache.dlog = dlog;
      cache.dphi = dlev;
      cache.hm = hm;
      cache.pred = pred;
      cache.phi_d = phi_d;
      cache.phi_m = phi_m;
      cache.with_gradient = with_gradient;
      cache.valid = true;
    } else {
      dlog = cache.dlog;
      dlev = cache.dphi;
      hm = cache.hm;
      pred = cache.pred;
      phi_d = cache.phi_d;
      phi_m = cache.phi_m;
      for (int i = 0; i < nphase; ++i)
        known[static_cast<size_t>(i)] = std::log10(rho_from_y(yy[static_cast<size_t>(i)], control.rho_min, control.rho_max));
      for (int i = 0; i < nlevel * nnode; ++i) known[static_cast<size_t>(nphase + i)] = yy[static_cast<size_t>(nphase + i)];
    }
    if (!std::isfinite(phi_d) || !std::isfinite(phi_m)) throw std::runtime_error("objective function is non-finite");
    Eval ev;
    if (new_iteration) {
      double max_dlog = 0;
      if (have_model) {
        for (int i = 0; i < nunk; ++i)
          max_dlog = std::max(max_dlog, std::abs(known[static_cast<size_t>(i)] - m_prev[static_cast<size_t>(i)]));
      }
      const double rms_now = std::sqrt(phi_d / static_cast<double>(data.size()));
      const double phi_seen = phi_d + lambda * phi_m;
      if (rms_now < control.rms_target) {
        ev.stop = true;
        reason = std::abs(control.rms_target - 1.0) <= 1e-12 ? std::string(kStopRms) : std::string("target RMS reached");
      } else if (control.stop_delta) {
        if (!have_rms_base) {
          rms_at_lambda = rms_now;
          have_rms_base = true;
        }
        rms_since_lambda.push_back(rms_now);
        const double lambda_min = control.lambda_min > 0.0 ? control.lambda_min : 1.0e-4;
        const DeltaRmsDecision delta = delta_rms_action(lambda, rms_at_lambda, rms_since_lambda.data(),
                                                        static_cast<int>(rms_since_lambda.size()), lambda_min,
                                                        control.delta_cool_rel);
        if (delta.restart) {
          lambda = delta.lambda;
          ev.restart = true;
          rms_at_lambda = rms_now;
          rms_since_lambda.clear();
          small_run = 0;
        } else if (delta.stop) {
          ev.stop = true;
          reason = kStopDelta;
        }
      } else {
        LambdaDecision decision = apply_search_cool(control, lambda, have_lambda, rms_now, rms_prev, phi_seen, phi_prev);
        if (decision.restart) small_run = 0;
        lambda = decision.lambda;
        ev.restart = decision.restart;
        const StepWatch watch = watch_model_change(small_run, have_model, max_dlog);
        small_run = watch.run;
        LambdaDecision frozen = apply_frozen_cool(control, lambda, watch.stop, rms_now);
        if (frozen.restart) {
          lambda = frozen.lambda;
          ev.restart = true;
          small_run = 0;
        }
        if (watch.stop && !frozen.restart) {
          ev.stop = true;
          reason = kStopModel;
        }
      }
      have_lambda = true;
      rms_prev = rms_now;
      phi_prev = phi_d + lambda * phi_m;
      LogRow row;
      row.iter = static_cast<int>(rows.size());
      row.rms = rms_now;
      row.lambda = lambda;
      row.phi_d = phi_d;
      row.phi_m = phi_m;
      row.dlog = max_dlog;
      rows.push_back(row);
      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "iter %d rms %.6g phi_m %.6g lambda %.6g dlog %.3g t %.1f\n", row.iter, rms_now, phi_m,
                   lambda, max_dlog, elapsed);
      std::fflush(stderr);
      m_prev = known;
      have_model = true;
      accepted_pred = pred;
      accepted_y = yy;
      have_eval = true;
    }
    ev.phi = phi_d + lambda * phi_m;
    ev.lambda = lambda;
    ev.have_lambda = true;
    if (!with_gradient) return ev;
    ev.grad.assign(static_cast<size_t>(nunk), 0.0);
    ev.grad_data.assign(static_cast<size_t>(nunk), 0.0);
    ev.grad_model.assign(static_cast<size_t>(nunk), 0.0);
    double gd2 = 0;
    for (int i = 0; i < nphase; ++i) {
      const double rho = std::pow(10.0, known[static_cast<size_t>(i)]);
      const double dm = dm_dy(yy[static_cast<size_t>(i)], rho, control.rho_min, control.rho_max);
      chain[static_cast<size_t>(i)] = dm;
      const double gd = dlog[static_cast<size_t>(i)] * dm;
      ev.grad_data[static_cast<size_t>(i)] = gd;
      ev.grad[static_cast<size_t>(i)] = gd;
      gd2 += gd * gd;
    }
    for (int i = 0; i < nlevel * nnode; ++i) {
      const double gd = dlev[static_cast<size_t>(i)];
      const double gm = hm[static_cast<size_t>(i)];
      ev.grad_data[static_cast<size_t>(nphase + i)] = gd;
      ev.grad_model[static_cast<size_t>(nphase + i)] = gm;
      ev.grad[static_cast<size_t>(nphase + i)] = gd + lambda * gm;
      gd2 += gd * gd;
      if (!std::isfinite(ev.grad[static_cast<size_t>(nphase + i)])) throw std::runtime_error("gradient is non-finite");
    }
    if (new_iteration && gamma_abs < 0.0 && phi_d > 0.0) {
      gamma_abs = std::max(1e-8, gd2 / (2.0 * phi_d));
      std::fprintf(stderr, "lbfgs gamma %.6g\n", gamma_abs);
      std::fflush(stderr);
    }
    return ev;
  };
  auto precondition = [&](const std::vector<double>& grad, std::vector<double>& out) {
    out.resize(grad.size());
    const double gam = gamma_abs > 0.0 ? gamma_abs : 1.0;
    for (size_t i = 0; i < grad.size(); ++i) {
      const double slope = i < chain.size() ? chain[i] : 1.0;
      const double hii = i >= static_cast<size_t>(nphase) && i - static_cast<size_t>(nphase) < model_diag.size()
                             ? model_diag[i - static_cast<size_t>(nphase)]
                             : 0.0;
      double denom = lambda * hii * slope * slope + gam;
      if (!(denom > 0.0) || !std::isfinite(denom)) denom = gam;
      out[i] = grad[i] / denom;
    }
  };
  OptimizeOptions options;
  options.max_iter = control.max_iter;
  OptimizeResult out;
  int code = 0;
  std::vector<double> final_y = y;
  try {
    optimize(Algorithm::ModemLbfgs, objective, precondition, y, options, out);
    final_y = out.y;
    status.iterations = out.iterations;
    if (out.failed || out.no_descent) {
      code = 2;
      reason = "line search failed to decrease objective";
    } else if (reason.empty()) {
      reason = kStopIter;
    }
  } catch (const std::exception& ex) {
    code = 2;
    reason = ex.what();
    if (!have_eval) {
      fail(status, 2, reason);
      return 2;
    }
    final_y = accepted_y;
    status.iterations = static_cast<int>(rows.empty() ? 0 : rows.size() - 1);
  }
  for (int i = 0; i < nphase; ++i)
    phase[static_cast<size_t>(i)] = std::log10(rho_from_y(final_y[static_cast<size_t>(i)], control.rho_min, control.rho_max));
  for (int i = 0; i < nlevel * nnode; ++i) phi[static_cast<size_t>(i)] = final_y[static_cast<size_t>(nphase + i)];
  if (rows.empty() || accepted_pred.empty()) {
    fail(status, 2, reason.empty() ? "no forward evaluation completed" : reason);
    return 2;
  }
  if (code == 0 && !(rows.back().rms < control.rms_target)) {
    reason += "\n";
    reason += kMiss;
  }
  std::vector<double> pred_v(data.size(), 0.0);
  for (size_t i = 0; i < data.size(); ++i) {
    const Prediction* p = match_prediction(accepted_pred, data[i].x_m, data[i].freq_hz);
    if (p == nullptr || !internal_value(*p, data[i].q, pred_v[i])) {
      fail(status, 2, "predicted data does not match observations");
      return 2;
    }
  }
  request.level_phi = phi.data();
  request.phase_log10 = phase.data();
  for (size_t i = 0; i < mesh.y.size(); ++i) {
    const VertexSigma owner = vertex_sigma_of(mesh, request, static_cast<int>(i));
    if (owner.sigma > 0.0) mesh.rho[i] = 1.0 / owner.sigma;
  }
  if (!write_mesh(control.output_dir + "/model.mesh", mesh, error) ||
      !write_level_table(control.output_dir + "/levelset.txt", nlevel, phase, nnode, phi, error) ||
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
  return code;
}

}  // namespace inv2d
