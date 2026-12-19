// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "dp1_invert_internal.hpp"
#include "inv2d/dp1.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/modem.hpp"
#include "inv2d/optimize.hpp"
#include "inv2d/phase.hpp"
#include "inv2d/piecewise.hpp"
#include "inv2d/survey.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
namespace inv2d {
namespace {
const char* kStopRms = "RMS below 1";
const char* kStopIter = "maximum iterations reached";
const char* kStopDelta = "RMS plateau reached";
const char* kMiss = "target RMS not reached";
using dp1_internal::LogRow;
using dp1_internal::dot;
using dp1_internal::earth_coefficients;
using dp1_internal::ensure_dir;
using dp1_internal::fail;
using dp1_internal::hessian_hmax;
using dp1_internal::internal_value;
using dp1_internal::load_survey;
using dp1_internal::resistivity_log_sigma;
using dp1_internal::same_topology;
using dp1_internal::same_y;
using dp1_internal::write_iteration_file;
using dp1_internal::write_rms_file;
}
int invert_dp1(const Control& control, const std::string& lib_path, InvertStatus& status) {
  std::string error;
  if (lib_path.empty()) {
    fail(status, 2, "INV2D_MT2D_LIB environment variable not set");
    return 2;
  }
  ForwardMesh mesh;
  std::vector<Datum> data;
  SurveyStatus survey;
  if (!load_survey(control, mesh, data, survey, status)) return status.code;
  double jump_s = 0;
  try {
    jump_s = resistivity_log_sigma(data);
  } catch (const std::exception& ex) {
    fail(status, 2, ex.what());
    return 2;
  }
  std::fprintf(stderr, "dp1 jump scale %.6g\n", jump_s);
  std::fflush(stderr);
  std::vector<double> m_mesh;
  if (!earth_coefficients(mesh, m_mesh, error)) {
    fail(status, 1, error.empty() ? "mesh contains no earth triangles" : error);
    return 1;
  }
  Mesh earth;
  std::vector<int> used(mesh.y.size(), 0), remap(mesh.y.size(), -1);
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) used[static_cast<size_t>(mesh.tri[3 * t + static_cast<size_t>(k)])] = 1;
  }
  for (size_t i = 0; i < mesh.y.size(); ++i) {
    if (!used[i]) continue;
    remap[i] = static_cast<int>(earth.y.size());
    earth.y.push_back(mesh.y[i]);
    earth.z.push_back(mesh.z[i]);
  }
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) earth.tri.push_back(remap[static_cast<size_t>(mesh.tri[3 * t + static_cast<size_t>(k)])]);
  }
  std::vector<double> prior = m_mesh;
  if (!control.reference.empty()) {
    ForwardMesh ref;
    if (!read_mesh(control.reference, ref, error) || !same_topology(mesh, ref) || !earth_coefficients(ref, prior, error) ||
        prior.size() != m_mesh.size()) {
      fail(status, 1, error.empty() ? "prior mesh does not match inversion mesh" : error);
      return 1;
    }
  }
  std::vector<double> m = m_mesh;
  if (!control.dp1_init.empty()) {
    if (!read_log10_table(control.dp1_init, m, error) || m.size() != m_mesh.size()) {
      fail(status, 1, error.empty() ? "DP1 initial model does not match mesh" : error);
      return 1;
    }
  }
  const int nunk = static_cast<int>(m.size());
  const double bound_lo = std::log10(control.rho_min) + 1.0e-4;
  const double bound_hi = std::log10(control.rho_max) - 1.0e-4;
  std::vector<double> y(static_cast<size_t>(nunk));
  for (int i = 0; i < nunk; ++i) {
    const double rho = std::pow(10.0, m[static_cast<size_t>(i)]);
    if (!(rho > control.rho_min && rho < control.rho_max) || !std::isfinite(rho)) {
      fail(status, 2, "initial resistivity out of bounds");
      return 2;
    }
    y[static_cast<size_t>(i)] = m[static_cast<size_t>(i)];
  }
  double phi_unit = 0;
  try {
    phi_unit = dp1_unit(earth, survey.length_m, jump_s);
  } catch (const std::exception&) {
    fail(status, 2, "invalid profile span for regularization");
    return 2;
  }
  if (!(phi_unit > 0.0)) {
    fail(status, 2, "earth domain has zero area");
    return 2;
  }
  std::fprintf(stderr, "dp1 triangles %d unknowns %d L %.6g phi_1 %.6g\n", nunk / 3, nunk, survey.length_m, phi_unit);
  std::fflush(stderr);
  ForwardRequest request;
  request.lib_path = lib_path;
  request.work_dir = control.output_dir + "/work";
  request.geometric_sigma = false;
  request.dp1_n = nunk;
  std::vector<double> freqs = frequencies_of(data);
  ModelHessian H;
  double lambda = control.lambda0;
  double gamma_abs = -1.0;
  // Mask for depths below current frequency band skin depth (empty = all unknowns active).
  std::vector<char> unseen;
  bool lambda_balanced = false;
  bool have_model = false, have_rms_base = false, have_eval = false, have_cooled = false, want_cool = false;
  double pending_lambda = 0;
  double rms_at_lambda = 0;
  std::vector<double> rms_since_lambda;
  std::vector<double> phi_since_lambda;
  std::vector<double> m_prev(static_cast<size_t>(nunk), 0.0);
  std::vector<LogRow> rows;
  std::string reason;
  std::vector<Prediction> accepted_pred;
  std::vector<double> accepted_y = y;
  const auto t0 = std::chrono::steady_clock::now();
  struct Cache {
    std::vector<double> y, dphi, hm;
    std::vector<Prediction> pred;
    double phi_d = 0, phi_m = 0, hmax = 0;
    bool with_gradient = false, valid = false;
  } cache;
  auto objective = [&](const std::vector<double>& yy, bool new_iteration, bool with_gradient) {
    const bool reuse = cache.valid && same_y(cache.y, yy) && (cache.with_gradient || !with_gradient);
    std::vector<double> dphi, hm, known(static_cast<size_t>(nunk)), dpen(static_cast<size_t>(nunk), 0.0);
    std::vector<Prediction> pred;
    double phi_d = 0, phi_m = 0, hmax = 0, penalty = 0;
    for (int i = 0; i < nunk; ++i) {
      double used = 0, pen = 0, slope = 0;
      dp1_bound_map(yy[static_cast<size_t>(i)], bound_lo, bound_hi, used, pen, slope);
      if (!std::isfinite(used)) throw std::runtime_error("resistivity must be positive");
      known[static_cast<size_t>(i)] = used;
      dpen[static_cast<size_t>(i)] = slope;
      penalty += pen;
    }
    if (!reuse) {
      for (int i = 0; i < nunk; ++i) m[static_cast<size_t>(i)] = known[static_cast<size_t>(i)];
      request.dp1_log10 = m.data();
      const int rc = dp1_data_gradient(mesh, data, freqs, request, dphi, phi_d, error, &pred, with_gradient);
      if (rc != 0) throw std::runtime_error(error.empty() ? "forward solve failed" : error);
      if (with_gradient && static_cast<int>(dphi.size()) != nunk) throw std::runtime_error("data gradient length mismatch");
      assemble_dp1(earth, m, prior, survey.length_m, control.weight_y, control.weight_z, jump_s, phi_m, hm, H);
      hmax = hessian_hmax(H);
      if (!(phi_m > 1e-10 * (1.0 + dot(m, m)))) {
        phi_m = 0;
        std::fill(hm.begin(), hm.end(), 0.0);
      }
      cache.y = yy;
      cache.dphi = dphi;
      cache.hm = hm;
      cache.pred = pred;
      cache.phi_d = phi_d;
      cache.phi_m = phi_m;
      cache.hmax = hmax;
      cache.with_gradient = with_gradient;
      cache.valid = true;
    } else {
      dphi = cache.dphi;
      hm = cache.hm;
      pred = cache.pred;
      phi_d = cache.phi_d;
      phi_m = cache.phi_m;
      hmax = cache.hmax;
    }
    if (!std::isfinite(phi_d) || !std::isfinite(phi_m)) throw std::runtime_error("objective function is non-finite");
    if (!lambda_balanced && phi_d > 0.0 && phi_unit > 0.0) {
      lambda = phi_d / phi_unit;
      lambda_balanced = true;
      std::fprintf(stderr, "lambda balance %.6g phi_d %.6g phi_1 %.6g\n", lambda, phi_d, phi_unit);
      std::fflush(stderr);
    }
    Eval ev;
    ev.restart = false;
    ev.stop = false;
    if (new_iteration) {
      double max_dlog = 0;
      if (have_model) {
        for (int i = 0; i < nunk; ++i)
          max_dlog = std::max(max_dlog, std::abs(known[static_cast<size_t>(i)] - m_prev[static_cast<size_t>(i)]));
      }
      const double rms_now = std::sqrt(phi_d / static_cast<double>(data.size()));
      const auto rms_reason = [&]() {
        return std::abs(control.rms_target - 1.0) <= 1e-12 ? std::string(kStopRms) : std::string("target RMS reached");
      };
      // Stop if already fitted; above target, cool only when both RMS and objective plateau.
      // Checking RMS alone would cool prematurely while the model term is still decreasing.
      // If RMS crosses 1 while the objective is still decreasing, apply one final cooling step.
      // Do not cool below target; stop once 6-step relative objective drop is < 1e-3.
      if (rms_now < control.rms_target && !have_model) {
        ev.stop = true;
        reason = rms_reason();
      } else {
        if (!have_rms_base) {
          rms_at_lambda = rms_now;
          have_rms_base = true;
        }
        rms_since_lambda.push_back(rms_now);
        phi_since_lambda.push_back(phi_d + lambda * phi_m);
        const double lambda_min = control.lambda_min > 0.0 ? control.lambda_min : 1.0e-4;
        const int n_rms = static_cast<int>(rms_since_lambda.size());
        const DeltaRmsDecision delta =
            delta_rms_action(lambda, rms_at_lambda, rms_since_lambda.data(), n_rms, lambda_min, control.delta_cool_rel);
        bool still_falling = n_rms < 6;
        if (n_rms >= 6) {
          const double net = rms_since_lambda[static_cast<size_t>(n_rms - 6)] - rms_now;
          still_falling = net >= 3.0e-3;
        }
        const int n_phi = static_cast<int>(phi_since_lambda.size());
        bool obj_falling = n_phi < 6;
        if (n_phi >= 6) {
          const double prev = phi_since_lambda[static_cast<size_t>(n_phi - 6)];
          const double rel = prev > 0.0 ? (prev - (phi_d + lambda * phi_m)) / prev : 0.0;
          obj_falling = rel >= 1.0e-3;
        }
        const double next_lambda = std::max(lambda_min, lambda / 10.0);
        if (!have_cooled && rms_now < control.rms_target && n_phi >= 6 && obj_falling && next_lambda < lambda) {
          lambda = next_lambda;
          have_cooled = true;
          ev.restart = true;
          rms_at_lambda = rms_now;
          rms_since_lambda.clear();
          phi_since_lambda.clear();
        } else if (!still_falling && !obj_falling && rms_now < control.rms_target && (delta.restart || delta.stop)) {
          ev.stop = true;
          reason = rms_reason();
        } else if (!still_falling && !obj_falling && delta.restart) {
          // Yield on plateau so the outer driver can try contrast line search before cooling.
          // The RMS=1 crossing cooling step bypasses this branch.
          want_cool = true;
          pending_lambda = delta.lambda;
          ev.stop = true;
        } else if (!still_falling && !obj_falling && delta.stop) {
          ev.stop = true;
          reason = kStopDelta;
        }
      }
      LogRow row;
      row.iter = static_cast<int>(rows.size());
      row.rms = rms_now;
      row.lambda = lambda;
      row.phi_d = phi_d;
      row.phi_m = phi_m;
      row.dlog = max_dlog;
      rows.push_back(row);
      const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      std::fprintf(stderr, "iter %d rms %.6g phi_m %.6g lambda %.6g dlog %.3g t %.1f\n", row.iter, rms_now, phi_m, lambda,
                   max_dlog, elapsed);
      std::fflush(stderr);
      m_prev = known;
      have_model = true;
      accepted_pred = pred;
      accepted_y = yy;
      have_eval = true;
    }
    ev.phi = phi_d + lambda * phi_m + penalty;
    ev.lambda = lambda;
    ev.have_lambda = true;
    if (!with_gradient) return ev;
    ev.grad.assign(static_cast<size_t>(nunk), 0.0);
    ev.grad_data.assign(static_cast<size_t>(nunk), 0.0);
    ev.grad_model.assign(static_cast<size_t>(nunk), 0.0);
    for (int i = 0; i < nunk; ++i) {
      // Out-of-bounds forward clamps to endpoints, leaving only the quadratic bound penalty gradient.
      const double chain = dpen[static_cast<size_t>(i)] == 0.0 ? 1.0 : 0.0;
      const double gd = dphi[static_cast<size_t>(i)] * chain;
      const double gm = hm[static_cast<size_t>(i)] * chain;
      ev.grad_data[static_cast<size_t>(i)] = gd;
      ev.grad_model[static_cast<size_t>(i)] = gm;
      ev.grad[static_cast<size_t>(i)] = gd + lambda * gm + dpen[static_cast<size_t>(i)];
      if (!unseen.empty() && unseen[static_cast<size_t>(i)]) {
        ev.grad[static_cast<size_t>(i)] = 0.0;
        ev.grad_data[static_cast<size_t>(i)] = 0.0;
        ev.grad_model[static_cast<size_t>(i)] = 0.0;
      }
      if (!std::isfinite(ev.grad[static_cast<size_t>(i)])) throw std::runtime_error("gradient is non-finite");
    }
    if (new_iteration && gamma_abs < 0.0 && hmax > 0.0 && std::getenv("INV2D_GAMMA_REL") == nullptr) {
      // Adding |g|^2/(2*phi_d) uniformly would damp piecewise-constant modes; DP1's Hessian
      // already includes the prior term and is strictly SPD on its own.
      // Keep intrinsic prior damping in the Hessian.
      gamma_abs = 0.0;
      std::fprintf(stderr, "lbfgs gamma model-hessian hmax %.6g\n", hmax);
      std::fflush(stderr);
    }
    return ev;
  };
  auto precondition = [&](const std::vector<double>& grad, std::vector<double>& out) {
    if (unseen.empty()) {
      inv2d::precondition(H, lambda, grad, out, gamma_abs);
      return;
    }
    const double hmax = hessian_hmax(H);
    const double gamma = 1.0e-6 * (hmax > 0.0 ? hmax : 1.0);
    const double blind = 1.0e8 * (1.0 + (hmax > 0.0 ? hmax : 1.0));
    std::vector<double> rhs = grad;
    std::vector<double> diag(rhs.size(), gamma);
    for (size_t i = 0; i < rhs.size() && i < unseen.size(); ++i) {
      if (!unseen[i]) continue;
      rhs[i] = 0.0;
      diag[i] = blind;
    }
    inv2d::precondition(H, lambda, rhs, out, diag);
  };
  auto m_of = [&](const std::vector<double>& yy) {
    std::vector<double> mm(yy.size());
    for (int i = 0; i < nunk; ++i) {
      double used = 0, pen = 0, slope = 0;
      dp1_bound_map(yy[static_cast<size_t>(i)], bound_lo, bound_hi, used, pen, slope);
      mm[static_cast<size_t>(i)] = used;
    }
    return mm;
  };
  auto y_of = [&](const std::vector<double>& mm) { return mm; };
  OptimizeOptions options;
  options.max_iter = control.max_iter;
  OptimizeResult optimized;
  int code = 0;
  int steps_used = 0;
  int flatten_left = 4;
  std::vector<double> final_y = y;
  // Invert the top frequency decade first, then add all frequencies (split at f_max / 10);
  // each stage recalibrates lambda from its data misfit with the same iteration cap.
  std::vector<Datum> all_data = data;
  std::vector<double> all_freqs = freqs;
  double f_hi = 0;
  for (size_t i = 0; i < all_freqs.size(); ++i) f_hi = std::max(f_hi, all_freqs[i]);
  const double f_cut = f_hi / 10.0;
  bool have_low = false;
  for (size_t i = 0; i < all_freqs.size(); ++i)
    if (all_freqs[i] < f_cut * (1.0 - 1.0e-8)) have_low = true;
  const int nstage = have_low ? 2 : 1;
  try {
    for (int stage = 0; stage < nstage && code == 0; ++stage) {
      if (stage == 0 && have_low) {
        data.clear();
        for (size_t i = 0; i < all_data.size(); ++i)
          if (all_data[i].freq_hz + 1.0e-8 * std::max(1.0, f_cut) >= f_cut) data.push_back(all_data[i]);
        freqs = frequencies_of(data);
      } else {
        data = all_data;
        freqs = all_freqs;
      }
      if (data.empty()) throw std::runtime_error("no data in this frequency band");
      lambda_balanced = false;
      have_cooled = false;
      have_model = false;
      have_rms_base = false;
      want_cool = false;
      rms_since_lambda.clear();
      phi_since_lambda.clear();
      cache.valid = false;
      flatten_left = 4;
      steps_used = 0;
      unseen.clear();
      double fmin = data[0].freq_hz;
      for (size_t i = 1; i < data.size(); ++i) fmin = std::min(fmin, data[i].freq_hz);
      std::fprintf(stderr, "dp1 band n %d f >= %.6g\n", static_cast<int>(data.size()), fmin);
      std::fflush(stderr);
      // Freeze depths below two skin depths of the band's lowest frequency so shallow lambda does not smear them.
      // Release them once lower frequencies enter (no-op when starting from prior).
      if (stage == 0 && have_low && f_cut > 0.0) {
        std::vector<double> below;
        std::string depth_error;
        std::vector<double> pref = prior;
        std::sort(pref.begin(), pref.end());
        const double rho_bg = std::pow(10.0, pref[pref.size() / 2]);
        const double delta = 503.0 * std::sqrt(rho_bg / f_cut);
        if (dp1_depth_below_ground(mesh, below, depth_error) && static_cast<int>(below.size()) * 3 == nunk &&
            std::isfinite(delta) && delta > 0.0) {
          unseen.assign(static_cast<size_t>(nunk), 0);
          int nblind = 0;
          for (size_t t = 0; t < below.size(); ++t) {
            if (!(below[t] > 2.0 * delta)) continue;
            ++nblind;
            for (int v = 0; v < 3; ++v) unseen[3 * t + static_cast<size_t>(v)] = 1;
          }
          std::fprintf(stderr, "dp1 unseen n %d depth > %.0f\n", nblind, 2.0 * delta);
          std::fflush(stderr);
        }
      }
      // Below the previous band's sensitivity, seed a constant block from half-peak data gradient
      // if it lowers the rebalanced objective; depth gate multiple and amplitude are chosen by objective.
      // Already-shifted triangles remain untouched; zero-misfit half-spaces skip seeding.
      if (stage > 0 && f_cut > 0.0) {
        auto eval_raw = [&](const std::vector<double>& yy, std::vector<double>* grad, double& out_d, double& out_m) {
          for (int i = 0; i < nunk; ++i) {
            double used = 0, pen = 0, slope = 0;
            dp1_bound_map(yy[static_cast<size_t>(i)], bound_lo, bound_hi, used, pen, slope);
            m[static_cast<size_t>(i)] = used;
          }
          request.dp1_log10 = m.data();
          std::vector<double> dphi;
          const int rc = dp1_data_gradient(mesh, data, freqs, request, dphi, out_d, error, nullptr, grad != nullptr);
          if (rc != 0) throw std::runtime_error(error.empty() ? "forward solve failed" : error);
          ModelHessian local;
          std::vector<double> hm;
          assemble_dp1(earth, m, prior, survey.length_m, control.weight_y, control.weight_z, jump_s, out_m, hm, local);
          if (grad != nullptr) *grad = dphi;
          cache.valid = false;
        };
        std::vector<double> gd;
        double phi_d = 0, phi_m = 0;
        eval_raw(y, &gd, phi_d, phi_m);
        const double base_obj = phi_d * (1.0 + phi_m / phi_unit);
        const double base_rms = std::sqrt(phi_d / static_cast<double>(data.size()));
        if (phi_d > 0.0 && base_rms >= control.rms_target && static_cast<int>(gd.size()) == nunk) {
          std::vector<double> pref = prior;
          std::sort(pref.begin(), pref.end());
          const double rho_bg = std::pow(10.0, pref[pref.size() / 2]);
          const double delta = 503.0 * std::sqrt(rho_bg / f_cut);
          // Previous band retains sensitivity within 1 skin depth; start depth gate at 2x.
          // Measure depth below local topography rather than absolute z.
          const double ks[4] = {2.0, 2.5, 3.0, 3.5};
          std::vector<double> below;
          std::string depth_error;
          if (!dp1_depth_below_ground(mesh, below, depth_error) || static_cast<int>(below.size()) != nunk / 3) {
            std::fprintf(stderr, "dp1 depth failed %s\n", depth_error.c_str());
            below.clear();
          }
          const double amps[3] = {1.0, 2.0, 3.0};
          const int signs[2] = {1, -1};
          double best_obj = base_obj;
          std::vector<double> best = y;
          int best_n = 0, best_sign = 0;
          double best_amp = 0, best_k = 0;
          std::set<std::string> seen;
          if (!below.empty() && std::isfinite(delta) && delta > 0.0) {
            for (int is = 0; is < 2; ++is) {
              for (int ik = 0; ik < 4; ++ik) {
                for (int off = 0; off < 2; ++off) {
                std::vector<int> comp;
                // Prolonged models may already be off-prior; test both prior-only and all-triangle masks.
                // Accept whichever candidate lowers the objective.
                if (dp1_half_peak(earth, gd, y, prior, jump_s, ks[ik] * delta, signs[is], comp, &below, off == 1) < 1)
                  continue;
                std::sort(comp.begin(), comp.end());
                std::ostringstream key;
                key << signs[is];
                for (size_t i = 0; i < comp.size(); ++i) key << "," << comp[i];
                if (!seen.insert(key.str()).second) continue;
                double ref = 0;
                for (size_t i = 0; i < comp.size(); ++i)
                  for (int v = 0; v < 3; ++v) ref += prior[static_cast<size_t>(3 * comp[i] + v)];
                ref /= static_cast<double>(3 * comp.size());
                for (int ia = 0; ia < 3; ++ia) {
                  std::vector<double> trial = y;
                  double value = ref - static_cast<double>(signs[is]) * amps[ia];
                  if (value < bound_lo) value = bound_lo;
                  if (value > bound_hi) value = bound_hi;
                  for (size_t i = 0; i < comp.size(); ++i)
                    for (int v = 0; v < 3; ++v) trial[static_cast<size_t>(3 * comp[i] + v)] = value;
                  double td = 0, tm = 0;
                  eval_raw(trial, nullptr, td, tm);
                  const double obj = td * (1.0 + tm / phi_unit);
                  if (obj < best_obj) {
                    best_obj = obj;
                    best.swap(trial);
                    best_n = static_cast<int>(comp.size());
                    best_amp = amps[ia];
                    best_k = ks[ik];
                    best_sign = signs[is];
                  }
                }
                }
              }
            }
          }
          if (best_n > 0 && best_obj < base_obj - 1.0e-4 * (1.0 + base_obj)) {
            y = best;
            std::fprintf(stderr, "dp1 nucleate n %d k %.2f amp %.2g sign %d obj %.6g -> %.6g\n", best_n, best_k, best_amp,
                         best_sign, base_obj, best_obj);
          } else {
            std::fprintf(stderr, "dp1 nucleate none\n");
          }
          std::fflush(stderr);
        }
      }
    while (steps_used < control.max_iter) {
      options.max_iter = control.max_iter - steps_used;
      reason.clear();
      want_cool = false;
      optimize(Algorithm::ModemLbfgs, objective, precondition, y, options, optimized);
      steps_used += optimized.iterations;
      y = optimized.y;
      final_y = y;
      status.iterations = steps_used;
      if (optimized.failed || optimized.no_descent) {
        code = 2;
        reason = "line search failed to decrease objective";
        break;
      }
      // Stage already fitted at start; skip contrast search to avoid disturbing an already-fitted model.
      // Preserves the fitted model.
      if (optimized.iterations == 0 && !rows.empty() && rows.back().rms < control.rms_target) break;
      if (reason.empty()) reason = kStopIter;
      if (rows.empty()) break;
      const bool allow_contrast = flatten_left > 0;
      const double old_phi = rows.back().phi_d + rows.back().lambda * rows.back().phi_m;
      std::vector<Dp1Component> comp;
      dp1_components(earth, m_of(y), prior, jump_s, comp);
      const double lo = bound_lo;
      const double hi = bound_hi;
      const std::vector<double> base_m = m_of(y);
      double best_phi = old_phi;
      std::vector<double> best_m;
      if (!allow_contrast) comp.clear();
      for (size_t c = 0; c < comp.size(); ++c) {
        const Dp1Component& g = comp[c];
        if (!(std::abs(g.mean - g.ref) > jump_s)) continue;
        if (!unseen.empty()) {
          bool blind = false;
          for (size_t i = 0; i < g.triangles.size(); ++i) {
            const int t = g.triangles[i];
            if (t >= 0 && 3 * t < static_cast<int>(unseen.size()) && unseen[static_cast<size_t>(3 * t)]) blind = true;
          }
          if (blind) continue;
        }
        auto propose = [&](double alpha) {
          std::vector<double> mm = base_m;
          double value = g.ref + alpha * (g.mean - g.ref);
          if (value < lo) value = lo;
          if (value > hi) value = hi;
          for (size_t i = 0; i < g.triangles.size(); ++i) {
            const int t = g.triangles[i];
            for (int k = 0; k < 3; ++k) mm[static_cast<size_t>(3 * t + k)] = value;
          }
          return mm;
        };
        auto eval_phi = [&](const std::vector<double>& mm) {
          cache.valid = false;
          return objective(y_of(mm), false, false).phi;
        };
        const double xs[3] = {0.5, 1.0, 2.0};
        double fs[3] = {0.0, old_phi, 0.0};
        std::vector<double> ms[3];
        auto take = [&](double /*alpha*/, double phi, const std::vector<double>& mm) {
          if (phi < best_phi) {
            best_phi = phi;
            best_m = mm;
          }
        };
        for (int k = 0; k < 3; ++k) {
          if (k == 1) continue;
          ms[k] = propose(xs[k]);
          fs[k] = eval_phi(ms[k]);
          take(xs[k], fs[k], ms[k]);
        }
        double x0 = xs[0], x1 = xs[1], x2 = xs[2];
        double f0 = fs[0], f1 = fs[1], f2 = fs[2];
        if (f0 < f1 && f0 <= f2) {
          const std::vector<double> extra = propose(0.25);
          const double fe = eval_phi(extra);
          take(0.25, fe, extra);
          x0 = 0.25;
          f0 = fe;
          x1 = 0.5;
          f1 = fs[0];
          x2 = 1.0;
          f2 = fs[1];
        } else if (f2 < f1 && f2 <= f0) {
          const std::vector<double> extra = propose(4.0);
          const double fe = eval_phi(extra);
          take(4.0, fe, extra);
          x0 = 1.0;
          f0 = fs[1];
          x1 = 2.0;
          f1 = fs[2];
          x2 = 4.0;
          f2 = fe;
        }
        const double denom = (x1 - x2) * f0 + (x2 - x0) * f1 + (x0 - x1) * f2;
        const double scale = 1.0 + std::abs(f0) + std::abs(f1) + std::abs(f2);
        const double curve = f0 / ((x0 - x1) * (x0 - x2)) + f1 / ((x1 - x0) * (x1 - x2)) + f2 / ((x2 - x0) * (x2 - x1));
        if (curve > 0.0 && std::abs(denom) > 1.0e-12 * scale) {
          const double numer = 0.5 * ((x1 * x1 - x2 * x2) * f0 + (x2 * x2 - x0 * x0) * f1 + (x0 * x0 - x1 * x1) * f2);
          const double xv = numer / denom;
          const double left = std::min(x0, std::min(x1, x2));
          const double right = std::max(x0, std::max(x1, x2));
          if (xv > left && xv < right && std::abs(xv - x0) > 0.05 && std::abs(xv - x1) > 0.05 && std::abs(xv - x2) > 0.05) {
            const std::vector<double> mv = propose(xv);
            take(xv, eval_phi(mv), mv);
          }
        }
      }
      const bool improved = best_phi < old_phi - 1.0e-4 * (1.0 + old_phi) && !best_m.empty();
      if (!improved && want_cool) {
        lambda = pending_lambda;
        have_cooled = true;
        want_cool = false;
        cache.valid = false;
        rms_since_lambda.clear();
        phi_since_lambda.clear();
        have_rms_base = false;
        reason.clear();
        std::fprintf(stderr, "plateau cool lambda %.6g\n", lambda);
        std::fflush(stderr);
        continue;
      }
      if (!improved) break;
      want_cool = false;
      y = y_of(best_m);
      final_y = y;
      cache.valid = false;
      // Clear plateau window after contrast search while keeping this lambda's starting RMS:
      // updating the start RMS would falsely make the next plateau look stalled above target.
      rms_since_lambda.clear();
      phi_since_lambda.clear();
      --flatten_left;
      std::fprintf(stderr, "contrast phi %.6g -> %.6g\n", old_phi, best_phi);
      std::fflush(stderr);
      reason.clear();
      if (steps_used >= control.max_iter) {
        objective(y, true, true);
        if (reason.empty()) reason = kStopIter;
        break;
      }
    }
    }
    data = all_data;
    if (reason.empty()) reason = kStopIter;
    if (!rows.empty()) status.iterations = static_cast<int>(rows.size() - 1);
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
  for (int i = 0; i < nunk; ++i) {
    double used = 0, pen = 0, slope = 0;
    dp1_bound_map(final_y[static_cast<size_t>(i)], bound_lo, bound_hi, used, pen, slope);
    m[static_cast<size_t>(i)] = used;
  }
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
  std::vector<int> owner, loc;
  if (!dp1_owners(mesh.tri, mesh.attr, static_cast<int>(mesh.y.size()), owner, loc, error)) {
    fail(status, 2, error.empty() ? "failed to write nodal resistivity" : error);
    return 2;
  }
  for (size_t i = 0; i < mesh.y.size(); ++i) {
    if (owner[i] < 0) continue;
    mesh.rho[i] = std::pow(10.0, m[static_cast<size_t>(3 * owner[i] + loc[i])]);
  }
  if (!write_mesh(control.output_dir + "/model.mesh", mesh, error) ||
      !write_log10_table(control.output_dir + "/model.dp1", m, error) ||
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
}
