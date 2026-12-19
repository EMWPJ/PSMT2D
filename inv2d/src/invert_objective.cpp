// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/invert_session_context.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/phase.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace invert_detail {



Eval InvertSessionContext::evaluate_objective(const std::vector<double>& yy,
                                              bool new_iteration, bool with_gradient) {
  if (new_iteration) path_cooling_ready=false;
  const bool activate_regions=regions && new_iteration &&
      (guarded ? profile_changed : (!structure_active && rows.size()==2));
  if (activate_regions) {
    structure_active=true;
    profile_changed=false;
    adaptive_have_previous=false;
  }
  if (control.adaptive && new_iteration) adaptive_final_stationary = false;
  for (size_t i = 0; i < yy.size(); ++i) {
    if (!std::isfinite(yy[i])) throw std::runtime_error("iterate is non-finite");
  }
  apply_y(yy);
  bool reuse = cache.valid && cache.y.size() == yy.size() && (!with_gradient || cache.with_gradient);
  if (reuse) {
    for (size_t i = 0; i < yy.size(); ++i) {
      if (yy[i] != cache.y[i]) {
        reuse = false;
        break;
      }
    }
  }
  const bool refresh_adaptive_diag = control.adaptive && (data_diag.empty() ||
      (!control.discrepancy_continuation && (rows.size() >= adaptive_diag_at + static_cast<size_t>(diag_probes) ||
                                           adaptive_diag_lambda != lambda)));
  const bool want_diag = diag_probes > 0 && new_iteration && with_gradient &&
      (control.adaptive ? refresh_adaptive_diag : rows.size() % 10 == 0);
  bool actual_probe_refresh=want_diag;
  const bool keep_factors = false;
  double diag_median = -1.0;
  if (want_diag) reuse = false;
  std::vector<double> dphi_dy;
  std::vector<double> raw_log10_gradient;
  std::vector<Prediction> pred;
  std::vector<double> node_diag;
  std::vector<std::vector<double>> raw_node_probes;
  double phi_d = 0;
  if (reuse) {
    phi_d = cache.phi_d;
    dphi_dy = cache.dphi_dy;
    raw_log10_gradient = cache.raw_log10_gradient;
    pred = cache.pred;
  } else {
    const int rc = run_data(yy, with_gradient, dphi_dy, phi_d, &pred, want_diag ? diag_probes : 0,
                            want_diag ? &node_diag : nullptr, keep_factors, nullptr,
                            regularizer_dual_cooling ? &raw_log10_gradient : nullptr,
                            (control.probe_covariance_search || control.discrepancy_continuation) && want_diag ?
                                &raw_node_probes : nullptr);
    if (rc != 0) throw std::runtime_error(error.empty() ? "forward solve failed" : error);
    if (want_diag) {
      if(control.probe_covariance_search)store_raw_probes(raw_node_probes);
      if (control.discrepancy_continuation) {
        if (raw_node_probes.size()!=static_cast<size_t>(diag_probes))
          throw std::runtime_error("initial data curvature probe count mismatch");
        initial_raw_data_diagonal.assign(ne,0.);
        for (const auto& probe:raw_node_probes) {
          if (probe.size()!=mesh.y.size()) throw std::runtime_error("initial data curvature probe size mismatch");
          for (int i=0;i<ne;++i)
            initial_raw_data_diagonal[i]+=2.*probe[full[i]]*probe[full[i]]/diag_probes;
        }
      }
      if (node_diag.size() != mesh.y.size()) throw std::runtime_error("data curvature size mismatch");
      std::vector<double> raw;
      raw.reserve(static_cast<size_t>(ne));
      for (int i = 0; i < ne; ++i) {
        const double d = node_diag[static_cast<size_t>(full[static_cast<size_t>(i)])];
        if (!std::isfinite(d) || d < 0.0) throw std::runtime_error("data curvature is non-finite");
        raw.push_back(d);
      }
      std::sort(raw.begin(), raw.end());
      auto at = [&](double q) {
        if (raw.empty()) return 0.0;
        const double x = q * static_cast<double>(raw.size() - 1);
        return raw[static_cast<size_t>(x)];
      };
      const double med = at(0.5);
      // adaptive keeps GN diagonal in y units; legacy probe path aligns to scalar gamma and clamps.
      diag_median = med;
      data_diag.resize(static_cast<size_t>(ne));
      for (int i = 0; i < ne; ++i) data_diag[static_cast<size_t>(i)] = node_diag[static_cast<size_t>(full[static_cast<size_t>(i)])];
      if (control.adaptive) {
        adaptive_diag_at = rows.size();
        adaptive_diag_lambda = lambda;
      }
      std::fprintf(stderr, "diag raw p10 %.6g median %.6g p90 %.6g max %.6g\n", at(0.1), med, at(0.9),
                   raw.empty() ? 0.0 : raw.back());
      std::fflush(stderr);
      if (const char* dump = std::getenv("INV2D_DIAG_DUMP")) {
        if (dump[0] != '\0') {
          std::ofstream diag_out(dump);
          for (int i = 0; i < ne; ++i) {
            const int id = full[static_cast<size_t>(i)];
            diag_out << mesh.y[static_cast<size_t>(id)] << " " << mesh.z[static_cast<size_t>(id)] << " "
                     << node_diag[static_cast<size_t>(id)] << "\n";
          }
        }
      }
    }
    cache.y = yy;
    cache.dphi_dy = dphi_dy;
    cache.raw_log10_gradient = raw_log10_gradient;
    cache.pred = pred;
    cache.phi_d = phi_d;
    cache.with_gradient = with_gradient;
    cache.valid = true;
  }
  if (!std::isfinite(phi_d)) throw std::runtime_error("data misfit is non-finite");
  if (control.adaptive && adaptive_data_reference < 0.0) adaptive_data_reference = phi_d;
  std::vector<double> m(static_cast<size_t>(ne));
  for (int i = 0; i < ne; ++i) {
    m[static_cast<size_t>(i)] = std::log10(mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])]);
  }
  std::vector<double> hm;
  double phi_m = 0.0;
  if (total_variation) {
    assemble_total_variation(earth, m, survey.length_m, control.weight_y, control.weight_z, control.tv_eps, phi_m, hm,
                             H);
    refresh_hmax();
  } else if (gradient_support) {
    assemble_gradient_support(earth, m, prior, survey.length_m, control.weight_y, control.weight_z, dev_s, phi_m, hm, H);
    refresh_hmax();
  } else if (nonlinear_ps_model) {
    // Evaluate true model term at each point; gradient-free trial evaluations do not overwrite search Hessian.
    ModelHessian point_hessian;
    if (ps_model) ps_regularizer->evaluate(m,prior,ps_penalty,phi_m,hm,point_hessian,with_gradient);
    else assemble_anchored_soft_l1(earth,m,prior,survey.length_m,control.weight_y,control.weight_z,
                                  phi_m,hm,point_hessian);
    if (with_gradient) {
      H = std::move(point_hessian);
      refresh_hmax();
    }
  } else if (smooth_model) {
    std::vector<double> delta = m;
    for (int i = 0; i < ne; ++i) delta[static_cast<size_t>(i)] -= prior[static_cast<size_t>(i)];
    if (background) delta = background->center(std::move(delta));
    hessian_times(H, delta, hm);
    if (structure_active) amplitude_profile.subtract(delta,hm);
    phi_m = 0.5 * dot(delta, hm);
  } else {
    std::vector<double> m_curve = m;
    if (am0_phase) {
      for (int i = 0; i < ne; ++i) m_curve[static_cast<size_t>(i)] -= m_ref[static_cast<size_t>(i)];
    }
    deflate_linear(earth.y, earth.z, m_curve);
    hessian_times(H, m_curve, hm);
    phi_m = 0.5 * dot(m_curve, hm);
  }
  if (!std::isfinite(phi_m)) throw std::runtime_error("regularization energy is non-finite");
  if (!control.adaptive && !(phi_m > 1e-10 * (1.0 + dot(m, m)))) {
    phi_m = 0;
    std::fill(hm.begin(), hm.end(), 0.0);
  }
  // Initial lambda equates the uniform +1 log10(rho) shift penalty to current data misfit.
  if ((gradient_support || (control.adaptive && control.lambda_auto)) && !control.lambda_hold &&
      !lambda_balanced && phi_unit > 0.0 && (phi_d > 0.0 || control.adaptive)) {
    lambda = phi_d > 0.0 ? balanced_lambda(phi_d, phi_unit) :
        static_cast<double>(data.size()) * control.rms_target * control.rms_target / phi_unit;
    lambda_balanced = true;
    std::fprintf(stderr, "lambda balance %.6g phi_d %.6g phi_unit %.6g\n", lambda, phi_d, phi_unit);
    std::fflush(stderr);
  }
  Eval ev;
  ev.forget=activate_regions;
  ev.restart = false;
  ev.stop = false;
  // restart signals a lambda change: L-BFGS reweights secants; Rodi/NLCG reset conjugate directions.
  if (new_iteration) {
    double max_dlog = 0;
    if (have_model) {
      for (int i = 0; i < ne; ++i) {
        max_dlog = std::max(max_dlog, std::abs(m[static_cast<size_t>(i)] - m_prev[static_cast<size_t>(i)]));
      }
    }
    const double rms_for_lambda = std::sqrt(phi_d / static_cast<double>(data.size()));
    const double phi_seen = phi_d + lambda * phi_m;
    double rms_now = rms_for_lambda;
    const bool at_target = rms_now < control.rms_target;
    const double lambda_floor = control.lambda_min > 0.0 ? control.lambda_min : 1.0e-4;
    const bool hold_for_floor = control.cool_until_min && lambda > lambda_floor;
    bool anchored = false;
    // Curvature L-BFGS stops once RMS < target and cools lambda by 10 on plateau above target.
    // With cool_until_min, continue cooling on plateau until lambda_min even below rms_target.
    // MGS stops cooling below target and exits only when both RMS and model step plateau.
    // Exit immediately if the initial zero-structure half-space already fits.
    if (control.adaptive) {
      // Defer stopping to dimensionless optimality checks once full gradients are available.
    } else if (at_target && !gradient_support && !smooth_model && !hold_for_floor) {
      ev.stop = true;
      ev.restart = false;
      reason = std::abs(control.rms_target - 1.0) <= 1e-12 ? std::string(kStopRms) : std::string("target RMS reached");
    } else if (at_target && !have_model && !(phi_m > 0.0)) {
      ev.stop = true;
      ev.restart = false;
      reason = std::abs(control.rms_target - 1.0) <= 1e-12 ? std::string(kStopRms) : std::string("target RMS reached");
    } else if (at_target && !hold_for_floor && !smooth_model) {
      if (!have_rms_base) {
        rms_at_lambda = rms_now;
        have_rms_base = true;
      }
      rms_since_lambda.push_back(rms_now);
      const StepWatch watch = watch_model_change(small_run, have_model, max_dlog);
      small_run = watch.run;
      if (rms_plateau(rms_since_lambda.data(), static_cast<int>(rms_since_lambda.size())) && watch.stop) {
        ev.stop = true;
        ev.restart = false;
        reason = std::abs(control.rms_target - 1.0) <= 1e-12 ? std::string(kStopRms) : std::string("target RMS reached");
      }
    } else if (control.am0) {
      auto enter_am0_phase = [&]() {
        if (am0_phase) return;
        am0_phase = true;
        m_ref = m;
        phi_m = 0.0;
        std::fill(hm.begin(), hm.end(), 0.0);
        ev.forget = true;
        have_rms_base = true;
        rms_at_lambda = rms_now;
        rms_since_lambda.clear();
        std::fprintf(stderr, "am0 phase lambda %.6g iter %zu\n", lambda, rows.size());
        std::fflush(stderr);
      };
      if (hybrid_am0 && !am0_phase) {
        if (!have_rms_base) {
          rms_at_lambda = rms_now;
          have_rms_base = true;
        }
        rms_since_lambda.push_back(rms_now);
        const double lambda_min = control.lambda_min > 0.0 ? control.lambda_min : 1.0e-4;
        const DeltaRmsDecision delta = delta_rms_action(
            lambda, rms_at_lambda, rms_since_lambda.data(), static_cast<int>(rms_since_lambda.size()), lambda_min,
            control.delta_cool_rel, false, control.lambda_cool_div);
        if (delta.restart) {
          const double next = delta.lambda;
          if (next < am0_lam * (1.0 - 1e-12)) {
            enter_am0_phase();
          } else {
            lambda = next;
            ev.restart = true;
            rms_at_lambda = rms_now;
            rms_since_lambda.clear();
            small_run = 0;
          }
        } else if (delta.stop) {
          enter_am0_phase();
        }
      }
      if (am0_phase) {
        if (!have_rms_base) {
          rms_at_lambda = rms_now;
          have_rms_base = true;
        }
        rms_since_lambda.push_back(rms_now);
        const Am0Decision decision =
            am0_action(rms_at_lambda, rms_since_lambda.data(), static_cast<int>(rms_since_lambda.size()));
        if (decision.anchor) {
          m_ref = m;
          phi_m = 0.0;
          std::fill(hm.begin(), hm.end(), 0.0);
          ev.forget = true;
          anchored = true;
          rms_at_lambda = rms_now;
          rms_since_lambda.clear();
          std::fprintf(stderr, "am0 reference iter %zu\n", rows.size());
          std::fflush(stderr);
        } else if (decision.stop) {
          ev.stop = true;
          reason = "RMS plateau reached; reference model did not reduce RMS by 5%";
        }
      }
    } else if (control.stop_delta) {
      if (!have_rms_base) {
        rms_at_lambda = rms_now;
        have_rms_base = true;
      }
      rms_since_lambda.push_back(rms_now);
      const double lambda_min = control.lambda_min > 0.0 ? control.lambda_min : 1.0e-4;
      const DeltaRmsDecision delta = delta_rms_action(
          lambda, rms_at_lambda, rms_since_lambda.data(), static_cast<int>(rms_since_lambda.size()), lambda_min,
          control.delta_cool_rel, control.cool_until_min, control.lambda_cool_div);
      if (smooth_model && control.occam) {
        // Occam recovery: minimize each lambda to plateau, test smaller lambda, revert to largest feasible lambda.
        if (rms_now < control.rms_target && (!have_occam_best || lambda > lambda_occam)) {
          have_occam_best = true;
          lambda_occam = lambda;
          y_occam = yy;
          m_occam = m;
          pred_occam = pred;
          occam_rms = rms_now;
          occam_phi_d = phi_d;
          occam_phi_m = phi_m;
        }
        auto restore_occam = [&]() {
          lambda = lambda_occam;
          m = m_occam;
          apply_y(y_occam);
          accepted_y = y_occam;
          accepted_pred = pred_occam;
          rms_now = occam_rms;
          phi_d = occam_phi_d;
          phi_m = occam_phi_m;
          occam_final_y = y_occam;
          finish_with_occam = true;
        };
        if (delta.restart) {
          if (rms_now > control.rms_target && have_occam_best) {
            restore_occam();
            ev.stop = true;
            ev.restart = false;
            reason = kStopOccam;
          } else if (lambda > lambda_min * (1.0 + 1.0e-12)) {
            lambda = delta.lambda;
            ev.restart = true;
            rms_at_lambda = rms_now;
            rms_since_lambda.clear();
            small_run = 0;
          } else {
            ev.stop = true;
            ev.restart = false;
            if (have_occam_best && lambda < lambda_occam * (1.0 - 1.0e-12)) {
              restore_occam();
              reason = kStopOccam;
            } else {
              reason = kStopDelta;
            }
          }
        } else if (delta.stop) {
          ev.stop = true;
          ev.restart = false;
          if (have_occam_best && lambda < lambda_occam * (1.0 - 1.0e-12)) {
            restore_occam();
            reason = kStopOccam;
          } else {
            reason = kStopDelta;
          }
        }
      } else if (smooth_model && !control.occam) {
        // Continue cooling on plateau down to lambda_min even after crossing rms_target.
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
      } else if (delta.restart && rms_now < control.rms_target) {
        ev.stop = true;
        ev.restart = false;
        reason = std::abs(control.rms_target - 1.0) <= 1e-12 ? std::string(kStopRms) : std::string("target RMS reached");
      } else if (delta.restart) {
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
      LambdaDecision decision =
          apply_search_cool(control, lambda, have_lambda, rms_for_lambda, rms_prev, phi_seen, phi_prev);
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
    rms_prev = rms_for_lambda;
    phi_prev = phi_d + lambda * phi_m;
    LogRow row;
    row.iter = static_cast<int>(rows.size());
    row.rms = rms_now;
    row.lambda = lambda;
    row.phi_d = phi_d;
    row.phi_m = phi_m;
    row.dlog = max_dlog;
    row.anchor = anchored;
    rows.push_back(row);
    const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - inv_t0).count();
    std::fprintf(stderr, "iter %d rms %.6g phi_m %.6g lambda %.6g dlog %.3g t %.1f\n", row.iter, rms_now, phi_m,
                 lambda, max_dlog, elapsed);
    std::fflush(stderr);
    m_prev = m;
    have_model = true;
    accepted_pred = pred;
    accepted_y = yy;
    have_eval = true;
    if (finish_with_occam && ev.stop) accepted_y = occam_final_y;
  } else if (const char* tr = std::getenv("INV2D_TRACE")) {
    if (tr[0] == '1') {
      double max_dlog = 0;
      if (have_model) {
        for (int i = 0; i < ne; ++i)
          max_dlog = std::max(max_dlog, std::abs(m[static_cast<size_t>(i)] - m_prev[static_cast<size_t>(i)]));
      }
      const double rms_now = std::sqrt(phi_d / static_cast<double>(data.size()));
      std::fprintf(stderr, "trial rms %.6g phi_m %.6g phi %.6g dlog %.3g\n", rms_now, phi_m,
                   phi_d + lambda * phi_m, max_dlog);
      std::fflush(stderr);
    }
  }
  ev.phi = phi_d + lambda * phi_m;
  ev.lambda = lambda;
  ev.have_lambda = true;
  if (!with_gradient) return ev;
  ev.grad.assign(static_cast<size_t>(ne), 0.0);
  ev.grad_data.assign(static_cast<size_t>(ne), 0.0);
  ev.grad_model.assign(static_cast<size_t>(ne), 0.0);
  double gd2 = 0, gm2 = 0, gd_inf = 0, gm_inf = 0;
  std::vector<double> model_chain(static_cast<size_t>(ne));
  int gd_at = 0;
  for (int i = 0; i < ne; ++i) {
    const int id = full[static_cast<size_t>(i)];
    const double rho = mesh.rho[static_cast<size_t>(id)];
    const double yy_i = yy[static_cast<size_t>(i)];
    const double chain = log10_coordinates ? 1. : dm_dy(yy_i, rho, control.rho_min, control.rho_max);
    model_chain[static_cast<size_t>(i)] = chain;
    const double gd = dphi_dy[static_cast<size_t>(id)];
    const double gm_raw = hm[static_cast<size_t>(i)] * chain;
    const double gm = lambda * gm_raw;
    ev.grad_data[static_cast<size_t>(i)] = gd;
    ev.grad_model[static_cast<size_t>(i)] = gm_raw;
    ev.grad[static_cast<size_t>(i)] = gd + gm;
    gd2 += gd * gd;
    gm2 += gm * gm;
    if (std::abs(gd) > gd_inf) {
      gd_inf = std::abs(gd);
      gd_at = id;
    }
    gm_inf = std::max(gm_inf, std::abs(gm));
    if (!std::isfinite(ev.grad[static_cast<size_t>(i)])) throw std::runtime_error("gradient is non-finite");
  }
  if (control.adaptive) {
    search_hessian = pullback_hessian(H, model_chain);
    if (control.discrepancy_continuation)
      for (int i=0;i<ne;++i)
        data_diag[i]=initial_raw_data_diagonal[i]*model_chain[i]*model_chain[i];
    // Initial auto-lambda calibration follows this probe, which itself is independent of lambda.
    if (want_diag) adaptive_diag_lambda = lambda;
  }
  if (!control.adaptive && (control.algorithm == "rodi" || control.algorithm == "modem" || control.algorithm == "lbfgs") &&
      new_iteration && gamma_abs < 0.0 && (phi_d > 0.0 || control.adaptive) && hmax > 0.0 &&
      std::getenv("INV2D_GAMMA_REL") == nullptr) {
    // Scale gamma to data curvature; 1e-6*diag would turn (lambda*H + gamma*I)^{-1} into an over-smooth kernel.
    gamma_abs = std::max(1e-6 * hmax, gd2 / (2.0 * phi_d));
    std::fprintf(stderr, "%s gamma %.6g\n", control.algorithm.c_str(), gamma_abs);
    std::fflush(stderr);
  }
  if (!control.adaptive && want_diag && diag_median > 0.0 && gamma_abs > 0.0 && data_diag.size() == static_cast<size_t>(ne)) {
    const double scale = gamma_abs / diag_median;
    const double lo = gamma_abs / 100.0;
    const double hi = gamma_abs * 100.0;
    int lo_n = 0, hi_n = 0;
    for (int i = 0; i < ne; ++i) {
      double d = data_diag[static_cast<size_t>(i)] * scale;
      if (d < lo) {
        d = lo;
        ++lo_n;
      } else if (d > hi) {
        d = hi;
        ++hi_n;
      }
      if (!std::isfinite(d)) throw std::runtime_error("data curvature is non-finite");
      data_diag[static_cast<size_t>(i)] = d;
    }
    std::fprintf(stderr, "diag scale %.6g clip lo %d hi %d\n", scale, lo_n, hi_n);
    std::fflush(stderr);
  } else if (!control.adaptive && want_diag) {
    data_diag.clear();
  }
  if (const char* tr = std::getenv("INV2D_TRACE")) {
    if (tr[0] == '1' && new_iteration) {
      std::fprintf(stderr,
                   "grad |gd| %.6g |gm| %.6g gd_inf %.6g at y %.6g z %.6g gm_inf %.6g phid %.6g lam*phim %.6g\n",
                   std::sqrt(gd2), std::sqrt(gm2), gd_inf, mesh.y[static_cast<size_t>(gd_at)],
                   mesh.z[static_cast<size_t>(gd_at)], gm_inf, phi_d, lambda * phi_m);
      std::fflush(stderr);
    }
  }
  evaluate_adaptive_optimality(yy, new_iteration, phi_d, phi_m, gd2, gm2, hm,
                               raw_log10_gradient, model_chain, raw_node_probes,
                               actual_probe_refresh, ev);
  return ev;
}

}  // namespace invert_detail
}  // namespace inv2d
