// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

// Regularization cooling, RMS plateau detection, and step-watch policies
// for the single-grid inversion driver (declared in inv2d/invert.hpp).

#include "inv2d/invert.hpp"
#include <algorithm>
#include <cmath>

namespace inv2d {

LambdaDecision choose_lambda(double phi_d, double phi_m, double previous, bool have_previous, double lambda0) {
  LambdaDecision d;
  d.lambda = (phi_m > 0.0) ? phi_d / phi_m : lambda0;
  d.restart = false;
  if (!have_previous) return d;
  const double den = std::abs(previous);
  const double rel = den > 0.0 ? std::abs(d.lambda - previous) / den : (d.lambda == previous ? 0.0 : 1.0);
  d.restart = rel > 0.01;
  return d;
}

LambdaDecision hold_or_cool_lambda(double lambda, bool have_previous, double rms, double rms_previous,
                                   double lambda_min) {
  LambdaDecision d;
  d.lambda = lambda;
  d.restart = false;
  if (!have_previous) return d;
  if (!(std::abs(rms - rms_previous) < 2.0e-3) || !(lambda > lambda_min)) return d;
  d.lambda = std::max(lambda_min, lambda / 10.0);
  d.restart = true;
  return d;
}

// ModEM LBFGS.f90 Wolfe-2 cooling: divide lambda by 10 when relative objective drop < 0.002 * 0.3.
LambdaDecision hold_or_cool_objective(double lambda, bool have_previous, double phi, double phi_previous,
                                       double lambda_min) {
  LambdaDecision d;
  d.lambda = lambda;
  d.restart = false;
  if (!have_previous || !(phi > 0.0) || !(lambda > lambda_min)) return d;
  const double rel = (phi_previous - phi) / phi;
  if (!(rel < 2.0e-3 * 0.3)) return d;
  d.lambda = std::max(lambda_min, lambda / 10.0);
  d.restart = true;
  return d;
}

LambdaDecision cool_on_frozen_model(double lambda, bool model_stopped, double rms, double lambda_min) {
  LambdaDecision d;
  d.lambda = lambda;
  d.restart = false;
  (void)rms;
  if (!model_stopped || !(lambda > lambda_min)) return d;
  d.lambda = std::max(lambda_min, lambda / 10.0);
  d.restart = true;
  return d;
}

LambdaDecision apply_search_cool(const Control& control, double lambda, bool have_previous, double rms,
                                 double rms_previous, double phi, double phi_previous) {
  if (control.lambda_hold) return LambdaDecision{lambda, false};
  const double lambda_min = control.lambda_min > 0.0 ? control.lambda_min : 1.0e-4;
  if (control.lambda_cool || control.algorithm == "modem")
    return hold_or_cool_lambda(lambda, have_previous, rms, rms_previous, lambda_min);
  if (control.algorithm == "lbfgs")
    return hold_or_cool_objective(lambda, have_previous, phi, phi_previous, lambda_min);
  return LambdaDecision{lambda, false};
}

LambdaDecision apply_frozen_cool(const Control& control, double lambda, bool model_stopped, double rms) {
  if (control.lambda_hold) return LambdaDecision{lambda, false};
  const double lambda_min = control.lambda_min > 0.0 ? control.lambda_min : 1.0e-4;
  if (control.lambda_cool || control.algorithm != "rodi")
    return cool_on_frozen_model(lambda, model_stopped, rms, lambda_min);
  return LambdaDecision{lambda, false};
}

// Plateau: 3 consecutive |dRMS| < 0.002, or 6-step range < 0.015 with net drop < 0.003.
// 0.003 net-drop threshold separates oscillation (~0 net) from slow polishing (~0.008 over 6 steps).
bool rms_plateau(const double* recent, int n) {
  if (n < 4 || recent == nullptr) return false;
  bool flat = true;
  for (int k = n - 3; k < n; ++k) {
    if (!(std::abs(recent[k] - recent[k - 1]) < 2.0e-3)) {
      flat = false;
      break;
    }
  }
  if (!flat && n >= 6) {
    double mn = recent[n - 6];
    double mx = mn;
    for (int k = n - 6; k < n; ++k) {
      mn = std::min(mn, recent[k]);
      mx = std::max(mx, recent[k]);
    }
    const double net = recent[n - 6] - recent[n - 1];
    flat = (mx - mn) < 1.5e-2 && net < 3.0e-3;
  }
  return flat;
}

DeltaRmsDecision delta_rms_action(double lambda, double rms_at_lambda, const double* recent, int n,
                                  double lambda_min, double cool_rel, bool until_min, double cool_div) {
  DeltaRmsDecision d;
  d.lambda = lambda;
  d.restart = false;
  d.stop = false;
  if (!rms_plateau(recent, n)) return d;
  const double div = cool_div > 1.0 ? cool_div : 10.0;
  if (until_min && lambda > lambda_min) {
    d.lambda = std::max(lambda_min, lambda / div);
    d.restart = true;
    return d;
  }
  const double now = recent[n - 1];
  const double rel = rms_at_lambda > 0.0 ? (rms_at_lambda - now) / rms_at_lambda : 0.0;
  const double gate = cool_rel > 0.0 ? cool_rel : 0.05;
  // This lambda reduced RMS past threshold (or over-regularized and raised RMS): cool by 10.
  // Stalled after negligible gain: stop rather than cooling further.
  if (lambda > lambda_min && (rel >= gate || rel < 0.0)) {
    d.lambda = std::max(lambda_min, lambda / div);
    d.restart = true;
    return d;
  }
  d.stop = true;
  return d;
}

Am0Decision am0_action(double rms_at_ref, const double* recent, int n) {
  Am0Decision d;
  if (!rms_plateau(recent, n)) return d;
  const double now = recent[n - 1];
  const double rel = rms_at_ref > 0.0 ? (rms_at_ref - now) / rms_at_ref : 0.0;
  if (rel >= 0.05) {
    d.anchor = true;
    return d;
  }
  d.stop = true;
  return d;
}

StepWatch watch_model_change(int run, bool have_previous, double max_abs_dlog10) {
  StepWatch w;
  w.run = run;
  w.stop = false;
  if (!have_previous) return w;
  if (max_abs_dlog10 < 0.01) {
    w.run = run + 1;
    w.stop = w.run >= 3;
  } else {
    w.run = 0;
  }
  return w;
}

}  // namespace inv2d
