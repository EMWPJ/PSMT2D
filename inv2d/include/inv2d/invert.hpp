// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/control.hpp"
#include <string>
namespace inv2d {
struct LambdaDecision {
  double lambda = 0;
  bool restart = false;
};
// Sets lambda = phi_d / phi_m when phi_m > 0, else lambda0; restarts if relative change > 1%.
LambdaDecision choose_lambda(double phi_d, double phi_m, double previous, bool have_previous, double lambda0);
// ModEM-style NLCG cooling: hold lambda during search; divide by 10 and restart when |dRMS| < 0.002.
// Never cools below lambda_min (default 1e-4) or before a previous step exists.
LambdaDecision hold_or_cool_lambda(double lambda, bool have_previous, double rms, double rms_previous,
                                   double lambda_min = 1.0e-4);

struct StepWatch {
  int run = 0;
  bool stop = false;
};
// Stops after 3 consecutive steps with max |dlog10(rho)| < 0.01.
StepWatch watch_model_change(int run, bool have_previous, double max_abs_dlog10);
// When model step freezes with lambda > lambda_min, divide lambda by 10 and restart.
// At lambda <= lambda_min, keep lambda unchanged so the caller stops on frozen step.
LambdaDecision cool_on_frozen_model(double lambda, bool model_stopped, double rms, double lambda_min = 1.0e-4);
// Returns unchanged when lambda_hold is true; otherwise applies search-phase cooling.
LambdaDecision apply_search_cool(const Control& control, double lambda, bool have_previous, double rms,
                                 double rms_previous, double phi, double phi_previous);
// Does not cool on frozen model steps when lambda_hold is true.
LambdaDecision apply_frozen_cool(const Control& control, double lambda, bool model_stopped, double rms);

struct DeltaRmsDecision {
  double lambda = 0;
  bool restart = false;
  bool stop = false;
};
// recent holds RMS history at the current lambda (oldest to newest); cleared on lambda change.
// Plateau: 3 steps with |dRMS| < 0.002, or 6-step range < 0.015 with net drop < 0.003.
bool rms_plateau(const double* recent, int n);
// On plateau with lambda > lambda_min: cool if relative drop >= cool_rel or RMS increased;
// otherwise stop. With until_min=true, always cool while lambda > lambda_min (defaults: 1e-4, 0.05).
DeltaRmsDecision delta_rms_action(double lambda, double rms_at_lambda, const double* recent, int n,
                                  double lambda_min = 1.0e-4, double cool_rel = 0.05, bool until_min = false,
                                  double cool_div = 10.0);

struct Am0Decision {
  bool anchor = false;
  bool stop = false;
};
// recent holds RMS history at the current reference model; uses the same plateau detector.
// If relative drop >= 5% since last reference update, update reference to current model at fixed lambda.
// Stop without updating reference if plateau occurs with < 5% drop.
Am0Decision am0_action(double rms_at_ref, const double* recent, int n);

struct InvertStatus {
  int code = 0;
  std::string message;
  double rms = 0;
  int iterations = 0;
  std::string stop;
};
// Reads control file, mesh, and data and runs inversion (0 = ok, 1 = bad input, 2 = solver error).
// On success, writes model.mesh, predicted.dat, rms.txt, and iteration.txt even if RMS >= 1.
int invert_control(const std::string& control_path, const std::string& lib_path, InvertStatus& status);
}
