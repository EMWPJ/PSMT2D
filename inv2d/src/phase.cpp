// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/phase.hpp"
#include <cmath>
namespace inv2d {
static double wrap180(double deg) {
  double x = std::fmod(deg, 180.0);
  if (x < 0.0) x += 180.0;
  return x;
}
double fold_te(double deg) { return wrap180(deg); }
double fold_tm(double deg) {
  const double x = wrap180(deg);
  if (x == 0.0) return 0.0;
  return x - 180.0;
}
double phase_delta(double obs_deg, double pred_deg) {
  double d = std::remainder(obs_deg - pred_deg, 180.0);
  if (d <= -90.0) d += 180.0;
  else if (d > 90.0) d -= 180.0;
  return d;
}
void apply_time_factor(double& phase_deg, double& tipper_imag, bool positive) {
  if (!positive) {
    phase_deg = -phase_deg;
    tipper_imag = -tipper_imag;
  }
}
}
