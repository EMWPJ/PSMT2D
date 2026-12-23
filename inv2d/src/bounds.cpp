// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/bounds.hpp"
#include <cmath>
namespace inv2d {
double y_from_rho(double rho, double rho_min, double rho_max) {
  if (!(rho > rho_min)) return -60.0;
  if (!(rho < rho_max)) return 60.0;
  return std::log((rho - rho_min) / (rho_max - rho));
}
double rho_from_y(double y, double rho_min, double rho_max) {
  // Clamp |y| to 60 to prevent exp(y) overflow; beyond 60 resistivity is already at the bound.
  if (!(y > -60.0)) return rho_min;
  if (!(y < 60.0)) return rho_max;
  const double e = std::exp(y < 0.0 ? y : -y);
  const double s = y < 0.0 ? e / (1.0 + e) : 1.0 / (1.0 + e);
  return rho_min + (rho_max - rho_min) * s;
}
double dm_dy(double y, double rho, double rho_min, double rho_max) {
  const double a = std::exp(-std::abs(y));
  const double drho = (rho_max - rho_min) * a / ((1.0 + a) * (1.0 + a));
  return drho / (rho * std::log(10.0));
}
}
