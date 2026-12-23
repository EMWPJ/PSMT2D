// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include <algorithm>
#include <cmath>
namespace inv2d {
// Project each component independently along a log-resistivity step.
inline double projected_box_step(double value, double direction, double step, double lower, double upper) {
  return std::max(lower, std::min(upper, std::fma(step, direction, value)));
}
double y_from_rho(double rho, double rho_min, double rho_max);
double rho_from_y(double y, double rho_min, double rho_max);
// d(log10 rho)/dy, consistent with rho_stable and the sigma chain rule.
double dm_dy(double y, double rho, double rho_min, double rho_max);
}
