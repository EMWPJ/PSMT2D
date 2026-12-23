// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/datum.hpp"
#include <cmath>
#include <vector>
namespace inv2d {
inline double huber_loss_scalar(double r, double delta) {
  const double ar = std::abs(r);
  return (delta > 0.0 && ar > delta) ? (2.0 * delta * ar - delta * delta) : (r * r);
}
double data_term(const std::vector<Datum>& data, const std::vector<double>& predicted);
double rms(const std::vector<Datum>& data, const std::vector<double>& predicted);
}
