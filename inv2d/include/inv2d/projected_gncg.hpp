// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include <algorithm>
#include <cmath>
#include <functional>
#include <numeric>
#include <vector>

namespace inv2d {

struct ProjectedGNDirection {
  std::vector<double> step;
  int products = 0;
  double relative_residual = 0.;
  double predicted_reduction = 0.;
  bool stopped_by_cost = false;
};

// SimPEG ProjectedGNCG: preconditioned CG on the free variables, followed by
// a scaled inward gradient on releasable bounds. Projection of the actual
// displacement belongs to the line search and must be repeated at each alpha.
template<class Normal, class Inverse>
ProjectedGNDirection projected_gncg_direction(const std::vector<double>& point,
    const std::vector<double>& gradient, double lower, double upper,
    const Normal& normal, const Inverse& inverse,
    const std::function<bool(double)>& stop_after_reduction = {}) {
  using Vector = std::vector<double>;
  const auto n = point.size();
  const auto dot = [](const Vector& a, const Vector& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
  };
  ProjectedGNDirection out;
  out.step.assign(n, 0.);
  Vector residual(n), release(n);
  double max_release = 0.;
  for (std::size_t i = 0; i < n; ++i) {
    if (point[i] > lower && point[i] < upper) residual[i] = -gradient[i];
    else if ((point[i] <= lower && gradient[i] < 0.) || (point[i] >= upper && gradient[i] > 0.)) {
      release[i] = -gradient[i];
      max_release = std::max(max_release, std::abs(release[i]));
    }
  }
  const double initial = dot(residual, residual);
  Vector direction, z;
  double previous = 0., rr = initial;
  constexpr double tolerance = .1; // Same benchmark policy as the archived SimPEG solver.
  constexpr int max_products = 10;
  while (rr > tolerance*tolerance*initial && out.products < max_products) {
    inverse(residual, z);
    for (std::size_t i = 0; i < n; ++i)
      if (point[i] <= lower || point[i] >= upper) z[i] = 0.;
    const double rz = dot(residual, z);
    if (!(rz > 0.) || !std::isfinite(rz)) break;
    if (direction.empty()) direction = z;
    else for (std::size_t i = 0; i < n; ++i) direction[i] = z[i] + (rz/previous)*direction[i];
    previous = rz;
    const Vector image = normal(direction);
    ++out.products;
    const double curvature = dot(direction, image);
    if (!(curvature > 0.) || !std::isfinite(curvature)) break;
    const double alpha = rz/curvature;
    for (std::size_t i = 0; i < n; ++i) {
      out.step[i] += alpha*direction[i];
      if (point[i] > lower && point[i] < upper) residual[i] -= alpha*image[i];
    }
    rr = dot(residual, residual);
    out.predicted_reduction += .5*alpha*rz;
    if (rr > tolerance*tolerance*initial && stop_after_reduction &&
        stop_after_reduction(out.predicted_reduction)) {
      out.stopped_by_cost = true;
      break;
    }
  }
  out.relative_residual = initial > 0. ? std::sqrt(rr/initial) : 0.;
  if (max_release > 0.) {
    double max_step = 0.;
    for (double v : out.step) max_step = std::max(max_step, std::abs(v));
    for (std::size_t i = 0; i < n; ++i)
      out.step[i] += .01*max_step*(release[i]/max_release);
  }
  if (!std::isfinite(out.relative_residual) || !(dot(out.step, gradient) < 0.))
    out.step.clear(); // The caller can still take a projected descent step.
  return out;
}
} // namespace inv2d
