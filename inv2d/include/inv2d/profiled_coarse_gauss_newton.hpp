// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once

#include "inv2d/arc_qcqp.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace inv2d {

// Analytically eliminates uniform drift via Schur complement; H*1 contains only the mass integral.
class ProfiledBackground {
 public:
  explicit ProfiledBackground(const std::vector<double>& column)
      : column_(column), mass_(std::accumulate(column.begin(), column.end(), 0.)) {
    if (!(mass_ > 0.) || !std::isfinite(mass_))
      throw std::invalid_argument("invalid regularization integral for uniform background");
  }

  const std::vector<double>& column() const { return column_; }

  std::vector<double> center(std::vector<double> point) const {
    const double background = std::inner_product(column_.begin(), column_.end(), point.begin(), 0.) / mass_;
    for (double& entry : point) entry -= background;
    return point;
  }

  double inverse_scale(double lambda, const std::vector<double>& diagonal,
                       const std::vector<double>& inverse_column) const {
    // With K = lambda*H + D, compute the Schur complement directly from K*1 to avoid cancellation.
    const double denominator = std::inner_product(diagonal.begin(), diagonal.end(),
                                                  inverse_column.begin(), 0.);
    if (!(denominator > 0.) || !std::isfinite(denominator))
      throw std::runtime_error("invalid Schur complement for uniform background");
    return lambda / denominator;
  }

  void correct_metric_solution(const std::vector<double>& inverse_column, double scale,
                               std::vector<double>& solution) const {
    const double coefficient = scale * std::inner_product(column_.begin(), column_.end(),
                                                           solution.begin(), 0.);
    for (std::size_t i = 0; i < solution.size(); ++i)
      solution[i] += coefficient * inverse_column[i];
  }

 private:
  std::vector<double> column_;
  double mass_;
};

// Keeps band endpoints and alternates adjacent frequencies; average of two complementary passes is exact.
inline std::vector<int> paired_frequency_weights(std::size_t count, bool complement) {
  std::vector<int> weights(count, 0);
  if (weights.empty()) return weights;
  weights.front() = weights.back() = 1;
  for (std::size_t i = 1; i + 1 < count; i += 2) {
    if (i + 2 < count) weights[i + std::size_t(complement)] = 2;
    else weights[i] = 1;
  }
  return weights;
}

struct CoarseCorrection {
  std::vector<double> delta;
  double predicted_reduction = 0.;
  double ray_reduction = 0.;
};

enum class CoarseRayPolicy { RequirePlaneGain, KeepProjectedRay };

// Takes a step along the clipped L-BFGS direction, then preconditions the GN residual.
// Solves the 2D bounded quadratic subproblem in the plane spanned by both directions.
template<class Normal, class Curvature, class Inverse>
CoarseCorrection correct_coarse_direction(const std::vector<double>& gradient, std::vector<double> direction,
    const std::vector<double>& lower, const std::vector<double>& upper,
    Normal normal, Curvature curvature, Inverse inverse,
    CoarseRayPolicy policy = CoarseRayPolicy::RequirePlaneGain) {
  const auto inner = [](const auto& a, const auto& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
  };
  CoarseCorrection result;
  for (std::size_t i = 0; i < direction.size(); ++i)
    direction[i] = std::max(lower[i], std::min(upper[i], direction[i]));
  const double gp = inner(gradient, direction);
  if (!(gp < 0.)) return result;
  const auto hp = normal(direction);
  const double kpp = inner(direction, hp);
  if (!(kpp > 0.) || !std::isfinite(kpp)) return result;
  double cap = std::numeric_limits<double>::infinity();
  for (std::size_t i = 0; i < direction.size(); ++i) {
    if (direction[i] > 0.) cap = std::min(cap, upper[i] / direction[i]);
    if (direction[i] < 0.) cap = std::min(cap, lower[i] / direction[i]);
  }
  const double alpha = std::min(-gp / kpp, cap);
  if (alpha < 0. || !std::isfinite(alpha)) return result;
  std::vector<double> residual(direction.size());
  for (std::size_t i = 0; i < direction.size(); ++i) {
    const double update = alpha * direction[i];
    residual[i] = -(gradient[i] + alpha * hp[i]);
    if ((update <= lower[i] && residual[i] < 0.) || (update >= upper[i] && residual[i] > 0.))
      residual[i] = 0.;
  }
  result.ray_reduction = -alpha * (gp + .5 * alpha * kpp);
  const bool keep_ray = policy == CoarseRayPolicy::KeepProjectedRay;
  if (keep_ray) {
    if (!(result.ray_reduction > 0.) || !std::isfinite(result.ray_reduction)) return {};
    result.predicted_reduction = result.ray_reduction;
    result.delta = direction;
    for (size_t i = 0; i < direction.size(); ++i)
      result.delta[i] = std::max(lower[i], std::min(upper[i], alpha * direction[i]));
    // A stationarity residual at roundoff supplies no independent Krylov column.
    const double roundoff = 64. * std::numeric_limits<double>::epsilon();
    if (inner(residual, residual) <= roundoff * roundoff *
        (inner(gradient, gradient) + alpha * alpha * inner(hp, hp))) return result;
  }
  auto z = inverse(residual);
  if (keep_ray) {
    // A coupled inverse can regenerate outward components even after the
    // covector was restricted. Project the *model displacement* at the ray
    // minimizer before forming its span with the original direction.
    for (size_t i = 0; i < z.size(); ++i) {
      const double tolerance = 8. * std::numeric_limits<double>::epsilon() *
                               std::max({1., std::abs(lower[i]), std::abs(upper[i])});
      if ((result.delta[i] <= lower[i] + tolerance && z[i] < 0.) ||
          (result.delta[i] >= upper[i] - tolerance && z[i] > 0.)) z[i] = 0.;
    }
  }
  const double pp = inner(direction, direction);
  const double projection = inner(z, direction) / pp;
  const double zz = inner(z, z);
  for (std::size_t i = 0; i < direction.size(); ++i) z[i] -= projection * direction[i];
  const double independent = inner(z, z);
  if (!(independent > std::numeric_limits<double>::epsilon() * zz)) return result;
  const double scale = std::sqrt(pp / independent);
  for (double& value : z) value *= scale;
  const double kpz = inner(z, hp);
  const double kzz = curvature(z);
  const double gz = inner(gradient, z);
  ArcQCQP problem;
  problem.K = {{kpp, kpz, kpz, kzz}};
  problem.b = {{gp, gz}};
  problem.box_a.reserve(2 * direction.size());
  problem.box_b.reserve(2 * direction.size());
  for (std::size_t i = 0; i < direction.size(); ++i) {
    problem.box_a.push_back({{direction[i], z[i]}});
    problem.box_b.push_back(upper[i]);
    problem.box_a.push_back({{-direction[i], -z[i]}});
    problem.box_b.push_back(-lower[i]);
  }
  const auto step = solve_arc_qcqp(problem);
  if (!step.success) return result;
  const double a = step.y[0], b = step.y[1];
  const double predicted = -(a * gp + b * gz + .5 * (a * a * kpp + 2. * a * b * kpz + b * b * kzz));
  const double tolerance = 64. * std::numeric_limits<double>::epsilon() * result.ray_reduction;
  if (!(predicted > result.ray_reduction + tolerance)) return result;
  result.predicted_reduction = predicted;
  result.delta.resize(direction.size());
  for (std::size_t i = 0; i < direction.size(); ++i) {
    const double value = a * direction[i] + b * z[i];
    result.delta[i] = keep_ray ? std::max(lower[i], std::min(upper[i], value)) : value;
  }
  return result;
}

}  // namespace inv2d
