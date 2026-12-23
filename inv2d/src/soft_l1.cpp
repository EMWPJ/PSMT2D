// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/soft_l1.hpp"
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
namespace inv2d {
namespace {
bool positive_finite(double x) { return x > 0.0 && std::isfinite(x); }
void finite_result(double x) {
  if (!std::isfinite(x)) throw std::overflow_error("Soft-L1 numeric overflow");
}
}
void assemble_anchored_soft_l1(const Mesh& mesh, const std::vector<double>& m,
                               const std::vector<double>& prior, double length_m,
                               double weight_y, double weight_z, double& phi,
                               std::vector<double>& grad, ModelHessian& hessian) {
  if (!positive_finite(length_m) || !positive_finite(weight_y) || !positive_finite(weight_z))
    throw std::invalid_argument("Soft-L1 length and directional weights must be positive finite numbers");
  const size_t size = mesh.y.size();
  if (size > static_cast<size_t>(std::numeric_limits<int>::max()) || mesh.z.size() != size ||
      m.size() != size || prior.size() != size || mesh.tri.size() % 3 != 0)
    throw std::invalid_argument("Soft-L1 size mismatch");
  std::vector<double> delta(size);
  for (size_t i = 0; i < size; ++i) {
    if (!std::isfinite(mesh.y[i]) || !std::isfinite(mesh.z[i]) ||
        !std::isfinite(m[i]) || !std::isfinite(prior[i]))
      throw std::invalid_argument("Soft-L1 input is non-finite");
    delta[i] = m[i] - prior[i];
    finite_result(delta[i]);
  }
  const int n = static_cast<int>(size);
  const double inv_length = 1.0 / length_m;
  const double inv_l2 = inv_length * inv_length;
  finite_result(inv_l2);
  phi = 0.0;
  grad.assign(size, 0.0);
  std::map<std::pair<int, int>, double> entries;
  for (size_t t = 0; t < mesh.tri.size(); t += 3) {
    int id[3] = {mesh.tri[t], mesh.tri[t + 1], mesh.tri[t + 2]};
    for (int a = 0; a < 3; ++a)
      if (id[a] < 0 || id[a] >= n) throw std::invalid_argument("Soft-L1 invalid node index");
    const double y[3] = {mesh.y[id[0]], mesh.y[id[1]], mesh.y[id[2]]};
    const double z[3] = {mesh.z[id[0]], mesh.z[id[1]], mesh.z[id[2]]};
    const double twice = (y[1] - y[0]) * (z[2] - z[0]) - (y[2] - y[0]) * (z[1] - z[0]);
    if (twice == 0.0 || !std::isfinite(twice))
      throw std::invalid_argument("Soft-L1 degenerate or unrepresentable triangle");
    const double area = 0.5 * std::abs(twice);
    if (!(area > 0.0)) throw std::invalid_argument("Soft-L1 degenerate triangle");
    const double dny[3] = {(z[1] - z[2]) / twice, (z[2] - z[0]) / twice, (z[0] - z[1]) / twice};
    const double dnz[3] = {(y[2] - y[1]) / twice, (y[0] - y[2]) / twice, (y[1] - y[0]) / twice};
    double by[3], bz[3], gy = 0.0, gz = 0.0, sum = 0.0, sumsq = 0.0;
    for (int a = 0; a < 3; ++a) {
      by[a] = length_m * weight_y * dny[a];
      bz[a] = length_m * weight_z * dnz[a];
      finite_result(by[a]); finite_result(bz[a]);
      const double d = delta[id[a]];
      gy += by[a] * d; gz += bz[a] * d;
      sum += d; sumsq += d * d;
    }
    finite_result(gy); finite_result(gz);
    // Consistent P1 mass M = (A/12)(I + 1*1^T), evaluating delta^T M delta via sum of squares.
    const double mass_factor = area * inv_l2 / 12.0;
    phi += mass_factor * (sumsq + sum * sum);
    const double r = std::hypot(gy, gz);
    const double s = std::hypot(1.0, r);
    // Rationalized form for r < 1 avoids catastrophic cancellation in sqrt(1 + r^2) - 1.
    const double loss = r < 1.0 ? 2.0 * r * (r / (s + 1.0)) : 2.0 * (s - 1.0);
    const double scale = area * inv_l2;
    phi += scale * loss;
    const double inv_s = 1.0 / s;
    const double uy = r > 0.0 ? gy / r : 1.0;
    const double uz = r > 0.0 ? gz / r : 0.0;
    // W = I/s - g g^T / s^3 with parallel eigenvalue 1/s^3 and orthogonal eigenvalue 1/s.
    // Form W as a sum of positive outer products to avoid subtracting large numbers.
    const double root_perp = std::sqrt(inv_s);
    const double root_parallel = root_perp * inv_s;
    double parallel[3], perpendicular[3];
    for (int a = 0; a < 3; ++a) {
      parallel[a] = root_parallel * (uy * by[a] + uz * bz[a]);
      perpendicular[a] = root_perp * (-uz * by[a] + uy * bz[a]);
      grad[id[a]] += 2.0 * mass_factor * (sum + delta[id[a]]) +
                     2.0 * scale * (by[a] * (gy * inv_s) + bz[a] * (gz * inv_s));
    }
    for (int a = 0; a < 3; ++a) for (int b = 0; b < 3; ++b) {
      const double mass = 2.0 * mass_factor * (a == b ? 2.0 : 1.0);
      const double curved = 2.0 * scale * (parallel[a] * parallel[b] + perpendicular[a] * perpendicular[b]);
      const double value = mass + curved;
      finite_result(value);
      entries[std::make_pair(id[a], id[b])] += value;
    }
  }
  finite_result(phi);
  for (double g : grad) finite_result(g);
  hessian.n = n;
  hessian.row_ptr.assign(size + 1, 0);
  for (const auto& entry : entries) ++hessian.row_ptr[entry.first.first + 1];
  for (int i = 0; i < n; ++i) hessian.row_ptr[i + 1] += hessian.row_ptr[i];
  hessian.col.clear(); hessian.value.clear();
  hessian.col.reserve(entries.size()); hessian.value.reserve(entries.size());
  for (const auto& entry : entries) {
    finite_result(entry.second);
    hessian.col.push_back(entry.first.second); hessian.value.push_back(entry.second);
  }
}
}
