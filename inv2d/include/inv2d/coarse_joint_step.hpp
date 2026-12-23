// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include <Eigen/Core>
#include <vector>

namespace inv2d {
// Physical displacement tolerance of the reduced active-set solver.
constexpr double coarse_qp_box_tolerance = 1e-9;
std::vector<int> coarse_frequency_bands(const std::vector<double>& frequencies);

// Minimize g'a + a'Ka/2 in the subspace, with bounds on the actual nodal update.
// Zero is feasible. An empty answer signals numerical failure.
Eigen::VectorXd bounded_coarse_minimum(const Eigen::MatrixXd& K, const Eigen::VectorXd& g,
    const Eigen::MatrixXd& V, const Eigen::VectorXd& lower, const Eigen::VectorXd& upper);

// Eliminate only the amplitudes whose prior-Hessian images were supplied.
// The remaining quadratic and its gradient use the same symmetric operator.
class CoarseAmplitudeProfile {
 public:
  void add(const std::vector<double>& direction, const std::vector<double>& h_direction);
  void subtract(const std::vector<double>& point, std::vector<double>& h_point) const;
 private:
  std::vector<std::vector<double>> modes_, images_;
};
}
