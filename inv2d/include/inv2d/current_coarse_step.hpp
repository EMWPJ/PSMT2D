// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once

#include "inv2d/profiled_coarse_gauss_newton.hpp"
#include <functional>

namespace inv2d {

using CurrentCoarseProduct = std::function<std::vector<double>(const std::vector<double>&)>;
using CurrentCoarseCurvature = std::function<double(const std::vector<double>&)>;

namespace current_coarse_detail {
// Round coordinates already certified by the reduced solver onto the
// physical box. Invalid or nonfinite coordinates invalidate the candidate.
bool clip_qp_roundoff(std::vector<double>& step, const std::vector<double>& lower,
                      const std::vector<double>& upper);
}

// All operators refer to the same accepted model and the current lambda:
// normal(p) = 2 J^T J p + lambda H p, curvature(z) = 2 ||Jz||^2 + lambda z^T H z,
// inverse(rhs) = M^{-1} rhs. The Hessian is applied to at most one vector;
// a second independent direction needs just one extra tangent, no adjoint.
CoarseCorrection current_coarse_step(const std::vector<double>& gradient,
    std::vector<double> direction, const std::vector<double>& lower,
    const std::vector<double>& upper, const CurrentCoarseProduct& normal,
    const CurrentCoarseCurvature& curvature, const CurrentCoarseProduct& inverse);

// tangent() already includes the square-root frequency weights, adjoint()
// is its transpose. model_product() supplies the unweighted PS Hessian.
// Retains both columns of the first plane; one more adjoint and tangent
// suffice to minimize the current quadratic on a three-column space.
CoarseCorrection current_krylov_step(const std::vector<double>& gradient,
    std::vector<double> direction, const std::vector<double>& lower,
    const std::vector<double>& upper, double lambda, const CurrentCoarseProduct& tangent,
    const CurrentCoarseProduct& adjoint, const CurrentCoarseProduct& model_product,
    const CurrentCoarseProduct& inverse);

// Minimizes d^T M d subject to ||r + J d||^2 <= target and nodal box bounds.
// If model gradient g is provided, minimizes g.d + 0.5 d^T M d to further reduce structure at feasible points.
// Basis and its J, M images are formed at the current iterate; empty means no correction needed or infeasible.
// When the misfit constraint is active, regularization_weight gives the equivalent penalty weight lambda.
std::vector<double> closest_discrepancy_step(const std::vector<std::vector<double>>& basis,
    const std::vector<std::vector<double>>& images, const std::vector<std::vector<double>>& metric_images,
    const std::vector<double>& residual, const std::vector<double>& lower,
    const std::vector<double>& upper, double target,
    const std::vector<double>* model_gradient = nullptr,
    std::vector<double>* unresolved_residual = nullptr,
    double* regularization_weight = nullptr);

}  // namespace inv2d
