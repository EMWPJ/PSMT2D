// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/hessian.hpp"
namespace inv2d {
// Anchored convex Soft-L1 model penalty for delta = m - prior on nodal log10(rho):
// R = int [delta^2 + 2*(sqrt(1 + |L*(w_y d_y delta, w_z d_z delta)|^2) - 1)] / L^2 dA.
// Uses exact P1 consistent mass for prior deviation and returns exact analytic gradient and PSD Hessian.
// Scaled solely by survey length L, anisotropy weights, and mesh geometry (no extra eps or beta).
// Throws invalid_argument on invalid mesh/inputs and overflow_error on numerical overflow.
void assemble_anchored_soft_l1(const Mesh& mesh, const std::vector<double>& m,
                               const std::vector<double>& prior, double length_m,
                               double weight_y, double weight_z, double& phi,
                               std::vector<double>& grad, ModelHessian& hessian);
}
