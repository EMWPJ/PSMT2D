// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/mesh.hpp"
#include <vector>
namespace inv2d {
// One-ring inverse-distance weighted linear least-squares nodal gradients (minimum-norm if rank-deficient).
void vertex_gradients(const Mesh& mesh, const std::vector<double>& m,
                      std::vector<double>& gy, std::vector<double>& gz);
// Sparse entries of d(gy, gz)/dm; nodal gradients are linear in nodal values m.
struct GradientColumn {
  int index;
  double dgy, dgz;
};
void gradient_jacobian(const Mesh& mesh, std::vector<std::vector<GradientColumn>>& rows);
}
