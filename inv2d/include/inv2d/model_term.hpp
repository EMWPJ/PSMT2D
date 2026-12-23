// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/mesh.hpp"
#include <vector>
namespace inv2d {
// Computes model energy phi_m given nodal values and precomputed vertex_gradients.
double model_term(const Mesh& mesh, const std::vector<double>& m,
                  const std::vector<double>& gy, const std::vector<double>& gz,
                  double length_m, double weight_y, double weight_z);
}
