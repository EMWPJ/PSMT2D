// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/model_term.hpp"
#include "inv2d/field.hpp"
#include <stdexcept>
namespace inv2d {
double model_term(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& gy,
                  const std::vector<double>& gz, double length_m, double weight_y, double weight_z) {
  if (!(length_m > 0.0)) throw std::invalid_argument("length");
  return Field(mesh, m, gy, gz).roughness(length_m, weight_y, weight_z);
}
}
