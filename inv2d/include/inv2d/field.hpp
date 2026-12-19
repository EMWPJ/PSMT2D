// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once
#include "inv2d/gradient.hpp"
#include "inv2d/mesh.hpp"
#include <memory>
#include <array>
#include <vector>
namespace inv2d {
// Powell-Sabin micro-triangle quadratic polynomial in the 9 parent element DOFs:
// q = (m0, m1, m2, gy0, gz0, gy1, gz1, gy2, gz2) in monomial basis (1, s, t, s^2, s*t, t^2).
// Exports geometry and linear basis coefficients only, independent of model values.
struct PSLocalPatch {
  int parent = -1;
  int id[3];
  double area;
  std::array<double,2> origin; // Physical PS microtriangle origin (y,z).
  std::array<double,2> ds, dt;
  std::array<std::array<double,9>,6> polynomial;
};
// C1 Powell-Sabin spline field defined by nodal values and gradients over earth triangles.
class Field {
 public:
  Field(const Mesh& mesh, const std::vector<double>& m, const std::vector<double>& gy,
        const std::vector<double>& gz);
  ~Field();
  Field(const Field&) = delete;
  Field& operator=(const Field&) = delete;
  // Evaluates the spline inside the specified triangle and writes value; returns false if outside.
  bool value_in_triangle(int tri, double y, double z, double& value) const;
  bool value_at(double y, double z, double& value) const;
  // Evaluates the 9 geometry-only Powell-Sabin basis weights (m0..2, gy0..2, gz0..2)
  // inside the specified triangle; returns false if outside.
  bool eval_partials_in_triangle(int tri, double y, double z, double dv[9]) const;
  // Accumulates scale * dv/dm into dm using the nodal gradient Jacobian jac.
  bool add_value_deriv(int tri, double y, double z, const std::vector<std::vector<GradientColumn>>& jac,
                       std::vector<double>& dm, double scale) const;
  // Inner product (dv/dm) . dm; exact transpose of add_value_deriv.
  bool directional_value(int tri, double y, double z, const std::vector<std::vector<GradientColumn>>& jac,
                         const std::vector<double>& dm, double& out) const;
  double roughness(double length_m, double weight_y, double weight_z) const;
  std::vector<PSLocalPatch> local_patches() const;
  // Index among this parent triangle's microtriangles, or -1.
  int local_patch_at(int tri,double y,double z) const;

 private:
  struct Data;
  std::unique_ptr<Data> data_;
};
}
