// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/mesh.hpp"
#include <array>
#include <memory>
#include <vector>
namespace inv2d {
// Parent-vertex-major controls: parameter index 3*id[k]+q.
// grad_s/grad_t are physical covectors, never microtriangle edge vectors.
struct PSControlPatch {
  int parent;
  int id[3];
  double area;
  std::array<double,2> origin, grad_s, grad_t;
  std::array<std::array<double,9>,6> polynomial;
};
class PSControlBasis {
 public:
  explicit PSControlBasis(const Mesh&);
  int vertex_count() const;
  int parameter_count() const;
  const Mesh& mesh() const;
  const std::vector<PSControlPatch>& patches() const;
  const std::vector<double>& radii() const;
  std::vector<double> lift(const std::vector<double>& m,
                           const std::vector<double>& gy,
                           const std::vector<double>& gz) const;
  void hermite(const std::vector<double>& c, std::vector<double>& m,
               std::vector<double>& gy, std::vector<double>& gz) const;
  // Returns parent triangle, -1 outside. A valid hint is checked first.
  int locate(double y,double z,int hint=-1) const;
  // Nine weights/derivatives correspond to the parent's mesh vertex order.
  // False outside parent; invalid arguments throw. No weight/control clipping.
  bool weights(int parent,double y,double z,std::array<double,9>& w,
               std::array<double,9>* dy=nullptr,
               std::array<double,9>* dz=nullptr) const;
 private:
  struct Data;
  std::shared_ptr<const Data> data_;
};
struct PSControlModel {
  PSControlBasis basis;
  std::vector<double> log10_rho;
};
}
