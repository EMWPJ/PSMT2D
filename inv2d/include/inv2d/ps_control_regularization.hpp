// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/ps_control.hpp"
#include "inv2d/hessian.hpp"
#include <memory>
namespace inv2d {
// The same physical PS H1 functional as PSRegularization::Squared, on the
// full control space. No coefficient-neighbor surrogate or new scale.
class PSControlH1 {
 public:
  PSControlH1(const PSControlBasis&,double length,double weight_y=1,double weight_z=1);
  double unit_shift_energy() const;
  void hessian(ModelHessian&) const;
  // Prior may be any field in this same basis. Outputs change only on success.
  void evaluate(const std::vector<double>& c,const std::vector<double>& prior,
                double& phi,std::vector<double>& gradient) const;
 private:
  struct Data;
  std::shared_ptr<const Data> data_;
};
}
