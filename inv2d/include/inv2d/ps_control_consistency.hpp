// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/ps_control_regularization.hpp"
#include <memory>
namespace inv2d {
// Optional physical H1 plus exact parent value-gradient consistency, with
// fixed coefficient one. For u=m-prior, C=integral |grad u-grad I1(u)|^2.
// I1 uses the PS vertex values (the mean of each three controls), never WLS.
// Independent controls remain free. No default production behavior changes.
class PSControlH1Consistency {
 public:
  PSControlH1Consistency(const PSControlBasis&,double length,
                         double weight_y=1,double weight_z=1);
  double unit_shift_energy() const;
  void hessian(ModelHessian&) const;
  // Same general-prior semantics and transactional outputs as PSControlH1.
  void evaluate(const std::vector<double>&c,const std::vector<double>&prior,
                double&phi,std::vector<double>&gradient) const;
 private:
  struct Data;
  std::shared_ptr<const Data> data_;
};
}
