// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once

#include "inv2d/coarse_joint_step.hpp"
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace inv2d {

// The images must correspond to the actual two supplied displacements, after
// any projection at bounds. The local data Hessian for ||r||^2 is 2 J^T J.
template<class ModelProduct>
std::vector<double> joint_coarse_startup_step(const std::vector<double>& gradient,
    const std::vector<double>& lower,const std::vector<double>& upper,
    const std::vector<double>& ordinary,const std::vector<double>& gn,
    const std::vector<double>& j_ordinary,const std::vector<double>& j_gn,
    double lambda,ModelProduct model_product) {
  using Eigen::MatrixXd;
  using Eigen::VectorXd;
  using View=Eigen::Map<const VectorXd>;
  const auto n=gradient.size(), nd=j_ordinary.size();
  if (!n || !nd || lower.size()!=n || upper.size()!=n || ordinary.size()!=n || gn.size()!=n ||
      j_gn.size()!=nd || !(lambda>=0.) || !std::isfinite(lambda)) return {};
  const View lo(lower.data(),n), hi(upper.data(),n), grad(gradient.data(),n);
  if (!lo.allFinite() || !hi.allFinite() || !grad.allFinite() ||
      (lo.array()>0.).any() || (hi.array()<0.).any()) return {};

  MatrixXd v(n,2), hv(n,2), j(nd,2);
  const std::vector<double>* dirs[]={&ordinary,&gn};
  const std::vector<double>* images[]={&j_ordinary,&j_gn};
  for (int b=0;b<2;++b) {
    v.col(b)=View(dirs[b]->data(),n);
    j.col(b)=View(images[b]->data(),nd);
    if (!v.col(b).allFinite() || !j.col(b).allFinite()) return {};
    if (lambda>0.) {
      std::vector<double> hm;
      model_product(*dirs[b],hm);
      if (hm.size()!=n) return {};
      hv.col(b)=View(hm.data(),n);
    } else hv.col(b).setZero();
  }
  MatrixXd k=2.*j.transpose()*j;
  const MatrixXd reg=v.transpose()*hv;
  k+=.5*lambda*(reg+reg.transpose());
  const VectorXd g=v.transpose()*grad;
  if (!k.allFinite() || !g.allFinite()) return {};

  // Keep the best individual ray if rank loss or active-set tolerances
  // prevent the plane solver from improving that attainable prediction.
  VectorXd best;
  double best_change=0.;
  auto consider=[&](const VectorXd& coeff) {
    if (coeff.size()!=2 || !coeff.allFinite()) return;
    VectorXd step=v*coeff;
    const double tol=64.*std::numeric_limits<double>::epsilon()*
        std::max(1.,step.cwiseAbs().maxCoeff());
    if (!step.allFinite() || (lo-step).maxCoeff()>tol || (step-hi).maxCoeff()>tol) return;
    const double change=g.dot(coeff)+.5*coeff.dot(k*coeff);
    if (change<best_change) {
      best_change=change;
      best=step.cwiseMax(lo).cwiseMin(hi);
    }
  };
  for (int b=0;b<2;++b) {
    if (!(k(b,b)>0.)) continue;
    double amin=-std::numeric_limits<double>::infinity(), amax=-amin;
    for (size_t i=0;i<n;++i) {
      const double d=v(i,b);
      if (!d) continue;
      const double a=lo(i)/d, z=hi(i)/d;
      amin=std::max(amin,std::min(a,z));
      amax=std::min(amax,std::max(a,z));
    }
    VectorXd coeff=VectorXd::Zero(2);
    coeff[b]=std::max(amin,std::min(amax,-g[b]/k(b,b)));
    consider(coeff);
  }
  consider(bounded_coarse_minimum(k,g,v,lo,hi));
  if (!best.size()) return {};
  return {best.data(),best.data()+best.size()};
}

} // namespace inv2d
