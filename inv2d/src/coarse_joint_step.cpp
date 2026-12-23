// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/coarse_joint_step.hpp"
#include <Eigen/Cholesky>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace inv2d {
std::vector<int> coarse_frequency_bands(const std::vector<double>& frequencies) {
  if (frequencies.empty()) return {};
  if (!std::is_sorted(frequencies.begin(), frequencies.end()) ||
      !(frequencies.front()>0.) || !std::isfinite(frequencies.back()))
    throw std::invalid_argument("invalid frequencies for coarse bands");
  std::vector<int> bands(frequencies.size());
  if (frequencies.front()==frequencies.back()) return bands;
  const double middle=.5*(std::log(frequencies.front())+std::log(frequencies.back()));
  for (size_t i=0;i<bands.size();++i) bands[i]=std::log(frequencies[i])>=middle;
  return bands;
}

Eigen::VectorXd bounded_coarse_minimum(const Eigen::MatrixXd& K, const Eigen::VectorXd& g,
    const Eigen::MatrixXd& V, const Eigen::VectorXd& lower, const Eigen::VectorXd& upper) {
  using Eigen::MatrixXd;
  using Eigen::VectorXd;
  const int k=g.size(), n=V.rows();
  if (!k || K.rows()!=k || K.cols()!=k || V.cols()!=k || lower.size()!=n || upper.size()!=n ||
      !K.allFinite() || !g.allFinite() || !V.allFinite() || !lower.allFinite() || !upper.allFinite() ||
      (lower.array()>0.).any() || (upper.array()<0.).any()) return {};
  MatrixXd faces(2*n,k);
  faces.topRows(n)=V;
  faces.bottomRows(n)=-V;
  VectorXd limits(2*n);
  limits << upper,-lower;
  // Equilibrate the physical columns. Numerical regularization is relative
  // to the reduced curvature and does not change the model objective.
  const double maxdiag=K.diagonal().maxCoeff();
  if (!(maxdiag>0.)) return {};
  const MatrixXd normalized=K/maxdiag;
  const VectorXd scales=normalized.diagonal().cwiseMax(std::numeric_limits<double>::epsilon()).cwiseSqrt().cwiseInverse();
  faces=faces*scales.asDiagonal();
  MatrixXd h=scales.asDiagonal()*normalized*scales.asDiagonal();
  h.diagonal().array()+=64.*std::numeric_limits<double>::epsilon();
  Eigen::LLT<MatrixXd> factor(h);
  if (factor.info()!=Eigen::Success) return {};
  VectorXd x=VectorXd::Zero(k);
  const VectorXd free=factor.solve(-(scales.asDiagonal()*(g/maxdiag)));
  std::vector<int> active;
  for (int iteration=0;iteration<16*(k+1)*(k+1);++iteration) {
    MatrixXd A(active.size(),k);
    for (size_t j=0;j<active.size();++j) A.row(j)=faces.row(active[j]);
    VectorXd d=free-x, dual;
    if (!active.empty()) {
      const MatrixXd invAT=factor.solve(A.transpose());
      const MatrixXd normal=A*invAT;
      dual=normal.completeOrthogonalDecomposition().solve(A*d);
      d-=invAT*dual;
    }
    if (d.norm()<=1e-10*(1.+free.norm())) {
      Eigen::Index j=0;
      if (active.empty() || dual.minCoeff(&j)>=-1e-10*(1.+dual.norm())) {
        const VectorXd result=scales.asDiagonal()*x;
        const VectorXd delta=V*result;
        if ((delta-upper).maxCoeff()>coarse_qp_box_tolerance ||
            (lower-delta).maxCoeff()>coarse_qp_box_tolerance) return {};
        return result;
      }
      active.erase(active.begin()+j);
      continue;
    }
    const VectorXd movement=faces*d, slack=limits-faces*x;
    double fraction=1.;
    int hit=-1;
    for (int i=0;i<2*n;++i) {
      if (movement[i]<=1e-13*(1.+std::abs(limits[i])) ||
          std::find(active.begin(),active.end(),i)!=active.end()) continue;
      const double t=std::max(0.,slack[i])/movement[i];
      if (t<fraction) { fraction=t; hit=i; }
    }
    x+=fraction*d;
    if (hit>=0) active.push_back(hit);
  }
  return {};
}

void CoarseAmplitudeProfile::add(const std::vector<double>& direction,const std::vector<double>& h_direction) {
  if (direction.size()!=h_direction.size() || (!modes_.empty() && direction.size()!=modes_.front().size()))
    throw std::invalid_argument("coarse amplitude shape");
  auto v=direction, h=h_direction;
  const auto dot=[](const auto& a,const auto& b){return std::inner_product(a.begin(),a.end(),b.begin(),0.);};
  const double scale=dot(v,h);
  for (int pass=0;pass<2;++pass) for (size_t j=0;j<modes_.size();++j) {
    const double alpha=dot(v,images_[j]);
    for (size_t i=0;i<h.size();++i) {v[i]-=alpha*modes_[j][i]; h[i]-=alpha*images_[j][i];}
  }
  const double energy=dot(v,h);
  if (!(energy>std::max(0.,scale)*1e-12)) return;
  for (size_t i=0;i<h.size();++i) {v[i]/=std::sqrt(energy); h[i]/=std::sqrt(energy);}
  modes_.push_back(std::move(v)); images_.push_back(std::move(h));
}

void CoarseAmplitudeProfile::subtract(const std::vector<double>& point,std::vector<double>& h_point) const {
  for (const auto& image:images_) {
    if (image.size()!=point.size() || h_point.size()!=point.size()) throw std::invalid_argument("coarse amplitude size");
    const double a=std::inner_product(point.begin(),point.end(),image.begin(),0.);
    for (size_t i=0;i<point.size();++i) h_point[i]-=a*image[i];
  }
}
}
