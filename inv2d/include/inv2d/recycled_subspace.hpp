// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once
#include "inv2d/coarse_joint_step.hpp"
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace inv2d {
// Stores displacements between accepted models and their corresponding weighted full-band response differences.
// Past differences give secant approximations while the current direction uses exact JVP; cleared on cooling/branch jumps.
class RecycledSubspace {
  using Vector = std::vector<double>;
  struct Column {
    Vector direction, image;
  };
  std::deque<Column> history_;
  Vector previous_model_, previous_residual_;
  double previous_lambda_ = -1.;
  std::size_t capacity_;

  static double dot(const Vector& a, const Vector& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.);
  }
 public:
  explicit RecycledSubspace(std::size_t capacity) : capacity_(capacity) {}
  std::size_t size() const { return history_.size(); }
  // Full nonlinear trial rejected local approximation; keep base point so next real difference can be recycled.
  void reject_trial() { history_.clear(); }

  void observe(const Vector& point, const Vector& residual, double lambda,
               const std::vector<std::pair<std::size_t, double>>& phase_half_periods) {
    if (lambda != previous_lambda_ || point.size()!=previous_model_.size() ||
        residual.size()!=previous_residual_.size()) {
      history_.clear();
    } else if (point != previous_model_) {
      Column secant{point, residual};
      for (std::size_t i=0; i<point.size(); ++i) secant.direction[i]-=previous_model_[i];
      for (std::size_t i=0; i<residual.size(); ++i) secant.image[i]-=previous_residual_[i];
      const bool crossed = std::any_of(phase_half_periods.begin(), phase_half_periods.end(),
          [&](const auto& row) { return std::abs(secant.image.at(row.first))>=row.second; });
      if (crossed) history_.clear();
      else {
        history_.push_front(std::move(secant));
        if (history_.size()>capacity_) history_.pop_back();
      }
    }
    previous_model_=point;
    previous_residual_=residual;
    previous_lambda_=lambda;
  }

  template<class Tangent, class Penalty>
  Vector step(const Vector& gradient, Vector direction, const Vector& lower, const Vector& upper,
              double lambda, Tangent tangent, Penalty penalty) const {
    const int n=gradient.size();
    for (int i=0; i<n; ++i) direction[i]=std::max(lower[i], std::min(upper[i], direction[i]));
    if (!(dot(gradient,direction)<0.)) return {};
    std::vector<Column> basis;
    auto append = [&](Column v) {
      const double initial=dot(v.direction,v.direction);
      // Transforms model and response columns together, dropping numerically dependent older secants.
      for (int pass=0; pass<2; ++pass) for (const auto& q : basis) {
        const double alpha=dot(v.direction,q.direction);
        for (int i=0; i<n; ++i) v.direction[i]-=alpha*q.direction[i];
        for (std::size_t j=0; j<v.image.size(); ++j) v.image[j]-=alpha*q.image[j];
      }
      const double norm2=dot(v.direction,v.direction);
      if (!(norm2>std::numeric_limits<double>::epsilon()*initial)) return;
      const double norm=std::sqrt(norm2);
      for (double& x:v.direction) x/=norm;
      for (double& x:v.image) x/=norm;
      basis.push_back(std::move(v));
    };
    auto image=tangent(direction);
    append({std::move(direction),std::move(image)});
    for (const auto& old:history_) append(old);
    const int k=basis.size();
    if (!k) return {};
    Eigen::MatrixXd V(n,k), K(k,k);
    Eigen::VectorXd g(k);
    for (int j=0; j<k; ++j) {
      const auto& q=basis[j];
      V.col(j)=Eigen::Map<const Eigen::VectorXd>(q.direction.data(),n);
      g[j]=dot(gradient,q.direction);
      Vector h;
      penalty(q.direction,h);
      for (int i=0; i<=j; ++i)
        K(i,j)=K(j,i)=2.*dot(basis[i].image,q.image)+lambda*dot(basis[i].direction,h);
    }
    const auto weights=bounded_coarse_minimum(K,g,V,
        Eigen::Map<const Eigen::VectorXd>(lower.data(),n),Eigen::Map<const Eigen::VectorXd>(upper.data(),n));
    if (!weights.size()) return {};
    const Eigen::VectorXd delta=V*weights;
    Vector result(delta.data(),delta.data()+n);
    for (int i=0; i<n; ++i) result[i]=std::max(lower[i],std::min(upper[i],result[i]));
    return dot(gradient,result)<0. ? result : Vector{};
  }
};
}
