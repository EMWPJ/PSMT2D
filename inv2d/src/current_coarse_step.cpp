// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#include "inv2d/current_coarse_step.hpp"
#include "inv2d/adaptive_coarse_update.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>

namespace inv2d {

namespace {
using Vector = std::vector<double>;
void require_product(const Vector& v, std::size_t n) {
  if (v.size() != n || !std::all_of(v.begin(), v.end(), [](double x) { return std::isfinite(x); }))
    throw std::runtime_error("current coarse step: nonfinite product or inconsistent dimensions");
}
}

bool current_coarse_detail::clip_qp_roundoff(Vector& step, const Vector& lower, const Vector& upper) {
  if (step.size() != lower.size() || step.size() != upper.size()) return false;
  for (std::size_t i = 0; i < step.size(); ++i) {
    const double v = step[i];
    if (!std::isfinite(v) || lower[i]-v > coarse_qp_box_tolerance ||
        v-upper[i] > coarse_qp_box_tolerance) return false;
    step[i] = std::max(lower[i],std::min(upper[i],v));
  }
  return true;
}

Vector closest_discrepancy_step(const std::vector<Vector>& basis, const std::vector<Vector>& images,
    const std::vector<Vector>& metric_images, const Vector& residual,
    const Vector& lower, const Vector& upper, double target, const Vector* model_gradient,
    Vector* unresolved_residual, double* regularization_weight) {
  if (unresolved_residual) unresolved_residual->clear();
  if (regularization_weight) *regularization_weight=0.;
  using Eigen::MatrixXd;
  using Eigen::VectorXd;
  using Map=Eigen::Map<const VectorXd>;
  const auto n=lower.size(), k=basis.size();
  if (k!=images.size() || k!=metric_images.size() || n!=upper.size() || !std::isfinite(target) || target<0.)
    throw std::invalid_argument("invalid bounded discrepancy problem");
  const Map r(residual.data(),residual.size()), lo(lower.data(),n), hi(upper.data(),n);
  if (model_gradient) require_product(*model_gradient,n);
  if (!k || (!model_gradient && r.squaredNorm()<=target)) return {};
  MatrixXd V(n,k), J(r.size(),k), M(n,k);
  for (size_t i=0;i<k;++i) {
    require_product(basis[i],n);
    require_product(images[i],residual.size());
    require_product(metric_images[i],n);
    V.col(i)=Map(basis[i].data(),n);
    J.col(i)=Map(images[i].data(),r.size());
    M.col(i)=Map(metric_images[i].data(),n);
  }
  MatrixXd gram=J.transpose()*J, metric=V.transpose()*M;
  metric=((metric+metric.transpose())*.5).eval();
  const double data_scale=gram.diagonal().maxCoeff(), model_scale=metric.diagonal().maxCoeff();
  if (!(model_scale>0.)) return {};
  const VectorXd linear = model_gradient ? VectorXd(V.transpose()*Map(model_gradient->data(),n)/model_scale) : VectorXd::Zero(k);
  metric/=model_scale;
  if (!(data_scale>0.)) {
    if (!model_gradient || r.squaredNorm()>target) return {};
    const VectorXd a=bounded_coarse_minimum(metric,linear,V,lo,hi);
    if (!a.size()) return {};
    const VectorXd movement=V*a;
    Vector step(movement.data(),movement.data()+n);
    return current_coarse_detail::clip_qp_roundoff(step,lower,upper) ? step : Vector{};
  }
  const VectorXd g=J.transpose()*r/data_scale;
  gram/=data_scale;
  auto solve=[&](double weight) {
    return bounded_coarse_minimum((1.-weight)*metric+weight*gram,(1.-weight)*linear+weight*g,V,lo,hi);
  };
  auto feasible=[&](const VectorXd& a) {
    return a.size()==static_cast<Eigen::Index>(k) && (r+J*a).squaredNorm()<=target;
  };
  VectorXd best;
  if (model_gradient) best=solve(0.);
  const bool unconstrained_feasible=feasible(best);
  if (!unconstrained_feasible) {
    best=solve(1.);
    if (!feasible(best)) {
      if (unresolved_residual && best.size()==static_cast<Eigen::Index>(k)) {
        const VectorXd remaining=r+J*best;
        unresolved_residual->assign(remaining.data(), remaining.data()+remaining.size());
      }
      return {};
    }
  }
  // Monotone root search for data weight within the fixed linearized subproblem (no forward calls).
  double left=0., right=1.;
  for (int i=0;!unconstrained_feasible && i<48;++i) {
    const double mid=(left+right)*.5;
    auto trial=solve(mid);
    if (trial.size()!=best.size()) return {};
    if (feasible(trial)) {right=mid; best=std::move(trial);}
    else left=mid;
  }
  const VectorXd physical=V*best;
  Vector step(physical.data(),physical.data()+n);
  if (!current_coarse_detail::clip_qp_roundoff(step,lower,upper)) return {};
  if (regularization_weight && !unconstrained_feasible)
    *regularization_weight=2.*(data_scale/model_scale)*((1.-right)/right);
  return step;
}

CoarseCorrection current_coarse_step(const std::vector<double>& gradient,
    std::vector<double> direction, const std::vector<double>& lower,
    const std::vector<double>& upper, const CurrentCoarseProduct& normal,
    const CurrentCoarseCurvature& curvature, const CurrentCoarseProduct& inverse) {
  const auto n = gradient.size();
  if (direction.size() != n || lower.size() != n || upper.size() != n)
    throw std::invalid_argument("current coarse step: inconsistent model dimensions");
  for (size_t i = 0; i < n; ++i) {
    if (!std::isfinite(gradient[i]) || !std::isfinite(direction[i]) ||
        !std::isfinite(lower[i]) || !std::isfinite(upper[i]) || lower[i] > 0. || upper[i] < 0.)
      throw std::invalid_argument("current coarse step: invalid starting gradient, direction or bounds");
  }
  const auto checked = [n](const CurrentCoarseProduct& action, const std::vector<double>& value) {
    auto out = action(value);
    require_product(out, n);
    return out;
  };
  return correct_coarse_direction(gradient, std::move(direction), lower, upper,
      [&](const auto& v){ return checked(normal, v); }, curvature,
      [&](const auto& v){ return checked(inverse, v); }, CoarseRayPolicy::KeepProjectedRay);
}

CoarseCorrection current_krylov_step(const Vector& gradient, Vector direction, const Vector& lower,
    const Vector& upper, double lambda, const CurrentCoarseProduct& tangent,
    const CurrentCoarseProduct& adjoint, const CurrentCoarseProduct& model_product,
    const CurrentCoarseProduct& inverse) {
  using regional_basis_detail::inner;
  if (!(lambda >= 0.) || !std::isfinite(lambda))
    throw std::invalid_argument("current Krylov step: invalid lambda");
  const auto n = gradient.size();
  adaptive_coarse_detail::Columns columns, images, products;
  auto append = [&](const Vector& v) {
    auto image = tangent(v);
    if (image.empty()) throw std::runtime_error("current Krylov step: empty data tangent");
    require_product(image, images.empty() ? image.size() : images.front().size());
    auto h = model_product(v);
    require_product(h, n);
    columns.push_back(v);
    images.push_back(std::move(image));
    products.push_back(std::move(h));
  };
  auto normal = [&](const Vector& v) {
    append(v);
    auto h = adjoint(images.back());
    require_product(h, n);
    for (std::size_t i = 0; i < n; ++i) h[i] = 2.*h[i] + lambda*products.back()[i];
    return h;
  };
  auto curvature = [&](const Vector& v) {
    append(v);
    return 2.*inner(images.back(),images.back()) + lambda*inner(v,products.back());
  };
  auto plane = current_coarse_step(gradient, std::move(direction), lower, upper,
                                   normal, curvature, inverse);
  if (columns.size() != 2 || plane.delta.empty() || plane.predicted_reduction <= plane.ray_reduction)
    return plane;

  // The first plane stores two Euclidean-orthogonal, equally scaled columns.
  // Reconstruct its accepted quadratic step in that basis to reuse Jd and Hd.
  const double a = inner(plane.delta, columns[0]) / inner(columns[0], columns[0]);
  const double b = inner(plane.delta, columns[1]) / inner(columns[1], columns[1]);
  Vector jd(images[0].size());
  for (std::size_t i = 0; i < jd.size(); ++i) jd[i] = a*images[0][i] + b*images[1][i];
  auto residual = adjoint(jd);
  require_product(residual, n);
  auto restrict_to_face = [&](Vector& v) {
    for (std::size_t i = 0; i < n; ++i) {
      const double tol = 8.*std::numeric_limits<double>::epsilon() *
                         std::max({1., std::abs(lower[i]), std::abs(upper[i])});
      if ((plane.delta[i] <= lower[i] + tol && v[i] < 0.) ||
          (plane.delta[i] >= upper[i] - tol && v[i] > 0.)) v[i] = 0.;
    }
  };
  for (std::size_t i = 0; i < n; ++i)
    residual[i] = -(gradient[i] + 2.*residual[i] + lambda*(a*products[0][i] + b*products[1][i]));
  restrict_to_face(residual);
  const double roundoff = 64.*std::numeric_limits<double>::epsilon();
  if (inner(residual,residual) <= roundoff*roundoff*inner(gradient,gradient)) return plane;
  auto z = inverse(residual);
  require_product(z, n);
  restrict_to_face(z);
  const double original_norm = inner(z,z);
  for (int pass = 0; pass < 2; ++pass)
    for (const auto& v : columns) {
      const double c = inner(v,z)/inner(v,v);
      for (std::size_t i = 0; i < n; ++i) z[i] -= c*v[i];
    }
  const double norm2 = inner(z,z);
  if (!(norm2 > std::numeric_limits<double>::epsilon()*original_norm)) return plane;
  const double scale = std::sqrt(inner(columns[0], columns[0])/norm2);
  for (auto& value : z) value *= scale;
  append(z);
  const adaptive_coarse_detail::ReducedQuadratic problem(columns, images, products, gradient, lambda);
  auto enriched = problem.minimize(lower, upper, 3);
  if (!(enriched.predicted > plane.predicted_reduction*(1.+roundoff))) return plane;
  if (!current_coarse_detail::clip_qp_roundoff(enriched.delta,lower,upper)) return plane;
  if (!(inner(gradient,enriched.delta) < 0.)) return plane;
  plane.delta = std::move(enriched.delta);
  plane.predicted_reduction = enriched.predicted;
  return plane;
}

}  // namespace inv2d
