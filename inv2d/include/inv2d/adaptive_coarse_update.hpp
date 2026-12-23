// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

#pragma once

#include "inv2d/coarse_joint_step.hpp"
#include "inv2d/regional_coarse_basis.hpp"
#include <Eigen/Householder>
#include <Eigen/QR>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <stdexcept>

namespace inv2d {
struct ProtectedRegionalUpdate {
  bool enabled=false;
  // Measured in units of current whitened squared data misfit, matching subproblem and step scales.
  double minimum_conditional_gain=0.;
  // When non-negative, tests whether zero contrast inside the same physical box still explains the data.
  double profile_data_target=-1.;
};

struct AdaptiveCoarseUpdate {
  std::vector<double> delta;
  double predicted_reduction=0.;
  double conditional_gain=0.;
  double profile_free=std::numeric_limits<double>::quiet_NaN();
  double profile_zero=std::numeric_limits<double>::quiet_NaN();
  std::vector<double> profile_free_step,profile_zero_step;
  size_t released=std::numeric_limits<size_t>::max();
  size_t detail_candidate=std::numeric_limits<size_t>::max();
  int band_columns=0;
  int tangent_columns=0;
  std::function<std::pair<std::vector<double>,bool>()> retry;
};

namespace adaptive_coarse_detail {
using Vector=std::vector<double>;
using Columns=std::vector<Vector>;
using regional_basis_detail::inner;

// Jv dictionary on a fixed model/factorization. Linear combinations reuse cached responses; only new
// independent components call the tangent operator. Lifetime is one outer iteration.
template<class Tangent>
class TangentCache {
 public:
  TangentCache(Tangent& action,size_t observations) : action_(action), observations_(observations) {}
  Vector image(Vector v) {
    Vector result(observations_,0.);
    const double original=inner(v,v);
    for (int pass=0; pass<2; ++pass) {
      for (size_t j=0; j<inputs_.size(); ++j) {
        const double a=inner(v,inputs_[j]);
        for (size_t i=0; i<v.size(); ++i) v[i]-=a*inputs_[j][i];
        for (size_t i=0; i<result.size(); ++i) result[i]+=a*images_[j][i];
      }
    }
    const double length2=inner(v,v);
    if (regional_basis_detail::independent(length2,original)) {
      const double length=std::sqrt(length2);
      for (double& value : v) value/=length;
      Vector image=action_(v);
      if (image.size()!=observations_) throw std::invalid_argument("coarse tangent shape");
      for (size_t i=0;i<result.size();++i) result[i]+=length*image[i];
      inputs_.push_back(std::move(v));
      images_.push_back(std::move(image));
    }
    return result;
  }
  int calls() const { return static_cast<int>(inputs_.size()); }
 private:
  Tangent& action_;
  size_t observations_;
  Columns inputs_,images_;
};

struct Minimum {
  Vector delta;
  double predicted=0.;
  double last_coefficient=0.;
};

// Caches the reduced quadratic model and coordinate map. Shrinking the trust region re-solves the
// bound-constrained subproblem, allowing the step to bend along active box bounds.
struct ReducedQuadratic {
  using Map=Eigen::Map<const Eigen::VectorXd>;
  Eigen::MatrixXd directions,curvature;
  Eigen::VectorXd slopes;

  ReducedQuadratic(const Columns& columns,const Columns& responses,const Columns& products,
                   const Vector& gradient,double lambda)
      : directions(gradient.size(),columns.size()),curvature(columns.size(),columns.size()),
        slopes(columns.size()) {
    for(int i=0;i<slopes.size();++i) {
      directions.col(i)=Map(columns[i].data(),gradient.size());
      slopes[i]=inner(columns[i],gradient);
      for(int j=0;j<=i;++j)
        curvature(i,j)=curvature(j,i)=2.*inner(responses[i],responses[j])+lambda*inner(columns[i],products[j]);
    }
  }

  Minimum minimize(const Vector& lower,const Vector& upper,int k) const {
    Minimum result;
    if(!k) return result;
    auto K=curvature.topLeftCorner(k,k);
    auto g=slopes.head(k);
    auto V=directions.leftCols(k);
    const Eigen::VectorXd coeff=bounded_coarse_minimum(K,g,V,Map(lower.data(),lower.size()),
                                                       Map(upper.data(),upper.size()));
    if(coeff.size()!=k) return result;
    const double decrease=-coeff.dot(g+.5*K*coeff);
    if(!(decrease>0.) || !std::isfinite(decrease)) return result;
    Eigen::VectorXd projected=V*coeff;
    result.delta.assign(projected.data(),projected.data()+projected.size());
    result.predicted=decrease;
    result.last_coefficient=coeff[k-1];
    return result;
  }
};

// Compares minimum linearized misfit within the same box; bounds may prevent background compensation.
// Input directions and responses correspond 1-to-1; orthonormalization applies simultaneously to J images.
using DataGainAtBounds=std::function<double(const Vector&,const Vector&)>;

struct ContrastCosts {
  double free=std::numeric_limits<double>::quiet_NaN();
  double fixed=std::numeric_limits<double>::quiet_NaN();
  Vector free_step,fixed_step;
};

// Compares two subproblems in the same search space: the restricted problem fixes regional contrast to zero,
// while other modes compensate freely. Finds a feasible starting point then minimizes in the nullspace.
inline auto fixed_contrast_profile(const Columns& directions,const Columns& images,
    const Vector& residual,const Vector& contrast,double current) {
  using Eigen::MatrixXd;
  using Eigen::VectorXd;
  using Map=Eigen::Map<const VectorXd>;
  const auto n=contrast.size(), p=directions.size();
  MatrixXd V(n,p), J(residual.size(),p);
  for(size_t i=0;i<p;++i) {
    V.col(i)=Map(directions[i].data(),n);
    J.col(i)=Map(images[i].data(),residual.size());
  }
  VectorXd r=Map(residual.data(),residual.size());
  VectorXd a=V.transpose()*Map(contrast.data(),n);
  return [V=std::move(V),J=std::move(J),r=std::move(r),a=std::move(a),current]
      (const Vector& lower,const Vector& upper) {
    ContrastCosts out;
    if(!a.size() || !regional_basis_detail::independent(a.squaredNorm(),0.)) return out;
    const Map lo(lower.data(),lower.size()), hi(upper.data(),upper.size());
    const auto min_data=[](const MatrixXd& directions,const MatrixXd& images,const VectorXd& base,
                           const VectorXd& lo,const VectorXd& hi,const VectorXd& offset,Vector& step) {
      if(!images.cols() || images.isZero(0.)) {
        step.assign(offset.data(),offset.data()+offset.size());
        return base.squaredNorm();
      }
      const VectorXd c=bounded_coarse_minimum(images.transpose()*images,images.transpose()*base,
                                               directions,lo,hi);
      if(c.size()!=images.cols()) return std::numeric_limits<double>::quiet_NaN();
      const VectorXd delta=offset+directions*c;
      step.assign(delta.data(),delta.data()+delta.size());
      return (base+images*c).squaredNorm();
    };
    out.free=min_data(V,J,r,lo,hi,VectorXd::Zero(V.rows()),out.free_step);
    VectorXd seed=VectorXd::Zero(a.size());
    if(current!=0.) seed=bounded_coarse_minimum(a*a.transpose(),current*a,V,lo,hi);
    if(seed.size()!=a.size() || std::abs(current+a.dot(seed))>1e-8*(1.+std::abs(current))) return out;
    const VectorXd shift=V*seed;
    if((shift-hi).maxCoeff()>coarse_qp_box_tolerance || (lo-shift).maxCoeff()>coarse_qp_box_tolerance)
      return out;
    MatrixXd axis=a;
    const MatrixXd Q=axis.householderQr().householderQ()*MatrixXd::Identity(a.size(),a.size());
    const auto null=Q.rightCols(a.size()-1);
    out.fixed=min_data(V*null,J*null,r+J*seed,(lo-shift).cwiseMin(0.),(hi-shift).cwiseMax(0.),shift,out.fixed_step);
    return out;
  };
}

inline DataGainAtBounds profiled_data_gain(const Columns& nuisance,const Columns& images,
    const Vector& detail,const Vector& j_detail,const Vector& residual) {
  using Map=Eigen::Map<const Eigen::VectorXd>;
  Columns v_basis,j_basis;
  auto add=[&](Vector u,Vector j) {
    const double original=inner(u,u);
    for(int pass=0;pass<2;++pass) {
      for(size_t k=0;k<v_basis.size();++k) {
        const double c=inner(u,v_basis[k]);
        for(size_t i=0;i<u.size();++i)u[i]-=c*v_basis[k][i];
        for(size_t i=0;i<j.size();++i)j[i]-=c*j_basis[k][i];
      }
    }
    const double norm2=inner(u,u);
    if(!regional_basis_detail::independent(norm2,original))return false;
    const double scale=1./std::sqrt(norm2);
    for(double& x:u)x*=scale;
    for(double& x:j)x*=scale;
    v_basis.push_back(std::move(u));j_basis.push_back(std::move(j));
    return true;
  };
  for(size_t i=0;i<nuisance.size();++i)add(nuisance[i],images[i]);
  const int base=static_cast<int>(v_basis.size());
  if(!add(detail,j_detail))return [](const Vector&,const Vector&) {return 0.;};
  const int count=base+1;
  Eigen::MatrixXd V(detail.size(),count),J(residual.size(),count);
  for(int i=0;i<count;++i) {
    V.col(i)=Map(v_basis[i].data(),detail.size());
    J.col(i)=Map(j_basis[i].data(),residual.size());
  }
  Eigen::MatrixXd H=2.*J.transpose()*J;
  Eigen::VectorXd g=2.*J.transpose()*Map(residual.data(),residual.size());
  return [V=std::move(V),H=std::move(H),g=std::move(g),base,count](const Vector& lower,const Vector& upper) {
    const auto reduction=[&](int k) {
      if(!k || g.head(k).isZero(0.))return 0.;
      const auto coefficients=bounded_coarse_minimum(H.topLeftCorner(k,k),g.head(k),V.leftCols(k),
                                        Map(lower.data(),lower.size()),Map(upper.data(),upper.size()));
      if(coefficients.size()!=k)return std::numeric_limits<double>::quiet_NaN();
      return -coefficients.dot(g.head(k)+.5*H.topLeftCorner(k,k)*coefficients);
    };
    const double gain=reduction(count)-reduction(base);
    return std::isfinite(gain)?std::max(0.,gain):0.;
  };
}

inline double bounded_data_gain(const Columns& nuisance,const Columns& images,
    const Vector& detail,const Vector& j_detail,const Vector& residual,
    const Vector& lower,const Vector& upper) {
  return profiled_data_gain(nuisance,images,detail,j_detail,residual)(lower,upper);
}

inline bool uses_improving_detail(const Minimum& trial,const Minimum& base) {
  const double roundoff=64.*std::numeric_limits<double>::epsilon();
  return trial.predicted>base.predicted*(1.+roundoff) &&
         std::abs(trial.last_coefficient)>roundoff*std::sqrt(inner(trial.delta,trial.delta));
}
}  // namespace adaptive_coarse_detail

// gradient / data_gradient correspond to full / data objectives; tangent and residual share the same
// data-error and sqrt(frequency) weights. model_product is the unscaled local model Hessian action.
template<class Tangent,class ModelProduct,class Inverse>
AdaptiveCoarseUpdate adaptive_coarse_update(const std::vector<double>& gradient,
    const std::vector<double>& data_gradient,const std::vector<double>& current_minus_prior,
    const std::vector<double>& lbfgs,const std::vector<double>& pilot,
    const std::vector<std::vector<double>>& band_covectors,const std::vector<double>& lower,
    const std::vector<double>& upper,const std::vector<double>& weighted_residual,
    const RegionalCoarseBasis* regions,const std::vector<size_t>& active,double lambda,
    Tangent tangent,ModelProduct model_product,Inverse inverse,bool allow_detail=true,size_t detail_offset=0,
    ProtectedRegionalUpdate protection={}) {
  using namespace adaptive_coarse_detail;
  const auto n=gradient.size();
  if(!n || data_gradient.size()!=n || current_minus_prior.size()!=n || lbfgs.size()!=n ||
     lower.size()!=n || upper.size()!=n || (!pilot.empty() && pilot.size()!=n) ||
     !std::isfinite(lambda) || lambda<0. || weighted_residual.empty() ||
     !std::isfinite(protection.minimum_conditional_gain) || protection.minimum_conditional_gain<0. ||
     !std::isfinite(protection.profile_data_target))
    throw std::invalid_argument("adaptive coarse update dimensions");
  AdaptiveCoarseUpdate out;
  Columns directions, responses, h_columns;
  TangentCache<Tangent> cache(tangent,weighted_residual.size());
  auto append=[&](Vector v) {
    if(v.size()!=n) throw std::invalid_argument("coarse direction size");
    const double initial=inner(v,v);
    regional_basis_detail::remove_span(v,directions);
    const double norm2=inner(v,v);
    if(!regional_basis_detail::independent(norm2,initial)) return false;
    const double norm=std::sqrt(norm2);
    for(double& value:v) value/=norm;
    Vector h=model_product(v);
    if(h.size()!=n) throw std::invalid_argument("coarse model Hessian shape");
    h_columns.push_back(std::move(h));
    responses.push_back(cache.image(v));
    directions.push_back(std::move(v));
    return true;
  };
  const auto restrict_direction=[&](const Vector& v){return regions && !protection.enabled ? regions->project_step(v,active) : v;};
  Vector feasible_ray=lbfgs;
  for(size_t i=0;i<n;++i) feasible_ray[i]=std::max(lower[i],std::min(upper[i],lbfgs[i]));
  append(restrict_direction(feasible_ray));
  if(!pilot.empty()) append(restrict_direction(pilot));
  if(regions && !protection.enabled) {
    append(regions->amplitude_direction(data_gradient));
    auto reset=regions->project_step(current_minus_prior,active);
    for(size_t i=0;i<n;++i) reset[i]-=current_minus_prior[i];
    // Ignore projection roundoff when the model already lies in the released subspace.
    if(regional_basis_detail::independent(inner(reset,reset),inner(current_minus_prior,current_minus_prior)))
      append(std::move(reset));
  }
  for(const auto& covector:band_covectors) {
    if(covector.size()!=n) throw std::invalid_argument("coarse band covector size");
    if(append(restrict_direction(inverse(covector)))) ++out.band_columns;
  }
  if(regions && protection.enabled && allow_detail) {
    // Explicitly compensate all broad-scale amplitudes and released details while preserving feasible rays.
    for(size_t i=0;i<regions->background_count();++i)append(regions->direction(i));
    for(size_t i:active)append(regions->direction(i));
  }
  const int base_size=static_cast<int>(directions.size());
  size_t independent_detail=std::numeric_limits<size_t>::max();
  DataGainAtBounds retry_gain;
  const double data_scale=inner(weighted_residual,weighted_residual);
  const bool test_amplitude=protection.profile_data_target>=0.;
  const auto qualified=[data_scale,protection](double gain) {
    return regional_basis_detail::independent(gain,data_scale) &&
           (!protection.enabled || gain>protection.minimum_conditional_gain);
  };
  if(regions && allow_detail) {
    auto list=regions->shortlist(data_gradient,active,regions->size());
    if(!list.empty()) {
      // Project out searched directions first, then all refittable regional amplitudes and trends,
      // including directions not individually entered into the current joint QP.
      Columns nuisance_directions=directions;
      Columns nuisance_images=responses;
      auto profile=[&](size_t i) {
        auto v=regions->direction(i);
        nuisance_images.push_back(cache.image(v));
        nuisance_directions.push_back(std::move(v));
      };
      if (!protection.enabled) {
        for(size_t i=0;i<regions->background_count();++i)profile(i);
        for(size_t i:active)profile(i);
      }
      const size_t candidate=list[detail_offset%list.size()];
      Vector detail=regions->direction(candidate);
      const auto response=cache.image(detail);
      DataGainAtBounds gain_at;
      if(test_amplitude) {
        nuisance_directions.push_back(detail);
        nuisance_images.push_back(response);
        const auto contrast=regions->contrast(candidate);
        const auto costs=fixed_contrast_profile(nuisance_directions,nuisance_images,
              weighted_residual,contrast,inner(contrast,current_minus_prior));
        auto profile=costs(lower,upper);
        out.profile_free=profile.free;
        out.profile_zero=profile.fixed;
        out.profile_free_step=std::move(profile.free_step);
        out.profile_zero_step=std::move(profile.fixed_step);
        gain_at=[costs,target=protection.profile_data_target](const Vector& lo,const Vector& hi) {
          const auto result=costs(lo,hi);
          return result.free<=target && std::isfinite(result.fixed)
              ? std::max(0.,result.fixed-target) : 0.;
        };
        out.conditional_gain=profile.free<=protection.profile_data_target && std::isfinite(profile.fixed)
            ? std::max(0.,profile.fixed-protection.profile_data_target) : 0.;
      } else {
        gain_at=profiled_data_gain(nuisance_directions,nuisance_images,detail,response,weighted_residual);
        out.conditional_gain=gain_at(lower,upper);
      }
      if(qualified(out.conditional_gain) && append(std::move(detail))) {
        independent_detail=candidate;
        if(protection.enabled)retry_gain=std::move(gain_at);
      }
    }
  }
  out.detail_candidate=independent_detail;
  ReducedQuadratic problem(directions,responses,h_columns,gradient,lambda);
  Minimum best=problem.minimize(lower,upper,base_size);
  if(independent_detail!=std::numeric_limits<size_t>::max()) {
    Minimum trial=problem.minimize(lower,upper,base_size+1);
    if(uses_improving_detail(trial,best)) {
      best=std::move(trial);
      out.released=independent_detail;
    }
  }
  if(!best.delta.empty()) {
    const bool has_detail=independent_detail!=std::numeric_limits<size_t>::max();
    out.retry=[problem=std::move(problem),retry_gain=std::move(retry_gain),qualified,
               lower,upper,base_size,has_detail]() {
      Vector lo=lower,hi=upper;
      for(double& x:lo) x=std::max(x,-.5);
      for(double& x:hi) x=std::min(x,.5);
      auto base=problem.minimize(lo,hi,base_size);
      if(has_detail && (!retry_gain || qualified(retry_gain(lo,hi)))) {
        auto trial=problem.minimize(lo,hi,base_size+1);
        if(uses_improving_detail(trial,base)) return std::make_pair(std::move(trial.delta),true);
      }
      return std::make_pair(std::move(base.delta),false);
    };
  }
  out.delta=std::move(best.delta);
  out.predicted_reduction=best.predicted;
  out.tangent_columns=cache.calls();
  return out;
}
}  // namespace inv2d
