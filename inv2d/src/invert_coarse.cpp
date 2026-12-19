// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/invert_session_context.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/phase.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace invert_detail {

double InvertSessionContext::compute_gn_curvature(const std::vector<double>& yy,
                                                  const std::vector<double>& dir) {
  apply_y(yy);
  auto model_curv = [&]() {
    std::vector<double> vm(static_cast<size_t>(ne));
    for (int i = 0; i < ne; ++i) {
      const int id = full[static_cast<size_t>(i)];
      vm[static_cast<size_t>(i)] = dm_dy(yy[static_cast<size_t>(i)], mesh.rho[static_cast<size_t>(id)],
                                         control.rho_min, control.rho_max) *
                                  dir[static_cast<size_t>(i)];
    }
    if (!total_variation && !gradient_support && !smooth_model && !nonlinear_ps_model) deflate_linear(earth.y, earth.z, vm);
    std::vector<double> hv;
    if (nonlinear_ps_model) {
      // Callback may run at arbitrary trial points; never reuse a nonlinear Hessian from another point.
      std::vector<double> point_m(static_cast<size_t>(ne)), unused_gradient;
      for(int i=0;i<ne;++i)
        point_m[static_cast<size_t>(i)]=std::log10(mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])]);
      double unused_phi=0;
      ModelHessian point_hessian;
      if (ps_model) ps_regularizer->evaluate(point_m,prior,ps_penalty,unused_phi,unused_gradient,point_hessian);
      else assemble_anchored_soft_l1(earth,point_m,prior,survey.length_m,control.weight_y,control.weight_z,
                                    unused_phi,unused_gradient,point_hessian);
      hessian_times(point_hessian,vm,hv);
    } else hessian_times(H, vm, hv);
    return lambda * dot(vm, hv);
  };
  std::vector<Prediction> base;
  bool same = cache.valid && cache.y.size() == yy.size();
  if (same) {
    for (size_t i = 0; i < yy.size(); ++i) {
      if (yy[i] != cache.y[i]) {
        same = false;
        break;
      }
    }
  }
  if (same) base = cache.pred;
  if (base.empty()) {
    apply_y(yy);
    std::vector<double> unused;
    double phi = 0;
    std::vector<Prediction> pred;
    const int rc = run_data(yy, false, unused, phi, &pred);
    if (rc != 0) throw std::runtime_error(error.empty() ? "forward solve failed" : error);
    base = pred;
  }
  double step = 0;
  for (int i = 0; i < ne; ++i) {
    const int id = full[static_cast<size_t>(i)];
    const double chain = dm_dy(yy[static_cast<size_t>(i)], mesh.rho[static_cast<size_t>(id)], control.rho_min,
                               control.rho_max);
    step = std::max(step, std::abs(dir[static_cast<size_t>(i)] * chain));
  }
  double curv_d = 0;
  if (step > 0.0) {
    const double eps = 1.0e-3 / step;
    std::vector<double> yp = yy;
    for (size_t i = 0; i < yp.size(); ++i) yp[i] += eps * dir[i];
    apply_y(yp);
    std::vector<double> unused;
    double phi = 0;
    std::vector<Prediction> pert;
    const int rc = run_data(yp, false, unused, phi, &pert);
    apply_y(yy);
    if (rc != 0) throw std::runtime_error(error.empty() ? "forward solve failed" : error);
    for (size_t d = 0; d < data.size(); ++d) {
      double df = datum_value(pert, data[d]) - datum_value(base, data[d]);
      if (data[d].q == Quantity::PhaseTe || data[d].q == Quantity::PhaseTm) {
        if (df > 90.0) df -= 180.0;
        else if (df <= -90.0) df += 180.0;
      }
      df /= eps;
      curv_d += (df / data[d].sigma) * (df / data[d].sigma);
    }
    curv_d *= 2.0;
  }
  return curv_d + model_curv();
}

bool InvertSessionContext::configure_coarse_options(OptimizeOptions& options,
                                                    InvertStatus& status) {
if (background && (control.coarse_update=="control" || profiled_path)) {
  options.projected_startup_curvature = [this](const auto& point, const auto& direction) {
    apply_y(point);
    const auto model=continuation_model();
    std::vector<double> lifted(model.size(),0.), image, hd;
    for (int i=0;i<ne;++i) lifted[full[i]]=direction[i];
    auto& session=retained_session();
    const auto before=session.jvp_calls();
    const int rc=session.jvp(model,lifted,image,error);
    search_jvp_calls+=session.jvp_calls()-before;
    if (rc) {
      std::fprintf(stderr,"Coarse initial-step tangent fallback: %s\n",error.c_str());
      error.clear();
      return 0.;
    }
    model_product(direction,hd);
    const double result=2.*dot(image,image)+lambda*dot(direction,hd);
    std::fprintf(stderr,"projected startup directional curvature %.15g\n",result);
    return result;
  };
}
if (profiled_path) {
  options.continuation_update = [this](const auto& point,const Eval& ev) {
    using Vector=std::vector<double>;
    const double target=data.size()*control.rms_target*control.rms_target;
    const double gap=rows.back().phi_d-target;
    const double fluctuation=std::sqrt(2.*data.size())*control.rms_target*control.rms_target;
    if (!path_cooling_ready || rows.size()<3 || !(gap>fluctuation && gap<=next_path_gap))
      return ContinuationStep{};
    next_path_gap=.5*gap;
    ++path_profiles;
    apply_y(point);
    const auto at=continuation_model();
    auto& session=retained_session();
    double data_value=0.;
    Vector residual,unused;
    std::vector<Prediction> predictions;
    const auto first_forward=session.full_forward_calls();
    const int status=session.evaluate(at,false,data_value,unused,residual,predictions,error);
    data_evaluation_calls+=session.full_forward_calls()-first_forward;
    auto report_fallback = [&] {
      std::fprintf(stderr,"Coarse discrepancy continuation fallback: %s\n",error.c_str());
      error.clear();
    };
    if (status) {
      report_fallback();
      return ContinuationStep{};
    }
    Vector lower(ne),upper(ne);
    for (int i=0;i<ne;++i) {
      lower[i]=std::max(-1.,log_min-point[i]);
      upper[i]=std::min(1.,log_max-point[i]);
    }
    std::vector<Vector> basis,images,metric;
    bool tangent_failed=false;
    auto append = [&](const Vector& covector) {
      Vector axis;
      preconditioner(covector,axis);
      for (int i=0;i<ne;++i)
        if ((lower[i]==0. && axis[i]<0.) || (upper[i]==0. && axis[i]>0.)) axis[i]=0.;
      const double original=dot(axis,axis);
      regional_basis_detail::remove_span(axis,basis);
      const double length=dot(axis,axis);
      if (!regional_basis_detail::independent(length,original)) return false;
      for (double& x:axis) x/=std::sqrt(length);
      Vector lift(at.size(),0.),image,model_image;
      for (int i=0;i<ne;++i) lift[full[i]]=axis[i];
      const auto before=session.jvp_calls();
      const int tangent_status=session.jvp(at,lift,image,error);
      search_jvp_calls+=session.jvp_calls()-before;
      if (tangent_status) {
        tangent_failed=true;
        report_fallback();
        return false;
      }
      model_product(axis,model_image);
      basis.push_back(std::move(axis));
      images.push_back(std::move(image));
      metric.push_back(std::move(model_image));
      return true;
    };
    Vector axis=ev.grad_data;
    for (double& x:axis) x=-x;
    append(axis);
    if (tangent_failed) return ContinuationStep{};
    axis=ev.grad_model;
    for (double& x:axis) x=-x;
    append(axis);
    if (tangent_failed) return ContinuationStep{};
    const double desired=target+.5*(data_value-target);
    const auto budget=static_cast<std::size_t>(curvature_probe_count(ne));
    Vector step;
    double next_lambda=0.;
    while (!basis.empty()) {
      Vector unfit;
      step=closest_discrepancy_step(basis,images,metric,residual,lower,upper,desired,
                                    &ev.grad_model,&unfit,&next_lambda);
      if (!step.empty() || unfit.empty() || basis.size()>=budget) break;
      Vector raw;
      const auto before=session.adjoint_calls();
      const int adjoint_status=session.vjp(at,unfit,raw,error);
      search_adjoint_calls+=session.adjoint_calls()-before;
      if (adjoint_status) {
        report_fallback();
        return ContinuationStep{};
      }
      for (int i=0;i<ne;++i) axis[i]=-raw[full[i]];
      if (!append(axis)) break;
    }
    const double floor=std::numeric_limits<double>::epsilon()*target/phi_unit;
    if (step.empty() || !(next_lambda>=floor && next_lambda<lambda)) return ContinuationStep{};
    Vector model=point,hd;
    for (int i=0;i<ne;++i) {
      model[i]=projected_box_step(point[i],step[i],1.,log_min,log_max);
      step[i]=model[i]-point[i];
    }
    const double model_linear=dot(ev.grad_model,step);
    const double slope=dot(ev.grad_data,step)+next_lambda*model_linear;
    if (!(slope<0.)) return ContinuationStep{};
    model_product(step,hd);
    const double model_change=model_linear+.5*dot(step,hd);
    apply_y(model);
    double trial_value=0.;
    ++path_trials;
    const int rc=run_data(model,false,unused,trial_value,&predictions);
    const bool accepted=!rc && trial_value<=data_value-.5*(data_value-desired) &&
        (trial_value-data_value)+next_lambda*model_change<=1.e-4*slope;
    std::fprintf(stderr,"profiled path iter %d basis %zu lambda %.12g -> %.12g data %.12g -> %.12g predicted %.12g accepted %d\n",
                 rows.back().iter,basis.size(),lambda,next_lambda,data_value,trial_value,desired,accepted);
    if (!accepted) {
      apply_y(point);
      if (rc) report_fallback();
      return ContinuationStep{};
    }
    cache.y=model;
    cache.phi_d=trial_value;
    cache.pred=std::move(predictions);
    cache.with_gradient=false;
    cache.valid=true;
    lambda=next_lambda;
    adaptive_previous_phi=data_value+lambda*rows.back().phi_m;
    ++path_accepts;
    return ContinuationStep{std::move(model),lambda};
  };
}
recycled.reset(new RecycledSubspace(curvature_probe_count(ne)));
phase_half_periods.clear();
if (recycle) for (std::size_t i=0;i<data.size();++i)
  if (data[i].q==Quantity::PhaseTe || data[i].q==Quantity::PhaseTm)
    phase_half_periods.emplace_back(i,90./data[i].sigma);
configure_coarse_background(options);
options.max_iter = control.max_iter;
options.unlimited_iterations = control.adaptive && !control.max_iter_explicit;
options.budget_per_objective = control.adaptive;
if (control.discrepancy_continuation) {
  options.lbfgs_history=static_cast<size_t>(curvature_probe_count(ne));
  options.lower=log_min;
  options.upper=log_max;
}
if (fixed_coarse_metric && algorithm == Algorithm::ModemLbfgs) {
  options.correction_metric = [this](const auto& rhs, auto& answer) {
    if (!correction_metric) correction_metric.reset(new SmoothDualMetric(H));
    correction_metric->solve(rhs, answer);
  };
  options.second_step_correction = [this](const auto& point, const Eval& ev,
                                       const Preconditioner& inverse) -> std::vector<double> {
    // Continue normally once the first step balances data and model terms at comparable scale.
    if (ev.lambda * rows.back().phi_m >= rows.back().phi_d) return {};
    apply_y(point);
    const auto full_model = continuation_model();
    auto& session = retained_session();
    std::vector<double> step(ne, 0.), residual(ne), z;
    std::vector<char> interior(ne);
    for (int i=0; i<ne; ++i) {
      interior[i] = point[i] > log_min && point[i] < log_max;
      residual[i] = interior[i] ? -ev.grad[i] : 0.;
    }
    const double initial_r2 = dot(residual, residual);
    if (!(initial_r2 > 0.) || !std::isfinite(initial_r2)) return {};
    auto apply_inverse = [&]() {
      try {
        inverse(residual, z);
      } catch (const std::exception& ex) {
        std::fprintf(stderr, "Coarse preconditioner fallback: %s\n", ex.what());
        return false;
      }
      for (int i=0; i<ne; ++i) if (!interior[i]) z[i] = 0.;
      return true;
    };
    if (!apply_inverse()) return {};
    auto direction = z;
    double rz = dot(residual, z);
    // Reuse current full-band factors with standard relative residual and CG iteration budget.
    constexpr double relative_tolerance = .1;
    constexpr int max_products = 10;
    constexpr int progress_check = max_products / 3;
    const double stop_r2 = (relative_tolerance * relative_tolerance) * initial_r2;
    double r2 = initial_r2;
    int products = 0;
    while (products < max_products && r2 > stop_r2 && rz > 0. && std::isfinite(rz)) {
      std::vector<double> full_direction(full_model.size(), 0.), data_direction, raw, hd;
      for (int i=0; i<ne; ++i) full_direction[full[i]] = direction[i];
      const auto j0 = session.jvp_calls(), a0 = session.adjoint_calls();
      int rc = session.jvp(full_model, full_direction, data_direction, error);
      if (!rc) rc = session.vjp(full_model, data_direction, raw, error);
      search_jvp_calls += session.jvp_calls() - j0;
      search_adjoint_calls += session.adjoint_calls() - a0;
      if (rc) {
        std::fprintf(stderr, "Coarse GNCG correction fallback: %s\n", error.c_str());
        error.clear();
        return {};
      }
      model_product(direction, hd);
      const double curvature = 2. * dot(data_direction, data_direction) + ev.lambda * dot(direction, hd);
      const double alpha = rz / curvature;
      if (!(alpha > 0.) || !std::isfinite(alpha)) break;
      for (int i=0; i<ne; ++i) {
        step[i] += alpha * direction[i];
        if (interior[i]) residual[i] -= alpha * (2. * raw[full[i]] + ev.lambda * hd[i]);
      }
      ++products;
      r2 = dot(residual, residual);
      if (!std::isfinite(r2)) return {};
      // Allocate an initial Krylov budget before comparing average descent toward the target.
      if (products == progress_check &&
          !cg_progress_within_budget(r2 / initial_r2, relative_tolerance, products, max_products)) {
        ++search_budget_early_exits;
        break;
      }
      if (r2 <= stop_r2 || products == max_products) break;
      if (!apply_inverse()) return {};
      const double next = dot(residual, z);
      if (!(next > 0.) || !std::isfinite(next)) break;
      for (int i=0; i<ne; ++i) direction[i] = z[i] + (next / rz) * direction[i];
      rz = next;
    }
    const double relative_residual = std::sqrt(r2 / initial_r2);
    std::fprintf(stderr, "coarse correction CG count %d relative residual %.6g\n",
                 products, relative_residual);
    // If inner residual target is not met, keep the initial secant and follow L-BFGS.
    if (r2 > stop_r2) return {};
    // Correction solves interior variables only; bound release stays with L-BFGS.
    return step;
  };
}
if (algorithm == Algorithm::ModemLbfgs && !control.curvature_path.empty()) {
  Mesh src_earth;
  std::vector<SecantPair> src_pairs;
  std::vector<SecantPair> dst_pairs;
  if (!read_curvature(control.curvature_path, src_earth, src_pairs, error, log10_coordinates) ||
      !prolong_secants(src_earth, src_pairs, earth, dst_pairs, error)) {
    fail(status, 2, error.empty() ? "curvature prolongation failed" : error);
    return false;
  }
  options.initial_pairs.swap(dst_pairs);
  std::fprintf(stderr, "curvature pairs %zu of %zu\n", options.initial_pairs.size(), src_pairs.size());
  std::fflush(stderr);
}
if (direct_discrepancy) {
  double next_gap=std::numeric_limits<double>::infinity();
  options.terminal_update=[this,next_gap](const auto& point,const Eval& ev) mutable {
    using Vector=std::vector<double>;
    const double target=data.size()*control.rms_target*control.rms_target;
    const double gap=rows.back().phi_d-target;
    const double fluctuation=std::sqrt(2.*data.size())*control.rms_target*control.rms_target;
    if ((!minimum_structure && !(gap>0.)) || gap>std::min(fluctuation,next_gap)) return Vector{};
    next_gap=.5*gap;
    ++direct_attempts;
    apply_y(point);
    auto& session=retained_session();
    const auto at=continuation_model();
    const auto start_forwards=session.full_forward_calls();
    double value=0.;
    Vector residual,unused;
    std::vector<Prediction> predictions;
    const int status=session.evaluate(at,false,value,unused,residual,predictions,error);
    const auto recovery=session.full_forward_calls()-start_forwards;
    data_evaluation_calls+=recovery;
    direct_forwards+=recovery;
    if (status) throw std::runtime_error(error);
    Vector lower(ne),upper(ne), direction;
    for (int i=0;i<ne;++i) {
      lower[i]=std::max(-1.,log_min-point[i]);
      upper[i]=std::min(1.,log_max-point[i]);
    }
    std::vector<Vector> basis,images,metric;
    auto append=[&](Vector axis) {
      for (int i=0;i<ne;++i)
        if ((lower[i]==0. && axis[i]<0.) || (upper[i]==0. && axis[i]>0.)) axis[i]=0.;
      const double original=dot(axis,axis);
      regional_basis_detail::remove_span(axis,basis);
      const double norm2=dot(axis,axis);
      if (!regional_basis_detail::independent(norm2,original)) return;
      for (double& x:axis) x/=std::sqrt(norm2);
      Vector lift(at.size(),0.),image,m;
      for (int i=0;i<ne;++i) lift[full[i]]=axis[i];
      const auto before=session.jvp_calls();
      const int rc=session.jvp(at,lift,image,error);
      const auto count=session.jvp_calls()-before;
      search_jvp_calls+=count;
      direct_tangents+=count;
      if (rc) throw std::runtime_error(error);
      if (minimum_structure) model_product(axis,m);
      else hessian_times(H,axis,m);
      basis.push_back(std::move(axis));
      images.push_back(std::move(image));
      metric.push_back(std::move(m));
    };
    Vector downhill=ev.grad_data;
    for (double& x:downhill) x=-x;
    preconditioner(downhill,direction);
    append(std::move(direction));
    append(std::move(downhill));
    if (minimum_structure) {
      Vector smooth=ev.grad_model;
      for (double& x:smooth) x=-x;
      preconditioner(smooth,direction);
      append(std::move(direction));
    }
    double local_target=target*(1.-8.*std::sqrt(std::numeric_limits<double>::epsilon()));
    const auto forward_before=data_evaluation_calls;
    for (int trial=0;trial<2 && local_target>=0.;++trial) {
      Vector delta;
      for (;;) {
        Vector remaining;
        delta=closest_discrepancy_step(basis,images,metric,residual,lower,upper,local_target,
                                      minimum_structure ? &ev.grad_model : nullptr,
                                      minimum_structure ? &remaining : nullptr);
        if (!delta.empty() || remaining.empty() || trial!=0 ||
            basis.size()>=static_cast<size_t>(curvature_probe_count(ne))) break;
        // The current bounded plane cannot fit the data. Pull its unresolved
        // residual back through the same retained Jacobian before adding a column.
        Vector raw,restricted(ne),axis;
        const auto before=session.adjoint_calls();
        const int rc=session.vjp(at,remaining,raw,error);
        search_adjoint_calls+=session.adjoint_calls()-before;
        if (rc) throw std::runtime_error(error);
        for (int i=0;i<ne;++i) restricted[i]=-raw[full[i]];
        preconditioner(restricted,axis);
        const auto size=basis.size();
        append(std::move(axis));
        if (basis.size()==size) break;
      }
      if (delta.empty()) break;
      Vector model=point;
      for (int i=0;i<ne;++i) model[i]=projected_box_step(point[i],delta[i],1.,log_min,log_max);
      if (minimum_structure && gap<=0.) {
        // At a feasible point only spend a survey on a less complex model.
        Vector displacement= model, hd;
        for (int i=0;i<ne;++i) displacement[i]-=point[i];
        model_product(displacement,hd);
        if (!(dot(ev.grad_model,displacement)+.5*dot(displacement,hd)<0.)) break;
      }
      apply_y(model);
      if (run_data(model,false,unused,value,&predictions)) break;
      std::fprintf(stderr,"direct discrepancy iter %d predicted target %.12g actual %.12g required %.12g\n",
                   rows.back().iter,local_target,value,target);
      if (value<=target) {
        cache.y=model;
        cache.phi_d=value;
        cache.pred=std::move(predictions);
        cache.with_gradient=false;
        cache.valid=true;
        direct_forwards+=data_evaluation_calls-forward_before;
        direct_accepted=true;
        reason=kStopAdaptive;
        return model;
      }
      // Absorb measured forward discrepancy in a local linear subproblem and re-verify.
      local_target-=2.*(value-local_target);
    }
    apply_y(point);
    if (data_evaluation_calls>forward_before && run_data(point,true,unused,value,nullptr))
      throw std::runtime_error(error);
    error.clear();
    direct_forwards+=data_evaluation_calls-forward_before;
    return Vector{};
  };
}
  return true;
}

}  // namespace invert_detail
}  // namespace inv2d
