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
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace invert_detail {

void InvertSessionContext::refresh_hmax() {
  hmax = 0.0;
  for (int i = 0; i < H.n; ++i) {
    for (int k = H.row_ptr[static_cast<size_t>(i)]; k < H.row_ptr[static_cast<size_t>(i + 1)]; ++k) {
      if (H.col[static_cast<size_t>(k)] == i) hmax = std::max(hmax, H.value[static_cast<size_t>(k)]);
    }
  }
}

void InvertSessionContext::apply_y(const std::vector<double>& yy) {
  for (int i = 0; i < ne; ++i) {
    mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])] =
        log10_coordinates ?
            std::max(control.rho_min,std::min(control.rho_max,std::pow(10.,yy[i]))) :
            rho_stable(yy[static_cast<size_t>(i)], control.rho_min, control.rho_max);
  }
}

std::vector<double> InvertSessionContext::continuation_model() const {
  std::vector<double> model(mesh.rho.size());
  for (std::size_t i=0;i<model.size();++i) model[i]=std::log10(mesh.rho[i]);
  return model;
}

HP3DataSession& InvertSessionContext::retained_session() {
  if (!continuation_session)
    continuation_session.reset(new HP3DataSession(mesh,data,freqs,request));
  return *continuation_session;
}

void InvertSessionContext::model_product(const std::vector<double>& direction,
                                         std::vector<double>& result) const {
  if (background) hessian_times(search_hessian, background->center(direction), result);
  else hessian_times(search_hessian, direction, result);
  if (structure_active) amplitude_profile.subtract(direction,result);
}

int InvertSessionContext::run_data(const std::vector<double>& yy, bool with_gradient,
                                   std::vector<double>& dphi_dy, double& phi_d,
                                   std::vector<Prediction>* pred, int nprobe,
                                   std::vector<double>* node_diag, bool keep_factors,
                                   std::vector<std::vector<double>>* node_probes,
                                   std::vector<double>* raw_log10_gradient,
                                   std::vector<std::vector<double>>* raw_node_probes) {
  if (control.discrepancy_continuation) {
    auto& session=retained_session();
    const auto model=continuation_model();
    // Start retaining the two gradient sums on the ordinary adjoint of the
    // second accepted trial, after the unchanged startup CG decision.
    if (use_bands && !bands_enabled && with_gradient && rows.size()>=2) {
      if (session.set_gradient_frequency_bands(coarse_frequency_bands(freqs),error)) return 1;
      bands_enabled=true;
    }
    std::vector<double> raw,residual;
    std::vector<Prediction> predictions;
    const auto f0=session.full_forward_calls(), a0=session.adjoint_calls();
    const auto t0=Clock::now();
    const auto cpu_start = efficient_gncg ? std::clock() : std::clock_t{};
    const int rc=session.evaluate(model,with_gradient,phi_d,raw,residual,predictions,error);
    if (efficient_gncg && !rc) {
      const double cpu = static_cast<double>(std::clock()-cpu_start)/CLOCKS_PER_SEC;
      const bool new_f = session.full_forward_calls()>f0;
      const bool new_a = session.adjoint_calls()>a0;
      if (new_f && new_a) { joint_cpu+=cpu; ++n_joint_cpu; }
      else if (new_f) { forward_cpu+=cpu; ++n_forward_cpu; }
      else if (new_a) { adjoint_cpu+=cpu; ++n_adjoint_cpu; }
    }
    if (session.full_forward_calls()>f0 && !with_gradient && control.coarse_update!="control") {
      coarse_forward_seconds+=std::chrono::duration<double>(Clock::now()-t0).count();
      ++timed_forwards;
    }
    data_evaluation_calls+=session.full_forward_calls()-f0;
    data_with_gradient_calls+=session.adjoint_calls()-a0;
    if (rc) return rc;
    if (pred) *pred=std::move(predictions);
    if (raw_log10_gradient) *raw_log10_gradient=raw;
    dphi_dy.assign(model.size(),0.);
    if (with_gradient)
      for (int i=0;i<ne;++i) {
        const int id=full[i];
        dphi_dy[id]=raw[id];
      }
    if (nprobe>0) {
      std::vector<std::vector<double>> columns;
      const auto before=session.adjoint_calls();
      ++probe_refresh_calls;
      const int probe_rc=session.probe_columns(model,nprobe,columns,error);
      probe_adjoint_columns+=session.adjoint_calls()-before;
      if (probe_rc) return probe_rc;
      node_diag->assign(model.size(),0.);
      for (const auto& column:columns)
        for (int i=0;i<ne;++i) {
          const int id=full[i];
          const double value=column[id];
          (*node_diag)[id]+=2.*value*value/nprobe;
        }
      *raw_node_probes=std::move(columns);
    }
    return 0;
  }
  ++data_evaluation_calls;
  if(with_gradient)++data_with_gradient_calls;
  if(nprobe>0){++probe_refresh_calls;probe_adjoint_columns+=static_cast<std::size_t>(nprobe);}
  std::vector<double> y_mesh(static_cast<size_t>(n), 0.0);
  for (int i = 0; i < ne; ++i) y_mesh[static_cast<size_t>(full[static_cast<size_t>(i)])] = yy[static_cast<size_t>(i)];
  const std::vector<double>* y_on_mesh = with_gradient ? &y_mesh : nullptr;
  if (nprobe > 0 && reduced) {
    error = "data curvature is disabled for reduced unknowns";
    return 1;
  }
  if (!reduced) {
    return data_gradient(mesh, data, freqs, request, control.rho_min, control.rho_max, dphi_dy, phi_d, error, pred,
                         with_gradient, nprobe, node_diag, keep_factors, y_on_mesh, node_probes, raw_log10_gradient, raw_node_probes);
  }
  std::vector<char> clipped;
  if (!apply_log10_pull(pull, mesh, fine_mesh, control.rho_min, control.rho_max, clipped, error)) return 1;
  std::vector<double> dphi_fine;
  const int rc = data_gradient(fine_mesh, data, freqs, request, control.rho_min, control.rho_max, dphi_fine, phi_d,
                               error, pred, with_gradient);
  if (rc != 0) return rc;
  dphi_dy.assign(mesh.y.size(), 0.0);
  if (!with_gradient) return 0;
  if (dphi_fine.size() != fine_mesh.y.size() || yy.size() != static_cast<size_t>(ne)) {
    error = "gradient size mismatch";
    return 1;
  }
  std::vector<double> w_fine(fine_mesh.y.size(), 0.0);
  for (size_t i = 0; i < fine_mesh.y.size(); ++i) {
    if (clipped[i]) continue;
    const double rho = fine_mesh.rho[i];
    const double chain =
        dm_dy(y_from_rho(rho, control.rho_min, control.rho_max), rho, control.rho_min, control.rho_max);
    if (!(std::abs(chain) > 0.0) || !std::isfinite(chain) || !std::isfinite(dphi_fine[i])) continue;
    w_fine[i] = dphi_fine[i] / chain;
  }
  std::vector<double> m_src(static_cast<size_t>(ne));
  for (int i = 0; i < ne; ++i) {
    m_src[static_cast<size_t>(i)] = std::log10(mesh.rho[static_cast<size_t>(full[static_cast<size_t>(i)])]);
  }
  std::vector<double> w_src;
  if (!adjoint_log10_pull(pull, m_src, w_fine, clipped, w_src, error)) return 1;
  for (int i = 0; i < ne; ++i) {
    const int id = full[static_cast<size_t>(i)];
    const double rho = mesh.rho[static_cast<size_t>(id)];
    const double chain = dm_dy(yy[static_cast<size_t>(i)], rho, control.rho_min, control.rho_max);
    dphi_dy[static_cast<size_t>(id)] = w_src[static_cast<size_t>(i)] * chain;
  }
  return 0;
}

void InvertSessionContext::store_raw_probes(const std::vector<std::vector<double>>& raw) {
  if(raw.size()!=static_cast<size_t>(diag_probes))throw std::runtime_error("raw probe count mismatch");
  adaptive_raw_probe_columns.assign(raw.size(),std::vector<double>(ne));
  for(size_t p=0;p<raw.size();++p) {
    if(raw[p].size()!=mesh.y.size())throw std::runtime_error("raw probe node shape mismatch");
    for(int i=0;i<ne;++i)adaptive_raw_probe_columns[p][i]=raw[p][full[i]];
  }
  ++adaptive_probe_refreshes;
}

void InvertSessionContext::evaluate_adaptive_optimality(
    const std::vector<double>& yy, bool new_iteration,
    double phi_d, double phi_m, double gd2, double gm2,
    const std::vector<double>& hm,
    const std::vector<double>& raw_log10_gradient,
    const std::vector<double>& model_chain,
    std::vector<std::vector<double>>& raw_node_probes,
    bool& actual_probe_refresh, Eval& ev) {
  if (control.adaptive && new_iteration) {
    optimality_evaluated = true;
    auto projected_total=ev.grad;
    auto weighted_model=ev.grad_model;
    if (log10_coordinates) {
      std::vector<double> bound_rho(ne);
      for (int i=0;i<ne;++i) {
        bound_rho[i]=mesh.rho[full[i]];
        weighted_model[i]*=lambda;
      }
      project_box_covectors(bound_rho,control.rho_min,control.rho_max,projected_total,weighted_model);
    }
    const double total_g2 = dot(projected_total, projected_total);
    const double objective_reference = control.data_exact ? numeric_data_phi :
        static_cast<double>(data.size())*control.rms_target*control.rms_target;
    if (adaptive_initial_gradient_energy < 0.0) {
      adaptive_initial_gradient_energy = std::max(total_g2, std::max(gd2, gm2));
      adaptive_initial_objective_reference = std::max(ev.phi, objective_reference);
    }
    double metric = relative_data_metric(total_g2, adaptive_initial_gradient_energy,
        adaptive_initial_objective_reference, adaptive_initial_objective_reference);
    double attribution_total = total_g2, attribution_model = gm2;
    if(regularizer_dual_cooling) {
      if(raw_log10_gradient.size()!=mesh.y.size())throw std::runtime_error("raw log10 gradient size");
      std::vector<double> raw_total(ne),weighted_model(ne),bound_rho(ne);
      for(int i=0;i<ne;++i) {
        int id=full[i];weighted_model[i]=lambda*hm[i];raw_total[i]=raw_log10_gradient[id]+weighted_model[i];
        bound_rho[i]=mesh.rho[id];
      }
      const bool active=project_box_covectors(bound_rho,control.rho_min,control.rho_max,raw_total,weighted_model);
      attribution_total=handoff_dual->energy(raw_total);
      attribution_model=active?handoff_dual->energy(weighted_model):2*lambda*lambda*phi_m;
      if(stationarity_reference_energy<0) {
        stationarity_reference_energy=attribution_total;
        stationarity_reference_objective=std::max(ev.phi,objective_reference);
      }
      metric=relative_data_metric(attribution_total,stationarity_reference_energy,
                                  stationarity_reference_objective,stationarity_reference_objective);
    }
    if (!std::isfinite(metric) || metric < 0.0) throw std::runtime_error("optimality metric is negative or non-finite");
    // Exact zero gradient is already stationary; otherwise also check actual objective change.
    const bool zero_gradient = metric == 0.0;
    const double previous = zero_gradient ? ev.phi : adaptive_previous_phi;
    double data_metric = 0.0;
    if (adaptive_initial_data_g2 < 0.0) adaptive_initial_data_g2 = gd2;
    if (control.data_exact) {
      data_metric = relative_data_metric(gd2, adaptive_initial_data_g2, adaptive_data_reference, numeric_data_phi);
      // Stopping metric is scaled by initial level gradient energy, independent of preconditioner.
    }
    // If an accepted step's data improvement falls below residual noise level,
    // use the gradient criterion to decide whether to continue at this lambda.
    const double noise_fluctuation =
        std::sqrt(2.*data.size())*control.rms_target*control.rms_target;
    const bool data_progress_limited=control.discrepancy_continuation && rows.size()>1 &&
        rows[rows.size()-2].phi_d-phi_d <= noise_fluctuation;
    bool model_tradeoff=false;
    if (data_progress_limited) {
      const auto& prev=rows[rows.size()-2];
      if (rows.size()>2) {
        const auto& earlier=rows[rows.size()-3];
        model_tradeoff=earlier.lambda==lambda && earlier.phi_d-prev.phi_d<=noise_fluctuation &&
            discrepancy_tradeoff(prev.phi_d,phi_d,prev.phi_m,phi_m,lambda,noise_fluctuation);
      }
      std::vector<double> dual;
      preconditioner(projected_total,dual);
      attribution_total=dot(projected_total,dual);
      preconditioner(weighted_model,dual);
      attribution_model=dot(weighted_model,dual);
      if (const char* trace=std::getenv("INV2D_TRACE")) {
        if (trace[0]=='1')
          std::fprintf(stderr,"continuation dual total %.9g model %.9g tradeoff %d\n",
                       attribution_total,attribution_model,model_tradeoff);
      }
    }
    const AdaptiveDecision decision = control.data_exact ? adaptive_exact_regularization(
        lambda, phi_d, phi_m, phi_unit, static_cast<int>(data.size()), numeric_data_phi,
        metric, data_metric, previous, adaptive_have_previous || zero_gradient, total_g2, gm2, adaptive_data_reference) : adaptive_regularization(
        lambda, phi_d, phi_m, phi_unit, static_cast<int>(data.size()), control.rms_target,
        metric, previous, adaptive_have_previous || zero_gradient, attribution_total, attribution_model,
        control.solve_before_refine, data_progress_limited, model_tradeoff, control.discrepancy_handoff);
    adaptive_final_stationary = decision.stationary;
    const char* action = decision.restart ? "cool" : decision.stop ? (control.data_exact ? "converged" : "target") :
                         decision.unresolved_stationary ? "unresolved_stationary" :
                         decision.inner_required ? "inner" : decision.exhausted ? "exhausted" : "continue";
    const int iter = rows.back().iter;
    optimality << iter << " " << lambda << " " << ev.phi << " " << decision.decrement << " "
               << decision.relative_change << " " << (decision.stationary ? 1 : 0) << " " << action
               << " " << decision.data_decrement << "\n";
    optimality.flush();
    std::fprintf(stderr, "adaptive iter %d q %.6g qdata %.6g change %.6g stationary %d %s\n", iter,
                 decision.decrement, decision.data_decrement, decision.relative_change, decision.stationary ? 1 : 0, action);
    std::fflush(stderr);
    adaptive_previous_phi = ev.phi;
    adaptive_have_previous = true;
    if (decision.unresolved_stationary)
      throw std::runtime_error("total and model gradients vanish at stationary point before reaching target misfit");
    if (decision.exhausted) throw std::runtime_error("adaptive lambda reached numerical floor before target misfit");
    if (decision.stop) {
      ev.stop = true;
      reason = control.data_exact ? "adaptive noise-free: total and data first-order checks satisfied" : (control.solve_before_refine ? kStopAdaptiveJoint : kStopAdaptive);
    } else if (decision.restart) {
      path_cooling_ready=profiled_path;
      if (!decision.stationary) ++early_cooling_steps;
      adaptive_final_stationary = false;  // No stationarity evidence yet at the new lambda.
      const double old_lambda = lambda;
      lambda = decision.lambda;
      ev.lambda = lambda;
      ev.restart = true;
      ev.phi = phi_d + lambda * phi_m;
      for (int i = 0; i < ne; ++i)
        ev.grad[static_cast<size_t>(i)] = ev.grad_data[static_cast<size_t>(i)] +
            lambda * ev.grad_model[static_cast<size_t>(i)];
      rows.back().lambda = lambda;  // Record the actual objective passed to the optimizer.
      // New objective at current model is known; compare next accepted step against this baseline
      // without requiring a second drop before checking stationarity.
      adaptive_previous_phi = ev.phi;
      adaptive_have_previous = true;
      // Standard search updates GN diagonal per stage; fast continuation reuses initial data diagonal.
      if (!control.discrepancy_continuation) {
        std::vector<double> refreshed_gradient, refreshed_nodes;
        double refreshed_phi = 0;
        const int rc = run_data(yy, true, refreshed_gradient, refreshed_phi, nullptr,
                                diag_probes, &refreshed_nodes, false, nullptr, nullptr,
                                control.probe_covariance_search ? &raw_node_probes : nullptr);
        if (rc != 0) throw std::runtime_error(error.empty() ? "failed to refresh post-cooling data curvature" : error);
        if(control.probe_covariance_search)store_raw_probes(raw_node_probes);
        if (refreshed_nodes.size() != mesh.y.size()) throw std::runtime_error("post-cooling data curvature size mismatch");
        for (int i = 0; i < ne; ++i) {
          const double d = refreshed_nodes[static_cast<size_t>(full[static_cast<size_t>(i)])];
          if (!std::isfinite(d) || d < 0) throw std::runtime_error("post-cooling data curvature is negative or non-finite");
          data_diag[static_cast<size_t>(i)] = d;
        }
        actual_probe_refresh=true;
        adaptive_diag_at = rows.size()-1;
        adaptive_diag_lambda = lambda;
      }
      std::fprintf(stderr, "adaptive cool %.15g -> %.15g rms %.9g\n", old_lambda, lambda,
                   std::sqrt(phi_d / static_cast<double>(data.size())));
    }
  }
  if(control.solve_before_refine && new_iteration) {
    if(control.probe_covariance_search)adaptive_probe_metric=probe_gn_preconditioner(H,lambda,adaptive_raw_probe_columns,model_chain,&adaptive_probe_floor);
    if(actual_probe_refresh) {
      // Only accepted points, synchronized with the existing curvature refresh.
      const std::string checkpoint=control.output_dir+"/accepted_model.mesh";
      if(!write_mesh(checkpoint+".tmp",mesh,error)||std::rename((checkpoint+".tmp").c_str(),checkpoint.c_str())!=0)
        throw std::runtime_error("cannot write accepted checkpoint");
      std::ofstream certificate(control.output_dir+"/accepted_checkpoint.json.tmp");
      certificate<<std::setprecision(17)<<"{\"accepted\":true,\"converged\":false,\"iteration\":"<<rows.back().iter
                 <<",\"rms\":"<<rows.back().rms<<",\"lambda\":"<<lambda<<",\"phi_m\":"<<phi_m
                 <<",\"probe_refreshes\":"<<probe_refresh_calls
                 <<",\"stationarity_reference_energy\":"<<stationarity_reference_energy
                 <<",\"stationarity_reference_objective\":"<<stationarity_reference_objective
                 <<",\"stopping_metric\":\"global_initial_h1_dual_projected_raw_m\""
                 <<",\"data_evaluation_calls\":"<<data_evaluation_calls
                 <<",\"data_with_gradient_calls\":"<<data_with_gradient_calls<<"}\n";
      certificate.close();
      if(!certificate||std::rename((control.output_dir+"/accepted_checkpoint.json.tmp").c_str(),(control.output_dir+"/accepted_checkpoint.json").c_str())!=0)
        throw std::runtime_error("cannot write accepted checkpoint certificate");
    }
  }
}

void InvertSessionContext::apply_preconditioner(const std::vector<double>& g,
                                                std::vector<double>& p) {
  if (control.adaptive) {
    if(control.probe_covariance_search) {
      if(!adaptive_probe_metric)throw std::runtime_error("adaptive probe metric is not ready");
      p=adaptive_probe_metric->solve(g);return;
    }
    if (data_diag.size() != static_cast<size_t>(ne))
      throw std::runtime_error("adaptive Gauss-Newton data diagonal not initialized");
    if (std::all_of(g.begin(), g.end(), [](double v) { return v == 0.0; })) {
      p.assign(g.size(), 0.0);
      return;
    }
    if (fixed_coarse_metric) {
      // In log coordinates, H and initial GN diagonal stay fixed; only the RHS changes within a stage.
      if (!factored_search_metric || factored_search_lambda!=lambda) {
        const auto diagonal=stabilized_data_diagonal(data_diag,search_hessian,lambda);
        factored_search_metric.reset(new FactoredModelPreconditioner(search_hessian,lambda,diagonal));
        if (background) {
          factored_search_metric->solve(background->column(), inverse_background);
          inverse_background_scale = background->inverse_scale(lambda, diagonal, inverse_background);
        }
        factored_search_lambda=lambda;
        ++search_metric_factorizations;
      }
      factored_search_metric->solve(g,p);
      if (background) background->correct_metric_solution(inverse_background, inverse_background_scale, p);
      ++search_metric_solves;
    } else {
      const auto diagonal=stabilized_data_diagonal(data_diag,search_hessian,lambda);
      precondition(search_hessian,lambda,g,p,diagonal);
    }
    return;
  }
  if (const char* mode = std::getenv("INV2D_PRECOND")) {
    if (std::string(mode) == "identity") {
      p = g;
      return;
    }
  }
  try {
    if (data_diag.size() == static_cast<size_t>(ne)) precondition(H, lambda, g, p, data_diag);
    else precondition(H, lambda, g, p, gamma_abs);
  } catch (const std::exception&) {
    throw std::runtime_error("preconditioner solve failed");
  }
  const char* tr = std::getenv("INV2D_TRACE");
  const char* deflate_pre = std::getenv("INV2D_DEFLATE_PRE");
  if ((tr != nullptr && tr[0] == '1') || (deflate_pre != nullptr && deflate_pre[0] == '1')) {
    std::vector<double> curve = p;
    deflate_linear(earth.y, earth.z, curve);
    if (tr != nullptr && tr[0] == '1') {
      double pn = 0, cn = 0;
      int im = 0;
      double pinf = 0;
      for (int i = 0; i < ne; ++i) {
        pn += p[static_cast<size_t>(i)] * p[static_cast<size_t>(i)];
        cn += curve[static_cast<size_t>(i)] * curve[static_cast<size_t>(i)];
        if (std::abs(p[static_cast<size_t>(i)]) > pinf) {
          pinf = std::abs(p[static_cast<size_t>(i)]);
          im = i;
        }
      }
      const int id = full[static_cast<size_t>(im)];
      std::fprintf(stderr, "p-linear |p| %.6g |curve| %.6g frac %.3f peak y %.6g z %.6g\n", std::sqrt(pn),
                   std::sqrt(cn), pn > 0.0 ? std::sqrt(cn / pn) : 0.0, mesh.y[static_cast<size_t>(id)],
                   mesh.z[static_cast<size_t>(id)]);
      std::fflush(stderr);
    }
    if (deflate_pre != nullptr && deflate_pre[0] == '1') p.swap(curve);
  }
}

}  // namespace invert_detail
}  // namespace inv2d
