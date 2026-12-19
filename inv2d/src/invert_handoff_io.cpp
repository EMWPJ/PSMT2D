// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/invert_session_context.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace invert_detail {

bool InvertSessionContext::restore_discrepancy_at_handoff(std::vector<double>& current_y, double limit) {
  auto session_failure = [&]() {
    if (!control.discrepancy_handoff) throw std::runtime_error(error);
    std::fprintf(stderr,"Fine handoff correction exited, resuming standard optimization: %s\n",error.c_str());
    error.clear();
    return false;
  };
  auto& session=retained_session();
  const auto initial_model=continuation_model();
  double initial_phi=0.;
  std::vector<double> raw_gradient,residual;
  std::vector<Prediction> predicted;
  const auto initial_forwards=session.full_forward_calls();
  int rc=session.evaluate(initial_model,false,initial_phi,raw_gradient,residual,predicted,error);
  data_evaluation_calls+=session.full_forward_calls()-initial_forwards;
  if (rc) return session_failure();
  cache.y=current_y;cache.phi_d=initial_phi;cache.pred=predicted;
  cache.with_gradient=false;cache.valid=true;
  if (initial_phi<=limit) {
    objective(current_y,true,false);
    initial_data_target_only=true;
    reason=kStopAdaptive;
    out.y=current_y;
    optimality << "# initial data target met; stationarity not evaluated\n";
    return true;
  }
  const auto first_adjoint=session.adjoint_calls();
  rc=session.evaluate(initial_model,true,initial_phi,raw_gradient,residual,predicted,error);
  data_with_gradient_calls+=session.adjoint_calls()-first_adjoint;
  if (rc) return session_failure();
  if (raw_gradient.size()!=mesh.rho.size()) throw std::runtime_error("handoff correction gradient size mismatch");
  // Rayleigh scale of current residual normalizes the data metric; directions share one factorization
  // and are orthogonalized in data space so subsequent directions do not duplicate misfit reduction.
  std::vector<double> gradient(ne);
  auto restrict_gradient = [&]() {
    for (int i=0;i<ne;++i) gradient[i]=-raw_gradient[full[i]];
  };
  restrict_gradient();
  const double gamma=adaptive_search_gamma(dot(gradient,gradient),initial_phi,lambda,hmax,0.);
  const std::vector<double> diagonal(ne,gamma);
  std::vector<double> direction(initial_model.size(),0.), response(residual.size(),0.);
  const auto initial_residual=residual;
  std::vector<std::vector<double>> basis, images;
  const double lo=std::log10(control.rho_min), hi=std::log10(control.rho_max);
  const double target_phi=static_cast<double>(data.size())*control.rms_target*control.rms_target;
  // Leave a margin for intrinsic normalized misfit variance before handing off.
  const double strict_prediction=target_phi*(1.-8.*std::sqrt(std::numeric_limits<double>::epsilon()));
  double target=control.discrepancy_handoff
      ? strict_prediction
      : target_phi/(1.+std::sqrt(2./data.size()));
  const int max_directions=std::max(1,curvature_probe_count(static_cast<int>(data.size()))/2);
  bool reachable=false;
  for (int k=0;k<max_directions;++k) {
    std::vector<double> active, v(initial_model.size(),0.), j;
    precondition(H,lambda,gradient,active,diagonal);
    for (int i=0;i<ne;++i) {
      const int id=full[i];
      if ((initial_model[id]<=lo && active[i]<0.) ||
          (initial_model[id]>=hi && active[i]>0.)) continue;
      v[id]=active[i];
    }
    const auto tangent_before=session.jvp_calls();
    rc=session.jvp(initial_model,v,j,error);
    handoff_jvp_calls+=session.jvp_calls()-tangent_before;
    if (rc) return session_failure();
    for (size_t c=0;c<images.size();++c) {
      const double coefficient=dot(images[c],j);
      for (size_t i=0;i<j.size();++i) j[i]-=coefficient*images[c][i];
      for (int id:full) v[id]-=coefficient*basis[c][id];
    }
    const double q=dot(j,j);
    if (!(q>0.) || !std::isfinite(q)) break;
    const double slope=2.*dot(residual,j);
    if (!(slope<0.)) break;
    const double crossing=linearized_discrepancy_step(dot(residual,residual),target,slope,q);
    const double coefficient=crossing>0. ? crossing : -.5*slope/q;
    for (int id:full) direction[id]+=coefficient*v[id];
    for (size_t i=0;i<j.size();++i) {
      response[i]+=coefficient*j[i];
      residual[i]+=coefficient*j[i];
    }
    if (crossing>0.) { reachable=true; break; }
    if (k+1==max_directions) break;
    const double norm=std::sqrt(q);
    for (int id:full) v[id]/=norm;
    for (double& value:j) value/=norm;
    basis.push_back(std::move(v));
    images.push_back(std::move(j));
    const auto adjoint_before=session.adjoint_calls();
    rc=session.vjp(initial_model,residual,raw_gradient,error);
    data_with_gradient_calls+=session.adjoint_calls()-adjoint_before;
    if (rc) return session_failure();
    restrict_gradient();
  }
  if (!reachable && !control.discrepancy_handoff && dot(residual,residual)<=strict_prediction) {
    // Keep a direction that fits this grid even if its predicted improvement
    // cannot also pay for the next grid's discretization change.
    target=strict_prediction;
    reachable=true;
    std::fprintf(stderr,"handoff testing actual target without intergrid reserve\n");
  }
  if (!reachable) {
    std::fprintf(stderr,"handoff projected RMS could not reach target: %.9g\n",
                 std::sqrt(dot(residual,residual)/data.size()));
    return false;
  }
  double max_step=std::numeric_limits<double>::infinity();
  for (int id:full) {
    if (direction[id]>0.) max_step=std::min(max_step,(hi-initial_model[id])/direction[id]);
    if (direction[id]<0.) max_step=std::min(max_step,(lo-initial_model[id])/direction[id]);
  }
  double slope=2.*dot(initial_residual,response);
  double quadratic=dot(response,response);
  double step=linearized_discrepancy_step(initial_phi,target,slope,quadratic);
  std::fprintf(stderr,"handoff linearized phi %.15g target %.15g slope %.15g curvature %.15g step %.15g box %.15g jvp %zu\n",
               initial_phi,target,slope,quadratic,step,max_step,handoff_jvp_calls);
  std::vector<double> initial_model_gradient;
  if (control.discrepancy_handoff) {
    std::vector<double> deviation(ne);
    for (int i=0;i<ne;++i) deviation[i]=initial_model[full[i]]-prior[i];
    hessian_times(H,deviation,initial_model_gradient);
  }
  // Project components independently. At the first trial compute J times the
  // actual displacement if clipping changes the linearized response.
  for (int trial=0;trial<2 && step>0. && std::isfinite(step);++trial) {
    std::vector<double> candidate=initial_model;
    int clipped=0;
    for (int v:full) {
      candidate[v]=projected_box_step(initial_model[v],direction[v],step,lo,hi);
      clipped+=candidate[v]==lo || candidate[v]==hi;
    }
    // Reconstruct candidate in the caller's coordinates so forward and written models match.
    std::vector<double> candidate_y(ne);
    for (int i=0;i<ne;++i) {
      const int id=full[i];
      if (log10_coordinates) candidate_y[i]=candidate[id];
      else {
        candidate_y[i]=y_from_rho(std::pow(10.,candidate[id]),control.rho_min,control.rho_max);
        candidate[id]=std::log10(rho_stable(candidate_y[i],control.rho_min,control.rho_max));
      }
    }
    if (trial==0 && step>max_step) {
      std::vector<double> displacement(initial_model.size(),0.), image;
      for (int v:full) displacement[v] = (candidate[v]-initial_model[v])/step;
      const auto tangent_before=session.jvp_calls();
      rc=session.jvp(initial_model,displacement,image,error);
      handoff_jvp_calls+=session.jvp_calls()-tangent_before;
      if (rc) return session_failure();
      slope=2.*dot(initial_residual,image);
      quadratic=dot(image,image);
      const double linear_phi=initial_phi+step*(slope+step*quadratic);
      std::fprintf(stderr,"handoff projected linear phi %.15g clipped %d\n",linear_phi,clipped);
      if (!(linear_phi<initial_phi)) break;
    }
    double phi=0.;
    if (control.discrepancy_handoff) {
      // Final JVP complete; fine-grid trial uses standard forward without retaining factors.
      if (trial==0) continuation_session.reset();
      apply_y(candidate_y);
      std::vector<double> unused;
      rc=run_data(candidate_y,false,unused,phi,&predicted);
      apply_y(current_y);
    } else {
      const auto before=session.full_forward_calls();
      rc=session.evaluate(candidate,false,phi,raw_gradient,residual,predicted,error);
      data_evaluation_calls+=session.full_forward_calls()-before;
    }
    if (rc) return session_failure();
    std::fprintf(stderr,"handoff real trial step %.15g phi %.15g limit %.15g clipped %d\n",step,phi,limit,clipped);
    double weighted_change=phi-initial_phi;
    if (control.discrepancy_handoff) {
      std::vector<double> displacement(ne), curvature_change;
      for (int i=0;i<ne;++i) displacement[i]=candidate[full[i]]-initial_model[full[i]];
      hessian_times(H,displacement,curvature_change);
      weighted_change+=lambda*(dot(initial_model_gradient,displacement)+.5*dot(displacement,curvature_change));
      std::fprintf(stderr,"terminal handoff weighted objective change %.15g\n",weighted_change);
    }
    if (phi<=limit && (!control.discrepancy_handoff || weighted_change<0.)) {
      objective(current_y,true,false);
      current_y=std::move(candidate_y);
      cache.y=current_y;cache.phi_d=phi;cache.pred=std::move(predicted);
      cache.with_gradient=false;cache.valid=true;
      objective(current_y,true,false);
      reason=kStopAdaptive;
      ++handoff_projection_steps;
      out.y=current_y;
      out.iterations=1;
      std::fprintf(stderr,"handoff discrepancy projection %.9g -> %.9g\n",
                   std::sqrt(initial_phi/data.size()),std::sqrt(phi/data.size()));
      return true;
    }
    if (phi>=initial_phi) break;
    const double linear_phi=initial_phi+step*(slope+step*quadratic);
    // On the terminal mesh use the measured nonlinear defect to give the
    // corrected trial a margin proportional to its actual prediction error.
    const double defect=phi-linear_phi;
    const double corrected_target=target==strict_prediction
        ? std::max(0.,target-std::max(0.,defect)) : target;
    const double next=linearized_discrepancy_step(initial_phi,corrected_target,
        slope+defect/step,quadratic);
    if (!(next>step)) break;
    step=next;
  }
  return false;
}

bool InvertSessionContext::write_adaptive_state_json(const AdaptiveStateReport& report,
                                                     InvertStatus& status) const {
  const ConstrainedResult& postfit = *report.postfit;
  const Hp3PhaseOneResult& phase_one = *report.phase_one;
  const OptimizeOptions& options = *report.options;
  const int code = report.code;
  const bool accepted_discrepancy_target = report.accepted_discrepancy_target;
  const long double discrepancy_tolerance = report.discrepancy_tolerance;
  const long double postfit_limit = report.postfit_limit;
  std::ofstream state(control.output_dir + "/adaptive_state.json");
  const bool modal_metrics=!postfit.history.empty() && postfit.history.back().metrics_available;
  state << std::setprecision(17)
        << "{\n  \"converged\": " << (code == 0 && (postfit.converged || reason == kStopAdaptive || reason == kStopAdaptiveJoint ||
            reason == "adaptive noise-free: total and data first-order checks satisfied") ? "true" : "false")
        << ",\n  \"data_error\": \"" << (control.data_exact ? "exact" : "sigma") << "\""
        << ",\n  \"model_term\": \"" << control.model << "\""
        << ",\n  \"regularization_domain\": \"" << control.regularization_domain << "\""
        << ",\n  \"regularization_field\": \"" << (ps_model ? "ps" : "p1") << "\""
        << ",\n  \"regularization_curvature_stabilization\": \"" << (curvature_stabilized_model ? (control.regularization_curvature_scale=="survey" ? "survey_length_squared_full_ps_hessian" : "parent_diameter_squared_full_ps_hessian") : "none") << "\""
        << ",\n  \"model_curvature_kind\": \"" << (ps_support_model ? "psd_majorizer" : "exact_m_hessian") << "\""
        << ",\n  \"regularization_quadrature\": \"" << (ps_model ? ((nonlinear_ps_model || control.regularization_domain == "survey") ? "ps_micro_adaptive_gauss4_8" : "ps_micro_exact") : "p1_exact") << "\""
        << ",\n  \"stopping_criterion\": \"" << (dual_mode_postfit ? "constrained_model_te_tm" : control.postfit_refine ? "constrained_model" : (control.data_exact ? "stationarity" : (control.solve_before_refine ? "discrepancy_and_weighted_stationarity" : "discrepancy"))) << "\""
        << ",\n  \"data_target_met\": " << (control.data_exact ? "null" :
            accepted_discrepancy_target ? "true" : "false")
        << ",\n  \"optimality_evaluated\": " << (optimality_evaluated ? "true" : "false")
        << ",\n  \"initial_data_target_only\": " << (initial_data_target_only ? "true" : "false")
        << ",\n  \"forward_discretization\": \"" << control.forward_discretization << "\""
        << ",\n  \"optimality_met\": " << (adaptive_final_stationary ? "true" : "false")
        << ",\n  \"solve_before_refine\": " << (control.solve_before_refine ? "true" : "false")
        << ",\n  \"handoff_ready\": " << (!control.data_exact && accepted_discrepancy_target && adaptive_final_stationary ? "true" : "false")
        << ",\n  \"postfit_search_metric\": \"" << (certified_postfit ? "interval_box_trust_common_margin" : dual_mode_postfit ? "exact_ps_model_metric_two_mode_sqp" : control.postfit_search == "feasible_arc" ? "minimum_norm_trial_normal_feasible_arc_v5" : control.postfit_search == "structured_filtered" ? "structured_exact_model_filter_probe_covariance_data_lbfgs" : control.postfit_search == "model_metric" ? "exact_model_metric_feasible_sqp" : (smooth_model?"structured_exact_model_probe_covariance_data_lbfgs":"powell_damped_lagrangian_lbfgs")) << "\""
        << ",\n  \"postfit_exact_model_precheck\": " << (control.postfit_search=="structured_filtered"?"true":"false")
        << ",\n  \"curvature_probe_counter\": \"mixed_radix_splitmix64_v1\""
        << ",\n  \"postfit_covariance_columns\": " << report.postfit_covariance_columns
        << ",\n  \"postfit_data_metric_base\": \"" << (dual_mode_postfit || control.postfit_search == "model_metric" ? "not_used" : "jacobi_plus_probe_covariance") << "\""
        << ",\n  \"postfit_bfgs_memory\": " << (!dual_mode_postfit && control.postfit_search != "model_metric" ? static_cast<int>(std::ceil(std::log2(ne+1.))) : 0)
        << ",\n  \"postfit_globalization\": \"" << (certified_postfit ? "interval_te_tm_and_ps_armijo" : dual_mode_postfit ? "strict_te_tm_with_joint_normal_correction" : control.postfit_search == "feasible_arc" ? "tangent_retaining_minimum_norm_trial_normal_soc" : "repeated_normal_restoration") << "\""
        << ",\n  \"postfit_search\": \"" << control.postfit_search << "\""
        << ",\n  \"postfit_enabled\": " << (control.postfit_refine ? "true" : "false")
        << ",\n  \"postfit_only\": " << (control.postfit_only ? "true" : "false")
        << ",\n  \"postfit_converged\": " << (postfit.converged ? "true" : "false")
        << ",\n  \"postfit_gradient_reference\": " << postfit.gradient_reference
        << ",\n  \"postfit_objective_reference\": " << postfit.objective_reference
        << ",\n  \"postfit_diagonal_refreshes\": " << report.postfit_diagonal_refreshes
        << ",\n  \"postfit_tolerance\": " << (dual_mode_postfit ? std::sqrt(std::numeric_limits<double>::epsilon())
            : std::sqrt(std::numeric_limits<float>::epsilon()))
        << ",\n  \"postfit_constraint_limit\": ";
  if (dual_mode_postfit) state << "null";
  else state << static_cast<double>(postfit_limit);
  state
        << ",\n  \"postfit_initial_phi_d\": " << report.postfit_initial_phi_d
        << ",\n  \"postfit_initial_phi_m\": " << report.postfit_initial_phi_m
        << ",\n  \"postfit_forward_calls\": " << report.postfit_forward_calls
        << ",\n  \"postfit_adjoint_calls\": " << report.postfit_adjoint_calls
        << ",\n  \"postfit_jvp_calls\": " << report.postfit_jvp_calls
        << ",\n  \"postfit_restoration_gradient_callbacks\": " << postfit.restoration_gradient_evaluations
        << ",\n  \"postfit_raw_evaluations\": " << (control.postfit_search=="structured" ? "null" : std::to_string(postfit.raw_evaluations))
        << ",\n  \"postfit_normal_evaluations\": " << (control.postfit_search=="structured" ? "null" : std::to_string(postfit.normal_evaluations))
        << ",\n  \"postfit_quadratic_rejections\": " << (control.postfit_search=="structured" ? "null" : std::to_string(postfit.quadratic_precheck_rejections))
        << ",\n  \"postfit_rejected_chains\": " << (control.postfit_search=="structured" ? "null" : std::to_string(postfit.rejected_chains))
        << ",\n  \"postfit_iterations\": " << (postfit.history.empty()?0:postfit.history.back().iteration)
        << ",\n  \"postfit_evaluations\": " << postfit.evaluations
        << ",\n  \"postfit_multiplier\": ";
  if (dual_mode_postfit) state << "null";
  else state << (postfit.history.empty()?0:postfit.history.back().multiplier);
  state << ",\n  \"postfit_q_kkt\": ";
  if (dual_mode_postfit && !modal_metrics) state << "null";
  else state << (postfit.history.empty()?0:postfit.history.back().kkt);
  state << ",\n  \"postfit_q_complementarity\": ";
  if (dual_mode_postfit && !modal_metrics) state << "null";
  else state << (postfit.history.empty()?0:postfit.history.back().complementarity);
  state << ",\n  \"postfit_final_phi_d\": " << rows.back().phi_d
        << ",\n  \"postfit_final_phi_m\": " << rows.back().phi_m;
  if (certified_postfit) {
    state << ",\n  \"postfit_certificate\": \""
          << certificate_label(report.final_checkpoint_certificate)
          << "\",\n  \"postfit_last_trial_certificate\": \""
          << certificate_label(report.last_trial_certificate)
          << "\",\n  \"postfit_certificate_attempts\": " << report.certificate_attempt;
    state << ",\n  \"phase_one_status\": \""
          << (report.phase_one_executed ? (phase_one.feasible ? "dual_target_verified" : "unresolved") : "not_run")
          << "\",\n  \"phase_one_steps\": " << phase_one.steps
          << ",\n  \"phase_one_excess_lower\": ";
    if(report.phase_one_executed && std::isfinite(phase_one.excess.lower))state<<phase_one.excess.lower;
    else state<<"null";
    state << ",\n  \"phase_one_excess_upper\": ";
    if(report.phase_one_executed && std::isfinite(phase_one.excess.upper))state<<phase_one.excess.upper;
    else state<<"null";
  }
  if (dual_mode_postfit) {
    state << ",\n  \"postfit_status\": \"" << (postfit.converged ? (certified_postfit ? "approximate_first_order_stationary" :
               "first_order_stationary") : "unresolved")
          << "\"" << ",\n  \"postfit_mode_target_met\": " << (report.postfit_modes_feasible ? "true" : "false")
          << ",\n  \"postfit_rms_te\": ";
    if (report.have_postfit_modal_rms) state << report.postfit_modal_rms[0]; else state << "null";
    state << ",\n  \"postfit_rms_tm\": ";
    if (report.have_postfit_modal_rms) state << report.postfit_modal_rms[1]; else state << "null";
    state << ",\n  \"postfit_multiplier_te\": ";
    if (modal_metrics) state << postfit.history.back().mode_multipliers[0]; else state << "null";
    state << ",\n  \"postfit_multiplier_tm\": ";
    if (modal_metrics) state << postfit.history.back().mode_multipliers[1]; else state << "null";
  }
  state
        << ",\n  \"rms_target\": " << control.rms_target
        << ",\n  \"data_target_tolerance\": " << static_cast<double>(discrepancy_tolerance)
        << ",\n  \"numeric_data_phi\": " << numeric_data_phi
        << ",\n  \"data_reference_phi\": " << std::max(0.0, adaptive_data_reference)
        << ",\n  \"initial_data_gradient_squared\": " << std::max(0.0, adaptive_initial_data_g2)
        << ",\n  \"preconditioner\": \"" << (control.probe_covariance_search ? "experimental_ps_model_plus_low_rank_probe_gn" : "data_diag_gn") << "\""
        << ",\n  \"stopping_metric\": \"" << (certified_postfit ? "hp3_interval_box_projected_l2_kkt_te_tm" : dual_mode_postfit ? "full_box_projected_ps_dual_kkt_te_tm" : control.postfit_refine ? "projected_raw_m_gradient_norm_relative_to_fixed_initial_reference" : (control.solve_before_refine ? "global_initial_h1_dual_projected_raw_m" : curvature_stabilized_model ? "level_initial_regularizer_dual_projected_raw_m" : "initial_gradient_energy")) << "\""
        << ",\n  \"stationarity_interpretation\": \"" << (certified_postfit ? "upper_bounds_in_full_log10_ps_space_with_fixed_roughness_scale" :
            control.solve_before_refine ? "relative_regularizer_dual_energy_fixed_coarsest_initial_reference_not_full_gn_or_kkt;non_nested_spaces_may_differ" : curvature_stabilized_model ? "fixed_regularizer_dual_level_initial_reference_for_cooling_not_full_gn_or_kkt" : "legacy_initial_gradient_reference") << "\""
        << ",\n  \"profiled_coarse_gauss_newton\": " << (background ? "true" : "false")
        << ",\n  \"coarse_update\": \"" << control.coarse_update << "\""
        << ",\n  \"gncg_cost_stops\": " << gn_cost_stops
        << ",\n  \"coarse_current_proposals\": " << current_proposals
        << ",\n  \"coarse_current_accepts\": " << current_accepts
        << ",\n  \"coarse_joint_proposals\": " << joint_proposals
        << ",\n  \"coarse_joint_accepts\": " << joint_accepts
        << ",\n  \"coarse_joint_retries\": " << joint_retries
        << ",\n  \"coarse_startup_planes\": " << startup_planes
        << ",\n  \"coarse_band_directions\": " << band_directions
        << ",\n  \"coarse_region_releases\": " << active_details.size()
        << ",\n  \"coarse_region_detail_attempts\": " << detail_attempts
        << ",\n  \"coarse_amplitude_profile_checks\": " << amplitude_profile_checks
        << ",\n  \"coarse_amplitude_profile_forwards\": " << amplitude_profile_forwards
        << ",\n  \"minimum_structure_finish\": " << (minimum_structure ? "true" : "false")
        << ",\n  \"coarse_direct_discrepancy_attempts\": " << direct_attempts
        << ",\n  \"coarse_path_profiles\": " << path_profiles
        << ",\n  \"coarse_path_trials\": " << path_trials
        << ",\n  \"coarse_path_accepts\": " << path_accepts
        << ",\n  \"coarse_direct_discrepancy_forwards\": " << direct_forwards
        << ",\n  \"coarse_direct_discrepancy_tangents\": " << direct_tangents
        << ",\n  \"coarse_direct_discrepancy_accepted\": " << (direct_accepted ? "true" : "false")
        << ",\n  \"coarse_region_extra_frequency_tangents\": " << enrichment_frequency_work
        << ",\n  \"coarse_region_rescues\": " << region_rescues
        << ",\n  \"coarse_structure_active\": " << (structure_active ? "true" : "false")
        << ",\n  \"spectral_tangents\": " << spectral_tangents
        << ",\n  \"spectral_adjoints\": " << spectral_adjoints
        << ",\n  \"spectral_frequency_products\": " << spectral_frequency_products
        << ",\n  \"lambda_cooling_gate\": \"" << (control.discrepancy_continuation ?
            "noise_limited_with_model_tradeoff_or_search_metric_dominance" : "regularization_dominates_inner_residual") << "\""
        << ",\n  \"early_cooling_steps\": " << early_cooling_steps
        << ",\n  \"acquisition_lbfgs_history\": " << options.lbfgs_history
        << ",\n  \"handoff_projection_steps\": " << handoff_projection_steps
        << ",\n  \"projected_value_trials\": " << out.projected_value_trials
        << ",\n  \"projected_rejected_trials\": " << out.projected_rejected_trials
        << ",\n  \"acquisition_jvp_calls\": " << handoff_jvp_calls
        << ",\n  \"search_jvp_calls\": " << search_jvp_calls
        << ",\n  \"search_adjoint_calls\": " << search_adjoint_calls
        << ",\n  \"search_budget_early_exits\": " << search_budget_early_exits
        << ",\n  \"second_step_corrected\": " << (out.second_step_corrected ? "true" : "false")
        << ",\n  \"search_metric_factorizations\": " << search_metric_factorizations
        << ",\n  \"search_metric_solves\": " << search_metric_solves
        << ",\n  \"stationarity_reference_energy\": " << stationarity_reference_energy
        << ",\n  \"stationarity_reference_objective\": " << stationarity_reference_objective
        << ",\n  \"stationarity_reference_origin\": \"" << (curvature_stabilized_model ? (stationarity_reference_energy>=0 ? "level_initial_accepted" : "not_evaluated") : !control.solve_before_refine ? "not_applicable" : (control.stationarity_reference_energy>=0 ? "inherited_derived" : "coarsest_initial_accepted")) << "\""
        << ",\n  \"probe_covariance_search_experimental\": " << (control.probe_covariance_search ? "true" : "false")
        << ",\n  \"initial_gradient_energy\": " << std::max(0.0, adaptive_initial_gradient_energy)
        << ",\n  \"initial_objective_reference\": " << std::max(0.0, adaptive_initial_objective_reference)
        << ",\n  \"data_evaluation_calls\": " << data_evaluation_calls
        << ",\n  \"data_with_gradient_calls\": " << data_with_gradient_calls
        << ",\n  \"probe_refresh_calls\": " << probe_refresh_calls
        << ",\n  \"probe_adjoint_columns\": " << probe_adjoint_columns
        << ",\n  \"evaluation_count_unit\": \"full_survey_data_gradient_calls_excluding_cache_not_native_frequency_factorizations\""
        << ",\n  \"cheap_probe_refreshes\": " << adaptive_probe_refreshes
        << ",\n  \"cheap_probe_covariance_columns\": " << adaptive_raw_probe_columns.size()
        << ",\n  \"cheap_probe_spd_floor\": " << adaptive_probe_floor
        << ",\n  \"data_diagonal_probes\": " << diag_probes
        << ",\n  \"data_diagonal_refresh_accepted_steps\": " << (control.discrepancy_continuation ? 0 : diag_probes)
        << ",\n  \"max_iter_per_objective\": " << (options.unlimited_iterations ? "null" : std::to_string(control.max_iter))
        << ",\n  \"iteration_budget_mode\": \"" << (options.unlimited_iterations ? "convergence" : "resource") << "\""
        << ",\n  \"n_data\": " << data.size() << ",\n  \"phi_unit\": " << phi_unit
        << ",\n  \"lambda_final\": " << lambda
        << ",\n  \"alpha_final\": " << lambda * phi_unit / static_cast<double>(data.size())
        << ",\n  \"optimality_tolerance\": " << std::sqrt(std::numeric_limits<float>::epsilon()) << "\n}\n";
  if (!state) {
    fail(status, 2, "failed to write adaptive state");
    return false;
  }
  return true;
}

}  // namespace invert_detail
}  // namespace inv2d
