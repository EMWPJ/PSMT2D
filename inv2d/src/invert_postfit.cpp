// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later
// See LICENSE and COPYING for full terms.

// Constrained post-fit minimum-structure refinement stage for invert_control
// (feasible_arc, structured_filtered, dual_mode_certified, and model_metric).

#include "inv2d/invert_detail.hpp"
#include "inv2d/bounds.hpp"
#include "inv2d/constrained.hpp"
#include "inv2d/hessian.hpp"
#include "inv2d/hp3_certificate.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/phase.hpp"
#include "inv2d/ps_regularization.hpp"
#include "inv2d/soft_l1.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace invert_detail {

int run_postfit_refinement(PostfitContext& ctx) {
  const Control& control = ctx.control;
  InvertStatus& status = ctx.status;
  ForwardMesh& mesh = ctx.mesh;
  const Mesh& earth = ctx.earth;
  const std::vector<int>& full = ctx.full;
  const int ne = ctx.ne;
  std::vector<Datum>& data = ctx.data;
  std::vector<double>& freqs = ctx.freqs;
  const std::vector<Datum>& all_data = ctx.all_data;
  const std::vector<double>& all_freqs = ctx.all_freqs;
  const ForwardRequest& request = ctx.request;
  const ModelHessian& H = ctx.H;
  const std::vector<double>& prior = ctx.prior;
  const std::unique_ptr<PSRegularization>& ps_regularizer = ctx.ps_regularizer;
  const bool smooth_model = ctx.smooth_model;
  const bool certified_postfit = ctx.certified_postfit;
  const bool dual_mode_postfit = ctx.dual_mode_postfit;
  const bool log10_coordinates = ctx.log10_coordinates;
  const int diag_probes = ctx.diag_probes;
  double& lambda = ctx.lambda;
  const double phi_unit = ctx.phi_unit;
  const long double postfit_limit = ctx.postfit_limit;
  int& code = ctx.code;
  std::string& reason = ctx.reason;
  std::string& error = ctx.error;
  bool& adaptive_final_stationary = ctx.adaptive_final_stationary;
  bool& optimality_evaluated = ctx.optimality_evaluated;
  std::vector<double>& final_y = ctx.final_y;
  std::vector<double>& accepted_y = ctx.accepted_y;
  bool& have_eval = ctx.have_eval;
  std::vector<Prediction>& accepted_pred = ctx.accepted_pred;
  std::vector<LogRow>& rows = ctx.rows;
  std::size_t& data_evaluation_calls = ctx.data_evaluation_calls;
  std::size_t& data_with_gradient_calls = ctx.data_with_gradient_calls;
  std::size_t& probe_adjoint_columns = ctx.probe_adjoint_columns;
  ConstrainedResult& postfit = ctx.postfit;
  bool& postfit_executed = ctx.postfit_executed;
  int& postfit_diagonal_refreshes = ctx.postfit_diagonal_refreshes;
  int& postfit_covariance_columns = ctx.postfit_covariance_columns;
  std::size_t& postfit_forward_calls = ctx.postfit_forward_calls;
  std::size_t& postfit_adjoint_calls = ctx.postfit_adjoint_calls;
  std::size_t& postfit_jvp_calls = ctx.postfit_jvp_calls;
  double& postfit_initial_phi_d = ctx.postfit_initial_phi_d;
  double& postfit_initial_phi_m = ctx.postfit_initial_phi_m;
  std::array<double, 2>& postfit_modal_rms = ctx.postfit_modal_rms;
  bool& have_postfit_modal_rms = ctx.have_postfit_modal_rms;
  bool& postfit_modes_feasible = ctx.postfit_modes_feasible;
  Hp3Verdict& final_checkpoint_certificate = ctx.final_checkpoint_certificate;
  Hp3Verdict& last_trial_certificate = ctx.last_trial_certificate;
  int& certificate_attempt = ctx.certificate_attempt;
  bool& phase_one_executed = ctx.phase_one_executed;
  Hp3PhaseOneResult& phase_one = ctx.phase_one;
  auto& apply_y = ctx.apply_y;
  auto& run_data = ctx.run_data;
  (void)log10_coordinates;
  (void)lambda;
  (void)phi_unit;

    if (dual_mode_postfit) { data=all_data;freqs=all_freqs; }
    postfit_executed=true;
    const auto postfit_t0=std::chrono::steady_clock::now();
    const auto postfit_f0=data_evaluation_calls,postfit_a0=data_with_gradient_calls,postfit_p0=probe_adjoint_columns;
    if (!control.postfit_only) apply_y(final_y);
    std::vector<double> start(static_cast<size_t>(ne));
    for(int i=0;i<ne;++i)start[i]=std::log10(mesh.rho[full[i]]);
    std::ofstream history(control.output_dir+"/refinement.txt");
    history<<"# iter evaluations model constraint multiplier q_kkt q_complementarity step rms phi_d phi_m";
    if(control.postfit_search == "feasible_arc" || control.postfit_search == "structured_filtered")history<<" forward_calls adjoint_calls jvp_calls elapsed_s";
    if(dual_mode_postfit)history<<" rms_te rms_tm constraint_te constraint_tm multiplier_te multiplier_tm kkt_evaluated";
    history<<"\n";
    history<<std::scientific<<std::setprecision(17);
    std::vector<double> post_diag,post_last_m,post_last_y;
    std::vector<std::vector<double>> post_columns;
    std::vector<Prediction> post_pred;
    std::unique_ptr<HP3DataSession> post_session;
    std::unique_ptr<PsRoughnessCertificate> roughness_certificate;
    std::ofstream certificate_history,system_history,adjoint_systems,adjoint_rows,kkt_history,direction_history;
    ModelHessian roughness_hessian;
    Hp3Verdict current_certificate=Hp3Verdict::unresolved;
    Hp3MisfitCertificate current_verified_fit;
    if (certified_postfit) {
      try {
        roughness_certificate.reset(new PsRoughnessCertificate(earth,control.weight_y,control.weight_z));
        ps_regularizer->roughness_hessian(roughness_hessian);
      } catch (const std::exception& ex) {
        fail(status,2,ex.what());return 2;
      }
      certificate_history.open(control.output_dir+"/refinement_certificate.txt");
      system_history.open(control.output_dir+"/refinement_systems.txt");
      certificate_history<<std::scientific<<std::setprecision(17)
          <<"# attempt initial te_n te_sse_lo te_sse_hi te_verdict tm_n tm_sse_lo tm_sse_hi tm_verdict roughness_delta_lo roughness_delta_hi alpha margin width_target precision_met refined verdict\n";
      system_history<<std::scientific<<std::setprecision(17)
          <<"# attempt mode frequency residual_l2_upper coercivity_lower enclosure_available\n";
      adjoint_systems.open(control.output_dir+"/refinement_adjoint_systems.txt");
      adjoint_rows.open(control.output_dir+"/refinement_adjoint_rows.bin",std::ios::binary);
      kkt_history.open(control.output_dir+"/refinement_kkt.txt");
      direction_history.open(control.output_dir+"/refinement_direction.txt");
      direction_history<<std::scientific<<std::setprecision(17)
          <<"# accepted_attempt margin_lower margin_upper refined\n";
      adjoint_systems<<std::scientific<<std::setprecision(17)
          <<"# attempt mode frequency rhs_l2_upper residual_l2_upper enclosure_available\n";
      adjoint_rows.write("HP3ADJ1\0",8);
      kkt_history<<std::scientific<<std::setprecision(17)
          <<"# attempt multiplier_te multiplier_tm roughness_gradient_error te_gradient_error tm_gradient_error stationarity_upper complementarity_upper available\n";
    }
    auto persist_arc_cost = [&]() {
      if(!post_session && control.postfit_search!="structured_filtered")return;
      const std::string path=control.output_dir+"/operation_counts.json";
      {std::ofstream count(path+".tmp");count<<"{\"forward_calls\":"<<(post_session?post_session->full_forward_calls():data_evaluation_calls-postfit_f0)
          <<",\"adjoint_calls\":"<<(post_session?post_session->adjoint_calls():data_with_gradient_calls-postfit_a0+probe_adjoint_columns-postfit_p0)<<",\"jvp_calls\":"<<(post_session?post_session->jvp_calls():0)
          <<",\"elapsed_s\":"<<std::setprecision(17)<<std::chrono::duration<double>(std::chrono::steady_clock::now()-postfit_t0).count()
          <<",\"scope\":\"completed full-survey operations; in-flight operation excluded\"}\n";}
      if(std::rename((path+".tmp").c_str(),path.c_str())!=0)throw std::runtime_error("cannot persist arc operation counts");
    };
    double post_phi_d=0,post_phi_m=0;
    int post_diag_at=-1;
    int post_accepted_count=0;
    auto post_objective=[&](const std::vector<double>&m)->ConstrainedEvaluation {
      std::vector<double>yy(static_cast<size_t>(ne));
      for(int i=0;i<ne;++i){
        // Set the forward field directly in m; latent coordinates only label
        // the adjoint chain and must not round-trip perturb the checkpoint.
        const double rho=std::pow(10.,m[i]);mesh.rho[full[i]]=rho;
        yy[i]=std::max(-60.,std::min(60.,y_from_rho(rho,control.rho_min,control.rho_max)));
      }
      const bool model_metric_search = control.postfit_search == "model_metric";
      bool probe=!model_metric_search && (post_diag.empty() || post_accepted_count>=post_diag_at+diag_probes);
      if(model_metric_search && post_diag.empty())post_diag.assign(ne,0.0);
      std::vector<double>dy,node_diag;std::vector<std::vector<double>>node_probes;double pd=0;std::vector<Prediction>pred;
      if(run_data(yy,true,dy,pd,&pred,probe?diag_probes:0,probe?&node_diag:nullptr,false,probe?&node_probes:nullptr,nullptr,nullptr)!=0)
        throw std::runtime_error(error.empty()?"postfit forward failed":error);
      persist_arc_cost();
      ConstrainedEvaluation e;e.exact_quadratic_model=smooth_model;e.model_gradient.resize(ne);e.constraint_gradient.resize(ne);
      if(probe){post_diag.resize(ne);post_columns.assign(node_probes.size(),std::vector<double>(ne));postfit_covariance_columns=static_cast<int>(node_probes.size());post_diag_at=post_accepted_count;++postfit_diagonal_refreshes;}
      for(int i=0;i<ne;++i){
        double D=dm_dy(yy[i],mesh.rho[full[i]],control.rho_min,control.rho_max);
        if(!(D>0)||!std::isfinite(D))throw std::runtime_error("postfit derivative chain invalid");
        e.constraint_gradient[i]=(dy[full[i]]/D)/static_cast<double>(postfit_limit);
        if(probe){
          post_diag[i]=(node_diag[full[i]]/D/D)/static_cast<double>(postfit_limit);
          const double scale=std::sqrt(2./(diag_probes*static_cast<double>(postfit_limit)))/D;
          for(size_t p=0;p<node_probes.size();++p)post_columns[p][i]=node_probes[p][full[i]]*scale;
        }
      }
      e.data_diagonal=post_diag;e.data_columns=post_columns;
      std::vector<double>gm;double pm=0;
      if(smooth_model){e.curvature=H;std::vector<double>delta=m;for(int i=0;i<ne;++i)delta[i]-=prior[i];hessian_times(H,delta,gm);pm=.5*dot(delta,gm);}
      else ps_regularizer->evaluate(m,prior,PSGradientPenalty::Support,pm,gm,e.curvature,true);
      e.model=pm/phi_unit;
      e.constraint=static_cast<double>((static_cast<long double>(pd)-postfit_limit)/postfit_limit);
      for(int i=0;i<ne;++i)e.model_gradient[i]=gm[i]/phi_unit;
      for(double&v:e.curvature.value)v/=phi_unit;
      post_last_m=m;post_last_y=yy;post_phi_d=pd;post_phi_m=pm;post_pred=std::move(pred);
      return e;
    };
    // The feasible-arc oracle keeps one native bank. Base JVPs must be taken
    // before trial value calls; accepted gradients reuse the current trial LU.
    auto full_model = [&](const std::vector<double>& m) {
      if(m.size()!=static_cast<size_t>(ne))throw std::runtime_error("arc model size");
      std::vector<double> all(mesh.rho.size());
      for(size_t i=0;i<all.size();++i)all[i]=std::log10(mesh.rho[i]);
      for(int i=0;i<ne;++i)all[full[i]]=m[i];
      return all;
    };
    auto arc_data = [&](const std::vector<double>& m,bool gradient,double& pd,
                        std::vector<double>& gm,std::vector<double>& residual,
                        std::vector<Prediction>& pred) {
      if(!post_session)post_session.reset(new HP3DataSession(mesh,data,freqs,request));
      const auto f0=post_session->full_forward_calls(),a0=post_session->adjoint_calls();
      auto all=full_model(m);
      const int rc=post_session->evaluate(all,gradient,pd,gm,residual,pred,error);
      data_evaluation_calls+=post_session->full_forward_calls()-f0;
      data_with_gradient_calls+=post_session->adjoint_calls()-a0;
      persist_arc_cost();
      if(rc)throw std::runtime_error(error.empty()?"arc data evaluation failed":error);
      for(int i=0;i<ne;++i)mesh.rho[full[i]]=std::pow(10.,m[i]);
    };
    auto certify_trial = [&](const std::vector<double>& from,const std::vector<double>& trial,
                              double alpha,double margin) {
      const bool initial=from==trial;
      const auto change=initial ? Hp3Bounds{0.,0.} : roughness_certificate->change(from,trial);
      const double width=hp3_trial_width_target(alpha,margin);
      Hp3MisfitCertificate enclosure;
      auto read_fit=[&](bool refine,Hp3MisfitCertificate& fit) {
        std::string diagnostic;
        const bool ok=post_session && !post_session->certify_misfit(full_model(trial),fit,diagnostic,refine);
        if(!diagnostic.empty())std::fprintf(stderr,"HP3 certificate: %s\n",diagnostic.c_str());
        return ok;
      };
      if(!read_fit(false,enclosure))enclosure={};
      std::array<Hp3Verdict,2> mode;
      auto decide=[&] {
        for(int k=0;k<2;++k)mode[k]=hp3_budget(enclosure.sum_squares[k],enclosure.count[k],control.rms_target);
        if(initial) {
          if(mode[0]==Hp3Verdict::fail || mode[1]==Hp3Verdict::fail)return Hp3Verdict::fail;
          if(mode[0]==Hp3Verdict::pass && mode[1]==Hp3Verdict::pass)return Hp3Verdict::pass;
          return Hp3Verdict::unresolved;
        }
        return hp3_accept_step(mode[0],mode[1],change,alpha,margin,phi_unit);
      };
      current_certificate=decide();
      bool precision=hp3_trial_precision(enclosure,control.rms_target,change,phi_unit,width);
      bool refined=false;
      if(current_certificate==Hp3Verdict::unresolved && !precision) {
        refined=true;
        Hp3MisfitCertificate tighter;
        if(read_fit(true,tighter)) {
          for(int k=0;k<2;++k) if(enclosure.count[k] && enclosure.count[k]==tighter.count[k]) {
            auto& next=tighter.sum_squares[k];
            next.lower=std::max(next.lower,enclosure.sum_squares[k].lower);
            next.upper=std::min(next.upper,enclosure.sum_squares[k].upper);
            if(next.lower>next.upper)next={};
          }
          enclosure=std::move(tighter);
          current_certificate=decide();
          precision=hp3_trial_precision(enclosure,control.rms_target,change,phi_unit,width);
        }
      }
      if(current_certificate==Hp3Verdict::pass)current_verified_fit=enclosure;
      last_trial_certificate=current_certificate;
      const int attempt=++certificate_attempt;
      certificate_history<<attempt<<" "<<initial;
      for(int k=0;k<2;++k) certificate_history<<" "<<enclosure.count[k]
          <<" "<<enclosure.sum_squares[k].lower<<" "<<enclosure.sum_squares[k].upper
          <<" "<<certificate_label(mode[k]);
      certificate_history<<" "<<change.lower<<" "<<change.upper<<" "<<alpha<<" "<<margin<<" "<<width
          <<" "<<precision<<" "<<refined<<" "<<certificate_label(current_certificate)<<"\n";
      for(const auto& system:enclosure.systems)
        system_history<<attempt<<" "<<(system.mode==0?"TE":"TM")<<" "<<system.frequency
            <<" "<<system.residual_upper<<" "<<system.coercivity_lower<<" "<<system.available<<"\n";
      certificate_history.flush();system_history.flush();
      if(!certificate_history || !system_history)
        throw std::runtime_error("cannot persist HP3 certificate");
      return Hp3TrialDecision{current_certificate,precision};
    };
    ConstrainedOracle arc_oracle;
    arc_oracle.gradient = [&](const std::vector<double>& m) {
      const bool exact_prior=m==prior;
      std::vector<double> raw,residual;std::vector<Prediction> pred;double pd=0;
      // A feasible exact prior minimizes the nonnegative SPD model term
      // globally. Its zero-multiplier KKT certificate needs no data derivative.
      arc_data(m,!exact_prior,pd,raw,residual,pred);
      if(exact_prior)raw.assign(mesh.rho.size(),0.);
      if(raw.size()!=mesh.rho.size())throw std::runtime_error("arc raw gradient size");
      ConstrainedEvaluation e;e.exact_quadratic_model=true;e.curvature=H;
      e.known_unconstrained_model_minimum=exact_prior;
      std::vector<double> delta=m,gm;for(int i=0;i<ne;++i)delta[i]-=prior[i];
      hessian_times(H,delta,gm);const double pm=.5*dot(delta,gm);
      e.model=pm/phi_unit;e.constraint=static_cast<double>((static_cast<long double>(pd)-postfit_limit)/postfit_limit);
      e.model_gradient.resize(ne);e.constraint_gradient.resize(ne);
      if(!exact_prior && (post_diag.empty() || post_accepted_count>=post_diag_at+diag_probes)){
        std::vector<std::vector<double>> columns;
        const auto a0=post_session->adjoint_calls();
        const int rc=post_session->probe_columns(full_model(m),diag_probes,columns,error);
        probe_adjoint_columns+=post_session->adjoint_calls()-a0;
        persist_arc_cost();
        if(rc)throw std::runtime_error(error.empty()?"arc curvature probes failed":error);
        post_diag.assign(ne,0.);post_columns.assign(columns.size(),std::vector<double>(ne));
        const double scale=std::sqrt(2./(diag_probes*static_cast<double>(postfit_limit)));
        for(size_t p=0;p<columns.size();++p)for(int i=0;i<ne;++i){
          const double v=columns[p][full[i]]*scale;
          post_columns[p][i]=v;post_diag[i]+=v*v;
        }
        post_diag_at=post_accepted_count;++postfit_diagonal_refreshes;
        postfit_covariance_columns=static_cast<int>(columns.size());
      }
      e.data_diagonal=post_diag;e.data_columns=post_columns;
      for(int i=0;i<ne;++i){e.model_gradient[i]=gm[i]/phi_unit;e.constraint_gradient[i]=raw[full[i]]/static_cast<double>(postfit_limit);}
      for(double& v:e.curvature.value)v/=phi_unit;
      const double norm=std::sqrt(static_cast<double>(postfit_limit));
      e.residuals=std::move(residual);for(double& v:e.residuals)v/=norm;
      post_last_m=m;post_last_y.resize(ne);
      for(int i=0;i<ne;++i)post_last_y[i]=std::max(-60.,std::min(60.,y_from_rho(mesh.rho[full[i]],control.rho_min,control.rho_max)));
      post_phi_d=pd;post_phi_m=pm;post_pred=std::move(pred);
      return e;
    };
    arc_oracle.value = [&](const std::vector<double>& m) {
      std::vector<double> unused,residual;std::vector<Prediction> pred;double pd=0;
      arc_data(m,false,pd,unused,residual,pred);
      return static_cast<double>((static_cast<long double>(pd)-postfit_limit)/postfit_limit);
    };
    arc_oracle.constraint_gradient = [&](const std::vector<double>& m) {
      // Upgrade this trial's value-only LU to one data JT. Do not refresh
      // probes, append secants or replace the accepted-output cache here.
      std::vector<double> raw,residual;std::vector<Prediction> pred;double pd=0;
      arc_data(m,true,pd,raw,residual,pred);
      if(raw.size()!=mesh.rho.size())throw std::runtime_error("arc restoration gradient size");
      std::vector<double> out(ne);
      for(int i=0;i<ne;++i)out[i]=raw[full[i]]/static_cast<double>(postfit_limit);
      return out;
    };
    arc_oracle.jvp = [&](const std::vector<double>& at,const std::vector<double>& d) {
      if(!post_session || d.size()!=static_cast<size_t>(ne))throw std::runtime_error("arc JVP state/shape");
      std::vector<double> direction(mesh.rho.size(),0.),out;
      for(int i=0;i<ne;++i)direction[full[i]]=d[i];
      if(post_session->jvp(full_model(at),direction,out,error))throw std::runtime_error(error.empty()?"arc JVP failed":error);
      persist_arc_cost();
      const double norm=std::sqrt(static_cast<double>(postfit_limit));for(double& v:out)v/=norm;
      return out;
    };
    std::array<double,2> current_modal_rms{};
    bool have_current_modes=false,current_modes_feasible=false;
    std::vector<size_t> observation_modes;
    std::array<long double,2> mode_limits{};
    if (dual_mode_postfit) {
      std::array<size_t,2> counts{};
      for (const auto& datum:data) {
        const bool te=datum.q==Quantity::Log10RhoTe || datum.q==Quantity::PhaseTe;
        const bool tm=datum.q==Quantity::Log10RhoTm || datum.q==Quantity::PhaseTm;
        if (!te && !tm) {
          fail(status,2,"dual-mode postfit only supports TE/TM data");return 2;
        }
        const size_t mode=te?0:1;
        observation_modes.push_back(mode);++counts[mode];
      }
      if (!counts[0] || !counts[1]) {
        fail(status,2,"dual-mode postfit requires both TE and TM observations");return 2;
      }
      for (size_t k=0;k<2;++k)
        mode_limits[k]=static_cast<long double>(counts[k])*control.rms_target*control.rms_target;
    }
    DualModeObjective modal_objective = [&](const std::vector<double>& m,bool derivatives) {
      std::vector<double> unused,residual;
      std::vector<Prediction> pred;
      double pd=0.;
      arc_data(m,false,pd,unused,residual,pred);
      if (residual.size()!=data.size()) throw std::runtime_error("modal data row mismatch");
      DualModeEvaluation evaluation;
      std::array<long double,2> squared{};
      for (size_t i=0;i<residual.size();++i) {
        const long double value=residual[i];
        squared[observation_modes[i]]+=value*value;
        if (data[i].q==Quantity::PhaseTe || data[i].q==Quantity::PhaseTm) {
          const long double degrees=std::abs(value)*data[i].sigma;
          const double roundoff=64.*std::numeric_limits<double>::epsilon()*90.;
          if (!certified_postfit && std::abs(degrees-90.L)<=roundoff)
            evaluation.differentiable=false;
        }
      }
      for (size_t k=0;k<2;++k) {
        evaluation.constraints[k]=static_cast<double>((squared[k]-mode_limits[k])/mode_limits[k]);
        current_modal_rms[k]=control.rms_target*static_cast<double>(std::sqrt(squared[k]/mode_limits[k]));
      }
      have_current_modes=true;
      current_modes_feasible=(squared[0]<=mode_limits[0] && squared[1]<=mode_limits[1]);
      auto delta=m;
      for (size_t i=0;i<m.size();++i) delta[i]-=prior[i];
      hessian_times(H,delta,evaluation.model_gradient);
      post_phi_m=.5*dot(delta,evaluation.model_gradient);
      if (certified_postfit) {
        hessian_times(roughness_hessian,m,evaluation.model_gradient);
        evaluation.model=.5*dot(m,evaluation.model_gradient)/phi_unit;
      } else evaluation.model=post_phi_m/phi_unit;
      for (double& v:evaluation.model_gradient) v/=phi_unit;
      post_last_m=m;post_last_y.resize(ne);
      for (int i=0;i<ne;++i)
        post_last_y[i]=log10_coordinates?m[i]:std::max(-60.,std::min(60.,
            y_from_rho(mesh.rho[full[i]],control.rho_min,control.rho_max)));
      post_phi_d=pd;post_pred=std::move(pred);
      if (!derivatives || !evaluation.differentiable)
        return evaluation;
      if (!certified_postfit && m==prior && current_modes_feasible) {
        for (auto& g:evaluation.constraint_gradients) g.assign(ne,0.);
        return evaluation;
      }
      const auto all=full_model(m);
      for (size_t k=0;k<2;++k) {
        std::vector<double> covector(residual.size(),0.),raw;
        for (size_t i=0;i<residual.size();++i) if (observation_modes[i]==k)
          covector[i]=static_cast<double>(2.L*residual[i]/mode_limits[k]);
        const auto before=post_session->adjoint_calls();
        const int rc=post_session->vjp(all,covector,raw,error);
        data_with_gradient_calls+=post_session->adjoint_calls()-before;
        persist_arc_cost();
        if (rc || raw.size()!=mesh.rho.size())
          throw std::runtime_error(error.empty()?"dual-mode VJP failed":error);
        auto& g=evaluation.constraint_gradients[k];g.resize(ne);
        for (int i=0;i<ne;++i) g[i]=raw[full[i]];
      }
      return evaluation;
    };
    ConstrainedOptions co;co.lower=std::log10(control.rho_min);co.upper=std::log10(control.rho_max);
    if (!dual_mode_postfit) co.initial_multiplier=static_cast<double>(postfit_limit)/(lambda*phi_unit);
    co.max_iter=control.postfit_max_iter;
    co.exact_model_precheck=control.postfit_search=="structured_filtered";
    int stationary_attempt=-1;
    Hp3MisfitCertificate stationary_fit;
    std::vector<Hp3Bounds> certified_roughness;
    std::array<std::vector<Hp3Bounds>,2> certified_gradients;
    std::array<double,3> gradient_errors{};
    bool stationary_refined=false;
    auto prepare_current_certificate=[&](const std::vector<double>& m,const DualModeEvaluation& e,
                                         bool refine) {
      if(stationary_attempt!=certificate_attempt || (refine && !stationary_refined)) {
        if(stationary_attempt!=certificate_attempt) {
          stationary_fit=current_verified_fit;certified_gradients={};
          gradient_errors.fill(std::numeric_limits<double>::infinity());
          certified_roughness=roughness_certificate->gradient(m,phi_unit);
          gradient_errors[0]=hp3_gradient_error(certified_roughness,e.model_gradient);
        }
        stationary_attempt=certificate_attempt;
        stationary_refined=refine;
        auto write_adjoint=[&](const Hp3AdjointSystemCertificate& system) {
          adjoint_systems<<stationary_attempt<<" "<<(system.mode==0 ? "TE" : "TM")<<" "
              <<system.frequency<<" "<<system.rhs_upper<<" "<<system.residual_upper<<" "
              <<system.available<<"\n";
          if(system.rhs.empty())return;
          const std::uint32_t header[3]={static_cast<std::uint32_t>(stationary_attempt),
              static_cast<std::uint32_t>(system.mode),static_cast<std::uint32_t>(system.rhs.size())};
          adjoint_rows.write(reinterpret_cast<const char*>(header),sizeof(header));
          adjoint_rows.write(reinterpret_cast<const char*>(&system.frequency),sizeof(double));
          for(std::size_t i=0;i<system.rhs.size();++i) {
            const auto& a=system.rhs[i];
            const auto& r=system.residual[i];
            const double line[8]={a.real.lower,a.real.upper,a.imag.lower,a.imag.upper,
                r.real.lower,r.real.upper,r.imag.lower,r.imag.upper};
            adjoint_rows.write(reinterpret_cast<const char*>(line),sizeof(line));
          }
        };
        Hp3GradientCertificate envelope;
        Hp3MisfitCertificate fit;
        std::string diagnostic;
        const auto a0=post_session->adjoint_calls();
        const int rc=post_session->certify_gradient(full_model(m),control.rms_target,
            fit,envelope,diagnostic,write_adjoint,refine);
        data_with_gradient_calls+=post_session->adjoint_calls()-a0;
        persist_arc_cost();
        if(rc) {
          if(!diagnostic.empty())std::fprintf(stderr,"HP3 gradient certificate: %s\n",diagnostic.c_str());
        } else {
          for(int k=0;k<2;++k) {
            if(stationary_fit.count[k] && stationary_fit.count[k]==fit.count[k]) {
              auto& next=fit.sum_squares[k];
              next.lower=std::max(next.lower,stationary_fit.sum_squares[k].lower);
              next.upper=std::min(next.upper,stationary_fit.sum_squares[k].upper);
            }
            if(fit.sum_squares[k].lower>fit.sum_squares[k].upper) {
              fit.sum_squares[k]={};
              certified_gradients[k].clear();
              gradient_errors[k+1]=std::numeric_limits<double>::infinity();
              continue;
            }
            if(envelope.gradient[k].size()!=mesh.rho.size())continue;
            std::vector<Hp3Bounds> bounds;
            bounds.reserve(m.size());
            for(int id:full)bounds.push_back(envelope.gradient[k][id]);
            bool consistent=true;
            if(certified_gradients[k].size()==m.size()) {
              for(std::size_t i=0;i<m.size();++i) {
                bounds[i].lower=std::max(bounds[i].lower,certified_gradients[k][i].lower);
                bounds[i].upper=std::min(bounds[i].upper,certified_gradients[k][i].upper);
                consistent=consistent && bounds[i].lower<=bounds[i].upper;
              }
            }
            if(!consistent)bounds.clear();
            certified_gradients[k]=std::move(bounds);
            gradient_errors[k+1]=hp3_gradient_error(certified_gradients[k],e.constraint_gradients[k]);
          }
          stationary_fit=std::move(fit);
        }
        adjoint_systems.flush();adjoint_rows.flush();
        if(!adjoint_systems || !adjoint_rows)throw std::runtime_error("cannot persist HP3 adjoint enclosures");
      }
    };
    auto certify_stationarity=[&](const std::vector<double>& m,const DualModeEvaluation& e,
                                  const std::array<double,2>& lambda) {
      prepare_current_certificate(m,e,false);
      // Require both smooth modal gradients, including for a zero-multiplier candidate.
      Hp3KktBounds proof;
      if(std::isfinite(gradient_errors[0]) && std::isfinite(gradient_errors[1])
          && std::isfinite(gradient_errors[2]))
        proof=hp3_kkt_bounds(m,co.lower,co.upper,certified_roughness,certified_gradients,
                            stationary_fit,control.rms_target,lambda);
      kkt_history<<stationary_attempt<<" "<<lambda[0]<<" "<<lambda[1];
      for(double error:gradient_errors)kkt_history<<" "<<error;
      kkt_history<<" "<<proof.stationarity_upper<<" "<<proof.complementarity_upper
                 <<" "<<proof.available<<"\n";
      kkt_history.flush();
      if(!kkt_history)throw std::runtime_error("cannot persist HP3 KKT enclosure");
      return proof;
    };
    auto propose_inward=[&](const std::vector<double>& m,const DualModeEvaluation& e) {
      prepare_current_certificate(m,e,false);
      auto direction=[&] {
        return hp3_feasible_direction(m,co.lower,co.upper,
            {{&certified_roughness,&certified_gradients[0],&certified_gradients[1]}},
            hp3_normalized_constraints(stationary_fit,control.rms_target));
      };
      auto step=direction();
      if(!(step.margin>0.) && step.margin_upper>0. && !stationary_refined) {
        prepare_current_certificate(m,e,true);
        step=direction();
      }
      direction_history<<certificate_attempt<<" "<<step.margin<<" "<<step.margin_upper
                       <<" "<<stationary_refined<<"\n";
      direction_history.flush();
      if(!direction_history)throw std::runtime_error("cannot persist HP3 direction certificate");
      return step;
    };
    auto accept_post=[&](const std::vector<double>&m,const ConstrainedRecord&r){
      // The callback is invoked only at the current truly feasible iterate.
      if(m!=post_last_m)throw std::runtime_error("postfit accepted cache mismatch");
      const double rms_now=std::sqrt(post_phi_d/static_cast<double>(data.size()));
      if (certified_postfit ? current_certificate!=Hp3Verdict::pass :
          dual_mode_postfit ? !current_modes_feasible : post_phi_d>postfit_limit)
        throw std::runtime_error("postfit accepted infeasible field");
      if (certified_postfit) final_checkpoint_certificate=current_certificate;
      if (dual_mode_postfit) {
        postfit_modal_rms=current_modal_rms;
        have_postfit_modal_rms=postfit_modes_feasible=true;
      }
      if(r.iteration==0){postfit_initial_phi_d=post_phi_d;postfit_initial_phi_m=post_phi_m;}
      double change=0;
      if(!accepted_y.empty())for(int i=0;i<ne;++i) {
        const double previous=dual_mode_postfit && log10_coordinates ? accepted_y[i] :
            std::log10(rho_stable(accepted_y[i],control.rho_min,control.rho_max));
        change=std::max(change,std::abs(m[i]-previous));
      }
      LogRow row;row.iter=rows.empty()?0:rows.back().iter+1;row.rms=rms_now;row.lambda=lambda;row.phi_d=post_phi_d;row.phi_m=post_phi_m;row.dlog=change;
      if(r.iteration>0||rows.empty())rows.push_back(row);
      accepted_pred=post_pred;accepted_y=post_last_y;final_y=post_last_y;have_eval=true;
      history<<r.iteration<<" "<<r.evaluations<<" "<<r.model<<" "<<r.constraint<<" ";
      if (dual_mode_postfit) history<<"nan "; // Two multipliers are recorded below.
      else history<<r.multiplier<<" ";
      if (dual_mode_postfit && !r.metrics_available) history<<"nan nan ";
      else history<<r.kkt<<" "<<r.complementarity<<" ";
      history<<r.step<<" "<<rms_now<<" "<<post_phi_d<<" "<<post_phi_m;
      if(control.postfit_search == "feasible_arc")history<<" "<<post_session->full_forward_calls()<<" "<<post_session->adjoint_calls()<<" "<<post_session->jvp_calls()<<" "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-postfit_t0).count();
      else if(control.postfit_search == "structured_filtered")history<<" "<<(data_evaluation_calls-postfit_f0)<<" "<<(data_with_gradient_calls-postfit_a0+probe_adjoint_columns-postfit_p0)<<" 0 "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-postfit_t0).count();
      if (dual_mode_postfit) {
        history<<" "<<current_modal_rms[0]<<" "<<current_modal_rms[1]
               <<" "<<r.mode_constraints[0]<<" "<<r.mode_constraints[1]<<" ";
        if (r.metrics_available) history<<r.mode_multipliers[0]<<" "<<r.mode_multipliers[1];
        else history<<"nan nan";
        history<<" "<<r.metrics_available;
      }
      history<<"\n";history.flush();
      const std::string checkpoint=control.output_dir+"/accepted_model.mesh";
      std::string checkpoint_error;
      if(!write_mesh(checkpoint+".tmp",mesh,checkpoint_error) ||
         std::rename((checkpoint+".tmp").c_str(),checkpoint.c_str())!=0)
        throw std::runtime_error(checkpoint_error.empty()?"cannot persist accepted postfit checkpoint":checkpoint_error);
      if(control.postfit_search=="structured_filtered"){
        const std::string immutable=control.output_dir+"/accepted_iter_"+std::to_string(r.iteration)+".mesh";
        if(!write_mesh(immutable,mesh,checkpoint_error))throw std::runtime_error(checkpoint_error);
      }
      ++post_accepted_count;
      if (dual_mode_postfit) {
        std::fprintf(stderr,"postfit %d eval %d TE %.12g TM %.12g R %.12g",
            r.iteration,r.evaluations,current_modal_rms[0],current_modal_rms[1],post_phi_m);
        if (r.metrics_available)
          std::fprintf(stderr," KKT %.6g comp %.6g\n",r.kkt,r.complementarity);
        else std::fprintf(stderr," KKT unavailable\n");
      } else {
        std::fprintf(stderr,"postfit %d eval %d rms %.12g R %.12g mu %.6g KKT %.6g comp %.6g\n",
            r.iteration,r.evaluations,rms_now,post_phi_m,r.multiplier,r.kkt,r.complementarity);
      }
      std::fflush(stderr);
    };
    if (dual_mode_postfit) {
      if (certified_postfit) {
        phase_one_executed=true;
        std::ofstream fit_history(control.output_dir+"/feasibility.txt");
        fit_history<<std::scientific<<std::setprecision(17)
            <<"# accepted_step excess_lo excess_hi g_te_lo g_te_hi g_tm_lo g_tm_hi rms_te_center rms_tm_center\n";
        auto phase_one_oracle=[&](const std::vector<double>& m,bool gradients,bool refine) {
          modal_objective(m,false);
          Hp3PhaseOneEvaluation value;
          Hp3MisfitCertificate fit;
          Hp3GradientCertificate envelope;
          std::string diagnostic;
          const auto a0=post_session->adjoint_calls();
          const auto all=full_model(m);
          const int rc=gradients ?
              post_session->certify_gradient(all,control.rms_target,fit,envelope,diagnostic,{},refine) :
              post_session->certify_misfit(all,fit,diagnostic,refine);
          data_with_gradient_calls+=post_session->adjoint_calls()-a0;
          persist_arc_cost();
          if(rc) {
            if(!diagnostic.empty())std::fprintf(stderr,"HP3 phase I: %s\n",diagnostic.c_str());
            return value;
          }
          value.constraints=hp3_normalized_constraints(fit,control.rms_target);
          for(int k=0;k<2;++k) if(envelope.gradient[k].size()==mesh.rho.size()) {
            value.gradients[k].reserve(m.size());
            for(int id:full)value.gradients[k].push_back(envelope.gradient[k][id]);
          }
          return value;
        };
        auto phase_one_checkpoint=[&](const std::vector<double>& m,int step,
                                      const std::array<Hp3Bounds,2>& modes) {
          const auto excess=hp3_common_excess(modes);
          if(m!=post_last_m)throw std::runtime_error("HP3 phase I checkpoint mismatch");
          LogRow row;
          row.iter=rows.empty()?0:rows.back().iter+1;
          row.phi_d=post_phi_d;row.phi_m=post_phi_m;row.lambda=lambda;
          row.rms=std::sqrt(post_phi_d/static_cast<double>(data.size()));
          if(step>0 || rows.empty())rows.push_back(row);
          accepted_pred=post_pred;accepted_y=post_last_y;final_y=post_last_y;have_eval=true;
          postfit_modal_rms=current_modal_rms;have_postfit_modal_rms=true;
          postfit_initial_phi_d=post_phi_d;postfit_initial_phi_m=post_phi_m;
          fit_history<<step<<" "<<excess.lower<<" "<<excess.upper;
          for(const auto& mode:modes) fit_history<<" "<<mode.lower<<" "<<mode.upper;
          fit_history<<" "<<current_modal_rms[0]<<" "<<current_modal_rms[1]<<"\n";
          fit_history.flush();
          if(!fit_history)throw std::runtime_error("cannot persist the HP3 phase I certificate");
        };
        phase_one=hp3_find_feasible(phase_one_oracle,start,co.lower,co.upper,co.max_iter,
                                   phase_one_checkpoint);
        start=phase_one.model;
        if(co.max_iter>0) {
          co.max_iter-=phase_one.steps;
          if(co.max_iter==0)co.max_iter=-1; // Check stationarity without another model update.
        }
        if(!phase_one.feasible) {
          postfit.m=start;postfit.reason=phase_one.reason;
        }
      }
      if(!certified_postfit || phase_one.feasible) {
        ModelHessian curvature=H;
        for (double& v:curvature.value) v/=phi_unit;
        postfit=refine_dual_mode(modal_objective,start,curvature,co,accept_post,
            certified_postfit ? Hp3TrialCertificate(certify_trial) : Hp3TrialCertificate{},
            certified_postfit ? Hp3StationarityOracle(certify_stationarity) : Hp3StationarityOracle{},
            certified_postfit ? Hp3DirectionOracle(propose_inward) : Hp3DirectionOracle{});
      }
      if (certified_postfit && postfit.history.empty()) {
        final_checkpoint_certificate=current_certificate;
        if (phase_one.feasible && postfit.m==phase_one.model) {
          // A failed smoothing attempt still leaves the verified phase-I model.
          if (current_certificate==Hp3Verdict::fail) {
            final_checkpoint_certificate=Hp3Verdict::unresolved;
            phase_one.feasible=false;
            postfit.reason="inconsistent HP3 certificates at the phase I handoff";
          } else final_checkpoint_certificate=Hp3Verdict::pass;
        }
      }
      if (certified_postfit && final_checkpoint_certificate==Hp3Verdict::pass)
        postfit_modes_feasible=true;
      if (certified_postfit && (final_checkpoint_certificate==Hp3Verdict::pass ||
          (phase_one_executed && have_postfit_modal_rms))) {
        const bool smoothing_point=final_checkpoint_certificate==Hp3Verdict::pass;
        const std::string path=control.output_dir+
            (smoothing_point ? "/accepted_model_log10.txt" : "/feasibility_model_log10.txt");
        const std::string temp=path+".tmp";
        std::ofstream coordinates(temp);
        coordinates<<"# full_node_id log10_rho\n"<<std::setprecision(std::numeric_limits<double>::max_digits10);
        for(int i=0;i<ne;++i)coordinates<<full[i]<<" "<<postfit.m[i]<<"\n";
        coordinates.close();
        if(!coordinates || std::rename(temp.c_str(),path.c_str())!=0) {
          postfit.converged=false;
          postfit.reason="cannot persist HP3 PS coordinates";
        }
      }
      if (postfit.history.empty() && (!certified_postfit || phase_one.feasible)
          && have_current_modes && post_last_m==start) {
        // An unaccepted starting checkpoint is diagnostic only.
        postfit_modal_rms=current_modal_rms;
        postfit_modes_feasible=certified_postfit ?
            final_checkpoint_certificate==Hp3Verdict::pass : current_modes_feasible;
        have_postfit_modal_rms=true;
        postfit_initial_phi_d=post_phi_d;postfit_initial_phi_m=post_phi_m;
        if (rows.empty()) {
          LogRow row;row.iter=0;row.lambda=lambda;row.phi_d=post_phi_d;row.phi_m=post_phi_m;
          row.rms=std::sqrt(post_phi_d/static_cast<double>(data.size()));rows.push_back(row);
          accepted_pred=post_pred;
        }
      }
    }
    else if(control.postfit_search == "feasible_arc" || (control.postfit_search == "structured_filtered" && control.forward_discretization=="hp3" && start==prior))postfit=refine_feasible_arc(arc_oracle,start,co,accept_post);
    else if(control.postfit_search == "model_metric")postfit=refine_model_metric(post_objective,start,co,accept_post);
    else postfit=refine_constrained(post_objective,start,co,accept_post);
    postfit_forward_calls=data_evaluation_calls-postfit_f0;
    postfit_adjoint_calls=data_with_gradient_calls-postfit_a0+probe_adjoint_columns-postfit_p0;
    if(post_session)postfit_jvp_calls=post_session->jvp_calls();
    optimality_evaluated = !dual_mode_postfit ||
        (!postfit.history.empty() && postfit.history.back().metrics_available);
    // Restore m exactly. A latent logistic round trip is unsuitable at hard bounds.
    for(int i=0;i<ne;++i)mesh.rho[full[i]]=std::pow(10.,postfit.m[i]);
    status.iterations+=(phase_one_executed ? phase_one.steps : 0)
        +(postfit.history.empty()?0:postfit.history.back().iteration);
    adaptive_final_stationary=postfit.converged;reason=postfit.reason;code=postfit.converged?0:2;
    if(!history){reason="cannot write postfit history";code=2;}
  return 0;
}

}  // namespace invert_detail
}  // namespace inv2d
