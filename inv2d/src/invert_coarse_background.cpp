// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/invert_session_context.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace invert_detail {

void InvertSessionContext::configure_coarse_background(OptimizeOptions& options) {
  if (!background) return;
  std::vector<std::size_t> frequency_index;
  frequency_index.reserve(data.size());
  for (const auto& datum : data) {
    const auto frequency = std::lower_bound(freqs.begin(), freqs.end(), datum.freq_hz);
    frequency_index.push_back(static_cast<std::size_t>(frequency - freqs.begin()));
  }
  auto correction = [this, frequency_index](const auto& point, const Eval& ev,
                      const auto& direction, int iteration, const Preconditioner& cg_inverse) {
    using Vector = std::vector<double>;
    const bool initial_gn = iteration==0 && (efficient_gncg || gn_start_krylov);
    const bool current_step = current_update || full_gncg || initial_gn || recycle;
    if (!current_step && !krylov_update && !iterative_gncg && !use_regions && !use_bands &&
        (ev.restart || ev.lambda != rows.front().lambda))
      return Vector{};
    Vector lower(ne), upper(ne);
    for (int i = 0; i < ne; ++i) {
      lower[i] = std::max(-1., log_min - point[i]);
      upper[i] = std::min(1., log_max - point[i]);
    }
    apply_y(point);
    const auto model = continuation_model();
    auto& session = retained_session();
    const auto weights = current_step ? std::vector<int>(freqs.size(), 1) :
                                        paired_frequency_weights(freqs.size(), iteration % 2 != 0);
    const auto subset = std::count_if(weights.begin(), weights.end(), [](int value) { return value > 0; });
    const double target=data.size()*control.rms_target*control.rms_target;
    const double gap=std::max(0.,rows.back().phi_d-target);
    const bool revisit=ev.lambda!=revisit_lambda || gap<=revisit_gap;
    const double fluctuation=std::sqrt(2.*data.size())*control.rms_target*control.rms_target;
    const double previous_progress=rows.size()>1 ? rows[rows.size()-2].phi_d-rows.back().phi_d : 0.;
    const bool close_to_target=gap<=std::max(previous_progress,fluctuation);
    // The allowance is one full set of frequency tangents per completed
    // full survey. Charge enrichment only, using operator calls, not time.
    const auto profile_frequency_count=amplitude_test ? freqs.size() : subset;
    const bool funded=guarded && revisit && (!amplitude_test || (close_to_target && !amplitude_profile_checks)) &&
        enrichment_frequency_work+profile_frequency_count*(regions->background_count()+active_details.size()+6)
        <=data_evaluation_calls*freqs.size();
    auto apply_tangent = [&](const Vector& d,bool full_survey) {
      Vector lifted(model.size(), 0.), image;
      for (int i = 0; i < ne; ++i) lifted[full[i]] = d[i];
      const auto before = session.jvp_calls();
      const auto started=Clock::now();
      const int rc = full_survey ? session.jvp(model, lifted, image, error) :
                                    session.jvp_selected(model, lifted, weights, image, error);
      const auto count = session.jvp_calls() - before;
      if (control.coarse_update!="control" && count) {
        coarse_tangent_seconds+=std::chrono::duration<double>(Clock::now()-started).count();
        timed_tangents+=count;
      }
      search_jvp_calls += count;
      spectral_tangents += count;
      spectral_frequency_products += count * (full_survey ? freqs.size() : subset);
      if (rc) throw std::runtime_error(error);
      return image;
    };
    auto native_tangent = [&](const Vector& d) {return apply_tangent(d,current_step);};
    adaptive_coarse_detail::TangentCache<decltype(native_tangent)> images(native_tangent,data.size());
    auto tangent=[&](const Vector& d) {return funded && !amplitude_test ? images.image(d) : native_tangent(d);};
    auto data_adjoint = [&](const Vector& w) {
      Vector raw, earth_nodes(ne);
      const auto before = session.adjoint_calls();
      const int rc = session.vjp(model, w, raw, error);
      const auto count = session.adjoint_calls() - before;
      search_adjoint_calls += count;
      spectral_adjoints += count;
      if (rc) throw std::runtime_error(error);
      for (int i = 0; i < ne; ++i) earth_nodes[i] = raw[full[i]];
      return earth_nodes;
    };
    auto normal = [&](const Vector& d) {
      Vector w = tangent(d), hd;
      for (std::size_t i = 0; i < w.size(); ++i) w[i] *= weights[frequency_index[i]];
      const auto raw = data_adjoint(w);
      model_product(d, hd);
      for (int i = 0; i < ne; ++i) hd[i] = ev.lambda * hd[i] + 2. * raw[i];
      return hd;
    };
    auto curvature = [&](const Vector& d) {
      const auto j = tangent(d);
      double sum = 0.;
      for (std::size_t i = 0; i < j.size(); ++i) sum += weights[frequency_index[i]] * j[i] * j[i];
      Vector hd;
      model_product(d, hd);
      return 2. * sum + ev.lambda * dot(d, hd);
    };
    auto inverse = [&](const Vector& rhs) {
      Vector result;
      preconditioner(rhs, result);
      return result;
    };
    if (recycle) {
      // Called only at accepted base points; reads residuals from retained factors with no extra forward solve.
      double value=0.;
      Vector unused,residual;
      std::vector<Prediction> predictions;
      const auto before=session.full_forward_calls();
      if (session.evaluate(model,false,value,unused,residual,predictions,error))
        throw std::runtime_error(error);
      if (session.full_forward_calls()!=before)
        throw std::runtime_error("recycled subspace lost the accepted model factorization");
      recycled->observe(point,residual,ev.lambda,phase_half_periods);
      auto step=recycled->step(ev.grad,direction,lower,upper,ev.lambda,tangent,[this](const std::vector<double>& d, std::vector<double>& r) { model_product(d, r); });
      if (!step.empty()) ++current_proposals;
      return step;
    }
    if (iterative_gncg || initial_gn) {
      const auto before = session.full_forward_calls();
      const bool meter = efficient_gncg && iteration>=2;
      double base_cpu = 0.;
      if (n_forward_cpu && n_adjoint_cpu) base_cpu = forward_cpu/n_forward_cpu + adjoint_cpu/n_adjoint_cpu;
      else if (n_joint_cpu) base_cpu = joint_cpu/n_joint_cpu;
      double product_cpu=0., previous_efficiency=0.;
      auto product = [&](const Vector& d) {
        if (!meter) return normal(d);
        const auto start = std::clock();
        auto action = normal(d);
        product_cpu += static_cast<double>(std::clock()-start)/CLOCKS_PER_SEC;
        return action;
      };
      std::function<bool(double)> stop_after_reduction;
      if (meter && base_cpu>0.) stop_after_reduction = [&](double reduction) {
        const double efficiency = reduction/(base_cpu+product_cpu);
        const bool stop = efficiency<=previous_efficiency;
        previous_efficiency=efficiency;
        return stop;
      };
      auto trial = projected_gncg_direction(point, ev.grad, log_min, log_max, product, cg_inverse,
                                            stop_after_reduction);
      if (meter) {
        if (trial.stopped_by_cost) ++gn_cost_stops;
        std::fprintf(stderr,"gncg CPU budget iter %d base %.9g products %.9g predicted %.12g stopped %d\n",
                     iteration,base_cpu,product_cpu,trial.predicted_reduction,trial.stopped_by_cost);
      }
      if (session.full_forward_calls() != before)
        throw std::runtime_error("projected GNCG lost the accepted model factorization");
      std::fprintf(stderr, "coarse %s iter %d products %d relative_residual %.9g candidate %d\n",
                   control.coarse_update.c_str(), iteration, trial.products, trial.relative_residual,
                   !trial.step.empty());
      if (!trial.step.empty()) ++current_proposals;
      return trial.step;
    }
    if (current_step || krylov_update) {
      CoarseCorrection trial;
      if (krylov_update) {
        auto weight_image = [&](Vector image) {
          for (size_t i = 0; i < image.size(); ++i) image[i] *= std::sqrt(weights[frequency_index[i]]);
          return image;
        };
        auto forward_product = [&](const Vector& d) { return weight_image(tangent(d)); };
        auto adjoint_product = [&](const Vector& w) { return data_adjoint(weight_image(w)); };
        auto penalty = [&](const Vector& d) { Vector hd; model_product(d, hd); return hd; };
        trial = current_krylov_step(ev.grad, direction, lower, upper, ev.lambda,
                                    forward_product, adjoint_product, penalty, inverse);
      } else {
        trial = current_coarse_step(ev.grad, direction, lower, upper, normal, curvature, inverse);
      }
      if (!trial.delta.empty()) {
        ++current_proposals;
        std::fprintf(stderr, "coarse %s correction iter %d predicted %.12g ray %.12g\n",
                     krylov_update ? "paired-krylov" : "full-survey", iteration,
                     trial.predicted_reduction, trial.ray_reduction);
      }
      return trial.delta;
    }
    // Revisit an exhausted space when the discrepancy gap halves, or
    // immediately when cooling changes the quadratic being minimized.
    if ((use_bands || use_regions) && revisit && (!guarded || funded)) {
      if (ev.lambda!=revisit_lambda) revisit_gap=std::numeric_limits<double>::infinity();
      revisit_lambda=ev.lambda;
      double phi=0.;
      Vector raw,residual;
      std::vector<Prediction> predictions;
      const auto adjoints=session.adjoint_calls(), forwards=session.full_forward_calls();
      if (session.evaluate(model,use_bands,phi,raw,residual,predictions,error))
        throw std::runtime_error(error);
      search_adjoint_calls+=session.adjoint_calls()-adjoints;
      if (session.full_forward_calls()!=forwards)
        throw std::runtime_error("coarse subproblem lost the accepted model factorization");
      std::vector<Vector> covectors;
      if (use_bands) {
        for (const auto& block:session.gradient_frequency_bands()) {
          Vector g(ne);
          for (int i=0;i<ne;++i) g[i]=block.at(full[i]);
          covectors.push_back(std::move(g));
        }
      }
      Vector delta(ne);
      for (int i=0;i<ne;++i) delta[i]=point[i]-prior[i];
      auto weight_image=[&](Vector image) {
        for (size_t i=0;i<image.size();++i) image[i]*=std::sqrt(weights[frequency_index[i]]);
        return image;
      };
      auto weighted_tangent=[&](const Vector& d) {
        return amplitude_test ? apply_tangent(d,true) : weight_image(tangent(d));
      };
      auto model_action=[&](const Vector& d) { Vector h; model_product(d,h); return h; };
      const bool allow_detail=regions && (guarded || !detail_attempts || !timed_tangents ||
          (detail_attempts+1)*(regions->background_count()+active_details.size()+1)
            *coarse_tangent_seconds/timed_tangents<=coarse_forward_seconds);
      if (allow_detail) ++detail_attempts;
      CoarseCorrection incumbent;
      if (guarded && !ev.restart && ev.lambda==rows.front().lambda)
        incumbent=correct_coarse_direction(ev.grad,direction,lower,upper,normal,curvature,inverse);
      const auto before_enrichment=spectral_frequency_products;
      const double one_parameter=control.rms_target*control.rms_target*
          (amplitude_test ? 1 : *std::max_element(weights.begin(),weights.end()));
      const double gain_floor=amplitude_test ? fluctuation : one_parameter;
      pending_update=adaptive_coarse_update(ev.grad,ev.grad_data,delta,direction,
          guarded ? incumbent.delta : (iteration==2 ? pilot_direction : Vector{}),
          covectors,lower,upper,amplitude_test ? residual : weight_image(residual),
          regions.get(),active_details,ev.lambda,
          weighted_tangent,model_action,inverse,allow_detail,detail_offset,
          ProtectedRegionalUpdate{guarded,guarded ? gain_floor : 0.,amplitude_test ? target : -1.});
      if (amplitude_test) {
        ++amplitude_profile_checks;
        std::fprintf(stderr,"amplitude profile iter %d free %.12g zero %.12g target %.12g margin %.12g\n",
            iteration,pending_update.profile_free,pending_update.profile_zero,target,fluctuation);
        const auto record_profile=[&](const char* label,const Vector& step) {
          if(step.empty()) return;
          ForwardMesh witness=mesh;
          for(int i=0;i<ne;++i) witness.rho[full[i]]=std::pow(10.,point[i]+step[i]);
          if(!write_mesh(control.output_dir+"/amplitude-"+label+".mesh",witness,error))
            throw std::runtime_error(error);
        };
        record_profile("free",pending_update.profile_free_step);
        record_profile("zero",pending_update.profile_zero_step);
      }
      if (guarded) {
        enrichment_frequency_work+=spectral_frequency_products-before_enrichment;
        revisit_gap=.5*gap;
      }
      if (allow_detail) ++detail_offset;
      band_directions+=pending_update.band_columns;
      pending_joint=!pending_update.delta.empty();
      std::fprintf(stderr,"coarse %s iter %d columns %d bands %d predicted %.8g conditional %.8g\n",
          control.coarse_update.c_str(),iteration,pending_update.tangent_columns,
          pending_update.band_columns,pending_update.predicted_reduction,pending_update.conditional_gain);
      const bool qualified=!guarded || (pending_update.released!=std::numeric_limits<size_t>::max() &&
          pending_update.predicted_reduction>std::max(incumbent.predicted_reduction,incumbent.ray_reduction)+one_parameter);
      bool confirmed=true;
      if (amplitude_test && pending_joint && qualified) {
        const auto before=data_evaluation_calls;
        const auto displaced=[&](const Vector& step) {
          Vector trial=point;
          for(int i=0;i<ne;++i) trial[i]+=step[i];
          return trial;
        };
        const auto free=displaced(pending_update.profile_free_step);
        const auto zero=displaced(pending_update.profile_zero_step);
        Vector unused;
        double free_cost=std::numeric_limits<double>::infinity(), zero_cost=free_cost;
        double p4_free=free_cost,p4_zero=free_cost;
        apply_y(free);
        confirmed=!run_data(free,false,unused,free_cost,nullptr) && free_cost<=target;
        if(confirmed) {
          apply_y(zero);
          confirmed=!run_data(zero,false,unused,zero_cost,nullptr) && zero_cost>target+fluctuation;
        }
        if(confirmed) {
          auto verification_request=request;
          verification_request.work_dir+="_amplitude_p4";
          verification_request.element_orders.assign(mesh.attr.size(),4);
          confirmed=ensure_dir(verification_request.work_dir);
          if(confirmed) {
            // Verification shares the native solver library; close current session before opening a separate-order session
            // to avoid accessing invalidated factors after epoch change.
            continuation_session.reset();
            bands_enabled=false;
            {
              HP3DataSession verification(mesh,data,freqs,verification_request);
              auto check=[&](const Vector& trial,double& result) {
                apply_y(trial);
                Vector unused_gradient,residual;
                std::vector<Prediction> predictions;
                const auto previous=verification.full_forward_calls();
                const int rc=verification.evaluate(continuation_model(),false,result,
                                                    unused_gradient,residual,predictions,error);
                data_evaluation_calls+=verification.full_forward_calls()-previous;
                if(rc) std::fprintf(stderr,"amplitude P4 verification failed: %s\n",error.c_str());
                return rc==0;
              };
              confirmed=check(free,p4_free) && p4_free<=target &&
                        check(zero,p4_zero) && p4_zero>target+fluctuation;
            }
            // Normal path restores original-order gradients and band columns before continuing.
            apply_y(point);
            double restored=0.;
            if(run_data(point,true,unused,restored,nullptr)) throw std::runtime_error(error);
          }
        }
        apply_y(point);
        error.clear();
        amplitude_profile_forwards+=data_evaluation_calls-before;
        std::fprintf(stderr,"amplitude verification iter %d free %.12g zero %.12g p4_free %.12g p4_zero %.12g confirmed %d\n",
                     iteration,free_cost,zero_cost,p4_free,p4_zero,confirmed);
      }
      if (pending_joint && qualified && confirmed &&
          (!use_regions || pending_update.predicted_reduction>std::min(.5*gap,fluctuation))) {
        ++joint_proposals;
        return pending_update.delta;
      }
      pending_joint=false;
      if (guarded) return incumbent.delta;
      revisit_gap=.5*gap;
    }
    if (ev.restart || ev.lambda!=rows.front().lambda) return Vector{};
    try {
      auto trial = correct_coarse_direction(ev.grad, direction, lower, upper, normal, curvature, inverse);
      if (!trial.delta.empty())
        std::fprintf(stderr, "coarse current correction predicted %.12g ray %.12g\n",
                     trial.predicted_reduction, trial.ray_reduction);
      return trial.delta;
    } catch (const std::runtime_error& ex) {
      std::fprintf(stderr, "Coarse current-curvature correction fallback: %s\n", ex.what());
      error.clear();
      return Vector{};
    }
  };
  options.initial_projected_gncg = efficient_gncg || gn_start_krylov || recycle;
  if (iterative_gncg || gn_start_krylov || recycle) options.projected_gncg = correction;
  if (!iterative_gncg) options.coarse_correction = [correction](const auto& point, const Eval& ev,
                                                const auto& direction, int iteration) {
    return correction(point, ev, direction, iteration, Preconditioner{});
  };
  if (current_update || krylov_update || iterative_gncg || recycle) {
    options.coarse_correction_outcome = [this](bool accepted) {
      if (accepted) ++current_accepts;
      else if (recycle) recycled->reject_trial();
    };
  }
  if (use_regions || use_bands) {
    options.retry_coarse_correction=[this]() {
      if (amplitude_test || !pending_joint || !pending_update.retry) return std::vector<double>{};
      auto retry=pending_update.retry();
      pending_update.released=retry.second ? pending_update.detail_candidate : std::numeric_limits<size_t>::max();
      if (guarded && !retry.second) return std::vector<double>{};
      if (!retry.first.empty() && retry.first!=pending_update.delta) {
        ++joint_retries;
        return retry.first;
      }
      return std::vector<double>{};
    };
    options.coarse_correction_outcome=[this](bool accepted) {
      if (accepted && pending_joint) {
        ++joint_accepts;
        if (pending_update.released!=std::numeric_limits<size_t>::max()) {
          active_details.push_back(pending_update.released);
          if (guarded) {
            auto v=background->center(regions->direction(pending_update.released));
            std::vector<double> hv;
            hessian_times(H,v,hv);
            amplitude_profile.add(v,hv);
            profile_changed=true;
          }
          detail_offset=0;
        }
      } else if (use_regions) ++region_rescues;
      pending_joint=false;
      pending_update=AdaptiveCoarseUpdate{};
    };
  }
  if (use_bands && !guarded) {
    options.startup_plane=[this](const auto& point,const Eval& ev,auto ordinary,auto gn) {
      using Vector=std::vector<double>;
      Vector lower(ne),upper(ne);
      for (int i=0;i<ne;++i) {
        lower[i]=std::max(-1.,log_min-point[i]);
        upper[i]=std::min(1.,log_max-point[i]);
        ordinary[i]=std::max(lower[i],std::min(upper[i],ordinary[i]));
        gn[i]=std::max(lower[i],std::min(upper[i],gn[i]));
      }
      apply_y(point);
      const auto model=continuation_model();
      auto& session=retained_session();
      auto image=[&](const Vector& d) {
        Vector lifted(model.size(),0.),j;
        for (int i=0;i<ne;++i) lifted[full[i]]=d[i];
        const auto before=session.jvp_calls();
        if (session.jvp(model,lifted,j,error)) throw std::runtime_error(error);
        search_jvp_calls+=session.jvp_calls()-before;
        return j;
      };
      const auto jl=image(ordinary),jg=image(gn);
      ++startup_planes;
      pilot_direction=joint_coarse_startup_step(ev.grad,lower,upper,ordinary,gn,
          jl,jg,ev.lambda,[this](const std::vector<double>& d, std::vector<double>& r) { model_product(d, r); });
      return pilot_direction;
    };
  }
}

}  // namespace invert_detail
}  // namespace inv2d
