// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/optimize.hpp"
#include "inv2d/optimize_internal.hpp"
#include "inv2d/bounds.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <stdexcept>
#include <utility>
namespace inv2d {
using opt_internal::Pair;
using opt_internal::Probe;
using opt_internal::align_lambda;
using opt_internal::axpy;
using opt_internal::dot;
using opt_internal::inf_norm;
using opt_internal::lbfgs_direction;
using opt_internal::modem_cubic;
using opt_internal::projected_armijo;
using opt_internal::rodi_search;
using opt_internal::same_lambda;
using opt_internal::wolfe_search;
void negate_grad(const std::vector<double>& grad, std::vector<double>& dir) {
  dir.resize(grad.size());
  for (size_t i = 0; i < grad.size(); ++i) dir[i] = -grad[i];
}
void optimize(Algorithm algorithm, const Objective& objective, const Preconditioner& precondition,
              std::vector<double> y, const OptimizeOptions& options, OptimizeResult& out, const Curvature& curvature) {
  const int n = static_cast<int>(y.size());
  if (n == 0) throw std::invalid_argument("size");
  Eval ev = objective(y, true, true);
  if (static_cast<int>(ev.grad.size()) != n) throw std::invalid_argument("size");
  std::vector<double> dir(static_cast<size_t>(n), 0.0), previous_dir(static_cast<size_t>(n), 0.0);
  std::vector<double> h(static_cast<size_t>(n), 0.0);
  std::vector<double> g_prev, h_prev;
  std::vector<Pair> pinned, hist;
  if (algorithm == Algorithm::ModemLbfgs) {
    for (size_t ip = 0; ip < options.initial_pairs.size(); ++ip) {
      const SecantPair& sp = options.initial_pairs[ip];
      if (static_cast<int>(sp.s.size()) != n || static_cast<int>(sp.dg.size()) != n) continue;
      Pair pair;
      pair.s = sp.s;
      pair.split = sp.split && static_cast<int>(sp.dg_data.size()) == n && static_cast<int>(sp.dg_model.size()) == n;
      if (pair.split) {
        pair.yd = sp.dg_data;
        pair.ym = sp.dg_model;
        pair.lambda = sp.lambda;
        pair.y = pair.yd;
        axpy(pair.y, pair.lambda, pair.ym);
      } else {
        pair.y = sp.dg;
      }
      const double ys = dot(pair.y, pair.s);
      if (!(ys > 0.0) || !std::isfinite(ys)) continue;
      pair.rho = 1.0 / ys;
      pinned.push_back(pair);
    }
  }
  bool have_prev = false;
  bool damp_restart = false;
  bool have_carried = false;
  double carried_alpha = 1.0;
  int ncg = 0;
  out.iterations = 0;
  out.failed = false;
  out.no_descent = false;
  out.second_step_corrected = false;
  int objective_steps = 0;
  double budget_lambda = ev.lambda;
  bool budget_have_lambda = ev.have_lambda;
  for (;;) {
    if (options.terminal_update) {
      auto terminal = options.terminal_update(y,ev);
      if (!terminal.empty()) {
        if (terminal.size()!=y.size()) throw std::invalid_argument("terminal update size");
        y=std::move(terminal);
        ev=objective(y,true,false);
        ++out.iterations;
        break;
      }
    }
    if (ev.stop) break;
    if (options.budget_per_objective && ev.have_lambda &&
        (!budget_have_lambda || !same_lambda(ev.lambda, budget_lambda))) {
      // Reset per-stage safety budget when continuation updates lambda.
      objective_steps = 0;
      budget_lambda = ev.lambda;
      budget_have_lambda = true;
      std::fprintf(stderr, "objective budget reset lambda %.15g\n", ev.lambda);
    }
    if (!options.unlimited_iterations && objective_steps >= options.max_iter) break;
    if (options.grad_tol > 0.0 && inf_norm(ev.grad) <= options.grad_tol) break;
    if (options.continuation_update) {
      auto next=options.continuation_update(y,ev);
      if (!next.point.empty()) {
        if (next.point.size()!=y.size() || !(next.lambda>0.) || !std::isfinite(next.lambda))
          throw std::invalid_argument("invalid continuation update");
        if (options.budget_per_objective && (!budget_have_lambda || !same_lambda(budget_lambda,next.lambda))) {
          objective_steps=0;
          budget_lambda=next.lambda;
          budget_have_lambda=true;
        }
        y=std::move(next.point);
        ev=objective(y,true,true);
        ev.restart=true;
        ++out.iterations;
        ++objective_steps;
        continue;
      }
    }
    if (ev.forget) {
      have_prev = false;
      pinned.clear();
      hist.clear();
      ncg = 0;
      have_carried = false;
      damp_restart = true;
      ev.restart = false;
    }
    bool kept_lambda = false;
    if (algorithm == Algorithm::ModemLbfgs && ev.have_lambda && std::isfinite(ev.lambda)) {
      const size_t before = pinned.size() + hist.size();
      align_lambda(pinned, ev.lambda, ev.restart);
      align_lambda(hist, ev.lambda, ev.restart);
      kept_lambda = ev.restart;
      if (ev.restart) {
        std::fprintf(stderr, "lbfgs reweight lambda %.6g kept %zu of %zu\n", ev.lambda,
                     pinned.size() + hist.size(), before);
        std::fflush(stderr);
      }
    }
    if (ev.restart && !kept_lambda) {
      have_prev = false;
      pinned.clear();
      hist.clear();
      ncg = 0;
      have_carried = false;
      damp_restart = true;
    } else if (ev.restart && pinned.empty() && hist.empty()) {
      have_prev = false;
      ncg = 0;
      have_carried = false;
      damp_restart = true;
    }
    const bool projected = options.lower < options.upper;
    auto search_gradient = ev.grad;
    if (projected) {
      for (size_t i=0;i<y.size();++i)
        if ((y[i]<=options.lower && search_gradient[i]>0.) ||
            (y[i]>=options.upper && search_gradient[i]<0.)) search_gradient[i]=0.;
    }
    const double gnorm = std::sqrt(std::max(0.0, dot(search_gradient, search_gradient)));
    if (!(gnorm > 0.0)) break;
    if (algorithm == Algorithm::Rodi) {
      precondition(ev.grad, h);
      if (static_cast<int>(h.size()) != n) throw std::invalid_argument("size");
      double beta = 0;
      if (have_prev) {
        const double den = dot(h_prev, g_prev);
        if (std::abs(den) > 0.0) {
          std::vector<double> dg = ev.grad;
          axpy(dg, -1.0, g_prev);
          beta = dot(h, dg) / den;
        }
      }
      for (int i = 0; i < n; ++i)
        dir[static_cast<size_t>(i)] = -h[static_cast<size_t>(i)] + beta * previous_dir[static_cast<size_t>(i)];
      if (!(dot(ev.grad, dir) < 0.0)) negate_grad(h, dir);
    } else if (algorithm == Algorithm::ModemNlcg) {
      // Preconditioned NLCG in m = m0 + C^{1/2} m_hat with inner product g^T C g.
      // Model-space direction d = -C*g + beta*d_prev, matching ModEM NLCG.f90.
      precondition(ev.grad, h);
      if (static_cast<int>(h.size()) != n) throw std::invalid_argument("size");
      const double gg = dot(ev.grad, h);
      if (!(gg > 0.0) || !std::isfinite(gg)) {
        h = ev.grad;
        negate_grad(ev.grad, dir);
      } else {
        double beta = 0;
        if (have_prev) {
          const double gp = dot(ev.grad, h_prev);
          const double pp = dot(g_prev, h_prev);
          beta = std::abs(pp) > 0.0 ? (gg - gp) / pp : 0.0;
          const double g_dot_h = -dot(ev.grad, previous_dir);
          if ((gg + beta * g_dot_h <= 0.0) && ncg >= 8) {
            beta = 0;
            ncg = 0;
          } else {
            ++ncg;
          }
        }
        for (int i = 0; i < n; ++i)
          dir[static_cast<size_t>(i)] = -h[static_cast<size_t>(i)] + beta * previous_dir[static_cast<size_t>(i)];
      }
    } else if (pinned.empty() && hist.empty()) {
      // With empty history, H0 = C gives -C*g matching the first NLCG step.
      precondition(ev.grad, h);
      if (static_cast<int>(h.size()) != n) throw std::invalid_argument("size");
      const double gh = dot(ev.grad, h);
      if (!(gh > 0.0) || !std::isfinite(gh)) h = ev.grad;
      negate_grad(h, dir);
    } else {
      lbfgs_direction(pinned, hist, search_gradient, dir, precondition);
      if (!(dot(ev.grad, dir) < 0.0)) {
        precondition(ev.grad, h);
        if (static_cast<int>(h.size()) != n) throw std::invalid_argument("size");
        const double gh = dot(ev.grad, h);
        if (!(gh > 0.0) || !std::isfinite(gh)) h = ev.grad;
        negate_grad(h, dir);
      }
    }
    double alpha0 = 1.0;
    if (algorithm == Algorithm::ModemNlcg) {
      const double ghat = std::sqrt(std::max(0.0, dot(ev.grad, h)));
      const double scale = ghat > 0.0 ? ghat : gnorm;
      double newton = 0;
      if (curvature) {
        const double slope = dot(ev.grad, dir);
        const double curv = curvature(y, dir);
        if (slope < 0.0 && curv > 0.0 && std::isfinite(curv)) newton = -slope / curv;
      }
      if (newton > 0.0 && std::isfinite(newton)) alpha0 = newton;
      else if (damp_restart) alpha0 = 1.0 / scale;
      else if (!have_carried) alpha0 = 20.0 / scale;
      else alpha0 = carried_alpha;
    } else if (algorithm == Algorithm::ModemLbfgs && !projected && pinned.empty() && hist.empty()) {
      const double gh = dot(ev.grad, h);
      const double scale = (gh > 0.0 && std::isfinite(gh)) ? std::sqrt(gh) : gnorm;
      double newton = 0;
      if (curvature) {
        const double slope = dot(ev.grad, dir);
        const double curv = curvature(y, dir);
        if (slope < 0.0 && curv > 0.0 && std::isfinite(curv)) newton = -slope / curv;
      }
      if (newton > 0.0 && std::isfinite(newton)) alpha0 = newton;
      else if (scale > 0.0) alpha0 = (damp_restart ? 1.0 : 20.0) / scale;
    }
    const std::vector<double> y_old = y;
    const std::vector<double> g_old = ev.grad;
    const double phi_old = ev.phi;
    // Projected trials may map to an already-rejected model; reuse cached rejection at current lambda.
    std::vector<std::vector<double>> rejected;
    Probe step;
    bool corrected = false;
    if (projected && algorithm == Algorithm::ModemLbfgs && out.iterations == 1 &&
        options.second_step_correction && options.correction_metric) {
      const Preconditioner inverse = [&](const auto& rhs, auto& result) {
        lbfgs_direction(pinned, hist, rhs, result, options.correction_metric, false);
        for (double& value : result) value = -value;
      };
      auto candidate = options.second_step_correction(y, ev, inverse);
      if (options.startup_plane && candidate.size()==y.size()) {
        auto combined=options.startup_plane(y,ev,dir,candidate);
        if (!combined.empty()) candidate=std::move(combined);
      }
      if (candidate.size() == y.size() &&
          std::all_of(candidate.begin(), candidate.end(), [](double v) { return std::isfinite(v); })) {
        step = projected_armijo(objective,y,ev,candidate,options.lower,options.upper,rejected,out,true);
        corrected = step.ev.phi < ev.phi;
        if (corrected) dir = std::move(candidate);
      }
    }
    bool current_accepted = false;
    const bool first_gn = out.iterations == 0 && options.initial_projected_gncg && options.projected_gncg;
    if (projected && algorithm == Algorithm::ModemLbfgs && (out.iterations >= 2 || first_gn) &&
        (options.coarse_correction || options.projected_gncg)) {
      std::vector<double> candidate;
      const bool use_gn = options.projected_gncg && (first_gn || !options.coarse_correction);
      if (use_gn) {
        const Preconditioner inverse = [&](const auto& rhs, auto& result) {
          lbfgs_direction(pinned, hist, rhs, result, options.correction_metric, false);
          for (double& value : result) value = -value;
        };
        candidate = options.projected_gncg(y, ev, dir, out.iterations, inverse);
      } else candidate = options.coarse_correction(y, ev, dir, out.iterations);
      if (candidate.size() == y.size() &&
          std::all_of(candidate.begin(), candidate.end(), [](double value) { return std::isfinite(value); })) {
        step = use_gn
            ? projected_armijo(objective, y, ev, candidate, options.lower, options.upper, rejected, out, true)
            : projected_armijo(objective, y, ev, candidate, options.lower, options.upper, rejected, out, true, 1);
        current_accepted = step.ev.phi < ev.phi;
        if (!current_accepted && options.retry_coarse_correction) {
          auto retry=options.retry_coarse_correction();
          if (retry.size()==y.size()) {
            step=projected_armijo(objective,y,ev,retry,options.lower,options.upper,rejected,out,true,1);
            current_accepted=step.ev.phi<ev.phi;
            if (current_accepted) candidate=std::move(retry);
          }
        }
        std::fprintf(stderr, "current-correction iter %d accepted %d\n", out.iterations + 1, current_accepted);
        if (current_accepted) dir = std::move(candidate);
      }
      if (options.coarse_correction_outcome) options.coarse_correction_outcome(current_accepted);
    }
    if (!corrected && !current_accepted) {
      if (projected && out.iterations==0 && options.projected_startup_curvature) {
        std::vector<double> bounded(dir.size());
        for (size_t i=0;i<y.size();++i)
          bounded[i]=projected_box_step(y[i],dir[i],1.,std::max(options.lower,y[i]-1.),
                                       std::min(options.upper,y[i]+1.))-y[i];
        const double descent=-dot(ev.grad,bounded);
        if (descent>0.) {
          const double curvature0=options.projected_startup_curvature(y,bounded);
          if (curvature0>descent && std::isfinite(curvature0)) {
            const double scale=descent/curvature0;
            for (double& x:bounded) x*=scale;
            step=projected_armijo(objective,y,ev,bounded,options.lower,options.upper,rejected,out,true,1);
            if (step.ev.phi<ev.phi) dir=std::move(bounded);
          }
        }
      }
      if (!(step.ev.phi<ev.phi) || step.y.empty()) {
        step = projected ?
          projected_armijo(objective,y,ev,dir,options.lower,options.upper,rejected,out) :
          algorithm == Algorithm::Rodi ? rodi_search(objective, y, ev, dir, curvature)
                   : algorithm == Algorithm::ModemNlcg ? modem_cubic(objective, y, ev, dir, alpha0)
                                                       : wolfe_search(objective, y, ev, dir, alpha0);
      }
    }
    out.second_step_corrected = out.second_step_corrected || corrected;
    if (projected && !(step.ev.phi<ev.phi)) {
      negate_grad(search_gradient,dir);
      const double scale=inf_norm(dir);
      if (scale>0.) for (double& v:dir) v/=scale;
      step=projected_armijo(objective,y,ev,dir,options.lower,options.upper,rejected,out);
    }
    if (step.ev.phi > ev.phi) {
      out.failed = true;
      break;
    }
    if (!(step.ev.phi < ev.phi)) {
      out.no_descent = true;
      break;
    }
    if (const char* tr = std::getenv("INV2D_TRACE")) {
      if (tr[0] == '1') {
        std::fprintf(stderr, "accept alpha %.6g slope %.6g g0 %.6g\n", step.alpha, step.slope, dot(ev.grad, dir));
        std::fflush(stderr);
      }
    }
    const bool broke = step.ev.restart;
    // Rebuild local L-BFGS memory from the accepted projected displacement and endpoint gradients.
    // On rejected correction, keep existing L-BFGS secant history intact.
    if (corrected) hist.clear();
    if (algorithm == Algorithm::ModemLbfgs && (!ev.restart || kept_lambda)) {
      Pair pair;
      pair.s = step.y;
      axpy(pair.s, -1.0, y_old);
      pair.y = step.ev.grad;
      axpy(pair.y, -1.0, g_old);
      const int nn = static_cast<int>(pair.s.size());
      const bool split = ev.have_lambda && static_cast<int>(ev.grad_data.size()) == nn &&
                         static_cast<int>(ev.grad_model.size()) == nn &&
                         static_cast<int>(step.ev.grad_data.size()) == nn &&
                         static_cast<int>(step.ev.grad_model.size()) == nn &&
                         (!step.ev.have_lambda || same_lambda(step.ev.lambda, ev.lambda));
      if (split) {
        pair.yd.resize(static_cast<size_t>(nn));
        pair.ym.resize(static_cast<size_t>(nn));
        for (int i = 0; i < nn; ++i) {
          pair.yd[static_cast<size_t>(i)] =
              step.ev.grad_data[static_cast<size_t>(i)] - ev.grad_data[static_cast<size_t>(i)];
          pair.ym[static_cast<size_t>(i)] =
              step.ev.grad_model[static_cast<size_t>(i)] - ev.grad_model[static_cast<size_t>(i)];
        }
        pair.split = true;
        pair.lambda = ev.lambda;
      }
      const double ys = dot(pair.y, pair.s);
      if (ys > 0.0 && std::isfinite(ys)) {
        pair.rho = 1.0 / ys;
        hist.push_back(pair);
        if (hist.size() > options.lbfgs_history) hist.erase(hist.begin());
      }
    }
    if (algorithm == Algorithm::ModemNlcg) {
      const double g0 = dot(g_old, dir);
      const double next = 1.01 * 2.0 * (step.ev.phi - phi_old) / g0;
      if (std::isfinite(next) && next != 0.0) {
        carried_alpha = next;
        have_carried = true;
      } else {
        have_carried = false;
      }
    }
    y.swap(step.y);
    g_prev = g_old;
    h_prev = h;
    previous_dir = dir;
    have_prev = true;
    damp_restart = false;
    ev = objective(y, true, true);
    if (broke) ev.restart = true;
    if (static_cast<int>(ev.grad.size()) != n) throw std::invalid_argument("size");
    ++out.iterations;
    ++objective_steps;
  }
  if (ev.forget) {
    pinned.clear();
    hist.clear();
  } else if (algorithm == Algorithm::ModemLbfgs && ev.have_lambda && std::isfinite(ev.lambda)) {
    const size_t before = pinned.size() + hist.size();
    align_lambda(pinned, ev.lambda, ev.restart);
    align_lambda(hist, ev.lambda, ev.restart);
    if (ev.restart) {
      std::fprintf(stderr, "lbfgs reweight lambda %.6g kept %zu of %zu\n", ev.lambda,
                   pinned.size() + hist.size(), before);
      std::fflush(stderr);
    }
  }
  out.pairs.clear();
  if (algorithm == Algorithm::ModemLbfgs) {
    out.pairs.reserve(pinned.size() + hist.size());
    for (const std::vector<Pair>* src : {&pinned, &hist}) {
      for (size_t ip = 0; ip < src->size(); ++ip) {
        SecantPair sp;
        sp.s = (*src)[ip].s;
        sp.dg = (*src)[ip].y;
        sp.dg_data = (*src)[ip].yd;
        sp.dg_model = (*src)[ip].ym;
        sp.rho = (*src)[ip].rho;
        sp.lambda = (*src)[ip].lambda;
        sp.split = (*src)[ip].split;
        out.pairs.push_back(sp);
      }
    }
  }
  out.y.swap(y);
  out.phi = ev.phi;
}
}
