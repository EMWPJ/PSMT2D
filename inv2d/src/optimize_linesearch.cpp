// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/optimize_internal.hpp"
#include "inv2d/bounds.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace inv2d {
namespace opt_internal {

double dot(const std::vector<double>& a, const std::vector<double>& b) {
  double s = 0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

double inf_norm(const std::vector<double>& a) {
  double m = 0;
  for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::abs(a[i]));
  return m;
}

void axpy(std::vector<double>& y, double a, const std::vector<double>& x) {
  for (size_t i = 0; i < y.size(); ++i) y[i] += a * x[i];
}

namespace {

Probe at_step(const Objective& objective, const std::vector<double>& y0, const std::vector<double>& dir, double alpha,
              bool with_gradient) {
  Probe p;
  p.alpha = alpha;
  p.y = y0;
  axpy(p.y, alpha, dir);
  p.ev = objective(p.y, false, with_gradient);
  if (with_gradient) {
    if (p.ev.grad.size() != y0.size()) throw std::invalid_argument("size");
    p.slope = dot(p.ev.grad, dir);
  }
  return p;
}

bool armijo(double phi, double phi0, double g0, double alpha) {
  return phi <= phi0 + 1e-4 * alpha * g0;
}

double cubic_between(double a, double fa, double ga, double b, double fb, double gb) {
  const double db = b - a;
  const double d1 = ga + gb - 3.0 * (fb - fa) / db;
  const double disc = d1 * d1 - ga * gb;
  if (!(disc > 0.0) || !(std::abs(db) > 0.0)) return 0.5 * (a + b);
  const double d2 = std::sqrt(disc);
  const double denom = gb - ga + 2.0 * d2;
  double step = std::abs(denom) > 0.0 ? b - db * (gb + d2 - d1) / denom : 0.5 * (a + b);
  if ((step - a) * (b - step) <= 0.0) step = 0.5 * (a + b);
  const double margin = 0.05 * std::abs(db);
  const double lo = std::min(a, b) + margin;
  const double hi = std::max(a, b) - margin;
  if (lo < hi) step = std::min(hi, std::max(lo, step));
  return step;
}

Probe stay_here(const std::vector<double>& y0, const Eval& ev0) {
  Probe stay;
  stay.y = y0;
  stay.ev = ev0;
  stay.alpha = 0;
  return stay;
}

bool distinct_step(double a, double b) { return std::abs(a - b) > 1.0e-8 * (1.0 + std::max(a, b)); }

Probe with_slope(const Objective& objective, const std::vector<double>& y0, const std::vector<double>& dir, Probe p) {
  if (p.ev.grad.empty()) p = at_step(objective, y0, dir, p.alpha, true);
  p.slope = dot(p.ev.grad, dir);
  return p;
}

bool strong_curvature(double slope, double g0) { return std::abs(slope) <= 0.9 * std::abs(g0); }

}  // namespace

// Rodi & Mackie (2001) eq. (30): alpha <- alpha - (g.p)/(p^T H_tilde p); bisect on increase, cubic on sign change.
// Converged when |phi - phi_tilde| <= 0.003*phi; otherwise return best point and reset to steepest descent.
Probe rodi_search(const Objective& objective, const std::vector<double>& y0, const Eval& ev0,
                  const std::vector<double>& dir, const Curvature& curvature) {
  const double phi0 = ev0.phi;
  const double g0 = dot(ev0.grad, dir);
  if (!(g0 < 0.0)) throw std::invalid_argument("direction");
  if (!curvature) throw std::invalid_argument("curvature");
  Probe cur;
  cur.y = y0;
  cur.ev = ev0;
  cur.alpha = 0;
  cur.slope = g0;
  Probe best = cur;
  double prev_phi = phi0;
  bool have_prev = false;
  bool converged = false;
  for (int k = 0; k < 8; ++k) {
    if (cur.ev.grad.size() != y0.size()) cur = with_slope(objective, y0, dir, cur);
    const double slope = dot(cur.ev.grad, dir);
    cur.slope = slope;
    const double curv = curvature(cur.y, dir);
    double next = 0;
    double predicted = 0;
    bool check_quadratic = false;
    if (have_prev && cur.ev.phi > prev_phi) {
      next = 0.5 * (cur.alpha + best.alpha);
    } else if (k > 0 && cur.slope * best.slope < 0.0) {
      next = cubic_between(best.alpha, best.ev.phi, best.slope, cur.alpha, cur.ev.phi, cur.slope);
    } else {
      if (!(curv > 0.0) || !std::isfinite(curv)) break;
      next = cur.alpha - slope / curv;
      const double da = next - cur.alpha;
      predicted = cur.ev.phi + da * slope + 0.5 * da * da * curv;
      check_quadratic = true;
    }
    if (!(next > 0.0) || !std::isfinite(next) || !distinct_step(next, cur.alpha)) break;
    const double best_phi = best.ev.phi;
    Probe trial = with_slope(objective, y0, dir, at_step(objective, y0, dir, next, true));
    if (best_phi > 0.0 && trial.ev.phi > 1.5 * best_phi) break;
    if (trial.ev.phi < best.ev.phi) best = trial;
    if (check_quadratic && std::abs(trial.ev.phi - predicted) <= 0.003 * std::abs(trial.ev.phi) + 1.0e-8) {
      converged = true;
      break;
    }
    prev_phi = cur.ev.phi;
    have_prev = true;
    cur = trial;
  }
  if (!(best.ev.phi < phi0)) return stay_here(y0, ev0);
  best.ev.restart = !converged;
  return best;
}

// ModEM cubic line search (NLCG.f90): accept quadratic minimizer satisfying Armijo (c = 1e-4).
// Bisect until descent if both endpoints exceed start; evaluate gradient only at accepted endpoint.
Probe modem_cubic(const Objective& objective, const std::vector<double>& y0, const Eval& ev0,
                  const std::vector<double>& dir, double alpha0) {
  const double phi0 = ev0.phi;
  const double g0 = dot(ev0.grad, dir);
  if (!std::isfinite(g0) || !std::isfinite(alpha0) || !(alpha0 != 0.0)) throw std::invalid_argument("direction");
  const double c = 1.0e-4;
  auto accept = [&](Probe p) { return with_slope(objective, y0, dir, p); };
  auto lower = [](const Probe& p, const Probe& q) { return p.ev.phi < q.ev.phi ? p : q; };
  Probe first = at_step(objective, y0, dir, alpha0, false);
  const double a = (first.ev.phi - phi0 - g0 * alpha0) / (alpha0 * alpha0);
  Probe best = first;
  bool have_quad = false;
  double alpha = alpha0;
  if (a > 0.0 && std::isfinite(a)) {
    alpha = -g0 / (2.0 * a);
    if (std::isfinite(alpha) && alpha != 0.0 && distinct_step(alpha, alpha0)) {
      Probe quad = at_step(objective, y0, dir, alpha, false);
      have_quad = true;
      if (quad.ev.phi < best.ev.phi) best = quad;
      if (quad.ev.phi < phi0 + c * alpha * g0 && quad.ev.phi < phi0) return accept(lower(first, quad));
      if (quad.ev.phi < phi0) {
        double ai = alpha0, fi = first.ev.phi, aj = alpha, fj = quad.ev.phi;
        for (int it = 0; it < 20; ++it) {
          const double q1 = fi - phi0 - g0 * ai;
          const double q2 = fj - phi0 - g0 * aj;
          const double q3 = ai * ai * aj * aj * (aj - ai);
          if (!(std::abs(q3) > 0.0) || !std::isfinite(q3)) break;
          const double ac = (ai * ai * q2 - aj * aj * q1) / q3;
          const double bc = (aj * aj * aj * q1 - ai * ai * ai * q2) / q3;
          const double disc = bc * bc - 3.0 * ac * g0;
          if (!(disc >= 0.0) || !(std::abs(ac) > 0.0) || !std::isfinite(disc)) break;
          alpha = (-bc + std::sqrt(disc)) / (3.0 * ac);
          if (!std::isfinite(alpha) || !(alpha != 0.0)) break;
          Probe trial = at_step(objective, y0, dir, alpha, false);
          if (trial.ev.phi < best.ev.phi) best = trial;
          if (trial.ev.phi < phi0 + c * alpha * g0 && trial.ev.phi < phi0) return accept(lower(first, trial));
          if (std::abs(trial.ev.phi - fj) < 1.0e-8) break;
          ai = aj;
          fi = fj;
          aj = alpha;
          fj = trial.ev.phi;
        }
      }
    }
  }
  if (best.ev.phi < phi0) return accept(lower(first, best));
  double step = std::abs(have_quad ? std::min(std::abs(alpha0), std::abs(alpha)) : alpha0);
  for (int it = 0; it < 12 && !(best.ev.phi < phi0); ++it) {
    step *= 0.5;
    if (!(step > 0.0) || !std::isfinite(step)) break;
    Probe trial = at_step(objective, y0, dir, step, false);
    if (trial.ev.phi < best.ev.phi) best = trial;
  }
  if (!(best.ev.phi < phi0)) return stay_here(y0, ev0);
  return accept(best);
}

// ModEM strong Wolfe L-BFGS line search (c1 = 1e-4, c2 = 0.9) with caller-supplied initial step.
Probe wolfe_search(const Objective& objective, const std::vector<double>& y0, const Eval& ev0,
                   const std::vector<double>& dir, double alpha) {
  const double phi0 = ev0.phi;
  const double g0 = dot(ev0.grad, dir);
  if (!(g0 < 0.0)) throw std::invalid_argument("direction");
  if (!(alpha > 0.0) || !std::isfinite(alpha)) alpha = 1.0;
  double alo = 0, phi_lo = phi0, g_lo = g0;
  double ahi = 0, phi_hi = phi0, g_hi = g0;
  bool have_hi = false;
  const double k_max_step = 20.0;
  Probe best;
  best.ev.phi = phi0;
  best.y = y0;
  best.slope = g0;
  for (int it = 0; it < 20; ++it) {
    Probe trial = at_step(objective, y0, dir, alpha, true);
    if (trial.ev.phi < best.ev.phi) best = trial;
    if (!armijo(trial.ev.phi, phi0, g0, alpha) || (have_hi && trial.ev.phi >= phi_lo)) {
      ahi = alpha;
      phi_hi = trial.ev.phi;
      g_hi = trial.slope;
      have_hi = true;
    } else if (strong_curvature(trial.slope, g0)) {
      return trial;
    } else if (!(trial.slope < 0.0)) {
      ahi = alo;
      phi_hi = phi_lo;
      g_hi = g_lo;
      alo = alpha;
      phi_lo = trial.ev.phi;
      g_lo = trial.slope;
      have_hi = true;
    } else {
      alo = alpha;
      phi_lo = trial.ev.phi;
      g_lo = trial.slope;
    }
    if (!have_hi) {
      const double grown = std::min(k_max_step, 2.0 * alpha);
      if (!(grown > alpha)) break;
      alpha = grown;
      continue;
    }
    alpha = cubic_between(alo, phi_lo, g_lo, ahi, phi_hi, g_hi);
    if (alpha > k_max_step) alpha = k_max_step;
  }
  return best;
}

// Check Armijo along the actual projected displacement so active bounds do not block free components.
Probe projected_armijo(const Objective& objective, const std::vector<double>& model, const Eval& base,
                       const std::vector<double>& direction, double lower, double upper,
                       std::vector<std::vector<double>>& rejected, OptimizeResult& counts,
                       bool optional_correction, int trial_limit) {
  Probe accepted = stay_here(model, base);
  for (int trial = 0; trial < trial_limit; ++trial) {
    const double alpha = std::ldexp(1., -trial);
    Probe step;
    step.alpha = alpha;
    step.y.resize(model.size());
    double linear_change = 0.;
    for (size_t i = 0; i < model.size(); ++i) {
      // One log10(rho) decade matches the model-penalty normalization unit.
      const double lo = std::max(lower, model[i] - 1.);
      const double hi = std::min(upper, model[i] + 1.);
      step.y[i] = projected_box_step(model[i], direction[i], alpha, lo, hi);
      linear_change += base.grad[i] * (step.y[i] - model[i]);
    }
    if (!(linear_change < 0.) ||
        std::find(rejected.begin(), rejected.end(), step.y) != rejected.end()) continue;
    ++counts.projected_value_trials;
    try {
      step.ev = objective(step.y, false, false);
      if (step.ev.phi < base.phi && step.ev.phi <= base.phi + 1.e-4 * linear_change) {
        step.ev = objective(step.y, false, true);
        step.slope = dot(step.ev.grad, direction);
        return step;
      }
    } catch (const std::runtime_error& ex) {
      if (!optional_correction) throw;
      std::fprintf(stderr, "Coarse trial correction fallback: %s\n", ex.what());
      ++counts.projected_rejected_trials;
      rejected.push_back(std::move(step.y));
      break;
    }
    ++counts.projected_rejected_trials;
    rejected.push_back(std::move(step.y));
  }
  return accepted;
}

bool same_lambda(double a, double b) {
  // Compare relative lambda change rather than an absolute 1e-12 threshold.
  return std::isfinite(a) && std::isfinite(b) && a == b;
}

// Recompute y = yd + lambda * ym and drop pairs with s.y <= 0; keep y unchanged if lambda is unchanged.
bool apply_lambda(Pair& pair, double lambda) {
  if (!pair.split || pair.yd.size() != pair.s.size() || pair.ym.size() != pair.s.size()) return false;
  if (same_lambda(pair.lambda, lambda) && pair.y.size() == pair.s.size()) return true;
  pair.y = pair.yd;
  axpy(pair.y, lambda, pair.ym);
  const double ys = dot(pair.y, pair.s);
  if (!(ys > 0.0) || !std::isfinite(ys)) return false;
  pair.rho = 1.0 / ys;
  pair.lambda = lambda;
  return true;
}

void align_lambda(std::vector<Pair>& pairs, double lambda, bool drop_unsplit) {
  std::vector<Pair> keep;
  keep.reserve(pairs.size());
  for (size_t i = 0; i < pairs.size(); ++i) {
    Pair pair = pairs[i];
    if (!pair.split) {
      if (!drop_unsplit) keep.push_back(pair);
      continue;
    }
    if (apply_lambda(pair, lambda)) keep.push_back(pair);
  }
  pairs.swap(keep);
}

// Nocedal two-loop recursion with H0 = (s^T y / y^T C y) C from the latest pair.
// pinned holds prior-level secants, hist holds current-level pairs (two-loop starts from newest).
void lbfgs_direction(const std::vector<Pair>& pinned, const std::vector<Pair>& hist,
                     const std::vector<double>& grad, std::vector<double>& dir,
                     const Preconditioner& precondition, bool scale_base) {
  std::vector<const Pair*> seq;
  seq.reserve(pinned.size() + hist.size());
  for (const Pair& pair : pinned) seq.push_back(&pair);
  for (const Pair& pair : hist) seq.push_back(&pair);
  const int m = static_cast<int>(seq.size());
  std::vector<double> q = grad;
  std::vector<double> alpha(static_cast<size_t>(m), 0.0);
  for (int i = m - 1; i >= 0; --i) {
    const Pair& pair = *seq[static_cast<size_t>(i)];
    alpha[static_cast<size_t>(i)] = pair.rho * dot(pair.s, q);
    axpy(q, -alpha[static_cast<size_t>(i)], pair.y);
  }
  std::vector<double> cq;
  precondition(q, cq);
  if (cq.size() != q.size()) throw std::invalid_argument("size");
  double scale = 1.0;
  const Pair* last = !hist.empty() ? &hist.back() : (!pinned.empty() ? &pinned.back() : nullptr);
  if (scale_base && last != nullptr) {
    std::vector<double> cy;
    precondition(last->y, cy);
    if (cy.size() != last->y.size()) throw std::invalid_argument("size");
    const double yCy = dot(last->y, cy);
    const double ys = 1.0 / last->rho;
    if (yCy > 0.0 && ys > 0.0) scale = ys / yCy;
  }
  dir = cq;
  for (size_t i = 0; i < dir.size(); ++i) dir[i] *= scale;
  for (int i = 0; i < m; ++i) {
    const Pair& pair = *seq[static_cast<size_t>(i)];
    const double beta = pair.rho * dot(pair.y, dir);
    axpy(dir, alpha[static_cast<size_t>(i)] - beta, pair.s);
  }
  for (size_t i = 0; i < dir.size(); ++i) dir[i] = -dir[i];
}

}  // namespace opt_internal
}  // namespace inv2d
