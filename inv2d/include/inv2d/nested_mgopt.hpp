// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#pragma once

#include "inv2d/control.hpp"
#include "inv2d/invert.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace inv2d {

// Decides whether two-grid MG/Opt V-cycles should hand off to fine-grid GNCG finish:
// 1) Coarse correction rejected by fine-grid Armijo line search;
// 2) Near convergence (rms < 2.5 * rms_target) with single-cycle relative gain < 8%;
// 3) RMS-independent low-gain guard: when regularization no longer dominates
// and 2 consecutive cycles gain < 4%, long-wavelength coarse corrections have saturated.
inline bool should_handoff_mgopt_to_fine(bool coarse_accepted, double rel_f, double rms_f, double rms_target,
                                         bool reg_dominated = true, int* low_gain_steps = nullptr) {
  if (!coarse_accepted) return true;
  if (rms_f < 2.5 * rms_target && rel_f < 0.08) return true;
  if (low_gain_steps != nullptr) {
    if (!reg_dominated && rel_f < 0.04) {
      ++(*low_gain_steps);
      if (*low_gain_steps >= 2) return true;
    } else {
      *low_gain_steps = 0;
    }
  }
  return false;
}

// Steihaug-Toint l_inf trust-region truncation:
// Given ||p||_inf <= radius, returns the exact boundary step tau in [0, alpha] if p + alpha*dir
// exceeds radius (setting hit_boundary = true) to preserve CG descent without post-hoc rescaling.
inline double steihaug_linf_step(const std::vector<double>& p, const std::vector<double>& dir,
                                 double alpha, double radius, bool& hit_boundary) {
  hit_boundary = false;
  double tau = alpha;
  for (size_t i = 0; i < p.size(); ++i) {
    const double d = dir[i];
    const double nxt = p[i] + tau * d;
    if (nxt > radius && d > 0.) {
      const double cand = (radius - p[i]) / d;
      if (cand < tau) {
        tau = std::max(0., cand);
        hit_boundary = true;
      }
    } else if (nxt < -radius && d < 0.) {
      const double cand = (-radius - p[i]) / d;
      if (cand < tau) {
        tau = std::max(0., cand);
        hit_boundary = true;
      }
    }
  }
  return tau;
}

// Deterministic residual-energy stratified frequency rotation:
// - Top 1/3 highest-energy frequencies (re-ranked each outer step) are always
//   selected (weight = 1);
// - Remaining 2/3 rotate across 4 interleaved strata (weight = 4, covering all
//   remaining frequencies over 4 consecutive steps for a fixed partition);
// - Keeps ~50% of frequencies active per JVP.
inline std::vector<int> importance_frequency_weights(const std::vector<double>& freq_energy, int phase,
                                                     size_t min_rotate = 5) {
  const size_t nf = freq_energy.size();
  if (nf < min_rotate) return std::vector<int>(nf, 1);
  std::vector<size_t> order(nf);
  for (size_t i = 0; i < nf; ++i) order[i] = i;
  std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
    return freq_energy[a] > freq_energy[b];
  });
  const size_t n_top = nf / 3;
  std::vector<int> weights(nf, 0);
  for (size_t k = 0; k < n_top; ++k) weights[order[k]] = 1;
  std::vector<size_t> rest(order.begin() + static_cast<std::ptrdiff_t>(n_top), order.end());
  std::sort(rest.begin(), rest.end());
  const int slot = ((phase % 4) + 4) % 4;
  for (size_t k = 0; k < rest.size(); ++k) {
    if (static_cast<int>(k % 4) == slot) weights[rest[k]] = 4;
  }
  return weights;
}

// Feasible-set minimum-structure KKT multiplier estimate:
// At a feasible iterate (Phi_d <= target), estimates the first-order KKT multiplier in the H_m^{-1} metric
//   mu_kkt = -<g_m, H_m^{-1} g_d> / <g_d, H_m^{-1} g_d>,
// yielding equivalent penalty lambda_kkt = 1 / mu_kkt (clamped) for
// polishing min Phi_m subject to Phi_d <= Phi_d_target.
inline double kkt_polish_lambda(const std::vector<double>& gm, const std::vector<double>& gd,
                                const std::vector<double>& hinv_gd, double lambda_cur) {
  double gm_hinv_gd = 0., gd_hinv_gd = 0.;
  for (size_t i = 0; i < gm.size(); ++i) {
    gm_hinv_gd += gm[i] * hinv_gd[i];
    gd_hinv_gd += gd[i] * hinv_gd[i];
  }
  double lam = std::max(2.0 * lambda_cur, 1e-4);
  if (gd_hinv_gd > 1e-24 && gm_hinv_gd < -1e-24) {
    const double mu = -gm_hinv_gd / gd_hinv_gd;
    const double lam_kkt = 1.0 / mu;
    if (std::isfinite(lam_kkt) && lam_kkt > 0.) {
      const double hi = std::max(10.0 * lambda_cur, lam);
      lam = std::max(lam, std::min(hi, lam_kkt));
    }
  }
  return lam;
}

// Early handoff from coarse FMG to fine grid near the coarse discretization floor:
// When rms_c < 1.5 * rms_target and 2 consecutive steps reduce the objective by < 4%,
// hand off to the fine grid to avoid overfitting coarse discretization error.
inline bool should_exit_coarse_fmg_to_fine(double rms_c, double rms_target, double rel_c, int& floor_steps) {
  if (rms_c < 1.5 * rms_target && rel_c < 0.04) {
    ++floor_steps;
    return floor_steps >= 2;
  }
  floor_steps = 0;
  return false;
}

// Exact Huber robust data misfit and IRLS weights:
// delta <= 0 reduces to standard L2 (phi = sum r_i^2, grad_cov = 2*r_i, w = 1);
// delta > 0 uses r^2 for |r| <= delta and 2*delta*|r| - delta^2 for |r| > delta,
// with exact derivative 2 * w(r) * r where w(r) = min(1, delta / |r|).
inline void huber_misfit_and_weights(const std::vector<double>& res, double delta, double& phi_out,
                                     std::vector<double>& grad_covector, std::vector<double>& irls_weights) {
  const size_t n = res.size();
  phi_out = 0.;
  grad_covector.resize(n);
  irls_weights.resize(n);
  if (!(delta > 0.)) {
    for (size_t i = 0; i < n; ++i) {
      const double r = res[i];
      phi_out += r * r;
      grad_covector[i] = 2.0 * r;
      irls_weights[i] = 1.0;
    }
    return;
  }
  const double d2 = delta * delta;
  for (size_t i = 0; i < n; ++i) {
    const double r = res[i];
    const double ar = std::abs(r);
    if (ar <= delta) {
      phi_out += r * r;
      irls_weights[i] = 1.0;
      grad_covector[i] = 2.0 * r;
    } else {
      phi_out += 2.0 * delta * ar - d2;
      const double w = delta / ar;
      irls_weights[i] = w;
      grad_covector[i] = 2.0 * w * r;
    }
  }
}

// Noise-floor plateau guard against over-annealing:
// Triggers only after lambda <= 0.1 * lambda_init, phi_m >= 1.0,
// lambda * phi_m < 0.25 * phi_d, and 4 consecutive accepted steps (one full 4-stratum
// frequency-rotation cycle) have relative RMS drop < 0.5%, indicating an irreducible data noise floor.
inline bool is_noise_floor_plateau(double prev_rms, double cur_rms, double lambda, double lambda_init,
                                   double phi_d, double phi_m, int& plateau_steps) {
  const double rel_rms = (prev_rms > 1e-12) ? ((prev_rms - cur_rms) / prev_rms) : 0.0;
  const bool cooled_enough = (lambda_init > 0.) ? (lambda <= 0.1 * lambda_init) : true;
  if (cooled_enough && phi_m >= 1.0 && lambda * phi_m < 0.25 * phi_d && rel_rms < 0.005) {
    ++plateau_steps;
    return plateau_steps >= 4;
  }
  plateau_steps = 0;
  return false;
}

// Directional Rayleigh-quotient initial lambda_0 calibration (requires 1 coarse Jv solve):
//   lambda_0 = (u^T H_d u) / lambda_max(H_m),  u = g_d / ||g_d||_2.
// Scale-invariant under uniform L2 data-uncertainty scaling (e_i -> c e_i).
inline double rayleigh_gn_lambda0(double vt_hd_v, double vt_hm_v, double fallback_lambda) {
  if (vt_hd_v > 0. && vt_hm_v > 1e-24 && std::isfinite(vt_hd_v) && std::isfinite(vt_hm_v)) {
    const double lam = vt_hd_v / vt_hm_v;
    if (lam > 0. && std::isfinite(lam)) return lam;
  }
  return fallback_lambda;
}

// FMG-Nested-MG/Opt 2D MT inversion (1-DOF background alignment, coarse FMG, tau_H V-cycles, fine GNCG).
int invert_nested_mgopt(const Control& control, const std::string& lib_path, InvertStatus& status);

}  // namespace inv2d
