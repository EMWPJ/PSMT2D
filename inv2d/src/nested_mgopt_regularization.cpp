// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/nested_mgopt.hpp"
#include "inv2d/nested_mgopt_driver.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace inv2d {
namespace mgopt_detail {

namespace {
// Deterministic SplitMix64 PRNG for reproducible Rademacher Hutchinson diagonal probing.
uint64_t splitmix64(uint64_t& state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}
}  // namespace

bool env_flag_enabled(const char* name) {
  const char* val = std::getenv(name);
  return val != nullptr && val[0] != '\0' && val[0] != '0';
}

// Computes the 95th-percentile diagonal entry of a ModelHessian: reflects the active
// survey-core stiffness scale (unlike the median, which is dominated by outer padding)
// while remaining immune to isolated tiny-triangle H2 outlier vertices.
double diag_p95_of(const ModelHessian& H) {
  std::vector<double> d;
  d.reserve(static_cast<size_t>(H.n));
  for (int i = 0; i < H.n; ++i) {
    for (int k = H.row_ptr[static_cast<size_t>(i)];
         k < H.row_ptr[static_cast<size_t>(i + 1)]; ++k) {
      if (H.col[static_cast<size_t>(k)] == i) {
        if (H.value[static_cast<size_t>(k)] > 0.0) d.push_back(H.value[static_cast<size_t>(k)]);
        break;
      }
    }
  }
  if (d.empty()) return 1.0;
  std::sort(d.begin(), d.end());
  const size_t idx = std::min(d.size() - 1, (95 * d.size()) / 100);
  return d[idx];
}

// Purely geometric median earth edge length incident to station vertices on a mesh.
double station_surface_edge_length(const ForwardMesh& mesh) {
  std::vector<unsigned char> is_st(mesh.y.size(), 0);
  for (int id : mesh.station) {
    if (id >= 0 && static_cast<size_t>(id) < is_st.size()) is_st[static_cast<size_t>(id)] = 1;
  }
  std::vector<double> lens;
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    const int v[3] = {mesh.tri[3 * t], mesh.tri[3 * t + 1], mesh.tri[3 * t + 2]};
    for (int e = 0; e < 3; ++e) {
      const int a = v[e], b = v[(e + 1) % 3];
      if (is_st[static_cast<size_t>(a)] || is_st[static_cast<size_t>(b)]) {
        lens.push_back(std::hypot(mesh.y[static_cast<size_t>(b)] - mesh.y[static_cast<size_t>(a)],
                                  mesh.z[static_cast<size_t>(b)] - mesh.z[static_cast<size_t>(a)]));
      }
    }
  }
  if (lens.empty()) return 0.0;
  std::sort(lens.begin(), lens.end());
  return lens[lens.size() / 2];
}

// Computes per-vertex dual area on an earth mesh: A_i = (1/3) sum_{K ni i} area(K).
Vector earth_dual_areas(const Mesh& earth) {
  const size_t ne = earth.y.size();
  Vector area(ne, 0.0);
  for (size_t t = 0; t + 2 < earth.tri.size(); t += 3) {
    const int a = earth.tri[t], b = earth.tri[t + 1], c = earth.tri[t + 2];
    const double det = (earth.y[b] - earth.y[a]) * (earth.z[c] - earth.z[a]) -
                       (earth.z[b] - earth.z[a]) * (earth.y[c] - earth.y[a]);
    const double tri_a = 0.5 * std::abs(det);
    area[static_cast<size_t>(a)] += tri_a / 3.0;
    area[static_cast<size_t>(b)] += tri_a / 3.0;
    area[static_cast<size_t>(c)] += tri_a / 3.0;
  }
  return area;
}

// Converts vertex sensitivity density s_i into bounded dimensionless per-triangle smoothness weights.
Vector sensitivity_to_tri_weights(const Mesh& earth, const Vector& s_vert,
                                  double beta, double w_min, double w_max,
                                  double* s_ref_out) {
  const size_t nt = earth.tri.size() / 3;
  Vector s_tri(nt, 0.0);
  double s_max = 0.0;
  for (size_t t = 0; t < nt; ++t) {
    const double sv = (s_vert[earth.tri[3 * t]] + s_vert[earth.tri[3 * t + 1]] +
                       s_vert[earth.tri[3 * t + 2]]) / 3.0;
    s_tri[t] = std::max(0.0, sv);
    s_max = std::max(s_max, s_tri[t]);
  }
  std::vector<double> active;
  active.reserve(nt);
  for (double sv : s_tri) {
    if (sv >= 1.0e-3 * s_max && sv > 0.0) active.push_back(sv);
  }
  double s_ref = (s_max > 0.0) ? s_max : 1.0;
  if (!active.empty()) {
    std::sort(active.begin(), active.end());
    s_ref = active[active.size() / 2];
  }
  if (s_ref_out) *s_ref_out = s_ref;
  Vector w(nt, 1.0);
  for (size_t t = 0; t < nt; ++t) {
    const double ratio = std::max(1.0e-12, s_tri[t] / std::max(1.0e-30, s_ref));
    const double raw = std::pow(ratio, beta);
    w[t] = std::max(w_min, std::min(w_max, raw));
  }
  return w;
}

double MgoptDriver::elapsed() const {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// Evaluates Phi_m, its gradient, and optionally its majorizer Hessian.
void MgoptDriver::eval_model_term(const PSRegularization& ps, const ModelHessian& H_const,
                                  const Vector& m, const Vector& prior,
                                  double& phi_m, Vector& grad_m, ModelHessian& H_cur,
                                  bool need_H) const {
  if (bounded_h2_tau > 0.0 && h2_scale > 0.0 && penalty == PSGradientPenalty::Squared) {
    const Vector& w_tri = (&ps == &ps_f) ? w_tri_f_cached : w_tri_c_cached;
    ps.evaluate_bounded_h2(H_const, w_tri, h2_scale, bounded_h2_tau,
                           m, prior, phi_m, grad_m, H_cur, need_H);
    return;
  }
  if (!nonquad_model) {
    Vector delta(m.size());
    for (size_t i = 0; i < m.size(); ++i) delta[i] = m[i] - prior[i];
    hessian_times(H_const, delta, grad_m);
    phi_m = 0.5 * dot(delta, grad_m);
    if (need_H) H_cur = H_const;
    return;
  }
  ps.evaluate(m, prior, penalty, phi_m, grad_m, H_cur, need_H);
}

// Evaluates only the scalar model regularization energy Phi_m.
double MgoptDriver::eval_model_energy(const PSRegularization& ps, const ModelHessian& H_const,
                                      const Vector& m, const Vector& prior) const {
  if (bounded_h2_tau > 0.0 && h2_scale > 0.0 && penalty == PSGradientPenalty::Squared) {
    const Vector& w_tri = (&ps == &ps_f) ? w_tri_f_cached : w_tri_c_cached;
    double phi = 0.0;
    Vector g_unused;
    ModelHessian H_unused;
    ps.evaluate_bounded_h2(H_const, w_tri, h2_scale, bounded_h2_tau,
                           m, prior, phi, g_unused, H_unused, false);
    return phi;
  }
  if (!nonquad_model) return quad_energy(H_const, m, prior);
  double phi = 0.0;
  Vector g_unused;
  ModelHessian H_unused;
  ps.evaluate(m, prior, penalty, phi, g_unused, H_unused, false);
  return phi;
}

// Spectrum-preserving Levenberg-Marquardt damping for FactoredModelPreconditioner:
// bounds scalar gamma to [1e-6, 0.25] * lambda * hmax so scalar damping never overwhelms
// the elliptic H_m^{-1} smoother at small lambda.
double MgoptDriver::capped_lm_gamma(double lam, double hmax, double gd2, double phi_d, size_t ne) {
  const double lo = 1.0e-6 * lam * hmax;
  const double hi = 0.25 * lam * hmax;
  const double raw = gd2 / std::max(1.0, 2.0 * phi_d * static_cast<double>(ne));
  return std::max(lo, std::min(hi, raw));
}

// Strictly non-negative data-space Rademacher Hutchinson estimator of diag(2 J^T W J):
//   E[ 2 * (J^T (sqrt(W) eta))^2 ] = diag(2 J^T W J), using ONLY cheap VJP back-solves.
bool MgoptDriver::estimate_gn_diag_rademacher(HP3DataSession& sess, const Vector& full_m,
                                              const std::vector<int>& full_idx,
                                              const Vector& irls_w, const Vector& data_mask,
                                              int n_probes, Vector& d_out) {
  const size_t ne = full_idx.size();
  const size_t nd = data.size();
  d_out.assign(ne, 0.0);
  if (n_probes <= 0 || nd == 0) return true;
  Vector rhs(nd, 0.0), raw_vjp;
  uint64_t rng = 0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(nd);
  const double scale = 2.0 / static_cast<double>(n_probes);
  for (int p = 0; p < n_probes; ++p) {
    for (size_t i = 0; i < nd; ++i) {
      const double wm = (!data_mask.empty()) ? data_mask[i] : 1.0;
      const double wi = (i < irls_w.size()) ? irls_w[i] : 1.0;
      const double eff_w = (wm > 0.0 && wi > 0.0) ? (wm * wi) : 0.0;
      const double sgn = (splitmix64(rng) & 1ULL) ? 1.0 : -1.0;
      rhs[i] = (eff_w > 0.0) ? (std::sqrt(eff_w) * sgn) : 0.0;
    }
    if (sess.vjp(full_m, rhs, raw_vjp, error) != 0) return false;
    for (size_t i = 0; i < ne; ++i) {
      const double v = raw_vjp[static_cast<size_t>(full_idx[i])];
      d_out[i] += scale * v * v;
    }
  }
  return true;
}

// Builds the elliptic preconditioner diagonal vector using active-core p95 LM damping.
Vector MgoptDriver::build_prec_diag(HP3DataSession&, const Vector&,
                                    const std::vector<int>& full_idx,
                                    const Vector&, const Vector&,
                                    double lam, double hmax, double gd2, double phi_d) {
  const size_t ne = full_idx.size();
  const double gamma = capped_lm_gamma(lam, hmax, gd2, phi_d, ne);
  return Vector(ne, gamma);
}

// Builds a physics-derived coarse-mesh skin-depth frequency mask (100% mesh/background driven).
// Excludes frequencies whose skin depth delta(f, rho_bg) < skin_factor * h_surf_c,
// optionally restricting to the lowest `keep_low_frac` of resolved frequencies for Band-1 homotopy.
bool MgoptDriver::build_coarse_skin_mask(double rho_bg, double skin_factor, double keep_low_frac,
                                         const Vector& base_mask, Vector& out_mask,
                                         size_t& n_active, size_t& n_freqs_kept) const {
  out_mask.assign(data.size(), 0.0);
  n_active = 0;
  n_freqs_kept = 0;
  const size_t nf = freqs.size();
  if (nf == 0) return false;

  const double h_surf_c = station_surface_edge_length(coarse_mesh);
  // freqs is sorted ascending (lowest frequency first).
  std::vector<size_t> resolved_idx;
  for (size_t k = 0; k < nf; ++k) {
    const double delta_m = 503.2921210448704 * std::sqrt(std::max(1e-6, rho_bg) / std::max(1e-12, freqs[k]));
    if (!(skin_factor > 0.0) || delta_m >= skin_factor * h_surf_c) {
      resolved_idx.push_back(k);
    }
  }
  const size_t min_keep = std::min(nf, std::max<size_t>(4, static_cast<size_t>(std::ceil(0.35 * static_cast<double>(nf)))));
  if (resolved_idx.size() < min_keep) {
    resolved_idx.clear();
    for (size_t k = 0; k < min_keep; ++k) resolved_idx.push_back(k);
  }
  size_t use_n = resolved_idx.size();
  if (keep_low_frac > 0.0 && keep_low_frac < 0.999) {
    use_n = std::max<size_t>(3, std::min(use_n, static_cast<size_t>(std::ceil(keep_low_frac * static_cast<double>(use_n)))));
  }
  std::vector<char> keep_f(nf, 0);
  for (size_t j = 0; j < use_n; ++j) keep_f[resolved_idx[j]] = 1;
  n_freqs_kept = use_n;

  for (size_t i = 0; i < data.size(); ++i) {
    const double bw = base_mask.empty() ? 1.0 : base_mask[i];
    if (bw > 0.0 && keep_f[freq_index[i]]) {
      out_mask[i] = bw;
      ++n_active;
    }
  }
  return (n_active > 0 && n_active < data.size());
}

// Computes fixed homogeneous-background sensitivity weights ONCE on the already-factored
// coarse session at m_bg (after 1-DOF background alignment), prolongates smooth log sensitivity
// density to the fine mesh via exact C1 PS interpolation, applies tail-anchored mass and
// station-spacing-scale shallow lateral boost, and builds consistent SPD H_f and H_c.
bool MgoptDriver::init_v3_regularization(HP3DataSession& sess, const Vector& factored_full,
                                         bool sess_is_fine, double bg_log10) {
  if (sens_initialized || (penalty != PSGradientPenalty::Squared)) return true;
  sens_initialized = true;
  const bool need_rebuild = (sens_beta > 0.0) || (h2_scale > 0.0) ||
                            (std::abs(mass_alpha - 1.0) > 1e-12) || tail_anchored_mass ||
                            (shallow_y_boost > 1.0 + 1e-12);
  if (!need_rebuild) return true;

  const ForwardMesh& probe_mesh = sess_is_fine ? fine_mesh : coarse_mesh;
  const EarthMeshData& probe_e = sess_is_fine ? fine_e : coarse_e;
  const size_t ne_p = probe_e.full_idx.size();

  const bool use_factored_as_is = env_flag_enabled("PSMT2D_REFRESH_SENS") &&
                                  (factored_full.size() == probe_mesh.y.size());
  bool already_uniform = use_factored_as_is || (factored_full.size() == probe_mesh.y.size());
  if (already_uniform && !use_factored_as_is) {
    for (size_t i = 0; i < ne_p; ++i) {
      if (std::abs(factored_full[static_cast<size_t>(probe_e.full_idx[i])] - bg_log10) > 1e-10) {
        already_uniform = false;
        break;
      }
    }
  }
  Vector full_bg_p = already_uniform
                         ? factored_full
                         : build_full_log10(probe_mesh, probe_e.full_idx, Vector(ne_p, bg_log10));
  if (!already_uniform) {
    double pd_bg = 0.0;
    Vector raw_g, res_bg, iw_bg;
    std::vector<Prediction> pred_bg;
    if (eval_session_data(sess, full_bg_p, false, pd_bg, raw_g, res_bg, iw_bg, pred_bg) != 0) {
      return false;
    }
  }

  const double t_sens0 = elapsed();
  Vector w_tri_f, w_tri_c, mw_tri_f, mw_tri_c;
  if (sens_beta > 0.0 || tail_anchored_mass) {
    const size_t ne_f = fine_e.full_idx.size();
    const size_t ne_c = coarse_e.full_idx.size();

    Vector d_gn_p;
    if (!estimate_gn_diag_rademacher(sess, full_bg_p, probe_e.full_idx, Vector(), Vector(), 16, d_gn_p)) {
      return false;
    }

    const Vector area_p = earth_dual_areas(probe_e.earth);
    Vector s_p(ne_p, 0.0);
    double s_p_max = 0.0;
    for (size_t i = 0; i < ne_p; ++i) {
      s_p[i] = std::sqrt(std::max(0.0, d_gn_p[i]) / std::max(1.0e-12, area_p[i]));
      s_p_max = std::max(s_p_max, s_p[i]);
    }
    const double s_floor = std::max(1.0e-30, 1.0e-12 * s_p_max);
    Vector log_s_p(ne_p, 0.0);
    for (size_t i = 0; i < ne_p; ++i) {
      log_s_p[i] = std::log(std::max(s_floor, s_p[i]));
    }

    Vector s_f, s_c;
    if (sess_is_fine) {
      s_f = std::move(s_p);
      Vector log_s_c = prolong_linear_ps(pull_f2c, coarse_e.remap, ne_c, log_s_p);
      s_c.assign(ne_c, 0.0);
      for (size_t i = 0; i < ne_c; ++i) {
        s_c[i] = std::min(s_p_max, std::exp(std::max(-60.0, std::min(60.0, log_s_c[i]))));
      }
    } else {
      s_c = std::move(s_p);
      Vector log_s_f = prolong_linear_ps(pull_c2f, fine_e.remap, ne_f, log_s_p);
      s_f.assign(ne_f, 0.0);
      for (size_t i = 0; i < ne_f; ++i) {
        s_f[i] = std::min(s_p_max, std::exp(std::max(-60.0, std::min(60.0, log_s_f[i]))));
      }
    }

    double s_ref_f = 1.0;
    w_tri_f = sensitivity_to_tri_weights(fine_e.earth, s_f, sens_beta, sens_wmin, sens_wmax, &s_ref_f);
    // Normalize coarse triangles by the exact same s_ref_f for two-grid consistency.
    const size_t ntc = coarse_e.earth.tri.size() / 3;
    w_tri_c.assign(ntc, 1.0);
    for (size_t t = 0; t < ntc; ++t) {
      const double sv = (s_c[coarse_e.earth.tri[3 * t]] + s_c[coarse_e.earth.tri[3 * t + 1]] +
                         s_c[coarse_e.earth.tri[3 * t + 2]]) / 3.0;
      const double ratio = std::max(1.0e-12, sv / std::max(1.0e-30, s_ref_f));
      w_tri_c[t] = std::max(sens_wmin, std::min(sens_wmax, std::pow(ratio, sens_beta)));
    }

    if (tail_anchored_mass) {
      const size_t ntf = fine_e.earth.tri.size() / 3;
      mw_tri_f.assign(ntf, 1.0);
      mw_tri_c.assign(ntc, 1.0);
      const double core_floor = env_flag_enabled("PSMT2D_ZERO_CORE_MASS") ? 1.0e-4 : 0.05;
      auto calc_mw = [&](double sv) -> double {
        // Tail-anchored mass: core_floor inside illuminated core, full (1.0) in unilluminated deep/outer tail.
        const double r = sv / std::max(1.0e-30, 0.08 * s_ref_f);
        return core_floor + (1.0 - core_floor) / (1.0 + r * r);
      };
      for (size_t t = 0; t < ntf; ++t) {
        const double sv = (s_f[fine_e.earth.tri[3 * t]] + s_f[fine_e.earth.tri[3 * t + 1]] +
                           s_f[fine_e.earth.tri[3 * t + 2]]) / 3.0;
        mw_tri_f[t] = calc_mw(sv);
      }
      for (size_t t = 0; t < ntc; ++t) {
        const double sv = (s_c[coarse_e.earth.tri[3 * t]] + s_c[coarse_e.earth.tri[3 * t + 1]] +
                           s_c[coarse_e.earth.tri[3 * t + 2]]) / 3.0;
        mw_tri_c[t] = calc_mw(sv);
      }
    }

    const double sens_dt = elapsed() - t_sens0;
    std::fprintf(stderr, "v3_sens_reg mesh %s sens_t %.2fs beta %.2f w[%.2f,%.2f] h2 %.1e tau %.1f mass %.1f tail %d s_ref %.3e t %.1fs\n",
                 sess_is_fine ? "fine" : "coarse", sens_dt, sens_beta, sens_wmin, sens_wmax,
                 h2_scale, bounded_h2_tau, mass_alpha, tail_anchored_mass ? 1 : 0, s_ref_f, elapsed());
    std::fflush(stderr);
  } else {
    std::fprintf(stderr, "v3_reg h2 %.2f mass %.2f t %.1fs\n", h2_scale, mass_alpha, elapsed());
    std::fflush(stderr);
  }

  // Purely geometric station-spacing-scale shallow lateral boost (sy >= 1, sz = 1):
  // suppresses discrete inter-station ripples for z_depth <= O(d_sta) while smoothly
  // relaxing to 1.0 (isotropic) at depth, evaluated identically on fine and coarse meshes.
  Vector sy_tri_f, sy_tri_c;
  if (shallow_y_boost > 1.0 + 1e-12 && fine_mesh.station.size() >= 2 && shallow_z_scale > 0.0) {
    std::vector<std::pair<double, double>> sts;
    sts.reserve(fine_mesh.station.size());
    for (int id : fine_mesh.station) {
      if (id >= 0 && static_cast<size_t>(id) < fine_mesh.y.size()) {
        sts.emplace_back(fine_mesh.y[static_cast<size_t>(id)], fine_mesh.z[static_cast<size_t>(id)]);
      }
    }
    std::sort(sts.begin(), sts.end());
    std::vector<double> gaps;
    for (size_t i = 1; i < sts.size(); ++i) {
      const double g = sts[i].first - sts[i - 1].first;
      if (g > 1e-6) gaps.push_back(g);
    }
    if (!gaps.empty()) {
      std::sort(gaps.begin(), gaps.end());
      const double d_sta = gaps[gaps.size() / 2];
      const double z0 = shallow_z_scale * d_sta;
      auto build_sy = [&](const Mesh& earth) -> Vector {
        const size_t nt = earth.tri.size() / 3;
        Vector sy(nt, 1.0);
        for (size_t t = 0; t < nt; ++t) {
          const int a = earth.tri[3 * t], b = earth.tri[3 * t + 1], c = earth.tri[3 * t + 2];
          const double yc = (earth.y[a] + earth.y[b] + earth.y[c]) / 3.0;
          const double zc = (earth.z[a] + earth.z[b] + earth.z[c]) / 3.0;
          double z_surf = sts.front().second;
          if (!std::isfinite(yc)) {
            z_surf = sts.front().second;
          } else if (yc >= sts.back().first) {
            z_surf = sts.back().second;
          } else if (yc > sts.front().first) {
            auto it = std::upper_bound(
                sts.begin(), sts.end(), yc,
                [](double val, const std::pair<double, double>& p) { return val < p.first; });
            const size_t idx = static_cast<size_t>(it - sts.begin());
            if (idx == 0) {
              z_surf = sts.front().second;
            } else if (idx >= sts.size()) {
              z_surf = sts.back().second;
            } else {
              const double dy = sts[idx].first - sts[idx - 1].first;
              const double f = (dy > 1e-12) ? ((yc - sts[idx - 1].first) / dy) : 0.0;
              z_surf = sts[idx - 1].second + f * (sts[idx].second - sts[idx - 1].second);
            }
          }
          const double depth = std::max(0.0, zc - z_surf);
          const double r = depth / z0;
          sy[t] = 1.0 + (shallow_y_boost - 1.0) * std::exp(-0.5 * r * r);
        }
        return sy;
      };
      sy_tri_f = build_sy(fine_e.earth);
      sy_tri_c = build_sy(coarse_e.earth);
      std::fprintf(stderr, "v3_shallow_y_boost sy %.2f zscale %.2f d_sta %.1fm z0 %.1fm\n",
                   shallow_y_boost, shallow_z_scale, d_sta, z0);
      std::fflush(stderr);
    }
  }

  w_tri_f_cached = w_tri_f;
  w_tri_c_cached = w_tri_c;
  const double base_h2 = (bounded_h2_tau > 0.0) ? 0.0 : h2_scale;
  ps_f.weighted_hessian(H_f, w_tri_f, mass_alpha, base_h2, mw_tri_f, sy_tri_f);
  ps_c.weighted_hessian(H_c, w_tri_c, mass_alpha, base_h2, mw_tri_c, sy_tri_c);
  fine_e.hmax = diag_p95_of(H_f);
  coarse_e.hmax = diag_p95_of(H_c);
  return true;
}

}  // namespace mgopt_detail
}  // namespace inv2d
