// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Goal-oriented C1 Powell-Sabin Adaptive Multigrid-Optimization (PSMT2D-MGOpt):
//   - Starts from a coarse mesh or physics-driven Auto-L0 triangulation (mesh auto).
//   - Continuous h_surf/delta_min frequency-mesh continuation across Rivara LEB levels.
//   - Strictly-convex separable anisotropic Huber-TV regularization (grad_tau=0.20,
//     sy=3.5->1.5, uniform-background sensitivity weighting beta=0.25, w_min=0.25,
//     w_max=1.0, resistive-zone weight w_res=0.06 anchored to max(bg, prior),
//     zero-core-residual mass alpha_mass=4.0, mass_cut=0.05).
//   - Full-hierarchy Nash first-order tau_H MG/Opt V(1,0)-cycle (Level k -> ... -> L0 -> Level k)
//     using exact discrete adjoint C1 Powell-Sabin transfer operators (P, P^T).
//   - Sensitivity-normalized residual DWR + C1 ZZ Dorfler (theta=0.5) + residual-active
//     station-localized skin-depth marking with broadband/outlier noise-floor guards.
//   - Active Morozov discrepancy-boundary continuation (Phase 3) whenever overfit.

#include "inv2d/amr_refine.hpp"
#include "inv2d/nested_mgopt.hpp"
#include "inv2d/nested_mgopt_driver.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/profiled_coarse_gauss_newton.hpp"
#include "inv2d/ps_regularization.hpp"
#include "inv2d/survey.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace {

using mgopt_detail::EarthMeshData;
using mgopt_detail::MgoptDriver;
using mgopt_detail::MgoptLogRow;
using mgopt_detail::MgoptStateSummary;
using mgopt_detail::Vector;
using mgopt_detail::build_coarse_station_p4_orders;
using mgopt_detail::build_full_log10;
using mgopt_detail::diag_p95_of;
using mgopt_detail::dot;
using mgopt_detail::earth_dual_areas;
using mgopt_detail::ensure_dir;
using mgopt_detail::env_flag_enabled;
using mgopt_detail::extract_earth;
using mgopt_detail::hessian_times;
using mgopt_detail::internal_value;
using mgopt_detail::prolong_linear_ps;
using mgopt_detail::restrict_linear_ps_transpose;
using mgopt_detail::solve_gncg;
using mgopt_detail::station_surface_edge_length;
using mgopt_detail::write_iteration_file;
using mgopt_detail::write_rms_file;
using mgopt_detail::write_state_json;

uint64_t amr_splitmix64(uint64_t& state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

int parse_env_int(const char* name, int fallback, int lo, int hi, bool* valid_out = nullptr) {
  if (valid_out) *valid_out = false;
  const char* raw = std::getenv(name);
  if (!raw || raw[0] == '\0') return fallback;
  char* endp = nullptr;
  const long val = std::strtol(raw, &endp, 10);
  if (endp == raw || (endp && *endp != '\0') || val < static_cast<long>(lo) || val > static_cast<long>(hi)) {
    std::fprintf(stderr, "amr_warn invalid %s='%s' (expected [%d, %d]), using default %d\n",
                 name, raw, lo, hi, fallback);
    std::fflush(stderr);
    return fallback;
  }
  if (valid_out) *valid_out = true;
  return static_cast<int>(val);
}

double parse_env_double(const char* name, double fallback, double lo, double hi) {
  const char* raw = std::getenv(name);
  if (!raw || raw[0] == '\0') return fallback;
  char* endp = nullptr;
  const double val = std::strtod(raw, &endp);
  if (endp == raw || (endp && *endp != '\0') || !std::isfinite(val) || val < lo || val > hi) {
    std::fprintf(stderr, "amr_warn invalid %s='%s' (expected [%.3g, %.3g]), using default %.3g\n",
                 name, raw, lo, hi, fallback);
    std::fflush(stderr);
    return fallback;
  }
  return val;
}

bool all_finite(const Vector& v) {
  for (double x : v) {
    if (!std::isfinite(x)) return false;
  }
  return true;
}

// Calibrated Morozov discrepancy target under Huber loss: for r ~ N(0, rms_target^2),
// E[rho_delta(r)] = rms_target^2 * huber_normal_expected_loss(delta / rms_target).
double huber_effective_rms_target(double rms_target, double huber_delta) {
  if (!(huber_delta > 0.0) || !std::isfinite(huber_delta)) return rms_target;
  const double expected_loss = huber_normal_expected_loss(huber_delta / std::max(1e-12, rms_target));
  return rms_target * std::sqrt(std::max(1e-6, expected_loss));
}

// Computes local near-surface skin-depth resolution ratio kappa_local = h_surf / delta_min(rho_p10)
// using the 10th-percentile inverted resistivity in the shallow earth band beneath the station array.
double compute_local_surface_kappa(const ForwardMesh& mesh, const EarthMeshData& e_data,
                                   const Vector& m_cur, double h_surf,
                                   double max_freq_hz, double rho_bg) {
  if (!(max_freq_hz > 0.0) || !(h_surf > 0.0) || mesh.station.empty()) return -1.0;
  std::vector<std::pair<double, double>> sts;
  sts.reserve(mesh.station.size());
  for (int id : mesh.station) {
    if (id >= 0 && static_cast<size_t>(id) < mesh.y.size()) {
      sts.emplace_back(mesh.y[static_cast<size_t>(id)], mesh.z[static_cast<size_t>(id)]);
    }
  }
  if (sts.empty()) return -1.0;
  std::sort(sts.begin(), sts.end());
  auto surface_z_at = [&](double yv) -> double {
    if (!std::isfinite(yv)) return sts.front().second;
    if (yv <= sts.front().first) return sts.front().second;
    if (yv >= sts.back().first) return sts.back().second;
    auto it = std::lower_bound(
        sts.begin(), sts.end(), yv,
        [](const std::pair<double, double>& p, double val) { return p.first < val; });
    if (it == sts.begin()) return it->second;
    if (it == sts.end()) return sts.back().second;
    const auto prev = std::prev(it);
    const double dy = it->first - prev->first;
    const double t = (dy > 1e-12) ? ((yv - prev->first) / dy) : 0.0;
    return prev->second + t * (it->second - prev->second);
  };
  const double y_lo = sts.front().first - 2.0 * h_surf;
  const double y_hi = sts.back().first + 2.0 * h_surf;
  const double delta_min_bg = 503.2921210448704 * std::sqrt(std::max(1e-4, rho_bg) / max_freq_hz);
  const double max_depth = std::max(3.0 * h_surf, 2.0 * delta_min_bg);
  std::vector<double> shallow_rhos;
  shallow_rhos.reserve(e_data.full_idx.size());
  for (size_t i = 0; i < e_data.full_idx.size() && i < m_cur.size(); ++i) {
    const size_t fv = static_cast<size_t>(e_data.full_idx[i]);
    const double yv = mesh.y[fv];
    if (!std::isfinite(yv) || yv < y_lo || yv > y_hi || !std::isfinite(mesh.z[fv])) continue;
    const double depth = mesh.z[fv] - surface_z_at(yv);
    if (depth >= -1.0e-3 && depth <= max_depth && std::isfinite(m_cur[i])) {
      shallow_rhos.push_back(std::pow(10.0, m_cur[i]));
    }
  }
  double rho_loc = rho_bg;
  if (!shallow_rhos.empty()) {
    std::sort(shallow_rhos.begin(), shallow_rhos.end());
    const size_t idx10 = std::min(shallow_rhos.size() - 1, shallow_rhos.size() / 10);
    rho_loc = shallow_rhos[idx10];
  }
  const double delta_loc = 503.2921210448704 * std::sqrt(std::max(1e-4, rho_loc) / max_freq_hz);
  return h_surf / std::max(1e-9, delta_loc);
}

// Initializes L0 mesh (either auto-generated or loaded from disk) and sorted (y, z) station list.
int init_amr_l0_mesh_and_stations(const Control& control, const std::vector<Datum>& data,
                                  const std::vector<double>& freqs, ForwardMesh& cur_mesh,
                                  std::vector<std::pair<double, double>>& stations,
                                  bool& used_auto_l0, InvertStatus& status) {
  std::string error;
  const bool skip_coarse = env_flag_enabled("PSMT2D_SKIP_COARSE");
  const bool has_explicit_fine =
      !control.mesh_path.empty() && control.mesh_path != "auto" && control.mesh_path != "AUTO";
  const std::string start_mesh_path =
      (skip_coarse && has_explicit_fine)
          ? control.mesh_path
          : (!control.coarse_mesh.empty() ? control.coarse_mesh : control.mesh_path);
  const bool explicit_auto = (start_mesh_path == "auto" || start_mesh_path == "AUTO");
  const bool env_auto_l0 = !skip_coarse && env_flag_enabled("PSMT2D_AMR_AUTO_L0");
  used_auto_l0 = (explicit_auto || env_auto_l0);

  if (used_auto_l0) {
    double rho_init = 100.0;
    if (explicit_auto) {
      std::string st_warn;
      if (!read_modem_station_yz(control.data_path, stations, &st_warn)) {
        std::vector<double> xs;
        xs.reserve(data.size());
        for (const Datum& d : data) {
          if (std::isfinite(d.x_m)) xs.push_back(d.x_m);
        }
        std::sort(xs.begin(), xs.end());
        for (double x : xs) {
          if (stations.empty() || std::abs(x - stations.back().first) > 1.0e-3) {
            stations.emplace_back(x, 0.0);
          }
        }
      } else if (!st_warn.empty()) {
        std::fprintf(stderr, "amr_warn %s\n", st_warn.c_str());
        std::fflush(stderr);
      }
      std::vector<double> log10_rhos;
      for (const Datum& d : data) {
        if (d.q == Quantity::Log10RhoTe || d.q == Quantity::Log10RhoTm) {
          if (std::isfinite(d.value)) log10_rhos.push_back(d.value);
        }
      }
      if (!log10_rhos.empty()) {
        std::sort(log10_rhos.begin(), log10_rhos.end());
        const double med_l10 = log10_rhos[log10_rhos.size() / 2];
        rho_init = std::max(control.rho_min, std::min(control.rho_max, std::pow(10.0, med_l10)));
      } else {
        std::fprintf(stderr,
                     "amr_warn explicit_auto no apparent-resistivity records (phase/tipper-only); "
                     "using default rho_init %.1f Ohm-m\n", rho_init);
        std::fflush(stderr);
      }
    } else {
      ForwardMesh tmp_mesh;
      if (!read_mesh(start_mesh_path, tmp_mesh, error)) {
        status.code = 1;
        status.message = error.empty() ? "Failed to read mesh for station/background extraction" : error;
        return 1;
      }
      for (int id : tmp_mesh.station) {
        if (id < 0 || static_cast<size_t>(id) >= tmp_mesh.y.size()) {
          status.code = 1;
          status.message = "Invalid station index in input mesh";
          return 1;
        }
        stations.emplace_back(tmp_mesh.y[static_cast<size_t>(id)], tmp_mesh.z[static_cast<size_t>(id)]);
      }
      std::sort(stations.begin(), stations.end());
      const EarthMeshData tmp_e = extract_earth(tmp_mesh);
      std::vector<double> earth_rhos;
      earth_rhos.reserve(tmp_e.full_idx.size());
      for (int fv : tmp_e.full_idx) {
        const double rv = tmp_mesh.rho[static_cast<size_t>(fv)];
        if (rv > 0.0 && std::isfinite(rv)) earth_rhos.push_back(rv);
      }
      if (!earth_rhos.empty()) {
        std::sort(earth_rhos.begin(), earth_rhos.end());
        rho_init = std::max(control.rho_min, std::min(control.rho_max, earth_rhos[earth_rhos.size() / 2]));
      }
    }
    AutoL0MeshStats auto_stats;
    try {
      cur_mesh = generate_auto_l0_mesh(stations, freqs, rho_init, &auto_stats);
    } catch (const std::exception& ex) {
      status.code = 2;
      status.message = std::string("Auto L0 mesh generation failed: ") + ex.what();
      return 2;
    }
    std::fprintf(stderr,
                 "amr_auto_l0 verts %zu+%zu tris %zu+%zu min_ang %.2fdeg pad %.1fkm air %.1fkm h_surf %.1fm rho_init %.1f\n",
                 auto_stats.n_earth_verts, auto_stats.n_air_verts,
                 auto_stats.n_earth_tris, auto_stats.n_air_tris,
                 auto_stats.min_angle_deg, auto_stats.pad_m * 1e-3,
                 auto_stats.air_height_m * 1e-3, auto_stats.h_surf_m, rho_init);
    std::fflush(stderr);
  } else {
    if (!read_mesh(start_mesh_path, cur_mesh, error)) {
      status.code = 1;
      status.message = error.empty() ? "Failed to read initial coarse mesh" : error;
      return 1;
    }
    for (int id : cur_mesh.station) {
      if (id < 0 || static_cast<size_t>(id) >= cur_mesh.y.size()) {
        status.code = 1;
        status.message = "Invalid station index in initial coarse mesh";
        return 1;
      }
      stations.emplace_back(cur_mesh.y[static_cast<size_t>(id)], cur_mesh.z[static_cast<size_t>(id)]);
    }
    std::sort(stations.begin(), stations.end());
  }
  return 0;
}

int eval_data(HP3DataSession& sess, const Vector& full_m, bool with_grad,
              double huber_delta, const Vector& data_mask,
              double& phi_out, Vector& raw_grad_out, Vector& res_out,
              Vector& irls_w_out, std::vector<Prediction>& pred_out, std::string& error) {
  if (data_mask.empty()) {
    if (!(huber_delta > 0.0)) {
      irls_w_out.clear();
      return sess.evaluate(full_m, with_grad, phi_out, raw_grad_out, res_out, pred_out, error);
    }
    double l2_phi = 0.0;
    Vector dummy_g;
    if (sess.evaluate(full_m, false, l2_phi, dummy_g, res_out, pred_out, error) != 0) return 1;
    Vector gcov;
    huber_misfit_and_weights(res_out, huber_delta, phi_out, gcov, irls_w_out);
    if (with_grad) {
      if (sess.vjp(full_m, gcov, raw_grad_out, error) != 0) return 1;
    } else {
      raw_grad_out.clear();
    }
    return 0;
  }
  double l2_phi = 0.0;
  Vector dummy_g;
  if (sess.evaluate(full_m, false, l2_phi, dummy_g, res_out, pred_out, error) != 0) return 1;
  if (data_mask.size() != res_out.size()) {
    error = "eval_data: data_mask size mismatch";
    return 1;
  }
  Vector gcov;
  if (huber_delta > 0.0) {
    huber_misfit_and_weights(res_out, huber_delta, phi_out, gcov, irls_w_out);
  } else {
    gcov.resize(res_out.size());
    irls_w_out.assign(res_out.size(), 1.0);
    for (size_t i = 0; i < res_out.size(); ++i) gcov[i] = 2.0 * res_out[i];
  }
  phi_out = 0.0;
  for (size_t i = 0; i < res_out.size(); ++i) {
    const double wm = data_mask[i];
    if (wm <= 0.0) {
      res_out[i] = 0.0;
      gcov[i] = 0.0;
      irls_w_out[i] = 0.0;
    } else {
      phi_out += wm * huber_loss_scalar(res_out[i], huber_delta);
      gcov[i] *= wm;
      irls_w_out[i] *= wm;
    }
  }
  if (with_grad) {
    if (sess.vjp(full_m, gcov, raw_grad_out, error) != 0) return 1;
  } else {
    raw_grad_out.clear();
  }
  return 0;
}

bool build_skin_freq_mask(const ForwardMesh& mesh, const std::vector<Datum>& data,
                          const std::vector<double>& freqs, const std::vector<size_t>& freq_index,
                          double rho_bg, double skin_mult, double keep_low_frac,
                          Vector& out_mask, size_t& n_obs, size_t& n_freqs_kept) {
  out_mask.assign(data.size(), 0.0);
  n_obs = 0;
  n_freqs_kept = 0;
  const size_t nf = freqs.size();
  if (nf == 0) return false;

  const double h_surf = station_surface_edge_length(mesh);
  std::vector<size_t> resolved;
  for (size_t k = 0; k < nf; ++k) {
    const double delta = 503.2921210448704 * std::sqrt(std::max(1e-6, rho_bg) / std::max(1e-12, freqs[k]));
    if (!(skin_mult > 0.0) || delta >= skin_mult * h_surf) {
      resolved.push_back(k);
    }
  }
  const size_t min_keep = std::min(nf, std::max<size_t>(4, static_cast<size_t>(std::ceil(0.35 * static_cast<double>(nf)))));
  if (resolved.size() < min_keep) {
    resolved.clear();
    for (size_t k = 0; k < min_keep; ++k) resolved.push_back(k);
  }
  size_t use_n = resolved.size();
  if (keep_low_frac > 0.0 && keep_low_frac < 0.999) {
    use_n = std::max<size_t>(3, std::min(use_n, static_cast<size_t>(std::ceil(keep_low_frac * static_cast<double>(use_n)))));
  }
  if (use_n >= nf) {
    out_mask.clear();
    n_obs = data.size();
    n_freqs_kept = nf;
    return false;
  }
  std::vector<char> keep_f(nf, 0);
  for (size_t j = 0; j < use_n; ++j) keep_f[resolved[j]] = 1;
  n_freqs_kept = use_n;
  for (size_t i = 0; i < data.size(); ++i) {
    if (keep_f[freq_index[i]]) {
      out_mask[i] = 1.0;
      ++n_obs;
    }
  }
  return true;
}

// Parameter-free, mesh-independent sensitivity-measure median s_ref:
//   int_{s <= s_ref} s dA = 0.5 * int_Omega s dA.
// Invariant under arbitrary local Rivara LEB refinement of a continuous field s(y,z)
// and naturally immune to large unilluminated outer-padding triangles (where s*dA -> 0).
double area_weighted_median_sref(const Mesh& earth, const Vector& s_vert,
                                 const std::vector<std::pair<double, double>>&) {
  const size_t nt = earth.tri.size() / 3;
  std::vector<std::pair<double, double>> sv_mass;
  sv_mass.reserve(nt);
  double total_mass = 0.0;
  for (size_t t = 0; t < nt; ++t) {
    const int a = earth.tri[3 * t], b = earth.tri[3 * t + 1], c = earth.tri[3 * t + 2];
    const double sv = std::max(0.0, (s_vert[static_cast<size_t>(a)] +
                                     s_vert[static_cast<size_t>(b)] +
                                     s_vert[static_cast<size_t>(c)]) / 3.0);
    const double det = (earth.y[b] - earth.y[a]) * (earth.z[c] - earth.z[a]) -
                       (earth.z[b] - earth.z[a]) * (earth.y[c] - earth.y[a]);
    const double tri_a = 0.5 * std::abs(det);
    const double mass = sv * tri_a;
    if (sv > 0.0 && mass > 0.0) {
      sv_mass.emplace_back(sv, mass);
      total_mass += mass;
    }
  }
  if (sv_mass.empty() || !(total_mass > 0.0)) return 1.0;
  std::sort(sv_mass.begin(), sv_mass.end(),
            [](const std::pair<double, double>& x, const std::pair<double, double>& y) {
              return x.first < y.first;
            });
  const double half_mass = 0.5 * total_mass;
  double cum = 0.0;
  for (const auto& p : sv_mass) {
    cum += p.second;
    if (cum >= half_mass) return p.first;
  }
  return sv_mass.back().first;
}

// Smooth a positive vertex field in log-space via graph-neighborhood averaging
// to remove Hutchinson Rademacher Monte Carlo variance without shifting depth decay.
void smooth_log_field_graph(const Mesh& earth, Vector& s_v, int n_passes) {
  if (n_passes <= 0 || s_v.empty()) return;
  const size_t nv = s_v.size();
  std::vector<std::vector<int>> adj(nv);
  const size_t nt = earth.tri.size() / 3;
  for (size_t t = 0; t < nt; ++t) {
    const int a = earth.tri[3 * t], b = earth.tri[3 * t + 1], c = earth.tri[3 * t + 2];
    adj[static_cast<size_t>(a)].push_back(b);
    adj[static_cast<size_t>(a)].push_back(c);
    adj[static_cast<size_t>(b)].push_back(a);
    adj[static_cast<size_t>(b)].push_back(c);
    adj[static_cast<size_t>(c)].push_back(a);
    adj[static_cast<size_t>(c)].push_back(b);
  }
  for (auto& nb : adj) {
    std::sort(nb.begin(), nb.end());
    nb.erase(std::unique(nb.begin(), nb.end()), nb.end());
  }
  Vector cur(nv), nxt(nv);
  for (size_t i = 0; i < nv; ++i) cur[i] = std::log(std::max(1.0e-30, s_v[i]));
  for (int p = 0; p < n_passes; ++p) {
    for (size_t i = 0; i < nv; ++i) {
      if (adj[i].empty()) {
        nxt[i] = cur[i];
      } else {
        double sum = 0.0;
        for (int u : adj[i]) sum += cur[static_cast<size_t>(u)];
        nxt[i] = 0.5 * cur[i] + 0.5 * (sum / static_cast<double>(adj[i].size()));
      }
    }
    cur.swap(nxt);
  }
  for (size_t i = 0; i < nv; ++i) s_v[i] = std::exp(cur[i]);
}

// Reference sensitivity scale s_ref: mode 0 = sensitivity-mass-weighted median (V4 default),
// mode 1 = active unweighted triangle median (s >= 1e-3 * s_max, v3.2-aligned).
double compute_amr_sref(const Mesh& earth, const Vector& s_vert,
                        const std::vector<std::pair<double, double>>& stations) {
  const int sref_mode = parse_env_int("PSMT2D_AMR_SREF_MODE", 0, 0, 1);
  if (sref_mode == 0) {
    return area_weighted_median_sref(earth, s_vert, stations);
  }
  const size_t nt = earth.tri.size() / 3;
  if (nt == 0) return 1.0;
  double s_max = 0.0;
  std::vector<double> sv_all(nt, 0.0);
  for (size_t t = 0; t < nt; ++t) {
    const double sv = std::max(0.0, (s_vert[static_cast<size_t>(earth.tri[3 * t])] +
                                     s_vert[static_cast<size_t>(earth.tri[3 * t + 1])] +
                                     s_vert[static_cast<size_t>(earth.tri[3 * t + 2])]) / 3.0);
    sv_all[t] = sv;
    if (sv > s_max) s_max = sv;
  }
  if (!(s_max > 0.0)) return 1.0;
  std::vector<double> active;
  active.reserve(nt);
  const double thresh = 1.0e-3 * s_max;
  for (double sv : sv_all) {
    if (sv >= thresh) active.push_back(sv);
  }
  if (active.empty()) return s_max;
  std::nth_element(active.begin(), active.begin() + static_cast<ptrdiff_t>(active.size() / 2), active.end());
  return active[active.size() / 2];
}

// Compact active subset of observations and frequencies for partial-band / TE-first stages,
// avoiding redundant factorization of masked-out frequencies and inactive polarizations.
void build_stage_subset(const std::vector<Datum>& data, const std::vector<double>& freqs,
                        const std::vector<size_t>& freq_index, const Vector& mask,
                        std::vector<Datum>& sub_data, std::vector<double>& sub_freqs,
                        std::vector<size_t>& sub_freq_index) {
  sub_data.clear();
  sub_freqs.clear();
  sub_freq_index.clear();
  std::vector<int> old_to_new(freqs.size(), -1);
  for (size_t i = 0; i < data.size(); ++i) {
    if (mask[i] > 0.0) old_to_new[freq_index[i]] = 0;
  }
  for (size_t k = 0; k < freqs.size(); ++k) {
    if (old_to_new[k] == 0) {
      old_to_new[k] = static_cast<int>(sub_freqs.size());
      sub_freqs.push_back(freqs[k]);
    }
  }
  sub_data.reserve(data.size());
  sub_freq_index.reserve(data.size());
  for (size_t i = 0; i < data.size(); ++i) {
    if (mask[i] > 0.0) {
      sub_data.push_back(data[i]);
      sub_freq_index.push_back(static_cast<size_t>(old_to_new[freq_index[i]]));
    }
  }
}

// Rademacher Hutchinson sensitivity density evaluated at model m_probe.
Vector probe_model_sensitivity(HP3DataSession& sess, const ForwardMesh& mesh,
                               const EarthMeshData& e_data, size_t n_data,
                               const std::vector<std::pair<double, double>>& stations,
                               const Vector& m_probe, int n_probes,
                               double& s_ref_out, std::string& error) {
  const size_t ne = e_data.full_idx.size();
  Vector full_m = build_full_log10(mesh, e_data.full_idx, m_probe);
  double pd_dummy = 0.0;
  Vector g_dummy, res_dummy;
  std::vector<Prediction> pred_dummy;
  if (sess.evaluate(full_m, false, pd_dummy, g_dummy, res_dummy, pred_dummy, error) != 0) {
    throw std::runtime_error("AMR sensitivity factorize failed: " + error);
  }
  Vector d_gn(ne, 0.0), rhs(n_data, 0.0), vjp_raw;
  uint64_t rng = 0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(n_data);
  n_probes = std::max(4, n_probes);
  const double sc = 2.0 / static_cast<double>(n_probes);
  for (int p = 0; p < n_probes; ++p) {
    for (size_t i = 0; i < n_data; ++i) rhs[i] = (amr_splitmix64(rng) & 1ULL) ? 1.0 : -1.0;
    if (sess.vjp(full_m, rhs, vjp_raw, error) != 0) {
      throw std::runtime_error("AMR sensitivity probe failed: " + error);
    }
    for (size_t i = 0; i < ne; ++i) {
      const double v = vjp_raw[static_cast<size_t>(e_data.full_idx[i])];
      d_gn[i] += sc * v * v;
    }
  }
  // True continuum sensitivity density s_cont = sqrt(d_gn_i) / A_i (units m^-2):
  // since nodal Jacobian column J_i = int (dd/dm) phi_i dA scales as O(A_i),
  // d_gn_i = E[(r^T J_i)^2] scales as O(A_i^2), so dividing sqrt(d_gn_i) by A_i
  // makes s_v truly mesh-independent under arbitrary local Rivara LEB refinement.
  const Vector area = earth_dual_areas(e_data.earth);
  Vector s_v(ne, 0.0);
  for (size_t i = 0; i < ne; ++i) {
    s_v[i] = std::sqrt(std::max(0.0, d_gn[i])) / std::max(1e-12, area[i]);
  }
  const int sens_smooth = parse_env_int("PSMT2D_AMR_SENS_SMOOTH", 3, 0, 10);
  if (sens_smooth > 0) {
    smooth_log_field_graph(e_data.earth, s_v, sens_smooth);
  }
  s_ref_out = compute_amr_sref(e_data.earth, s_v, stations);
  return s_v;
}

// Purely geometric station-spacing-scale shallow lateral boost (sy >= 1, sz = 1):
// suppresses discrete inter-station near-surface ripples for z_depth <= O(d_sta)
// while smoothly relaxing to 1.0 (isotropic) at depth.
Vector build_shallow_lateral_boost(const Mesh& earth,
                                   const std::vector<std::pair<double, double>>& stations,
                                   double shallow_y_boost, double shallow_z_scale,
                                   double deep_y_boost = 1.0) {
  const size_t nt = earth.tri.size() / 3;
  const double base_sy = std::max(1.0, deep_y_boost);
  const double peak_sy = std::max(base_sy, shallow_y_boost);
  if (!(peak_sy > 1.0 + 1e-12) || stations.size() < 2 || !(shallow_z_scale > 0.0)) {
    return Vector();
  }
  std::vector<double> gaps;
  gaps.reserve(stations.size());
  for (size_t i = 1; i < stations.size(); ++i) {
    const double g = stations[i].first - stations[i - 1].first;
    if (g > 1e-6) gaps.push_back(g);
  }
  if (gaps.empty()) return Vector();
  std::sort(gaps.begin(), gaps.end());
  const double d_sta = gaps[gaps.size() / 2];
  const double z0 = shallow_z_scale * d_sta;
  Vector sy(nt, base_sy);
  for (size_t t = 0; t < nt; ++t) {
    const int a = earth.tri[3 * t], b = earth.tri[3 * t + 1], c = earth.tri[3 * t + 2];
    const double yc = (earth.y[a] + earth.y[b] + earth.y[c]) / 3.0;
    const double zc = (earth.z[a] + earth.z[b] + earth.z[c]) / 3.0;
    double z_surf = stations.front().second;
    if (yc >= stations.back().first) {
      z_surf = stations.back().second;
    } else if (yc > stations.front().first) {
      auto it = std::upper_bound(
          stations.begin(), stations.end(), yc,
          [](double val, const std::pair<double, double>& p) { return val < p.first; });
      const size_t idx = static_cast<size_t>(it - stations.begin());
      if (idx == 0) {
        z_surf = stations.front().second;
      } else if (idx >= stations.size()) {
        z_surf = stations.back().second;
      } else {
        const double dy = stations[idx].first - stations[idx - 1].first;
        const double f = (dy > 1e-12) ? ((yc - stations[idx - 1].first) / dy) : 0.0;
        z_surf = stations[idx - 1].second + f * (stations[idx].second - stations[idx - 1].second);
      }
    }
    const double depth = std::max(0.0, zc - z_surf);
    const double r = depth / z0;
    sy[t] = base_sy + (peak_sy - base_sy) * std::exp(-0.5 * r * r);
  }
  return sy;
}

void build_v4_level_hessian(const PSRegularization& ps, const Mesh& earth,
                            const std::vector<std::pair<double, double>>& stations,
                            const Vector& s_vert, double s_ref_lvl,
                            double h2_scale, double tau,
                            Vector& w_tri_out, Vector& sy_tri_out,
                            ModelHessian& H_out, double& hmax_out,
                            const Vector* s_mass_vert = nullptr,
                            double s_ref_mass = 0.0,
                            const Vector* m_vert = nullptr,
                            double bg_log10 = 2.0) {
  const size_t nt = earth.tri.size() / 3;
  w_tri_out.assign(nt, 1.0);
  Vector w_raw(nt, 1.0);
  Vector mw_tri(nt, 1.0);
  const double beta = parse_env_double("PSMT2D_AMR_BETA", 0.25, 0.0, 1.0);
  const double w_min = parse_env_double("PSMT2D_AMR_WMIN", 0.25, 0.02, 1.0);
  const double w_max = parse_env_double("PSMT2D_AMR_WMAX", 1.0, 1.0, 20.0);
  const double wz_cap = parse_env_double("PSMT2D_AMR_WZ_CAP", 1.0, 0.05, 20.0);
  const double w_res = parse_env_double("PSMT2D_AMR_W_RES", 0.06, 0.05, 1.0);
  const double core_floor = parse_env_double("PSMT2D_AMR_CORE_FLOOR", 0.0, 0.0, 0.5);
  const double mass_alpha = parse_env_double("PSMT2D_AMR_MASS_ALPHA", 4.0, 0.05, 20.0);
  const double mass_cut = parse_env_double("PSMT2D_AMR_MASS_CUT", 0.05, 0.002, 0.5);
  const Vector& sm_v = (s_mass_vert && s_mass_vert->size() == s_vert.size()) ? *s_mass_vert : s_vert;
  const double sm_ref = (s_mass_vert && s_ref_mass > 0.0) ? s_ref_mass : s_ref_lvl;
  const bool use_w_res = (w_res < 1.0 - 1.0e-12) && (m_vert && m_vert->size() == s_vert.size());
  for (size_t t = 0; t < nt; ++t) {
    const int a = earth.tri[3 * t], b = earth.tri[3 * t + 1], c = earth.tri[3 * t + 2];
    const double sv = (s_vert[static_cast<size_t>(a)] +
                       s_vert[static_cast<size_t>(b)] +
                       s_vert[static_cast<size_t>(c)]) / 3.0;
    const double ratio = std::max(1.0e-12, sv / std::max(1.0e-30, s_ref_lvl));
    w_raw[t] = (beta > 0.0) ? std::max(w_min, std::min(w_max, std::pow(ratio, beta))) : 1.0;
    w_tri_out[t] = std::min(wz_cap, w_raw[t]);
    if (use_w_res) {
      const double mv = ((*m_vert)[static_cast<size_t>(a)] +
                         (*m_vert)[static_cast<size_t>(b)] +
                         (*m_vert)[static_cast<size_t>(c)]) / 3.0;
      const double dm_pos = std::max(0.0, mv - bg_log10);
      if (dm_pos > 0.0) {
        const double alpha_r = (dm_pos * dm_pos) / (dm_pos * dm_pos + 0.0625);
        w_tri_out[t] *= (1.0 - (1.0 - w_res) * alpha_r);
      }
    }
    const double smv = (sm_v[static_cast<size_t>(a)] +
                        sm_v[static_cast<size_t>(b)] +
                        sm_v[static_cast<size_t>(c)]) / 3.0;
    const double r = smv / std::max(1.0e-30, mass_cut * sm_ref);
    mw_tri[t] = core_floor + (1.0 - core_floor) / (1.0 + r * r);
  }
  const double base_h2 = (tau > 0.0) ? 0.0 : h2_scale;
  const double sy_boost = parse_env_double("PSMT2D_AMR_SY", 3.5, 1.0, 32.0);
  const double sy_deep = parse_env_double("PSMT2D_AMR_SY_DEEP", 1.50, 1.0, 24.0);
  sy_tri_out = build_shallow_lateral_boost(earth, stations, sy_boost, 1.00, sy_deep);
  if (wz_cap < w_max - 1.0e-12) {
    if (sy_tri_out.empty()) sy_tri_out.assign(nt, 1.0);
    for (size_t t = 0; t < nt; ++t) {
      if (w_raw[t] > w_tri_out[t]) {
        sy_tri_out[t] *= (w_raw[t] / std::max(1.0e-12, w_tri_out[t]));
      }
    }
  }
  const double grad_tau = parse_env_double("PSMT2D_AMR_GRAD_TAU", 0.20, 0.0, 1000.0);
  if (grad_tau > 0.0) {
    ps.weighted_hessian(H_out, Vector(nt, 0.0), mass_alpha, 0.0, mw_tri);
  } else {
    ps.weighted_hessian(H_out, w_tri_out, mass_alpha, base_h2, mw_tri, sy_tri_out);
  }
  hmax_out = diag_p95_of(H_out);
}

void eval_v4_model(const PSRegularization& ps, const ModelHessian& H_base,
                   const Vector& w_tri, const Vector& sy_tri,
                   double h2_scale, double tau,
                   const Vector& m, const Vector& prior,
                   double& phi_m, Vector& grad_m, ModelHessian& H_cur, bool need_H) {
  const double grad_tau = parse_env_double("PSMT2D_AMR_GRAD_TAU", 0.20, 0.0, 1000.0);
  if (grad_tau > 0.0) {
    ps.evaluate_edge_preserving(H_base, w_tri, sy_tri, grad_tau, h2_scale, tau,
                                m, prior, phi_m, grad_m, H_cur, need_H);
  } else {
    ps.evaluate_bounded_h2(H_base, w_tri, h2_scale, tau, m, prior, phi_m, grad_m, H_cur, need_H);
  }
}

struct LevelCtx {
  ForwardMesh mesh;
  EarthMeshData e_data;
  std::unique_ptr<PSRegularization> ps;
  Vector w_tri;
  Vector sy_tri;
  ModelHessian H_base;
  // Exact discrete adjoint C1 Powell-Sabin transfer operators coupling level (k-1) <-> level k.
  Log10Pull pull_c2f;
  Log10Pull pull_f2c;
  bool has_transfer = false;
};

ForwardRequest make_level_forward_request(const Control& control, const std::string& lib_path,
                                          const ForwardMesh& mesh, const EarthMeshData& e_data,
                                          const Vector& m_cur, int lvl_idx,
                                          double delta_min_lvl, double max_freq_hz, double rho_bg) {
  ForwardRequest req;
  req.lib_path = lib_path;
  req.forward_discretization = "hp3";
  req.side_sigma = control.side_sigma;
  req.work_dir = control.output_dir + "/work_amr";
  const double h_surf = station_surface_edge_length(mesh);
  const double kappa_local = compute_local_surface_kappa(mesh, e_data, m_cur, h_surf, max_freq_hz, rho_bg);
  if (lvl_idx == 0 || h_surf > 0.65 * delta_min_lvl || kappa_local > 1.25) {
    req.element_orders = build_coarse_station_p4_orders(mesh);
  }
  return req;
}

int smooth_tau_corrected_level(
    const LevelCtx& ctx, HP3DataSession& sess,
    const std::vector<double>& freqs, const std::vector<size_t>& freq_index,
    double huber_delta, double h2_scale, double h2_tau,
    double lambda, double log_min, double log_max,
    bool use_sel_jvp, const Vector& m0, const Vector& tau,
    int max_steps, int cg_budget, double cg_tol, double stop_rel, bool need_grad_at_end,
    int& global_step,
    Vector& m_cur, Vector& full_cur, double& pd, double& pm, double& psi,
    Vector& gd, Vector& gm, ModelHessian& H_cur,
    Vector& res, Vector& iw, std::vector<Prediction>& pred,
    std::string& error) {
  const size_t ne = ctx.e_data.full_idx.size();
  int accepted = 0;
  for (int cs = 1; cs <= max_steps; ++cs) {
    ++global_step;
    Vector fe_c(freqs.size(), 0.0);
    for (size_t i = 0; i < res.size(); ++i) {
      const double w = (i < iw.size()) ? iw[i] : 1.0;
      fe_c[freq_index[i]] += w * res[i] * res[i];
    }
    const std::vector<int> fw = use_sel_jvp ? importance_frequency_weights(fe_c, global_step)
                                            : std::vector<int>{};
    Vector g_psi(ne);
    double gd_tau2 = 0.0;
    for (size_t i = 0; i < ne; ++i) {
      const double gdt = gd[i] + tau[i];
      gd_tau2 += gdt * gdt;
      g_psi[i] = gdt + lambda * gm[i];
    }
    if (!all_finite(g_psi)) break;
    const double hm_c = diag_p95_of(H_cur);
    const double gamma = MgoptDriver::capped_lm_gamma(lambda, hm_c, gd_tau2, pd, ne);
    FactoredModelPreconditioner prec_c(H_cur, lambda, Vector(ne, gamma));
    const Vector dm_c = solve_gncg(H_cur, prec_c, lambda, m_cur, g_psi, log_min, log_max,
                                   full_cur, ctx.e_data.full_idx, freq_index, fw, iw,
                                   sess, cg_budget, cg_tol, error);
    const double slope = dot(g_psi, dm_c);
    if (!(slope < 0.0) || !std::isfinite(slope)) break;
    double alpha = 1.0, max_dm = 0.0;
    for (size_t i = 0; i < ne; ++i) max_dm = std::max(max_dm, std::abs(dm_c[i]));
    if (max_dm > 1.0) alpha = 1.0 / max_dm;
    bool c_acc = false;
    Vector mc_tr(ne), fc_tr, rg_tr, rs_tr, iw_tr, gm_u;
    ModelHessian H_u;
    std::vector<Prediction> pr_tr;
    double pd_tr = 0.0, pm_tr = 0.0, psi_tr = 0.0;
    for (int bt = 0; bt < 5 && alpha > 1e-4; ++bt) {
      double lin_tau = 0.0, act_s = 0.0;
      for (size_t i = 0; i < ne; ++i) {
        mc_tr[i] = std::max(log_min, std::min(log_max, m_cur[i] + alpha * dm_c[i]));
        lin_tau += tau[i] * (mc_tr[i] - m0[i]);
        act_s += g_psi[i] * (mc_tr[i] - m_cur[i]);
      }
      fc_tr = build_full_log10(ctx.mesh, ctx.e_data.full_idx, mc_tr);
      if (eval_data(sess, fc_tr, false, huber_delta, Vector(), pd_tr, rg_tr, rs_tr, iw_tr, pr_tr, error) != 0) {
        alpha *= 0.5;
        continue;
      }
      eval_v4_model(*ctx.ps, ctx.H_base, ctx.w_tri, ctx.sy_tri, h2_scale, h2_tau,
                    mc_tr, ctx.e_data.prior, pm_tr, gm_u, H_u, false);
      psi_tr = pd_tr + lambda * pm_tr + lin_tau;
      if (std::isfinite(pd_tr) && std::isfinite(pm_tr) && std::isfinite(psi_tr) &&
          act_s < 0.0 && psi_tr <= psi + 1e-4 * act_s) {
        c_acc = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!c_acc) break;
    const double rel_c = (psi - psi_tr) / std::max(1.0, std::abs(psi));
    m_cur = std::move(mc_tr);
    full_cur = std::move(fc_tr);
    pd = pd_tr;
    pm = pm_tr;
    psi = psi_tr;
    res = std::move(rs_tr);
    iw = std::move(iw_tr);
    pred = std::move(pr_tr);
    ++accepted;
    const bool more_steps = (cs < max_steps) && (rel_c >= stop_rel);
    if (more_steps || need_grad_at_end) {
      Vector raw_gc;
      if (eval_data(sess, full_cur, true, huber_delta, Vector(), pd, raw_gc, res, iw, pred, error) != 0) break;
      for (size_t i = 0; i < ne; ++i) gd[i] = raw_gc[static_cast<size_t>(ctx.e_data.full_idx[i])];
      eval_v4_model(*ctx.ps, ctx.H_base, ctx.w_tri, ctx.sy_tri, h2_scale, h2_tau,
                    m_cur, ctx.e_data.prior, pm, gm, H_cur, true);
    }
    if (!more_steps) break;
  }
  return accepted;
}

// Recursive Nash first-order tau_H coarse-level V(1,0)-cycle solver traversing down to min_lvl (L0).
// Each coarse level opens HP3DataSession exactly once (strict single-session lifecycle).
bool solve_amr_coarse_level_recursive(
    const std::vector<LevelCtx>& level_stack, int lvl_idx, int min_lvl,
    const Control& control, const std::string& lib_path,
    const std::vector<Datum>& data, const std::vector<double>& freqs,
    const std::vector<size_t>& freq_index,
    double delta_min_lvl, double max_freq_hz, double rho_bg,
    double huber_delta, double h2_scale, double h2_tau,
    double lambda, double log_min, double log_max,
    bool use_sel_jvp, int& global_step,
    const Vector& m0, const Vector& r_H, Vector& m_out,
    size_t& coarse_fwd, size_t& coarse_adj, size_t& coarse_jvp,
    std::string& error) {
  const LevelCtx& ctx = level_stack[static_cast<size_t>(lvl_idx)];
  const size_t ne = ctx.e_data.full_idx.size();
  const bool can_recurse = (lvl_idx > min_lvl) && ctx.has_transfer;
  const ForwardRequest req_lvl =
      make_level_forward_request(control, lib_path, ctx.mesh, ctx.e_data, m0, lvl_idx,
                                 delta_min_lvl, max_freq_hz, rho_bg);

  Vector m_cur = m0;
  Vector tau(ne, 0.0), g_psi(ne, 0.0);
  double psi = 0.0;
  bool init_ok = false;
  int pre_accepted = 0;
  {
    HP3DataSession sess(ctx.mesh, data, freqs, req_lvl);
    Vector full_cur = build_full_log10(ctx.mesh, ctx.e_data.full_idx, m_cur);
    double pd = 0.0, pm = 0.0;
    Vector raw_g, res, iw, gm;
    std::vector<Prediction> pred;
    ModelHessian H_cur;
    if (eval_data(sess, full_cur, true, huber_delta, Vector(), pd, raw_g, res, iw, pred, error) == 0) {
      init_ok = true;
      Vector gd(ne);
      for (size_t i = 0; i < ne; ++i) gd[i] = raw_g[static_cast<size_t>(ctx.e_data.full_idx[i])];
      eval_v4_model(*ctx.ps, ctx.H_base, ctx.w_tri, ctx.sy_tri, h2_scale, h2_tau,
                    m_cur, ctx.e_data.prior, pm, gm, H_cur, true);
      for (size_t i = 0; i < ne; ++i) tau[i] = r_H[i] - (gd[i] + lambda * gm[i]);
      psi = pd + lambda * pm;
      const int pre_steps = can_recurse ? 1 : 3;
      const int cg_budget = can_recurse ? 6 : 8;
      const double cg_tol = can_recurse ? 0.10 : 0.08;
      pre_accepted = smooth_tau_corrected_level(
          ctx, sess, freqs, freq_index, huber_delta, h2_scale, h2_tau,
          lambda, log_min, log_max, use_sel_jvp, m0, tau,
          pre_steps, cg_budget, cg_tol, 0.04, can_recurse, global_step,
          m_cur, full_cur, pd, pm, psi, gd, gm, H_cur, res, iw, pred, error);
      if (can_recurse) {
        for (size_t i = 0; i < ne; ++i) g_psi[i] = gd[i] + lambda * gm[i] + tau[i];
      }
    }
    coarse_fwd += sess.full_forward_calls();
    coarse_adj += sess.adjoint_calls();
    coarse_jvp += sess.jvp_calls();
  }
  if (!init_ok) return false;
  if (!can_recurse) {
    m_out = std::move(m_cur);
    return true;
  }

  // Recurse to coarser level (lvl_idx - 1) after destroying current level's HP3DataSession.
  const LevelCtx& sub_ctx = level_stack[static_cast<size_t>(lvl_idx - 1)];
  const size_t ne_sub = sub_ctx.e_data.full_idx.size();
  Vector m_sub0 = prolong_linear_ps(ctx.pull_f2c, sub_ctx.e_data.remap, ne_sub, m_cur);
  for (double& v : m_sub0) v = std::max(log_min, std::min(log_max, v));
  const Vector g_psi_proj = project_box_gradient(m_cur, g_psi, log_min, log_max);
  const Vector r_sub = restrict_linear_ps_transpose(ctx.pull_c2f, ctx.e_data.full_idx, ctx.mesh.y.size(), g_psi_proj);

  Vector m_sub_out;
  const bool sub_ok = solve_amr_coarse_level_recursive(
      level_stack, lvl_idx - 1, min_lvl, control, lib_path, data, freqs, freq_index,
      delta_min_lvl, max_freq_hz, rho_bg, huber_delta, h2_scale, h2_tau, lambda, log_min, log_max,
      use_sel_jvp, global_step, m_sub0, r_sub, m_sub_out,
      coarse_fwd, coarse_adj, coarse_jvp, error);

  // V(1,0) upward prolongation: compose prolonged coarse-grid correction with post-clamping
  // descent verification against both g_psi_proj and the parent projected gradient r_H_proj,
  // damping up to 4 halvings so bound projection cannot turn a coarse step into ascent.
  if (sub_ok && m_sub_out.size() == ne_sub) {
    Vector dc_sub(ne_sub);
    for (size_t i = 0; i < ne_sub; ++i) dc_sub[i] = m_sub_out[i] - m_sub0[i];
    const Vector e_lvl = prolong_linear_ps(ctx.pull_c2f, ctx.e_data.remap, ne, dc_sub);
    const double slope = dot(g_psi_proj, e_lvl);
    if (slope < 0.0 && std::isfinite(slope)) {
      const bool require_net_descent = (pre_accepted == 0);
      const Vector r_H_proj = require_net_descent ? project_box_gradient(m0, r_H, log_min, log_max) : Vector();
      double alpha = 1.0, max_e = 0.0;
      for (size_t i = 0; i < ne; ++i) max_e = std::max(max_e, std::abs(e_lvl[i]));
      if (max_e > 0.5) alpha = 0.5 / max_e;
      for (int bt = 0; bt < 4; ++bt) {
        Vector m_cand(ne), d_act(ne), d_net;
        if (require_net_descent) d_net.resize(ne);
        for (size_t i = 0; i < ne; ++i) {
          m_cand[i] = std::max(log_min, std::min(log_max, m_cur[i] + alpha * e_lvl[i]));
          d_act[i] = m_cand[i] - m_cur[i];
          if (require_net_descent) d_net[i] = m_cand[i] - m0[i];
        }
        const double s_act = dot(g_psi_proj, d_act);
        const double s_net = require_net_descent ? dot(r_H_proj, d_net) : -1.0;
        if (std::isfinite(s_act) && s_act < 0.0 && (!require_net_descent || (std::isfinite(s_net) && s_net < 0.0))) {
          m_cur = std::move(m_cand);
          break;
        }
        alpha *= 0.5;
      }
    }
  }
  m_out = std::move(m_cur);
  return true;
}

// Executes one full-hierarchy Nash first-order tau_H MG/Opt V-cycle coupling the current fine level
// with the entire coarse level stack down to min_lvl (default L0) via exact adjoint transfer (P, P^T).
bool run_amr_mgopt_vcycle(
    const std::vector<LevelCtx>& level_stack, int min_lvl,
    const Control& control, const std::string& lib_path, double delta_min_lvl,
    double max_freq_hz, double rho_bg,
    const ForwardMesh& fine_mesh, const EarthMeshData& fine_e,
    const PSRegularization& ps_f, const ModelHessian& H_base_f,
    const Vector& w_tri_f, const Vector& sy_tri_f,
    const Log10Pull& pull_c2f, const Log10Pull& pull_f2c,
    std::unique_ptr<HP3DataSession>& fine_sess, const ForwardRequest& req_f,
    const std::vector<Datum>& data, const std::vector<double>& freqs,
    const std::vector<size_t>& freq_index,
    double huber_delta, double h2_scale, double h2_tau,
    double lambda, double log_min, double log_max,
    bool use_sel_jvp, int& global_step,
    Vector& m_f, Vector& full_f, double& pd_f, double& pm_f,
    Vector& g_tot_f, Vector& res_f, Vector& iw_f, std::vector<Prediction>& pred_f,
    double& rms_f, double& rel_out, double& max_dlog_out,
    size_t& fine_fwd, size_t& fine_adj, size_t& fine_jvp,
    size_t& coarse_fwd, size_t& coarse_adj, size_t& coarse_jvp,
    std::string& error) {
  rel_out = 0.0;
  max_dlog_out = 0.0;
  if (level_stack.empty()) return false;
  const int top_coarse = static_cast<int>(level_stack.size()) - 1;
  const LevelCtx& prev_ctx = level_stack[static_cast<size_t>(top_coarse)];
  const size_t ne_c = prev_ctx.e_data.full_idx.size();
  const size_t ne_f = fine_e.full_idx.size();
  min_lvl = std::max(0, std::min(top_coarse, min_lvl));

  // Release the active fine session cleanly before opening any coarse session (single global HP3 state).
  if (fine_sess) {
    fine_fwd += fine_sess->full_forward_calls();
    fine_adj += fine_sess->adjoint_calls();
    fine_jvp += fine_sess->jvp_calls();
    fine_sess.reset();
  }

  // 1. Restrict fine state m_f -> m_c0 and exact adjoint fine projected gradient r_H = P^T g_h^proj.
  Vector m_c0 = prolong_linear_ps(pull_f2c, prev_ctx.e_data.remap, ne_c, m_f);
  for (double& v : m_c0) v = std::max(log_min, std::min(log_max, v));
  const Vector g_f_proj = project_box_gradient(m_f, g_tot_f, log_min, log_max);
  const Vector r_H = restrict_linear_ps_transpose(pull_c2f, fine_e.full_idx, fine_mesh.y.size(), g_f_proj);

  // 2-3. Solve recursive tau_H-corrected coarse hierarchy down to min_lvl.
  Vector m_c;
  const bool coarse_ok = solve_amr_coarse_level_recursive(
      level_stack, top_coarse, min_lvl, control, lib_path, data, freqs, freq_index,
      delta_min_lvl, max_freq_hz, rho_bg, huber_delta, h2_scale, h2_tau, lambda, log_min, log_max,
      use_sel_jvp, global_step, m_c0, r_H, m_c,
      coarse_fwd, coarse_adj, coarse_jvp, error);

  // Reopen fine_sess cleanly now that all coarse sessions are destroyed.
  fine_sess = std::make_unique<HP3DataSession>(fine_mesh, data, freqs, req_f);
  if (!coarse_ok || m_c.size() != ne_c) return false;

  // 4. Prolong coarse correction e_h = P * (m_c - m_c0) and line-search on fine objective.
  Vector dc(ne_c);
  for (size_t i = 0; i < ne_c; ++i) dc[i] = m_c[i] - m_c0[i];
  const Vector e_f = prolong_linear_ps(pull_c2f, fine_e.remap, ne_f, dc);
  const double slope_f = dot(g_f_proj, e_f);
  if (!(slope_f < 0.0) || !std::isfinite(slope_f)) return false;

  const double phi_old = pd_f + lambda * pm_f;
  double alpha = 1.0, max_e = 0.0;
  for (size_t i = 0; i < ne_f; ++i) max_e = std::max(max_e, std::abs(e_f[i]));
  if (max_e > 1.0) alpha = 1.0 / max_e;

  for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
    Vector mf_tr(ne_f);
    double act_s = 0.0;
    for (size_t i = 0; i < ne_f; ++i) {
      mf_tr[i] = std::max(log_min, std::min(log_max, m_f[i] + alpha * e_f[i]));
      act_s += g_tot_f[i] * (mf_tr[i] - m_f[i]);
    }
    Vector ff_tr = build_full_log10(fine_mesh, fine_e.full_idx, mf_tr);
    double pd_tr = 0.0, pm_tr = 0.0;
    Vector rg_tr, rs_tr, iw_tr, gm_u;
    ModelHessian H_u;
    std::vector<Prediction> pr_tr;
    if (eval_data(*fine_sess, ff_tr, false, huber_delta, Vector(), pd_tr, rg_tr, rs_tr, iw_tr, pr_tr, error) != 0) {
      alpha *= 0.5;
      continue;
    }
    eval_v4_model(ps_f, H_base_f, w_tri_f, sy_tri_f, h2_scale, h2_tau, mf_tr, fine_e.prior, pm_tr, gm_u, H_u, false);
    if (std::isfinite(pd_tr) && std::isfinite(pm_tr) &&
        act_s < 0.0 && pd_tr + lambda * pm_tr <= phi_old + 1e-4 * act_s) {
      rel_out = (phi_old - (pd_tr + lambda * pm_tr)) / std::max(1.0, phi_old);
      for (size_t i = 0; i < ne_f; ++i) {
        max_dlog_out = std::max(max_dlog_out, std::abs(mf_tr[i] - m_f[i]));
      }
      m_f = std::move(mf_tr);
      full_f = std::move(ff_tr);
      pd_f = pd_tr;
      pm_f = pm_tr;
      res_f = std::move(rs_tr);
      iw_f = std::move(iw_tr);
      pred_f = std::move(pr_tr);
      rms_f = std::sqrt(pd_f / static_cast<double>(data.size()));
      return true;
    }
    alpha *= 0.5;
  }
  return false;
}

// Level 0 1-DOF uniform background resistivity alignment before multi-scale inversion.
void align_l0_background(HP3DataSession& sess, const ForwardMesh& cur_mesh,
                         const Control& control, const std::vector<Datum>& data,
                         double huber_delta, double rms_target, double log_min, double log_max,
                         EarthMeshData& cur_e, Vector& m_cur, double& bg_log10, double& rho_bg) {
  const size_t ne = cur_e.full_idx.size();
  double pd = 0.0;
  Vector raw_g, res, iw;
  std::vector<Prediction> pred;
  std::string error;
  Vector full_m = build_full_log10(cur_mesh, cur_e.full_idx, m_cur);
  if (eval_data(sess, full_m, true, huber_delta, Vector(), pd, raw_g, res, iw, pred, error) != 0) {
    throw std::runtime_error("AMR L0 init failed: " + error);
  }
  double rms_c = std::sqrt(pd / static_cast<double>(data.size()));
  const double eff_target = huber_effective_rms_target(rms_target, huber_delta);
  double total_shift = 0.0;
  for (int bg_it = 1; bg_it <= 3 && rms_c > eff_target; ++bg_it) {
    double g1 = 0.0;
    for (size_t i = 0; i < ne; ++i) g1 += raw_g[static_cast<size_t>(cur_e.full_idx[i])];
    Vector ones_full(full_m.size(), 0.0), j1;
    for (size_t i = 0; i < ne; ++i) ones_full[static_cast<size_t>(cur_e.full_idx[i])] = 1.0;
    if (sess.jvp(full_m, ones_full, j1, error) != 0) break;
    double h1 = 0.0;
    for (size_t i = 0; i < j1.size(); ++i) {
      const double w = (i < iw.size()) ? iw[i] : 1.0;
      h1 += 2.0 * w * j1[i] * j1[i];
    }
    if (!(h1 > 1e-12) || !std::isfinite(h1)) break;
    const double dc = std::max(-1.5, std::min(1.5, -g1 / h1));
    if (std::abs(dc) < 0.03) break;
    double alpha = 1.0;
    bool acc = false;
    for (int bt = 0; bt < 5 && alpha > 1e-3; ++bt) {
      Vector mt(ne);
      for (size_t i = 0; i < ne; ++i) mt[i] = std::max(log_min, std::min(log_max, m_cur[i] + alpha * dc));
      Vector fm = build_full_log10(cur_mesh, cur_e.full_idx, mt);
      double pd_t = 0.0;
      Vector rg_t, rs_t, iw_t;
      std::vector<Prediction> pr_t;
      if (eval_data(sess, fm, false, huber_delta, Vector(), pd_t, rg_t, rs_t, iw_t, pr_t, error) != 0) {
        alpha *= 0.5;
        continue;
      }
      if (std::isfinite(pd_t) && pd_t < pd * (1.0 - 1e-4)) {
        acc = true;
        total_shift += alpha * dc;
        m_cur = std::move(mt);
        full_m = std::move(fm);
        pd = pd_t;
        rms_c = std::sqrt(pd / static_cast<double>(data.size()));
        break;
      }
      alpha *= 0.5;
    }
    if (!acc) break;
    if (eval_data(sess, full_m, true, huber_delta, Vector(), pd, raw_g, res, iw, pred, error) != 0) break;
  }
  const double prior_shift_thresh = parse_env_double("PSMT2D_AMR_PRIOR_SHIFT_THRESH", 0.50, 0.0, 5.0);
  const bool prior_shifted = control.reference.empty() && std::abs(total_shift) > 0.0 &&
                             std::abs(total_shift) >= prior_shift_thresh;
  if (prior_shifted) {
    for (double& v : cur_e.prior) v = std::max(log_min, std::min(log_max, v + total_shift));
  }
  bg_log10 = 0.0;
  for (double v : m_cur) bg_log10 += v;
  bg_log10 /= std::max<double>(1.0, static_cast<double>(ne));
  rho_bg = std::pow(10.0, bg_log10);
  if (std::abs(total_shift) > 0.0) {
    std::fprintf(stderr, "amr_l0_bg_shift dlog10 %+.4f rho_bg %.2f prior_shifted %d\n",
                 total_shift, rho_bg, prior_shifted ? 1 : 0);
    std::fflush(stderr);
  }
}

// Phase 3 active Morozov discrepancy-boundary continuation on the final active mesh,
// calibrated to the Huber-consistent effective RMS target.
void run_morozov_polish(HP3DataSession& sess, const ForwardMesh& cur_mesh,
                        const EarthMeshData& cur_e, const PSRegularization& ps_lvl,
                        const ModelHessian& H_base, const Vector& w_tri, const Vector& sy_tri,
                        const std::vector<Datum>& data, const std::vector<double>& freqs,
                        const std::vector<size_t>& freq_index, double huber_delta,
                        double eff_rms_target, double h2_scale, double h2_tau,
                        double log_min, double log_max, bool use_sel_jvp,
                        const std::chrono::steady_clock::time_point& t_start,
                        int& global_step, double& lambda, Vector& m_cur, Vector& full_m,
                        double& phi_d_f, double& phi_m_f, double& rms_f,
                        bool raw_g_fresh, Vector& raw_g, Vector& res, Vector& accepted_irls,
                        std::vector<Prediction>& accepted_pred, Vector& gm, ModelHessian& H_cur,
                        std::vector<MgoptLogRow>& log_rows,
                        bool model_res_polish = false,
                        bool final_level_kkt = false) {
  const size_t ne = cur_e.full_idx.size();
  const bool morozov_v2 = (parse_env_int("PSMT2D_AMR_MOROZOV_V2", 1, 0, 1) != 0);
  const bool final_kkt_opt = (parse_env_int("PSMT2D_AMR_FINAL_KKT", 1, 0, 1) != 0);
  const bool kkt_only_mode = morozov_v2 && (rms_f >= 0.992 * eff_rms_target);
  if (kkt_only_mode && !(final_level_kkt && final_kkt_opt)) return;
  const double eff_target_phi_d = static_cast<double>(data.size()) * eff_rms_target * eff_rms_target;
  const double polish_phi_d_cap = morozov_v2
      ? std::max(eff_target_phi_d, 1.005 * phi_d_f)
      : (model_res_polish ? std::max(eff_target_phi_d, 1.01 * phi_d_f) : eff_target_phi_d);
  std::string error;
  auto elapsed = [&]() -> double {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
  };
  if (!raw_g_fresh || raw_g.size() < cur_mesh.y.size() || res.size() != data.size()) {
    if (eval_data(sess, full_m, true, huber_delta, Vector(), phi_d_f, raw_g, res, accepted_irls, accepted_pred, error) != 0) {
      return;
    }
  }
  Vector gd(ne);
  for (size_t i = 0; i < ne; ++i) gd[i] = raw_g[static_cast<size_t>(cur_e.full_idx[i])];
  const double lam_saved = lambda;
  const double lam_pol_cap = (morozov_v2 ? (final_kkt_opt ? 64.0 : 16.0) : 2.5) * lam_saved;
  const double step_lam_mult = kkt_only_mode ? 1.5 : (morozov_v2 ? 2.0 : 1.5);
  double lam_boost = 1.0;
  bool tried_gentle_retry = false;
  bool force_gentle_lam = false;
  const int max_psteps = kkt_only_mode ? 2 : (morozov_v2 ? 8 : (model_res_polish ? 3 : 5));
  for (int pstep = 1; pstep <= max_psteps; ++pstep) {
    eval_v4_model(ps_lvl, H_base, w_tri, sy_tri, h2_scale, h2_tau, m_cur, cur_e.prior, phi_m_f, gm, H_cur, true);
    const double hm_cur = diag_p95_of(H_cur);
    FactoredModelPreconditioner prec_hm(H_cur, 1.0, Vector(ne, 1e-8 * hm_cur));
    Vector hinv_gd;
    prec_hm.solve(gd, hinv_gd);
    double lam_pol = kkt_polish_lambda(gm, gd, hinv_gd, lambda);
    if (force_gentle_lam) {
      lam_pol = std::min(lam_pol, 1.25 * lambda);
      force_gentle_lam = false;
    } else if (!kkt_only_mode && rms_f < (morozov_v2 ? 0.97 : 0.96) * eff_rms_target) {
      const double gap_ratio = std::max(1.0, eff_target_phi_d / std::max(1e-12, phi_d_f));
      lam_boost = std::min(step_lam_mult, std::max(lam_boost, 1.25) * std::min(step_lam_mult, 1.15 * gap_ratio));
      lam_pol = std::max(lam_pol, lambda * lam_boost);
    } else if (morozov_v2) {
      lam_boost = 1.0;
    }
    lam_pol = std::min(lam_pol, std::min(step_lam_mult * lambda, lam_pol_cap));
    Vector gf_pol(ne);
    for (size_t i = 0; i < ne; ++i) gf_pol[i] = gd[i] + lam_pol * gm[i];
    ++global_step;
    Vector fe(freqs.size(), 0.0);
    for (size_t i = 0; i < res.size(); ++i) {
      const double w = (i < accepted_irls.size()) ? accepted_irls[i] : 1.0;
      fe[freq_index[i]] += w * res[i] * res[i];
    }
    const std::vector<int> fw = use_sel_jvp ? importance_frequency_weights(fe, global_step)
                                            : std::vector<int>{};
    const double gd2 = dot(gd, gd);
    const double gamma = MgoptDriver::capped_lm_gamma(lam_pol, hm_cur, gd2, phi_d_f, ne);
    FactoredModelPreconditioner prec_pol(H_cur, lam_pol, Vector(ne, gamma));
    const Vector pdir = solve_gncg(H_cur, prec_pol, lam_pol, m_cur, gf_pol, log_min, log_max,
                                   full_m, cur_e.full_idx, freq_index, fw, accepted_irls,
                                   sess, 10, 0.05, error);
    bool pol_acc = false;
    double rel_pm = 0.0, max_dlog = 0.0;
    if (dot(gf_pol, pdir) < 0.0) {
      double alpha = 1.0, max_s = 0.0;
      for (size_t i = 0; i < ne; ++i) max_s = std::max(max_s, std::abs(pdir[i]));
      if (max_s > 1.0) alpha = 1.0 / max_s;
      for (int bt = 0; bt < 8 && alpha > 1e-4; ++bt) {
        Vector mt(ne);
        for (size_t i = 0; i < ne; ++i) mt[i] = std::max(log_min, std::min(log_max, m_cur[i] + alpha * pdir[i]));
        Vector fm = build_full_log10(cur_mesh, cur_e.full_idx, mt);
        double pd_t = 0.0, pm_t = 0.0;
        Vector rg_t, rs_t, iw_t, gm_u;
        ModelHessian H_u;
        std::vector<Prediction> pr_t;
        if (eval_data(sess, fm, false, huber_delta, Vector(), pd_t, rg_t, rs_t, iw_t, pr_t, error) != 0) {
          alpha *= 0.5;
          continue;
        }
        eval_v4_model(ps_lvl, H_base, w_tri, sy_tri, h2_scale, h2_tau, mt, cur_e.prior, pm_t, gm_u, H_u, false);
        if (std::isfinite(pd_t) && std::isfinite(pm_t) && pd_t <= polish_phi_d_cap && pm_t < phi_m_f) {
          pol_acc = true;
          rel_pm = (phi_m_f - pm_t) / std::max(1e-12, phi_m_f);
          for (size_t i = 0; i < ne; ++i) max_dlog = std::max(max_dlog, std::abs(mt[i] - m_cur[i]));
          m_cur = std::move(mt);
          full_m = std::move(fm);
          phi_d_f = pd_t;
          phi_m_f = pm_t;
          res = std::move(rs_t);
          accepted_irls = std::move(iw_t);
          accepted_pred = std::move(pr_t);
          lambda = lam_pol;
          rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
          log_rows.push_back(MgoptLogRow{static_cast<int>(log_rows.size()), rms_f, lambda, phi_d_f, phi_m_f, max_dlog});
          break;
        }
        alpha *= 0.5;
      }
    }
    std::fprintf(stderr, "amr_morozov %d acc %d rms %.5f phi_m %.5g lam %.4g rel_pm %.2e t %.1fs\n",
                 pstep, pol_acc ? 1 : 0, rms_f, phi_m_f, lambda, rel_pm, elapsed());
    std::fflush(stderr);
    if (!pol_acc) {
      if (kkt_only_mode) break;
      if (morozov_v2 && !tried_gentle_retry && lam_pol > 1.30 * lambda) {
        tried_gentle_retry = true;
        force_gentle_lam = true;
        double pd_r = 0.0;
        Vector rg_r, rs_r, iw_r;
        std::vector<Prediction> pr_r;
        if (eval_data(sess, full_m, false, huber_delta, Vector(), pd_r, rg_r, rs_r, iw_r, pr_r, error) != 0) break;
        continue;
      }
      if (morozov_v2 && rms_f >= 0.985 * eff_rms_target) break;
      if (lam_boost > 1.25) {
        lam_boost *= 0.5;
        double pd_r = 0.0;
        Vector rg_r, rs_r, iw_r;
        std::vector<Prediction> pr_r;
        if (eval_data(sess, full_m, false, huber_delta, Vector(), pd_r, rg_r, rs_r, iw_r, pr_r, error) != 0) break;
        continue;
      }
      break;
    }
    const double rel_pm_tol = morozov_v2 ? 0.008 : 0.015;
    const bool can_stop_small_pm = !morozov_v2 || (rms_f >= 0.97 * eff_rms_target) || (lam_pol >= 0.99 * lam_pol_cap);
    const bool hit_rms_stop = morozov_v2 && !kkt_only_mode && (rms_f >= 0.992 * eff_rms_target);
    if (hit_rms_stop || (rel_pm < rel_pm_tol && can_stop_small_pm) || (!morozov_v2 && !model_res_polish && rms_f >= 0.98 * eff_rms_target) || pstep == max_psteps) break;
    if (eval_data(sess, full_m, true, huber_delta, Vector(), phi_d_f, raw_g, res, accepted_irls, accepted_pred, error) != 0) break;
    for (size_t i = 0; i < ne; ++i) gd[i] = raw_g[static_cast<size_t>(cur_e.full_idx[i])];
  }
  if (model_res_polish) {
    // Restore pre-polish lambda so any subsequent ModelRes level's unconstrained
    // GNCG stage does not inherit an inflated KKT boundary multiplier.
    lambda = lam_saved;
  }
}

// Computes residual-driven DWR vertex density and per-station active frequency ceiling
// for goal-oriented AMR marking before releasing the current level's HP3DataSession.
void compute_dwr_and_station_fmax(HP3DataSession* sess, const ForwardMesh& cur_mesh,
                                  const EarthMeshData& cur_e, const Vector& full_m,
                                  const Vector& s_cur, double s_ref_lvl,
                                  const std::vector<Datum>& data, const std::vector<double>& freqs,
                                  const std::vector<size_t>& freq_index, double huber_delta,
                                  double rms_target, bool raw_g_fresh, Vector& raw_g, Vector& res,
                                  Vector& rho_dwr_vert, std::vector<double>& station_active_fmax) {
  const size_t ne = cur_e.full_idx.size();
  if ((!raw_g_fresh || raw_g.size() < cur_mesh.y.size()) && sess) {
    double phi_d_dwr = 0.0;
    Vector res_dwr, iw_dwr;
    std::vector<Prediction> pred_dwr;
    std::string dwr_err;
    if (eval_data(*sess, full_m, true, huber_delta, Vector(),
                  phi_d_dwr, raw_g, res_dwr, iw_dwr, pred_dwr, dwr_err) == 0 &&
        res_dwr.size() == data.size()) {
      res = std::move(res_dwr);
    }
  }
  if (raw_g.size() >= cur_mesh.y.size()) {
    const Vector area = earth_dual_areas(cur_e.earth);
    rho_dwr_vert.assign(ne, 0.0);
    const double s_floor_dwr = std::max(1.0e-30, 0.08 * s_ref_lvl);
    for (size_t i = 0; i < ne; ++i) {
      const double gd_dens = std::abs(raw_g[static_cast<size_t>(cur_e.full_idx[i])]) /
                             std::max(1e-12, area[i]);
      rho_dwr_vert[i] = gd_dens / (s_cur[i] + s_floor_dwr);
    }
  }
  const Vector& res_use = res;
  const size_t n_sta = cur_mesh.station.size();
  if (n_sta > 0 && res_use.size() == data.size()) {
    const size_t nf = freqs.size();
    std::vector<std::pair<double, size_t>> sta_sorted(n_sta);
    for (size_t si = 0; si < n_sta; ++si) {
      sta_sorted[si] = std::make_pair(cur_mesh.y[static_cast<size_t>(cur_mesh.station[si])], si);
    }
    std::sort(sta_sorted.begin(), sta_sorted.end());
    std::vector<double> sum_w_r2(n_sta * nf, 0.0);
    std::vector<size_t> cnt_sf(n_sta * nf, 0);
    const double mad_floor = std::max(rms_target, residual_mad_sigma(res_use));
    const double r_cap = (huber_delta > 0.0) ? huber_delta : (3.5 * mad_floor);
    for (size_t i = 0; i < data.size(); ++i) {
      const double xm = data[i].x_m;
      auto it_s = std::lower_bound(
          sta_sorted.begin(), sta_sorted.end(), xm,
          [](const std::pair<double, size_t>& p, double val) { return p.first < val; });
      size_t best_si = sta_sorted.front().second;
      double best_dy = 1.0e300;
      if (it_s != sta_sorted.end()) {
        best_dy = std::abs(it_s->first - xm);
        best_si = it_s->second;
      }
      if (it_s != sta_sorted.begin()) {
        const auto prev_s = std::prev(it_s);
        const double dy_l = std::abs(xm - prev_s->first);
        if (dy_l < best_dy || (dy_l == best_dy && prev_s->second < best_si)) {
          best_dy = dy_l;
          best_si = prev_s->second;
        }
      }
      const size_t slot = best_si * nf + freq_index[i];
      const double r = std::isfinite(res_use[i]) ? res_use[i] : 0.0;
      sum_w_r2[slot] += huber_loss_scalar(r, r_cap);
      ++cnt_sf[slot];
    }
    station_active_fmax.assign(n_sta, 0.0);
    const double active_thresh2 = (0.90 * mad_floor) * (0.90 * mad_floor);
    for (size_t si = 0; si < n_sta; ++si) {
      for (size_t k = nf; k-- > 0;) {
        const size_t slot = si * nf + k;
        if (cnt_sf[slot] > 0 && (sum_w_r2[slot] / static_cast<double>(cnt_sf[slot])) > active_thresh2) {
          station_active_fmax[si] = freqs[k];
          break;
        }
      }
    }
  }
}

int load_amr_reference_prior(const Control& control, const ForwardMesh& cur_mesh,
                             bool used_auto_l0, double log_min, double log_max,
                             EarthMeshData& cur_e, Vector& m_cur, InvertStatus& status) {
  if (control.reference.empty()) return 0;
  std::string error;
  ForwardMesh ref_mesh;
  if (!read_mesh(control.reference, ref_mesh, error)) {
    status.code = 2;
    status.message = error.empty() ? "Failed to load reference mesh" : error;
    return 2;
  }
  bool exact_coords_match =
      (ref_mesh.y.size() == cur_mesh.y.size() && ref_mesh.z.size() == cur_mesh.z.size() &&
       ref_mesh.rho.size() == cur_mesh.rho.size());
  if (exact_coords_match) {
    for (size_t i = 0; i < cur_e.full_idx.size(); ++i) {
      const size_t k = static_cast<size_t>(cur_e.full_idx[i]);
      if (std::abs(ref_mesh.y[k] - cur_mesh.y[k]) > 1e-6 ||
          std::abs(ref_mesh.z[k] - cur_mesh.z[k]) > 1e-6) {
        exact_coords_match = false;
        break;
      }
    }
  }
  if (exact_coords_match) {
    for (size_t i = 0; i < cur_e.full_idx.size(); ++i) {
      const double rv = ref_mesh.rho[static_cast<size_t>(cur_e.full_idx[i])];
      if (!(rv > 0.0) || !std::isfinite(rv)) {
        status.code = 2;
        status.message = "Reference mesh contains non-positive or non-finite resistivity";
        return 2;
      }
      cur_e.prior[i] = std::max(log_min, std::min(log_max, std::log10(rv)));
    }
  } else {
    EarthMeshData ref_e = extract_earth(ref_mesh);
    for (size_t i = 0; i < ref_e.full_idx.size(); ++i) {
      const double rv = ref_mesh.rho[static_cast<size_t>(ref_e.full_idx[i])];
      if (!(rv > 0.0) || !std::isfinite(rv)) {
        status.code = 2;
        status.message = "Reference mesh contains non-positive or non-finite resistivity";
        return 2;
      }
      ref_e.prior[i] = std::max(log_min, std::min(log_max, std::log10(rv)));
    }
    Log10Pull pull_ref;
    if (!prepare_log10_pull(ref_mesh, cur_mesh, pull_ref, error)) {
      status.code = 2;
      status.message = error.empty() ? "Failed to transfer reference mesh to initial AMR mesh" : error;
      return 2;
    }
    cur_e.prior = prolong_linear_ps(pull_ref, cur_e.remap, cur_e.full_idx.size(), ref_e.prior);
    for (double& v : cur_e.prior) v = std::max(log_min, std::min(log_max, v));
  }
  if (used_auto_l0) {
    m_cur = cur_e.prior;
  }
  return 0;
}

struct FreqStage {
  Vector mask;
  size_t n_obs = 0;
  size_t n_freqs = 0;
  int max_steps = 12;
  double stop_mult = 1.0;
};

std::vector<FreqStage> build_amr_level_stages(
    int lvl, bool is_full_band_lvl, bool can_refine_further, bool in_model_res_mode,
    int max_outer, double rho_bg,
    const ForwardMesh& cur_mesh, const std::vector<Datum>& data,
    const std::vector<double>& freqs, const std::vector<size_t>& freq_index) {
  const double coarse_stop = parse_env_double("PSMT2D_AMR_COARSE_STOP", 1.10, 1.0, 1.5);
  if (in_model_res_mode) {
    FreqStage s;
    s.n_obs = data.size();
    s.n_freqs = freqs.size();
    s.max_steps = (coarse_stop > 1.0) ? 8 : 6;
    s.stop_mult = 1.0;
    return {std::move(s)};
  }
  bool has_te_data = false, has_tm_data = false;
  for (const Datum& d : data) {
    if (d.q == Quantity::Log10RhoTe || d.q == Quantity::PhaseTe ||
        d.q == Quantity::TipperRe || d.q == Quantity::TipperIm) {
      has_te_data = true;
    } else if (d.q == Quantity::Log10RhoTm || d.q == Quantity::PhaseTm) {
      has_tm_data = true;
    }
  }
  std::vector<FreqStage> stages;
  if (lvl == 0 && !is_full_band_lvl) {
    if (has_te_data && has_tm_data && !env_flag_enabled("PSMT2D_AMR_NO_TE_FIRST")) {
      // Inductive-first (TE/Tipper) coarse backbone: immune to shallow galvanic
      // resistor shielding, locking in deep conductive architecture before TM enters.
      FreqStage s1;
      build_skin_freq_mask(cur_mesh, data, freqs, freq_index, rho_bg, 1.0, 1.0, s1.mask, s1.n_obs, s1.n_freqs);
      if (s1.mask.empty()) s1.mask.assign(data.size(), 1.0);
      s1.n_obs = 0;
      for (size_t i = 0; i < data.size(); ++i) {
        const bool is_ind = (data[i].q == Quantity::Log10RhoTe || data[i].q == Quantity::PhaseTe ||
                             data[i].q == Quantity::TipperRe || data[i].q == Quantity::TipperIm);
        if (!is_ind) s1.mask[i] = 0.0;
        if (s1.mask[i] > 0.0) ++s1.n_obs;
      }
      if (s1.n_obs > 0) {
        s1.max_steps = 7;
        s1.stop_mult = 1.35;
        stages.push_back(std::move(s1));
      }
    } else {
      FreqStage s1;
      build_skin_freq_mask(cur_mesh, data, freqs, freq_index, rho_bg, 1.0, 0.50, s1.mask, s1.n_obs, s1.n_freqs);
      s1.max_steps = 8;
      s1.stop_mult = 1.25;
      stages.push_back(std::move(s1));
    }

    FreqStage s2;
    build_skin_freq_mask(cur_mesh, data, freqs, freq_index, rho_bg, 1.0, 1.0, s2.mask, s2.n_obs, s2.n_freqs);
    s2.max_steps = 8;
    s2.stop_mult = parse_env_double("PSMT2D_AMR_L0_STOP", 1.80, 1.0, 2.5);
    stages.push_back(std::move(s2));
  } else if (!is_full_band_lvl) {
    FreqStage s;
    build_skin_freq_mask(cur_mesh, data, freqs, freq_index, rho_bg, 0.7, 1.0, s.mask, s.n_obs, s.n_freqs);
    s.max_steps = 10;
    s.stop_mult = 1.02;
    stages.push_back(std::move(s));
  } else {
    FreqStage s;
    s.n_obs = data.size();
    s.n_freqs = freqs.size();
    s.max_steps = max_outer;
    s.stop_mult = (lvl <= 1 && can_refine_further && coarse_stop > 1.0) ? coarse_stop : 1.0;
    stages.push_back(std::move(s));
  }
  return stages;
}

int write_amr_final_outputs(
    const Control& control, const std::vector<Datum>& data,
    const EarthMeshData& cur_e, const Vector& m_cur,
    const std::vector<Prediction>& accepted_pred,
    const std::vector<MgoptLogRow>& log_rows,
    int final_level, double rms_target, double huber_delta,
    double rms_f, double phi_d_f, double phi_m_f, double lambda,
    double max_transpose_rel, double kappa_final, double h_surf_final,
    double max_freq_hz, double rho_bg,
    bool hit_noise_floor, bool hit_lambda_min,
    size_t total_fwd, size_t total_adj, size_t total_jvp,
    size_t coarse_fwd, size_t coarse_adj, size_t coarse_jvp,
    double wall_s, ForwardMesh& cur_mesh, InvertStatus& status) {
  std::string error;
  const size_t ne_final = cur_e.full_idx.size();
  for (size_t i = 0; i < ne_final; ++i) {
    cur_mesh.rho[static_cast<size_t>(cur_e.full_idx[i])] = std::pow(10.0, m_cur[i]);
  }
  Vector pred_v(data.size(), 0.0);
  for (size_t i = 0; i < data.size(); ++i) {
    const Prediction* p = match_prediction(accepted_pred, data[i].x_m, data[i].freq_hz);
    if (!p || !internal_value(*p, data[i].q, pred_v[i])) {
      status.code = 2;
      status.message = "AMR predicted responses do not match observation table";
      return 2;
    }
  }
  const double final_eff_rms_target = huber_effective_rms_target(rms_target, huber_delta);
  const bool converged = (rms_f <= final_eff_rms_target) || hit_noise_floor;
  const std::string stop_reason =
      (rms_f <= final_eff_rms_target) ? "target_rms_reached"
      : (hit_noise_floor ? "noise_floor_plateau"
                         : (hit_lambda_min ? "lambda_min_reached" : "max_iterations_reached"));

  if (!write_mesh(control.output_dir + "/model.mesh", cur_mesh, error) ||
      !write_predicted_list(control.data_path, accepted_pred, control.output_dir + "/predicted.dat", error) ||
      !write_rms_file(control.output_dir + "/rms.txt", data, pred_v, error) ||
      !write_iteration_file(control.output_dir + "/iteration.txt", log_rows, stop_reason, error)) {
    status.code = 2;
    status.message = error.empty() ? "Failed to write AMR inversion outputs" : error;
    return 2;
  }

  const double rms_l2_final = rms(data, pred_v);
  const double kappa_local_final =
      compute_local_surface_kappa(cur_mesh, cur_e, m_cur, h_surf_final, max_freq_hz, rho_bg);
  MgoptStateSummary summary;
  summary.converged = converged;
  summary.final_rms = rms_f;
  summary.final_rms_l2 = rms_l2_final;
  summary.huber_delta_final = huber_delta;
  summary.kappa_final = kappa_final;
  summary.kappa_local_final = kappa_local_final;
  summary.final_phi_d = phi_d_f;
  summary.final_phi_m = phi_m_f;
  summary.lambda_final = lambda;
  summary.transpose_rel = max_transpose_rel;
  summary.fine_fwd = total_fwd;
  summary.fine_adj = total_adj;
  summary.fine_jvp = total_jvp;
  summary.coarse_fwd = coarse_fwd;
  summary.coarse_adj = coarse_adj;
  summary.coarse_jvp = coarse_jvp;
  summary.handed_off_to_fine = (final_level > 0);
  summary.wall_s = wall_s;
  if (!write_state_json(control.output_dir + "/mgopt_state.json", summary)) {
    status.code = 2;
    status.message = "Failed to write AMR state JSON";
    return 2;
  }
  if (kappa_final > 1.0) {
    std::fprintf(stderr,
                 "amr_warn final_mesh_underresolved kappa %.2f (>1.0) at L%d "
                 "-- consider increasing PSMT2D_AMR_LEVELS\n",
                 kappa_final, final_level);
    std::fflush(stderr);
  } else if (kappa_local_final > 2.0) {
    std::fprintf(stderr,
                 "amr_warn final_mesh_local_underresolved kappa_loc %.2f (>2.0) kappa_bg %.2f at L%d\n",
                 kappa_local_final, kappa_final, final_level);
    std::fflush(stderr);
  }
  std::fprintf(stderr,
               "amr_done level %d rms_obj %.4f rms_l2 %.4f huber %.3f phi_m %.4g lam %.3g kappa %.2f kappa_loc %.2f stop %s wall %.1fs\n",
               final_level, rms_f, rms_l2_final, huber_delta, phi_m_f, lambda, kappa_final,
               kappa_local_final, stop_reason.c_str(), summary.wall_s);
  std::fflush(stderr);

  status.code = 0;
  status.rms = rms_l2_final;
  status.iterations = static_cast<int>(log_rows.size());
  status.stop = stop_reason;
  status.message = stop_reason;
  return 0;
}

void advance_amr_mesh_level(
    int lvl, bool is_full_band_lvl, bool has_multigrid, bool level_ran_vc,
    double level_max_vc_rel, double max_freq_hz, double rho_bg,
    double log_min, double log_max, double rms_f, double elapsed_s,
    bool model_res_only, double dm_thresh, size_t model_res_vert_cap,
    const Vector& rho_dwr_vert, const std::vector<double>& station_active_fmax,
    std::unique_ptr<PSRegularization>& ps_lvl, Vector& w_tri, Vector& sy_tri, ModelHessian& H_base,
    Log10Pull& pull_c2f, Log10Pull& pull_f2c,
    std::vector<LevelCtx>& level_stack,
    bool& prev_was_full_band, double& prev_full_band_rms, double& prev_level_vc_rel,
    ForwardMesh& cur_mesh, EarthMeshData& cur_e, Vector& m_cur, Vector& s_cur) {
  const size_t ne = cur_e.full_idx.size();
  AmrMarkStats mstats;
  const std::vector<char> marked = mark_amr_triangles(
      cur_mesh, cur_e, m_cur, s_cur, max_freq_hz, rho_bg,
      /*dorfler_theta=*/0.50, /*max_mark_frac=*/model_res_only ? 0.45 : 0.40, &mstats,
      rho_dwr_vert, station_active_fmax, model_res_only, dm_thresh);
  ForwardMesh next_mesh = refine_mesh_rivara_leb(cur_mesh, marked);
  EarthMeshData next_e = extract_earth(next_mesh);

  auto prolong_fields = [&](const ForwardMesh& src_mesh, const EarthMeshData& src_e,
                            const Vector& src_m, const Vector& src_s,
                            const ForwardMesh& dst_mesh, EarthMeshData& dst_e,
                            Vector& dst_m, Vector& dst_s) {
    Log10Pull pull;
    std::string perr;
    if (!prepare_log10_pull(src_mesh, dst_mesh, pull, perr)) {
      throw std::runtime_error("AMR C1 prolongation init failed: " + perr);
    }
    const size_t ne_src = src_e.full_idx.size();
    const size_t ne_dst = dst_e.full_idx.size();
    dst_m = prolong_linear_ps(pull, dst_e.remap, ne_dst, src_m);
    Vector prior_dst = prolong_linear_ps(pull, dst_e.remap, ne_dst, src_e.prior);
    for (double& v : dst_m) v = std::max(log_min, std::min(log_max, v));
    for (double& v : prior_dst) v = std::max(log_min, std::min(log_max, v));
    dst_e.prior = std::move(prior_dst);
    double s_max_p = 0.0;
    for (double v : src_s) s_max_p = std::max(s_max_p, v);
    const double s_floor_p = std::max(1.0e-30, 1.0e-12 * s_max_p);
    Vector log_s_src(ne_src, 0.0);
    for (size_t i = 0; i < ne_src; ++i) log_s_src[i] = std::log(std::max(s_floor_p, src_s[i]));
    Vector log_s_dst = prolong_linear_ps(pull, dst_e.remap, ne_dst, log_s_src);
    dst_s.assign(ne_dst, 0.0);
    for (size_t i = 0; i < ne_dst; ++i) {
      dst_s[i] = std::min(s_max_p, std::exp(std::max(-60.0, std::min(60.0, log_s_dst[i]))));
    }
  };

  Vector m_next, s_next;
  prolong_fields(cur_mesh, cur_e, m_cur, s_cur, next_mesh, next_e, m_next, s_next);
  // For ModelRes refinement, perform a second Rivara LEB pass (true 1-to-4 edge-halving
  // in the anomaly region) when still well below model_res_vert_cap so P1 faceting vanishes
  // in 2 levels instead of 4-5 slow 1-to-2 passes.
  if (model_res_only && next_e.full_idx.size() * 4 < model_res_vert_cap * 3) {
    AmrMarkStats mstats2;
    const std::vector<char> marked2 = mark_amr_triangles(
        next_mesh, next_e, m_next, s_next, max_freq_hz, rho_bg,
        /*dorfler_theta=*/0.50, /*max_mark_frac=*/0.45, &mstats2,
        {}, {}, /*model_res_only=*/true, dm_thresh);
    if (mstats2.n_marked_total > 0) {
      ForwardMesh next_mesh2 = refine_mesh_rivara_leb(next_mesh, marked2);
      EarthMeshData next_e2 = extract_earth(next_mesh2);
      Vector m_next2, s_next2;
      prolong_fields(next_mesh, next_e, m_next, s_next, next_mesh2, next_e2, m_next2, s_next2);
      next_mesh = std::move(next_mesh2);
      next_e = std::move(next_e2);
      m_next = std::move(m_next2);
      s_next = std::move(s_next2);
    }
  }
  const size_t ne_next = next_e.full_idx.size();

  size_t n_sta_active = 0;
  for (double f : station_active_fmax) {
    if (f > 0.0) ++n_sta_active;
  }
  std::fprintf(stderr, "amr_refine L%d->L%d mode=%s marked %zu/%zu (dorfler=%zu,skin=%zu,sta_act=%zu/%zu) verts %zu->%zu tris %zu->%zu rms_full %.4f t %.1fs\n",
               lvl, lvl + 1, model_res_only ? "res" : "data",
               mstats.n_marked_total, mstats.n_earth_tris,
               mstats.n_marked_dorfler, mstats.n_marked_skin,
               n_sta_active, station_active_fmax.size(),
               ne, ne_next, cur_mesh.attr.size(), next_mesh.attr.size(), rms_f, elapsed_s);
  std::fflush(stderr);

  LevelCtx finished_ctx;
  finished_ctx.mesh = std::move(cur_mesh);
  finished_ctx.e_data = std::move(cur_e);
  finished_ctx.ps = std::move(ps_lvl);
  finished_ctx.w_tri = std::move(w_tri);
  finished_ctx.sy_tri = std::move(sy_tri);
  finished_ctx.H_base = std::move(H_base);
  finished_ctx.pull_c2f = std::move(pull_c2f);
  finished_ctx.pull_f2c = std::move(pull_f2c);
  finished_ctx.has_transfer = has_multigrid;
  level_stack.push_back(std::move(finished_ctx));
  prev_was_full_band = is_full_band_lvl;
  if (is_full_band_lvl) {
    prev_full_band_rms = rms_f;
    if (level_ran_vc) prev_level_vc_rel = level_max_vc_rel;
  }

  cur_mesh = std::move(next_mesh);
  cur_e = std::move(next_e);
  m_cur = std::move(m_next);
  s_cur = std::move(s_next);
}

struct AmrRunState {
  double bg_log10 = 2.0;
  double rho_bg = 100.0;
  bool use_sel_jvp = false;
  double lambda = 0.0;
  double lambda_init = 0.0;
  double huber_delta = 0.0;
  bool allow_auto_huber = true;
  double auto_huber_max_out_frac = 0.12;
  bool auto_huber_active = false;
  int auto_huber_lvl = -1;
  bool warned_high_out_frac = false;
  int max_amr_levels = 3;
  bool amr_levels_explicit = false;
  double max_transpose_rel = 0.0;
  bool prev_was_full_band = false;
  double prev_full_band_rms = 1.0e30;
  double prev_level_vc_rel = 1.0;
  bool hit_noise_floor = false;
  bool hit_lambda_min = false;
  bool in_model_res_mode = false;
  int model_res_levels_done = 0;
  int prev_level_steps = 0;
  int global_step = 0;
  size_t total_fwd = 0, total_adj = 0, total_jvp = 0;
  size_t coarse_fwd = 0, coarse_adj = 0, coarse_jvp = 0;
  double kappa_final = -1.0;
  double h_surf_final = 0.0;
  double phi_d_f = 0.0, phi_m_f = 0.0, rms_f = 0.0;
  Vector accepted_irls;
  std::vector<Prediction> accepted_pred;
  std::vector<MgoptLogRow> log_rows;
};

struct AmrLevelSetup {
  double h_surf = 0.0;
  double delta_min_lvl = 1e30;
  double kappa = 0.0;
  double s_ref_lvl = 1.0;
  bool can_refine_further = false;
  bool is_full_band_lvl = false;
  bool has_multigrid = false;
  ForwardRequest req;
  std::unique_ptr<PSRegularization> ps_lvl;
  Vector w_tri;
  Vector sy_tri;
  ModelHessian H_base;
  Log10Pull pull_c2f;
  Log10Pull pull_f2c;
};

AmrLevelSetup prepare_amr_level_context(
    int lvl, const Control& control, const std::string& lib_path,
    const std::vector<Datum>& data, const std::vector<double>& freqs,
    const std::vector<std::pair<double, double>>& stations,
    const PSSurveyDomain* ps_dom_ptr, double survey_len_m,
    double max_freq_hz, double rms_target, double log_min, double log_max,
    double h2_scale, double h2_tau, size_t max_earth_verts,
    int het_sens_mode, int n_sens_probes,
    const std::chrono::steady_clock::time_point& t0,
    const std::vector<LevelCtx>& level_stack,
    const ForwardMesh& cur_mesh, EarthMeshData& cur_e,
    Vector& m_cur, Vector& s_cur,
    std::unique_ptr<HP3DataSession>& sess, bool& sess_is_full,
    AmrRunState& st) {
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  AmrLevelSetup setup;
  const size_t ne = cur_e.full_idx.size();
  setup.h_surf = station_surface_edge_length(cur_mesh);

  setup.req.lib_path = lib_path;
  setup.req.forward_discretization = "hp3";
  setup.req.side_sigma = control.side_sigma;
  setup.req.work_dir = control.output_dir + "/work_amr";
  const double delta_min_pre = (max_freq_hz > 0.0)
      ? (503.2921210448704 * std::sqrt(std::max(1e-4, st.rho_bg) / max_freq_hz))
      : 1e30;
  const double kappa_local_pre =
      compute_local_surface_kappa(cur_mesh, cur_e, m_cur, setup.h_surf, max_freq_hz, st.rho_bg);
  if (lvl == 0 || setup.h_surf > 0.65 * delta_min_pre || kappa_local_pre > 1.25) {
    setup.req.element_orders = build_coarse_station_p4_orders(cur_mesh);
  }
  sess.reset();
  sess_is_full = false;
  if (lvl == 0 || het_sens_mode != 0) {
    sess = std::make_unique<HP3DataSession>(cur_mesh, data, freqs, setup.req);
    sess_is_full = true;
    if (lvl == 0) {
      std::string sel_err;
      st.use_sel_jvp = !env_flag_enabled("PSMT2D_FULL_FREQ") && sess->supports_selected_jvp(sel_err);
    }
  }

  if (lvl == 0) {
    align_l0_background(*sess, cur_mesh, control, data, st.huber_delta, rms_target,
                        log_min, log_max, cur_e, m_cur, st.bg_log10, st.rho_bg);
    if (!st.amr_levels_explicit && max_freq_hz > 0.0) {
      const double delta_min_0 = 503.2921210448704 * std::sqrt(std::max(1e-4, st.rho_bg) / max_freq_hz);
      const double kappa0 = setup.h_surf / std::max(1e-9, delta_min_0);
      const int phys_levels = (kappa0 <= 0.65)
          ? 2
          : static_cast<int>(std::ceil(std::log(kappa0 / 0.65) / std::log(1.38)));
      st.max_amr_levels = std::max(3, std::min(6, phys_levels));
    }
  }

  setup.delta_min_lvl = (max_freq_hz > 0.0)
      ? (503.2921210448704 * std::sqrt(std::max(1e-4, st.rho_bg) / max_freq_hz))
      : 1e30;
  setup.kappa = setup.h_surf / std::max(1e-9, setup.delta_min_lvl);
  st.kappa_final = setup.kappa;
  st.h_surf_final = setup.h_surf;
  setup.can_refine_further = (lvl < st.max_amr_levels) && (ne < max_earth_verts);

  size_t n_skin_res = 0;
  for (double fk : freqs) {
    const double dk = 503.2921210448704 * std::sqrt(std::max(1e-4, st.rho_bg) / std::max(1e-12, fk));
    if (dk >= 0.70 * setup.h_surf) ++n_skin_res;
  }
  setup.is_full_band_lvl = st.in_model_res_mode || ((lvl >= 1) && (n_skin_res * 20 >= 19 * freqs.size())) || !setup.can_refine_further;

  std::fprintf(stderr, "amr_level %d start earth_verts %zu total_tris %zu h_surf %.1fm kappa %.2f full %d max_lvl %d t %.1fs\n",
               lvl, ne, cur_mesh.attr.size(), setup.h_surf, setup.kappa,
               setup.is_full_band_lvl ? 1 : 0, st.max_amr_levels, elapsed());
  std::fflush(stderr);

  std::string error;
  const bool reuse_sens = (parse_env_int("PSMT2D_AMR_REUSE_SENS", 1, 0, 1) != 0);
  const bool skip_fine_reprobe =
      reuse_sens && st.in_model_res_mode && (lvl >= 2) && (st.prev_level_steps == 0) && (s_cur.size() == ne);
  Vector s_mass;
  double s_ref_mass = 0.0;
  const bool wres_fix = (parse_env_int("PSMT2D_AMR_WRES_FIX", 1, 0, 1) != 0);
  double res_ref = st.bg_log10;
  if (wres_fix && !cur_e.prior.empty()) {
    double psum = 0.0;
    for (double v : cur_e.prior) psum += v;
    const double prior_mean = psum / static_cast<double>(cur_e.prior.size());
    res_ref = std::max(st.bg_log10, prior_mean);
  }
  if (lvl == 0 || (setup.is_full_band_lvl && !st.prev_was_full_band && het_sens_mode == 0)) {
    if (!sess) {
      sess = std::make_unique<HP3DataSession>(cur_mesh, data, freqs, setup.req);
      sess_is_full = true;
    }
    s_cur = probe_model_sensitivity(*sess, cur_mesh, cur_e, data.size(), stations,
                                    Vector(ne, st.bg_log10), n_sens_probes, setup.s_ref_lvl, error);
  } else if (het_sens_mode == 0 || skip_fine_reprobe) {
    setup.s_ref_lvl = compute_amr_sref(cur_e.earth, s_cur, stations);
  } else if (het_sens_mode == 1) {
    s_cur = probe_model_sensitivity(*sess, cur_mesh, cur_e, data.size(), stations,
                                    m_cur, n_sens_probes, setup.s_ref_lvl, error);
  } else if (het_sens_mode == 2) {
    double s_ref_bg = 1.0, s_ref_het = 1.0;
    const Vector s_bg = probe_model_sensitivity(*sess, cur_mesh, cur_e, data.size(), stations,
                                                Vector(ne, st.bg_log10), n_sens_probes, s_ref_bg, error);
    const Vector s_het = probe_model_sensitivity(*sess, cur_mesh, cur_e, data.size(), stations,
                                                 m_cur, n_sens_probes, s_ref_het, error);
    s_cur.resize(ne);
    for (size_t i = 0; i < ne; ++i) s_cur[i] = std::sqrt(std::max(0.0, s_bg[i] * s_het[i]));
    setup.s_ref_lvl = compute_amr_sref(cur_e.earth, s_cur, stations);
  } else {
    // Mode 3: Resistive-masked sensitivity compensation.
    // Preserves uniform-background sensitivity in conductive/neutral zones
    // (rock-solid conductor lower boundaries, zero skin-effect shadow collapse)
    // while smoothly adopting heterogeneous sensitivity reduction in resistive
    // zones (m > res_ref) so resistive bodies recover full absolute resistivity.
    // Mass damping (mw_tri) always uses s_bg so illuminated resistors are never
    // pulled back toward the prior.
    double s_ref_bg = 1.0, s_ref_het = 1.0;
    const Vector s_bg = probe_model_sensitivity(*sess, cur_mesh, cur_e, data.size(), stations,
                                                Vector(ne, st.bg_log10), n_sens_probes, s_ref_bg, error);
    const Vector s_het = probe_model_sensitivity(*sess, cur_mesh, cur_e, data.size(), stations,
                                                 m_cur, n_sens_probes, s_ref_het, error);
    s_cur.resize(ne);
    const double inv_bg = 1.0 / std::max(1.0e-30, s_ref_bg);
    const double inv_het = 1.0 / std::max(1.0e-30, s_ref_het);
    const double res_gamma = parse_env_double("PSMT2D_AMR_RES_GAMMA", 2.5, 0.0, 8.0);
    for (size_t i = 0; i < ne; ++i) {
      const double sb = s_bg[i] * inv_bg;
      const double sh = s_het[i] * inv_het;
      const double dm_pos = std::max(0.0, m_cur[i] - res_ref);
      if (dm_pos > 0.0 && sh < sb && sb > 1.0e-30) {
        const double alpha_r = (dm_pos * dm_pos) / (dm_pos * dm_pos + 0.0625);
        s_cur[i] = sb * std::pow(std::max(1.0e-6, sh / sb), alpha_r * res_gamma);
      } else {
        s_cur[i] = sb;
      }
    }
    setup.s_ref_lvl = compute_amr_sref(cur_e.earth, s_cur, stations);
    s_mass = s_bg;
    s_ref_mass = s_ref_bg;
  }
  std::fprintf(stderr, "amr_l%d_sens mode %d%s rho_bg %.1f s_ref %.3e t %.1fs\n",
               lvl, (lvl == 0 ? 0 : het_sens_mode), (skip_fine_reprobe ? "(reused)" : ""),
               st.rho_bg, setup.s_ref_lvl, elapsed());
  std::fflush(stderr);

  setup.ps_lvl = std::make_unique<PSRegularization>(
      cur_e.earth, survey_len_m, control.weight_y, control.weight_z, 0,
      ps_dom_ptr, true, PSCurvatureScale::SurveyLength);
  double hmax_lvl = 1.0;
  build_v4_level_hessian(*setup.ps_lvl, cur_e.earth, stations, s_cur, setup.s_ref_lvl,
                         h2_scale, h2_tau, setup.w_tri, setup.sy_tri, setup.H_base, hmax_lvl,
                         s_mass.empty() ? nullptr : &s_mass, s_ref_mass,
                         (lvl >= 1) ? &m_cur : nullptr, res_ref);

  if (!level_stack.empty()) {
    const LevelCtx& prev_ctx = level_stack.back();
    std::string perr;
    if (prepare_log10_pull(prev_ctx.mesh, cur_mesh, setup.pull_c2f, perr) &&
        prepare_log10_pull(cur_mesh, prev_ctx.mesh, setup.pull_f2c, perr)) {
      const size_t ne_prev = prev_ctx.e_data.full_idx.size();
      Vector u_test(ne_prev), v_test(ne);
      for (size_t i = 0; i < ne_prev; ++i) u_test[i] = std::sin(0.37 * static_cast<double>(i + 1));
      for (size_t i = 0; i < ne; ++i) v_test[i] = std::cos(0.19 * static_cast<double>(i + 1));
      const double lhs = dot(prolong_linear_ps(setup.pull_c2f, cur_e.remap, ne, u_test), v_test);
      const double rhs = dot(u_test, restrict_linear_ps_transpose(setup.pull_c2f, cur_e.full_idx, cur_mesh.y.size(), v_test));
      const double tr_rel = std::abs(lhs - rhs) / std::max(1.0, std::abs(lhs));
      st.max_transpose_rel = std::max(st.max_transpose_rel, tr_rel);
      if (tr_rel > 1e-11) {
        throw std::runtime_error("AMR MG/Opt prolongation adjointness check failed");
      }
      if (!env_flag_enabled("PSMT2D_SKIP_VCYCLE")) {
        setup.has_multigrid = true;
      }
    }
  }
  return setup;
}

void initialize_stage_lambda(
    int lvl, size_t sidx, const AmrLevelSetup& setup,
    HP3DataSession& sess, const EarthMeshData& cur_e,
    const Vector& full_m, const Vector& gd, const Vector& iw,
    const ModelHessian& H_cur, double pd, double pm,
    AmrRunState& st) {
  const size_t ne = cur_e.full_idx.size();
  std::string error;
  if (lvl == 0 && sidx == 0) {
    const double lam_fb = pd / std::max(1e-12, setup.ps_lvl->unit_shift_energy());
    const double gd_norm = std::sqrt(dot(gd, gd));
    double ut_hd = 0.0, ut_hm = 0.0;
    if (gd_norm > 1e-24) {
      Vector u_e(ne, 0.0), hu_e, u_f(full_m.size(), 0.0), ju;
      for (size_t i = 0; i < ne; ++i) {
        u_e[i] = gd[i] / gd_norm;
        u_f[static_cast<size_t>(cur_e.full_idx[i])] = u_e[i];
      }
      hessian_times(H_cur, u_e, hu_e);
      ut_hm = dot(u_e, hu_e);
      if (sess.jvp(full_m, u_f, ju, error) == 0) {
        for (size_t i = 0; i < ju.size(); ++i) {
          const double w = (i < iw.size()) ? iw[i] : 1.0;
          ut_hd += 2.0 * w * ju[i] * ju[i];
        }
      }
    }
    if (ut_hd > 0.0 && ut_hm > 1e-18 && std::isfinite(ut_hd) && std::isfinite(ut_hm)) {
      st.lambda = std::max(0.02 * lam_fb, std::min(5.0 * lam_fb, ut_hd / ut_hm));
    } else {
      st.lambda = lam_fb;
    }
    st.lambda_init = st.lambda;
  } else if (sidx > 0 || lvl > 0) {
    if (pm > 1e-6) {
      const double lam_eq = 0.25 * pd / pm;
      const double lam_cap = (st.prev_was_full_band && sidx == 0)
                                 ? std::min(st.lambda_init, 1.5 * st.lambda)
                                 : std::min(st.lambda_init, 3.0 * st.lambda);
      st.lambda = std::max(st.lambda, std::min(lam_cap, lam_eq));
    }
  }
}

bool run_stage_gncg_step(
    const AmrLevelSetup& setup, HP3DataSession& sess,
    const ForwardMesh& cur_mesh, const EarthMeshData& cur_e,
    const std::vector<double>& stg_freqs, const std::vector<size_t>& stg_fidx,
    size_t stg_n_obs, bool is_sub_stage,
    double log_min, double log_max, double h2_scale, double h2_tau,
    Vector& m_cur, Vector& full_m, double& pd, double& pm, double& rms_stage,
    const Vector& gd, const Vector& gm, const ModelHessian& H_cur,
    Vector& res, Vector& iw, std::vector<Prediction>& pred,
    bool& raw_g_fresh, double& rel, AmrRunState& st,
    bool& non_finite_grad) {
  const size_t ne = cur_e.full_idx.size();
  std::string error;
  non_finite_grad = false;
  rel = 0.0;

  Vector fe(stg_freqs.size(), 0.0);
  for (size_t i = 0; i < res.size(); ++i) {
    const double w = (i < iw.size()) ? iw[i] : 1.0;
    fe[stg_fidx[i]] += w * res[i] * res[i];
  }
  const std::vector<int> fw = st.use_sel_jvp ? importance_frequency_weights(fe, st.global_step)
                                             : std::vector<int>{};
  Vector g_tot(ne);
  for (size_t i = 0; i < ne; ++i) g_tot[i] = gd[i] + st.lambda * gm[i];
  if (!all_finite(g_tot)) {
    non_finite_grad = true;
    return false;
  }
  const double gd2 = dot(gd, gd);
  const double hm_cur = diag_p95_of(H_cur);
  const double gamma = MgoptDriver::capped_lm_gamma(st.lambda, hm_cur, gd2, pd, ne);
  FactoredModelPreconditioner prec(H_cur, st.lambda, Vector(ne, gamma));
  const int cg_budget = setup.is_full_band_lvl ? 12 : 10;
  const double cg_tol = setup.is_full_band_lvl ? 0.05 : 0.08;
  const Vector dm = solve_gncg(H_cur, prec, st.lambda, m_cur, g_tot, log_min, log_max,
                               full_m, cur_e.full_idx, stg_fidx, fw, iw,
                               sess, cg_budget, cg_tol, error);

  const double slope = dot(g_tot, dm);
  if (!(slope < 0.0) || !std::isfinite(slope)) return false;

  const double phi_old = pd + st.lambda * pm;
  const Vector empty_mask;
  double alpha = 1.0, max_dm = 0.0;
  for (size_t i = 0; i < ne; ++i) max_dm = std::max(max_dm, std::abs(dm[i]));
  if (max_dm > 1.0) alpha = 1.0 / max_dm;

  for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
    Vector mt(ne);
    double act_s = 0.0;
    for (size_t i = 0; i < ne; ++i) {
      mt[i] = std::max(log_min, std::min(log_max, m_cur[i] + alpha * dm[i]));
      act_s += g_tot[i] * (mt[i] - m_cur[i]);
    }
    Vector fm = build_full_log10(cur_mesh, cur_e.full_idx, mt);
    double pd_t = 0.0, pm_t = 0.0;
    Vector rg_t, rs_t, iw_t, gm_u;
    ModelHessian H_u;
    std::vector<Prediction> pr_t;
    if (eval_data(sess, fm, false, st.huber_delta, empty_mask, pd_t, rg_t, rs_t, iw_t, pr_t, error) != 0) {
      alpha *= 0.5;
      continue;
    }
    eval_v4_model(*setup.ps_lvl, setup.H_base, setup.w_tri, setup.sy_tri, h2_scale, h2_tau,
                  mt, cur_e.prior, pm_t, gm_u, H_u, false);
    if (std::isfinite(pd_t) && std::isfinite(pm_t) &&
        act_s < 0.0 && pd_t + st.lambda * pm_t <= phi_old + 1e-4 * act_s) {
      rel = (phi_old - (pd_t + st.lambda * pm_t)) / std::max(1.0, phi_old);
      double max_dlog = 0.0;
      for (size_t i = 0; i < ne; ++i) max_dlog = std::max(max_dlog, std::abs(mt[i] - m_cur[i]));
      m_cur = std::move(mt);
      full_m = std::move(fm);
      raw_g_fresh = false;
      pd = pd_t;
      pm = pm_t;
      res = std::move(rs_t);
      iw = std::move(iw_t);
      pred = std::move(pr_t);
      rms_stage = std::sqrt(pd / static_cast<double>(std::max<size_t>(1, stg_n_obs)));
      if (!is_sub_stage) {
        st.log_rows.push_back(MgoptLogRow{static_cast<int>(st.log_rows.size()), rms_stage, st.lambda, pd, pm, max_dlog});
      }
      return true;
    }
    alpha *= 0.5;
  }
  return false;
}

void run_single_amr_stage(
    int lvl, size_t sidx, const FreqStage& stg, const AmrLevelSetup& setup,
    const Control& control, const std::string& lib_path,
    const std::vector<Datum>& data, const std::vector<double>& freqs,
    const std::vector<size_t>& freq_index,
    double max_freq_hz, double rms_target, double lambda_min,
    double log_min, double log_max, double h2_scale, double h2_tau,
    int vcycle_depth, const std::chrono::steady_clock::time_point& t0,
    const std::vector<LevelCtx>& level_stack,
    const ForwardMesh& cur_mesh, const EarthMeshData& cur_e,
    std::unique_ptr<HP3DataSession>& sess, bool& sess_is_full,
    Vector& m_cur, Vector& full_m, double& pd, double& pm,
    Vector& raw_g, Vector& res, Vector& iw, Vector& gm,
    std::vector<Prediction>& pred, ModelHessian& H_cur,
    bool& raw_g_fresh, bool& level_ran_vc, double& level_max_vc_rel,
    AmrRunState& st) {
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  auto flush_and_reset_sess = [&]() {
    if (!sess) return;
    if (lvl == 0) {
      st.coarse_fwd += sess->full_forward_calls();
      st.coarse_adj += sess->adjoint_calls();
      st.coarse_jvp += sess->jvp_calls();
    } else {
      st.total_fwd += sess->full_forward_calls();
      st.total_adj += sess->adjoint_calls();
      st.total_jvp += sess->jvp_calls();
    }
    sess.reset();
  };

  const size_t ne = cur_e.full_idx.size();
  std::string error;
  std::vector<Datum> sub_data;
  std::vector<double> sub_freqs;
  std::vector<size_t> sub_fidx;
  bool is_sub_stage = !stg.mask.empty();
  if (is_sub_stage) {
    build_stage_subset(data, freqs, freq_index, stg.mask, sub_data, sub_freqs, sub_fidx);
    if (sub_data.empty() || sub_freqs.empty()) is_sub_stage = false;
  }
  if (is_sub_stage) {
    flush_and_reset_sess();
    sess = std::make_unique<HP3DataSession>(cur_mesh, sub_data, sub_freqs, setup.req);
    sess_is_full = false;
  } else if (!sess_is_full || !sess) {
    flush_and_reset_sess();
    sess = std::make_unique<HP3DataSession>(cur_mesh, data, freqs, setup.req);
    sess_is_full = true;
  }
  const std::vector<double>& stg_freqs = is_sub_stage ? sub_freqs : freqs;
  const std::vector<size_t>& stg_fidx = is_sub_stage ? sub_fidx : freq_index;
  const size_t stg_n_obs = is_sub_stage ? sub_data.size() : data.size();
  const Vector empty_mask;

  if (eval_data(*sess, full_m, true, st.huber_delta, empty_mask, pd, raw_g, res, iw, pred, error) != 0) {
    throw std::runtime_error("AMR stage init failed: " + error);
  }
  raw_g_fresh = !is_sub_stage;
  if (st.auto_huber_active && lvl > st.auto_huber_lvl && setup.is_full_band_lvl && !is_sub_stage) {
    double mad_s = 0.0, rms_l2 = 0.0, out_frac = 0.0;
    (void)detect_heavy_tail_outliers(res, rms_target, mad_s, rms_l2, out_frac, st.auto_huber_max_out_frac);
    if (out_frac < 0.002 && rms_l2 <= 1.35 * std::max(rms_target, mad_s)) {
      st.huber_delta = 0.0;
      st.auto_huber_active = false;
      st.auto_huber_lvl = -1;
      st.prev_full_band_rms = 1.0e30;
      std::fprintf(stderr,
                   "amr_auto_huber_release L%d init mad %.3f rms_l2 %.3f out_frac %.3f -> huber_delta 0.000\n",
                   lvl, mad_s, rms_l2, out_frac);
      std::fflush(stderr);
      if (eval_data(*sess, full_m, true, st.huber_delta, empty_mask, pd, raw_g, res, iw, pred, error) != 0) {
        throw std::runtime_error("AMR stage init after Auto-Huber release failed: " + error);
      }
      raw_g_fresh = !is_sub_stage;
    }
  }

  Vector gd(ne);
  for (size_t i = 0; i < ne; ++i) gd[i] = raw_g[static_cast<size_t>(cur_e.full_idx[i])];
  double rms_stage = std::sqrt(pd / static_cast<double>(std::max<size_t>(1, stg_n_obs)));
  eval_v4_model(*setup.ps_lvl, setup.H_base, setup.w_tri, setup.sy_tri, h2_scale, h2_tau,
                m_cur, cur_e.prior, pm, gm, H_cur, true);
  initialize_stage_lambda(lvl, sidx, setup, *sess, cur_e, full_m, gd, iw, H_cur, pd, pm, st);

  std::fprintf(stderr, "amr_l%d_s%zu start rms %.4f phi_m %.3g lam %.4g freqs %zu/%zu t %.1fs\n",
               lvl, sidx + 1, rms_stage, pm, st.lambda, stg_freqs.size(), freqs.size(), elapsed());
  std::fflush(stderr);

  double eff_rms_target = huber_effective_rms_target(rms_target, st.huber_delta);
  double stop_rms = stg.stop_mult * eff_rms_target;
  int plat = 0, consec_rej = 0, cooled_steps = 0, sat_stalls = 0, vcycles_done = 0;
  double last_vc_rel = 1.0;

  for (int it = 1; it <= stg.max_steps && rms_stage > stop_rms; ++it) {
    ++st.global_step;
    const double prev_rms = rms_stage;
    double rel = 0.0;
    bool non_finite_grad = false;
    const bool acc = run_stage_gncg_step(
        setup, *sess, cur_mesh, cur_e, stg_freqs, stg_fidx, stg_n_obs, is_sub_stage,
        log_min, log_max, h2_scale, h2_tau, m_cur, full_m, pd, pm, rms_stage,
        gd, gm, H_cur, res, iw, pred, raw_g_fresh, rel, st, non_finite_grad);
    if (non_finite_grad) {
      std::fprintf(stderr, "amr_warn non-finite gradient at L%d_s%zu it %d -> abort stage\n",
                   lvl, sidx + 1, it);
      std::fflush(stderr);
      break;
    }
    std::fprintf(stderr, "amr_l%d_s%zu it %d acc %d rms %.5f phi_m %.5g lam %.4g rel %.2e t %.1fs\n",
                 lvl, sidx + 1, it, acc ? 1 : 0, rms_stage, pm, st.lambda, rel, elapsed());
    std::fflush(stderr);
    if (rms_stage <= stop_rms) break;
    if (!acc) {
      ++consec_rej;
      if (st.lambda > lambda_min && consec_rej <= 2) {
        st.lambda = std::max(lambda_min, 0.5 * st.lambda);
        ++cooled_steps;
        plat = 0;
        continue;
      }
      if (!setup.can_refine_further && st.lambda <= lambda_min) st.hit_lambda_min = true;
      break;
    }
    consec_rej = 0;
    if (is_noise_floor_plateau(prev_rms, rms_stage, st.lambda, st.lambda_init, pd, pm, plat)) {
      bool broadband_floor = (setup.h_surf <= 0.65 * setup.delta_min_lvl);
      double rms_resolved = 0.0;
      if (!broadband_floor && setup.is_full_band_lvl &&
          compute_resolved_band_rms(res, stg_freqs, stg_fidx, st.rho_bg, setup.h_surf, st.huber_delta, rms_resolved) &&
          rms_resolved > 1.15 * eff_rms_target) {
        broadband_floor = true;
      }
      if (!setup.can_refine_further || (setup.is_full_band_lvl && broadband_floor)) {
        st.hit_noise_floor = true;
      }
      break;
    }
    const double rms_rel_drop = (prev_rms - rms_stage) / std::max(1e-12, prev_rms);
    if (!setup.is_full_band_lvl && cooled_steps >= 1 && (st.lambda * pm < 0.02 * pd) && rms_rel_drop < 0.015) {
      break;
    }
    const bool can_check_auto_huber =
        st.allow_auto_huber && !st.auto_huber_active && !st.in_model_res_mode &&
        (lvl >= 1 && setup.is_full_band_lvl && !is_sub_stage && it >= 2);
    if (can_check_auto_huber) {
      double mad_s = 0.0, rms_l2 = 0.0, out_frac = 0.0;
      if (detect_heavy_tail_outliers(res, rms_target, mad_s, rms_l2, out_frac, st.auto_huber_max_out_frac)) {
        st.huber_delta = std::max(1.5 * rms_target, std::min(2.5 * rms_target, 1.5 * mad_s));
        st.auto_huber_active = true;
        st.auto_huber_lvl = lvl;
        st.prev_full_band_rms = 1.0e30;
        eff_rms_target = huber_effective_rms_target(rms_target, st.huber_delta);
        stop_rms = stg.stop_mult * eff_rms_target;
        plat = 0;
        sat_stalls = 0;
        std::fprintf(stderr, "amr_auto_huber L%d it %d mad %.3f rms_l2 %.3f out_frac %.3f -> huber_delta %.3f\n",
                     lvl, it, mad_s, rms_l2, out_frac, st.huber_delta);
        std::fflush(stderr);
        if (eval_data(*sess, full_m, true, st.huber_delta, empty_mask, pd, raw_g, res, iw, pred, error) == 0) {
          raw_g_fresh = !is_sub_stage;
          for (size_t i = 0; i < ne; ++i) gd[i] = raw_g[static_cast<size_t>(cur_e.full_idx[i])];
          rms_stage = std::sqrt(pd / static_cast<double>(std::max<size_t>(1, stg_n_obs)));
          eval_v4_model(*setup.ps_lvl, setup.H_base, setup.w_tri, setup.sy_tri, h2_scale, h2_tau,
                        m_cur, cur_e.prior, pm, gm, H_cur, true);
          if (rms_stage <= stop_rms) break;
          continue;
        }
      } else if (!st.warned_high_out_frac && out_frac > st.auto_huber_max_out_frac &&
                 rms_l2 > 1.55 * std::max(rms_target, mad_s)) {
        st.warned_high_out_frac = true;
        std::fprintf(stderr,
                     "amr_warn heavy_tail_high_frac L%d it %d out_frac %.3f (>%.2f) mad %.3f rms_l2 %.3f "
                     "-- consider setting huber_delta explicitly or PSMT2D_AMR_OUTLIER_MAX_FRAC (<=0.30)\n",
                     lvl, it, out_frac, st.auto_huber_max_out_frac, mad_s, rms_l2);
        std::fflush(stderr);
      }
    }
    if (setup.is_full_band_lvl && cooled_steps >= 2 && (st.lambda * pm < 0.01 * pd) &&
        rms_rel_drop < 0.008 && rms_stage > 1.25 * eff_rms_target) {
      double rms_resolved = 0.0;
      if (compute_resolved_band_rms(res, stg_freqs, stg_fidx, st.rho_bg, setup.h_surf, st.huber_delta, rms_resolved) &&
          rms_resolved > 1.20 * eff_rms_target) {
        ++plat;
        if (plat >= 2) {
          st.hit_noise_floor = true;
          std::fprintf(stderr, "amr_l%d_lcurve_floor rms %.4f rms_res %.4f lam_ratio %.2e -> stop\n",
                       lvl, rms_stage, rms_resolved, (st.lambda * pm) / std::max(1.0, pd));
          std::fflush(stderr);
          break;
        }
      }
    }
    if (eval_data(*sess, full_m, true, st.huber_delta, empty_mask, pd, raw_g, res, iw, pred, error) != 0) break;
    raw_g_fresh = !is_sub_stage;
    for (size_t i = 0; i < ne; ++i) gd[i] = raw_g[static_cast<size_t>(cur_e.full_idx[i])];
    eval_v4_model(*setup.ps_lvl, setup.H_base, setup.w_tri, setup.sy_tri, h2_scale, h2_tau,
                  m_cur, cur_e.prior, pm, gm, H_cur, true);

    const bool should_cool = (st.lambda * pm > pd || rel < 0.05) && (st.lambda > lambda_min);
    if (should_cool) {
      double ratio = std::max(0.30, std::min(0.60, (static_cast<double>(stg_n_obs) * eff_rms_target * eff_rms_target) / std::max(1.0, pd)));
      if (setup.is_full_band_lvl && rel < 0.020 && rms_stage > 1.03 * eff_rms_target) {
        ratio = std::min(ratio, 0.38);
      }
      st.lambda = std::max(lambda_min, st.lambda * ratio);
      ++cooled_steps;
    }

    const bool vc_roi_ok = !st.prev_was_full_band || (st.prev_level_vc_rel >= 0.008) || (rms_stage >= 1.12 * eff_rms_target);
    if (setup.can_refine_further) {
      if (!setup.is_full_band_lvl) {
        if (cooled_steps >= 1 && rel < 0.025) {
          if (++sat_stalls >= 2) break;
        } else {
          sat_stalls = 0;
        }
      } else {
        const bool vcycle_tried = !setup.has_multigrid || !vc_roi_ok || (vcycles_done >= 1) || (rms_stage <= 1.04 * eff_rms_target);
        const bool underresolved = (setup.h_surf > 0.65 * setup.delta_min_lvl);
        const bool reg_active = (st.lambda * pm > 0.05 * pd);
        const bool stall_hit =
            (underresolved && cooled_steps >= 1 && vcycle_tried && rel < 0.015) ||
            ((underresolved || reg_active) && cooled_steps >= 2 && vcycle_tried &&
             rms_stage > 1.03 * eff_rms_target && rel < 0.020);
        if (stall_hit) {
          if (++sat_stalls >= 2) break;
        } else {
          sat_stalls = 0;
        }
      }
    }

    if (setup.has_multigrid && !is_sub_stage && vc_roi_ok && vcycles_done < 2 &&
        (vcycles_done == 0 || last_vc_rel >= 0.015) &&
        rms_stage > 1.04 * eff_rms_target && (it == 4 || (it > 6 && rel < 0.045))) {
      Vector g_tot_now(ne);
      for (size_t i = 0; i < ne; ++i) g_tot_now[i] = gd[i] + st.lambda * gm[i];
      const int top_coarse = static_cast<int>(level_stack.size()) - 1;
      const int min_lvl = (vcycle_depth > 0) ? std::max(0, top_coarse + 1 - vcycle_depth) : 0;
      double vc_rel = 0.0, vc_dlog = 0.0;
      const bool vc_acc = run_amr_mgopt_vcycle(
          level_stack, min_lvl, control, lib_path, setup.delta_min_lvl, max_freq_hz, st.rho_bg,
          cur_mesh, cur_e, *setup.ps_lvl, setup.H_base, setup.w_tri, setup.sy_tri,
          setup.pull_c2f, setup.pull_f2c, sess, setup.req, data, freqs, freq_index,
          st.huber_delta, h2_scale, h2_tau, st.lambda, log_min, log_max,
          st.use_sel_jvp, st.global_step, m_cur, full_m, pd, pm,
          g_tot_now, res, iw, pred, rms_stage, vc_rel, vc_dlog,
          st.total_fwd, st.total_adj, st.total_jvp,
          st.coarse_fwd, st.coarse_adj, st.coarse_jvp, error);
      ++vcycles_done;
      last_vc_rel = vc_acc ? vc_rel : 0.0;
      level_ran_vc = true;
      if (vc_acc) level_max_vc_rel = std::max(level_max_vc_rel, vc_rel);
      std::fprintf(stderr, "amr_mgopt_vcycle L%d->L%d->L%d #%d acc %d rms %.5f phi_m %.5g rel %.2e t %.1fs\n",
                   lvl, min_lvl, lvl, vcycles_done, vc_acc ? 1 : 0, rms_stage, pm, vc_rel, elapsed());
      std::fflush(stderr);
      if (vc_acc) {
        raw_g_fresh = false;
        st.log_rows.push_back(MgoptLogRow{static_cast<int>(st.log_rows.size()), rms_stage, st.lambda, pd, pm, vc_dlog});
        if (rms_stage <= stop_rms) break;
        if (eval_data(*sess, full_m, true, st.huber_delta, empty_mask, pd, raw_g, res, iw, pred, error) != 0) break;
        raw_g_fresh = !is_sub_stage;
        for (size_t i = 0; i < ne; ++i) gd[i] = raw_g[static_cast<size_t>(cur_e.full_idx[i])];
        eval_v4_model(*setup.ps_lvl, setup.H_base, setup.w_tri, setup.sy_tri, h2_scale, h2_tau,
                      m_cur, cur_e.prior, pm, gm, H_cur, true);
      } else {
        Vector rg_u, rs_u, iw_u;
        std::vector<Prediction> pr_u;
        double pd_u = 0.0;
        if (eval_data(*sess, full_m, false, st.huber_delta, empty_mask, pd_u, rg_u, rs_u, iw_u, pr_u, error) != 0) break;
      }
    }
  }
}

void run_amr_level_stages(
    int lvl, const AmrLevelSetup& setup, const std::vector<FreqStage>& stages,
    const Control& control, const std::string& lib_path,
    const std::vector<Datum>& data, const std::vector<double>& freqs,
    const std::vector<size_t>& freq_index,
    double max_freq_hz, double rms_target, double lambda_min,
    double log_min, double log_max, double h2_scale, double h2_tau,
    int vcycle_depth, const std::chrono::steady_clock::time_point& t0,
    const std::vector<LevelCtx>& level_stack,
    const ForwardMesh& cur_mesh, const EarthMeshData& cur_e,
    std::unique_ptr<HP3DataSession>& sess, bool& sess_is_full,
    Vector& m_cur, Vector& full_m, double& pd, double& pm,
    Vector& raw_g, Vector& res, Vector& iw, Vector& gm,
    std::vector<Prediction>& pred, ModelHessian& H_cur,
    bool& raw_g_fresh, bool& level_ran_vc, double& level_max_vc_rel,
    AmrRunState& st) {
  for (size_t sidx = 0; sidx < stages.size(); ++sidx) {
    run_single_amr_stage(
        lvl, sidx, stages[sidx], setup, control, lib_path,
        data, freqs, freq_index, max_freq_hz, rms_target, lambda_min,
        log_min, log_max, h2_scale, h2_tau, vcycle_depth, t0, level_stack,
        cur_mesh, cur_e, sess, sess_is_full, m_cur, full_m, pd, pm,
        raw_g, res, iw, gm, pred, H_cur, raw_g_fresh, level_ran_vc, level_max_vc_rel, st);
  }
}

enum class AmrRefineDecision { Stop, DataDriven, ModelRes };

AmrRefineDecision evaluate_amr_level_stopping(
    int lvl, const AmrLevelSetup& setup, const Control& control,
    const std::vector<Datum>& data, const std::vector<double>& freqs,
    const std::vector<size_t>& freq_index,
    double max_freq_hz, double rms_target, double h2_scale, double h2_tau,
    size_t model_res_vert_cap, double dm_thresh,
    const ForwardMesh& cur_mesh, const EarthMeshData& cur_e,
    const Vector& s_cur, const Vector& m_cur, const Vector& full_m, double pd,
    std::unique_ptr<HP3DataSession>& sess, bool& sess_is_full,
    bool& raw_g_fresh, Vector& raw_g, Vector& res,
    const Vector& iw, const std::vector<Prediction>& pred,
    AmrRunState& st) {
  std::string error;
  if (!sess_is_full || pred.empty()) {
    if (!sess_is_full && sess) {
      if (lvl == 0 && !env_flag_enabled("PSMT2D_SKIP_COARSE")) {
        st.coarse_fwd += sess->full_forward_calls();
        st.coarse_adj += sess->adjoint_calls();
        st.coarse_jvp += sess->jvp_calls();
      } else {
        st.total_fwd += sess->full_forward_calls();
        st.total_adj += sess->adjoint_calls();
        st.total_jvp += sess->jvp_calls();
      }
      sess.reset();
    }
    if (!sess) {
      sess = std::make_unique<HP3DataSession>(cur_mesh, data, freqs, setup.req);
      sess_is_full = true;
    }
    if (eval_data(*sess, full_m, setup.can_refine_further, st.huber_delta, Vector(),
                  st.phi_d_f, raw_g, res, st.accepted_irls, st.accepted_pred, error) != 0) {
      throw std::runtime_error("AMR full-band check failed: " + error);
    }
    raw_g_fresh = setup.can_refine_further;
  } else {
    st.phi_d_f = pd;
    st.accepted_irls = iw;
    st.accepted_pred = pred;
  }
  {
    Vector gm_u;
    ModelHessian H_u;
    eval_v4_model(*setup.ps_lvl, setup.H_base, setup.w_tri, setup.sy_tri, h2_scale, h2_tau,
                  m_cur, cur_e.prior, st.phi_m_f, gm_u, H_u, false);
  }
  st.rms_f = std::sqrt(st.phi_d_f / static_cast<double>(data.size()));

  const double eff_rms_target = huber_effective_rms_target(rms_target, st.huber_delta);

  {
    ForwardMesh snap = cur_mesh;
    for (size_t i = 0; i < cur_e.full_idx.size(); ++i) {
      snap.rho[static_cast<size_t>(cur_e.full_idx[i])] = std::pow(10.0, m_cur[i]);
    }
    std::string werr;
    const std::string snap_path = control.output_dir + "/level" + std::to_string(lvl) + ".mesh";
    if (!write_mesh(snap_path, snap, werr)) {
      std::fprintf(stderr, "amr_warn failed to write snapshot %s: %s\n", snap_path.c_str(), werr.c_str());
      std::fflush(stderr);
    }
  }

  const double bb_thresh = (setup.kappa > 1.0) ? 1.35 : 1.15;
  if (setup.is_full_band_lvl && setup.can_refine_further && !st.hit_noise_floor &&
      st.rms_f > bb_thresh * eff_rms_target && (st.lambda * st.phi_m_f < 0.002 * st.phi_d_f)) {
    double rms_resolved = 0.0;
    if (compute_resolved_band_rms(res, freqs, freq_index, st.rho_bg, setup.h_surf, st.huber_delta, rms_resolved) &&
        rms_resolved > bb_thresh * eff_rms_target) {
      st.hit_noise_floor = true;
      std::fprintf(stderr, "amr_l%d_broadband_floor rms_full %.4f rms_res %.4f lam_ratio %.2e -> stop refine\n",
                   lvl, st.rms_f, rms_resolved, (st.lambda * st.phi_m_f) / std::max(1.0, st.phi_d_f));
      std::fflush(stderr);
    }
  }

  if (setup.is_full_band_lvl && st.prev_was_full_band && setup.can_refine_further && !st.hit_noise_floor &&
      st.rms_f > eff_rms_target && (setup.h_surf <= 0.65 * setup.delta_min_lvl) &&
      (st.prev_full_band_rms - st.rms_f) < 0.01 * st.prev_full_band_rms) {
    const double kappa_local_lvl =
        compute_local_surface_kappa(cur_mesh, cur_e, m_cur, setup.h_surf, max_freq_hz, st.rho_bg);
    if (kappa_local_lvl <= 1.25) {
      st.hit_noise_floor = true;
      std::fprintf(stderr, "amr_l%d_mesh_converged rms %.4f prev_fb_rms %.4f kappa %.2f kappa_loc %.2f -> stop refine\n",
                   lvl, st.rms_f, st.prev_full_band_rms, setup.kappa, kappa_local_lvl);
      std::fflush(stderr);
    }
  }
  const double coarse_stop = parse_env_double("PSMT2D_AMR_COARSE_STOP", 1.10, 1.0, 1.5);
  const bool can_refine_model_res =
      (setup.can_refine_further || (!st.amr_levels_explicit && lvl == st.max_amr_levels && st.max_amr_levels < 4)) &&
      (cur_e.full_idx.size() < model_res_vert_cap) && (st.model_res_levels_done < 3);
  const bool coarse_early_handoff =
      (coarse_stop > 1.0) && (lvl <= 1) && !st.in_model_res_mode && !st.hit_noise_floor &&
      (st.rms_f <= coarse_stop * eff_rms_target) && can_refine_model_res;
  if (coarse_early_handoff) {
    const AmrModelResStats mres = compute_amr_model_resolution(cur_mesh, cur_e, m_cur, s_cur, dm_thresh);
    if (mres.n_coarse_jump_tris >= 8 && mres.dm_p98 > dm_thresh) {
      std::fprintf(stderr,
                   "amr_coarse_handoff L%d rms %.4f dm_p98 %.3f coarse_tris %zu/%zu verts %zu/%zu -> ModelRes\n",
                   lvl, st.rms_f, mres.dm_p98, mres.n_coarse_jump_tris,
                   mres.n_illuminated_tris, cur_e.full_idx.size(), model_res_vert_cap);
      std::fflush(stderr);
      return AmrRefineDecision::ModelRes;
    }
  }
  if (setup.can_refine_further && !st.hit_noise_floor && (st.rms_f > eff_rms_target)) {
    return AmrRefineDecision::DataDriven;
  }
  const bool near_target_for_res =
      (!st.hit_noise_floor && st.rms_f <= eff_rms_target) ||
      (st.hit_noise_floor && st.rms_f <= 1.05 * eff_rms_target);
  if (can_refine_model_res && near_target_for_res) {
    const AmrModelResStats mres = compute_amr_model_resolution(cur_mesh, cur_e, m_cur, s_cur, dm_thresh);
    if (mres.n_coarse_jump_tris >= 8 && mres.dm_p98 > dm_thresh) {
      if (lvl == st.max_amr_levels && !st.amr_levels_explicit && st.max_amr_levels < 4) {
        ++st.max_amr_levels;
      }
      std::fprintf(stderr,
                   "amr_model_res L%d dm_max %.3f dm_p98 %.3f coarse_tris %zu/%zu verts %zu/%zu -> refine\n",
                   lvl, mres.dm_max, mres.dm_p98, mres.n_coarse_jump_tris,
                   mres.n_illuminated_tris, cur_e.full_idx.size(), model_res_vert_cap);
      std::fflush(stderr);
      return AmrRefineDecision::ModelRes;
    }
  }
  return AmrRefineDecision::Stop;
}

}  // namespace

int invert_amr_mgopt(const Control& control, const std::string& lib_path, InvertStatus& status) {
  status = InvertStatus();
  if (lib_path.empty()) {
    status.code = 2;
    status.message = "Missing forward library path (INV2D_MT2D_LIB)";
    return 2;
  }
  const auto t0 = std::chrono::steady_clock::now();
  auto elapsed = [&]() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };

  if (!(control.rho_min > 0.0) || !(control.rho_max > control.rho_min) ||
      !std::isfinite(control.rho_min) || !std::isfinite(control.rho_max)) {
    status.code = 1;
    status.message = "Invalid resistivity bounds (require 0 < rho_min < rho_max)";
    return 1;
  }
  std::string error;
  const std::vector<Datum> data = read_modem_list(control.data_path, error);
  if (!error.empty()) { status.code = 1; status.message = error; return 1; }
  if (data.empty()) { status.code = 1; status.message = "Observation data file contains no valid data records"; return 1; }
  const std::vector<double> freqs = frequencies_of(data);
  if (freqs.empty()) { status.code = 1; status.message = "Observation data contains no valid frequencies"; return 1; }

  ForwardMesh cur_mesh;
  std::vector<std::pair<double, double>> stations;
  bool used_auto_l0 = false;
  const int init_rc = init_amr_l0_mesh_and_stations(control, data, freqs, cur_mesh, stations, used_auto_l0, status);
  if (init_rc != 0) return init_rc;

  Vector station_x;
  station_x.reserve(stations.size());
  for (const auto& p : stations) station_x.push_back(p.first);
  const SurveyStatus survey = check_survey(data, station_x);
  if (!survey.ok) { status.code = 1; status.message = survey.reason; return 1; }

  if (!ensure_dir(control.output_dir) || !ensure_dir(control.output_dir + "/work_amr")) {
    status.code = 2;
    status.message = "Failed to create AMR output directories";
    return 2;
  }

  PSSurveyDomain ps_survey_domain;
  for (const auto& p : stations) {
    ps_survey_domain.survey_x.push_back(p.first);
    ps_survey_domain.survey_z.push_back(p.second);
  }
  const bool use_survey_domain =
      !(control.regularization_domain_explicit && control.regularization_domain == "global");
  const PSSurveyDomain* ps_dom_ptr = use_survey_domain ? &ps_survey_domain : nullptr;
  std::vector<size_t> freq_index(data.size(), 0);
  for (size_t i = 0; i < data.size(); ++i) {
    auto it = std::lower_bound(freqs.begin(), freqs.end(), data[i].freq_hz);
    freq_index[i] = static_cast<size_t>(it - freqs.begin());
  }
  const double max_freq_hz = freqs.empty() ? 0.0 : freqs.back();
  const double log_min = std::log10(control.rho_min);
  const double log_max = std::log10(control.rho_max);
  const double rms_target =
      (std::isfinite(control.rms_target) && control.rms_target > 0.0) ? control.rms_target : 1.0;
  const double lambda_min = control.lambda_min_explicit ? control.lambda_min : 1.0e-5;
  const int max_outer = control.max_iter_explicit ? control.max_iter : 35;
  const double h2_scale = parse_env_double("PSMT2D_AMR_H2", 0.0, 0.0, 1.0e-1);
  const double h2_tau = parse_env_double("PSMT2D_AMR_H2_TAU", 50.0, 0.0, 1000.0);
  const size_t max_earth_verts = std::max<size_t>(6500, 200 * stations.size());
  const int env_res_cap = parse_env_int("PSMT2D_AMR_RES_CAP", 0, 0, 12000);
  const size_t model_res_vert_cap = (env_res_cap > 0)
      ? std::min(max_earth_verts, std::max<size_t>(static_cast<size_t>(env_res_cap), 100 * stations.size()))
      : std::min(max_earth_verts, std::max<size_t>(3200, 95 * stations.size()));
  const double dm_thresh = parse_env_double("PSMT2D_AMR_DM_THRESH", 0.30, 0.05, 2.0);
  const int vcycle_depth = parse_env_int("PSMT2D_AMR_VCYCLE_DEPTH", 0, 0, 16);
  const int het_sens_mode = parse_env_int("PSMT2D_AMR_HET_SENS", 0, 0, 3);
  const int n_sens_probes = parse_env_int("PSMT2D_AMR_SENS_PROBES", 24, 4, 64);

  AmrRunState st;
  st.lambda = control.lambda0;
  st.lambda_init = control.lambda0;
  st.huber_delta = (control.huber_delta > 0.0 && std::isfinite(control.huber_delta)) ? control.huber_delta : 0.0;
  st.allow_auto_huber = !(st.huber_delta > 0.0) && !env_flag_enabled("PSMT2D_AMR_NO_AUTO_HUBER");
  st.auto_huber_max_out_frac = parse_env_double("PSMT2D_AMR_OUTLIER_MAX_FRAC", 0.12, 0.05, 0.30);
  const bool skip_coarse = env_flag_enabled("PSMT2D_SKIP_COARSE");
  if (skip_coarse) {
    st.max_amr_levels = 0;
    st.amr_levels_explicit = true;
  } else {
    st.max_amr_levels = parse_env_int("PSMT2D_AMR_LEVELS", 3, 0, 6, &st.amr_levels_explicit);
  }

  EarthMeshData cur_e = extract_earth(cur_mesh);
  if (cur_e.full_idx.size() < 3) {
    status.code = 2;
    status.message = "Initial AMR mesh contains fewer than 3 earth vertices";
    return 2;
  }
  Vector m_cur = cur_e.prior;
  if (load_amr_reference_prior(control, cur_mesh, used_auto_l0, log_min, log_max, cur_e, m_cur, status) != 0) {
    return 2;
  }

  Vector s_cur;
  std::vector<LevelCtx> level_stack;
  int final_level = 0;

  try {
    for (int lvl = 0; lvl <= st.max_amr_levels; ++lvl) {
      final_level = lvl;
      std::unique_ptr<HP3DataSession> sess;
      bool sess_is_full = false;
      AmrLevelSetup setup = prepare_amr_level_context(
          lvl, control, lib_path, data, freqs, stations, ps_dom_ptr, survey.length_m,
          max_freq_hz, rms_target, log_min, log_max, h2_scale, h2_tau, max_earth_verts,
          het_sens_mode, n_sens_probes, t0, level_stack, cur_mesh, cur_e, m_cur, s_cur,
          sess, sess_is_full, st);

      const std::vector<FreqStage> stages = build_amr_level_stages(
          lvl, setup.is_full_band_lvl, setup.can_refine_further, st.in_model_res_mode,
          max_outer, st.rho_bg, cur_mesh, data, freqs, freq_index);

      bool level_ran_vc = false;
      double level_max_vc_rel = 0.0;
      bool raw_g_fresh = false;
      Vector full_m = build_full_log10(cur_mesh, cur_e.full_idx, m_cur);
      double pd = 0.0, pm = 0.0;
      Vector raw_g, res, iw, gm;
      std::vector<Prediction> pred;
      ModelHessian H_cur;

      const int steps_before_lvl = st.global_step;
      run_amr_level_stages(
          lvl, setup, stages, control, lib_path, data, freqs, freq_index,
          max_freq_hz, rms_target, lambda_min, log_min, log_max, h2_scale, h2_tau,
          vcycle_depth, t0, level_stack, cur_mesh, cur_e, sess, sess_is_full,
          m_cur, full_m, pd, pm, raw_g, res, iw, gm, pred, H_cur,
          raw_g_fresh, level_ran_vc, level_max_vc_rel, st);
      st.prev_level_steps = st.global_step - steps_before_lvl;

      const AmrRefineDecision decision = evaluate_amr_level_stopping(
          lvl, setup, control, data, freqs, freq_index, max_freq_hz, rms_target,
          h2_scale, h2_tau, model_res_vert_cap, dm_thresh,
          cur_mesh, cur_e, s_cur, m_cur, full_m, pd, sess, sess_is_full,
          raw_g_fresh, raw_g, res, iw, pred, st);

      const double eff_rms_target = huber_effective_rms_target(rms_target, st.huber_delta);
      const bool morozov_v2 = (parse_env_int("PSMT2D_AMR_MOROZOV_V2", 1, 0, 1) != 0);
      const bool allow_final_relax = !morozov_v2 || (st.rms_f > 1.00 * eff_rms_target);
      if ((decision == AmrRefineDecision::Stop) && sess && st.in_model_res_mode &&
          allow_final_relax && st.rms_f <= 1.05 * eff_rms_target) {
        const size_t ne_fin = cur_e.full_idx.size();
        Vector gd_fin(ne_fin);
        for (int rstep = 1; rstep <= 2; ++rstep) {
          if (!raw_g_fresh || raw_g.size() < cur_mesh.y.size() || res.size() != data.size()) {
            if (eval_data(*sess, full_m, true, st.huber_delta, Vector(),
                          st.phi_d_f, raw_g, res, st.accepted_irls, st.accepted_pred, error) != 0) {
              break;
            }
            raw_g_fresh = true;
            st.rms_f = std::sqrt(st.phi_d_f / static_cast<double>(data.size()));
          }
          for (size_t i = 0; i < ne_fin; ++i) gd_fin[i] = raw_g[static_cast<size_t>(cur_e.full_idx[i])];
          eval_v4_model(*setup.ps_lvl, setup.H_base, setup.w_tri, setup.sy_tri, h2_scale, h2_tau,
                        m_cur, cur_e.prior, st.phi_m_f, gm, H_cur, true);
          ++st.global_step;
          double rel_r = 0.0;
          bool nf_r = false;
          const bool acc_r = run_stage_gncg_step(
              setup, *sess, cur_mesh, cur_e, freqs, freq_index, data.size(), false,
              log_min, log_max, h2_scale, h2_tau, m_cur, full_m, st.phi_d_f, st.phi_m_f, st.rms_f,
              gd_fin, gm, H_cur, res, st.accepted_irls, st.accepted_pred, raw_g_fresh, rel_r, st, nf_r);
          std::fprintf(stderr, "amr_final_relax %d acc %d rms %.5f phi_m %.5g lam %.4g rel %.2e t %.1fs\n",
                       rstep, acc_r ? 1 : 0, st.rms_f, st.phi_m_f, st.lambda, rel_r, elapsed());
          std::fflush(stderr);
          if (!acc_r || nf_r || rel_r < 0.015) break;
        }
      }
      const bool need_final_polish =
          (decision == AmrRefineDecision::Stop) && sess &&
          ((st.in_model_res_mode && st.rms_f <= 1.05 * eff_rms_target) ||
           (!st.in_model_res_mode && st.rms_f < 0.98 * eff_rms_target));
      if (need_final_polish) {
        const bool final_level_kkt = st.in_model_res_mode && (st.prev_level_steps == 0);
        run_morozov_polish(*sess, cur_mesh, cur_e, *setup.ps_lvl, setup.H_base, setup.w_tri, setup.sy_tri,
                           data, freqs, freq_index, st.huber_delta, eff_rms_target,
                           h2_scale, h2_tau, log_min, log_max, st.use_sel_jvp, t0,
                           st.global_step, st.lambda, m_cur, full_m, st.phi_d_f, st.phi_m_f, st.rms_f,
                           raw_g_fresh, raw_g, res, st.accepted_irls, st.accepted_pred, gm, H_cur,
                           st.log_rows, /*model_res_polish=*/st.in_model_res_mode, final_level_kkt);
        raw_g_fresh = false;
      }


      Vector rho_dwr_vert;
      std::vector<double> station_active_fmax;
      if (decision == AmrRefineDecision::DataDriven) {
        compute_dwr_and_station_fmax(sess.get(), cur_mesh, cur_e, full_m, s_cur, setup.s_ref_lvl,
                                     data, freqs, freq_index, st.huber_delta, rms_target,
                                     raw_g_fresh, raw_g, res, rho_dwr_vert, station_active_fmax);
      }

      if (sess) {
        if (lvl == 0 && !skip_coarse) {
          st.coarse_fwd += sess->full_forward_calls();
          st.coarse_adj += sess->adjoint_calls();
          st.coarse_jvp += sess->jvp_calls();
        } else {
          st.total_fwd += sess->full_forward_calls();
          st.total_adj += sess->adjoint_calls();
          st.total_jvp += sess->jvp_calls();
        }
        sess.reset();
      }

      if (decision == AmrRefineDecision::Stop) break;

      const bool model_res_only = (decision == AmrRefineDecision::ModelRes);
      if (model_res_only) {
        st.in_model_res_mode = true;
        ++st.model_res_levels_done;
      }
      advance_amr_mesh_level(
          lvl, setup.is_full_band_lvl, setup.has_multigrid, level_ran_vc, level_max_vc_rel,
          max_freq_hz, st.rho_bg, log_min, log_max, st.rms_f, elapsed(),
          model_res_only, dm_thresh, model_res_vert_cap, rho_dwr_vert, station_active_fmax,
          setup.ps_lvl, setup.w_tri, setup.sy_tri, setup.H_base, setup.pull_c2f, setup.pull_f2c, level_stack,
          st.prev_was_full_band, st.prev_full_band_rms, st.prev_level_vc_rel,
          cur_mesh, cur_e, m_cur, s_cur);
    }

    return write_amr_final_outputs(
        control, data, cur_e, m_cur, st.accepted_pred, st.log_rows,
        final_level, rms_target, st.huber_delta, st.rms_f, st.phi_d_f, st.phi_m_f, st.lambda,
        st.max_transpose_rel, st.kappa_final, st.h_surf_final, max_freq_hz, st.rho_bg,
        st.hit_noise_floor, st.hit_lambda_min,
        st.total_fwd, st.total_adj, st.total_jvp, st.coarse_fwd, st.coarse_adj, st.coarse_jvp,
        elapsed(), cur_mesh, status);
  } catch (const std::exception& ex) {
    status.code = 2;
    status.message = ex.what();
    return 2;
  }
}

}  // namespace inv2d
