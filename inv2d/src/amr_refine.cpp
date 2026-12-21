// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/amr_refine.hpp"
#include "inv2d/gradient.hpp"
#include "inv2d/misfit.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace inv2d {
namespace {

double get_amr_res_sgate_floor() {
  const char* raw = std::getenv("PSMT2D_AMR_RES_SGATE");
  if (!raw || raw[0] == '\0') return 0.20;
  char* endp = nullptr;
  const double v = std::strtod(raw, &endp);
  if (endp == raw || !std::isfinite(v) || v < 0.0) return 0.20;
  return std::min(0.9, v);
}

uint64_t edge_key(int a, int b) {
  const uint32_t lo = static_cast<uint32_t>(std::min(a, b));
  const uint32_t hi = static_cast<uint32_t>(std::max(a, b));
  return (static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi);
}

double edge_len2(const ForwardMesh& mesh, int a, int b) {
  const double dy = mesh.y[static_cast<size_t>(b)] - mesh.y[static_cast<size_t>(a)];
  const double dz = mesh.z[static_cast<size_t>(b)] - mesh.z[static_cast<size_t>(a)];
  return dy * dy + dz * dz;
}

// Returns local edge index k in {0, 1, 2} corresponding to longest edge (v[k], v[(k+1)%3]).
// Tie-breaks deterministically by canonical vertex pair so adjacent triangles sharing an
// equal-length edge always agree on the same longest edge.
int longest_edge_local(const ForwardMesh& mesh, const int v[3]) {
  int best = 0;
  double best_l2 = edge_len2(mesh, v[0], v[1]);
  uint64_t best_k = edge_key(v[0], v[1]);
  for (int e = 1; e < 3; ++e) {
    const double l2 = edge_len2(mesh, v[e], v[(e + 1) % 3]);
    const uint64_t ek = edge_key(v[e], v[(e + 1) % 3]);
    if (l2 > best_l2 * (1.0 + 1e-12) || (std::abs(l2 - best_l2) <= 1e-12 * std::max(1.0, best_l2) && ek > best_k)) {
      best = e;
      best_l2 = l2;
      best_k = ek;
    }
  }
  return best;
}

struct AmrStaInfo {
  double y = 0.0;
  double z = 0.0;
  double active_fmax = 0.0;
};

struct AmrTriScore {
  size_t full_t = 0;
  double eta2 = 0.0;
  double res_score = 0.0;
  double dm_tri = 0.0;
  double area = 0.0;
  double s_gate = 1.0;
  bool skin_mark = false;
};

double eval_amr_surface_z(const std::vector<AmrStaInfo>& sts, double yc) {
  if (sts.empty()) return 0.0;
  if (yc <= sts.front().y) return sts.front().z;
  if (yc >= sts.back().y) return sts.back().z;
  auto it = std::upper_bound(
      sts.begin(), sts.end(), yc,
      [](double val, const AmrStaInfo& p) { return val < p.y; });
  const size_t idx = static_cast<size_t>(it - sts.begin());
  if (idx == 0) return sts.front().z;
  if (idx >= sts.size()) return sts.back().z;
  const double dy = sts[idx].y - sts[idx - 1].y;
  const double f = (dy > 1e-12) ? ((yc - sts[idx - 1].y) / dy) : 0.0;
  return sts[idx - 1].z + f * (sts[idx].z - sts[idx - 1].z);
}

// Parameter-free, mesh-independent measure median: int_{f <= f_ref} f dA = 0.5 * int_Omega f dA.
double compute_measure_median(const ForwardMesh& mesh,
                              const mgopt_detail::EarthMeshData& earth_data,
                              const std::vector<double>& field) {
  if (field.empty()) return 1.0;
  double f_max = 0.0;
  for (double v : field) f_max = std::max(f_max, v);
  if (!(f_max > 0.0)) return 1.0;
  const size_t n_full_tri = mesh.attr.size();
  std::vector<std::pair<double, double>> fm;
  fm.reserve(n_full_tri);
  double total_mass = 0.0;
  for (size_t t = 0; t < n_full_tri; ++t) {
    if (mesh.attr[t] < 0) continue;
    const int fa = mesh.tri[3 * t], fb = mesh.tri[3 * t + 1], fc = mesh.tri[3 * t + 2];
    const int ea = earth_data.remap[static_cast<size_t>(fa)];
    const int eb = earth_data.remap[static_cast<size_t>(fb)];
    const int ec = earth_data.remap[static_cast<size_t>(fc)];
    if (ea < 0 || eb < 0 || ec < 0) continue;
    const double ya = mesh.y[static_cast<size_t>(fa)], za = mesh.z[static_cast<size_t>(fa)];
    const double yb = mesh.y[static_cast<size_t>(fb)], zb = mesh.z[static_cast<size_t>(fb)];
    const double yc = mesh.y[static_cast<size_t>(fc)], zc = mesh.z[static_cast<size_t>(fc)];
    const double area = 0.5 * std::abs((yb - ya) * (zc - za) - (zb - za) * (yc - ya));
    const double fv = (field[static_cast<size_t>(ea)] + field[static_cast<size_t>(eb)] +
                       field[static_cast<size_t>(ec)]) / 3.0;
    const double mass = fv * area;
    if (fv > 0.0 && mass > 0.0) {
      fm.emplace_back(fv, mass);
      total_mass += mass;
    }
  }
  if (fm.empty() || !(total_mass > 0.0)) return f_max;
  std::sort(fm.begin(), fm.end(),
            [](const std::pair<double, double>& x, const std::pair<double, double>& y) {
              return x.first < y.first;
            });
  double cum = 0.0;
  for (const auto& p : fm) {
    cum += p.second;
    if (cum >= 0.5 * total_mass) return p.first;
  }
  return fm.back().first;
}

std::vector<AmrTriScore> score_earth_triangles_for_amr(
    const ForwardMesh& mesh,
    const mgopt_detail::EarthMeshData& earth_data,
    const std::vector<double>& m_earth,
    const std::vector<double>& s_vert,
    const std::vector<double>& rho_dwr_vert,
    const std::vector<AmrStaInfo>& sts,
    double rho_bg) {
  std::vector<double> gy, gz;
  vertex_gradients(earth_data.earth, m_earth, gy, gz);

  const double y_lo = sts.empty() ? -1e30 : sts.front().y;
  const double y_hi = sts.empty() ? 1e30 : sts.back().y;
  const double survey_len = std::max(1.0, y_hi - y_lo);
  const double s_ref_core = compute_measure_median(mesh, earth_data, s_vert);
  const bool has_dwr = (rho_dwr_vert.size() == m_earth.size());
  const double dwr_ref = has_dwr ? compute_measure_median(mesh, earth_data, rho_dwr_vert) : 1.0;
  const double res_sgate_floor = get_amr_res_sgate_floor();
  const double log_bg = std::log10(std::max(1.0e-4, rho_bg));

  const size_t n_full_tri = mesh.attr.size();
  std::vector<AmrTriScore> earth_scores;
  earth_scores.reserve(n_full_tri);

  for (size_t t = 0; t < n_full_tri; ++t) {
    if (mesh.attr[t] < 0) continue;
    const int fa = mesh.tri[3 * t], fb = mesh.tri[3 * t + 1], fc = mesh.tri[3 * t + 2];
    const int ea = earth_data.remap[static_cast<size_t>(fa)];
    const int eb = earth_data.remap[static_cast<size_t>(fb)];
    const int ec = earth_data.remap[static_cast<size_t>(fc)];
    if (ea < 0 || eb < 0 || ec < 0) continue;

    const double ya = mesh.y[static_cast<size_t>(fa)], za = mesh.z[static_cast<size_t>(fa)];
    const double yb = mesh.y[static_cast<size_t>(fb)], zb = mesh.z[static_cast<size_t>(fb)];
    const double yc = mesh.y[static_cast<size_t>(fc)], zc = mesh.z[static_cast<size_t>(fc)];
    const double area = 0.5 * std::abs((yb - ya) * (zc - za) - (zb - za) * (yc - ya));
    const double y_mid = (ya + yb + yc) / 3.0;
    const double z_mid = (za + zb + zc) / 3.0;

    const double gya = gy[static_cast<size_t>(ea)], gza = gz[static_cast<size_t>(ea)];
    const double gyb = gy[static_cast<size_t>(eb)], gzb = gz[static_cast<size_t>(eb)];
    const double gyc = gy[static_cast<size_t>(ec)], gzc = gz[static_cast<size_t>(ec)];
    const double gy_m = (gya + gyb + gyc) / 3.0;
    const double gz_m = (gza + gzb + gzc) / 3.0;
    const double grad2 = gy_m * gy_m + gz_m * gz_m;
    const double curv_jump2 =
        ((gya - gy_m) * (gya - gy_m) + (gza - gz_m) * (gza - gz_m) +
         (gyb - gy_m) * (gyb - gy_m) + (gzb - gz_m) * (gzb - gz_m) +
         (gyc - gy_m) * (gyc - gy_m) + (gzc - gz_m) * (gzc - gz_m)) / 3.0;

    const double s_tri = s_vert.empty()
                             ? 1.0
                             : (s_vert[static_cast<size_t>(ea)] + s_vert[static_cast<size_t>(eb)] +
                                s_vert[static_cast<size_t>(ec)]) / 3.0;
    const double r_ill = s_tri / std::max(1.0e-30, 0.08 * s_ref_core);
    const double s_gate = s_vert.empty() ? 1.0 : ((r_ill * r_ill) / (1.0 + r_ill * r_ill));
    double dwr_boost = 1.0;
    if (has_dwr && dwr_ref > 0.0) {
      const double dwr_tri = (rho_dwr_vert[static_cast<size_t>(ea)] +
                              rho_dwr_vert[static_cast<size_t>(eb)] +
                              rho_dwr_vert[static_cast<size_t>(ec)]) / 3.0;
      dwr_boost = 0.8 + 0.8 * (dwr_tri / (dwr_tri + std::max(1.0e-30, dwr_ref)));
    }
    const double ma = m_earth[static_cast<size_t>(ea)];
    const double mb = m_earth[static_cast<size_t>(eb)];
    const double mc = m_earth[static_cast<size_t>(ec)];
    const double dm_tri = (std::isfinite(ma) && std::isfinite(mb) && std::isfinite(mc))
                              ? std::max({std::abs(ma - mb), std::abs(mb - mc), std::abs(mc - ma)})
                              : 0.0;
    const double m_tri_avg = (std::isfinite(ma) && std::isfinite(mb) && std::isfinite(mc))
                                 ? ((ma + mb + mc) / 3.0)
                                 : log_bg;

    const double eta2_raw = s_gate * dwr_boost * area * (curv_jump2 + 0.05 * grad2);
    const double eta2 = (std::isfinite(eta2_raw) && eta2_raw > 0.0) ? eta2_raw : 0.0;
    // Dimensionless H1 P1 interpolation error for ModelRes refinement. When PSMT2D_AMR_RES_SGATE > 0,
    // gate out unilluminated deep shadow zones and apply gentle sensitivity + resistive protection.
    double res_weight = 1.0;
    if (res_sgate_floor > 0.0) {
      if (s_gate < res_sgate_floor) {
        res_weight = 0.0;
      } else {
        const double res_boost = 1.0 + 1.5 * std::max(0.0, m_tri_avg - log_bg);
        res_weight = std::pow(s_gate, 0.45) * res_boost;
      }
    }
    const double res_raw = res_weight * area * (curv_jump2 + 0.15 * grad2);
    const double res_score = (std::isfinite(res_raw) && res_raw > 0.0) ? res_raw : 0.0;

    bool skin_mark = false;
    if (!sts.empty() && y_mid >= y_lo - 0.05 * survey_len && y_mid <= y_hi + 0.05 * survey_len) {
      auto it_s = std::lower_bound(
          sts.begin(), sts.end(), y_mid,
          [](const AmrStaInfo& p, double val) { return p.y < val; });
      const double depth = std::max(0.0, z_mid - eval_amr_surface_z(sts, y_mid));
      const double h_max = std::sqrt(std::max({edge_len2(mesh, fa, fb),
                                               edge_len2(mesh, fb, fc),
                                               edge_len2(mesh, fc, fa)}));
      const double m_tri_raw = (ma + mb + mc) / 3.0;
      const double m_tri = std::isfinite(m_tri_raw) ? std::max(-6.0, std::min(8.0, m_tri_raw)) : 2.0;
      const double rho_loc = std::pow(10.0, m_tri);
      auto check_station_skin = [&](const AmrStaInfo& st) -> bool {
        if (!std::isfinite(st.active_fmax) || !(st.active_fmax > 0.0)) return false;
        const double d_hor = std::abs(st.y - y_mid);
        const double delta_bg_s = 503.2921210448704 * std::sqrt(std::max(1e-4, rho_bg) / st.active_fmax);
        const double delta_loc = 503.2921210448704 * std::sqrt(std::max(1e-4, rho_loc) / st.active_fmax);
        const double d_scale = std::max(delta_bg_s, delta_loc);
        return (depth <= 1.2 * d_scale) && (h_max > 0.50 * delta_loc) &&
               (d_hor <= std::max(2.5 * d_scale, 0.75 * h_max));
      };
      if (it_s != sts.end() && check_station_skin(*it_s)) skin_mark = true;
      if (!skin_mark && it_s != sts.begin() && check_station_skin(*std::prev(it_s))) skin_mark = true;
    }

    earth_scores.push_back(AmrTriScore{t, eta2, res_score, dm_tri, area, s_gate, skin_mark});
  }
  return earth_scores;
}

void select_dorfler_and_skin_marks(std::vector<AmrTriScore>& earth_scores,
                                   double dorfler_theta, double max_mark_frac,
                                   std::vector<char>& marked_full,
                                   AmrMarkStats* stats) {
  std::sort(earth_scores.begin(), earth_scores.end(),
            [](const AmrTriScore& a, const AmrTriScore& b) {
              if (a.eta2 != b.eta2) return a.eta2 > b.eta2;
              return a.full_t < b.full_t;
            });

  if (earth_scores.empty() || !(max_mark_frac > 0.0)) {
    if (stats) {
      stats->n_earth_tris = earth_scores.size();
      stats->n_marked_dorfler = 0;
      stats->n_marked_skin = 0;
      stats->n_marked_total = 0;
    }
    return;
  }
  const double clamped_frac = std::min(1.0, max_mark_frac);
  const size_t max_mark = std::max<size_t>(
      1, static_cast<size_t>(std::ceil(clamped_frac * static_cast<double>(earth_scores.size()))));
  const size_t max_skin_mark = std::max<size_t>(1, max_mark / 2);

  size_t n_dorfler = 0, n_skin = 0, n_total = 0;
  for (const auto& ts : earth_scores) {
    if (n_skin >= max_skin_mark || n_total >= max_mark) break;
    if (ts.skin_mark) {
      marked_full[ts.full_t] = 1;
      ++n_skin;
      ++n_total;
    }
  }
  // Compute Dorfler bulk target strictly over non-skin-marked earth triangles so
  // shallow skin-depth marks cannot starve deep anomaly interior/boundary refinement.
  double rem_eta2 = 0.0;
  for (const auto& ts : earth_scores) {
    if (!marked_full[ts.full_t]) rem_eta2 += ts.eta2;
  }
  double cum_eta2 = 0.0;
  const double target_eta2 = std::max(0.0, std::min(1.0, dorfler_theta)) * rem_eta2;
  for (const auto& ts : earth_scores) {
    if (n_total >= max_mark) break;
    if (!marked_full[ts.full_t] && cum_eta2 < target_eta2 && ts.eta2 > 0.0) {
      marked_full[ts.full_t] = 1;
      cum_eta2 += ts.eta2;
      ++n_dorfler;
      ++n_total;
    }
  }
  if (stats) {
    stats->n_earth_tris = earth_scores.size();
    stats->n_marked_dorfler = n_dorfler;
    stats->n_marked_skin = n_skin;
    stats->n_marked_total = n_total;
  }
}

void select_model_res_marks(std::vector<AmrTriScore>& earth_scores,
                            double max_mark_frac, double dm_thresh,
                            std::vector<char>& marked_full,
                            AmrMarkStats* stats) {
  if (earth_scores.empty() || !(max_mark_frac > 0.0)) {
    if (stats) {
      stats->n_earth_tris = earth_scores.size();
      stats->n_marked_dorfler = 0;
      stats->n_marked_skin = 0;
      stats->n_marked_total = 0;
    }
    return;
  }
  const double clamped_frac = std::min(1.0, max_mark_frac);
  const size_t max_mark = std::max<size_t>(
      1, static_cast<size_t>(std::ceil(clamped_frac * static_cast<double>(earth_scores.size()))));
  const double dm_cut = 0.85 * std::max(0.05, dm_thresh);
  const double res_sgate_floor = get_amr_res_sgate_floor();

  // Pass 1: mark earth triangles with coarse P1 nodal jumps (dm_tri >= 0.85 * dm_thresh),
  // gating out unilluminated shadow zones when PSMT2D_AMR_RES_SGATE > 0.
  std::sort(earth_scores.begin(), earth_scores.end(),
            [res_sgate_floor](const AmrTriScore& a, const AmrTriScore& b) {
              const double da = (res_sgate_floor > 0.0) ? (a.dm_tri * std::sqrt(a.s_gate)) : a.dm_tri;
              const double db = (res_sgate_floor > 0.0) ? (b.dm_tri * std::sqrt(b.s_gate)) : b.dm_tri;
              if (da != db) return da > db;
              if (a.area != b.area) return a.area > b.area;
              return a.full_t < b.full_t;
            });
  size_t n_total = 0;
  for (const auto& ts : earth_scores) {
    if (n_total >= max_mark) break;
    if (res_sgate_floor > 0.0 && ts.s_gate < res_sgate_floor) continue;
    if (ts.dm_tri >= dm_cut) {
      marked_full[ts.full_t] = 1;
      ++n_total;
    }
  }

  // Pass 2: Dorfler bulk marking (theta = 0.65) on H1 interpolation error
  // over active model-variation triangles (dm_tri >= 0.03) so anomaly interiors
  // and corners refine smoothly alongside steep boundaries.
  std::sort(earth_scores.begin(), earth_scores.end(),
            [](const AmrTriScore& a, const AmrTriScore& b) {
              if (a.res_score != b.res_score) return a.res_score > b.res_score;
              if (a.area != b.area) return a.area > b.area;
              return a.full_t < b.full_t;
            });
  double total_active_res = 0.0, cum_res = 0.0;
  for (const auto& ts : earth_scores) {
    if (res_sgate_floor > 0.0 && ts.s_gate < res_sgate_floor) continue;
    if (ts.dm_tri >= 0.03 && ts.res_score > 0.0) {
      total_active_res += ts.res_score;
      if (marked_full[ts.full_t]) cum_res += ts.res_score;
    }
  }
  const double target_res = 0.65 * total_active_res;
  for (const auto& ts : earth_scores) {
    if (n_total >= max_mark || cum_res >= target_res) break;
    if (res_sgate_floor > 0.0 && ts.s_gate < res_sgate_floor) continue;
    if (!marked_full[ts.full_t] && ts.dm_tri >= 0.03 && ts.res_score > 0.0) {
      marked_full[ts.full_t] = 1;
      cum_res += ts.res_score;
      ++n_total;
    }
  }

  if (stats) {
    stats->n_earth_tris = earth_scores.size();
    stats->n_marked_dorfler = n_total;
    stats->n_marked_skin = 0;
    stats->n_marked_total = n_total;
  }
}

}  // namespace

AmrModelResStats compute_amr_model_resolution(
    const ForwardMesh& mesh,
    const mgopt_detail::EarthMeshData& earth_data,
    const std::vector<double>& m_earth,
    const std::vector<double>& s_vert,
    double dm_thresh) {
  AmrModelResStats out;
  const size_t n_full_tri = mesh.attr.size();
  if (n_full_tri == 0 || mesh.tri.size() != 3 * n_full_tri ||
      m_earth.size() != earth_data.earth.y.size() || earth_data.earth.y.size() < 3) {
    return out;
  }
  const double s_ref_core = compute_measure_median(mesh, earth_data, s_vert);
  const double res_sgate_floor = get_amr_res_sgate_floor();
  std::vector<double> dms;
  dms.reserve(n_full_tri);
  for (size_t t = 0; t < n_full_tri; ++t) {
    if (mesh.attr[t] < 0) continue;
    const int fa = mesh.tri[3 * t], fb = mesh.tri[3 * t + 1], fc = mesh.tri[3 * t + 2];
    const int ea = earth_data.remap[static_cast<size_t>(fa)];
    const int eb = earth_data.remap[static_cast<size_t>(fb)];
    const int ec = earth_data.remap[static_cast<size_t>(fc)];
    if (ea < 0 || eb < 0 || ec < 0) continue;
    const double ma = m_earth[static_cast<size_t>(ea)];
    const double mb = m_earth[static_cast<size_t>(eb)];
    const double mc = m_earth[static_cast<size_t>(ec)];
    if (!std::isfinite(ma) || !std::isfinite(mb) || !std::isfinite(mc)) continue;
    const double dm = std::max({std::abs(ma - mb), std::abs(mb - mc), std::abs(mc - ma)});
    const double s_tri = s_vert.empty()
                             ? 1.0
                             : (s_vert[static_cast<size_t>(ea)] + s_vert[static_cast<size_t>(eb)] +
                                s_vert[static_cast<size_t>(ec)]) / 3.0;
    const double r_ill = s_tri / std::max(1.0e-30, 0.08 * s_ref_core);
    const double s_gate = s_vert.empty() ? 1.0 : ((r_ill * r_ill) / (1.0 + r_ill * r_ill));
    if (res_sgate_floor > 0.0 && s_gate < res_sgate_floor) continue;
    if (s_gate < 1.0e-3 && dm < 0.05) continue;
    dms.push_back(dm);
    if (dm > out.dm_max) out.dm_max = dm;
    if (dm > dm_thresh) ++out.n_coarse_jump_tris;
  }
  out.n_illuminated_tris = dms.size();
  if (!dms.empty()) {
    std::sort(dms.begin(), dms.end());
    const size_t idx98 = std::min(dms.size() - 1,
                                  static_cast<size_t>(0.98 * static_cast<double>(dms.size() - 1)));
    out.dm_p98 = dms[idx98];
  }
  return out;
}

std::vector<char> mark_amr_triangles(
    const ForwardMesh& mesh,
    const mgopt_detail::EarthMeshData& earth_data,
    const std::vector<double>& m_earth,
    const std::vector<double>& s_vert,
    double max_freq_hz,
    double rho_bg,
    double dorfler_theta,
    double max_mark_frac,
    AmrMarkStats* stats,
    const std::vector<double>& rho_dwr_vert,
    const std::vector<double>& station_active_fmax,
    bool model_res_only,
    double dm_thresh) {
  const size_t n_full_tri = mesh.attr.size();
  std::vector<char> marked_full(n_full_tri, 0);
  if (n_full_tri == 0 || mesh.tri.size() != 3 * n_full_tri ||
      m_earth.size() != earth_data.earth.y.size() || earth_data.earth.y.size() < 3) {
    if (stats) *stats = AmrMarkStats{};
    return marked_full;
  }

  std::vector<AmrStaInfo> sts;
  if (!model_res_only) {
    sts.reserve(mesh.station.size());
    for (size_t si = 0; si < mesh.station.size(); ++si) {
      const int id = mesh.station[si];
      if (id >= 0 && static_cast<size_t>(id) < mesh.y.size()) {
        const double af = (si < station_active_fmax.size()) ? station_active_fmax[si] : max_freq_hz;
        sts.push_back(AmrStaInfo{mesh.y[static_cast<size_t>(id)], mesh.z[static_cast<size_t>(id)], af});
      }
    }
    std::sort(sts.begin(), sts.end(),
              [](const AmrStaInfo& a, const AmrStaInfo& b) { return a.y < b.y; });
  }

  std::vector<AmrTriScore> earth_scores =
      score_earth_triangles_for_amr(mesh, earth_data, m_earth, s_vert, rho_dwr_vert, sts, rho_bg);
  if (model_res_only) {
    select_model_res_marks(earth_scores, max_mark_frac, dm_thresh, marked_full, stats);
  } else {
    select_dorfler_and_skin_marks(earth_scores, dorfler_theta, max_mark_frac, marked_full, stats);
  }

  // 1-ring edge-neighbor dilation over illuminated earth triangles to prevent abrupt
  // coarse-to-fine sawtooth transitions inside anomalies and beneath station footprints.
  if (max_mark_frac > 0.0 && !earth_scores.empty()) {
    std::vector<double> tri_sgate(n_full_tri, 0.0);
    for (const auto& ts : earth_scores) tri_sgate[ts.full_t] = ts.s_gate;
    std::unordered_map<uint64_t, std::vector<size_t>> e2t;
    e2t.reserve(n_full_tri * 2);
    for (size_t t = 0; t < n_full_tri; ++t) {
      if (mesh.attr[t] < 0) continue;
      const int v[3] = {mesh.tri[3 * t], mesh.tri[3 * t + 1], mesh.tri[3 * t + 2]};
      for (int e = 0; e < 3; ++e) e2t[edge_key(v[e], v[(e + 1) % 3])].push_back(t);
    }
    const size_t dilate_cap = std::max<size_t>(
        1, static_cast<size_t>(std::ceil(std::min(0.65, max_mark_frac * 1.45) *
                                         static_cast<double>(earth_scores.size()))));
    size_t n_cur = 0;
    for (char c : marked_full) {
      if (c) ++n_cur;
    }
    std::vector<size_t> orig_marked;
    orig_marked.reserve(n_cur);
    for (size_t t = 0; t < n_full_tri; ++t) {
      if (marked_full[t]) orig_marked.push_back(t);
    }
    for (size_t t : orig_marked) {
      if (n_cur >= dilate_cap) break;
      const int v[3] = {mesh.tri[3 * t], mesh.tri[3 * t + 1], mesh.tri[3 * t + 2]};
      for (int e = 0; e < 3 && n_cur < dilate_cap; ++e) {
        auto it = e2t.find(edge_key(v[e], v[(e + 1) % 3]));
        if (it == e2t.end()) continue;
        for (size_t nb : it->second) {
          if (n_cur >= dilate_cap) break;
          if (!marked_full[nb] && mesh.attr[nb] >= 0 && tri_sgate[nb] >= 0.15) {
            marked_full[nb] = 1;
            ++n_cur;
          }
        }
      }
    }
    if (stats) stats->n_marked_total = n_cur;
  }
  return marked_full;
}

ForwardMesh refine_mesh_rivara_leb(
    const ForwardMesh& mesh,
    const std::vector<char>& marked_full_tri) {
  const size_t nt = mesh.attr.size();
  if (nt == 0 || marked_full_tri.size() != nt ||
      mesh.tri.size() != 3 * nt || mesh.y.size() != mesh.z.size() ||
      mesh.rho.size() != mesh.y.size()) {
    return mesh;
  }

  // Step 1: Validate vertex indices and mark longest edge of every initially marked triangle.
  const size_t nv = mesh.y.size();
  std::unordered_set<uint64_t> marked_edges;
  marked_edges.reserve(nt);
  std::vector<int> tri_le(nt, 0);
  for (size_t t = 0; t < nt; ++t) {
    const int v[3] = {mesh.tri[3 * t], mesh.tri[3 * t + 1], mesh.tri[3 * t + 2]};
    if (v[0] < 0 || v[1] < 0 || v[2] < 0 ||
        static_cast<size_t>(v[0]) >= nv || static_cast<size_t>(v[1]) >= nv || static_cast<size_t>(v[2]) >= nv) {
      return mesh;
    }
    for (int k = 0; k < 3; ++k) {
      if (!std::isfinite(mesh.y[static_cast<size_t>(v[k])]) ||
          !std::isfinite(mesh.z[static_cast<size_t>(v[k])])) {
        return mesh;
      }
    }
    const double det = (mesh.y[static_cast<size_t>(v[1])] - mesh.y[static_cast<size_t>(v[0])]) *
                           (mesh.z[static_cast<size_t>(v[2])] - mesh.z[static_cast<size_t>(v[0])]) -
                       (mesh.z[static_cast<size_t>(v[1])] - mesh.z[static_cast<size_t>(v[0])]) *
                           (mesh.y[static_cast<size_t>(v[2])] - mesh.y[static_cast<size_t>(v[0])]);
    if (!std::isfinite(det) || std::abs(det) <= 1e-18) {
      return mesh;
    }
    const int le = longest_edge_local(mesh, v);
    tri_le[t] = le;
    if (marked_full_tri[t]) {
      marked_edges.insert(edge_key(v[le], v[(le + 1) % 3]));
    }
  }
  if (marked_edges.empty()) return mesh;

  // Step 2: O(N_t) Rivara conforming closure via edge-to-triangle adjacency + BFS queue —
  // if any edge of triangle t is marked, its longest edge must also be marked.
  // Terminates in finite steps with guaranteed minimum-angle preservation and zero hanging nodes.
  std::unordered_map<uint64_t, std::vector<size_t>> edge_to_tris;
  edge_to_tris.reserve(nt * 2);
  for (size_t t = 0; t < nt; ++t) {
    const int v[3] = {mesh.tri[3 * t], mesh.tri[3 * t + 1], mesh.tri[3 * t + 2]};
    for (int e = 0; e < 3; ++e) {
      edge_to_tris[edge_key(v[e], v[(e + 1) % 3])].push_back(t);
    }
  }
  std::vector<uint64_t> queue;
  queue.reserve(nt);
  for (uint64_t ek : marked_edges) queue.push_back(ek);
  for (size_t head = 0; head < queue.size(); ++head) {
    auto it = edge_to_tris.find(queue[head]);
    if (it == edge_to_tris.end()) continue;
    for (size_t t : it->second) {
      const int v[3] = {mesh.tri[3 * t], mesh.tri[3 * t + 1], mesh.tri[3 * t + 2]};
      const int le = tri_le[t];
      const uint64_t ek_le = edge_key(v[le], v[(le + 1) % 3]);
      if (marked_edges.insert(ek_le).second) {
        queue.push_back(ek_le);
      }
    }
  }

  // Step 3: Allocate midpoint vertices for all marked edges (preserving original IDs & stations).
  ForwardMesh out;
  out.y = mesh.y;
  out.z = mesh.z;
  out.rho = mesh.rho;
  out.station = mesh.station;
  out.y.reserve(mesh.y.size() + marked_edges.size());
  out.z.reserve(mesh.z.size() + marked_edges.size());
  out.rho.reserve(mesh.rho.size() + marked_edges.size());

  // Identify earth vertices (including air-earth surface vertices) so that midpoints of
  // interior air edges (where at least one endpoint is strictly in the air layer) retain
  // exact air resistivity instead of geometric-mean contamination with earth resistivity.
  std::vector<char> is_earth_vert(mesh.y.size(), 0);
  for (size_t t = 0; t < nt; ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      const int vid = mesh.tri[3 * t + static_cast<size_t>(k)];
      if (vid >= 0 && static_cast<size_t>(vid) < is_earth_vert.size()) {
        is_earth_vert[static_cast<size_t>(vid)] = 1;
      }
    }
  }

  std::unordered_map<uint64_t, int> edge_mid;
  edge_mid.reserve(marked_edges.size() * 2);
  auto get_mid = [&](int a, int b) -> int {
    const uint64_t ek = edge_key(a, b);
    auto it = edge_mid.find(ek);
    if (it != edge_mid.end()) return it->second;
    const int id = static_cast<int>(out.y.size());
    out.y.push_back(0.5 * (mesh.y[static_cast<size_t>(a)] + mesh.y[static_cast<size_t>(b)]));
    out.z.push_back(0.5 * (mesh.z[static_cast<size_t>(a)] + mesh.z[static_cast<size_t>(b)]));
    const double ra = std::max(1e-6, mesh.rho[static_cast<size_t>(a)]);
    const double rb = std::max(1e-6, mesh.rho[static_cast<size_t>(b)]);
    const bool a_earth = is_earth_vert[static_cast<size_t>(a)] != 0;
    const bool b_earth = is_earth_vert[static_cast<size_t>(b)] != 0;
    const double rho_mid = (a_earth && b_earth)
                               ? std::sqrt(ra * rb)
                               : ((!a_earth && !b_earth) ? std::max(ra, rb) : (!a_earth ? ra : rb));
    out.rho.push_back(rho_mid);
    edge_mid.emplace(ek, id);
    return id;
  };

  // Step 4: Conforming 1-to-2, 1-to-3, or 1-to-4 longest-edge bisection.
  out.tri.reserve(mesh.tri.size() * 2);
  out.attr.reserve(nt * 2);
  auto push_tri = [&](int a, int b, int c, int attr) {
    // Ensure positive CCW orientation matching original convention.
    const double det = (out.y[static_cast<size_t>(b)] - out.y[static_cast<size_t>(a)]) *
                           (out.z[static_cast<size_t>(c)] - out.z[static_cast<size_t>(a)]) -
                       (out.z[static_cast<size_t>(b)] - out.z[static_cast<size_t>(a)]) *
                           (out.y[static_cast<size_t>(c)] - out.y[static_cast<size_t>(a)]);
    if (det >= 0.0) {
      out.tri.push_back(a);
      out.tri.push_back(b);
      out.tri.push_back(c);
    } else {
      out.tri.push_back(a);
      out.tri.push_back(c);
      out.tri.push_back(b);
    }
    out.attr.push_back(attr);
  };

  for (size_t t = 0; t < nt; ++t) {
    const int le = tri_le[t];
    // Cyclically rotate so (v0, v1) is the longest edge.
    const int v0 = mesh.tri[3 * t + static_cast<size_t>(le)];
    const int v1 = mesh.tri[3 * t + static_cast<size_t>((le + 1) % 3)];
    const int v2 = mesh.tri[3 * t + static_cast<size_t>((le + 2) % 3)];
    const int attr = mesh.attr[t];

    const bool m01_f = marked_edges.count(edge_key(v0, v1)) > 0;
    const bool m12_f = marked_edges.count(edge_key(v1, v2)) > 0;
    const bool m20_f = marked_edges.count(edge_key(v2, v0)) > 0;

    if (!m01_f) {
      push_tri(v0, v1, v2, attr);
      continue;
    }
    const int m01 = get_mid(v0, v1);
    if (!m12_f && !m20_f) {
      // 1-to-2 bisection
      push_tri(v0, m01, v2, attr);
      push_tri(m01, v1, v2, attr);
    } else if (m12_f && !m20_f) {
      // 1-to-3 bisection (longest + right)
      const int m12 = get_mid(v1, v2);
      push_tri(v0, m01, v2, attr);
      push_tri(m01, v1, m12, attr);
      push_tri(m01, m12, v2, attr);
    } else if (!m12_f && m20_f) {
      // 1-to-3 bisection (longest + left)
      const int m20 = get_mid(v2, v0);
      push_tri(v0, m01, m20, attr);
      push_tri(m01, v2, m20, attr);
      push_tri(m01, v1, v2, attr);
    } else {
      // 1-to-4 bisection (all 3 edges marked)
      const int m12 = get_mid(v1, v2);
      const int m20 = get_mid(v2, v0);
      push_tri(v0, m01, m20, attr);
      push_tri(m01, v2, m20, attr);
      push_tri(m01, v1, m12, attr);
      push_tri(m01, m12, v2, attr);
    }
  }
  return out;
}

double residual_mad_sigma(const std::vector<double>& res) {
  if (res.empty()) return 0.0;
  std::vector<double> ar;
  ar.reserve(res.size());
  for (double r : res) {
    if (std::isfinite(r)) ar.push_back(std::abs(r));
  }
  if (ar.empty()) return 0.0;
  const size_t mid = ar.size() / 2;
  std::nth_element(ar.begin(), ar.begin() + static_cast<std::ptrdiff_t>(mid), ar.end());
  return 1.4826 * ar[mid];
}

bool detect_heavy_tail_outliers(const std::vector<double>& res, double rms_target,
                                double& mad_out, double& rms_l2_out, double& out_frac_out,
                                double max_out_frac) {
  mad_out = 0.0;
  rms_l2_out = 0.0;
  out_frac_out = 0.0;
  if (res.size() < 30) return false;
  const double out_cap =
      (std::isfinite(max_out_frac) && max_out_frac >= 0.05) ? std::min(0.30, max_out_frac) : 0.12;
  mad_out = residual_mad_sigma(res);
  if (!(mad_out > 0.0) || mad_out > 6.0 * rms_target) return false;
  const double scale = std::max(rms_target, mad_out);
  double sum2 = 0.0;
  size_t n_fin = 0, n_out = 0;
  for (double r : res) {
    if (!std::isfinite(r)) continue;
    sum2 += r * r;
    ++n_fin;
    if (std::abs(r) > 5.0 * scale) ++n_out;
  }
  if (n_fin < 30) return false;
  rms_l2_out = std::sqrt(sum2 / static_cast<double>(n_fin));
  out_frac_out = static_cast<double>(n_out) / static_cast<double>(n_fin);
  return (rms_l2_out > 1.55 * scale) && (n_out >= 2) &&
         (out_frac_out >= 0.005) && (out_frac_out <= out_cap);
}

double huber_normal_expected_loss(double delta) {
  if (!(delta > 0.0) || !std::isfinite(delta)) return 1.0;
  if (delta >= 12.0) return 1.0;
  constexpr double kInvSqrt2 = 0.70710678118654752440;
  constexpr double kInvSqrt2Pi = 0.39894228040143267794;
  const double d_s2 = delta * kInvSqrt2;
  const double phi = kInvSqrt2Pi * std::exp(-0.5 * delta * delta);
  const double val = std::erf(d_s2) + 2.0 * delta * phi - delta * delta * std::erfc(d_s2);
  return std::max(0.0, std::min(1.0, val));
}

std::vector<double> project_box_gradient(const std::vector<double>& m,
                                         const std::vector<double>& g,
                                         double log_min, double log_max) {
  std::vector<double> gp = g;
  const size_t n = std::min(m.size(), g.size());
  for (size_t i = 0; i < n; ++i) {
    if ((m[i] <= log_min + 1e-12 && g[i] > 0.0) ||
        (m[i] >= log_max - 1e-12 && g[i] < 0.0)) {
      gp[i] = 0.0;
    }
  }
  return gp;
}

bool compute_resolved_band_rms(const std::vector<double>& res,
                               const std::vector<double>& freqs,
                               const std::vector<size_t>& freq_index,
                               double rho_bg, double h_surf, double huber_delta,
                               double& rms_out) {
  rms_out = 0.0;
  if (res.empty() || res.size() != freq_index.size()) return false;
  double phi_res = 0.0;
  size_t n_res = 0;
  for (size_t i = 0; i < res.size(); ++i) {
    if (freq_index[i] >= freqs.size()) continue;
    const double fk = freqs[freq_index[i]];
    const double dk = 503.2921210448704 * std::sqrt(std::max(1e-4, rho_bg) / std::max(1e-12, fk));
    if (dk >= 1.5 * h_surf) {
      const double r = res[i];
      if (!std::isfinite(r)) continue;
      phi_res += huber_loss_scalar(r, huber_delta);
      ++n_res;
    }
  }
  if (n_res * 4 < res.size() || n_res == 0) return false;
  rms_out = std::sqrt(phi_res / static_cast<double>(n_res));
  return true;
}

bool read_modem_station_yz(const std::string& data_path,
                           std::vector<std::pair<double, double>>& out_stations,
                           std::string* warn_out) {
  out_stations.clear();
  if (warn_out) warn_out->clear();
  std::ifstream in(data_path);
  if (!in) return false;
  enum class Block { None, Rho, Tipper, Skip };
  Block block = Block::None;
  bool saw_header = false;
  std::vector<std::pair<double, double>> pts;
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    size_t b = 0;
    while (b < line.size() && std::isspace(static_cast<unsigned char>(line[b]))) ++b;
    if (b >= line.size() || line[b] == '#') continue;
    if (line[b] == '>') {
      saw_header = true;
      std::string body = line.substr(b + 1);
      if (body.find("Off_Diagonal_Rho_Phase") != std::string::npos) {
        block = Block::Rho;
      } else if (body.find("Full_Vertical_Components") != std::string::npos) {
        block = Block::Tipper;
      } else if (body.find("Impedance") != std::string::npos ||
                 body.find("Phase_Tensor") != std::string::npos ||
                 body.find("Interstation") != std::string::npos) {
        block = Block::Skip;
      }
      continue;
    }
    if (block == Block::Skip || (saw_header && block == Block::None)) continue;
    std::istringstream iss(line.substr(b));
    std::vector<std::string> tok;
    std::string t;
    while (iss >> t) tok.push_back(t);
    const size_t min_cols = (block == Block::Tipper) ? 11 : 10;
    if (tok.size() < min_cols) continue;
    if (block == Block::Tipper && tok[7] == "TX") continue;
    try {
      const double y = std::stod(tok[4]);
      const double z = std::stod(tok[6]);
      if (std::isfinite(y) && std::isfinite(z)) pts.emplace_back(y, z);
    } catch (...) {
      continue;
    }
  }
  if (pts.empty()) return false;
  std::sort(pts.begin(), pts.end(),
            [](const std::pair<double, double>& a, const std::pair<double, double>& b) {
              if (a.first != b.first) return a.first < b.first;
              return a.second < b.second;
            });
  size_t n_conflicts = 0;
  double max_dz_conflict = 0.0;
  double conflict_y = 0.0;
  size_t i = 0;
  std::vector<double> zs;
  while (i < pts.size()) {
    size_t j = i + 1;
    while (j < pts.size() && std::abs(pts[j].first - pts[i].first) <= 1.0e-3) ++j;
    zs.clear();
    zs.reserve(j - i);
    for (size_t k = i; k < j; ++k) zs.push_back(pts[k].second);
    std::sort(zs.begin(), zs.end());
    const double y_rep = pts[i].first;
    const double z_med = zs[zs.size() / 2];
    out_stations.emplace_back(y_rep, z_med);
    for (size_t k = i; k < j; ++k) {
      const double dz = std::abs(pts[k].second - z_med);
      if (dz > 1.0e-2) {
        ++n_conflicts;
        if (dz > max_dz_conflict) {
          max_dz_conflict = dz;
          conflict_y = y_rep;
        }
      }
    }
    i = j;
  }
  if (n_conflicts > 0 && warn_out) {
    std::ostringstream oss;
    oss << "ModEM station elevation conflict detected (" << n_conflicts
        << " records, max_dz=" << max_dz_conflict << "m at y=" << conflict_y << "m)";
    *warn_out = oss.str();
  }
  return !out_stations.empty();
}

}  // namespace inv2d
