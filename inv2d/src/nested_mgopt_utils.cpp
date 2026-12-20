// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/nested_mgopt_detail.hpp"
#include "inv2d/nested_mgopt.hpp"

#include "inv2d/field.hpp"
#include "inv2d/gradient.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/phase.hpp"
#include "inv2d/profiled_coarse_gauss_newton.hpp"
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>
#include <stdexcept>
#include <sys/stat.h>

namespace inv2d {
namespace mgopt_detail {

namespace {

std::string component_name(const Datum& d) {
  if (!d.component.empty()) return d.component;
  if (d.q == Quantity::Log10RhoTe) return "RHOXY";
  if (d.q == Quantity::Log10RhoTm) return "RHOYX";
  if (d.q == Quantity::PhaseTe) return "PHSXY";
  if (d.q == Quantity::PhaseTm) return "PHSYX";
  if (d.q == Quantity::TipperRe) return "TY_R";
  return "TY_I";
}

struct RmsAccumulator {
  double ss = 0.0;
  int n = 0;
  void add(double r) { ss += r * r; ++n; }
  double rms() const { return std::sqrt(ss / static_cast<double>(n)); }
};

}  // namespace

double dot(const Vector& a, const Vector& b) {
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
  return s;
}

bool ensure_dir(const std::string& path) {
  std::string cur;
  for (size_t i = 0; i < path.size(); ++i) {
    cur.push_back(path[i]);
    if (path[i] == '/' || i + 1 == path.size()) {
      if (cur == "/") continue;
      if (mkdir(cur.c_str(), 0755) != 0 && errno != EEXIST) return false;
    }
  }
  struct stat st;
  return stat(path.c_str(), &st) == 0 && S_ISDIR(st.st_mode);
}

void hessian_times(const ModelHessian& H, const Vector& x, Vector& y) {
  y.assign(static_cast<size_t>(H.n), 0.0);
  for (int i = 0; i < H.n; ++i) {
    double s = 0.0;
    for (int k = H.row_ptr[static_cast<size_t>(i)];
         k < H.row_ptr[static_cast<size_t>(i + 1)]; ++k) {
      s += H.value[static_cast<size_t>(k)] * x[static_cast<size_t>(H.col[static_cast<size_t>(k)])];
    }
    y[static_cast<size_t>(i)] = s;
  }
}

double quad_energy(const ModelHessian& H, const Vector& m, const Vector& prior) {
  Vector delta(m.size()), hm;
  for (size_t i = 0; i < m.size(); ++i) delta[i] = m[i] - prior[i];
  hessian_times(H, delta, hm);
  return 0.5 * dot(delta, hm);
}

double diag_max_of(const ModelHessian& H) {
  double hm = 0.0;
  for (int i = 0; i < H.n; ++i) {
    for (int k = H.row_ptr[static_cast<size_t>(i)];
         k < H.row_ptr[static_cast<size_t>(i + 1)]; ++k) {
      if (H.col[static_cast<size_t>(k)] == i) {
        hm = std::max(hm, H.value[static_cast<size_t>(k)]);
      }
    }
  }
  return hm;
}

EarthMeshData extract_earth(const ForwardMesh& mesh) {
  EarthMeshData out;
  const int n = static_cast<int>(mesh.y.size());
  std::vector<int> used(static_cast<size_t>(n), 0);
  out.remap.assign(static_cast<size_t>(n), -1);

  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      used[static_cast<size_t>(mesh.tri[3 * t + static_cast<size_t>(k)])] = 1;
    }
  }
  for (int i = 0; i < n; ++i) {
    if (!used[static_cast<size_t>(i)]) continue;
    out.remap[static_cast<size_t>(i)] = static_cast<int>(out.full_idx.size());
    out.full_idx.push_back(i);
  }

  const int ne = static_cast<int>(out.full_idx.size());
  out.earth.y.resize(static_cast<size_t>(ne));
  out.earth.z.resize(static_cast<size_t>(ne));
  out.prior.resize(static_cast<size_t>(ne));
  for (int i = 0; i < ne; ++i) {
    const int id = out.full_idx[static_cast<size_t>(i)];
    const double rv = mesh.rho[static_cast<size_t>(id)];
    if (!(rv > 0.0) || !std::isfinite(rv)) {
      throw std::runtime_error("extract_earth: mesh contains non-positive or non-finite resistivity");
    }
    out.earth.y[static_cast<size_t>(i)] = mesh.y[static_cast<size_t>(id)];
    out.earth.z[static_cast<size_t>(i)] = mesh.z[static_cast<size_t>(id)];
    out.prior[static_cast<size_t>(i)] = std::log10(rv);
  }
  for (size_t t = 0; t < mesh.attr.size(); ++t) {
    if (mesh.attr[t] < 0) continue;
    for (int k = 0; k < 3; ++k) {
      out.earth.tri.push_back(out.remap[static_cast<size_t>(mesh.tri[3 * t + static_cast<size_t>(k)])]);
    }
  }
  return out;
}

Vector build_full_log10(const ForwardMesh& mesh,
                        const std::vector<int>& earth_full_idx,
                        const Vector& m_earth) {
  Vector all(mesh.rho.size());
  for (size_t i = 0; i < mesh.rho.size(); ++i) {
    const double rv = mesh.rho[i];
    if (!(rv > 0.0) || !std::isfinite(rv)) {
      throw std::runtime_error("build_full_log10: mesh contains non-positive or non-finite resistivity");
    }
    all[i] = std::log10(rv);
  }
  for (size_t i = 0; i < earth_full_idx.size(); ++i) {
    all[static_cast<size_t>(earth_full_idx[i])] = m_earth[i];
  }
  return all;
}

std::vector<int> build_coarse_station_p4_orders(const ForwardMesh& coarse_mesh) {
  std::vector<unsigned char> is_stat(coarse_mesh.y.size(), 0);
  for (int v : coarse_mesh.station) {
    if (v >= 0 && static_cast<size_t>(v) < is_stat.size()) {
      is_stat[static_cast<size_t>(v)] = 1;
    }
  }
  std::vector<int> orders(coarse_mesh.attr.size(), 2);
  for (size_t t = 0; t < coarse_mesh.attr.size(); ++t) {
    if (coarse_mesh.attr[t] < 0) continue;
    for (int j = 0; j < 3; ++j) {
      const int v = coarse_mesh.tri[3 * t + static_cast<size_t>(j)];
      if (v >= 0 && static_cast<size_t>(v) < is_stat.size() && is_stat[static_cast<size_t>(v)]) {
        orders[t] = 4;
        break;
      }
    }
  }
  return orders;
}

Vector prolong_linear_ps(const Log10Pull& pull_c2f,
                         const std::vector<int>& fine_remap,
                         size_t ne_fine,
                         const Vector& u_coarse) {
  Vector gy, gz;
  vertex_gradients(pull_c2f.src_earth, u_coarse, gy, gz);
  Field f(pull_c2f.src_earth, u_coarse, gy, gz);
  Vector out(ne_fine, 0.0);
  for (const auto& hit : pull_c2f.hits) {
    double val = 0.0;
    if (!f.value_in_triangle(hit.tri, hit.y, hit.z, val)) {
      throw std::runtime_error("prolong_linear_ps evaluation failed");
    }
    const int fi = fine_remap[static_cast<size_t>(hit.node)];
    if (fi >= 0) out[static_cast<size_t>(fi)] = val;
  }
  return out;
}

Vector restrict_linear_ps_transpose(const Log10Pull& pull_c2f,
                                    const std::vector<int>& fine_full,
                                    size_t n_fine_total,
                                    const Vector& v_fine) {
  Vector w_dst(n_fine_total, 0.0);
  for (size_t i = 0; i < fine_full.size(); ++i) {
    w_dst[static_cast<size_t>(fine_full[i])] = v_fine[i];
  }
  const Vector zero_coarse(pull_c2f.src_full.size(), 0.0);
  const std::vector<char> no_clip(n_fine_total, 0);
  Vector out;
  std::string err;
  if (!adjoint_log10_pull(pull_c2f, zero_coarse, w_dst, no_clip, out, err)) {
    throw std::runtime_error("restrict_linear_ps_transpose failed: " + err);
  }
  return out;
}

Vector solve_gncg(const ModelHessian& H_m,
                  const FactoredModelPreconditioner& prec,
                  double lambda,
                  const Vector& m_earth,
                  const Vector& grad_m,
                  double log_min,
                  double log_max,
                  const Vector& full_model,
                  const std::vector<int>& full_idx,
                  const std::vector<size_t>& freq_index,
                  const std::vector<int>& freq_weights,
                  const Vector& irls_weights,
                  HP3DataSession& session,
                  int max_cg,
                  double cg_tol,
                  std::string& error) {
  const size_t ne = m_earth.size();
  std::vector<char> free_var(ne, 1);
  Vector r(ne, 0.0), p(ne, 0.0);

  // Identify active box constraints whose gradient points outward.
  for (size_t i = 0; i < ne; ++i) {
    const bool at_lo = (m_earth[i] <= log_min + 1e-12) && (grad_m[i] > 0.0);
    const bool at_hi = (m_earth[i] >= log_max - 1e-12) && (grad_m[i] < 0.0);
    if (at_lo || at_hi) {
      free_var[i] = 0;
    } else {
      r[i] = -grad_m[i];
    }
  }

  auto apply_prec = [&](const Vector& rhs) {
    Vector out;
    prec.solve(rhs, out);
    for (size_t i = 0; i < ne; ++i) {
      if (!free_var[i]) out[i] = 0.0;
    }
    return out;
  };

  // Matrix-free Gauss-Newton Hessian action: (2 J^T W J + lambda H_m) v on free variables.
  auto apply_hess = [&](const Vector& v) {
    Vector lifted(full_model.size(), 0.0), jv, raw_vjp, hv;
    for (size_t i = 0; i < ne; ++i) lifted[static_cast<size_t>(full_idx[i])] = v[i];
    const int jrc = freq_weights.empty()
                        ? session.jvp(full_model, lifted, jv, error)
                        : session.jvp_selected(full_model, lifted, freq_weights, jv, error);
    if (jrc != 0) throw std::runtime_error("GNCG JVP failed: " + error);
    if (!irls_weights.empty()) {
      for (size_t i = 0; i < jv.size(); ++i) jv[i] *= irls_weights[i];
    }
    if (!freq_weights.empty()) {
      for (size_t i = 0; i < jv.size(); ++i) {
        jv[i] *= static_cast<double>(freq_weights[freq_index[i]]);
      }
    }
    if (session.vjp(full_model, jv, raw_vjp, error) != 0) {
      throw std::runtime_error("GNCG VJP failed: " + error);
    }
    hessian_times(H_m, v, hv);
    Vector out(ne, 0.0);
    for (size_t i = 0; i < ne; ++i) {
      if (free_var[i]) {
        out[i] = 2.0 * raw_vjp[static_cast<size_t>(full_idx[i])] + lambda * hv[i];
      }
    }
    return out;
  };

  Vector z = apply_prec(r);
  Vector dir = z;
  double rz = dot(r, z);
  const double r0_norm = std::sqrt(dot(r, r));
  if (!(rz > 0.0) || !(r0_norm > 0.0)) return z;

  constexpr double trust_radius = 2.0;
  for (int it = 0; it < max_cg; ++it) {
    const Vector ap = apply_hess(dir);
    const double pap = dot(dir, ap);
    if (!(pap > 0.0) || !std::isfinite(pap)) break;
    const double alpha = rz / pap;
    bool hit_tr = false;
    const double tau = steihaug_linf_step(p, dir, alpha, trust_radius, hit_tr);
    for (size_t i = 0; i < ne; ++i) {
      p[i] += tau * dir[i];
      r[i] -= tau * ap[i];
    }
    if (hit_tr) break;
    const double r_norm = std::sqrt(dot(r, r));
    if (r_norm <= cg_tol * r0_norm) break;
    z = apply_prec(r);
    const double rz_next = dot(r, z);
    if (!(rz_next > 0.0) || !std::isfinite(rz_next)) break;
    const double beta = rz_next / rz;
    for (size_t i = 0; i < ne; ++i) dir[i] = z[i] + beta * dir[i];
    rz = rz_next;
  }
  return p;
}

bool internal_value(const Prediction& p, Quantity q, double& v) {
  if (q == Quantity::Log10RhoTe) {
    if (!(p.rho_te > 0.0)) return false;
    v = std::log10(p.rho_te);
    return true;
  }
  if (q == Quantity::Log10RhoTm) {
    if (!(p.rho_tm > 0.0)) return false;
    v = std::log10(p.rho_tm);
    return true;
  }
  if (q == Quantity::PhaseTe) { v = p.phase_te; return true; }
  if (q == Quantity::PhaseTm) { v = p.phase_tm; return true; }
  if (q == Quantity::TipperRe) { v = p.tipper_re; return true; }
  if (q == Quantity::TipperIm) { v = p.tipper_im; return true; }
  return false;
}

bool write_rms_file(const std::string& path,
                    const std::vector<Datum>& data,
                    const Vector& pred,
                    std::string& error) {
  std::map<std::string, RmsAccumulator> by_site, by_freq, by_comp;
  std::ostringstream rows;
  rows.setf(std::ios::scientific);
  rows.precision(8);
  for (size_t i = 0; i < data.size(); ++i) {
    const bool phase = (data[i].q == Quantity::PhaseTe || data[i].q == Quantity::PhaseTm);
    const double numer = phase ? phase_delta(data[i].value, pred[i]) : data[i].value - pred[i];
    const double r = numer / data[i].sigma;
    char freq[64];
    std::snprintf(freq, sizeof(freq), "%.10g", data[i].freq_hz);
    const std::string comp = component_name(data[i]);
    by_site[data[i].site].add(r);
    by_freq[freq].add(r);
    by_comp[comp].add(r);
    rows << data[i].site << " " << freq << " " << comp << " "
         << data[i].value << " " << pred[i] << " " << r << "\n";
  }
  std::ofstream out(path);
  if (!out) {
    error = "Failed to write RMS report: " + path;
    return false;
  }
  out.setf(std::ios::scientific);
  out.precision(8);
  out << "# total_rms\n" << rms(data, pred) << "\n# by_site\n";
  for (const auto& kv : by_site) out << kv.first << " " << kv.second.n << " " << kv.second.rms() << "\n";
  out << "# by_frequency\n";
  for (const auto& kv : by_freq) out << kv.first << " " << kv.second.n << " " << kv.second.rms() << "\n";
  out << "# by_component\n";
  for (const auto& kv : by_comp) out << kv.first << " " << kv.second.n << " " << kv.second.rms() << "\n";
  out << "# data\n" << rows.str();
  return static_cast<bool>(out);
}

bool write_iteration_file(const std::string& path,
                          const std::vector<MgoptLogRow>& rows,
                          const std::string& stop,
                          std::string& error) {
  std::ofstream out(path);
  if (!out) {
    error = "Failed to write iteration log: " + path;
    return false;
  }
  out << "# algorithm nested_mgopt\n";
  out << "# iter rms lambda phi_d phi_m max_abs_dlog10\n";
  out.setf(std::ios::scientific);
  out.precision(12);
  for (const auto& r : rows) {
    out << r.iter << " " << r.rms << " " << r.lambda << " "
        << r.phi_d << " " << r.phi_m << " " << r.dlog << "\n";
  }
  out << "# stop_reason\n" << stop << "\n";
  return static_cast<bool>(out);
}

bool write_state_json(const std::string& path, const MgoptStateSummary& s) {
  std::ofstream state(path);
  if (!state) return false;
  auto emit_num = [&](double v) {
    if (std::isfinite(v)) {
      state << v;
    } else {
      state << "null";
    }
  };
  state << std::setprecision(17)
        << "{\n  \"converged\": " << (s.converged ? "true" : "false")
        << ",\n  \"final_rms\": ";
  emit_num(s.final_rms);
  state << ",\n  \"final_phi_d\": ";
  emit_num(s.final_phi_d);
  state << ",\n  \"final_phi_m\": ";
  emit_num(s.final_phi_m);
  state << ",\n  \"lambda_final\": ";
  emit_num(s.lambda_final);
  state << ",\n  \"transpose_rel\": ";
  emit_num(s.transpose_rel);
  state << ",\n  \"fine_fwd\": " << s.fine_fwd
        << ",\n  \"fine_adj\": " << s.fine_adj
        << ",\n  \"fine_jvp\": " << s.fine_jvp
        << ",\n  \"coarse_fwd\": " << s.coarse_fwd
        << ",\n  \"coarse_adj\": " << s.coarse_adj
        << ",\n  \"coarse_jvp\": " << s.coarse_jvp
        << ",\n  \"handed_off_to_fine\": " << (s.handed_off_to_fine ? "true" : "false")
        << ",\n  \"wall_s\": ";
  emit_num(s.wall_s);
  if (s.final_rms_l2 >= 0.0) {
    state << ",\n  \"final_rms_l2\": ";
    emit_num(s.final_rms_l2);
    state << ",\n  \"huber_delta_final\": ";
    emit_num(s.huber_delta_final);
  }
  if (s.kappa_final >= 0.0) {
    state << ",\n  \"kappa_final\": ";
    emit_num(s.kappa_final);
  }
  if (s.kappa_local_final >= 0.0) {
    state << ",\n  \"kappa_local_final\": ";
    emit_num(s.kappa_local_final);
  }
  state << "\n}\n";
  return static_cast<bool>(state);
}

}  // namespace mgopt_detail
}  // namespace inv2d
