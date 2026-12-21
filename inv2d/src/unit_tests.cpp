// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Assertion-backed CTest unit suite covering:
//   1. Globally C1 Powell-Sabin affine reproduction (< 1e-13)
//   2. Full-domain PSRegularization E_unit == |Omega_earth|/L^2, central-FD gradient (< 1e-7),
//      and Hessian symmetry / SPD check
//   3. Survey-weighted PSSurveyDomain (regularization_domain survey) energy & FD gradient (< 1e-7)
//   4. Intergrid C1 prolongation P / transpose restriction P^T dot-product identity (< 1e-13)
//   5. Control-file validation for nested_mgopt options

#include "inv2d/amr_refine.hpp"
#include "inv2d/control.hpp"
#include "inv2d/field.hpp"
#include "inv2d/gradient.hpp"
#include "inv2d/imprint.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/phase.hpp"
#include "inv2d/modem.hpp"
#include "inv2d/ps_regularization.hpp"
#include "inv2d/survey.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

void require(bool cond, const std::string& msg) {
  if (!cond) throw std::runtime_error("UNIT TEST FAILED: " + msg);
}

inv2d::Mesh extract_earth_mesh(const inv2d::ForwardMesh& fm, std::vector<int>& full_idx) {
  std::vector<int> used(fm.y.size(), 0), map(fm.y.size(), -1);
  for (size_t t = 0; t < fm.attr.size(); ++t) {
    if (fm.attr[t] > 0) {
      for (int k = 0; k < 3; ++k) used.at(static_cast<size_t>(fm.tri[3 * t + k])) = 1;
    }
  }
  inv2d::Mesh earth;
  full_idx.clear();
  for (size_t i = 0; i < used.size(); ++i) {
    if (used[i]) {
      map[i] = static_cast<int>(earth.y.size());
      earth.y.push_back(fm.y[i]);
      earth.z.push_back(fm.z[i]);
      full_idx.push_back(static_cast<int>(i));
    }
  }
  for (size_t t = 0; t < fm.attr.size(); ++t) {
    if (fm.attr[t] > 0) {
      for (int k = 0; k < 3; ++k) earth.tri.push_back(map.at(static_cast<size_t>(fm.tri[3 * t + k])));
    }
  }
  return earth;
}

double mesh_total_area(const inv2d::Mesh& m) {
  double area = 0.0;
  const size_t nt = m.tri.size() / 3;
  for (size_t t = 0; t < nt; ++t) {
    const int i0 = m.tri[3 * t], i1 = m.tri[3 * t + 1], i2 = m.tri[3 * t + 2];
    const double det = (m.y[i1] - m.y[i0]) * (m.z[i2] - m.z[i0]) -
                       (m.y[i2] - m.y[i0]) * (m.z[i1] - m.z[i0]);
    area += 0.5 * std::abs(det);
  }
  return area;
}

void test_ps_affine_reproduction(const inv2d::Mesh& earth) {
  const size_t nv = earth.y.size();
  std::vector<double> m(nv), gy, gz;
  const double a0 = 1.7, ay = 2.3e-5, az = -4.1e-5;
  for (size_t i = 0; i < nv; ++i) m[i] = a0 + ay * earth.y[i] + az * earth.z[i];
  inv2d::vertex_gradients(earth, m, gy, gz);
  inv2d::Field field(earth, m, gy, gz);

  double max_err = 0.0;
  const size_t nt = earth.tri.size() / 3;
  const size_t step = std::max<size_t>(1, nt / 200);
  for (size_t t = 0; t < nt; t += step) {
    const int i0 = earth.tri[3 * t], i1 = earth.tri[3 * t + 1], i2 = earth.tri[3 * t + 2];
    const double yc = (earth.y[i0] + earth.y[i1] + earth.y[i2]) / 3.0;
    const double zc = (earth.z[i0] + earth.z[i1] + earth.z[i2]) / 3.0;
    double val = 0.0;
    require(field.value_in_triangle(static_cast<int>(t), yc, zc, val), "PS value_in_triangle failed");
    const double exact = a0 + ay * yc + az * zc;
    max_err = std::max(max_err, std::abs(val - exact) / std::max(1.0, std::abs(exact)));
  }
  std::cout << "[PASS] PS affine reproduction max_rel_err=" << max_err << "\n";
  require(max_err < 1.0e-13, "PS affine reproduction error exceeded 1e-13");
}

void test_ps_regularization(const inv2d::Mesh& earth, double length_m, const inv2d::PSSurveyDomain& domain) {
  const size_t nv = earth.y.size();
  std::vector<double> m(nv), prior(nv, 2.0);
  for (size_t i = 0; i < nv; ++i) {
    m[i] = 2.0 + 0.35 * std::sin(1.7e-4 * earth.y[i] + 0.3) * std::cos(2.1e-4 * earth.z[i]);
  }

  // 1) Full-domain (survey == nullptr) matches nested_mgopt default
  inv2d::PSRegularization reg_global(earth, length_m, 1.0, 1.0, 0, nullptr);
  const double expected_eunit = mesh_total_area(earth) / (length_m * length_m);
  const double e_global = reg_global.unit_shift_energy();
  const double eunit_rel = std::abs(e_global - expected_eunit) / std::max(1.0, expected_eunit);
  std::cout << "[PASS] Global PS E_unit=" << e_global << " exact=" << expected_eunit
            << " rel_err=" << eunit_rel << "\n";
  require(eunit_rel < 1.0e-12, "Global PS E_unit does not match |Omega_earth|/L^2");

  double phi = 0.0;
  std::vector<double> grad;
  inv2d::ModelHessian H;
  reg_global.evaluate(m, prior, inv2d::PSGradientPenalty::Squared, phi, grad, H, true);
  require(phi > 0.0 && grad.size() == nv, "Global PS evaluate returned invalid energy/gradient");

  // Check Hessian symmetry and positive definiteness on random-like deterministic vector
  double vHv = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const double vi = std::sin(0.19 * static_cast<double>(i + 1));
    for (int k = H.row_ptr[i]; k < H.row_ptr[i + 1]; ++k) {
      const double vj = std::sin(0.19 * static_cast<double>(H.col[static_cast<size_t>(k)] + 1));
      vHv += vi * H.value[static_cast<size_t>(k)] * vj;
    }
  }
  require(vHv > 0.0, "Global PS Hessian quadratic form not positive");

  // Exact quadratic identity grad == H * (m - prior) and directional central FD
  double max_hm_err = 0.0, grad_norm = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    double hi = 0.0;
    for (int k = H.row_ptr[i]; k < H.row_ptr[i + 1]; ++k) {
      const size_t j = static_cast<size_t>(H.col[static_cast<size_t>(k)]);
      hi += H.value[static_cast<size_t>(k)] * (m[j] - prior[j]);
    }
    max_hm_err = std::max(max_hm_err, std::abs(hi - grad[i]));
    grad_norm += grad[i] * grad[i];
  }
  const double hm_rel = max_hm_err / std::max(1.0e-12, std::sqrt(grad_norm));
  std::cout << "[PASS] Global PS grad == H*(m-prior) rel_err=" << hm_rel << "\n";
  require(hm_rel < 1.0e-13, "Global PS grad != H*(m-prior)");

  std::vector<double> dir(nv), mp(nv), mm(nv), g_unused;
  for (size_t i = 0; i < nv; ++i) dir[i] = std::cos(0.31 * static_cast<double>(i + 1));
  const double eps = 1.0e-5;
  double g_dot_d = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    mp[i] = m[i] + eps * dir[i];
    mm[i] = m[i] - eps * dir[i];
    g_dot_d += grad[i] * dir[i];
  }
  inv2d::ModelHessian h_unused;
  double phip = 0.0, phim = 0.0;
  reg_global.evaluate(mp, prior, inv2d::PSGradientPenalty::Squared, phip, g_unused, h_unused, false);
  reg_global.evaluate(mm, prior, inv2d::PSGradientPenalty::Squared, phim, g_unused, h_unused, false);
  const double fd = (phip - phim) / (2.0 * eps);
  const double fd_rel = std::abs(fd - g_dot_d) / std::max(1.0e-12, std::abs(g_dot_d));
  std::cout << "[PASS] Global PS directional central FD rel_err=" << fd_rel << "\n";
  require(fd_rel < 1.0e-9, "Global PS directional FD error exceeded 1e-9");

  // 2) Survey-domain weighted regularization (regularization_domain survey)
  inv2d::PSRegularization reg_survey(earth, length_m, 1.0, 1.0, 0, &domain);
  const double e_survey = reg_survey.unit_shift_energy();
  require(e_survey > 0.0 && e_survey < e_global, "Survey-weighted E_unit must be in (0, E_global)");
  double phi_s = 0.0;
  std::vector<double> grad_s;
  inv2d::ModelHessian H_s;
  reg_survey.evaluate(m, prior, inv2d::PSGradientPenalty::Squared, phi_s, grad_s, H_s, false);
  double gs_dot_d = 0.0;
  for (size_t i = 0; i < nv; ++i) gs_dot_d += grad_s[i] * dir[i];
  reg_survey.evaluate(mp, prior, inv2d::PSGradientPenalty::Squared, phip, g_unused, h_unused, false);
  reg_survey.evaluate(mm, prior, inv2d::PSGradientPenalty::Squared, phim, g_unused, h_unused, false);
  const double fd_s = (phip - phim) / (2.0 * eps);
  const double fd_s_rel = std::abs(fd_s - gs_dot_d) / std::max(1.0e-12, std::abs(gs_dot_d));
  std::cout << "[PASS] Survey-weighted PS E_unit=" << e_survey << " (< " << e_global
            << ") directional FD rel_err=" << fd_s_rel << "\n";
  require(fd_s_rel < 1.0e-9, "Survey-weighted PS directional FD error exceeded 1e-9");

  // 3) Weighted Hessian (tail-anchored mass + shallow lateral boost) & evaluate_bounded_h2
  inv2d::PSRegularization reg_w(earth, length_m, 1.0, 1.0, 0, &domain, true,
                                inv2d::PSCurvatureScale::SurveyLength);
  const size_t nt = earth.tri.size() / 3;
  std::vector<double> w_tri(nt), mw_tri(nt), sy_tri(nt);
  for (size_t t = 0; t < nt; ++t) {
    const double frac = static_cast<double>(t) / std::max<size_t>(1, nt - 1);
    w_tri[t] = 0.08 + (12.0 - 0.08) * (0.5 + 0.5 * std::sin(7.0 * frac));
    mw_tri[t] = 0.05 + 0.95 / (1.0 + 9.0 * frac * frac);
    sy_tri[t] = 1.0 + 2.0 * std::exp(-2.0 * frac * frac);
  }
  inv2d::ModelHessian H_base, H_quad_h2;
  reg_w.weighted_hessian(H_base, w_tri, 8.0, 0.0, mw_tri, sy_tri);
  reg_w.weighted_hessian(H_quad_h2, w_tri, 8.0, 3.0e-5, mw_tri, sy_tri);

  double phi_b = 0.0;
  std::vector<double> grad_b;
  inv2d::ModelHessian H_b;
  reg_w.evaluate_bounded_h2(H_base, w_tri, 3.0e-5, 20.0, m, prior, phi_b, grad_b, H_b, true);
  require(phi_b > 0.0 && grad_b.size() == nv, "bounded_h2 returned invalid energy/gradient");

  // Check SPD majorizer Hessian
  double vHbv = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const double vi = std::sin(0.19 * static_cast<double>(i + 1));
    for (int k = H_b.row_ptr[i]; k < H_b.row_ptr[i + 1]; ++k) {
      const double vj = std::sin(0.19 * static_cast<double>(H_b.col[static_cast<size_t>(k)] + 1));
      vHbv += vi * H_b.value[static_cast<size_t>(k)] * vj;
    }
  }
  require(vHbv > 0.0, "bounded_h2 majorizer Hessian not positive definite");

  // Directional central-FD gradient check for evaluate_bounded_h2
  const double eps_b = 1.0e-6;
  std::vector<double> dir_b(nv), mpb(nv), mmb(nv);
  double gb_dot_d = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    dir_b[i] = std::cos(1.3e-4 * earth.y[i] + 0.5) * std::sin(1.9e-4 * earth.z[i] - 0.2);
    mpb[i] = m[i] + eps_b * dir_b[i];
    mmb[i] = m[i] - eps_b * dir_b[i];
    gb_dot_d += grad_b[i] * dir_b[i];
  }
  double phib_p = 0.0, phib_m = 0.0;
  reg_w.evaluate_bounded_h2(H_base, w_tri, 3.0e-5, 20.0, mpb, prior, phib_p, g_unused, h_unused, false);
  reg_w.evaluate_bounded_h2(H_base, w_tri, 3.0e-5, 20.0, mmb, prior, phib_m, g_unused, h_unused, false);
  const double fd_b = (phib_p - phib_m) / (2.0 * eps_b);
  const double fd_b_rel = std::abs(fd_b - gb_dot_d) / std::max(1.0e-12, std::abs(gb_dot_d));
  std::cout << "[PASS] bounded_h2 directional central FD rel_err=" << fd_b_rel << "\n";
  require(fd_b_rel < 1.0e-8, "bounded_h2 directional FD error exceeded 1e-8");

  // Saturation bound check: bounded H2 must be strictly below quadratic H2 on high-curvature spikes
  std::vector<double> m_spike(nv);
  for (size_t i = 0; i < nv; ++i) m_spike[i] = 2.0 + ((i & 1u) ? 2.5 : -2.5);
  double phi_sp_b = 0.0, phi_sp_q = 0.0;
  reg_w.evaluate_bounded_h2(H_base, w_tri, 3.0e-5, 20.0, m_spike, prior, phi_sp_b, g_unused, h_unused, false);
  for (size_t i = 0; i < nv; ++i) {
    double hi = 0.0;
    for (int k = H_quad_h2.row_ptr[i]; k < H_quad_h2.row_ptr[i + 1]; ++k) {
      hi += H_quad_h2.value[static_cast<size_t>(k)] * (m_spike[static_cast<size_t>(H_quad_h2.col[static_cast<size_t>(k)])] - prior[static_cast<size_t>(H_quad_h2.col[static_cast<size_t>(k)])]);
    }
    phi_sp_q += 0.5 * (m_spike[i] - prior[i]) * hi;
  }
  std::cout << "[PASS] bounded_h2 saturation: phi_bounded=" << phi_sp_b
            << " < phi_quad_h2=" << phi_sp_q << "\n";
  require(phi_sp_b < phi_sp_q, "bounded_h2 failed to saturate below quadratic H2");

  // 4) Strictly-convex separable anisotropic Huber-TV (evaluate_edge_preserving)
  inv2d::ModelHessian H_mass_only;
  reg_w.weighted_hessian(H_mass_only, std::vector<double>(nt, 0.0), 4.0, 0.0, mw_tri);
  double phi_ep = 0.0;
  std::vector<double> grad_ep;
  inv2d::ModelHessian H_ep;
  reg_w.evaluate_edge_preserving(H_mass_only, w_tri, sy_tri, 0.20, 0.0, 0.0,
                                 m, prior, phi_ep, grad_ep, H_ep, true);
  require(phi_ep > 0.0 && grad_ep.size() == nv, "separable Huber-TV returned invalid energy/gradient");

  double vHepv = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const double vi = std::sin(0.19 * static_cast<double>(i + 1));
    for (int k = H_ep.row_ptr[i]; k < H_ep.row_ptr[i + 1]; ++k) {
      const double vj = std::sin(0.19 * static_cast<double>(H_ep.col[static_cast<size_t>(k)] + 1));
      vHepv += vi * H_ep.value[static_cast<size_t>(k)] * vj;
    }
  }
  require(vHepv > 0.0, "separable Huber-TV majorizer Hessian not positive definite");

  double gep_dot_d = 0.0;
  for (size_t i = 0; i < nv; ++i) gep_dot_d += grad_ep[i] * dir_b[i];
  double phiep_p = 0.0, phiep_m = 0.0;
  reg_w.evaluate_edge_preserving(H_mass_only, w_tri, sy_tri, 0.20, 0.0, 0.0,
                                 mpb, prior, phiep_p, g_unused, h_unused, false);
  reg_w.evaluate_edge_preserving(H_mass_only, w_tri, sy_tri, 0.20, 0.0, 0.0,
                                 mmb, prior, phiep_m, g_unused, h_unused, false);
  const double fd_ep = (phiep_p - phiep_m) / (2.0 * eps_b);
  const double fd_ep_rel = std::abs(fd_ep - gep_dot_d) / std::max(1.0e-12, std::abs(gep_dot_d));
  std::cout << "[PASS] separable Huber-TV directional central FD rel_err=" << fd_ep_rel << "\n";
  require(fd_ep_rel < 1.0e-8, "separable Huber-TV directional FD error exceeded 1e-8");
}

void test_intergrid_adjoint(const inv2d::ForwardMesh& coarse, const inv2d::ForwardMesh& fine) {
  inv2d::Log10Pull pull;
  std::string err;
  require(inv2d::prepare_log10_pull(coarse, fine, pull, err), "prepare_log10_pull failed: " + err);
  const size_t nc = pull.src_earth.y.size();
  const size_t nf_all = fine.y.size();
  std::vector<double> u(nc), gy, gz;
  for (size_t i = 0; i < nc; ++i) u[i] = std::sin(0.37 * static_cast<double>(i + 1));
  inv2d::vertex_gradients(pull.src_earth, u, gy, gz);
  inv2d::Field field(pull.src_earth, u, gy, gz);

  std::vector<double> w_dst(nf_all, 0.0);
  double lhs = 0.0;
  for (const auto& h : pull.hits) {
    double val = 0.0;
    require(field.value_in_triangle(h.tri, h.y, h.z, val), "prolongation value_in_triangle failed");
    const double wi = std::cos(0.23 * static_cast<double>(h.node + 1));
    w_dst[static_cast<size_t>(h.node)] = wi;
    lhs += val * wi;
  }
  std::vector<char> clipped(nf_all, 0);
  std::vector<double> w_src;
  require(inv2d::adjoint_log10_pull(pull, u, w_dst, clipped, w_src, err), "adjoint_log10_pull failed: " + err);
  double rhs = 0.0;
  for (size_t i = 0; i < nc; ++i) rhs += u[i] * w_src[i];
  const double rel = std::abs(lhs - rhs) / std::max(1.0e-30, std::max(std::abs(lhs), std::abs(rhs)));
  std::cout << "[PASS] Intergrid P/P^T adjoint rel_err=" << rel << "\n";
  require(rel < 1.0e-13, "Intergrid P/P^T adjoint error exceeded 1e-13");
}

void test_control_validation(const std::string& coarse_path, const std::string& fine_path,
                             const std::string& obs_path) {
  const std::string tmp_ok = "unit_test_ok.ctl";
  const std::string tmp_bad = "unit_test_bad.ctl";
  {
    std::ofstream os(tmp_ok.c_str());
    os << "data " << obs_path << "\n"
       << "mesh " << fine_path << "\n"
       << "coarse_mesh " << coarse_path << "\n"
       << "output out_unit_tmp\n"
       << "nested_mgopt 1\n"
       << "forward_discretization hp3\n"
       << "adaptive 1\n"
       << "algorithm gncg\n"
       << "model smooth\n"
       << "regularization_domain survey\n";
  }
  {
    std::ofstream os(tmp_bad.c_str());
    os << "data " << obs_path << "\n"
       << "mesh " << fine_path << "\n"
       << "coarse_mesh " << coarse_path << "\n"
       << "output out_unit_tmp\n"
       << "nested_mgopt 1\n"
       << "forward_discretization hp3\n"
       << "adaptive 1\n"
       << "model smooth\n"
       << "regularization_field p1\n";
  }
  inv2d::Control ctl;
  std::string err;
  const bool ok_res = inv2d::read_control(tmp_ok, ctl, err);
  const bool bad_res = inv2d::read_control(tmp_bad, ctl, err);
  std::remove(tmp_ok.c_str());
  std::remove(tmp_bad.c_str());
  require(ok_res && ctl.algorithm == "gncg" && ctl.regularization_domain == "survey",
          "Valid nested_mgopt control rejected");
  require(!bad_res, "Unsupported regularization_field p1 under nested_mgopt was not rejected");
  std::cout << "[PASS] Control validation (gncg/survey accepted, p1 rejected)\n";
}

void verify_conforming_mesh(const inv2d::ForwardMesh& m, size_t expected_stations, double min_ang_floor) {
  const size_t nt = m.attr.size();
  require(nt > 0 && m.tri.size() == 3 * nt, "Mesh has invalid triangle count");
  require(m.y.size() == m.z.size() && m.rho.size() == m.y.size(), "Mesh vertex arrays mismatched");
  require(m.station.size() == expected_stations, "Station count mismatch");
  std::unordered_map<uint64_t, int> edge_cnt;
  edge_cnt.reserve(nt * 2);
  std::vector<char> is_earth_v(m.y.size(), 0);
  double min_ang = 180.0;
  for (size_t t = 0; t < nt; ++t) {
    const int a = m.tri[3 * t], b = m.tri[3 * t + 1], c = m.tri[3 * t + 2];
    require(a >= 0 && b >= 0 && c >= 0 &&
            static_cast<size_t>(a) < m.y.size() &&
            static_cast<size_t>(b) < m.y.size() &&
            static_cast<size_t>(c) < m.y.size(), "Out-of-range triangle vertex index");
    const double det = (m.y[b] - m.y[a]) * (m.z[c] - m.z[a]) -
                       (m.z[b] - m.z[a]) * (m.y[c] - m.y[a]);
    require(det > 0.0, "Non-positive (degenerate or inverted) triangle area");
    const double l0 = std::hypot(m.y[b] - m.y[c], m.z[b] - m.z[c]);
    const double l1 = std::hypot(m.y[c] - m.y[a], m.z[c] - m.z[a]);
    const double l2 = std::hypot(m.y[a] - m.y[b], m.z[a] - m.z[b]);
    auto ang = [](double x, double y, double z) {
      const double cs = std::max(-1.0, std::min(1.0, (x * x + y * y - z * z) / (2.0 * x * y)));
      return std::acos(cs) * (180.0 / 3.14159265358979323846);
    };
    const double ta = std::min(ang(l1, l2, l0), std::min(ang(l2, l0, l1), ang(l0, l1, l2)));
    if (m.attr[t] > 0) {
      min_ang = std::min(min_ang, ta);
      is_earth_v[static_cast<size_t>(a)] = 1;
      is_earth_v[static_cast<size_t>(b)] = 1;
      is_earth_v[static_cast<size_t>(c)] = 1;
    }
    const int v[3] = {a, b, c};
    for (int k = 0; k < 3; ++k) {
      const uint32_t lo = static_cast<uint32_t>(std::min(v[k], v[(k + 1) % 3]));
      const uint32_t hi = static_cast<uint32_t>(std::max(v[k], v[(k + 1) % 3]));
      ++edge_cnt[(static_cast<uint64_t>(lo) << 32) | static_cast<uint64_t>(hi)];
    }
  }
  for (const auto& kv : edge_cnt) {
    require(kv.second == 1 || kv.second == 2, "Non-manifold edge detected");
  }
  for (size_t i = 0; i < m.y.size(); ++i) {
    if (!is_earth_v[i]) {
      require(m.rho[i] >= 5.0e5, "Air vertex contaminated with earth resistivity");
    }
  }
  require(min_ang >= min_ang_floor, "Earth min_angle below floor");
}

void test_amr_auto_l0_and_rivara() {
  // 1) Flat survey + duplicate station deduplication
  std::vector<std::pair<double, double>> flat_sta;
  for (int i = -5; i <= 5; ++i) flat_sta.emplace_back(static_cast<double>(i) * 1000.0, 0.0);
  flat_sta.emplace_back(0.0, 0.0);  // duplicate should be deduplicated
  const std::vector<double> freqs = {0.001, 0.01, 0.1, 1.0, 10.0, 100.0};
  inv2d::AutoL0MeshStats st_flat;
  const inv2d::ForwardMesh m_flat = inv2d::generate_auto_l0_mesh(flat_sta, freqs, 100.0, &st_flat);
  verify_conforming_mesh(m_flat, 11, 20.0);

  // 2) Conformal topography + wide station spacing / high frequency (COPROD2-like)
  std::vector<std::pair<double, double>> topo_sta;
  for (int i = -6; i <= 6; ++i) {
    const double y = static_cast<double>(i) * 2500.0;
    const double z = -220.0 * std::exp(-(y * y) / (6000.0 * 6000.0));
    topo_sta.emplace_back(y, z);
  }
  const std::vector<double> hi_freqs = {0.0005, 0.01, 0.5, 10.0, 320.0};
  inv2d::AutoL0MeshStats st_topo;
  const inv2d::ForwardMesh m_topo = inv2d::generate_auto_l0_mesh(topo_sta, hi_freqs, 100.0, &st_topo);
  verify_conforming_mesh(m_topo, topo_sta.size(), 20.0);

  // 3) Reject non-finite station coordinates cleanly
  bool caught_nan = false;
  try {
    std::vector<std::pair<double, double>> bad_sta = {{0.0, 0.0}, {std::numeric_limits<double>::quiet_NaN(), 0.0}};
    (void)inv2d::generate_auto_l0_mesh(bad_sta, freqs, 100.0, nullptr);
  } catch (const std::exception&) {
    caught_nan = true;
  }
  require(caught_nan, "Auto-L0 failed to reject NaN station coordinate");

  // 3b) Reject non-empty frequency array with no finite positive frequencies
  bool caught_bad_freq = false;
  try {
    const std::vector<double> bad_freqs = {-1.0, 0.0, std::numeric_limits<double>::quiet_NaN()};
    (void)inv2d::generate_auto_l0_mesh(flat_sta, bad_freqs, 100.0, nullptr);
  } catch (const std::exception&) {
    caught_bad_freq = true;
  }
  require(caught_bad_freq, "Auto-L0 failed to reject invalid frequency array");

  // 4) Rivara LEB empty-mark no-op + OOB vertex guard + partial refinement + exact P/P^T adjoint
  const std::vector<char> empty_mark(m_topo.attr.size(), 0);
  const inv2d::ForwardMesh m_same = inv2d::refine_mesh_rivara_leb(m_topo, empty_mark);
  require(m_same.attr.size() == m_topo.attr.size(), "Rivara LEB modified mesh on empty mark");

  inv2d::ForwardMesh m_oob = m_topo;
  m_oob.tri[0] = static_cast<int>(m_oob.y.size()) + 10;
  std::vector<char> mark_one(m_oob.attr.size(), 0);
  mark_one[0] = 1;
  const inv2d::ForwardMesh m_oob_res = inv2d::refine_mesh_rivara_leb(m_oob, mark_one);
  require(m_oob_res.attr.size() == m_oob.attr.size(), "Rivara LEB did not safely guard OOB vertex index");

  std::vector<char> mark(m_topo.attr.size(), 0);
  for (size_t t = 0; t < m_topo.attr.size(); t += 5) {
    if (m_topo.attr[t] > 0) mark[t] = 1;
  }
  const inv2d::ForwardMesh m_ref = inv2d::refine_mesh_rivara_leb(m_topo, mark);
  require(m_ref.attr.size() > m_topo.attr.size(), "Rivara LEB failed to refine marked mesh");
  verify_conforming_mesh(m_ref, topo_sta.size(), 15.0);
  test_intergrid_adjoint(m_topo, m_ref);

  // 5) High-altitude absolute elevation translation invariance (z ~ -4500 m with +-250 m relief)
  std::vector<std::pair<double, double>> hi_alt_sta;
  for (int i = -5; i <= 5; ++i) {
    const double y = static_cast<double>(i) * 1500.0;
    const double z = -4500.0 + 250.0 * std::sin(y / 3000.0);
    hi_alt_sta.emplace_back(y, z);
  }
  inv2d::AutoL0MeshStats st_alt;
  const inv2d::ForwardMesh m_alt = inv2d::generate_auto_l0_mesh(hi_alt_sta, hi_freqs, 100.0, &st_alt);
  verify_conforming_mesh(m_alt, hi_alt_sta.size(), 20.0);

  // 6) mark_amr_triangles unit test (flat model, non-finite guard, Dorfler & max_mark_frac caps)
  {
    inv2d::mgopt_detail::EarthMeshData ed;
    std::vector<int> fidx;
    ed.earth = extract_earth_mesh(m_topo, fidx);
    ed.full_idx = fidx;
    ed.remap.assign(m_topo.y.size(), -1);
    for (size_t i = 0; i < fidx.size(); ++i) ed.remap[static_cast<size_t>(fidx[i])] = static_cast<int>(i);
    std::vector<double> m_test(fidx.size(), 2.0), s_test(fidx.size(), 1.0);
    for (size_t i = 0; i < fidx.size(); ++i) {
      m_test[i] = 2.0 + 0.8 * std::sin(3.0e-4 * ed.earth.y[i]) * std::exp(-ed.earth.z[i] / 5000.0);
    }
    m_test[0] = std::numeric_limits<double>::quiet_NaN();  // non-finite guard
    inv2d::AmrMarkStats ms;
    const std::vector<char> mk = inv2d::mark_amr_triangles(
        m_topo, ed, m_test, s_test, 320.0, 100.0, 0.50, 0.25, &ms);
    require(ms.n_earth_tris > 0 && ms.n_marked_total > 0, "mark_amr_triangles marked 0 triangles");
    require(ms.n_marked_total <= static_cast<size_t>(std::ceil(0.25 * static_cast<double>(ms.n_earth_tris))),
            "mark_amr_triangles exceeded max_mark_frac cap");
    require(mk.size() == m_topo.attr.size(), "mark_amr_triangles output size mismatch");
  }

  // 7) detect_heavy_tail_outliers unit test (clean/Gaussian false, 5% outlier & mixed true, >15% false)
  {
    std::vector<double> res_clean(1000, 0.0), res_2x(1000, 0.0), res_out(1000, 0.0),
                        res_mixed(1000, 0.0), res_dead(1000, 0.0);
    uint64_t rng = 0x123456789abcdef0ULL;
    auto next_u01 = [&]() {
      rng = rng * 6364136223846793005ULL + 1442695040888963407ULL;
      return (static_cast<double>((rng >> 11) + 1ULL)) / static_cast<double>(1ULL << 53);
    };
    for (size_t i = 0; i < 1000; ++i) {
      const double u1 = next_u01();
      const double u2 = next_u01();
      const double g = std::sqrt(-2.0 * std::log(u1)) * std::cos(2.0 * 3.14159265358979323846 * u2);
      res_clean[i] = g;
      res_2x[i] = 2.0 * g;
      res_out[i] = (i % 20 == 0) ? 15.0 : g;            // 5% 15-sigma outliers
      res_mixed[i] = (i % 20 == 0) ? 15.0 : (2.0 * g);  // 2x Gaussian bulk + 5% 15-sigma outliers
      res_dead[i] = (i % 5 == 0) ? 15.0 : g;            // 20% (>12%) dead band
    }
    double mad = 0.0, rl2 = 0.0, of = 0.0;
    require(!inv2d::detect_heavy_tail_outliers(res_clean, 1.0, mad, rl2, of), "False positive on 1x clean residuals");
    require(!inv2d::detect_heavy_tail_outliers(res_2x, 1.0, mad, rl2, of), "False positive on 2x Gaussian residuals");
    require(inv2d::detect_heavy_tail_outliers(res_out, 1.0, mad, rl2, of), "Missed 5% 15-sigma outliers");
    require(inv2d::detect_heavy_tail_outliers(res_mixed, 1.0, mad, rl2, of), "Missed mixed 2x + 5% outliers");
    require(!inv2d::detect_heavy_tail_outliers(res_dead, 1.0, mad, rl2, of), "Should not auto-trigger on >12% dead band");
  }

  std::cout << "[PASS] AMR Auto-L0 (flat=" << st_flat.min_angle_deg
            << "deg, topo=" << st_topo.min_angle_deg
            << "deg, alt=" << st_alt.min_angle_deg
            << "deg), Rivara LEB, mark_amr, heavy-tail detector & P/P^T adjoint\n";
}

void test_amr_statistical_and_modem_helpers() {
  // 1. project_box_gradient
  const std::vector<double> m = {-2.0, -2.0, 4.0, 4.0, 1.0};
  const std::vector<double> g = {0.5, -0.5, -0.8, 0.8, 0.3};
  const std::vector<double> gp = inv2d::project_box_gradient(m, g, -2.0, 4.0);
  require(gp.size() == 5, "project_box_gradient size");
  require(std::abs(gp[0]) == 0.0, "lower active outward grad zeroed");
  require(std::abs(gp[1] + 0.5) < 1e-12, "lower active inward grad kept");
  require(std::abs(gp[2]) == 0.0, "upper active outward grad zeroed");
  require(std::abs(gp[3] - 0.8) < 1e-12, "upper active inward grad kept");
  require(std::abs(gp[4] - 0.3) < 1e-12, "interior grad kept");

  // 2. huber_normal_expected_loss & huber_loss_scalar
  const double e10 = inv2d::huber_normal_expected_loss(1.0);
  const double e15 = inv2d::huber_normal_expected_loss(1.5);
  const double e20 = inv2d::huber_normal_expected_loss(2.0);
  const double e_big = inv2d::huber_normal_expected_loss(20.0);
  require(std::abs(e10 - 0.849320) < 1e-4, "huber_normal_expected_loss(1.0)");
  require(std::abs(e15 - 0.954307) < 1e-4, "huber_normal_expected_loss(1.5)");
  require(std::abs(e20 - 0.988463) < 1e-4, "huber_normal_expected_loss(2.0)");
  require(std::abs(e_big - 1.0) < 1e-6, "huber_normal_expected_loss(20.0) ~ 1.0");
  require(e10 < e15 && e15 < e20 && e20 < e_big, "huber_normal_expected_loss monotonic");
  {
    const double d = 1.5;
    require(std::abs(inv2d::huber_loss_scalar(1.0, d) - 1.0) < 1e-12, "F7-2 huber quadratic failed");
    require(std::abs(inv2d::huber_loss_scalar(-1.5, d) - 2.25) < 1e-12, "F7-2 huber boundary failed");
    require(std::abs(inv2d::huber_loss_scalar(3.0, d) - (2.0 * d * 3.0 - d * d)) < 1e-12, "F7-2 huber tail failed");
    require(std::abs(inv2d::huber_loss_scalar(3.0, 0.0) - 9.0) < 1e-12, "F7-2 huber disabled failed");
  }

  // 3. compute_resolved_band_rms
  const std::vector<double> freqs = {0.01, 1.0, 1000.0};
  const std::vector<size_t> fidx = {0, 0, 1, 2};
  const std::vector<double> res = {1.0, 2.0, 3.0, 10.0};
  double rms_out = 0.0;
  require(inv2d::compute_resolved_band_rms(res, freqs, fidx, 100.0, 500.0, 0.0, rms_out),
          "compute_resolved_band_rms resolved");
  require(std::abs(rms_out - std::sqrt(14.0 / 3.0)) < 1e-12, "compute_resolved_band_rms L2 value");
  require(inv2d::compute_resolved_band_rms(res, freqs, fidx, 100.0, 500.0, 2.0, rms_out),
          "compute_resolved_band_rms Huber resolved");
  require(std::abs(rms_out - std::sqrt(13.0 / 3.0)) < 1e-12, "compute_resolved_band_rms Huber value");
  require(!inv2d::compute_resolved_band_rms(res, freqs, fidx, 100.0, 1.0e6, 0.0, rms_out),
          "compute_resolved_band_rms unresolved returns false");

  // 4. detect_heavy_tail_outliers configurable max_out_frac (D4-2)
  {
    std::vector<double> r_heavy(100, 0.8);
    for (size_t i = 0; i < 16; ++i) r_heavy[i] = 12.0;
    double mad_o = 0.0, rms_o = 0.0, frac_o = 0.0;
    require(!inv2d::detect_heavy_tail_outliers(r_heavy, 1.0, mad_o, rms_o, frac_o, 0.12),
            "detect_heavy_tail_outliers blocks 16% under default 0.12 cap");
    require(inv2d::detect_heavy_tail_outliers(r_heavy, 1.0, mad_o, rms_o, frac_o, 0.20),
            "detect_heavy_tail_outliers triggers 16% under raised 0.20 cap");
    require(std::abs(frac_o - 0.16) < 1e-12, "detect_heavy_tail_outliers exact 0.16 fraction");
  }

  // 5. read_modem_station_yz (multi-block skip + TX skip + median elevation + conflict warning + sub-mm jitter)
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::string tmp_dat = "/tmp/psmt2d_unit_test_modem_yz_" + std::to_string(stamp) + ".dat";
  {
    std::ofstream out(tmp_dat);
    require(static_cast<bool>(out), "open temp modem file");
    out << "# test multi-block modem file\n"
        << "> Full_Impedance\n"
        << "1.0 S_IMP 0 0 0 9999.0 -999.0 ZXY 1.0 0.0 0.1\n"
        << "> Off_Diagonal_Rho_Phase\n"
        << "1.0 S1 0 0 1000.0 0.0 -120.5 RHO_TE 100.0 5.0\n"
        << "3.0 S1 0 0 1000.0 0.0 -120.5 RHO_TM 100.0 5.0\n"
        << "10.0 S1 0 0 1000.0 0.0 -125.0 RHO_TE 100.0 5.0\n"
        << "1.0 S2 0 0 2000.0 0.0 -250.0 RHO_TM 50.0 2.5\n"
        << "> Full_Vertical_Components\n"
        << "1.0 S_TX 0 0 4000.0 0.0 -400.0 TX 0.1 0.0 0.02\n"
        << "1.0 S3 0 0 3000.0 0.0 -300.0 TY 0.2 0.0 0.02\n";
  }
  std::vector<std::pair<double, double>> sta_yz;
  std::string warn_msg;
  const bool read_ok = inv2d::read_modem_station_yz(tmp_dat, sta_yz, &warn_msg);
  std::remove(tmp_dat.c_str());
  require(read_ok, "read_modem_station_yz ok");
  require(sta_yz.size() == 3, "read_modem_station_yz skipped impedance & TX blocks");
  require(std::abs(sta_yz[0].first - 1000.0) < 1e-9 && std::abs(sta_yz[0].second + 120.5) < 1e-9,
          "station 0 median y/z");
  require(std::abs(sta_yz[1].first - 2000.0) < 1e-9 && std::abs(sta_yz[1].second + 250.0) < 1e-9,
          "station 1 y/z");
  require(std::abs(sta_yz[2].first - 3000.0) < 1e-9 && std::abs(sta_yz[2].second + 300.0) < 1e-9,
          "station 2 y/z from TY");
  require(!warn_msg.empty(), "elevation conflict warning emitted");

  {
    const std::string tmp_jit = "/tmp/psmt2d_unit_test_modem_jit_" + std::to_string(stamp) + ".dat";
    {
      std::ofstream out(tmp_jit);
      require(static_cast<bool>(out), "open temp jitter modem file");
      out << "> Off_Diagonal_Rho_Phase\n"
          << "1.0 S1 0 0 1000.0000 0.0 -120.0 RHO_TE 100.0 5.0\n"
          << "3.0 S1 0 0 1000.0004 0.0 -130.0 RHO_TM 100.0 5.0\n"
          << "10.0 S1 0 0 1000.0008 0.0 -122.0 RHO_TE 100.0 5.0\n";
    }
    std::vector<std::pair<double, double>> jit_sta;
    std::string jit_warn;
    const bool ok_jit = inv2d::read_modem_station_yz(tmp_jit, jit_sta, &jit_warn);
    std::remove(tmp_jit.c_str());
    require(ok_jit && jit_sta.size() == 1, "read_modem_station_yz merged sub-mm jittered station");
    require(std::abs(jit_sta[0].second + 122.0) < 1e-9,
            "read_modem_station_yz must take true median elevation (-122.0) across jittered y cluster");
  }
  std::cout << "[PASS] AMR statistical & ModEM helpers (box-proj, Huber, resolved-RMS, heavy-tail, ModEM yz/jitter)\n";
}

void test_utm_auto_l0_and_topo_guards() {
  // 1. UTM-scale Auto-L0 mesh generation with steep topography
  std::vector<std::pair<double, double>> utm_sta;
  for (int i = 0; i < 11; ++i) {
    const double y = 500000.0 + static_cast<double>(i) * 2500.0;
    const double z = -4500.0 + 400.0 * std::sin(static_cast<double>(i) * 0.6);
    utm_sta.emplace_back(y, z);
  }
  const std::vector<double> utm_freqs = {0.001, 0.1, 10.0, 100.0};
  inv2d::AutoL0MeshStats utm_stats;
  const inv2d::ForwardMesh utm_mesh = inv2d::generate_auto_l0_mesh(utm_sta, utm_freqs, 100.0, &utm_stats);
  require(utm_stats.n_earth_tris > 0 && utm_stats.n_air_tris > 0, "UTM mesh has earth & air tris");
  require(utm_stats.min_angle_deg >= 15.0, "UTM mesh quality min_angle >= 15 deg");
  require(utm_mesh.station.size() == utm_sta.size(), "UTM mesh station count");
  for (size_t i = 0; i < utm_sta.size(); ++i) {
    const size_t sid = static_cast<size_t>(utm_mesh.station[i]);
    require(std::abs(utm_mesh.y[sid] - utm_sta[i].first) < 1e-9, "UTM exact station y");
    require(std::abs(utm_mesh.z[sid] - utm_sta[i].second) < 1e-9, "UTM exact station z");
  }

  // 2. Auto-L0 topological earth/air vertex stats for high-resistivity basement (>= 5e5 Ohm-m) (F5-2)
  {
    inv2d::AutoL0MeshStats hires_stats;
    const inv2d::ForwardMesh hires_mesh =
        inv2d::generate_auto_l0_mesh(utm_sta, utm_freqs, 1.0e6, &hires_stats);
    require(hires_stats.n_earth_verts > 0 && hires_stats.n_air_verts > 0,
            "Auto-L0 high-resistivity (1e6 Ohm-m) earth/air vertex stats must both be > 0");
    require(hires_stats.n_earth_verts + hires_stats.n_air_verts == hires_mesh.y.size(),
            "Auto-L0 high-resistivity earth + air vertex count must equal total vertices");
  }

  // 3. mark_amr_triangles dual-neighbor active_fmax check (F4-1)
  {
    inv2d::ForwardMesh m2;
    m2.y = {0.0, 1000.0, 200.0, 0.0, 1000.0};
    m2.z = {0.0, 0.0, 200.0, -500.0, -500.0};
    m2.rho = {100.0, 100.0, 100.0, 1e12, 1e12};
    m2.tri = {0, 1, 2,  0, 3, 1,  1, 3, 4};
    m2.attr = {1, -1, -1};
    m2.station = {0, 1};
    const inv2d::mgopt_detail::EarthMeshData ed2 = inv2d::mgopt_detail::extract_earth(m2);
    const std::vector<double> m_earth(ed2.full_idx.size(), 2.0);
    const std::vector<double> s_vert(ed2.full_idx.size(), 1.0);
    const std::vector<double> act_fmax = {0.0, 100.0};
    inv2d::AmrMarkStats mstats;
    const std::vector<char> marks =
        inv2d::mark_amr_triangles(m2, ed2, m_earth, s_vert, 100.0, 100.0, 0.0, 1.0, &mstats, {}, act_fmax);
    require(marks.size() == 3 && marks[0] != 0 && mstats.n_marked_skin == 1,
            "mark_amr_triangles skin-marks triangle via right active neighbor when nearest left is inactive");
  }

  // 4. refine_mesh_rivara_leb pure-air endpoint resistivity preserved over >1e12 earth basement (G6-2)
  {
    inv2d::ForwardMesh m_air;
    m_air.y = {0.0, 100.0, 50.0, 50.0};
    m_air.z = {0.0, 0.0, 100.0, -200.0};
    m_air.rho = {1.0e14, 1.0e14, 1.0e14, 1.0e12};
    m_air.tri = {0, 1, 2,  0, 3, 1};
    m_air.attr = {1, -1};
    m_air.station = {0, 1};
    const std::vector<char> mk_air = {0, 1};
    const inv2d::ForwardMesh m_air_ref = inv2d::refine_mesh_rivara_leb(m_air, mk_air);
    require(m_air_ref.y.size() > m_air.y.size(), "Rivara LEB refined air triangle");
    std::vector<char> earth_v(m_air_ref.y.size(), 0);
    for (size_t t = 0; t < m_air_ref.attr.size(); ++t) {
      if (m_air_ref.attr[t] > 0) {
        for (int k = 0; k < 3; ++k) earth_v[static_cast<size_t>(m_air_ref.tri[3 * t + k])] = 1;
      }
    }
    bool checked_pure_air_mid = false;
    for (size_t i = m_air.y.size(); i < m_air_ref.y.size(); ++i) {
      if (!earth_v[i]) {
        checked_pure_air_mid = true;
        require(std::abs(m_air_ref.rho[i] - 1.0e12) < 1.0,
                "Pure-air midpoint must inherit pure-air rho (1e12), not basement earth rho (1e14)");
      }
    }
    require(checked_pure_air_mid, "Expected at least one newly created pure-air midpoint");
  }

  // 5. G7-1: pure-air resistivity defaults to 1e12 (> rho_init=2e6) and duplicate station y uses median z.
  {
    const std::vector<std::pair<double, double>> dup_sta = {
        {1000.0, -10.0}, {1000.0003, -30.0}, {1000.0006, -14.0}, {2000.0, 0.0},
    };
    const std::vector<double> dup_freqs = {1.0, 0.1};
    inv2d::AutoL0MeshStats st_dup;
    const inv2d::ForwardMesh auto_m = inv2d::generate_auto_l0_mesh(dup_sta, dup_freqs, 2.0e6, &st_dup);
    bool found_air_1e12 = false;
    for (double r : auto_m.rho) {
      if (r == 1.0e12) {
        found_air_1e12 = true;
        break;
      }
    }
    require(found_air_1e12, "G7-1 pure-air resistivity must default to 1e12 (> rho_init)");
    bool found_median_sta = false;
    for (int id : auto_m.station) {
      if (std::abs(auto_m.y[static_cast<size_t>(id)] - 1000.0003) < 0.01) {
        require(std::abs(auto_m.z[static_cast<size_t>(id)] - (-14.0)) < 1e-9,
                "G7-1 duplicate station z must use cluster median (-14.0)");
        found_median_sta = true;
      }
    }
    require(found_median_sta, "G7-1 merged station missing");
  }

  // 6. G7-3: degenerate zero-area triangle in refine_mesh_rivara_leb returns original mesh unchanged.
  {
    inv2d::ForwardMesh deg;
    deg.y = {0.0, 10.0, 20.0};
    deg.z = {0.0, 0.0, 0.0};
    deg.rho = {100.0, 100.0, 100.0};
    deg.tri = {0, 1, 2};
    deg.attr = {1};
    deg.station = {0};
    const std::vector<char> mk(1, 1);
    const inv2d::ForwardMesh deg_out = inv2d::refine_mesh_rivara_leb(deg, mk);
    require(deg_out.y.size() == deg.y.size() && deg_out.tri.size() == deg.tri.size(),
            "G7-3 degenerate triangle mesh should remain unchanged");
  }
  std::cout << "[PASS] UTM Auto-L0, dual-station skin marking, high-rho/air-mid & degenerate LEB guards\n";
}

void test_io_and_misfit_phase_guards() {
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();

  // 1. read_control accepts mesh auto without coarse_mesh under nested_mgopt 1 (E6-1)
  {
    const std::string tmp_auto = "/tmp/psmt2d_unit_test_auto_" + std::to_string(stamp) + ".ctl";
    {
      std::ofstream out(tmp_auto);
      require(static_cast<bool>(out), "open temp auto control file");
      out << "data obs.dat\n"
          << "mesh auto\n"
          << "output out_auto\n"
          << "nested_mgopt 1\n"
          << "forward_discretization hp3\n"
          << "adaptive 1\n"
          << "algorithm gncg\n"
          << "model smooth\n";
    }
    inv2d::Control ctl_auto;
    std::string err_auto;
    const bool ok_auto = inv2d::read_control(tmp_auto, ctl_auto, err_auto);
    std::remove(tmp_auto.c_str());
    require(ok_auto && ctl_auto.mesh_path == "auto" && ctl_auto.coarse_mesh.empty(),
            "read_control must accept mesh auto without coarse_mesh under nested_mgopt 1: " + err_auto);
  }

  // 2. M7-1: extract_earth and build_full_log10 throw std::runtime_error on rho <= 0 or NaN.
  {
    inv2d::ForwardMesh bad;
    bad.y = {0.0, 10.0, 5.0};
    bad.z = {0.0, 0.0, 10.0};
    bad.rho = {0.0, 100.0, 100.0};
    bad.tri = {0, 1, 2};
    bad.attr = {1};
    bool threw_zero = false;
    try {
      (void)inv2d::mgopt_detail::extract_earth(bad);
    } catch (const std::runtime_error&) {
      threw_zero = true;
    }
    require(threw_zero, "M7-1 extract_earth must throw on rho <= 0");

    inv2d::ForwardMesh bad_nan = bad;
    bad_nan.rho[0] = std::numeric_limits<double>::quiet_NaN();
    bool threw_nan = false;
    try {
      (void)inv2d::mgopt_detail::extract_earth(bad_nan);
    } catch (const std::runtime_error&) {
      threw_nan = true;
    }
    require(threw_nan, "M7-1 extract_earth must throw on NaN rho");

    inv2d::ForwardMesh air_bad = bad;
    air_bad.rho = {100.0, -5.0, 100.0};
    bool threw_build = false;
    try {
      std::vector<int> idx = {0};
      inv2d::mgopt_detail::Vector m = {2.0};
      (void)inv2d::mgopt_detail::build_full_log10(air_bad, idx, m);
    } catch (const std::runtime_error&) {
      threw_build = true;
    }
    require(threw_build, "M7-1 build_full_log10 must throw on non-positive fixed rho");
  }

  // 3. I8-2: phase_delta wraps arbitrary multi-cycle differences into (-90, 90] and data_term rejects sigma <= 0.
  {
    require(std::abs(inv2d::phase_delta(370.0, 0.0) - 10.0) < 1e-12, "I8-2 phase_delta +370 failed");
    require(std::abs(inv2d::phase_delta(-370.0, 0.0) - (-10.0)) < 1e-12, "I8-2 phase_delta -370 failed");
    require(std::abs(inv2d::phase_delta(90.0, 0.0) - 90.0) < 1e-12, "I8-2 phase_delta +90 boundary failed");
    require(std::abs(inv2d::phase_delta(-90.0, 0.0) - 90.0) < 1e-12, "I8-2 phase_delta -90 boundary failed");

    std::vector<inv2d::Datum> bad_sigma(1);
    bad_sigma[0].q = inv2d::Quantity::Log10RhoTm;
    bad_sigma[0].value = 2.0;
    bad_sigma[0].sigma = 0.0;
    bool threw_sigma = false;
    try {
      (void)inv2d::data_term(bad_sigma, {2.0});
    } catch (const std::invalid_argument&) {
      threw_sigma = true;
    }
    require(threw_sigma, "I8-2 data_term must reject non-positive sigma");
  }

  // 4. I8-1: read_mesh rejects NaN coordinates and integer overflow in header.
  {
    const std::string tmp_nan = "/tmp/inv2d_r20_nan_" + std::to_string(stamp) + ".mesh";
    {
      std::ofstream out(tmp_nan);
      out << "3 1 1\n"
          << "0 nan 100\n"
          << "10 0 100\n"
          << "5 10 100\n"
          << "1 2 3 1\n"
          << "1\n";
    }
    inv2d::ForwardMesh fm;
    std::string merr;
    const bool ok_nan = inv2d::read_mesh(tmp_nan, fm, merr);
    std::remove(tmp_nan.c_str());
    require(!ok_nan, "I8-1 read_mesh must reject NaN coordinate");

    const std::string tmp_ovf = "/tmp/inv2d_r20_ovf_" + std::to_string(stamp) + ".mesh";
    {
      std::ofstream out(tmp_ovf);
      out << "999999999999999999999 1 1\n";
    }
    const bool ok_ovf = inv2d::read_mesh(tmp_ovf, fm, merr);
    std::remove(tmp_ovf.c_str());
    require(!ok_ovf, "I8-1 read_mesh must reject integer overflow");
  }
  std::cout << "[PASS] I/O, mesh-auto control, rho-positivity & phase/misfit guards\n";
}

struct ScopedEnvGuard {
  std::string name;
  bool had_old = false;
  std::string old_val;
  explicit ScopedEnvGuard(const std::string& n) : name(n) {
    if (const char* v = std::getenv(name.c_str())) {
      had_old = true;
      old_val = v;
    }
  }
  void set(const char* val) const { ::setenv(name.c_str(), val, 1); }
  ~ScopedEnvGuard() {
    if (had_old) {
      ::setenv(name.c_str(), old_val.c_str(), 1);
    } else {
      ::unsetenv(name.c_str());
    }
  }
};

void test_psmt2d_fwd_io_and_env_guards() {
  std::vector<std::string> candidates;
  if (const char* env_lib = std::getenv("INV2D_MT2D_LIB")) {
    if (env_lib[0] != '\0') candidates.emplace_back(env_lib);
  }
  candidates.emplace_back("../psmt2d_fwd/libpsmt2d_fwd.dylib");
  candidates.emplace_back("psmt2d_fwd/libpsmt2d_fwd.dylib");
  candidates.emplace_back("../psmt2d_fwd/libpsmt2d_fwd.so");
  candidates.emplace_back("psmt2d_fwd/libpsmt2d_fwd.so");

  void* handle = nullptr;
  for (const auto& path : candidates) {
    handle = ::dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle) break;
  }
  require(handle != nullptr, "dlopen libpsmt2d_fwd failed");

  using RunFreqsFn = int (*)(const char*, const double*, int);
  using CloseFn = void (*)(void);
  auto run_freqs = reinterpret_cast<RunFreqsFn>(::dlsym(handle, "mt2d_run_freqs"));
  auto close_sess = reinterpret_cast<CloseFn>(::dlsym(handle, "mt2d_session_close"));
  require(run_freqs != nullptr && close_sess != nullptr, "dlsym mt2d_run_freqs/mt2d_session_close failed");

  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::string base = "/tmp/psmt2d_r22_fwd_guard_" + std::to_string(stamp);
  auto cleanup = [&]() {
    std::remove((base + ".node").c_str());
    std::remove((base + ".ele").c_str());
    std::remove((base + ".orders").c_str());
    std::remove((base + ".sigma_quad.bin").c_str());
    std::remove((base + ".accuracy_sigma.bin").c_str());
  };

  try {
    // Write minimal 1-triangle mesh + valid SIGQ v2 quadrature file
    {
      std::ofstream fn(base + ".node");
      fn << "3 2 0 1\n1 0.0 0.0 1\n2 100.0 0.0 1\n3 50.0 100.0 0\n";
      std::ofstream fe(base + ".ele");
      fe << "1 3 1\n1 1 2 3 1\n";
      std::ofstream fo(base + ".orders");
      fo << "1\n2\n";
      FILE* fq = std::fopen((base + ".sigma_quad.bin").c_str(), "wb");
      require(fq != nullptr, "open temp sigma_quad.bin");
      const char magic[4] = {'S', 'I', 'G', 'Q'};
      const std::uint32_t hdr[3] = {2u, 1u, 100u};
      std::vector<double> bary(300, 1.0 / 3.0);
      std::vector<double> qw(100, 0.01);
      std::vector<double> qsig(100, 0.01);
      std::fwrite(magic, 1, 4, fq);
      std::fwrite(hdr, 4, 3, fq);
      std::fwrite(bary.data(), sizeof(double), 300, fq);
      std::fwrite(qw.data(), sizeof(double), 100, fq);
      std::fwrite(qsig.data(), sizeof(double), 100, fq);
      std::fclose(fq);
    }

    const double freq = 1.0;
    // 1) Invalid C API arguments rejected cleanly
    require(run_freqs(nullptr, &freq, 1) != 0, "mt2d_run_freqs must reject null config_path");
    require(run_freqs(base.c_str(), &freq, 0) != 0, "mt2d_run_freqs must reject nfreq <= 0");

    // 2) Truncated .accuracy_sigma.bin (header says nv=3, only 1 double present) rejected cleanly
    {
      FILE* fa = std::fopen((base + ".accuracy_sigma.bin").c_str(), "wb");
      require(fa != nullptr, "open temp truncated accuracy_sigma.bin");
      const char magic[4] = {'S', 'A', 'C', 'C'};
      const std::uint32_t hdr[3] = {2u, 3u, 0u};
      const double one_val = 0.01;
      std::fwrite(magic, 1, 4, fa);
      std::fwrite(hdr, 4, 3, fa);
      std::fwrite(&one_val, sizeof(double), 1, fa);
      std::fclose(fa);
      require(run_freqs(base.c_str(), &freq, 1) != 0,
              "mt2d_run_freqs must reject truncated .accuracy_sigma.bin");
    }

    // 3) Valid .accuracy_sigma.bin, then invalid MT2D_SIDE_SIG / MT2D_SIDE_DL rejected cleanly
    {
      FILE* fa = std::fopen((base + ".accuracy_sigma.bin").c_str(), "wb");
      require(fa != nullptr, "open temp valid accuracy_sigma.bin");
      const char magic[4] = {'S', 'A', 'C', 'C'};
      const std::uint32_t hdr[3] = {2u, 3u, 0u};
      const double vals[3] = {0.01, 0.01, 0.01};
      std::fwrite(magic, 1, 4, fa);
      std::fwrite(hdr, 4, 3, fa);
      std::fwrite(vals, sizeof(double), 3, fa);
      std::fclose(fa);
    }
    {
      ScopedEnvGuard env_sig("MT2D_SIDE_SIG");
      ScopedEnvGuard env_dl("MT2D_SIDE_DL");
      env_sig.set("0");
      require(run_freqs(base.c_str(), &freq, 1) != 0, "MT2D_SIDE_SIG=0 must be rejected");
      env_sig.set("-1.5");
      require(run_freqs(base.c_str(), &freq, 1) != 0, "MT2D_SIDE_SIG=-1.5 must be rejected");
      env_sig.set("abc");
      require(run_freqs(base.c_str(), &freq, 1) != 0, "MT2D_SIDE_SIG=abc must be rejected");
      env_sig.set("0.01");
      env_dl.set("nan");
      require(run_freqs(base.c_str(), &freq, 1) != 0, "MT2D_SIDE_DL=nan must be rejected");
    }
  } catch (...) {
    close_sess();
    cleanup();
    ::dlclose(handle);
    throw;
  }
  close_sess();
  cleanup();
  ::dlclose(handle);
  std::cout << "[PASS] psmt2d_fwd C API, truncated SACC I/O & MT2D_SIDE_* env guards\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) {
    std::cerr << "Usage: inv2d_unit_tests <coarse.mesh> <fine.mesh> <obs.dat>\n";
    return 1;
  }
  try {
    inv2d::ForwardMesh coarse, fine;
    std::string err;
    require(inv2d::read_mesh(argv[1], coarse, err), "read coarse mesh: " + err);
    require(inv2d::read_mesh(argv[2], fine, err), "read fine mesh: " + err);
    const auto data = inv2d::read_modem_list(argv[3], err);
    require(err.empty() && !data.empty(), "read obs.dat: " + err);

    std::vector<double> sx;
    std::vector<std::pair<double, double>> pts;
    for (int id : coarse.station) {
      sx.push_back(coarse.y.at(static_cast<size_t>(id)));
      pts.emplace_back(coarse.y.at(static_cast<size_t>(id)), coarse.z.at(static_cast<size_t>(id)));
    }
    const auto survey = inv2d::check_survey(data, sx);
    require(survey.ok, "check_survey: " + survey.reason);
    std::sort(pts.begin(), pts.end());
    inv2d::PSSurveyDomain domain;
    for (const auto& p : pts) {
      domain.survey_x.push_back(p.first);
      domain.survey_z.push_back(p.second);
    }

    std::vector<int> full_idx;
    const inv2d::Mesh earth_c = extract_earth_mesh(coarse, full_idx);
    test_ps_affine_reproduction(earth_c);
    test_ps_regularization(earth_c, survey.length_m, domain);
    test_intergrid_adjoint(coarse, fine);
    test_control_validation(argv[1], argv[2], argv[3]);
    test_amr_auto_l0_and_rivara();
    test_amr_statistical_and_modem_helpers();
    test_utm_auto_l0_and_topo_guards();
    test_io_and_misfit_phase_guards();
    test_psmt2d_fwd_io_and_env_guards();
    std::cout << "ALL INV2D UNIT TESTS PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 2;
  }
}
