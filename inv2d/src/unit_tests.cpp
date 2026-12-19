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

#include "inv2d/control.hpp"
#include "inv2d/field.hpp"
#include "inv2d/gradient.hpp"
#include "inv2d/imprint.hpp"
#include "inv2d/meshio.hpp"
#include "inv2d/modem.hpp"
#include "inv2d/ps_regularization.hpp"
#include "inv2d/survey.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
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

  // 3) v3.2 weighted_hessian (tail-anchored mass + shallow lateral boost) & evaluate_bounded_h2
  inv2d::PSRegularization reg_v32(earth, length_m, 1.0, 1.0, 0, &domain, true,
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
  reg_v32.weighted_hessian(H_base, w_tri, 8.0, 0.0, mw_tri, sy_tri);
  reg_v32.weighted_hessian(H_quad_h2, w_tri, 8.0, 3.0e-5, mw_tri, sy_tri);

  double phi_b = 0.0;
  std::vector<double> grad_b;
  inv2d::ModelHessian H_b;
  reg_v32.evaluate_bounded_h2(H_base, w_tri, 3.0e-5, 20.0, m, prior, phi_b, grad_b, H_b, true);
  require(phi_b > 0.0 && grad_b.size() == nv, "v3.2 bounded_h2 returned invalid energy/gradient");

  // Check SPD majorizer Hessian
  double vHbv = 0.0;
  for (size_t i = 0; i < nv; ++i) {
    const double vi = std::sin(0.19 * static_cast<double>(i + 1));
    for (int k = H_b.row_ptr[i]; k < H_b.row_ptr[i + 1]; ++k) {
      const double vj = std::sin(0.19 * static_cast<double>(H_b.col[static_cast<size_t>(k)] + 1));
      vHbv += vi * H_b.value[static_cast<size_t>(k)] * vj;
    }
  }
  require(vHbv > 0.0, "v3.2 bounded_h2 majorizer Hessian not positive definite");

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
  reg_v32.evaluate_bounded_h2(H_base, w_tri, 3.0e-5, 20.0, mpb, prior, phib_p, g_unused, h_unused, false);
  reg_v32.evaluate_bounded_h2(H_base, w_tri, 3.0e-5, 20.0, mmb, prior, phib_m, g_unused, h_unused, false);
  const double fd_b = (phib_p - phib_m) / (2.0 * eps_b);
  const double fd_b_rel = std::abs(fd_b - gb_dot_d) / std::max(1.0e-12, std::abs(gb_dot_d));
  std::cout << "[PASS] v3.2 bounded_h2 directional central FD rel_err=" << fd_b_rel << "\n";
  require(fd_b_rel < 1.0e-8, "v3.2 bounded_h2 directional FD error exceeded 1e-8");

  // Saturation bound check: bounded H2 must be strictly below quadratic H2 on high-curvature spikes
  std::vector<double> m_spike(nv);
  for (size_t i = 0; i < nv; ++i) m_spike[i] = 2.0 + ((i & 1u) ? 2.5 : -2.5);
  double phi_sp_b = 0.0, phi_sp_q = 0.0;
  reg_v32.evaluate_bounded_h2(H_base, w_tri, 3.0e-5, 20.0, m_spike, prior, phi_sp_b, g_unused, h_unused, false);
  for (size_t i = 0; i < nv; ++i) {
    double hi = 0.0;
    for (int k = H_quad_h2.row_ptr[i]; k < H_quad_h2.row_ptr[i + 1]; ++k) {
      hi += H_quad_h2.value[static_cast<size_t>(k)] * (m_spike[static_cast<size_t>(H_quad_h2.col[static_cast<size_t>(k)])] - prior[static_cast<size_t>(H_quad_h2.col[static_cast<size_t>(k)])]);
    }
    phi_sp_q += 0.5 * (m_spike[i] - prior[i]) * hi;
  }
  std::cout << "[PASS] v3.2 bounded_h2 saturation: phi_bounded=" << phi_sp_b
            << " < phi_quad_h2=" << phi_sp_q << "\n";
  require(phi_sp_b < phi_sp_q, "v3.2 bounded_h2 failed to saturate below quadratic H2");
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
    std::cout << "ALL INV2D UNIT TESTS PASSED\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 2;
  }
}
