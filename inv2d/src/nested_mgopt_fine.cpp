// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

#include "inv2d/nested_mgopt.hpp"
#include "inv2d/nested_mgopt_driver.hpp"
#include "inv2d/profiled_coarse_gauss_newton.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace mgopt_detail {

// Executes one fine-grid inexact Gauss-Newton-CG step with projected Armijo backtracking.
std::pair<bool, double> MgoptDriver::run_fine_step(HP3DataSession& fine_session, bool need_init_eval, int max_cg) {
  const size_t ne_f = fine_e.full_idx.size();
  Vector full_f = build_full_log10(fine_mesh, fine_e.full_idx, m_f);
  if (need_init_eval) {
    Vector raw_gf, res_f;
    std::vector<Prediction> pred_f;
    if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_gf, res_f, irls_w_f, pred_f) != 0) {
      throw std::runtime_error("fine step init failed: " + error);
    }
    for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_gf[static_cast<size_t>(fine_e.full_idx[i])];
    freq_energy_f = compute_freq_energy(res_f, irls_w_f);
  }

  Vector hmf, gf(ne_f);
  ModelHessian H_f_cur;
  eval_model_term(ps_f, H_f, m_f, fine_e.prior, phi_m_f, hmf, H_f_cur, nonquad_model);
  const ModelHessian& H_f_use = nonquad_model ? H_f_cur : H_f;
  for (size_t i = 0; i < ne_f; ++i) gf[i] = g_d_f[i] + lambda * hmf[i];

  ++global_step;
  const std::vector<int> weights = use_selected_jvp
                                       ? importance_frequency_weights(freq_energy_f, global_step)
                                       : std::vector<int>{};
  const double gd2 = dot(g_d_f, g_d_f);
  const double hmax_f = nonquad_model ? diag_p95_of(H_f_use) : fine_e.hmax;
  const Vector d_prec_f = build_prec_diag(fine_session, full_f, fine_e.full_idx,
                                          irls_w_f, Vector(), lambda, hmax_f, gd2, phi_d_f);
  FactoredModelPreconditioner prec_f(H_f_use, lambda, d_prec_f);
  const Vector sm_dir = solve_gncg(H_f_use, prec_f, lambda, m_f, gf, log_min, log_max,
                                   full_f, fine_e.full_idx, freq_index, weights, irls_w_f,
                                   fine_session, max_cg, 0.05, error);

  const double sm_slope = dot(gf, sm_dir);
  const double phi_sm_old = phi_d_f + lambda * phi_m_f;
  bool sm_acc = false;
  double rel_sm = 0.0;
  double max_dlog = 0.0;
  if (sm_slope < 0.0 && std::isfinite(sm_slope)) {
    double alpha = 1.0, max_s = 0.0;
    for (size_t i = 0; i < ne_f; ++i) max_s = std::max(max_s, std::abs(sm_dir[i]));
    if (max_s > 1.0) alpha = 1.0 / max_s;
    Vector mf_tr(ne_f), raw_gf, res_f, iw_tr;
    std::vector<Prediction> pred_f;
    double pd_tr = 0.0, pm_tr = 0.0;
    for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
      double act_s = 0.0;
      for (size_t i = 0; i < ne_f; ++i) {
        mf_tr[i] = std::max(log_min, std::min(log_max, m_f[i] + alpha * sm_dir[i]));
        act_s += gf[i] * (mf_tr[i] - m_f[i]);
      }
      const Vector full_tr = build_full_log10(fine_mesh, fine_e.full_idx, mf_tr);
      if (eval_session_data(fine_session, full_tr, false, pd_tr, raw_gf, res_f, iw_tr, pred_f) != 0) {
        alpha *= 0.5;
        continue;
      }
      pm_tr = eval_model_energy(ps_f, H_f, mf_tr, fine_e.prior);
      if (act_s < 0.0 && pd_tr + lambda * pm_tr <= phi_sm_old + 1e-4 * act_s) {
        sm_acc = true;
        rel_sm = (phi_sm_old - (pd_tr + lambda * pm_tr)) / std::max(1.0, phi_sm_old);
        for (size_t i = 0; i < ne_f; ++i) max_dlog = std::max(max_dlog, std::abs(mf_tr[i] - m_f[i]));
        m_f = std::move(mf_tr);
        phi_d_f = pd_tr;
        phi_m_f = pm_tr;
        irls_w_f = std::move(iw_tr);
        rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
        accepted_pred = std::move(pred_f);
        log_rows.push_back(MgoptLogRow{static_cast<int>(log_rows.size()), rms_f, lambda, phi_d_f, phi_m_f, max_dlog});
        if (rms_f > rms_target) {
          if (eval_session_data(fine_session, full_tr, true, phi_d_f, raw_gf, res_f, irls_w_f, pred_f) != 0) {
            throw std::runtime_error("fine step adjoint failed: " + error);
          }
          for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_gf[static_cast<size_t>(fine_e.full_idx[i])];
          freq_energy_f = compute_freq_energy(res_f, irls_w_f);
        }
        break;
      }
      alpha *= 0.5;
    }
  }
  return std::make_pair(sm_acc, rel_sm);
}

// Runs fine-grid GNCG finish iterations with annealing and noise-floor plateau protection.
void MgoptDriver::run_fine_finish_loop(HP3DataSession& fine_session, bool initial_need_refresh) {
  int fine_plat = 0;
  bool need_refresh = initial_need_refresh;
  for (int fstep = 1; fstep <= max_outer && rms_f > rms_target; ++fstep) {
    const double prev_rms_f = rms_f;
    const std::pair<bool, double> r = run_fine_step(fine_session, need_refresh, 12);
    need_refresh = !r.first;
    std::fprintf(stderr, "mgopt fine_finish %d acc %d rms %.6f phi_m %.6g lam %.4g rel %.3e t %.1fs\n",
                 fstep, r.first ? 1 : 0, rms_f, phi_m_f, lambda, r.second, elapsed());
    std::fflush(stderr);
    if (r.first && is_noise_floor_plateau(prev_rms_f, rms_f, lambda, lambda_init, phi_d_f, phi_m_f, fine_plat)) {
      hit_noise_floor = true;
      break;
    }
    if (!r.first && lambda <= lambda_min) {
      hit_lambda_min = true;
      break;
    }
    if (rms_f > rms_target && (!r.first || r.second < 0.05 || lambda * phi_m_f > phi_d_f) && lambda > lambda_min) {
      const bool damp_plat = env_flag_enabled("PSMT2D_DAMP_PLATEAU_COOL");
      double ratio = std::max(0.1, std::min(0.5, target_phi_d / phi_d_f));
      if (damp_plat && fine_plat > 0) ratio = 0.5;
      lambda = std::max(lambda_min, lambda * ratio);
    }
  }
}

// Solves one tau_H-corrected coarse subproblem for the MG/Opt V-cycle and returns
// whether the coarse surrogate already converged locally.
bool MgoptDriver::solve_mgopt_coarse_subproblem(const Vector& m_c0, const Vector& r_H) {
  const size_t ne_c = coarse_e.full_idx.size();
  m_c = m_c0;
  bool coarse_converged = false;
  HP3DataSession coarse_session(coarse_mesh, data, freqs, req_c);

  double pd_c = 0.0, pm_c = 0.0;
  Vector raw_gc, res_c, irls_w_c;
  std::vector<Prediction> pred_c;
  Vector full_c = build_full_log10(coarse_mesh, coarse_e.full_idx, m_c);
  if (eval_session_data(coarse_session, full_c, true, pd_c, raw_gc, res_c, irls_w_c, pred_c) != 0) {
    throw std::runtime_error("coarse HP3 evaluate failed: " + error);
  }

  // First-order Nash MG/Opt gradient correction: tau_H = P^T g_h - g_H(m_c0).
  Vector g_dc(ne_c), hm_c, g_c0(ne_c), tau_H(ne_c);
  for (size_t i = 0; i < ne_c; ++i) g_dc[i] = raw_gc[static_cast<size_t>(coarse_e.full_idx[i])];
  ModelHessian H_c_cur;
  eval_model_term(ps_c, H_c, m_c, coarse_e.prior, pm_c, hm_c, H_c_cur, nonquad_model);
  const bool zero_tau = env_flag_enabled("PSMT2D_MGOPT_ZERO_TAU");
  for (size_t i = 0; i < ne_c; ++i) {
    g_c0[i] = g_dc[i] + lambda * hm_c[i];
    tau_H[i] = zero_tau ? 0.0 : (r_H[i] - g_c0[i]);
  }
  double psi_c = pd_c + lambda * pm_c;

  for (int cstep = 1; cstep <= 5; ++cstep) {
    ++global_step;
    const Vector freq_energy_c = compute_freq_energy(res_c, irls_w_c);
    const std::vector<int> weights = use_selected_jvp
                                         ? importance_frequency_weights(freq_energy_c, global_step)
                                         : std::vector<int>{};
    Vector g_psi(ne_c);
    for (size_t i = 0; i < ne_c; ++i) g_psi[i] = g_dc[i] + lambda * hm_c[i] + tau_H[i];

    const ModelHessian& H_c_use = nonquad_model ? H_c_cur : H_c;
    const double gd2 = dot(g_dc, g_dc);
    const double hmax_c = nonquad_model ? diag_p95_of(H_c_use) : coarse_e.hmax;
    const Vector d_prec_c = build_prec_diag(coarse_session, full_c, coarse_e.full_idx,
                                            irls_w_c, Vector(), lambda, hmax_c, gd2, pd_c);
    FactoredModelPreconditioner prec_c(H_c_use, lambda, d_prec_c);
    const Vector dm_c = solve_gncg(H_c_use, prec_c, lambda, m_c, g_psi, log_min, log_max,
                                   full_c, coarse_e.full_idx, freq_index, weights, irls_w_c,
                                   coarse_session, 10, 0.05, error);
    const double slope = dot(g_psi, dm_c);
    if (!(slope < 0.0) || !std::isfinite(slope)) {
      coarse_converged = true;
      break;
    }

    double alpha = 1.0, max_dm = 0.0;
    for (size_t i = 0; i < ne_c; ++i) max_dm = std::max(max_dm, std::abs(dm_c[i]));
    if (max_dm > 1.0) alpha = 1.0 / max_dm;

    bool acc = false;
    Vector mc_tr(ne_c), fc_tr, rg_tr, rs_tr, iw_tr;
    std::vector<Prediction> pr_tr;
    double pd_tr = 0.0, pm_tr = 0.0, psi_tr = 0.0;
    for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
      double lin_tau = 0.0, act_slope = 0.0;
      for (size_t i = 0; i < ne_c; ++i) {
        mc_tr[i] = std::max(log_min, std::min(log_max, m_c[i] + alpha * dm_c[i]));
        lin_tau += tau_H[i] * (mc_tr[i] - m_c0[i]);
        act_slope += g_psi[i] * (mc_tr[i] - m_c[i]);
      }
      fc_tr = build_full_log10(coarse_mesh, coarse_e.full_idx, mc_tr);
      if (eval_session_data(coarse_session, fc_tr, false, pd_tr, rg_tr, rs_tr, iw_tr, pr_tr) != 0) {
        alpha *= 0.5;
        continue;
      }
      pm_tr = eval_model_energy(ps_c, H_c, mc_tr, coarse_e.prior);
      psi_tr = pd_tr + lambda * pm_tr + lin_tau;
      if (act_slope < 0.0 && psi_tr <= psi_c + 1e-4 * act_slope) {
        acc = true;
        break;
      }
      alpha *= 0.5;
    }
    if (!acc) {
      coarse_converged = true;
      break;
    }
    const double rel_c = (psi_c - psi_tr) / std::max(1.0, std::abs(psi_c));
    m_c = std::move(mc_tr);
    full_c = std::move(fc_tr);
    pd_c = pd_tr;
    pm_c = pm_tr;
    psi_c = psi_tr;
    res_c = std::move(rs_tr);
    irls_w_c = std::move(iw_tr);
    if (rel_c < 0.05) {
      coarse_converged = true;
      break;
    }
    if (cstep == 5) break;
    if (eval_session_data(coarse_session, full_c, true, pd_c, raw_gc, res_c, irls_w_c, pred_c) != 0) break;
    for (size_t i = 0; i < ne_c; ++i) g_dc[i] = raw_gc[static_cast<size_t>(coarse_e.full_idx[i])];
    eval_model_term(ps_c, H_c, m_c, coarse_e.prior, pm_c, hm_c, H_c_cur, nonquad_model);
  }

  accumulate_coarse_counts(coarse_session);
  return coarse_converged;
}

// Phase 3: Feasible minimum-structure KKT polishing (min Phi_m s.t. Phi_d <= target_phi_d).
void MgoptDriver::run_phase3_min_structure_polish() {
  const bool morozov_p3 = env_flag_enabled("PSMT2D_MOROZOV_P3");
  if (!(rms_f <= rms_target && (control.minimum_structure_finish || morozov_p3))) return;
  const size_t ne_f = fine_e.full_idx.size();
  HP3DataSession fine_session(fine_mesh, data, freqs, req_f);
  Vector full_f = build_full_log10(fine_mesh, fine_e.full_idx, m_f);
  Vector raw_gf, res_f;
  std::vector<Prediction> pred_f;
  if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_gf, res_f, irls_w_f, pred_f) == 0) {
    for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_gf[static_cast<size_t>(fine_e.full_idx[i])];
    freq_energy_f = compute_freq_energy(res_f, irls_w_f);
    const int max_psteps = morozov_p3 ? 6 : 3;
    double lam_boost = 1.0;
    for (int pstep = 1; pstep <= max_psteps; ++pstep) {
      Vector gm_f;
      ModelHessian H_f_cur;
      eval_model_term(ps_f, H_f, m_f, fine_e.prior, phi_m_f, gm_f, H_f_cur, true);
      const ModelHessian& H_f_use = nonquad_model ? H_f_cur : H_f;
      const double hmax_f = nonquad_model ? diag_p95_of(H_f_use) : fine_e.hmax;
      FactoredModelPreconditioner prec_hm(H_f_use, 1.0, Vector(ne_f, 1e-8 * hmax_f));
      Vector hinv_gd;
      prec_hm.solve(g_d_f, hinv_gd);
      double lam_pol = kkt_polish_lambda(gm_f, g_d_f, hinv_gd, lambda);
      if (morozov_p3 && rms_f < 0.96 * rms_target) {
        // Active Morozov discrepancy-boundary continuation: when overfit (RMS < 0.96*target),
        // ramp lambda upward so GNCG pushes the model smoothly back onto the Occam boundary.
        const double gap_ratio = std::max(1.0, (target_phi_d / std::max(1e-12, phi_d_f)));
        lam_boost = std::min(64.0, std::max(lam_boost, 2.0) * std::min(4.0, 1.5 * gap_ratio));
        lam_pol = std::max(lam_pol, lambda * lam_boost);
      }

      Vector gf_pol(ne_f);
      for (size_t i = 0; i < ne_f; ++i) gf_pol[i] = g_d_f[i] + lam_pol * gm_f[i];
      ++global_step;
      const std::vector<int> weights = use_selected_jvp
                                           ? importance_frequency_weights(freq_energy_f, global_step)
                                           : std::vector<int>{};
      const double gd2 = dot(g_d_f, g_d_f);
      const double gamma = capped_lm_gamma(lam_pol, hmax_f, gd2, phi_d_f, ne_f);
      FactoredModelPreconditioner prec_pol(H_f_use, lam_pol, Vector(ne_f, gamma));
      const Vector pol_dir = solve_gncg(H_f_use, prec_pol, lam_pol, m_f, gf_pol, log_min, log_max,
                                        full_f, fine_e.full_idx, freq_index, weights, irls_w_f,
                                        fine_session, 10, 0.05, error);

      bool pol_acc = false;
      double rel_pm = 0.0, max_dlog = 0.0;
      const double pol_slope = dot(gf_pol, pol_dir);
      if (pol_slope < 0.0 && std::isfinite(pol_slope)) {
        double alpha = 1.0, max_s = 0.0;
        for (size_t i = 0; i < ne_f; ++i) max_s = std::max(max_s, std::abs(pol_dir[i]));
        if (max_s > 1.0) alpha = 1.0 / max_s;
        Vector mf_tr(ne_f), iw_tr;
        double pd_tr = 0.0, pm_tr = 0.0;
        for (int bt = 0; bt < 8 && alpha > 1e-4; ++bt) {
          for (size_t i = 0; i < ne_f; ++i) {
            mf_tr[i] = std::max(log_min, std::min(log_max, m_f[i] + alpha * pol_dir[i]));
          }
          const Vector full_tr = build_full_log10(fine_mesh, fine_e.full_idx, mf_tr);
          if (eval_session_data(fine_session, full_tr, false, pd_tr, raw_gf, res_f, iw_tr, pred_f) != 0) {
            alpha *= 0.5;
            continue;
          }
          pm_tr = eval_model_energy(ps_f, H_f, mf_tr, fine_e.prior);
          if (pd_tr <= target_phi_d && pm_tr < phi_m_f) {
            pol_acc = true;
            rel_pm = (phi_m_f - pm_tr) / std::max(1e-12, phi_m_f);
            for (size_t i = 0; i < ne_f; ++i) max_dlog = std::max(max_dlog, std::abs(mf_tr[i] - m_f[i]));
            m_f = std::move(mf_tr);
            full_f = full_tr;
            phi_d_f = pd_tr;
            phi_m_f = pm_tr;
            irls_w_f = std::move(iw_tr);
            lambda = lam_pol;
            rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
            accepted_pred = std::move(pred_f);
            log_rows.push_back(MgoptLogRow{static_cast<int>(log_rows.size()), rms_f, lambda, phi_d_f, phi_m_f, max_dlog});
            break;
          }
          alpha *= 0.5;
        }
      }
      std::fprintf(stderr, "mgopt min_struct %d acc %d rms %.6f phi_m %.6g lam %.4g rel_pm %.3e t %.1fs\n",
                   pstep, pol_acc ? 1 : 0, rms_f, phi_m_f, lambda, rel_pm, elapsed());
      std::fflush(stderr);
      if (!pol_acc) {
        if (morozov_p3 && lam_boost > 1.5) {
          lam_boost *= 0.25;
          continue;
        }
        break;
      }
      if (rel_pm < (morozov_p3 ? 0.015 : 0.02) || (morozov_p3 && rms_f >= 0.98 * rms_target) || pstep == max_psteps) break;
      if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_gf, res_f, irls_w_f, pred_f) != 0) break;
      for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_gf[static_cast<size_t>(fine_e.full_idx[i])];
      freq_energy_f = compute_freq_energy(res_f, irls_w_f);
    }
  }
  accumulate_fine_counts(fine_session);
}

}  // namespace mgopt_detail
}  // namespace inv2d
