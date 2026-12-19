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

// Phase 2: Fine-grid verification, optional two-grid MG/Opt V-cycles, and fine GNCG finish.
bool MgoptDriver::run_phase2_fine_verify_and_vcycles() {
  const size_t ne_f = fine_e.full_idx.size();
  const size_t ne_c = coarse_e.full_idx.size();
  bool fine_session_ready = false;

  // 2a) Verify the prolonged FMG model on the fine mesh (or initialize directly on the fine
  //     mesh when PSMT2D_SKIP_COARSE=1 for ablation). Reuse the factored fine session directly
  //     for GNCG finish when rms < 2x target or when V-cycles are disabled.
  {
    HP3DataSession fine_session(fine_mesh, data, freqs, req_f);
    std::string sel_err;
    if (skip_coarse_fmg) {
      use_selected_jvp = !force_full_freq && fine_session.supports_selected_jvp(sel_err);
    }
    Vector raw_g, res;
    Vector full_f = build_full_log10(fine_mesh, fine_e.full_idx, m_f);
    if (skip_coarse_fmg) {
      if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_g, res, irls_w_f, accepted_pred) != 0) {
        return false;
      }
      for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_g[static_cast<size_t>(fine_e.full_idx[i])];
      rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
      double total_bg_shift = 0.0;
      for (int bg_it = 1; bg_it <= 3 && rms_f > rms_target; ++bg_it) {
        double g1 = 0.0;
        for (size_t i = 0; i < ne_f; ++i) g1 += g_d_f[i];
        Vector ones_full(full_f.size(), 0.0), j1;
        for (size_t i = 0; i < ne_f; ++i) ones_full[static_cast<size_t>(fine_e.full_idx[i])] = 1.0;
        if (fine_session.jvp(full_f, ones_full, j1, error) != 0) break;
        double h1 = 0.0;
        for (size_t i = 0; i < j1.size(); ++i) {
          const double w = (i < irls_w_f.size()) ? irls_w_f[i] : 1.0;
          h1 += 2.0 * w * j1[i] * j1[i];
        }
        if (!(h1 > 1e-12) || !std::isfinite(h1)) break;
        const double dc = std::max(-1.5, std::min(1.5, -g1 / h1));
        if (std::abs(dc) < 0.03) break;
        double alpha = 1.0;
        bool bg_acc = false;
        Vector mf_tr(ne_f), ff_tr, rg_tr, rs_tr, iw_tr;
        std::vector<Prediction> pr_tr;
        double pd_tr = 0.0;
        for (int bt = 0; bt < 5 && alpha > 1e-3; ++bt) {
          for (size_t i = 0; i < ne_f; ++i) mf_tr[i] = std::max(log_min, std::min(log_max, m_f[i] + alpha * dc));
          ff_tr = build_full_log10(fine_mesh, fine_e.full_idx, mf_tr);
          if (eval_session_data(fine_session, ff_tr, false, pd_tr, rg_tr, rs_tr, iw_tr, pr_tr) != 0) {
            alpha *= 0.5;
            continue;
          }
          if (pd_tr < phi_d_f * (1.0 - 1e-4)) {
            bg_acc = true;
            total_bg_shift += alpha * dc;
            m_f = std::move(mf_tr);
            full_f = std::move(ff_tr);
            phi_d_f = pd_tr;
            res = std::move(rs_tr);
            irls_w_f = std::move(iw_tr);
            accepted_pred = std::move(pr_tr);
            rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
            break;
          }
          alpha *= 0.5;
        }
        std::fprintf(stderr, "fine_only_bg_align %d acc %d dc %+.4f rms_f %.6f t %.1fs\n",
                     bg_it, bg_acc ? 1 : 0, alpha * dc, rms_f, elapsed());
        std::fflush(stderr);
        if (!bg_acc) {
          eval_session_data(fine_session, full_f, false, phi_d_f, raw_g, res, irls_w_f, accepted_pred);
          break;
        }
        if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_g, res, irls_w_f, accepted_pred) != 0) break;
        for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_g[static_cast<size_t>(fine_e.full_idx[i])];
        if (rms_f <= rms_target) break;
      }
      if (control.reference.empty() && std::abs(total_bg_shift) > 0.0) {
        for (double& v : fine_e.prior) v = std::max(log_min, std::min(log_max, v + total_bg_shift));
      }
      {
        double bg_log10 = 0.0;
        for (double v : m_f) bg_log10 += v;
        bg_log10 /= std::max<double>(1.0, static_cast<double>(m_f.size()));
        if (!init_v3_regularization(fine_session, full_f, /*sess_is_fine=*/true, bg_log10)) return false;
      }
      Vector hmf_init;
      ModelHessian H_f_cur;
      eval_model_term(ps_f, H_f, m_f, fine_e.prior, phi_m_f, hmf_init, H_f_cur, nonquad_model);
      const double lam_fallback = phi_d_f / ps_f.unit_shift_energy();
      const ModelHessian& H_f_init = nonquad_model ? H_f_cur : H_f;
      if (control.lambda_auto) {
        const double gd_norm = std::sqrt(dot(g_d_f, g_d_f));
        double ut_hd_u = 0.0;
        if (gd_norm > 1e-24) {
          Vector u_full(full_f.size(), 0.0), ju_dir;
          for (size_t i = 0; i < ne_f; ++i) u_full[static_cast<size_t>(fine_e.full_idx[i])] = g_d_f[i] / gd_norm;
          if (fine_session.jvp(full_f, u_full, ju_dir, error) == 0) {
            for (size_t i = 0; i < ju_dir.size(); ++i) {
              const double w = (i < irls_w_f.size()) ? irls_w_f[i] : 1.0;
              ut_hd_u += 2.0 * w * ju_dir[i] * ju_dir[i];
            }
          }
        }
        Vector q(ne_f), hq;
        for (size_t i = 0; i < ne_f; ++i) q[i] = (i & 1u) ? -1.0 : 1.0;
        double qn = std::sqrt(dot(q, q));
        for (double& v : q) v /= std::max(1e-24, qn);
        double lam_max_hm = 0.0;
        for (int pit = 0; pit < 6; ++pit) {
          hessian_times(H_f_init, q, hq);
          lam_max_hm = dot(q, hq);
          qn = std::sqrt(dot(hq, hq));
          if (!(qn > 1e-24)) break;
          for (size_t i = 0; i < ne_f; ++i) q[i] = hq[i] / qn;
        }
        lambda = rayleigh_gn_lambda0(ut_hd_u, lam_max_hm, lam_fallback);
      } else {
        lambda = control.lambda0;
      }
      if (!(lambda > 0.0) || !std::isfinite(lambda)) lambda = lam_fallback;
      lambda_init = lambda;
      freq_energy_f = compute_freq_energy(res, irls_w_f);
      log_rows.push_back(MgoptLogRow{0, rms_f, lambda, phi_d_f, phi_m_f, 0.0});
      std::fprintf(stderr, "fine_only_init rms %.6f phi_d %.6g phi_m %.6g lambda %.6g t %.1fs\n",
                   rms_f, phi_d_f, phi_m_f, lambda, elapsed());
      std::fflush(stderr);
      use_coarse_mg = false;
      fine_session_ready = true;
      if (rms_f > rms_target && !hit_noise_floor) {
        run_fine_finish_loop(fine_session, false);
      }
    } else {
      if (eval_session_data(fine_session, full_f, false, phi_d_f, raw_g, res, irls_w_f, accepted_pred) != 0) {
        return false;
      }
      rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
      phi_m_f = eval_model_energy(ps_f, H_f, m_f, fine_e.prior);
      log_rows.push_back(MgoptLogRow{0, rms_f, lambda, phi_d_f, phi_m_f, 0.0});
      std::fprintf(stderr, "fmg_fine_check rms %.6f phi_d %.6g phi_m %.6g lambda %.6g t %.1fs\n",
                   rms_f, phi_d_f, phi_m_f, lambda, elapsed());
      std::fflush(stderr);

      if (rms_f > rms_target && !hit_noise_floor) {
        Vector te_mask;
        size_t n_te = 0;
        if (build_inductive_te_mask(te_mask, n_te)) {
          // Gentle coarse-floor inductive guard: if coarse mesh could not resolve TE to
          // <= 2.0 * rms_target, take up to 4 brief fine TE steps before assimilating full TE+TM.
          double pd_te = 0.0;
          for (size_t i = 0; i < data.size(); ++i) {
            if (te_mask[i] > 0.0) pd_te += res[i] * res[i];
          }
          double rms_te = std::sqrt(pd_te / static_cast<double>(n_te));
          const double te_goal = 2.0 * rms_target;
          std::fprintf(stderr, "if_mgopt_fine_check rms_te %.6f goal %.4f full_rms %.6f lam %.4g t %.1fs\n",
                       rms_te, te_goal, rms_f, lambda, elapsed());
          std::fflush(stderr);
          if (rms_te > te_goal) {
            Vector raw_gte, res_te, iw_te;
            std::vector<Prediction> pr_te;
            if (eval_session_data_masked(fine_session, full_f, true, te_mask, pd_te, raw_gte, res_te, iw_te, pr_te) == 0) {
              Vector g_dte(ne_f);
              for (size_t i = 0; i < ne_f; ++i) g_dte[i] = raw_gte[static_cast<size_t>(fine_e.full_idx[i])];
              double lam_te = std::max(lambda, std::min(1000.0, 0.25 * pd_te / std::max(1.0, phi_m_f)));
              int te_plat = 0;
              for (int tstep = 1; tstep <= 4 && rms_te > te_goal; ++tstep) {
                Vector hmf, gf_te(ne_f);
                ModelHessian H_f_cur;
                eval_model_term(ps_f, H_f, m_f, fine_e.prior, phi_m_f, hmf, H_f_cur, nonquad_model);
                const ModelHessian& H_use = nonquad_model ? H_f_cur : H_f;
                for (size_t i = 0; i < ne_f; ++i) gf_te[i] = g_dte[i] + lam_te * hmf[i];
                ++global_step;
                const Vector fe_te = compute_freq_energy(res_te, iw_te);
                const std::vector<int> weights = use_selected_jvp
                                                     ? importance_frequency_weights(fe_te, global_step)
                                                     : std::vector<int>{};
                const double gd2 = dot(g_dte, g_dte);
                const double hmax_f = nonquad_model ? diag_max_of(H_use) : fine_e.hmax;
                const Vector d_prec_te = build_prec_diag(fine_session, full_f, fine_e.full_idx,
                                                         iw_te, te_mask, lam_te, hmax_f, gd2, pd_te);
                FactoredModelPreconditioner prec_te(H_use, lam_te, d_prec_te);
                const Vector dte = solve_gncg(H_use, prec_te, lam_te, m_f, gf_te, log_min, log_max,
                                              full_f, fine_e.full_idx, freq_index, weights, iw_te,
                                              fine_session, 12, 0.05, error);
                const double slope = dot(gf_te, dte);
                const double phi_old = pd_te + lam_te * phi_m_f;
                const double prev_rms_te = rms_te;
                bool acc = false;
                double rel_te = 0.0;
                if (slope < 0.0 && std::isfinite(slope)) {
                  double alpha = 1.0, max_s = 0.0;
                  for (size_t i = 0; i < ne_f; ++i) max_s = std::max(max_s, std::abs(dte[i]));
                  if (max_s > 1.0) alpha = 1.0 / max_s;
                  Vector mf_tr(ne_f), rg_tr, rs_tr, iw_tr;
                  std::vector<Prediction> pr_tr;
                  double pd_tr = 0.0, pm_tr = 0.0;
                  for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
                    double act_s = 0.0;
                    for (size_t i = 0; i < ne_f; ++i) {
                      mf_tr[i] = std::max(log_min, std::min(log_max, m_f[i] + alpha * dte[i]));
                      act_s += gf_te[i] * (mf_tr[i] - m_f[i]);
                    }
                    const Vector full_tr = build_full_log10(fine_mesh, fine_e.full_idx, mf_tr);
                    if (eval_session_data_masked(fine_session, full_tr, false, te_mask, pd_tr, rg_tr, rs_tr, iw_tr, pr_tr) != 0) {
                      alpha *= 0.5;
                      continue;
                    }
                    pm_tr = eval_model_energy(ps_f, H_f, mf_tr, fine_e.prior);
                    if (act_s < 0.0 && pd_tr + lam_te * pm_tr <= phi_old + 1e-4 * act_s) {
                      acc = true;
                      rel_te = (phi_old - (pd_tr + lam_te * pm_tr)) / std::max(1.0, phi_old);
                      m_f = std::move(mf_tr);
                      full_f = full_tr;
                      pd_te = pd_tr;
                      phi_m_f = pm_tr;
                      res_te = std::move(rs_tr);
                      iw_te = std::move(iw_tr);
                      rms_te = std::sqrt(pd_te / static_cast<double>(n_te));
                      break;
                    }
                    alpha *= 0.5;
                  }
                }
                std::fprintf(stderr, "if_mgopt_fine_te %d acc %d rms_te %.6f phi_m %.6g lam %.4g rel %.3e t %.1fs\n",
                             tstep, acc ? 1 : 0, rms_te, phi_m_f, lam_te, rel_te, elapsed());
                std::fflush(stderr);
                if (!acc && lam_te <= lambda_min) break;
                if (acc && is_noise_floor_plateau(prev_rms_te, rms_te, lam_te, lambda_init, pd_te, phi_m_f, te_plat)) break;
                if (rms_te <= te_goal) break;
                if (acc) {
                  if (eval_session_data_masked(fine_session, full_f, true, te_mask, pd_te, raw_gte, res_te, iw_te, pr_te) != 0) break;
                  for (size_t i = 0; i < ne_f; ++i) g_dte[i] = raw_gte[static_cast<size_t>(fine_e.full_idx[i])];
                }
                const double tgt_te = static_cast<double>(n_te) * rms_target * rms_target;
                if ((!acc || rel_te < 0.05 || lam_te * phi_m_f > pd_te) && lam_te > lambda_min) {
                  const double ratio = std::max(0.1, std::min(0.5, tgt_te / std::max(1.0, pd_te)));
                  lam_te = std::max(lambda_min, lam_te * ratio);
                }
              }
            }
          }
          // Evaluate full exact TE+TM and set energy-continuous regularization weight.
          if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_g, res, irls_w_f, accepted_pred) != 0) {
            return false;
          }
          for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_g[static_cast<size_t>(fine_e.full_idx[i])];
          freq_energy_f = compute_freq_energy(res, irls_w_f);
          phi_m_f = eval_model_energy(ps_f, H_f, m_f, fine_e.prior);
          rms_f = std::sqrt(phi_d_f / static_cast<double>(data.size()));
          const double lam_energy = 0.20 * phi_d_f / std::max(1.0, phi_m_f);
          lambda = std::max(lambda_min, std::min(lambda_init, lam_energy));
          lambda_init = std::max(lambda_init, lambda);
          log_rows.push_back(MgoptLogRow{static_cast<int>(log_rows.size()), rms_f, lambda, phi_d_f, phi_m_f, 0.0});
          std::fprintf(stderr, "if_mgopt_full_start rms %.6f phi_d %.6g phi_m %.6g lam %.4g t %.1fs\n",
                       rms_f, phi_d_f, phi_m_f, lambda, elapsed());
          std::fflush(stderr);
          if (rms_f <= rms_target) {
            fine_session_ready = true;
          } else if (rms_f < 2.0 * rms_target || skip_vcycle) {
            use_coarse_mg = false;
            fine_session_ready = true;
            run_fine_finish_loop(fine_session, false);
          }
        } else {
          if (eval_session_data(fine_session, full_f, true, phi_d_f, raw_g, res, irls_w_f, accepted_pred) != 0) {
            return false;
          }
          for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_g[static_cast<size_t>(fine_e.full_idx[i])];
          freq_energy_f = compute_freq_energy(res, irls_w_f);
          if (skin_coarse_factor > 0.0) {
            // Energy-continuous lambda lift when transitioning from skin-depth-masked coarse FMG to full-band fine grid.
            const double lam_energy = 0.25 * phi_d_f / std::max(1.0, phi_m_f);
            lambda = std::max(lambda, std::min(lambda_init, lam_energy));
            lambda_init = std::max(lambda_init, lambda);
          }
          if (rms_f < 2.0 * rms_target || skip_vcycle) {
            if (skip_vcycle && env_flag_enabled("PSMT2D_SKIP_VCYCLE_RESCALE_LAM")) {
              Vector qf(ne_f), hqf;
              for (size_t i = 0; i < ne_f; ++i) qf[i] = (i & 1u) ? -1.0 : 1.0;
              double qnf = std::sqrt(dot(qf, qf));
              for (double& v : qf) v /= std::max(1e-24, qnf);
              double lam_max_hf = 0.0;
              for (int pit = 0; pit < 6; ++pit) {
                hessian_times(H_f, qf, hqf);
                lam_max_hf = dot(qf, hqf);
                qnf = std::sqrt(dot(hqf, hqf));
                if (!(qnf > 1e-24)) break;
                for (size_t i = 0; i < ne_f; ++i) qf[i] = hqf[i] / qnf;
              }
              const double gd2_f = dot(g_d_f, g_d_f);
              const double gfn = std::sqrt(gd2_f);
              double ut_hd_uf = 0.0;
              if (gfn > 1e-24) {
                Vector full_u(fine_mesh.y.size(), 0.0);
                for (size_t i = 0; i < ne_f; ++i) full_u[static_cast<size_t>(fine_e.full_idx[i])] = g_d_f[i] / gfn;
                Vector ju_f;
                if (fine_session.jvp(full_f, full_u, ju_f, error) == 0 && ju_f.size() == data.size()) {
                  for (size_t i = 0; i < ju_f.size(); ++i) {
                    const double w = (i < irls_w_f.size()) ? irls_w_f[i] : 1.0;
                    ut_hd_uf += 2.0 * w * ju_f[i] * ju_f[i];
                  }
                }
              }
              const double lam_recal = rayleigh_gn_lambda0(ut_hd_uf, lam_max_hf,
                  std::max(lambda_min, phi_d_f / std::max(1.0e-12, ps_f.unit_shift_energy())));
              if (lam_recal > lambda) {
                lambda = lam_recal;
                lambda_init = std::max(lambda_init, lambda);
              }
            }
            use_coarse_mg = false;
            fine_session_ready = true;
            run_fine_finish_loop(fine_session, false);
          }
        }
      }
    }
    accumulate_fine_counts(fine_session);
  }

  // 2b) Two-grid MG/Opt V-cycles with exact first-order tau_H correction when rms >= 2 * target.
  int mgopt_low_gain_steps = 0;
  for (int cycle = 1; cycle <= max_outer && rms_f > rms_target && use_coarse_mg && !hit_noise_floor; ++cycle) {
    Vector hm_f, g_f(ne_f);
    ModelHessian H_f_unused;
    eval_model_term(ps_f, H_f, m_f, fine_e.prior, phi_m_f, hm_f, H_f_unused, false);
    for (size_t i = 0; i < ne_f; ++i) g_f[i] = g_d_f[i] + lambda * hm_f[i];

    Vector m_c0 = prolong_linear_ps(pull_f2c, coarse_e.remap, ne_c, m_f);
    for (double& v : m_c0) v = std::max(log_min, std::min(log_max, v));
    const Vector r_H = restrict_linear_ps_transpose(pull_c2f, fine_e.full_idx, fine_mesh.y.size(), g_f);

    const bool coarse_converged = solve_mgopt_coarse_subproblem(m_c0, r_H);

    Vector e_c(ne_c);
    for (size_t i = 0; i < ne_c; ++i) e_c[i] = m_c[i] - m_c0[i];
    const Vector d_f = prolong_linear_ps(pull_c2f, fine_e.remap, ne_f, e_c);
    const double fine_slope = dot(g_f, d_f);
    const double phi_f_old = phi_d_f + lambda * phi_m_f;
    bool coarse_accepted = false;
    double rel_f = 0.0, max_dlog = 0.0;

    {
      HP3DataSession fine_session(fine_mesh, data, freqs, req_f);
      if (fine_slope < 0.0 && std::isfinite(fine_slope)) {
        double alpha = 1.0, max_df = 0.0;
        for (size_t i = 0; i < ne_f; ++i) max_df = std::max(max_df, std::abs(d_f[i]));
        if (max_df > 1.0) alpha = 1.0 / max_df;
        Vector mf_tr(ne_f), raw_gf, res_f, iw_tr;
        std::vector<Prediction> pred_f;
        double pd_tr = 0.0, pm_tr = 0.0;
        for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
          double act_slope = 0.0;
          for (size_t i = 0; i < ne_f; ++i) {
            mf_tr[i] = std::max(log_min, std::min(log_max, m_f[i] + alpha * d_f[i]));
            act_slope += g_f[i] * (mf_tr[i] - m_f[i]);
          }
          const Vector full_tr = build_full_log10(fine_mesh, fine_e.full_idx, mf_tr);
          if (eval_session_data(fine_session, full_tr, false, pd_tr, raw_gf, res_f, iw_tr, pred_f) != 0) {
            alpha *= 0.5;
            continue;
          }
          pm_tr = eval_model_energy(ps_f, H_f, mf_tr, fine_e.prior);
          if (act_slope < 0.0 && pd_tr + lambda * pm_tr <= phi_f_old + 1e-4 * act_slope) {
            coarse_accepted = true;
            rel_f = (phi_f_old - (pd_tr + lambda * pm_tr)) / std::max(1.0, phi_f_old);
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
                throw std::runtime_error("fine adjoint after coarse correction failed: " + error);
              }
              for (size_t i = 0; i < ne_f; ++i) g_d_f[i] = raw_gf[static_cast<size_t>(fine_e.full_idx[i])];
              freq_energy_f = compute_freq_energy(res_f, irls_w_f);
            }
            break;
          }
          alpha *= 0.5;
        }
      }

      std::fprintf(stderr, "mgopt vcycle %d acc %d rms %.6f phi_m %.6g lam %.4g rel %.3e f_fwd %zu c_fwd %zu t %.1fs\n",
                   cycle, coarse_accepted ? 1 : 0, rms_f, phi_m_f, lambda, rel_f,
                   fine_fwd + fine_session.full_forward_calls(), coarse_fwd, elapsed());
      std::fflush(stderr);

      if (rms_f > rms_target) {
        const bool reg_dom = (lambda * phi_m_f > 0.5 * phi_d_f);
        if (should_handoff_mgopt_to_fine(coarse_accepted, rel_f, rms_f, rms_target, reg_dom, &mgopt_low_gain_steps)) {
          use_coarse_mg = false;
          if (coarse_accepted && (lambda * phi_m_f > phi_d_f) && lambda > lambda_min) {
            const double ratio = std::max(0.1, std::min(0.5, target_phi_d / phi_d_f));
            lambda = std::max(lambda_min, lambda * ratio);
          }
          const std::pair<bool, double> sm = run_fine_step(fine_session, !coarse_accepted, 12);
          std::fprintf(stderr, "mgopt handoff_to_fine acc %d rms %.6f phi_m %.6g lam %.4g rel %.3e t %.1fs\n",
                       sm.first ? 1 : 0, rms_f, phi_m_f, lambda, sm.second, elapsed());
          fine_session_ready = true;
          if (rms_f > rms_target && !hit_noise_floor) {
            run_fine_finish_loop(fine_session, !sm.first);
          }
        } else if (coarse_converged && (lambda * phi_m_f > phi_d_f) && lambda > lambda_min) {
          const double ratio = std::max(0.1, std::min(0.5, target_phi_d / phi_d_f));
          lambda = std::max(lambda_min, lambda * ratio);
        } else if (rel_f < 0.08) {
          if ((lambda * phi_m_f > 0.5 * phi_d_f) && lambda > lambda_min) {
            const double ratio = std::max(0.1, std::min(0.5, target_phi_d / phi_d_f));
            lambda = std::max(lambda_min, lambda * ratio);
          } else {
            const std::pair<bool, double> sm = run_fine_step(fine_session, false, 6);
            if (rms_f > rms_target && (!sm.first || sm.second < 0.05) && lambda > lambda_min) {
              const double ratio = std::max(0.1, std::min(0.5, target_phi_d / phi_d_f));
              lambda = std::max(lambda_min, lambda * ratio);
            }
          }
        }
      }
      accumulate_fine_counts(fine_session);
    }
  }

  // 2c) Fine-grid GNCG finish after V-cycle handoff.
  if (rms_f > rms_target && !use_coarse_mg && !fine_session_ready && !hit_noise_floor) {
    HP3DataSession fine_session(fine_mesh, data, freqs, req_f);
    run_fine_finish_loop(fine_session, true);
    accumulate_fine_counts(fine_session);
  }
  return true;
}

}  // namespace mgopt_detail
}  // namespace inv2d
