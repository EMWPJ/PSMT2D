// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.


#include "inv2d/nested_mgopt.hpp"
#include "inv2d/nested_mgopt_driver.hpp"
#include "inv2d/misfit.hpp"
#include "inv2d/profiled_coarse_gauss_newton.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

namespace inv2d {
namespace mgopt_detail {

// Evaluates per-datum weighted misfit and optional adjoint gradient on a retained session.
int MgoptDriver::eval_session_data_masked(HP3DataSession& sess, const Vector& full_m, bool with_grad,
                             const Vector& data_mask, double& phi_out, Vector& raw_grad_out,
                             Vector& res_out, Vector& irls_w_out, std::vector<Prediction>& pred_out) {
  if (data_mask.empty()) {
    return eval_session_data(sess, full_m, with_grad, phi_out, raw_grad_out, res_out, irls_w_out, pred_out);
  }
  double l2_phi = 0.0;
  Vector dummy_g;
  if (sess.evaluate(full_m, false, l2_phi, dummy_g, res_out, pred_out, error) != 0) return 1;
  if (data_mask.size() != res_out.size()) {
    error = "eval_session_data_masked: data_mask size mismatch";
    return 1;
  }
  Vector gcov;
  if (huber_delta > 0.0) {
    huber_misfit_and_weights(res_out, huber_delta, phi_out, gcov, irls_w_out);
  } else {
    const size_t n = res_out.size();
    gcov.resize(n);
    irls_w_out.assign(n, 1.0);
    for (size_t i = 0; i < n; ++i) gcov[i] = 2.0 * res_out[i];
  }
  phi_out = 0.0;
  for (size_t i = 0; i < res_out.size(); ++i) {
    const double wm = data_mask[i];
    if (wm <= 0.0) {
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

// Detects joint TE+TM surveys and builds the static-shift-free inductive (TE) mask.
bool MgoptDriver::build_inductive_te_mask(Vector& te_mask, size_t& n_te) const {
  te_mask.assign(data.size(), 0.0);
  n_te = 0;
  bool has_tm = false;
  for (size_t i = 0; i < data.size(); ++i) {
    if (data[i].q == Quantity::Log10RhoTe || data[i].q == Quantity::PhaseTe) {
      te_mask[i] = 1.0;
      ++n_te;
    } else if (data[i].q == Quantity::Log10RhoTm || data[i].q == Quantity::PhaseTm) {
      has_tm = true;
    }
  }
  return (n_te > 0 && has_tm && n_te < data.size());
}

// Evaluates data misfit (L2 or Huber IRLS) and optionally the data gradient via VJP.
int MgoptDriver::eval_session_data(HP3DataSession& sess, const Vector& full_m, bool with_grad,
                      double& phi_out, Vector& raw_grad_out, Vector& res_out,
                      Vector& irls_w_out, std::vector<Prediction>& pred_out) {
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

// Aggregates weighted squared residuals per frequency for importance-sampled JVP.
Vector MgoptDriver::compute_freq_energy(const Vector& residual, const Vector& irls_w) const {
  Vector fe(freqs.size(), 0.0);
  for (size_t i = 0; i < residual.size() && i < freq_index.size(); ++i) {
    const double w = (i < irls_w.size()) ? irls_w[i] : 1.0;
    fe[freq_index[i]] += w * residual[i] * residual[i];
  }
  return fe;
}

void MgoptDriver::accumulate_coarse_counts(const HP3DataSession& s) {
  coarse_fwd += s.full_forward_calls();
  coarse_adj += s.adjoint_calls();
  coarse_jvp += s.jvp_calls();
}

void MgoptDriver::accumulate_fine_counts(const HP3DataSession& s) {
  fine_fwd += s.full_forward_calls();
  fine_adj += s.adjoint_calls();
  fine_jvp += s.jvp_calls();
}

// Phase 1a: 1-DOF uniform half-space Gauss-Newton pre-alignment on the coarse mesh.
// Removes gross prior-background bias with zero spatial roughness penalty before
// starting the full-space inversion.
double MgoptDriver::align_coarse_background(HP3DataSession& coarse_session, Vector& full_c,
                               double& pd_c, double& rms_c, Vector& g_dc,
                               Vector& res_c, Vector& irls_w_c,
                               std::vector<Prediction>& pred_c) {
  const size_t ne_c = coarse_e.full_idx.size();
  double total_bg_shift = 0.0;
  for (int bg_it = 1; bg_it <= 3 && rms_c > rms_target; ++bg_it) {
    double g1 = 0.0;
    for (size_t i = 0; i < ne_c; ++i) g1 += g_dc[i];
    Vector ones_full(full_c.size(), 0.0), j1;
    for (size_t i = 0; i < ne_c; ++i) {
      ones_full[static_cast<size_t>(coarse_e.full_idx[i])] = 1.0;
    }
    if (coarse_session.jvp(full_c, ones_full, j1, error) != 0) break;
    double h1 = 0.0;
    for (size_t i = 0; i < j1.size(); ++i) {
      const double w = (i < irls_w_c.size()) ? irls_w_c[i] : 1.0;
      h1 += 2.0 * w * j1[i] * j1[i];
    }
    if (!(h1 > 1e-12) || !std::isfinite(h1)) break;
    const double dc = std::max(-1.5, std::min(1.5, -g1 / h1));
    if (std::abs(dc) < 0.03) break;

    double alpha = 1.0;
    bool bg_acc = false;
    Vector mc_tr(ne_c), fc_tr, rg_tr, rs_tr, iw_tr;
    std::vector<Prediction> pr_tr;
    double pd_tr = 0.0;
    for (int bt = 0; bt < 5 && alpha > 1e-3; ++bt) {
      for (size_t i = 0; i < ne_c; ++i) {
        mc_tr[i] = std::max(log_min, std::min(log_max, m_c[i] + alpha * dc));
      }
      fc_tr = build_full_log10(coarse_mesh, coarse_e.full_idx, mc_tr);
      if (eval_session_data(coarse_session, fc_tr, false, pd_tr, rg_tr, rs_tr, iw_tr, pr_tr) != 0) {
        alpha *= 0.5;
        continue;
      }
      if (pd_tr < pd_c * (1.0 - 1e-4)) {
        bg_acc = true;
        total_bg_shift += alpha * dc;
        m_c = std::move(mc_tr);
        full_c = std::move(fc_tr);
        pd_c = pd_tr;
        res_c = std::move(rs_tr);
        irls_w_c = std::move(iw_tr);
        rms_c = std::sqrt(pd_c / static_cast<double>(data.size()));
        break;
      }
      alpha *= 0.5;
    }
    std::fprintf(stderr, "fmg_bg_align %d acc %d dc %+.4f total_shift %+.4f rms_c %.6f c_fwd %zu t %.1fs\n",
                 bg_it, bg_acc ? 1 : 0, alpha * dc, total_bg_shift, rms_c,
                 coarse_session.full_forward_calls(), elapsed());
    std::fflush(stderr);
    if (!bg_acc) {
      Vector raw_gc;
      eval_session_data(coarse_session, full_c, false, pd_c, raw_gc, res_c, irls_w_c, pred_c);
      break;
    }
    Vector raw_gc;
    if (eval_session_data(coarse_session, full_c, true, pd_c, raw_gc, res_c, irls_w_c, pred_c) != 0) break;
    for (size_t i = 0; i < ne_c; ++i) g_dc[i] = raw_gc[static_cast<size_t>(coarse_e.full_idx[i])];
    if (rms_c <= rms_target) break;
  }
  return total_bg_shift;
}

// Calibrates initial regularization weight lambda_0 by the directional Rayleigh quotient
// ratio (u^T H_d u) / (u^T H_m u) along the unit data gradient u = g_d / ||g_d||,
// which is invariant to tiny-triangle H2 outlier eigenvalues.
double MgoptDriver::calibrate_initial_lambda(HP3DataSession& coarse_session, const Vector& full_c,
                                const Vector& g_dc, const Vector& irls_w_c,
                                const ModelHessian& H_c_init, double lam_fallback) {
  const size_t ne_c = coarse_e.full_idx.size();
  if (!control.lambda_auto) return control.lambda0;

  const double gd_norm = std::sqrt(dot(g_dc, g_dc));
  double ut_hd_u = 0.0;
  double ut_hm_u = 0.0;
  if (gd_norm > 1e-24) {
    Vector u_earth(ne_c, 0.0), hu_earth;
    Vector u_full(full_c.size(), 0.0), ju_dir;
    for (size_t i = 0; i < ne_c; ++i) {
      u_earth[i] = g_dc[i] / gd_norm;
      u_full[static_cast<size_t>(coarse_e.full_idx[i])] = u_earth[i];
    }
    hessian_times(H_c_init, u_earth, hu_earth);
    ut_hm_u = dot(u_earth, hu_earth);
    if (coarse_session.jvp(full_c, u_full, ju_dir, error) == 0) {
      for (size_t i = 0; i < ju_dir.size(); ++i) {
        const double w = (i < irls_w_c.size()) ? irls_w_c[i] : 1.0;
        ut_hd_u += 2.0 * w * ju_dir[i] * ju_dir[i];
      }
    }
  }
  if (ut_hd_u > 0.0 && ut_hm_u > 1e-18 && std::isfinite(ut_hd_u) && std::isfinite(ut_hm_u)) {
    const double raw = ut_hd_u / ut_hm_u;
    const double lo = 0.02 * lam_fallback;
    const double hi = 5.0 * lam_fallback;
    return std::max(lo, std::min(hi, raw));
  }
  return lam_fallback;
}

// Phase 1: Coarse-grid FMG warm start followed by C1 prolongation to the fine grid.
bool MgoptDriver::run_phase1_coarse_fmg() {
  if (skip_coarse_fmg) {
    use_coarse_mg = false;
    return true;
  }
  const size_t ne_c = coarse_e.full_idx.size();
  const size_t ne_f = fine_e.full_idx.size();
  if (m_c.size() != ne_c) m_c = coarse_e.prior;

  // Single coarse session across Phase 1a (1-DOF alignment), coarse-mesh sensitivity
  // probing (reusing the already-factored m_bg system), and Phase 1b (coarse FMG).
  {
    HP3DataSession coarse_session(coarse_mesh, data, freqs, req_c);
    std::string sel_err;
    use_selected_jvp = !force_full_freq && coarse_session.supports_selected_jvp(sel_err);

    double pd_c = 0.0, pm_c = 0.0;
    Vector raw_gc, res_c, irls_w_c, hm_c;
    std::vector<Prediction> pred_c;
    Vector full_c = build_full_log10(coarse_mesh, coarse_e.full_idx, m_c);
    if (eval_session_data(coarse_session, full_c, true, pd_c, raw_gc, res_c, irls_w_c, pred_c) != 0) {
      return false;
    }
    Vector g_dc(ne_c);
    for (size_t i = 0; i < ne_c; ++i) g_dc[i] = raw_gc[static_cast<size_t>(coarse_e.full_idx[i])];
    double rms_c = std::sqrt(pd_c / static_cast<double>(data.size()));
    std::fprintf(stderr, "fmg_coarse_init rms_c %.6f phi_d_c %.6g transpose_rel %.3e huber %.3g t %.1fs\n",
                 rms_c, pd_c, transpose_rel, huber_delta, elapsed());
    std::fflush(stderr);

    const double total_bg_shift =
        align_coarse_background(coarse_session, full_c, pd_c, rms_c, g_dc, res_c, irls_w_c, pred_c);

    // Shift the uniform half-space prior to the data-optimal background when no
    // explicit reference model is provided, keeping Phi_m = 0 at the start.
    if (control.reference.empty() && std::abs(total_bg_shift) > 0.0) {
      for (double& v : coarse_e.prior) v = std::max(log_min, std::min(log_max, v + total_bg_shift));
      for (double& v : fine_e.prior) v = std::max(log_min, std::min(log_max, v + total_bg_shift));
    }

    // Compute mean background log10(rho) after 1-DOF alignment and build fixed background
    // sensitivity-weighted H1(+H2) regularization once on the already-factored coarse session.
    double bg_log10 = 0.0;
    for (double v : m_c) bg_log10 += v;
    bg_log10 /= std::max<double>(1.0, static_cast<double>(m_c.size()));
    const double rho_bg = std::pow(10.0, bg_log10);
    if (!init_v3_regularization(coarse_session, full_c, /*sess_is_fine=*/false, bg_log10)) return false;

    // Phase 1b: Inductive-First + Mesh-Aware Skin-Depth Coarse Frequency Masking:
    // 1) On joint TE+TM surveys (unless inductive_mode==1), optionally restrict Stage 1 to TE.
    // 2) When skin_coarse_factor > 0, mask frequencies whose skin depth delta(f, rho_bg)
    //    is smaller than skin_coarse_factor * h_surf_c to eliminate coarse high-freq overfitting.
    Vector te_mask;
    size_t n_te = 0;
    const bool use_inductive_homotopy = build_inductive_te_mask(te_mask, n_te);
    const Vector base_mask = use_inductive_homotopy ? te_mask : Vector();

    // Build 1 or 2 frequency bands for Stage 1 coarse FMG.
    struct Stage1Band {
      Vector mask;
      size_t n_obs = 0;
      size_t n_freqs = 0;
      int max_steps = 25;
      double stop_mult = 1.0;
    };
    std::vector<Stage1Band> bands;
    if (skin_coarse_factor > 0.0) {
      if (use_band1_lf && !use_inductive_homotopy) {
        Stage1Band b1;
        build_coarse_skin_mask(rho_bg, skin_coarse_factor, 0.5, base_mask, b1.mask, b1.n_obs, b1.n_freqs);
        b1.max_steps = 10;
        b1.stop_mult = 1.5;
        if (b1.n_obs > 0) bands.push_back(std::move(b1));
      }
      Stage1Band b2;
      build_coarse_skin_mask(rho_bg, skin_coarse_factor, 1.0, base_mask, b2.mask, b2.n_obs, b2.n_freqs);
      b2.max_steps = 20;
      b2.stop_mult = use_inductive_homotopy ? 2.0 : 1.15;
      if (b2.n_obs > 0) bands.push_back(std::move(b2));
    } else {
      Stage1Band b0;
      b0.mask = base_mask;
      b0.n_obs = use_inductive_homotopy ? n_te : data.size();
      b0.n_freqs = freqs.size();
      b0.max_steps = 25;
      b0.stop_mult = use_inductive_homotopy ? 2.0 : 1.0;
      bands.push_back(std::move(b0));
    }

    ModelHessian H_c_cur;
    for (size_t bidx = 0; bidx < bands.size(); ++bidx) {
      const Stage1Band& band = bands[bidx];
      const bool masked = !band.mask.empty();
      const int eval_rc = masked
          ? eval_session_data_masked(coarse_session, full_c, true, band.mask, pd_c, raw_gc, res_c, irls_w_c, pred_c)
          : eval_session_data(coarse_session, full_c, true, pd_c, raw_gc, res_c, irls_w_c, pred_c);
      if (eval_rc != 0) return false;
      for (size_t i = 0; i < ne_c; ++i) g_dc[i] = raw_gc[static_cast<size_t>(coarse_e.full_idx[i])];
      rms_c = std::sqrt(pd_c / static_cast<double>(band.n_obs));
      eval_model_term(ps_c, H_c, m_c, coarse_e.prior, pm_c, hm_c, H_c_cur, nonquad_model);
      const ModelHessian& H_c_init = nonquad_model ? H_c_cur : H_c;
      if (bidx == 0) {
        const double lam_fallback = pd_c / std::max(1e-12, mass_alpha * ps_c.unit_shift_energy());
        lambda = calibrate_initial_lambda(coarse_session, full_c, g_dc, irls_w_c, H_c_init, lam_fallback);
        if (!(lambda > 0.0) || !std::isfinite(lambda)) lambda = lam_fallback;
        lambda_init = lambda;
        std::fprintf(stderr, "fmg_lambda0_init lam %.4g fallback %.4g inductive_te %d skin_f %zu/%zu t %.1fs\n",
                     lambda, lam_fallback, use_inductive_homotopy ? 1 : 0, band.n_freqs, freqs.size(), elapsed());
      } else {
        const double lam_b = 0.25 * pd_c / std::max(1.0, pm_c);
        lambda = std::max(lambda, std::min(lambda_init, lam_b));
        std::fprintf(stderr, "fmg_band %zu start rms_c %.6f phi_m_c %.6g lam %.4g freqs %zu/%zu t %.1fs\n",
                     bidx + 1, rms_c, pm_c, lambda, band.n_freqs, freqs.size(), elapsed());
      }
      std::fflush(stderr);

      const double coarse_stop_rms = band.stop_mult * rms_target;
      int consec_reject = 0;
      int floor_steps = 0;
      int plateau_steps = 0;
      for (int fmg_it = 1; fmg_it <= band.max_steps && rms_c > coarse_stop_rms; ++fmg_it) {
        ++global_step;
        const Vector freq_energy_c = compute_freq_energy(res_c, irls_w_c);
        const std::vector<int> weights = use_selected_jvp
                                             ? importance_frequency_weights(freq_energy_c, global_step)
                                             : std::vector<int>{};
        Vector g_tot(ne_c);
        for (size_t i = 0; i < ne_c; ++i) g_tot[i] = g_dc[i] + lambda * hm_c[i];
        const ModelHessian& H_c_use = nonquad_model ? H_c_cur : H_c;
        const double gd2 = dot(g_dc, g_dc);
        const double hmax_c = nonquad_model ? diag_p95_of(H_c_use) : coarse_e.hmax;
        const Vector d_prec_c = build_prec_diag(coarse_session, full_c, coarse_e.full_idx,
                                                irls_w_c, band.mask, lambda, hmax_c, gd2, pd_c);
        FactoredModelPreconditioner prec_c(H_c_use, lambda, d_prec_c);
        const int cg_budget = 10;
        const double cg_rtol = 0.05;
        const Vector dm_c = solve_gncg(H_c_use, prec_c, lambda, m_c, g_tot, log_min, log_max,
                                       full_c, coarse_e.full_idx, freq_index, weights, irls_w_c,
                                       coarse_session, cg_budget, cg_rtol, error);

        const double slope = dot(g_tot, dm_c);
        const double phi_old = pd_c + lambda * pm_c;
        const double prev_rms_c = rms_c;
        bool acc = false;
        double rel_c = 0.0;
        if (slope < 0.0 && std::isfinite(slope)) {
          double alpha = 1.0, max_dm = 0.0;
          for (size_t i = 0; i < ne_c; ++i) max_dm = std::max(max_dm, std::abs(dm_c[i]));
          if (max_dm > 1.0) alpha = 1.0 / max_dm;
          Vector mc_tr(ne_c), fc_tr, rg_tr, rs_tr, iw_tr;
          std::vector<Prediction> pr_tr;
          double pd_tr = 0.0, pm_tr = 0.0;
          for (int bt = 0; bt < 6 && alpha > 1e-4; ++bt) {
            double act_s = 0.0;
            for (size_t i = 0; i < ne_c; ++i) {
              mc_tr[i] = std::max(log_min, std::min(log_max, m_c[i] + alpha * dm_c[i]));
              act_s += g_tot[i] * (mc_tr[i] - m_c[i]);
            }
            fc_tr = build_full_log10(coarse_mesh, coarse_e.full_idx, mc_tr);
            const int erc = masked
                                ? eval_session_data_masked(coarse_session, fc_tr, false, band.mask, pd_tr, rg_tr, rs_tr, iw_tr, pr_tr)
                                : eval_session_data(coarse_session, fc_tr, false, pd_tr, rg_tr, rs_tr, iw_tr, pr_tr);
            if (erc != 0) {
              alpha *= 0.5;
              continue;
            }
            pm_tr = eval_model_energy(ps_c, H_c, mc_tr, coarse_e.prior);
            if (act_s < 0.0 && pd_tr + lambda * pm_tr <= phi_old + 1e-4 * act_s) {
              acc = true;
              rel_c = (phi_old - (pd_tr + lambda * pm_tr)) / std::max(1.0, phi_old);
              m_c = std::move(mc_tr);
              full_c = std::move(fc_tr);
              pd_c = pd_tr;
              pm_c = pm_tr;
              res_c = std::move(rs_tr);
              irls_w_c = std::move(iw_tr);
              rms_c = std::sqrt(pd_c / static_cast<double>(band.n_obs));
              break;
            }
            alpha *= 0.5;
          }
        }
        std::fprintf(stderr, "fmg_coarse_full %d acc %d rms_c %.6f phi_m_c %.6g lam %.4g rel %.3e c_fwd %zu t %.1fs\n",
                     fmg_it, acc ? 1 : 0, rms_c, pm_c, lambda, rel_c,
                     coarse_session.full_forward_calls(), elapsed());
        std::fflush(stderr);
        if (rms_c <= coarse_stop_rms) break;
        if (!acc) {
          ++consec_reject;
          if (lambda > lambda_min && consec_reject <= 2) {
            lambda = std::max(lambda_min, 0.5 * lambda);
            floor_steps = 0;
            const int erc = masked
                                ? eval_session_data_masked(coarse_session, full_c, false, band.mask, pd_c, raw_gc, res_c, irls_w_c, pred_c)
                                : eval_session_data(coarse_session, full_c, false, pd_c, raw_gc, res_c, irls_w_c, pred_c);
            if (erc != 0) break;
            continue;
          }
          break;
        }
        consec_reject = 0;
        if (is_noise_floor_plateau(prev_rms_c, rms_c, lambda, lambda_init, pd_c, pm_c, plateau_steps)) {
          std::fprintf(stderr, "fmg_coarse_plateau_handoff rms_c %.6f phi_m_c %.6g lam %.4g t %.1fs\n",
                       rms_c, pm_c, lambda, elapsed());
          std::fflush(stderr);
          break;
        }
        if (should_exit_coarse_fmg_to_fine(rms_c, rms_target, rel_c, floor_steps)) break;
        const int grc = masked
                            ? eval_session_data_masked(coarse_session, full_c, true, band.mask, pd_c, raw_gc, res_c, irls_w_c, pred_c)
                            : eval_session_data(coarse_session, full_c, true, pd_c, raw_gc, res_c, irls_w_c, pred_c);
        if (grc != 0) break;
        for (size_t i = 0; i < ne_c; ++i) g_dc[i] = raw_gc[static_cast<size_t>(coarse_e.full_idx[i])];
        eval_model_term(ps_c, H_c, m_c, coarse_e.prior, pm_c, hm_c, H_c_cur, nonquad_model);
        if ((lambda * pm_c > pd_c || rel_c < 0.05) && lambda > lambda_min) {
          const double eq_ratio = (lambda * pm_c > 1e-12) ? (0.5 * pd_c / (lambda * pm_c)) : 0.5;
          const double ratio = std::max(0.25, std::min(0.5, eq_ratio));
          lambda = std::max(lambda_min, lambda * ratio);
        }
      }
    }
    if (env_flag_enabled("PSMT2D_REFRESH_SENS") && (sens_beta > 0.0 || tail_anchored_mass)) {
      // Refresh sensitivity weights once on the converged coarse model before fine-grid Phase 2.
      sens_initialized = false;
      if (!init_v3_regularization(coarse_session, full_c, /*sess_is_fine=*/false, bg_log10)) {
        return false;
      }
    }
    accumulate_coarse_counts(coarse_session);
  }

  // Prolong the coarse FMG solution onto the fine earth mesh via exact C1 Powell-Sabin interpolation.
  m_f = prolong_linear_ps(pull_c2f, fine_e.remap, ne_f, m_c);
  for (double& v : m_f) v = std::max(log_min, std::min(log_max, v));
  return true;
}


}  // namespace mgopt_detail
}  // namespace inv2d
