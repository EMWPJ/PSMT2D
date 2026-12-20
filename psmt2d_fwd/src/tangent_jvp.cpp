// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Tangent-linear (JVP) RHS assembly and multi-frequency directional derivative solver.

#include "psmt2d/solver_session.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <utility>

namespace psmt2d {

namespace {

template <int NLoc, bool SkipAir>
void apply_jvp_supertile(const std::vector<ElementData>& elems,
                         const std::vector<char>& is_air_dof,
                         const int* elem_ids, int nsup,
                         const double* K_all,
                         const std::vector<Complex>& uf,
                         std::vector<Complex>& rf) {
  constexpr size_t kNLoc2 = static_cast<size_t>(NLoc) * static_cast<size_t>(NLoc);
  for (int i = 0; i < nsup; ++i) {
    const ElementData& el = elems[elem_ids[i]];
    const double* K = K_all + static_cast<size_t>(i) * kNLoc2;
    double ur[NLoc], ui[NLoc];
    for (int l = 0; l < NLoc; ++l) {
      const Complex u = uf[el.gdof[l]];
      ur[l] = u.real();
      ui[l] = u.imag();
    }
    for (int k = 0; k < NLoc; ++k) {
      const int g = el.gdof[k];
      if (SkipAir && is_air_dof[g]) continue;
      const double* Kk = K + k * NLoc;
      double sr = 0.0, si = 0.0;
      for (int l = 0; l < NLoc; ++l) {
        const double kl = Kk[l];
        sr += kl * ur[l];
        si += kl * ui[l];
      }
      rf[g] += Complex(sr, si);
    }
  }
}

template <bool SkipAir>
void apply_jvp_supertile_p4c(const std::vector<ElementData>& elems,
                             const std::vector<char>& is_air_dof,
                             const int* elem_ids, int nsup,
                             const double* K_all,
                             const std::vector<Complex>& uf,
                             std::vector<Complex>& rf) {
  constexpr int kNLoc = 15;
  constexpr size_t kNLoc2 = 225;
  for (int i = 0; i < nsup; ++i) {
    const ElementData& el = elems[elem_ids[i]];
    const int nloc = el.nloc;
    const double* K = K_all + static_cast<size_t>(i) * kNLoc2;
    double u_loc_r[kNLoc], u_loc_i[kNLoc];
    for (int p = 0; p < nloc; ++p) {
      const Complex u = uf[el.gdof[p]];
      u_loc_r[p] = u.real();
      u_loc_i[p] = u.imag();
    }
    double ur[kNLoc] = {}, ui[kNLoc] = {};
    for (const auto& te : el.t_nz) {
      ur[te.k] += te.val * u_loc_r[te.j];
      ui[te.k] += te.val * u_loc_i[te.j];
    }
    double fr[kNLoc], fi[kNLoc];
    for (int k = 0; k < kNLoc; ++k) {
      const double* Kk = K + k * kNLoc;
      double sr = 0.0, si = 0.0;
      for (int l = 0; l < kNLoc; ++l) {
        const double kl = Kk[l];
        sr += kl * ur[l];
        si += kl * ui[l];
      }
      fr[k] = sr;
      fi[k] = si;
    }
    double flr[kNLoc] = {}, fli[kNLoc] = {};
    for (const auto& te : el.t_nz) {
      flr[te.j] += te.val * fr[te.k];
      fli[te.j] += te.val * fi[te.k];
    }
    for (int p = 0; p < nloc; ++p) {
      const int g = el.gdof[p];
      if (SkipAir && is_air_dof[g]) continue;
      rf[g] += Complex(flr[p], fli[p]);
    }
  }
}

}  // namespace

void SolverSession::jvp_rhs_eigen(
    const std::vector<int>& earth_ids, int nloc, int nsym,
    const std::vector<double>& ref_NN,
    const std::vector<double>& ref_G_stacked,
    const double* dquad,
    const std::vector<int>& act0, const std::vector<int>& act1,
    std::vector<std::vector<Complex>>& r0,
    std::vector<std::vector<Complex>>& r1,
    bool is_p4c) {
  const int n0 = static_cast<int>(act0.size());
  const int n1 = static_cast<int>(act1.size());
  const int ne_all = static_cast<int>(earth_ids.size());
  if (ne_all == 0 || (n0 == 0 && n1 == 0)) return;

  auto& nz_elems = ws_jvp_nz_idx;
  nz_elems.clear();
  if (static_cast<int>(nz_elems.capacity()) < ne_all) nz_elems.reserve(ne_all);
  for (int idx = 0; idx < ne_all; ++idx) {
    const int e = earth_ids[idx];
    const double* dq_e = dquad + static_cast<size_t>(e) * nq;
    for (int q = 0; q < nq; ++q) {
      if (dq_e[q] != 0.0) {
        nz_elems.push_back(e);
        break;
      }
    }
  }
  const int ne = static_cast<int>(nz_elems.size());
  if (ne == 0) return;

  // Assemble frequency-independent symmetric element perturbation matrices
  // K_e^TE(d_sigma) and K_e^TM(d_sigma) once per L2-resident super-tile via
  // ref_NN / ref_G_stacked, then apply K_e * u_e(f) across all active frequencies
  // (unified across P2, P4u, and P4c with zero eval_p4c_basis overhead).
  constexpr int kSuper = 768;
  constexpr int kTile = 64;
  const int nworkers = std::max(1, freq_threads);
  const size_t nloc2 = static_cast<size_t>(nloc) * static_cast<size_t>(nloc);
  const int max_sup = std::min(kSuper, ne);
  if (n0 > 0 && ws_jvp_k_te.size() < static_cast<size_t>(max_sup) * nloc2) {
    ws_jvp_k_te.resize(static_cast<size_t>(max_sup) * nloc2);
  }
  if (n1 > 0 && ws_jvp_k_tm.size() < static_cast<size_t>(max_sup) * nloc2) {
    ws_jvp_k_tm.resize(static_cast<size_t>(max_sup) * nloc2);
  }

  for (int sbeg = 0; sbeg < ne; sbeg += kSuper) {
    const int nsup = std::min(kSuper, ne - sbeg);
    const int ntiles = (nsup + kTile - 1) / kTile;

    parallel_for_index(ntiles, std::min(ntiles, nworkers), [&](int tile_idx) {
      const int beg = tile_idx * kTile;
      const int nb = std::min(kTile, nsup - beg);
      thread_local std::vector<double> tl_A, tl_B, tl_C, tl_DEF;
      const size_t nq_nb = static_cast<size_t>(nq) * static_cast<size_t>(nb);
      const size_t ns_nb = static_cast<size_t>(nsym) * static_cast<size_t>(nb);

      if (n0 > 0) {
        if (tl_A.size() < nq_nb) tl_A.resize(nq_nb);
        if (tl_C.size() < ns_nb) tl_C.resize(ns_nb);
        for (int i = 0; i < nb; ++i) {
          const int e = nz_elems[sbeg + beg + i];
          const double neg_area = -elems[e].area;
          const double* dq_e = dquad + static_cast<size_t>(e) * nq;
          for (int q = 0; q < nq; ++q) {
            tl_A[static_cast<size_t>(q) * nb + i] = neg_area * dq_e[q];
          }
        }
        eigen_gemm(nsym, nb, nq, ref_NN.data(), tl_A.data(), tl_C.data());
        for (int i = 0; i < nb; ++i) {
          double* ke = &ws_jvp_k_te[static_cast<size_t>(beg + i) * nloc2];
          int s = 0;
          for (int k = 0; k < nloc; ++k) {
            for (int l = k; l < nloc; ++l, ++s) {
              const double v = tl_C[static_cast<size_t>(s) * nb + i];
              ke[k * nloc + l] = v;
              ke[l * nloc + k] = v;
            }
          }
        }
      }

      if (n1 > 0) {
        if (tl_B.size() < nq_nb) tl_B.resize(nq_nb);
        if (tl_DEF.size() < 3 * ns_nb) tl_DEF.resize(3 * ns_nb);
        for (int i = 0; i < nb; ++i) {
          const int e = nz_elems[sbeg + beg + i];
          const double area = elems[e].area;
          const size_t qbase = static_cast<size_t>(e) * nq;
          const double* dq_e = dquad + qbase;
          const double* inv2 = &qinv_sig2[qbase];
          for (int q = 0; q < nq; ++q) {
            tl_B[static_cast<size_t>(q) * nb + i] = area * dq_e[q] * inv2[q];
          }
        }
        eigen_gemm(3 * nsym, nb, nq, ref_G_stacked.data(), tl_B.data(), tl_DEF.data());
        const double* tl_D = tl_DEF.data();
        const double* tl_E = tl_D + ns_nb;
        const double* tl_F = tl_E + ns_nb;
        for (int i = 0; i < nb; ++i) {
          const ElementData& el = elems[nz_elems[sbeg + beg + i]];
          const double g00 = el.g00, g01 = el.g01, g11 = el.g11;
          double* ke = &ws_jvp_k_tm[static_cast<size_t>(beg + i) * nloc2];
          int s = 0;
          for (int k = 0; k < nloc; ++k) {
            for (int l = k; l < nloc; ++l, ++s) {
              const size_t pos = static_cast<size_t>(s) * nb + i;
              const double v = g00 * tl_D[pos] + g01 * tl_E[pos] + g11 * tl_F[pos];
              ke[k * nloc + l] = v;
              ke[l * nloc + k] = v;
            }
          }
        }
      }
    });

    const int ntotal = n1 + n0;
    const int* sup_ids = &nz_elems[sbeg];
    parallel_for_index(ntotal, std::min(ntotal, nworkers), [&](int task) {
      if (task < n1) {
        const int j = task;
        const int f = act1[j];
        if (is_p4c) {
          apply_jvp_supertile_p4c<true>(elems, is_air_dof, sup_ids, nsup,
                                        ws_jvp_k_tm.data(), bank[f].u[1], r1[j]);
        } else if (nloc == 6) {
          apply_jvp_supertile<6, true>(elems, is_air_dof, sup_ids, nsup,
                                       ws_jvp_k_tm.data(), bank[f].u[1], r1[j]);
        } else {
          apply_jvp_supertile<15, true>(elems, is_air_dof, sup_ids, nsup,
                                        ws_jvp_k_tm.data(), bank[f].u[1], r1[j]);
        }
      } else {
        const int j = task - n1;
        const int f = act0[j];
        if (is_p4c) {
          apply_jvp_supertile_p4c<false>(elems, is_air_dof, sup_ids, nsup,
                                         ws_jvp_k_te.data(), bank[f].u[0], r0[j]);
        } else if (nloc == 6) {
          apply_jvp_supertile<6, false>(elems, is_air_dof, sup_ids, nsup,
                                        ws_jvp_k_te.data(), bank[f].u[0], r0[j]);
        } else {
          apply_jvp_supertile<15, false>(elems, is_air_dof, sup_ids, nsup,
                                         ws_jvp_k_te.data(), bank[f].u[0], r0[j]);
        }
      }
    });
  }
}

namespace {

bool solve_jvp_station_buckets(
    SolverSession& sess, const double* dvert, double* draw, int nstat,
    const std::vector<int>& act0, const std::vector<int>& act1,
    const std::vector<std::vector<Complex>>& r0,
    const std::vector<std::vector<Complex>>& r1,
    const std::vector<ModeSlotBucket<size_t>>& bucket_tasks,
    std::atomic<int>& jvp_cnt) {
  const Complex kI = imag_unit();
  std::atomic<bool> jvp_ok(true);
  const int nbucket_tasks = static_cast<int>(bucket_tasks.size());
  const int nworkers = std::min(nbucket_tasks, std::max(1, sess.freq_threads));

  SolverSession::parallel_for_index(nbucket_tasks, nworkers, [&](int task) {
    const ModeSlotBucket<size_t>& bt = bucket_tasks[static_cast<size_t>(task)];
    if (bt.mode == 0) {
      thread_local std::vector<Complex> du0;
      for (size_t i : bt.items) {
        if (!jvp_ok.load(std::memory_order_relaxed)) return;
        const int f = act0[i];
        const double omega = 2.0 * kPi * sess.bank[f].freq;
        if (!(omega > 0.0) || !std::isfinite(omega)) {
          jvp_ok.store(false, std::memory_order_relaxed);
          return;
        }
        if (!sess.solve_symmetric_back(f, 0, r0[i], du0)) {
          jvp_ok.store(false, std::memory_order_relaxed);
          return;
        }
        jvp_cnt.fetch_add(1, std::memory_order_relaxed);
        double* out_f = draw + static_cast<size_t>(f) * nstat * 6;
        for (int s = 0; s < nstat; ++s) {
          const int id = sess.stations[s];
          Complex de = 0.0, dde = 0.0;
          for (const auto& t : sess.station_dz[s]) {
            de += sess.bank[f].u[0][t.gdof] * t.coeff;
            dde += du0[t.gdof] * t.coeff;
          }
          const Complex hy = de / (kI * omega * kMu0);
          const Complex dhy = dde / (kI * omega * kMu0);
          const Complex ex = sess.bank[f].u[0][id], dex = du0[id];
          if (!(std::norm(ex) > 0.0) || !(std::norm(hy) > 0.0) ||
              !std::isfinite(ex.real()) || !std::isfinite(ex.imag()) ||
              !std::isfinite(hy.real()) || !std::isfinite(hy.imag())) {
            jvp_ok.store(false, std::memory_order_relaxed);
            return;
          }
          const double rho = std::norm(ex / hy) / (omega * kMu0);
          const Complex dlnz = dex / ex - dhy / hy;
          out_f[6 * s + 0] = 2.0 * rho * dlnz.real();
          out_f[6 * s + 1] = (180.0 / kPi) * dlnz.imag();
        }
      }
    } else {
      thread_local std::vector<Complex> du1;
      for (size_t i : bt.items) {
        if (!jvp_ok.load(std::memory_order_relaxed)) return;
        const int f = act1[i];
        const double omega = 2.0 * kPi * sess.bank[f].freq;
        if (!(omega > 0.0) || !std::isfinite(omega)) {
          jvp_ok.store(false, std::memory_order_relaxed);
          return;
        }
        if (!sess.solve_symmetric_back(f, 1, r1[i], du1)) {
          jvp_ok.store(false, std::memory_order_relaxed);
          return;
        }
        jvp_cnt.fetch_add(1, std::memory_order_relaxed);
        double* out_f = draw + static_cast<size_t>(f) * nstat * 6;
        for (int s = 0; s < nstat; ++s) {
          const int id = sess.stations[s];
          Complex dh = 0.0, ddh = 0.0;
          for (const auto& t : sess.station_dz[s]) {
            dh += sess.bank[f].u[1][t.gdof] * t.coeff;
            ddh += du1[t.gdof] * t.coeff;
          }
          const double sig_s = sess.station_sigma[id];
          if (!(sig_s > 0.0) || !std::isfinite(sig_s)) {
            jvp_ok.store(false, std::memory_order_relaxed);
            return;
          }
          const Complex ey = dh / sig_s;
          const Complex dey = ddh / sig_s - (ey / sig_s) * dvert[id];
          const Complex hx = sess.bank[f].u[1][id], dhx = du1[id];
          if (!(std::norm(ey) > 0.0) || !(std::norm(hx) > 0.0) ||
              !std::isfinite(ey.real()) || !std::isfinite(ey.imag()) ||
              !std::isfinite(hx.real()) || !std::isfinite(hx.imag())) {
            jvp_ok.store(false, std::memory_order_relaxed);
            return;
          }
          const double rho = std::norm(ey / hx) / (omega * kMu0);
          const Complex dlnz = dey / ey - dhx / hx;
          out_f[6 * s + 2] = 2.0 * rho * dlnz.real();
          out_f[6 * s + 3] = (180.0 / kPi) * dlnz.imag();
        }
      }
    }
  });
  return jvp_ok.load(std::memory_order_relaxed);
}

}  // namespace

bool SolverSession::survey_jvp_selected(const double* dquad, int nquad_in,
                                        const double* dvert, int nvert_in,
                                        double* draw, int nstat, int nfreq,
                                        const int* selected) {
  if (nfreq != static_cast<int>(bank.size()) || nstat != static_cast<int>(stations.size()) ||
      nquad_in != nt * nq || nvert_in != nv) {
    return false;
  }
  std::memset(draw, 0, sizeof(double) * static_cast<size_t>(nfreq) * nstat * 6);

  std::vector<int> act0, act1;
  for (int f = 0; f < nfreq; ++f) {
    if (selected && selected[f] == 0) continue;
    if (bank[f].solve_mode[0]) act0.push_back(f);
    if (bank[f].solve_mode[1]) act1.push_back(f);
  }
  if (act0.empty() && act1.empty()) return true;

  const double tj0 = profile_on ? now_s() : 0.0;
  const size_t n0 = act0.size(), n1 = act1.size();
  if (ws_r0.size() < n0) ws_r0.resize(n0);
  if (ws_r1.size() < n1) ws_r1.resize(n1);
  const int nzero = static_cast<int>(n0 + n1);
  parallel_for_index(nzero, std::min(nzero, std::max(1, freq_threads)), [&](int idx) {
    if (idx < static_cast<int>(n0)) {
      ws_r0[static_cast<size_t>(idx)].assign(ndof, Complex(0.0, 0.0));
    } else {
      ws_r1[static_cast<size_t>(idx - n0)].assign(ndof, Complex(0.0, 0.0));
    }
  });

  jvp_rhs_eigen(earth_p2_elems, 6, 21, p2_NN, p2_G_stacked,
                dquad, act0, act1, ws_r0, ws_r1, false);
  jvp_rhs_eigen(earth_p4u_elems, 15, 120, p4_NN, p4_G_stacked,
                dquad, act0, act1, ws_r0, ws_r1, false);
  jvp_rhs_eigen(earth_p4c_elems, 15, 120, p4_NN, p4_G_stacked,
                dquad, act0, act1, ws_r0, ws_r1, true);

  const double tj1 = profile_on ? now_s() : 0.0;
  if (profile_on) prof_jvp_elem += (tj1 - tj0);

  const int nslots_te = std::max(1, p_te.num_slots());
  const int nslots_tm = std::max(1, p_tm.num_slots());
  std::vector<std::vector<size_t>> te_buckets(static_cast<size_t>(nslots_te));
  std::vector<std::vector<size_t>> tm_buckets(static_cast<size_t>(nslots_tm));
  for (size_t i = 0; i < n0; ++i) {
    te_buckets[static_cast<size_t>(p_te.slot_idx(act0[i]))].push_back(i);
  }
  for (size_t i = 0; i < n1; ++i) {
    tm_buckets[static_cast<size_t>(p_tm.slot_idx(act1[i]))].push_back(i);
  }

  std::atomic<int> jvp_cnt(0);
  const auto bucket_tasks = build_mode_slot_buckets(te_buckets, tm_buckets);
  if (!solve_jvp_station_buckets(*this, dvert, draw, nstat, act0, act1, ws_r0, ws_r1,
                                 bucket_tasks, jvp_cnt)) {
    return false;
  }
  if (profile_on) {
    prof_jvp_back += (now_s() - tj1);
    cnt_jvp_back += jvp_cnt.load(std::memory_order_relaxed);
  }
  return true;
}

}  // namespace psmt2d
