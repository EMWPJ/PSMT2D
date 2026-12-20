// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Discrete adjoint (J^T v) and frequency-selected tangent (J v) operators
// with per-session quadrature-point caching of forward fields.

#include "psmt2d/solver_session.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace psmt2d {

namespace {

template <int NLoc, bool StackedTM>
void accum_sym_outer(const std::vector<ElementData>& elems,
                     const int* tile_ids, int nb,
                     const std::vector<int>& freqs,
                     const std::vector<FreqSnapshot>& bank, int mode,
                     const std::vector<std::vector<Complex>>& lam,
                     double* C_out) {
  constexpr int kNSym = NLoc * (NLoc + 1) / 2;
  constexpr size_t kRowStride = StackedTM ? (3 * kNSym) : kNSym;
  const int nf = static_cast<int>(freqs.size());
  for (int i = 0; i < nb; ++i) {
    const ElementData& el = elems[tile_ids[i]];
    double M[NLoc][NLoc] = {};
    for (int j = 0; j < nf; ++j) {
      const int f = freqs[j];
      const auto& uf = bank[f].u[mode];
      const auto& lf = lam[f];
      double ur[NLoc], ui[NLoc], lr[NLoc], li[NLoc];
      for (int k = 0; k < NLoc; ++k) {
        const int g = el.gdof[k];
        const Complex u = uf[g];
        const Complex l = lf[g];
        ur[k] = u.real();
        ui[k] = u.imag();
        lr[k] = l.real();
        li[k] = l.imag();
      }
      for (int k = 0; k < NLoc; ++k) {
        const double ukr = ur[k], uki = ui[k];
        double* Mk = M[k];
        for (int l = 0; l < NLoc; ++l) {
          Mk[l] += ukr * lr[l] - uki * li[l];
        }
      }
    }
    double* Ci = C_out + static_cast<size_t>(i) * kRowStride;
    if (!StackedTM) {
      const double scale = -el.area;
      int s = 0;
      for (int k = 0; k < NLoc; ++k) {
        Ci[s++] = scale * M[k][k];
        for (int l = k + 1; l < NLoc; ++l) {
          Ci[s++] = scale * (M[k][l] + M[l][k]);
        }
      }
    } else {
      const double s00 = el.area * el.g00;
      const double s01 = el.area * el.g01;
      const double s11 = el.area * el.g11;
      double* C00 = Ci;
      double* C01 = Ci + kNSym;
      double* C11 = Ci + 2 * kNSym;
      int s = 0;
      for (int k = 0; k < NLoc; ++k) {
        const double d = M[k][k];
        C00[s] = s00 * d;
        C01[s] = s01 * d;
        C11[s] = s11 * d;
        ++s;
        for (int l = k + 1; l < NLoc; ++l) {
          const double v = M[k][l] + M[l][k];
          C00[s] = s00 * v;
          C01[s] = s01 * v;
          C11[s] = s11 * v;
          ++s;
        }
      }
    }
  }
}

template <bool StackedTM>
void accum_sym_outer_p4c(const std::vector<ElementData>& elems,
                         const int* tile_ids, int nb,
                         const std::vector<int>& freqs,
                         const std::vector<FreqSnapshot>& bank, int mode,
                         const std::vector<std::vector<Complex>>& lam,
                         double* C_out) {
  constexpr int kNLoc = 15;
  constexpr int kNSym = 120;
  constexpr size_t kRowStride = StackedTM ? (3 * kNSym) : kNSym;
  const int nf = static_cast<int>(freqs.size());
  for (int i = 0; i < nb; ++i) {
    const ElementData& el = elems[tile_ids[i]];
    const int nloc = el.nloc;
    double M[kNLoc][kNLoc] = {};
    for (int j = 0; j < nf; ++j) {
      const int f = freqs[j];
      const auto& uf = bank[f].u[mode];
      const auto& lf = lam[f];
      double u_loc_r[kNLoc], u_loc_i[kNLoc], l_loc_r[kNLoc], l_loc_i[kNLoc];
      for (int p = 0; p < nloc; ++p) {
        const int g = el.gdof[p];
        const Complex u = uf[g];
        const Complex l = lf[g];
        u_loc_r[p] = u.real();
        u_loc_i[p] = u.imag();
        l_loc_r[p] = l.real();
        l_loc_i[p] = l.imag();
      }
      double ur[kNLoc] = {}, ui[kNLoc] = {}, lr[kNLoc] = {}, li[kNLoc] = {};
      for (const auto& te : el.t_nz) {
        ur[te.k] += te.val * u_loc_r[te.j];
        ui[te.k] += te.val * u_loc_i[te.j];
        lr[te.k] += te.val * l_loc_r[te.j];
        li[te.k] += te.val * l_loc_i[te.j];
      }
      for (int k = 0; k < kNLoc; ++k) {
        const double ukr = ur[k], uki = ui[k];
        double* Mk = M[k];
        for (int l = 0; l < kNLoc; ++l) {
          Mk[l] += ukr * lr[l] - uki * li[l];
        }
      }
    }
    double* Ci = C_out + static_cast<size_t>(i) * kRowStride;
    if (!StackedTM) {
      const double scale = -el.area;
      int s = 0;
      for (int k = 0; k < kNLoc; ++k) {
        Ci[s++] = scale * M[k][k];
        for (int l = k + 1; l < kNLoc; ++l) {
          Ci[s++] = scale * (M[k][l] + M[l][k]);
        }
      }
    } else {
      const double s00 = el.area * el.g00;
      const double s01 = el.area * el.g01;
      const double s11 = el.area * el.g11;
      double* C00 = Ci;
      double* C01 = Ci + kNSym;
      double* C11 = Ci + 2 * kNSym;
      int s = 0;
      for (int k = 0; k < kNLoc; ++k) {
        const double d = M[k][k];
        C00[s] = s00 * d;
        C01[s] = s01 * d;
        C11[s] = s11 * d;
        ++s;
        for (int l = k + 1; l < kNLoc; ++l) {
          const double v = M[k][l] + M[l][k];
          C00[s] = s00 * v;
          C01[s] = s01 * v;
          C11[s] = s11 * v;
          ++s;
        }
      }
    }
  }
}

}  // namespace

// Adjoint volume contraction on earth elements via frequency-summed symmetric
// nodal outer products contracted once against ref_NN and fused ref_G_stacked
// (unified across P2, P4u, and P4c with zero eval_p4c_basis overhead).
void SolverSession::adjoint_contract_eigen(
    const std::vector<int>& earth_ids, int nloc, int nsym,
    const std::vector<double>& ref_NN,
    const std::vector<double>& ref_G_stacked,
    const std::vector<int>& act0, const std::vector<int>& act1,
    const std::vector<std::vector<Complex>>& lam0,
    const std::vector<std::vector<Complex>>& lam1,
    const int* bands, int count, double* const* dquad_out,
    bool is_p4c) {
  const int ne = static_cast<int>(earth_ids.size());
  if (ne == 0) return;
  if (act0.empty() && act1.empty()) return;

  const int nbands = bands ? count : 1;
  std::vector<std::vector<int>> band_act0(static_cast<size_t>(nbands));
  std::vector<std::vector<int>> band_act1(static_cast<size_t>(nbands));
  if (!bands) {
    band_act0[0] = act0;
    band_act1[0] = act1;
  } else {
    for (int f : act0) band_act0[static_cast<size_t>(bands[f])].push_back(f);
    for (int f : act1) band_act1[static_cast<size_t>(bands[f])].push_back(f);
  }
  std::vector<int> active_bands;
  active_bands.reserve(static_cast<size_t>(nbands));
  for (int b = 0; b < nbands; ++b) {
    if (!band_act0[static_cast<size_t>(b)].empty() ||
        !band_act1[static_cast<size_t>(b)].empty()) {
      active_bands.push_back(b);
    }
  }
  if (active_bands.empty()) return;

  constexpr int kTile = 64;
  const int ntiles = (ne + kTile - 1) / kTile;
  const int nworkers = std::max(1, freq_threads);

  parallel_for_index(ntiles, nworkers, [&](int tile) {
    thread_local std::vector<double> tl_C_te, tl_C_tm, tl_O_te, tl_O_tm;
    const int beg = tile * kTile;
    const int nb = std::min(kTile, ne - beg);
    const int* tile_ids = earth_ids.data() + beg;
    const size_t nb_ns = static_cast<size_t>(nb) * static_cast<size_t>(nsym);
    const size_t nb_nq = static_cast<size_t>(nb) * static_cast<size_t>(nq);

    for (int b : active_bands) {
      const auto& fa0 = band_act0[static_cast<size_t>(b)];
      const auto& fa1 = band_act1[static_cast<size_t>(b)];
      const bool do0 = !fa0.empty();
      const bool do1 = !fa1.empty();

      if (do0) {
        if (tl_C_te.size() < nb_ns) tl_C_te.resize(nb_ns);
        if (tl_O_te.size() < nb_nq) tl_O_te.resize(nb_nq);
        if (is_p4c) {
          accum_sym_outer_p4c<false>(elems, tile_ids, nb, fa0, bank, 0, lam0, tl_C_te.data());
        } else if (nloc == 6) {
          accum_sym_outer<6, false>(elems, tile_ids, nb, fa0, bank, 0, lam0, tl_C_te.data());
        } else {
          accum_sym_outer<15, false>(elems, tile_ids, nb, fa0, bank, 0, lam0, tl_C_te.data());
        }
        eigen_gemm(nb, nq, nsym, tl_C_te.data(), ref_NN.data(), tl_O_te.data());
      }

      if (do1) {
        if (tl_C_tm.size() < 3 * nb_ns) tl_C_tm.resize(3 * nb_ns);
        if (tl_O_tm.size() < nb_nq) tl_O_tm.resize(nb_nq);
        if (is_p4c) {
          accum_sym_outer_p4c<true>(elems, tile_ids, nb, fa1, bank, 1, lam1, tl_C_tm.data());
        } else if (nloc == 6) {
          accum_sym_outer<6, true>(elems, tile_ids, nb, fa1, bank, 1, lam1, tl_C_tm.data());
        } else {
          accum_sym_outer<15, true>(elems, tile_ids, nb, fa1, bank, 1, lam1, tl_C_tm.data());
        }
        eigen_gemm(nb, nq, 3 * nsym, tl_C_tm.data(), ref_G_stacked.data(), tl_O_tm.data());
      }

      double* dq_band = dquad_out[b];
      for (int i = 0; i < nb; ++i) {
        const int e = tile_ids[i];
        const size_t qbase = static_cast<size_t>(e) * nq;
        double* dq = dq_band + qbase;
        const size_t row_off = static_cast<size_t>(i) * nq;
        if (do0 && do1) {
          const double* ote = &tl_O_te[row_off];
          const double* otm = &tl_O_tm[row_off];
          const double* inv2 = &qinv_sig2[qbase];
          for (int q = 0; q < nq; ++q) {
            dq[q] += ote[q] + otm[q] * inv2[q];
          }
        } else if (do0) {
          const double* ote = &tl_O_te[row_off];
          for (int q = 0; q < nq; ++q) dq[q] += ote[q];
        } else if (do1) {
          const double* otm = &tl_O_tm[row_off];
          const double* inv2 = &qinv_sig2[qbase];
          for (int q = 0; q < nq; ++q) {
            dq[q] += otm[q] * inv2[q];
          }
        }
      }
    }
  });
}

namespace {

bool solve_adjoint_station_buckets(
    SolverSession& sess, const double* draw, int nstat,
    const std::vector<ModeSlotBucket<int>>& bucket_tasks,
    std::vector<std::vector<Complex>>& lam0,
    std::vector<std::vector<Complex>>& lam1,
    std::vector<char>& has0, std::vector<char>& has1,
    std::vector<std::vector<std::pair<int, double>>>& dvert_per_freq,
    std::atomic<int>& back_cnt) {
  const Complex kI = imag_unit();
  std::atomic<bool> back_ok(true);
  const int nbucket_tasks = static_cast<int>(bucket_tasks.size());
  const int nworkers = std::min(nbucket_tasks, std::max(1, sess.freq_threads));

  SolverSession::parallel_for_index(nbucket_tasks, nworkers, [&](int task) {
    const ModeSlotBucket<int>& bt = bucket_tasks[static_cast<size_t>(task)];
    if (bt.mode == 0) {
      thread_local std::vector<Complex> p0;
      for (int f : bt.items) {
        if (!back_ok.load(std::memory_order_relaxed)) return;
        const FreqSnapshot& snap = sess.bank[f];
        const double omega = 2.0 * kPi * snap.freq;
        if (!(omega > 0.0) || !std::isfinite(omega)) {
          back_ok.store(false, std::memory_order_relaxed);
          return;
        }
        const double* df = draw + static_cast<size_t>(f) * nstat * 6;
        p0.assign(sess.ndof, Complex(0.0, 0.0));
        for (int s = 0; s < nstat; ++s) {
          const double drho_te = df[6 * s + 0], dphi_te = df[6 * s + 1];
          if (drho_te == 0.0 && dphi_te == 0.0) continue;
          const int id = sess.stations[s];
          Complex de = 0.0;
          for (const auto& t : sess.station_dz[s]) de += snap.u[0][t.gdof] * t.coeff;
          const Complex hy = de / (kI * omega * kMu0);
          const Complex ex = snap.u[0][id];
          if (!(std::norm(ex) > 0.0) || !(std::norm(hy) > 0.0) ||
              !std::isfinite(ex.real()) || !std::isfinite(ex.imag()) ||
              !std::isfinite(hy.real()) || !std::isfinite(hy.imag())) {
            back_ok.store(false, std::memory_order_relaxed);
            return;
          }
          const double rho = std::norm(ex / hy) / (omega * kMu0);
          const Complex c(2.0 * rho * drho_te, -(180.0 / kPi) * dphi_te);
          p0[id] += c / ex;
          const Complex factor = -(c / hy) / (kI * omega * kMu0);
          for (const auto& t : sess.station_dz[s]) p0[t.gdof] += factor * t.coeff;
        }
        if (!sess.solve_symmetric_back(f, 0, p0, lam0[f])) {
          back_ok.store(false, std::memory_order_relaxed);
          return;
        }
        has0[f] = 1;
        back_cnt.fetch_add(1, std::memory_order_relaxed);
      }
    } else {
      thread_local std::vector<Complex> p1;
      for (int f : bt.items) {
        if (!back_ok.load(std::memory_order_relaxed)) return;
        const FreqSnapshot& snap = sess.bank[f];
        const double omega = 2.0 * kPi * snap.freq;
        if (!(omega > 0.0) || !std::isfinite(omega)) {
          back_ok.store(false, std::memory_order_relaxed);
          return;
        }
        const double* df = draw + static_cast<size_t>(f) * nstat * 6;
        p1.assign(sess.ndof, Complex(0.0, 0.0));
        auto& dv_local = dvert_per_freq[f];
        for (int s = 0; s < nstat; ++s) {
          const double drho_tm = df[6 * s + 2], dphi_tm = df[6 * s + 3];
          if (drho_tm == 0.0 && dphi_tm == 0.0) continue;
          const int id = sess.stations[s];
          Complex dh = 0.0;
          for (const auto& t : sess.station_dz[s]) dh += snap.u[1][t.gdof] * t.coeff;
          const double sig_s = sess.station_sigma[id];
          if (!(sig_s > 0.0) || !std::isfinite(sig_s)) {
            back_ok.store(false, std::memory_order_relaxed);
            return;
          }
          const Complex ey = dh / sig_s;
          const Complex hx = snap.u[1][id];
          if (!(std::norm(ey) > 0.0) || !(std::norm(hx) > 0.0) ||
              !std::isfinite(ey.real()) || !std::isfinite(ey.imag()) ||
              !std::isfinite(hx.real()) || !std::isfinite(hx.imag())) {
            back_ok.store(false, std::memory_order_relaxed);
            return;
          }
          const double rho = std::norm(ey / hx) / (omega * kMu0);
          const Complex c(2.0 * rho * drho_tm, -(180.0 / kPi) * dphi_tm);
          p1[id] += -(c / hx);
          const Complex factor = (c / ey) / sig_s;
          for (const auto& t : sess.station_dz[s]) p1[t.gdof] += factor * t.coeff;
          dv_local.emplace_back(id, -c.real() / sig_s);
        }
        if (!sess.solve_symmetric_back(f, 1, p1, lam1[f])) {
          back_ok.store(false, std::memory_order_relaxed);
          return;
        }
        has1[f] = 1;
        back_cnt.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });
  return back_ok.load(std::memory_order_relaxed);
}

}  // namespace

bool SolverSession::survey_adjoint_bands(const double* draw, int nstat, int nfreq,
                                         const int* bands, int count,
                                         double* const* dquad_out, int nquad_in,
                                         double* const* dvert_out, int nvert_in) {
  if (nfreq != static_cast<int>(bank.size()) || nstat != static_cast<int>(stations.size()) ||
      nquad_in != nt * nq || nvert_in != nv) {
    return false;
  }

  const double tb0 = profile_on ? now_s() : 0.0;
  if (static_cast<int>(ws_lam0.size()) < nfreq) ws_lam0.resize(nfreq);
  if (static_cast<int>(ws_lam1.size()) < nfreq) ws_lam1.resize(nfreq);
  std::vector<char> has0(nfreq, 0), has1(nfreq, 0);
  std::vector<std::vector<std::pair<int, double>>> dvert_per_freq(nfreq);
  std::atomic<int> back_cnt(0);

  const int nslots_te = std::max(1, p_te.num_slots());
  const int nslots_tm = std::max(1, p_tm.num_slots());
  std::vector<std::vector<int>> te_buckets(static_cast<size_t>(nslots_te));
  std::vector<std::vector<int>> tm_buckets(static_cast<size_t>(nslots_tm));
  for (int f = 0; f < nfreq; ++f) {
    const int b = bands ? bands[f] : 0;
    if (b < 0 || b >= count) return false;
    const FreqSnapshot& snap = bank[f];
    const double* df = draw + static_cast<size_t>(f) * nstat * 6;
    bool need0 = false, need1 = false;
    for (int s = 0; s < nstat; ++s) {
      if (!need0 && snap.solve_mode[0] && (df[6 * s + 0] != 0.0 || df[6 * s + 1] != 0.0)) {
        need0 = true;
      }
      if (!need1 && snap.solve_mode[1] && (df[6 * s + 2] != 0.0 || df[6 * s + 3] != 0.0)) {
        need1 = true;
      }
      if (need0 && need1) break;
    }
    if (need0) te_buckets[static_cast<size_t>(p_te.slot_idx(f))].push_back(f);
    if (need1) tm_buckets[static_cast<size_t>(p_tm.slot_idx(f))].push_back(f);
  }

  const auto bucket_tasks = build_mode_slot_buckets(te_buckets, tm_buckets);
  if (!solve_adjoint_station_buckets(*this, draw, nstat, bucket_tasks,
                                     ws_lam0, ws_lam1, has0, has1, dvert_per_freq, back_cnt)) {
    return false;
  }

  std::vector<int> act0, act1;
  for (int f = 0; f < nfreq; ++f) {
    const int b = bands ? bands[f] : 0;
    for (const auto& kv : dvert_per_freq[f]) dvert_out[b][kv.first] += kv.second;
    if (has0[f]) act0.push_back(f);
    if (has1[f]) act1.push_back(f);
  }
  const double tb1 = profile_on ? now_s() : 0.0;
  if (profile_on) {
    prof_adj_back += (tb1 - tb0);
    cnt_adj_back += back_cnt.load(std::memory_order_relaxed);
  }

  if (act0.empty() && act1.empty()) return true;

  adjoint_contract_eigen(earth_p2_elems, 6, 21, p2_NN, p2_G_stacked,
                         act0, act1, ws_lam0, ws_lam1, bands, count, dquad_out, false);
  adjoint_contract_eigen(earth_p4u_elems, 15, 120, p4_NN, p4_G_stacked,
                         act0, act1, ws_lam0, ws_lam1, bands, count, dquad_out, false);
  adjoint_contract_eigen(earth_p4c_elems, 15, 120, p4_NN, p4_G_stacked,
                         act0, act1, ws_lam0, ws_lam1, bands, count, dquad_out, true);

  if (profile_on) prof_adj_elem += (now_s() - tb1);
  return true;
}

// Tangent RHS assembly on earth elements.
}  // namespace psmt2d
