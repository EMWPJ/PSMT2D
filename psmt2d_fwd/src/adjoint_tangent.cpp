// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Discrete adjoint (J^T v) and frequency-selected tangent (J v) operators
// with per-session quadrature-point caching of forward fields.

#include "psmt2d/solver_session.hpp"

#include <algorithm>
#include <cstring>

namespace psmt2d {

bool SolverSession::can_cache_u() const {
  // Defer UQuadCache allocation until a forward bank is reused (>= 2nd adjoint/JVP call).
  // Avoids allocating up to ~1 GB on single-adjoint fine-mesh solves.
  if (!allow_u_cache || nq <= 0 || u_cache_uses < 1) return false;
  const size_t n_earth = earth_p2_elems.size() + earth_p4u_elems.size() + earth_p4c_elems.size();
  const size_t nf = bank.size();
  if (n_earth == 0 || nf == 0) return false;
  // Cap forward-field quadrature cache at ~1 GB (130M doubles = 1.04 GB; 6 doubles per quad pt: TE u + TM du/dy,du/dz).
  constexpr size_t kMaxCacheDoubles = 130000000ULL;
  const size_t u_nq = static_cast<size_t>(nq);
  if (u_nq > kMaxCacheDoubles / 6ULL) return false;
  return n_earth <= (kMaxCacheDoubles / (6ULL * u_nq)) / nf;
}

void SolverSession::ensure_u_cache_te(const std::vector<int>& earth_ids, int nloc,
                                      const std::vector<double>& ref_N_T,
                                      CachedGroupU& cache) {
  const int ne = static_cast<int>(earth_ids.size());
  const int nf = static_cast<int>(bank.size());
  if (cache.te_ready && cache.nfreq == nf) return;
  cache.nfreq = nf;
  if (ne == 0 || nf == 0) {
    cache.te_ready = true;
    return;
  }
  cache.u_te.resize(static_cast<size_t>(nf) * ne * 2 * nq);
  constexpr int kTile = 32;
  const int ntiles = (ne + kTile - 1) / kTile;
  const int ntasks = nf * ntiles;
  const int nworkers = std::max(1, freq_threads);

  parallel_for_index(ntasks, nworkers, [&](int task) {
    thread_local std::vector<double> tl_A;
    const int f = task / ntiles;
    const int tile = task % ntiles;
    const int beg = tile * kTile;
    const int nb = std::min(kTile, ne - beg);
    const int nrows = 2 * nb;
    double* dst = &cache.u_te[(static_cast<size_t>(f) * ne + beg) * 2 * nq];
    if (!bank[f].solve_mode[0]) {
      std::memset(dst, 0, sizeof(double) * static_cast<size_t>(nrows) * nq);
      return;
    }
    const size_t need_A = static_cast<size_t>(nrows) * nloc;
    if (tl_A.size() < need_A) tl_A.resize(need_A);
    const auto& uf = bank[f].u[0];
    for (int i = 0; i < nb; ++i) {
      const ElementData& el = elems[earth_ids[beg + i]];
      const size_t r0 = static_cast<size_t>(2 * i) * nloc;
      const size_t r1 = r0 + nloc;
      for (int k = 0; k < nloc; ++k) {
        const int g = el.gdof[k];
        tl_A[r0 + k] = uf[g].real();
        tl_A[r1 + k] = uf[g].imag();
      }
    }
    eigen_gemm(nrows, nq, nloc, tl_A.data(), ref_N_T.data(), dst);
  });
  cache.te_ready = true;
}

void SolverSession::ensure_u_cache_tm(const std::vector<int>& earth_ids, int nloc,
                                      const std::vector<double>& ref_Dxi_T,
                                      const std::vector<double>& ref_Deta_T,
                                      CachedGroupU& cache) {
  const int ne = static_cast<int>(earth_ids.size());
  const int nf = static_cast<int>(bank.size());
  if (cache.tm_ready && cache.nfreq == nf) return;
  cache.nfreq = nf;
  if (ne == 0 || nf == 0) {
    cache.tm_ready = true;
    return;
  }
  const size_t total = static_cast<size_t>(nf) * ne * 2 * nq;
  cache.u_tm_xi.resize(total);
  cache.u_tm_et.resize(total);
  constexpr int kTile = 32;
  const int ntiles = (ne + kTile - 1) / kTile;
  const int ntasks = nf * ntiles;
  const int nworkers = std::max(1, freq_threads);

  parallel_for_index(ntasks, nworkers, [&](int task) {
    thread_local std::vector<double> tl_A;
    const int f = task / ntiles;
    const int tile = task % ntiles;
    const int beg = tile * kTile;
    const int nb = std::min(kTile, ne - beg);
    const int nrows = 2 * nb;
    const size_t off = (static_cast<size_t>(f) * ne + beg) * 2 * nq;
    if (!bank[f].solve_mode[1]) {
      std::memset(&cache.u_tm_xi[off], 0, sizeof(double) * static_cast<size_t>(nrows) * nq);
      std::memset(&cache.u_tm_et[off], 0, sizeof(double) * static_cast<size_t>(nrows) * nq);
      return;
    }
    const size_t need_A = static_cast<size_t>(nrows) * nloc;
    if (tl_A.size() < need_A) tl_A.resize(need_A);
    const auto& uf = bank[f].u[1];
    for (int i = 0; i < nb; ++i) {
      const ElementData& el = elems[earth_ids[beg + i]];
      const size_t r0 = static_cast<size_t>(2 * i) * nloc;
      const size_t r1 = r0 + nloc;
      for (int k = 0; k < nloc; ++k) {
        const int g = el.gdof[k];
        tl_A[r0 + k] = uf[g].real();
        tl_A[r1 + k] = uf[g].imag();
      }
    }
    eigen_gemm(nrows, nq, nloc, tl_A.data(), ref_Dxi_T.data(), &cache.u_tm_xi[off]);
    eigen_gemm(nrows, nq, nloc, tl_A.data(), ref_Deta_T.data(), &cache.u_tm_et[off]);
  });
  cache.tm_ready = true;
}

namespace {

template <int NLoc>
void accum_sym_outer(const std::vector<ElementData>& elems,
                     const int* tile_ids, int nb,
                     const std::vector<int>& freqs,
                     const std::vector<FreqSnapshot>& bank, int mode,
                     const std::vector<std::vector<Complex>>& lam,
                     bool neg_area, double* C_out) {
  constexpr int kNSym = NLoc * (NLoc + 1) / 2;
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
    const double scale = neg_area ? -el.area : el.area;
    double* Ci = C_out + static_cast<size_t>(i) * kNSym;
    int s = 0;
    for (int k = 0; k < NLoc; ++k) {
      Ci[s++] = scale * M[k][k];
      for (int l = k + 1; l < NLoc; ++l) {
        Ci[s++] = scale * (M[k][l] + M[l][k]);
      }
    }
  }
}

}  // namespace

// Adjoint volume contraction on earth elements via frequency-summed symmetric
// nodal outer products contracted once against ref_NN/ref_G00/01/11 (algebraic
// dual of jvp_rhs_eigen; zero UQuadCache memory and O(nfreq * nloc^2 + nsym * nq)).
void SolverSession::adjoint_contract_eigen(
    const std::vector<int>& earth_ids, int nloc, int nsym,
    const std::vector<double>& ref_NN,
    const std::vector<double>& ref_G00,
    const std::vector<double>& ref_G01,
    const std::vector<double>& ref_G11,
    const std::vector<int>& act0, const std::vector<int>& act1,
    const std::vector<std::vector<Complex>>& lam0,
    const std::vector<std::vector<Complex>>& lam1,
    const int* bands, int count, double* const* dquad_out) {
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
    thread_local std::vector<double> tl_C_te, tl_C_tm, tl_O_te, tl_O00, tl_O01, tl_O11;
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
        if (nloc == 6) {
          accum_sym_outer<6>(elems, tile_ids, nb, fa0, bank, 0, lam0, true, tl_C_te.data());
        } else {
          accum_sym_outer<15>(elems, tile_ids, nb, fa0, bank, 0, lam0, true, tl_C_te.data());
        }
        eigen_gemm(nb, nq, nsym, tl_C_te.data(), ref_NN.data(), tl_O_te.data());
      }

      if (do1) {
        if (tl_C_tm.size() < nb_ns) tl_C_tm.resize(nb_ns);
        if (tl_O00.size() < nb_nq) tl_O00.resize(nb_nq);
        if (tl_O01.size() < nb_nq) tl_O01.resize(nb_nq);
        if (tl_O11.size() < nb_nq) tl_O11.resize(nb_nq);
        if (nloc == 6) {
          accum_sym_outer<6>(elems, tile_ids, nb, fa1, bank, 1, lam1, false, tl_C_tm.data());
        } else {
          accum_sym_outer<15>(elems, tile_ids, nb, fa1, bank, 1, lam1, false, tl_C_tm.data());
        }
        eigen_gemm(nb, nq, nsym, tl_C_tm.data(), ref_G00.data(), tl_O00.data());
        eigen_gemm(nb, nq, nsym, tl_C_tm.data(), ref_G01.data(), tl_O01.data());
        eigen_gemm(nb, nq, nsym, tl_C_tm.data(), ref_G11.data(), tl_O11.data());
      }

      double* dq_band = dquad_out[b];
      for (int i = 0; i < nb; ++i) {
        const int e = tile_ids[i];
        const size_t qbase = static_cast<size_t>(e) * nq;
        double* dq = dq_band + qbase;
        const size_t row_off = static_cast<size_t>(i) * nq;
        if (do0 && do1) {
          const double* ote = &tl_O_te[row_off];
          const double* o00 = &tl_O00[row_off];
          const double* o01 = &tl_O01[row_off];
          const double* o11 = &tl_O11[row_off];
          const double* sig_e = &qsigma[qbase];
          const ElementData& el = elems[e];
          const double g00 = el.g00, g01 = el.g01, g11 = el.g11;
          for (int q = 0; q < nq; ++q) {
            const double s = sig_e[q];
            dq[q] += ote[q] + (g00 * o00[q] + g01 * o01[q] + g11 * o11[q]) / (s * s);
          }
        } else if (do0) {
          const double* ote = &tl_O_te[row_off];
          for (int q = 0; q < nq; ++q) dq[q] += ote[q];
        } else if (do1) {
          const double* o00 = &tl_O00[row_off];
          const double* o01 = &tl_O01[row_off];
          const double* o11 = &tl_O11[row_off];
          const double* sig_e = &qsigma[qbase];
          const ElementData& el = elems[e];
          const double g00 = el.g00, g01 = el.g01, g11 = el.g11;
          for (int q = 0; q < nq; ++q) {
            const double s = sig_e[q];
            dq[q] += (g00 * o00[q] + g01 * o01[q] + g11 * o11[q]) / (s * s);
          }
        }
      }
    }
  });
}

bool SolverSession::survey_adjoint_bands(const double* draw, int nstat, int nfreq,
                                         const int* bands, int count,
                                         double* const* dquad_out, int nquad_in,
                                         double* const* dvert_out, int nvert_in) {
  if (nfreq != static_cast<int>(bank.size()) || nstat != static_cast<int>(stations.size()) ||
      nquad_in != nt * nq || nvert_in != nv) {
    return false;
  }

  const Complex kI = imag_unit();
  const double tb0 = profile_on ? now_s() : 0.0;
  if (static_cast<int>(ws_lam0.size()) < nfreq) ws_lam0.resize(nfreq);
  if (static_cast<int>(ws_lam1.size()) < nfreq) ws_lam1.resize(nfreq);
  auto& lam0 = ws_lam0;
  auto& lam1 = ws_lam1;
  std::vector<char> has0(nfreq, 0), has1(nfreq, 0);
  std::vector<std::vector<std::pair<int, double>>> dvert_per_freq(nfreq);
  std::atomic<bool> back_ok(true);
  std::atomic<int> back_cnt(0);

  const int nslots_te = std::max(1, p_te.num_slots());
  const int nslots_tm = std::max(1, p_tm.num_slots());
  struct AdjBucket {
    int mode;  // 0 = TE, 1 = TM
    std::vector<int> freqs;
  };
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

  std::vector<AdjBucket> te_tasks, tm_tasks;
  te_tasks.reserve(static_cast<size_t>(nslots_te));
  tm_tasks.reserve(static_cast<size_t>(nslots_tm));
  for (int s = 0; s < nslots_te; ++s) {
    if (!te_buckets[static_cast<size_t>(s)].empty()) {
      te_tasks.push_back(AdjBucket{0, std::move(te_buckets[static_cast<size_t>(s)])});
    }
  }
  for (int s = 0; s < nslots_tm; ++s) {
    if (!tm_buckets[static_cast<size_t>(s)].empty()) {
      tm_tasks.push_back(AdjBucket{1, std::move(tm_buckets[static_cast<size_t>(s)])});
    }
  }
  auto cmp_desc = [](const AdjBucket& a, const AdjBucket& b) {
    return a.freqs.size() > b.freqs.size();
  };
  std::stable_sort(te_tasks.begin(), te_tasks.end(), cmp_desc);
  std::stable_sort(tm_tasks.begin(), tm_tasks.end(), cmp_desc);

  std::vector<AdjBucket> bucket_tasks;
  bucket_tasks.reserve(te_tasks.size() + tm_tasks.size());
  for (auto& t : te_tasks) bucket_tasks.push_back(std::move(t));
  for (auto& t : tm_tasks) bucket_tasks.push_back(std::move(t));

  const int nbucket_tasks = static_cast<int>(bucket_tasks.size());
  const int nworkers = std::min(nbucket_tasks, std::max(1, freq_threads));

  parallel_for_index(nbucket_tasks, nworkers, [&](int task) {
    const AdjBucket& bt = bucket_tasks[static_cast<size_t>(task)];
    if (bt.mode == 0) {
      thread_local std::vector<Complex> p0;
      for (int f : bt.freqs) {
        if (!back_ok.load(std::memory_order_relaxed)) return;
        const FreqSnapshot& snap = bank[f];
        const double omega = 2.0 * kPi * snap.freq;
        const double* df = draw + static_cast<size_t>(f) * nstat * 6;
        p0.assign(ndof, Complex(0.0, 0.0));
        for (int s = 0; s < nstat; ++s) {
          const double drho_te = df[6 * s + 0], dphi_te = df[6 * s + 1];
          if (drho_te == 0.0 && dphi_te == 0.0) continue;
          const int id = stations[s];
          Complex de = 0.0;
          for (const auto& t : station_dz[s]) de += snap.u[0][t.gdof] * t.coeff;
          const Complex hy = de / (kI * omega * kMu0);
          const Complex ex = snap.u[0][id];
          const double rho = std::norm(ex / hy) / (omega * kMu0);
          const Complex c(2.0 * rho * drho_te, -(180.0 / kPi) * dphi_te);
          p0[id] += c / ex;
          const Complex factor = -(c / hy) / (kI * omega * kMu0);
          for (const auto& t : station_dz[s]) p0[t.gdof] += factor * t.coeff;
        }
        if (!solve_symmetric_back(f, 0, p0, lam0[f])) {
          back_ok.store(false, std::memory_order_relaxed);
          return;
        }
        has0[f] = 1;
        back_cnt.fetch_add(1, std::memory_order_relaxed);
      }
    } else {
      thread_local std::vector<Complex> p1;
      for (int f : bt.freqs) {
        if (!back_ok.load(std::memory_order_relaxed)) return;
        const FreqSnapshot& snap = bank[f];
        const double omega = 2.0 * kPi * snap.freq;
        const double* df = draw + static_cast<size_t>(f) * nstat * 6;
        p1.assign(ndof, Complex(0.0, 0.0));
        auto& dv_local = dvert_per_freq[f];
        for (int s = 0; s < nstat; ++s) {
          const double drho_tm = df[6 * s + 2], dphi_tm = df[6 * s + 3];
          if (drho_tm == 0.0 && dphi_tm == 0.0) continue;
          const int id = stations[s];
          Complex dh = 0.0;
          for (const auto& t : station_dz[s]) dh += snap.u[1][t.gdof] * t.coeff;
          const double sig_s = station_sigma[id];
          const Complex ey = dh / sig_s;
          const Complex hx = snap.u[1][id];
          const double rho = std::norm(ey / hx) / (omega * kMu0);
          const Complex c(2.0 * rho * drho_tm, -(180.0 / kPi) * dphi_tm);
          p1[id] += -(c / hx);
          const Complex factor = (c / ey) / sig_s;
          for (const auto& t : station_dz[s]) p1[t.gdof] += factor * t.coeff;
          dv_local.emplace_back(id, -c.real() / sig_s);
        }
        if (!solve_symmetric_back(f, 1, p1, lam1[f])) {
          back_ok.store(false, std::memory_order_relaxed);
          return;
        }
        has1[f] = 1;
        back_cnt.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });

  if (!back_ok.load(std::memory_order_relaxed)) return false;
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

  adjoint_contract_eigen(earth_p2_elems, 6, 21, p2_NN, p2_G00, p2_G01, p2_G11,
                         act0, act1, lam0, lam1, bands, count, dquad_out);
  adjoint_contract_eigen(earth_p4u_elems, 15, 120, p4_NN, p4_G00, p4_G01, p4_G11,
                         act0, act1, lam0, lam1, bands, count, dquad_out);

  const size_t n0 = act0.size(), n1 = act1.size();
  std::vector<Complex> ue0(n0 * 15), le0(n0 * 15), ue1(n1 * 15), le1(n1 * 15);
  for (int e : earth_p4c_elems) {
    const ElementData& el = elems[e];
    const int n = el.nloc;
    for (size_t i = 0; i < n0; ++i) {
      const int f = act0[i];
      for (int k = 0; k < n; ++k) {
        ue0[i * 15 + k] = bank[f].u[0][el.gdof[k]];
        le0[i * 15 + k] = lam0[f][el.gdof[k]];
      }
    }
    for (size_t i = 0; i < n1; ++i) {
      const int f = act1[i];
      for (int k = 0; k < n; ++k) {
        ue1[i * 15 + k] = bank[f].u[1][el.gdof[k]];
        le1[i * 15 + k] = lam1[f][el.gdof[k]];
      }
    }
    for (int q = 0; q < nq; ++q) {
      double N[15] = {}, G[15][2] = {};
      eval_p4c_basis(el, q, N, G);
      const double w = qweight[q] * el.area;
      const size_t qidx = static_cast<size_t>(e) * nq + q;
      for (size_t i = 0; i < n0; ++i) {
        const int b = bands ? bands[act0[i]] : 0;
        Complex uval = 0.0, lval = 0.0;
        for (int k = 0; k < n; ++k) {
          uval += N[k] * ue0[i * 15 + k];
          lval += N[k] * le0[i * 15 + k];
        }
        dquad_out[b][qidx] -= w * (uval * lval).real();
      }
      if (n1 > 0) {
        const double sig = qsigma[qidx];
        const double w_inv2 = w / (sig * sig);
        for (size_t i = 0; i < n1; ++i) {
          const int b = bands ? bands[act1[i]] : 0;
          Complex guy = 0.0, guz = 0.0, gly = 0.0, glz = 0.0;
          for (int k = 0; k < n; ++k) {
            guy += G[k][0] * ue1[i * 15 + k];
            guz += G[k][1] * ue1[i * 15 + k];
            gly += G[k][0] * le1[i * 15 + k];
            glz += G[k][1] * le1[i * 15 + k];
          }
          dquad_out[b][qidx] += w_inv2 * (guy * gly + guz * glz).real();
        }
      }
    }
  }
  ++u_cache_uses;
  if (profile_on) prof_adj_elem += (now_s() - tb1);
  return true;
}

// Tangent RHS assembly on earth elements.
}  // namespace psmt2d
