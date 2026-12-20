// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Mesh loading, mixed-order P2/P4 DOF numbering, CSR sparsity construction,
// and element material matrix integration.

#include "psmt2d/solver_session.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <sstream>
#include <sys/stat.h>
#include <utility>

namespace psmt2d {

SolverSession::SolverSession() {
  if (const char* p = std::getenv("PSMT2D_PROFILE")) profile_on = (p[0] == '1');
  if (const char* s = std::getenv("PSMT2D_IPARM1")) opt_iparm1 = std::atoi(s);
  if (const char* s = std::getenv("PSMT2D_IPARM7")) opt_iparm7 = std::atoi(s);
  if (const char* s = std::getenv("PSMT2D_IPARM20")) opt_iparm20 = std::atoi(s);
  if (const char* s = std::getenv("PSMT2D_FREQ_THREADS")) {
    if (std::strcmp(s, "auto") == 0 || std::strcmp(s, "AUTO") == 0) {
      const unsigned hc = std::thread::hardware_concurrency();
      freq_threads = (hc > 0) ? static_cast<int>(hc) : 1;
    } else {
      const int v = std::atoi(s);
      freq_threads = (v > 0) ? v : 1;
    }
  } else if (const char* inv_th = std::getenv("INV2D_THREADS")) {
    const int v = std::atoi(inv_th);
    freq_threads = (v > 0) ? v : 1;
  } else {
    const unsigned hc = std::thread::hardware_concurrency();
    freq_threads = (hc > 0) ? std::min(static_cast<int>(hc), 12) : 1;
  }
}

SolverSession::~SolverSession() {
  if (profile_on) {
    std::fprintf(stderr,
        "[PSMT2D_PROFILE] freq_threads=%d io=%.3fs mat=%.3fs asm=%.3fs p11=%.3fs p23=%.3fs(%d) | "
        "adj_back=%.3fs(%d) adj_elem=%.3fs | jvp_elem=%.3fs jvp_back=%.3fs(%d) | "
        "nred_te=%d nred_tm=%d\n",
        freq_threads, prof_io, prof_mat, prof_asm, prof_p11, prof_p23, cnt_p23,
        prof_adj_back, cnt_adj_back, prof_adj_elem, prof_jvp_elem, prof_jvp_back, cnt_jvp_back,
        p_te.n, p_tm.n);
  }
  release_pardiso();
}

void SolverSession::release_pardiso() {
  p_te.release();
  p_tm.release();
  std::vector<FreqSnapshot>().swap(bank);
  std::vector<std::vector<Complex>>().swap(ws_lam0);
  std::vector<std::vector<Complex>>().swap(ws_lam1);
  std::vector<std::vector<Complex>>().swap(ws_r0);
  std::vector<std::vector<Complex>>().swap(ws_r1);
  std::vector<int>().swap(ws_jvp_nz_idx);
  std::vector<double>().swap(ws_jvp_k_te);
  std::vector<double>().swap(ws_jvp_k_tm);
}

void SolverSession::eval_p4c_basis(const ElementData& el, int q,
                                   double N[15], double G[15][2]) const {
  const double* n4 = &ref_N4[q * 15];
  const double* d4 = &ref_dN4[q * 45];
  double D[15][3] = {};
  for (int j = 0; j < el.nloc; ++j) N[j] = 0.0;
  for (const auto& te : el.t_nz) {
    const int k = te.k, j = te.j;
    const double t = te.val;
    N[j] += n4[k] * t;
    D[j][0] += d4[3 * k] * t;
    D[j][1] += d4[3 * k + 1] * t;
    D[j][2] += d4[3 * k + 2] * t;
  }
  for (int j = 0; j < el.nloc; ++j) {
    G[j][0] = D[j][0] * el.gl[0][0] + D[j][1] * el.gl[1][0] + D[j][2] * el.gl[2][0];
    G[j][1] = D[j][0] * el.gl[0][1] + D[j][1] * el.gl[1][1] + D[j][2] * el.gl[2][1];
  }
}

void SolverSession::compute_material_matrices_eigen(
    const std::vector<int>& ids, int nloc, int nsym,
    const std::vector<double>& ref_NN,
    const std::vector<double>& ref_G00,
    const std::vector<double>& ref_G01,
    const std::vector<double>& ref_G11) {
  const int ne = static_cast<int>(ids.size());
  if (ne == 0) return;

  constexpr int kTile = 64;
  const int ntiles = (ne + kTile - 1) / kTile;
  const int nworkers = std::min(ntiles, std::max(1, freq_threads));

  parallel_for_index(ntiles, nworkers, [&](int tile_idx) {
    const int beg = tile_idx * kTile;
    const int nb = std::min(kTile, ne - beg);

    thread_local std::vector<double> tl_A, tl_B, tl_C, tl_D, tl_E, tl_F;
    const size_t nq_nb = static_cast<size_t>(nq) * static_cast<size_t>(nb);
    const size_t ns_nb = static_cast<size_t>(nsym) * static_cast<size_t>(nb);
    if (tl_A.size() < nq_nb) tl_A.resize(nq_nb);
    if (tl_B.size() < nq_nb) tl_B.resize(nq_nb);
    if (tl_C.size() < ns_nb) tl_C.resize(ns_nb);
    if (tl_D.size() < ns_nb) tl_D.resize(ns_nb);
    if (tl_E.size() < ns_nb) tl_E.resize(ns_nb);
    if (tl_F.size() < ns_nb) tl_F.resize(ns_nb);

    for (int i = 0; i < nb; ++i) {
      const int e = ids[beg + i];
      const double area = elems[e].area;
      const double* sq = &qsigma[static_cast<size_t>(e) * nq];
      for (int q = 0; q < nq; ++q) {
        tl_A[static_cast<size_t>(q) * nb + i] = sq[q] * area;
        tl_B[static_cast<size_t>(q) * nb + i] = area / sq[q];
      }
    }
    eigen_gemm(nsym, nb, nq, ref_NN.data(), tl_A.data(), tl_C.data());
    eigen_gemm(nsym, nb, nq, ref_G00.data(), tl_B.data(), tl_D.data());
    eigen_gemm(nsym, nb, nq, ref_G01.data(), tl_B.data(), tl_E.data());
    eigen_gemm(nsym, nb, nq, ref_G11.data(), tl_B.data(), tl_F.data());

    for (int i = 0; i < nb; ++i) {
      const int e = ids[beg + i];
      const ElementData& el = elems[e];
      const double g00 = el.g00, g01 = el.g01, g11 = el.g11;
      double* ms = &elem_Msig[el.mat_off];
      double* si = &elem_Sinv[el.mat_off];
      int s = 0;
      for (int k = 0; k < nloc; ++k) {
        for (int l = k; l < nloc; ++l, ++s) {
          const size_t pos = static_cast<size_t>(s) * nb + i;
          const double mv = tl_C[pos];
          const double sv = g00 * tl_D[pos] + g01 * tl_E[pos] + g11 * tl_F[pos];
          ms[k * nloc + l] = mv;
          ms[l * nloc + k] = mv;
          si[k * nloc + l] = sv;
          si[l * nloc + k] = sv;
        }
      }
    }
  });
}

namespace {

bool stat_file_sig(const std::string& path, SolverSession::FileSig& out) {
  struct stat st;
  if (::stat(path.c_str(), &st) != 0) return false;
  out.size = static_cast<long long>(st.st_size);
  out.ino = static_cast<long long>(st.st_ino);
#if defined(__APPLE__)
  out.mtime_sec = static_cast<long long>(st.st_mtimespec.tv_sec);
  out.mtime_nsec = static_cast<long long>(st.st_mtimespec.tv_nsec);
#else
  out.mtime_sec = static_cast<long long>(st.st_mtim.tv_sec);
  out.mtime_nsec = static_cast<long long>(st.st_mtim.tv_nsec);
#endif
  return true;
}

bool parse_and_commit_raw_mesh(SolverSession& sess,
                               const std::string& base,
                               const std::string& ord_path,
                               bool stat_ok,
                               const SolverSession::FileSig& cur_sig_node,
                               const SolverSession::FileSig& cur_sig_ele,
                               const SolverSession::FileSig& cur_sig_ord,
                               std::string& cur_node,
                               std::string& cur_ele,
                               std::string& cur_ord) {
  int f_nv = 0, f_nt = 0;
  std::vector<double> f_vy, f_vz;
  std::vector<int> f_vm, f_triv, f_attr, f_ord;
  {
    std::istringstream in(cur_node);
    int dim = 0, nattr = 0, nbm = 0;
    in >> f_nv >> dim >> nattr >> nbm;
    if (!in || f_nv <= 0) return false;
    f_vy.assign(f_nv, 0.0);
    f_vz.assign(f_nv, 0.0);
    f_vm.assign(f_nv, 0);
    for (int i = 0; i < f_nv; ++i) {
      int id = 0;
      in >> id >> f_vy[i] >> f_vz[i];
      if (nbm > 0) in >> f_vm[i];
    }
    if (!in) return false;
  }
  {
    std::istringstream in(cur_ele);
    int npe = 0, nattr = 0;
    in >> f_nt >> npe >> nattr;
    if (!in || f_nt <= 0 || npe != 3) return false;
    f_triv.resize(static_cast<size_t>(f_nt) * 3);
    f_attr.assign(f_nt, 0);
    for (int e = 0; e < f_nt; ++e) {
      int id = 0;
      in >> id >> f_triv[3 * e] >> f_triv[3 * e + 1] >> f_triv[3 * e + 2];
      if (nattr > 0) in >> f_attr[e];
    }
    if (!in) return false;
  }
  {
    std::istringstream in(cur_ord);
    int n_ord = 0;
    in >> n_ord;
    if (!in || n_ord != f_nt) return false;
    f_ord.assign(f_nt, 2);
    for (int e = 0; e < f_nt; ++e) in >> f_ord[e];
    if (!in) return false;
  }

  sess.release_pardiso();
  sess.nv = f_nv;
  sess.nt = f_nt;
  sess.vy = std::move(f_vy);
  sess.vz = std::move(f_vz);
  sess.vmarker = std::move(f_vm);
  sess.tri_v_cache = std::move(f_triv);
  sess.tri_attr_cache = std::move(f_attr);
  sess.orders_cache = std::move(f_ord);
  sess.raw_node = std::move(cur_node);
  sess.raw_ele = std::move(cur_ele);
  sess.raw_ord = std::move(cur_ord);
  if (stat_ok) {
    sess.cached_base = base;
    sess.cached_ord_path = ord_path;
    sess.sig_node = cur_sig_node;
    sess.sig_ele = cur_sig_ele;
    sess.sig_ord = cur_sig_ord;
  } else {
    sess.cached_base.clear();
  }
  sess.geom_cached = false;
  return true;
}

bool load_conductivity_payload(SolverSession& sess,
                               const std::string& base,
                               std::vector<double>& f_bary,
                               std::vector<double>& f_qw) {
  const bool use_mem_mat =
      (sess.ext_qsigma != nullptr && sess.ext_station_sigma != nullptr &&
       sess.ext_nt == sess.nt && sess.ext_nq == 100 && sess.ext_nv == sess.nv &&
       (sess.geom_cached || (sess.ext_bary != nullptr && sess.ext_qweight != nullptr)));
  if (use_mem_mat) {
    sess.nq = 100;
    if (!sess.geom_cached) {
      f_bary.assign(sess.ext_bary, sess.ext_bary + 300);
      f_qw.assign(sess.ext_qweight, sess.ext_qweight + 100);
    }
    const size_t nq_tot = static_cast<size_t>(sess.nt) * static_cast<size_t>(sess.nq);
    sess.qsigma.resize(nq_tot);
    std::memcpy(sess.qsigma.data(), sess.ext_qsigma, nq_tot * sizeof(double));
    sess.station_sigma.resize(static_cast<size_t>(sess.nv));
    std::memcpy(sess.station_sigma.data(), sess.ext_station_sigma,
                static_cast<size_t>(sess.nv) * sizeof(double));
    return true;
  }

  {
    FILE* fp = std::fopen((base + ".sigma_quad.bin").c_str(), "rb");
    if (!fp) return false;
    char magic[4];
    std::uint32_t hdr[3] = {0, 0, 0};
    bool ok = std::fread(magic, 1, 4, fp) == 4 &&
              std::fread(hdr, 4, 3, fp) == 3 &&
              std::memcmp(magic, "SIGQ", 4) == 0 &&
              hdr[0] == 2 && static_cast<int>(hdr[1]) == sess.nt && hdr[2] == 100;
    if (!ok) {
      std::fclose(fp);
      return false;
    }
    sess.nq = 100;
    if (!sess.geom_cached) {
      f_bary.resize(300);
      f_qw.resize(100);
      ok = std::fread(f_bary.data(), sizeof(double), 300, fp) == 300 &&
           std::fread(f_qw.data(), sizeof(double), 100, fp) == 100;
    } else {
      ok = (std::fseek(fp, 400 * static_cast<long>(sizeof(double)), SEEK_CUR) == 0);
    }
    sess.qsigma.resize(static_cast<size_t>(sess.nt) * sess.nq);
    if (ok) ok = std::fread(sess.qsigma.data(), sizeof(double), sess.qsigma.size(), fp) == sess.qsigma.size();
    std::fclose(fp);
    if (!ok) return false;
  }

  // Read binary SACC v2 station conductivity (fallback to float SIGV v1).
  sess.station_sigma.assign(sess.nv, 0.0);
  FILE* fp = std::fopen((base + ".accuracy_sigma.bin").c_str(), "rb");
  if (fp) {
    char magic[4];
    std::uint32_t hdr[3] = {0, 0, 0};
    const bool ok = std::fread(magic, 1, 4, fp) == 4 &&
                    std::fread(hdr, 4, 3, fp) == 3 &&
                    std::memcmp(magic, "SACC", 4) == 0 &&
                    hdr[0] == 2 && static_cast<int>(hdr[1]) == sess.nv &&
                    std::fread(sess.station_sigma.data(), sizeof(double), sess.nv, fp) ==
                        static_cast<size_t>(sess.nv);
    std::fclose(fp);
    if (!ok) return false;
  } else {
    FILE* fv = std::fopen((base + ".sigma_vertex.bin").c_str(), "rb");
    if (fv) {
      char magic[4];
      std::uint32_t hdr[2] = {0, 0};
      bool ok = std::fread(magic, 1, 4, fv) == 4 &&
                std::fread(hdr, 4, 2, fv) == 2 &&
                std::memcmp(magic, "SIGV", 4) == 0 &&
                static_cast<int>(hdr[1]) == sess.nv;
      if (ok) {
        std::vector<float> tmp(sess.nv);
        ok = std::fread(tmp.data(), sizeof(float), sess.nv, fv) == static_cast<size_t>(sess.nv);
        if (ok) {
          for (int i = 0; i < sess.nv; ++i) sess.station_sigma[i] = static_cast<double>(tmp[i]);
        }
      }
      std::fclose(fv);
      if (!ok) return false;
    }
  }
  return true;
}

bool parse_env_double_strict(const char* name, double& out, bool& was_set) {
  was_set = false;
  const char* raw = std::getenv(name);
  if (raw == nullptr || raw[0] == '\0') return true;
  char* endp = nullptr;
  const double v = std::strtod(raw, &endp);
  if (endp == raw || (endp && *endp != '\0') || !std::isfinite(v)) return false;
  out = v;
  was_set = true;
  return true;
}

void assemble_material_matrices_and_csr(SolverSession& sess) {
  const size_t mat_total = sess.elem_S.size();
  sess.elem_Sinv.assign(mat_total, 0.0);
  sess.elem_Msig.assign(mat_total, 0.0);

  sess.compute_material_matrices_eigen(sess.p2_elems, 6, 21, sess.p2_NN, sess.p2_G00, sess.p2_G01, sess.p2_G11);
  sess.compute_material_matrices_eigen(sess.p4u_elems, 15, 120, sess.p4_NN, sess.p4_G00, sess.p4_G01, sess.p4_G11);

  for (int e : sess.p4c_elems) {
    const ElementData& el = sess.elems[e];
    const int n = el.nloc;
    const double* sig_e = &sess.qsigma[static_cast<size_t>(e) * sess.nq];
    double* ms = &sess.elem_Msig[el.mat_off];
    double* si = &sess.elem_Sinv[el.mat_off];
    for (int q = 0; q < sess.nq; ++q) {
      double N[15] = {}, G[15][2] = {};
      sess.eval_p4c_basis(el, q, N, G);
      const double sig = sig_e[q];
      const double w = sess.qweight[q] * el.area;
      const double w_inv = w / sig;
      const double w_sig = w * sig;
      for (int k = 0; k < n; ++k) {
        const double gk0 = G[k][0], gk1 = G[k][1], nk = N[k];
        for (int l = k; l < n; ++l) {
          const int idx = k * n + l;
          si[idx] += w_inv * (gk0 * G[l][0] + gk1 * G[l][1]);
          ms[idx] += w_sig * (nk * N[l]);
        }
      }
    }
    for (int k = 0; k < n; ++k) {
      for (int l = 0; l < k; ++l) {
        si[k * n + l] = si[l * n + k];
        ms[k * n + l] = ms[l * n + k];
      }
    }
  }

  // Assemble conductivity-dependent real CSR arrays once per model (reused across all frequencies).
  sess.csr_Msig_te.assign(static_cast<size_t>(sess.p_te.nnz_u), 0.0);
  sess.csr_Sinv_tm.assign(static_cast<size_t>(sess.p_tm.nnz_u), 0.0);
  sess.parallel_for_index(2, std::min(2, std::max(1, sess.freq_threads)), [&](int mode) {
    if (mode == 0) {
      for (int e = 0; e < sess.nt; ++e) {
        const double* Msig = &sess.elem_Msig[sess.elems[e].mat_off];
        for (const auto& sc : sess.elem_upper_scatter_te[e]) {
          sess.csr_Msig_te[sc.csr_pos] += Msig[sc.loc_idx];
        }
      }
    } else {
      for (int e = 0; e < sess.nt; ++e) {
        if (sess.elems[e].attr < 0) continue;
        const double* Sinv = &sess.elem_Sinv[sess.elems[e].mat_off];
        for (const auto& sc : sess.elem_upper_scatter_tm[e]) {
          sess.csr_Sinv_tm[sc.csr_pos] += Sinv[sc.loc_idx];
        }
      }
    }
  });
}

}  // namespace

bool SolverSession::load_mesh_and_material(const std::string& base) {
  const double t0 = profile_on ? now_s() : 0.0;
  const char* ord_env = std::getenv("MT2D_HP24_ORDERS");
  std::string ord_path = (ord_env && ord_env[0]) ? std::string(ord_env) : (base + ".orders");

  FileSig cur_sig_node, cur_sig_ele, cur_sig_ord;
  const bool stat_ok = stat_file_sig(base + ".node", cur_sig_node) &&
                       stat_file_sig(base + ".ele", cur_sig_ele) &&
                       stat_file_sig(ord_path, cur_sig_ord);
  bool same_raw_mesh = geom_cached && stat_ok &&
                       base == cached_base && ord_path == cached_ord_path &&
                       cur_sig_node == sig_node && cur_sig_ele == sig_ele && cur_sig_ord == sig_ord;

  std::string cur_node, cur_ele, cur_ord;
  if (!same_raw_mesh) {
    if (!read_file_bytes(base + ".node", cur_node) ||
        !read_file_bytes(base + ".ele", cur_ele) ||
        !read_file_bytes(ord_path, cur_ord)) {
      return false;
    }
    same_raw_mesh = geom_cached &&
                    cur_node == raw_node &&
                    cur_ele == raw_ele &&
                    cur_ord == raw_ord;
    if (same_raw_mesh && stat_ok) {
      cached_base = base;
      cached_ord_path = ord_path;
      sig_node = cur_sig_node;
      sig_ele = cur_sig_ele;
      sig_ord = cur_sig_ord;
    }
  }

  if (!same_raw_mesh &&
      !parse_and_commit_raw_mesh(*this, base, ord_path, stat_ok,
                                 cur_sig_node, cur_sig_ele, cur_sig_ord,
                                 cur_node, cur_ele, cur_ord)) {
    return false;
  }

  std::vector<double> f_bary, f_qw;
  if (!load_conductivity_payload(*this, base, f_bary, f_qw)) return false;

  side_sig = 0.01;
  side_dL = 0.0;
  side_dR = 0.0;
  has_explicit_side_dL = false;
  has_explicit_side_dR = false;
  bool has_side_sig = false;
  if (!parse_env_double_strict("MT2D_SIDE_SIG", side_sig, has_side_sig) || !(side_sig > 0.0)) {
    return false;
  }
  if (!parse_env_double_strict("MT2D_SIDE_DL", side_dL, has_explicit_side_dL)) {
    return false;
  }
  if (!parse_env_double_strict("MT2D_SIDE_DR", side_dR, has_explicit_side_dR)) {
    return false;
  }
  const char* out_env = std::getenv("MT2D_OUT_DIR");
  out_dir = (out_env != nullptr && out_env[0] != '\0') ? out_env : ".";

  if (!geom_cached) {
    bary = std::move(f_bary);
    qweight = std::move(f_qw);
    if (!build_geometry()) return false;
    geom_cached = true;
  } else if (has_auto_side_d) {
    if (!has_explicit_side_dL) side_dL = auto_dL;
    if (!has_explicit_side_dR) side_dR = auto_dR;
  }
  const double t1 = profile_on ? now_s() : 0.0;
  if (profile_on) prof_io += (t1 - t0);

  qinv_sig2.resize(qsigma.size());
  for (size_t i = 0; i < qsigma.size(); ++i) {
    const double sq = qsigma[i];
    if (!(sq > 0.0) || !std::isfinite(sq)) return false;
    qinv_sig2[i] = 1.0 / (sq * sq);
  }
  for (int s : stations) {
    if (!(station_sigma[s] > 1e-12) || !std::isfinite(station_sigma[s])) return false;
  }

  assemble_material_matrices_and_csr(*this);
  if (profile_on) prof_mat += (now_s() - t1);
  return true;
}

}  // namespace psmt2d
