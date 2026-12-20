// Copyright (c) 2026 Peijie Wang et al.
// SPDX-License-Identifier: LGPL-3.0-or-later WITH LicenseRef-Intel-MKL-Linking-Exception
// See LICENSE, COPYING, and LICENSE_MKL_EXCEPTION for full terms.

// Forward TE/TM system assembly, PARDISO factorization/back-substitution,
// and surface station apparent resistivity / phase extraction.
// Supports strict serial execution (freq_threads == 1) as well as lock-free
// frequency-level multithreading (freq_threads > 1) via independent per-frequency
// PARDISO slots and MKL_Set_Num_Threads_Local(1).

#include "psmt2d/solver_session.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <sys/stat.h>

namespace psmt2d {

namespace {

// Single shared persistent worker team for psmt2d_fwd.
// Eliminates per-call OS thread creation/join churn while ensuring each worker
// runs MKL sequentially (MKL_Set_Num_Threads_Local(1)).
class PersistentThreadPool {
 public:
  PersistentThreadPool() = default;

  ~PersistentThreadPool() {
    {
      std::lock_guard<std::mutex> lk(mtx_);
      stop_ = true;
      ++generation_;
    }
    cv_work_.notify_all();
    for (auto& th : workers_) {
      if (th.joinable()) th.join();
    }
  }

  void run(int count, int nworkers, void (*fn)(int, void*), void* ctx) {
    if (count <= 0) return;
    if (nworkers <= 1 || count <= 1) {
      for (int i = 0; i < count; ++i) fn(i, ctx);
      return;
    }

    // Serialize concurrent external callers (rare; keeps dispatch state lock-free inside workers).
    std::lock_guard<std::mutex> call_lk(dispatch_mtx_);

    const int need_bg = nworkers - 1;
    {
      std::lock_guard<std::mutex> lk(mtx_);
      while (static_cast<int>(workers_.size()) < need_bg) {
        const int wid = static_cast<int>(workers_.size());
        workers_.emplace_back(&PersistentThreadPool::worker_loop, this, wid);
      }
      cur_fn_ = fn;
      cur_ctx_ = ctx;
      cur_count_ = count;
      active_bg_ = need_bg;
      next_idx_.store(0, std::memory_order_relaxed);
      has_error_.store(false, std::memory_order_relaxed);
      first_err_ = nullptr;
      remaining_bg_.store(need_bg, std::memory_order_relaxed);
      ++generation_;
    }
    cv_work_.notify_all();

    // Calling thread participates as worker 0 for zero-latency small dispatches.
    sparse_solver_worker_thread_init();
    execute_work();

    // Wait for participating background workers to finish this generation.
    if (remaining_bg_.load(std::memory_order_acquire) > 0) {
      std::unique_lock<std::mutex> lk(mtx_);
      cv_done_.wait(lk, [&]() { return remaining_bg_.load(std::memory_order_acquire) == 0; });
    }

    if (first_err_) {
      std::exception_ptr err = first_err_;
      first_err_ = nullptr;
      std::rethrow_exception(err);
    }
  }

 private:
  void execute_work() {
    try {
      while (!has_error_.load(std::memory_order_relaxed)) {
        const int idx = next_idx_.fetch_add(1, std::memory_order_relaxed);
        if (idx >= cur_count_) break;
        cur_fn_(idx, cur_ctx_);
      }
    } catch (...) {
      has_error_.store(true, std::memory_order_relaxed);
      std::lock_guard<std::mutex> lk(err_mtx_);
      if (!first_err_) first_err_ = std::current_exception();
    }
  }

  void worker_loop(int wid) {
    sparse_solver_worker_thread_init();
    size_t seen_gen = 0;
    for (;;) {
      bool participate = false;
      {
        std::unique_lock<std::mutex> lk(mtx_);
        cv_work_.wait(lk, [&]() { return stop_ || generation_ != seen_gen; });
        if (stop_) return;
        seen_gen = generation_;
        participate = (wid < active_bg_);
      }
      if (participate) {
        execute_work();
        if (remaining_bg_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
          std::lock_guard<std::mutex> lk(mtx_);
          cv_done_.notify_one();
        }
      }
    }
  }

  std::mutex dispatch_mtx_;
  std::mutex mtx_;
  std::mutex err_mtx_;
  std::condition_variable cv_work_;
  std::condition_variable cv_done_;
  std::vector<std::thread> workers_;

  void (*cur_fn_)(int, void*) = nullptr;
  void* cur_ctx_ = nullptr;
  int cur_count_ = 0;
  int active_bg_ = 0;
  size_t generation_ = 0;
  bool stop_ = false;

  std::atomic<int> next_idx_{0};
  std::atomic<int> remaining_bg_{0};
  std::atomic<bool> has_error_{false};
  std::exception_ptr first_err_ = nullptr;
};

PersistentThreadPool& shared_pool() {
  static PersistentThreadPool pool;
  return pool;
}

}  // namespace

void SolverSession::parallel_for_index_impl(int count, int nthreads,
                                            void (*fn)(int, void*), void* ctx) {
  shared_pool().run(count, nthreads, fn, ctx);
}

Complex SolverSession::eval_bc(double y, double z, double omega, bool is_te) const {
  const double tol = 1e-6 * std::max(1.0, x1 - x0);
  const Complex uL = halfspace_1d(z, side_dL, side_sig, omega, is_te);
  const Complex uR = halfspace_1d(z, side_dR, side_sig, omega, is_te);
  if (y < x0 + tol) return uL;
  if (y > x1 - tol) return uR;
  const double raw_frac = (x1 > x0) ? (y - x0) / (x1 - x0) : 0.0;
  const double frac = std::max(0.0, std::min(1.0, raw_frac));
  return uL + (uR - uL) * frac;
}

namespace {

struct SlotTask {
  int slot;
  int mode;  // 0 = TE, 1 = TM
};

void build_freq_mode_schedule(const SolverSession& sess, int nfreq,
                              std::vector<unsigned char>& freq_do_te,
                              std::vector<unsigned char>& freq_do_tm,
                              std::vector<SlotTask>& slot_tasks) {
  freq_do_te.assign(static_cast<size_t>(nfreq), 1);
  freq_do_tm.assign(static_cast<size_t>(nfreq), 1);
  for (int f = 0; f < nfreq; ++f) {
    bool do_te = true, do_tm = true;
    if (static_cast<int>(sess.mode_te.size()) == nfreq &&
        static_cast<int>(sess.mode_tm.size()) == nfreq) {
      do_te = (sess.mode_te[f] != 0);
      do_tm = (sess.mode_tm[f] != 0);
      if (!do_te && !do_tm) {
        do_te = true;
        do_tm = true;
      }
    }
    freq_do_te[static_cast<size_t>(f)] = do_te ? 1 : 0;
    freq_do_tm[static_cast<size_t>(f)] = do_tm ? 1 : 0;
  }

  const int nslots_te = sess.p_te.num_slots();
  const int nslots_tm = sess.p_tm.num_slots();
  slot_tasks.clear();
  slot_tasks.reserve(static_cast<size_t>(nslots_te + nslots_tm));
  for (int s = 0; s < nslots_te; ++s) {
    for (int f = s; f < nfreq; f += nslots_te) {
      if (freq_do_te[static_cast<size_t>(f)]) {
        slot_tasks.push_back(SlotTask{s, 0});
        break;
      }
    }
  }
  for (int s = 0; s < nslots_tm; ++s) {
    for (int f = s; f < nfreq; f += nslots_tm) {
      if (freq_do_tm[static_cast<size_t>(f)]) {
        slot_tasks.push_back(SlotTask{s, 1});
        break;
      }
    }
  }
}

void solve_single_freq_mode(SolverSession& sess, int f, double freq, int mode,
                            bool keep_all_snaps, bool parallel_freqs,
                            std::atomic<int>& first_err, std::atomic<int>& p23_calls) {
  if (first_err.load(std::memory_order_relaxed) != 0) return;

  const double ta0 = (sess.profile_on && !parallel_freqs) ? SolverSession::now_s() : 0.0;
  const double omega = 2.0 * kPi * freq;
  FreqSnapshot& snap = sess.bank[keep_all_snaps ? static_cast<size_t>(f) : 0];
  thread_local std::vector<Complex> ub;
  thread_local std::vector<double> rhs, sol, av_tmp;

  const bool is_te = (mode == 0);
  SparseSolverBank& bank_solver = is_te ? sess.p_te : sess.p_tm;
  const bool store_av = sess.keep_factors && bank_solver.needs_aval_for_backsolve();
  std::vector<double>& av = store_av ? snap.aval[mode] : av_tmp;
  ub.assign(sess.ndof, Complex(0.0, 0.0));

  const int nnz_u = bank_solver.nnz_u;
  av.resize(static_cast<size_t>(nnz_u) * 2);
  rhs.assign(static_cast<size_t>(bank_solver.n) * 2, 0.0);
  sol.assign(static_cast<size_t>(bank_solver.n) * 2, 0.0);

  if (is_te) {
    const double im_scale = 1.0 / (omega * kMu0);
    const Complex a_te(0.0, im_scale);
    double* av_p = av.data();
    const double* msig_p = sess.csr_Msig_te.data();
    const double* s_p = sess.csr_S_te.data();
    for (int p = 0; p < nnz_u; ++p) {
      av_p[2 * p] = msig_p[p];
      av_p[2 * p + 1] = im_scale * s_p[p];
    }
    for (int id : sess.bc_dofs) {
      ub[id] = sess.eval_bc(sess.dof_y[id], sess.dof_z[id], omega, true);
    }
    for (int e : sess.bc_elems_te) {
      const ElementData& el = sess.elems[e];
      const double* S = &sess.elem_S[el.mat_off];
      const double* Msig = &sess.elem_Msig[el.mat_off];
      for (const auto& bc : sess.elem_bc_entries_te[e]) {
        const int p = bc.loc_idx;
        const Complex c0 = (a_te * S[p] + Msig[p]) * ub[bc.bc_col];
        rhs[2 * bc.red_row] -= c0.real();
        rhs[2 * bc.red_row + 1] -= c0.imag();
      }
    }
  } else {
    const double im_scale = -omega * kMu0;
    const Complex b_tm(0.0, im_scale);
    // In TM mode, H_x is identically 1 throughout the air layer and on the air-earth interface.
    for (int id = 0; id < sess.ndof; ++id) {
      if (sess.is_air_dof[id]) ub[id] = Complex(1.0, 0.0);
    }
    double* av_p = av.data();
    const double* sinv_p = sess.csr_Sinv_tm.data();
    const double* m_p = sess.csr_M_tm.data();
    for (int p = 0; p < nnz_u; ++p) {
      av_p[2 * p] = sinv_p[p];
      av_p[2 * p + 1] = im_scale * m_p[p];
    }
    for (int id : sess.bc_dofs) {
      if (!sess.is_air_dof[id]) ub[id] = sess.eval_bc(sess.dof_y[id], sess.dof_z[id], omega, false);
    }
    for (int e : sess.bc_elems_tm) {
      const ElementData& el = sess.elems[e];
      const double* Sinv = &sess.elem_Sinv[el.mat_off];
      const double* M = &sess.elem_M[el.mat_off];
      for (const auto& bc : sess.elem_bc_entries_tm[e]) {
        const int p = bc.loc_idx;
        const Complex c1 = (Sinv[p] + b_tm * M[p]) * ub[bc.bc_col];
        rhs[2 * bc.red_row] -= c1.real();
        rhs[2 * bc.red_row + 1] -= c1.imag();
      }
    }
  }

  if (sess.profile_on && !parallel_freqs) sess.prof_asm += (SolverSession::now_s() - ta0);

  double* p11_ptr = (sess.profile_on && !parallel_freqs) ? &sess.prof_p11 : nullptr;
  double* p23_ptr = (sess.profile_on && !parallel_freqs) ? &sess.prof_p23 : nullptr;
  const int rc = bank_solver.factor_and_solve(f, sess.keep_factors, av.data(), rhs.data(), sol.data(),
                                              p11_ptr, p23_ptr);
  if (rc != 0) {
    int expected = 0;
    first_err.compare_exchange_strong(expected, rc);
    return;
  }
  p23_calls.fetch_add(1, std::memory_order_relaxed);

  std::vector<Complex>& u_dst = snap.u[mode];
  u_dst.assign(sess.ndof, Complex(0.0, 0.0));
  for (int id = 0; id < sess.ndof; ++id) {
    const int r = bank_solver.full_to_red[id];
    u_dst[id] = (r < 0) ? ub[id] : Complex(sol[2 * r], sol[2 * r + 1]);
  }
}

}  // namespace

int SolverSession::run_freqs(const char* config_path, const double* freqs, int nfreq) {
  if (!config_path || !freqs || nfreq <= 0) return 1;
  std::string base = config_path;
  const size_t dot = base.rfind(".config");
  if (dot != std::string::npos) base = base.substr(0, dot);
  if (!load_mesh_and_material(base)) return 1;

  const char* env_solver = std::getenv("MT2D_SOLVER");
  const std::string want_solver = (env_solver && env_solver[0]) ? std::string(env_solver) : solver_name;
  p_te.ensure_backend(want_solver, opt_iparm1, opt_iparm7, opt_iparm20);
  p_tm.ensure_backend(want_solver, opt_iparm1, opt_iparm7, opt_iparm20);
  const int max_workers = std::max(1, freq_threads);
  p_te.configure_slots(nfreq, keep_factors, max_workers);
  p_tm.configure_slots(nfreq, keep_factors, max_workers);

  std::vector<unsigned char> freq_do_te, freq_do_tm;
  std::vector<SlotTask> slot_tasks;
  build_freq_mode_schedule(*this, nfreq, freq_do_te, freq_do_tm, slot_tasks);

  const int nslots_te = p_te.num_slots();
  const int nslots_tm = p_tm.num_slots();
  const int nslot_tasks = static_cast<int>(slot_tasks.size());
  const bool concurrent_solver = p_te.supports_concurrent_slots() && p_tm.supports_concurrent_slots();
  const int nworkers = concurrent_solver ? std::min(nslot_tasks, max_workers) : 1;
  const bool parallel_freqs = (nworkers > 1);

  const bool keep_all_snaps = keep_factors || parallel_freqs;
  const size_t target_snaps = static_cast<size_t>(keep_all_snaps ? nfreq : 1);
  if (bank.size() != target_snaps) {
    bank.assign(target_snaps, FreqSnapshot{});
  }

  const int n2 = static_cast<int>(p2_elems.size());
  const int n4 = nt - n2;
  if (response_mem_only) {
    last_nfreq = nfreq;
    last_nstat = static_cast<int>(stations.size());
    last_ndof = ndof;
    last_n2 = n2;
    last_n4 = n4;
    last_factors = p_te.total_factors() + p_tm.total_factors();
    last_resp.resize(static_cast<size_t>(nfreq) * static_cast<size_t>(last_nstat) * 5);
  } else if (nfreq > 1) {
    for (int f = 0; f < nfreq; ++f) {
      char sub[32];
      std::snprintf(sub, sizeof(sub), "/f%03d", f);
      mkdir((out_dir + sub).c_str(), 0755);
    }
  }

  std::atomic<int> first_err(0);
  std::atomic<int> p23_calls(0);
  const double t_loop0 = profile_on ? now_s() : 0.0;

  auto write_one_freq = [&](int f) {
    if (first_err.load(std::memory_order_relaxed) != 0) return;
    const double freq = freqs[f];
    const double omega = 2.0 * kPi * freq;
    const bool do_te = (freq_do_te[static_cast<size_t>(f)] != 0);
    const bool do_tm = (freq_do_tm[static_cast<size_t>(f)] != 0);
    FreqSnapshot& snap = bank[keep_all_snaps ? static_cast<size_t>(f) : 0];
    if (response_mem_only) {
      if (!compute_station_outputs_mem(f, omega, do_te, do_tm, snap.u[0], snap.u[1])) {
        int expected = 0;
        first_err.compare_exchange_strong(expected, 4);
      }
      return;
    }
    std::string dir = out_dir;
    if (nfreq > 1) {
      char sub[32];
      std::snprintf(sub, sizeof(sub), "/f%03d", f);
      dir += sub;
    }
    if (!write_station_outputs(dir, freq, omega, do_te, do_tm, snap.u[0], snap.u[1], n2, n4)) {
      int expected = 0;
      first_err.compare_exchange_strong(expected, 4);
    }
  };

  if (keep_all_snaps) {
    for (int f = 0; f < nfreq; ++f) {
      const bool do_te = (freq_do_te[static_cast<size_t>(f)] != 0);
      const bool do_tm = (freq_do_tm[static_cast<size_t>(f)] != 0);
      FreqSnapshot& snap = bank[static_cast<size_t>(f)];
      snap.freq = freqs[f];
      snap.solve_mode[0] = do_te;
      snap.solve_mode[1] = do_tm;
      snap.slot[0] = do_te ? (f + 1) : -1;
      snap.slot[1] = do_tm ? (f + 1) : -1;
      if (!do_te) { snap.aval[0].clear(); snap.u[0].clear(); }
      if (!do_tm) { snap.aval[1].clear(); snap.u[1].clear(); }
    }
    parallel_for_index(nslot_tasks, nworkers, [&](int tid) {
      const SlotTask& st = slot_tasks[static_cast<size_t>(tid)];
      const int stride = (st.mode == 0) ? nslots_te : nslots_tm;
      const auto& do_vec = (st.mode == 0) ? freq_do_te : freq_do_tm;
      for (int f = st.slot; f < nfreq; f += stride) {
        if (do_vec[static_cast<size_t>(f)]) {
          solve_single_freq_mode(*this, f, freqs[f], st.mode, keep_all_snaps, parallel_freqs,
                                 first_err, p23_calls);
          if (first_err.load(std::memory_order_relaxed) != 0) return;
        }
      }
    });
    if (first_err.load(std::memory_order_relaxed) == 0) {
      parallel_for_index(nfreq, std::min(nfreq, max_workers), write_one_freq);
    }
  } else {
    for (int f = 0; f < nfreq; ++f) {
      const bool do_te = (freq_do_te[static_cast<size_t>(f)] != 0);
      const bool do_tm = (freq_do_tm[static_cast<size_t>(f)] != 0);
      FreqSnapshot& snap = bank[0];
      snap.freq = freqs[f];
      snap.solve_mode[0] = do_te;
      snap.solve_mode[1] = do_tm;
      snap.slot[0] = do_te ? (f + 1) : -1;
      snap.slot[1] = do_tm ? (f + 1) : -1;
      if (do_te) solve_single_freq_mode(*this, f, freqs[f], 0, keep_all_snaps, parallel_freqs, first_err, p23_calls);
      else { snap.aval[0].clear(); snap.u[0].clear(); }
      if (do_tm) solve_single_freq_mode(*this, f, freqs[f], 1, keep_all_snaps, parallel_freqs, first_err, p23_calls);
      else { snap.aval[1].clear(); snap.u[1].clear(); }
      if (first_err.load(std::memory_order_relaxed) != 0) break;
      write_one_freq(f);
      if (first_err.load(std::memory_order_relaxed) != 0) break;
    }
  }

  if (profile_on) {
    cnt_p23 += p23_calls.load(std::memory_order_relaxed);
    if (parallel_freqs) prof_p23 += (now_s() - t_loop0);
  }
  return first_err.load(std::memory_order_relaxed);
}

namespace {
struct StationMtResponse {
  Complex ex = 0.0, hx = 0.0, ey = 0.0, hy = 0.0;
  double rho_te = 0.0, rho_tm = 0.0, phi_te = 0.0, phi_tm = 0.0;
};

bool compute_station_mt_response(double omega, bool do_te, bool do_tm,
                                 const std::vector<StationTerm>& dz_terms,
                                 int id, double sigma_id,
                                 const std::vector<Complex>& u0,
                                 const std::vector<Complex>& u1,
                                 StationMtResponse& out) {
  if (!(omega > 0.0) || !std::isfinite(omega)) return false;
  if (do_tm && (!(sigma_id > 0.0) || !std::isfinite(sigma_id))) return false;
  const Complex kI = imag_unit();
  Complex de = 0.0, dh = 0.0;
  for (const auto& t : dz_terms) {
    if (do_te) de += u0[t.gdof] * t.coeff;
    if (do_tm) dh += u1[t.gdof] * t.coeff;
  }
  out.hy = do_te ? (de / (kI * omega * kMu0)) : Complex(0.0, 0.0);
  out.ey = do_tm ? (dh / sigma_id) : Complex(0.0, 0.0);
  out.ex = do_te ? u0[id] : Complex(0.0, 0.0);
  out.hx = do_tm ? u1[id] : Complex(0.0, 0.0);
  if (do_te && !(std::norm(out.hy) > 0.0)) return false;
  if (do_tm && !(std::norm(out.hx) > 0.0)) return false;
  const Complex zte = do_te ? (out.ex / out.hy) : Complex(0.0, 0.0);
  const Complex ztm = do_tm ? (out.ey / out.hx) : Complex(0.0, 0.0);
  out.rho_te = do_te ? (std::norm(zte) / (omega * kMu0)) : 0.0;
  out.rho_tm = do_tm ? (std::norm(ztm) / (omega * kMu0)) : 0.0;
  out.phi_te = do_te ? (std::arg(zte) * 180.0 / kPi) : 0.0;
  out.phi_tm = do_tm ? (std::arg(ztm) * 180.0 / kPi) : 0.0;
  return std::isfinite(out.rho_te) && std::isfinite(out.rho_tm) &&
         std::isfinite(out.phi_te) && std::isfinite(out.phi_tm);
}
}  // namespace

bool SolverSession::compute_station_outputs_mem(int f, double omega, bool do_te, bool do_tm,
                                                const std::vector<Complex>& u0,
                                                const std::vector<Complex>& u1) {
  const int nstat = static_cast<int>(stations.size());
  double* dst = last_resp.data() + static_cast<size_t>(f) * static_cast<size_t>(nstat) * 5;
  for (int s = 0; s < nstat; ++s) {
    const int id = stations[s];
    StationMtResponse resp;
    if (!compute_station_mt_response(omega, do_te, do_tm, station_dz[s], id, station_sigma[id], u0, u1, resp)) {
      return false;
    }
    dst[5 * s + 0] = vy[id];
    dst[5 * s + 1] = resp.rho_te;
    dst[5 * s + 2] = resp.rho_tm;
    dst[5 * s + 3] = resp.phi_te;
    dst[5 * s + 4] = resp.phi_tm;
  }
  return true;
}

bool SolverSession::write_station_outputs(const std::string& dir, double freq, double omega,
                                          bool do_te, bool do_tm,
                                          const std::vector<Complex>& u0,
                                          const std::vector<Complex>& u1,
                                          int n2, int n4) const {
  FILE* fp = std::fopen((dir + "/2dmt_station_results").c_str(), "wb");
  if (!fp) return false;
  const int nstat = static_cast<int>(stations.size());
  for (int s = 0; s < nstat; ++s) {
    const int id = stations[s];
    StationMtResponse resp;
    if (!compute_station_mt_response(omega, do_te, do_tm, station_dz[s], id, station_sigma[id], u0, u1, resp)) {
      std::fclose(fp);
      return false;
    }
    std::fprintf(fp,
        "%d %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e\n",
        id, vy[id], vz[id], resp.rho_te, resp.rho_tm, resp.phi_te, resp.phi_tm,
        resp.ex.real(), resp.ex.imag(), resp.hx.real(), resp.hx.imag(),
        resp.ey.real(), resp.ey.imag(), resp.hy.real(), resp.hy.imag());
  }
  std::fclose(fp);

  FILE* fd = std::fopen((dir + "/2dmt_discretization").c_str(), "wb");
  if (!fd) return false;
  std::fprintf(fd, "24 %d %d %d\n", ndof, n2, n4);
  std::fclose(fd);

  FILE* fe = std::fopen((dir + "/2dmt_solver_execution.json").c_str(), "wb");
  if (!fe) return false;
  std::fprintf(fe,
      "{\"schema\":1,\"frequency\":%.17g,\"solver\":\"%s\",\"solver_executed\":true,\"pardiso_executed\":true,\"mtype\":6,\"factors\":%d,\"freq_threads\":%d,\"error\":0}\n",
      freq, p_te.backend_name(), p_te.total_factors() + p_tm.total_factors(), freq_threads);
  std::fclose(fe);
  return true;
}

bool SolverSession::solve_symmetric_back(int f, int mode, const std::vector<Complex>& rhs_full,
                                         std::vector<Complex>& sol_full) {
  if (f < 0 || f >= static_cast<int>(bank.size())) return false;
  SparseSolverBank& ph = (mode == 0) ? p_te : p_tm;
  const FreqSnapshot& snap = bank[f];
  if (!snap.solve_mode[mode] || snap.slot[mode] < 1) return false;
  if (!ph.any_ready()) return false;

  thread_local std::vector<double> back_b;
  thread_local std::vector<double> back_x;
  const size_t n2 = static_cast<size_t>(ph.n) * 2;
  if (back_b.size() < n2) back_b.resize(n2);
  if (back_x.size() < n2) back_x.resize(n2);

  for (int r = 0; r < ph.n; ++r) {
    const Complex& v = rhs_full[ph.red_to_full[r]];
    back_b[2 * r] = v.real();
    back_b[2 * r + 1] = v.imag();
  }
  const double* aval_ptr = snap.aval[mode].empty() ? nullptr : snap.aval[mode].data();
  if (ph.solve_back(f, aval_ptr, back_b.data(), back_x.data()) != 0) {
    return false;
  }
  sol_full.assign(ndof, Complex(0.0, 0.0));
  for (int r = 0; r < ph.n; ++r) {
    sol_full[ph.red_to_full[r]] = Complex(back_x[2 * r], back_x[2 * r + 1]);
  }
  return true;
}

}  // namespace psmt2d
