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
  const double frac = (x1 > x0) ? (y - x0) / (x1 - x0) : 0.0;
  return uL + (uR - uL) * frac;
}

int SolverSession::run_freqs(const char* config_path, const double* freqs, int nfreq) {
  if (!config_path || !freqs || nfreq <= 0) return 1;
  std::string base = config_path;
  const size_t dot = base.rfind(".config");
  if (dot != std::string::npos) base = base.substr(0, dot);
  if (!load_mesh_and_material(base)) return 1;

  cache_p2.invalidate();
  cache_p4u.invalidate();
  u_cache_uses = 0;

  // Determine active (frequency, mode) work masks; schedule TE slots before TM slots (LPT)
  // since TE has roughly 2x as many reduced DOFs as TM, eliminating wave-tail worker idle time.
  std::vector<unsigned char> freq_do_te(static_cast<size_t>(nfreq), 1);
  std::vector<unsigned char> freq_do_tm(static_cast<size_t>(nfreq), 1);
  for (int f = 0; f < nfreq; ++f) {
    bool do_te = true, do_tm = true;
    if (static_cast<int>(mode_te.size()) == nfreq && static_cast<int>(mode_tm.size()) == nfreq) {
      do_te = (mode_te[f] != 0);
      do_tm = (mode_tm[f] != 0);
      if (!do_te && !do_tm) {
        do_te = true;
        do_tm = true;
      }
    }
    freq_do_te[static_cast<size_t>(f)] = do_te ? 1 : 0;
    freq_do_tm[static_cast<size_t>(f)] = do_tm ? 1 : 0;
  }

  const char* env_solver = std::getenv("MT2D_SOLVER");
  const std::string want_solver = (env_solver && env_solver[0]) ? std::string(env_solver) : solver_name;
  p_te.ensure_backend(want_solver, opt_iparm1, opt_iparm7, opt_iparm20);
  p_tm.ensure_backend(want_solver, opt_iparm1, opt_iparm7, opt_iparm20);
  const int max_workers = std::max(1, freq_threads);
  p_te.configure_slots(nfreq, keep_factors, max_workers);
  p_tm.configure_slots(nfreq, keep_factors, max_workers);

  struct SlotTask {
    int slot;
    int mode;  // 0 = TE, 1 = TM
  };
  std::vector<SlotTask> slot_tasks;
  const int nslots_te = p_te.num_slots();
  const int nslots_tm = p_tm.num_slots();
  slot_tasks.reserve(static_cast<size_t>(nslots_te + nslots_tm));
  for (int s = 0; s < nslots_te; ++s) {
    bool has_work = false;
    for (int f = s; f < nfreq; f += nslots_te) {
      if (freq_do_te[static_cast<size_t>(f)]) {
        has_work = true;
        break;
      }
    }
    if (has_work) slot_tasks.push_back(SlotTask{s, 0});
  }
  for (int s = 0; s < nslots_tm; ++s) {
    bool has_work = false;
    for (int f = s; f < nfreq; f += nslots_tm) {
      if (freq_do_tm[static_cast<size_t>(f)]) {
        has_work = true;
        break;
      }
    }
    if (has_work) slot_tasks.push_back(SlotTask{s, 1});
  }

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
    // Pre-create per-frequency output directories serially to avoid filesystem contention.
    for (int f = 0; f < nfreq; ++f) {
      char sub[32];
      std::snprintf(sub, sizeof(sub), "/f%03d", f);
      mkdir((out_dir + sub).c_str(), 0755);
    }
  }

  std::atomic<int> first_err(0);
  std::atomic<int> p23_calls(0);
  const double t_loop0 = profile_on ? now_s() : 0.0;

  auto solve_one_mode = [&](int f, int mode) {
    if (first_err.load(std::memory_order_relaxed) != 0) return;

    const double ta0 = (profile_on && !parallel_freqs) ? now_s() : 0.0;
    const double freq = freqs[f];
    const double omega = 2.0 * kPi * freq;
    FreqSnapshot& snap = bank[keep_all_snaps ? static_cast<size_t>(f) : 0];
    thread_local std::vector<Complex> ub;
    thread_local std::vector<double> rhs, sol, av_tmp;

    if (mode == 0) {
      const double im_scale = 1.0 / (omega * kMu0);
      const Complex a_te(0.0, im_scale);
      const bool store_av0 = keep_factors && p_te.needs_aval_for_backsolve();
      std::vector<double>& av0 = store_av0 ? snap.aval[0] : av_tmp;
      ub.assign(ndof, Complex(0.0, 0.0));
      const int nnz_u = p_te.nnz_u;
      av0.resize(static_cast<size_t>(nnz_u) * 2);
      rhs.assign(static_cast<size_t>(p_te.n) * 2, 0.0);
      sol.assign(static_cast<size_t>(p_te.n) * 2, 0.0);

      double* av0_p = av0.data();
      const double* msig_p = csr_Msig_te.data();
      const double* s_p = csr_S_te.data();
      for (int p = 0; p < nnz_u; ++p) {
        av0_p[2 * p] = msig_p[p];
        av0_p[2 * p + 1] = im_scale * s_p[p];
      }

      for (int id : bc_dofs) {
        ub[id] = eval_bc(dof_y[id], dof_z[id], omega, true);
      }
      for (int e : bc_elems_te) {
        const ElementData& el = elems[e];
        const double* S = &elem_S[el.mat_off];
        const double* Msig = &elem_Msig[el.mat_off];
        for (const auto& bc : elem_bc_entries_te[e]) {
          const int p = bc.loc_idx;
          const Complex c0 = (a_te * S[p] + Msig[p]) * ub[bc.bc_col];
          rhs[2 * bc.red_row] -= c0.real();
          rhs[2 * bc.red_row + 1] -= c0.imag();
        }
      }
      if (profile_on && !parallel_freqs) prof_asm += (now_s() - ta0);

      double* p11_ptr = (profile_on && !parallel_freqs) ? &prof_p11 : nullptr;
      double* p23_ptr = (profile_on && !parallel_freqs) ? &prof_p23 : nullptr;
      const int rc = p_te.factor_and_solve(f, keep_factors, av0.data(), rhs.data(), sol.data(),
                                           p11_ptr, p23_ptr);
      if (rc != 0) {
        int expected = 0;
        first_err.compare_exchange_strong(expected, rc);
        return;
      }
      p23_calls.fetch_add(1, std::memory_order_relaxed);

      std::vector<Complex>& u0 = snap.u[0];
      u0.assign(ndof, Complex(0.0, 0.0));
      for (int id = 0; id < ndof; ++id) {
        const int r = p_te.full_to_red[id];
        u0[id] = (r < 0) ? ub[id] : Complex(sol[2 * r], sol[2 * r + 1]);
      }
    } else {
      const double im_scale = -omega * kMu0;
      const Complex b_tm(0.0, im_scale);
      const bool store_av1 = keep_factors && p_tm.needs_aval_for_backsolve();
      std::vector<double>& av1 = store_av1 ? snap.aval[1] : av_tmp;
      ub.assign(ndof, Complex(0.0, 0.0));
      // In TM mode, H_x is identically 1 throughout the air layer and on the air-earth interface.
      for (int id = 0; id < ndof; ++id) {
        if (is_air_dof[id]) ub[id] = Complex(1.0, 0.0);
      }
      const int nnz_u = p_tm.nnz_u;
      av1.resize(static_cast<size_t>(nnz_u) * 2);
      rhs.assign(static_cast<size_t>(p_tm.n) * 2, 0.0);
      sol.assign(static_cast<size_t>(p_tm.n) * 2, 0.0);

      double* av1_p = av1.data();
      const double* sinv_p = csr_Sinv_tm.data();
      const double* m_p = csr_M_tm.data();
      for (int p = 0; p < nnz_u; ++p) {
        av1_p[2 * p] = sinv_p[p];
        av1_p[2 * p + 1] = im_scale * m_p[p];
      }

      for (int id : bc_dofs) {
        if (!is_air_dof[id]) ub[id] = eval_bc(dof_y[id], dof_z[id], omega, false);
      }
      for (int e : bc_elems_tm) {
        const ElementData& el = elems[e];
        const double* Sinv = &elem_Sinv[el.mat_off];
        const double* M = &elem_M[el.mat_off];
        for (const auto& bc : elem_bc_entries_tm[e]) {
          const int p = bc.loc_idx;
          const Complex c1 = (Sinv[p] + b_tm * M[p]) * ub[bc.bc_col];
          rhs[2 * bc.red_row] -= c1.real();
          rhs[2 * bc.red_row + 1] -= c1.imag();
        }
      }
      if (profile_on && !parallel_freqs) prof_asm += (now_s() - ta0);

      double* p11_ptr = (profile_on && !parallel_freqs) ? &prof_p11 : nullptr;
      double* p23_ptr = (profile_on && !parallel_freqs) ? &prof_p23 : nullptr;
      const int rc = p_tm.factor_and_solve(f, keep_factors, av1.data(), rhs.data(), sol.data(),
                                           p11_ptr, p23_ptr);
      if (rc != 0) {
        int expected = 0;
        first_err.compare_exchange_strong(expected, rc);
        return;
      }
      p23_calls.fetch_add(1, std::memory_order_relaxed);

      std::vector<Complex>& u1 = snap.u[1];
      u1.assign(ndof, Complex(0.0, 0.0));
      for (int id = 0; id < ndof; ++id) {
        const int r = p_tm.full_to_red[id];
        u1[id] = (r < 0) ? ub[id] : Complex(sol[2 * r], sol[2 * r + 1]);
      }
    }
  };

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
        return;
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
      return;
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
      if (!do_te) {
        snap.aval[0].clear();
        snap.u[0].clear();
      }
      if (!do_tm) {
        snap.aval[1].clear();
        snap.u[1].clear();
      }
    }
    parallel_for_index(nslot_tasks, nworkers, [&](int tid) {
      const SlotTask& st = slot_tasks[static_cast<size_t>(tid)];
      const int stride = (st.mode == 0) ? nslots_te : nslots_tm;
      const auto& do_vec = (st.mode == 0) ? freq_do_te : freq_do_tm;
      for (int f = st.slot; f < nfreq; f += stride) {
        if (do_vec[static_cast<size_t>(f)]) {
          solve_one_mode(f, st.mode);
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
      if (do_te) {
        solve_one_mode(f, 0);
      } else {
        snap.aval[0].clear();
        snap.u[0].clear();
      }
      if (do_tm) {
        solve_one_mode(f, 1);
      } else {
        snap.aval[1].clear();
        snap.u[1].clear();
      }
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

bool SolverSession::compute_station_outputs_mem(int f, double omega, bool do_te, bool do_tm,
                                                const std::vector<Complex>& u0,
                                                const std::vector<Complex>& u1) {
  const Complex kI = imag_unit();
  const int nstat = static_cast<int>(stations.size());
  double* dst = last_resp.data() + static_cast<size_t>(f) * static_cast<size_t>(nstat) * 5;
  for (int s = 0; s < nstat; ++s) {
    const int id = stations[s];
    Complex de = 0.0, dh = 0.0;
    for (const auto& t : station_dz[s]) {
      if (do_te) de += u0[t.gdof] * t.coeff;
      if (do_tm) dh += u1[t.gdof] * t.coeff;
    }
    const Complex hy = do_te ? (de / (kI * omega * kMu0)) : Complex(0.0, 0.0);
    const Complex ey = do_tm ? (dh / station_sigma[id]) : Complex(0.0, 0.0);
    const Complex ex = do_te ? u0[id] : Complex(0.0, 0.0);
    const Complex hx = do_tm ? u1[id] : Complex(0.0, 0.0);
    const Complex zte = do_te ? (ex / hy) : Complex(0.0, 0.0);
    const Complex ztm = do_tm ? (ey / hx) : Complex(0.0, 0.0);
    const double rho_te = do_te ? (std::norm(zte) / (omega * kMu0)) : 0.0;
    const double rho_tm = do_tm ? (std::norm(ztm) / (omega * kMu0)) : 0.0;
    const double phi_te = do_te ? (std::arg(zte) * 180.0 / kPi) : 0.0;
    const double phi_tm = do_tm ? (std::arg(ztm) * 180.0 / kPi) : 0.0;
    if (!std::isfinite(rho_te) || !std::isfinite(rho_tm)) return false;
    dst[5 * s + 0] = vy[id];
    dst[5 * s + 1] = rho_te;
    dst[5 * s + 2] = rho_tm;
    dst[5 * s + 3] = phi_te;
    dst[5 * s + 4] = phi_tm;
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
  const Complex kI = imag_unit();
  const int nstat = static_cast<int>(stations.size());
  for (int s = 0; s < nstat; ++s) {
    const int id = stations[s];
    Complex de = 0.0, dh = 0.0;
    for (const auto& t : station_dz[s]) {
      if (do_te) de += u0[t.gdof] * t.coeff;
      if (do_tm) dh += u1[t.gdof] * t.coeff;
    }
    const Complex hy = do_te ? (de / (kI * omega * kMu0)) : Complex(0.0, 0.0);
    const Complex ey = do_tm ? (dh / station_sigma[id]) : Complex(0.0, 0.0);
    const Complex ex = do_te ? u0[id] : Complex(0.0, 0.0);
    const Complex hx = do_tm ? u1[id] : Complex(0.0, 0.0);
    const Complex zte = do_te ? (ex / hy) : Complex(0.0, 0.0);
    const Complex ztm = do_tm ? (ey / hx) : Complex(0.0, 0.0);
    const double rho_te = do_te ? (std::norm(zte) / (omega * kMu0)) : 0.0;
    const double rho_tm = do_tm ? (std::norm(ztm) / (omega * kMu0)) : 0.0;
    const double phi_te = do_te ? (std::arg(zte) * 180.0 / kPi) : 0.0;
    const double phi_tm = do_tm ? (std::arg(ztm) * 180.0 / kPi) : 0.0;
    if (!std::isfinite(rho_te) || !std::isfinite(rho_tm)) {
      std::fclose(fp);
      return false;
    }
    std::fprintf(fp,
        "%d %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e %.17e\n",
        id, vy[id], vz[id], rho_te, rho_tm, phi_te, phi_tm,
        ex.real(), ex.imag(), hx.real(), hx.imag(),
        ey.real(), ey.imag(), hy.real(), hy.imag());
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
